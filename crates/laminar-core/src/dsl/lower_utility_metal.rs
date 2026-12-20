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
        | UtilityOp::GemmFp8B32Ue8m0
        | UtilityOp::QuantPackNvfp4B16 => unreachable!("lowered by BlockIr"),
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
        UtilityOp::TopkF32I32 => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (zero-host-sync GPU top-K selection, K <= 512, sorted ascending by index)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     (void)sg; (void)lane;\n\
                     uint row = tgid.x;\n\
                     if (row >= p.n_rows || p.top_k == 0u) return;\n\
                     uint k_cap = min(p.top_k, 512u);\n\
                     device const float* row_scores = scores + ulong(row) * ulong(p.score_stride);\n\
                     device int* row_out = topk_out + ulong(row) * ulong(p.top_k);\n\
                     threadgroup atomic_uint s_hist[2048];\n\
                     threadgroup uint s_cand_id[512];\n\
                     threadgroup uint s_tie_cnt[256];\n\
                     threadgroup atomic_uint s_pos;\n\
                     threadgroup uint s_meta[16];\n\
                     for (uint i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);\n\
                     if (tid < 16u) s_meta[tid] = 0u;\n\
                     if (tid == 0u) atomic_store_explicit(&s_pos, 0u, memory_order_relaxed);\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     uint local_valid = 0u;\n\
                     for (uint i = tid; i < p.len; i += 256u) {{\n\
                         float v = row_scores[i];\n\
                         if (isfinite(v)) {{\n\
                             if (v == 0.0f) v = 0.0f;\n\
                             local_valid += 1u;\n\
                             uint key = laminar_metal::float_to_ordered_u32(v);\n\
                             atomic_fetch_add_explicit(&s_hist[key >> 21u], 1u, memory_order_relaxed);\n\
                         }}\n\
                     }}\n\
                     s_tie_cnt[tid] = local_valid;\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     if (tid == 0u) {{\n\
                         uint tot_v = 0u;\n\
                         for (uint i = 0u; i < 256u; ++i) tot_v += s_tie_cnt[i];\n\
                         s_meta[12] = tot_v;\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     uint valid_count = s_meta[12];\n\
                     if (valid_count == 0u) {{\n\
                         for (uint j = tid; j < p.top_k; j += 256u) row_out[j] = -1;\n\
                         return;\n\
                     }}\n\
                     s_cand_id[tid] = 0xffffffffu;\n\
                     s_cand_id[tid + 256u] = 0xffffffffu;\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     uint keep = min(valid_count, k_cap);\n\
                     if (valid_count <= k_cap) {{\n\
                         for (uint i = tid; i < p.len; i += 256u) {{\n\
                             if (isfinite(row_scores[i])) {{\n\
                                 uint pos = atomic_fetch_add_explicit(&s_pos, 1u, memory_order_relaxed);\n\
                                 if (pos < 512u) s_cand_id[pos] = i;\n\
                             }}\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }} else {{\n\
                         if (tid == 0u) {{\n\
                             uint cum = 0u, b1 = 0u;\n\
                             for (int b = 2047; b >= 0; --b) {{\n\
                                 uint c = atomic_load_explicit(&s_hist[b], memory_order_relaxed);\n\
                                 if (cum + c >= k_cap) {{ b1 = uint(b); break; }}\n\
                                 cum += c;\n\
                             }}\n\
                             s_meta[0] = b1;\n\
                             s_meta[1] = cum;\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         uint b1 = s_meta[0];\n\
                         for (uint i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         for (uint i = tid; i < p.len; i += 256u) {{\n\
                             float v = row_scores[i];\n\
                             if (isfinite(v)) {{\n\
                                 if (v == 0.0f) v = 0.0f;\n\
                                 uint key = laminar_metal::float_to_ordered_u32(v);\n\
                                 if ((key >> 21u) == b1) atomic_fetch_add_explicit(&s_hist[(key >> 10u) & 2047u], 1u, memory_order_relaxed);\n\
                             }}\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         if (tid == 0u) {{\n\
                             uint cum = s_meta[1], b2 = 0u;\n\
                             for (int b = 2047; b >= 0; --b) {{\n\
                                 uint c = atomic_load_explicit(&s_hist[b], memory_order_relaxed);\n\
                                 if (cum + c >= k_cap) {{ b2 = uint(b); break; }}\n\
                                 cum += c;\n\
                             }}\n\
                             s_meta[5] = (b1 << 11u) | b2;\n\
                             s_meta[6] = cum;\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         uint p2 = s_meta[5];\n\
                         for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         for (uint i = tid; i < p.len; i += 256u) {{\n\
                             float v = row_scores[i];\n\
                             if (isfinite(v)) {{\n\
                                 if (v == 0.0f) v = 0.0f;\n\
                                 uint key = laminar_metal::float_to_ordered_u32(v);\n\
                                 if ((key >> 10u) == p2) atomic_fetch_add_explicit(&s_hist[key & 1023u], 1u, memory_order_relaxed);\n\
                             }}\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         if (tid == 0u) {{\n\
                             uint cum = s_meta[6], b3 = 0u;\n\
                             for (int b = 1023; b >= 0; --b) {{\n\
                                 uint c = atomic_load_explicit(&s_hist[b], memory_order_relaxed);\n\
                                 if (cum + c >= k_cap) {{ b3 = uint(b); break; }}\n\
                                 cum += c;\n\
                             }}\n\
                             s_meta[8] = (p2 << 10u) | b3;\n\
                             s_meta[9] = cum;\n\
                             atomic_store_explicit(&s_pos, 0u, memory_order_relaxed);\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         uint kth_key = s_meta[8];\n\
                         uint strict_above = s_meta[9];\n\
                         uint tie_need = k_cap - strict_above;\n\
                         uint chunk = (p.len + 255u) >> 8u;\n\
                         uint lo = tid * chunk;\n\
                         uint hi = min(p.len, lo + chunk);\n\
                         uint local_ties = 0u;\n\
                         for (uint i = lo; i < hi; ++i) {{\n\
                             float v = row_scores[i];\n\
                             if (isfinite(v)) {{\n\
                                 if (v == 0.0f) v = 0.0f;\n\
                                 uint key = laminar_metal::float_to_ordered_u32(v);\n\
                                 if (key > kth_key) {{\n\
                                     uint pos = atomic_fetch_add_explicit(&s_pos, 1u, memory_order_relaxed);\n\
                                     if (pos < strict_above) s_cand_id[pos] = i;\n\
                                 }} else if (key == kth_key) {{\n\
                                     local_ties += 1u;\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         s_tie_cnt[tid] = local_ties;\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         if (tid == 0u) {{\n\
                             uint pref = 0u;\n\
                             for (uint i = 0u; i < 256u; ++i) {{\n\
                                 uint c = s_tie_cnt[i];\n\
                                 s_tie_cnt[i] = pref;\n\
                                 pref += c;\n\
                             }}\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         uint tie_off = s_tie_cnt[tid];\n\
                         if (local_ties > 0u && tie_off < tie_need) {{\n\
                             for (uint i = lo; i < hi && tie_off < tie_need; ++i) {{\n\
                                 float v = row_scores[i];\n\
                                 if (isfinite(v)) {{\n\
                                     if (v == 0.0f) v = 0.0f;\n\
                                     if (laminar_metal::float_to_ordered_u32(v) == kth_key) {{\n\
                                         s_cand_id[strict_above + tie_off] = i;\n\
                                         tie_off += 1u;\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }}\n\
                     for (uint ks = 2u; ks <= 512u; ks <<= 1u) {{\n\
                         for (uint js = ks >> 1u; js > 0u; js >>= 1u) {{\n\
                             for (uint idx = tid; idx < 512u; idx += 256u) {{\n\
                                 uint ixj = idx ^ js;\n\
                                 if (ixj > idx) {{\n\
                                     uint a = s_cand_id[idx];\n\
                                     uint b = s_cand_id[ixj];\n\
                                     bool asc = ((idx & ks) == 0u);\n\
                                     if ((asc && a > b) || (!asc && a < b)) {{\n\
                                         s_cand_id[idx] = b;\n\
                                         s_cand_id[ixj] = a;\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         }}\n\
                     }}\n\
                     for (uint j = tid; j < p.top_k; j += 256u) {{\n\
                         row_out[j] = (j < keep) ? (int(s_cand_id[j]) + p.index_offset) : -1;\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::GemvInt8RowwiseF32 => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (row-wise symmetric INT8 weight x BF16 activations -> FP32 logits, multi-token weight reuse)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     (void)tid;\n\
                     uint out_n = tgid.x * 4u + sg;\n\
                     uint t_base = tgid.y * 4u;\n\
                     if (out_n >= p.n || t_base >= p.m) return;\n\
                     uint tc = min(4u, p.m - t_base);\n\
                     device const char* w_row = w_q + ulong(out_n) * ulong(p.k);\n\
                     device const bfloat* x0 = x + ulong(t_base) * ulong(p.k);\n\
                     device const bfloat* x1 = (tc >= 2u) ? (x0 + p.k) : x0;\n\
                     device const bfloat* x2 = (tc >= 3u) ? (x1 + p.k) : x0;\n\
                     device const bfloat* x3 = (tc >= 4u) ? (x2 + p.k) : x0;\n\
                     float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n\
                     if ((p.k & 3u) == 0u) {{\n\
                         uint n_vec4 = p.k >> 2u;\n\
                         device const char4* wv4 = (device const char4*)w_row;\n\
                         device const bfloat4* xv0 = (device const bfloat4*)x0;\n\
                         device const bfloat4* xv1 = (device const bfloat4*)x1;\n\
                         device const bfloat4* xv2 = (device const bfloat4*)x2;\n\
                         device const bfloat4* xv3 = (device const bfloat4*)x3;\n\
                         for (uint v = lane; v < n_vec4; v += 32u) {{\n\
                             float4 wf = float4(wv4[v]);\n\
                             acc0 += dot(wf, float4(xv0[v]));\n\
                             if (tc >= 2u) acc1 += dot(wf, float4(xv1[v]));\n\
                             if (tc >= 3u) acc2 += dot(wf, float4(xv2[v]));\n\
                             if (tc >= 4u) acc3 += dot(wf, float4(xv3[v]));\n\
                         }}\n\
                     }} else {{\n\
                         for (uint c = lane; c < p.k; c += 32u) {{\n\
                             float wf = float(w_row[c]);\n\
                             acc0 = fma(wf, float(x0[c]), acc0);\n\
                             if (tc >= 2u) acc1 = fma(wf, float(x1[c]), acc1);\n\
                             if (tc >= 3u) acc2 = fma(wf, float(x2[c]), acc2);\n\
                             if (tc >= 4u) acc3 = fma(wf, float(x3[c]), acc3);\n\
                         }}\n\
                     }}\n\
                     float sc = w_scale[out_n] * p.out_mul;\n\
                     acc0 = simd_sum(acc0) * sc;\n\
                     if (tc >= 2u) acc1 = simd_sum(acc1) * sc;\n\
                     if (tc >= 3u) acc2 = simd_sum(acc2) * sc;\n\
                     if (tc >= 4u) acc3 = simd_sum(acc3) * sc;\n\
                     if (lane == 0u) {{\n\
                         if (p.softcap > 0.0f) {{\n\
                             float inv_sc = 1.0f / p.softcap;\n\
                             acc0 = p.softcap * tanh(acc0 * inv_sc);\n\
                             if (tc >= 2u) acc1 = p.softcap * tanh(acc1 * inv_sc);\n\
                             if (tc >= 3u) acc2 = p.softcap * tanh(acc2 * inv_sc);\n\
                             if (tc >= 4u) acc3 = p.softcap * tanh(acc3 * inv_sc);\n\
                         }}\n\
                         y[ulong(t_base) * ulong(p.n) + ulong(out_n)] = acc0;\n\
                         if (tc >= 2u) y[ulong(t_base + 1u) * ulong(p.n) + ulong(out_n)] = acc1;\n\
                         if (tc >= 3u) y[ulong(t_base + 2u) * ulong(p.n) + ulong(out_n)] = acc2;\n\
                         if (tc >= 4u) y[ulong(t_base + 3u) * ulong(p.n) + ulong(out_n)] = acc3;\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::QuantNvfp4ToAbsvq4d256 => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (GPU NVFP4 -> AbsVQ-4D-256 quantizer: H_256 FWHT + GRID=9, CD=2)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     threadgroup float4 s_cb[256];\n\
                     threadgroup float s_hn2[256];\n\
                     for (uint i = tid; i < 256u; i += 128u) {{\n\
                         uchar4 c = *(device const uchar4*)(cb_u8 + ulong(i) * 4ul);\n\
                         float4 cf = float4(c);\n\
                         s_cb[i] = cf;\n\
                         s_hn2[i] = 0.5f * dot(cf, cf);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     uint n_chunks_row = p.k >> 8u;\n\
                     ulong total_chunks = ulong(p.rows) * ulong(n_chunks_row);\n\
                     ulong chunk_id = ulong(tgid.x) * 4ul + ulong(sg);\n\
                     if (chunk_id >= total_chunks || n_chunks_row == 0u) return;\n\
                     uint row = uint(chunk_id / ulong(n_chunks_row));\n\
                     uint ch = uint(chunk_id % ulong(n_chunks_row));\n\
                     uint exp_idx = (p.rows_per_expert > 0u) ? (row / p.rows_per_expert) : 0u;\n\
                     float gs2 = gs2_per_expert[exp_idx];\n\
                     uint c0 = (ch << 8u) + (lane << 3u);\n\
                     uint b16 = c0 >> 4u;\n\
                     float nv_sc = ::e4m3_to_f32(w_s[ulong(row) * ulong(p.k >> 4u) + ulong(b16)]) * gs2;\n\
                     device const uchar* qp = w_q + ulong(row) * ulong(p.k >> 1u) + ulong(c0 >> 1u);\n\
                     uchar q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];\n\
                     float v0 = laminar_metal::E2M1_LUT[q0 & 0xfu] * nv_sc, v1 = laminar_metal::E2M1_LUT[q0 >> 4u] * nv_sc;\n\
                     float v2 = laminar_metal::E2M1_LUT[q1 & 0xfu] * nv_sc, v3 = laminar_metal::E2M1_LUT[q1 >> 4u] * nv_sc;\n\
                     float v4 = laminar_metal::E2M1_LUT[q2 & 0xfu] * nv_sc, v5 = laminar_metal::E2M1_LUT[q2 >> 4u] * nv_sc;\n\
                     float v6 = laminar_metal::E2M1_LUT[q3 & 0xfu] * nv_sc, v7 = laminar_metal::E2M1_LUT[q3 >> 4u] * nv_sc;\n\
                     {{ float t; t = v0 - v1; v0 = v0 + v1; v1 = t; t = v2 - v3; v2 = v2 + v3; v3 = t; t = v4 - v5; v4 = v4 + v5; v5 = t; t = v6 - v7; v6 = v6 + v7; v7 = t; }}\n\
                     {{ float a0 = v0, a1 = v1, b0 = v2, b1 = v3; v0 = a0 + b0; v1 = a1 + b1; v2 = a0 - b0; v3 = a1 - b1; }}\n\
                     {{ float a0 = v4, a1 = v5, b0 = v6, b1 = v7; v4 = a0 + b0; v5 = a1 + b1; v6 = a0 - b0; v7 = a1 - b1; }}\n\
                     {{ float t; t = v0 - v4; v0 = v0 + v4; v4 = t; t = v1 - v5; v1 = v1 + v5; v5 = t; t = v2 - v6; v2 = v2 + v6; v6 = t; t = v3 - v7; v3 = v3 + v7; v7 = t; }}\n\
                     for (uint bit = 1u; bit <= 16u; bit <<= 1u) {{\n\
                         bool lower = ((lane & bit) == 0u);\n\
                         float o0 = simd_shuffle_xor(v0, ushort(bit)); v0 = lower ? (v0 + o0) : (o0 - v0);\n\
                         float o1 = simd_shuffle_xor(v1, ushort(bit)); v1 = lower ? (v1 + o1) : (o1 - v1);\n\
                         float o2 = simd_shuffle_xor(v2, ushort(bit)); v2 = lower ? (v2 + o2) : (o2 - v2);\n\
                         float o3 = simd_shuffle_xor(v3, ushort(bit)); v3 = lower ? (v3 + o3) : (o3 - v3);\n\
                         float o4 = simd_shuffle_xor(v4, ushort(bit)); v4 = lower ? (v4 + o4) : (o4 - v4);\n\
                         float o5 = simd_shuffle_xor(v5, ushort(bit)); v5 = lower ? (v5 + o5) : (o5 - v5);\n\
                         float o6 = simd_shuffle_xor(v6, ushort(bit)); v6 = lower ? (v6 + o6) : (o6 - v6);\n\
                         float o7 = simd_shuffle_xor(v7, ushort(bit)); v7 = lower ? (v7 + o7) : (o7 - v7);\n\
                     }}\n\
                     v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;\n\
                     v4 *= 0.0625f; v5 *= 0.0625f; v6 *= 0.0625f; v7 *= 0.0625f;\n\
                     uint sgn = ((v0 < 0.0f) ? 1u : 0u) | ((v1 < 0.0f) ? 2u : 0u) | ((v2 < 0.0f) ? 4u : 0u) | ((v3 < 0.0f) ? 8u : 0u)\n\
                         | ((v4 < 0.0f) ? 16u : 0u) | ((v5 < 0.0f) ? 32u : 0u) | ((v6 < 0.0f) ? 64u : 0u) | ((v7 < 0.0f) ? 128u : 0u);\n\
                     float4 av0 = float4(fabs(v0), fabs(v1), fabs(v2), fabs(v3));\n\
                     float4 av1 = float4(fabs(v4), fabs(v5), fabs(v6), fabs(v7));\n\
                     uint group_lanes = 1u << (p.group_shift - 3u);\n\
                     float g_ss = dot(av0, av0) + dot(av1, av1);\n\
                     for (uint off = 1u; off < group_lanes; off <<= 1u) g_ss += simd_shuffle_xor(g_ss, ushort(off));\n\
                     float rms = max(sqrt(g_ss / float(1u << p.group_shift)), 1e-8f);\n\
                     constexpr float kGrid9[9] = {{0.82f, 0.88f, 0.93f, 0.97f, 1.00f, 1.03f, 1.07f, 1.13f, 1.20f}};\n\
                     uint best_i0 = 0u, best_i1 = 0u;\n\
                     half best_sh = half(rms);\n\
                     float best_err = 3.402823466e38f;\n\
                     for (int gi = 0; gi < 9; ++gi) {{\n\
                         float s = rms * kGrid9[gi];\n\
                         uint ci0 = 0u, ci1 = 0u;\n\
                         for (int cd = 0; cd < 2; ++cd) {{\n\
                             float inv_s64 = (s > 1e-12f) ? (64.0f / s) : 0.0f;\n\
                             float4 uv0 = av0 * inv_s64, uv1 = av1 * inv_s64;\n\
                             float bs0 = -3.402823466e38f, bs1 = -3.402823466e38f;\n\
                             uint bi0 = 0u, bi1 = 0u;\n\
                             for (uint idx = 0u; idx < 256u; ++idx) {{\n\
                                 float4 cf = s_cb[idx];\n\
                                 float hn = s_hn2[idx];\n\
                                 float sc0 = dot(uv0, cf) - hn;\n\
                                 if (sc0 > bs0) {{ bs0 = sc0; bi0 = idx; }}\n\
                                 float sc1 = dot(uv1, cf) - hn;\n\
                                 if (sc1 > bs1) {{ bs1 = sc1; bi1 = idx; }}\n\
                             }}\n\
                             ci0 = bi0; ci1 = bi1;\n\
                             float4 q0v = s_cb[ci0], q1v = s_cb[ci1];\n\
                             float num = dot(av0, q0v) + dot(av1, q1v);\n\
                             float den = dot(q0v, q0v) + dot(q1v, q1v);\n\
                             for (uint off = 1u; off < group_lanes; off <<= 1u) {{\n\
                                 num += simd_shuffle_xor(num, ushort(off));\n\
                                 den += simd_shuffle_xor(den, ushort(off));\n\
                             }}\n\
                             float opt_s = (den > 1e-12f) ? ((num / den) * 64.0f) : rms;\n\
                             s = float(half(opt_s));\n\
                         }}\n\
                         float s64 = s * 0.015625f;\n\
                         float4 d0 = av0 - s_cb[ci0] * s64;\n\
                         float4 d1 = av1 - s_cb[ci1] * s64;\n\
                         float err = dot(d0, d0) + dot(d1, d1);\n\
                         for (uint off = 1u; off < group_lanes; off <<= 1u) err += simd_shuffle_xor(err, ushort(off));\n\
                         if (err < best_err) {{ best_err = err; best_sh = half(s); best_i0 = ci0; best_i1 = ci1; }}\n\
                     }}\n\
                     device uchar* dst_ch = codes_out + chunk_id * 96ul;\n\
                     dst_ch[lane * 2u] = uchar(best_i0);\n\
                     dst_ch[lane * 2u + 1u] = uchar(best_i1);\n\
                     dst_ch[64u + lane] = uchar(sgn);\n\
                     if ((lane & (group_lanes - 1u)) == 0u) {{\n\
                         scales_out[ulong(row) * ulong(p.k >> p.group_shift) + ulong(c0 >> p.group_shift)] = best_sh;\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::QuantNvfp4ToAbsvq4096 => {
            let _ = writeln!(
                out,
                "// Composable Utility IR (GPU NVFP4 -> AbsVQ-8D-4096 quantizer: H_256 FWHT + GRID=9, CD=2)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     (void)tid;\n\
                     uint n_chunks_row = p.k >> 8u;\n\
                     ulong total_chunks = ulong(p.rows) * ulong(n_chunks_row);\n\
                     ulong chunk_id = ulong(tgid.x) * 4ul + ulong(sg);\n\
                     if (chunk_id >= total_chunks || n_chunks_row == 0u) return;\n\
                     uint row = uint(chunk_id / ulong(n_chunks_row));\n\
                     uint ch = uint(chunk_id % ulong(n_chunks_row));\n\
                     uint exp_idx = (p.rows_per_expert > 0u) ? (row / p.rows_per_expert) : 0u;\n\
                     float gs2 = gs2_per_expert[exp_idx];\n\
                     uint c0 = (ch << 8u) + (lane << 3u);\n\
                     uint b16 = c0 >> 4u;\n\
                     float nv_sc = ::e4m3_to_f32(w_s[ulong(row) * ulong(p.k >> 4u) + ulong(b16)]) * gs2;\n\
                     device const uchar* qp = w_q + ulong(row) * ulong(p.k >> 1u) + ulong(c0 >> 1u);\n\
                     uchar q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];\n\
                     float v0 = laminar_metal::E2M1_LUT[q0 & 0xfu] * nv_sc, v1 = laminar_metal::E2M1_LUT[q0 >> 4u] * nv_sc;\n\
                     float v2 = laminar_metal::E2M1_LUT[q1 & 0xfu] * nv_sc, v3 = laminar_metal::E2M1_LUT[q1 >> 4u] * nv_sc;\n\
                     float v4 = laminar_metal::E2M1_LUT[q2 & 0xfu] * nv_sc, v5 = laminar_metal::E2M1_LUT[q2 >> 4u] * nv_sc;\n\
                     float v6 = laminar_metal::E2M1_LUT[q3 & 0xfu] * nv_sc, v7 = laminar_metal::E2M1_LUT[q3 >> 4u] * nv_sc;\n\
                     {{ float t; t = v0 - v1; v0 = v0 + v1; v1 = t; t = v2 - v3; v2 = v2 + v3; v3 = t; t = v4 - v5; v4 = v4 + v5; v5 = t; t = v6 - v7; v6 = v6 + v7; v7 = t; }}\n\
                     {{ float a0 = v0, a1 = v1, b0 = v2, b1 = v3; v0 = a0 + b0; v1 = a1 + b1; v2 = a0 - b0; v3 = a1 - b1; }}\n\
                     {{ float a0 = v4, a1 = v5, b0 = v6, b1 = v7; v4 = a0 + b0; v5 = a1 + b1; v6 = a0 - b0; v7 = a1 - b1; }}\n\
                     {{ float t; t = v0 - v4; v0 = v0 + v4; v4 = t; t = v1 - v5; v1 = v1 + v5; v5 = t; t = v2 - v6; v2 = v2 + v6; v6 = t; t = v3 - v7; v3 = v3 + v7; v7 = t; }}\n\
                     for (uint bit = 1u; bit <= 16u; bit <<= 1u) {{\n\
                         bool lower = ((lane & bit) == 0u);\n\
                         float o0 = simd_shuffle_xor(v0, ushort(bit)); v0 = lower ? (v0 + o0) : (o0 - v0);\n\
                         float o1 = simd_shuffle_xor(v1, ushort(bit)); v1 = lower ? (v1 + o1) : (o1 - v1);\n\
                         float o2 = simd_shuffle_xor(v2, ushort(bit)); v2 = lower ? (v2 + o2) : (o2 - v2);\n\
                         float o3 = simd_shuffle_xor(v3, ushort(bit)); v3 = lower ? (v3 + o3) : (o3 - v3);\n\
                         float o4 = simd_shuffle_xor(v4, ushort(bit)); v4 = lower ? (v4 + o4) : (o4 - v4);\n\
                         float o5 = simd_shuffle_xor(v5, ushort(bit)); v5 = lower ? (v5 + o5) : (o5 - v5);\n\
                         float o6 = simd_shuffle_xor(v6, ushort(bit)); v6 = lower ? (v6 + o6) : (o6 - v6);\n\
                         float o7 = simd_shuffle_xor(v7, ushort(bit)); v7 = lower ? (v7 + o7) : (o7 - v7);\n\
                     }}\n\
                     v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;\n\
                     v4 *= 0.0625f; v5 *= 0.0625f; v6 *= 0.0625f; v7 *= 0.0625f;\n\
                     uint sgn = ((v0 < 0.0f) ? 1u : 0u) | ((v1 < 0.0f) ? 2u : 0u) | ((v2 < 0.0f) ? 4u : 0u) | ((v3 < 0.0f) ? 8u : 0u)\n\
                         | ((v4 < 0.0f) ? 16u : 0u) | ((v5 < 0.0f) ? 32u : 0u) | ((v6 < 0.0f) ? 64u : 0u) | ((v7 < 0.0f) ? 128u : 0u);\n\
                     float4 av0 = float4(fabs(v0), fabs(v1), fabs(v2), fabs(v3));\n\
                     float4 av1 = float4(fabs(v4), fabs(v5), fabs(v6), fabs(v7));\n\
                     uint group_lanes = 1u << (p.group_shift - 3u);\n\
                     float g_ss = dot(av0, av0) + dot(av1, av1);\n\
                     for (uint off = 1u; off < group_lanes; off <<= 1u) g_ss += simd_shuffle_xor(g_ss, ushort(off));\n\
                     float rms = max(sqrt(g_ss / float(1u << p.group_shift)), 1e-8f);\n\
                     constexpr float kGrid9[9] = {{0.82f, 0.88f, 0.93f, 0.97f, 1.00f, 1.03f, 1.07f, 1.13f, 1.20f}};\n\
                     device const uchar4* cb4 = (device const uchar4*)cb_u8;\n\
                     uint best_idx = 0u;\n\
                     half best_sh = half(rms);\n\
                     float best_err = 3.402823466e38f;\n\
                     for (int gi = 0; gi < 9; ++gi) {{\n\
                         float s = rms * kGrid9[gi];\n\
                         uint ci = 0u;\n\
                         for (int cd = 0; cd < 2; ++cd) {{\n\
                             float inv_s64 = (s > 1e-12f) ? (64.0f / s) : 0.0f;\n\
                             float4 uv0 = av0 * inv_s64, uv1 = av1 * inv_s64;\n\
                             float bs = -3.402823466e38f;\n\
                             uint bi = 0u;\n\
                             for (uint idx = 0u; idx < 4096u; ++idx) {{\n\
                                 float4 c0v = float4(cb4[idx * 2u]);\n\
                                 float4 c1v = float4(cb4[idx * 2u + 1u]);\n\
                                 float sc = dot(uv0, c0v) + dot(uv1, c1v) - 0.5f * (dot(c0v, c0v) + dot(c1v, c1v));\n\
                                 if (sc > bs) {{ bs = sc; bi = idx; }}\n\
                             }}\n\
                             ci = bi;\n\
                             float4 q0v = float4(cb4[ci * 2u]);\n\
                             float4 q1v = float4(cb4[ci * 2u + 1u]);\n\
                             float num = dot(av0, q0v) + dot(av1, q1v);\n\
                             float den = dot(q0v, q0v) + dot(q1v, q1v);\n\
                             for (uint off = 1u; off < group_lanes; off <<= 1u) {{\n\
                                 num += simd_shuffle_xor(num, ushort(off));\n\
                                 den += simd_shuffle_xor(den, ushort(off));\n\
                             }}\n\
                             float opt_s = (den > 1e-12f) ? ((num / den) * 64.0f) : rms;\n\
                             s = float(half(opt_s));\n\
                         }}\n\
                         float s64 = s * 0.015625f;\n\
                         float4 d0 = av0 - float4(cb4[ci * 2u]) * s64;\n\
                         float4 d1 = av1 - float4(cb4[ci * 2u + 1u]) * s64;\n\
                         float err = dot(d0, d0) + dot(d1, d1);\n\
                         for (uint off = 1u; off < group_lanes; off <<= 1u) err += simd_shuffle_xor(err, ushort(off));\n\
                         if (err < best_err) {{ best_err = err; best_sh = half(s); best_idx = ci; }}\n\
                     }}\n\
                     uint partner_b = simd_shuffle_xor(best_idx, ushort(1));\n\
                     device uchar* dst_ch = codes_out + chunk_id * 80ul;\n\
                     if ((lane & 1u) == 0u) {{\n\
                         uint po = (lane >> 1u) * 3u;\n\
                         dst_ch[po] = uchar(best_idx & 0xffu);\n\
                         dst_ch[po + 1u] = uchar(((best_idx >> 8u) & 0x0fu) | ((partner_b & 0x0fu) << 4u));\n\
                         dst_ch[po + 2u] = uchar((partner_b >> 4u) & 0xffu);\n\
                     }}\n\
                     dst_ch[48u + lane] = uchar(sgn);\n\
                     if ((lane & (group_lanes - 1u)) == 0u) {{\n\
                         scales_out[ulong(row) * ulong(p.k >> p.group_shift) + ulong(c0 >> p.group_shift)] = best_sh;\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::QuantNvfp4ToAbsvq8d256 | UtilityOp::QuantNvfp4ToAbsvq8d16 => {
            let is_256 = matches!(spec.op, UtilityOp::QuantNvfp4ToAbsvq8d256);
            let cb_k: u32 = if is_256 { 256 } else { 16 };
            let label = if is_256 {
                "AbsVQ-8D-256"
            } else {
                "AbsVQ-8D-16"
            };
            let pack_code = if is_256 {
                "                     device uchar* dst_ch = codes_out + chunk_id * 64ul;\n\
                     dst_ch[lane * 2u] = uchar(best_idx & 0xffu);\n\
                     dst_ch[lane * 2u + 1u] = uchar(sgn);\n"
            } else {
                "                     uint partner_b = simd_shuffle_xor(best_idx, ushort(1));\n\
                     device uchar* dst_ch = codes_out + chunk_id * 48ul;\n\
                     if ((lane & 1u) == 0u) {\n\
                         dst_ch[lane >> 1u] = uchar((best_idx & 0x0fu) | ((partner_b & 0x0fu) << 4u));\n\
                     }\n\
                     dst_ch[16u + lane] = uchar(sgn);\n"
            };
            let _ = writeln!(
                out,
                "// Composable Utility IR (GPU NVFP4 -> {label} quantizer: H_256 FWHT + GRID=9, CD=2)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     threadgroup float4 s_cb0[{cb_k}];\n\
                     threadgroup float4 s_cb1[{cb_k}];\n\
                     threadgroup float s_hn2[{cb_k}];\n\
                     for (uint i = tid; i < {cb_k}u; i += 128u) {{\n\
                         uchar4 c0b = *(device const uchar4*)(cb_u8 + ulong(i) * 8ul);\n\
                         uchar4 c1b = *(device const uchar4*)(cb_u8 + ulong(i) * 8ul + 4ul);\n\
                         float4 c0f = float4(c0b);\n\
                         float4 c1f = float4(c1b);\n\
                         s_cb0[i] = c0f;\n\
                         s_cb1[i] = c1f;\n\
                         s_hn2[i] = 0.5f * (dot(c0f, c0f) + dot(c1f, c1f));\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     uint n_chunks_row = p.k >> 8u;\n\
                     ulong total_chunks = ulong(p.rows) * ulong(n_chunks_row);\n\
                     ulong chunk_id = ulong(tgid.x) * 4ul + ulong(sg);\n\
                     if (chunk_id >= total_chunks || n_chunks_row == 0u) return;\n\
                     uint row = uint(chunk_id / ulong(n_chunks_row));\n\
                     uint ch = uint(chunk_id % ulong(n_chunks_row));\n\
                     uint exp_idx = (p.rows_per_expert > 0u) ? (row / p.rows_per_expert) : 0u;\n\
                     float gs2 = gs2_per_expert[exp_idx];\n\
                     uint c0 = (ch << 8u) + (lane << 3u);\n\
                     uint b16 = c0 >> 4u;\n\
                     float nv_sc = ::e4m3_to_f32(w_s[ulong(row) * ulong(p.k >> 4u) + ulong(b16)]) * gs2;\n\
                     device const uchar* qp = w_q + ulong(row) * ulong(p.k >> 1u) + ulong(c0 >> 1u);\n\
                     uchar q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];\n\
                     float v0 = laminar_metal::E2M1_LUT[q0 & 0xfu] * nv_sc, v1 = laminar_metal::E2M1_LUT[q0 >> 4u] * nv_sc;\n\
                     float v2 = laminar_metal::E2M1_LUT[q1 & 0xfu] * nv_sc, v3 = laminar_metal::E2M1_LUT[q1 >> 4u] * nv_sc;\n\
                     float v4 = laminar_metal::E2M1_LUT[q2 & 0xfu] * nv_sc, v5 = laminar_metal::E2M1_LUT[q2 >> 4u] * nv_sc;\n\
                     float v6 = laminar_metal::E2M1_LUT[q3 & 0xfu] * nv_sc, v7 = laminar_metal::E2M1_LUT[q3 >> 4u] * nv_sc;\n\
                     {{ float t; t = v0 - v1; v0 = v0 + v1; v1 = t; t = v2 - v3; v2 = v2 + v3; v3 = t; t = v4 - v5; v4 = v4 + v5; v5 = t; t = v6 - v7; v6 = v6 + v7; v7 = t; }}\n\
                     {{ float a0 = v0, a1 = v1, b0 = v2, b1 = v3; v0 = a0 + b0; v1 = a1 + b1; v2 = a0 - b0; v3 = a1 - b1; }}\n\
                     {{ float a0 = v4, a1 = v5, b0 = v6, b1 = v7; v4 = a0 + b0; v5 = a1 + b1; v6 = a0 - b0; v7 = a1 - b1; }}\n\
                     {{ float t; t = v0 - v4; v0 = v0 + v4; v4 = t; t = v1 - v5; v1 = v1 + v5; v5 = t; t = v2 - v6; v2 = v2 + v6; v6 = t; t = v3 - v7; v3 = v3 + v7; v7 = t; }}\n\
                     for (uint bit = 1u; bit <= 16u; bit <<= 1u) {{\n\
                         bool lower = ((lane & bit) == 0u);\n\
                         float o0 = simd_shuffle_xor(v0, ushort(bit)); v0 = lower ? (v0 + o0) : (o0 - v0);\n\
                         float o1 = simd_shuffle_xor(v1, ushort(bit)); v1 = lower ? (v1 + o1) : (o1 - v1);\n\
                         float o2 = simd_shuffle_xor(v2, ushort(bit)); v2 = lower ? (v2 + o2) : (o2 - v2);\n\
                         float o3 = simd_shuffle_xor(v3, ushort(bit)); v3 = lower ? (v3 + o3) : (o3 - v3);\n\
                         float o4 = simd_shuffle_xor(v4, ushort(bit)); v4 = lower ? (v4 + o4) : (o4 - v4);\n\
                         float o5 = simd_shuffle_xor(v5, ushort(bit)); v5 = lower ? (v5 + o5) : (o5 - v5);\n\
                         float o6 = simd_shuffle_xor(v6, ushort(bit)); v6 = lower ? (v6 + o6) : (o6 - v6);\n\
                         float o7 = simd_shuffle_xor(v7, ushort(bit)); v7 = lower ? (v7 + o7) : (o7 - v7);\n\
                     }}\n\
                     v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;\n\
                     v4 *= 0.0625f; v5 *= 0.0625f; v6 *= 0.0625f; v7 *= 0.0625f;\n\
                     uint sgn = ((v0 < 0.0f) ? 1u : 0u) | ((v1 < 0.0f) ? 2u : 0u) | ((v2 < 0.0f) ? 4u : 0u) | ((v3 < 0.0f) ? 8u : 0u)\n\
                         | ((v4 < 0.0f) ? 16u : 0u) | ((v5 < 0.0f) ? 32u : 0u) | ((v6 < 0.0f) ? 64u : 0u) | ((v7 < 0.0f) ? 128u : 0u);\n\
                     float4 av0 = float4(fabs(v0), fabs(v1), fabs(v2), fabs(v3));\n\
                     float4 av1 = float4(fabs(v4), fabs(v5), fabs(v6), fabs(v7));\n\
                     uint group_lanes = 1u << (p.group_shift - 3u);\n\
                     float g_ss = dot(av0, av0) + dot(av1, av1);\n\
                     for (uint off = 1u; off < group_lanes; off <<= 1u) g_ss += simd_shuffle_xor(g_ss, ushort(off));\n\
                     float rms = max(sqrt(g_ss / float(1u << p.group_shift)), 1e-8f);\n\
                     constexpr float kGrid9[9] = {{0.82f, 0.88f, 0.93f, 0.97f, 1.00f, 1.03f, 1.07f, 1.13f, 1.20f}};\n\
                     uint best_idx = 0u;\n\
                     half best_sh = half(rms);\n\
                     float best_err = 3.402823466e38f;\n\
                     for (int gi = 0; gi < 9; ++gi) {{\n\
                         float s = rms * kGrid9[gi];\n\
                         uint ci = 0u;\n\
                         for (int cd = 0; cd < 2; ++cd) {{\n\
                             float inv_s64 = (s > 1e-12f) ? (64.0f / s) : 0.0f;\n\
                             float4 uv0 = av0 * inv_s64, uv1 = av1 * inv_s64;\n\
                             float bs = -3.402823466e38f;\n\
                             uint bi = 0u;\n\
                             for (uint idx = 0u; idx < {cb_k}u; ++idx) {{\n\
                                 float sc = dot(uv0, s_cb0[idx]) + dot(uv1, s_cb1[idx]) - s_hn2[idx];\n\
                                 if (sc > bs) {{ bs = sc; bi = idx; }}\n\
                             }}\n\
                             ci = bi;\n\
                             float4 q0v = s_cb0[ci], q1v = s_cb1[ci];\n\
                             float num = dot(av0, q0v) + dot(av1, q1v);\n\
                             float den = dot(q0v, q0v) + dot(q1v, q1v);\n\
                             for (uint off = 1u; off < group_lanes; off <<= 1u) {{\n\
                                 num += simd_shuffle_xor(num, ushort(off));\n\
                                 den += simd_shuffle_xor(den, ushort(off));\n\
                             }}\n\
                             float opt_s = (den > 1e-12f) ? ((num / den) * 64.0f) : rms;\n\
                             s = float(half(opt_s));\n\
                         }}\n\
                         float s64 = s * 0.015625f;\n\
                         float4 d0 = av0 - s_cb0[ci] * s64;\n\
                         float4 d1 = av1 - s_cb1[ci] * s64;\n\
                         float err = dot(d0, d0) + dot(d1, d1);\n\
                         for (uint off = 1u; off < group_lanes; off <<= 1u) err += simd_shuffle_xor(err, ushort(off));\n\
                         if (err < best_err) {{ best_err = err; best_sh = half(s); best_idx = ci; }}\n\
                     }}\n\
{pack_code}\
                     if ((lane & (group_lanes - 1u)) == 0u) {{\n\
                         scales_out[ulong(row) * ulong(p.k >> p.group_shift) + ulong(c0 >> p.group_shift)] = best_sh;\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
    }
}
