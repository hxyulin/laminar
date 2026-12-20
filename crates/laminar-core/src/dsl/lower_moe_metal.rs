//! Apple Silicon Metal (MSL 3.1/4.0) lowering for [`crate::dsl::moe_ir::MoeSpec`].

use std::fmt::Write as _;

use crate::dsl::{
    moe_ir::{MoeActivation, MoeBatchMode, MoeOp, MoeRouterMode, MoeSpec, MoeWeightEnc},
    spec::QuantEncoding,
    tile_ir::TileParam,
};

/// Emits shared self-contained Metal helper functions for `MoeDesc` kernels.
#[expect(
    clippy::too_many_lines,
    reason = "Single raw Metal helper namespace string for MoE lowering."
)]
pub fn emit_moe_metal_prelude(out: &mut String) {
    out.push_str(
        r"
// --- Laminar Declarative MoE Metal Helpers ---
namespace laminar_moe_metal {

inline float e8m0_to_float(uchar e) { return as_type<float>(uint(e) << 23); }

inline bfloat apply_clamped_relu2(float x, float clamp_scale, float inv_clamp_scale) {
    float scaled = clamp(x * inv_clamp_scale, -10.0f, 10.0f);
    float c = float(bfloat(clamp_scale * tanh(scaled)));
    float r = max(0.0f, c);
    return bfloat(r * r);
}

inline void fwht256_simd(thread float v[8], uint lane) {
    for (int i = 0; i < 8; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 1] = a1 + b1;
        v[i + 2] = a0 - b0; v[i + 3] = a1 - b1;
    }
    for (int i = 0; i < 4; ++i) {
        float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    for (uint bit = 1u; bit <= 16u; bit <<= 1u) {
        bool lower = ((lane & bit) == 0u);
        for (int i = 0; i < 8; ++i) {
            float other = simd_shuffle_xor(v[i], ushort(bit));
            v[i] = lower ? (v[i] + other) : (other - v[i]);
        }
    }
    for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;
}

inline float absvq_dot8(device const uchar* cb_u8, uint idx, uint sgn, float sc64, thread const float x[8]) {
    uchar4 b0 = *(device const uchar4*)(cb_u8 + ulong(idx) * 8ul);
    uchar4 b1 = *(device const uchar4*)(cb_u8 + ulong(idx) * 8ul + 4ul);
    float sub = 0.0f;
    sub = fma(((sgn & 1u)   != 0u ? -float(b0.x) : float(b0.x)), x[0], sub);
    sub = fma(((sgn & 2u)   != 0u ? -float(b0.y) : float(b0.y)), x[1], sub);
    sub = fma(((sgn & 4u)   != 0u ? -float(b0.z) : float(b0.z)), x[2], sub);
    sub = fma(((sgn & 8u)   != 0u ? -float(b0.w) : float(b0.w)), x[3], sub);
    sub = fma(((sgn & 16u)  != 0u ? -float(b1.x) : float(b1.x)), x[4], sub);
    sub = fma(((sgn & 32u)  != 0u ? -float(b1.y) : float(b1.y)), x[5], sub);
    sub = fma(((sgn & 64u)  != 0u ? -float(b1.z) : float(b1.z)), x[6], sub);
    sub = fma(((sgn & 128u) != 0u ? -float(b1.w) : float(b1.w)), x[7], sub);
    return sub * sc64;
}

inline float absvq_dot4x2(device const uchar* cb4d_u8, uint idx0, uint idx1, uint sgn, float sc64, thread const float x[8]) {
    uchar4 b0 = *(device const uchar4*)(cb4d_u8 + ulong(idx0) * 4ul);
    uchar4 b1 = *(device const uchar4*)(cb4d_u8 + ulong(idx1) * 4ul);
    float sub = 0.0f;
    sub = fma(((sgn & 1u)   != 0u ? -float(b0.x) : float(b0.x)), x[0], sub);
    sub = fma(((sgn & 2u)   != 0u ? -float(b0.y) : float(b0.y)), x[1], sub);
    sub = fma(((sgn & 4u)   != 0u ? -float(b0.z) : float(b0.z)), x[2], sub);
    sub = fma(((sgn & 8u)   != 0u ? -float(b0.w) : float(b0.w)), x[3], sub);
    sub = fma(((sgn & 16u)  != 0u ? -float(b1.x) : float(b1.x)), x[4], sub);
    sub = fma(((sgn & 32u)  != 0u ? -float(b1.y) : float(b1.y)), x[5], sub);
    sub = fma(((sgn & 64u)  != 0u ? -float(b1.z) : float(b1.z)), x[6], sub);
    sub = fma(((sgn & 128u) != 0u ? -float(b1.w) : float(b1.w)), x[7], sub);
    return sub * sc64;
}

inline void absvq_decode8(device const uchar* cb_u8, uint idx, uint sgn, float sc64, thread float w[8]) {
    uchar4 b0 = *(device const uchar4*)(cb_u8 + ulong(idx) * 8ul);
    uchar4 b1 = *(device const uchar4*)(cb_u8 + ulong(idx) * 8ul + 4ul);
    w[0] = ((sgn & 1u) != 0u ? -float(b0.x) : float(b0.x)) * sc64;
    w[1] = ((sgn & 2u) != 0u ? -float(b0.y) : float(b0.y)) * sc64;
    w[2] = ((sgn & 4u) != 0u ? -float(b0.z) : float(b0.z)) * sc64;
    w[3] = ((sgn & 8u) != 0u ? -float(b0.w) : float(b0.w)) * sc64;
    w[4] = ((sgn & 16u) != 0u ? -float(b1.x) : float(b1.x)) * sc64;
    w[5] = ((sgn & 32u) != 0u ? -float(b1.y) : float(b1.y)) * sc64;
    w[6] = ((sgn & 64u) != 0u ? -float(b1.z) : float(b1.z)) * sc64;
    w[7] = ((sgn & 128u) != 0u ? -float(b1.w) : float(b1.w)) * sc64;
}

inline void absvq_decode4x2(device const uchar* cb4d_u8, uint idx0, uint idx1, uint sgn, float sc64, thread float w[8]) {
    uchar4 b0 = *(device const uchar4*)(cb4d_u8 + ulong(idx0) * 4ul);
    uchar4 b1 = *(device const uchar4*)(cb4d_u8 + ulong(idx1) * 4ul);
    w[0] = ((sgn & 1u) != 0u ? -float(b0.x) : float(b0.x)) * sc64;
    w[1] = ((sgn & 2u) != 0u ? -float(b0.y) : float(b0.y)) * sc64;
    w[2] = ((sgn & 4u) != 0u ? -float(b0.z) : float(b0.z)) * sc64;
    w[3] = ((sgn & 8u) != 0u ? -float(b0.w) : float(b0.w)) * sc64;
    w[4] = ((sgn & 16u) != 0u ? -float(b1.x) : float(b1.x)) * sc64;
    w[5] = ((sgn & 32u) != 0u ? -float(b1.y) : float(b1.y)) * sc64;
    w[6] = ((sgn & 64u) != 0u ? -float(b1.z) : float(b1.z)) * sc64;
    w[7] = ((sgn & 128u) != 0u ? -float(b1.w) : float(b1.w)) * sc64;
}

inline float absvq_dot4x2_tg(threadgroup const float4* s_cb, uint idx0, uint idx1, uint sgn, float sc, thread const float x[8]) {
    float4 c0 = s_cb[idx0];
    float4 c1 = s_cb[idx1];
    float sub = 0.0f;
    sub = fma(((sgn & 1u)   != 0u ? -c0.x : c0.x), x[0], sub);
    sub = fma(((sgn & 2u)   != 0u ? -c0.y : c0.y), x[1], sub);
    sub = fma(((sgn & 4u)   != 0u ? -c0.z : c0.z), x[2], sub);
    sub = fma(((sgn & 8u)   != 0u ? -c0.w : c0.w), x[3], sub);
    sub = fma(((sgn & 16u)  != 0u ? -c1.x : c1.x), x[4], sub);
    sub = fma(((sgn & 32u)  != 0u ? -c1.y : c1.y), x[5], sub);
    sub = fma(((sgn & 64u)  != 0u ? -c1.z : c1.z), x[6], sub);
    sub = fma(((sgn & 128u) != 0u ? -c1.w : c1.w), x[7], sub);
    return sub * sc;
}

inline void absvq_decode4x2_tg(threadgroup const float4* s_cb, uint idx0, uint idx1, uint sgn, float sc, thread float w[8]) {
    float4 c0 = s_cb[idx0];
    float4 c1 = s_cb[idx1];
    w[0] = ((sgn & 1u)   != 0u ? -c0.x : c0.x) * sc;
    w[1] = ((sgn & 2u)   != 0u ? -c0.y : c0.y) * sc;
    w[2] = ((sgn & 4u)   != 0u ? -c0.z : c0.z) * sc;
    w[3] = ((sgn & 8u)   != 0u ? -c0.w : c0.w) * sc;
    w[4] = ((sgn & 16u)  != 0u ? -c1.x : c1.x) * sc;
    w[5] = ((sgn & 32u)  != 0u ? -c1.y : c1.y) * sc;
    w[6] = ((sgn & 64u)  != 0u ? -c1.z : c1.z) * sc;
    w[7] = ((sgn & 128u) != 0u ? -c1.w : c1.w) * sc;
}

inline void absvq_decode8_tg(threadgroup const float4* s_cb, uint idx, uint sgn, float sc, thread float w[8]) {
    float4 c0 = s_cb[idx * 2u];
    float4 c1 = s_cb[idx * 2u + 1u];
    w[0] = ((sgn & 1u)   != 0u ? -c0.x : c0.x) * sc;
    w[1] = ((sgn & 2u)   != 0u ? -c0.y : c0.y) * sc;
    w[2] = ((sgn & 4u)   != 0u ? -c0.z : c0.z) * sc;
    w[3] = ((sgn & 8u)   != 0u ? -c0.w : c0.w) * sc;
    w[4] = ((sgn & 16u)  != 0u ? -c1.x : c1.x) * sc;
    w[5] = ((sgn & 32u)  != 0u ? -c1.y : c1.y) * sc;
    w[6] = ((sgn & 64u)  != 0u ? -c1.z : c1.z) * sc;
    w[7] = ((sgn & 128u) != 0u ? -c1.w : c1.w) * sc;
}

inline float dot8_f32(thread const float w[8], thread const float x[8]) {
    float s = fma(w[0], x[0], 0.0f);
    s = fma(w[1], x[1], s);
    s = fma(w[2], x[2], s);
    s = fma(w[3], x[3], s);
    s = fma(w[4], x[4], s);
    s = fma(w[5], x[5], s);
    s = fma(w[6], x[6], s);
    s = fma(w[7], x[7], s);
    return s;
}

} // namespace laminar_moe_metal
",
    );
}

/// Emits a [`MoeSpec`] as an Apple Silicon Metal compute kernel into `out`.
///
/// Returns the default threadgroup dispatch grid `[gx, gy, gz]`.
pub fn emit_moe_desc_metal(out: &mut String, sym: &str, spec: &MoeSpec) -> [u32; 3] {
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
        MoeOp::RouterTopK => emit_router_metal(out, sym, spec, &sig),
        MoeOp::ExpertW1Act => emit_expert_w1_metal(out, sym, spec, &sig),
        MoeOp::ExpertGateUp => {
            if full_params
                .iter()
                .any(|p| matches!(p, TileParam::Scalar { name, .. } if name == "inter"))
            {
                let _ = writeln!(
                    out,
                    "// Composable MoE IR (Qwen 4 CUDA-routed Gate+Up Metal ABI stub)\n\
                     kernel void {sym}(\n\
                         {sig}\n\
                     ) {{\n\
                         (void)tgid; (void)tid; (void)sg; (void)lane; (void)p;\n\
                     }}"
                );
                [1, 1, 1]
            } else if spec.batch_mode == MoeBatchMode::Csr {
                emit_expert_gate_up_csr_metal(out, sym, spec, &sig)
            } else {
                emit_expert_gate_up_metal(out, sym, spec, &sig)
            }
        }
        MoeOp::ExpertDownCombine => {
            if full_params
                .iter()
                .any(|p| matches!(p, TileParam::Buffer { name, .. } if name == "shared_out"))
            {
                let _ = writeln!(
                    out,
                    "// Composable MoE IR (Qwen 4 CUDA-routed Down+Combine Metal ABI stub)\n\
                     kernel void {sym}(\n\
                         {sig}\n\
                     ) {{\n\
                         (void)tgid; (void)tid; (void)sg; (void)lane; (void)p;\n\
                     }}"
                );
                [1, 1, 1]
            } else if spec.batch_mode == MoeBatchMode::Csr {
                emit_expert_w2_combine_csr_metal(out, sym, spec, &sig)
            } else {
                emit_expert_w2_combine_metal(out, sym, spec, &sig)
            }
        }
        MoeOp::ExpertGroup => {
            let _ = writeln!(
                out,
                "// Composable MoE IR (expert group Metal ABI stub)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     (void)tgid; (void)tid; (void)sg; (void)lane; (void)p;\n\
                 }}"
            );
            [1, 1, 1]
        }
        MoeOp::ExpertCsrGroup => emit_expert_csr_group_metal(out, sym, &sig),
    }
}

fn emit_router_metal(out: &mut String, sym: &str, spec: &MoeSpec, sig: &str) -> [u32; 3] {
    match spec.router_mode {
        MoeRouterMode::SigmoidBias | MoeRouterMode::Softmax | MoeRouterMode::GroupTopk => {
            unreachable!("lowered by BlockIr")
        }
        MoeRouterMode::Softmax256 => {
            let _ = writeln!(
                out,
                "// Composable MoE IR (softmax top-K router, 256 experts)\n\
                 kernel void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     int r = int(tgid.x);\n\
                     if (r >= p.rows) return;\n\
                     int n_exp = 256;\n\
                     threadgroup float tg_p[256];\n\
                     device const bfloat* rl = logits + ulong(r) * ulong(n_exp);\n\
                     for (int e = int(tid); e < n_exp; e += 256) tg_p[e] = float(rl[e]);\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     if (tid == 0u) {{\n\
                         float m = -INFINITY;\n\
                         for (int e = 0; e < n_exp; ++e) m = max(m, tg_p[e]);\n\
                         float total = 0.0f;\n\
                         for (int e = 0; e < n_exp; ++e) {{ tg_p[e] = exp(tg_p[e] - m); total += tg_p[e]; }}\n\
                         float inv_tot = (total > 0.0f) ? (1.0f / total) : 0.0f;\n\
                         for (int e = 0; e < n_exp; ++e) tg_p[e] *= inv_tot;\n\
                         int chosen[16];\n\
                         float ws[16];\n\
                         float w_sum = 0.0f;\n\
                         for (int k = 0; k < p.top_k; ++k) {{\n\
                             float bv = -2.0f;\n\
                             int bi = 0;\n\
                             for (int e = 0; e < n_exp; ++e) {{\n\
                                 if (tg_p[e] > bv) {{ bv = tg_p[e]; bi = e; }}\n\
                             }}\n\
                             chosen[k] = bi;\n\
                             ws[k] = bv;\n\
                             w_sum += bv;\n\
                             tg_p[bi] = -2.0f;\n\
                         }}\n\
                         float inv = (p.norm_topk != 0 && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;\n\
                         for (int k = 0; k < p.top_k; ++k) {{\n\
                             topk_ids[r * p.top_k + k] = chosen[k];\n\
                             topk_weights[r * p.top_k + k] = float(bfloat(ws[k] * inv));\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits exact Metal routed expert W1 kernels across MXFP4, NVFP4, BF16, and AbsVQ."
)]
fn emit_expert_w1_metal(out: &mut String, sym: &str, spec: &MoeSpec, sig: &str) -> [u32; 3] {
    let epilogue_store = match spec.activation {
        MoeActivation::ClampedRelu2 => {
            "expert_hidden[dst] = laminar_moe_metal::apply_clamped_relu2(acc, p.clamp_scale, p.inv_clamp_scale);"
        }
        MoeActivation::Relu2 => "expert_hidden[dst] = bfloat(::relu2_f32(acc));",
        MoeActivation::SwiGlu | MoeActivation::ClampedSwiGlu => {
            "expert_hidden[dst] = bfloat(::silu_f32(acc));"
        }
        MoeActivation::None => "expert_hidden[dst] = bfloat(acc);",
    };

    let inner = match spec.weight_enc {
        MoeWeightEnc::Mxfp4 => {
            r"    uint n_blocks = p.latent_dim >> 5;
    uint row_q_bytes = p.latent_dim >> 1;
    ulong expert_row = ulong(expert_id) * ulong(p.hidden_dim) + ulong(out_n);
    device const uchar* q_ptr = w1_q + expert_row * ulong(row_q_bytes);
    device const uchar* s_ptr = w1_s + expert_row * ulong(n_blocks);
    device const bfloat* x_ptr = latent_in + ulong(row) * ulong(p.latent_dim);
    uint lane_blk = lane >> 3;
    uint lane_in_blk = (lane & 7u) * 2u;
    uint lane_x_off = (lane & 7u) * 4u;
    float acc = 0.0f;
    for (uint b0 = 0; b0 < n_blocks; b0 += 4u) {
        uint b = b0 + lane_blk;
        if (b < n_blocks) {
            float sc = laminar_moe_metal::e8m0_to_float(s_ptr[b]);
            uint q_off = b * 16u + lane_in_blk;
            uchar byte0 = q_ptr[q_off];
            uchar byte1 = q_ptr[q_off + 1u];
            bfloat4 xv = *(device const bfloat4*)(x_ptr + b * 32u + lane_x_off);
            float sub = fma(laminar_metal::E2M1_LUT[byte0 & 0xFu], float(xv.x),
                        fma(laminar_metal::E2M1_LUT[byte0 >> 4],   float(xv.y),
                        fma(laminar_metal::E2M1_LUT[byte1 & 0xFu], float(xv.z),
                            laminar_metal::E2M1_LUT[byte1 >> 4]  * float(xv.w))));
            acc = fma(sub, sc, acc);
        }
    }
    acc = simd_sum(acc);"
        }
        MoeWeightEnc::Nvfp4 | MoeWeightEnc::Nvfp4Pe => {
            r"    uint n_blocks16 = p.latent_dim >> 4u;
    uint row_q_bytes = p.latent_dim >> 1u;
    ulong expert_row = ulong(expert_id) * ulong(p.hidden_dim) + ulong(out_n);
    device const uchar* q_ptr = w1_q + expert_row * ulong(row_q_bytes);
    device const uchar* s_ptr = w1_s + expert_row * ulong(n_blocks16);
    device const bfloat* x_ptr = latent_in + ulong(row) * ulong(p.latent_dim);
    uint lane_blk = lane >> 2u;
    uint lane_sub = (lane & 3u) * 2u;
    uint lane_x = (lane & 3u) * 4u;
    float acc = 0.0f;
    for (uint b0 = 0u; b0 < n_blocks16; b0 += 8u) {
        uint b = b0 + lane_blk;
        if (b < n_blocks16) {
            float sc = ::e4m3_to_f32(s_ptr[b]);
            uchar b_lo = q_ptr[b * 8u + lane_sub];
            uchar b_hi = q_ptr[b * 8u + lane_sub + 1u];
            bfloat4 xv = *(device const bfloat4*)(x_ptr + b * 16u + lane_x);
            float sub = fma(laminar_metal::E2M1_LUT[b_lo & 0xFu], float(xv.x),
                        fma(laminar_metal::E2M1_LUT[b_lo >> 4u],  float(xv.y),
                        fma(laminar_metal::E2M1_LUT[b_hi & 0xFu], float(xv.z),
                            laminar_metal::E2M1_LUT[b_hi >> 4u] * float(xv.w))));
            acc = fma(sub, sc, acc);
        }
    }
    acc = simd_sum(acc) * p.global_scale;"
        }
        MoeWeightEnc::AbsVq256 => {
            r"    uint row_codes = p.latent_dim >> 3u;
    uint row_scales = p.latent_dim >> p.group_shift;
    ulong expert_row = ulong(expert_id) * ulong(p.hidden_dim) + ulong(out_n);
    device const ushort* q_ptr = w1_q + expert_row * ulong(row_codes);
    device const half* s_ptr = w1_s + expert_row * ulong(row_scales);
    device const bfloat* x_ptr = latent_in + ulong(row) * ulong(p.latent_dim);
    float acc = 0.0f;
    for (uint c0 = 0u; c0 < p.latent_dim; c0 += 256u) {
        bfloat4 x0 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u);
        bfloat4 x1 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u + 4u);
        float x[8] = { float(x0.x), float(x0.y), float(x0.z), float(x0.w), float(x1.x), float(x1.y), float(x1.z), float(x1.w) };
        laminar_moe_metal::fwht256_simd(x, lane);
        ushort code = q_ptr[(c0 >> 3u) + lane];
        uint idx = uint(code & 0xffu);
        uint sgn = uint(code >> 8u);
        uint s_idx = (c0 + lane * 8u) >> p.group_shift;
        float sc64 = float(s_ptr[s_idx]) * 0.015625f;
        acc += laminar_moe_metal::absvq_dot8(cb_u8, idx, sgn, sc64, x);
    }
    acc = simd_sum(acc);"
        }
        MoeWeightEnc::AbsVq4096 => {
            r"    uint n_chunks = p.latent_dim >> 8u;
    uint row_bytes = n_chunks * 80u;
    uint row_scales = p.latent_dim >> p.group_shift;
    ulong expert_row = ulong(expert_id) * ulong(p.hidden_dim) + ulong(out_n);
    device const uchar* q_ptr = w1_q + expert_row * ulong(row_bytes);
    device const half* s_ptr = w1_s + expert_row * ulong(row_scales);
    device const bfloat* x_ptr = latent_in + ulong(row) * ulong(p.latent_dim);
    uint pair_off = (lane >> 1u) * 3u;
    bool odd_lane = (lane & 1u) != 0u;
    float acc = 0.0f;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        bfloat4 x0 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u);
        bfloat4 x1 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u + 4u);
        float x[8] = { float(x0.x), float(x0.y), float(x0.z), float(x0.w), float(x1.x), float(x1.y), float(x1.z), float(x1.w) };
        laminar_moe_metal::fwht256_simd(x, lane);
        device const uchar* ch_q = q_ptr + ulong(ch) * 80ul;
        uint idx = odd_lane
            ? ((uint(ch_q[pair_off + 1u]) >> 4u) | (uint(ch_q[pair_off + 2u]) << 4u))
            : (uint(ch_q[pair_off]) | ((uint(ch_q[pair_off + 1u]) & 0x0fu) << 8u));
        uint sgn = uint(ch_q[48u + lane]);
        uint s_idx = (c0 + lane * 8u) >> p.group_shift;
        float sc64 = float(s_ptr[s_idx]) * 0.015625f;
        acc += laminar_moe_metal::absvq_dot8(cb_u8, idx, sgn, sc64, x);
    }
    acc = simd_sum(acc);"
        }
        MoeWeightEnc::AbsVq4d256 => {
            r"    uint n_chunks = p.latent_dim >> 8u;
    uint row_bytes = n_chunks * 96u;
    uint row_scales = p.latent_dim >> p.group_shift;
    ulong expert_row = ulong(expert_id) * ulong(p.hidden_dim) + ulong(out_n);
    device const uchar* q_ptr = w1_q + expert_row * ulong(row_bytes);
    device const half* s_ptr = w1_s + expert_row * ulong(row_scales);
    device const bfloat* x_ptr = latent_in + ulong(row) * ulong(p.latent_dim);
    float acc = 0.0f;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        bfloat4 x0 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u);
        bfloat4 x1 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u + 4u);
        float x[8] = { float(x0.x), float(x0.y), float(x0.z), float(x0.w), float(x1.x), float(x1.y), float(x1.z), float(x1.w) };
        laminar_moe_metal::fwht256_simd(x, lane);
        device const uchar* ch_q = q_ptr + ulong(ch) * 96ul;
        uint idxs = uint(*(device const ushort*)(ch_q + lane * 2u));
        uint idx0 = idxs & 0xffu;
        uint idx1 = idxs >> 8u;
        uint sgn = uint(ch_q[64u + lane]);
        uint s_idx = (c0 + lane * 8u) >> p.group_shift;
        float sc64 = float(s_ptr[s_idx]) * 0.015625f;
        acc += laminar_moe_metal::absvq_dot4x2(cb_u8, idx0, idx1, sgn, sc64, x);
    }
    acc = simd_sum(acc);"
        }
        MoeWeightEnc::AbsVq8d256 => {
            r"    uint n_chunks = p.latent_dim >> 8u;
    uint row_bytes = n_chunks * 64u;
    uint row_scales = p.latent_dim >> p.group_shift;
    ulong expert_row = ulong(expert_id) * ulong(p.hidden_dim) + ulong(out_n);
    device const uchar* q_ptr = w1_q + expert_row * ulong(row_bytes);
    device const half* s_ptr = w1_s + expert_row * ulong(row_scales);
    device const bfloat* x_ptr = latent_in + ulong(row) * ulong(p.latent_dim);
    float acc = 0.0f;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        bfloat4 x0 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u);
        bfloat4 x1 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u + 4u);
        float x[8] = { float(x0.x), float(x0.y), float(x0.z), float(x0.w), float(x1.x), float(x1.y), float(x1.z), float(x1.w) };
        laminar_moe_metal::fwht256_simd(x, lane);
        device const uchar* ch_q = q_ptr + ulong(ch) * 64ul;
        ushort code = *(device const ushort*)(ch_q + lane * 2u);
        uint idx = uint(code & 0xffu);
        uint sgn = uint(code >> 8u);
        uint s_idx = (c0 + lane * 8u) >> p.group_shift;
        float sc64 = float(s_ptr[s_idx]) * 0.015625f;
        acc += laminar_moe_metal::absvq_dot8(cb_u8, idx, sgn, sc64, x);
    }
    acc = simd_sum(acc);"
        }
        MoeWeightEnc::AbsVq8d16 => {
            r"    uint n_chunks = p.latent_dim >> 8u;
    uint row_bytes = n_chunks * 48u;
    uint row_scales = p.latent_dim >> p.group_shift;
    ulong expert_row = ulong(expert_id) * ulong(p.hidden_dim) + ulong(out_n);
    device const uchar* q_ptr = w1_q + expert_row * ulong(row_bytes);
    device const half* s_ptr = w1_s + expert_row * ulong(row_scales);
    device const bfloat* x_ptr = latent_in + ulong(row) * ulong(p.latent_dim);
    float acc = 0.0f;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        bfloat4 x0 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u);
        bfloat4 x1 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u + 4u);
        float x[8] = { float(x0.x), float(x0.y), float(x0.z), float(x0.w), float(x1.x), float(x1.y), float(x1.z), float(x1.w) };
        laminar_moe_metal::fwht256_simd(x, lane);
        device const uchar* ch_q = q_ptr + ulong(ch) * 48ul;
        uchar nib_b = ch_q[lane >> 1u];
        uint idx = ((lane & 1u) != 0u) ? uint(nib_b >> 4u) : uint(nib_b & 0x0fu);
        uint sgn = uint(ch_q[16u + lane]);
        uint s_idx = (c0 + lane * 8u) >> p.group_shift;
        float sc64 = float(s_ptr[s_idx]) * 0.015625f;
        acc += laminar_moe_metal::absvq_dot8(cb_u8, idx, sgn, sc64, x);
    }
    acc = simd_sum(acc);"
        }
        MoeWeightEnc::Bf16
        | MoeWeightEnc::Fp8E4m3
        | MoeWeightEnc::Fp8B128
        | MoeWeightEnc::Mxfp8
        | MoeWeightEnc::Int8 => {
            r"    ulong expert_row = ulong(expert_id) * ulong(p.hidden_dim) + ulong(out_n);
    device const bfloat* w_ptr = w1 + expert_row * ulong(p.latent_dim);
    device const bfloat* x_ptr = latent_in + ulong(row) * ulong(p.latent_dim);
    float acc = 0.0f;
    for (uint c = lane; c < p.latent_dim; c += 32u) acc = fma(float(w_ptr[c]), float(x_ptr[c]), acc);
    acc = simd_sum(acc);"
        }
    };

    let _ = writeln!(
        out,
        "// Composable MoE IR (routed expert W1 + activation, weight = {})\n\
         kernel void {sym}(\n\
             {sig}\n\
         ) {{\n\
             uint sg_id = sg;\n\
             uint out_n = tgid.x * 4u + sg_id;\n\
             uint slot = tgid.y;\n\
             uint row = tgid.z;\n\
             if (out_n >= p.hidden_dim || slot >= p.topk || row >= p.num_tokens) return;\n\
             uint expert_id = topk_ids[ulong(row) * ulong(p.topk) + ulong(slot)];\n\
         {inner}\n\
             if (lane == 0u) {{\n\
                 ulong dst = (ulong(row) * ulong(p.topk) + ulong(slot)) * ulong(p.hidden_dim) + ulong(out_n);\n\
                 {epilogue_store}\n\
             }}\n\
         }}",
        spec.weight_enc.keyword()
    );
    [
        u32::try_from(spec.intermediate_dim.div_ceil(4))
            .unwrap_or(1)
            .max(1),
        u32::try_from(spec.top_k).unwrap_or(1).max(1),
        1,
    ]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits exact Metal routed expert Gate+Up+SwiGLU across NVFP4, NVFP4-PE, MXFP4, AbsVQ-4D-256, and BF16."
)]
fn emit_expert_gate_up_metal(out: &mut String, sym: &str, spec: &MoeSpec, sig: &str) -> [u32; 3] {
    let body = match spec.weight_enc {
        MoeWeightEnc::Nvfp4 => {
            r"    uint n_blocks16 = p.hidden_dim >> 4u;
    uint row_q_bytes = p.hidden_dim >> 1u;
    ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);
    device const uchar* gq = w_gate_q + expert_row * ulong(row_q_bytes);
    device const uchar* gs = w_gate_s + expert_row * ulong(n_blocks16);
    device const uchar* uq = w_up_q + expert_row * ulong(row_q_bytes);
    device const uchar* us = w_up_s + expert_row * ulong(n_blocks16);
    device const bfloat* x_ptr = x + ulong(row) * ulong(p.hidden_dim);
    uint lane_blk = lane >> 2u;
    uint lane_sub = (lane & 3u) * 2u;
    uint lane_x = (lane & 3u) * 4u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint b0 = 0u; b0 < n_blocks16; b0 += 8u) {
        uint b = b0 + lane_blk;
        if (b < n_blocks16) {
            bfloat4 xv = *(device const bfloat4*)(x_ptr + b * 16u + lane_x);
            uchar g0 = gq[b * 8u + lane_sub], g1 = gq[b * 8u + lane_sub + 1u];
            float sg_v = ::e4m3_to_f32(gs[b]);
            float dg = fma(laminar_metal::E2M1_LUT[g0 & 0xFu], float(xv.x),
                       fma(laminar_metal::E2M1_LUT[g0 >> 4u],  float(xv.y),
                       fma(laminar_metal::E2M1_LUT[g1 & 0xFu], float(xv.z),
                           laminar_metal::E2M1_LUT[g1 >> 4u] * float(xv.w))));
            acc_g = fma(dg, sg_v, acc_g);
            uchar u0 = uq[b * 8u + lane_sub], u1 = uq[b * 8u + lane_sub + 1u];
            float su_v = ::e4m3_to_f32(us[b]);
            float du = fma(laminar_metal::E2M1_LUT[u0 & 0xFu], float(xv.x),
                       fma(laminar_metal::E2M1_LUT[u0 >> 4u],  float(xv.y),
                       fma(laminar_metal::E2M1_LUT[u1 & 0xFu], float(xv.z),
                           laminar_metal::E2M1_LUT[u1 >> 4u] * float(xv.w))));
            acc_u = fma(du, su_v, acc_u);
        }
    }
    acc_g = simd_sum(acc_g) * p.gs2_gate;
    acc_u = simd_sum(acc_u) * p.gs2_up;"
        }
        MoeWeightEnc::Nvfp4Pe => {
            r"    uint n_blocks16 = p.hidden_dim >> 4u;
    uint row_q_bytes = p.hidden_dim >> 1u;
    ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);
    device const uchar* gq = w_gate_q + expert_row * ulong(row_q_bytes);
    device const uchar* gs = w_gate_s + expert_row * ulong(n_blocks16);
    device const uchar* uq = w_up_q + expert_row * ulong(row_q_bytes);
    device const uchar* us = w_up_s + expert_row * ulong(n_blocks16);
    device const bfloat* x_ptr = x + ulong(row) * ulong(p.hidden_dim);
    uint lane_blk = lane >> 2u;
    uint lane_sub = (lane & 3u) * 2u;
    uint lane_x = (lane & 3u) * 4u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint b0 = 0u; b0 < n_blocks16; b0 += 8u) {
        uint b = b0 + lane_blk;
        if (b < n_blocks16) {
            bfloat4 xv = *(device const bfloat4*)(x_ptr + b * 16u + lane_x);
            uchar g0 = gq[b * 8u + lane_sub], g1 = gq[b * 8u + lane_sub + 1u];
            float sg_v = ::e4m3_to_f32(gs[b]);
            float dg = fma(laminar_metal::E2M1_LUT[g0 & 0xFu], float(xv.x),
                       fma(laminar_metal::E2M1_LUT[g0 >> 4u],  float(xv.y),
                       fma(laminar_metal::E2M1_LUT[g1 & 0xFu], float(xv.z),
                           laminar_metal::E2M1_LUT[g1 >> 4u] * float(xv.w))));
            acc_g = fma(dg, sg_v, acc_g);
            uchar u0 = uq[b * 8u + lane_sub], u1 = uq[b * 8u + lane_sub + 1u];
            float su_v = ::e4m3_to_f32(us[b]);
            float du = fma(laminar_metal::E2M1_LUT[u0 & 0xFu], float(xv.x),
                       fma(laminar_metal::E2M1_LUT[u0 >> 4u],  float(xv.y),
                       fma(laminar_metal::E2M1_LUT[u1 & 0xFu], float(xv.z),
                           laminar_metal::E2M1_LUT[u1 >> 4u] * float(xv.w))));
            acc_u = fma(du, su_v, acc_u);
        }
    }
    acc_g = simd_sum(acc_g) * w_gate_gs2[expert_id];
    acc_u = simd_sum(acc_u) * w_up_gs2[expert_id];"
        }
        MoeWeightEnc::Mxfp4 => {
            r"    uint n_blocks = p.hidden_dim >> 5u;
    uint row_q_bytes = p.hidden_dim >> 1u;
    ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);
    device const uchar* gq = w_gate_q + expert_row * ulong(row_q_bytes);
    device const uchar* gs = w_gate_s + expert_row * ulong(n_blocks);
    device const uchar* uq = w_up_q + expert_row * ulong(row_q_bytes);
    device const uchar* us = w_up_s + expert_row * ulong(n_blocks);
    device const bfloat* x_ptr = x + ulong(row) * ulong(p.hidden_dim);
    uint lane_blk = lane >> 3u;
    uint lane_in_blk = (lane & 7u) * 2u;
    uint lane_x_off = (lane & 7u) * 4u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint b0 = 0u; b0 < n_blocks; b0 += 4u) {
        uint b = b0 + lane_blk;
        if (b < n_blocks) {
            uint q_off = b * 16u + lane_in_blk;
            bfloat4 xv = *(device const bfloat4*)(x_ptr + b * 32u + lane_x_off);
            float scg = laminar_moe_metal::e8m0_to_float(gs[b]);
            uchar g0 = gq[q_off], g1 = gq[q_off + 1u];
            float dg = fma(laminar_metal::E2M1_LUT[g0 & 0xFu], float(xv.x),
                       fma(laminar_metal::E2M1_LUT[g0 >> 4u],  float(xv.y),
                       fma(laminar_metal::E2M1_LUT[g1 & 0xFu], float(xv.z),
                           laminar_metal::E2M1_LUT[g1 >> 4u] * float(xv.w))));
            acc_g = fma(dg, scg, acc_g);
            float scu = laminar_moe_metal::e8m0_to_float(us[b]);
            uchar u0 = uq[q_off], u1 = uq[q_off + 1u];
            float du = fma(laminar_metal::E2M1_LUT[u0 & 0xFu], float(xv.x),
                       fma(laminar_metal::E2M1_LUT[u0 >> 4u],  float(xv.y),
                       fma(laminar_metal::E2M1_LUT[u1 & 0xFu], float(xv.z),
                           laminar_metal::E2M1_LUT[u1 >> 4u] * float(xv.w))));
            acc_u = fma(du, scu, acc_u);
        }
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);"
        }
        MoeWeightEnc::AbsVq4d256 => {
            r"    uint n_chunks = p.hidden_dim >> 8u;
    uint row_bytes = n_chunks * 96u;
    uint row_scales = p.hidden_dim >> p.group_shift;
    ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);
    device const uchar* gq_ptr = w_gate_q + expert_row * ulong(row_bytes);
    device const half* gs_ptr = w_gate_s + expert_row * ulong(row_scales);
    device const uchar* uq_ptr = w_up_q + expert_row * ulong(row_bytes);
    device const half* us_ptr = w_up_s + expert_row * ulong(row_scales);
    device const bfloat* x_ptr = x + ulong(row) * ulong(p.hidden_dim);
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        bfloat4 x0 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u);
        bfloat4 x1 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u + 4u);
        float rx[8] = { float(x0.x), float(x0.y), float(x0.z), float(x0.w), float(x1.x), float(x1.y), float(x1.z), float(x1.w) };
        laminar_moe_metal::fwht256_simd(rx, lane);
        uint s_idx = (c0 + lane * 8u) >> p.group_shift;
        device const uchar* g_ch = gq_ptr + ulong(ch) * 96ul;
        uint g_idxs = uint(*(device const ushort*)(g_ch + lane * 2u));
        float g_sc = float(gs_ptr[s_idx]) * 0.015625f;
        acc_g += laminar_moe_metal::absvq_dot4x2(cb_u8, g_idxs & 0xffu, g_idxs >> 8u, uint(g_ch[64u + lane]), g_sc, rx);
        device const uchar* u_ch = uq_ptr + ulong(ch) * 96ul;
        uint u_idxs = uint(*(device const ushort*)(u_ch + lane * 2u));
        float u_sc = float(us_ptr[s_idx]) * 0.015625f;
        acc_u += laminar_moe_metal::absvq_dot4x2(cb_u8, u_idxs & 0xffu, u_idxs >> 8u, uint(u_ch[64u + lane]), u_sc, rx);
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);"
        }
        MoeWeightEnc::AbsVq8d256 => {
            r"    uint n_chunks = p.hidden_dim >> 8u;
    uint row_bytes = n_chunks * 64u;
    uint row_scales = p.hidden_dim >> p.group_shift;
    ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);
    device const uchar* gq_ptr = w_gate_q + expert_row * ulong(row_bytes);
    device const half* gs_ptr = w_gate_s + expert_row * ulong(row_scales);
    device const uchar* uq_ptr = w_up_q + expert_row * ulong(row_bytes);
    device const half* us_ptr = w_up_s + expert_row * ulong(row_scales);
    device const bfloat* x_ptr = x + ulong(row) * ulong(p.hidden_dim);
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        bfloat4 x0 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u);
        bfloat4 x1 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u + 4u);
        float rx[8] = { float(x0.x), float(x0.y), float(x0.z), float(x0.w), float(x1.x), float(x1.y), float(x1.z), float(x1.w) };
        laminar_moe_metal::fwht256_simd(rx, lane);
        uint s_idx = (c0 + lane * 8u) >> p.group_shift;
        device const uchar* g_ch = gq_ptr + ulong(ch) * 64ul;
        ushort g_cd = *(device const ushort*)(g_ch + lane * 2u);
        float g_sc = float(gs_ptr[s_idx]) * 0.015625f;
        acc_g += laminar_moe_metal::absvq_dot8(cb_u8, uint(g_cd & 0xffu), uint(g_cd >> 8u), g_sc, rx);
        device const uchar* u_ch = uq_ptr + ulong(ch) * 64ul;
        ushort u_cd = *(device const ushort*)(u_ch + lane * 2u);
        float u_sc = float(us_ptr[s_idx]) * 0.015625f;
        acc_u += laminar_moe_metal::absvq_dot8(cb_u8, uint(u_cd & 0xffu), uint(u_cd >> 8u), u_sc, rx);
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);"
        }
        MoeWeightEnc::AbsVq8d16 => {
            r"    uint n_chunks = p.hidden_dim >> 8u;
    uint row_bytes = n_chunks * 48u;
    uint row_scales = p.hidden_dim >> p.group_shift;
    ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);
    device const uchar* gq_ptr = w_gate_q + expert_row * ulong(row_bytes);
    device const half* gs_ptr = w_gate_s + expert_row * ulong(row_scales);
    device const uchar* uq_ptr = w_up_q + expert_row * ulong(row_bytes);
    device const half* us_ptr = w_up_s + expert_row * ulong(row_scales);
    device const bfloat* x_ptr = x + ulong(row) * ulong(p.hidden_dim);
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        bfloat4 x0 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u);
        bfloat4 x1 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u + 4u);
        float rx[8] = { float(x0.x), float(x0.y), float(x0.z), float(x0.w), float(x1.x), float(x1.y), float(x1.z), float(x1.w) };
        laminar_moe_metal::fwht256_simd(rx, lane);
        uint s_idx = (c0 + lane * 8u) >> p.group_shift;
        device const uchar* g_ch = gq_ptr + ulong(ch) * 48ul;
        uchar g_nb = g_ch[lane >> 1u];
        uint g_idx = ((lane & 1u) != 0u) ? uint(g_nb >> 4u) : uint(g_nb & 0x0fu);
        float g_sc = float(gs_ptr[s_idx]) * 0.015625f;
        acc_g += laminar_moe_metal::absvq_dot8(cb_u8, g_idx, uint(g_ch[16u + lane]), g_sc, rx);
        device const uchar* u_ch = uq_ptr + ulong(ch) * 48ul;
        uchar u_nb = u_ch[lane >> 1u];
        uint u_idx = ((lane & 1u) != 0u) ? uint(u_nb >> 4u) : uint(u_nb & 0x0fu);
        float u_sc = float(us_ptr[s_idx]) * 0.015625f;
        acc_u += laminar_moe_metal::absvq_dot8(cb_u8, u_idx, uint(u_ch[16u + lane]), u_sc, rx);
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);"
        }
        MoeWeightEnc::AbsVq4096 => {
            r"    uint n_chunks = p.hidden_dim >> 8u;
    uint row_bytes = n_chunks * 80u;
    uint row_scales = p.hidden_dim >> p.group_shift;
    uint pair_off = (lane >> 1u) * 3u;
    bool odd_lane = (lane & 1u) != 0u;
    ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);
    device const uchar* gq_ptr = w_gate_q + expert_row * ulong(row_bytes);
    device const half* gs_ptr = w_gate_s + expert_row * ulong(row_scales);
    device const uchar* uq_ptr = w_up_q + expert_row * ulong(row_bytes);
    device const half* us_ptr = w_up_s + expert_row * ulong(row_scales);
    device const bfloat* x_ptr = x + ulong(row) * ulong(p.hidden_dim);
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        bfloat4 x0 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u);
        bfloat4 x1 = *(device const bfloat4*)(x_ptr + c0 + lane * 8u + 4u);
        float rx[8] = { float(x0.x), float(x0.y), float(x0.z), float(x0.w), float(x1.x), float(x1.y), float(x1.z), float(x1.w) };
        laminar_moe_metal::fwht256_simd(rx, lane);
        uint s_idx = (c0 + lane * 8u) >> p.group_shift;
        device const uchar* g_ch = gq_ptr + ulong(ch) * 80ul;
        uint g_idx = odd_lane
            ? ((uint(g_ch[pair_off + 1u]) >> 4u) | (uint(g_ch[pair_off + 2u]) << 4u))
            : (uint(g_ch[pair_off]) | ((uint(g_ch[pair_off + 1u]) & 0x0fu) << 8u));
        float g_sc = float(gs_ptr[s_idx]) * 0.015625f;
        acc_g += laminar_moe_metal::absvq_dot8(cb_u8, g_idx, uint(g_ch[48u + lane]), g_sc, rx);
        device const uchar* u_ch = uq_ptr + ulong(ch) * 80ul;
        uint u_idx = odd_lane
            ? ((uint(u_ch[pair_off + 1u]) >> 4u) | (uint(u_ch[pair_off + 2u]) << 4u))
            : (uint(u_ch[pair_off]) | ((uint(u_ch[pair_off + 1u]) & 0x0fu) << 8u));
        float u_sc = float(us_ptr[s_idx]) * 0.015625f;
        acc_u += laminar_moe_metal::absvq_dot8(cb_u8, u_idx, uint(u_ch[48u + lane]), u_sc, rx);
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);"
        }
        _ => {
            r"    ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);
    device const bfloat* wg = w_gate + expert_row * ulong(p.hidden_dim);
    device const bfloat* wu = w_up + expert_row * ulong(p.hidden_dim);
    device const bfloat* x_ptr = x + ulong(row) * ulong(p.hidden_dim);
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint c = lane; c < p.hidden_dim; c += 32u) {
        float xv = float(x_ptr[c]);
        acc_g = fma(float(wg[c]), xv, acc_g);
        acc_u = fma(float(wu[c]), xv, acc_u);
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);"
        }
    };
    let act_store = if spec.activation == MoeActivation::ClampedSwiGlu {
        "if (p.swiglu_limit > 0.0f) { acc_g = min(acc_g, p.swiglu_limit); acc_u = clamp(acc_u, -p.swiglu_limit, p.swiglu_limit); }\n\
                 expert_hidden[dst] = bfloat(::silu_f32(acc_g) * acc_u);"
    } else {
        "expert_hidden[dst] = bfloat(::silu_f32(acc_g) * acc_u);"
    };
    let _ = writeln!(
        out,
        "// Composable MoE IR (routed expert fused Gate+Up+SwiGLU, weight = {})\n\
         kernel void {sym}(\n\
             {sig}\n\
         ) {{\n\
             uint out_n = tgid.x * 4u + sg;\n\
             uint slot = tgid.y;\n\
             uint row = tgid.z;\n\
             if (out_n >= p.inter_dim || slot >= p.topk || row >= p.num_tokens) return;\n\
             uint expert_id = topk_ids[ulong(row) * ulong(p.topk) + ulong(slot)];\n\
         {body}\n\
             if (lane == 0u) {{\n\
                 ulong dst = (ulong(row) * ulong(p.topk) + ulong(slot)) * ulong(p.inter_dim) + ulong(out_n);\n\
                 {act_store}\n\
             }}\n\
         }}",
        spec.weight_enc.keyword()
    );
    [
        u32::try_from(spec.intermediate_dim.div_ceil(4))
            .unwrap_or(1)
            .max(1),
        u32::try_from(spec.top_k).unwrap_or(1).max(1),
        1,
    ]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits exact Metal routed expert W2 + weighted combine kernels across MXFP4, NVFP4, BF16, and AbsVQ."
)]
fn emit_expert_w2_combine_metal(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
) -> [u32; 3] {
    let body = match spec.weight_enc {
        MoeWeightEnc::Mxfp4 => {
            r"    uint n_blocks = p.hidden_dim >> 5;
    uint row_q_bytes = p.hidden_dim >> 1;
    uint lane_blk = lane >> 3;
    uint lane_in_blk = (lane & 7u) * 2u;
    uint lane_x_off = (lane & 7u) * 4u;
    float total = 0.0f;
    for (uint slot = 0; slot < p.topk; ++slot) {
        uint expert_id = topk_ids[ulong(row) * ulong(p.topk) + ulong(slot)];
        float weight = topk_weights[ulong(row) * ulong(p.topk) + ulong(slot)];
        ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);
        device const uchar* q_ptr = w2_q + expert_row * ulong(row_q_bytes);
        device const uchar* s_ptr = w2_s + expert_row * ulong(n_blocks);
        device const bfloat* h_ptr = expert_hidden + (ulong(row) * ulong(p.topk) + ulong(slot)) * ulong(p.hidden_dim);
        float acc = 0.0f;
        for (uint b0 = 0; b0 < n_blocks; b0 += 4u) {
            uint b = b0 + lane_blk;
            if (b < n_blocks) {
                float sc = laminar_moe_metal::e8m0_to_float(s_ptr[b]);
                uint q_off = b * 16u + lane_in_blk;
                uchar byte0 = q_ptr[q_off];
                uchar byte1 = q_ptr[q_off + 1u];
                bfloat4 hv = *(device const bfloat4*)(h_ptr + b * 32u + lane_x_off);
                float sub = fma(laminar_metal::E2M1_LUT[byte0 & 0xFu], float(hv.x),
                            fma(laminar_metal::E2M1_LUT[byte0 >> 4],   float(hv.y),
                            fma(laminar_metal::E2M1_LUT[byte1 & 0xFu], float(hv.z),
                                laminar_metal::E2M1_LUT[byte1 >> 4]  * float(hv.w))));
                acc = fma(sub, sc, acc);
            }
        }
        total = fma(acc, weight, total);
    }"
        }
        MoeWeightEnc::Nvfp4 => {
            r"    uint n_blocks16 = p.hidden_dim >> 4u;
    uint row_q_bytes = p.hidden_dim >> 1u;
    uint lane_blk = lane >> 2u;
    uint lane_sub = (lane & 3u) * 2u;
    uint lane_x = (lane & 3u) * 4u;
    float total = 0.0f;
    for (uint slot = 0u; slot < p.topk; ++slot) {
        ulong slot_idx = ulong(row) * ulong(p.topk) + ulong(slot);
        uint expert_id = topk_ids[slot_idx];
        float weight = topk_weights[slot_idx] * p.global_scale;
        ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);
        device const uchar* q_ptr = w2_q + expert_row * ulong(row_q_bytes);
        device const uchar* s_ptr = w2_s + expert_row * ulong(n_blocks16);
        device const bfloat* h_ptr = expert_hidden + slot_idx * ulong(p.hidden_dim);
        float acc = 0.0f;
        for (uint b0 = 0u; b0 < n_blocks16; b0 += 8u) {
            uint b = b0 + lane_blk;
            if (b < n_blocks16) {
                float sc = ::e4m3_to_f32(s_ptr[b]);
                uchar b_lo = q_ptr[b * 8u + lane_sub];
                uchar b_hi = q_ptr[b * 8u + lane_sub + 1u];
                bfloat4 hv = *(device const bfloat4*)(h_ptr + b * 16u + lane_x);
                float sub = fma(laminar_metal::E2M1_LUT[b_lo & 0xFu], float(hv.x),
                            fma(laminar_metal::E2M1_LUT[b_lo >> 4u],  float(hv.y),
                            fma(laminar_metal::E2M1_LUT[b_hi & 0xFu], float(hv.z),
                                laminar_metal::E2M1_LUT[b_hi >> 4u] * float(hv.w))));
                acc = fma(sub, sc, acc);
            }
        }
        total = fma(acc, weight, total);
    }"
        }
        MoeWeightEnc::Nvfp4Pe => {
            r"    uint n_blocks16 = p.hidden_dim >> 4u;
    uint row_q_bytes = p.hidden_dim >> 1u;
    uint lane_blk = lane >> 2u;
    uint lane_sub = (lane & 3u) * 2u;
    uint lane_x = (lane & 3u) * 4u;
    float total = 0.0f;
    for (uint slot = 0u; slot < p.topk; ++slot) {
        ulong slot_idx = ulong(row) * ulong(p.topk) + ulong(slot);
        uint expert_id = topk_ids[slot_idx];
        float weight = topk_weights[slot_idx] * w_gs2[expert_id];
        ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);
        device const uchar* q_ptr = w2_q + expert_row * ulong(row_q_bytes);
        device const uchar* s_ptr = w2_s + expert_row * ulong(n_blocks16);
        device const bfloat* h_ptr = expert_hidden + slot_idx * ulong(p.hidden_dim);
        float acc = 0.0f;
        for (uint b0 = 0u; b0 < n_blocks16; b0 += 8u) {
            uint b = b0 + lane_blk;
            if (b < n_blocks16) {
                float sc = ::e4m3_to_f32(s_ptr[b]);
                uchar b_lo = q_ptr[b * 8u + lane_sub];
                uchar b_hi = q_ptr[b * 8u + lane_sub + 1u];
                bfloat4 hv = *(device const bfloat4*)(h_ptr + b * 16u + lane_x);
                float sub = fma(laminar_metal::E2M1_LUT[b_lo & 0xFu], float(hv.x),
                            fma(laminar_metal::E2M1_LUT[b_lo >> 4u],  float(hv.y),
                            fma(laminar_metal::E2M1_LUT[b_hi & 0xFu], float(hv.z),
                                laminar_metal::E2M1_LUT[b_hi >> 4u] * float(hv.w))));
                acc = fma(sub, sc, acc);
            }
        }
        total = fma(acc, weight, total);
    }"
        }
        MoeWeightEnc::AbsVq256 => {
            r"    uint row_codes = p.hidden_dim >> 3u;
    uint row_scales = p.hidden_dim >> p.group_shift;
    float total = 0.0f;
    for (uint slot = 0u; slot < p.topk; ++slot) {
        ulong slot_idx = ulong(row) * ulong(p.topk) + ulong(slot);
        uint expert_id = topk_ids[slot_idx];
        float weight = topk_weights[slot_idx];
        ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);
        device const ushort* q_ptr = w2_q + expert_row * ulong(row_codes);
        device const half* s_ptr = w2_s + expert_row * ulong(row_scales);
        device const bfloat* h_ptr = expert_hidden + slot_idx * ulong(p.hidden_dim);
        float acc = 0.0f;
        for (uint c0 = 0u; c0 < p.hidden_dim; c0 += 256u) {
            bfloat4 h0 = *(device const bfloat4*)(h_ptr + c0 + lane * 8u);
            bfloat4 h1 = *(device const bfloat4*)(h_ptr + c0 + lane * 8u + 4u);
            float x[8] = { float(h0.x), float(h0.y), float(h0.z), float(h0.w), float(h1.x), float(h1.y), float(h1.z), float(h1.w) };
            laminar_moe_metal::fwht256_simd(x, lane);
            ushort code = q_ptr[(c0 >> 3u) + lane];
            uint idx = uint(code & 0xffu);
            uint sgn = uint(code >> 8u);
            uint s_idx = (c0 + lane * 8u) >> p.group_shift;
            float sc64 = float(s_ptr[s_idx]) * 0.015625f;
            acc += laminar_moe_metal::absvq_dot8(cb_u8, idx, sgn, sc64, x);
        }
        total = fma(acc, weight, total);
    }"
        }
        MoeWeightEnc::AbsVq4096 => {
            r"    uint n_chunks = p.hidden_dim >> 8u;
    uint row_bytes = n_chunks * 80u;
    uint row_scales = p.hidden_dim >> p.group_shift;
    uint pair_off = (lane >> 1u) * 3u;
    bool odd_lane = (lane & 1u) != 0u;
    float total = 0.0f;
    for (uint slot = 0u; slot < p.topk; ++slot) {
        ulong slot_idx = ulong(row) * ulong(p.topk) + ulong(slot);
        uint expert_id = topk_ids[slot_idx];
        float weight = topk_weights[slot_idx];
        ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);
        device const uchar* q_ptr = w2_q + expert_row * ulong(row_bytes);
        device const half* s_ptr = w2_s + expert_row * ulong(row_scales);
        device const bfloat* h_ptr = expert_hidden + slot_idx * ulong(p.hidden_dim);
        float acc = 0.0f;
        for (uint ch = 0u; ch < n_chunks; ++ch) {
            uint c0 = ch << 8u;
            bfloat4 h0 = *(device const bfloat4*)(h_ptr + c0 + lane * 8u);
            bfloat4 h1 = *(device const bfloat4*)(h_ptr + c0 + lane * 8u + 4u);
            float x[8] = { float(h0.x), float(h0.y), float(h0.z), float(h0.w), float(h1.x), float(h1.y), float(h1.z), float(h1.w) };
            laminar_moe_metal::fwht256_simd(x, lane);
            device const uchar* ch_q = q_ptr + ulong(ch) * 80ul;
            uint idx = odd_lane
                ? ((uint(ch_q[pair_off + 1u]) >> 4u) | (uint(ch_q[pair_off + 2u]) << 4u))
                : (uint(ch_q[pair_off]) | ((uint(ch_q[pair_off + 1u]) & 0x0fu) << 8u));
            uint sgn = uint(ch_q[48u + lane]);
            uint s_idx = (c0 + lane * 8u) >> p.group_shift;
            float sc64 = float(s_ptr[s_idx]) * 0.015625f;
            acc += laminar_moe_metal::absvq_dot8(cb_u8, idx, sgn, sc64, x);
        }
        total = fma(acc, weight, total);
    }"
        }
        MoeWeightEnc::AbsVq4d256 => {
            r"    uint n_chunks = p.hidden_dim >> 8u;
    uint row_bytes = n_chunks * 96u;
    uint row_scales = p.hidden_dim >> p.group_shift;
    float total = 0.0f;
    for (uint slot = 0u; slot < p.topk; ++slot) {
        ulong slot_idx = ulong(row) * ulong(p.topk) + ulong(slot);
        uint expert_id = topk_ids[slot_idx];
        float weight = topk_weights[slot_idx];
        ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);
        device const uchar* q_ptr = w2_q + expert_row * ulong(row_bytes);
        device const half* s_ptr = w2_s + expert_row * ulong(row_scales);
        device const bfloat* h_ptr = expert_hidden + slot_idx * ulong(p.hidden_dim);
        float acc = 0.0f;
        for (uint ch = 0u; ch < n_chunks; ++ch) {
            uint c0 = ch << 8u;
            bfloat4 h0 = *(device const bfloat4*)(h_ptr + c0 + lane * 8u);
            bfloat4 h1 = *(device const bfloat4*)(h_ptr + c0 + lane * 8u + 4u);
            float x[8] = { float(h0.x), float(h0.y), float(h0.z), float(h0.w), float(h1.x), float(h1.y), float(h1.z), float(h1.w) };
            laminar_moe_metal::fwht256_simd(x, lane);
            device const uchar* ch_q = q_ptr + ulong(ch) * 96ul;
            uint idxs = uint(*(device const ushort*)(ch_q + lane * 2u));
            uint idx0 = idxs & 0xffu;
            uint idx1 = idxs >> 8u;
            uint sgn = uint(ch_q[64u + lane]);
            uint s_idx = (c0 + lane * 8u) >> p.group_shift;
            float sc64 = float(s_ptr[s_idx]) * 0.015625f;
            acc += laminar_moe_metal::absvq_dot4x2(cb_u8, idx0, idx1, sgn, sc64, x);
        }
        total = fma(acc, weight, total);
    }"
        }
        MoeWeightEnc::AbsVq8d256 => {
            r"    uint n_chunks = p.hidden_dim >> 8u;
    uint row_bytes = n_chunks * 64u;
    uint row_scales = p.hidden_dim >> p.group_shift;
    float total = 0.0f;
    for (uint slot = 0u; slot < p.topk; ++slot) {
        ulong slot_idx = ulong(row) * ulong(p.topk) + ulong(slot);
        uint expert_id = topk_ids[slot_idx];
        float weight = topk_weights[slot_idx];
        ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);
        device const uchar* q_ptr = w2_q + expert_row * ulong(row_bytes);
        device const half* s_ptr = w2_s + expert_row * ulong(row_scales);
        device const bfloat* h_ptr = expert_hidden + slot_idx * ulong(p.hidden_dim);
        float acc = 0.0f;
        for (uint ch = 0u; ch < n_chunks; ++ch) {
            uint c0 = ch << 8u;
            bfloat4 h0 = *(device const bfloat4*)(h_ptr + c0 + lane * 8u);
            bfloat4 h1 = *(device const bfloat4*)(h_ptr + c0 + lane * 8u + 4u);
            float x[8] = { float(h0.x), float(h0.y), float(h0.z), float(h0.w), float(h1.x), float(h1.y), float(h1.z), float(h1.w) };
            laminar_moe_metal::fwht256_simd(x, lane);
            device const uchar* ch_q = q_ptr + ulong(ch) * 64ul;
            ushort code = *(device const ushort*)(ch_q + lane * 2u);
            uint idx = uint(code & 0xffu);
            uint sgn = uint(code >> 8u);
            uint s_idx = (c0 + lane * 8u) >> p.group_shift;
            float sc64 = float(s_ptr[s_idx]) * 0.015625f;
            acc += laminar_moe_metal::absvq_dot8(cb_u8, idx, sgn, sc64, x);
        }
        total = fma(acc, weight, total);
    }"
        }
        MoeWeightEnc::AbsVq8d16 => {
            r"    uint n_chunks = p.hidden_dim >> 8u;
    uint row_bytes = n_chunks * 48u;
    uint row_scales = p.hidden_dim >> p.group_shift;
    float total = 0.0f;
    for (uint slot = 0u; slot < p.topk; ++slot) {
        ulong slot_idx = ulong(row) * ulong(p.topk) + ulong(slot);
        uint expert_id = topk_ids[slot_idx];
        float weight = topk_weights[slot_idx];
        ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);
        device const uchar* q_ptr = w2_q + expert_row * ulong(row_bytes);
        device const half* s_ptr = w2_s + expert_row * ulong(row_scales);
        device const bfloat* h_ptr = expert_hidden + slot_idx * ulong(p.hidden_dim);
        float acc = 0.0f;
        for (uint ch = 0u; ch < n_chunks; ++ch) {
            uint c0 = ch << 8u;
            bfloat4 h0 = *(device const bfloat4*)(h_ptr + c0 + lane * 8u);
            bfloat4 h1 = *(device const bfloat4*)(h_ptr + c0 + lane * 8u + 4u);
            float x[8] = { float(h0.x), float(h0.y), float(h0.z), float(h0.w), float(h1.x), float(h1.y), float(h1.z), float(h1.w) };
            laminar_moe_metal::fwht256_simd(x, lane);
            device const uchar* ch_q = q_ptr + ulong(ch) * 48ul;
            uchar nib_b = ch_q[lane >> 1u];
            uint idx = ((lane & 1u) != 0u) ? uint(nib_b >> 4u) : uint(nib_b & 0x0fu);
            uint sgn = uint(ch_q[16u + lane]);
            uint s_idx = (c0 + lane * 8u) >> p.group_shift;
            float sc64 = float(s_ptr[s_idx]) * 0.015625f;
            acc += laminar_moe_metal::absvq_dot8(cb_u8, idx, sgn, sc64, x);
        }
        total = fma(acc, weight, total);
    }"
        }
        MoeWeightEnc::Bf16
        | MoeWeightEnc::Fp8E4m3
        | MoeWeightEnc::Fp8B128
        | MoeWeightEnc::Mxfp8
        | MoeWeightEnc::Int8 => {
            r"    float total = 0.0f;
    for (uint slot = 0u; slot < p.topk; ++slot) {
        ulong slot_idx = ulong(row) * ulong(p.topk) + ulong(slot);
        uint expert_id = topk_ids[slot_idx];
        float weight = topk_weights[slot_idx];
        ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);
        device const bfloat* w_ptr = w2 + expert_row * ulong(p.hidden_dim);
        device const bfloat* h_ptr = expert_hidden + slot_idx * ulong(p.hidden_dim);
        float acc = 0.0f;
        for (uint c = lane; c < p.hidden_dim; c += 32u) acc = fma(float(w_ptr[c]), float(h_ptr[c]), acc);
        total = fma(acc, weight, total);
    }"
        }
    };

    let _ = writeln!(
        out,
        "// Composable MoE IR (routed expert W2 + weighted combine, weight = {})\n\
         kernel void {sym}(\n\
             {sig}\n\
         ) {{\n\
             uint sg_id = sg;\n\
             uint out_d = tgid.x * 4u + sg_id;\n\
             uint row = tgid.y;\n\
             if (out_d >= p.latent_dim || row >= p.num_tokens) return;\n\
         {body}\n\
             total = simd_sum(total);\n\
             if (lane == 0u) {{\n\
                 latent_out[ulong(row) * ulong(p.latent_dim) + ulong(out_d)] = bfloat(total);\n\
             }}\n\
         }}",
        spec.weight_enc.keyword()
    );
    [
        u32::try_from(spec.hidden_dim.div_ceil(4))
            .unwrap_or(1)
            .max(1),
        1,
        1,
    ]
}

fn emit_expert_csr_group_metal(out: &mut String, sym: &str, sig: &str) -> [u32; 3] {
    let _ = writeln!(
        out,
        "// Composable MoE IR (single-TG deterministic GPU unique-expert CSR grouping, <=512 experts)\n\
         kernel void {sym}(\n\
             {sig}\n\
         ) {{\n\
             (void)tgid; (void)sg; (void)lane;\n\
             threadgroup atomic_uint s_counts[512];\n\
             threadgroup atomic_uint s_offsets[512];\n\
             threadgroup uint s_num_unique;\n\
             uint n_exp = min(p.num_experts, 512u);\n\
             atomic_store_explicit(&s_counts[tid], 0u, memory_order_relaxed);\n\
             atomic_store_explicit(&s_counts[tid + 256u], 0u, memory_order_relaxed);\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             for (uint i = tid; i < p.total_slots; i += 256u) {{\n\
                 uint e = topk_ids[i];\n\
                 if (e < n_exp) atomic_fetch_add_explicit(&s_counts[e], 1u, memory_order_relaxed);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (tid == 0u) {{\n\
                 uint u = 0u;\n\
                 uint off = 0u;\n\
                 for (uint e = 0u; e < n_exp; ++e) {{\n\
                     uint c = atomic_load_explicit(&s_counts[e], memory_order_relaxed);\n\
                     if (c > 0u) {{\n\
                         unique_expert_ids[u] = e;\n\
                         csr_offsets[u] = off;\n\
                         atomic_store_explicit(&s_offsets[e], off, memory_order_relaxed);\n\
                         u += 1u;\n\
                         off += c;\n\
                     }}\n\
                 }}\n\
                 csr_offsets[u] = off;\n\
                 num_unique_out[0] = u;\n\
                 s_num_unique = u;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (p.total_slots <= 1024u) {{\n\
                 if (tid == 0u) {{\n\
                     for (uint i = 0u; i < p.total_slots; ++i) {{\n\
                         uint e = topk_ids[i];\n\
                         if (e < n_exp) {{\n\
                             uint pos = atomic_fetch_add_explicit(&s_offsets[e], 1u, memory_order_relaxed);\n\
                             sorted_tok_slot[pos] = i;\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }} else {{\n\
                 for (uint i = tid; i < p.total_slots; i += 256u) {{\n\
                     uint e = topk_ids[i];\n\
                     if (e < n_exp) {{\n\
                         uint pos = atomic_fetch_add_explicit(&s_offsets[e], 1u, memory_order_relaxed);\n\
                         sorted_tok_slot[pos] = i;\n\
                     }}\n\
                 }}\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n\
             if (p.total_slots > 1024u) {{\n\
                 uint nu = s_num_unique;\n\
                 for (uint u = tid; u < nu; u += 256u) {{\n\
                     uint lo = csr_offsets[u];\n\
                     uint hi = csr_offsets[u + 1u];\n\
                     for (uint a = lo + 1u; a < hi; ++a) {{\n\
                         uint key = sorted_tok_slot[a];\n\
                         uint b = a;\n\
                         while (b > lo && sorted_tok_slot[b - 1u] > key) {{\n\
                             sorted_tok_slot[b] = sorted_tok_slot[b - 1u];\n\
                             b -= 1u;\n\
                         }}\n\
                         sorted_tok_slot[b] = key;\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits Metal CSR multi-token weight-reuse Gate+Up+SwiGLU across NVFP4-PE, MXFP4, AbsVQ-4D256, and AbsVQ-8D4096."
)]
fn emit_expert_gate_up_csr_metal(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
) -> [u32; 3] {
    if matches!(
        spec.weight_enc,
        MoeWeightEnc::AbsVq8d256 | MoeWeightEnc::AbsVq8d16
    ) {
        let is_8d16 = spec.weight_enc == MoeWeightEnc::AbsVq8d16;
        let (cb_f4, ch_bytes, cb_load, extract_g, extract_u) = if is_8d16 {
            (
                32u32,
                48u32,
                "if (tid < 32u) {\n\
                     uchar4 b = *(device const uchar4*)(cb_u8 + tid * 4u);\n\
                     s_cb[tid] = float4(b) * 0.015625f;\n\
                 }",
                "uchar g_nb = g_ch[lane >> 1u];\n\
                 uint g_idx = ((lane & 1u) != 0u) ? uint(g_nb >> 4u) : uint(g_nb & 0x0fu);\n\
                 uint g_sgn = uint(g_ch[16u + lane]);",
                "uchar u_nb = u_ch[lane >> 1u];\n\
                 uint u_idx = ((lane & 1u) != 0u) ? uint(u_nb >> 4u) : uint(u_nb & 0x0fu);\n\
                 uint u_sgn = uint(u_ch[16u + lane]);",
            )
        } else {
            (
                512u32,
                64u32,
                "for (uint i = tid; i < 512u; i += 128u) {\n\
                     uchar4 b = *(device const uchar4*)(cb_u8 + i * 4u);\n\
                     s_cb[i] = float4(b) * 0.015625f;\n\
                 }",
                "ushort g_cd = *(device const ushort*)(g_ch + lane * 2u);\n\
                 uint g_idx = uint(g_cd & 0xffu);\n\
                 uint g_sgn = uint(g_cd >> 8u);",
                "ushort u_cd = *(device const ushort*)(u_ch + lane * 2u);\n\
                 uint u_idx = uint(u_cd & 0xffu);\n\
                 uint u_sgn = uint(u_cd >> 8u);",
            )
        };
        let _ = writeln!(
            out,
            "\n// Composable MoE IR (CSR multi-token T_TILE=8 weight-reuse Gate+Up+SwiGLU, weight = {}, TG LUT)\n\
             kernel void {sym}(\n\
                 {sig}\n\
             ) {{\n\
                 uint u = tgid.y;\n\
                 if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;\n\
                 uint start = csr_offsets[u];\n\
                 uint end = csr_offsets[u + 1u];\n\
                 if (start >= end) return;\n\
                 threadgroup float4 s_cb[{cb_f4}];\n\
                 {cb_load}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 uint out_n = tgid.x * 4u + sg;\n\
                 if (out_n >= p.inter_dim) return;\n\
                 uint expert_id = unique_expert_ids[u];\n\
                 uint n_chunks = p.hidden_dim >> 8u;\n\
                 uint row_bytes = n_chunks * {ch_bytes}u;\n\
                 uint row_scales = p.hidden_dim >> p.group_shift;\n\
                 ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);\n\
                 device const uchar* gq_ptr = w_gate_q + expert_row * ulong(row_bytes);\n\
                 device const half* gs_ptr = w_gate_s + expert_row * ulong(row_scales);\n\
                 device const uchar* uq_ptr = w_up_q + expert_row * ulong(row_bytes);\n\
                 device const half* us_ptr = w_up_s + expert_row * ulong(row_scales);\n\
                 uint idx = start;\n\
                 while (idx < end) {{\n\
                     uint bc = min(8u, end - idx);\n\
                     uint ts[8];\n\
                     for (uint t = 0u; t < bc; ++t) ts[t] = sorted_tok_slot[idx + t];\n\
                     float ag[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n\
                     float au[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n\
                     for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                         uint c0 = ch << 8u;\n\
                         uint s_idx = (c0 + lane * 8u) >> p.group_shift;\n\
                         device const uchar* g_ch = gq_ptr + ulong(ch) * {ch_bytes}ul;\n\
                         {extract_g}\n\
                         float g_sc = float(gs_ptr[s_idx]);\n\
                         float wg[8];\n\
                         laminar_moe_metal::absvq_decode8_tg(s_cb, g_idx, g_sgn, g_sc, wg);\n\
                         device const uchar* u_ch = uq_ptr + ulong(ch) * {ch_bytes}ul;\n\
                         {extract_u}\n\
                         float u_sc = float(us_ptr[s_idx]);\n\
                         float wu[8];\n\
                         laminar_moe_metal::absvq_decode8_tg(s_cb, u_idx, u_sgn, u_sc, wu);\n\
                         for (uint t = 0u; t < bc; ++t) {{\n\
                             device const bfloat* xt = x + ulong(ts[t] / p.topk) * ulong(p.hidden_dim) + c0 + lane * 8u;\n\
                             bfloat4 a0 = *(device const bfloat4*)(xt);\n\
                             bfloat4 a1 = *(device const bfloat4*)(xt + 4u);\n\
                             float rx[8] = {{ float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) }};\n\
                             if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(rx, lane);\n\
                             ag[t] += laminar_moe_metal::dot8_f32(wg, rx);\n\
                             au[t] += laminar_moe_metal::dot8_f32(wu, rx);\n\
                         }}\n\
                     }}\n\
                     for (uint t = 0u; t < bc; ++t) {{\n\
                         float gv = simd_sum(ag[t]);\n\
                         float uv = simd_sum(au[t]);\n\
                         if (lane == 0u) {{\n\
                             if (p.swiglu_limit > 0.0f) {{ gv = min(gv, p.swiglu_limit); uv = clamp(uv, -p.swiglu_limit, p.swiglu_limit); }}\n\
                             expert_hidden[ulong(ts[t]) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(gv) * uv);\n\
                         }}\n\
                     }}\n\
                     idx += bc;\n\
                 }}\n\
             }}",
            spec.weight_enc.keyword()
        );
        return [
            u32::try_from(spec.intermediate_dim.div_ceil(4))
                .unwrap_or(1)
                .max(1),
            u32::try_from(spec.top_k).unwrap_or(1).max(1),
            1,
        ];
    }
    if spec.weight_enc == MoeWeightEnc::AbsVq4d256 {
        let _ = writeln!(
            out,
            "\n// Composable MoE IR (CSR multi-token T_TILE=8 weight-reuse Gate+Up+SwiGLU, weight = absvq_4d256, TG LUT)\n\
             kernel void {sym}(\n\
                 {sig}\n\
             ) {{\n\
                 uint u = tgid.y;\n\
                 if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;\n\
                 threadgroup float4 s_cb[256];\n\
                 for (uint i = tid; i < 256u; i += 128u) {{\n\
                     uchar4 b = *(device const uchar4*)(cb_u8 + i * 4u);\n\
                     s_cb[i] = float4(b) * 0.015625f;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 uint out_n = tgid.x * 4u + sg;\n\
                 if (out_n >= p.inter_dim) return;\n\
                 uint expert_id = unique_expert_ids[u];\n\
                 uint start = csr_offsets[u];\n\
                 uint end = csr_offsets[u + 1u];\n\
                 uint n_chunks = p.hidden_dim >> 8u;\n\
                 uint row_bytes = n_chunks * 96u;\n\
                 uint row_scales = p.hidden_dim >> p.group_shift;\n\
                 ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);\n\
                 device const uchar* gq_ptr = w_gate_q + expert_row * ulong(row_bytes);\n\
                 device const half* gs_ptr = w_gate_s + expert_row * ulong(row_scales);\n\
                 device const uchar* uq_ptr = w_up_q + expert_row * ulong(row_bytes);\n\
                 device const half* us_ptr = w_up_s + expert_row * ulong(row_scales);\n\
                 uint idx = start;\n\
                 while (idx < end) {{\n\
                     uint bc = min(8u, end - idx);\n\
                     uint ts[8];\n\
                     for (uint t = 0u; t < bc; ++t) ts[t] = sorted_tok_slot[idx + t];\n\
                     float ag[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n\
                     float au[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n\
                     for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                         uint c0 = ch << 8u;\n\
                         uint s_idx = (c0 + lane * 8u) >> p.group_shift;\n\
                         device const uchar* g_ch = gq_ptr + ulong(ch) * 96ul;\n\
                         uint g_idxs = uint(*(device const ushort*)(g_ch + lane * 2u));\n\
                         float g_sc = float(gs_ptr[s_idx]);\n\
                         float wg[8];\n\
                         laminar_moe_metal::absvq_decode4x2_tg(s_cb, g_idxs & 0xffu, g_idxs >> 8u, uint(g_ch[64u + lane]), g_sc, wg);\n\
                         device const uchar* u_ch = uq_ptr + ulong(ch) * 96ul;\n\
                         uint u_idxs = uint(*(device const ushort*)(u_ch + lane * 2u));\n\
                         float u_sc = float(us_ptr[s_idx]);\n\
                         float wu[8];\n\
                         laminar_moe_metal::absvq_decode4x2_tg(s_cb, u_idxs & 0xffu, u_idxs >> 8u, uint(u_ch[64u + lane]), u_sc, wu);\n\
                         for (uint t = 0u; t < bc; ++t) {{\n\
                             device const bfloat* xt = x + ulong(ts[t] / p.topk) * ulong(p.hidden_dim) + c0 + lane * 8u;\n\
                             bfloat4 a0 = *(device const bfloat4*)(xt);\n\
                             bfloat4 a1 = *(device const bfloat4*)(xt + 4u);\n\
                             float rx[8] = {{ float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) }};\n\
                             if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(rx, lane);\n\
                             ag[t] += laminar_moe_metal::dot8_f32(wg, rx);\n\
                             au[t] += laminar_moe_metal::dot8_f32(wu, rx);\n\
                         }}\n\
                     }}\n\
                     for (uint t = 0u; t < bc; ++t) {{\n\
                         float gv = simd_sum(ag[t]);\n\
                         float uv = simd_sum(au[t]);\n\
                         if (lane == 0u) {{\n\
                             if (p.swiglu_limit > 0.0f) {{ gv = min(gv, p.swiglu_limit); uv = clamp(uv, -p.swiglu_limit, p.swiglu_limit); }}\n\
                             expert_hidden[ulong(ts[t]) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(gv) * uv);\n\
                         }}\n\
                     }}\n\
                     idx += bc;\n\
                 }}\n\
             }}"
        );
        return [
            u32::try_from(spec.intermediate_dim.div_ceil(4))
                .unwrap_or(1)
                .max(1),
            u32::try_from(spec.top_k).unwrap_or(1).max(1),
            1,
        ];
    }
    let body = match spec.weight_enc {
        MoeWeightEnc::Nvfp4Pe => {
            r"    uint n_blocks16 = p.hidden_dim >> 4u;
    uint row_q_bytes = p.hidden_dim >> 1u;
    ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);
    device const uchar* gq = w_gate_q + expert_row * ulong(row_q_bytes);
    device const uchar* gs = w_gate_s + expert_row * ulong(n_blocks16);
    device const uchar* uq = w_up_q + expert_row * ulong(row_q_bytes);
    device const uchar* us = w_up_s + expert_row * ulong(n_blocks16);
    float g_gs2 = w_gate_gs2[expert_id];
    float u_gs2 = w_up_gs2[expert_id];
    uint lane_blk = lane >> 2u;
    uint lane_sub = (lane & 3u) * 2u;
    uint lane_x = (lane & 3u) * 4u;
    uint idx = start;
    while (idx < end) {
        uint bc = min(4u, end - idx);
        uint ts0 = sorted_tok_slot[idx];
        uint ts1 = (bc >= 2u) ? sorted_tok_slot[idx + 1u] : ts0;
        uint ts2 = (bc >= 3u) ? sorted_tok_slot[idx + 2u] : ts0;
        uint ts3 = (bc >= 4u) ? sorted_tok_slot[idx + 3u] : ts0;
        device const bfloat* x0 = x + ulong(ts0 / p.topk) * ulong(p.hidden_dim);
        device const bfloat* x1 = x + ulong(ts1 / p.topk) * ulong(p.hidden_dim);
        device const bfloat* x2 = x + ulong(ts2 / p.topk) * ulong(p.hidden_dim);
        device const bfloat* x3 = x + ulong(ts3 / p.topk) * ulong(p.hidden_dim);
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        for (uint b0 = 0u; b0 < n_blocks16; b0 += 8u) {
            uint b = b0 + lane_blk;
            if (b < n_blocks16) {
                uchar g0 = gq[b * 8u + lane_sub], g1 = gq[b * 8u + lane_sub + 1u];
                float sg_v = ::e4m3_to_f32(gs[b]);
                float4 wg = float4(laminar_metal::E2M1_LUT[g0 & 0xFu], laminar_metal::E2M1_LUT[g0 >> 4u], laminar_metal::E2M1_LUT[g1 & 0xFu], laminar_metal::E2M1_LUT[g1 >> 4u]) * sg_v;
                uchar u0 = uq[b * 8u + lane_sub], u1 = uq[b * 8u + lane_sub + 1u];
                float su_v = ::e4m3_to_f32(us[b]);
                float4 wu = float4(laminar_metal::E2M1_LUT[u0 & 0xFu], laminar_metal::E2M1_LUT[u0 >> 4u], laminar_metal::E2M1_LUT[u1 & 0xFu], laminar_metal::E2M1_LUT[u1 >> 4u]) * su_v;
                uint xoff = b * 16u + lane_x;
                float4 xv0 = float4(*(device const bfloat4*)(x0 + xoff));
                ag0 += dot(wg, xv0); au0 += dot(wu, xv0);
                if (bc >= 2u) { float4 xv1 = float4(*(device const bfloat4*)(x1 + xoff)); ag1 += dot(wg, xv1); au1 += dot(wu, xv1); }
                if (bc >= 3u) { float4 xv2 = float4(*(device const bfloat4*)(x2 + xoff)); ag2 += dot(wg, xv2); au2 += dot(wu, xv2); }
                if (bc >= 4u) { float4 xv3 = float4(*(device const bfloat4*)(x3 + xoff)); ag3 += dot(wg, xv3); au3 += dot(wu, xv3); }
            }
        }
        ag0 = simd_sum(ag0) * g_gs2; au0 = simd_sum(au0) * u_gs2;
        if (bc >= 2u) { ag1 = simd_sum(ag1) * g_gs2; au1 = simd_sum(au1) * u_gs2; }
        if (bc >= 3u) { ag2 = simd_sum(ag2) * g_gs2; au2 = simd_sum(au2) * u_gs2; }
        if (bc >= 4u) { ag3 = simd_sum(ag3) * g_gs2; au3 = simd_sum(au3) * u_gs2; }
        if (lane == 0u) {
            if (p.swiglu_limit > 0.0f) {
                ag0 = min(ag0, p.swiglu_limit); au0 = clamp(au0, -p.swiglu_limit, p.swiglu_limit);
                if (bc >= 2u) { ag1 = min(ag1, p.swiglu_limit); au1 = clamp(au1, -p.swiglu_limit, p.swiglu_limit); }
                if (bc >= 3u) { ag2 = min(ag2, p.swiglu_limit); au2 = clamp(au2, -p.swiglu_limit, p.swiglu_limit); }
                if (bc >= 4u) { ag3 = min(ag3, p.swiglu_limit); au3 = clamp(au3, -p.swiglu_limit, p.swiglu_limit); }
            }
            expert_hidden[ulong(ts0) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag0) * au0);
            if (bc >= 2u) expert_hidden[ulong(ts1) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag1) * au1);
            if (bc >= 3u) expert_hidden[ulong(ts2) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag2) * au2);
            if (bc >= 4u) expert_hidden[ulong(ts3) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag3) * au3);
        }
        idx += bc;
    }"
        }
        MoeWeightEnc::Mxfp4 => {
            r"    uint n_blocks = p.hidden_dim >> 5u;
    uint row_q_bytes = p.hidden_dim >> 1u;
    ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);
    device const uchar* gq = w_gate_q + expert_row * ulong(row_q_bytes);
    device const uchar* gs = w_gate_s + expert_row * ulong(n_blocks);
    device const uchar* uq = w_up_q + expert_row * ulong(row_q_bytes);
    device const uchar* us = w_up_s + expert_row * ulong(n_blocks);
    uint lane_blk = lane >> 3u;
    uint lane_in_blk = (lane & 7u) * 2u;
    uint lane_x_off = (lane & 7u) * 4u;
    uint idx = start;
    while (idx < end) {
        uint bc = min(4u, end - idx);
        uint ts0 = sorted_tok_slot[idx];
        uint ts1 = (bc >= 2u) ? sorted_tok_slot[idx + 1u] : ts0;
        uint ts2 = (bc >= 3u) ? sorted_tok_slot[idx + 2u] : ts0;
        uint ts3 = (bc >= 4u) ? sorted_tok_slot[idx + 3u] : ts0;
        device const bfloat* x0 = x + ulong(ts0 / p.topk) * ulong(p.hidden_dim);
        device const bfloat* x1 = x + ulong(ts1 / p.topk) * ulong(p.hidden_dim);
        device const bfloat* x2 = x + ulong(ts2 / p.topk) * ulong(p.hidden_dim);
        device const bfloat* x3 = x + ulong(ts3 / p.topk) * ulong(p.hidden_dim);
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        for (uint b0 = 0u; b0 < n_blocks; b0 += 4u) {
            uint b = b0 + lane_blk;
            if (b < n_blocks) {
                uint q_off = b * 16u + lane_in_blk;
                float scg = laminar_moe_metal::e8m0_to_float(gs[b]);
                uchar g0 = gq[q_off], g1 = gq[q_off + 1u];
                float4 wg = float4(laminar_metal::E2M1_LUT[g0 & 0xFu], laminar_metal::E2M1_LUT[g0 >> 4u], laminar_metal::E2M1_LUT[g1 & 0xFu], laminar_metal::E2M1_LUT[g1 >> 4u]) * scg;
                float scu = laminar_moe_metal::e8m0_to_float(us[b]);
                uchar u0 = uq[q_off], u1 = uq[q_off + 1u];
                float4 wu = float4(laminar_metal::E2M1_LUT[u0 & 0xFu], laminar_metal::E2M1_LUT[u0 >> 4u], laminar_metal::E2M1_LUT[u1 & 0xFu], laminar_metal::E2M1_LUT[u1 >> 4u]) * scu;
                uint xoff = b * 32u + lane_x_off;
                float4 xv0 = float4(*(device const bfloat4*)(x0 + xoff));
                ag0 += dot(wg, xv0); au0 += dot(wu, xv0);
                if (bc >= 2u) { float4 xv1 = float4(*(device const bfloat4*)(x1 + xoff)); ag1 += dot(wg, xv1); au1 += dot(wu, xv1); }
                if (bc >= 3u) { float4 xv2 = float4(*(device const bfloat4*)(x2 + xoff)); ag2 += dot(wg, xv2); au2 += dot(wu, xv2); }
                if (bc >= 4u) { float4 xv3 = float4(*(device const bfloat4*)(x3 + xoff)); ag3 += dot(wg, xv3); au3 += dot(wu, xv3); }
            }
        }
        ag0 = simd_sum(ag0); au0 = simd_sum(au0);
        if (bc >= 2u) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
        if (bc >= 3u) { ag2 = simd_sum(ag2); au2 = simd_sum(au2); }
        if (bc >= 4u) { ag3 = simd_sum(ag3); au3 = simd_sum(au3); }
        if (lane == 0u) {
            if (p.swiglu_limit > 0.0f) {
                ag0 = min(ag0, p.swiglu_limit); au0 = clamp(au0, -p.swiglu_limit, p.swiglu_limit);
                if (bc >= 2u) { ag1 = min(ag1, p.swiglu_limit); au1 = clamp(au1, -p.swiglu_limit, p.swiglu_limit); }
                if (bc >= 3u) { ag2 = min(ag2, p.swiglu_limit); au2 = clamp(au2, -p.swiglu_limit, p.swiglu_limit); }
                if (bc >= 4u) { ag3 = min(ag3, p.swiglu_limit); au3 = clamp(au3, -p.swiglu_limit, p.swiglu_limit); }
            }
            expert_hidden[ulong(ts0) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag0) * au0);
            if (bc >= 2u) expert_hidden[ulong(ts1) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag1) * au1);
            if (bc >= 3u) expert_hidden[ulong(ts2) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag2) * au2);
            if (bc >= 4u) expert_hidden[ulong(ts3) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag3) * au3);
        }
        idx += bc;
    }"
        }
        MoeWeightEnc::AbsVq4d256 => {
            r"    uint n_chunks = p.hidden_dim >> 8u;
    uint row_bytes = n_chunks * 96u;
    uint row_scales = p.hidden_dim >> p.group_shift;
    ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);
    device const uchar* gq_ptr = w_gate_q + expert_row * ulong(row_bytes);
    device const half* gs_ptr = w_gate_s + expert_row * ulong(row_scales);
    device const uchar* uq_ptr = w_up_q + expert_row * ulong(row_bytes);
    device const half* us_ptr = w_up_s + expert_row * ulong(row_scales);
    uint idx = start;
    while (idx < end) {
        uint bc = min(4u, end - idx);
        uint ts0 = sorted_tok_slot[idx];
        uint ts1 = (bc >= 2u) ? sorted_tok_slot[idx + 1u] : ts0;
        uint ts2 = (bc >= 3u) ? sorted_tok_slot[idx + 2u] : ts0;
        uint ts3 = (bc >= 4u) ? sorted_tok_slot[idx + 3u] : ts0;
        device const bfloat* x0 = x + ulong(ts0 / p.topk) * ulong(p.hidden_dim);
        device const bfloat* x1 = x + ulong(ts1 / p.topk) * ulong(p.hidden_dim);
        device const bfloat* x2 = x + ulong(ts2 / p.topk) * ulong(p.hidden_dim);
        device const bfloat* x3 = x + ulong(ts3 / p.topk) * ulong(p.hidden_dim);
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        for (uint ch = 0u; ch < n_chunks; ++ch) {
            uint c0 = ch << 8u;
            uint s_idx = (c0 + lane * 8u) >> p.group_shift;
            device const uchar* g_ch = gq_ptr + ulong(ch) * 96ul;
            uint g_idxs = uint(*(device const ushort*)(g_ch + lane * 2u));
            float g_sc = float(gs_ptr[s_idx]) * 0.015625f;
            float wg[8];
            laminar_moe_metal::absvq_decode4x2(cb_u8, g_idxs & 0xffu, g_idxs >> 8u, uint(g_ch[64u + lane]), g_sc, wg);
            device const uchar* u_ch = uq_ptr + ulong(ch) * 96ul;
            uint u_idxs = uint(*(device const ushort*)(u_ch + lane * 2u));
            float u_sc = float(us_ptr[s_idx]) * 0.015625f;
            float wu[8];
            laminar_moe_metal::absvq_decode4x2(cb_u8, u_idxs & 0xffu, u_idxs >> 8u, uint(u_ch[64u + lane]), u_sc, wu);
            {
                bfloat4 a0 = *(device const bfloat4*)(x0 + c0 + lane * 8u);
                bfloat4 a1 = *(device const bfloat4*)(x0 + c0 + lane * 8u + 4u);
                float rx[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(rx, lane);
                ag0 += laminar_moe_metal::dot8_f32(wg, rx); au0 += laminar_moe_metal::dot8_f32(wu, rx);
            }
            if (bc >= 2u) {
                bfloat4 a0 = *(device const bfloat4*)(x1 + c0 + lane * 8u);
                bfloat4 a1 = *(device const bfloat4*)(x1 + c0 + lane * 8u + 4u);
                float rx[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(rx, lane);
                ag1 += laminar_moe_metal::dot8_f32(wg, rx); au1 += laminar_moe_metal::dot8_f32(wu, rx);
            }
            if (bc >= 3u) {
                bfloat4 a0 = *(device const bfloat4*)(x2 + c0 + lane * 8u);
                bfloat4 a1 = *(device const bfloat4*)(x2 + c0 + lane * 8u + 4u);
                float rx[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(rx, lane);
                ag2 += laminar_moe_metal::dot8_f32(wg, rx); au2 += laminar_moe_metal::dot8_f32(wu, rx);
            }
            if (bc >= 4u) {
                bfloat4 a0 = *(device const bfloat4*)(x3 + c0 + lane * 8u);
                bfloat4 a1 = *(device const bfloat4*)(x3 + c0 + lane * 8u + 4u);
                float rx[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(rx, lane);
                ag3 += laminar_moe_metal::dot8_f32(wg, rx); au3 += laminar_moe_metal::dot8_f32(wu, rx);
            }
        }
        ag0 = simd_sum(ag0); au0 = simd_sum(au0);
        if (bc >= 2u) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
        if (bc >= 3u) { ag2 = simd_sum(ag2); au2 = simd_sum(au2); }
        if (bc >= 4u) { ag3 = simd_sum(ag3); au3 = simd_sum(au3); }
        if (lane == 0u) {
            if (p.swiglu_limit > 0.0f) {
                ag0 = min(ag0, p.swiglu_limit); au0 = clamp(au0, -p.swiglu_limit, p.swiglu_limit);
                if (bc >= 2u) { ag1 = min(ag1, p.swiglu_limit); au1 = clamp(au1, -p.swiglu_limit, p.swiglu_limit); }
                if (bc >= 3u) { ag2 = min(ag2, p.swiglu_limit); au2 = clamp(au2, -p.swiglu_limit, p.swiglu_limit); }
                if (bc >= 4u) { ag3 = min(ag3, p.swiglu_limit); au3 = clamp(au3, -p.swiglu_limit, p.swiglu_limit); }
            }
            expert_hidden[ulong(ts0) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag0) * au0);
            if (bc >= 2u) expert_hidden[ulong(ts1) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag1) * au1);
            if (bc >= 3u) expert_hidden[ulong(ts2) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag2) * au2);
            if (bc >= 4u) expert_hidden[ulong(ts3) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag3) * au3);
        }
        idx += bc;
    }"
        }
        MoeWeightEnc::AbsVq4096 => {
            r"    uint n_chunks = p.hidden_dim >> 8u;
    uint row_bytes = n_chunks * 80u;
    uint row_scales = p.hidden_dim >> p.group_shift;
    uint pair_off = (lane >> 1u) * 3u;
    bool odd_lane = (lane & 1u) != 0u;
    ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);
    device const uchar* gq_ptr = w_gate_q + expert_row * ulong(row_bytes);
    device const half* gs_ptr = w_gate_s + expert_row * ulong(row_scales);
    device const uchar* uq_ptr = w_up_q + expert_row * ulong(row_bytes);
    device const half* us_ptr = w_up_s + expert_row * ulong(row_scales);
    uint idx = start;
    while (idx < end) {
        uint bc = min(4u, end - idx);
        uint ts0 = sorted_tok_slot[idx];
        uint ts1 = (bc >= 2u) ? sorted_tok_slot[idx + 1u] : ts0;
        uint ts2 = (bc >= 3u) ? sorted_tok_slot[idx + 2u] : ts0;
        uint ts3 = (bc >= 4u) ? sorted_tok_slot[idx + 3u] : ts0;
        device const bfloat* x0 = x + ulong(ts0 / p.topk) * ulong(p.hidden_dim);
        device const bfloat* x1 = x + ulong(ts1 / p.topk) * ulong(p.hidden_dim);
        device const bfloat* x2 = x + ulong(ts2 / p.topk) * ulong(p.hidden_dim);
        device const bfloat* x3 = x + ulong(ts3 / p.topk) * ulong(p.hidden_dim);
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        for (uint ch = 0u; ch < n_chunks; ++ch) {
            uint c0 = ch << 8u;
            uint s_idx = (c0 + lane * 8u) >> p.group_shift;
            device const uchar* g_ch = gq_ptr + ulong(ch) * 80ul;
            uint g_idx = odd_lane
                ? ((uint(g_ch[pair_off + 1u]) >> 4u) | (uint(g_ch[pair_off + 2u]) << 4u))
                : (uint(g_ch[pair_off]) | ((uint(g_ch[pair_off + 1u]) & 0x0fu) << 8u));
            float g_sc = float(gs_ptr[s_idx]) * 0.015625f;
            float wg[8];
            laminar_moe_metal::absvq_decode8(cb_u8, g_idx, uint(g_ch[48u + lane]), g_sc, wg);
            device const uchar* u_ch = uq_ptr + ulong(ch) * 80ul;
            uint u_idx = odd_lane
                ? ((uint(u_ch[pair_off + 1u]) >> 4u) | (uint(u_ch[pair_off + 2u]) << 4u))
                : (uint(u_ch[pair_off]) | ((uint(u_ch[pair_off + 1u]) & 0x0fu) << 8u));
            float u_sc = float(us_ptr[s_idx]) * 0.015625f;
            float wu[8];
            laminar_moe_metal::absvq_decode8(cb_u8, u_idx, uint(u_ch[48u + lane]), u_sc, wu);
            {
                bfloat4 a0 = *(device const bfloat4*)(x0 + c0 + lane * 8u);
                bfloat4 a1 = *(device const bfloat4*)(x0 + c0 + lane * 8u + 4u);
                float rx[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(rx, lane);
                ag0 += laminar_moe_metal::dot8_f32(wg, rx); au0 += laminar_moe_metal::dot8_f32(wu, rx);
            }
            if (bc >= 2u) {
                bfloat4 a0 = *(device const bfloat4*)(x1 + c0 + lane * 8u);
                bfloat4 a1 = *(device const bfloat4*)(x1 + c0 + lane * 8u + 4u);
                float rx[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(rx, lane);
                ag1 += laminar_moe_metal::dot8_f32(wg, rx); au1 += laminar_moe_metal::dot8_f32(wu, rx);
            }
            if (bc >= 3u) {
                bfloat4 a0 = *(device const bfloat4*)(x2 + c0 + lane * 8u);
                bfloat4 a1 = *(device const bfloat4*)(x2 + c0 + lane * 8u + 4u);
                float rx[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(rx, lane);
                ag2 += laminar_moe_metal::dot8_f32(wg, rx); au2 += laminar_moe_metal::dot8_f32(wu, rx);
            }
            if (bc >= 4u) {
                bfloat4 a0 = *(device const bfloat4*)(x3 + c0 + lane * 8u);
                bfloat4 a1 = *(device const bfloat4*)(x3 + c0 + lane * 8u + 4u);
                float rx[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(rx, lane);
                ag3 += laminar_moe_metal::dot8_f32(wg, rx); au3 += laminar_moe_metal::dot8_f32(wu, rx);
            }
        }
        ag0 = simd_sum(ag0); au0 = simd_sum(au0);
        if (bc >= 2u) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
        if (bc >= 3u) { ag2 = simd_sum(ag2); au2 = simd_sum(au2); }
        if (bc >= 4u) { ag3 = simd_sum(ag3); au3 = simd_sum(au3); }
        if (lane == 0u) {
            if (p.swiglu_limit > 0.0f) {
                ag0 = min(ag0, p.swiglu_limit); au0 = clamp(au0, -p.swiglu_limit, p.swiglu_limit);
                if (bc >= 2u) { ag1 = min(ag1, p.swiglu_limit); au1 = clamp(au1, -p.swiglu_limit, p.swiglu_limit); }
                if (bc >= 3u) { ag2 = min(ag2, p.swiglu_limit); au2 = clamp(au2, -p.swiglu_limit, p.swiglu_limit); }
                if (bc >= 4u) { ag3 = min(ag3, p.swiglu_limit); au3 = clamp(au3, -p.swiglu_limit, p.swiglu_limit); }
            }
            expert_hidden[ulong(ts0) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag0) * au0);
            if (bc >= 2u) expert_hidden[ulong(ts1) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag1) * au1);
            if (bc >= 3u) expert_hidden[ulong(ts2) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag2) * au2);
            if (bc >= 4u) expert_hidden[ulong(ts3) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(ag3) * au3);
        }
        idx += bc;
    }"
        }
        _ => unreachable!("unsupported Metal CSR Gate+Up weight encoding"),
    };
    let _ = writeln!(
        out,
        "// Composable MoE IR (CSR multi-token weight-reuse Gate+Up+SwiGLU, weight = {})\n\
         kernel void {sym}(\n\
             {sig}\n\
         ) {{\n\
             (void)tid;\n\
             uint out_n = tgid.x * 4u + sg;\n\
             uint u = tgid.y;\n\
             if (out_n >= p.inter_dim || u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;\n\
             uint expert_id = unique_expert_ids[u];\n\
             uint start = csr_offsets[u];\n\
             uint end = csr_offsets[u + 1u];\n\
         {body}\n\
         }}",
        spec.weight_enc.keyword()
    );
    [
        u32::try_from(spec.intermediate_dim.div_ceil(4))
            .unwrap_or(1)
            .max(1),
        u32::try_from(spec.top_k).unwrap_or(1).max(1),
        1,
    ]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits Metal 0-atomic deterministic CSR multi-token weight-reuse W2+Combine across NVFP4-PE, MXFP4, AbsVQ-4D256, and AbsVQ-8D4096."
)]
fn emit_expert_w2_combine_csr_metal(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
) -> [u32; 3] {
    if matches!(
        spec.weight_enc,
        MoeWeightEnc::AbsVq8d256 | MoeWeightEnc::AbsVq8d16
    ) {
        let is_8d16 = spec.weight_enc == MoeWeightEnc::AbsVq8d16;
        let (cb_f4, ch_bytes, cb_load, extract_q) = if is_8d16 {
            (
                32u32,
                48u32,
                "if (tid < 32u) {\n\
                     uchar4 b = *(device const uchar4*)(cb_u8 + tid * 4u);\n\
                     s_cb[tid] = float4(b) * 0.015625f;\n\
                 }",
                "uchar nb = ch_q[lane >> 1u];\n\
                 uint q_idx = ((lane & 1u) != 0u) ? uint(nb >> 4u) : uint(nb & 0x0fu);\n\
                 uint q_sgn = uint(ch_q[16u + lane]);",
            )
        } else {
            (
                512u32,
                64u32,
                "for (uint i = tid; i < 512u; i += 128u) {\n\
                     uchar4 b = *(device const uchar4*)(cb_u8 + i * 4u);\n\
                     s_cb[i] = float4(b) * 0.015625f;\n\
                 }",
                "ushort cd = *(device const ushort*)(ch_q + lane * 2u);\n\
                 uint q_idx = uint(cd & 0xffu);\n\
                 uint q_sgn = uint(cd >> 8u);",
            )
        };
        let _ = writeln!(
            out,
            "\n// Composable MoE IR (CSR multi-token T_TILE=8 weight-reuse W2+Combine, 0-atomic deterministic, weight = {}, TG LUT)\n\
             kernel void {sym}(\n\
                 {sig}\n\
             ) {{\n\
                 uint t_base = tgid.y * 8u;\n\
                 if (t_base >= p.num_tokens || p.topk == 0u) return;\n\
                 threadgroup float4 s_cb[{cb_f4}];\n\
                 threadgroup float s_tot[4][8];\n\
                 {cb_load}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 uint out_d = tgid.x * 4u + sg;\n\
                 if (out_d >= p.latent_dim) return;\n\
                 uint tc = min(8u, p.num_tokens - t_base);\n\
                 uint t_end = t_base + tc;\n\
                 if (lane < 8u) s_tot[sg][lane] = 0.0f;\n\
                 simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 uint n_uniq = num_unique_out[0];\n\
                 uint n_chunks = p.hidden_dim >> 8u;\n\
                 uint row_bytes = n_chunks * {ch_bytes}u;\n\
                 uint row_scales = p.hidden_dim >> p.group_shift;\n\
                 for (uint u = 0u; u < n_uniq; ++u) {{\n\
                     uint expert_id = unique_expert_ids[u];\n\
                     uint start = csr_offsets[u];\n\
                     uint end = csr_offsets[u + 1u];\n\
                     ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);\n\
                     device const uchar* q_ptr = w2_q + expert_row * ulong(row_bytes);\n\
                     device const half* s_ptr = w2_s + expert_row * ulong(row_scales);\n\
                     uint idx = start;\n\
                     while (idx < end) {{\n\
                         uint ts[8];\n\
                         uint lt[8];\n\
                         uint bc = 0u;\n\
                         while (idx < end && bc < 8u) {{\n\
                             uint tsv = sorted_tok_slot[idx++];\n\
                             uint tok = tsv / p.topk;\n\
                             if (tok >= t_base && tok < t_end) {{\n\
                                 ts[bc] = tsv;\n\
                                 lt[bc] = tok - t_base;\n\
                                 bc += 1u;\n\
                             }}\n\
                         }}\n\
                         if (bc == 0u) break;\n\
                         float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n\
                         for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                             uint c0 = ch << 8u;\n\
                             device const uchar* ch_q = q_ptr + ulong(ch) * {ch_bytes}ul;\n\
                             {extract_q}\n\
                             uint s_idx = (c0 + lane * 8u) >> p.group_shift;\n\
                             float sc = float(s_ptr[s_idx]);\n\
                             float wv[8];\n\
                             laminar_moe_metal::absvq_decode8_tg(s_cb, q_idx, q_sgn, sc, wv);\n\
                             for (uint t = 0u; t < bc; ++t) {{\n\
                                 device const bfloat* ht = expert_hidden + ulong(ts[t]) * ulong(p.hidden_dim) + c0 + lane * 8u;\n\
                                 bfloat4 a0 = *(device const bfloat4*)(ht);\n\
                                 bfloat4 a1 = *(device const bfloat4*)(ht + 4u);\n\
                                 float x[8] = {{ float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) }};\n\
                                 if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(x, lane);\n\
                                 acc[t] += laminar_moe_metal::dot8_f32(wv, x);\n\
                             }}\n\
                         }}\n\
                         for (uint t = 0u; t < bc; ++t) {{\n\
                             float v = simd_sum(acc[t]);\n\
                             if (lane == 0u) s_tot[sg][lt[t]] = fma(v, topk_weights[ts[t]], s_tot[sg][lt[t]]);\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (lane < tc) {{\n\
                     latent_out[ulong(t_base + lane) * ulong(p.latent_dim) + ulong(out_d)] = bfloat(s_tot[sg][lane]);\n\
                 }}\n\
             }}",
            spec.weight_enc.keyword()
        );
        return [
            u32::try_from(spec.hidden_dim.div_ceil(4))
                .unwrap_or(1)
                .max(1),
            1,
            1,
        ];
    }
    if spec.weight_enc == MoeWeightEnc::AbsVq4d256 {
        let _ = writeln!(
            out,
            "\n// Composable MoE IR (CSR multi-token T_TILE=8 weight-reuse W2+Combine, 0-atomic deterministic, weight = absvq_4d256, TG LUT)\n\
             kernel void {sym}(\n\
                 {sig}\n\
             ) {{\n\
                 uint t_base = tgid.y * 8u;\n\
                 if (t_base >= p.num_tokens || p.topk == 0u) return;\n\
                 threadgroup float4 s_cb[256];\n\
                 threadgroup float s_tot[4][8];\n\
                 for (uint i = tid; i < 256u; i += 128u) {{\n\
                     uchar4 b = *(device const uchar4*)(cb_u8 + i * 4u);\n\
                     s_cb[i] = float4(b) * 0.015625f;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 uint out_d = tgid.x * 4u + sg;\n\
                 if (out_d >= p.latent_dim) return;\n\
                 uint tc = min(8u, p.num_tokens - t_base);\n\
                 uint t_end = t_base + tc;\n\
                 if (lane < 8u) s_tot[sg][lane] = 0.0f;\n\
                 simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 uint n_uniq = num_unique_out[0];\n\
                 uint n_chunks = p.hidden_dim >> 8u;\n\
                 uint row_bytes = n_chunks * 96u;\n\
                 uint row_scales = p.hidden_dim >> p.group_shift;\n\
                 for (uint u = 0u; u < n_uniq; ++u) {{\n\
                     uint expert_id = unique_expert_ids[u];\n\
                     uint start = csr_offsets[u];\n\
                     uint end = csr_offsets[u + 1u];\n\
                     ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);\n\
                     device const uchar* q_ptr = w2_q + expert_row * ulong(row_bytes);\n\
                     device const half* s_ptr = w2_s + expert_row * ulong(row_scales);\n\
                     uint idx = start;\n\
                     while (idx < end) {{\n\
                         uint ts[8];\n\
                         uint lt[8];\n\
                         uint bc = 0u;\n\
                         while (idx < end && bc < 8u) {{\n\
                             uint tsv = sorted_tok_slot[idx++];\n\
                             uint tok = tsv / p.topk;\n\
                             if (tok >= t_base && tok < t_end) {{\n\
                                 ts[bc] = tsv;\n\
                                 lt[bc] = tok - t_base;\n\
                                 bc += 1u;\n\
                             }}\n\
                         }}\n\
                         if (bc == 0u) break;\n\
                         float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n\
                         for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                             uint c0 = ch << 8u;\n\
                             device const uchar* ch_q = q_ptr + ulong(ch) * 96ul;\n\
                             uint idxs = uint(*(device const ushort*)(ch_q + lane * 2u));\n\
                             uint s_idx = (c0 + lane * 8u) >> p.group_shift;\n\
                             float sc = float(s_ptr[s_idx]);\n\
                             float wv[8];\n\
                             laminar_moe_metal::absvq_decode4x2_tg(s_cb, idxs & 0xffu, idxs >> 8u, uint(ch_q[64u + lane]), sc, wv);\n\
                             for (uint t = 0u; t < bc; ++t) {{\n\
                                 device const bfloat* ht = expert_hidden + ulong(ts[t]) * ulong(p.hidden_dim) + c0 + lane * 8u;\n\
                                 bfloat4 a0 = *(device const bfloat4*)(ht);\n\
                                 bfloat4 a1 = *(device const bfloat4*)(ht + 4u);\n\
                                 float x[8] = {{ float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) }};\n\
                                 if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(x, lane);\n\
                                 acc[t] += laminar_moe_metal::dot8_f32(wv, x);\n\
                             }}\n\
                         }}\n\
                         for (uint t = 0u; t < bc; ++t) {{\n\
                             float v = simd_sum(acc[t]);\n\
                             if (lane == 0u) s_tot[sg][lt[t]] = fma(v, topk_weights[ts[t]], s_tot[sg][lt[t]]);\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (lane < tc) {{\n\
                     latent_out[ulong(t_base + lane) * ulong(p.latent_dim) + ulong(out_d)] = bfloat(s_tot[sg][lane]);\n\
                 }}\n\
             }}"
        );
        return [
            u32::try_from(spec.hidden_dim.div_ceil(4))
                .unwrap_or(1)
                .max(1),
            1,
            1,
        ];
    }
    let body = match spec.weight_enc {
        MoeWeightEnc::Nvfp4Pe => {
            r"    uint n_blocks16 = p.hidden_dim >> 4u;
    uint row_q_bytes = p.hidden_dim >> 1u;
    uint lane_blk = lane >> 2u;
    uint lane_sub = (lane & 3u) * 2u;
    uint lane_x = (lane & 3u) * 4u;
    for (uint u = 0u; u < n_uniq; ++u) {
        uint expert_id = unique_expert_ids[u];
        uint start = csr_offsets[u];
        uint end = csr_offsets[u + 1u];
        ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);
        device const uchar* q_ptr = w2_q + expert_row * ulong(row_q_bytes);
        device const uchar* s_ptr = w2_s + expert_row * ulong(n_blocks16);
        float gs = w_gs2[expert_id];
        uint idx = start;
        while (idx < end) {
            uint ts0 = 0u, ts1 = 0u, ts2 = 0u, ts3 = 0u;
            uint lt0 = 0u, lt1 = 0u, lt2 = 0u, lt3 = 0u;
            uint bc = 0u;
            while (idx < end && bc < 4u) {
                uint ts = sorted_tok_slot[idx++];
                uint tok = ts / p.topk;
                if (tok >= t_base && tok < t_end) {
                    uint lt = tok - t_base;
                    if (bc == 0u) { ts0 = ts; lt0 = lt; }
                    else if (bc == 1u) { ts1 = ts; lt1 = lt; }
                    else if (bc == 2u) { ts2 = ts; lt2 = lt; }
                    else { ts3 = ts; lt3 = lt; }
                    bc += 1u;
                }
            }
            if (bc == 0u) break;
            device const bfloat* h0 = expert_hidden + ulong(ts0) * ulong(p.hidden_dim);
            device const bfloat* h1 = expert_hidden + ulong(ts1) * ulong(p.hidden_dim);
            device const bfloat* h2 = expert_hidden + ulong(ts2) * ulong(p.hidden_dim);
            device const bfloat* h3 = expert_hidden + ulong(ts3) * ulong(p.hidden_dim);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint b0 = 0u; b0 < n_blocks16; b0 += 8u) {
                uint b = b0 + lane_blk;
                if (b < n_blocks16) {
                    float sc = ::e4m3_to_f32(s_ptr[b]);
                    uchar b_lo = q_ptr[b * 8u + lane_sub];
                    uchar b_hi = q_ptr[b * 8u + lane_sub + 1u];
                    float4 wv = float4(laminar_metal::E2M1_LUT[b_lo & 0xFu], laminar_metal::E2M1_LUT[b_lo >> 4u], laminar_metal::E2M1_LUT[b_hi & 0xFu], laminar_metal::E2M1_LUT[b_hi >> 4u]) * sc;
                    uint hoff = b * 16u + lane_x;
                    acc0 += dot(wv, float4(*(device const bfloat4*)(h0 + hoff)));
                    if (bc >= 2u) acc1 += dot(wv, float4(*(device const bfloat4*)(h1 + hoff)));
                    if (bc >= 3u) acc2 += dot(wv, float4(*(device const bfloat4*)(h2 + hoff)));
                    if (bc >= 4u) acc3 += dot(wv, float4(*(device const bfloat4*)(h3 + hoff)));
                }
            }
            acc0 = simd_sum(acc0);
            if (bc >= 2u) acc1 = simd_sum(acc1);
            if (bc >= 3u) acc2 = simd_sum(acc2);
            if (bc >= 4u) acc3 = simd_sum(acc3);
            if (lane == 0u) {
                s_tot[sg][lt0] = fma(acc0, topk_weights[ts0] * gs, s_tot[sg][lt0]);
                if (bc >= 2u) s_tot[sg][lt1] = fma(acc1, topk_weights[ts1] * gs, s_tot[sg][lt1]);
                if (bc >= 3u) s_tot[sg][lt2] = fma(acc2, topk_weights[ts2] * gs, s_tot[sg][lt2]);
                if (bc >= 4u) s_tot[sg][lt3] = fma(acc3, topk_weights[ts3] * gs, s_tot[sg][lt3]);
            }
        }
    }"
        }
        MoeWeightEnc::Mxfp4 => {
            r"    uint n_blocks = p.hidden_dim >> 5u;
    uint row_q_bytes = p.hidden_dim >> 1u;
    uint lane_blk = lane >> 3u;
    uint lane_in_blk = (lane & 7u) * 2u;
    uint lane_x_off = (lane & 7u) * 4u;
    for (uint u = 0u; u < n_uniq; ++u) {
        uint expert_id = unique_expert_ids[u];
        uint start = csr_offsets[u];
        uint end = csr_offsets[u + 1u];
        ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);
        device const uchar* q_ptr = w2_q + expert_row * ulong(row_q_bytes);
        device const uchar* s_ptr = w2_s + expert_row * ulong(n_blocks);
        uint idx = start;
        while (idx < end) {
            uint ts0 = 0u, ts1 = 0u, ts2 = 0u, ts3 = 0u;
            uint lt0 = 0u, lt1 = 0u, lt2 = 0u, lt3 = 0u;
            uint bc = 0u;
            while (idx < end && bc < 4u) {
                uint ts = sorted_tok_slot[idx++];
                uint tok = ts / p.topk;
                if (tok >= t_base && tok < t_end) {
                    uint lt = tok - t_base;
                    if (bc == 0u) { ts0 = ts; lt0 = lt; }
                    else if (bc == 1u) { ts1 = ts; lt1 = lt; }
                    else if (bc == 2u) { ts2 = ts; lt2 = lt; }
                    else { ts3 = ts; lt3 = lt; }
                    bc += 1u;
                }
            }
            if (bc == 0u) break;
            device const bfloat* h0 = expert_hidden + ulong(ts0) * ulong(p.hidden_dim);
            device const bfloat* h1 = expert_hidden + ulong(ts1) * ulong(p.hidden_dim);
            device const bfloat* h2 = expert_hidden + ulong(ts2) * ulong(p.hidden_dim);
            device const bfloat* h3 = expert_hidden + ulong(ts3) * ulong(p.hidden_dim);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint b0 = 0u; b0 < n_blocks; b0 += 4u) {
                uint b = b0 + lane_blk;
                if (b < n_blocks) {
                    float sc = laminar_moe_metal::e8m0_to_float(s_ptr[b]);
                    uint q_off = b * 16u + lane_in_blk;
                    uchar b0_q = q_ptr[q_off], b1_q = q_ptr[q_off + 1u];
                    float4 wv = float4(laminar_metal::E2M1_LUT[b0_q & 0xFu], laminar_metal::E2M1_LUT[b0_q >> 4u], laminar_metal::E2M1_LUT[b1_q & 0xFu], laminar_metal::E2M1_LUT[b1_q >> 4u]) * sc;
                    uint hoff = b * 32u + lane_x_off;
                    acc0 += dot(wv, float4(*(device const bfloat4*)(h0 + hoff)));
                    if (bc >= 2u) acc1 += dot(wv, float4(*(device const bfloat4*)(h1 + hoff)));
                    if (bc >= 3u) acc2 += dot(wv, float4(*(device const bfloat4*)(h2 + hoff)));
                    if (bc >= 4u) acc3 += dot(wv, float4(*(device const bfloat4*)(h3 + hoff)));
                }
            }
            acc0 = simd_sum(acc0);
            if (bc >= 2u) acc1 = simd_sum(acc1);
            if (bc >= 3u) acc2 = simd_sum(acc2);
            if (bc >= 4u) acc3 = simd_sum(acc3);
            if (lane == 0u) {
                s_tot[sg][lt0] = fma(acc0, topk_weights[ts0], s_tot[sg][lt0]);
                if (bc >= 2u) s_tot[sg][lt1] = fma(acc1, topk_weights[ts1], s_tot[sg][lt1]);
                if (bc >= 3u) s_tot[sg][lt2] = fma(acc2, topk_weights[ts2], s_tot[sg][lt2]);
                if (bc >= 4u) s_tot[sg][lt3] = fma(acc3, topk_weights[ts3], s_tot[sg][lt3]);
            }
        }
    }"
        }
        MoeWeightEnc::AbsVq4d256 => {
            r"    uint n_chunks = p.hidden_dim >> 8u;
    uint row_bytes = n_chunks * 96u;
    uint row_scales = p.hidden_dim >> p.group_shift;
    for (uint u = 0u; u < n_uniq; ++u) {
        uint expert_id = unique_expert_ids[u];
        uint start = csr_offsets[u];
        uint end = csr_offsets[u + 1u];
        ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);
        device const uchar* q_ptr = w2_q + expert_row * ulong(row_bytes);
        device const half* s_ptr = w2_s + expert_row * ulong(row_scales);
        uint idx = start;
        while (idx < end) {
            uint ts0 = 0u, ts1 = 0u, ts2 = 0u, ts3 = 0u;
            uint lt0 = 0u, lt1 = 0u, lt2 = 0u, lt3 = 0u;
            uint bc = 0u;
            while (idx < end && bc < 4u) {
                uint ts = sorted_tok_slot[idx++];
                uint tok = ts / p.topk;
                if (tok >= t_base && tok < t_end) {
                    uint lt = tok - t_base;
                    if (bc == 0u) { ts0 = ts; lt0 = lt; }
                    else if (bc == 1u) { ts1 = ts; lt1 = lt; }
                    else if (bc == 2u) { ts2 = ts; lt2 = lt; }
                    else { ts3 = ts; lt3 = lt; }
                    bc += 1u;
                }
            }
            if (bc == 0u) break;
            device const bfloat* h0 = expert_hidden + ulong(ts0) * ulong(p.hidden_dim);
            device const bfloat* h1 = expert_hidden + ulong(ts1) * ulong(p.hidden_dim);
            device const bfloat* h2 = expert_hidden + ulong(ts2) * ulong(p.hidden_dim);
            device const bfloat* h3 = expert_hidden + ulong(ts3) * ulong(p.hidden_dim);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint ch = 0u; ch < n_chunks; ++ch) {
                uint c0 = ch << 8u;
                device const uchar* ch_q = q_ptr + ulong(ch) * 96ul;
                uint idxs = uint(*(device const ushort*)(ch_q + lane * 2u));
                uint s_idx = (c0 + lane * 8u) >> p.group_shift;
                float sc64 = float(s_ptr[s_idx]) * 0.015625f;
                float wv[8];
                laminar_moe_metal::absvq_decode4x2(cb_u8, idxs & 0xffu, idxs >> 8u, uint(ch_q[64u + lane]), sc64, wv);
                {
                    bfloat4 a0 = *(device const bfloat4*)(h0 + c0 + lane * 8u);
                    bfloat4 a1 = *(device const bfloat4*)(h0 + c0 + lane * 8u + 4u);
                    float x[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                    if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(x, lane);
                    acc0 += laminar_moe_metal::dot8_f32(wv, x);
                }
                if (bc >= 2u) {
                    bfloat4 a0 = *(device const bfloat4*)(h1 + c0 + lane * 8u);
                    bfloat4 a1 = *(device const bfloat4*)(h1 + c0 + lane * 8u + 4u);
                    float x[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                    if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(x, lane);
                    acc1 += laminar_moe_metal::dot8_f32(wv, x);
                }
                if (bc >= 3u) {
                    bfloat4 a0 = *(device const bfloat4*)(h2 + c0 + lane * 8u);
                    bfloat4 a1 = *(device const bfloat4*)(h2 + c0 + lane * 8u + 4u);
                    float x[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                    if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(x, lane);
                    acc2 += laminar_moe_metal::dot8_f32(wv, x);
                }
                if (bc >= 4u) {
                    bfloat4 a0 = *(device const bfloat4*)(h3 + c0 + lane * 8u);
                    bfloat4 a1 = *(device const bfloat4*)(h3 + c0 + lane * 8u + 4u);
                    float x[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                    if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(x, lane);
                    acc3 += laminar_moe_metal::dot8_f32(wv, x);
                }
            }
            acc0 = simd_sum(acc0);
            if (bc >= 2u) acc1 = simd_sum(acc1);
            if (bc >= 3u) acc2 = simd_sum(acc2);
            if (bc >= 4u) acc3 = simd_sum(acc3);
            if (lane == 0u) {
                s_tot[sg][lt0] = fma(acc0, topk_weights[ts0], s_tot[sg][lt0]);
                if (bc >= 2u) s_tot[sg][lt1] = fma(acc1, topk_weights[ts1], s_tot[sg][lt1]);
                if (bc >= 3u) s_tot[sg][lt2] = fma(acc2, topk_weights[ts2], s_tot[sg][lt2]);
                if (bc >= 4u) s_tot[sg][lt3] = fma(acc3, topk_weights[ts3], s_tot[sg][lt3]);
            }
        }
    }"
        }
        MoeWeightEnc::AbsVq4096 => {
            r"    uint n_chunks = p.hidden_dim >> 8u;
    uint row_bytes = n_chunks * 80u;
    uint row_scales = p.hidden_dim >> p.group_shift;
    uint pair_off = (lane >> 1u) * 3u;
    bool odd_lane = (lane & 1u) != 0u;
    for (uint u = 0u; u < n_uniq; ++u) {
        uint expert_id = unique_expert_ids[u];
        uint start = csr_offsets[u];
        uint end = csr_offsets[u + 1u];
        ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);
        device const uchar* q_ptr = w2_q + expert_row * ulong(row_bytes);
        device const half* s_ptr = w2_s + expert_row * ulong(row_scales);
        uint idx = start;
        while (idx < end) {
            uint ts0 = 0u, ts1 = 0u, ts2 = 0u, ts3 = 0u;
            uint lt0 = 0u, lt1 = 0u, lt2 = 0u, lt3 = 0u;
            uint bc = 0u;
            while (idx < end && bc < 4u) {
                uint ts = sorted_tok_slot[idx++];
                uint tok = ts / p.topk;
                if (tok >= t_base && tok < t_end) {
                    uint lt = tok - t_base;
                    if (bc == 0u) { ts0 = ts; lt0 = lt; }
                    else if (bc == 1u) { ts1 = ts; lt1 = lt; }
                    else if (bc == 2u) { ts2 = ts; lt2 = lt; }
                    else { ts3 = ts; lt3 = lt; }
                    bc += 1u;
                }
            }
            if (bc == 0u) break;
            device const bfloat* h0 = expert_hidden + ulong(ts0) * ulong(p.hidden_dim);
            device const bfloat* h1 = expert_hidden + ulong(ts1) * ulong(p.hidden_dim);
            device const bfloat* h2 = expert_hidden + ulong(ts2) * ulong(p.hidden_dim);
            device const bfloat* h3 = expert_hidden + ulong(ts3) * ulong(p.hidden_dim);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint ch = 0u; ch < n_chunks; ++ch) {
                uint c0 = ch << 8u;
                device const uchar* ch_q = q_ptr + ulong(ch) * 80ul;
                uint q_idx = odd_lane
                    ? ((uint(ch_q[pair_off + 1u]) >> 4u) | (uint(ch_q[pair_off + 2u]) << 4u))
                    : (uint(ch_q[pair_off]) | ((uint(ch_q[pair_off + 1u]) & 0x0fu) << 8u));
                uint s_idx = (c0 + lane * 8u) >> p.group_shift;
                float sc64 = float(s_ptr[s_idx]) * 0.015625f;
                float wv[8];
                laminar_moe_metal::absvq_decode8(cb_u8, q_idx, uint(ch_q[48u + lane]), sc64, wv);
                {
                    bfloat4 a0 = *(device const bfloat4*)(h0 + c0 + lane * 8u);
                    bfloat4 a1 = *(device const bfloat4*)(h0 + c0 + lane * 8u + 4u);
                    float x[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                    if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(x, lane);
                    acc0 += laminar_moe_metal::dot8_f32(wv, x);
                }
                if (bc >= 2u) {
                    bfloat4 a0 = *(device const bfloat4*)(h1 + c0 + lane * 8u);
                    bfloat4 a1 = *(device const bfloat4*)(h1 + c0 + lane * 8u + 4u);
                    float x[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                    if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(x, lane);
                    acc1 += laminar_moe_metal::dot8_f32(wv, x);
                }
                if (bc >= 3u) {
                    bfloat4 a0 = *(device const bfloat4*)(h2 + c0 + lane * 8u);
                    bfloat4 a1 = *(device const bfloat4*)(h2 + c0 + lane * 8u + 4u);
                    float x[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                    if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(x, lane);
                    acc2 += laminar_moe_metal::dot8_f32(wv, x);
                }
                if (bc >= 4u) {
                    bfloat4 a0 = *(device const bfloat4*)(h3 + c0 + lane * 8u);
                    bfloat4 a1 = *(device const bfloat4*)(h3 + c0 + lane * 8u + 4u);
                    float x[8] = { float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) };
                    if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(x, lane);
                    acc3 += laminar_moe_metal::dot8_f32(wv, x);
                }
            }
            acc0 = simd_sum(acc0);
            if (bc >= 2u) acc1 = simd_sum(acc1);
            if (bc >= 3u) acc2 = simd_sum(acc2);
            if (bc >= 4u) acc3 = simd_sum(acc3);
            if (lane == 0u) {
                s_tot[sg][lt0] = fma(acc0, topk_weights[ts0], s_tot[sg][lt0]);
                if (bc >= 2u) s_tot[sg][lt1] = fma(acc1, topk_weights[ts1], s_tot[sg][lt1]);
                if (bc >= 3u) s_tot[sg][lt2] = fma(acc2, topk_weights[ts2], s_tot[sg][lt2]);
                if (bc >= 4u) s_tot[sg][lt3] = fma(acc3, topk_weights[ts3], s_tot[sg][lt3]);
            }
        }
    }"
        }
        _ => unreachable!("unsupported Metal CSR W2+Combine weight encoding"),
    };
    let _ = writeln!(
        out,
        "// Composable MoE IR (CSR multi-token weight-reuse W2+Combine, 0-atomic deterministic, weight = {})\n\
         kernel void {sym}(\n\
             {sig}\n\
         ) {{\n\
             (void)tid;\n\
             threadgroup float s_tot[4][8];\n\
             uint out_d = tgid.x * 4u + sg;\n\
             uint t_base = tgid.y * 8u;\n\
             if (out_d >= p.latent_dim || t_base >= p.num_tokens || p.topk == 0u) return;\n\
             uint tc = min(8u, p.num_tokens - t_base);\n\
             uint t_end = t_base + tc;\n\
             if (lane < 8u) s_tot[sg][lane] = 0.0f;\n\
             simdgroup_barrier(mem_flags::mem_threadgroup);\n\
             uint n_uniq = num_unique_out[0];\n\
         {body}\n\
             simdgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (lane < tc) {{\n\
                 latent_out[ulong(t_base + lane) * ulong(p.latent_dim) + ulong(out_d)] = bfloat(s_tot[sg][lane]);\n\
             }}\n\
         }}",
        spec.weight_enc.keyword()
    );
    [
        u32::try_from(spec.hidden_dim.div_ceil(4))
            .unwrap_or(1)
            .max(1),
        1,
        1,
    ]
}
