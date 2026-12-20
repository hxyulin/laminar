//! GDN/SSM recurrence, causal Conv1D, and RoPE/QK-norm KV-write Vulkan GLSL codegen.

use std::fmt::Write as _;

use crate::dsl::{
    epilogue::EpilogueContext, epilogue::EpilogueRequirements, epilogue::emit_vulkan_epilogue,
    spec::KernelProgram, spec::QuantEncoding,
};

use super::{emit_common_preamble, emit_quant_helpers, glsl_out_elem};

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RecurrentGdnStep fields directly for GLSL codegen."
)]
pub(super) fn emit_recurrent_gdn(
    out: &mut String,
    head_dim: usize,
    num_heads: usize,
    num_k_heads: usize,
    l2_norm_qk: bool,
    gated_rmsnorm: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let threads = program.schedule.block_threads;
    let eff_k_heads = if num_k_heads == 0 {
        num_heads
    } else {
        num_k_heads
    };
    let head_ratio = (num_heads / eff_k_heads).max(1);

    // State buffer is read-modify-write -> NEVER `writeonly`!
    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer InQ {{ float q[]; }};\n\
         layout(std430, binding = 1) readonly buffer InK {{ float k[]; }};\n\
         layout(std430, binding = 2) readonly buffer InV {{ float v[]; }};\n\
         layout(std430, binding = 3) readonly buffer AlphaGate {{ float alpha_gate[]; }};\n\
         layout(std430, binding = 4) readonly buffer BetaGate {{ float beta_gate[]; }};\n\
         layout(std430, binding = 5) buffer RecurrentState {{ float state[]; }};\n\
         layout(std430, binding = 6) writeonly buffer OutY {{ float out_y[]; }};"
    );
    if gated_rmsnorm {
        let _ = writeln!(
            out,
            "layout(std430, binding = 7) readonly buffer ZGate {{ float z_gate[]; }};\n\
             layout(std430, binding = 8) readonly buffer NormWeight {{ float norm_weight[]; }};"
        );
    }
    let _ = writeln!(
        out,
        "shared float k_smem[{head_dim}];\n\
         shared float q_smem[{head_dim}];\n\
         shared float red_smem[64];"
    );
    if gated_rmsnorm {
        let _ = writeln!(out, "shared float o_smem[{head_dim}];");
    }
    out.push('\n');
    emit_quant_helpers(out);

    let _ = writeln!(
        out,
        "float wg_reduce_sum(float v) {{\n\
             uint sg = gl_SubgroupID;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint num_sg = gl_NumSubgroups;\n\
             v = subgroupAdd(v);\n\
             if (lane == 0u) red_smem[sg] = v;\n\
             barrier();\n\
             if (sg == 0u) {{\n\
                 float t = (lane < num_sg) ? red_smem[lane] : 0.0;\n\
                 t = subgroupAdd(t);\n\
                 if (lane == 0u) red_smem[0] = t;\n\
             }}\n\
             barrier();\n\
             float res = red_smem[0];\n\
             barrier();\n\
             return res;\n\
         }}\n\
         \n\
         void main() {{\n\
             const uint kHeadDim = {head_dim}u;\n\
             const uint kNumHeads = {num_heads}u;\n\
             const uint kHeadRatio = {head_ratio}u;\n\
             uint h = gl_WorkGroupID.x;\n\
             if (h >= kNumHeads) return;\n\
             uint k_head = h / kHeadRatio;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_smem[d] = k[k_head * kHeadDim + d];\n\
                 q_smem[d] = q[k_head * kHeadDim + d];\n\
             }}\n\
             barrier();"
    );

    if l2_norm_qk {
        let _ = writeln!(
            out,
            "    float k_sq = 0.0;\n\
             float q_sq = 0.0;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_sq = fma(k_smem[d], k_smem[d], k_sq);\n\
                 q_sq = fma(q_smem[d], q_smem[d], q_sq);\n\
             }}\n\
             float inv_k = inversesqrt(wg_reduce_sum(k_sq) + 1.0e-6);\n\
             float inv_q = inversesqrt(wg_reduce_sum(q_sq) + 1.0e-6);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_smem[d] *= inv_k;\n\
                 q_smem[d] *= inv_q;\n\
             }}\n\
             barrier();"
        );
    }

    let _ = writeln!(
        out,
        "    float alpha = alpha_gate[h];\n\
         float beta = beta_gate[h];\n\
         for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
             uint s_base = (h * kHeadDim + row) * kHeadDim;\n\
             float pred = 0.0;\n\
             for (uint col = 0u; col < kHeadDim; ++col) {{\n\
                 pred = fma(alpha * state[s_base + col], k_smem[col], pred);\n\
             }}\n\
             float delta = beta * (v[h * kHeadDim + row] - pred);\n\
             float val = 0.0;\n\
             for (uint col = 0u; col < kHeadDim; ++col) {{\n\
                 float s_new = fma(delta, k_smem[col], alpha * state[s_base + col]);\n\
                 state[s_base + col] = s_new;\n\
                 val = fma(s_new, q_smem[col], val);\n\
             }}"
    );
    if gated_rmsnorm {
        let _ = writeln!(
            out,
            "        o_smem[row] = val;\n\
             }}\n\
             barrier();\n\
             float o_sq = 0.0;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 o_sq = fma(o_smem[d], o_smem[d], o_sq);\n\
             }}\n\
             float inv_rms = inversesqrt(wg_reduce_sum(o_sq) / float(kHeadDim) + 1.0e-6);\n\
             for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
                 float z_val = z_gate[h * kHeadDim + row];\n\
                 float val = o_smem[row] * inv_rms * norm_weight[row] * silu_f32(z_val);\n\
                 uint out_idx = h * kHeadDim + row;"
        );
    } else {
        let _ = writeln!(out, "        uint out_idx = h * kHeadDim + row;");
    }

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
    [num_heads as u32, 1, 1]
}

pub(super) fn emit_causal_conv1d(
    out: &mut String,
    channels: usize,
    kernel_size: usize,
    silu: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let effective_out = req.quantize_out.unwrap_or(act_enc);
    let out_elem = glsl_out_elem(effective_out);
    let grid_x = (channels as u32).div_ceil(program.schedule.block_threads);
    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer InX {{ float x[]; }};\n\
         layout(std430, binding = 1) readonly buffer Weight {{ float weight[]; }};\n\
         layout(std430, binding = 2) readonly buffer Bias {{ float bias[]; }};\n\
         layout(std430, binding = 3) buffer ConvState {{ float conv_state[]; }};\n\
         layout(std430, binding = 4) writeonly buffer OutY {{ {out_elem} out_y[]; }};\n"
    );
    emit_quant_helpers(out);
    let _ = writeln!(
        out,
        "void main() {{\n\
             const uint kChannels = {channels}u;\n\
             const uint kKernelSize = {kernel_size}u;\n\
             uint c = gl_GlobalInvocationID.x;\n\
             if (c >= kChannels) return;\n\
             float acc = bias[c];\n\
             uint w_base = c * kKernelSize;"
    );
    if kernel_size > 1 {
        let state_len = kernel_size - 1;
        let _ = writeln!(
            out,
            "    uint st_base = c * {state_len}u;\n\
             for (uint k = 0u; k < {state_len}u; ++k) {{\n\
                 float s_k = conv_state[st_base + k];\n\
                 acc = fma(s_k, weight[w_base + k], acc);\n\
                 if (k + 1u < {state_len}u) {{\n\
                     conv_state[st_base + k] = conv_state[st_base + k + 1u];\n\
                 }}\n\
             }}\n\
             float x_cur = x[c];\n\
             acc = fma(x_cur, weight[w_base + {state_len}u], acc);\n\
             conv_state[st_base + {}u] = x_cur;",
            state_len - 1
        );
    } else {
        let _ = writeln!(
            out,
            "    float x_cur = x[c];\n\
             acc = fma(x_cur, weight[w_base], acc);"
        );
    }
    if silu {
        let _ = writeln!(out, "    acc = silu_f32(acc);");
    }
    let epilogue_ctx = EpilogueContext {
        acc: "acc",
        gate: "acc",
        outer_scale: "1.0",
        residual_expr: "0.0",
        bias_expr: "0.0",
        scatter_weight: "1.0",
        out_buf: "out_y",
        out_scale_buf: "out_y",
        out_idx: "c",
        default_out_enc: effective_out,
        indent: "    ",
    };
    out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "}}");
    [grid_x, 1, 1]
}

pub(super) fn emit_recurrent_ssm(
    out: &mut String,
    num_heads: usize,
    head_dim: usize,
    d_state: usize,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let threads = program.schedule.block_threads;
    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer InX {{ float x[]; }};\n\
         layout(std430, binding = 1) readonly buffer DtIn {{ float dt_in[]; }};\n\
         layout(std430, binding = 2) readonly buffer DtBias {{ float dt_bias[]; }};\n\
         layout(std430, binding = 3) readonly buffer AParam {{ float a_param[]; }};\n\
         layout(std430, binding = 4) readonly buffer BIn {{ float b_in[]; }};\n\
         layout(std430, binding = 5) readonly buffer CIn {{ float c_in[]; }};\n\
         layout(std430, binding = 6) readonly buffer DSkip {{ float d_skip[]; }};\n\
         layout(std430, binding = 7) buffer SsmState {{ float state[]; }};\n\
         layout(std430, binding = 8) writeonly buffer OutY {{ float out_y[]; }};\n\
         shared float b_smem[{d_state}];\n\
         shared float c_smem[{d_state}];\n"
    );
    emit_quant_helpers(out);
    let _ = writeln!(
        out,
        "void main() {{\n\
             const uint kNumHeads = {num_heads}u;\n\
             const uint kHeadDim = {head_dim}u;\n\
             const uint kDState = {d_state}u;\n\
             uint h = gl_WorkGroupID.x;\n\
             if (h >= kNumHeads) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             for (uint s = tid; s < kDState; s += {threads}u) {{\n\
                 b_smem[s] = b_in[h * kDState + s];\n\
                 c_smem[s] = c_in[h * kDState + s];\n\
             }}\n\
             barrier();\n\
             float dt = softplus_f32(dt_in[h] + dt_bias[h]);\n\
             float decay = exp(a_param[h] * dt);\n\
             float d_val = d_skip[h];\n\
             for (uint p = tid; p < kHeadDim; p += {threads}u) {{\n\
                 float x_val = x[h * kHeadDim + p];\n\
                 float dt_x = dt * x_val;\n\
                 uint s_base = (h * kHeadDim + p) * kDState;\n\
                 float y = d_val * x_val;\n\
                 for (uint s = 0u; s < kDState; ++s) {{\n\
                     float h_new = fma(dt_x, b_smem[s], decay * state[s_base + s]);\n\
                     state[s_base + s] = h_new;\n\
                     y = fma(c_smem[s], h_new, y);\n\
                 }}\n\
                 uint out_idx = h * kHeadDim + p;"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "y",
        gate: "y",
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
    [num_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RopeQkNormKvWrite fields directly for GLSL codegen."
)]
pub(super) fn emit_rope_qknorm_kv_write(
    out: &mut String,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    rot_dim: usize,
    rope_theta: f32,
    one_plus_weight: bool,
    qk_norm: bool,
    kv_enc: QuantEncoding,
    program: &KernelProgram,
    _req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let is_8bit_kv = matches!(
        kv_enc,
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8
    );
    let kv_ty = if is_8bit_kv { "uint" } else { "float" };
    let kv_quant_max = if kv_enc == QuantEncoding::Int8 {
        "127.0"
    } else {
        "448.0"
    };
    let kv_quant_fn = if kv_enc == QuantEncoding::Int8 {
        "f32_to_i8_bits"
    } else {
        "f32_to_fp8_e4m3_bits"
    };
    let threads = program.schedule.block_threads;

    let _ = writeln!(
        out,
        "layout(std430, binding = 0) buffer InOutQ {{ float q[]; }};\n\
         layout(std430, binding = 1) readonly buffer InK {{ float k[]; }};\n\
         layout(std430, binding = 2) readonly buffer InV {{ float v[]; }};"
    );
    let mut next_binding = 3usize;
    if qk_norm {
        let _ = writeln!(
            out,
            "layout(std430, binding = {next_binding}) readonly buffer QNormW {{ float q_norm_w[]; }};"
        );
        next_binding += 1;
        let _ = writeln!(
            out,
            "layout(std430, binding = {next_binding}) readonly buffer KNormW {{ float k_norm_w[]; }};"
        );
        next_binding += 1;
    }
    let _ = writeln!(
        out,
        "layout(std430, binding = {next_binding}) buffer KCache {{ {kv_ty} k_cache[]; }};\n\
         layout(std430, binding = {}) buffer VCache {{ {kv_ty} v_cache[]; }};\n\
         layout(std430, binding = {}) buffer KvScales {{ float kv_scales[]; }};\n\
         layout(push_constant) uniform Params {{ uint pos; float eps; }} pc;\n\
         shared float vec_smem[{head_dim}];\n\
         shared float v_smem[{head_dim}];\n\
         shared float red_smem[64];\n",
        next_binding + 1,
        next_binding + 2
    );
    emit_quant_helpers(out);

    let _ = writeln!(
        out,
        "float wg_reduce_sum(float val) {{\n\
             uint sg = gl_SubgroupID;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint num_sg = gl_NumSubgroups;\n\
             val = subgroupAdd(val);\n\
             if (lane == 0u) red_smem[sg] = val;\n\
             barrier();\n\
             if (sg == 0u) {{\n\
                 float t = (lane < num_sg) ? red_smem[lane] : 0.0;\n\
                 t = subgroupAdd(t);\n\
                 if (lane == 0u) red_smem[0] = t;\n\
             }}\n\
             barrier();\n\
             float res = red_smem[0];\n\
             barrier();\n\
             return res;\n\
         }}\n\
         \n\
         float wg_reduce_max(float val) {{\n\
             uint sg = gl_SubgroupID;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint num_sg = gl_NumSubgroups;\n\
             val = subgroupMax(val);\n\
             if (lane == 0u) red_smem[sg] = val;\n\
             barrier();\n\
             if (sg == 0u) {{\n\
                 float t = (lane < num_sg) ? red_smem[lane] : -1.0e30;\n\
                 t = subgroupMax(t);\n\
                 if (lane == 0u) red_smem[0] = t;\n\
             }}\n\
             barrier();\n\
             float res = red_smem[0];\n\
             barrier();\n\
             return res;\n\
         }}\n\
         \n\
         void main() {{\n\
             const uint kHeadDim = {head_dim}u;\n\
             const uint kNumQHeads = {num_q_heads}u;\n\
             const uint kNumKvHeads = {num_kv_heads}u;\n\
             const uint kRotDim = {rot_dim}u;\n\
             const uint kHalfRot = kRotDim / 2u;\n\
             const float kRopeTheta = {rope_theta:?};\n\
             uint head_idx = gl_WorkGroupID.x;\n\
             if (head_idx >= kNumQHeads + kNumKvHeads) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             bool is_q = head_idx < kNumQHeads;\n\
             uint local_h = is_q ? head_idx : (head_idx - kNumQHeads);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 vec_smem[d] = is_q ? q[local_h * kHeadDim + d] : k[local_h * kHeadDim + d];\n\
             }}\n\
             barrier();"
    );

    if qk_norm {
        let q_w = if one_plus_weight {
            "(1.0 + q_norm_w[d])"
        } else {
            "q_norm_w[d]"
        };
        let k_w = if one_plus_weight {
            "(1.0 + k_norm_w[d])"
        } else {
            "k_norm_w[d]"
        };
        let _ = writeln!(
            out,
            "    float sq = 0.0;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 sq = fma(vec_smem[d], vec_smem[d], sq);\n\
             }}\n\
             float inv_rms = inversesqrt(wg_reduce_sum(sq) / float(kHeadDim) + pc.eps);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 float w = is_q ? {q_w} : {k_w};\n\
                 vec_smem[d] *= inv_rms * w;\n\
             }}\n\
             barrier();"
        );
    }

    if rot_dim > 0 {
        let _ = writeln!(
            out,
            "    for (uint i = tid; i < kHalfRot; i += {threads}u) {{\n\
                 float freq = pow(kRopeTheta, -2.0 * float(i) / float(kRotDim));\n\
                 float angle = float(pc.pos) * freq;\n\
                 float s = sin(angle);\n\
                 float c = cos(angle);\n\
                 float x0 = vec_smem[i];\n\
                 float x1 = vec_smem[i + kHalfRot];\n\
                 vec_smem[i] = fma(x0, c, -x1 * s);\n\
                 vec_smem[i + kHalfRot] = fma(x0, s, x1 * c);\n\
             }}\n\
             barrier();"
        );
    }

    let _ = writeln!(
        out,
        "    if (is_q) {{\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 q[local_h * kHeadDim + d] = vec_smem[d];\n\
             }}\n\
         }} else {{\n\
             uint kv_base = (pc.pos * kNumKvHeads + local_h) * kHeadDim;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 v_smem[d] = v[local_h * kHeadDim + d];\n\
             }}\n\
             barrier();"
    );

    if is_8bit_kv {
        let _ = writeln!(
            out,
            "        float local_max = 0.0;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 local_max = max(local_max, max(abs(vec_smem[d]), abs(v_smem[d])));\n\
             }}\n\
             float amax = wg_reduce_max(local_max);\n\
             float sc = max(amax / {kv_quant_max}, 1.0e-6);\n\
             float inv_sc = 1.0 / sc;\n\
             if (tid == 0u) {{\n\
                 kv_scales[pc.pos * kNumKvHeads + local_h] = sc;\n\
             }}\n\
             for (uint d4 = tid * 4u; d4 + 3u < kHeadDim; d4 += {threads}u * 4u) {{\n\
                 uint pk = {kv_quant_fn}(vec_smem[d4] * inv_sc)\n\
                         | ({kv_quant_fn}(vec_smem[d4 + 1u] * inv_sc) << 8u)\n\
                         | ({kv_quant_fn}(vec_smem[d4 + 2u] * inv_sc) << 16u)\n\
                         | ({kv_quant_fn}(vec_smem[d4 + 3u] * inv_sc) << 24u);\n\
                 uint pv = {kv_quant_fn}(v_smem[d4] * inv_sc)\n\
                         | ({kv_quant_fn}(v_smem[d4 + 1u] * inv_sc) << 8u)\n\
                         | ({kv_quant_fn}(v_smem[d4 + 2u] * inv_sc) << 16u)\n\
                         | ({kv_quant_fn}(v_smem[d4 + 3u] * inv_sc) << 24u);\n\
                 k_cache[(kv_base + d4) >> 2u] = pk;\n\
                 v_cache[(kv_base + d4) >> 2u] = pv;\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "        if (tid == 0u) {{\n\
                 kv_scales[pc.pos * kNumKvHeads + local_h] = 1.0;\n\
             }}\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_cache[kv_base + d] = vec_smem[d];\n\
                 v_cache[kv_base + d] = v_smem[d];\n\
             }}"
        );
    }
    let _ = writeln!(out, "    }}\n}}");
    [(num_q_heads + num_kv_heads) as u32, 1, 1]
}
