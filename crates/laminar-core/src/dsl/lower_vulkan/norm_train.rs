//! Normalization, elementwise, embedding, softmax, quantize, and backward/training Vulkan GLSL codegen.

use std::fmt::Write as _;

use crate::{
    dsl::{
        epilogue::EpilogueContext, epilogue::EpilogueRequirements, epilogue::emit_vulkan_epilogue,
        spec::KernelProgram, spec::QuantEncoding,
    },
    graph::{PointwiseOp, PointwiseStep},
};

use super::{emit_common_preamble, emit_quant_helpers};

pub(super) fn emit_rms_norm(
    out: &mut String,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    residual_add: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let effective_out = req.quantize_out.unwrap_or(QuantEncoding::F32);
    let out_ty = if matches!(effective_out, QuantEncoding::Mxfp8 | QuantEncoding::Fp8E4m3) {
        "uint"
    } else {
        "float"
    };
    let x_qual = if residual_add {
        "buffer"
    } else {
        "readonly buffer"
    };
    let weight_expr = if one_plus_weight {
        "1.0 + weight[c]"
    } else {
        "weight[c]"
    };

    let _ = writeln!(
        out,
        "layout(std430, binding = 0) {x_qual} InX {{ float x[]; }};\n\
         layout(std430, binding = 1) readonly buffer Weight {{ float weight[]; }};\n\
         layout(std430, binding = 2) readonly buffer Residual {{ float residual[]; }};\n\
         layout(std430, binding = 3) writeonly buffer OutY {{ {out_ty} out_y[]; }};\n\
         layout(std430, binding = 4) writeonly buffer OutScales {{ uint out_scales[]; }};\n\
         layout(push_constant) uniform Params {{ uint rows; uint hidden; }} pc;\n\
         shared float sg_sums[32];\n"
    );
    emit_quant_helpers(out);

    let _ = writeln!(
        out,
        "void main() {{\n\
             const uint kDefaultHidden = {hidden}u;\n\
             const float kEps = {eps:.8e};\n\
             uint row = gl_WorkGroupID.x;\n\
             if (row >= pc.rows) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint base = row * pc.hidden;\n\
             float sum_sq = 0.0;\n\
             for (uint c = tid; c < pc.hidden; c += {}u) {{\n\
                 float xv = x[base + c];",
        program.schedule.block_threads
    );
    if residual_add {
        let _ = writeln!(
            out,
            "        xv += residual[base + c];\n\
             x[base + c] = xv;"
        );
    }
    let _ = writeln!(
        out,
        "        sum_sq = fma(xv, xv, sum_sq);\n\
         }}\n\
         float ss = subgroupAdd(sum_sq);\n\
         if (subgroupElect()) sg_sums[gl_SubgroupID] = ss;\n\
         barrier();\n\
         float total_sq = (gl_SubgroupInvocationID < gl_NumSubgroups) ? sg_sums[gl_SubgroupInvocationID] : 0.0;\n\
         total_sq = subgroupAdd(total_sq);\n\
         float inv_rms = inversesqrt(total_sq / float(pc.hidden) + kEps);\n\
         for (uint c = tid; c < pc.hidden; c += {}u) {{\n\
             uint out_idx = base + c;\n\
             float val = x[out_idx] * inv_rms * ({weight_expr});",
        program.schedule.block_threads
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0",
        residual_expr: "0.0",
        bias_expr: "0.0",
        scatter_weight: "1.0",
        out_buf: "out_y",
        out_scale_buf: "out_scales",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "        ",
    };
    out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [1, 1, 1]
}

pub(super) fn emit_cross_entropy_loss(
    out: &mut String,
    vocab_size: usize,
    backward: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let threads = program.schedule.block_threads.max(1);
    let bwd_lit = if backward { "true" } else { "false" };
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer LogitsData {{ float logits[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer TargetsData {{ uint targets[]; }};\n\
         layout(std430, set = 0, binding = 2) writeonly buffer LossData {{ float loss_out[]; }};\n\
         layout(std430, set = 0, binding = 3) writeonly buffer DLogitsData {{ float d_logits[]; }};\n\
         layout(push_constant) uniform Push {{\n\
             uint num_rows;\n\
             uint vocab_size;\n\
             uint ignore_index;\n\
             float grad_scale;\n\
         }} pc;\n\
         shared float s_max[32];\n\
         shared float s_sum[32];\n\
         void main() {{\n\
             const bool kBackward = {bwd_lit};\n\
             const uint kDefaultV = {vocab_size}u;\n\
             uint row = gl_WorkGroupID.x;\n\
             if (row >= pc.num_rows) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint V = pc.vocab_size > 0u ? pc.vocab_size : kDefaultV;\n\
             uint tgt = targets[row];\n\
             uint base = row * V;\n\
             if (tgt == pc.ignore_index || tgt >= V) {{\n\
                 if (tid == 0u) loss_out[row] = 0.0;\n\
                 if (kBackward) {{\n\
                     for (uint c = tid; c < V; c += {threads}u) d_logits[base + c] = 0.0;\n\
                 }}\n\
                 return;\n\
             }}\n\
             float lmax = -1e30;\n\
             for (uint c = tid; c < V; c += {threads}u) lmax = max(lmax, logits[base + c]);\n\
             float sm = subgroupMax(lmax);\n\
             if (subgroupElect()) s_max[gl_SubgroupID] = sm;\n\
             barrier();\n\
             float rmax = -1e30;\n\
             for (uint s = 0u; s < gl_NumSubgroups; ++s) rmax = max(rmax, s_max[s]);\n\
             float lsum = 0.0;\n\
             for (uint c = tid; c < V; c += {threads}u) lsum += exp(logits[base + c] - rmax);\n\
             float ss = subgroupAdd(lsum);\n\
             if (subgroupElect()) s_sum[gl_SubgroupID] = ss;\n\
             barrier();\n\
             float sum_exp = 0.0;\n\
             for (uint s = 0u; s < gl_NumSubgroups; ++s) sum_exp += s_sum[s];\n\
             if (tid == 0u) loss_out[row] = rmax + log(sum_exp) - logits[base + tgt];\n\
             if (kBackward) {{\n\
                 float inv_s = 1.0 / sum_exp;\n\
                 for (uint c = tid; c < V; c += {threads}u) {{\n\
                     float p = exp(logits[base + c] - rmax) * inv_s;\n\
                     d_logits[base + c] = (c == tgt ? (p - 1.0) : p) * pc.grad_scale;\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

pub(super) fn emit_rms_norm_bwd(
    out: &mut String,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let threads = program.schedule.block_threads.max(1);
    let opw_lit = if one_plus_weight { "true" } else { "false" };
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer DYData {{ float d_y[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer XData {{ float x[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer WData {{ float weight[]; }};\n\
         layout(std430, set = 0, binding = 3) writeonly buffer DXData {{ float d_x[]; }};\n\
         layout(std430, set = 0, binding = 4) buffer DWData {{ uint d_w_bits[]; }};\n\
         layout(push_constant) uniform Push {{\n\
             uint num_rows;\n\
             uint hidden;\n\
             float eps;\n\
         }} pc;\n\
         shared float s_sq[32];\n\
         shared float s_dot[32];\n\
         void atomicAddDW(uint idx, float val) {{\n\
             uint cur = d_w_bits[idx];\n\
             while (true) {{\n\
                 uint nxt = floatBitsToUint(uintBitsToFloat(cur) + val);\n\
                 uint prev = atomicCompSwap(d_w_bits[idx], cur, nxt);\n\
                 if (prev == cur) break;\n\
                 cur = prev;\n\
             }}\n\
         }}\n\
         void main() {{\n\
             const bool kOnePlusWeight = {opw_lit};\n\
             const uint kDefaultH = {hidden}u;\n\
             const float kDefaultEps = {eps:?};\n\
             uint row = gl_WorkGroupID.x;\n\
             if (row >= pc.num_rows) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint H = pc.hidden > 0u ? pc.hidden : kDefaultH;\n\
             float eps_v = pc.eps > 0.0 ? pc.eps : kDefaultEps;\n\
             uint base = row * H;\n\
             float lsq = 0.0, ldot = 0.0;\n\
             for (uint c = tid; c < H; c += {threads}u) {{\n\
                 float xv = x[base + c], dyv = d_y[base + c];\n\
                 float ew = kOnePlusWeight ? (1.0 + weight[c]) : weight[c];\n\
                 lsq += xv * xv;\n\
                 ldot += dyv * ew * xv;\n\
             }}\n\
             float ssq = subgroupAdd(lsq);\n\
             float sdot = subgroupAdd(ldot);\n\
             if (subgroupElect()) {{ s_sq[gl_SubgroupID] = ssq; s_dot[gl_SubgroupID] = sdot; }}\n\
             barrier();\n\
             float tsq = 0.0, tdot = 0.0;\n\
             for (uint s = 0u; s < gl_NumSubgroups; ++s) {{ tsq += s_sq[s]; tdot += s_dot[s]; }}\n\
             float inv_rms = inversesqrt(tsq / float(H) + eps_v);\n\
             float coeff = tdot * inv_rms * inv_rms * inv_rms / float(H);\n\
             for (uint c = tid; c < H; c += {threads}u) {{\n\
                 float xv = x[base + c], dyv = d_y[base + c];\n\
                 float ew = kOnePlusWeight ? (1.0 + weight[c]) : weight[c];\n\
                 d_x[base + c] = dyv * ew * inv_rms - xv * coeff;\n\
                 atomicAddDW(c, dyv * xv * inv_rms);\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

pub(super) fn emit_silu_mul_bwd(
    out: &mut String,
    hidden: usize,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let threads = program.schedule.block_threads.max(1);
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer DYData {{ float d_y[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer GateData {{ float gate[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer UpData {{ float up[]; }};\n\
         layout(std430, set = 0, binding = 3) writeonly buffer DGateData {{ float d_gate[]; }};\n\
         layout(std430, set = 0, binding = 4) writeonly buffer DUpData {{ float d_up[]; }};\n\
         layout(push_constant) uniform Push {{ uint num_elems; }} pc;\n\
         void main() {{\n\
             uint gid = gl_GlobalInvocationID.x;\n\
             if (gid >= pc.num_elems) return;\n\
             float dy = d_y[gid], g = gate[gid], u = up[gid];\n\
             float sig = 1.0 / (1.0 + exp(-g));\n\
             float s = g * sig;\n\
             d_gate[gid] = dy * u * sig * (1.0 + g * (1.0 - sig));\n\
             d_up[gid] = dy * s;\n\
         }}"
    );
    [(hidden as u32).div_ceil(threads).max(1), 1, 1]
}

pub(super) fn emit_rope_bwd(
    out: &mut String,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    rot_dim: usize,
    rope_theta: f32,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let _ = head_dim;
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer DQData {{ float d_q[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer DKData {{ float d_k[]; }};\n\
         layout(std430, set = 0, binding = 2) writeonly buffer DQInData {{ float d_q_in[]; }};\n\
         layout(std430, set = 0, binding = 3) writeonly buffer DKInData {{ float d_k_in[]; }};\n\
         layout(push_constant) uniform Push {{\n\
             uint batch;\n\
             uint seq_len;\n\
             uint num_q_heads;\n\
             uint num_kv_heads;\n\
             uint head_dim;\n\
             uint rot_dim;\n\
             float rope_theta;\n\
         }} pc;\n\
         void main() {{\n\
             const uint kDefaultRot = {rot_dim}u;\n\
             const float kDefaultTheta = {rope_theta:?};\n\
             uint head_idx = gl_WorkGroupID.x;\n\
             uint row = gl_WorkGroupID.y;\n\
             if (row >= pc.batch * pc.seq_len) return;\n\
             uint pos = row % pc.seq_len;\n\
             bool is_q = head_idx < pc.num_q_heads;\n\
             uint h = is_q ? head_idx : (head_idx - pc.num_q_heads);\n\
             if (!is_q && h >= pc.num_kv_heads) return;\n\
             uint heads = is_q ? pc.num_q_heads : pc.num_kv_heads;\n\
             uint off = (row * heads + h) * pc.head_dim;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint rdim = pc.rot_dim > 0u ? pc.rot_dim : kDefaultRot;\n\
             float theta = pc.rope_theta > 0.0 ? pc.rope_theta : kDefaultTheta;\n\
             uint half_r = rdim / 2u;\n\
             if (tid < half_r) {{\n\
                 float freq = 1.0 / pow(theta, float(2u * tid) / float(rdim));\n\
                 float angle = float(pos) * freq;\n\
                 float ca = cos(angle), sa = sin(angle);\n\
                 float dy0 = is_q ? d_q[off + tid] : d_k[off + tid];\n\
                 float dy1 = is_q ? d_q[off + tid + half_r] : d_k[off + tid + half_r];\n\
                 float o0 = dy0 * ca + dy1 * sa;\n\
                 float o1 = -dy0 * sa + dy1 * ca;\n\
                 if (is_q) {{ d_q_in[off + tid] = o0; d_q_in[off + tid + half_r] = o1; }}\n\
                 else {{ d_k_in[off + tid] = o0; d_k_in[off + tid + half_r] = o1; }}\n\
             }} else if (tid >= rdim && tid < pc.head_dim) {{\n\
                 if (is_q) d_q_in[off + tid] = d_q[off + tid];\n\
                 else d_k_in[off + tid] = d_k[off + tid];\n\
             }}\n\
         }}"
    );
    [(num_q_heads + num_kv_heads) as u32, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "FlashAttention recompute backward GLSL shader with atomic dK/dV accumulation."
)]
pub(super) fn emit_attention_bwd(
    out: &mut String,
    head_dim: usize,
    num_q_heads: usize,
    _num_kv_heads: usize,
    causal: bool,
    sliding_window: Option<usize>,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let _ = head_dim;
    let causal_lit = if causal { "true" } else { "false" };
    let sw = sliding_window.unwrap_or(0);
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer DOData {{ float d_out[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer QData {{ float q[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer KData {{ float k[]; }};\n\
         layout(std430, set = 0, binding = 3) readonly buffer VData {{ float v[]; }};\n\
         layout(std430, set = 0, binding = 4) readonly buffer OData {{ float fwd_out[]; }};\n\
         layout(std430, set = 0, binding = 5) writeonly buffer DQData {{ float d_q[]; }};\n\
         layout(std430, set = 0, binding = 6) buffer DKData {{ uint d_k_bits[]; }};\n\
         layout(std430, set = 0, binding = 7) buffer DVData {{ uint d_v_bits[]; }};\n\
         layout(push_constant) uniform Push {{\n\
             uint batch;\n\
             uint seq_len;\n\
             uint num_q_heads;\n\
             uint num_kv_heads;\n\
             uint head_dim;\n\
             uint sliding_window;\n\
         }} pc;\n\
         shared float s_red[256];\n\
         void atomicAddDK(uint idx, float val) {{\n\
             uint cur = d_k_bits[idx];\n\
             while (true) {{\n\
                 uint nxt = floatBitsToUint(uintBitsToFloat(cur) + val);\n\
                 uint prev = atomicCompSwap(d_k_bits[idx], cur, nxt);\n\
                 if (prev == cur) break;\n\
                 cur = prev;\n\
             }}\n\
         }}\n\
         void atomicAddDV(uint idx, float val) {{\n\
             uint cur = d_v_bits[idx];\n\
             while (true) {{\n\
                 uint nxt = floatBitsToUint(uintBitsToFloat(cur) + val);\n\
                 uint prev = atomicCompSwap(d_v_bits[idx], cur, nxt);\n\
                 if (prev == cur) break;\n\
                 cur = prev;\n\
             }}\n\
         }}\n\
         void main() {{\n\
             const bool kCausal = {causal_lit};\n\
             const uint kDefaultWin = {sw}u;\n\
             uint q_pos = gl_WorkGroupID.x;\n\
             uint qh = gl_WorkGroupID.y;\n\
             uint b = gl_WorkGroupID.z;\n\
             if (b >= pc.batch || q_pos >= pc.seq_len || qh >= pc.num_q_heads) return;\n\
             uint D = pc.head_dim;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             bool is_active = tid < D;\n\
             uint kvh = qh / (pc.num_q_heads / pc.num_kv_heads);\n\
             uint q_off = ((b * pc.seq_len + q_pos) * pc.num_q_heads + qh) * D;\n\
             float qv = is_active ? q[q_off + tid] : 0.0;\n\
             float dov = is_active ? d_out[q_off + tid] : 0.0;\n\
             float ov = is_active ? fwd_out[q_off + tid] : 0.0;\n\
             float scale = inversesqrt(float(D));\n\
             if (is_active) s_red[tid] = dov * ov;\n\
             barrier();\n\
             float d_scalar = 0.0;\n\
             for (uint i = 0u; i < D; ++i) d_scalar += s_red[i];\n\
             uint k_end = kCausal ? (q_pos + 1u) : pc.seq_len;\n\
             uint win = pc.sliding_window > 0u ? pc.sliding_window : kDefaultWin;\n\
             uint k_start = (win > 0u && k_end > win) ? (k_end - win) : 0u;\n\
             float max_s = -1e30;\n\
             for (uint kp = k_start; kp < k_end; ++kp) {{\n\
                 uint kv_off = ((b * pc.seq_len + kp) * pc.num_kv_heads + kvh) * D;\n\
                 if (is_active) s_red[tid] = qv * k[kv_off + tid];\n\
                 barrier();\n\
                 float dot = 0.0; for (uint i = 0u; i < D; ++i) dot += s_red[i];\n\
                 max_s = max(max_s, dot * scale);\n\
             }}\n\
             float sum_exp = 0.0;\n\
             for (uint kp = k_start; kp < k_end; ++kp) {{\n\
                 uint kv_off = ((b * pc.seq_len + kp) * pc.num_kv_heads + kvh) * D;\n\
                 if (is_active) s_red[tid] = qv * k[kv_off + tid];\n\
                 barrier();\n\
                 float dot = 0.0; for (uint i = 0u; i < D; ++i) dot += s_red[i];\n\
                 sum_exp += exp(dot * scale - max_s);\n\
             }}\n\
             float dq_acc = 0.0;\n\
             for (uint kp = k_start; kp < k_end; ++kp) {{\n\
                 uint kv_off = ((b * pc.seq_len + kp) * pc.num_kv_heads + kvh) * D;\n\
                 float kv_k = is_active ? k[kv_off + tid] : 0.0;\n\
                 float kv_v = is_active ? v[kv_off + tid] : 0.0;\n\
                 if (is_active) s_red[tid] = qv * kv_k;\n\
                 barrier();\n\
                 float dot = 0.0; for (uint i = 0u; i < D; ++i) dot += s_red[i];\n\
                 float prob = exp(dot * scale - max_s) / sum_exp;\n\
                 if (is_active) s_red[tid] = dov * kv_v;\n\
                 barrier();\n\
                 float dp = 0.0; for (uint i = 0u; i < D; ++i) dp += s_red[i];\n\
                 float ds = prob * (dp - d_scalar) * scale;\n\
                 if (is_active) {{\n\
                     dq_acc += ds * kv_k;\n\
                     atomicAddDK(kv_off + tid, ds * qv);\n\
                     atomicAddDV(kv_off + tid, prob * dov);\n\
                 }}\n\
             }}\n\
             if (is_active) d_q[q_off + tid] = dq_acc;\n\
         }}"
    );
    [1, num_q_heads as u32, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::AdamWStep fields for Vulkan GLSL codegen."
)]
pub(super) fn emit_adamw_step(
    out: &mut String,
    num_elems: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let threads = program.schedule.block_threads.max(1);
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) buffer ParamData {{ float param[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer GradData {{ float grad[]; }};\n\
         layout(std430, set = 0, binding = 2) buffer ExpAvgData {{ float exp_avg[]; }};\n\
         layout(std430, set = 0, binding = 3) buffer ExpAvgSqData {{ float exp_avg_sq[]; }};\n\
         layout(push_constant) uniform Push {{\n\
             uint num_elems;\n\
             float lr;\n\
             float beta1;\n\
             float beta2;\n\
             float eps;\n\
             float weight_decay;\n\
             float inv_bc1;\n\
             float inv_bc2;\n\
         }} pc;\n\
         void main() {{\n\
             const float kDefLr = {lr:?};\n\
             const float kDefB1 = {beta1:?};\n\
             const float kDefB2 = {beta2:?};\n\
             const float kDefEps = {eps:?};\n\
             const float kDefWd = {weight_decay:?};\n\
             uint gid = gl_GlobalInvocationID.x;\n\
             if (gid >= pc.num_elems) return;\n\
             float lr_v = pc.lr >= 0.0 ? pc.lr : kDefLr;\n\
             float b1 = pc.beta1 > 0.0 ? pc.beta1 : kDefB1;\n\
             float b2 = pc.beta2 > 0.0 ? pc.beta2 : kDefB2;\n\
             float eps_v = pc.eps > 0.0 ? pc.eps : kDefEps;\n\
             float wd = pc.weight_decay >= 0.0 ? pc.weight_decay : kDefWd;\n\
             float w = param[gid], g = grad[gid];\n\
             float m = b1 * exp_avg[gid] + (1.0 - b1) * g;\n\
             float v = b2 * exp_avg_sq[gid] + (1.0 - b2) * g * g;\n\
             float m_hat = m * pc.inv_bc1;\n\
             float v_hat = v * pc.inv_bc2;\n\
             param[gid] = w * (1.0 - lr_v * wd) - lr_v * m_hat / (sqrt(v_hat) + eps_v);\n\
             exp_avg[gid] = m;\n\
             exp_avg_sq[gid] = v;\n\
         }}"
    );
    [(num_elems as u32).div_ceil(threads).max(1), 1, 1]
}

fn glsl_pointwise_expr(op: PointwiseOp, args: &[String]) -> String {
    match op {
        PointwiseOp::Neg => format!("(-{})", args[0]),
        PointwiseOp::Abs => format!("abs({})", args[0]),
        PointwiseOp::Exp => format!("exp({})", args[0]),
        PointwiseOp::Log => format!("log({})", args[0]),
        PointwiseOp::Sqrt => format!("sqrt({})", args[0]),
        PointwiseOp::Rsqrt => format!("inversesqrt({})", args[0]),
        PointwiseOp::Sin => format!("sin({})", args[0]),
        PointwiseOp::Cos => format!("cos({})", args[0]),
        PointwiseOp::Tanh => format!("tanh({})", args[0]),
        PointwiseOp::Sigmoid => format!("(1.0 / (1.0 + exp(-{})))", args[0]),
        PointwiseOp::Relu => format!("max({}, 0.0)", args[0]),
        PointwiseOp::Relu2 => format!("(max({a}, 0.0) * max({a}, 0.0))", a = args[0]),
        PointwiseOp::Silu => format!("({a} / (1.0 + exp(-{a})))", a = args[0]),
        PointwiseOp::Gelu => format!(
            "(0.5 * {a} * (1.0 + tanh(0.7978845608 * ({a} + 0.044715 * {a} * {a} * {a}))))",
            a = args[0]
        ),
        PointwiseOp::Square => format!("({a} * {a})", a = args[0]),
        PointwiseOp::Recip => format!("(1.0 / {})", args[0]),
        PointwiseOp::Scale(c) => format!("({} * {c:?})", args[0]),
        PointwiseOp::AddScalar(c) => format!("({} + {c:?})", args[0]),
        PointwiseOp::Clamp { min, max } => format!("clamp({}, {min:?}, {max:?})", args[0]),
        PointwiseOp::LeakyRelu(alpha) => {
            format!("({a} >= 0.0 ? {a} : ({a} * {alpha:?}))", a = args[0])
        }
        PointwiseOp::Cast(_) => args[0].clone(),
        PointwiseOp::Add => format!("({} + {})", args[0], args[1]),
        PointwiseOp::Sub => format!("({} - {})", args[0], args[1]),
        PointwiseOp::Mul => format!("({} * {})", args[0], args[1]),
        PointwiseOp::Div => format!("({} / {})", args[0], args[1]),
        PointwiseOp::Max => format!("max({}, {})", args[0], args[1]),
        PointwiseOp::Min => format!("min({}, {})", args[0], args[1]),
        PointwiseOp::Pow => format!("pow({}, {})", args[0], args[1]),
        PointwiseOp::Where => format!("({} != 0.0 ? {} : {})", args[0], args[1], args[2]),
    }
}

pub(super) fn emit_fused_elementwise(
    out: &mut String,
    num_inputs: usize,
    steps: &[PointwiseStep],
    output_steps: &[usize],
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let _ = writeln!(
        out,
        "#version 460\nlayout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;"
    );
    let mut binding = 0usize;
    for i in 0..num_inputs {
        let _ = writeln!(
            out,
            "layout(set = 0, binding = {binding}) readonly buffer In{i} {{ float in_{i}[]; }};"
        );
        binding += 1;
    }
    for o in 0..output_steps.len() {
        let _ = writeln!(
            out,
            "layout(set = 0, binding = {binding}) buffer Out{o} {{ float out_{o}[]; }};"
        );
        binding += 1;
    }
    let _ = writeln!(
        out,
        "layout(push_constant) uniform PC {{ uint num_elems; }} pc;"
    );
    let _ = writeln!(
        out,
        "void main() {{\n    uint idx = gl_GlobalInvocationID.x;\n    if (idx >= pc.num_elems) return;"
    );
    for i in 0..num_inputs {
        let _ = writeln!(out, "    float v{i} = in_{i}[idx];");
    }
    for (si, step) in steps.iter().enumerate() {
        let vid = num_inputs + si;
        let arg_names: Vec<String> = step.args.iter().map(|&a| format!("v{a}")).collect();
        let expr = glsl_pointwise_expr(step.op, &arg_names);
        let _ = writeln!(out, "    float v{vid} = {expr};");
    }
    for (oi, &ostep) in output_steps.iter().enumerate() {
        let vid = num_inputs + ostep;
        let _ = writeln!(out, "    out_{oi}[idx] = v{vid};");
    }
    let _ = writeln!(out, "}}");
    [64, 1, 1]
}

pub(super) fn emit_embed_lookup(
    out: &mut String,
    vocab_size: usize,
    hidden: usize,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let _ = writeln!(
        out,
        "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
         layout(set = 0, binding = 0) readonly buffer Toks {{ uint token_ids[]; }};\n\
         layout(set = 0, binding = 1) readonly buffer Weights {{ float weight[]; }};\n\
         layout(set = 0, binding = 2) buffer Out {{ float out_buf[]; }};\n\
         layout(push_constant) uniform PC {{ uint num_tokens; uint hidden; uint vocab_size; }} pc;\n\
         void main() {{\n\
             const uint kV = {vocab_size}u; const uint kH = {hidden}u;\n\
             uint row = gl_WorkGroupID.x;\n\
             if (row >= pc.num_tokens) return;\n\
             uint tok = token_ids[row];\n\
             if (tok >= (pc.vocab_size > 0u ? pc.vocab_size : kV)) return;\n\
             uint h = pc.hidden > 0u ? pc.hidden : kH;\n\
             for (uint d = gl_LocalInvocationID.x; d < h; d += {threads}u) {{\n\
                 out_buf[row * h + d] = weight[tok * h + d];\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

pub(super) fn emit_embed_bwd(
    out: &mut String,
    vocab_size: usize,
    hidden: usize,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let _ = writeln!(
        out,
        "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
         layout(set = 0, binding = 0) readonly buffer Dout {{ float d_out[]; }};\n\
         layout(set = 0, binding = 1) readonly buffer Toks {{ uint token_ids[]; }};\n\
         layout(set = 0, binding = 2) buffer Dw {{ uint d_weight_bits[]; }};\n\
         layout(push_constant) uniform PC {{ uint num_tokens; uint hidden; uint vocab_size; }} pc;\n\
         void atomicAddF(uint idx, float val) {{\n\
             uint old = d_weight_bits[idx];\n\
             while (true) {{\n\
                 uint next = floatBitsToUint(uintBitsToFloat(old) + val);\n\
                 uint prev = atomicCompSwap(d_weight_bits[idx], old, next);\n\
                 if (prev == old) break;\n\
                 old = prev;\n\
             }}\n\
         }}\n\
         void main() {{\n\
             const uint kV = {vocab_size}u; const uint kH = {hidden}u;\n\
             uint row = gl_WorkGroupID.x;\n\
             if (row >= pc.num_tokens) return;\n\
             uint tok = token_ids[row];\n\
             if (tok >= (pc.vocab_size > 0u ? pc.vocab_size : kV)) return;\n\
             uint h = pc.hidden > 0u ? pc.hidden : kH;\n\
             for (uint d = gl_LocalInvocationID.x; d < h; d += {threads}u) {{\n\
                 atomicAddF(tok * h + d, d_out[row * h + d]);\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

pub(super) fn emit_grad_clip_norm(
    out: &mut String,
    num_elems: usize,
    max_norm: f32,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let _ = writeln!(
        out,
        "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
         layout(set = 0, binding = 0) readonly buffer Grad {{ float grad[]; }};\n\
         layout(set = 0, binding = 1) buffer OutGrad {{ float out_grad[]; }};\n\
         layout(set = 0, binding = 2) readonly buffer NormSq {{ float norm_sq_acc[]; }};\n\
         layout(push_constant) uniform PC {{ uint num_elems; float max_norm; }} pc;\n\
         void main() {{\n\
             const float kMaxNorm = {max_norm:?};\n\
             uint gid = gl_GlobalInvocationID.x;\n\
             if (gid >= pc.num_elems) return;\n\
             float mn = pc.max_norm > 0.0 ? pc.max_norm : kMaxNorm;\n\
             float norm = sqrt(max(norm_sq_acc[0], 0.0));\n\
             float scale = (norm > mn && norm > 1e-6) ? (mn / (norm + 1e-6)) : 1.0;\n\
             out_grad[gid] = grad[gid] * scale;\n\
         }}"
    );
    [(num_elems as u32).div_ceil(threads).max(1), 1, 1]
}

pub(super) fn emit_layer_norm(
    out: &mut String,
    hidden: usize,
    eps: f32,
    has_bias: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let (b_buf, o_bind, b_add) = if has_bias {
        (
            "layout(set = 0, binding = 2) readonly buffer Bias { float bias[]; };\n",
            3,
            " + bias[d]",
        )
    } else {
        ("", 2, "")
    };
    let _ = writeln!(
        out,
        "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
         layout(set = 0, binding = 0) readonly buffer InX {{ float x[]; }};\n\
         layout(set = 0, binding = 1) readonly buffer Weight {{ float weight[]; }};\n\
         {b_buf}layout(set = 0, binding = {o_bind}) buffer Out {{ float out_buf[]; }};\n\
         layout(push_constant) uniform PC {{ uint num_rows; uint hidden; float eps; }} pc;\n\
         shared float sm_s[{threads}];\n\
         shared float sm_q[{threads}];\n\
         void main() {{\n\
             const uint kH = {hidden}u; const float kEps = {eps:?};\n\
             uint row = gl_WorkGroupID.x; uint tid = gl_LocalInvocationID.x;\n\
             if (row >= pc.num_rows) return;\n\
             uint h = pc.hidden > 0u ? pc.hidden : kH;\n\
             float e = pc.eps > 0.0 ? pc.eps : kEps;\n\
             float s = 0.0, q = 0.0;\n\
             for (uint d = tid; d < h; d += {threads}u) {{ float v = x[row * h + d]; s += v; q += v * v; }}\n\
             sm_s[tid] = s; sm_q[tid] = q; barrier();\n\
             for (uint st = {threads}u >> 1; st > 0u; st >>= 1) {{\n\
                 if (tid < st) {{ sm_s[tid] += sm_s[tid + st]; sm_q[tid] += sm_q[tid + st]; }}\n\
                 barrier();\n\
             }}\n\
             float inv_h = 1.0 / float(h);\n\
             float mean = sm_s[0] * inv_h;\n\
             float inv = inversesqrt(max(sm_q[0] * inv_h - mean * mean, 0.0) + e);\n\
             for (uint d = tid; d < h; d += {threads}u) {{\n\
                 out_buf[row * h + d] = (x[row * h + d] - mean) * inv * weight[d]{b_add};\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

pub(super) fn emit_layer_norm_bwd(
    out: &mut String,
    hidden: usize,
    eps: f32,
    has_bias: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let _ = has_bias;
    let _ = writeln!(
        out,
        "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
         layout(set = 0, binding = 0) readonly buffer Dy {{ float d_y[]; }};\n\
         layout(set = 0, binding = 1) readonly buffer InX {{ float x[]; }};\n\
         layout(set = 0, binding = 2) readonly buffer Weight {{ float weight[]; }};\n\
         layout(set = 0, binding = 3) buffer Dx {{ float d_x[]; }};\n\
         layout(push_constant) uniform PC {{ uint num_rows; uint hidden; float eps; }} pc;\n\
         shared float sm_a[{threads}];\n\
         shared float sm_b[{threads}];\n\
         void main() {{\n\
             const uint kH = {hidden}u; const float kEps = {eps:?};\n\
             uint row = gl_WorkGroupID.x; uint tid = gl_LocalInvocationID.x;\n\
             if (row >= pc.num_rows) return;\n\
             uint h = pc.hidden > 0u ? pc.hidden : kH;\n\
             float e = pc.eps > 0.0 ? pc.eps : kEps;\n\
             float s = 0.0, q = 0.0;\n\
             for (uint d = tid; d < h; d += {threads}u) {{ float v = x[row * h + d]; s += v; q += v * v; }}\n\
             sm_a[tid] = s; sm_b[tid] = q; barrier();\n\
             for (uint st = {threads}u >> 1; st > 0u; st >>= 1) {{\n\
                 if (tid < st) {{ sm_a[tid] += sm_a[tid + st]; sm_b[tid] += sm_b[tid + st]; }}\n\
                 barrier();\n\
             }}\n\
             float inv_h = 1.0 / float(h);\n\
             float mean = sm_a[0] * inv_h;\n\
             float inv = inversesqrt(max(sm_b[0] * inv_h - mean * mean, 0.0) + e);\n\
             float s1 = 0.0, s2 = 0.0;\n\
             for (uint d = tid; d < h; d += {threads}u) {{\n\
                 float xh = (x[row * h + d] - mean) * inv;\n\
                 float dyw = d_y[row * h + d] * weight[d];\n\
                 s1 += dyw; s2 += dyw * xh;\n\
             }}\n\
             sm_a[tid] = s1; sm_b[tid] = s2; barrier();\n\
             for (uint st = {threads}u >> 1; st > 0u; st >>= 1) {{\n\
                 if (tid < st) {{ sm_a[tid] += sm_a[tid + st]; sm_b[tid] += sm_b[tid + st]; }}\n\
                 barrier();\n\
             }}\n\
             float m1 = sm_a[0] * inv_h, m2 = sm_b[0] * inv_h;\n\
             for (uint d = tid; d < h; d += {threads}u) {{\n\
                 float xh = (x[row * h + d] - mean) * inv;\n\
                 d_x[row * h + d] = inv * (d_y[row * h + d] * weight[d] - m1 - xh * m2);\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

pub(super) fn emit_quantize_mxfp8(
    out: &mut String,
    cols: usize,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let _ = writeln!(
        out,
        "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
         layout(std430, binding = 0) readonly buffer InX {{ float x[]; }};\n\
         layout(std430, binding = 1) writeonly buffer OutQ {{ uint out_q[]; }};\n\
         layout(std430, binding = 2) writeonly buffer OutS {{ uint out_scales[]; }};\n\
         layout(push_constant) uniform PC {{ int rows; int cols; }};\n\
         void main() {{\n\
             uint blk = gl_GlobalInvocationID.x;\n\
             uint total_blocks = uint(rows * cols) / 32u;\n\
             if (blk >= total_blocks) return;\n\
             float amax = 0.0;\n\
             for (uint i = 0u; i < 32u; ++i) amax = max(amax, abs(x[blk * 32u + i]));\n\
             float scaled = max(amax / 448.0, 1.17549435e-38);\n\
             uint bits = floatBitsToUint(scaled);\n\
             uint exp_u = (bits >> 23u) & 0xffu;\n\
             if ((bits & 0x7fffffu) != 0u && exp_u < 254u) exp_u += 1u;\n\
             out_scales[blk] = exp_u;\n\
             float inv_sc = 1.0 / uintBitsToFloat(exp_u == 0u ? 0x00400000u : (exp_u << 23u));\n\
             for (uint i = 0u; i < 32u; ++i) out_q[blk * 32u + i] = uint(clamp(round(x[blk * 32u + i] * inv_sc), -128.0, 127.0) + 128.0);\n\
         }}"
    );
    let _ = cols;
    [1, 1, 1]
}

pub(super) fn emit_softmax(
    out: &mut String,
    cols: usize,
    backward: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    if backward {
        let _ = writeln!(
            out,
            "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
             layout(set = 0, binding = 0) readonly buffer Dy {{ float d_y[]; }};\n\
             layout(set = 0, binding = 1) readonly buffer InY {{ float y[]; }};\n\
             layout(set = 0, binding = 2) buffer Dx {{ float d_x[]; }};\n\
             layout(push_constant) uniform PC {{ uint num_rows; uint cols; }} pc;\n\
             shared float sm[{threads}];\n\
             void main() {{\n\
                 const uint kC = {cols}u;\n\
                 uint row = gl_WorkGroupID.x; uint tid = gl_LocalInvocationID.x;\n\
                 if (row >= pc.num_rows) return;\n\
                 uint cmax = pc.cols > 0u ? pc.cols : kC;\n\
                 float dot = 0.0;\n\
                 for (uint c = tid; c < cmax; c += {threads}u) dot += d_y[row * cmax + c] * y[row * cmax + c];\n\
                 sm[tid] = dot; barrier();\n\
                 for (uint st = {threads}u >> 1; st > 0u; st >>= 1) {{\n\
                     if (tid < st) sm[tid] += sm[tid + st];\n\
                     barrier();\n\
                 }}\n\
                 float rd = sm[0];\n\
                 for (uint c = tid; c < cmax; c += {threads}u) d_x[row * cmax + c] = y[row * cmax + c] * (d_y[row * cmax + c] - rd);\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
             layout(set = 0, binding = 0) readonly buffer InX {{ float x[]; }};\n\
             layout(set = 0, binding = 1) buffer Out {{ float out_buf[]; }};\n\
             layout(push_constant) uniform PC {{ uint num_rows; uint cols; }} pc;\n\
             shared float sm[{threads}];\n\
             void main() {{\n\
                 const uint kC = {cols}u;\n\
                 uint row = gl_WorkGroupID.x; uint tid = gl_LocalInvocationID.x;\n\
                 if (row >= pc.num_rows) return;\n\
                 uint cmax = pc.cols > 0u ? pc.cols : kC;\n\
                 float mx = -3.402823466e+38;\n\
                 for (uint c = tid; c < cmax; c += {threads}u) mx = max(mx, x[row * cmax + c]);\n\
                 sm[tid] = mx; barrier();\n\
                 for (uint st = {threads}u >> 1; st > 0u; st >>= 1) {{\n\
                     if (tid < st) sm[tid] = max(sm[tid], sm[tid + st]);\n\
                     barrier();\n\
                 }}\n\
                 float rmax = sm[0];\n\
                 float denom = 0.0;\n\
                 for (uint c = tid; c < cmax; c += {threads}u) denom += exp(x[row * cmax + c] - rmax);\n\
                 sm[tid] = denom; barrier();\n\
                 for (uint st = {threads}u >> 1; st > 0u; st >>= 1) {{\n\
                     if (tid < st) sm[tid] += sm[tid + st];\n\
                     barrier();\n\
                 }}\n\
                 float inv = 1.0 / max(sm[0], 1e-30);\n\
                 for (uint c = tid; c < cmax; c += {threads}u) out_buf[row * cmax + c] = exp(x[row * cmax + c] - rmax) * inv;\n\
             }}"
        );
    }
    [1, 1, 1]
}
