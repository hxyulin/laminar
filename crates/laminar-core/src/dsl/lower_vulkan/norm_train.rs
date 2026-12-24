//! Normalization, elementwise, embedding, softmax, quantize, and backward/training Vulkan GLSL codegen.

use std::fmt::Write as _;

use crate::dsl::spec::KernelProgram;

use super::emit_common_preamble;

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
