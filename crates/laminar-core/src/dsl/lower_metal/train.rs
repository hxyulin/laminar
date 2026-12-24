//! Backward-pass and optimizer Metal MSL codegen.

use std::fmt::Write as _;

use crate::dsl::{spec::KernelProgram, spec::QuantEncoding};

use super::{msl_load_fn, msl_store_fn};

pub(super) fn emit_metal_atomic_add_f32_helper(out: &mut String) {
    let _ = writeln!(
        out,
        "#ifndef LAMINAR_METAL_ATOMIC_ADD_F32\n\
         #define LAMINAR_METAL_ATOMIC_ADD_F32\n\
         inline void atomic_add_f32(device atomic_uint* addr, float val) {{\n\
             uint expected = atomic_load_explicit(addr, memory_order_relaxed);\n\
             while (true) {{\n\
                 uint desired = as_type<uint>(as_type<float>(expected) + val);\n\
                 if (atomic_compare_exchange_weak_explicit(\n\
                         addr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {{\n\
                     break;\n\
                 }}\n\
             }}\n\
         }}\n\
         #endif\n"
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::AttentionBwd fields directly for MSL codegen."
)]
pub(super) fn emit_attention_bwd(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    _num_kv_heads: usize,
    causal: bool,
    sliding_window: Option<usize>,
    act_enc: QuantEncoding,
    _program: &KernelProgram,
) -> [u32; 3] {
    emit_metal_atomic_add_f32_helper(out);
    let ty = act_enc.metal_storage_type();
    let load_fn = msl_load_fn(act_enc);
    let store_fn = msl_store_fn(act_enc);
    let causal_lit = if causal { "true" } else { "false" };
    let sw = sliding_window.unwrap_or(0);
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint batch;\n\
             uint seq_len;\n\
             uint num_q_heads;\n\
             uint num_kv_heads;\n\
             uint head_dim;\n\
             uint sliding_window;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {ty}* d_out [[buffer(0)]],\n\
             device const {ty}* q [[buffer(1)]],\n\
             device const {ty}* k [[buffer(2)]],\n\
             device const {ty}* v [[buffer(3)]],\n\
             device const {ty}* fwd_out [[buffer(4)]],\n\
             device {ty}* d_q [[buffer(5)]],\n\
             device atomic_uint* d_k [[buffer(6)]],\n\
             device atomic_uint* d_v [[buffer(7)]],\n\
             constant {sym}_params& p [[buffer(8)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             constexpr uint kDefaultHeadDim = {head_dim}u;\n\
             constexpr bool kCausal = {causal_lit};\n\
             constexpr uint kDefaultWindow = {sw}u;\n\
             (void)kDefaultHeadDim; (void)kDefaultWindow;\n\
             uint q_pos = tgid.x;\n\
             uint qh = tgid.y;\n\
             uint b = tgid.z;\n\
             if (b >= p.batch || q_pos >= p.seq_len || qh >= p.num_q_heads) return;\n\
             uint D = p.head_dim;\n\
             bool active = tid < D;\n\
             uint group = p.num_q_heads / p.num_kv_heads;\n\
             uint kvh = qh / group;\n\
             ulong q_off = (ulong(b * p.seq_len + q_pos) * ulong(p.num_q_heads) + ulong(qh)) * ulong(D);\n\
             float q_val = active ? {load_fn}(q[q_off + tid]) : 0.0f;\n\
             float do_val = active ? {load_fn}(d_out[q_off + tid]) : 0.0f;\n\
             float o_val = active ? {load_fn}(fwd_out[q_off + tid]) : 0.0f;\n\
             float scale = rsqrt(float(D));\n\
             threadgroup float s_red[256];\n\
             if (active) s_red[tid] = do_val * o_val;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float d_scalar = 0.0f;\n\
             for (uint i = 0; i < D; ++i) d_scalar += s_red[i];\n\
             uint k_end = kCausal ? (q_pos + 1u) : p.seq_len;\n\
             uint win = p.sliding_window;\n\
             uint k_start = (win > 0u && k_end > win) ? (k_end - win) : 0u;\n\
             float max_s = -INFINITY;\n\
             for (uint kp = k_start; kp < k_end; ++kp) {{\n\
                 ulong kv_off = (ulong(b * p.seq_len + kp) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(D);\n\
                 if (active) s_red[tid] = q_val * {load_fn}(k[kv_off + tid]);\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float dot = 0.0f;\n\
                 for (uint i = 0; i < D; ++i) dot += s_red[i];\n\
                 max_s = max(max_s, dot * scale);\n\
             }}\n\
             float sum_exp = 0.0f;\n\
             for (uint kp = k_start; kp < k_end; ++kp) {{\n\
                 ulong kv_off = (ulong(b * p.seq_len + kp) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(D);\n\
                 if (active) s_red[tid] = q_val * {load_fn}(k[kv_off + tid]);\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float dot = 0.0f;\n\
                 for (uint i = 0; i < D; ++i) dot += s_red[i];\n\
                 sum_exp += exp(dot * scale - max_s);\n\
             }}\n\
             float dq_acc = 0.0f;\n\
             for (uint kp = k_start; kp < k_end; ++kp) {{\n\
                 ulong kv_off = (ulong(b * p.seq_len + kp) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(D);\n\
                 float kv_k = active ? {load_fn}(k[kv_off + tid]) : 0.0f;\n\
                 float kv_v = active ? {load_fn}(v[kv_off + tid]) : 0.0f;\n\
                 if (active) s_red[tid] = q_val * kv_k;\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float dot = 0.0f;\n\
                 for (uint i = 0; i < D; ++i) dot += s_red[i];\n\
                 float prob = exp(dot * scale - max_s) / sum_exp;\n\
                 if (active) s_red[tid] = do_val * kv_v;\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float dp = 0.0f;\n\
                 for (uint i = 0; i < D; ++i) dp += s_red[i];\n\
                 float ds = prob * (dp - d_scalar) * scale;\n\
                 if (active) {{\n\
                     dq_acc += ds * kv_k;\n\
                     atomic_add_f32(&d_k[kv_off + tid], ds * q_val);\n\
                     atomic_add_f32(&d_v[kv_off + tid], prob * do_val);\n\
                 }}\n\
             }}\n\
             if (active) d_q[q_off + tid] = {store_fn}(dq_acc);\n\
         }}"
    );
    [1, num_q_heads as u32, 1]
}
