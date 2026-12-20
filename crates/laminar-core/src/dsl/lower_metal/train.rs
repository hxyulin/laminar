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

pub(super) fn emit_cross_entropy_loss(
    out: &mut String,
    sym: &str,
    vocab_size: usize,
    act_enc: QuantEncoding,
    backward: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let num_sg = threads.div_ceil(32);
    let ty = act_enc.metal_storage_type();
    let load_fn = msl_load_fn(act_enc);
    let store_fn = msl_store_fn(act_enc);
    let bwd_lit = if backward { "true" } else { "false" };
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint num_rows;\n\
             uint vocab_size;\n\
             uint ignore_index;\n\
             float grad_scale;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {ty}* logits [[buffer(0)]],\n\
             device const uint* targets [[buffer(1)]],\n\
             device float* loss_out [[buffer(2)]],\n\
             device {ty}* d_logits [[buffer(3)]],\n\
             constant {sym}_params& p [[buffer(4)]],\n\
             uint tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kDefaultVocab = {vocab_size}u;\n\
             constexpr bool kBackward = {bwd_lit};\n\
             (void)kDefaultVocab;\n\
             uint row = tgid;\n\
             if (row >= p.num_rows) return;\n\
             uint tgt = targets[row];\n\
             uint V = p.vocab_size;\n\
             device const {ty}* lrow = logits + ulong(row) * ulong(V);\n\
             if (tgt == p.ignore_index || tgt >= V) {{\n\
                 if (tid == 0u) loss_out[row] = 0.0f;\n\
                 if (kBackward) {{\n\
                     device {ty}* drow = d_logits + ulong(row) * ulong(V);\n\
                     for (uint c = tid; c < V; c += {threads}u) drow[c] = {store_fn}(0.0f);\n\
                 }}\n\
                 return;\n\
             }}\n\
             threadgroup float smem_max[{num_sg}];\n\
             threadgroup float smem_sum[{num_sg}];\n\
             float local_max = -INFINITY;\n\
             for (uint c = tid; c < V; c += {threads}u) {{\n\
                 local_max = max(local_max, {load_fn}(lrow[c]));\n\
             }}\n\
             local_max = simd_max(local_max);\n\
             if (lane == 0u) smem_max[sg] = local_max;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float row_max = -INFINITY;\n\
             for (uint s = 0; s < {num_sg}u; ++s) row_max = max(row_max, smem_max[s]);\n\
             float local_sum = 0.0f;\n\
             for (uint c = tid; c < V; c += {threads}u) {{\n\
                 local_sum += exp({load_fn}(lrow[c]) - row_max);\n\
             }}\n\
             local_sum = simd_sum(local_sum);\n\
             if (lane == 0u) smem_sum[sg] = local_sum;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float sum_exp = 0.0f;\n\
             for (uint s = 0; s < {num_sg}u; ++s) sum_exp += smem_sum[s];\n\
             if (tid == 0u) {{\n\
                 float lse = row_max + log(sum_exp);\n\
                 loss_out[row] = lse - {load_fn}(lrow[tgt]);\n\
             }}\n\
             if (kBackward) {{\n\
                 float inv_sum = 1.0f / sum_exp;\n\
                 float gscale = p.grad_scale;\n\
                 device {ty}* drow = d_logits + ulong(row) * ulong(V);\n\
                 for (uint c = tid; c < V; c += {threads}u) {{\n\
                     float prob = exp({load_fn}(lrow[c]) - row_max) * inv_sum;\n\
                     float g = (c == tgt ? (prob - 1.0f) : prob) * gscale;\n\
                     drow[c] = {store_fn}(g);\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

pub(super) fn emit_rms_norm_bwd(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_metal_atomic_add_f32_helper(out);
    let threads = program.schedule.block_threads.max(32);
    let num_sg = threads.div_ceil(32);
    let ty = act_enc.metal_storage_type();
    let load_fn = msl_load_fn(act_enc);
    let store_fn = msl_store_fn(act_enc);
    let opw_lit = if one_plus_weight { "true" } else { "false" };
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint num_rows;\n\
             uint hidden;\n\
             float eps;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {ty}* d_y [[buffer(0)]],\n\
             device const {ty}* x [[buffer(1)]],\n\
             device const {ty}* weight [[buffer(2)]],\n\
             device {ty}* d_x [[buffer(3)]],\n\
             device atomic_uint* d_w [[buffer(4)]],\n\
             constant {sym}_params& p [[buffer(5)]],\n\
             uint tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kDefaultHidden = {hidden}u;\n\
             constexpr float kDefaultEps = {eps:?}f;\n\
             constexpr bool kOnePlusWeight = {opw_lit};\n\
             (void)kDefaultHidden; (void)kDefaultEps;\n\
             uint row = tgid;\n\
             if (row >= p.num_rows) return;\n\
             uint H = p.hidden;\n\
             device const {ty}* xr = x + ulong(row) * ulong(H);\n\
             device const {ty}* dyr = d_y + ulong(row) * ulong(H);\n\
             device {ty}* dxr = d_x + ulong(row) * ulong(H);\n\
             threadgroup float smem_sq[{num_sg}];\n\
             threadgroup float smem_dot[{num_sg}];\n\
             float sum_sq = 0.0f;\n\
             float sum_dot = 0.0f;\n\
             for (uint c = tid; c < H; c += {threads}u) {{\n\
                 float xv = {load_fn}(xr[c]);\n\
                 float dyv = {load_fn}(dyr[c]);\n\
                 float wv = {load_fn}(weight[c]);\n\
                 float ew = kOnePlusWeight ? (1.0f + wv) : wv;\n\
                 sum_sq += xv * xv;\n\
                 sum_dot += dyv * ew * xv;\n\
             }}\n\
             sum_sq = simd_sum(sum_sq);\n\
             sum_dot = simd_sum(sum_dot);\n\
             if (lane == 0u) {{ smem_sq[sg] = sum_sq; smem_dot[sg] = sum_dot; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float tot_sq = 0.0f;\n\
             float tot_dot = 0.0f;\n\
             for (uint s = 0; s < {num_sg}u; ++s) {{ tot_sq += smem_sq[s]; tot_dot += smem_dot[s]; }}\n\
             float inv_rms = rsqrt(tot_sq / float(H) + p.eps);\n\
             float coeff = tot_dot * inv_rms * inv_rms * inv_rms / float(H);\n\
             for (uint c = tid; c < H; c += {threads}u) {{\n\
                 float xv = {load_fn}(xr[c]);\n\
                 float dyv = {load_fn}(dyr[c]);\n\
                 float wv = {load_fn}(weight[c]);\n\
                 float ew = kOnePlusWeight ? (1.0f + wv) : wv;\n\
                 dxr[c] = {store_fn}(dyv * ew * inv_rms - xv * coeff);\n\
                 atomic_add_f32(&d_w[c], dyv * xv * inv_rms);\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

pub(super) fn emit_silu_mul_bwd(
    out: &mut String,
    sym: &str,
    hidden: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.metal_storage_type();
    let load_fn = msl_load_fn(act_enc);
    let store_fn = msl_store_fn(act_enc);
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint num_elems;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {ty}* d_y [[buffer(0)]],\n\
             device const {ty}* gate [[buffer(1)]],\n\
             device const {ty}* up [[buffer(2)]],\n\
             device {ty}* d_gate [[buffer(3)]],\n\
             device {ty}* d_up [[buffer(4)]],\n\
             constant {sym}_params& p [[buffer(5)]],\n\
             uint gid [[thread_position_in_grid]]\n\
         ) {{\n\
             constexpr uint kDefaultHidden = {hidden}u;\n\
             (void)kDefaultHidden;\n\
             if (gid >= p.num_elems) return;\n\
             float dy = {load_fn}(d_y[gid]);\n\
             float g = {load_fn}(gate[gid]);\n\
             float u = {load_fn}(up[gid]);\n\
             float sig = 1.0f / (1.0f + exp(-g));\n\
             float s = g * sig;\n\
             float dsilu = sig * (1.0f + g * (1.0f - sig));\n\
             d_gate[gid] = {store_fn}(dy * u * dsilu);\n\
             d_up[gid] = {store_fn}(dy * s);\n\
         }}"
    );
    [(hidden as u32).div_ceil(threads).max(1), 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::RopeBwd fields directly for MSL codegen."
)]
pub(super) fn emit_rope_bwd(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    rot_dim: usize,
    rope_theta: f32,
    act_enc: QuantEncoding,
    _program: &KernelProgram,
) -> [u32; 3] {
    let ty = act_enc.metal_storage_type();
    let load_fn = msl_load_fn(act_enc);
    let store_fn = msl_store_fn(act_enc);
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint batch;\n\
             uint seq_len;\n\
             uint num_q_heads;\n\
             uint num_kv_heads;\n\
             uint head_dim;\n\
             uint rot_dim;\n\
             float rope_theta;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {ty}* d_q [[buffer(0)]],\n\
             device const {ty}* d_k [[buffer(1)]],\n\
             device {ty}* d_q_in [[buffer(2)]],\n\
             device {ty}* d_k_in [[buffer(3)]],\n\
             constant {sym}_params& p [[buffer(4)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             constexpr uint kDefaultHeadDim = {head_dim}u;\n\
             constexpr uint kDefaultRotDim = {rot_dim}u;\n\
             constexpr float kDefaultTheta = {rope_theta:?}f;\n\
             (void)kDefaultHeadDim; (void)kDefaultRotDim; (void)kDefaultTheta;\n\
             uint head_idx = tgid.x;\n\
             uint row = tgid.y;\n\
             uint total_rows = p.batch * p.seq_len;\n\
             if (row >= total_rows) return;\n\
             uint pos = row % p.seq_len;\n\
             bool is_q = head_idx < p.num_q_heads;\n\
             uint h = is_q ? head_idx : (head_idx - p.num_q_heads);\n\
             if (!is_q && h >= p.num_kv_heads) return;\n\
             uint heads = is_q ? p.num_q_heads : p.num_kv_heads;\n\
             device const {ty}* src = (is_q ? d_q : d_k) + (ulong(row) * ulong(heads) + ulong(h)) * ulong(p.head_dim);\n\
             device {ty}* dst = (is_q ? d_q_in : d_k_in) + (ulong(row) * ulong(heads) + ulong(h)) * ulong(p.head_dim);\n\
             uint half_r = p.rot_dim / 2u;\n\
             if (tid < half_r) {{\n\
                 float freq = 1.0f / pow(p.rope_theta, float(2u * tid) / float(p.rot_dim));\n\
                 float angle = float(pos) * freq;\n\
                 float ca = cos(angle);\n\
                 float sa = sin(angle);\n\
                 float dy0 = {load_fn}(src[tid]);\n\
                 float dy1 = {load_fn}(src[tid + half_r]);\n\
                 dst[tid] = {store_fn}(dy0 * ca + dy1 * sa);\n\
                 dst[tid + half_r] = {store_fn}(-dy0 * sa + dy1 * ca);\n\
             }} else if (tid >= p.rot_dim && tid < p.head_dim) {{\n\
                 dst[tid] = src[tid];\n\
             }}\n\
         }}"
    );
    [(num_q_heads + num_kv_heads) as u32, 1, 1]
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

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::AdamWStep fields directly for MSL codegen."
)]
pub(super) fn emit_adamw_step(
    out: &mut String,
    sym: &str,
    num_elems: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    param_enc: QuantEncoding,
    state_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let p_ty = param_enc.metal_storage_type();
    let s_ty = state_enc.metal_storage_type();
    let p_load = msl_load_fn(param_enc);
    let p_store = msl_store_fn(param_enc);
    let s_load = msl_load_fn(state_enc);
    let s_store = msl_store_fn(state_enc);
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint num_elems;\n\
             float lr;\n\
             float beta1;\n\
             float beta2;\n\
             float eps;\n\
             float weight_decay;\n\
             float inv_bc1;\n\
             float inv_bc2;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device {p_ty}* param [[buffer(0)]],\n\
             device const {p_ty}* grad [[buffer(1)]],\n\
             device {s_ty}* exp_avg [[buffer(2)]],\n\
             device {s_ty}* exp_avg_sq [[buffer(3)]],\n\
             constant {sym}_params& p [[buffer(4)]],\n\
             uint gid [[thread_position_in_grid]]\n\
         ) {{\n\
             constexpr uint kDefaultN = {num_elems}u;\n\
             constexpr float kDefaultLr = {lr:?}f;\n\
             constexpr float kDefaultBeta1 = {beta1:?}f;\n\
             constexpr float kDefaultBeta2 = {beta2:?}f;\n\
             constexpr float kDefaultEps = {eps:?}f;\n\
             constexpr float kDefaultWd = {weight_decay:?}f;\n\
             (void)kDefaultN; (void)kDefaultLr; (void)kDefaultBeta1;\n\
             (void)kDefaultBeta2; (void)kDefaultEps; (void)kDefaultWd;\n\
             if (gid >= p.num_elems) return;\n\
             float w = {p_load}(param[gid]);\n\
             float g = {p_load}(grad[gid]);\n\
             float m = p.beta1 * {s_load}(exp_avg[gid]) + (1.0f - p.beta1) * g;\n\
             float v = p.beta2 * {s_load}(exp_avg_sq[gid]) + (1.0f - p.beta2) * g * g;\n\
             float m_hat = m * p.inv_bc1;\n\
             float v_hat = v * p.inv_bc2;\n\
             w = w * (1.0f - p.lr * p.weight_decay) - p.lr * m_hat / (sqrt(v_hat) + p.eps);\n\
             param[gid] = {p_store}(w);\n\
             exp_avg[gid] = {s_store}(m);\n\
             exp_avg_sq[gid] = {s_store}(v);\n\
         }}"
    );
    [(num_elems as u32).div_ceil(threads).max(1), 1, 1]
}

pub(super) fn emit_embed_bwd(
    out: &mut String,
    sym: &str,
    vocab_size: usize,
    hidden: usize,
    act_enc: QuantEncoding,
    _program: &KernelProgram,
) -> [u32; 3] {
    emit_metal_atomic_add_f32_helper(out);
    let ty = act_enc.metal_storage_type();
    let load = msl_load_fn(act_enc);
    let _ = writeln!(
        out,
        "\nstruct {sym}_params {{ uint num_tokens; uint hidden; uint vocab_size; }};\n\
         kernel void {sym}(\n\
             device const {ty}* d_out [[buffer(0)]],\n\
             device const uint* token_ids [[buffer(1)]],\n\
             device atomic_uint* d_weight [[buffer(2)]],\n\
             constant {sym}_params& p [[buffer(3)]],\n\
             uint row [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_position_in_threadgroup]],\n\
             uint tpg [[threads_per_threadgroup]]\n\
         ) {{\n\
             (void){vocab_size}u; (void){hidden}u;\n\
             if (row >= p.num_tokens) return;\n\
             uint tok = token_ids[row];\n\
             if (tok >= p.vocab_size) return;\n\
             for (uint d = tid; d < p.hidden; d += tpg) {{\n\
                 siphon_atomic_add_f32(&d_weight[(ulong)tok * p.hidden + d], {load}(d_out[(ulong)row * p.hidden + d]));\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

pub(super) fn emit_grad_clip_norm(
    out: &mut String,
    sym: &str,
    num_elems: usize,
    max_norm: f32,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_metal_atomic_add_f32_helper(out);
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.metal_storage_type();
    let load = msl_load_fn(act_enc);
    let store = msl_store_fn(act_enc);
    let _ = writeln!(
        out,
        "\nstruct {sym}_params {{ uint num_elems; float max_norm; }};\n\
         kernel void {sym}_norm_sq(\n\
             device const {ty}* grad [[buffer(0)]],\n\
             device atomic_uint* norm_sq_acc [[buffer(1)]],\n\
             constant {sym}_params& p [[buffer(2)]],\n\
             uint gid [[thread_position_in_grid]],\n\
             uint tid [[thread_position_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             (void){num_elems}u;\n\
             float v = (gid < p.num_elems) ? {load}(grad[gid]) : 0.0f;\n\
             float s = simd_sum(v * v);\n\
             threadgroup float sm[32];\n\
             if (lane == 0) sm[sg] = s;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (sg == 0) {{\n\
                 float t = (lane < 32) ? sm[lane] : 0.0f;\n\
                 t = simd_sum(t);\n\
                 if (lane == 0) siphon_atomic_add_f32(norm_sq_acc, t);\n\
             }}\n\
         }}\n\
         kernel void {sym}(\n\
             device const {ty}* grad [[buffer(0)]],\n\
             device {ty}* out_grad [[buffer(1)]],\n\
             device const float* norm_sq_acc [[buffer(2)]],\n\
             constant {sym}_params& p [[buffer(3)]],\n\
             uint gid [[thread_position_in_grid]]\n\
         ) {{\n\
             (void){max_norm:?}f;\n\
             if (gid >= p.num_elems) return;\n\
             float norm = sqrt(max(*norm_sq_acc, 0.0f));\n\
             float scale = (norm > p.max_norm && norm > 1e-6f) ? (p.max_norm / (norm + 1e-6f)) : 1.0f;\n\
             out_grad[gid] = {store}({load}(grad[gid]) * scale);\n\
         }}"
    );
    [(num_elems as u32).div_ceil(threads).max(1), 1, 1]
}

pub(super) fn emit_layer_norm_bwd(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    has_bias: bool,
    act_enc: QuantEncoding,
    _program: &KernelProgram,
) -> [u32; 3] {
    emit_metal_atomic_add_f32_helper(out);
    let ty = act_enc.metal_storage_type();
    let load = msl_load_fn(act_enc);
    let store = msl_store_fn(act_enc);
    let (db_param, p_idx, db_accum) = if has_bias {
        (
            "device atomic_uint* d_b [[buffer(5)]],\n    ".to_owned(),
            6,
            "siphon_atomic_add_f32(&d_b[d], dy_v);",
        )
    } else {
        (String::new(), 5, "")
    };
    let _ = writeln!(
        out,
        "\nstruct {sym}_params {{ uint num_rows; uint hidden; float eps; }};\n\
         kernel void {sym}(\n\
             device const {ty}* d_y [[buffer(0)]],\n\
             device const {ty}* x [[buffer(1)]],\n\
             device const {ty}* weight [[buffer(2)]],\n\
             device {ty}* d_x [[buffer(3)]],\n\
             device atomic_uint* d_w [[buffer(4)]],\n\
             {db_param}constant {sym}_params& p [[buffer({p_idx})]],\n\
             uint row [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_position_in_threadgroup]],\n\
             uint tpg [[threads_per_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             (void){hidden}u; (void){eps:?}f;\n\
             if (row >= p.num_rows) return;\n\
             device const {ty}* rx = x + (ulong)row * p.hidden;\n\
             device const {ty}* rdy = d_y + (ulong)row * p.hidden;\n\
             device {ty}* rdx = d_x + (ulong)row * p.hidden;\n\
             float s = 0.0f, q = 0.0f;\n\
             for (uint d = tid; d < p.hidden; d += tpg) {{\n\
                 float v = {load}(rx[d]); s += v; q += v * v;\n\
             }}\n\
             s = simd_sum(s); q = simd_sum(q);\n\
             threadgroup float sm_a[32], sm_b[32];\n\
             if (tid < 32) {{ sm_a[tid] = 0.0f; sm_b[tid] = 0.0f; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (lane == 0) {{ sm_a[sg] = s; sm_b[sg] = q; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (sg == 0) {{\n\
                 float ta = simd_sum(sm_a[lane]);\n\
                 float tb = simd_sum(sm_b[lane]);\n\
                 if (lane == 0) {{ sm_a[0] = ta; sm_b[0] = tb; }}\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float inv_h = 1.0f / float(p.hidden);\n\
             float mean = sm_a[0] * inv_h;\n\
             float inv = rsqrt(max(sm_b[0] * inv_h - mean * mean, 0.0f) + p.eps);\n\
             float s1 = 0.0f, s2 = 0.0f;\n\
             for (uint d = tid; d < p.hidden; d += tpg) {{\n\
                 float xh = ({load}(rx[d]) - mean) * inv;\n\
                 float dy_v = {load}(rdy[d]);\n\
                 float dyw = dy_v * {load}(weight[d]);\n\
                 s1 += dyw; s2 += dyw * xh;\n\
                 siphon_atomic_add_f32(&d_w[d], dy_v * xh);\n\
                 {db_accum}\n\
             }}\n\
             s1 = simd_sum(s1); s2 = simd_sum(s2);\n\
             if (tid < 32) {{ sm_a[tid] = 0.0f; sm_b[tid] = 0.0f; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (lane == 0) {{ sm_a[sg] = s1; sm_b[sg] = s2; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (sg == 0) {{\n\
                 float ta = simd_sum(sm_a[lane]);\n\
                 float tb = simd_sum(sm_b[lane]);\n\
                 if (lane == 0) {{ sm_a[0] = ta * inv_h; sm_b[0] = tb * inv_h; }}\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float m1 = sm_a[0], m2 = sm_b[0];\n\
             for (uint d = tid; d < p.hidden; d += tpg) {{\n\
                 float xh = ({load}(rx[d]) - mean) * inv;\n\
                 float dx_v = inv * ({load}(rdy[d]) * {load}(weight[d]) - m1 - xh * m2);\n\
                 rdx[d] = {store}(dx_v);\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}
