//! MLA decode, GDN/SSM recurrence, causal Conv1D, and RoPE/QK-norm KV-write Metal MSL codegen.

use std::fmt::Write as _;

use crate::dsl::{
    epilogue::EpilogueContext, epilogue::EpilogueRequirements, epilogue::emit_metal_epilogue,
    spec::KernelProgram, spec::QuantEncoding,
};

use super::{msl_load_fn, msl_store_expr};

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RecurrentGdnStep fields directly for MSL codegen."
)]
pub(super) fn emit_recurrent_gdn(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_heads: usize,
    state_enc: QuantEncoding,
    num_k_heads: usize,
    l2_norm_qk: bool,
    gated_rmsnorm: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let st_ty = state_enc.metal_storage_type();
    let threads = program.schedule.block_threads;
    let eff_k_heads = if num_k_heads == 0 {
        num_heads
    } else {
        num_k_heads
    };
    let head_ratio = (num_heads / eff_k_heads).max(1);

    let mut bufs = vec![
        "device const bfloat* q [[buffer(0)]]".to_owned(),
        "device const bfloat* k [[buffer(1)]]".to_owned(),
        "device const bfloat* v [[buffer(2)]]".to_owned(),
        "device const float* alpha_gate [[buffer(3)]]".to_owned(),
        "device const float* beta_gate [[buffer(4)]]".to_owned(),
        format!("device {st_ty}* state [[buffer(5)]]"),
        "device float* out [[buffer(6)]]".to_owned(),
    ];
    if gated_rmsnorm {
        bufs.push("device const bfloat* z_gate [[buffer(7)]]".to_owned());
        bufs.push("device const bfloat* norm_weight [[buffer(8)]]".to_owned());
    }

    let use_vec_sg = head_dim.is_multiple_of(32) && threads >= 32;
    let elems_per_lane = head_dim / 32;
    let num_sgs = (threads / 32).max(1);
    let _ = writeln!(
        out,
        "kernel void {sym}(\n\
             {},\n\
             uint h [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumHeads = {num_heads}u;\n\
             constexpr uint kHeadRatio = {head_ratio}u;\n\
             (void)sg; (void)lane;\n\
             if (h >= kNumHeads) return;\n\
             uint k_head = h / kHeadRatio;\n\
             threadgroup float k_smem[kHeadDim];\n\
             threadgroup float q_smem[kHeadDim];\n\
             threadgroup float red_smem[32];\n\
             (void)red_smem;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_smem[d] = float(k[k_head * kHeadDim + d]);\n\
                 q_smem[d] = float(q[k_head * kHeadDim + d]);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);",
        bufs.join(",\n    ")
    );
    if gated_rmsnorm {
        let _ = writeln!(out, "    threadgroup float o_smem[kHeadDim];");
    }
    if l2_norm_qk {
        let _ = writeln!(
            out,
            "    float k_sq = 0.0f, q_sq = 0.0f;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_sq = fma(k_smem[d], k_smem[d], k_sq);\n\
                 q_sq = fma(q_smem[d], q_smem[d], q_sq);\n\
             }}\n\
             float inv_k = rsqrt(tg_reduce_sum(k_sq, tid, {threads}u, red_smem) + 1.0e-6f);\n\
             float inv_q = rsqrt(tg_reduce_sum(q_sq, tid, {threads}u, red_smem) + 1.0e-6f);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_smem[d] *= inv_k;\n\
                 q_smem[d] *= inv_q;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);"
        );
    }

    if use_vec_sg
        && head_dim == 128
        && matches!(
            state_enc,
            QuantEncoding::F16 | QuantEncoding::Bf16 | QuantEncoding::F32
        )
    {
        // High-bandwidth 16-lane half-warp GDN state update (2 rows/SG, 128-bit coalesced loads/stores,
        // 4-step simd_shuffle_xor reduction -> ~595 GB/s on Apple M5 Max).
        let (state_load, state_store) = match state_enc {
            QuantEncoding::F16 => (
                "uint4 raw = *((device const uint4*)(state + s_base + col8));\n\
                 float4 s0 = float4(as_type<half4>(raw.xy)) * alpha;\n\
                 float4 s1 = float4(as_type<half4>(raw.zw)) * alpha;",
                "uint2 lo = as_type<uint2>(half4(s0));\n\
                 uint2 hi = as_type<uint2>(half4(s1));\n\
                 *((device uint4*)(state + s_base + col8)) = uint4(lo.x, lo.y, hi.x, hi.y);",
            ),
            QuantEncoding::Bf16 => (
                "uint4 raw = *((device const uint4*)(state + s_base + col8));\n\
                 float4 s0 = bf16x4_to_f4(raw.xy) * alpha;\n\
                 float4 s1 = bf16x4_to_f4(raw.zw) * alpha;",
                "*((device bfloat4*)(state + s_base + col8 + 0u)) = bfloat4(bfloat(s0.x), bfloat(s0.y), bfloat(s0.z), bfloat(s0.w));\n\
                 *((device bfloat4*)(state + s_base + col8 + 4u)) = bfloat4(bfloat(s1.x), bfloat(s1.y), bfloat(s1.z), bfloat(s1.w));",
            ),
            QuantEncoding::F32 => (
                "float4 s0 = *((device const float4*)(state + s_base + col8 + 0u)) * alpha;\n\
                 float4 s1 = *((device const float4*)(state + s_base + col8 + 4u)) * alpha;",
                "*((device float4*)(state + s_base + col8 + 0u)) = s0;\n\
                 *((device float4*)(state + s_base + col8 + 4u)) = s1;",
            ),
            _ => unreachable!(),
        };
        let row_stride = num_sgs * 2;
        let _ = writeln!(
            out,
            "    float alpha = alpha_gate[h];\n\
             float beta = beta_gate[h];\n\
             uint half_id = lane >> 4;\n\
             uint sub_lane = lane & 15u;\n\
             uint col8 = sub_lane << 3;\n\
             float4 k0 = *((threadgroup const float4*)(k_smem + col8 + 0u));\n\
             float4 k1 = *((threadgroup const float4*)(k_smem + col8 + 4u));\n\
             float4 q0 = *((threadgroup const float4*)(q_smem + col8 + 0u));\n\
             float4 q1 = *((threadgroup const float4*)(q_smem + col8 + 4u));\n\
             for (uint row = sg * 2u + half_id; row < kHeadDim; row += {row_stride}u) {{\n\
                 size_t s_base = (size_t(h) * kHeadDim + size_t(row)) * kHeadDim;\n\
                 {state_load}\n\
                 float pred = dot(s0, k0) + dot(s1, k1);\n\
                 pred += simd_shuffle_xor(pred, 1);\n\
                 pred += simd_shuffle_xor(pred, 2);\n\
                 pred += simd_shuffle_xor(pred, 4);\n\
                 pred += simd_shuffle_xor(pred, 8);\n\
                 float delta = beta * (float(v[h * kHeadDim + row]) - pred);\n\
                 s0 = fma(k0, float4(delta), s0);\n\
                 s1 = fma(k1, float4(delta), s1);\n\
                 {state_store}\n\
                 float val = dot(s0, q0) + dot(s1, q1);\n\
                 val += simd_shuffle_xor(val, 1);\n\
                 val += simd_shuffle_xor(val, 2);\n\
                 val += simd_shuffle_xor(val, 4);\n\
                 val += simd_shuffle_xor(val, 8);"
        );
        if gated_rmsnorm {
            let _ = writeln!(
                out,
                "        if (sub_lane == 0u) o_smem[row] = val;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float o_sq = 0.0f;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     o_sq = fma(o_smem[d], o_smem[d], o_sq);\n\
                 }}\n\
                 float inv_rms = rsqrt(tg_reduce_sum(o_sq, tid, {threads}u, red_smem) / float(kHeadDim) + 1.0e-6f);\n\
                 for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
                     float z_val = float(z_gate[h * kHeadDim + row]);\n\
                     float val = o_smem[row] * inv_rms * float(norm_weight[row]) * silu_f32(z_val);\n\
                     uint out_idx = h * kHeadDim + row;"
            );
            let epilogue_ctx = EpilogueContext {
                acc: "val",
                gate: "val",
                outer_scale: "1.0f",
                residual_expr: "0.0f",
                bias_expr: "0.0f",
                scatter_weight: "1.0f",
                out_buf: "out",
                out_scale_buf: "nullptr",
                out_idx: "out_idx",
                default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
                indent: "        ",
            };
            out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "    }}\n}}");
        } else {
            let _ = writeln!(
                out,
                "        if (sub_lane == 0u) {{\n\
                     uint out_idx = h * kHeadDim + row;"
            );
            let epilogue_ctx = EpilogueContext {
                acc: "val",
                gate: "val",
                outer_scale: "1.0f",
                residual_expr: "0.0f",
                bias_expr: "0.0f",
                scatter_weight: "1.0f",
                out_buf: "out",
                out_scale_buf: "nullptr",
                out_idx: "out_idx",
                default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
                indent: "            ",
            };
            out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "        }}\n    }}\n}}");
        }
        return [num_heads as u32, 1, 1];
    }

    if use_vec_sg && elems_per_lane == 4 {
        // Coalesced 1-simdgroup-per-row vectorized GDN state update:
        // Each lane owns 4 contiguous columns -> single coalesced load & single store per row!
        let (state_load, state_store) = match state_enc {
            QuantEncoding::F32 => (
                "float4 sv = *((device const float4*)(state + s_base + col4));",
                "*((device float4*)(state + s_base + col4)) = sv_new;",
            ),
            QuantEncoding::F16 => (
                "float4 sv = float4(*((device const half4*)(state + s_base + col4)));",
                "*((device half4*)(state + s_base + col4)) = half4(sv_new);",
            ),
            QuantEncoding::Bf16 => (
                "float4 sv = bf16x4_to_f4(*((device const uint2*)(state + s_base + col4)));",
                "state[s_base + col4 + 0u] = bfloat(sv_new.x);\n\
                 state[s_base + col4 + 1u] = bfloat(sv_new.y);\n\
                 state[s_base + col4 + 2u] = bfloat(sv_new.z);\n\
                 state[s_base + col4 + 3u] = bfloat(sv_new.w);",
            ),
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => (
                "float4 sv = decode_e4m3x4_f4(*((device const uint*)(state + s_base + col4)));",
                "uint pk = uint(f32_to_fp8_e4m3_bits(sv_new.x))\n\
                        | (uint(f32_to_fp8_e4m3_bits(sv_new.y)) << 8u)\n\
                        | (uint(f32_to_fp8_e4m3_bits(sv_new.z)) << 16u)\n\
                        | (uint(f32_to_fp8_e4m3_bits(sv_new.w)) << 24u);\n\
                 *((device uint*)(state + s_base + col4)) = pk;",
            ),
            _ => (
                "float4 sv = float4(float(state[s_base + col4 + 0u]), float(state[s_base + col4 + 1u]), float(state[s_base + col4 + 2u]), float(state[s_base + col4 + 3u]));",
                "state[s_base + col4 + 0u] = sv_new.x;\n\
                 state[s_base + col4 + 1u] = sv_new.y;\n\
                 state[s_base + col4 + 2u] = sv_new.z;\n\
                 state[s_base + col4 + 3u] = sv_new.w;",
            ),
        };
        let _ = writeln!(
            out,
            "    float alpha = alpha_gate[h];\n\
             float beta = beta_gate[h];\n\
             uint col4 = lane << 2;\n\
             float4 kv = *((threadgroup const float4*)(k_smem + col4));\n\
             float4 qv = *((threadgroup const float4*)(q_smem + col4));\n\
             for (uint row = sg; row < kHeadDim; row += {num_sgs}u) {{\n\
                 size_t s_base = (size_t(h) * kHeadDim + size_t(row)) * kHeadDim;\n\
                 {state_load}\n\
                 float4 sa = sv * alpha;\n\
                 float pred = simd_sum(dot(sa, kv));\n\
                 float delta = beta * (float(v[h * kHeadDim + row]) - pred);\n\
                 float4 sv_new = fma(float4(delta), kv, sa);\n\
                 {state_store}\n\
                 float val = simd_sum(dot(sv_new, qv));"
        );
        if gated_rmsnorm {
            let _ = writeln!(
                out,
                "        if (lane == 0u) o_smem[row] = val;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float o_sq = 0.0f;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     o_sq = fma(o_smem[d], o_smem[d], o_sq);\n\
                 }}\n\
                 float inv_rms = rsqrt(tg_reduce_sum(o_sq, tid, {threads}u, red_smem) / float(kHeadDim) + 1.0e-6f);\n\
                 for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
                     float z_val = float(z_gate[h * kHeadDim + row]);\n\
                     float val = o_smem[row] * inv_rms * float(norm_weight[row]) * silu_f32(z_val);\n\
                     uint out_idx = h * kHeadDim + row;"
            );
            let epilogue_ctx = EpilogueContext {
                acc: "val",
                gate: "val",
                outer_scale: "1.0f",
                residual_expr: "0.0f",
                bias_expr: "0.0f",
                scatter_weight: "1.0f",
                out_buf: "out",
                out_scale_buf: "nullptr",
                out_idx: "out_idx",
                default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
                indent: "        ",
            };
            out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "    }}\n}}");
        } else {
            let _ = writeln!(
                out,
                "        if (lane == 0u) {{\n\
                     uint out_idx = h * kHeadDim + row;"
            );
            let epilogue_ctx = EpilogueContext {
                acc: "val",
                gate: "val",
                outer_scale: "1.0f",
                residual_expr: "0.0f",
                bias_expr: "0.0f",
                scatter_weight: "1.0f",
                out_buf: "out",
                out_scale_buf: "nullptr",
                out_idx: "out_idx",
                default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
                indent: "            ",
            };
            out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "        }}\n    }}\n}}");
        }
        return [num_heads as u32, 1, 1];
    }

    let _ = writeln!(
        out,
        "    float alpha = alpha_gate[h];\n\
         float beta = beta_gate[h];\n\
         for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
             size_t s_base = (size_t(h) * kHeadDim + size_t(row)) * kHeadDim;\n\
             float pred = 0.0f;\n\
             for (uint col = 0u; col < kHeadDim; ++col) {{\n\
                 pred = fma(alpha * float(state[s_base + col]), k_smem[col], pred);\n\
             }}\n\
             float delta = beta * (float(v[h * kHeadDim + row]) - pred);\n\
             float val = 0.0f;\n\
             for (uint col = 0u; col < kHeadDim; ++col) {{\n\
                 float s_new = fma(delta, k_smem[col], alpha * float(state[s_base + col]));\n\
                 state[s_base + col] = {st_ty}(s_new);\n\
                 val = fma(s_new, q_smem[col], val);\n\
             }}"
    );
    if gated_rmsnorm {
        let _ = writeln!(
            out,
            "        o_smem[row] = val;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float o_sq = 0.0f;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 o_sq = fma(o_smem[d], o_smem[d], o_sq);\n\
             }}\n\
             float inv_rms = rsqrt(tg_reduce_sum(o_sq, tid, {threads}u, red_smem) / float(kHeadDim) + 1.0e-6f);\n\
             for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
                 float z_val = float(z_gate[h * kHeadDim + row]);\n\
                 float val = o_smem[row] * inv_rms * float(norm_weight[row]) * silu_f32(z_val);\n\
                 uint out_idx = h * kHeadDim + row;"
        );
    } else {
        let _ = writeln!(out, "        uint out_idx = h * kHeadDim + row;");
    }

    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "        ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [num_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::CausalConv1dStep fields directly for MSL codegen."
)]
pub(super) fn emit_causal_conv1d(
    out: &mut String,
    sym: &str,
    channels: usize,
    kernel_size: usize,
    silu: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let act_ty = act_enc.metal_storage_type();
    let act_load = msl_load_fn(act_enc);
    let grid_x = (channels as u32).div_ceil(program.schedule.block_threads);
    let _ = writeln!(
        out,
        "kernel void {sym}(\n\
             device const {act_ty}* x [[buffer(0)]],\n\
             device const float* weight [[buffer(1)]],\n\
             device const float* bias [[buffer(2)]],\n\
             device float* conv_state [[buffer(3)]],\n\
             device {act_ty}* out [[buffer(4)]],\n\
             uint c [[thread_position_in_grid]]\n\
         ) {{\n\
             constexpr uint kChannels = {channels}u;\n\
             constexpr uint kKernelSize = {kernel_size}u;\n\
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
             float x_cur = {act_load}(x[c]);\n\
             acc = fma(x_cur, weight[w_base + {state_len}u], acc);\n\
             conv_state[st_base + {}u] = x_cur;",
            state_len - 1
        );
    } else {
        let _ = writeln!(
            out,
            "    (void)conv_state;\n\
             float x_cur = {act_load}(x[c]);\n\
             acc = fma(x_cur, weight[w_base], acc);"
        );
    }
    if silu {
        let _ = writeln!(out, "    acc = silu_f32(acc);");
    }
    let epilogue_ctx = EpilogueContext {
        acc: "acc",
        gate: "acc",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "c",
        default_out_enc: req.quantize_out.unwrap_or(act_enc),
        indent: "    ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "}}");
    [grid_x, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RopeQkNormKvWrite fields directly for MSL codegen."
)]
pub(super) fn emit_rope_qknorm_kv_write(
    out: &mut String,
    sym: &str,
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
    let kv_ty = kv_enc.metal_storage_type();
    let is_8bit_kv = matches!(
        kv_enc,
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8
    );
    let kv_quant_max = if kv_enc == QuantEncoding::Int8 {
        "127.0f"
    } else {
        "448.0f"
    };
    let threads = program.schedule.block_threads;

    let mut bufs = vec![
        "device bfloat* q [[buffer(0)]]".to_owned(),
        "device const bfloat* k [[buffer(1)]]".to_owned(),
        "device const bfloat* v [[buffer(2)]]".to_owned(),
    ];
    let mut next_buf = 3usize;
    if qk_norm {
        bufs.push(format!(
            "device const bfloat* q_norm_w [[buffer({next_buf})]]"
        ));
        next_buf += 1;
        bufs.push(format!(
            "device const bfloat* k_norm_w [[buffer({next_buf})]]"
        ));
        next_buf += 1;
    }
    bufs.push(format!("device {kv_ty}* k_cache [[buffer({next_buf})]]"));
    next_buf += 1;
    bufs.push(format!("device {kv_ty}* v_cache [[buffer({next_buf})]]"));
    next_buf += 1;
    bufs.push(format!("device float* kv_scales [[buffer({next_buf})]]"));
    next_buf += 1;
    bufs.push(format!("constant {sym}_params& p [[buffer({next_buf})]]"));

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint pos;\n\
             float eps;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             {},\n\
             uint head_idx [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumQHeads = {num_q_heads}u;\n\
             constexpr uint kNumKvHeads = {num_kv_heads}u;\n\
             constexpr uint kRotDim = {rot_dim}u;\n\
             constexpr uint kHalfRot = kRotDim / 2u;\n\
             constexpr float kRopeTheta = {rope_theta:?}f;\n\
             if (head_idx >= kNumQHeads + kNumKvHeads) return;\n\
             (void)kHalfRot; (void)kRopeTheta;\n\
             threadgroup float vec_smem[kHeadDim];\n\
             threadgroup float v_smem[kHeadDim];\n\
             threadgroup float red_smem[32];\n\
             (void)v_smem; (void)red_smem;\n\
             bool is_q = head_idx < kNumQHeads;\n\
             uint local_h = is_q ? head_idx : (head_idx - kNumQHeads);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 vec_smem[d] = float(is_q ? q[local_h * kHeadDim + d] : k[local_h * kHeadDim + d]);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);",
        bufs.join(",\n    ")
    );

    if qk_norm {
        let w_expr = if one_plus_weight {
            "(1.0f + float(norm_w[d]))"
        } else {
            "float(norm_w[d])"
        };
        let _ = writeln!(
            out,
            "    device const bfloat* norm_w = is_q ? q_norm_w : k_norm_w;\n\
             float sq = 0.0f;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 sq = fma(vec_smem[d], vec_smem[d], sq);\n\
             }}\n\
             float inv_rms = rsqrt(tg_reduce_sum(sq, tid, {threads}u, red_smem) / float(kHeadDim) + p.eps);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 vec_smem[d] *= inv_rms * {w_expr};\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);"
        );
    }

    if rot_dim > 0 {
        let _ = writeln!(
            out,
            "    for (uint i = tid; i < kHalfRot; i += {threads}u) {{\n\
                 float freq = pow(kRopeTheta, -2.0f * float(i) / float(kRotDim));\n\
                 float angle = float(p.pos) * freq;\n\
                 float s = sin(angle);\n\
                 float c = cos(angle);\n\
                 float x0 = vec_smem[i];\n\
                 float x1 = vec_smem[i + kHalfRot];\n\
                 vec_smem[i] = fma(x0, c, -x1 * s);\n\
                 vec_smem[i + kHalfRot] = fma(x0, s, x1 * c);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);"
        );
    }

    let _ = writeln!(
        out,
        "    if (is_q) {{\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 q[local_h * kHeadDim + d] = bfloat(vec_smem[d]);\n\
             }}\n\
         }} else {{\n\
             size_t kv_base = (size_t(p.pos) * kNumKvHeads + size_t(local_h)) * kHeadDim;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 v_smem[d] = float(v[local_h * kHeadDim + d]);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);"
    );

    if is_8bit_kv {
        let k_st = msl_store_expr(kv_enc, "vec_smem[d] * inv_sc");
        let v_st = msl_store_expr(kv_enc, "v_smem[d] * inv_sc");
        let _ = writeln!(
            out,
            "        float local_max = 0.0f;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 local_max = max(local_max, max(abs(vec_smem[d]), abs(v_smem[d])));\n\
             }}\n\
             float amax = tg_reduce_max(local_max, tid, {threads}u, red_smem);\n\
             float sc = max(amax / {kv_quant_max}, 1.0e-6f);\n\
             float inv_sc = 1.0f / sc;\n\
             if (tid == 0u) {{\n\
                 kv_scales[size_t(p.pos) * kNumKvHeads + size_t(local_h)] = sc;\n\
             }}\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_cache[kv_base + d] = {k_st};\n\
                 v_cache[kv_base + d] = {v_st};\n\
             }}"
        );
    } else {
        let k_st = msl_store_expr(kv_enc, "vec_smem[d]");
        let v_st = msl_store_expr(kv_enc, "v_smem[d]");
        let _ = writeln!(
            out,
            "        if (tid == 0u) {{\n\
                 kv_scales[size_t(p.pos) * kNumKvHeads + size_t(local_h)] = 1.0f;\n\
             }}\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_cache[kv_base + d] = {k_st};\n\
                 v_cache[kv_base + d] = {v_st};\n\
             }}"
        );
    }
    let _ = writeln!(out, "    }}\n}}");
    [(num_q_heads + num_kv_heads) as u32, 1, 1]
}
