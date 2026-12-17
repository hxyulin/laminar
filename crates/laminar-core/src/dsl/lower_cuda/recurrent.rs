//! Recurrent GDN, causal conv1d, and SSM CUDA codegen.

use std::fmt::Write as _;

use crate::dsl::{
    epilogue::{EpilogueContext, EpilogueRequirements, emit_cuda_epilogue},
    schedule::PdlTrigger,
    spec::{ArgRole, KernelProgram, QuantEncoding},
};

use super::{cluster_attr, launch_bounds_attr, ptr_param};

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Passes unpacked KernelBody::RecurrentGdnStep fields directly for CUDA codegen."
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
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let st_ty = state_enc.cuda_storage_type();
    let eff_k_heads = if num_k_heads == 0 {
        num_heads
    } else {
        num_k_heads
    };
    let head_ratio = (num_heads / eff_k_heads).max(1);

    let mut params = vec![
        ptr_param(
            "__nv_bfloat16",
            "q",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "k",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "v",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "alpha_gate",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "beta_gate",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(st_ty, "state", ArgRole::State, false, pdl_enabled),
        ptr_param("float", "out", ArgRole::Output, false, pdl_enabled),
    ];
    if gated_rmsnorm {
        params.push(ptr_param(
            "__nv_bfloat16",
            "z_gate",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
        params.push(ptr_param(
            "__nv_bfloat16",
            "norm_weight",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    params.push("int pdl_active".to_owned());

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let fast_halfwarp = head_dim == 128
        && matches!(
            state_enc,
            QuantEncoding::F16 | QuantEncoding::Bf16 | QuantEncoding::F32
        );
    let split_rows = if fast_halfwarp && !gated_rmsnorm {
        sched.split_k.clamp(1, 4)
    } else {
        1
    };

    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = {head_dim};\n\
         constexpr int kNumHeads = {num_heads};\n\
         constexpr int kHeadRatio = {head_ratio};\n\
         constexpr int kSplitRows = {split_rows};\n\
         const int h = static_cast<int>(blockIdx.x);\n\
         if (h >= kNumHeads) return;\n\
         const int row_part = static_cast<int>(blockIdx.y);\n\
         (void)row_part; (void)kSplitRows;\n\
         const int k_head = h / kHeadRatio;\n\
         const int tid = static_cast<int>(threadIdx.x);"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let state_store = match state_enc {
        QuantEncoding::Bf16 => "__float2bfloat16_rn(s_new)",
        QuantEncoding::F16 => "__float2half_rn(s_new)",
        _ => "s_new",
    };

    let _ = writeln!(
        out,
        "    extern __shared__ float smem_kv[];\n\
         float* k_smem = smem_kv;\n\
         float* q_smem = k_smem + kHeadDim;\n\
         float* o_smem = q_smem + kHeadDim;\n\
         float* red_smem = o_smem + {};\n\
         (void)o_smem; (void)red_smem;\n\
         for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
             k_smem[d] = __bfloat162float(k[k_head * kHeadDim + d]);\n\
             q_smem[d] = __bfloat162float(q[k_head * kHeadDim + d]);\n\
         }}\n\
         __syncthreads();",
        if gated_rmsnorm { head_dim } else { 0 }
    );
    if l2_norm_qk {
        let _ = writeln!(
            out,
            "    float k_sq = 0.0f, q_sq = 0.0f;\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 k_sq = fmaf(k_smem[d], k_smem[d], k_sq);\n\
                 q_sq = fmaf(q_smem[d], q_smem[d], q_sq);\n\
             }}\n\
             const float inv_k = rsqrtf(siphon_dsl::block_reduce_sum(k_sq, red_smem) + 1.0e-6f);\n\
             const float inv_q = rsqrtf(siphon_dsl::block_reduce_sum(q_sq, red_smem) + 1.0e-6f);\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 k_smem[d] *= inv_k;\n\
                 q_smem[d] *= inv_q;\n\
             }}\n\
             __syncthreads();"
        );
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
        indent: "            ",
    };

    if fast_halfwarp {
        // Coalesced 16-lane half-warp single-pass register-cached GDN step (head_dim=128):
        // Each half-warp loads 1 full 128-element state row once via 128-bit uint4 (F16/BF16)
        // or 2x float4 (F32), reduces pred in 4 warp-shuffles, updates state in registers,
        // writes back once via 128-bit store, and reduces val in 4 warp-shuffles.
        let _ = writeln!(
            out,
            "    const float alpha = alpha_gate[h];\n\
             const float beta = beta_gate[h];\n\
             const int hw_id = tid >> 4;\n\
             const int num_hw = static_cast<int>(blockDim.x) >> 4;\n\
             const int sub_lane = tid & 15;\n\
             const int rows_per_part = kHeadDim / kSplitRows;\n\
             const int row_begin = row_part * rows_per_part;\n\
             const int row_end = (row_part + 1 == kSplitRows) ? kHeadDim : (row_begin + rows_per_part);\n\
             const float4 k0 = reinterpret_cast<const float4*>(k_smem)[sub_lane * 2 + 0];\n\
             const float4 k1 = reinterpret_cast<const float4*>(k_smem)[sub_lane * 2 + 1];\n\
             const float4 q0 = reinterpret_cast<const float4*>(q_smem)[sub_lane * 2 + 0];\n\
             const float4 q1 = reinterpret_cast<const float4*>(q_smem)[sub_lane * 2 + 1];\n\
             for (int row = row_begin + hw_id; row < row_end; row += num_hw) {{\n\
                 const size_t s_base = (static_cast<size_t>(h) * kHeadDim + static_cast<size_t>(row)) * kHeadDim;"
        );
        match state_enc {
            QuantEncoding::F16 => {
                let _ = writeln!(
                    out,
                    "        uint4* s_ptr = reinterpret_cast<uint4*>(state + s_base) + sub_lane;\n\
                     const uint4 raw = *s_ptr;\n\
                     const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);\n\
                     const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);\n\
                     const __half2 h2 = *reinterpret_cast<const __half2*>(&raw.z);\n\
                     const __half2 h3 = *reinterpret_cast<const __half2*>(&raw.w);\n\
                     float s0 = __low2float(h0) * alpha, s1 = __high2float(h0) * alpha;\n\
                     float s2 = __low2float(h1) * alpha, s3 = __high2float(h1) * alpha;\n\
                     float s4 = __low2float(h2) * alpha, s5 = __high2float(h2) * alpha;\n\
                     float s6 = __low2float(h3) * alpha, s7 = __high2float(h3) * alpha;\n\
                     float pred = fmaf(s0, k0.x, fmaf(s1, k0.y, fmaf(s2, k0.z, fmaf(s3, k0.w,\n\
                                  fmaf(s4, k1.x, fmaf(s5, k1.y, fmaf(s6, k1.z, s7 * k1.w)))))));\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 1);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 2);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 4);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 8);\n\
                     const float delta = beta * (__bfloat162float(v[h * kHeadDim + row]) - pred);\n\
                     s0 = fmaf(delta, k0.x, s0); s1 = fmaf(delta, k0.y, s1);\n\
                     s2 = fmaf(delta, k0.z, s2); s3 = fmaf(delta, k0.w, s3);\n\
                     s4 = fmaf(delta, k1.x, s4); s5 = fmaf(delta, k1.y, s5);\n\
                     s6 = fmaf(delta, k1.z, s6); s7 = fmaf(delta, k1.w, s7);\n\
                     uint4 packed;\n\
                     const __half2 o0 = __floats2half2_rn(s0, s1);\n\
                     const __half2 o1 = __floats2half2_rn(s2, s3);\n\
                     const __half2 o2 = __floats2half2_rn(s4, s5);\n\
                     const __half2 o3 = __floats2half2_rn(s6, s7);\n\
                     packed.x = *reinterpret_cast<const uint32_t*>(&o0);\n\
                     packed.y = *reinterpret_cast<const uint32_t*>(&o1);\n\
                     packed.z = *reinterpret_cast<const uint32_t*>(&o2);\n\
                     packed.w = *reinterpret_cast<const uint32_t*>(&o3);\n\
                     *s_ptr = packed;"
                );
            }
            QuantEncoding::Bf16 => {
                let _ = writeln!(
                    out,
                    "        uint4* s_ptr = reinterpret_cast<uint4*>(state + s_base) + sub_lane;\n\
                     const uint4 raw = *s_ptr;\n\
                     const __nv_bfloat162 h0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);\n\
                     const __nv_bfloat162 h1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);\n\
                     const __nv_bfloat162 h2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);\n\
                     const __nv_bfloat162 h3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);\n\
                     float s0 = __low2float(h0) * alpha, s1 = __high2float(h0) * alpha;\n\
                     float s2 = __low2float(h1) * alpha, s3 = __high2float(h1) * alpha;\n\
                     float s4 = __low2float(h2) * alpha, s5 = __high2float(h2) * alpha;\n\
                     float s6 = __low2float(h3) * alpha, s7 = __high2float(h3) * alpha;\n\
                     float pred = fmaf(s0, k0.x, fmaf(s1, k0.y, fmaf(s2, k0.z, fmaf(s3, k0.w,\n\
                                  fmaf(s4, k1.x, fmaf(s5, k1.y, fmaf(s6, k1.z, s7 * k1.w)))))));\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 1);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 2);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 4);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 8);\n\
                     const float delta = beta * (__bfloat162float(v[h * kHeadDim + row]) - pred);\n\
                     s0 = fmaf(delta, k0.x, s0); s1 = fmaf(delta, k0.y, s1);\n\
                     s2 = fmaf(delta, k0.z, s2); s3 = fmaf(delta, k0.w, s3);\n\
                     s4 = fmaf(delta, k1.x, s4); s5 = fmaf(delta, k1.y, s5);\n\
                     s6 = fmaf(delta, k1.z, s6); s7 = fmaf(delta, k1.w, s7);\n\
                     uint4 packed;\n\
                     const __nv_bfloat162 o0 = __floats2bfloat162_rn(s0, s1);\n\
                     const __nv_bfloat162 o1 = __floats2bfloat162_rn(s2, s3);\n\
                     const __nv_bfloat162 o2 = __floats2bfloat162_rn(s4, s5);\n\
                     const __nv_bfloat162 o3 = __floats2bfloat162_rn(s6, s7);\n\
                     packed.x = *reinterpret_cast<const uint32_t*>(&o0);\n\
                     packed.y = *reinterpret_cast<const uint32_t*>(&o1);\n\
                     packed.z = *reinterpret_cast<const uint32_t*>(&o2);\n\
                     packed.w = *reinterpret_cast<const uint32_t*>(&o3);\n\
                     *s_ptr = packed;"
                );
            }
            _ => {
                let _ = writeln!(
                    out,
                    "        float4* s_ptr = reinterpret_cast<float4*>(state + s_base) + sub_lane * 2;\n\
                     float4 r0 = s_ptr[0]; float4 r1 = s_ptr[1];\n\
                     float s0 = r0.x * alpha, s1 = r0.y * alpha, s2 = r0.z * alpha, s3 = r0.w * alpha;\n\
                     float s4 = r1.x * alpha, s5 = r1.y * alpha, s6 = r1.z * alpha, s7 = r1.w * alpha;\n\
                     float pred = fmaf(s0, k0.x, fmaf(s1, k0.y, fmaf(s2, k0.z, fmaf(s3, k0.w,\n\
                                  fmaf(s4, k1.x, fmaf(s5, k1.y, fmaf(s6, k1.z, s7 * k1.w)))))));\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 1);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 2);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 4);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 8);\n\
                     const float delta = beta * (__bfloat162float(v[h * kHeadDim + row]) - pred);\n\
                     s0 = fmaf(delta, k0.x, s0); s1 = fmaf(delta, k0.y, s1);\n\
                     s2 = fmaf(delta, k0.z, s2); s3 = fmaf(delta, k0.w, s3);\n\
                     s4 = fmaf(delta, k1.x, s4); s5 = fmaf(delta, k1.y, s5);\n\
                     s6 = fmaf(delta, k1.z, s6); s7 = fmaf(delta, k1.w, s7);\n\
                     s_ptr[0] = make_float4(s0, s1, s2, s3);\n\
                     s_ptr[1] = make_float4(s4, s5, s6, s7);"
                );
            }
        }
        let _ = writeln!(
            out,
            "        float val = fmaf(s0, q0.x, fmaf(s1, q0.y, fmaf(s2, q0.z, fmaf(s3, q0.w,\n\
                                 fmaf(s4, q1.x, fmaf(s5, q1.y, fmaf(s6, q1.z, s7 * q1.w)))))));\n\
             val += __shfl_xor_sync(0xffffffffu, val, 1);\n\
             val += __shfl_xor_sync(0xffffffffu, val, 2);\n\
             val += __shfl_xor_sync(0xffffffffu, val, 4);\n\
             val += __shfl_xor_sync(0xffffffffu, val, 8);"
        );
        if gated_rmsnorm {
            let _ = writeln!(
                out,
                "        if (sub_lane == 0) {{ o_smem[row] = val; }}\n\
                 }}\n\
                 __syncthreads();\n\
                 float o_sq = 0.0f;\n\
                 for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                     o_sq = fmaf(o_smem[d], o_smem[d], o_sq);\n\
                 }}\n\
                 const float inv_rms = rsqrtf(siphon_dsl::block_reduce_sum(o_sq, red_smem) / static_cast<float>(kHeadDim) + 1.0e-6f);\n\
                 for (int row = tid; row < kHeadDim; row += static_cast<int>(blockDim.x)) {{\n\
                     const float z_val = __bfloat162float(z_gate[h * kHeadDim + row]);\n\
                     float val = o_smem[row] * inv_rms * __bfloat162float(norm_weight[row]) * siphon_dsl::siluf(z_val);\n\
                     const int out_idx = h * kHeadDim + row;"
            );
            out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "    }}");
        } else {
            let _ = writeln!(
                out,
                "        if (sub_lane == 0) {{\n\
                     const int out_idx = h * kHeadDim + row;"
            );
            out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "        }}\n    }}");
        }
    } else {
        let _ = writeln!(
            out,
            "    const float alpha = alpha_gate[h];\n\
             const float beta = beta_gate[h];\n\
             for (int row = tid; row < kHeadDim; row += static_cast<int>(blockDim.x)) {{\n\
                 const size_t s_base = (static_cast<size_t>(h) * kHeadDim + static_cast<size_t>(row)) * kHeadDim;\n\
                 float pred = 0.0f;\n\
                 #pragma unroll 4\n\
                 for (int col = 0; col < kHeadDim; ++col) {{\n\
                     pred = fmaf(alpha * siphon_dsl::load_kv_f32(state, s_base + static_cast<size_t>(col)), k_smem[col], pred);\n\
                 }}\n\
                 const float delta = beta * (__bfloat162float(v[h * kHeadDim + row]) - pred);\n\
                 float val = 0.0f;\n\
                 #pragma unroll 4\n\
                 for (int col = 0; col < kHeadDim; ++col) {{\n\
                     const float s_old = siphon_dsl::load_kv_f32(state, s_base + static_cast<size_t>(col));\n\
                     const float s_new = fmaf(delta, k_smem[col], alpha * s_old);\n\
                     state[s_base + static_cast<size_t>(col)] = {state_store};\n\
                     val = fmaf(s_new, q_smem[col], val);\n\
                 }}"
        );

        if gated_rmsnorm {
            let _ = writeln!(
                out,
                "        o_smem[row] = val;\n\
                 }}\n\
                 __syncthreads();\n\
                 float o_sq = 0.0f;\n\
                 for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                     o_sq = fmaf(o_smem[d], o_smem[d], o_sq);\n\
                 }}\n\
                 const float inv_rms = rsqrtf(siphon_dsl::block_reduce_sum(o_sq, red_smem) / static_cast<float>(kHeadDim) + 1.0e-6f);\n\
                 for (int row = tid; row < kHeadDim; row += static_cast<int>(blockDim.x)) {{\n\
                     const float z_val = __bfloat162float(z_gate[h * kHeadDim + row]);\n\
                     float val = o_smem[row] * inv_rms * __bfloat162float(norm_weight[row]) * siphon_dsl::siluf(z_val);\n\
                     const int out_idx = h * kHeadDim + row;"
            );
        } else {
            let _ = writeln!(out, "        const int out_idx = h * kHeadDim + row;");
        }

        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(out, "    }}");
    }
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");

    [num_heads as u32, split_rows, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::CausalConv1dStep fields directly for CUDA codegen."
)]
pub(super) fn emit_causal_conv1d(
    out: &mut String,
    sym: &str,
    channels: usize,
    kernel_size: usize,
    silu: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let act_ty = act_enc.cuda_storage_type();
    let grid_x = (channels as u32).div_ceil(sched.block_threads);
    let params = [
        ptr_param(act_ty, "x", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(
            "float",
            "weight",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param("float", "bias", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param("float", "conv_state", ArgRole::State, false, pdl_enabled),
        ptr_param(act_ty, "out", ArgRole::Output, false, pdl_enabled),
        "int pdl_active".to_owned(),
    ];
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kChannels = {channels};\n\
         constexpr int kKernelSize = {kernel_size};\n\
         const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);\n\
         if (c >= kChannels) return;"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }
    let _ = writeln!(
        out,
        "    float acc = bias ? bias[c] : 0.0f;\n\
         const int w_base = c * kKernelSize;"
    );
    if kernel_size > 1 {
        let state_len = kernel_size - 1;
        let _ = writeln!(
            out,
            "    const int st_base = c * {state_len};\n\
             #pragma unroll\n\
             for (int k = 0; k < {state_len}; ++k) {{\n\
                 const float s_k = conv_state[st_base + k];\n\
                 acc = fmaf(s_k, weight[w_base + k], acc);\n\
                 if (k + 1 < {state_len}) {{\n\
                     conv_state[st_base + k] = conv_state[st_base + k + 1];\n\
                 }}\n\
             }}\n\
             const float x_cur = siphon_dsl::load_kv_f32(x, static_cast<size_t>(c));\n\
             acc = fmaf(x_cur, weight[w_base + {state_len}], acc);\n\
             conv_state[st_base + {}] = x_cur;",
            state_len - 1
        );
    } else {
        let _ = writeln!(
            out,
            "    (void)conv_state;\n\
             const float x_cur = siphon_dsl::load_kv_f32(x, static_cast<size_t>(c));\n\
             acc = fmaf(x_cur, weight[w_base], acc);"
        );
    }
    if silu {
        let _ = writeln!(out, "    acc = siphon_dsl::siluf(acc);");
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
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [grid_x, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RecurrentSsmStep fields directly for CUDA codegen."
)]
pub(super) fn emit_recurrent_ssm(
    out: &mut String,
    sym: &str,
    num_heads: usize,
    head_dim: usize,
    d_state: usize,
    state_enc: QuantEncoding,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let st_ty = state_enc.cuda_storage_type();
    let state_store = match state_enc {
        QuantEncoding::Bf16 => "__float2bfloat16_rn(h_new)",
        QuantEncoding::F16 => "__float2half_rn(h_new)",
        _ => "h_new",
    };
    let params = [
        ptr_param(
            "__nv_bfloat16",
            "x",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param("float", "dt_in", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(
            "float",
            "dt_bias",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "a_param",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param("float", "b_in", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param("float", "c_in", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(
            "float",
            "d_skip",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(st_ty, "state", ArgRole::State, false, pdl_enabled),
        ptr_param("float", "out", ArgRole::Output, false, pdl_enabled),
        "int pdl_active".to_owned(),
    ];
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kNumHeads = {num_heads};\n\
         constexpr int kHeadDim = {head_dim};\n\
         constexpr int kDState = {d_state};\n\
         const int h = static_cast<int>(blockIdx.x);\n\
         if (h >= kNumHeads) return;\n\
         const int tid = static_cast<int>(threadIdx.x);"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }
    let _ = writeln!(
        out,
        "    extern __shared__ float smem_bc[];\n\
         float* b_smem = smem_bc;\n\
         float* c_smem = b_smem + kDState;\n\
         for (int s = tid; s < kDState; s += static_cast<int>(blockDim.x)) {{\n\
             b_smem[s] = b_in[h * kDState + s];\n\
             c_smem[s] = c_in[h * kDState + s];\n\
         }}\n\
         __syncthreads();\n\
         const float dt = siphon_dsl::softplusf(dt_in[h] + dt_bias[h]);\n\
         const float decay = __expf(a_param[h] * dt);\n\
         const float d_val = d_skip[h];\n\
         for (int p = tid; p < kHeadDim; p += static_cast<int>(blockDim.x)) {{\n\
             const float x_val = __bfloat162float(x[h * kHeadDim + p]);\n\
             const float dt_x = dt * x_val;\n\
             const size_t s_base = (static_cast<size_t>(h) * kHeadDim + static_cast<size_t>(p)) * kDState;\n\
             float y = d_val * x_val;\n\
             #pragma unroll 4\n\
             for (int s = 0; s < kDState; ++s) {{\n\
                 const float h_old = siphon_dsl::load_kv_f32(state, s_base + static_cast<size_t>(s));\n\
                 const float h_new = fmaf(dt_x, b_smem[s], decay * h_old);\n\
                 state[s_base + static_cast<size_t>(s)] = {state_store};\n\
                 y = fmaf(c_smem[s], h_new, y);\n\
             }}\n\
             const int out_idx = h * kHeadDim + p;"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "y",
        gate: "y",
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
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}");
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [num_heads as u32, 1, 1]
}
