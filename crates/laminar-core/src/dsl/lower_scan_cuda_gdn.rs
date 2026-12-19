//! Zero-spill CUDA C++ lowering for Qwen 4 Gated DeltaNet (GDN) `ScanKind::DeltaRule` kernels.
//!
//! Unifies all 26 Qwen 4 GDN recurrence, speculative verify-record, and post-verify commit-replay
//! kernels across `{F32, F16, Bf16, Fp8E4m3}` state encodings and 8 execution modes (`Sequential`,
//! `BatchIndirect`, `VerifyHistory`, `VerifyRecord`, `BatchVerifyIndirect`, `CommitReplay`,
//! `CommitReplayBatch`, `CommitReplayMultiSlot`) while preserving:
//! - Exact C/CUDA entry symbol names, parameter ABIs, and CTA grid/block geometries.
//! - Pre-`pdl_wait()` state preloads and single-barrier epilogues on batched/verify FP8 hot paths.
//! - 0 B stack frame and 0 B register spills on `sm_120a` and `sm_89`.

use std::fmt::Write as _;

use crate::dsl::{
    scan_ir::{ScanExecMode, ScanSpec},
    schedule::TileSchedule,
    spec::QuantEncoding,
};

/// Emits shared self-contained CUDA helper functions for `ScanKind::DeltaRule` GDN kernels once
/// per translation unit.
pub fn emit_scan_delta_cuda_prelude(out: &mut String) {
    out.push_str(
        r#"
// --- Laminar Declarative Scan DeltaRule (Qwen 4 GDN) CUDA Helpers ---
namespace laminar_gdn_cuda {

constexpr uint64_t kGdnFp8HeadBytes = 128ull * 128ull + 128ull * sizeof(float);

__device__ __forceinline__ float2 ld_global_cs_f2(const float* p) {
    float2 v;
    asm volatile("ld.global.cs.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_global_cs_f2(float* p, float2 v) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(v.x), "f"(v.y) : "memory");
}

__device__ __forceinline__ uint32_t ld_global_cs_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_global_cs_u32(void* p, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint2 ld_global_cs_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_global_cs_u2(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}

template <bool kBf16>
__device__ __forceinline__ float2 unpack_state2(uint32_t raw) {
    if constexpr (kBf16) {
        return make_float2(siphon_dsl::bf16_lo(raw), siphon_dsl::bf16_hi(raw));
    } else {
        return __half22float2(*reinterpret_cast<const __half2*>(&raw));
    }
}

template <bool kBf16>
__device__ __forceinline__ uint32_t pack_state2(float a, float b) {
    if constexpr (kBf16) {
        return siphon_dsl::pack_bf16x2_f32(a, b);
    } else {
        const __half2 h = __float22half2_rn(make_float2(a, b));
        return *reinterpret_cast<const uint32_t*>(&h);
    }
}

__device__ __forceinline__ float4 unpack_e4m3x4_scaled(uint32_t raw, float4 sc) {
    const float2 lo = siphon_dsl::unpack_e4m3x2_scaled(static_cast<uint16_t>(raw & 0xffffu), sc.x, sc.y);
    const float2 hi = siphon_dsl::unpack_e4m3x2_scaled(static_cast<uint16_t>(raw >> 16u), sc.z, sc.w);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ float gdn_fp8_col_scale(float col_max) {
    return (col_max > 1e-30f) ? (col_max * (1.0f / 448.0f)) : 0.0f;
}

} // namespace laminar_gdn_cuda
"#,
    );
}

/// Lowers Qwen 4 GDN `ScanKind::DeltaRule` descriptors into zero-spill CUDA kernel bodies.
pub fn emit_qwen4_gdn_delta_cuda(
    out: &mut String,
    spec: &ScanSpec,
    pdl_enabled: bool,
    sched: &TileSchedule,
) -> [u32; 3] {
    let st_enc = spec.state_encoding();
    match spec.mode {
        ScanExecMode::Sequential => emit_gdn_sequential(out, st_enc, pdl_enabled),
        ScanExecMode::BatchIndirect { .. } => emit_gdn_batch(out, st_enc, pdl_enabled, sched),
        ScanExecMode::VerifyHistory => emit_gdn_verify_history(out),
        ScanExecMode::VerifyRecord => emit_gdn_verify_record(out, st_enc, pdl_enabled),
        ScanExecMode::BatchVerifyIndirect { .. } => {
            emit_gdn_verify_record_batch(out, st_enc, pdl_enabled)
        }
        ScanExecMode::CommitReplay => emit_gdn_commit_replay(out),
        ScanExecMode::CommitReplayBatch => emit_gdn_commit_replay_batch(out, st_enc),
        ScanExecMode::CommitReplayMultiSlot => emit_gdn_commit_replay_multi_slot(out, st_enc),
        _ => {
            let _ = writeln!(out, "}}");
            [1, 1, 1]
        }
    }
}

fn pdl_pair(pdl_enabled: bool) -> &'static str {
    if pdl_enabled {
        "    siphon_dsl::pdl_wait();\n    siphon_dsl::pdl_trigger();\n"
    } else {
        ""
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits parameterized Qwen 4 GDN sequential recurrence CUDA body across F32/F16/Bf16/Fp8E4m3."
)]
fn emit_gdn_sequential(out: &mut String, st_enc: QuantEncoding, pdl_enabled: bool) -> [u32; 3] {
    let pdl = pdl_pair(pdl_enabled);
    if st_enc == QuantEncoding::F32 {
        let _ = writeln!(
            out,
            "    constexpr int kHeadDim = 128;\n\
                 const int h = static_cast<int>(blockIdx.x) >> 3;\n\
                 const int v_tile = static_cast<int>(blockIdx.x) & 7;\n\
                 if (h >= num_v_heads) return;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int kg = tid >> 4;\n\
                 const int vc = tid & 15;\n\
                 const int v_col = v_tile * 16 + vc;\n\
                 const int k_base = kg * 16;\n\
                 const int kh = h / (num_v_heads / num_k_heads);\n\
                 const int key_dim = num_k_heads * kHeadDim;\n\
                 const int value_dim = num_v_heads * kHeadDim;\n\
                 const int qkv_stride = 2 * key_dim + value_dim;\n\
                 __shared__ float smem_q[kHeadDim];\n\
                 __shared__ float smem_k[kHeadDim];\n\
                 __shared__ float smem_red[8][16];\n\
                 __shared__ float smem_red_out[8][16];\n\
                 __shared__ float smem_qnorm[4];\n\
                 __shared__ float smem_knorm[4];\n\
                 const float neg_a = -expf(a_log[h]);\n\
                 const float dt_b = dt_bias[h];\n\
             {pdl}\
                 float* s_head = state + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);\n\
                 float s_reg[16];\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) s_reg[j] = s_head[(k_base + j) * kHeadDim + v_col];\n\
                 constexpr float kQScale = 0.08838834764831845f;\n\
                 for (int r = 0; r < rows; ++r) {{\n\
                     const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;\n\
                     const float q_raw = siphon_dsl::bf16_to_f32(row_qkv[kh * kHeadDim + tid]);\n\
                     const float k_raw = siphon_dsl::bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);\n\
                     const float q_sq = siphon_dsl::warp_sum_f32(q_raw * q_raw);\n\
                     const float k_sq = siphon_dsl::warp_sum_f32(k_raw * k_raw);\n\
                     if (lane == 0) {{ smem_qnorm[warp] = q_sq; smem_knorm[warp] = k_sq; }}\n\
                     __syncthreads();\n\
                     const float q_inv = rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;\n\
                     const float k_inv = rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);\n\
                     smem_q[tid] = q_raw * q_inv;\n\
                     smem_k[tid] = k_raw * k_inv;\n\
                     __syncthreads();\n\
                     const float beta = siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));\n\
                     const float a_val = siphon_dsl::bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);\n\
                     const float decay = expf(neg_a * siphon_dsl::softplusf(a_val + dt_b));\n\
                     const float v_val = siphon_dsl::bf16_to_f32(row_qkv[2 * key_dim + h * kHeadDim + v_col]);\n\
                     float kv_part = 0.0f;\n\
                     #pragma unroll\n\
                     for (int j = 0; j < 16; ++j) {{ s_reg[j] *= decay; kv_part = fmaf(s_reg[j], smem_k[k_base + j], kv_part); }}\n\
                     smem_red[kg][vc] = kv_part;\n\
                     __syncthreads();\n\
                     const float kv_mem = ((smem_red[0][vc] + smem_red[1][vc]) + (smem_red[2][vc] + smem_red[3][vc])) +\n\
                                          ((smem_red[4][vc] + smem_red[5][vc]) + (smem_red[6][vc] + smem_red[7][vc]));\n\
                     const float delta = (v_val - kv_mem) * beta;\n\
                     float out_part = 0.0f;\n\
                     #pragma unroll\n\
                     for (int j = 0; j < 16; ++j) {{ s_reg[j] = fmaf(smem_k[k_base + j], delta, s_reg[j]); out_part = fmaf(s_reg[j], smem_q[k_base + j], out_part); }}\n\
                     smem_red_out[kg][vc] = out_part;\n\
                     __syncthreads();\n\
                     if (kg == 0) {{\n\
                         const float out_val = ((smem_red_out[0][vc] + smem_red_out[1][vc]) + (smem_red_out[2][vc] + smem_red_out[3][vc])) +\n\
                                               ((smem_red_out[4][vc] + smem_red_out[5][vc]) + (smem_red_out[6][vc] + smem_red_out[7][vc]));\n\
                         core_out[static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col] = siphon_dsl::f32_to_bf16(out_val);\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) s_head[(k_base + j) * kHeadDim + v_col] = s_reg[j];\n\
             }}"
        );
        return [256, 1, 1];
    }

    let is_fp8 = st_enc == QuantEncoding::Fp8E4m3;
    let is_bf16 = st_enc == QuantEncoding::Bf16;
    let k_bf16 = if is_bf16 { "true" } else { "false" };
    let load_state = if is_fp8 {
        "    uint8_t* s_head = state + static_cast<uint64_t>(h) * laminar_gdn_cuda::kGdnFp8HeadBytes;\n\
             float* s_scales = reinterpret_cast<float*>(s_head + kHeadDim * kHeadDim);\n\
             const float sc0_in = s_scales[v_col0];\n\
             const float sc1_in = s_scales[v_col0 + 1];\n\
             float2 s_reg[16];\n\
             #pragma unroll\n\
             for (int j = 0; j < 16; ++j) {\n\
                 s_reg[j] = siphon_dsl::unpack_e4m3x2_scaled(siphon_dsl::ld_global_cs_u16(s_head + (k_base + j) * kHeadDim + v_col0), sc0_in, sc1_in);\n\
             }\n\
             auto red8_max = [](const float (&arr)[8][32], int col) -> float {\n\
                 return fmaxf(fmaxf(fmaxf(arr[0][col], arr[1][col]), fmaxf(arr[2][col], arr[3][col])),\n\
                              fmaxf(fmaxf(arr[4][col], arr[5][col]), fmaxf(arr[6][col], arr[7][col])));\n\
             };\n\
             float final_sc0 = sc0_in, final_sc1 = sc1_in;\n\
             float final_inv0 = (sc0_in > 0.0f) ? (1.0f / sc0_in) : 0.0f;\n\
             float final_inv1 = (sc1_in > 0.0f) ? (1.0f / sc1_in) : 0.0f;"
            .to_owned()
    } else {
        format!(
            "    uint16_t* s_head = state + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);\n\
                 float2 s_reg[16];\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{\n\
                     s_reg[j] = laminar_gdn_cuda::unpack_state2<{k_bf16}>(laminar_gdn_cuda::ld_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0));\n\
                 }}"
        )
    };
    let amax_decl = if is_fp8 {
        "        float amax0 = 0.0f, amax1 = 0.0f;\n"
    } else {
        ""
    };
    let amax_track = if is_fp8 {
        "            amax0 = fmaxf(amax0, fabsf(s_reg[j].x));\n\
                     amax1 = fmaxf(amax1, fabsf(s_reg[j].y));\n"
    } else {
        ""
    };
    let post_step = if is_fp8 {
        "        smem_red[kg][vc2 * 2] = amax0;\n\
                 smem_red[kg][vc2 * 2 + 1] = amax1;\n\
                 if (kg == 0) {\n\
                     const float out_val0 = ((smem_red_out[0][vc2 * 2] + smem_red_out[1][vc2 * 2]) + (smem_red_out[2][vc2 * 2] + smem_red_out[3][vc2 * 2])) +\n\
                                            ((smem_red_out[4][vc2 * 2] + smem_red_out[5][vc2 * 2]) + (smem_red_out[6][vc2 * 2] + smem_red_out[7][vc2 * 2]));\n\
                     const float out_val1 = ((smem_red_out[0][vc2 * 2 + 1] + smem_red_out[1][vc2 * 2 + 1]) + (smem_red_out[2][vc2 * 2 + 1] + smem_red_out[3][vc2 * 2 + 1])) +\n\
                                            ((smem_red_out[4][vc2 * 2 + 1] + smem_red_out[5][vc2 * 2 + 1]) + (smem_red_out[6][vc2 * 2 + 1] + smem_red_out[7][vc2 * 2 + 1]));\n\
                     __nv_bfloat16* dst = core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col0;\n\
                     dst[0] = siphon_dsl::f32_to_bf16(out_val0); dst[1] = siphon_dsl::f32_to_bf16(out_val1);\n\
                 }\n\
                 __syncthreads();\n\
                 final_sc0 = laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red, vc2 * 2));\n\
                 final_sc1 = laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red, vc2 * 2 + 1));\n\
                 final_inv0 = (final_sc0 > 0.0f) ? (1.0f / final_sc0) : 0.0f;\n\
                 final_inv1 = (final_sc1 > 0.0f) ? (1.0f / final_sc1) : 0.0f;\n\
                 if (r + 1 < rows) {\n\
                     #pragma unroll\n\
                     for (int j = 0; j < 16; ++j) {\n\
                         s_reg[j] = siphon_dsl::unpack_e4m3x2_scaled(siphon_dsl::pack_e4m3x2_f32(s_reg[j].x * final_inv0, s_reg[j].y * final_inv1), final_sc0, final_sc1);\n\
                     }\n\
                     __syncthreads();\n\
                 }"
            .to_owned()
    } else {
        format!(
            "        if (kg == 0) {{\n\
                         const float out_val0 = ((smem_red_out[0][vc2 * 2] + smem_red_out[1][vc2 * 2]) + (smem_red_out[2][vc2 * 2] + smem_red_out[3][vc2 * 2])) +\n\
                                                ((smem_red_out[4][vc2 * 2] + smem_red_out[5][vc2 * 2]) + (smem_red_out[6][vc2 * 2] + smem_red_out[7][vc2 * 2]));\n\
                         const float out_val1 = ((smem_red_out[0][vc2 * 2 + 1] + smem_red_out[1][vc2 * 2 + 1]) + (smem_red_out[2][vc2 * 2 + 1] + smem_red_out[3][vc2 * 2 + 1])) +\n\
                                                ((smem_red_out[4][vc2 * 2 + 1] + smem_red_out[5][vc2 * 2 + 1]) + (smem_red_out[6][vc2 * 2 + 1] + smem_red_out[7][vc2 * 2 + 1]));\n\
                         __nv_bfloat16* dst = core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col0;\n\
                         dst[0] = siphon_dsl::f32_to_bf16(out_val0); dst[1] = siphon_dsl::f32_to_bf16(out_val1);\n\
                     }}\n\
                     if (r + 1 < rows) {{\n\
                         #pragma unroll\n\
                         for (int j = 0; j < 16; ++j) {{\n\
                             s_reg[j] = laminar_gdn_cuda::unpack_state2<{k_bf16}>(laminar_gdn_cuda::pack_state2<{k_bf16}>(s_reg[j].x, s_reg[j].y));\n\
                         }}\n\
                         __syncthreads();\n\
                     }}"
        )
    };
    let store_state = if is_fp8 {
        "    if (kg == 0) { s_scales[v_col0] = final_sc0; s_scales[v_col0 + 1] = final_sc1; }\n\
             #pragma unroll\n\
             for (int j = 0; j < 16; ++j) {\n\
                 siphon_dsl::st_global_cs_u16(s_head + (k_base + j) * kHeadDim + v_col0,\n\
                                              siphon_dsl::pack_e4m3x2_f32(s_reg[j].x * final_inv0, s_reg[j].y * final_inv1));\n\
             }"
            .to_owned()
    } else {
        format!(
            "    #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{\n\
                     laminar_gdn_cuda::st_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0,\n\
                                                        laminar_gdn_cuda::pack_state2<{k_bf16}>(s_reg[j].x, s_reg[j].y));\n\
                 }}"
        )
    };

    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = 128;\n\
             const int h = static_cast<int>(blockIdx.x) >> 2;\n\
             const int v_tile = static_cast<int>(blockIdx.x) & 3;\n\
             if (h >= num_v_heads) return;\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             const int kg = tid >> 4;\n\
             const int vc2 = tid & 15;\n\
             const int v_col0 = v_tile * 32 + vc2 * 2;\n\
             const int k_base = kg * 16;\n\
             const int kh = h / (num_v_heads / num_k_heads);\n\
             const int key_dim = num_k_heads * kHeadDim;\n\
             const int value_dim = num_v_heads * kHeadDim;\n\
             const int qkv_stride = 2 * key_dim + value_dim;\n\
             __shared__ float smem_q[kHeadDim];\n\
             __shared__ float smem_k[kHeadDim];\n\
             __shared__ float smem_red[8][32];\n\
             __shared__ float smem_red_out[8][32];\n\
             __shared__ float smem_qnorm[4];\n\
             __shared__ float smem_knorm[4];\n\
             const float neg_a = -expf(a_log[h]);\n\
             const float dt_b = dt_bias[h];\n\
         {pdl}\
         {load_state}\n\
             constexpr float kQScale = 0.08838834764831845f;\n\
             for (int r = 0; r < rows; ++r) {{\n\
                 const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;\n\
                 const float q_raw = siphon_dsl::bf16_to_f32(row_qkv[kh * kHeadDim + tid]);\n\
                 const float k_raw = siphon_dsl::bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);\n\
                 const float q_sq = siphon_dsl::warp_sum_f32(q_raw * q_raw);\n\
                 const float k_sq = siphon_dsl::warp_sum_f32(k_raw * k_raw);\n\
                 if (lane == 0) {{ smem_qnorm[warp] = q_sq; smem_knorm[warp] = k_sq; }}\n\
                 __syncthreads();\n\
                 const float q_inv = rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;\n\
                 const float k_inv = rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);\n\
                 smem_q[tid] = q_raw * q_inv;\n\
                 smem_k[tid] = k_raw * k_inv;\n\
                 __syncthreads();\n\
                 const float beta = siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));\n\
                 const float a_val = siphon_dsl::bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);\n\
                 const float decay = expf(neg_a * siphon_dsl::softplusf(a_val + dt_b));\n\
                 const __nv_bfloat16* v_ptr = row_qkv + 2 * key_dim + h * kHeadDim + v_col0;\n\
                 const float v_val0 = siphon_dsl::bf16_to_f32(v_ptr[0]);\n\
                 const float v_val1 = siphon_dsl::bf16_to_f32(v_ptr[1]);\n\
                 float kv_part0 = 0.0f, kv_part1 = 0.0f;\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{\n\
                     const float kj = smem_k[k_base + j];\n\
                     s_reg[j].x *= decay; s_reg[j].y *= decay;\n\
                     kv_part0 = fmaf(s_reg[j].x, kj, kv_part0);\n\
                     kv_part1 = fmaf(s_reg[j].y, kj, kv_part1);\n\
                 }}\n\
                 smem_red[kg][vc2 * 2] = kv_part0;\n\
                 smem_red[kg][vc2 * 2 + 1] = kv_part1;\n\
                 __syncthreads();\n\
                 const float kv_mem0 = ((smem_red[0][vc2 * 2] + smem_red[1][vc2 * 2]) + (smem_red[2][vc2 * 2] + smem_red[3][vc2 * 2])) +\n\
                                       ((smem_red[4][vc2 * 2] + smem_red[5][vc2 * 2]) + (smem_red[6][vc2 * 2] + smem_red[7][vc2 * 2]));\n\
                 const float kv_mem1 = ((smem_red[0][vc2 * 2 + 1] + smem_red[1][vc2 * 2 + 1]) + (smem_red[2][vc2 * 2 + 1] + smem_red[3][vc2 * 2 + 1])) +\n\
                                       ((smem_red[4][vc2 * 2 + 1] + smem_red[5][vc2 * 2 + 1]) + (smem_red[6][vc2 * 2 + 1] + smem_red[7][vc2 * 2 + 1]));\n\
                 const float delta0 = (v_val0 - kv_mem0) * beta;\n\
                 const float delta1 = (v_val1 - kv_mem1) * beta;\n\
                 float out_part0 = 0.0f, out_part1 = 0.0f;\n\
         {amax_decl}\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{\n\
                     const float kj = smem_k[k_base + j];\n\
                     const float qj = smem_q[k_base + j];\n\
                     s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);\n\
                     s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);\n\
                     out_part0 = fmaf(s_reg[j].x, qj, out_part0);\n\
                     out_part1 = fmaf(s_reg[j].y, qj, out_part1);\n\
         {amax_track}\
                 }}\n\
                 smem_red_out[kg][vc2 * 2] = out_part0;\n\
                 smem_red_out[kg][vc2 * 2 + 1] = out_part1;\n\
                 __syncthreads();\n\
         {post_step}\n\
             }}\n\
         {store_state}\n\
         }}"
    );
    [128, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits parameterized Qwen 4 GDN batched indirect recurrence CUDA body across F32/F16/Bf16/Fp8E4m3."
)]
fn emit_gdn_batch(
    out: &mut String,
    st_enc: QuantEncoding,
    pdl_enabled: bool,
    sched: &TileSchedule,
) -> [u32; 3] {
    let pdl = pdl_pair(pdl_enabled);
    if st_enc == QuantEncoding::F32 {
        let _ = writeln!(
            out,
            "    constexpr int kHeadDim = 128;\n\
                 const int h = static_cast<int>(blockIdx.x) >> 2;\n\
                 const int v_tile = static_cast<int>(blockIdx.x) & 3;\n\
                 const int r = static_cast<int>(blockIdx.y);\n\
                 if (r >= batch || h >= num_v_heads) return;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int kg = tid >> 4;\n\
                 const int vc2 = tid & 15;\n\
                 const int v_col0 = v_tile * 32 + vc2 * 2;\n\
                 const int k_base = kg * 16;\n\
                 const int kh = h / (num_v_heads / num_k_heads);\n\
                 const int key_dim = num_k_heads * kHeadDim;\n\
                 const int value_dim = num_v_heads * kHeadDim;\n\
                 const int qkv_stride = 2 * key_dim + value_dim;\n\
                 __shared__ float smem_q[kHeadDim];\n\
                 __shared__ float smem_k[kHeadDim];\n\
                 __shared__ float smem_red[8][32];\n\
                 __shared__ float smem_red_out[8][32];\n\
                 __shared__ float smem_qnorm[4];\n\
                 __shared__ float smem_knorm[4];\n\
                 const float neg_a = -expf(a_log[h]);\n\
                 const float dt_b = dt_bias[h];\n\
             {pdl}\
                 float* state = reinterpret_cast<float*>(state_ptrs[slot_ids[r]]);\n\
                 float* s_head = state + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);\n\
                 float2 s_reg[16];\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) s_reg[j] = laminar_gdn_cuda::ld_global_cs_f2(s_head + (k_base + j) * kHeadDim + v_col0);\n\
                 constexpr float kQScale = 0.08838834764831845f;\n\
                 const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;\n\
                 const float q_raw = siphon_dsl::bf16_to_f32(row_qkv[kh * kHeadDim + tid]);\n\
                 const float k_raw = siphon_dsl::bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);\n\
                 const float q_sq = siphon_dsl::warp_sum_f32(q_raw * q_raw);\n\
                 const float k_sq = siphon_dsl::warp_sum_f32(k_raw * k_raw);\n\
                 if (lane == 0) {{ smem_qnorm[warp] = q_sq; smem_knorm[warp] = k_sq; }}\n\
                 __syncthreads();\n\
                 const float q_inv = rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;\n\
                 const float k_inv = rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);\n\
                 smem_q[tid] = q_raw * q_inv;\n\
                 smem_k[tid] = k_raw * k_inv;\n\
                 __syncthreads();\n\
                 const float beta = siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));\n\
                 const float a_val = siphon_dsl::bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);\n\
                 const float decay = expf(neg_a * siphon_dsl::softplusf(a_val + dt_b));\n\
                 const __nv_bfloat16* v_ptr = row_qkv + 2 * key_dim + h * kHeadDim + v_col0;\n\
                 const float v_val0 = siphon_dsl::bf16_to_f32(v_ptr[0]);\n\
                 const float v_val1 = siphon_dsl::bf16_to_f32(v_ptr[1]);\n\
                 float kv_part0 = 0.0f, kv_part1 = 0.0f;\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{\n\
                     const float kj = smem_k[k_base + j];\n\
                     s_reg[j].x *= decay; s_reg[j].y *= decay;\n\
                     kv_part0 = fmaf(s_reg[j].x, kj, kv_part0);\n\
                     kv_part1 = fmaf(s_reg[j].y, kj, kv_part1);\n\
                 }}\n\
                 smem_red[kg][vc2 * 2] = kv_part0;\n\
                 smem_red[kg][vc2 * 2 + 1] = kv_part1;\n\
                 __syncthreads();\n\
                 const float kv_mem0 = ((smem_red[0][vc2 * 2] + smem_red[1][vc2 * 2]) + (smem_red[2][vc2 * 2] + smem_red[3][vc2 * 2])) +\n\
                                       ((smem_red[4][vc2 * 2] + smem_red[5][vc2 * 2]) + (smem_red[6][vc2 * 2] + smem_red[7][vc2 * 2]));\n\
                 const float kv_mem1 = ((smem_red[0][vc2 * 2 + 1] + smem_red[1][vc2 * 2 + 1]) + (smem_red[2][vc2 * 2 + 1] + smem_red[3][vc2 * 2 + 1])) +\n\
                                       ((smem_red[4][vc2 * 2 + 1] + smem_red[5][vc2 * 2 + 1]) + (smem_red[6][vc2 * 2 + 1] + smem_red[7][vc2 * 2 + 1]));\n\
                 const float delta0 = (v_val0 - kv_mem0) * beta;\n\
                 const float delta1 = (v_val1 - kv_mem1) * beta;\n\
                 float out_part0 = 0.0f, out_part1 = 0.0f;\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{\n\
                     const float kj = smem_k[k_base + j];\n\
                     const float qj = smem_q[k_base + j];\n\
                     s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);\n\
                     s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);\n\
                     out_part0 = fmaf(s_reg[j].x, qj, out_part0);\n\
                     out_part1 = fmaf(s_reg[j].y, qj, out_part1);\n\
                 }}\n\
                 smem_red_out[kg][vc2 * 2] = out_part0;\n\
                 smem_red_out[kg][vc2 * 2 + 1] = out_part1;\n\
                 __syncthreads();\n\
                 if (kg == 0) {{\n\
                     const float out_val0 = ((smem_red_out[0][vc2 * 2] + smem_red_out[1][vc2 * 2]) + (smem_red_out[2][vc2 * 2] + smem_red_out[3][vc2 * 2])) +\n\
                                            ((smem_red_out[4][vc2 * 2] + smem_red_out[5][vc2 * 2]) + (smem_red_out[6][vc2 * 2] + smem_red_out[7][vc2 * 2]));\n\
                     const float out_val1 = ((smem_red_out[0][vc2 * 2 + 1] + smem_red_out[1][vc2 * 2 + 1]) + (smem_red_out[2][vc2 * 2 + 1] + smem_red_out[3][vc2 * 2 + 1])) +\n\
                                            ((smem_red_out[4][vc2 * 2 + 1] + smem_red_out[5][vc2 * 2 + 1]) + (smem_red_out[6][vc2 * 2 + 1] + smem_red_out[7][vc2 * 2 + 1]));\n\
                     __nv_bfloat16* dst = core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col0;\n\
                     dst[0] = siphon_dsl::f32_to_bf16(out_val0); dst[1] = siphon_dsl::f32_to_bf16(out_val1);\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) laminar_gdn_cuda::st_global_cs_f2(s_head + (k_base + j) * kHeadDim + v_col0, s_reg[j]);\n\
             }}"
        );
        return [128, 1, 1];
    }

    let is_fp8 = st_enc == QuantEncoding::Fp8E4m3;
    let is_bf16 = st_enc == QuantEncoding::Bf16;
    let k_bf16 = if is_bf16 { "true" } else { "false" };
    let preload_before_wait = is_fp8 && sched.pdl.wait_after_preload;
    let smem_am_decl = if is_fp8 {
        "    __shared__ float smem_red_am[8][64];\n"
    } else {
        ""
    };
    let state_load_code = if is_fp8 {
        "    uint8_t* state = reinterpret_cast<uint8_t*>(state_ptrs[slot_ids[r]]);\n\
             uint8_t* s_head = state + static_cast<uint64_t>(h) * laminar_gdn_cuda::kGdnFp8HeadBytes;\n\
             float* s_scales = reinterpret_cast<float*>(s_head + kHeadDim * kHeadDim);\n\
             const float4 sc_in = *reinterpret_cast<const float4*>(s_scales + v_col0);\n\
             float4 s_reg[16];\n\
             #pragma unroll\n\
             for (int j = 0; j < 16; ++j) {\n\
                 s_reg[j] = laminar_gdn_cuda::unpack_e4m3x4_scaled(laminar_gdn_cuda::ld_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0), sc_in);\n\
             }"
            .to_owned()
    } else {
        format!(
            "    uint16_t* state = reinterpret_cast<uint16_t*>(state_ptrs[slot_ids[r]]);\n\
                 uint16_t* s_head = state + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);\n\
                 float4 s_reg[16];\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{\n\
                     const uint2 raw = laminar_gdn_cuda::ld_global_cs_u2(s_head + (k_base + j) * kHeadDim + v_col0);\n\
                     const float2 p0 = laminar_gdn_cuda::unpack_state2<{k_bf16}>(raw.x);\n\
                     const float2 p1 = laminar_gdn_cuda::unpack_state2<{k_bf16}>(raw.y);\n\
                     s_reg[j] = make_float4(p0.x, p0.y, p1.x, p1.y);\n\
                 }}"
        )
    };
    let preload_and_pdl = if preload_before_wait {
        format!(
            "{state_load_code}\n\
                 asm volatile(\"\" : : \"f\"(s_reg[0].x), \"f\"(s_reg[4].x), \"f\"(s_reg[8].x), \"f\"(s_reg[12].x), \"f\"(neg_a), \"f\"(dt_b));\n\
             {pdl}"
        )
    } else {
        format!("{pdl}{state_load_code}\n")
    };
    let amax_decl = if is_fp8 {
        "    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;\n"
    } else {
        ""
    };
    let amax_track = if is_fp8 {
        "        am0 = fmaxf(am0, fabsf(s_reg[j].x)); am1 = fmaxf(am1, fabsf(s_reg[j].y));\n\
                 am2 = fmaxf(am2, fabsf(s_reg[j].z)); am3 = fmaxf(am3, fabsf(s_reg[j].w));\n"
    } else {
        ""
    };
    let amax_stage = if is_fp8 {
        "    smem_red_am[kg][c0 + 0] = am0; smem_red_am[kg][c0 + 1] = am1;\n\
             smem_red_am[kg][c0 + 2] = am2; smem_red_am[kg][c0 + 3] = am3;\n"
    } else {
        ""
    };
    let store_state = if is_fp8 {
        "    auto red8_max = [&](float (&arr)[8][64], int col) -> float {\n\
                 return fmaxf(fmaxf(fmaxf(arr[0][col], arr[1][col]), fmaxf(arr[2][col], arr[3][col])),\n\
                              fmaxf(fmaxf(arr[4][col], arr[5][col]), fmaxf(arr[6][col], arr[7][col])));\n\
             };\n\
             const float4 sc_out = make_float4(\n\
                 laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red_am, c0 + 0)),\n\
                 laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red_am, c0 + 1)),\n\
                 laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red_am, c0 + 2)),\n\
                 laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red_am, c0 + 3)));\n\
             const float inv0 = (sc_out.x > 0.0f) ? (1.0f / sc_out.x) : 0.0f;\n\
             const float inv1 = (sc_out.y > 0.0f) ? (1.0f / sc_out.y) : 0.0f;\n\
             const float inv2 = (sc_out.z > 0.0f) ? (1.0f / sc_out.z) : 0.0f;\n\
             const float inv3 = (sc_out.w > 0.0f) ? (1.0f / sc_out.w) : 0.0f;\n\
             if (kg == 0) *reinterpret_cast<float4*>(s_scales + v_col0) = sc_out;\n\
             #pragma unroll\n\
             for (int j = 0; j < 16; ++j) {\n\
                 laminar_gdn_cuda::st_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0,\n\
                     siphon_dsl::pack_e4m3x4_f32(s_reg[j].x * inv0, s_reg[j].y * inv1, s_reg[j].z * inv2, s_reg[j].w * inv3));\n\
             }"
            .to_owned()
    } else {
        format!(
            "    #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{\n\
                     const uint2 packed = make_uint2(laminar_gdn_cuda::pack_state2<{k_bf16}>(s_reg[j].x, s_reg[j].y),\n\
                                                     laminar_gdn_cuda::pack_state2<{k_bf16}>(s_reg[j].z, s_reg[j].w));\n\
                     laminar_gdn_cuda::st_global_cs_u2(s_head + (k_base + j) * kHeadDim + v_col0, packed);\n\
                 }}"
        )
    };
    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = 128;\n\
             const int h = static_cast<int>(blockIdx.x) >> 1;\n\
             const int v_tile = static_cast<int>(blockIdx.x) & 1;\n\
             const int r = static_cast<int>(blockIdx.y);\n\
             if (r >= batch || h >= num_v_heads) return;\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             const int kg = tid >> 4;\n\
             const int vc4 = tid & 15;\n\
             const int v_col0 = v_tile * 64 + vc4 * 4;\n\
             const int k_base = kg * 16;\n\
             const int kh = h / (num_v_heads / num_k_heads);\n\
             const int key_dim = num_k_heads * kHeadDim;\n\
             const int value_dim = num_v_heads * kHeadDim;\n\
             const int qkv_stride = 2 * key_dim + value_dim;\n\
             __shared__ float smem_q[kHeadDim];\n\
             __shared__ float smem_k[kHeadDim];\n\
             __shared__ float smem_red[8][64];\n\
             __shared__ float smem_red_out[8][64];\n\
         {smem_am_decl}\
             __shared__ float smem_qnorm[4];\n\
             __shared__ float smem_knorm[4];\n\
             const float neg_a = -expf(a_log[h]);\n\
             const float dt_b = dt_bias[h];\n\
         {preload_and_pdl}\
             constexpr float kQScale = 0.08838834764831845f;\n\
             const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;\n\
             const float q_raw = siphon_dsl::bf16_to_f32(row_qkv[kh * kHeadDim + tid]);\n\
             const float k_raw = siphon_dsl::bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);\n\
             const float q_sq = siphon_dsl::warp_sum_f32(q_raw * q_raw);\n\
             const float k_sq = siphon_dsl::warp_sum_f32(k_raw * k_raw);\n\
             if (lane == 0) {{ smem_qnorm[warp] = q_sq; smem_knorm[warp] = k_sq; }}\n\
             __syncthreads();\n\
             const float q_inv = rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;\n\
             const float k_inv = rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);\n\
             smem_q[tid] = q_raw * q_inv;\n\
             smem_k[tid] = k_raw * k_inv;\n\
             __syncthreads();\n\
             const float beta = siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));\n\
             const float a_val = siphon_dsl::bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);\n\
             const float decay = expf(neg_a * siphon_dsl::softplusf(a_val + dt_b));\n\
             const uint2 v_raw = *reinterpret_cast<const uint2*>(row_qkv + 2 * key_dim + h * kHeadDim + v_col0);\n\
             const float v0 = siphon_dsl::bf16_lo(v_raw.x), v1 = siphon_dsl::bf16_hi(v_raw.x);\n\
             const float v2 = siphon_dsl::bf16_lo(v_raw.y), v3 = siphon_dsl::bf16_hi(v_raw.y);\n\
             float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;\n\
             #pragma unroll\n\
             for (int j = 0; j < 16; ++j) {{\n\
                 const float kj = smem_k[k_base + j];\n\
                 s_reg[j].x *= decay; s_reg[j].y *= decay; s_reg[j].z *= decay; s_reg[j].w *= decay;\n\
                 kv0 = fmaf(s_reg[j].x, kj, kv0); kv1 = fmaf(s_reg[j].y, kj, kv1);\n\
                 kv2 = fmaf(s_reg[j].z, kj, kv2); kv3 = fmaf(s_reg[j].w, kj, kv3);\n\
             }}\n\
             const int c0 = vc4 * 4;\n\
             smem_red[kg][c0 + 0] = kv0; smem_red[kg][c0 + 1] = kv1;\n\
             smem_red[kg][c0 + 2] = kv2; smem_red[kg][c0 + 3] = kv3;\n\
             __syncthreads();\n\
             auto red8 = [&](float (&arr)[8][64], int col) -> float {{\n\
                 return ((arr[0][col] + arr[1][col]) + (arr[2][col] + arr[3][col])) +\n\
                        ((arr[4][col] + arr[5][col]) + (arr[6][col] + arr[7][col]));\n\
             }};\n\
             const float delta0 = (v0 - red8(smem_red, c0 + 0)) * beta;\n\
             const float delta1 = (v1 - red8(smem_red, c0 + 1)) * beta;\n\
             const float delta2 = (v2 - red8(smem_red, c0 + 2)) * beta;\n\
             const float delta3 = (v3 - red8(smem_red, c0 + 3)) * beta;\n\
             float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;\n\
         {amax_decl}\
             #pragma unroll\n\
             for (int j = 0; j < 16; ++j) {{\n\
                 const float kj = smem_k[k_base + j];\n\
                 const float qj = smem_q[k_base + j];\n\
                 s_reg[j].x = fmaf(kj, delta0, s_reg[j].x); s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);\n\
                 s_reg[j].z = fmaf(kj, delta2, s_reg[j].z); s_reg[j].w = fmaf(kj, delta3, s_reg[j].w);\n\
                 o0 = fmaf(s_reg[j].x, qj, o0); o1 = fmaf(s_reg[j].y, qj, o1);\n\
                 o2 = fmaf(s_reg[j].z, qj, o2); o3 = fmaf(s_reg[j].w, qj, o3);\n\
         {amax_track}\
             }}\n\
             smem_red_out[kg][c0 + 0] = o0; smem_red_out[kg][c0 + 1] = o1;\n\
             smem_red_out[kg][c0 + 2] = o2; smem_red_out[kg][c0 + 3] = o3;\n\
         {amax_stage}\
             __syncthreads();\n\
             if (kg == 0) {{\n\
                 const uint2 packed_out = make_uint2(\n\
                     siphon_dsl::pack_bf16x2_f32(red8(smem_red_out, c0 + 0), red8(smem_red_out, c0 + 1)),\n\
                     siphon_dsl::pack_bf16x2_f32(red8(smem_red_out, c0 + 2), red8(smem_red_out, c0 + 3)));\n\
                 *reinterpret_cast<uint2*>(core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col0) = packed_out;\n\
             }}\n\
         {store_state}\n\
         }}"
    );
    [64, 1, 1]
}

fn emit_gdn_verify_history(out: &mut String) -> [u32; 3] {
    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = 128;\n\
             const int h = static_cast<int>(blockIdx.x) >> 2;\n\
             const int v_tile = static_cast<int>(blockIdx.x) & 3;\n\
             if (h >= num_v_heads) return;\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             const int v_col = v_tile * 32 + lane;\n\
             const int k_base = warp * 16;\n\
             const int kh = h / (num_v_heads / num_k_heads);\n\
             const int key_dim = num_k_heads * kHeadDim;\n\
             const int value_dim = num_v_heads * kHeadDim;\n\
             const int qkv_stride = 2 * key_dim + value_dim;\n\
             __shared__ float smem_q[kHeadDim];\n\
             __shared__ float smem_k[kHeadDim];\n\
             __shared__ float smem_red[8][32];\n\
             __shared__ float smem_qnorm[4];\n\
             __shared__ float smem_knorm[4];\n\
             const float neg_a = -expf(a_log[h]);\n\
             const float dt_b = dt_bias[h];\n\
             const uint64_t head_elems = static_cast<uint64_t>(kHeadDim * kHeadDim);\n\
             const uint64_t layer_elems = static_cast<uint64_t>(num_v_heads) * head_elems;\n\
             const float* s_in_head = state_in + static_cast<uint64_t>(h) * head_elems;\n\
             float s_reg[16];\n\
             #pragma unroll\n\
             for (int j = 0; j < 16; ++j) s_reg[j] = s_in_head[(k_base + j) * kHeadDim + v_col];\n\
             constexpr float kQScale = 0.08838834764831845f;\n\
             for (int r = 0; r < rows; ++r) {{\n\
                 const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;\n\
                 float q_raw = 0.0f, k_raw = 0.0f;\n\
                 if (tid < kHeadDim) {{\n\
                     q_raw = siphon_dsl::bf16_to_f32(row_qkv[kh * kHeadDim + tid]);\n\
                     k_raw = siphon_dsl::bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);\n\
                     const float q_sq = siphon_dsl::warp_sum_f32(q_raw * q_raw);\n\
                     const float k_sq = siphon_dsl::warp_sum_f32(k_raw * k_raw);\n\
                     if (lane == 0) {{ smem_qnorm[warp] = q_sq; smem_knorm[warp] = k_sq; }}\n\
                 }}\n\
                 __syncthreads();\n\
                 if (tid < kHeadDim) {{\n\
                     const float q_inv = rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;\n\
                     const float k_inv = rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);\n\
                     smem_q[tid] = q_raw * q_inv;\n\
                     smem_k[tid] = k_raw * k_inv;\n\
                 }}\n\
                 __syncthreads();\n\
                 const float beta = siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));\n\
                 const float a_val = siphon_dsl::bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);\n\
                 const float decay = expf(neg_a * siphon_dsl::softplusf(a_val + dt_b));\n\
                 const float v_val = siphon_dsl::bf16_to_f32(row_qkv[2 * key_dim + h * kHeadDim + v_col]);\n\
                 float kv_part = 0.0f;\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{ s_reg[j] *= decay; kv_part = fmaf(s_reg[j], smem_k[k_base + j], kv_part); }}\n\
                 smem_red[warp][lane] = kv_part;\n\
                 __syncthreads();\n\
                 const float kv_mem = ((smem_red[0][lane] + smem_red[1][lane]) + (smem_red[2][lane] + smem_red[3][lane])) +\n\
                                      ((smem_red[4][lane] + smem_red[5][lane]) + (smem_red[6][lane] + smem_red[7][lane]));\n\
                 const float delta = (v_val - kv_mem) * beta;\n\
                 float out_part = 0.0f;\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{ s_reg[j] = fmaf(smem_k[k_base + j], delta, s_reg[j]); out_part = fmaf(s_reg[j], smem_q[k_base + j], out_part); }}\n\
                 smem_red[warp][lane] = out_part;\n\
                 __syncthreads();\n\
                 if (warp == 0) {{\n\
                     const float out_val = ((smem_red[0][lane] + smem_red[1][lane]) + (smem_red[2][lane] + smem_red[3][lane])) +\n\
                                           ((smem_red[4][lane] + smem_red[5][lane]) + (smem_red[6][lane] + smem_red[7][lane]));\n\
                     core_out[static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col] = siphon_dsl::f32_to_bf16(out_val);\n\
                 }}\n\
                 float* s_dst_head = state_hist + static_cast<uint64_t>(r) * layer_elems + static_cast<uint64_t>(h) * head_elems;\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) s_dst_head[(k_base + j) * kHeadDim + v_col] = s_reg[j];\n\
                 __syncthreads();\n\
             }}\n\
         }}"
    );
    [128, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits parameterized Qwen 4 GDN verify-record recurrence CUDA body across F32/F16/Bf16/Fp8E4m3."
)]
fn emit_gdn_verify_record(out: &mut String, st_enc: QuantEncoding, pdl_enabled: bool) -> [u32; 3] {
    if st_enc == QuantEncoding::F32 {
        let pdl_trig = if pdl_enabled {
            "    siphon_dsl::pdl_trigger();\n"
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "{pdl_trig}\
                 constexpr int kHeadDim = 128;\n\
                 const int h = static_cast<int>(blockIdx.x) >> 2;\n\
                 const int v_tile = static_cast<int>(blockIdx.x) & 3;\n\
                 if (h >= num_v_heads) return;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int v_col = v_tile * 32 + lane;\n\
                 const int k_base = warp * 16;\n\
                 const int kv_ratio = num_v_heads / num_k_heads;\n\
                 const int kh = h / kv_ratio;\n\
                 const int key_dim = num_k_heads * kHeadDim;\n\
                 const int value_dim = num_v_heads * kHeadDim;\n\
                 const int qkv_stride = 2 * key_dim + value_dim;\n\
                 __shared__ float smem_q[8][kHeadDim];\n\
                 __shared__ float smem_k[8][kHeadDim];\n\
                 __shared__ float smem_decay[8];\n\
                 __shared__ float smem_beta[8];\n\
                 __shared__ float smem_red_kv[8][32];\n\
                 __shared__ float smem_red_out[8][32];\n\
                 __shared__ float smem_s_bp[256][16];\n\
                 const int bp = (branch_parent_ptr != nullptr) ? branch_parent_ptr[0] : (rows - 2);\n\
                 const bool has_branch = (bp >= 0 && bp < rows - 2);\n\
                 const float neg_a = -expf(a_log[h]);\n\
                 const float dt_b = dt_bias[h];\n\
                 const uint64_t head_elems = static_cast<uint64_t>(kHeadDim * kHeadDim);\n\
                 const float* s_in_head = state_in + static_cast<uint64_t>(h) * head_elems;\n\
                 float s_reg[16];\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) s_reg[j] = s_in_head[(k_base + j) * kHeadDim + v_col];\n\
                 constexpr float kQScale = 0.08838834764831845f;\n\
                 for (int r0 = 0; r0 < rows; r0 += 8) {{\n\
                     const int chunk = min(8, rows - r0);\n\
                     if (warp < chunk) {{\n\
                         const int lr = warp;\n\
                         const int r = r0 + lr;\n\
                         const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;\n\
                         const __nv_bfloat16* q_ptr = row_qkv + kh * kHeadDim;\n\
                         const __nv_bfloat16* k_ptr = row_qkv + key_dim + kh * kHeadDim;\n\
                         const float q0 = siphon_dsl::bf16_to_f32(q_ptr[lane]), q1 = siphon_dsl::bf16_to_f32(q_ptr[lane + 32]);\n\
                         const float q2 = siphon_dsl::bf16_to_f32(q_ptr[lane + 64]), q3 = siphon_dsl::bf16_to_f32(q_ptr[lane + 96]);\n\
                         const float k0 = siphon_dsl::bf16_to_f32(k_ptr[lane]), k1 = siphon_dsl::bf16_to_f32(k_ptr[lane + 32]);\n\
                         const float k2 = siphon_dsl::bf16_to_f32(k_ptr[lane + 64]), k3 = siphon_dsl::bf16_to_f32(k_ptr[lane + 96]);\n\
                         const float q_inv = rsqrtf(siphon_dsl::warp_sum_f32(q0 * q0) + siphon_dsl::warp_sum_f32(q1 * q1) + siphon_dsl::warp_sum_f32(q2 * q2) + siphon_dsl::warp_sum_f32(q3 * q3) + 1e-6f) * kQScale;\n\
                         const float k_inv = rsqrtf(siphon_dsl::warp_sum_f32(k0 * k0) + siphon_dsl::warp_sum_f32(k1 * k1) + siphon_dsl::warp_sum_f32(k2 * k2) + siphon_dsl::warp_sum_f32(k3 * k3) + 1e-6f);\n\
                         smem_q[lr][lane] = q0 * q_inv; smem_q[lr][lane + 32] = q1 * q_inv;\n\
                         smem_q[lr][lane + 64] = q2 * q_inv; smem_q[lr][lane + 96] = q3 * q_inv;\n\
                         const float kn0 = k0 * k_inv, kn1 = k1 * k_inv, kn2 = k2 * k_inv, kn3 = k3 * k_inv;\n\
                         smem_k[lr][lane] = kn0; smem_k[lr][lane + 32] = kn1;\n\
                         smem_k[lr][lane + 64] = kn2; smem_k[lr][lane + 96] = kn3;\n\
                         if (v_tile == 0 && (h % kv_ratio) == 0) {{\n\
                             float* rk = rec_k + (static_cast<uint64_t>(r) * num_k_heads + kh) * kHeadDim;\n\
                             rk[lane] = kn0; rk[lane + 32] = kn1; rk[lane + 64] = kn2; rk[lane + 96] = kn3;\n\
                         }}\n\
                         const float v_val = siphon_dsl::bf16_to_f32(row_qkv[2 * key_dim + h * kHeadDim + v_col]);\n\
                         rec_v[(static_cast<uint64_t>(r) * num_v_heads + h) * kHeadDim + v_col] = v_val;\n\
                         if (lane == 0) {{\n\
                             const float beta = siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));\n\
                             const float a_val = siphon_dsl::bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);\n\
                             const float decay = expf(neg_a * siphon_dsl::softplusf(a_val + dt_b));\n\
                             smem_decay[lr] = decay; smem_beta[lr] = beta;\n\
                             if (v_tile == 0) {{\n\
                                 const uint64_t db_off = (static_cast<uint64_t>(r) * num_v_heads + h) * 2;\n\
                                 rec_db[db_off] = decay; rec_db[db_off + 1] = beta;\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     for (int lr = 0; lr < chunk; ++lr) {{\n\
                         const int r = r0 + lr;\n\
                         const float decay = smem_decay[lr];\n\
                         const float beta = smem_beta[lr];\n\
                         const float v_val = siphon_dsl::bf16_to_f32(conv_qkv[static_cast<uint64_t>(r) * qkv_stride + 2 * key_dim + h * kHeadDim + v_col]);\n\
                         const float* sk = &smem_k[lr][k_base];\n\
                         const float* sq = &smem_q[lr][k_base];\n\
                         float kv_part = 0.0f;\n\
                         #pragma unroll\n\
                         for (int j = 0; j < 16; ++j) {{ s_reg[j] *= decay; kv_part = fmaf(s_reg[j], sk[j], kv_part); }}\n\
                         smem_red_kv[warp][lane] = kv_part;\n\
                         __syncthreads();\n\
                         const float kv_mem = ((smem_red_kv[0][lane] + smem_red_kv[1][lane]) + (smem_red_kv[2][lane] + smem_red_kv[3][lane])) +\n\
                                              ((smem_red_kv[4][lane] + smem_red_kv[5][lane]) + (smem_red_kv[6][lane] + smem_red_kv[7][lane]));\n\
                         const float delta = (v_val - kv_mem) * beta;\n\
                         float out_part = 0.0f;\n\
                         #pragma unroll\n\
                         for (int j = 0; j < 16; ++j) {{ s_reg[j] = fmaf(sk[j], delta, s_reg[j]); out_part = fmaf(s_reg[j], sq[j], out_part); }}\n\
                         smem_red_out[warp][lane] = out_part;\n\
                         __syncthreads();\n\
                         if (warp == 0) {{\n\
                             const float out_val = ((smem_red_out[0][lane] + smem_red_out[1][lane]) + (smem_red_out[2][lane] + smem_red_out[3][lane])) +\n\
                                                   ((smem_red_out[4][lane] + smem_red_out[5][lane]) + (smem_red_out[6][lane] + smem_red_out[7][lane]));\n\
                             core_out[static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col] = siphon_dsl::f32_to_bf16(out_val);\n\
                         }}\n\
                         if (has_branch && r == bp) {{\n\
                             #pragma unroll\n\
                             for (int j = 0; j < 16; ++j) smem_s_bp[tid][j] = s_reg[j];\n\
                         }}\n\
                         if (has_branch && r + 1 == rows - 1) {{\n\
                             #pragma unroll\n\
                             for (int j = 0; j < 16; ++j) s_reg[j] = smem_s_bp[tid][j];\n\
                         }}\n\
                     }}\n\
                     if (r0 + 8 < rows) __syncthreads();\n\
                 }}\n\
             }}"
        );
        return [128, 1, 1];
    }

    let pdl = pdl_pair(pdl_enabled);
    let is_fp8 = st_enc == QuantEncoding::Fp8E4m3;
    let k_bf16 = if st_enc == QuantEncoding::Bf16 {
        "true"
    } else {
        "false"
    };
    let bp_smem_decl = if is_fp8 {
        "    __shared__ float smem_red_am[8][32];\n\
             __shared__ uint16_t smem_s_bp[128][16];\n\
             __shared__ float smem_scale_bp[32];\n"
    } else {
        "    __shared__ uint32_t smem_s_bp[128][16];\n"
    };
    let state_preload = if is_fp8 {
        "    const uint8_t* s_in_head = state_in + static_cast<uint64_t>(h) * laminar_gdn_cuda::kGdnFp8HeadBytes;\n\
             const float* s_in_scales = reinterpret_cast<const float*>(s_in_head + kHeadDim * kHeadDim);\n\
             const float sc0_in = s_in_scales[v_col0], sc1_in = s_in_scales[v_col0 + 1];\n\
             float2 s_reg[16];\n\
             #pragma unroll\n\
             for (int j = 0; j < 16; ++j) {\n\
                 s_reg[j] = siphon_dsl::unpack_e4m3x2_scaled(siphon_dsl::ld_global_cs_u16(s_in_head + (k_base + j) * kHeadDim + v_col0), sc0_in, sc1_in);\n\
             }"
            .to_owned()
    } else {
        format!(
            "    const uint16_t* s_in_head = state_in + static_cast<uint64_t>(h) * static_cast<uint64_t>(kHeadDim * kHeadDim);\n\
                 float2 s_reg[16];\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{\n\
                     s_reg[j] = laminar_gdn_cuda::unpack_state2<{k_bf16}>(laminar_gdn_cuda::ld_global_cs_u32(s_in_head + (k_base + j) * kHeadDim + v_col0));\n\
                 }}"
        )
    };
    let amax_decl = if is_fp8 {
        "            float amax0 = 0.0f, amax1 = 0.0f;\n"
    } else {
        ""
    };
    let amax_track = if is_fp8 {
        "                amax0 = fmaxf(amax0, fabsf(s_reg[j].x));\n\
                         amax1 = fmaxf(amax1, fabsf(s_reg[j].y));\n"
    } else {
        ""
    };
    let amax_stage = if is_fp8 {
        "            smem_red_am[kg][vc2 * 2] = amax0;\n\
                     smem_red_am[kg][vc2 * 2 + 1] = amax1;\n"
    } else {
        ""
    };
    let quant_and_bp = if is_fp8 {
        "            if (r + 1 < rows) {\n\
                         const bool save_bp = has_branch && (r == bp);\n\
                         const bool load_bp = has_branch && (r + 1 == rows - 1);\n\
                         if (load_bp) {\n\
                             const float bp_sc0 = smem_scale_bp[vc2 * 2], bp_sc1 = smem_scale_bp[vc2 * 2 + 1];\n\
                             #pragma unroll\n\
                             for (int j = 0; j < 16; ++j) s_reg[j] = siphon_dsl::unpack_e4m3x2_scaled(smem_s_bp[tid][j], bp_sc0, bp_sc1);\n\
                         } else {\n\
                             auto red8_max = [](const float (&arr)[8][32], int col) -> float {\n\
                                 return fmaxf(fmaxf(fmaxf(arr[0][col], arr[1][col]), fmaxf(arr[2][col], arr[3][col])),\n\
                                              fmaxf(fmaxf(arr[4][col], arr[5][col]), fmaxf(arr[6][col], arr[7][col])));\n\
                             };\n\
                             const float sc0 = laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red_am, vc2 * 2));\n\
                             const float sc1 = laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red_am, vc2 * 2 + 1));\n\
                             const float inv0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;\n\
                             const float inv1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;\n\
                             if (save_bp && kg == 0) { smem_scale_bp[vc2 * 2] = sc0; smem_scale_bp[vc2 * 2 + 1] = sc1; }\n\
                             #pragma unroll\n\
                             for (int j = 0; j < 16; ++j) {\n\
                                 const uint16_t packed = siphon_dsl::pack_e4m3x2_f32(s_reg[j].x * inv0, s_reg[j].y * inv1);\n\
                                 if (save_bp) smem_s_bp[tid][j] = packed;\n\
                                 s_reg[j] = siphon_dsl::unpack_e4m3x2_scaled(packed, sc0, sc1);\n\
                             }\n\
                         }\n\
                         __syncthreads();\n\
                     }"
            .to_owned()
    } else {
        format!(
            "            if (r + 1 < rows) {{\n\
                             const bool save_bp = has_branch && (r == bp);\n\
                             const bool load_bp = has_branch && (r + 1 == rows - 1);\n\
                             if (load_bp) {{\n\
                                 #pragma unroll\n\
                                 for (int j = 0; j < 16; ++j) s_reg[j] = laminar_gdn_cuda::unpack_state2<{k_bf16}>(smem_s_bp[tid][j]);\n\
                             }} else {{\n\
                                 #pragma unroll\n\
                                 for (int j = 0; j < 16; ++j) {{\n\
                                     const uint32_t packed = laminar_gdn_cuda::pack_state2<{k_bf16}>(s_reg[j].x, s_reg[j].y);\n\
                                     if (save_bp) smem_s_bp[tid][j] = packed;\n\
                                     s_reg[j] = laminar_gdn_cuda::unpack_state2<{k_bf16}>(packed);\n\
                                 }}\n\
                             }}\n\
                         }}"
        )
    };
    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = 128;\n\
             const int h = static_cast<int>(blockIdx.x) >> 2;\n\
             const int v_tile = static_cast<int>(blockIdx.x) & 3;\n\
             if (h >= num_v_heads) return;\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             const int kg = tid >> 4;\n\
             const int vc2 = tid & 15;\n\
             const int v_col0 = v_tile * 32 + vc2 * 2;\n\
             const int k_base = kg * 16;\n\
             const int kv_ratio = num_v_heads / num_k_heads;\n\
             const int kh = h / kv_ratio;\n\
             const int key_dim = num_k_heads * kHeadDim;\n\
             const int value_dim = num_v_heads * kHeadDim;\n\
             const int qkv_stride = 2 * key_dim + value_dim;\n\
             __shared__ float smem_q[8][kHeadDim];\n\
             __shared__ float smem_k[8][kHeadDim];\n\
             __shared__ float smem_v[8][32];\n\
             __shared__ float smem_decay[8];\n\
             __shared__ float smem_beta[8];\n\
             __shared__ float smem_red_kv[8][32];\n\
             __shared__ float smem_red_out[8][32];\n\
         {bp_smem_decl}\
             const float neg_a = -expf(a_log[h]);\n\
             const float dt_b = dt_bias[h];\n\
             const int bp = (branch_parent_ptr != nullptr) ? branch_parent_ptr[0] : (rows - 2);\n\
             const bool has_branch = (bp >= 0 && bp < rows - 2);\n\
         {state_preload}\n\
             asm volatile(\"\" : : \"f\"(s_reg[0].x), \"f\"(s_reg[4].x), \"f\"(s_reg[8].x), \"f\"(s_reg[12].x));\n\
         {pdl}\
             constexpr float kQScale = 0.08838834764831845f;\n\
             const int v_col_lane = v_tile * 32 + lane;\n\
             for (int r0 = 0; r0 < rows; r0 += 8) {{\n\
                 const int chunk = min(8, rows - r0);\n\
                 for (int lr = warp; lr < chunk; lr += 4) {{\n\
                     const int r = r0 + lr;\n\
                     const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;\n\
                     const __nv_bfloat16* q_ptr = row_qkv + kh * kHeadDim;\n\
                     const __nv_bfloat16* k_ptr = row_qkv + key_dim + kh * kHeadDim;\n\
                     const float q0 = siphon_dsl::bf16_to_f32(q_ptr[lane]), q1 = siphon_dsl::bf16_to_f32(q_ptr[lane + 32]);\n\
                     const float q2 = siphon_dsl::bf16_to_f32(q_ptr[lane + 64]), q3 = siphon_dsl::bf16_to_f32(q_ptr[lane + 96]);\n\
                     const float k0 = siphon_dsl::bf16_to_f32(k_ptr[lane]), k1 = siphon_dsl::bf16_to_f32(k_ptr[lane + 32]);\n\
                     const float k2 = siphon_dsl::bf16_to_f32(k_ptr[lane + 64]), k3 = siphon_dsl::bf16_to_f32(k_ptr[lane + 96]);\n\
                     const float q_inv = rsqrtf(siphon_dsl::warp_sum_f32(q0 * q0) + siphon_dsl::warp_sum_f32(q1 * q1) + siphon_dsl::warp_sum_f32(q2 * q2) + siphon_dsl::warp_sum_f32(q3 * q3) + 1e-6f) * kQScale;\n\
                     const float k_inv = rsqrtf(siphon_dsl::warp_sum_f32(k0 * k0) + siphon_dsl::warp_sum_f32(k1 * k1) + siphon_dsl::warp_sum_f32(k2 * k2) + siphon_dsl::warp_sum_f32(k3 * k3) + 1e-6f);\n\
                     smem_q[lr][lane] = q0 * q_inv; smem_q[lr][lane + 32] = q1 * q_inv;\n\
                     smem_q[lr][lane + 64] = q2 * q_inv; smem_q[lr][lane + 96] = q3 * q_inv;\n\
                     const float kn0 = k0 * k_inv, kn1 = k1 * k_inv, kn2 = k2 * k_inv, kn3 = k3 * k_inv;\n\
                     smem_k[lr][lane] = kn0; smem_k[lr][lane + 32] = kn1;\n\
                     smem_k[lr][lane + 64] = kn2; smem_k[lr][lane + 96] = kn3;\n\
                     if (v_tile == 0 && (h % kv_ratio) == 0) {{\n\
                         float* rk = rec_k + (static_cast<uint64_t>(r) * num_k_heads + kh) * kHeadDim;\n\
                         rk[lane] = kn0; rk[lane + 32] = kn1; rk[lane + 64] = kn2; rk[lane + 96] = kn3;\n\
                     }}\n\
                     const float v_val = siphon_dsl::bf16_to_f32(row_qkv[2 * key_dim + h * kHeadDim + v_col_lane]);\n\
                     smem_v[lr][lane] = v_val;\n\
                     rec_v[(static_cast<uint64_t>(r) * num_v_heads + h) * kHeadDim + v_col_lane] = v_val;\n\
                     if (lane == 0) {{\n\
                         const float beta = siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));\n\
                         const float a_val = siphon_dsl::bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);\n\
                         const float decay = expf(neg_a * siphon_dsl::softplusf(a_val + dt_b));\n\
                         smem_decay[lr] = decay; smem_beta[lr] = beta;\n\
                         if (v_tile == 0) {{\n\
                             const uint64_t db_off = (static_cast<uint64_t>(r) * num_v_heads + h) * 2;\n\
                             rec_db[db_off] = decay; rec_db[db_off + 1] = beta;\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 for (int lr = 0; lr < chunk; ++lr) {{\n\
                     const int r = r0 + lr;\n\
                     const float decay = smem_decay[lr];\n\
                     const float beta = smem_beta[lr];\n\
                     const float v_val0 = smem_v[lr][vc2 * 2], v_val1 = smem_v[lr][vc2 * 2 + 1];\n\
                     const float* sk = &smem_k[lr][k_base];\n\
                     const float* sq = &smem_q[lr][k_base];\n\
                     float kv_part0 = 0.0f, kv_part1 = 0.0f;\n\
                     #pragma unroll\n\
                     for (int j = 0; j < 16; ++j) {{\n\
                         const float kj = sk[j];\n\
                         s_reg[j].x *= decay; s_reg[j].y *= decay;\n\
                         kv_part0 = fmaf(s_reg[j].x, kj, kv_part0);\n\
                         kv_part1 = fmaf(s_reg[j].y, kj, kv_part1);\n\
                     }}\n\
                     smem_red_kv[kg][vc2 * 2] = kv_part0;\n\
                     smem_red_kv[kg][vc2 * 2 + 1] = kv_part1;\n\
                     __syncthreads();\n\
                     const float kv_mem0 = ((smem_red_kv[0][vc2 * 2] + smem_red_kv[1][vc2 * 2]) + (smem_red_kv[2][vc2 * 2] + smem_red_kv[3][vc2 * 2])) +\n\
                                           ((smem_red_kv[4][vc2 * 2] + smem_red_kv[5][vc2 * 2]) + (smem_red_kv[6][vc2 * 2] + smem_red_kv[7][vc2 * 2]));\n\
                     const float kv_mem1 = ((smem_red_kv[0][vc2 * 2 + 1] + smem_red_kv[1][vc2 * 2 + 1]) + (smem_red_kv[2][vc2 * 2 + 1] + smem_red_kv[3][vc2 * 2 + 1])) +\n\
                                           ((smem_red_kv[4][vc2 * 2 + 1] + smem_red_kv[5][vc2 * 2 + 1]) + (smem_red_kv[6][vc2 * 2 + 1] + smem_red_kv[7][vc2 * 2 + 1]));\n\
                     const float delta0 = (v_val0 - kv_mem0) * beta;\n\
                     const float delta1 = (v_val1 - kv_mem1) * beta;\n\
                     float out_part0 = 0.0f, out_part1 = 0.0f;\n\
         {amax_decl}\
                     #pragma unroll\n\
                     for (int j = 0; j < 16; ++j) {{\n\
                         const float kj = sk[j], qj = sq[j];\n\
                         s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);\n\
                         s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);\n\
                         out_part0 = fmaf(s_reg[j].x, qj, out_part0);\n\
                         out_part1 = fmaf(s_reg[j].y, qj, out_part1);\n\
         {amax_track}\
                     }}\n\
                     smem_red_out[kg][vc2 * 2] = out_part0;\n\
                     smem_red_out[kg][vc2 * 2 + 1] = out_part1;\n\
         {amax_stage}\
                     __syncthreads();\n\
                     if (kg == 0) {{\n\
                         const float out_val0 = ((smem_red_out[0][vc2 * 2] + smem_red_out[1][vc2 * 2]) + (smem_red_out[2][vc2 * 2] + smem_red_out[3][vc2 * 2])) +\n\
                                                ((smem_red_out[4][vc2 * 2] + smem_red_out[5][vc2 * 2]) + (smem_red_out[6][vc2 * 2] + smem_red_out[7][vc2 * 2]));\n\
                         const float out_val1 = ((smem_red_out[0][vc2 * 2 + 1] + smem_red_out[1][vc2 * 2 + 1]) + (smem_red_out[2][vc2 * 2 + 1] + smem_red_out[3][vc2 * 2 + 1])) +\n\
                                                ((smem_red_out[4][vc2 * 2 + 1] + smem_red_out[5][vc2 * 2 + 1]) + (smem_red_out[6][vc2 * 2 + 1] + smem_red_out[7][vc2 * 2 + 1]));\n\
                         __nv_bfloat16* dst = core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col0;\n\
                         dst[0] = siphon_dsl::f32_to_bf16(out_val0); dst[1] = siphon_dsl::f32_to_bf16(out_val1);\n\
                     }}\n\
         {quant_and_bp}\n\
                 }}\n\
                 if (r0 + 8 < rows) __syncthreads();\n\
             }}\n\
         }}"
    );
    [128, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits parameterized Qwen 4 GDN batched verify-record recurrence CUDA body across F32/F16/Bf16/Fp8E4m3."
)]
fn emit_gdn_verify_record_batch(
    out: &mut String,
    st_enc: QuantEncoding,
    pdl_enabled: bool,
) -> [u32; 3] {
    let pdl = pdl_pair(pdl_enabled);
    let load_state = match st_enc {
        QuantEncoding::F32 => {
            "    const float* s_head = reinterpret_cast<const float*>(s_ptr_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {\n\
                     const float* sp = s_head + (k_base + j) * kHeadDim + v_col0;\n\
                     s_reg[j] = make_float4(sp[0], sp[1], sp[2], sp[3]);\n\
                 }"
                .to_owned()
        }
        QuantEncoding::Fp8E4m3 => {
            "    const uint8_t* s_head = reinterpret_cast<const uint8_t*>(s_ptr_raw) + static_cast<uint64_t>(h) * laminar_gdn_cuda::kGdnFp8HeadBytes;\n\
                 const float* s_scales = reinterpret_cast<const float*>(s_head + kHeadDim * kHeadDim);\n\
                 const float4 sc_in = *reinterpret_cast<const float4*>(s_scales + v_col0);\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {\n\
                     s_reg[j] = laminar_gdn_cuda::unpack_e4m3x4_scaled(laminar_gdn_cuda::ld_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0), sc_in);\n\
                 }"
                .to_owned()
        }
        _ => {
            let k_bf16 = if st_enc == QuantEncoding::Bf16 {
                "true"
            } else {
                "false"
            };
            format!(
                "    const uint16_t* s_head = reinterpret_cast<const uint16_t*>(s_ptr_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);\n\
                     #pragma unroll\n\
                     for (int j = 0; j < 16; ++j) {{\n\
                         const uint2 raw = laminar_gdn_cuda::ld_global_cs_u2(s_head + (k_base + j) * kHeadDim + v_col0);\n\
                         const float2 p0 = laminar_gdn_cuda::unpack_state2<{k_bf16}>(raw.x);\n\
                         const float2 p1 = laminar_gdn_cuda::unpack_state2<{k_bf16}>(raw.y);\n\
                         s_reg[j] = make_float4(p0.x, p0.y, p1.x, p1.y);\n\
                     }}"
            )
        }
    };
    let is_fp8 = st_enc == QuantEncoding::Fp8E4m3;
    let amax_track = if is_fp8 {
        "            am0 = fmaxf(am0, fabsf(s_reg[j].x)); am1 = fmaxf(am1, fabsf(s_reg[j].y));\n\
                     am2 = fmaxf(am2, fabsf(s_reg[j].z)); am3 = fmaxf(am3, fabsf(s_reg[j].w));\n"
    } else {
        ""
    };
    let requant_step = match st_enc {
        QuantEncoding::F16 | QuantEncoding::Bf16 => {
            let k_bf16 = if st_enc == QuantEncoding::Bf16 {
                "true"
            } else {
                "false"
            };
            format!(
                "            #pragma unroll\n\
                             for (int j = 0; j < 16; ++j) {{\n\
                                 const float2 p0 = laminar_gdn_cuda::unpack_state2<{k_bf16}>(laminar_gdn_cuda::pack_state2<{k_bf16}>(s_reg[j].x, s_reg[j].y));\n\
                                 const float2 p1 = laminar_gdn_cuda::unpack_state2<{k_bf16}>(laminar_gdn_cuda::pack_state2<{k_bf16}>(s_reg[j].z, s_reg[j].w));\n\
                                 s_reg[j] = make_float4(p0.x, p0.y, p1.x, p1.y);\n\
                             }}\n\
                             __syncthreads();"
            )
        }
        QuantEncoding::Fp8E4m3 => {
            "            smem_red[kg][c0 + 0] = am0; smem_red[kg][c0 + 1] = am1;\n\
                         smem_red[kg][c0 + 2] = am2; smem_red[kg][c0 + 3] = am3;\n\
                         __syncthreads();\n\
                         const float4 sc = make_float4(\n\
                             laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red, c0 + 0)),\n\
                             laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red, c0 + 1)),\n\
                             laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red, c0 + 2)),\n\
                             laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red, c0 + 3)));\n\
                         const float inv0 = (sc.x > 0.0f) ? (1.0f / sc.x) : 0.0f;\n\
                         const float inv1 = (sc.y > 0.0f) ? (1.0f / sc.y) : 0.0f;\n\
                         const float inv2 = (sc.z > 0.0f) ? (1.0f / sc.z) : 0.0f;\n\
                         const float inv3 = (sc.w > 0.0f) ? (1.0f / sc.w) : 0.0f;\n\
                         #pragma unroll\n\
                         for (int j = 0; j < 16; ++j) {\n\
                             const uint32_t pk = siphon_dsl::pack_e4m3x4_f32(s_reg[j].x * inv0, s_reg[j].y * inv1, s_reg[j].z * inv2, s_reg[j].w * inv3);\n\
                             s_reg[j] = laminar_gdn_cuda::unpack_e4m3x4_scaled(pk, sc);\n\
                         }\n\
                         __syncthreads();"
                .to_owned()
        }
        _ => "            __syncthreads();".to_owned(),
    };
    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = 128;\n\
             const int h = static_cast<int>(blockIdx.x) >> 1;\n\
             const int v_tile = static_cast<int>(blockIdx.x) & 1;\n\
             const int b = static_cast<int>(blockIdx.y);\n\
             if (b >= batch || h >= num_v_heads) return;\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             const int kg = tid >> 4;\n\
             const int vc4 = tid & 15;\n\
             const int v_col0 = v_tile * 64 + vc4 * 4;\n\
             const int k_base = kg * 16;\n\
             const int kv_ratio = num_v_heads / num_k_heads;\n\
             const int kh = h / kv_ratio;\n\
             const int key_dim = num_k_heads * kHeadDim;\n\
             const int value_dim = num_v_heads * kHeadDim;\n\
             const int qkv_stride = 2 * key_dim + value_dim;\n\
             __shared__ float smem_q[kHeadDim];\n\
             __shared__ float smem_k[kHeadDim];\n\
             __shared__ float smem_red[8][64];\n\
             __shared__ float smem_red_out[8][64];\n\
             __shared__ float smem_qnorm[4];\n\
             __shared__ float smem_knorm[4];\n\
             const float neg_a = -expf(a_log[h]);\n\
             const float dt_b = dt_bias[h];\n\
         {pdl}\
             const uint64_t s_ptr_raw = state_ptrs[slot_ids[b]];\n\
             float4 s_reg[16];\n\
         {load_state}\n\
             auto red8 = [&](float (&arr)[8][64], int col) -> float {{\n\
                 return ((arr[0][col] + arr[1][col]) + (arr[2][col] + arr[3][col])) +\n\
                        ((arr[4][col] + arr[5][col]) + (arr[6][col] + arr[7][col]));\n\
             }};\n\
             auto red8_max = [&](float (&arr)[8][64], int col) -> float {{\n\
                 return fmaxf(fmaxf(fmaxf(arr[0][col], arr[1][col]), fmaxf(arr[2][col], arr[3][col])),\n\
                              fmaxf(fmaxf(arr[4][col], arr[5][col]), fmaxf(arr[6][col], arr[7][col])));\n\
             }};\n\
             (void)red8_max;\n\
             constexpr float kQScale = 0.08838834764831845f;\n\
             const int c0 = vc4 * 4;\n\
             for (int step = 0; step < w; ++step) {{\n\
                 const int r = b * w + step;\n\
                 const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;\n\
                 const float q_raw = siphon_dsl::bf16_to_f32(row_qkv[kh * kHeadDim + tid]);\n\
                 const float k_raw = siphon_dsl::bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);\n\
                 const float q_sq = siphon_dsl::warp_sum_f32(q_raw * q_raw);\n\
                 const float k_sq = siphon_dsl::warp_sum_f32(k_raw * k_raw);\n\
                 if (lane == 0) {{ smem_qnorm[warp] = q_sq; smem_knorm[warp] = k_sq; }}\n\
                 __syncthreads();\n\
                 const float q_inv = rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;\n\
                 const float k_inv = rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);\n\
                 const float kn = k_raw * k_inv;\n\
                 smem_q[tid] = q_raw * q_inv;\n\
                 smem_k[tid] = kn;\n\
                 if (v_tile == 0 && (h % kv_ratio) == 0) rec_k[(static_cast<uint64_t>(r) * num_k_heads + kh) * kHeadDim + tid] = kn;\n\
                 __syncthreads();\n\
                 const float beta = siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));\n\
                 const float a_val = siphon_dsl::bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);\n\
                 const float decay = expf(neg_a * siphon_dsl::softplusf(a_val + dt_b));\n\
                 if (v_tile == 0 && tid == 0) {{\n\
                     const uint64_t db_off = (static_cast<uint64_t>(r) * num_v_heads + h) * 2;\n\
                     rec_db[db_off] = decay; rec_db[db_off + 1] = beta;\n\
                 }}\n\
                 const uint2 v_raw = *reinterpret_cast<const uint2*>(row_qkv + 2 * key_dim + h * kHeadDim + v_col0);\n\
                 const float v0 = siphon_dsl::bf16_lo(v_raw.x), v1 = siphon_dsl::bf16_hi(v_raw.x);\n\
                 const float v2 = siphon_dsl::bf16_lo(v_raw.y), v3 = siphon_dsl::bf16_hi(v_raw.y);\n\
                 if (kg == 0) {{\n\
                     float* rv = rec_v + (static_cast<uint64_t>(r) * num_v_heads + h) * kHeadDim + v_col0;\n\
                     *reinterpret_cast<float4*>(rv) = make_float4(v0, v1, v2, v3);\n\
                 }}\n\
                 float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{\n\
                     const float kj = smem_k[k_base + j];\n\
                     s_reg[j].x *= decay; s_reg[j].y *= decay; s_reg[j].z *= decay; s_reg[j].w *= decay;\n\
                     kv0 = fmaf(s_reg[j].x, kj, kv0); kv1 = fmaf(s_reg[j].y, kj, kv1);\n\
                     kv2 = fmaf(s_reg[j].z, kj, kv2); kv3 = fmaf(s_reg[j].w, kj, kv3);\n\
                 }}\n\
                 smem_red[kg][c0 + 0] = kv0; smem_red[kg][c0 + 1] = kv1;\n\
                 smem_red[kg][c0 + 2] = kv2; smem_red[kg][c0 + 3] = kv3;\n\
                 __syncthreads();\n\
                 const float delta0 = (v0 - red8(smem_red, c0 + 0)) * beta;\n\
                 const float delta1 = (v1 - red8(smem_red, c0 + 1)) * beta;\n\
                 const float delta2 = (v2 - red8(smem_red, c0 + 2)) * beta;\n\
                 const float delta3 = (v3 - red8(smem_red, c0 + 3)) * beta;\n\
                 float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;\n\
                 float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;\n\
                 (void)am0; (void)am1; (void)am2; (void)am3;\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{\n\
                     const float kj = smem_k[k_base + j], qj = smem_q[k_base + j];\n\
                     s_reg[j].x = fmaf(kj, delta0, s_reg[j].x); s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);\n\
                     s_reg[j].z = fmaf(kj, delta2, s_reg[j].z); s_reg[j].w = fmaf(kj, delta3, s_reg[j].w);\n\
                     o0 = fmaf(s_reg[j].x, qj, o0); o1 = fmaf(s_reg[j].y, qj, o1);\n\
                     o2 = fmaf(s_reg[j].z, qj, o2); o3 = fmaf(s_reg[j].w, qj, o3);\n\
         {amax_track}\
                 }}\n\
                 smem_red_out[kg][c0 + 0] = o0; smem_red_out[kg][c0 + 1] = o1;\n\
                 smem_red_out[kg][c0 + 2] = o2; smem_red_out[kg][c0 + 3] = o3;\n\
                 __syncthreads();\n\
                 if (kg == 0) {{\n\
                     const uint2 packed_out = make_uint2(\n\
                         siphon_dsl::pack_bf16x2_f32(red8(smem_red_out, c0 + 0), red8(smem_red_out, c0 + 1)),\n\
                         siphon_dsl::pack_bf16x2_f32(red8(smem_red_out, c0 + 2), red8(smem_red_out, c0 + 3)));\n\
                     *reinterpret_cast<uint2*>(core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col0) = packed_out;\n\
                 }}\n\
                 if (step + 1 < w) {{\n\
         {requant_step}\n\
                 }}\n\
             }}\n\
         }}"
    );
    [64, 1, 1]
}

fn emit_gdn_commit_replay(out: &mut String) -> [u32; 3] {
    let _ = writeln!(
        out,
        "    siphon_dsl::pdl_trigger();\n\
             constexpr int kHeadDim = 128;\n\
             const int b = static_cast<int>(blockIdx.x);\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             if (conv_src != nullptr && conv_dst != nullptr) {{\n\
                 const int vec8 = conv_elems >> 3;\n\
                 const int gtid = b * 256 + tid;\n\
                 const int stride = static_cast<int>(gridDim.x) * 256;\n\
                 const uint4* cs = reinterpret_cast<const uint4*>(conv_src);\n\
                 uint4* cd = reinterpret_cast<uint4*>(conv_dst);\n\
                 for (int i = gtid; i < vec8; i += stride) cd[i] = cs[i];\n\
             }}\n\
             const int h = b >> 2;\n\
             const int v_tile = b & 3;\n\
             if (h >= num_v_heads) return;\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             const int v_col = v_tile * 32 + lane;\n\
             const int k_base = warp * 16;\n\
             const int kh = h / (num_v_heads / num_k_heads);\n\
             __shared__ float smem_k[kHeadDim];\n\
             __shared__ float smem_red[8][32];\n\
             const uint64_t head_elems = static_cast<uint64_t>(kHeadDim * kHeadDim);\n\
             float* s_head = state + static_cast<uint64_t>(h) * head_elems;\n\
             float s_reg[16];\n\
             #pragma unroll\n\
             for (int j = 0; j < 16; ++j) s_reg[j] = s_head[(k_base + j) * kHeadDim + v_col];\n\
             for (int r = 0; r < keep; ++r) {{\n\
                 if (tid < kHeadDim) smem_k[tid] = rec_k[(static_cast<uint64_t>(r) * num_k_heads + kh) * kHeadDim + tid];\n\
                 const float v_val = rec_v[(static_cast<uint64_t>(r) * num_v_heads + h) * kHeadDim + v_col];\n\
                 const uint64_t db_off = (static_cast<uint64_t>(r) * num_v_heads + h) * 2;\n\
                 const float decay = rec_db[db_off], beta = rec_db[db_off + 1];\n\
                 __syncthreads();\n\
                 float kv_part = 0.0f;\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{ s_reg[j] *= decay; kv_part = fmaf(s_reg[j], smem_k[k_base + j], kv_part); }}\n\
                 smem_red[warp][lane] = kv_part;\n\
                 __syncthreads();\n\
                 const float kv_mem = ((smem_red[0][lane] + smem_red[1][lane]) + (smem_red[2][lane] + smem_red[3][lane])) +\n\
                                      ((smem_red[4][lane] + smem_red[5][lane]) + (smem_red[6][lane] + smem_red[7][lane]));\n\
                 const float delta = (v_val - kv_mem) * beta;\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) s_reg[j] = fmaf(smem_k[k_base + j], delta, s_reg[j]);\n\
                 __syncthreads();\n\
             }}\n\
             #pragma unroll\n\
             for (int j = 0; j < 16; ++j) s_head[(k_base + j) * kHeadDim + v_col] = s_reg[j];\n\
         }}"
    );
    [128, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits parameterized Qwen 4 GDN multi-layer commit-replay CUDA body across F32/F16/Bf16/Fp8E4m3."
)]
fn emit_gdn_commit_replay_batch(out: &mut String, st_enc: QuantEncoding) -> [u32; 3] {
    if st_enc == QuantEncoding::F32 {
        let _ = writeln!(
            out,
            "    siphon_dsl::pdl_trigger();\n\
                 if (slot_ptr != nullptr) {{ slot = slot_ptr[0]; keep = slot + 1; }}\n\
                 constexpr int kHeadDim = 128;\n\
                 const int b = static_cast<int>(blockIdx.x);\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int conv_slot = (leaf_row >= 0) ? leaf_row : slot;\n\
                 const int h = b >> 3;\n\
                 const int v_tile = b & 7;\n\
                 const int kg = tid >> 4;\n\
                 const int vc = tid & 15;\n\
                 const int v_col = v_tile * 16 + vc;\n\
                 const int k_base = kg * 16;\n\
                 const int kh = h / (num_v_heads / num_k_heads);\n\
                 const uint64_t head_elems = static_cast<uint64_t>(kHeadDim * kHeadDim);\n\
                 __shared__ float smem_k[kHeadDim];\n\
                 __shared__ float smem_red[8][16];\n\
                 for (int layer = static_cast<int>(blockIdx.y); layer < num_layers; layer += static_cast<int>(gridDim.y)) {{\n\
                     const uint64_t* lp = layer_ptrs + static_cast<uint64_t>(layer) * 6;\n\
                     const float* __restrict__ rec_k = reinterpret_cast<const float*>(lp[0]);\n\
                     const float* __restrict__ rec_v = reinterpret_cast<const float*>(lp[1]);\n\
                     const float* __restrict__ rec_db = reinterpret_cast<const float*>(lp[2]);\n\
                     float* __restrict__ state = reinterpret_cast<float*>(lp[3]);\n\
                     const __nv_bfloat16* __restrict__ conv_hist = reinterpret_cast<const __nv_bfloat16*>(lp[4]);\n\
                     __nv_bfloat16* __restrict__ conv_dst = reinterpret_cast<__nv_bfloat16*>(lp[5]);\n\
                     if (conv_hist != nullptr && conv_dst != nullptr) {{\n\
                         const __nv_bfloat16* conv_src = conv_hist + static_cast<uint64_t>(conv_slot) * conv_elems;\n\
                         const int vec8 = conv_elems >> 3;\n\
                         const int gtid = b * 128 + tid;\n\
                         const int stride = static_cast<int>(gridDim.x) * 128;\n\
                         const uint4* cs = reinterpret_cast<const uint4*>(conv_src);\n\
                         uint4* cd = reinterpret_cast<uint4*>(conv_dst);\n\
                         for (int i = gtid; i < vec8; i += stride) cd[i] = cs[i];\n\
                     }}\n\
                     if (h >= num_v_heads) continue;\n\
                     float* s_head = state + static_cast<uint64_t>(h) * head_elems;\n\
                     float s_reg[16];\n\
                     #pragma unroll\n\
                     for (int j = 0; j < 16; ++j) s_reg[j] = s_head[(k_base + j) * kHeadDim + v_col];\n\
                     for (int r = 0; r < keep; ++r) {{\n\
                         const int r_idx = (leaf_row >= 0 && r == keep - 1) ? leaf_row : r;\n\
                         smem_k[tid] = rec_k[(static_cast<uint64_t>(r_idx) * num_k_heads + kh) * kHeadDim + tid];\n\
                         const float v_val = rec_v[(static_cast<uint64_t>(r_idx) * num_v_heads + h) * kHeadDim + v_col];\n\
                         const uint64_t db_off = (static_cast<uint64_t>(r_idx) * num_v_heads + h) * 2;\n\
                         const float decay = rec_db[db_off], beta = rec_db[db_off + 1];\n\
                         __syncthreads();\n\
                         float kv_part = 0.0f;\n\
                         #pragma unroll\n\
                         for (int j = 0; j < 16; ++j) {{ s_reg[j] *= decay; kv_part = fmaf(s_reg[j], smem_k[k_base + j], kv_part); }}\n\
                         smem_red[kg][vc] = kv_part;\n\
                         __syncthreads();\n\
                         const float kv_mem = ((smem_red[0][vc] + smem_red[1][vc]) + (smem_red[2][vc] + smem_red[3][vc])) +\n\
                                              ((smem_red[4][vc] + smem_red[5][vc]) + (smem_red[6][vc] + smem_red[7][vc]));\n\
                         const float delta = (v_val - kv_mem) * beta;\n\
                         #pragma unroll\n\
                         for (int j = 0; j < 16; ++j) s_reg[j] = fmaf(smem_k[k_base + j], delta, s_reg[j]);\n\
                         __syncthreads();\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int j = 0; j < 16; ++j) s_head[(k_base + j) * kHeadDim + v_col] = s_reg[j];\n\
                 }}\n\
             }}"
        );
        return [256, 1, 1];
    }

    let is_fp8 = st_enc == QuantEncoding::Fp8E4m3;
    let k_bf16 = if st_enc == QuantEncoding::Bf16 {
        "true"
    } else {
        "false"
    };
    let state_load = if is_fp8 {
        "        uint8_t* __restrict__ state = reinterpret_cast<uint8_t*>(lp[3]);\n\
                 uint8_t* s_head = state + static_cast<uint64_t>(h) * laminar_gdn_cuda::kGdnFp8HeadBytes;\n\
                 float* s_scales = reinterpret_cast<float*>(s_head + kHeadDim * kHeadDim);\n\
                 float final_sc0 = s_scales[v_col0], final_sc1 = s_scales[v_col0 + 1];\n\
                 float final_inv0 = (final_sc0 > 0.0f) ? (1.0f / final_sc0) : 0.0f;\n\
                 float final_inv1 = (final_sc1 > 0.0f) ? (1.0f / final_sc1) : 0.0f;\n\
                 float2 s_reg[16];\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {\n\
                     s_reg[j] = siphon_dsl::unpack_e4m3x2_scaled(siphon_dsl::ld_global_cs_u16(s_head + (k_base + j) * kHeadDim + v_col0), final_sc0, final_sc1);\n\
                 }"
            .to_owned()
    } else {
        format!(
            "        uint16_t* __restrict__ state = reinterpret_cast<uint16_t*>(lp[3]);\n\
                     uint16_t* s_head = state + static_cast<uint64_t>(h) * static_cast<uint64_t>(kHeadDim * kHeadDim);\n\
                     float2 s_reg[16];\n\
                     #pragma unroll\n\
                     for (int j = 0; j < 16; ++j) {{\n\
                         s_reg[j] = laminar_gdn_cuda::unpack_state2<{k_bf16}>(laminar_gdn_cuda::ld_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0));\n\
                     }}"
        )
    };
    let post_update = if is_fp8 {
        "            float amax0 = 0.0f, amax1 = 0.0f;\n\
                     #pragma unroll\n\
                     for (int j = 0; j < 16; ++j) {\n\
                         const float kj = smem_k[k_base + j];\n\
                         s_reg[j].x = fmaf(kj, delta0, s_reg[j].x); s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);\n\
                         amax0 = fmaxf(amax0, fabsf(s_reg[j].x)); amax1 = fmaxf(amax1, fabsf(s_reg[j].y));\n\
                     }\n\
                     __syncthreads();\n\
                     smem_red[kg][vc2 * 2] = amax0; smem_red[kg][vc2 * 2 + 1] = amax1;\n\
                     __syncthreads();\n\
                     final_sc0 = laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red, vc2 * 2));\n\
                     final_sc1 = laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red, vc2 * 2 + 1));\n\
                     final_inv0 = (final_sc0 > 0.0f) ? (1.0f / final_sc0) : 0.0f;\n\
                     final_inv1 = (final_sc1 > 0.0f) ? (1.0f / final_sc1) : 0.0f;\n\
                     if (r + 1 < keep) {\n\
                         #pragma unroll\n\
                         for (int j = 0; j < 16; ++j) {\n\
                             s_reg[j] = siphon_dsl::unpack_e4m3x2_scaled(siphon_dsl::pack_e4m3x2_f32(s_reg[j].x * final_inv0, s_reg[j].y * final_inv1), final_sc0, final_sc1);\n\
                         }\n\
                         __syncthreads();\n\
                     }"
            .to_owned()
    } else {
        format!(
            "            #pragma unroll\n\
                         for (int j = 0; j < 16; ++j) {{\n\
                             const float kj = smem_k[k_base + j];\n\
                             s_reg[j].x = fmaf(kj, delta0, s_reg[j].x); s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);\n\
                         }}\n\
                         if (r + 1 < keep) {{\n\
                             #pragma unroll\n\
                             for (int j = 0; j < 16; ++j) {{\n\
                                 s_reg[j] = laminar_gdn_cuda::unpack_state2<{k_bf16}>(laminar_gdn_cuda::pack_state2<{k_bf16}>(s_reg[j].x, s_reg[j].y));\n\
                             }}\n\
                             __syncthreads();\n\
                         }}"
        )
    };
    let state_store = if is_fp8 {
        "        if (kg == 0) { s_scales[v_col0] = final_sc0; s_scales[v_col0 + 1] = final_sc1; }\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {\n\
                     siphon_dsl::st_global_cs_u16(s_head + (k_base + j) * kHeadDim + v_col0,\n\
                                                  siphon_dsl::pack_e4m3x2_f32(s_reg[j].x * final_inv0, s_reg[j].y * final_inv1));\n\
                 }"
            .to_owned()
    } else {
        format!(
            "        #pragma unroll\n\
                     for (int j = 0; j < 16; ++j) {{\n\
                         laminar_gdn_cuda::st_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0,\n\
                                                            laminar_gdn_cuda::pack_state2<{k_bf16}>(s_reg[j].x, s_reg[j].y));\n\
                     }}"
        )
    };
    let _ = writeln!(
        out,
        "    siphon_dsl::pdl_trigger();\n\
             if (slot_ptr != nullptr) {{ slot = slot_ptr[0]; keep = slot + 1; }}\n\
             constexpr int kHeadDim = 128;\n\
             const int b = static_cast<int>(blockIdx.x);\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int conv_slot = (leaf_row >= 0) ? leaf_row : slot;\n\
             const int h = b >> 2;\n\
             const int v_tile = b & 3;\n\
             const int kg = tid >> 4;\n\
             const int vc2 = tid & 15;\n\
             const int v_col0 = v_tile * 32 + vc2 * 2;\n\
             const int k_base = kg * 16;\n\
             const int kh = h / (num_v_heads / num_k_heads);\n\
             __shared__ float smem_k[kHeadDim];\n\
             __shared__ float smem_red[8][32];\n\
             auto red8_max = [](const float (&arr)[8][32], int col) -> float {{\n\
                 return fmaxf(fmaxf(fmaxf(arr[0][col], arr[1][col]), fmaxf(arr[2][col], arr[3][col])),\n\
                              fmaxf(fmaxf(arr[4][col], arr[5][col]), fmaxf(arr[6][col], arr[7][col])));\n\
             }};\n\
             (void)red8_max;\n\
             for (int layer = static_cast<int>(blockIdx.y); layer < num_layers; layer += static_cast<int>(gridDim.y)) {{\n\
                 const uint64_t* lp = layer_ptrs + static_cast<uint64_t>(layer) * 6;\n\
                 const float* __restrict__ rec_k = reinterpret_cast<const float*>(lp[0]);\n\
                 const float* __restrict__ rec_v = reinterpret_cast<const float*>(lp[1]);\n\
                 const float* __restrict__ rec_db = reinterpret_cast<const float*>(lp[2]);\n\
                 const __nv_bfloat16* __restrict__ conv_hist = reinterpret_cast<const __nv_bfloat16*>(lp[4]);\n\
                 __nv_bfloat16* __restrict__ conv_dst = reinterpret_cast<__nv_bfloat16*>(lp[5]);\n\
                 if (conv_hist != nullptr && conv_dst != nullptr) {{\n\
                     const __nv_bfloat16* conv_src = conv_hist + static_cast<uint64_t>(conv_slot) * conv_elems;\n\
                     const int vec8 = conv_elems >> 3;\n\
                     const int gtid = b * 128 + tid;\n\
                     const int stride = static_cast<int>(gridDim.x) * 128;\n\
                     const uint4* cs = reinterpret_cast<const uint4*>(conv_src);\n\
                     uint4* cd = reinterpret_cast<uint4*>(conv_dst);\n\
                     for (int i = gtid; i < vec8; i += stride) cd[i] = cs[i];\n\
                 }}\n\
                 if (h >= num_v_heads) continue;\n\
         {state_load}\n\
                 for (int r = 0; r < keep; ++r) {{\n\
                     const int r_idx = (leaf_row >= 0 && r == keep - 1) ? leaf_row : r;\n\
                     smem_k[tid] = rec_k[(static_cast<uint64_t>(r_idx) * num_k_heads + kh) * kHeadDim + tid];\n\
                     const float* rv = rec_v + (static_cast<uint64_t>(r_idx) * num_v_heads + h) * kHeadDim + v_col0;\n\
                     const float v_val0 = rv[0], v_val1 = rv[1];\n\
                     const uint64_t db_off = (static_cast<uint64_t>(r_idx) * num_v_heads + h) * 2;\n\
                     const float decay = rec_db[db_off], beta = rec_db[db_off + 1];\n\
                     __syncthreads();\n\
                     float kv_part0 = 0.0f, kv_part1 = 0.0f;\n\
                     #pragma unroll\n\
                     for (int j = 0; j < 16; ++j) {{\n\
                         const float kj = smem_k[k_base + j];\n\
                         s_reg[j].x *= decay; s_reg[j].y *= decay;\n\
                         kv_part0 = fmaf(s_reg[j].x, kj, kv_part0); kv_part1 = fmaf(s_reg[j].y, kj, kv_part1);\n\
                     }}\n\
                     smem_red[kg][vc2 * 2] = kv_part0; smem_red[kg][vc2 * 2 + 1] = kv_part1;\n\
                     __syncthreads();\n\
                     const float kv_mem0 = ((smem_red[0][vc2 * 2] + smem_red[1][vc2 * 2]) + (smem_red[2][vc2 * 2] + smem_red[3][vc2 * 2])) +\n\
                                           ((smem_red[4][vc2 * 2] + smem_red[5][vc2 * 2]) + (smem_red[6][vc2 * 2] + smem_red[7][vc2 * 2]));\n\
                     const float kv_mem1 = ((smem_red[0][vc2 * 2 + 1] + smem_red[1][vc2 * 2 + 1]) + (smem_red[2][vc2 * 2 + 1] + smem_red[3][vc2 * 2 + 1])) +\n\
                                           ((smem_red[4][vc2 * 2 + 1] + smem_red[5][vc2 * 2 + 1]) + (smem_red[6][vc2 * 2 + 1] + smem_red[7][vc2 * 2 + 1]));\n\
                     const float delta0 = (v_val0 - kv_mem0) * beta;\n\
                     const float delta1 = (v_val1 - kv_mem1) * beta;\n\
         {post_update}\n\
                 }}\n\
         {state_store}\n\
                 if (layer + static_cast<int>(gridDim.y) < num_layers) __syncthreads();\n\
             }}\n\
         }}"
    );
    [128, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits parameterized Qwen 4 GDN multi-slot commit-replay CUDA body across F32/F16/Bf16/Fp8E4m3."
)]
fn emit_gdn_commit_replay_multi_slot(out: &mut String, st_enc: QuantEncoding) -> [u32; 3] {
    let load_state = match st_enc {
        QuantEncoding::F32 => {
            "    float* s_head = reinterpret_cast<float*>(s_ptr_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {\n\
                     const float* sp = s_head + (k_base + j) * kHeadDim + v_col0;\n\
                     s_reg[j] = make_float4(sp[0], sp[1], sp[2], sp[3]);\n\
                 }"
                .to_owned()
        }
        QuantEncoding::Fp8E4m3 => {
            "    uint8_t* s_head = reinterpret_cast<uint8_t*>(s_ptr_raw) + static_cast<uint64_t>(h) * laminar_gdn_cuda::kGdnFp8HeadBytes;\n\
                 float* s_scales = reinterpret_cast<float*>(s_head + kHeadDim * kHeadDim);\n\
                 sc_out = *reinterpret_cast<const float4*>(s_scales + v_col0);\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {\n\
                     s_reg[j] = laminar_gdn_cuda::unpack_e4m3x4_scaled(laminar_gdn_cuda::ld_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0), sc_out);\n\
                 }"
                .to_owned()
        }
        _ => {
            let k_bf16 = if st_enc == QuantEncoding::Bf16 {
                "true"
            } else {
                "false"
            };
            format!(
                "    uint16_t* s_head = reinterpret_cast<uint16_t*>(s_ptr_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);\n\
                     #pragma unroll\n\
                     for (int j = 0; j < 16; ++j) {{\n\
                         const uint2 raw = laminar_gdn_cuda::ld_global_cs_u2(s_head + (k_base + j) * kHeadDim + v_col0);\n\
                         const float2 p0 = laminar_gdn_cuda::unpack_state2<{k_bf16}>(raw.x);\n\
                         const float2 p1 = laminar_gdn_cuda::unpack_state2<{k_bf16}>(raw.y);\n\
                         s_reg[j] = make_float4(p0.x, p0.y, p1.x, p1.y);\n\
                     }}"
            )
        }
    };
    let is_fp8 = st_enc == QuantEncoding::Fp8E4m3;
    let amax_track = if is_fp8 {
        "            am0 = fmaxf(am0, fabsf(s_reg[j].x)); am1 = fmaxf(am1, fabsf(s_reg[j].y));\n\
                     am2 = fmaxf(am2, fabsf(s_reg[j].z)); am3 = fmaxf(am3, fabsf(s_reg[j].w));\n"
    } else {
        ""
    };
    let post_step = match st_enc {
        QuantEncoding::Fp8E4m3 => {
            "        __syncthreads();\n\
                     smem_red[kg][c0 + 0] = am0; smem_red[kg][c0 + 1] = am1;\n\
                     smem_red[kg][c0 + 2] = am2; smem_red[kg][c0 + 3] = am3;\n\
                     __syncthreads();\n\
                     sc_out = make_float4(\n\
                         laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red, c0 + 0)),\n\
                         laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red, c0 + 1)),\n\
                         laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red, c0 + 2)),\n\
                         laminar_gdn_cuda::gdn_fp8_col_scale(red8_max(smem_red, c0 + 3)));\n\
                     if (step + 1 < keep) {\n\
                         const float inv0 = (sc_out.x > 0.0f) ? (1.0f / sc_out.x) : 0.0f;\n\
                         const float inv1 = (sc_out.y > 0.0f) ? (1.0f / sc_out.y) : 0.0f;\n\
                         const float inv2 = (sc_out.z > 0.0f) ? (1.0f / sc_out.z) : 0.0f;\n\
                         const float inv3 = (sc_out.w > 0.0f) ? (1.0f / sc_out.w) : 0.0f;\n\
                         #pragma unroll\n\
                         for (int j = 0; j < 16; ++j) {\n\
                             const uint32_t pk = siphon_dsl::pack_e4m3x4_f32(s_reg[j].x * inv0, s_reg[j].y * inv1, s_reg[j].z * inv2, s_reg[j].w * inv3);\n\
                             s_reg[j] = laminar_gdn_cuda::unpack_e4m3x4_scaled(pk, sc_out);\n\
                         }\n\
                         __syncthreads();\n\
                     }"
                .to_owned()
        }
        QuantEncoding::F16 | QuantEncoding::Bf16 => {
            let k_bf16 = if st_enc == QuantEncoding::Bf16 {
                "true"
            } else {
                "false"
            };
            format!(
                "        if (step + 1 < keep) {{\n\
                             #pragma unroll\n\
                             for (int j = 0; j < 16; ++j) {{\n\
                                 const float2 p0 = laminar_gdn_cuda::unpack_state2<{k_bf16}>(laminar_gdn_cuda::pack_state2<{k_bf16}>(s_reg[j].x, s_reg[j].y));\n\
                                 const float2 p1 = laminar_gdn_cuda::unpack_state2<{k_bf16}>(laminar_gdn_cuda::pack_state2<{k_bf16}>(s_reg[j].z, s_reg[j].w));\n\
                                 s_reg[j] = make_float4(p0.x, p0.y, p1.x, p1.y);\n\
                             }}\n\
                             __syncthreads();\n\
                         }}"
            )
        }
        _ => "        if (step + 1 < keep) __syncthreads();".to_owned(),
    };
    let store_state = match st_enc {
        QuantEncoding::F32 => {
            "    #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {\n\
                     float* sp = s_head + (k_base + j) * kHeadDim + v_col0;\n\
                     sp[0] = s_reg[j].x; sp[1] = s_reg[j].y; sp[2] = s_reg[j].z; sp[3] = s_reg[j].w;\n\
                 }"
                .to_owned()
        }
        QuantEncoding::Fp8E4m3 => {
            "    const float inv0 = (sc_out.x > 0.0f) ? (1.0f / sc_out.x) : 0.0f;\n\
                 const float inv1 = (sc_out.y > 0.0f) ? (1.0f / sc_out.y) : 0.0f;\n\
                 const float inv2 = (sc_out.z > 0.0f) ? (1.0f / sc_out.z) : 0.0f;\n\
                 const float inv3 = (sc_out.w > 0.0f) ? (1.0f / sc_out.w) : 0.0f;\n\
                 if (kg == 0) *reinterpret_cast<float4*>(s_scales + v_col0) = sc_out;\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {\n\
                     laminar_gdn_cuda::st_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0,\n\
                         siphon_dsl::pack_e4m3x4_f32(s_reg[j].x * inv0, s_reg[j].y * inv1, s_reg[j].z * inv2, s_reg[j].w * inv3));\n\
                 }"
                .to_owned()
        }
        _ => {
            let k_bf16 = if st_enc == QuantEncoding::Bf16 {
                "true"
            } else {
                "false"
            };
            format!(
                "    #pragma unroll\n\
                     for (int j = 0; j < 16; ++j) {{\n\
                         laminar_gdn_cuda::st_global_cs_u2(s_head + (k_base + j) * kHeadDim + v_col0,\n\
                             make_uint2(laminar_gdn_cuda::pack_state2<{k_bf16}>(s_reg[j].x, s_reg[j].y),\n\
                                        laminar_gdn_cuda::pack_state2<{k_bf16}>(s_reg[j].z, s_reg[j].w)));\n\
                     }}"
            )
        }
    };
    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = 128;\n\
             const int block_x = static_cast<int>(blockIdx.x);\n\
             const int b = static_cast<int>(blockIdx.y);\n\
             const int layer = static_cast<int>(blockIdx.z);\n\
             if (b >= batch) return;\n\
             const uint64_t* lp = layer_ptrs + static_cast<uint64_t>(layer) * 6;\n\
             const float* __restrict__ rec_k = reinterpret_cast<const float*>(lp[0]);\n\
             const float* __restrict__ rec_v = reinterpret_cast<const float*>(lp[1]);\n\
             const float* __restrict__ rec_db = reinterpret_cast<const float*>(lp[2]);\n\
             const uint64_t* __restrict__ state_ptrs = reinterpret_cast<const uint64_t*>(lp[3]);\n\
             const __nv_bfloat16* __restrict__ raw_qkv_hist = reinterpret_cast<const __nv_bfloat16*>(lp[4]);\n\
             const uint64_t* __restrict__ conv_ptrs = reinterpret_cast<const uint64_t*>(lp[5]);\n\
             const int slot = slot_ids[b];\n\
             const int keep = keep_per_stream[b];\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             if ((conv_dim & 7) == 0) {{\n\
                 const int vec8_total = conv_dim >> 3;\n\
                 const int gtid = block_x * 128 + tid;\n\
                 const int stride = static_cast<int>(gridDim.x) * 128;\n\
                 uint4* conv_u4 = reinterpret_cast<uint4*>(conv_ptrs[slot]);\n\
                 const uint64_t row_u4 = static_cast<uint64_t>(vec8_total);\n\
                 for (int c8 = gtid; c8 < vec8_total; c8 += stride) {{\n\
                     const uint4 o1 = conv_u4[1 * row_u4 + c8];\n\
                     const uint4 o2 = conv_u4[2 * row_u4 + c8];\n\
                     auto load_hist = [&](int j) -> uint4 {{\n\
                         return reinterpret_cast<const uint4*>(raw_qkv_hist + static_cast<uint64_t>(b * w + j) * conv_dim)[c8];\n\
                     }};\n\
                     uint4 n0, n1, n2;\n\
                     if (keep == 1) {{ n0 = o1; n1 = o2; n2 = load_hist(0); }}\n\
                     else if (keep == 2) {{ n0 = o2; n1 = load_hist(0); n2 = load_hist(1); }}\n\
                     else {{ n0 = load_hist(keep - 3); n1 = load_hist(keep - 2); n2 = load_hist(keep - 1); }}\n\
                     conv_u4[0 * row_u4 + c8] = n0; conv_u4[1 * row_u4 + c8] = n1; conv_u4[2 * row_u4 + c8] = n2;\n\
                 }}\n\
             }}\n\
             const int h = block_x >> 1;\n\
             const int v_tile = block_x & 1;\n\
             if (h >= num_v_heads) return;\n\
             const int kg = tid >> 4;\n\
             const int vc4 = tid & 15;\n\
             const int v_col0 = v_tile * 64 + vc4 * 4;\n\
             const int k_base = kg * 16;\n\
             const int kh = h / (num_v_heads / num_k_heads);\n\
             const int c0 = vc4 * 4;\n\
             __shared__ float smem_k[kHeadDim];\n\
             __shared__ float smem_red[8][64];\n\
             const uint64_t s_ptr_raw = state_ptrs[slot];\n\
             float4 s_reg[16];\n\
             float4 sc_out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n\
             (void)sc_out;\n\
         {load_state}\n\
             auto red8 = [&](float (&arr)[8][64], int col) -> float {{\n\
                 return ((arr[0][col] + arr[1][col]) + (arr[2][col] + arr[3][col])) +\n\
                        ((arr[4][col] + arr[5][col]) + (arr[6][col] + arr[7][col]));\n\
             }};\n\
             auto red8_max = [&](float (&arr)[8][64], int col) -> float {{\n\
                 return fmaxf(fmaxf(fmaxf(arr[0][col], arr[1][col]), fmaxf(arr[2][col], arr[3][col])),\n\
                              fmaxf(fmaxf(arr[4][col], arr[5][col]), fmaxf(arr[6][col], arr[7][col])));\n\
             }};\n\
             (void)red8_max;\n\
             for (int step = 0; step < keep; ++step) {{\n\
                 const int r = b * w + step;\n\
                 smem_k[tid] = rec_k[(static_cast<uint64_t>(r) * num_k_heads + kh) * kHeadDim + tid];\n\
                 const float4 vv = *reinterpret_cast<const float4*>(rec_v + (static_cast<uint64_t>(r) * num_v_heads + h) * kHeadDim + v_col0);\n\
                 const uint64_t db_off = (static_cast<uint64_t>(r) * num_v_heads + h) * 2;\n\
                 const float decay = rec_db[db_off], beta = rec_db[db_off + 1];\n\
                 __syncthreads();\n\
                 float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{\n\
                     const float kj = smem_k[k_base + j];\n\
                     s_reg[j].x *= decay; s_reg[j].y *= decay; s_reg[j].z *= decay; s_reg[j].w *= decay;\n\
                     kv0 = fmaf(s_reg[j].x, kj, kv0); kv1 = fmaf(s_reg[j].y, kj, kv1);\n\
                     kv2 = fmaf(s_reg[j].z, kj, kv2); kv3 = fmaf(s_reg[j].w, kj, kv3);\n\
                 }}\n\
                 smem_red[kg][c0 + 0] = kv0; smem_red[kg][c0 + 1] = kv1;\n\
                 smem_red[kg][c0 + 2] = kv2; smem_red[kg][c0 + 3] = kv3;\n\
                 __syncthreads();\n\
                 const float delta0 = (vv.x - red8(smem_red, c0 + 0)) * beta;\n\
                 const float delta1 = (vv.y - red8(smem_red, c0 + 1)) * beta;\n\
                 const float delta2 = (vv.z - red8(smem_red, c0 + 2)) * beta;\n\
                 const float delta3 = (vv.w - red8(smem_red, c0 + 3)) * beta;\n\
                 float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;\n\
                 (void)am0; (void)am1; (void)am2; (void)am3;\n\
                 #pragma unroll\n\
                 for (int j = 0; j < 16; ++j) {{\n\
                     const float kj = smem_k[k_base + j];\n\
                     s_reg[j].x = fmaf(kj, delta0, s_reg[j].x); s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);\n\
                     s_reg[j].z = fmaf(kj, delta2, s_reg[j].z); s_reg[j].w = fmaf(kj, delta3, s_reg[j].w);\n\
         {amax_track}\
                 }}\n\
         {post_step}\n\
             }}\n\
         {store_state}\n\
         }}"
    );
    [64, 1, 1]
}
