//! Attention decode, split-KV reduce, prefill, varlen FlashAttention, MLA, and RoPE/QKNorm CUDA codegen.

use std::fmt::Write as _;

use crate::dsl::{
    epilogue::{EpilogueContext, EpilogueRequirements, emit_cuda_epilogue},
    schedule::PdlTrigger,
    spec::{ArgRole, KernelProgram, QuantEncoding},
};

use super::{cluster_attr, cuda_from_f32, launch_bounds_attr, ptr_param};

fn cuda_kv_vec_type(kv_enc: QuantEncoding, elems: usize) -> Option<&'static str> {
    let elem_bytes = match kv_enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8 => 1usize,
        QuantEncoding::Bf16 | QuantEncoding::F16 => 2usize,
        QuantEncoding::F32 => 4usize,
        _ => return None,
    };
    match elem_bytes * elems {
        2 => Some("uint16_t"),
        4 => Some("uint32_t"),
        8 => Some("uint2"),
        16 => Some("uint4"),
        _ => None,
    }
}

fn emit_cuda_kv_vec_load(var: &str, ptr_expr: &str, kv_enc: QuantEncoding, elems: usize) -> String {
    let elem_bytes = match kv_enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8 => 1usize,
        QuantEncoding::Bf16 | QuantEncoding::F16 => 2usize,
        QuantEncoding::F32 => 4usize,
        _ => 0usize,
    };
    match elem_bytes * elems {
        2 => format!("const uint16_t {var} = siphon_dsl::load_global_ca_u16({ptr_expr});"),
        4 => format!("const uint32_t {var} = siphon_dsl::load_global_ca_u32({ptr_expr});"),
        8 => format!("const uint2 {var} = siphon_dsl::load_global_ca_u2({ptr_expr});"),
        16 => format!(
            "const uint4 {var} = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>({ptr_expr}));"
        ),
        32 => format!(
            "const uint4 {var}_0 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>({ptr_expr}));\n\
             const uint4 {var}_1 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>({ptr_expr}) + 1);"
        ),
        64 => format!(
            "const uint4 {var}_0 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>({ptr_expr}));\n\
             const uint4 {var}_1 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>({ptr_expr}) + 1);\n\
             const uint4 {var}_2 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>({ptr_expr}) + 2);\n\
             const uint4 {var}_3 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>({ptr_expr}) + 3);"
        ),
        _ => unreachable!("unsupported vectorized KV load width"),
    }
}

fn emit_cuda_kv_vec_decode(var: &str, dst: &str, kv_enc: QuantEncoding, elems: usize) -> String {
    match (kv_enc, elems) {
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 2) => format!(
            "{{ const float2 _f = siphon_dsl::e4m3x2_to_float2({var}); {dst}[0] = _f.x; {dst}[1] = _f.y; }}"
        ),
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 4) => {
            format!("siphon_dsl::decode_e4m3x4({var}, {dst});")
        }
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 8) => format!(
            "siphon_dsl::decode_e4m3x4({var}.x, {dst});\n\
             siphon_dsl::decode_e4m3x4({var}.y, {dst} + 4);"
        ),
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 16) => format!(
            "siphon_dsl::decode_e4m3x4({var}.x, {dst});\n\
             siphon_dsl::decode_e4m3x4({var}.y, {dst} + 4);\n\
             siphon_dsl::decode_e4m3x4({var}.z, {dst} + 8);\n\
             siphon_dsl::decode_e4m3x4({var}.w, {dst} + 12);"
        ),
        (QuantEncoding::Int8, 2) => format!(
            "{{ const int32_t _s = static_cast<int32_t>({var}); {dst}[0] = static_cast<float>(static_cast<int8_t>(_s & 0xff)); {dst}[1] = static_cast<float>(static_cast<int8_t>((_s >> 8) & 0xff)); }}"
        ),
        (QuantEncoding::Int8, 4) => {
            format!("siphon_dsl::decode_i8x4({var}, {dst});")
        }
        (QuantEncoding::Int8, 8) => format!(
            "siphon_dsl::decode_i8x4({var}.x, {dst});\n\
             siphon_dsl::decode_i8x4({var}.y, {dst} + 4);"
        ),
        (QuantEncoding::Int8, 16) => format!(
            "siphon_dsl::decode_i8x4({var}.x, {dst});\n\
             siphon_dsl::decode_i8x4({var}.y, {dst} + 4);\n\
             siphon_dsl::decode_i8x4({var}.z, {dst} + 8);\n\
             siphon_dsl::decode_i8x4({var}.w, {dst} + 12);"
        ),
        (QuantEncoding::Bf16, 2) => {
            format!("{dst}[0] = siphon_dsl::bf16_lo({var}); {dst}[1] = siphon_dsl::bf16_hi({var});")
        }
        (QuantEncoding::Bf16, 4) => format!("siphon_dsl::decode_bf16x4({var}, {dst});"),
        (QuantEncoding::Bf16, 8) => format!(
            "siphon_dsl::decode_bf16x4(make_uint2({var}.x, {var}.y), {dst});\n\
             siphon_dsl::decode_bf16x4(make_uint2({var}.z, {var}.w), {dst} + 4);"
        ),
        (QuantEncoding::Bf16, 16) => format!(
            "siphon_dsl::decode_bf16x4(make_uint2({var}_0.x, {var}_0.y), {dst});\n\
             siphon_dsl::decode_bf16x4(make_uint2({var}_0.z, {var}_0.w), {dst} + 4);\n\
             siphon_dsl::decode_bf16x4(make_uint2({var}_1.x, {var}_1.y), {dst} + 8);\n\
             siphon_dsl::decode_bf16x4(make_uint2({var}_1.z, {var}_1.w), {dst} + 12);"
        ),
        (QuantEncoding::F16, 2) => format!(
            "{{ __half2_raw _h; _h.x = static_cast<uint16_t>({var} & 0xffffu); _h.y = static_cast<uint16_t>({var} >> 16); \
             const float2 _f = __half22float2(__half2(_h)); {dst}[0] = _f.x; {dst}[1] = _f.y; }}"
        ),
        (QuantEncoding::F16, 4) => format!("siphon_dsl::decode_f16x4({var}, {dst});"),
        (QuantEncoding::F16, 8) => format!(
            "siphon_dsl::decode_f16x4(make_uint2({var}.x, {var}.y), {dst});\n\
             siphon_dsl::decode_f16x4(make_uint2({var}.z, {var}.w), {dst} + 4);"
        ),
        (QuantEncoding::F16, 16) => format!(
            "siphon_dsl::decode_f16x4(make_uint2({var}_0.x, {var}_0.y), {dst});\n\
             siphon_dsl::decode_f16x4(make_uint2({var}_0.z, {var}_0.w), {dst} + 4);\n\
             siphon_dsl::decode_f16x4(make_uint2({var}_1.x, {var}_1.y), {dst} + 8);\n\
             siphon_dsl::decode_f16x4(make_uint2({var}_1.z, {var}_1.w), {dst} + 12);"
        ),
        (QuantEncoding::F32, 2) => {
            format!("{dst}[0] = __uint_as_float({var}.x); {dst}[1] = __uint_as_float({var}.y);")
        }
        (QuantEncoding::F32, 4) => format!(
            "{dst}[0] = __uint_as_float({var}.x); {dst}[1] = __uint_as_float({var}.y);\n\
             {dst}[2] = __uint_as_float({var}.z); {dst}[3] = __uint_as_float({var}.w);"
        ),
        (QuantEncoding::F32, 8) => format!(
            "{dst}[0] = __uint_as_float({var}_0.x); {dst}[1] = __uint_as_float({var}_0.y);\n\
             {dst}[2] = __uint_as_float({var}_0.z); {dst}[3] = __uint_as_float({var}_0.w);\n\
             {dst}[4] = __uint_as_float({var}_1.x); {dst}[5] = __uint_as_float({var}_1.y);\n\
             {dst}[6] = __uint_as_float({var}_1.z); {dst}[7] = __uint_as_float({var}_1.w);"
        ),
        (QuantEncoding::F32, 16) => format!(
            "{dst}[0] = __uint_as_float({var}_0.x); {dst}[1] = __uint_as_float({var}_0.y);\n\
             {dst}[2] = __uint_as_float({var}_0.z); {dst}[3] = __uint_as_float({var}_0.w);\n\
             {dst}[4] = __uint_as_float({var}_1.x); {dst}[5] = __uint_as_float({var}_1.y);\n\
             {dst}[6] = __uint_as_float({var}_1.z); {dst}[7] = __uint_as_float({var}_1.w);\n\
             {dst}[8] = __uint_as_float({var}_2.x); {dst}[9] = __uint_as_float({var}_2.y);\n\
             {dst}[10] = __uint_as_float({var}_2.z); {dst}[11] = __uint_as_float({var}_2.w);\n\
             {dst}[12] = __uint_as_float({var}_3.x); {dst}[13] = __uint_as_float({var}_3.y);\n\
             {dst}[14] = __uint_as_float({var}_3.z); {dst}[15] = __uint_as_float({var}_3.w);"
        ),
        _ => unreachable!("unsupported vectorized KV decode"),
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Passes unpacked KernelBody::AttentionDecode fields directly for CUDA codegen."
)]
pub(super) fn emit_attention_decode(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    kv_enc: QuantEncoding,
    split_kv: usize,
    sliding_window: Option<usize>,
    sink_tokens: usize,
    logit_softcap: Option<f32>,
    gqa_group_shared: bool,
    output_gate: bool,
    paged_block_size: Option<usize>,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let kv_ty = kv_enc.cuda_storage_type();
    let threads = sched.block_threads as usize;
    let num_warps = (threads / 32).max(1);
    let gqa_ratio = (num_q_heads / num_kv_heads.max(1)).max(1);
    let elems_per_lane = head_dim / 32;
    let supported_kv_vec = matches!(
        kv_enc,
        QuantEncoding::Fp8E4m3
            | QuantEncoding::Mxfp8
            | QuantEncoding::Int8
            | QuantEncoding::Bf16
            | QuantEncoding::F16
            | QuantEncoding::F32
    );
    let fast_vec = head_dim.is_multiple_of(32)
        && matches!(elems_per_lane, 2 | 4 | 8 | 16)
        && threads >= 32
        && threads.is_multiple_of(32)
        && supported_kv_vec
        && (!gqa_group_shared || gqa_ratio * elems_per_lane <= 64);

    let mut params = vec![
        ptr_param(
            "__nv_bfloat16",
            "q",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(kv_ty, "k_cache", ArgRole::State, true, pdl_enabled),
        ptr_param(kv_ty, "v_cache", ArgRole::State, true, pdl_enabled),
        ptr_param("float", "kv_scales", ArgRole::State, true, pdl_enabled),
        ptr_param("float", "out_partial", ArgRole::Output, false, pdl_enabled),
        ptr_param("float", "lse_partial", ArgRole::Scratch, false, pdl_enabled),
    ];
    if output_gate {
        params.push(ptr_param(
            "__nv_bfloat16",
            "gate",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if paged_block_size.is_some() {
        params.push(ptr_param(
            "int32_t",
            "block_table",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ));
    }
    params.push("int seq_len".to_owned());
    params.push("float inv_sqrt_d".to_owned());
    params.push("int pdl_active".to_owned());

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = {head_dim};\n\
         constexpr int kNumQHeads = {num_q_heads};\n\
         constexpr int kNumKvHeads = {num_kv_heads};\n\
         constexpr int kGqaRatio = kNumQHeads / kNumKvHeads;\n\
         constexpr int kSplitKv = {split_kv};\n\
         constexpr int kNumWarps = {num_warps};\n\
         const int split_id = static_cast<int>(blockIdx.z);\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int lane = tid & 31;\n\
         const int warp_id = tid >> 5;\n\
         const int num_warps = static_cast<int>(blockDim.x) >> 5;\n\
         (void)kSplitKv; (void)kNumWarps; (void)warp_id; (void)num_warps;"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    // Active token range with optional sliding window + attention sinks.
    if let Some(win) = sliding_window {
        let _ = writeln!(
            out,
            "    const int win_start = (seq_len > {win}) ? (seq_len - {win}) : 0;\n\
             const int sinks = ({sink_tokens} < win_start) ? {sink_tokens} : win_start;\n\
             const int active_len = sinks + (seq_len - win_start);\n\
             const int i_begin = (active_len * split_id) / static_cast<int>(gridDim.z);\n\
             const int i_end = (active_len * (split_id + 1)) / static_cast<int>(gridDim.z);"
        );
    } else {
        let _ = writeln!(
            out,
            "    const int active_len = seq_len;\n\
             const int i_begin = (active_len * split_id) / static_cast<int>(gridDim.z);\n\
             const int i_end = (active_len * (split_id + 1)) / static_cast<int>(gridDim.z);"
        );
    }

    let logical_t_expr = if sliding_window.is_some() {
        "((i < sinks) ? i : (win_start + (i - sinks)))"
    } else {
        "i"
    };
    let phys_t_stmt = if let Some(bs) = paged_block_size {
        format!(
            "const int logical_t = {logical_t_expr};\n\
             const int phys_t = block_table[logical_t / {bs}] * {bs} + (logical_t % {bs});"
        )
    } else {
        format!("const int phys_t = {logical_t_expr};")
    };
    let softcap_stmt = if let Some(cap) = logit_softcap {
        format!("qk = {cap:?}f * tanhf(qk / {cap:?}f);")
    } else {
        String::new()
    };

    if fast_vec && gqa_group_shared {
        let q_pairs = elems_per_lane / 2;
        let q_load_code = match elems_per_lane {
            2 => "q_smem[g][0][lane] = siphon_dsl::load_global_ca_u32(q + (q_head_base + g) * kHeadDim + lane * 2);".to_owned(),
            4 => "{\n\
                  const uint2 _qv = siphon_dsl::load_global_ca_u2(q + (q_head_base + g) * kHeadDim + lane * 4);\n\
                  q_smem[g][0][lane] = _qv.x; q_smem[g][1][lane] = _qv.y;\n\
                  }".to_owned(),
            8 => "{\n\
                  const uint4 _qv = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>(q + (q_head_base + g) * kHeadDim + lane * 8));\n\
                  q_smem[g][0][lane] = _qv.x; q_smem[g][1][lane] = _qv.y; q_smem[g][2][lane] = _qv.z; q_smem[g][3][lane] = _qv.w;\n\
                  }".to_owned(),
            16 => "{\n\
                   const uint4 _qv0 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>(q + (q_head_base + g) * kHeadDim + lane * 16));\n\
                   const uint4 _qv1 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>(q + (q_head_base + g) * kHeadDim + lane * 16 + 8));\n\
                   q_smem[g][0][lane] = _qv0.x; q_smem[g][1][lane] = _qv0.y; q_smem[g][2][lane] = _qv0.z; q_smem[g][3][lane] = _qv0.w;\n\
                   q_smem[g][4][lane] = _qv1.x; q_smem[g][5][lane] = _qv1.y; q_smem[g][6][lane] = _qv1.z; q_smem[g][7][lane] = _qv1.w;\n\
                   }".to_owned(),
            _ => unreachable!(),
        };
        let k_load = emit_cuda_kv_vec_load(
            "k_raw",
            &format!("k_cache + kv_base + static_cast<size_t>(lane * {elems_per_lane})"),
            kv_enc,
            elems_per_lane,
        );
        let v_load = emit_cuda_kv_vec_load(
            "v_raw",
            &format!("v_cache + kv_base + static_cast<size_t>(lane * {elems_per_lane})"),
            kv_enc,
            elems_per_lane,
        );
        let k_decode = emit_cuda_kv_vec_decode("k_raw", "kv_f", kv_enc, elems_per_lane);
        let v_decode = emit_cuda_kv_vec_decode("v_raw", "kv_f", kv_enc, elems_per_lane);

        let _ = writeln!(
            out,
            "    constexpr int kElemsPerLane = {elems_per_lane};\n\
             constexpr int kQPairs = {q_pairs};\n\
             const int kv_head = static_cast<int>(blockIdx.x);\n\
             if (kv_head >= kNumKvHeads) return;\n\
             const int q_head_base = kv_head * kGqaRatio;\n\
             __shared__ uint32_t q_smem[kGqaRatio][kQPairs][32];\n\
             __shared__ float o_smem[kNumWarps * kHeadDim];\n\
             __shared__ float m_smem[kNumWarps];\n\
             __shared__ float l_smem[kNumWarps];\n\
             for (int g = warp_id; g < kGqaRatio; g += kNumWarps) {{\n\
                 {q_load_code}\n\
             }}\n\
             __syncthreads();\n\
             float o_acc[kGqaRatio][kElemsPerLane];\n\
             float m_w[kGqaRatio];\n\
             float l_w[kGqaRatio];\n\
             #pragma unroll\n\
             for (int g = 0; g < kGqaRatio; ++g) {{\n\
                 m_w[g] = -1.0e30f;\n\
                 l_w[g] = 0.0f;\n\
                 #pragma unroll\n\
                 for (int e = 0; e < kElemsPerLane; ++e) o_acc[g][e] = 0.0f;\n\
             }}\n\
             for (int i = i_begin + warp_id; i < i_end; i += kNumWarps) {{\n\
                 {phys_t_stmt}\n\
                 const size_t kv_slot = static_cast<size_t>(phys_t) * kNumKvHeads + static_cast<size_t>(kv_head);\n\
                 const size_t kv_base = kv_slot * kHeadDim;\n\
                 const float k_sc = kv_scales ? kv_scales[kv_slot] : 1.0f;\n\
                 const float qk_scale = k_sc * inv_sqrt_d;\n\
                 {k_load}\n\
                 {v_load}\n\
                 float kv_f[kElemsPerLane];\n\
                 {k_decode}\n\
                 float qk_arr[kGqaRatio];\n\
                 #pragma unroll\n\
                 for (int g = 0; g < kGqaRatio; ++g) {{\n\
                     float qk = 0.0f;\n\
                     #pragma unroll\n\
                     for (int p = 0; p < kQPairs; ++p) {{\n\
                         const uint32_t qp = q_smem[g][p][lane];\n\
                         qk = fmaf(siphon_dsl::bf16_lo(qp), kv_f[p * 2], qk);\n\
                         qk = fmaf(siphon_dsl::bf16_hi(qp), kv_f[p * 2 + 1], qk);\n\
                     }}\n\
                     qk = siphon_dsl::warp_reduce_sum(qk) * qk_scale;\n\
                     {softcap_stmt}\n\
                     qk_arr[g] = qk;\n\
                 }}\n\
                 {v_decode}\n\
                 #pragma unroll\n\
                 for (int g = 0; g < kGqaRatio; ++g) {{\n\
                     const float qk = qk_arr[g];\n\
                     const float m_old = m_w[g];\n\
                     const float m_new = fmaxf(m_old, qk);\n\
                     const float alpha = __expf(m_old - m_new);\n\
                     const float pv = __expf(qk - m_new);\n\
                     m_w[g] = m_new;\n\
                     l_w[g] = l_w[g] * alpha + pv;\n\
                     const float pv_sc = pv * k_sc;\n\
                     #pragma unroll\n\
                     for (int e = 0; e < kElemsPerLane; ++e) {{\n\
                         o_acc[g][e] = fmaf(pv_sc, kv_f[e], o_acc[g][e] * alpha);\n\
                     }}\n\
                 }}\n\
             }}\n\
             #pragma unroll\n\
             for (int g = 0; g < kGqaRatio; ++g) {{\n\
                 if (lane == 0) {{\n\
                     m_smem[warp_id] = m_w[g];\n\
                     l_smem[warp_id] = l_w[g];\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int e = 0; e < kElemsPerLane; ++e) {{\n\
                     o_smem[warp_id * kHeadDim + lane * kElemsPerLane + e] = o_acc[g][e];\n\
                 }}\n\
                 __syncthreads();\n\
                 float m_global = -1.0e30f;\n\
                 #pragma unroll\n\
                 for (int w = 0; w < kNumWarps; ++w) {{\n\
                     if (l_smem[w] > 0.0f) m_global = fmaxf(m_global, m_smem[w]);\n\
                 }}\n\
                 float l_global = 0.0f;\n\
                 #pragma unroll\n\
                 for (int w = 0; w < kNumWarps; ++w) {{\n\
                     if (l_smem[w] > 0.0f) l_global += l_smem[w] * __expf(m_smem[w] - m_global);\n\
                 }}\n\
                 const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;\n\
                 const int q_head = q_head_base + g;\n\
                 for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                     float acc = 0.0f;\n\
                     #pragma unroll\n\
                     for (int w = 0; w < kNumWarps; ++w) {{\n\
                         if (l_smem[w] > 0.0f) {{\n\
                             acc = fmaf(o_smem[w * kHeadDim + d], __expf(m_smem[w] - m_global), acc);\n\
                         }}\n\
                     }}\n\
                     float val = acc * inv_l;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= siphon_dsl::sigmoidf_fast(__bfloat162float(gate[q_head * kHeadDim + d]));"
            );
        }
        let _ = writeln!(
            out,
            "        const int out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_global + logf(fmaxf(l_global, 1.0e-30f));\n\
             }}\n\
             __syncthreads();\n\
             }}"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        [num_kv_heads as u32, 1, split_kv as u32]
    } else if fast_vec {
        let q_load = emit_cuda_kv_vec_load(
            "q_raw",
            &format!("q + q_head * kHeadDim + lane * {elems_per_lane}"),
            QuantEncoding::Bf16,
            elems_per_lane,
        );
        let q_decode =
            emit_cuda_kv_vec_decode("q_raw", "q_reg", QuantEncoding::Bf16, elems_per_lane);
        let k_load = emit_cuda_kv_vec_load(
            "k_raw",
            &format!("k_cache + kv_base + static_cast<size_t>(lane * {elems_per_lane})"),
            kv_enc,
            elems_per_lane,
        );
        let v_load = emit_cuda_kv_vec_load(
            "v_raw",
            &format!("v_cache + kv_base + static_cast<size_t>(lane * {elems_per_lane})"),
            kv_enc,
            elems_per_lane,
        );
        let k_decode = emit_cuda_kv_vec_decode("k_raw", "kv_f", kv_enc, elems_per_lane);
        let v_decode = emit_cuda_kv_vec_decode("v_raw", "kv_f", kv_enc, elems_per_lane);

        let _ = writeln!(
            out,
            "    constexpr int kElemsPerLane = {elems_per_lane};\n\
             const int q_head = static_cast<int>(blockIdx.x);\n\
             if (q_head >= kNumQHeads) return;\n\
             const int kv_head = q_head / kGqaRatio;\n\
             {q_load}\n\
             float q_reg[kElemsPerLane];\n\
             {q_decode}\n\
             float o_acc[kElemsPerLane];\n\
             #pragma unroll\n\
             for (int e = 0; e < kElemsPerLane; ++e) o_acc[e] = 0.0f;\n\
             float m_w = -1.0e30f;\n\
             float l_w = 0.0f;\n\
             for (int i = i_begin + warp_id; i < i_end; i += kNumWarps) {{\n\
                 {phys_t_stmt}\n\
                 const size_t kv_slot = static_cast<size_t>(phys_t) * kNumKvHeads + static_cast<size_t>(kv_head);\n\
                 const size_t kv_base = kv_slot * kHeadDim;\n\
                 const float k_sc = kv_scales ? kv_scales[kv_slot] : 1.0f;\n\
                 {k_load}\n\
                 {v_load}\n\
                 float kv_f[kElemsPerLane];\n\
                 {k_decode}\n\
                 float qk = 0.0f;\n\
                 #pragma unroll\n\
                 for (int e = 0; e < kElemsPerLane; ++e) {{\n\
                     qk = fmaf(q_reg[e], kv_f[e], qk);\n\
                 }}\n\
                 qk = siphon_dsl::warp_reduce_sum(qk) * (k_sc * inv_sqrt_d);\n\
                 {softcap_stmt}\n\
                 const float m_new = fmaxf(m_w, qk);\n\
                 const float alpha = __expf(m_w - m_new);\n\
                 const float pv = __expf(qk - m_new);\n\
                 m_w = m_new;\n\
                 l_w = l_w * alpha + pv;\n\
                 {v_decode}\n\
                 const float pv_sc = pv * k_sc;\n\
                 #pragma unroll\n\
                 for (int e = 0; e < kElemsPerLane; ++e) {{\n\
                     o_acc[e] = fmaf(pv_sc, kv_f[e], o_acc[e] * alpha);\n\
                 }}\n\
             }}\n\
             __shared__ float o_smem[kNumWarps * kHeadDim];\n\
             __shared__ float m_smem[kNumWarps];\n\
             __shared__ float l_smem[kNumWarps];\n\
             if (lane == 0) {{\n\
                 m_smem[warp_id] = m_w;\n\
                 l_smem[warp_id] = l_w;\n\
             }}\n\
             #pragma unroll\n\
             for (int e = 0; e < kElemsPerLane; ++e) {{\n\
                 o_smem[warp_id * kHeadDim + lane * kElemsPerLane + e] = o_acc[e];\n\
             }}\n\
             __syncthreads();\n\
             float m_global = -1.0e30f;\n\
             #pragma unroll\n\
             for (int w = 0; w < kNumWarps; ++w) {{\n\
                 if (l_smem[w] > 0.0f) m_global = fmaxf(m_global, m_smem[w]);\n\
             }}\n\
             float sc_w[kNumWarps];\n\
             float l_global = 0.0f;\n\
             #pragma unroll\n\
             for (int w = 0; w < kNumWarps; ++w) {{\n\
                 sc_w[w] = (l_smem[w] > 0.0f) ? __expf(m_smem[w] - m_global) : 0.0f;\n\
                 l_global += l_smem[w] * sc_w[w];\n\
             }}\n\
             const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 float acc = 0.0f;\n\
                 #pragma unroll\n\
                 for (int w = 0; w < kNumWarps; ++w) {{\n\
                     acc = fmaf(o_smem[w * kHeadDim + d], sc_w[w], acc);\n\
                 }}\n\
                 float val = acc * inv_l;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= siphon_dsl::sigmoidf_fast(__bfloat162float(gate[q_head * kHeadDim + d]));"
            );
        }
        let _ = writeln!(
            out,
            "        const int out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_global + logf(fmaxf(l_global, 1.0e-30f));\n\
             }}"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        [num_q_heads as u32, 1, split_kv as u32]
    } else if gqa_group_shared {
        let _ = writeln!(
            out,
            "    const int kv_head = static_cast<int>(blockIdx.x);\n\
             if (kv_head >= kNumKvHeads) return;\n\
             const int q_head_base = kv_head * kGqaRatio;\n\
             extern __shared__ float smem[];\n\
             float* q_smem = smem;\n\
             float* o_smem = q_smem + kGqaRatio * kHeadDim;\n\
             float* k_smem = o_smem + kGqaRatio * kHeadDim;\n\
             float* v_smem = k_smem + kHeadDim;\n\
             float* m_smem = v_smem + kHeadDim;\n\
             float* l_smem = m_smem + kGqaRatio;\n\
             for (int idx = tid; idx < kGqaRatio * kHeadDim; idx += static_cast<int>(blockDim.x)) {{\n\
                 const int g = idx / kHeadDim;\n\
                 const int d = idx - g * kHeadDim;\n\
                 q_smem[idx] = __bfloat162float(q[(q_head_base + g) * kHeadDim + d]);\n\
                 o_smem[idx] = 0.0f;\n\
             }}\n\
             if (tid < kGqaRatio) {{\n\
                 m_smem[tid] = -1.0e30f;\n\
                 l_smem[tid] = 0.0f;\n\
             }}\n\
             __syncthreads();\n\
             for (int i = i_begin; i < i_end; ++i) {{\n\
                 {phys_t_stmt}\n\
                 const size_t kv_base = (static_cast<size_t>(phys_t) * kNumKvHeads + static_cast<size_t>(kv_head)) * kHeadDim;\n\
                 const float k_sc = kv_scales ? kv_scales[static_cast<size_t>(phys_t) * kNumKvHeads + static_cast<size_t>(kv_head)] : 1.0f;\n\
                 for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                     k_smem[d] = siphon_dsl::load_kv_f32(k_cache, kv_base + static_cast<size_t>(d)) * k_sc;\n\
                     v_smem[d] = siphon_dsl::load_kv_f32(v_cache, kv_base + static_cast<size_t>(d)) * k_sc;\n\
                 }}\n\
                 __syncthreads();\n\
                 for (int g = warp_id; g < kGqaRatio; g += num_warps) {{\n\
                     float qk = 0.0f;\n\
                     for (int d = lane; d < kHeadDim; d += 32) {{\n\
                         qk = fmaf(q_smem[g * kHeadDim + d], k_smem[d], qk);\n\
                     }}\n\
                     qk = siphon_dsl::warp_reduce_sum(qk) * inv_sqrt_d;\n\
                     {softcap_stmt}\n\
                     const float m_old = m_smem[g];\n\
                     const float l_old = l_smem[g];\n\
                     const float m_new = fmaxf(m_old, qk);\n\
                     const float alpha = __expf(m_old - m_new);\n\
                     const float p = __expf(qk - m_new);\n\
                     for (int d = lane; d < kHeadDim; d += 32) {{\n\
                         o_smem[g * kHeadDim + d] = fmaf(p, v_smem[d], o_smem[g * kHeadDim + d] * alpha);\n\
                     }}\n\
                     if (lane == 0) {{\n\
                         m_smem[g] = m_new;\n\
                         l_smem[g] = l_old * alpha + p;\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             for (int idx = tid; idx < kGqaRatio * kHeadDim; idx += static_cast<int>(blockDim.x)) {{\n\
                 const int g = idx / kHeadDim;\n\
                 const int d = idx - g * kHeadDim;\n\
                 const int q_head = q_head_base + g;\n\
                 const float l_g = l_smem[g];\n\
                 float val = (l_g > 0.0f) ? (o_smem[idx] / l_g) : 0.0f;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= siphon_dsl::sigmoidf_fast(__bfloat162float(gate[q_head * kHeadDim + d]));"
            );
        }
        let _ = writeln!(
            out,
            "        const int out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid < kGqaRatio) {{\n\
                 const int q_head = q_head_base + tid;\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_smem[tid] + logf(fmaxf(l_smem[tid], 1.0e-30f));\n\
             }}"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        [num_kv_heads as u32, 1, split_kv as u32]
    } else {
        let _ = writeln!(
            out,
            "    const int q_head = static_cast<int>(blockIdx.x);\n\
             if (q_head >= kNumQHeads) return;\n\
             const int kv_head = q_head / kGqaRatio;\n\
             extern __shared__ float smem[];\n\
             float* q_smem = smem;\n\
             float* o_smem = q_smem + kHeadDim;\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 q_smem[d] = __bfloat162float(q[q_head * kHeadDim + d]);\n\
                 o_smem[d] = 0.0f;\n\
             }}\n\
             __syncthreads();\n\
             float m_i = -1.0e30f;\n\
             float l_i = 0.0f;\n\
             for (int i = i_begin; i < i_end; ++i) {{\n\
                 {phys_t_stmt}\n\
                 const size_t kv_base = (static_cast<size_t>(phys_t) * kNumKvHeads + static_cast<size_t>(kv_head)) * kHeadDim;\n\
                 const float k_sc = kv_scales ? kv_scales[static_cast<size_t>(phys_t) * kNumKvHeads + static_cast<size_t>(kv_head)] : 1.0f;\n\
                 float qk = 0.0f;\n\
                 for (int d = lane; d < kHeadDim; d += 32) {{\n\
                     qk = fmaf(q_smem[d], siphon_dsl::load_kv_f32(k_cache, kv_base + static_cast<size_t>(d)) * k_sc, qk);\n\
                 }}\n\
                 qk = siphon_dsl::warp_reduce_sum(qk) * inv_sqrt_d;\n\
                 {softcap_stmt}\n\
                 const float m_new = fmaxf(m_i, qk);\n\
                 const float alpha = __expf(m_i - m_new);\n\
                 const float p = __expf(qk - m_new);\n\
                 l_i = l_i * alpha + p;\n\
                 for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                     const float vv = siphon_dsl::load_kv_f32(v_cache, kv_base + static_cast<size_t>(d)) * k_sc;\n\
                     o_smem[d] = fmaf(p, vv, o_smem[d] * alpha);\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             __syncthreads();\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 const int out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;\n\
                 float val = (l_i > 0.0f) ? (o_smem[d] / l_i) : 0.0f;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= siphon_dsl::sigmoidf_fast(__bfloat162float(gate[q_head * kHeadDim + d]));"
            );
        }
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_i + logf(fmaxf(l_i, 1.0e-30f));\n\
             }}"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        [num_q_heads as u32, 1, split_kv as u32]
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::AttentionSplitReduce fields and emits both Qwen 4 64-split gated and generic split-KV reducers."
)]
pub(super) fn emit_attention_split_reduce(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    split_kv: usize,
    out_enc: QuantEncoding,
    output_gate: bool,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let out_ty = out_enc.cuda_storage_type();
    if output_gate && split_kv == 64 && head_dim == 256 && out_enc == QuantEncoding::Bf16 {
        // Exact-ABI Qwen 4 64-split QSA deterministic ascending-split warp-shuffle reduction +
        // sigmoid output gate (`(part_m, part_l, part_o, gate, attn_out, rows, num_q_heads)`).
        let params = [
            ptr_param("float", "part_m", ArgRole::ActivationIn, true, pdl_enabled),
            ptr_param("float", "part_l", ArgRole::ActivationIn, true, pdl_enabled),
            ptr_param("float", "part_o", ArgRole::ActivationIn, true, pdl_enabled),
            ptr_param(
                "__nv_bfloat16",
                "gate",
                ArgRole::ActivationIn,
                true,
                pdl_enabled,
            ),
            ptr_param(
                "__nv_bfloat16",
                "attn_out",
                ArgRole::Output,
                false,
                pdl_enabled,
            ),
            "int rows".to_owned(),
            "int num_q_heads".to_owned(),
        ];
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
            cluster_attr(sched, is_sm89),
            launch_bounds_attr(sched),
            params.join(",\n    ")
        );
        if pdl_enabled {
            let _ = writeln!(
                out,
                "    siphon_dsl::pdl_wait();\n    siphon_dsl::pdl_trigger();"
            );
        }
        let _ = writeln!(
            out,
            "    const int r = static_cast<int>(blockIdx.x);\n\
             const int qh = static_cast<int>(blockIdx.y);\n\
             const int dtile = static_cast<int>(blockIdx.z);\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             if (r >= rows || qh >= num_q_heads || dtile >= 8 || tid >= 32) return;\n\
             \n\
             const float flt_max = __int_as_float(0x7f7fffff);\n\
             const uint64_t head_idx = static_cast<uint64_t>(r) * num_q_heads + qh;\n\
             const uint64_t ml_base = head_idx * 64;\n\
             const float m0 = part_m[ml_base + tid];\n\
             const float l0 = part_l[ml_base + tid];\n\
             const float m1 = part_m[ml_base + 32 + tid];\n\
             const float l1 = part_l[ml_base + 32 + tid];\n\
             const bool a0 = l0 > 0.0f;\n\
             const bool a1 = l1 > 0.0f;\n\
             const uint32_t mask0 = __ballot_sync(0xffffffffu, a0);\n\
             const uint32_t mask1 = __ballot_sync(0xffffffffu, a1);\n\
             \n\
             const float m_all = fmaxf(siphon_dsl::warp_reduce_max(a0 ? m0 : -flt_max),\n\
                                       siphon_dsl::warp_reduce_max(a1 ? m1 : -flt_max));\n\
             const float w0 = a0 ? exp2f(m0 - m_all) : 0.0f;\n\
             const float w1 = a1 ? exp2f(m1 - m_all) : 0.0f;\n\
             const float l_all = siphon_dsl::warp_reduce_sum(l0 * w0) + siphon_dsl::warp_reduce_sum(l1 * w1);\n\
             const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;\n\
             \n\
             const int d = dtile * 32 + tid;\n\
             const float* po = part_o + ml_base * 256 + d;\n\
             float o_all = 0.0f;\n\
             if (mask0 == 0xffffffffu && mask1 == 0xffffffffu) {{\n\
             #pragma unroll\n\
                 for (int s = 0; s < 32; s += 8) {{\n\
                     const float v0 = po[(s + 0) * 256];\n\
                     const float v1 = po[(s + 1) * 256];\n\
                     const float v2 = po[(s + 2) * 256];\n\
                     const float v3 = po[(s + 3) * 256];\n\
                     const float v4 = po[(s + 4) * 256];\n\
                     const float v5 = po[(s + 5) * 256];\n\
                     const float v6 = po[(s + 6) * 256];\n\
                     const float v7 = po[(s + 7) * 256];\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 0), v0, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 1), v1, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 2), v2, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 3), v3, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 4), v4, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 5), v5, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 6), v6, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 7), v7, o_all);\n\
                 }}\n\
             #pragma unroll\n\
                 for (int s = 0; s < 32; s += 8) {{\n\
                     const float v0 = po[(32 + s + 0) * 256];\n\
                     const float v1 = po[(32 + s + 1) * 256];\n\
                     const float v2 = po[(32 + s + 2) * 256];\n\
                     const float v3 = po[(32 + s + 3) * 256];\n\
                     const float v4 = po[(32 + s + 4) * 256];\n\
                     const float v5 = po[(32 + s + 5) * 256];\n\
                     const float v6 = po[(32 + s + 6) * 256];\n\
                     const float v7 = po[(32 + s + 7) * 256];\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 0), v0, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 1), v1, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 2), v2, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 3), v3, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 4), v4, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 5), v5, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 6), v6, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 7), v7, o_all);\n\
                 }}\n\
             }} else if (mask1 == 0u && mask0 == 1u) {{\n\
                 o_all = fmaf(__shfl_sync(0xffffffffu, w0, 0), po[0], 0.0f);\n\
             }} else {{\n\
                 uint32_t m_lo = mask0;\n\
                 while (m_lo != 0u) {{\n\
                     const int s = __ffs(static_cast<int>(m_lo)) - 1;\n\
                     m_lo &= m_lo - 1u;\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s), po[s * 256], o_all);\n\
                 }}\n\
                 uint32_t m_hi = mask1;\n\
                 while (m_hi != 0u) {{\n\
                     const int s = __ffs(static_cast<int>(m_hi)) - 1;\n\
                     m_hi &= m_hi - 1u;\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s), po[(32 + s) * 256], o_all);\n\
                 }}\n\
             }}\n\
             \n\
             const uint64_t q_off = head_idx * 256 + d;\n\
             attn_out[q_off] =\n\
                 siphon_dsl::f32_to_bf16((o_all * inv_l) * siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(gate[q_off])));\n\
             }}"
        );
        return [1, num_q_heads as u32, 8];
    }
    let params = [
        ptr_param("float", "out_partial", ArgRole::Scratch, true, pdl_enabled),
        ptr_param("float", "lse_partial", ArgRole::Scratch, true, pdl_enabled),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
        "int num_splits".to_owned(),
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
        "    constexpr int kHeadDim = {head_dim};\n\
         constexpr int kNumQHeads = {num_q_heads};\n\
         constexpr int kMaxSplits = {split_kv};\n\
         const int q_head = static_cast<int>(blockIdx.x);\n\
         if (q_head >= kNumQHeads) return;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int splits = (num_splits > 0) ? num_splits : kMaxSplits;"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }
    let _ = writeln!(
        out,
        "    __shared__ float w_smem[64];\n\
         __shared__ float s_inv_sum;\n\
         __shared__ float s_m_max;\n\
         if (tid == 0) {{\n\
             float m_max = -1.0e30f;\n\
             for (int s = 0; s < splits; ++s) {{\n\
                 m_max = fmaxf(m_max, lse_partial[s * kNumQHeads + q_head]);\n\
             }}\n\
             float sum_exp = 0.0f;\n\
             for (int s = 0; s < splits; ++s) {{\n\
                 const float w = __expf(lse_partial[s * kNumQHeads + q_head] - m_max);\n\
                 if (s < 64) w_smem[s] = w;\n\
                 sum_exp += w;\n\
             }}\n\
             const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;\n\
             if (splits <= 64) {{\n\
                 for (int s = 0; s < splits; ++s) w_smem[s] *= inv_sum;\n\
             }}\n\
             s_inv_sum = inv_sum;\n\
             s_m_max = m_max;\n\
         }}\n\
         __syncthreads();\n\
         const float inv_sum = s_inv_sum;\n\
         const float m_max = s_m_max;\n\
         for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
             float val = 0.0f;\n\
             if (splits <= 64) {{\n\
                 for (int s = 0; s < splits; ++s) {{\n\
                     val = fmaf(w_smem[s], out_partial[(s * kNumQHeads + q_head) * kHeadDim + d], val);\n\
                 }}\n\
             }} else {{\n\
                 for (int s = 0; s < splits; ++s) {{\n\
                     const float w = __expf(lse_partial[s * kNumQHeads + q_head] - m_max) * inv_sum;\n\
                     val = fmaf(w, out_partial[(s * kNumQHeads + q_head) * kHeadDim + d], val);\n\
                 }}\n\
             }}\n\
             const int out_idx = q_head * kHeadDim + d;"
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
        default_out_enc: req.quantize_out.unwrap_or(out_enc),
        indent: "        ",
    };
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}");
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [num_q_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Emits FlashAttention-2 Tensor Core m16n8k16 tiled prefill and fallback CUDA kernels."
)]
pub(super) fn emit_attention_prefill(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    causal: bool,
    save_lse: bool,
    out_enc: Option<QuantEncoding>,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let threads = sched.block_threads as usize;
    let num_warps = (threads / 32).max(1);
    let use_fa2_reg =
        (head_dim == 64 || head_dim == 128) && threads >= 128 && threads.is_multiple_of(32);
    let use_flash = head_dim.is_multiple_of(16)
        && head_dim <= 256
        && threads >= 128
        && threads.is_multiple_of(32);

    let effective_out_enc = out_enc.or(req.quantize_out).unwrap_or(QuantEncoding::F32);
    let out_ty = effective_out_enc.cuda_storage_type();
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
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if save_lse {
        params.push(ptr_param(
            "float",
            "lse",
            ArgRole::Output,
            false,
            pdl_enabled,
        ));
    }
    params.push("int seq_q".to_owned());
    params.push("int seq_kv".to_owned());
    params.push("int q_offset".to_owned());
    params.push("float inv_sqrt_d".to_owned());
    params.push("int pdl_active".to_owned());
    let fa2_lb_attr = if use_fa2_reg
        && threads >= 256
        && head_dim == 128
        && sched.occupancy.min_blocks_per_sm >= 2
    {
        format!("__launch_bounds__({threads}, 1)")
    } else {
        launch_bounds_attr(sched)
    };
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        fa2_lb_attr,
        params.join(",\n    ")
    );

    let softcap_stmt = if let Some(cap) = logit_softcap {
        format!("qk = {cap:?}f * tanhf(qk / {cap:?}f);")
    } else {
        String::new()
    };

    if use_fa2_reg {
        let active_warps: usize = if threads >= 256 { 8 } else { 4 };
        let br: usize = active_warps * 16;
        let bc: usize = 64;
        let smem_bytes = (br + 2 * bc) * head_dim * 2;
        let use_dyn_smem = smem_bytes > 49_152;
        let chunks_d = head_dim / 8;
        let d_tiles = head_dim / 8;
        let causal_lit = if causal { "true" } else { "false" };
        let kv_block_end_expr = if causal {
            "((q_offset + ((q0 + kBr < seq_q) ? (q0 + kBr) : seq_q) < seq_kv) ? (q_offset + ((q0 + kBr < seq_q) ? (q0 + kBr) : seq_q)) : seq_kv)"
        } else {
            "seq_kv"
        };
        let kv_block_start_expr = if let Some(win) = sliding_window {
            format!("(((q_offset + q0 + 1) > {win}) ? (q_offset + q0 + 1 - {win}) : 0)")
        } else {
            "0".to_owned()
        };
        let valid_cond_expr = match (causal, sliding_window) {
            (true, Some(win)) => format!(
                "(qp < seq_q) && (kv_pos < seq_kv) && (kv_pos <= q_offset + qp) && (kv_pos + {win} > q_offset + qp)"
            ),
            (true, None) => {
                "(qp < seq_q) && (kv_pos < seq_kv) && (kv_pos <= q_offset + qp)".to_owned()
            }
            (false, Some(win)) => {
                format!("(qp < seq_q) && (kv_pos < seq_kv) && (kv_pos + {win} > seq_kv)")
            }
            (false, None) => "(qp < seq_q) && (kv_pos < seq_kv)".to_owned(),
        };
        let softcap_log2_stmt = if let Some(cap) = logit_softcap {
            format!("s = ({cap:?}f * tanhf((s * inv_sqrt_d) / {cap:?}f)) * kLog2E;")
        } else {
            "s = s * scale_log2;".to_owned()
        };
        let mask_check_expr = match (causal, sliding_window) {
            (true, Some(win)) => format!(
                "(kv0 + kBc > kv_block_end) || (kv0 + kBc > q_offset + q0 + warp_q0) || (kv0 < q_offset + q0 + warp_q0 + 16 - {win})"
            ),
            (true, None) => {
                "(kv0 + kBc > kv_block_end) || (kv0 + kBc > q_offset + q0 + warp_q0)".to_owned()
            }
            (false, Some(win)) => format!("(kv0 + kBc > kv_block_end) || (kv0 + {win} <= seq_kv)"),
            (false, None) => "(kv0 + kBc > kv_block_end)".to_owned(),
        };

        let softmax_block = if let Some(cap) = logit_softcap {
            format!(
                "                     const bool need_mask = {mask_check_expr};\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                         float m_tile = -1.0e30f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 8; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 float s = s_acc[ni][ri * 2 + ci];\n\
                                 if (need_mask) {{\n\
                                     const int kv_pos = kv0 + ni * 8 + col_in_tile0 + ci;\n\
                                     const bool valid = {valid_cond_expr};\n\
                                     s = valid ? (({cap:?}f * tanhf((s * inv_sqrt_d) / {cap:?}f)) * kLog2E) : -1.0e30f;\n\
                                 }} else {{\n\
                                     s = ({cap:?}f * tanhf((s * inv_sqrt_d) / {cap:?}f)) * kLog2E;\n\
                                 }}\n\
                                 s_acc[ni][ri * 2 + ci] = s;\n\
                                 m_tile = fmaxf(m_tile, s);\n\
                             }}\n\
                         }}\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));\n\
                         const bool has_valid = (m_tile > -1.0e29f);\n\
                         const float m_new = has_valid ? fmaxf(m_row[ri], m_tile) : m_row[ri];\n\
                         const float alpha = (has_valid && l_row[ri] > 0.0f) ? siphon_dsl::ex2_approx_ftz(m_row[ri] - m_new) : 1.0f;\n\
                         if (has_valid) {{\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 o_acc[dt][ri * 2] *= alpha;\n\
                                 o_acc[dt][ri * 2 + 1] *= alpha;\n\
                             }}\n\
                         }}\n\
                         const float m_sub = has_valid ? m_new : 0.0f;\n\
                         float l_tile = 0.0f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 8; ++ni) {{\n\
                             const float p0 = siphon_dsl::ex2_approx_ftz(s_acc[ni][ri * 2] - m_sub);\n\
                             const float p1 = siphon_dsl::ex2_approx_ftz(s_acc[ni][ri * 2 + 1] - m_sub);\n\
                             s_acc[ni][ri * 2] = p0;\n\
                             s_acc[ni][ri * 2 + 1] = p1;\n\
                             l_tile += p0 + p1;\n\
                         }}\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 2);\n\
                         if (has_valid) {{\n\
                             l_row[ri] = l_row[ri] * alpha + l_tile;\n\
                             m_row[ri] = m_new;\n\
                         }}\n\
                     }}"
            )
        } else {
            format!(
                "                     const bool need_mask = {mask_check_expr};\n\
                     // Branchless sm_89 softmax: fuse scale_log2 + -m_new into 1 FFMA + 1 MUFU.EX2 (0 branches on ex2).\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         float m_tile = -1.0e30f;\n\
                         if (need_mask) {{\n\
                             const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                             #pragma unroll\n\
                             for (int ni = 0; ni < 8; ++ni) {{\n\
                                 #pragma unroll\n\
                                 for (int ci = 0; ci < 2; ++ci) {{\n\
                                     const int kv_pos = kv0 + ni * 8 + col_in_tile0 + ci;\n\
                                     const bool valid = {valid_cond_expr};\n\
                                     const float s = valid ? s_acc[ni][ri * 2 + ci] : -1.0e30f;\n\
                                     s_acc[ni][ri * 2 + ci] = s;\n\
                                     m_tile = fmaxf(m_tile, s);\n\
                                 }}\n\
                             }}\n\
                         }} else {{\n\
                             #pragma unroll\n\
                             for (int ni = 0; ni < 8; ++ni) {{\n\
                                 m_tile = fmaxf(m_tile, fmaxf(s_acc[ni][ri * 2], s_acc[ni][ri * 2 + 1]));\n\
                             }}\n\
                         }}\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));\n\
                         const bool has_valid = (m_tile > -1.0e29f);\n\
                         const float m_new = has_valid ? fmaxf(m_row[ri], m_tile) : m_row[ri];\n\
                         const float alpha = (has_valid && l_row[ri] > 0.0f) ? siphon_dsl::ex2_approx_ftz((m_row[ri] - m_new) * scale_log2) : 1.0f;\n\
                         if (has_valid) {{\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 o_acc[dt][ri * 2] *= alpha;\n\
                                 o_acc[dt][ri * 2 + 1] *= alpha;\n\
                             }}\n\
                         }}\n\
                         const float m_new_scaled = has_valid ? (-m_new * scale_log2) : 0.0f;\n\
                         float l_tile = 0.0f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 8; ++ni) {{\n\
                             const float p0 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ri * 2],     scale_log2, m_new_scaled));\n\
                             const float p1 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ri * 2 + 1], scale_log2, m_new_scaled));\n\
                             s_acc[ni][ri * 2] = p0;\n\
                             s_acc[ni][ri * 2 + 1] = p1;\n\
                             l_tile += p0 + p1;\n\
                         }}\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 2);\n\
                         if (has_valid) {{\n\
                             l_row[ri] = l_row[ri] * alpha + l_tile;\n\
                             m_row[ri] = m_new;\n\
                         }}\n\
                     }}"
            )
        };
        let _ = softcap_log2_stmt;
        let smem_decl = if use_dyn_smem {
            "extern __shared__ __align__(128) uint16_t dyn_smem[];\n\
             uint16_t* q_smem = dyn_smem;\n\
             uint16_t* k_smem = q_smem + kBr * kHeadDim;\n\
             uint16_t* v_smem = k_smem + kBc * kHeadDim;"
        } else {
            "__shared__ alignas(128) uint16_t q_smem[kBr * kHeadDim];\n\
             __shared__ alignas(128) uint16_t k_smem[kBc * kHeadDim];\n\
             __shared__ alignas(128) uint16_t v_smem[kBc * kHeadDim];"
        };
        let _ = writeln!(
            out,
            "    // Register-resident FlashAttention-2 Tensor Core (Br={br}, Bc={bc}, {active_warps} warps, ldmatrix.x4/.trans, overlapped cp.async16, smem={smem_bytes}B).\n\
             // Zero s_smem / p_smem / o_smem / V^T transpose; LPT causal wave order; dispatch grid: [kNumQHeads, ceil(seq_q / {br}), batch].\n\
             constexpr bool kCausal = {causal_lit};\n\
             constexpr int kHeadDim = {head_dim};\n\
             constexpr int kChunksD = {chunks_d};\n\
             constexpr int kDTiles = {d_tiles};\n\
             constexpr int kNumQHeads = {num_q_heads};\n\
             constexpr int kNumKvHeads = {num_kv_heads};\n\
             constexpr int kGqaRatio = kNumQHeads / kNumKvHeads;\n\
             constexpr int kBr = {br};\n\
             constexpr int kBc = {bc};\n\
             constexpr int kActiveWarps = {active_warps};\n\
             constexpr int kBlockThreads = {threads};\n\
             constexpr float kLog2E = 1.4426950408889634f;\n\
             const int q_head = static_cast<int>(blockIdx.x);\n\
             const int q_blk = kCausal ? (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y)) : static_cast<int>(blockIdx.y);\n\
             const int q0 = q_blk * kBr;\n\
             const int batch_idx = static_cast<int>(blockIdx.z);\n\
             if (q_head >= kNumQHeads || q0 >= seq_q) return;\n\
             const size_t q_batch_off = static_cast<size_t>(batch_idx) * static_cast<size_t>(seq_q) * kNumQHeads * kHeadDim;\n\
             const size_t kv_batch_off = static_cast<size_t>(batch_idx) * static_cast<size_t>(seq_kv) * kNumKvHeads * kHeadDim;\n\
             const int kv_head = q_head / kGqaRatio;\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             const int warp_q0 = warp * 16;\n\
             const float scale_log2 = inv_sqrt_d * kLog2E;\n\
             (void)scale_log2;"
        );
        if pdl_enabled {
            let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
        } else {
            let _ = writeln!(out, "    (void)pdl_active;");
        }
        let _ = writeln!(
            out,
            "    {smem_decl}\n\
             const uint32_t q_base = siphon_dsl::smem_addr(q_smem);\n\
             const uint32_t k_base = siphon_dsl::smem_addr(k_smem);\n\
             const uint32_t v_base = siphon_dsl::smem_addr(v_smem);\n\
             auto pack_bf16x2 = [](float a, float b) -> uint32_t {{\n\
                 const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);\n\
                 return *reinterpret_cast<const uint32_t*>(&p);\n\
             }};\n\
             auto load_q = [&]() {{\n\
                 constexpr int kTotalVecs = (kBr * kHeadDim) / 8;\n\
                 #pragma unroll\n\
                 for (int v = tid; v < kTotalVecs; v += kBlockThreads) {{\n\
                     const int r = v / kChunksD;\n\
                     const int d8 = v % kChunksD;\n\
                     const int sd8 = d8 ^ (r & 7);\n\
                     const int qp = q0 + r;\n\
                     uint16_t* dst = &q_smem[(r * kChunksD + sd8) * 8];\n\
                     if (qp < seq_q) {{\n\
                         const uint16_t* src = reinterpret_cast<const uint16_t*>(q) + q_batch_off + (static_cast<size_t>(qp) * kNumQHeads + q_head) * kHeadDim + d8 * 8;\n\
                         siphon_dsl::cp_async16_cg_smem(q_base + static_cast<uint32_t>((r * kChunksD + sd8) * 16), src);\n\
                     }} else {{\n\
                         *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);\n\
                     }}\n\
                 }}\n\
                 siphon_dsl::cp_async_commit();\n\
             }};\n\
             const int kv_block_start = {kv_block_start_expr};\n\
             const int kv_block_end = {kv_block_end_expr};\n\
             auto issue_kv = [&](uint16_t* smem_dst, uint32_t smem_base, const __nv_bfloat16* gmem_ptr, int kv0) {{\n\
                 constexpr int kTotalVecs = (kBc * kHeadDim) / 8;\n\
                 const bool full_kv = (kv0 + kBc <= kv_block_end);\n\
                 if (full_kv) {{\n\
                     #pragma unroll\n\
                     for (int v = tid; v < kTotalVecs; v += kBlockThreads) {{\n\
                         const int r = v / kChunksD;\n\
                         const int d8 = v % kChunksD;\n\
                         const int sd8 = d8 ^ (r & 7);\n\
                         const uint16_t* src = reinterpret_cast<const uint16_t*>(gmem_ptr) + kv_batch_off + (static_cast<size_t>(kv0 + r) * kNumKvHeads + kv_head) * kHeadDim + d8 * 8;\n\
                         siphon_dsl::cp_async16_cg_smem(smem_base + static_cast<uint32_t>((r * kChunksD + sd8) * 16), src);\n\
                     }}\n\
                 }} else {{\n\
                     #pragma unroll\n\
                     for (int v = tid; v < kTotalVecs; v += kBlockThreads) {{\n\
                         const int r = v / kChunksD;\n\
                         const int d8 = v % kChunksD;\n\
                         const int sd8 = d8 ^ (r & 7);\n\
                         if (kv0 + r < kv_block_end) {{\n\
                             const uint16_t* src = reinterpret_cast<const uint16_t*>(gmem_ptr) + kv_batch_off + (static_cast<size_t>(kv0 + r) * kNumKvHeads + kv_head) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(smem_base + static_cast<uint32_t>((r * kChunksD + sd8) * 16), src);\n\
                         }} else {{\n\
                             *reinterpret_cast<uint4*>(&smem_dst[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 siphon_dsl::cp_async_commit();\n\
             }};\n\
             load_q();\n\
             if (kv_block_start < kv_block_end) {{\n\
                 issue_kv(k_smem, k_base, k, kv_block_start);\n\
             }}\n\
             float o_acc[kDTiles][4];\n\
             #pragma unroll\n\
             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                 o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;\n\
             }}\n\
             float m_row[2] = {{-1.0e30f, -1.0e30f}};\n\
             float l_row[2] = {{0.0f, 0.0f}};\n\
             const int qr_lane = warp_q0 + (lane & 15);\n\
             const int qd8_lane = lane >> 4;\n\
             const int kr_lane4 = ((lane >> 4) * 8) + (lane & 7);\n\
             const int kd8_lane = (lane >> 3) & 1;\n\
             const int vr_lane = lane & 15;\n\
             const int vd8_lane = lane >> 4;\n\
             const int row_in_warp0 = lane >> 2;\n\
             const int col_in_tile0 = (lane & 3) * 2;\n\
             const uint32_t q_ld_base = q_base + static_cast<uint32_t>((qr_lane * kChunksD + (qd8_lane ^ (qr_lane & 7))) * 16);\n\
             uint32_t k_ld_base[4];\n\
             #pragma unroll\n\
             for (int bi = 0; bi < 4; ++bi) {{\n\
                 const int kr = bi * 16 + kr_lane4;\n\
                 k_ld_base[bi] = k_base + static_cast<uint32_t>((kr * kChunksD + (kd8_lane ^ (kr & 7))) * 16);\n\
             }}\n\
             uint32_t v_ld_base[kDTiles / 2];\n\
             #pragma unroll\n\
             for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                 const int d8 = dbi * 2 + vd8_lane;\n\
                 v_ld_base[dbi] = v_base + static_cast<uint32_t>((vr_lane * kChunksD + (d8 ^ (vr_lane & 7))) * 16);\n\
             }}\n\
             for (int kv0 = kv_block_start; kv0 < kv_block_end; kv0 += kBc) {{\n\
                 siphon_dsl::cp_async_wait<0>();\n\
                 __syncthreads();\n\
                 // Overlap V[kv0] cp.async load with S = Q @ K[kv0]^T + register softmax.\n\
                 issue_kv(v_smem, v_base, v, kv0);\n\
                 uint32_t p_frag[4][4];\n\
                 if (warp < kActiveWarps) {{\n\
                     float s_acc[8][4];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < 8; ++ni) {{\n\
                         s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < kHeadDim / 16; ++ks) {{\n\
                         const uint32_t k_xor = static_cast<uint32_t>((ks & 3) * 32) + static_cast<uint32_t>((ks >> 2) * 128);\n\
                         uint32_t qa[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(qa, (q_ld_base + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                         #pragma unroll\n\
                         for (int bi = 0; bi < 4; ++bi) {{\n\
                             uint32_t kb4[4];\n\
                             siphon_dsl::ldmatrix_x4_smem(kb4, (k_ld_base[bi] + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2],     qa[0], qa[1], qa[2], qa[3], kb4[0], kb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2 + 1], qa[0], qa[1], qa[2], qa[3], kb4[2], kb4[3]);\n\
                         }}\n\
                         (void)k_xor;\n\
                     }}\n\
{softmax_block}\n\
                     #pragma unroll\n\
                     for (int kp = 0; kp < 4; ++kp) {{\n\
                         p_frag[kp][0] = pack_bf16x2(s_acc[kp * 2][0], s_acc[kp * 2][1]);\n\
                         p_frag[kp][1] = pack_bf16x2(s_acc[kp * 2][2], s_acc[kp * 2][3]);\n\
                         p_frag[kp][2] = pack_bf16x2(s_acc[kp * 2 + 1][0], s_acc[kp * 2 + 1][1]);\n\
                         p_frag[kp][3] = pack_bf16x2(s_acc[kp * 2 + 1][2], s_acc[kp * 2 + 1][3]);\n\
                     }}\n\
                 }}\n\
                 siphon_dsl::cp_async_wait<0>();\n\
                 __syncthreads();\n\
                 // Overlap next K[kv0 + kBc] cp.async load with O += P @ V[kv0].\n\
                 if (kv0 + kBc < kv_block_end) {{\n\
                     issue_kv(k_smem, k_base, k, kv0 + kBc);\n\
                 }}\n\
                 if (warp < kActiveWarps) {{\n\
                     #pragma unroll\n\
                     for (int kp = 0; kp < 4; ++kp) {{\n\
                         const uint32_t v_row_off = static_cast<uint32_t>(kp * 16 * kHeadDim * 2);\n\
                         #pragma unroll\n\
                         for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                             uint32_t vb4[4];\n\
                             siphon_dsl::ldmatrix_x4_trans_smem(vb4, v_ld_base[dbi] + v_row_off);\n\
                             siphon_dsl::mma_bf16_m16n8k16(o_acc[dbi * 2],     p_frag[kp][0], p_frag[kp][1], p_frag[kp][2], p_frag[kp][3], vb4[0], vb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(o_acc[dbi * 2 + 1], p_frag[kp][0], p_frag[kp][1], p_frag[kp][2], p_frag[kp][3], vb4[2], vb4[3]);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
             if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int ri = 0; ri < 2; ++ri) {{\n\
                     const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                     if (qp >= seq_q) continue;\n\
                     const float inv_l = (l_row[ri] > 0.0f) ? (1.0f / l_row[ri]) : 0.0f;\n\
                     const size_t row_off = q_batch_off + (static_cast<size_t>(qp) * kNumQHeads + q_head) * kHeadDim;"
        );
        let fast_bf16_out = effective_out_enc == QuantEncoding::Bf16
            && (program.epilogue.is_empty()
                || (program.epilogue.len() == 1 && req.quantize_out == Some(QuantEncoding::Bf16)));
        let fast_half_out = effective_out_enc == QuantEncoding::F16
            && (program.epilogue.is_empty()
                || (program.epilogue.len() == 1 && req.quantize_out == Some(QuantEncoding::F16)));
        let fast_f32_out = effective_out_enc == QuantEncoding::F32 && program.epilogue.is_empty();
        if fast_bf16_out {
            let _ = writeln!(
                out,
                "                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         *reinterpret_cast<__nv_bfloat162*>(&out[row_off + d0]) = __floats2bfloat162_rn(\n\
                             o_acc[dt][ri * 2] * inv_l, o_acc[dt][ri * 2 + 1] * inv_l);\n\
                     }}"
            );
        } else if fast_half_out {
            let _ = writeln!(
                out,
                "                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         *reinterpret_cast<__half2*>(&out[row_off + d0]) = __floats2half2_rn(\n\
                             o_acc[dt][ri * 2] * inv_l, o_acc[dt][ri * 2 + 1] * inv_l);\n\
                     }}"
            );
        } else if fast_f32_out {
            let _ = writeln!(
                out,
                "                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         *reinterpret_cast<float2*>(&out[row_off + d0]) = make_float2(\n\
                             o_acc[dt][ri * 2] * inv_l, o_acc[dt][ri * 2 + 1] * inv_l);\n\
                     }}"
            );
        } else {
            let _ = writeln!(
                out,
                "                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         #pragma unroll\n\
                         for (int ci = 0; ci < 2; ++ci) {{\n\
                             float val = o_acc[dt][ri * 2 + ci] * inv_l;\n\
                             const size_t out_idx = row_off + d0 + ci;"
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
                default_out_enc: effective_out_enc,
                indent: "                            ",
            };
            out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "                        }}\n                    }}");
        }
        let lse_store_fa2 = if save_lse {
            if logit_softcap.is_some() {
                "                     if (lse != nullptr && (lane & 3) == 0) {\n\
                         const float lse_v = (l_row[ri] > 0.0f) ? ((m_row[ri] + log2f(l_row[ri])) * 0.6931471805599453f) : -1.0e30f;\n\
                         lse[(static_cast<size_t>(batch_idx) * kNumQHeads + q_head) * seq_q + qp] = lse_v;\n\
                     }\n"
            } else {
                "                     if (lse != nullptr && (lane & 3) == 0) {\n\
                         const float lse_v = (l_row[ri] > 0.0f) ? (m_row[ri] * inv_sqrt_d + logf(l_row[ri])) : -1.0e30f;\n\
                         lse[(static_cast<size_t>(batch_idx) * kNumQHeads + q_head) * seq_q + qp] = lse_v;\n\
                     }\n"
            }
        } else {
            ""
        };
        let _ = writeln!(out, "{lse_store_fa2}                }}\n            }}");
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        return [
            num_q_heads as u32,
            sched.tile_m.div_ceil(br as u32).max(1),
            1,
        ];
    }

    if use_flash {
        let br: usize = 16;
        let bc: usize = 32;
        let pad_d = head_dim + 8;
        let bc_tiles = bc / 8;
        let d_tiles = head_dim / 8;
        let kv_block_end_expr = if causal {
            "((q_offset + ((q0 + kBr < seq_q) ? (q0 + kBr) : seq_q) < seq_kv) ? (q_offset + ((q0 + kBr < seq_q) ? (q0 + kBr) : seq_q)) : seq_kv)"
        } else {
            "seq_kv"
        };
        let kv_block_start_expr = if let Some(win) = sliding_window {
            format!("(((q_offset + q0 + 1) > {win}) ? (q_offset + q0 + 1 - {win}) : 0)")
        } else {
            "0".to_owned()
        };
        let valid_cond = match (causal, sliding_window) {
            (true, Some(win)) => format!(
                "(q_pos < seq_q) && (kv_pos < seq_kv) && (kv_pos <= q_offset + q_pos) && (kv_pos + {win} > q_offset + q_pos)"
            ),
            (true, None) => {
                "(q_pos < seq_q) && (kv_pos < seq_kv) && (kv_pos <= q_offset + q_pos)".to_owned()
            }
            (false, Some(win)) => {
                format!("(q_pos < seq_q) && (kv_pos < seq_kv) && (kv_pos + {win} > seq_kv)")
            }
            (false, None) => "(q_pos < seq_q) && (kv_pos < seq_kv)".to_owned(),
        };

        let _ = writeln!(
            out,
            "    // FlashAttention-2 Tensor Core (m16n8k16 BF16->FP32) tiled prefill.\n\
             // Dispatch grid: [kNumQHeads, ceil(seq_q / {br}), 1].\n\
             constexpr int kHeadDim = {head_dim};\n\
             constexpr int kPadD = {pad_d};\n\
             constexpr int kNumQHeads = {num_q_heads};\n\
             constexpr int kNumKvHeads = {num_kv_heads};\n\
             constexpr int kGqaRatio = kNumQHeads / kNumKvHeads;\n\
             constexpr int kBr = {br};\n\
             constexpr int kBc = {bc};\n\
             constexpr int kNumWarps = {num_warps};\n\
             constexpr int kBcTiles = {bc_tiles};\n\
             constexpr int kDTiles = {d_tiles};\n\
             const int q_head = static_cast<int>(blockIdx.x);\n\
             const int q0 = static_cast<int>(blockIdx.y) * kBr;\n\
             const int batch_idx = static_cast<int>(blockIdx.z);\n\
             if (q_head >= kNumQHeads || q0 >= seq_q) return;\n\
             const size_t q_batch_off = static_cast<size_t>(batch_idx) * static_cast<size_t>(seq_q) * kNumQHeads * kHeadDim;\n\
             const size_t kv_batch_off = static_cast<size_t>(batch_idx) * static_cast<size_t>(seq_kv) * kNumKvHeads * kHeadDim;\n\
             const int kv_head = q_head / kGqaRatio;\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;"
        );
        if pdl_enabled {
            let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
        } else {
            let _ = writeln!(out, "    (void)pdl_active;");
        }
        let _ = writeln!(
            out,
            "    __shared__ alignas(16) uint16_t q_smem[kBr * kPadD];\n\
             __shared__ alignas(16) uint16_t k_smem[kBc * kPadD];\n\
             __shared__ alignas(16) uint16_t vt_smem[kHeadDim * (kBc + 8)];\n\
             __shared__ float s_smem[kBr * kBc];\n\
             __shared__ alignas(16) uint16_t p_smem[kBr * (kBc + 8)];\n\
             __shared__ float o_smem[kBr * kHeadDim];\n\
             __shared__ float m_smem[kBr];\n\
             __shared__ float l_smem[kBr];\n\
             __shared__ float alpha_smem[kBr];\n\
             for (int idx = tid; idx < kBr * kHeadDim; idx += static_cast<int>(blockDim.x)) {{\n\
                 const int r = idx / kHeadDim;\n\
                 const int d = idx - r * kHeadDim;\n\
                 const int qp = q0 + r;\n\
                 q_smem[r * kPadD + d] = (qp < seq_q)\n\
                     ? reinterpret_cast<const uint16_t*>(q)[(static_cast<size_t>(qp) * kNumQHeads + q_head) * kHeadDim + d] : 0u;\n\
                 o_smem[idx] = 0.0f;\n\
             }}\n\
             if (tid < kBr) {{ m_smem[tid] = -1.0e30f; l_smem[tid] = 0.0f; alpha_smem[tid] = 1.0f; }}\n\
             __syncthreads();\n\
             const int kv_block_start = {kv_block_start_expr};\n\
             const int kv_block_end = {kv_block_end_expr};\n\
             for (int kv0 = kv_block_start; kv0 < kv_block_end; kv0 += kBc) {{\n\
                 // Stage K [kBc, kHeadDim] and transposed V^T [kHeadDim, kBc].\n\
                 for (int idx = tid; idx < kBc * kHeadDim; idx += static_cast<int>(blockDim.x)) {{\n\
                     const int c = idx / kHeadDim;\n\
                     const int d = idx - c * kHeadDim;\n\
                     const int kp = kv0 + c;\n\
                     const size_t kv_off = (static_cast<size_t>(kp) * kNumKvHeads + kv_head) * kHeadDim + d;\n\
                     k_smem[c * kPadD + d] = (kp < kv_block_end) ? reinterpret_cast<const uint16_t*>(k)[kv_off] : 0u;\n\
                     vt_smem[d * (kBc + 8) + c] = (kp < kv_block_end) ? reinterpret_cast<const uint16_t*>(v)[kv_off] : 0u;\n\
                 }}\n\
                 __syncthreads();\n\
                 // S = Q @ K^T via mma.sync.aligned.m16n8k16 (4 warps cover 4x8=32 columns).\n\
                 for (int nt = warp; nt < kBcTiles; nt += kNumWarps) {{\n\
                     float acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
                     const int r0 = lane >> 2;\n\
                     const int r1 = r0 + 8;\n\
                     const int n_row = nt * 8 + (lane >> 2);\n\
                     #pragma unroll\n\
                     for (int kk = 0; kk < kHeadDim; kk += 16) {{\n\
                         const int c0 = kk + (lane & 3) * 2;\n\
                         const int c1 = c0 + 8;\n\
                         const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&q_smem[r0 * kPadD + c0]);\n\
                         const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&q_smem[r1 * kPadD + c0]);\n\
                         const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&q_smem[r0 * kPadD + c1]);\n\
                         const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&q_smem[r1 * kPadD + c1]);\n\
                         const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&k_smem[n_row * kPadD + c0]);\n\
                         const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&k_smem[n_row * kPadD + c1]);\n\
                         siphon_dsl::mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);\n\
                     }}\n\
                     const int c_base = nt * 8 + (lane & 3) * 2;\n\
                     s_smem[r0 * kBc + c_base] = acc[0];\n\
                     s_smem[r0 * kBc + c_base + 1] = acc[1];\n\
                     s_smem[r1 * kBc + c_base] = acc[2];\n\
                     s_smem[r1 * kBc + c_base + 1] = acc[3];\n\
                 }}\n\
                 __syncthreads();\n\
                 // Online softmax over Bc=32 columns per Q row (1 warp per row).\n\
                 for (int r = warp; r < kBr; r += kNumWarps) {{\n\
                     const int q_pos = q0 + r;\n\
                     const int kv_pos = kv0 + lane;\n\
                     const bool valid = {valid_cond};\n\
                     float qk = valid ? (s_smem[r * kBc + lane] * inv_sqrt_d) : -1.0e30f;\n\
                     {softcap_stmt}\n\
                     if (!valid) qk = -1.0e30f;\n\
                     const float m_tile = siphon_dsl::warp_reduce_max(qk);\n\
                     const float m_old = m_smem[r];\n\
                     const float l_old = l_smem[r];\n\
                     float alpha = 1.0f;\n\
                     float pv = 0.0f;\n\
                     float m_new = m_old;\n\
                     float l_new = l_old;\n\
                     if (m_tile > -1.0e29f) {{\n\
                         m_new = fmaxf(m_old, m_tile);\n\
                         alpha = (l_old > 0.0f) ? __expf(m_old - m_new) : 0.0f;\n\
                         pv = valid ? __expf(qk - m_new) : 0.0f;\n\
                         l_new = l_old * alpha + siphon_dsl::warp_reduce_sum(pv);\n\
                     }}\n\
                     p_smem[r * (kBc + 8) + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(pv));\n\
                     if (lane == 0) {{ m_smem[r] = m_new; l_smem[r] = l_new; alpha_smem[r] = alpha; }}\n\
                 }}\n\
                 __syncthreads();\n\
                 // O = alpha * O + P @ V via mma.sync.aligned.m16n8k16.\n\
                 for (int dt = warp; dt < kDTiles; dt += kNumWarps) {{\n\
                     const int r0 = lane >> 2;\n\
                     const int r1 = r0 + 8;\n\
                     const int d_base = dt * 8 + (lane & 3) * 2;\n\
                     const float al0 = alpha_smem[r0];\n\
                     const float al1 = alpha_smem[r1];\n\
                     float acc[4] = {{\n\
                         o_smem[r0 * kHeadDim + d_base] * al0,\n\
                         o_smem[r0 * kHeadDim + d_base + 1] * al0,\n\
                         o_smem[r1 * kHeadDim + d_base] * al1,\n\
                         o_smem[r1 * kHeadDim + d_base + 1] * al1\n\
                     }};\n\
                     const int d_row = dt * 8 + (lane >> 2);\n\
                     #pragma unroll\n\
                     for (int kk = 0; kk < kBc; kk += 16) {{\n\
                         const int c0 = kk + (lane & 3) * 2;\n\
                         const int c1 = c0 + 8;\n\
                         const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&p_smem[r0 * (kBc + 8) + c0]);\n\
                         const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&p_smem[r1 * (kBc + 8) + c0]);\n\
                         const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&p_smem[r0 * (kBc + 8) + c1]);\n\
                         const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&p_smem[r1 * (kBc + 8) + c1]);\n\
                         const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vt_smem[d_row * (kBc + 8) + c0]);\n\
                         const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&vt_smem[d_row * (kBc + 8) + c1]);\n\
                         siphon_dsl::mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);\n\
                     }}\n\
                     o_smem[r0 * kHeadDim + d_base] = acc[0];\n\
                     o_smem[r0 * kHeadDim + d_base + 1] = acc[1];\n\
                     o_smem[r1 * kHeadDim + d_base] = acc[2];\n\
                     o_smem[r1 * kHeadDim + d_base + 1] = acc[3];\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             for (int idx = tid; idx < kBr * kHeadDim; idx += static_cast<int>(blockDim.x)) {{\n\
                 const int r = idx / kHeadDim;\n\
                 const int d = idx - r * kHeadDim;\n\
                 const int qp = q0 + r;\n\
                 if (qp >= seq_q) continue;\n\
                 const float l_r = l_smem[r];\n\
                 float val = (l_r > 0.0f) ? (o_smem[idx] / l_r) : 0.0f;\n\
                 const size_t out_idx = (static_cast<size_t>(qp) * kNumQHeads + q_head) * kHeadDim + d;"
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
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let lse_store_flash = if save_lse {
            "    if (lse != nullptr && tid < kBr) {\n\
                 const int qp = q0 + tid;\n\
                 if (qp < seq_q) {\n\
                     lse[static_cast<size_t>(q_head) * seq_q + qp] = (l_smem[tid] > 0.0f) ? (m_smem[tid] + logf(l_smem[tid])) : -1.0e30f;\n\
                 }\n\
             }\n"
        } else {
            ""
        };
        let _ = writeln!(out, "    }}\n{lse_store_flash}");
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        return [
            num_q_heads as u32,
            sched.tile_m.div_ceil(br as u32).max(1),
            1,
        ];
    }

    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = {head_dim};\n\
         constexpr int kNumQHeads = {num_q_heads};\n\
         constexpr int kNumKvHeads = {num_kv_heads};\n\
         constexpr int kGqaRatio = kNumQHeads / kNumKvHeads;\n\
         const int q_head = static_cast<int>(blockIdx.x);\n\
         const int q_pos = static_cast<int>(blockIdx.y);\n\
         if (q_head >= kNumQHeads || q_pos >= seq_q) return;\n\
         const int kv_head = q_head / kGqaRatio;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int lane = tid & 31;"
    );
    if save_lse {
        let _ = writeln!(out, "    (void)lse;");
    }
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let kv_max_expr = if causal {
        "((q_offset + q_pos + 1 < seq_kv) ? (q_offset + q_pos + 1) : seq_kv)"
    } else {
        "seq_kv"
    };
    let kv_min_expr = if let Some(win) = sliding_window {
        format!("((kv_max > {win}) ? (kv_max - {win}) : 0)")
    } else {
        "0".to_owned()
    };

    let _ = writeln!(
        out,
        "    extern __shared__ float smem[];\n\
         float* q_smem = smem;\n\
         float* o_smem = q_smem + kHeadDim;\n\
         const size_t q_base = (static_cast<size_t>(q_pos) * kNumQHeads + static_cast<size_t>(q_head)) * kHeadDim;\n\
         for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
             q_smem[d] = __bfloat162float(q[q_base + static_cast<size_t>(d)]);\n\
             o_smem[d] = 0.0f;\n\
         }}\n\
         __syncthreads();\n\
         const int kv_max = {kv_max_expr};\n\
         const int kv_min = {kv_min_expr};\n\
         float m_i = -1.0e30f;\n\
         float l_i = 0.0f;\n\
         for (int kv_pos = kv_min; kv_pos < kv_max; ++kv_pos) {{\n\
             const size_t kv_base = (static_cast<size_t>(kv_pos) * kNumKvHeads + static_cast<size_t>(kv_head)) * kHeadDim;\n\
             float qk = 0.0f;\n\
             for (int d = lane; d < kHeadDim; d += 32) {{\n\
                 qk = fmaf(q_smem[d], __bfloat162float(k[kv_base + static_cast<size_t>(d)]), qk);\n\
             }}\n\
             qk = siphon_dsl::warp_reduce_sum(qk) * inv_sqrt_d;\n\
             {softcap_stmt}\n\
             const float m_new = fmaxf(m_i, qk);\n\
             const float alpha = __expf(m_i - m_new);\n\
             const float p = __expf(qk - m_new);\n\
             l_i = l_i * alpha + p;\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 const float vv = __bfloat162float(v[kv_base + static_cast<size_t>(d)]);\n\
                 o_smem[d] = fmaf(p, vv, o_smem[d] * alpha);\n\
             }}\n\
             m_i = m_new;\n\
         }}\n\
         __syncthreads();\n\
         for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
             const size_t out_idx = q_base + static_cast<size_t>(d);\n\
             float val = (l_i > 0.0f) ? (o_smem[d] / l_i) : 0.0f;"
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
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}");
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [num_q_heads as u32, sched.tile_m, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::MlaDecode fields directly for CUDA codegen."
)]
pub(super) fn emit_mla_decode(
    out: &mut String,
    sym: &str,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    num_q_heads: usize,
    kv_enc: QuantEncoding,
    split_kv: usize,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let kv_ty = kv_enc.cuda_storage_type();
    let threads = sched.block_threads as usize;
    let num_warps = (threads / 32).max(1);
    let elems_r = kv_lora_rank / 32;
    let elems_pe = qk_rope_head_dim / 32;
    let elem_bytes = match kv_enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => 1usize,
        QuantEncoding::Bf16 | QuantEncoding::F16 => 2usize,
        QuantEncoding::F32 => 4usize,
        _ => 0usize,
    };
    let fast_shape = kv_lora_rank.is_multiple_of(32)
        && qk_rope_head_dim.is_multiple_of(32)
        && matches!(elems_r, 4 | 8 | 16)
        && matches!(elems_pe, 2 | 4)
        && threads >= 128
        && threads.is_multiple_of(32)
        && elem_bytes > 0
        && cuda_kv_vec_type(kv_enc, elems_pe).is_some();
    let q_group = if fast_shape {
        [8usize, 4, 2]
            .into_iter()
            .find(|&g| num_q_heads.is_multiple_of(g) && (g == num_warps || g == 2 * num_warps))
            .unwrap_or(1)
    } else {
        1
    };
    let use_fast_grouped = fast_shape && q_group > 1;

    let params = [
        ptr_param(
            "__nv_bfloat16",
            "q_nope",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "q_pe",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(kv_ty, "c_kv", ArgRole::State, true, pdl_enabled),
        ptr_param(kv_ty, "k_pe", ArgRole::State, true, pdl_enabled),
        ptr_param("float", "kv_scales", ArgRole::State, true, pdl_enabled),
        ptr_param("float", "out_partial", ArgRole::Output, false, pdl_enabled),
        ptr_param("float", "lse_partial", ArgRole::Scratch, false, pdl_enabled),
        "int seq_len".to_owned(),
        "float inv_sqrt_d".to_owned(),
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
        "    constexpr int kKvLoraRank = {kv_lora_rank};\n\
         constexpr int kQkRopeDim = {qk_rope_head_dim};\n\
         constexpr int kVHeadDim = {v_head_dim};\n\
         constexpr int kNumQHeads = {num_q_heads};\n\
         constexpr int kSplitKv = {split_kv};\n\
         (void)kVHeadDim; (void)kSplitKv;\n\
         const int split_id = static_cast<int>(blockIdx.z);\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int lane = tid & 31;\n\
         const int warp_id = tid >> 5;\n\
         (void)warp_id;"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    if use_fast_grouped {
        let q_per_warp = q_group / num_warps;
        let tile_t = match elem_bytes {
            1 => 8usize,
            2 => 4usize,
            _ => 2usize,
        };
        let c_lane_bytes = elems_r * elem_bytes;
        let pe_vec_ty = cuda_kv_vec_type(kv_enc, elems_pe).expect("checked");

        let (c_smem_decl, c_smem_store, c_smem_load) = if c_lane_bytes <= 16 {
            let c_vec_ty = cuda_kv_vec_type(kv_enc, elems_r).expect("checked");
            let load_g = emit_cuda_kv_vec_load(
                "_cv",
                &format!("c_kv + c_base + static_cast<size_t>(lane * {elems_r})"),
                kv_enc,
                elems_r,
            );
            (
                format!("__shared__ {c_vec_ty} c_smem[kTileT][32];"),
                format!("{load_g} c_smem[k][lane] = _cv;"),
                format!("const {c_vec_ty} c_raw = c_smem[k][lane];"),
            )
        } else if c_lane_bytes == 32 {
            let load_g = emit_cuda_kv_vec_load(
                "_cv",
                &format!("c_kv + c_base + static_cast<size_t>(lane * {elems_r})"),
                kv_enc,
                elems_r,
            );
            (
                "__shared__ uint4 c_smem[kTileT][32][2];".to_owned(),
                format!("{load_g} c_smem[k][lane][0] = _cv_0; c_smem[k][lane][1] = _cv_1;"),
                "const uint4 c_raw_0 = c_smem[k][lane][0]; const uint4 c_raw_1 = c_smem[k][lane][1];"
                    .to_owned(),
            )
        } else {
            let load_g = emit_cuda_kv_vec_load(
                "_cv",
                &format!("c_kv + c_base + static_cast<size_t>(lane * {elems_r})"),
                kv_enc,
                elems_r,
            );
            (
                "__shared__ uint4 c_smem[kTileT][32][4];".to_owned(),
                format!(
                    "{load_g} c_smem[k][lane][0] = _cv_0; c_smem[k][lane][1] = _cv_1;\n\
                     c_smem[k][lane][2] = _cv_2; c_smem[k][lane][3] = _cv_3;"
                ),
                "const uint4 c_raw_0 = c_smem[k][lane][0]; const uint4 c_raw_1 = c_smem[k][lane][1];\n\
                 const uint4 c_raw_2 = c_smem[k][lane][2]; const uint4 c_raw_3 = c_smem[k][lane][3];"
                    .to_owned(),
            )
        };
        let pe_load_g = emit_cuda_kv_vec_load(
            "_pev",
            &format!("k_pe + pe_base + static_cast<size_t>(lane * {elems_pe})"),
            kv_enc,
            elems_pe,
        );
        let c_decode = emit_cuda_kv_vec_decode("c_raw", "c_f", kv_enc, elems_r);
        let pe_decode = emit_cuda_kv_vec_decode("pe_raw", "pe_f", kv_enc, elems_pe);
        let q_latent_load = emit_cuda_kv_vec_load(
            "_qn_raw",
            &format!("q_nope + q_head * kKvLoraRank + lane * {elems_r}"),
            QuantEncoding::Bf16,
            elems_r,
        );
        let q_latent_decode =
            emit_cuda_kv_vec_decode("_qn_raw", "q_nope_reg[h]", QuantEncoding::Bf16, elems_r);
        let q_pos_load = emit_cuda_kv_vec_load(
            "_qp_raw",
            &format!("q_pe + q_head * kQkRopeDim + lane * {elems_pe}"),
            QuantEncoding::Bf16,
            elems_pe,
        );
        let q_pos_decode =
            emit_cuda_kv_vec_decode("_qp_raw", "q_pe_reg[h]", QuantEncoding::Bf16, elems_pe);

        let _ = writeln!(
            out,
            "    constexpr int kQGroup = {q_group};\n\
             constexpr int kNumWarps = {num_warps};\n\
             constexpr int kQPerWarp = {q_per_warp};\n\
             constexpr int kTileT = {tile_t};\n\
             constexpr int kElemsR = {elems_r};\n\
             constexpr int kElemsPe = {elems_pe};\n\
             const int q_head_base = static_cast<int>(blockIdx.x) * kQGroup;\n\
             if (q_head_base >= kNumQHeads) return;\n\
             float q_nope_reg[kQPerWarp][kElemsR];\n\
             float q_pe_reg[kQPerWarp][kElemsPe];\n\
             float o_acc[kQPerWarp][kElemsR];\n\
             float m_w[kQPerWarp];\n\
             float l_w[kQPerWarp];\n\
             #pragma unroll\n\
             for (int h = 0; h < kQPerWarp; ++h) {{\n\
                 const int q_head = q_head_base + warp_id * kQPerWarp + h;\n\
                 {q_latent_load}\n\
                 {q_latent_decode}\n\
                 {q_pos_load}\n\
                 {q_pos_decode}\n\
                 m_w[h] = -1.0e30f;\n\
                 l_w[h] = 0.0f;\n\
                 #pragma unroll\n\
                 for (int e = 0; e < kElemsR; ++e) o_acc[h][e] = 0.0f;\n\
             }}\n\
             {c_smem_decl}\n\
             __shared__ {pe_vec_ty} pe_smem[kTileT][32];\n\
             __shared__ float sc_smem[kTileT];\n\
             const int tok_begin = (seq_len * split_id) / static_cast<int>(gridDim.z);\n\
             const int tok_end = (seq_len * (split_id + 1)) / static_cast<int>(gridDim.z);\n\
             for (int t_base = tok_begin; t_base < tok_end; t_base += kTileT) {{\n\
                 const int tile_len = (t_base + kTileT <= tok_end) ? kTileT : (tok_end - t_base);\n\
                 for (int k = warp_id; k < tile_len; k += kNumWarps) {{\n\
                     const int t = t_base + k;\n\
                     const size_t c_base = static_cast<size_t>(t) * kKvLoraRank;\n\
                     const size_t pe_base = static_cast<size_t>(t) * kQkRopeDim;\n\
                     {c_smem_store}\n\
                     {pe_load_g}\n\
                     pe_smem[k][lane] = _pev;\n\
                     if (lane == 0) sc_smem[k] = kv_scales ? kv_scales[t] : 1.0f;\n\
                 }}\n\
                 __syncthreads();\n\
                 #pragma unroll 2\n\
                 for (int k = 0; k < tile_len; ++k) {{\n\
                     {c_smem_load}\n\
                     const {pe_vec_ty} pe_raw = pe_smem[k][lane];\n\
                     const float sc = sc_smem[k];\n\
                     const float qk_scale = sc * inv_sqrt_d;\n\
                     float c_f[kElemsR];\n\
                     float pe_f[kElemsPe];\n\
                     {c_decode}\n\
                     {pe_decode}\n\
                     #pragma unroll\n\
                     for (int h = 0; h < kQPerWarp; ++h) {{\n\
                         float qk0 = 0.0f, qk1 = 0.0f;\n\
                         #pragma unroll\n\
                         for (int e = 0; e < kElemsR; e += 2) {{\n\
                             qk0 = fmaf(q_nope_reg[h][e], c_f[e], qk0);\n\
                             qk1 = fmaf(q_nope_reg[h][e + 1], c_f[e + 1], qk1);\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int e = 0; e < kElemsPe; e += 2) {{\n\
                             qk0 = fmaf(q_pe_reg[h][e], pe_f[e], qk0);\n\
                             qk1 = fmaf(q_pe_reg[h][e + 1], pe_f[e + 1], qk1);\n\
                         }}\n\
                         const float qk = siphon_dsl::warp_reduce_sum(qk0 + qk1) * qk_scale;\n\
                         const float m_old = m_w[h];\n\
                         const float m_new = fmaxf(m_old, qk);\n\
                         const float alpha = __expf(m_old - m_new);\n\
                         const float pv = __expf(qk - m_new);\n\
                         m_w[h] = m_new;\n\
                         l_w[h] = l_w[h] * alpha + pv;\n\
                         const float pv_sc = pv * sc;\n\
                         #pragma unroll\n\
                         for (int e = 0; e < kElemsR; ++e) {{\n\
                             o_acc[h][e] = fmaf(pv_sc, c_f[e], o_acc[h][e] * alpha);\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             #pragma unroll\n\
             for (int h = 0; h < kQPerWarp; ++h) {{\n\
                 const int q_head = q_head_base + warp_id * kQPerWarp + h;\n\
                 const float inv_l = (l_w[h] > 0.0f) ? (1.0f / l_w[h]) : 0.0f;\n\
                 #pragma unroll\n\
                 for (int e = 0; e < kElemsR; ++e) {{\n\
                     const int r = lane * kElemsR + e;\n\
                     const int out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + r;\n\
                     float val = o_acc[h][e] * inv_l;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "            ",
        };
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "        }}\n\
             if (lane == 0) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_w[h] + logf(fmaxf(l_w[h], 1.0e-30f));\n\
             }}\n\
             }}"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        [(num_q_heads / q_group) as u32, 1, split_kv as u32]
    } else {
        let _ = writeln!(
            out,
            "    const int q_head = static_cast<int>(blockIdx.x);\n\
             if (q_head >= kNumQHeads) return;\n\
             extern __shared__ float smem[];\n\
             float* q_nope_smem = smem;\n\
             float* q_pe_smem = q_nope_smem + kKvLoraRank;\n\
             float* o_smem = q_pe_smem + kQkRopeDim;\n\
             for (int r = tid; r < kKvLoraRank; r += static_cast<int>(blockDim.x)) {{\n\
                 q_nope_smem[r] = __bfloat162float(q_nope[q_head * kKvLoraRank + r]);\n\
                 o_smem[r] = 0.0f;\n\
             }}\n\
             for (int d = tid; d < kQkRopeDim; d += static_cast<int>(blockDim.x)) {{\n\
                 q_pe_smem[d] = __bfloat162float(q_pe[q_head * kQkRopeDim + d]);\n\
             }}\n\
             __syncthreads();\n\
             const int tok_begin = (seq_len * split_id) / static_cast<int>(gridDim.z);\n\
             const int tok_end = (seq_len * (split_id + 1)) / static_cast<int>(gridDim.z);\n\
             float m_i = -1.0e30f;\n\
             float l_i = 0.0f;\n\
             for (int t = tok_begin; t < tok_end; ++t) {{\n\
                 const size_t c_base = static_cast<size_t>(t) * kKvLoraRank;\n\
                 const size_t pe_base = static_cast<size_t>(t) * kQkRopeDim;\n\
                 const float sc = kv_scales ? kv_scales[t] : 1.0f;\n\
                 float qk = 0.0f;\n\
                 for (int r = lane; r < kKvLoraRank; r += 32) {{\n\
                     qk = fmaf(q_nope_smem[r], siphon_dsl::load_kv_f32(c_kv, c_base + static_cast<size_t>(r)) * sc, qk);\n\
                 }}\n\
                 for (int d = lane; d < kQkRopeDim; d += 32) {{\n\
                     qk = fmaf(q_pe_smem[d], siphon_dsl::load_kv_f32(k_pe, pe_base + static_cast<size_t>(d)) * sc, qk);\n\
                 }}\n\
                 qk = siphon_dsl::warp_reduce_sum(qk) * inv_sqrt_d;\n\
                 const float m_new = fmaxf(m_i, qk);\n\
                 const float alpha = __expf(m_i - m_new);\n\
                 const float p = __expf(qk - m_new);\n\
                 l_i = l_i * alpha + p;\n\
                 for (int r = tid; r < kKvLoraRank; r += static_cast<int>(blockDim.x)) {{\n\
                     const float cv = siphon_dsl::load_kv_f32(c_kv, c_base + static_cast<size_t>(r)) * sc;\n\
                     o_smem[r] = fmaf(p, cv, o_smem[r] * alpha);\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             __syncthreads();\n\
             for (int r = tid; r < kKvLoraRank; r += static_cast<int>(blockDim.x)) {{\n\
                 const int out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + r;\n\
                 float val = (l_i > 0.0f) ? (o_smem[r] / l_i) : 0.0f;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_i + logf(fmaxf(l_i, 1.0e-30f));\n\
             }}"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        [num_q_heads as u32, 1, split_kv as u32]
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Passes unpacked KernelBody::RopeQkNormKvWrite fields directly for CUDA codegen."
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
    is_sm89: bool,
    pdl_enabled: bool,
    _req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let kv_ty = kv_enc.cuda_storage_type();
    let is_8bit_kv = matches!(
        kv_enc,
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8
    );
    let kv_quant_max = if kv_enc == QuantEncoding::Int8 {
        "127.0f"
    } else {
        "448.0f"
    };
    let mut params = vec![
        ptr_param("__nv_bfloat16", "q", ArgRole::Output, false, pdl_enabled),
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
    ];
    if qk_norm {
        params.push(ptr_param(
            "__nv_bfloat16",
            "q_norm_w",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
        params.push(ptr_param(
            "__nv_bfloat16",
            "k_norm_w",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    params.push(ptr_param(
        kv_ty,
        "k_cache",
        ArgRole::State,
        false,
        pdl_enabled,
    ));
    params.push(ptr_param(
        kv_ty,
        "v_cache",
        ArgRole::State,
        false,
        pdl_enabled,
    ));
    params.push(ptr_param(
        "float",
        "kv_scales",
        ArgRole::State,
        false,
        pdl_enabled,
    ));
    params.push("int pos".to_owned());
    params.push("float eps".to_owned());
    params.push("int pdl_active".to_owned());

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = {head_dim};\n\
         constexpr int kNumQHeads = {num_q_heads};\n\
         constexpr int kNumKvHeads = {num_kv_heads};\n\
         constexpr int kRotDim = {rot_dim};\n\
         constexpr int kHalfRot = kRotDim / 2;\n\
         constexpr float kRopeTheta = {rope_theta:?}f;\n\
         const int head_idx = static_cast<int>(blockIdx.x);\n\
         if (head_idx >= kNumQHeads + kNumKvHeads) return;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         (void)kHalfRot; (void)kRopeTheta; (void)eps;"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let weight_expr = if one_plus_weight {
        "(1.0f + __bfloat162float(norm_w[d]))"
    } else {
        "__bfloat162float(norm_w[d])"
    };

    let _ = writeln!(
        out,
        "    extern __shared__ float smem[];\n\
         float* vec_smem = smem;\n\
         float* v_smem = vec_smem + kHeadDim;\n\
         float* red_smem = v_smem + kHeadDim;\n\
         (void)v_smem; (void)red_smem;\n\
         const bool is_q = head_idx < kNumQHeads;\n\
         const int local_h = is_q ? head_idx : (head_idx - kNumQHeads);\n\
         for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
             vec_smem[d] = __bfloat162float(is_q ? q[local_h * kHeadDim + d] : k[local_h * kHeadDim + d]);\n\
         }}\n\
         __syncthreads();"
    );

    if qk_norm {
        let _ = writeln!(
            out,
            "    const __nv_bfloat16* norm_w = is_q ? q_norm_w : k_norm_w;\n\
             float sq = 0.0f;\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 sq = fmaf(vec_smem[d], vec_smem[d], sq);\n\
             }}\n\
             const float inv_rms = rsqrtf(siphon_dsl::block_reduce_sum(sq, red_smem) / static_cast<float>(kHeadDim) + eps);\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 vec_smem[d] *= inv_rms * {weight_expr};\n\
             }}\n\
             __syncthreads();"
        );
    }

    if rot_dim > 0 {
        let _ = writeln!(
            out,
            "    for (int i = tid; i < kHalfRot; i += static_cast<int>(blockDim.x)) {{\n\
                 const float freq = powf(kRopeTheta, -2.0f * static_cast<float>(i) / static_cast<float>(kRotDim));\n\
                 const float angle = static_cast<float>(pos) * freq;\n\
                 float s, c;\n\
                 sincosf(angle, &s, &c);\n\
                 const float x0 = vec_smem[i];\n\
                 const float x1 = vec_smem[i + kHalfRot];\n\
                 vec_smem[i] = fmaf(x0, c, -x1 * s);\n\
                 vec_smem[i + kHalfRot] = fmaf(x0, s, x1 * c);\n\
             }}\n\
             __syncthreads();"
        );
    }

    let _ = writeln!(
        out,
        "    if (is_q) {{\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 q[local_h * kHeadDim + d] = __float2bfloat16_rn(vec_smem[d]);\n\
             }}\n\
         }} else {{\n\
             const size_t kv_base = (static_cast<size_t>(pos) * kNumKvHeads + static_cast<size_t>(local_h)) * kHeadDim;\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 v_smem[d] = __bfloat162float(v[local_h * kHeadDim + d]);\n\
             }}\n\
             __syncthreads();"
    );

    if is_8bit_kv {
        let _ = writeln!(
            out,
            "        float local_max = 0.0f;\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 local_max = fmaxf(local_max, fmaxf(fabsf(vec_smem[d]), fabsf(v_smem[d])));\n\
             }}\n\
             const float amax = siphon_dsl::block_reduce_max(local_max, red_smem);\n\
             const float sc = fmaxf(amax / {kv_quant_max}, 1.0e-6f);\n\
             const float inv_sc = 1.0f / sc;\n\
             if (tid == 0 && kv_scales) {{\n\
                 kv_scales[static_cast<size_t>(pos) * kNumKvHeads + static_cast<size_t>(local_h)] = sc;\n\
             }}\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 siphon_dsl::store_elem(k_cache, kv_base + static_cast<size_t>(d), vec_smem[d] * inv_sc);\n\
                 siphon_dsl::store_elem(v_cache, kv_base + static_cast<size_t>(d), v_smem[d] * inv_sc);\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "        if (tid == 0 && kv_scales) {{\n\
                 kv_scales[static_cast<size_t>(pos) * kNumKvHeads + static_cast<size_t>(local_h)] = 1.0f;\n\
             }}\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 siphon_dsl::store_elem(k_cache, kv_base + static_cast<size_t>(d), vec_smem[d]);\n\
                 siphon_dsl::store_elem(v_cache, kv_base + static_cast<size_t>(d), v_smem[d]);\n\
             }}"
        );
    }

    let _ = writeln!(out, "    }}");
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [(num_q_heads + num_kv_heads) as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Varlen packed FlashAttention-2 forward kernel emitter (Tensor Core m16n8k16 + scalar fallback)."
)]
pub(super) fn emit_attention_prefill_varlen(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    causal: bool,
    save_lse: bool,
    out_enc: Option<QuantEncoding>,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let threads = sched.block_threads as usize;
    let effective_out_enc = out_enc.or(req.quantize_out).unwrap_or(QuantEncoding::F32);
    let out_ty = effective_out_enc.cuda_storage_type();
    let use_fa2_reg =
        (head_dim == 64 || head_dim == 128) && threads >= 128 && threads.is_multiple_of(32);

    let q_p = ptr_param(
        "__nv_bfloat16",
        "q",
        ArgRole::ActivationIn,
        true,
        pdl_enabled,
    );
    let k_p = ptr_param(
        "__nv_bfloat16",
        "k",
        ArgRole::ActivationIn,
        true,
        pdl_enabled,
    );
    let v_p = ptr_param(
        "__nv_bfloat16",
        "v",
        ArgRole::ActivationIn,
        true,
        pdl_enabled,
    );
    let o_p = ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled);
    let cu_p = ptr_param(
        "uint32_t",
        "cu_seqlens",
        ArgRole::Metadata,
        true,
        pdl_enabled,
    );
    let lse_param = if save_lse {
        format!(
            ", {}",
            ptr_param("float", "lse_out", ArgRole::Output, false, pdl_enabled)
        )
    } else {
        String::new()
    };

    if use_fa2_reg {
        let active_warps: usize = if threads >= 256 { 8 } else { 4 };
        let br: usize = active_warps * 16;
        let bc: usize = 64;
        let smem_bytes = (br + 2 * bc) * head_dim * 2;
        let use_dyn_smem = smem_bytes > 49_152;
        let chunks_d = head_dim / 8;
        let d_tiles = head_dim / 8;
        let causal_lit = if causal { "true" } else { "false" };
        let kv_block_end_expr = if causal {
            "((q0 + kBr < seq_len) ? (q0 + kBr) : seq_len)"
        } else {
            "seq_len"
        };
        let kv_block_start_expr = if let Some(win) = sliding_window {
            format!("(((q0 + 1) > {win}) ? (q0 + 1 - {win}) : 0)")
        } else {
            "0".to_owned()
        };
        let valid_cond_expr = match (causal, sliding_window) {
            (true, Some(win)) => format!(
                "(qp < seq_len) && (kv_pos < seq_len) && (kv_pos <= qp) && (kv_pos + {win} > qp)"
            ),
            (true, None) => "(qp < seq_len) && (kv_pos < seq_len) && (kv_pos <= qp)".to_owned(),
            (false, Some(win)) => {
                format!("(qp < seq_len) && (kv_pos < seq_len) && (kv_pos + {win} > seq_len)")
            }
            (false, None) => "(qp < seq_len) && (kv_pos < seq_len)".to_owned(),
        };
        let mask_check_expr = match (causal, sliding_window) {
            (true, Some(win)) => format!(
                "(kv0 + kBc > kv_block_end) || (kv0 + kBc > q0 + warp_q0) || (kv0 < q0 + warp_q0 + 16 - {win})"
            ),
            (true, None) => "(kv0 + kBc > kv_block_end) || (kv0 + kBc > q0 + warp_q0)".to_owned(),
            (false, Some(win)) => {
                format!("(kv0 + kBc > kv_block_end) || (kv0 + {win} <= seq_len)")
            }
            (false, None) => "(kv0 + kBc > kv_block_end)".to_owned(),
        };
        let softmax_block = if let Some(cap) = logit_softcap {
            format!(
                "                     const bool need_mask = {mask_check_expr};\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                         float m_tile = -1.0e30f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 8; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 float s = s_acc[ni][ri * 2 + ci];\n\
                                 if (need_mask) {{\n\
                                     const int kv_pos = kv0 + ni * 8 + col_in_tile0 + ci;\n\
                                     const bool valid = {valid_cond_expr};\n\
                                     s = valid ? (({cap:?}f * tanhf((s * inv_sqrt_d) / {cap:?}f)) * kLog2E) : -1.0e30f;\n\
                                 }} else {{\n\
                                     s = ({cap:?}f * tanhf((s * inv_sqrt_d) / {cap:?}f)) * kLog2E;\n\
                                 }}\n\
                                 s_acc[ni][ri * 2 + ci] = s;\n\
                                 m_tile = fmaxf(m_tile, s);\n\
                             }}\n\
                         }}\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));\n\
                         const bool has_valid = (m_tile > -1.0e29f);\n\
                         const float m_new = has_valid ? fmaxf(m_row[ri], m_tile) : m_row[ri];\n\
                         const float alpha = (has_valid && l_row[ri] > 0.0f) ? siphon_dsl::ex2_approx_ftz(m_row[ri] - m_new) : 1.0f;\n\
                         if (has_valid) {{\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 o_acc[dt][ri * 2] *= alpha;\n\
                                 o_acc[dt][ri * 2 + 1] *= alpha;\n\
                             }}\n\
                         }}\n\
                         const float m_sub = has_valid ? m_new : 0.0f;\n\
                         float l_tile = 0.0f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 8; ++ni) {{\n\
                             const float p0 = siphon_dsl::ex2_approx_ftz(s_acc[ni][ri * 2] - m_sub);\n\
                             const float p1 = siphon_dsl::ex2_approx_ftz(s_acc[ni][ri * 2 + 1] - m_sub);\n\
                             s_acc[ni][ri * 2] = p0;\n\
                             s_acc[ni][ri * 2 + 1] = p1;\n\
                             l_tile += p0 + p1;\n\
                         }}\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 2);\n\
                         if (has_valid) {{\n\
                             l_row[ri] = l_row[ri] * alpha + l_tile;\n\
                             m_row[ri] = m_new;\n\
                         }}\n\
                     }}"
            )
        } else {
            format!(
                "                     const bool need_mask = {mask_check_expr};\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         float m_tile = -1.0e30f;\n\
                         if (need_mask) {{\n\
                             const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                             #pragma unroll\n\
                             for (int ni = 0; ni < 8; ++ni) {{\n\
                                 #pragma unroll\n\
                                 for (int ci = 0; ci < 2; ++ci) {{\n\
                                     const int kv_pos = kv0 + ni * 8 + col_in_tile0 + ci;\n\
                                     const bool valid = {valid_cond_expr};\n\
                                     const float s = valid ? s_acc[ni][ri * 2 + ci] : -1.0e30f;\n\
                                     s_acc[ni][ri * 2 + ci] = s;\n\
                                     m_tile = fmaxf(m_tile, s);\n\
                                 }}\n\
                             }}\n\
                         }} else {{\n\
                             #pragma unroll\n\
                             for (int ni = 0; ni < 8; ++ni) {{\n\
                                 m_tile = fmaxf(m_tile, fmaxf(s_acc[ni][ri * 2], s_acc[ni][ri * 2 + 1]));\n\
                             }}\n\
                         }}\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));\n\
                         const bool has_valid = (m_tile > -1.0e29f);\n\
                         const float m_new = has_valid ? fmaxf(m_row[ri], m_tile) : m_row[ri];\n\
                         const float alpha = (has_valid && l_row[ri] > 0.0f) ? siphon_dsl::ex2_approx_ftz((m_row[ri] - m_new) * scale_log2) : 1.0f;\n\
                         if (has_valid) {{\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 o_acc[dt][ri * 2] *= alpha;\n\
                                 o_acc[dt][ri * 2 + 1] *= alpha;\n\
                             }}\n\
                         }}\n\
                         const float m_new_scaled = has_valid ? (-m_new * scale_log2) : 0.0f;\n\
                         float l_tile = 0.0f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 8; ++ni) {{\n\
                             const float p0 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ri * 2],     scale_log2, m_new_scaled));\n\
                             const float p1 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ri * 2 + 1], scale_log2, m_new_scaled));\n\
                             s_acc[ni][ri * 2] = p0;\n\
                             s_acc[ni][ri * 2 + 1] = p1;\n\
                             l_tile += p0 + p1;\n\
                         }}\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 2);\n\
                         if (has_valid) {{\n\
                             l_row[ri] = l_row[ri] * alpha + l_tile;\n\
                             m_row[ri] = m_new;\n\
                         }}\n\
                     }}"
            )
        };
        let smem_decl = if use_dyn_smem {
            "extern __shared__ __align__(128) uint16_t dyn_smem[];\n\
             uint16_t* q_smem = dyn_smem;\n\
             uint16_t* k_smem = q_smem + kBr * kHeadDim;\n\
             uint16_t* v_smem = k_smem + kBc * kHeadDim;"
        } else {
            "__shared__ alignas(128) uint16_t q_smem[kBr * kHeadDim];\n\
             __shared__ alignas(128) uint16_t k_smem[kBc * kHeadDim];\n\
             __shared__ alignas(128) uint16_t v_smem[kBc * kHeadDim];"
        };
        let fa2_lb_attr =
            if threads >= 256 && head_dim == 128 && sched.occupancy.min_blocks_per_sm >= 2 {
                format!("__launch_bounds__({threads}, 1)")
            } else {
                launch_bounds_attr(sched)
            };
        let out_store = match effective_out_enc {
            QuantEncoding::Bf16 => {
                "                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         *reinterpret_cast<__nv_bfloat162*>(&out[row_off + d0]) = __floats2bfloat162_rn(\n\
                             o_acc[dt][ri * 2] * inv_l, o_acc[dt][ri * 2 + 1] * inv_l);\n\
                     }"
            }
            QuantEncoding::F16 => {
                "                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         *reinterpret_cast<__half2*>(&out[row_off + d0]) = __floats2half2_rn(\n\
                             o_acc[dt][ri * 2] * inv_l, o_acc[dt][ri * 2 + 1] * inv_l);\n\
                     }"
            }
            _ => {
                "                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         *reinterpret_cast<float2*>(&out[row_off + d0]) = make_float2(\n\
                             o_acc[dt][ri * 2] * inv_l, o_acc[dt][ri * 2 + 1] * inv_l);\n\
                     }"
            }
        };
        let lse_store_fa2 = if save_lse {
            if logit_softcap.is_some() {
                "                     if (lse_out != nullptr && (lane & 3) == 0) {\n\
                         const float lse_v = (l_row[ri] > 0.0f) ? ((m_row[ri] + log2f(l_row[ri])) * 0.6931471805599453f) : -1.0e30f;\n\
                         lse_out[static_cast<size_t>(s0 + qp) * num_q_heads + q_head] = lse_v;\n\
                     }\n"
            } else {
                "                     if (lse_out != nullptr && (lane & 3) == 0) {\n\
                         const float lse_v = (l_row[ri] > 0.0f) ? (m_row[ri] * inv_sqrt_d + logf(l_row[ri])) : -1.0e30f;\n\
                         lse_out[static_cast<size_t>(s0 + qp) * num_q_heads + q_head] = lse_v;\n\
                     }\n"
            }
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "\n// Varlen Packed Register-Resident FlashAttention-2 Tensor Core Forward (Br={br}, Bc={bc}, {active_warps} warps, smem={smem_bytes}B).\n\
             // Dispatch grid: [num_q_heads, ceil(max_seqlen / {br}), batch], block: [{threads}, 1, 1].\n\
             extern \"C\" __global__ {}{}\n\
             void {sym}(\n\
                 {q_p}, {k_p}, {v_p}, {o_p}, {cu_p}{lse_param},\n\
                 int batch, int max_seqlen, int num_q_heads, int num_kv_heads, float scale\n\
             ) {{\n\
                 constexpr bool kCausal = {causal_lit};\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 constexpr int kChunksD = {chunks_d};\n\
                 constexpr int kDTiles = {d_tiles};\n\
                 constexpr int kBr = {br};\n\
                 constexpr int kBc = {bc};\n\
                 constexpr int kActiveWarps = {active_warps};\n\
                 constexpr int kBlockThreads = {threads};\n\
                 constexpr float kLog2E = 1.4426950408889634f;\n\
                 (void)sizeof(int[{num_q_heads}]); (void)sizeof(int[{num_kv_heads}]); (void)max_seqlen;\n\
                 const int q_head = static_cast<int>(blockIdx.x);\n\
                 const int batch_idx = static_cast<int>(blockIdx.z);\n\
                 if (batch_idx >= batch || q_head >= num_q_heads) return;\n\
                 const int s0 = static_cast<int>(cu_seqlens[batch_idx]);\n\
                 const int s1 = static_cast<int>(cu_seqlens[batch_idx + 1]);\n\
                 const int seq_len = s1 - s0;\n\
                 if (seq_len <= 0) return;\n\
                 const int num_q_blks = (seq_len + kBr - 1) / kBr;\n\
                 const int raw_q_blk = static_cast<int>(blockIdx.y);\n\
                 if (raw_q_blk >= num_q_blks) return;\n\
                 const int q_blk = kCausal ? (num_q_blks - 1 - raw_q_blk) : raw_q_blk;\n\
                 const int q0 = q_blk * kBr;\n\
                 const int gqa_ratio = num_q_heads / num_kv_heads;\n\
                 const int kv_head = q_head / gqa_ratio;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int warp_q0 = warp * 16;\n\
                 const float inv_sqrt_d = scale;\n\
                 const float scale_log2 = inv_sqrt_d * kLog2E;\n\
                 (void)scale_log2;\n\
                 {smem_decl}\n\
                 const uint32_t q_base = siphon_dsl::smem_addr(q_smem);\n\
                 const uint32_t k_base = siphon_dsl::smem_addr(k_smem);\n\
                 const uint32_t v_base = siphon_dsl::smem_addr(v_smem);\n\
                 auto pack_bf16x2 = [](float a, float b) -> uint32_t {{\n\
                     const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);\n\
                     return *reinterpret_cast<const uint32_t*>(&p);\n\
                 }};\n\
                 auto load_q = [&]() {{\n\
                     constexpr int kTotalVecs = (kBr * kHeadDim) / 8;\n\
                     #pragma unroll\n\
                     for (int v_i = tid; v_i < kTotalVecs; v_i += kBlockThreads) {{\n\
                         const int r = v_i / kChunksD;\n\
                         const int d8 = v_i % kChunksD;\n\
                         const int sd8 = d8 ^ (r & 7);\n\
                         const int qp = q0 + r;\n\
                         uint16_t* dst = &q_smem[(r * kChunksD + sd8) * 8];\n\
                         if (qp < seq_len) {{\n\
                             const uint16_t* src = reinterpret_cast<const uint16_t*>(q) + (static_cast<size_t>(s0 + qp) * num_q_heads + q_head) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(q_base + static_cast<uint32_t>((r * kChunksD + sd8) * 16), src);\n\
                         }} else {{\n\
                             *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 const int kv_block_start = {kv_block_start_expr};\n\
                 const int kv_block_end = {kv_block_end_expr};\n\
                 auto issue_kv = [&](uint16_t* smem_dst, uint32_t smem_base, const __nv_bfloat16* gmem_ptr, int kv0) {{\n\
                     constexpr int kTotalVecs = (kBc * kHeadDim) / 8;\n\
                     const bool full_kv = (kv0 + kBc <= kv_block_end);\n\
                     if (full_kv) {{\n\
                         #pragma unroll\n\
                         for (int v_i = tid; v_i < kTotalVecs; v_i += kBlockThreads) {{\n\
                             const int r = v_i / kChunksD;\n\
                             const int d8 = v_i % kChunksD;\n\
                             const int sd8 = d8 ^ (r & 7);\n\
                             const uint16_t* src = reinterpret_cast<const uint16_t*>(gmem_ptr) + (static_cast<size_t>(s0 + kv0 + r) * num_kv_heads + kv_head) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(smem_base + static_cast<uint32_t>((r * kChunksD + sd8) * 16), src);\n\
                         }}\n\
                     }} else {{\n\
                         #pragma unroll\n\
                         for (int v_i = tid; v_i < kTotalVecs; v_i += kBlockThreads) {{\n\
                             const int r = v_i / kChunksD;\n\
                             const int d8 = v_i % kChunksD;\n\
                             const int sd8 = d8 ^ (r & 7);\n\
                             if (kv0 + r < kv_block_end) {{\n\
                                 const uint16_t* src = reinterpret_cast<const uint16_t*>(gmem_ptr) + (static_cast<size_t>(s0 + kv0 + r) * num_kv_heads + kv_head) * kHeadDim + d8 * 8;\n\
                                 siphon_dsl::cp_async16_cg_smem(smem_base + static_cast<uint32_t>((r * kChunksD + sd8) * 16), src);\n\
                             }} else {{\n\
                                 *reinterpret_cast<uint4*>(&smem_dst[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 load_q();\n\
                 if (kv_block_start < kv_block_end) {{\n\
                     issue_kv(k_smem, k_base, k, kv_block_start);\n\
                 }}\n\
                 float o_acc[kDTiles][4];\n\
                 #pragma unroll\n\
                 for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                     o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;\n\
                 }}\n\
                 float m_row[2] = {{-1.0e30f, -1.0e30f}};\n\
                 float l_row[2] = {{0.0f, 0.0f}};\n\
                 const int qr_lane = warp_q0 + (lane & 15);\n\
                 const int qd8_lane = lane >> 4;\n\
                 const int kr_lane4 = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int kd8_lane = (lane >> 3) & 1;\n\
                 const int vr_lane = lane & 15;\n\
                 const int vd8_lane = lane >> 4;\n\
                 const int row_in_warp0 = lane >> 2;\n\
                 const int col_in_tile0 = (lane & 3) * 2;\n\
                 const uint32_t q_ld_base = q_base + static_cast<uint32_t>((qr_lane * kChunksD + (qd8_lane ^ (qr_lane & 7))) * 16);\n\
                 uint32_t k_ld_base[4];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < 4; ++bi) {{\n\
                     const int kr = bi * 16 + kr_lane4;\n\
                     k_ld_base[bi] = k_base + static_cast<uint32_t>((kr * kChunksD + (kd8_lane ^ (kr & 7))) * 16);\n\
                 }}\n\
                 uint32_t v_ld_base[kDTiles / 2];\n\
                 #pragma unroll\n\
                 for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                     const int d8 = dbi * 2 + vd8_lane;\n\
                     v_ld_base[dbi] = v_base + static_cast<uint32_t>((vr_lane * kChunksD + (d8 ^ (vr_lane & 7))) * 16);\n\
                 }}\n\
                 for (int kv0 = kv_block_start; kv0 < kv_block_end; kv0 += kBc) {{\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     issue_kv(v_smem, v_base, v, kv0);\n\
                     uint32_t p_frag[4][4];\n\
                     if (warp < kActiveWarps) {{\n\
                         float s_acc[8][4];\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 8; ++ni) {{\n\
                             s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int ks = 0; ks < kHeadDim / 16; ++ks) {{\n\
                             uint32_t qa[4];\n\
                             siphon_dsl::ldmatrix_x4_smem(qa, (q_ld_base + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                             #pragma unroll\n\
                             for (int bi = 0; bi < 4; ++bi) {{\n\
                                 uint32_t kb4[4];\n\
                                 siphon_dsl::ldmatrix_x4_smem(kb4, (k_ld_base[bi] + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                                 siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2],     qa[0], qa[1], qa[2], qa[3], kb4[0], kb4[1]);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2 + 1], qa[0], qa[1], qa[2], qa[3], kb4[2], kb4[3]);\n\
                             }}\n\
                         }}\n\
{softmax_block}\n\
                         #pragma unroll\n\
                         for (int kp = 0; kp < 4; ++kp) {{\n\
                             p_frag[kp][0] = pack_bf16x2(s_acc[kp * 2][0], s_acc[kp * 2][1]);\n\
                             p_frag[kp][1] = pack_bf16x2(s_acc[kp * 2][2], s_acc[kp * 2][3]);\n\
                             p_frag[kp][2] = pack_bf16x2(s_acc[kp * 2 + 1][0], s_acc[kp * 2 + 1][1]);\n\
                             p_frag[kp][3] = pack_bf16x2(s_acc[kp * 2 + 1][2], s_acc[kp * 2 + 1][3]);\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     if (kv0 + kBc < kv_block_end) {{\n\
                         issue_kv(k_smem, k_base, k, kv0 + kBc);\n\
                     }}\n\
                     if (warp < kActiveWarps) {{\n\
                         #pragma unroll\n\
                         for (int kp = 0; kp < 4; ++kp) {{\n\
                             const uint32_t v_row_off = static_cast<uint32_t>(kp * 16 * kHeadDim * 2);\n\
                             #pragma unroll\n\
                             for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                                 uint32_t vb4[4];\n\
                                 siphon_dsl::ldmatrix_x4_trans_smem(vb4, v_ld_base[dbi] + v_row_off);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(o_acc[dbi * 2],     p_frag[kp][0], p_frag[kp][1], p_frag[kp][2], p_frag[kp][3], vb4[0], vb4[1]);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(o_acc[dbi * 2 + 1], p_frag[kp][0], p_frag[kp][1], p_frag[kp][2], p_frag[kp][3], vb4[2], vb4[3]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 if (warp < kActiveWarps) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                         if (qp >= seq_len) continue;\n\
                         const float inv_l = (l_row[ri] > 0.0f) ? (1.0f / l_row[ri]) : 0.0f;\n\
                         const size_t row_off = (static_cast<size_t>(s0 + qp) * num_q_heads + q_head) * kHeadDim;\n\
{out_store}\n\
{lse_store_fa2}\
                     }}\n\
                 }}\n\
             }}",
            cluster_attr(sched, is_sm89),
            fa2_lb_attr,
        );
        return [
            num_q_heads as u32,
            sched.tile_m.div_ceil(br as u32).max(1),
            1,
        ];
    }

    let threads_c = program.schedule.block_threads.clamp(32, 256);
    let warps = (threads_c / 32).max(1);
    let group = (num_q_heads / num_kv_heads.max(1)).max(1);
    let sw = sliding_window.unwrap_or(0);
    let out_store_scalar = cuda_from_f32(effective_out_enc, "acc[e] * inv_l");
    let lse_store = if save_lse {
        "if (lane == 0) lse_out[static_cast<size_t>(q_tok) * num_q_heads + qh] = m_i + logf(fmaxf(l_i, 1e-30f));"
    } else {
        ""
    };
    let causal_flag = i32::from(causal);
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads_c}, 2)\n\
         void {sym}(\n\
             {q_p}, {k_p}, {v_p}, {o_p}, {cu_p}{lse_param},\n\
             int batch, int max_seqlen, int num_q_heads, int num_kv_heads, float scale\n\
         ) {{\n\
             (void)sizeof(int[{head_dim}]); (void)sizeof(int[{num_q_heads}]); (void)sizeof(int[{num_kv_heads}]);\n\
             const int b = static_cast<int>(blockIdx.z);\n\
             const int qh = static_cast<int>(blockIdx.y);\n\
             if (b >= batch || qh >= num_q_heads) return;\n\
             const int s0 = static_cast<int>(cu_seqlens[b]);\n\
             const int s1 = static_cast<int>(cu_seqlens[b + 1]);\n\
             const int slen = s1 - s0;\n\
             const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;\n\
             const int q_local = static_cast<int>(blockIdx.x) * {warps} + wid;\n\
             if (q_local >= slen || q_local >= max_seqlen) return;\n\
             const int q_tok = s0 + q_local;\n\
             const int kvh = qh / {group};\n\
             const __nv_bfloat16* q_row = q + (static_cast<size_t>(q_tok) * num_q_heads + qh) * {head_dim};\n\
             {out_ty}* o_row = out + (static_cast<size_t>(q_tok) * num_q_heads + qh) * {head_dim};\n\
             float q_reg[4] = {{0,0,0,0}}, acc[4] = {{0,0,0,0}};\n\
             const int elems_per_lane = ({head_dim} + 31) / 32;\n\
             for (int e = 0; e < elems_per_lane; ++e) {{\n\
                 int d = e * 32 + lane;\n\
                 if (d < {head_dim}) q_reg[e] = __bfloat162float(q_row[d]) * scale;\n\
             }}\n\
             const int k_end = {causal_flag} ? (q_local + 1) : slen;\n\
             const int k_start = ({sw} > 0 && q_local + 1 > {sw}) ? (q_local + 1 - {sw}) : 0;\n\
             float m_i = -3.402823466e+38f, l_i = 0.0f;\n\
             for (int kp = k_start; kp < k_end; ++kp) {{\n\
                 const int k_tok = s0 + kp;\n\
                 const __nv_bfloat16* k_row = k + (static_cast<size_t>(k_tok) * num_kv_heads + kvh) * {head_dim};\n\
                 const __nv_bfloat16* v_row = v + (static_cast<size_t>(k_tok) * num_kv_heads + kvh) * {head_dim};\n\
                 float dot = 0.0f;\n\
                 for (int e = 0; e < elems_per_lane; ++e) {{\n\
                     int d = e * 32 + lane;\n\
                     if (d < {head_dim}) dot = fmaf(q_reg[e], __bfloat162float(k_row[d]), dot);\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);\n\
                 float m_new = fmaxf(m_i, dot);\n\
                 float alpha = expf(m_i - m_new);\n\
                 float p = expf(dot - m_new);\n\
                 l_i = l_i * alpha + p;\n\
                 for (int e = 0; e < elems_per_lane; ++e) {{\n\
                     int d = e * 32 + lane;\n\
                     float vv = (d < {head_dim}) ? __bfloat162float(v_row[d]) : 0.0f;\n\
                     acc[e] = acc[e] * alpha + p * vv;\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             const float inv_l = 1.0f / fmaxf(l_i, 1e-30f);\n\
             for (int e = 0; e < elems_per_lane; ++e) {{\n\
                 int d = e * 32 + lane;\n\
                 if (d < {head_dim}) o_row[d] = {out_store_scalar};\n\
             }}\n\
             {lse_store}\n\
         }}"
    );
    [1, num_q_heads as u32, 1]
}
