//! Decode/prefill GQA attention Metal MSL codegen.

use std::fmt::Write as _;

use crate::dsl::{
    epilogue::EpilogueContext, epilogue::EpilogueRequirements, epilogue::emit_metal_epilogue,
    spec::KernelProgram, spec::QuantEncoding,
};

use super::msl_load_fn;

pub(super) fn emit_msl_kv_vec_load(
    var: &str,
    ptr_expr: &str,
    kv_enc: QuantEncoding,
    elems: usize,
) -> String {
    let elem_bytes = match kv_enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8 => 1usize,
        QuantEncoding::Bf16 | QuantEncoding::F16 => 2usize,
        QuantEncoding::F32 => 4usize,
        _ => 0usize,
    };
    match elem_bytes * elems {
        2 => format!("ushort {var} = *((device const ushort*)({ptr_expr}));"),
        4 => format!("uint {var} = *((device const uint*)({ptr_expr}));"),
        8 => format!("uint2 {var} = *((device const uint2*)({ptr_expr}));"),
        16 => format!("uint4 {var} = *((device const uint4*)({ptr_expr}));"),
        32 => format!(
            "device const uint4* {var}_p = (device const uint4*)({ptr_expr});\n\
             uint4 {var}_0 = {var}_p[0]; uint4 {var}_1 = {var}_p[1];"
        ),
        64 => format!(
            "device const uint4* {var}_p = (device const uint4*)({ptr_expr});\n\
             uint4 {var}_0 = {var}_p[0]; uint4 {var}_1 = {var}_p[1];\n\
             uint4 {var}_2 = {var}_p[2]; uint4 {var}_3 = {var}_p[3];"
        ),
        _ => unreachable!("unsupported MSL vectorized KV load width"),
    }
}

pub(super) fn emit_msl_kv_vec_decode(
    var: &str,
    dst: &str,
    kv_enc: QuantEncoding,
    elems: usize,
) -> String {
    match (kv_enc, elems) {
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 2) => format!(
            "{dst}[0] = e4m3_to_f32(uchar({var} & 0xffu)); {dst}[1] = e4m3_to_f32(uchar({var} >> 8));"
        ),
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 4) => {
            format!("decode_e4m3x4({var}, {dst});")
        }
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 8) => format!(
            "decode_e4m3x4({var}.x, {dst});\n\
             decode_e4m3x4({var}.y, {dst} + 4);"
        ),
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 16) => format!(
            "decode_e4m3x4({var}.x, {dst});\n\
             decode_e4m3x4({var}.y, {dst} + 4);\n\
             decode_e4m3x4({var}.z, {dst} + 8);\n\
             decode_e4m3x4({var}.w, {dst} + 12);"
        ),
        (QuantEncoding::Int8, 2) => {
            format!("{dst}[0] = float(char({var} & 0xffu)); {dst}[1] = float(char({var} >> 8));")
        }
        (QuantEncoding::Int8, 4) => {
            format!("decode_i8x4({var}, {dst});")
        }
        (QuantEncoding::Int8, 8) => format!(
            "decode_i8x4({var}.x, {dst});\n\
             decode_i8x4({var}.y, {dst} + 4);"
        ),
        (QuantEncoding::Int8, 16) => format!(
            "decode_i8x4({var}.x, {dst});\n\
             decode_i8x4({var}.y, {dst} + 4);\n\
             decode_i8x4({var}.z, {dst} + 8);\n\
             decode_i8x4({var}.w, {dst} + 12);"
        ),
        (QuantEncoding::Bf16, 2) => {
            format!("{dst}[0] = bf16_lo({var}); {dst}[1] = bf16_hi({var});")
        }
        (QuantEncoding::Bf16, 4) => format!("decode_bf16x4({var}, {dst});"),
        (QuantEncoding::Bf16, 8) => format!(
            "decode_bf16x4(uint2({var}.x, {var}.y), {dst});\n\
             decode_bf16x4(uint2({var}.z, {var}.w), {dst} + 4);"
        ),
        (QuantEncoding::Bf16, 16) => format!(
            "decode_bf16x4(uint2({var}_0.x, {var}_0.y), {dst});\n\
             decode_bf16x4(uint2({var}_0.z, {var}_0.w), {dst} + 4);\n\
             decode_bf16x4(uint2({var}_1.x, {var}_1.y), {dst} + 8);\n\
             decode_bf16x4(uint2({var}_1.z, {var}_1.w), {dst} + 12);"
        ),
        (QuantEncoding::F16, 2) => format!(
            "{{ half2 _h = as_type<half2>({var}); {dst}[0] = float(_h.x); {dst}[1] = float(_h.y); }}"
        ),
        (QuantEncoding::F16, 4) => format!("decode_f16x4({var}, {dst});"),
        (QuantEncoding::F16, 8) => format!(
            "decode_f16x4(uint2({var}.x, {var}.y), {dst});\n\
             decode_f16x4(uint2({var}.z, {var}.w), {dst} + 4);"
        ),
        (QuantEncoding::F16, 16) => format!(
            "decode_f16x4(uint2({var}_0.x, {var}_0.y), {dst});\n\
             decode_f16x4(uint2({var}_0.z, {var}_0.w), {dst} + 4);\n\
             decode_f16x4(uint2({var}_1.x, {var}_1.y), {dst} + 8);\n\
             decode_f16x4(uint2({var}_1.z, {var}_1.w), {dst} + 12);"
        ),
        (QuantEncoding::F32, 2) => {
            format!("{dst}[0] = as_type<float>({var}.x); {dst}[1] = as_type<float>({var}.y);")
        }
        (QuantEncoding::F32, 4) => format!(
            "{dst}[0] = as_type<float>({var}.x); {dst}[1] = as_type<float>({var}.y);\n\
             {dst}[2] = as_type<float>({var}.z); {dst}[3] = as_type<float>({var}.w);"
        ),
        (QuantEncoding::F32, 8) => format!(
            "{dst}[0] = as_type<float>({var}_0.x); {dst}[1] = as_type<float>({var}_0.y);\n\
             {dst}[2] = as_type<float>({var}_0.z); {dst}[3] = as_type<float>({var}_0.w);\n\
             {dst}[4] = as_type<float>({var}_1.x); {dst}[5] = as_type<float>({var}_1.y);\n\
             {dst}[6] = as_type<float>({var}_1.z); {dst}[7] = as_type<float>({var}_1.w);"
        ),
        (QuantEncoding::F32, 16) => format!(
            "{dst}[0] = as_type<float>({var}_0.x); {dst}[1] = as_type<float>({var}_0.y);\n\
             {dst}[2] = as_type<float>({var}_0.z); {dst}[3] = as_type<float>({var}_0.w);\n\
             {dst}[4] = as_type<float>({var}_1.x); {dst}[5] = as_type<float>({var}_1.y);\n\
             {dst}[6] = as_type<float>({var}_1.z); {dst}[7] = as_type<float>({var}_1.w);\n\
             {dst}[8] = as_type<float>({var}_2.x); {dst}[9] = as_type<float>({var}_2.y);\n\
             {dst}[10] = as_type<float>({var}_2.z); {dst}[11] = as_type<float>({var}_2.w);\n\
             {dst}[12] = as_type<float>({var}_3.x); {dst}[13] = as_type<float>({var}_3.y);\n\
             {dst}[14] = as_type<float>({var}_3.z); {dst}[15] = as_type<float>({var}_3.w);"
        ),
        _ => unreachable!("unsupported MSL vectorized KV decode"),
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::AttentionDecode fields directly for MSL codegen."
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
    req: EpilogueRequirements,
) -> [u32; 3] {
    let kv_ty = kv_enc.metal_storage_type();
    let kv_load = msl_load_fn(kv_enc);
    let threads = program.schedule.block_threads;
    let threads_usize = threads as usize;
    let num_warps = (threads_usize / 32).max(1);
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
    let base_vec = head_dim.is_multiple_of(32)
        && matches!(elems_per_lane, 2 | 4 | 8 | 16)
        && threads_usize >= 32
        && threads_usize.is_multiple_of(32)
        && supported_kv_vec;
    let one_sg_per_q = base_vec && gqa_group_shared && gqa_ratio > 1 && num_warps == gqa_ratio;
    let fast_vec =
        base_vec && (!gqa_group_shared || one_sg_per_q || gqa_ratio * elems_per_lane <= 64);

    let mut bufs = vec![
        "device const bfloat* q [[buffer(0)]]".to_owned(),
        format!("device const {kv_ty}* k_cache [[buffer(1)]]"),
        format!("device const {kv_ty}* v_cache [[buffer(2)]]"),
        "device const float* kv_scales [[buffer(3)]]".to_owned(),
        "device float* out_partial [[buffer(4)]]".to_owned(),
        "device float* lse_partial [[buffer(5)]]".to_owned(),
    ];
    let mut next_buf = 6usize;
    if output_gate {
        bufs.push(format!("device const bfloat* gate [[buffer({next_buf})]]"));
        next_buf += 1;
    }
    if paged_block_size.is_some() {
        bufs.push(format!(
            "device const int* block_table [[buffer({next_buf})]]"
        ));
        next_buf += 1;
    }
    bufs.push(format!("constant {sym}_params& p [[buffer({next_buf})]]"));

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint seq_len;\n\
             float inv_sqrt_d;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             {},\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint3 grid_dims [[threadgroups_per_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumQHeads = {num_q_heads}u;\n\
             constexpr uint kNumKvHeads = {num_kv_heads}u;\n\
             constexpr uint kGqaRatio = kNumQHeads / kNumKvHeads;\n\
             constexpr uint kSplitKv = {split_kv}u;\n\
             constexpr uint kNumWarps = {num_warps}u;\n\
             uint num_splits = (grid_dims.z > 0u) ? grid_dims.z : kSplitKv;\n\
             uint split_id = tgid.z;\n\
             uint warp_id = tid >> 5;\n\
             uint num_warps = ({threads}u + 31u) >> 5;\n\
             (void)kSplitKv; (void)kNumWarps; (void)warp_id; (void)num_warps;",
        bufs.join(",\n    ")
    );

    if let Some(win) = sliding_window {
        let _ = writeln!(
            out,
            "    uint win_start = (p.seq_len > {win}u) ? (p.seq_len - {win}u) : 0u;\n\
             uint sinks = ({sink_tokens}u < win_start) ? {sink_tokens}u : win_start;\n\
             uint active_len = sinks + (p.seq_len - win_start);\n\
             uint i_begin = (active_len * split_id) / num_splits;\n\
             uint i_end = (active_len * (split_id + 1u)) / num_splits;"
        );
    } else {
        let _ = writeln!(
            out,
            "    uint active_len = p.seq_len;\n\
             uint i_begin = (active_len * split_id) / num_splits;\n\
             uint i_end = (active_len * (split_id + 1u)) / num_splits;"
        );
    }

    let logical_t_expr = if sliding_window.is_some() {
        "((i < sinks) ? i : (win_start + (i - sinks)))"
    } else {
        "i"
    };
    let phys_t_stmt = if let Some(bs) = paged_block_size {
        format!(
            "uint logical_t = {logical_t_expr};\n\
             uint phys_t = uint(block_table[logical_t / {bs}u]) * {bs}u + (logical_t % {bs}u);"
        )
    } else {
        format!("uint phys_t = {logical_t_expr};")
    };
    let softcap_stmt = if let Some(cap) = logit_softcap {
        format!("qk = {cap:?}f * tanh(qk / {cap:?}f);")
    } else {
        String::new()
    };

    if one_sg_per_q {
        // Zero-barrier L1-broadcast GQA-shared Split-KV: each SIMD-group (`warp_id = 0..kGqaRatio-1`)
        // owns 1 Q head in registers while all SGs in the threadgroup share the same GPU core L1 cache
        // for K/V reads (eliminating GQA-ratio redundant DRAM reads and all cross-warp SMEM barriers).
        let q_load = emit_msl_kv_vec_load(
            "q_raw",
            &format!("q + q_head * kHeadDim + lane * {elems_per_lane}u"),
            QuantEncoding::Bf16,
            elems_per_lane,
        );
        let q_decode =
            emit_msl_kv_vec_decode("q_raw", "q_reg", QuantEncoding::Bf16, elems_per_lane);
        let can_unroll4_exp2 =
            sliding_window.is_none() && paged_block_size.is_none() && logit_softcap.is_none();

        let _ = writeln!(
            out,
            "    constexpr uint kElemsPerLane = {elems_per_lane}u;\n\
             uint kv_head = tgid.x;\n\
             if (kv_head >= kNumKvHeads) return;\n\
             uint q_head = kv_head * kGqaRatio + warp_id;\n\
             if (warp_id >= kGqaRatio || q_head >= kNumQHeads) return;\n\
             {q_load}\n\
             float q_reg[kElemsPerLane];\n\
             {q_decode}\n\
             float o_acc[kElemsPerLane];\n\
             for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = 0.0f;\n\
             float m_w = -1.0e30f;\n\
             float l_w = 0.0f;"
        );

        if can_unroll4_exp2 {
            // Pre-scale Q by inv_sqrt_d * log2(e) for single-cycle hardware exp2() + 4x unrolled online softmax.
            let _ = writeln!(
                out,
                "    constexpr float kLog2E = 1.4426950408889634f;\n\
                 constexpr float kLn2 = 0.6931471805599453f;\n\
                 float q_scale = p.inv_sqrt_d * kLog2E;\n\
                 for (uint e = 0u; e < kElemsPerLane; ++e) q_reg[e] *= q_scale;\n\
                 uint i = i_begin;\n\
                 for (; i + 3u < i_end; i += 4u) {{\n\
                     size_t s0_slot = size_t(i + 0u) * kNumKvHeads + size_t(kv_head);\n\
                     size_t s1_slot = size_t(i + 1u) * kNumKvHeads + size_t(kv_head);\n\
                     size_t s2_slot = size_t(i + 2u) * kNumKvHeads + size_t(kv_head);\n\
                     size_t s3_slot = size_t(i + 3u) * kNumKvHeads + size_t(kv_head);\n\
                     float sc0 = kv_scales[s0_slot], sc1 = kv_scales[s1_slot];\n\
                     float sc2 = kv_scales[s2_slot], sc3 = kv_scales[s3_slot];\n\
                     {}\n\
                     {}\n\
                     {}\n\
                     {}\n\
                     float kf[kElemsPerLane];\n\
                     float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;\n\
                     {}\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) qk0 = fma(q_reg[e], kf[e], qk0);\n\
                     {}\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) qk1 = fma(q_reg[e], kf[e], qk1);\n\
                     {}\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) qk2 = fma(q_reg[e], kf[e], qk2);\n\
                     {}\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) qk3 = fma(q_reg[e], kf[e], qk3);\n\
                     qk0 = simd_sum(qk0) * sc0;\n\
                     qk1 = simd_sum(qk1) * sc1;\n\
                     qk2 = simd_sum(qk2) * sc2;\n\
                     qk3 = simd_sum(qk3) * sc3;\n\
                     float m_new = max(m_w, max(max(qk0, qk1), max(qk2, qk3)));\n\
                     float alpha = (l_w > 0.0f) ? exp2(m_w - m_new) : 0.0f;\n\
                     float w0 = exp2(qk0 - m_new), w1 = exp2(qk1 - m_new);\n\
                     float w2 = exp2(qk2 - m_new), w3 = exp2(qk3 - m_new);\n\
                     {}\n\
                     {}\n\
                     {}\n\
                     {}\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] *= alpha;\n\
                     {}\n\
                     float p0 = w0 * sc0; for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = fma(p0, kf[e], o_acc[e]);\n\
                     {}\n\
                     float p1 = w1 * sc1; for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = fma(p1, kf[e], o_acc[e]);\n\
                     {}\n\
                     float p2 = w2 * sc2; for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = fma(p2, kf[e], o_acc[e]);\n\
                     {}\n\
                     float p3 = w3 * sc3; for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = fma(p3, kf[e], o_acc[e]);\n\
                     l_w = l_w * alpha + (w0 + w1 + w2 + w3);\n\
                     m_w = m_new;\n\
                 }}\n\
                 for (; i < i_end; ++i) {{\n\
                     size_t kv_slot = size_t(i) * kNumKvHeads + size_t(kv_head);\n\
                     float k_sc = kv_scales[kv_slot];\n\
                     {}\n\
                     {}\n\
                     float kf[kElemsPerLane];\n\
                     {}\n\
                     float qk = 0.0f;\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) qk = fma(q_reg[e], kf[e], qk);\n\
                     qk = simd_sum(qk) * k_sc;\n\
                     float m_new = max(m_w, qk);\n\
                     float alpha = (l_w > 0.0f) ? exp2(m_w - m_new) : 0.0f;\n\
                     float w = exp2(qk - m_new);\n\
                     {}\n\
                     float pv_sc = w * k_sc;\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = fma(pv_sc, kf[e], o_acc[e] * alpha);\n\
                     l_w = l_w * alpha + w;\n\
                     m_w = m_new;\n\
                 }}\n\
                 float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;\n\
                 float lse_out = (l_w > 0.0f) ? (m_w * kLn2 + log(l_w)) : -1.0e30f;",
                emit_msl_kv_vec_load(
                    "kr0",
                    &format!("k_cache + s0_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_load(
                    "kr1",
                    &format!("k_cache + s1_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_load(
                    "kr2",
                    &format!("k_cache + s2_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_load(
                    "kr3",
                    &format!("k_cache + s3_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_decode("kr0", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_decode("kr1", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_decode("kr2", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_decode("kr3", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_load(
                    "vr0",
                    &format!("v_cache + s0_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_load(
                    "vr1",
                    &format!("v_cache + s1_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_load(
                    "vr2",
                    &format!("v_cache + s2_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_load(
                    "vr3",
                    &format!("v_cache + s3_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_decode("vr0", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_decode("vr1", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_decode("vr2", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_decode("vr3", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_load(
                    "kr",
                    &format!("k_cache + kv_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_load(
                    "vr",
                    &format!("v_cache + kv_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_decode("kr", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_decode("vr", "kf", kv_enc, elems_per_lane),
            );
        } else {
            let key_vec_load = emit_msl_kv_vec_load(
                "k_raw",
                &format!("k_cache + kv_base + size_t(lane * {elems_per_lane}u)"),
                kv_enc,
                elems_per_lane,
            );
            let val_vec_load = emit_msl_kv_vec_load(
                "v_raw",
                &format!("v_cache + kv_base + size_t(lane * {elems_per_lane}u)"),
                kv_enc,
                elems_per_lane,
            );
            let k_decode = emit_msl_kv_vec_decode("k_raw", "kv_f", kv_enc, elems_per_lane);
            let v_decode = emit_msl_kv_vec_decode("v_raw", "kv_f", kv_enc, elems_per_lane);
            let _ = writeln!(
                out,
                "    for (uint i = i_begin; i < i_end; ++i) {{\n\
                     {phys_t_stmt}\n\
                     size_t kv_slot = size_t(phys_t) * kNumKvHeads + size_t(kv_head);\n\
                     size_t kv_base = kv_slot * kHeadDim;\n\
                     float k_sc = kv_scales[kv_slot];\n\
                     {key_vec_load}\n\
                     {val_vec_load}\n\
                     float kv_f[kElemsPerLane];\n\
                     {k_decode}\n\
                     float qk = 0.0f;\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) qk = fma(q_reg[e], kv_f[e], qk);\n\
                     qk = simd_sum(qk) * (k_sc * p.inv_sqrt_d);\n\
                     {softcap_stmt}\n\
                     float m_new = max(m_w, qk);\n\
                     float alpha = (l_w > 0.0f) ? exp(m_w - m_new) : 0.0f;\n\
                     float pv = exp(qk - m_new);\n\
                     m_w = m_new;\n\
                     l_w = l_w * alpha + pv;\n\
                     {v_decode}\n\
                     float pv_sc = pv * k_sc;\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = fma(pv_sc, kv_f[e], o_acc[e] * alpha);\n\
                 }}\n\
                 float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;\n\
                 float lse_out = (l_w > 0.0f) ? (m_w + log(l_w)) : -1.0e30f;"
            );
        }

        let _ = writeln!(
            out,
            "    for (uint e = 0u; e < kElemsPerLane; ++e) {{\n\
                 uint d = lane * kElemsPerLane + e;\n\
                 float val = o_acc[e] * inv_l;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(float(gate[q_head * kHeadDim + d]));"
            );
        }
        let _ = writeln!(
            out,
            "        uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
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
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (lane == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = lse_out;\n\
             }}\n\
             }}"
        );
        [num_kv_heads as u32, 1, split_kv as u32]
    } else if fast_vec && gqa_group_shared {
        let q_pairs = elems_per_lane / 2;
        let q_load_code = match elems_per_lane {
            2 => "q_bf16x2[g][0] = *((device const uint*)(q + (q_head_base + g) * kHeadDim + lane * 2u));".to_owned(),
            4 => "{\n\
                  uint2 _qv = *((device const uint2*)(q + (q_head_base + g) * kHeadDim + lane * 4u));\n\
                  q_bf16x2[g][0] = _qv.x; q_bf16x2[g][1] = _qv.y;\n\
                  }".to_owned(),
            8 => "{\n\
                  uint4 _qv = *((device const uint4*)(q + (q_head_base + g) * kHeadDim + lane * 8u));\n\
                  q_bf16x2[g][0] = _qv.x; q_bf16x2[g][1] = _qv.y; q_bf16x2[g][2] = _qv.z; q_bf16x2[g][3] = _qv.w;\n\
                  }".to_owned(),
            16 => "{\n\
                   device const uint4* _qp = (device const uint4*)(q + (q_head_base + g) * kHeadDim + lane * 16u);\n\
                   uint4 _qv0 = _qp[0]; uint4 _qv1 = _qp[1];\n\
                   q_bf16x2[g][0] = _qv0.x; q_bf16x2[g][1] = _qv0.y; q_bf16x2[g][2] = _qv0.z; q_bf16x2[g][3] = _qv0.w;\n\
                   q_bf16x2[g][4] = _qv1.x; q_bf16x2[g][5] = _qv1.y; q_bf16x2[g][6] = _qv1.z; q_bf16x2[g][7] = _qv1.w;\n\
                   }".to_owned(),
            _ => unreachable!(),
        };
        let key_vec_load = emit_msl_kv_vec_load(
            "k_raw",
            &format!("k_cache + kv_base + size_t(lane * {elems_per_lane}u)"),
            kv_enc,
            elems_per_lane,
        );
        let val_vec_load = emit_msl_kv_vec_load(
            "v_raw",
            &format!("v_cache + kv_base + size_t(lane * {elems_per_lane}u)"),
            kv_enc,
            elems_per_lane,
        );
        let k_decode = emit_msl_kv_vec_decode("k_raw", "kv_f", kv_enc, elems_per_lane);
        let v_decode = emit_msl_kv_vec_decode("v_raw", "kv_f", kv_enc, elems_per_lane);

        let _ = writeln!(
            out,
            "    constexpr uint kElemsPerLane = {elems_per_lane}u;\n\
             constexpr uint kQPairs = {q_pairs}u;\n\
             uint kv_head = tgid.x;\n\
             if (kv_head >= kNumKvHeads) return;\n\
             uint q_head_base = kv_head * kGqaRatio;\n\
             uint q_bf16x2[kGqaRatio][kQPairs];\n\
             float o_acc[kGqaRatio][kElemsPerLane];\n\
             float m_w[kGqaRatio];\n\
             float l_w[kGqaRatio];\n\
             for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                 {q_load_code}\n\
                 m_w[g] = -1.0e30f;\n\
                 l_w[g] = 0.0f;\n\
                 for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[g][e] = 0.0f;\n\
             }}\n\
             for (uint i = i_begin + warp_id; i < i_end; i += kNumWarps) {{\n\
                 {phys_t_stmt}\n\
                 size_t kv_slot = size_t(phys_t) * kNumKvHeads + size_t(kv_head);\n\
                 size_t kv_base = kv_slot * kHeadDim;\n\
                 float k_sc = kv_scales[kv_slot];\n\
                 float qk_scale = k_sc * p.inv_sqrt_d;\n\
                 {key_vec_load}\n\
                 {val_vec_load}\n\
                 float kv_f[kElemsPerLane];\n\
                 {k_decode}\n\
                 float qk_arr[kGqaRatio];\n\
                 for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                     float qk = 0.0f;\n\
                     for (uint pp = 0u; pp < kQPairs; ++pp) {{\n\
                         qk = fma(bf16_lo(q_bf16x2[g][pp]), kv_f[pp * 2u], qk);\n\
                         qk = fma(bf16_hi(q_bf16x2[g][pp]), kv_f[pp * 2u + 1u], qk);\n\
                     }}\n\
                     qk = simd_sum(qk) * qk_scale;\n\
                     {softcap_stmt}\n\
                     qk_arr[g] = qk;\n\
                 }}\n\
                 {v_decode}\n\
                 for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                     float qk = qk_arr[g];\n\
                     float m_old = m_w[g];\n\
                     float m_new = max(m_old, qk);\n\
                     float alpha = exp(m_old - m_new);\n\
                     float pv = exp(qk - m_new);\n\
                     m_w[g] = m_new;\n\
                     l_w[g] = l_w[g] * alpha + pv;\n\
                     float pv_sc = pv * k_sc;\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) {{\n\
                         o_acc[g][e] = fma(pv_sc, kv_f[e], o_acc[g][e] * alpha);\n\
                     }}\n\
                 }}\n\
             }}\n\
             threadgroup float o_smem[kNumWarps * kHeadDim];\n\
             threadgroup float m_smem[kNumWarps];\n\
             threadgroup float l_smem[kNumWarps];\n\
             for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                 if (lane == 0u) {{\n\
                     m_smem[warp_id] = m_w[g];\n\
                     l_smem[warp_id] = l_w[g];\n\
                 }}\n\
                 for (uint e = 0u; e < kElemsPerLane; ++e) {{\n\
                     o_smem[warp_id * kHeadDim + lane * kElemsPerLane + e] = o_acc[g][e];\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float m_global = -1.0e30f;\n\
                 for (uint w = 0u; w < kNumWarps; ++w) {{\n\
                     if (l_smem[w] > 0.0f) m_global = max(m_global, m_smem[w]);\n\
                 }}\n\
                 float sc_w[kNumWarps];\n\
                 float l_global = 0.0f;\n\
                 for (uint w = 0u; w < kNumWarps; ++w) {{\n\
                     sc_w[w] = (l_smem[w] > 0.0f) ? exp(m_smem[w] - m_global) : 0.0f;\n\
                     l_global += l_smem[w] * sc_w[w];\n\
                 }}\n\
                 float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;\n\
                 uint q_head = q_head_base + g;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     float acc = 0.0f;\n\
                     for (uint w = 0u; w < kNumWarps; ++w) {{\n\
                         acc = fma(o_smem[w * kHeadDim + d], sc_w[w], acc);\n\
                     }}\n\
                     float val = acc * inv_l;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(float(gate[q_head * kHeadDim + d]));"
            );
        }
        let _ = writeln!(
            out,
            "        uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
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
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_global + log(max(l_global, 1.0e-30f));\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             }}"
        );
        [num_kv_heads as u32, 1, split_kv as u32]
    } else if fast_vec {
        let q_load = emit_msl_kv_vec_load(
            "q_raw",
            &format!("q + q_head * kHeadDim + lane * {elems_per_lane}u"),
            QuantEncoding::Bf16,
            elems_per_lane,
        );
        let q_decode =
            emit_msl_kv_vec_decode("q_raw", "q_reg", QuantEncoding::Bf16, elems_per_lane);
        let key_vec_load = emit_msl_kv_vec_load(
            "k_raw",
            &format!("k_cache + kv_base + size_t(lane * {elems_per_lane}u)"),
            kv_enc,
            elems_per_lane,
        );
        let val_vec_load = emit_msl_kv_vec_load(
            "v_raw",
            &format!("v_cache + kv_base + size_t(lane * {elems_per_lane}u)"),
            kv_enc,
            elems_per_lane,
        );
        let k_decode = emit_msl_kv_vec_decode("k_raw", "kv_f", kv_enc, elems_per_lane);
        let v_decode = emit_msl_kv_vec_decode("v_raw", "kv_f", kv_enc, elems_per_lane);

        let _ = writeln!(
            out,
            "    constexpr uint kElemsPerLane = {elems_per_lane}u;\n\
             uint q_head = tgid.x;\n\
             if (q_head >= kNumQHeads) return;\n\
             uint kv_head = q_head / kGqaRatio;\n\
             {q_load}\n\
             float q_reg[kElemsPerLane];\n\
             {q_decode}\n\
             float o_acc[kElemsPerLane];\n\
             for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = 0.0f;\n\
             float m_w = -1.0e30f;\n\
             float l_w = 0.0f;\n\
             for (uint i = i_begin + warp_id; i < i_end; i += kNumWarps) {{\n\
                 {phys_t_stmt}\n\
                 size_t kv_slot = size_t(phys_t) * kNumKvHeads + size_t(kv_head);\n\
                 size_t kv_base = kv_slot * kHeadDim;\n\
                 float k_sc = kv_scales[kv_slot];\n\
                 {key_vec_load}\n\
                 {val_vec_load}\n\
                 float kv_f[kElemsPerLane];\n\
                 {k_decode}\n\
                 float qk = 0.0f;\n\
                 for (uint e = 0u; e < kElemsPerLane; ++e) {{\n\
                     qk = fma(q_reg[e], kv_f[e], qk);\n\
                 }}\n\
                 qk = simd_sum(qk) * (k_sc * p.inv_sqrt_d);\n\
                 {softcap_stmt}\n\
                 float m_new = max(m_w, qk);\n\
                 float alpha = exp(m_w - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 m_w = m_new;\n\
                 l_w = l_w * alpha + pv;\n\
                 {v_decode}\n\
                 float pv_sc = pv * k_sc;\n\
                 for (uint e = 0u; e < kElemsPerLane; ++e) {{\n\
                     o_acc[e] = fma(pv_sc, kv_f[e], o_acc[e] * alpha);\n\
                 }}\n\
             }}\n\
             threadgroup float o_smem[kNumWarps * kHeadDim];\n\
             threadgroup float m_smem[kNumWarps];\n\
             threadgroup float l_smem[kNumWarps];\n\
             if (lane == 0u) {{\n\
                 m_smem[warp_id] = m_w;\n\
                 l_smem[warp_id] = l_w;\n\
             }}\n\
             for (uint e = 0u; e < kElemsPerLane; ++e) {{\n\
                 o_smem[warp_id * kHeadDim + lane * kElemsPerLane + e] = o_acc[e];\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float m_global = -1.0e30f;\n\
             for (uint w = 0u; w < kNumWarps; ++w) {{\n\
                 if (l_smem[w] > 0.0f) m_global = max(m_global, m_smem[w]);\n\
             }}\n\
             float sc_w[kNumWarps];\n\
             float l_global = 0.0f;\n\
             for (uint w = 0u; w < kNumWarps; ++w) {{\n\
                 sc_w[w] = (l_smem[w] > 0.0f) ? exp(m_smem[w] - m_global) : 0.0f;\n\
                 l_global += l_smem[w] * sc_w[w];\n\
             }}\n\
             float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 float acc = 0.0f;\n\
                 for (uint w = 0u; w < kNumWarps; ++w) {{\n\
                     acc = fma(o_smem[w * kHeadDim + d], sc_w[w], acc);\n\
                 }}\n\
                 float val = acc * inv_l;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(float(gate[q_head * kHeadDim + d]));"
            );
        }
        let _ = writeln!(
            out,
            "        uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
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
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_global + log(max(l_global, 1.0e-30f));\n\
             }}\n\
             }}"
        );
        [num_q_heads as u32, 1, split_kv as u32]
    } else if gqa_group_shared {
        let _ = writeln!(
            out,
            "    uint kv_head = tgid.x;\n\
             if (kv_head >= kNumKvHeads) return;\n\
             uint q_head_base = kv_head * kGqaRatio;\n\
             threadgroup float q_smem[kGqaRatio * kHeadDim];\n\
             threadgroup float o_smem[kGqaRatio * kHeadDim];\n\
             threadgroup float k_smem[kHeadDim];\n\
             threadgroup float v_smem[kHeadDim];\n\
             threadgroup float m_smem[kGqaRatio];\n\
             threadgroup float l_smem[kGqaRatio];\n\
             for (uint idx = tid; idx < kGqaRatio * kHeadDim; idx += {threads}u) {{\n\
                 uint g = idx / kHeadDim;\n\
                 uint d = idx - g * kHeadDim;\n\
                 q_smem[idx] = float(q[(q_head_base + g) * kHeadDim + d]);\n\
                 o_smem[idx] = 0.0f;\n\
             }}\n\
             if (tid < kGqaRatio) {{\n\
                 m_smem[tid] = -1.0e30f;\n\
                 l_smem[tid] = 0.0f;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             for (uint i = i_begin; i < i_end; ++i) {{\n\
                 {phys_t_stmt}\n\
                 size_t kv_base = (size_t(phys_t) * kNumKvHeads + size_t(kv_head)) * kHeadDim;\n\
                 float k_sc = kv_scales[size_t(phys_t) * kNumKvHeads + size_t(kv_head)];\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     k_smem[d] = {kv_load}(k_cache[kv_base + d]) * k_sc;\n\
                     v_smem[d] = {kv_load}(v_cache[kv_base + d]) * k_sc;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 for (uint g = warp_id; g < kGqaRatio; g += num_warps) {{\n\
                     float qk = 0.0f;\n\
                     for (uint d = lane; d < kHeadDim; d += 32u) {{\n\
                         qk = fma(q_smem[g * kHeadDim + d], k_smem[d], qk);\n\
                     }}\n\
                     qk = simd_sum(qk) * p.inv_sqrt_d;\n\
                     {softcap_stmt}\n\
                     float m_old = m_smem[g];\n\
                     float l_old = l_smem[g];\n\
                     float m_new = max(m_old, qk);\n\
                     float alpha = exp(m_old - m_new);\n\
                     float pv = exp(qk - m_new);\n\
                     for (uint d = lane; d < kHeadDim; d += 32u) {{\n\
                         o_smem[g * kHeadDim + d] = fma(pv, v_smem[d], o_smem[g * kHeadDim + d] * alpha);\n\
                     }}\n\
                     if (lane == 0u) {{\n\
                         m_smem[g] = m_new;\n\
                         l_smem[g] = l_old * alpha + pv;\n\
                     }}\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             for (uint idx = tid; idx < kGqaRatio * kHeadDim; idx += {threads}u) {{\n\
                 uint g = idx / kHeadDim;\n\
                 uint d = idx - g * kHeadDim;\n\
                 uint q_head = q_head_base + g;\n\
                 float l_g = l_smem[g];\n\
                 float val = (l_g > 0.0f) ? (o_smem[idx] / l_g) : 0.0f;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(float(gate[q_head * kHeadDim + d]));"
            );
        }
        let _ = writeln!(
            out,
            "        uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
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
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid < kGqaRatio) {{\n\
                 uint q_head = q_head_base + tid;\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_smem[tid] + log(max(l_smem[tid], 1.0e-30f));\n\
             }}\n\
             }}"
        );
        [num_kv_heads as u32, 1, split_kv as u32]
    } else {
        let _ = writeln!(
            out,
            "    uint q_head = tgid.x;\n\
             if (q_head >= kNumQHeads) return;\n\
             uint kv_head = q_head / kGqaRatio;\n\
             threadgroup float q_smem[kHeadDim];\n\
             threadgroup float o_smem[kHeadDim];\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 q_smem[d] = float(q[q_head * kHeadDim + d]);\n\
                 o_smem[d] = 0.0f;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float m_i = -1.0e30f;\n\
             float l_i = 0.0f;\n\
             for (uint i = i_begin; i < i_end; ++i) {{\n\
                 {phys_t_stmt}\n\
                 size_t kv_base = (size_t(phys_t) * kNumKvHeads + size_t(kv_head)) * kHeadDim;\n\
                 float k_sc = kv_scales[size_t(phys_t) * kNumKvHeads + size_t(kv_head)];\n\
                 float qk = 0.0f;\n\
                 for (uint d = lane; d < kHeadDim; d += 32u) {{\n\
                     qk = fma(q_smem[d], {kv_load}(k_cache[kv_base + d]) * k_sc, qk);\n\
                 }}\n\
                 qk = simd_sum(qk) * p.inv_sqrt_d;\n\
                 {softcap_stmt}\n\
                 float m_new = max(m_i, qk);\n\
                 float alpha = exp(m_i - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 l_i = l_i * alpha + pv;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     o_smem[d] = fma(pv, {kv_load}(v_cache[kv_base + d]) * k_sc, o_smem[d] * alpha);\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;\n\
                 float val = (l_i > 0.0f) ? (o_smem[d] / l_i) : 0.0f;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(float(gate[q_head * kHeadDim + d]));"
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
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_i + log(max(l_i, 1.0e-30f));\n\
             }}\n\
             }}"
        );
        [num_q_heads as u32, 1, split_kv as u32]
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::AttentionSplitReduce fields directly for SIMD+float4 MSL codegen."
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
    req: EpilogueRequirements,
) -> [u32; 3] {
    let out_ty = out_enc.metal_storage_type();
    let threads = program.schedule.block_threads;
    let gate_arg = if output_gate {
        "    device const bfloat* gate [[buffer(3)]],\n    constant "
    } else {
        "    constant "
    };
    let params_buf = if output_gate { 4 } else { 3 };
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint num_splits;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const float* out_partial [[buffer(0)]],\n\
             device const float* lse_partial [[buffer(1)]],\n\
             device {out_ty}* out [[buffer(2)]],\n\
         {gate_arg}{sym}_params& p [[buffer({params_buf})]],\n\
             uint q_head [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{"
    );
    let _ = writeln!(
        out,
        "    constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumQHeads = {num_q_heads}u;\n\
             constexpr uint kMaxSplits = {split_kv}u;\n\
             if (q_head >= kNumQHeads) return;\n\
             uint splits = (p.num_splits > 0u) ? p.num_splits : kMaxSplits;\n\
             threadgroup float w_smem[64];\n\
             threadgroup float s_inv_sum;\n\
             threadgroup float s_m_max;\n\
             if (sg == 0u) {{\n\
                 if (splits <= 64u) {{\n\
                     float l0 = (lane < splits) ? lse_partial[lane * kNumQHeads + q_head] : -1.0e30f;\n\
                     float l1 = (lane + 32u < splits) ? lse_partial[(lane + 32u) * kNumQHeads + q_head] : -1.0e30f;\n\
                     float m_max = simd_max(max(l0, l1));\n\
                     float e0 = (lane < splits && l0 > -1.0e29f) ? exp(l0 - m_max) : 0.0f;\n\
                     float e1 = (lane + 32u < splits && l1 > -1.0e29f) ? exp(l1 - m_max) : 0.0f;\n\
                     float sum_exp = simd_sum(e0 + e1);\n\
                     float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;\n\
                     if (lane < splits) w_smem[lane] = e0 * inv_sum;\n\
                     if (lane + 32u < splits) w_smem[lane + 32u] = e1 * inv_sum;\n\
                     if (lane == 0u) {{ s_inv_sum = inv_sum; s_m_max = m_max; }}\n\
                 }} else if (lane == 0u) {{\n\
                     float m_max = -1.0e30f;\n\
                     for (uint s = 0u; s < splits; ++s) {{\n\
                         m_max = max(m_max, lse_partial[s * kNumQHeads + q_head]);\n\
                     }}\n\
                     float sum_exp = 0.0f;\n\
                     for (uint s = 0u; s < splits; ++s) {{\n\
                         sum_exp += exp(lse_partial[s * kNumQHeads + q_head] - m_max);\n\
                     }}\n\
                     s_inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;\n\
                     s_m_max = m_max;\n\
                 }}\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float inv_sum = s_inv_sum;\n\
             float m_max = s_m_max;"
    );
    let gate_vec4 = if output_gate {
        "        float4 g4 = float4(*((device const bfloat4*)(gate + q_head * kHeadDim + d0)));\n\
                 v4 *= 1.0f / (1.0f + exp(-g4));\n"
    } else {
        ""
    };
    let gate_scalar = if output_gate {
        "        val *= 1.0f / (1.0f + exp(-float(gate[out_idx])));\n"
    } else {
        ""
    };
    if head_dim.is_multiple_of(4) {
        let _ = writeln!(
            out,
            "    uint vec_n = kHeadDim >> 2;\n\
             for (uint vi = tid; vi < vec_n; vi += {threads}u) {{\n\
                 uint d0 = vi << 2;\n\
                 float4 v4 = float4(0.0f);\n\
                 if (splits <= 64u) {{\n\
                     for (uint s = 0u; s < splits; ++s) {{\n\
                         v4 = fma(float4(w_smem[s]), *((device const float4*)(out_partial + (s * kNumQHeads + q_head) * kHeadDim + d0)), v4);\n\
                     }}\n\
                 }} else {{\n\
                     for (uint s = 0u; s < splits; ++s) {{\n\
                         float w = exp(lse_partial[s * kNumQHeads + q_head] - m_max) * inv_sum;\n\
                         v4 = fma(float4(w), *((device const float4*)(out_partial + (s * kNumQHeads + q_head) * kHeadDim + d0)), v4);\n\
                     }}\n\
                 }}\n\
             {gate_vec4}\
                 float vals[4] = {{ v4.x, v4.y, v4.z, v4.w }};\n\
                 for (uint c = 0u; c < 4u; ++c) {{\n\
                     float val = vals[c];\n\
                     uint out_idx = q_head * kHeadDim + d0 + c;"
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
            indent: "            ",
        };
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(out, "        }}\n    }}\n}}");
    } else {
        let _ = writeln!(
            out,
            "    for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 float val = 0.0f;\n\
                 if (splits <= 64u) {{\n\
                     for (uint s = 0u; s < splits; ++s) {{\n\
                         val = fma(w_smem[s], out_partial[(s * kNumQHeads + q_head) * kHeadDim + d], val);\n\
                     }}\n\
                 }} else {{\n\
                     for (uint s = 0u; s < splits; ++s) {{\n\
                         float w = exp(lse_partial[s * kNumQHeads + q_head] - m_max) * inv_sum;\n\
                         val = fma(w, out_partial[(s * kNumQHeads + q_head) * kHeadDim + d], val);\n\
                     }}\n\
                 }}\n\
                 uint out_idx = q_head * kHeadDim + d;\n\
             {gate_scalar}"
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
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(out, "    }}\n}}");
    }
    [num_q_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits FlashAttention-2 simdgroup_matrix tiled prefill and fallback MSL kernels."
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
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let threads = program.schedule.block_threads;
    let threads_usize = threads as usize;
    let num_sgs = (threads_usize / 32).max(1);
    let use_flash = head_dim.is_multiple_of(8)
        && head_dim <= 256
        && threads_usize >= 128
        && threads_usize.is_multiple_of(32);

    let softcap_stmt = if let Some(cap) = logit_softcap {
        format!("qk = {cap:?}f * tanh(qk / {cap:?}f);")
    } else {
        String::new()
    };

    if use_flash {
        let use_reg_flash = ((head_dim == 64 || head_dim == 128) && threads_usize == 128)
            || (head_dim == 256 && (threads_usize == 128 || threads_usize == 256));
        if use_reg_flash {
            // Register-resident FlashAttention-2 (zero o_smem, coalesced uint2 loads, lazy O-rescale):
            // - D=64/128 @ 128t (4 sgs): Br=16, Bc=32, 2x2 sg grid (8x(D/2) per sg, 4/8 accs, 15.2 KB SMEM)
            // - D=256 @ 256t (8 sgs): Br=16, Bc=32, 2x4 sg grid (8x64 per sg, 8 accs, 27.2 KB SMEM)
            // - D=256 @ 128t (4 sgs): Br=8,  Bc=32, 1x4 sg grid (8x64 per sg, 8 accs, 21.6 KB SMEM)
            let is_d256 = head_dim == 256;
            let br: usize = if is_d256 && threads_usize == 128 {
                8
            } else {
                16
            };
            let bc: usize = 32;
            let sg_d_width = if is_d256 { 64 } else { head_dim / 2 };
            let sg_d_tiles = sg_d_width / 8;
            let d_vec4 = head_dim / 4;
            let q_vec4_total = br * d_vec4;
            let kv_vec4_total = bc * d_vec4;
            let (sg_row_expr, sg_dim_expr, sg_kc_expr) = if is_d256 {
                if threads_usize == 256 {
                    (
                        "(sg >> 2) * 8u",
                        "(sg & 3u) * 64u".to_owned(),
                        "(sg & 3u) * 8u",
                    )
                } else {
                    ("0u", "sg * 64u".to_owned(), "sg * 8u")
                }
            } else {
                (
                    "(sg >> 1) * 8u",
                    format!("(sg & 1u) * {sg_d_width}u"),
                    "(sg & 1u) * 16u",
                )
            };

            let kv_block_end_expr = if causal {
                "min(p.seq_kv, p.q_offset + min(q0 + kBr, p.seq_q))"
            } else {
                "p.seq_kv"
            };
            let kv_block_start_expr = if let Some(win) = sliding_window {
                format!(
                    "(((p.q_offset + q0 + 1u) > {win}u) ? (p.q_offset + q0 + 1u - {win}u) : 0u)"
                )
            } else {
                "0u".to_owned()
            };
            let valid_cond = match (causal, sliding_window) {
                (true, Some(win)) => format!(
                    "(q_pos < p.seq_q) && (kv_pos < p.seq_kv) && (kv_pos <= p.q_offset + q_pos) && (kv_pos + {win}u > p.q_offset + q_pos)"
                ),
                (true, None) => {
                    "(q_pos < p.seq_q) && (kv_pos < p.seq_kv) && (kv_pos <= p.q_offset + q_pos)"
                        .to_owned()
                }
                (false, Some(win)) => format!(
                    "(q_pos < p.seq_q) && (kv_pos < p.seq_kv) && (kv_pos + {win}u > p.seq_kv)"
                ),
                (false, None) => "(q_pos < p.seq_q) && (kv_pos < p.seq_kv)".to_owned(),
            };

            let _ = writeln!(
                out,
                "struct {sym}_params {{\n\
                     uint seq_q;\n\
                     uint seq_kv;\n\
                     uint q_offset;\n\
                     float inv_sqrt_d;\n\
                 }};\n\
                 \n\
                 // Register-resident FlashAttention-2 prefill (Br={br}, Bc={bc}, zero o_smem, uint2 loads).\n\
                 kernel void {sym}(\n\
                     device const bfloat* q [[buffer(0)]],\n\
                     device const bfloat* k [[buffer(1)]],\n\
                     device const bfloat* v [[buffer(2)]],\n\
                     device float* out [[buffer(3)]],\n\
                     constant {sym}_params& p [[buffer(4)]],\n\
                     uint3 tgid [[threadgroup_position_in_grid]],\n\
                     uint tid [[thread_index_in_threadgroup]],\n\
                     uint sg [[simdgroup_index_in_threadgroup]],\n\
                     uint lane [[thread_index_in_simdgroup]]\n\
                 ) {{\n\
                     constexpr uint kHeadDim = {head_dim}u;\n\
                     constexpr uint kDVec4 = {d_vec4}u;\n\
                     constexpr uint kNumQHeads = {num_q_heads}u;\n\
                     constexpr uint kNumKvHeads = {num_kv_heads}u;\n\
                     constexpr uint kGqaRatio = kNumQHeads / kNumKvHeads;\n\
                     constexpr uint kBr = {br}u;\n\
                     constexpr uint kBc = {bc}u;\n\
                     uint q_head = tgid.x;\n\
                     uint q0 = tgid.y * kBr;\n\
                     if (q_head >= kNumQHeads || q0 >= p.seq_q) return;\n\
                     uint kv_head = q_head / kGqaRatio;\n\
                     threadgroup half q_smem[kBr * kHeadDim];\n\
                     threadgroup half kv_smem[kBc * kHeadDim];\n\
                     threadgroup float s_smem[kBr * kBc];\n\
                     threadgroup half p_smem[kBr * kBc];\n\
                     threadgroup float m_smem[kBr];\n\
                     threadgroup float l_smem[kBr];\n\
                     threadgroup float alpha_smem[kBr];\n\
                     threadgroup half4* q_smem4 = (threadgroup half4*)q_smem;\n\
                     threadgroup half4* kv_smem4 = (threadgroup half4*)kv_smem;\n\
                     for (uint idx = tid; idx < {q_vec4_total}u; idx += {threads}u) {{\n\
                         uint r = idx / kDVec4;\n\
                         uint d4 = (idx - r * kDVec4) << 2;\n\
                         uint qp = q0 + r;\n\
                         q_smem4[idx] = (qp < p.seq_q)\n\
                             ? half4(bf16x4_to_f4(*((device const uint2*)(q + (size_t(qp) * kNumQHeads + q_head) * kHeadDim + d4))))\n\
                             : half4(0.0h);\n\
                     }}\n\
                     if (tid < kBr) {{\n\
                         m_smem[tid] = -1.0e30f;\n\
                         l_smem[tid] = 0.0f;\n\
                         alpha_smem[tid] = 1.0f;\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     uint sg_r = {sg_row_expr};\n\
                     uint sg_d = {sg_dim_expr};\n\
                     uint sg_kc = {sg_kc_expr};\n\
                     threadgroup float* w_scratch = s_smem + sg * 64u;"
            );
            for k in 0..sg_d_tiles {
                let _ = writeln!(
                    out,
                    "    simdgroup_float8x8 acc_{k} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
                );
            }
            let _ = writeln!(
                out,
                "    uint kv_block_start = {kv_block_start_expr};\n\
                 uint kv_block_end = {kv_block_end_expr};\n\
                 for (uint kv0 = kv_block_start; kv0 < kv_block_end; kv0 += kBc) {{\n\
                     // Stage K tile [32, kHeadDim] via coalesced uint2 loads.\n\
                     for (uint idx = tid; idx < {kv_vec4_total}u; idx += {threads}u) {{\n\
                         uint c = idx / kDVec4;\n\
                         uint d4 = (idx - c * kDVec4) << 2;\n\
                         uint kp = kv0 + c;\n\
                         kv_smem4[idx] = (kp < kv_block_end)\n\
                             ? half4(bf16x4_to_f4(*((device const uint2*)(k + (size_t(kp) * kNumKvHeads + kv_head) * kHeadDim + d4))))\n\
                             : half4(0.0h);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);"
            );
            if is_d256 {
                let _ = writeln!(
                    out,
                    "        // Phase 1: S [kBr, 32] = Q @ K^T (1 8x8 tile per warp across 4 D-splits).\n\
                     simdgroup_float8x8 s_acc_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     for (uint kk = 0u; kk < kHeadDim; kk += 8u) {{\n\
                         simdgroup_half8x8 mq, mk0;\n\
                         simdgroup_load(mq, q_smem + sg_r * kHeadDim + kk, kHeadDim);\n\
                         simdgroup_load(mk0, kv_smem + sg_kc * kHeadDim + kk, kHeadDim, ulong2(0), true);\n\
                         simdgroup_multiply_accumulate(s_acc_0, mq, mk0, s_acc_0);\n\
                     }}\n\
                     simdgroup_store(s_acc_0, s_smem + sg_r * 32u + sg_kc, 32u);"
                );
            } else {
                let _ = writeln!(
                    out,
                    "        // Phase 1: S [16, 32] = Q @ K^T (2x mq reuse per warp).\n\
                     simdgroup_float8x8 s_acc_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     simdgroup_float8x8 s_acc_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     for (uint kk = 0u; kk < kHeadDim; kk += 8u) {{\n\
                         simdgroup_half8x8 mq, mk0, mk1;\n\
                         simdgroup_load(mq, q_smem + sg_r * kHeadDim + kk, kHeadDim);\n\
                         simdgroup_load(mk0, kv_smem + sg_kc * kHeadDim + kk, kHeadDim, ulong2(0), true);\n\
                         simdgroup_load(mk1, kv_smem + (sg_kc + 8u) * kHeadDim + kk, kHeadDim, ulong2(0), true);\n\
                         simdgroup_multiply_accumulate(s_acc_0, mq, mk0, s_acc_0);\n\
                         simdgroup_multiply_accumulate(s_acc_1, mq, mk1, s_acc_1);\n\
                     }}\n\
                     simdgroup_store(s_acc_0, s_smem + sg_r * 32u + sg_kc, 32u);\n\
                     simdgroup_store(s_acc_1, s_smem + sg_r * 32u + sg_kc + 8u, 32u);"
                );
            }
            let _ = writeln!(
                out,
                "        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 // Phase 2: Online softmax (1 warp per row, 32 lanes = 32 KV cols) + overlap V load.\n\
                 for (uint r = sg; r < kBr; r += {num_sgs}u) {{\n\
                     uint q_pos = q0 + r;\n\
                     uint kv_pos = kv0 + lane;\n\
                     bool valid = {valid_cond};\n\
                     float qk = valid ? (s_smem[r * 32u + lane] * p.inv_sqrt_d) : -1.0e30f;\n\
                     {softcap_stmt}\n\
                     if (!valid) qk = -1.0e30f;\n\
                     float m_tile = simd_max(qk);\n\
                     float m_old = m_smem[r];\n\
                     float l_old = l_smem[r];\n\
                     float alpha = 1.0f;\n\
                     float pv = 0.0f;\n\
                     float m_new = m_old;\n\
                     float l_new = l_old;\n\
                     if (m_tile > -1.0e29f) {{\n\
                         m_new = max(m_old, m_tile);\n\
                         alpha = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;\n\
                         pv = valid ? exp(qk - m_new) : 0.0f;\n\
                         l_new = l_old * alpha + simd_sum(pv);\n\
                     }}\n\
                     p_smem[r * 32u + lane] = half(pv);\n\
                     if (lane == 0u) {{\n\
                         m_smem[r] = m_new;\n\
                         l_smem[r] = l_new;\n\
                         alpha_smem[r] = alpha;\n\
                     }}\n\
                 }}\n\
                 for (uint idx = tid; idx < {kv_vec4_total}u; idx += {threads}u) {{\n\
                     uint c = idx / kDVec4;\n\
                     uint d4 = (idx - c * kDVec4) << 2;\n\
                     uint kp = kv0 + c;\n\
                     kv_smem4[idx] = (kp < kv_block_end)\n\
                         ? half4(bf16x4_to_f4(*((device const uint2*)(v + (size_t(kp) * kNumKvHeads + kv_head) * kHeadDim + d4))))\n\
                         : half4(0.0h);\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 // Phase 3: Lazy O-rescale via aliased s_smem + O += P @ V.\n\
                 bool need_rescale = (kv0 > kv_block_start) && (\n\
                     alpha_smem[sg_r + 0u] < 0.999999f || alpha_smem[sg_r + 1u] < 0.999999f ||\n\
                     alpha_smem[sg_r + 2u] < 0.999999f || alpha_smem[sg_r + 3u] < 0.999999f ||\n\
                     alpha_smem[sg_r + 4u] < 0.999999f || alpha_smem[sg_r + 5u] < 0.999999f ||\n\
                     alpha_smem[sg_r + 6u] < 0.999999f || alpha_smem[sg_r + 7u] < 0.999999f);\n\
                 if (need_rescale) {{\n\
                     uint r0 = lane >> 3;\n\
                     uint c0 = lane & 7u;\n\
                     float a0 = alpha_smem[sg_r + r0];\n\
                     float a1 = alpha_smem[sg_r + r0 + 4u];"
            );
            for k in 0..sg_d_tiles {
                let _ = writeln!(
                    out,
                    "            simdgroup_store(acc_{k}, w_scratch, 8u);\n\
                     simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     w_scratch[r0 * 8u + c0] *= a0;\n\
                     w_scratch[(r0 + 4u) * 8u + c0] *= a1;\n\
                     simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     simdgroup_load(acc_{k}, w_scratch, 8u);"
                );
            }
            let _ = writeln!(
                out,
                "        }}\n\
                 for (uint kk = 0u; kk < 32u; kk += 8u) {{\n\
                     simdgroup_half8x8 mp, mv;\n\
                     simdgroup_load(mp, p_smem + sg_r * 32u + kk, 32u);"
            );
            for k in 0..sg_d_tiles {
                let off = k * 8;
                let _ = writeln!(
                    out,
                    "            simdgroup_load(mv, kv_smem + kk * kHeadDim + sg_d + {off}u, kHeadDim);\n\
                     simdgroup_multiply_accumulate(acc_{k}, mp, mv, acc_{k});"
                );
            }
            let _ = writeln!(
                out,
                "        }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}"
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
                indent: "                ",
            };
            let epilogue_src = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
            for k in 0..sg_d_tiles {
                let off = k * 8;
                let _ = writeln!(
                    out,
                    "    {{\n\
                     simdgroup_store(acc_{k}, w_scratch, 8u);\n\
                     simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     for (uint e = 0u; e < 2u; ++e) {{\n\
                         uint idx = lane + e * 32u;\n\
                         uint r = sg_r + (idx >> 3);\n\
                         uint d = sg_d + {off}u + (idx & 7u);\n\
                         uint qp = q0 + r;\n\
                         if (qp < p.seq_q) {{\n\
                             float l_r = l_smem[r];\n\
                             float val = (l_r > 0.0f) ? (w_scratch[idx] / l_r) : 0.0f;\n\
                             size_t out_idx = (size_t(qp) * kNumQHeads + q_head) * kHeadDim + d;"
                );
                out.push_str(&epilogue_src);
                let _ = writeln!(
                    out,
                    "            }}\n\
                     }}\n\
                     simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }}"
                );
            }
            let _ = writeln!(out, "}}");
            return [
                num_q_heads as u32,
                program.schedule.tile_m.div_ceil(br as u32).max(1),
                1,
            ];
        }

        // Choose (Br, Bc) to stay safely under Apple GPU's 32 KB threadgroup memory budget.
        let (br, bc): (usize, usize) = if head_dim <= 128 { (16, 32) } else { (8, 16) };
        let pad_d = head_dim + 8;
        let q_tiles = br / 8;
        let kv_tiles = bc / 8;
        let d_tiles = head_dim / 8;
        let score_tiles = q_tiles * kv_tiles;
        let out_tiles = q_tiles * d_tiles;

        let kv_block_end_expr = if causal {
            "min(p.seq_kv, p.q_offset + min(q0 + kBr, p.seq_q))"
        } else {
            "p.seq_kv"
        };
        let kv_block_start_expr = if let Some(win) = sliding_window {
            format!("(((p.q_offset + q0 + 1u) > {win}u) ? (p.q_offset + q0 + 1u - {win}u) : 0u)")
        } else {
            "0u".to_owned()
        };
        let valid_cond = match (causal, sliding_window) {
            (true, Some(win)) => format!(
                "(lane < kBc) && (q_pos < p.seq_q) && (kv_pos < p.seq_kv) && (kv_pos <= p.q_offset + q_pos) && (kv_pos + {win}u > p.q_offset + q_pos)"
            ),
            (true, None) => {
                "(lane < kBc) && (q_pos < p.seq_q) && (kv_pos < p.seq_kv) && (kv_pos <= p.q_offset + q_pos)".to_owned()
            }
            (false, Some(win)) => format!(
                "(lane < kBc) && (q_pos < p.seq_q) && (kv_pos < p.seq_kv) && (kv_pos + {win}u > p.seq_kv)"
            ),
            (false, None) => "(lane < kBc) && (q_pos < p.seq_q) && (kv_pos < p.seq_kv)".to_owned(),
        };

        let _ = writeln!(
            out,
            "struct {sym}_params {{\n\
                 uint seq_q;\n\
                 uint seq_kv;\n\
                 uint q_offset;\n\
                 float inv_sqrt_d;\n\
             }};\n\
             \n\
             // FlashAttention-2 tiled prefill using simdgroup_half8x8 -> simdgroup_float8x8 MMA.\n\
             // Dispatch grid: [kNumQHeads, ceil(seq_q / {br}), 1].\n\
             kernel void {sym}(\n\
                 device const bfloat* q [[buffer(0)]],\n\
                 device const bfloat* k [[buffer(1)]],\n\
                 device const bfloat* v [[buffer(2)]],\n\
                 device float* out [[buffer(3)]],\n\
                 constant {sym}_params& p [[buffer(4)]],\n\
                 uint3 tgid [[threadgroup_position_in_grid]],\n\
                 uint tid [[thread_index_in_threadgroup]],\n\
                 uint sg [[simdgroup_index_in_threadgroup]],\n\
                 uint lane [[thread_index_in_simdgroup]]\n\
             ) {{\n\
                 constexpr uint kHeadDim = {head_dim}u;\n\
                 constexpr uint kPadD = {pad_d}u;\n\
                 constexpr uint kNumQHeads = {num_q_heads}u;\n\
                 constexpr uint kNumKvHeads = {num_kv_heads}u;\n\
                 constexpr uint kGqaRatio = kNumQHeads / kNumKvHeads;\n\
                 constexpr uint kBr = {br}u;\n\
                 constexpr uint kBc = {bc}u;\n\
                 constexpr uint kNumSgs = {num_sgs}u;\n\
                 constexpr uint kBcTiles = {kv_tiles}u;\n\
                 constexpr uint kDTiles = {d_tiles}u;\n\
                 constexpr uint kQkTiles = {score_tiles}u;\n\
                 constexpr uint kPvTiles = {out_tiles}u;\n\
                 uint q_head = tgid.x;\n\
                 uint q0 = tgid.y * kBr;\n\
                 if (q_head >= kNumQHeads || q0 >= p.seq_q) return;\n\
                 uint kv_head = q_head / kGqaRatio;\n\
                 threadgroup half q_smem[kBr * kPadD];\n\
                 threadgroup half kv_smem[kBc * kPadD];\n\
                 threadgroup float s_smem[kBr * kBc];\n\
                 threadgroup half p_smem[kBr * kBc];\n\
                 threadgroup float o_smem[kBr * kHeadDim];\n\
                 threadgroup float m_smem[kBr];\n\
                 threadgroup float l_smem[kBr];\n\
                 threadgroup float alpha_smem[kBr];\n\
                 for (uint idx = tid; idx < kBr * kHeadDim; idx += {threads}u) {{\n\
                     uint r = idx / kHeadDim;\n\
                     uint d = idx - r * kHeadDim;\n\
                     uint qp = q0 + r;\n\
                     float qv = (qp < p.seq_q) ? float(q[(size_t(qp) * kNumQHeads + q_head) * kHeadDim + d]) : 0.0f;\n\
                     q_smem[r * kPadD + d] = half(qv);\n\
                     o_smem[idx] = 0.0f;\n\
                 }}\n\
                 if (tid < kBr) {{\n\
                     m_smem[tid] = -1.0e30f;\n\
                     l_smem[tid] = 0.0f;\n\
                     alpha_smem[tid] = 1.0f;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 uint kv_block_start = {kv_block_start_expr};\n\
                 uint kv_block_end = {kv_block_end_expr};\n\
                 for (uint kv0 = kv_block_start; kv0 < kv_block_end; kv0 += kBc) {{\n\
                     // Stage K tile [kBc, kHeadDim] into kv_smem.\n\
                     for (uint idx = tid; idx < kBc * kHeadDim; idx += {threads}u) {{\n\
                         uint c = idx / kHeadDim;\n\
                         uint d = idx - c * kHeadDim;\n\
                         uint kp = kv0 + c;\n\
                         float kv = (kp < kv_block_end) ? float(k[(size_t(kp) * kNumKvHeads + kv_head) * kHeadDim + d]) : 0.0f;\n\
                         kv_smem[c * kPadD + d] = half(kv);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     // Compute S = Q @ K^T via simdgroup_half8x8 -> simdgroup_float8x8 (hardware transpose on K).\n\
                     for (uint tile_i = sg; tile_i < kQkTiles; tile_i += kNumSgs) {{\n\
                         uint tr = (tile_i / kBcTiles) * 8u;\n\
                         uint tc = (tile_i % kBcTiles) * 8u;\n\
                         simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                         for (uint kk = 0u; kk < kHeadDim; kk += 8u) {{\n\
                             simdgroup_half8x8 mq;\n\
                             simdgroup_half8x8 mk;\n\
                             simdgroup_load(mq, q_smem + tr * kPadD + kk, kPadD);\n\
                             simdgroup_load(mk, kv_smem + tc * kPadD + kk, kPadD, ulong2(0), true);\n\
                             simdgroup_multiply_accumulate(acc, mq, mk, acc);\n\
                         }}\n\
                         simdgroup_store(acc, s_smem + tr * kBc + tc, kBc);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     // Online softmax across Bc columns (1 simdgroup per row, 1 lane per column).\n\
                     for (uint r = sg; r < kBr; r += kNumSgs) {{\n\
                         uint q_pos = q0 + r;\n\
                         uint kv_pos = kv0 + lane;\n\
                         bool valid = {valid_cond};\n\
                         float qk = valid ? (s_smem[r * kBc + lane] * p.inv_sqrt_d) : -1.0e30f;\n\
                         {softcap_stmt}\n\
                         if (!valid) qk = -1.0e30f;\n\
                         float m_tile = simd_max(qk);\n\
                         float m_old = m_smem[r];\n\
                         float l_old = l_smem[r];\n\
                         float alpha = 1.0f;\n\
                         float pv = 0.0f;\n\
                         float m_new = m_old;\n\
                         float l_new = l_old;\n\
                         if (m_tile > -1.0e29f) {{\n\
                             m_new = max(m_old, m_tile);\n\
                             alpha = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;\n\
                             pv = valid ? exp(qk - m_new) : 0.0f;\n\
                             l_new = l_old * alpha + simd_sum(pv);\n\
                         }}\n\
                         if (lane < kBc) p_smem[r * kBc + lane] = half(pv);\n\
                         if (lane == 0u) {{\n\
                             m_smem[r] = m_new;\n\
                             l_smem[r] = l_new;\n\
                             alpha_smem[r] = alpha;\n\
                         }}\n\
                     }}\n\
                     // Stage V tile into kv_smem (independent of s_smem/p_smem after K MMA barrier).\n\
                     for (uint idx = tid; idx < kBc * kHeadDim; idx += {threads}u) {{\n\
                         uint c = idx / kHeadDim;\n\
                         uint d = idx - c * kHeadDim;\n\
                         uint kp = kv0 + c;\n\
                         float vv = (kp < kv_block_end) ? float(v[(size_t(kp) * kNumKvHeads + kv_head) * kHeadDim + d]) : 0.0f;\n\
                         kv_smem[c * kPadD + d] = half(vv);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     // Rescale O in-place by alpha before P @ V accumulation.\n\
                     for (uint idx = tid; idx < kBr * kHeadDim; idx += {threads}u) {{\n\
                         uint r = idx / kHeadDim;\n\
                         o_smem[idx] *= alpha_smem[r];\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     // Compute O += P @ V via simdgroup_half8x8 -> simdgroup_float8x8.\n\
                     for (uint tile_i = sg; tile_i < kPvTiles; tile_i += kNumSgs) {{\n\
                         uint tr = (tile_i / kDTiles) * 8u;\n\
                         uint td = (tile_i % kDTiles) * 8u;\n\
                         simdgroup_float8x8 acc;\n\
                         simdgroup_load(acc, o_smem + tr * kHeadDim + td, kHeadDim);\n\
                         for (uint kk = 0u; kk < kBc; kk += 8u) {{\n\
                             simdgroup_half8x8 mp;\n\
                             simdgroup_half8x8 mv;\n\
                             simdgroup_load(mp, p_smem + tr * kBc + kk, kBc);\n\
                             simdgroup_load(mv, kv_smem + kk * kPadD + td, kPadD);\n\
                             simdgroup_multiply_accumulate(acc, mp, mv, acc);\n\
                         }}\n\
                         simdgroup_store(acc, o_smem + tr * kHeadDim + td, kHeadDim);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 }}\n\
                 for (uint idx = tid; idx < kBr * kHeadDim; idx += {threads}u) {{\n\
                     uint r = idx / kHeadDim;\n\
                     uint d = idx - r * kHeadDim;\n\
                     uint qp = q0 + r;\n\
                     if (qp >= p.seq_q) continue;\n\
                     float l_r = l_smem[r];\n\
                     float val = (l_r > 0.0f) ? (o_smem[idx] / l_r) : 0.0f;\n\
                     size_t out_idx = (size_t(qp) * kNumQHeads + q_head) * kHeadDim + d;"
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
        return [
            num_q_heads as u32,
            program.schedule.tile_m.div_ceil(br as u32).max(1),
            1,
        ];
    }

    let kv_max_expr = if causal {
        "min(p.seq_kv, p.q_offset + q_pos + 1u)"
    } else {
        "p.seq_kv"
    };
    let kv_min_expr = if let Some(win) = sliding_window {
        format!("((kv_max > {win}u) ? (kv_max - {win}u) : 0u)")
    } else {
        "0u".to_owned()
    };
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint seq_q;\n\
             uint seq_kv;\n\
             uint q_offset;\n\
             float inv_sqrt_d;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const bfloat* q [[buffer(0)]],\n\
             device const bfloat* k [[buffer(1)]],\n\
             device const bfloat* v [[buffer(2)]],\n\
             device float* out [[buffer(3)]],\n\
             constant {sym}_params& p [[buffer(4)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumQHeads = {num_q_heads}u;\n\
             constexpr uint kNumKvHeads = {num_kv_heads}u;\n\
             constexpr uint kGqaRatio = kNumQHeads / kNumKvHeads;\n\
             uint q_head = tgid.x;\n\
             uint q_pos = tgid.y;\n\
             if (q_head >= kNumQHeads || q_pos >= p.seq_q) return;\n\
             uint kv_head = q_head / kGqaRatio;\n\
             threadgroup float q_smem[kHeadDim];\n\
             threadgroup float o_smem[kHeadDim];\n\
             size_t q_base = (size_t(q_pos) * kNumQHeads + size_t(q_head)) * kHeadDim;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 q_smem[d] = float(q[q_base + d]);\n\
                 o_smem[d] = 0.0f;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             uint kv_max = {kv_max_expr};\n\
             uint kv_min = {kv_min_expr};\n\
             float m_i = -1.0e30f;\n\
             float l_i = 0.0f;\n\
             for (uint kv_pos = kv_min; kv_pos < kv_max; ++kv_pos) {{\n\
                 size_t kv_base = (size_t(kv_pos) * kNumKvHeads + size_t(kv_head)) * kHeadDim;\n\
                 float qk = 0.0f;\n\
                 for (uint d = lane; d < kHeadDim; d += 32u) {{\n\
                     qk = fma(q_smem[d], float(k[kv_base + d]), qk);\n\
                 }}\n\
                 qk = simd_sum(qk) * p.inv_sqrt_d;\n\
                 {softcap_stmt}\n\
                 float m_new = max(m_i, qk);\n\
                 float alpha = exp(m_i - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 l_i = l_i * alpha + pv;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     o_smem[d] = fma(pv, float(v[kv_base + d]), o_smem[d] * alpha);\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 size_t out_idx = q_base + d;\n\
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
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [num_q_heads as u32, program.schedule.tile_m, 1]
}
