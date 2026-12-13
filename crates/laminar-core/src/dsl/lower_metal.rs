//! Apple Silicon Metal Shading Language (MSL 3.x) lowerer.
//!
//! Emits complete, self-contained MSL 3.x source ready for `MTLDevice::newLibraryWithSource`
//! using `simd_sum`, `float4`/`half4` vectorized loads, E2M1/Int4/FP8 decoders,
//! `simdgroup_float8x8` cooperative matrix multiply-accumulate for `TiledGemm`, and fused
//! epilogues.

use std::fmt::Write as _;

use crate::dsl::{
    EmittedKernelSource,
    epilogue::{EpilogueContext, EpilogueRequirements, emit_metal_epilogue},
    ext::{CustomKernelOp, InlineTarget},
    schedule::{MmaInst, TargetArch},
    spec::{ArgRole, KernelBody, KernelProgram, QuantEncoding},
};

/// Lowers `program` into Apple Silicon MSL 3.x source code.
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all 7 KernelBody variants into MSL codegen."
)]
pub fn emit_metal(program: &KernelProgram) -> anyhow::Result<EmittedKernelSource> {
    let sched = &program.schedule;
    let req = EpilogueRequirements::analyze(&program.epilogue);
    let smem_bytes = sched.estimate_smem_bytes(&program.body);
    let entry_symbol = match &program.body {
        KernelBody::Custom(custom) if !custom.op_name.trim().is_empty() => {
            sanitize_ident(&custom.op_name)
        }
        _ => sanitize_ident(&program.name),
    };

    let mut src = String::with_capacity(6144);
    emit_header(&mut src, program);

    let launch_grid = match &program.body {
        KernelBody::QuantGemv {
            m,
            k,
            weight_enc,
            act_enc,
            out_enc,
            grouped_experts,
        } => emit_quant_gemv(
            &mut src,
            &entry_symbol,
            *m,
            *k,
            *weight_enc,
            *act_enc,
            *out_enc,
            *grouped_experts,
            program,
            req,
        ),
        KernelBody::TiledGemm {
            m,
            n,
            k,
            weight_enc,
            act_enc,
            out_enc,
        } => emit_tiled_gemm(
            &mut src,
            &entry_symbol,
            *m,
            *n,
            *k,
            *weight_enc,
            *act_enc,
            *out_enc,
            program,
            req,
        ),
        KernelBody::RmsNorm {
            hidden,
            eps,
            one_plus_weight,
            residual_add,
        } => emit_rms_norm(
            &mut src,
            &entry_symbol,
            *hidden,
            *eps,
            *one_plus_weight,
            *residual_add,
            program,
            req,
        ),
        KernelBody::SwiGluFused {
            hidden,
            intermediate,
            weight_enc,
            act_enc,
            out_enc,
            ..
        } => emit_swiglu_fused(
            &mut src,
            &entry_symbol,
            *hidden,
            *intermediate,
            *weight_enc,
            *act_enc,
            *out_enc,
            program,
            req,
        ),
        KernelBody::MoeCombine {
            hidden,
            top_k,
            weight_enc,
        } => emit_moe_combine(
            &mut src,
            &entry_symbol,
            *hidden,
            *top_k,
            *weight_enc,
            program,
            req,
        ),
        KernelBody::AttentionDecode {
            head_dim,
            num_q_heads,
            num_kv_heads,
            kv_enc,
            split_kv,
            sliding_window,
            sink_tokens,
            logit_softcap,
            gqa_group_shared,
            output_gate,
            paged_block_size,
        } => emit_attention_decode(
            &mut src,
            &entry_symbol,
            *head_dim,
            *num_q_heads,
            *num_kv_heads,
            *kv_enc,
            *split_kv,
            *sliding_window,
            *sink_tokens,
            *logit_softcap,
            *gqa_group_shared,
            *output_gate,
            *paged_block_size,
            program,
            req,
        ),
        KernelBody::AttentionSplitReduce {
            head_dim,
            num_q_heads,
            split_kv,
            out_enc,
        } => emit_attention_split_reduce(
            &mut src,
            &entry_symbol,
            *head_dim,
            *num_q_heads,
            *split_kv,
            *out_enc,
            program,
            req,
        ),
        KernelBody::AttentionPrefill {
            head_dim,
            num_q_heads,
            num_kv_heads,
            sliding_window,
            logit_softcap,
            causal,
        } => emit_attention_prefill(
            &mut src,
            &entry_symbol,
            *head_dim,
            *num_q_heads,
            *num_kv_heads,
            *sliding_window,
            *logit_softcap,
            *causal,
            program,
            req,
        ),
        KernelBody::MlaDecode {
            kv_lora_rank,
            qk_rope_head_dim,
            v_head_dim,
            num_q_heads,
            kv_enc,
            split_kv,
        } => emit_mla_decode(
            &mut src,
            &entry_symbol,
            *kv_lora_rank,
            *qk_rope_head_dim,
            *v_head_dim,
            *num_q_heads,
            *kv_enc,
            *split_kv,
            program,
            req,
        ),
        KernelBody::RecurrentGdnStep {
            head_dim,
            num_heads,
            state_enc,
            num_k_heads,
            l2_norm_qk,
            gated_rmsnorm,
        } => emit_recurrent_gdn(
            &mut src,
            &entry_symbol,
            *head_dim,
            *num_heads,
            *state_enc,
            *num_k_heads,
            *l2_norm_qk,
            *gated_rmsnorm,
            program,
            req,
        ),
        KernelBody::CausalConv1dStep {
            channels,
            kernel_size,
            silu,
            act_enc,
        } => emit_causal_conv1d(
            &mut src,
            &entry_symbol,
            *channels,
            *kernel_size,
            *silu,
            *act_enc,
            program,
            req,
        ),
        KernelBody::RecurrentSsmStep {
            num_heads,
            head_dim,
            d_state,
            state_enc,
        } => emit_recurrent_ssm(
            &mut src,
            &entry_symbol,
            *num_heads,
            *head_dim,
            *d_state,
            *state_enc,
            program,
            req,
        ),
        KernelBody::RopeQkNormKvWrite {
            head_dim,
            num_q_heads,
            num_kv_heads,
            rot_dim,
            rope_theta,
            one_plus_weight,
            qk_norm,
            kv_enc,
        } => emit_rope_qknorm_kv_write(
            &mut src,
            &entry_symbol,
            *head_dim,
            *num_q_heads,
            *num_kv_heads,
            *rot_dim,
            *rope_theta,
            *one_plus_weight,
            *qk_norm,
            *kv_enc,
            program,
            req,
        ),
        KernelBody::Custom(custom) => {
            emit_custom_metal(&mut src, &entry_symbol, custom, program, req)?
        }
    };

    Ok(EmittedKernelSource {
        program_name: program.name.clone(),
        arch: TargetArch::Metal,
        file_ext: TargetArch::Metal.file_ext().to_owned(),
        entry_symbol,
        source: src,
        compile_flags: vec!["-std=metal3.1".to_owned(), "-ffast-math".to_owned()],
        launch_grid,
        launch_block: [sched.block_threads, 1, 1],
        dynamic_smem_bytes: smem_bytes,
        pdl_safe: true,
    })
}

fn sanitize_ident(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for (idx, ch) in name.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if idx == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "siphon_metal_kernel".to_owned()
    } else {
        out
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits self-contained MSL 3.x quant, activation, and threadgroup reduction helpers."
)]
fn emit_header(out: &mut String, program: &KernelProgram) {
    let _ = writeln!(
        out,
        "// Auto-generated by Siphon Tile-Schedule Kernel DSL (Apple Silicon MSL 3.x)\n\
         // Program: {} ({})\n\
         // Description: {}\n\
         \n\
         #include <metal_stdlib>\n\
         #include <metal_simdgroup_matrix>\n\
         using namespace metal;\n\
         \n\
         constant float kE2m1Lut[16] = {{\n\
              0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,\n\
             -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f\n\
         }};\n\
         \n\
         static inline float e2m1_decode(uchar nibble) {{\n\
             return kE2m1Lut[nibble & 0xfu];\n\
         }}\n\
         \n\
         static inline float e4m3_to_f32(uchar bits) {{\n\
             uint u = uint(bits);\n\
             uint sign = (u & 0x80u) << 24;\n\
             uint em = u & 0x7fu;\n\
             float norm = as_type<float>(sign | ((em + 960u) << 20));\n\
             float sub = as_type<float>(sign | as_type<uint>(float(em) * 0.001953125f));\n\
             return (em == 127u) ? 0.0f : ((em < 8u) ? sub : norm);\n\
         }}\n\
         \n\
         static inline float bf16_lo(uint pair) {{ return as_type<float>((pair & 0xffffu) << 16); }}\n\
         static inline float bf16_hi(uint pair) {{ return as_type<float>(pair & 0xffff0000u); }}\n\
         \n\
         static inline void decode_e4m3x4(uint w, thread float* dst) {{\n\
             dst[0] = e4m3_to_f32(uchar(w & 0xffu));\n\
             dst[1] = e4m3_to_f32(uchar((w >> 8) & 0xffu));\n\
             dst[2] = e4m3_to_f32(uchar((w >> 16) & 0xffu));\n\
             dst[3] = e4m3_to_f32(uchar(w >> 24));\n\
         }}\n\
         \n\
         static inline void decode_bf16x4(uint2 w, thread float* dst) {{\n\
             dst[0] = bf16_lo(w.x); dst[1] = bf16_hi(w.x);\n\
             dst[2] = bf16_lo(w.y); dst[3] = bf16_hi(w.y);\n\
         }}\n\
         \n\
         static inline void decode_f16x4(uint2 w, thread float* dst) {{\n\
             half2 a = as_type<half2>(w.x);\n\
             half2 b = as_type<half2>(w.y);\n\
             dst[0] = float(a.x); dst[1] = float(a.y);\n\
             dst[2] = float(b.x); dst[3] = float(b.y);\n\
         }}\n\
         \n\
         static inline float ue8m0_to_f32(uchar bits) {{\n\
             return as_type<float>(bits == 0u ? 0x00400000u : (uint(bits) << 23));\n\
         }}\n\
         \n\
         static inline uchar amax_to_ue8m0(float amax) {{\n\
             float scaled = max(amax / 448.0f, 1.17549435e-38f);\n\
             uint bits = as_type<uint>(scaled);\n\
             uint exp_u = (bits >> 23) & 0xffu;\n\
             if ((bits & 0x7fffffu) != 0u && exp_u < 254u) {{\n\
                 exp_u += 1u;\n\
             }}\n\
             return uchar(exp_u);\n\
         }}\n\
         \n\
         static inline uchar f32_to_fp8_e4m3_bits(float v) {{\n\
             uint sign = (v < 0.0f) ? 0x80u : 0u;\n\
             float a = clamp(abs(v), 0.0f, 448.0f);\n\
             if (a < 0.015625f) {{\n\
                 int sm = int(rint(a * 512.0f));\n\
                 if (sm <= 0) return uchar(sign);\n\
                 if (sm >= 8) return uchar(sign | (1u << 3));\n\
                 return uchar(sign | uint(sm));\n\
             }}\n\
             int e;\n\
             float m = frexp(a, e);\n\
             int exp_biased = e + 6;\n\
             int mant = int(rint((m * 2.0f - 1.0f) * 8.0f));\n\
             if (mant >= 8) {{ mant = 0; exp_biased += 1; }}\n\
             if (exp_biased >= 15) {{ exp_biased = 15; if (mant > 6) mant = 6; }}\n\
             return uchar(sign | (uint(exp_biased) << 3) | uint(mant));\n\
         }}\n\
         \n\
         static inline uchar f32_to_e2m1_nibble(float v) {{\n\
             uchar sign = v < 0.0f ? 8u : 0u;\n\
             float a = min(abs(v), 6.0f);\n\
             uchar code = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :\n\
                          (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :\n\
                          (a < 5.00f) ? 6u : 7u;\n\
             return uchar(sign | code);\n\
         }}\n\
         \n\
         static inline float sigmoid_f32(float x) {{ return 1.0f / (1.0f + exp(-x)); }}\n\
         static inline float silu_f32(float x) {{ return x * sigmoid_f32(x); }}\n\
         static inline float softplus_f32(float x) {{ return (x > 20.0f) ? x : log(1.0f + exp(x)); }}\n\
         \n\
         static inline float tg_reduce_sum(float v, uint tid, uint threads, threadgroup float* red_smem) {{\n\
             uint sg = tid >> 5;\n\
             uint lane = tid & 31u;\n\
             uint num_sg = (threads + 31u) >> 5;\n\
             v = simd_sum(v);\n\
             if (lane == 0u) red_smem[sg] = v;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (sg == 0u) {{\n\
                 float t = (lane < num_sg) ? red_smem[lane] : 0.0f;\n\
                 t = simd_sum(t);\n\
                 if (lane == 0u) red_smem[0] = t;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float res = red_smem[0];\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             return res;\n\
         }}\n\
         \n\
         static inline float tg_reduce_max(float v, uint tid, uint threads, threadgroup float* red_smem) {{\n\
             uint sg = tid >> 5;\n\
             uint lane = tid & 31u;\n\
             uint num_sg = (threads + 31u) >> 5;\n\
             v = simd_max(v);\n\
             if (lane == 0u) red_smem[sg] = v;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (sg == 0u) {{\n\
                 float t = (lane < num_sg) ? red_smem[lane] : -1.0e30f;\n\
                 t = simd_max(t);\n\
                 if (lane == 0u) red_smem[0] = t;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float res = red_smem[0];\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             return res;\n\
         }}\n",
        program.name,
        program.body.kind_name(),
        program.description,
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::QuantGemv fields directly for MSL codegen."
)]
fn emit_quant_gemv(
    out: &mut String,
    sym: &str,
    m: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    grouped_experts: Option<usize>,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let sg_count = (sched.block_threads / 32).max(1);
    let rows_per_tg = sg_count * sched.rows_per_warp;
    let grid_x = (m as u32).div_ceil(rows_per_tg);
    let grid_y = grouped_experts.unwrap_or(1) as u32;

    let w_ty = weight_enc.metal_storage_type();
    let act_ty = act_enc.metal_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add || req.weighted_scatter_add {
        "float"
    } else {
        effective_out.metal_storage_type()
    };

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint M;\n\
             uint K;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {w_ty}* w [[buffer(0)]],\n\
             device const uchar* w_scales [[buffer(1)]],\n\
             device const float* w_outer [[buffer(2)]],\n\
             device const {act_ty}* x [[buffer(3)]],\n\
             device {out_ty}* out [[buffer(4)]],\n\
             device const {act_ty}* residual [[buffer(5)]],\n\
             device const float* bias [[buffer(6)]],\n\
             constant {sym}_params& p [[buffer(7)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kRowsPerSg = {};\n\
             constexpr uint kDefaultM = {m}u;\n\
             constexpr uint kDefaultK = {k}u;\n\
             (void)kDefaultM; (void)kDefaultK;\n\
             uint row0 = (tgid.x * {sg_count}u + sg) * kRowsPerSg;\n\
             for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                 uint row = row0 + r;\n\
                 if (row >= p.M) continue;\n\
                 float acc = 0.0f;",
        sched.rows_per_warp
    );

    match weight_enc {
        QuantEncoding::Nvfp4 => {
            let _ = writeln!(
                out,
                "        uint row_bytes = p.K >> 1;\n\
                 uint scale_stride = p.K >> 4;\n\
                 device const uchar* w_row = w + size_t(row) * size_t(row_bytes);\n\
                 device const uchar* s_row = w_scales + size_t(row) * size_t(scale_stride);\n\
                 for (uint g = lane; g < scale_stride; g += 32u) {{\n\
                     float sc = e4m3_to_f32(s_row[g]);\n\
                     float gsum = 0.0f;\n\
                     uint b0 = g * 8u;\n\
                     uint c0 = g * 16u;\n\
                     for (uint bi = 0u; bi < 8u; ++bi) {{\n\
                         uchar packed = w_row[b0 + bi];\n\
                         gsum = fma(e2m1_decode(packed & 0xfu), float(x[c0 + bi * 2u]), gsum);\n\
                         gsum = fma(e2m1_decode(packed >> 4), float(x[c0 + bi * 2u + 1u]), gsum);\n\
                     }}\n\
                     acc = fma(sc, gsum, acc);\n\
                 }}"
            );
        }
        QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            let _ = writeln!(
                out,
                "        uint blocks = p.K >> 5;\n\
                 device const uchar* w_row = (device const uchar*)w + size_t(row) * size_t(p.K >> 1);\n\
                 device const half* s_row = (device const half*)w_scales + size_t(row) * size_t(blocks);\n\
                 for (uint g = lane; g < blocks; g += 32u) {{\n\
                     float sc = float(s_row[g]);\n\
                     float gsum = 0.0f;\n\
                     for (uint bi = 0u; bi < 16u; ++bi) {{\n\
                         uchar packed = w_row[g * 16u + bi];\n\
                         gsum = fma(float(int(packed & 0xfu) - 8), float(x[g * 32u + bi * 2u]), gsum);\n\
                         gsum = fma(float(int(packed >> 4) - 8), float(x[g * 32u + bi * 2u + 1u]), gsum);\n\
                     }}\n\
                     acc = fma(sc, gsum, acc);\n\
                 }}"
            );
        }
        QuantEncoding::Mxfp8 | QuantEncoding::Fp8E4m3 => {
            let sc_expr = if weight_enc == QuantEncoding::Mxfp8 {
                "ue8m0_to_f32(w_scales[size_t(row) * size_t(p.K >> 5) + (c >> 5)])"
            } else {
                "1.0f"
            };
            let _ = writeln!(
                out,
                "        device const uchar* w_row = w + size_t(row) * size_t(p.K);\n\
                 for (uint c = lane; c < p.K; c += 32u) {{\n\
                     acc = fma(e4m3_to_f32(w_row[c]) * {sc_expr}, float(x[c]), acc);\n\
                 }}"
            );
        }
        QuantEncoding::F32
        | QuantEncoding::Bf16
        | QuantEncoding::F16
        | QuantEncoding::I32
        | QuantEncoding::U32
        | QuantEncoding::U64 => {
            let _ = writeln!(
                out,
                "        device const {w_ty}* w_row = w + size_t(row) * size_t(p.K);\n\
                 for (uint c = lane * 4u; c + 3u < p.K; c += 128u) {{\n\
                     float4 wv = float4(float(w_row[c]), float(w_row[c + 1u]), float(w_row[c + 2u]), float(w_row[c + 3u]));\n\
                     float4 xv = float4(float(x[c]), float(x[c + 1u]), float(x[c + 2u]), float(x[c + 3u]));\n\
                     acc += dot(wv, xv);\n\
                 }}"
            );
        }
    }

    let _ = writeln!(
        out,
        "        float val = simd_sum(acc);\n\
         float outer_scale = w_outer[row];\n\
         if (lane == 0u) {{"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: "float(residual[row])",
        bias_expr: "bias[row]",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "w_scales",
        out_idx: "row",
        default_out_enc: effective_out,
        indent: "            ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [grid_x, grid_y, sched.split_k]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::TiledGemm fields directly for MSL simdgroup_matrix codegen."
)]
fn emit_tiled_gemm(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let tm = sched.tile_m.clamp(8, 32);
    let tn = sched.tile_n.clamp(8, 32);
    let tk = sched.tile_k.clamp(8, 32);
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);

    let act_ty = act_enc.metal_storage_type();
    let w_ty = weight_enc.metal_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out.metal_storage_type();
    let use_simdgroup = sched.mma == MmaInst::MetalSimdgroup8x8;

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint M;\n\
             uint N;\n\
             uint K;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {act_ty}* a [[buffer(0)]],\n\
             device const {w_ty}* b [[buffer(1)]],\n\
             device {out_ty}* out [[buffer(2)]],\n\
             device const {act_ty}* residual [[buffer(3)]],\n\
             constant {sym}_params& p [[buffer(4)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]]\n\
         ) {{\n\
             constexpr uint kTileM = {tm}u;\n\
             constexpr uint kTileN = {tn}u;\n\
             constexpr uint kTileK = {tk}u;\n\
             constexpr uint kDefaultM = {m}u;\n\
             constexpr uint kDefaultN = {n}u;\n\
             constexpr uint kDefaultK = {k}u;\n\
             (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
             threadgroup float a_tile[kTileM * kTileK];\n\
             threadgroup float b_tile[kTileK * kTileN];\n\
             threadgroup float c_tile[kTileM * kTileN];\n\
             uint m0 = tgid.y * kTileM;\n\
             uint n0 = tgid.x * kTileN;"
    );

    if use_simdgroup {
        let _ = writeln!(
            out,
            "    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
             uint sg_r = (sg / 2u) * 8u;\n\
             uint sg_c = (sg % 2u) * 8u;\n\
             for (uint k0 = 0u; k0 < p.K; k0 += kTileK) {{\n\
                 for (uint i = tid; i < kTileM * kTileK; i += {}u) {{\n\
                     uint r = i / kTileK;\n\
                     uint c = i % kTileK;\n\
                     a_tile[i] = (m0 + r < p.M && k0 + c < p.K) ? float(a[(m0 + r) * p.K + k0 + c]) : 0.0f;\n\
                 }}\n\
                 for (uint i = tid; i < kTileK * kTileN; i += {}u) {{\n\
                     uint r = i / kTileN;\n\
                     uint c = i % kTileN;\n\
                     b_tile[i] = (n0 + c < p.N && k0 + r < p.K) ? float(b[(n0 + c) * p.K + k0 + r]) : 0.0f;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 for (uint kk = 0u; kk < kTileK; kk += 8u) {{\n\
                     simdgroup_float8x8 ma;\n\
                     simdgroup_float8x8 mb;\n\
                     simdgroup_load(ma, a_tile + (sg_r % kTileM) * kTileK + kk, kTileK);\n\
                     simdgroup_load(mb, b_tile + kk * kTileN + (sg_c % kTileN), kTileN);\n\
                     simdgroup_multiply_accumulate(acc, ma, mb, acc);\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             simdgroup_store(acc, c_tile + (sg_r % kTileM) * kTileN + (sg_c % kTileN), kTileN);\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);",
            sched.block_threads, sched.block_threads
        );
    } else {
        let _ = writeln!(
            out,
            "    for (uint i = tid; i < kTileM * kTileN; i += {}u) {{\n\
                 uint r = m0 + i / kTileN;\n\
                 uint c = n0 + i % kTileN;\n\
                 float s = 0.0f;\n\
                 if (r < p.M && c < p.N) {{\n\
                     for (uint kk = 0u; kk < p.K; ++kk) {{\n\
                         s = fma(float(a[r * p.K + kk]), float(b[c * p.K + kk]), s);\n\
                     }}\n\
                 }}\n\
                 c_tile[i] = s;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);",
            sched.block_threads
        );
    }

    let _ = writeln!(
        out,
        "    for (uint i = tid; i < kTileM * kTileN; i += {}u) {{\n\
             uint r = m0 + i / kTileN;\n\
             uint c = n0 + i % kTileN;\n\
             if (r < p.M && c < p.N) {{\n\
                 uint out_idx = r * p.N + c;\n\
                 float val = c_tile[i];",
        sched.block_threads
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "float(residual[out_idx])",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "            ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [grid_x, grid_y, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::RmsNorm fields directly for MSL codegen."
)]
fn emit_rms_norm(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    residual_add: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let effective_out = req.quantize_out.unwrap_or(QuantEncoding::Bf16);
    let out_ty = effective_out.metal_storage_type();
    let weight_expr = if one_plus_weight {
        "1.0f + float(weight[c])"
    } else {
        "float(weight[c])"
    };

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint rows;\n\
             uint hidden;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device bfloat* x [[buffer(0)]],\n\
             device const bfloat* weight [[buffer(1)]],\n\
             device {out_ty}* out [[buffer(2)]],\n\
             device const bfloat* residual [[buffer(3)]],\n\
             device uchar* out_scales [[buffer(4)]],\n\
             constant {sym}_params& p [[buffer(5)]],\n\
             uint row [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kBlockThreads = {}u;\n\
             constexpr uint kSgs = kBlockThreads / 32u;\n\
             constexpr uint kDefaultHidden = {hidden}u;\n\
             constexpr float kEps = {eps:.8e}f;\n\
             (void)kDefaultHidden;\n\
             if (row >= p.rows) return;\n\
             threadgroup float sg_sum[kSgs];\n\
             uint base = row * p.hidden;\n\
             float sum_sq = 0.0f;\n\
             for (uint c = tid; c < p.hidden; c += kBlockThreads) {{\n\
                 float xv = float(x[base + c]);",
        sched.block_threads
    );
    if residual_add {
        let _ = writeln!(
            out,
            "        xv += float(residual[base + c]);\n\
             x[base + c] = bfloat(xv);"
        );
    }
    let _ = writeln!(
        out,
        "        sum_sq = fma(xv, xv, sum_sq);\n\
         }}\n\
         float ss = simd_sum(sum_sq);\n\
         if (lane == 0u) sg_sum[sg] = ss;\n\
         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         float total_sq = (lane < kSgs) ? sg_sum[lane] : 0.0f;\n\
         total_sq = simd_sum(total_sq);\n\
         float inv_rms = rsqrt(total_sq / float(p.hidden) + kEps);\n\
         for (uint c = tid; c < p.hidden; c += kBlockThreads) {{\n\
             uint out_idx = base + c;\n\
             float val = float(x[out_idx]) * inv_rms * ({weight_expr});"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "out_scales",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "        ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::SwiGluFused fields directly for MSL codegen."
)]
fn emit_swiglu_fused(
    out: &mut String,
    sym: &str,
    hidden: usize,
    intermediate: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let sg_count = (sched.block_threads / 32).max(1);
    let grid_x = (intermediate as u32).div_ceil(sg_count * sched.rows_per_warp);
    let w_ty = weight_enc.metal_storage_type();
    let act_ty = act_enc.metal_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out.metal_storage_type();

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint intermediate;\n\
             uint hidden;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {w_ty}* w_gate [[buffer(0)]],\n\
             device const uchar* gate_scales [[buffer(1)]],\n\
             device const float* gate_outer [[buffer(2)]],\n\
             device const {w_ty}* w_up [[buffer(3)]],\n\
             device const uchar* up_scales [[buffer(4)]],\n\
             device const float* up_outer [[buffer(5)]],\n\
             device const {act_ty}* x [[buffer(6)]],\n\
             device {out_ty}* out [[buffer(7)]],\n\
             constant {sym}_params& p [[buffer(8)]],\n\
             uint tgid [[threadgroup_position_in_grid]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kRowsPerSg = {};\n\
             constexpr uint kDefaultHidden = {hidden}u;\n\
             constexpr uint kDefaultInter = {intermediate}u;\n\
             (void)kDefaultHidden; (void)kDefaultInter;\n\
             uint row0 = (tgid * {sg_count}u + sg) * kRowsPerSg;\n\
             uint scale_stride = p.hidden >> 4;\n\
             for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                 uint row = row0 + r;\n\
                 if (row >= p.intermediate) continue;\n\
                 float acc_g = 0.0f;\n\
                 float acc_u = 0.0f;\n\
                 device const uchar* wg = (device const uchar*)w_gate + size_t(row) * size_t(p.hidden >> 1);\n\
                 device const uchar* wu = (device const uchar*)w_up + size_t(row) * size_t(p.hidden >> 1);\n\
                 for (uint g = lane; g < scale_stride; g += 32u) {{\n\
                     float sg_val = e4m3_to_f32(gate_scales[size_t(row) * size_t(scale_stride) + g]);\n\
                     float su_val = e4m3_to_f32(up_scales[size_t(row) * size_t(scale_stride) + g]);\n\
                     float gg = 0.0f;\n\
                     float uu = 0.0f;\n\
                     for (uint bi = 0u; bi < 8u; ++bi) {{\n\
                         uchar pg = wg[g * 8u + bi];\n\
                         uchar pu = wu[g * 8u + bi];\n\
                         float x0 = float(x[g * 16u + bi * 2u]);\n\
                         float x1 = float(x[g * 16u + bi * 2u + 1u]);\n\
                         gg = fma(e2m1_decode(pg & 0xfu), x0, gg);\n\
                         gg = fma(e2m1_decode(pg >> 4), x1, gg);\n\
                         uu = fma(e2m1_decode(pu & 0xfu), x0, uu);\n\
                         uu = fma(e2m1_decode(pu >> 4), x1, uu);\n\
                     }}\n\
                     acc_g = fma(sg_val, gg, acc_g);\n\
                     acc_u = fma(su_val, uu, acc_u);\n\
                 }}\n\
                 float gate_val = simd_sum(acc_g) * gate_outer[row];\n\
                 float val = simd_sum(acc_u);\n\
                 float outer_scale = up_outer[row];\n\
                 if (lane == 0u) {{",
        sched.rows_per_warp
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "gate_val",
        outer_scale: "outer_scale",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "row",
        default_out_enc: effective_out,
        indent: "            ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [grid_x, 1, 1]
}

fn emit_moe_combine(
    out: &mut String,
    sym: &str,
    hidden: usize,
    top_k: usize,
    weight_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let sg_count = (sched.block_threads / 32).max(1);
    let grid_x = (hidden as u32).div_ceil(sg_count * sched.rows_per_warp);
    let w_ty = weight_enc.metal_storage_type();

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint hidden;\n\
             uint intermediate;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {w_ty}* w_down [[buffer(0)]],\n\
             device const uchar* w_scales [[buffer(1)]],\n\
             device const float* w_outer [[buffer(2)]],\n\
             device const bfloat* expert_in [[buffer(3)]],\n\
             device const uint* expert_ids [[buffer(4)]],\n\
             device const float* expert_weights [[buffer(5)]],\n\
             device float* out [[buffer(6)]],\n\
             constant {sym}_params& p [[buffer(7)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kRowsPerSg = {};\n\
             constexpr uint kDefaultHidden = {hidden}u;\n\
             constexpr uint kTopK = {top_k}u;\n\
             (void)kDefaultHidden; (void)kTopK;\n\
             uint row0 = (tgid.x * {sg_count}u + sg) * kRowsPerSg;\n\
             uint slot = tgid.y;\n\
             uint expert_id = expert_ids[slot];\n\
             float expert_weight = expert_weights[slot];\n\
             device const bfloat* x_slot = expert_in + size_t(slot) * size_t(p.intermediate);\n\
             uint scale_stride = p.intermediate >> 4;\n\
             for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                 uint row = row0 + r;\n\
                 if (row >= p.hidden) continue;\n\
                 size_t grow = size_t(expert_id) * size_t(p.hidden) + size_t(row);\n\
                 device const uchar* w_row = (device const uchar*)w_down + grow * size_t(p.intermediate >> 1);\n\
                 float acc = 0.0f;\n\
                 for (uint g = lane; g < scale_stride; g += 32u) {{\n\
                     float sc = e4m3_to_f32(w_scales[grow * size_t(scale_stride) + g]);\n\
                     float gsum = 0.0f;\n\
                     for (uint bi = 0u; bi < 8u; ++bi) {{\n\
                         uchar pk = w_row[g * 8u + bi];\n\
                         gsum = fma(e2m1_decode(pk & 0xfu), float(x_slot[g * 16u + bi * 2u]), gsum);\n\
                         gsum = fma(e2m1_decode(pk >> 4), float(x_slot[g * 16u + bi * 2u + 1u]), gsum);\n\
                     }}\n\
                     acc = fma(sc, gsum, acc);\n\
                 }}\n\
                 float val = simd_sum(acc);\n\
                 float outer_scale = w_outer[grow];\n\
                 if (lane == 0u) {{",
        sched.rows_per_warp
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "expert_weight",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "row",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "            ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [grid_x, top_k as u32, 1]
}

fn msl_load_fn(enc: QuantEncoding) -> &'static str {
    if matches!(enc, QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8) {
        "e4m3_to_f32"
    } else {
        "float"
    }
}

fn msl_store_expr(enc: QuantEncoding, val: &str) -> String {
    match enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => format!("f32_to_fp8_e4m3_bits({val})"),
        QuantEncoding::Bf16 => format!("bfloat({val})"),
        QuantEncoding::F16 => format!("half({val})"),
        _ => val.to_owned(),
    }
}

fn emit_msl_kv_vec_load(var: &str, ptr_expr: &str, kv_enc: QuantEncoding, elems: usize) -> String {
    let elem_bytes = match kv_enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => 1usize,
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

fn emit_msl_kv_vec_decode(var: &str, dst: &str, kv_enc: QuantEncoding, elems: usize) -> String {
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
fn emit_attention_decode(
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
            | QuantEncoding::Bf16
            | QuantEncoding::F16
            | QuantEncoding::F32
    );
    let fast_vec = head_dim.is_multiple_of(32)
        && matches!(elems_per_lane, 2 | 4 | 8 | 16)
        && threads_usize >= 32
        && threads_usize.is_multiple_of(32)
        && supported_kv_vec
        && (!gqa_group_shared || gqa_ratio * elems_per_lane <= 64);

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

    if fast_vec && gqa_group_shared {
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
    reason = "Passes unpacked KernelBody::AttentionSplitReduce fields directly for MSL codegen."
)]
fn emit_attention_split_reduce(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    split_kv: usize,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let out_ty = out_enc.metal_storage_type();
    let threads = program.schedule.block_threads;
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
             constant {sym}_params& p [[buffer(3)]],\n\
             uint q_head [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumQHeads = {num_q_heads}u;\n\
             constexpr uint kMaxSplits = {split_kv}u;\n\
             if (q_head >= kNumQHeads) return;\n\
             uint splits = (p.num_splits > 0u) ? p.num_splits : kMaxSplits;\n\
             threadgroup float w_smem[64];\n\
             threadgroup float s_inv_sum;\n\
             threadgroup float s_m_max;\n\
             if (tid == 0u) {{\n\
                 float m_max = -1.0e30f;\n\
                 for (uint s = 0u; s < splits; ++s) {{\n\
                     m_max = max(m_max, lse_partial[s * kNumQHeads + q_head]);\n\
                 }}\n\
                 float sum_exp = 0.0f;\n\
                 for (uint s = 0u; s < splits; ++s) {{\n\
                     float w = exp(lse_partial[s * kNumQHeads + q_head] - m_max);\n\
                     if (s < 64u) w_smem[s] = w;\n\
                     sum_exp += w;\n\
                 }}\n\
                 float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;\n\
                 if (splits <= 64u) {{\n\
                     for (uint s = 0u; s < splits; ++s) w_smem[s] *= inv_sum;\n\
                 }}\n\
                 s_inv_sum = inv_sum;\n\
                 s_m_max = m_max;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float inv_sum = s_inv_sum;\n\
             float m_max = s_m_max;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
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
                 uint out_idx = q_head * kHeadDim + d;"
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
    [num_q_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::AttentionPrefill fields directly for MSL codegen."
)]
fn emit_attention_prefill(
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
    let softcap_stmt = if let Some(cap) = logit_softcap {
        format!("qk = {cap:?}f * tanh(qk / {cap:?}f);")
    } else {
        String::new()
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

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::MlaDecode fields directly for MSL codegen."
)]
fn emit_mla_decode(
    out: &mut String,
    sym: &str,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    num_q_heads: usize,
    kv_enc: QuantEncoding,
    split_kv: usize,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let kv_ty = kv_enc.metal_storage_type();
    let kv_load = msl_load_fn(kv_enc);
    let threads = program.schedule.block_threads;
    let threads_usize = threads as usize;
    let num_warps = (threads_usize / 32).max(1);
    let elems_r = kv_lora_rank / 32;
    let elems_pe = qk_rope_head_dim / 32;
    let elem_bytes = match kv_enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => 1usize,
        QuantEncoding::Bf16 | QuantEncoding::F16 => 2usize,
        QuantEncoding::F32 => 4usize,
        _ => 0usize,
    };
    let fast_shape = kv_lora_rank.is_multiple_of(256)
        && qk_rope_head_dim.is_multiple_of(32)
        && matches!(elems_r, 8 | 16)
        && matches!(elems_pe, 2 | 4)
        && threads_usize >= 128
        && threads_usize.is_multiple_of(32)
        && elem_bytes > 0;
    let q_group = if fast_shape {
        [8usize, 4, 2]
            .into_iter()
            .find(|&g| num_q_heads.is_multiple_of(g) && (g == num_warps || g == 2 * num_warps))
            .unwrap_or(1)
    } else {
        1
    };
    let use_fast_grouped = fast_shape && q_group > 1;

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint seq_len;\n\
             float inv_sqrt_d;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const bfloat* q_nope [[buffer(0)]],\n\
             device const bfloat* q_pe [[buffer(1)]],\n\
             device const {kv_ty}* c_kv [[buffer(2)]],\n\
             device const {kv_ty}* k_pe [[buffer(3)]],\n\
             device const float* kv_scales [[buffer(4)]],\n\
             device float* out_partial [[buffer(5)]],\n\
             device float* lse_partial [[buffer(6)]],\n\
             constant {sym}_params& p [[buffer(7)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint3 grid_dims [[threadgroups_per_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kKvLoraRank = {kv_lora_rank}u;\n\
             constexpr uint kQkRopeDim = {qk_rope_head_dim}u;\n\
             constexpr uint kVHeadDim = {v_head_dim}u;\n\
             constexpr uint kNumQHeads = {num_q_heads}u;\n\
             constexpr uint kSplitKv = {split_kv}u;\n\
             (void)kVHeadDim;\n\
             uint num_splits = (grid_dims.z > 0u) ? grid_dims.z : kSplitKv;\n\
             uint split_id = tgid.z;\n\
             uint warp_id = tid >> 5;\n\
             (void)warp_id;"
    );

    if use_fast_grouped {
        let q_per_warp = q_group / num_warps;
        let tile_t = if kv_lora_rank <= 512 { 4usize } else { 2usize };
        let chunks_per_tok = kv_lora_rank / 8;
        let halves = kv_lora_rank / 256;
        let vec4_per_lane = elems_r / 4;
        let c_load8 = emit_msl_kv_vec_load(
            "_cv8",
            "c_kv + size_t(t) * kKvLoraRank + size_t(sub * 8u)",
            kv_enc,
            8,
        );
        let c_decode8 = emit_msl_kv_vec_decode("_cv8", "_cf8", kv_enc, 8);
        let qp_load = emit_msl_kv_vec_load(
            "_qp_raw",
            &format!("q_pe + q_head * kQkRopeDim + lane * {elems_pe}u"),
            QuantEncoding::Bf16,
            elems_pe,
        );
        let qp_decode =
            emit_msl_kv_vec_decode("_qp_raw", "q_pe_reg[h]", QuantEncoding::Bf16, elems_pe);

        let _ = writeln!(
            out,
            "    constexpr uint kQGroup = {q_group}u;\n\
             constexpr uint kNumWarps = {num_warps}u;\n\
             constexpr uint kQPerWarp = {q_per_warp}u;\n\
             constexpr uint kTileT = {tile_t}u;\n\
             constexpr uint kElemsR = {elems_r}u;\n\
             constexpr uint kElemsPe = {elems_pe}u;\n\
             constexpr uint kChunksPerTok = {chunks_per_tok}u;\n\
             constexpr uint kHalves = {halves}u;\n\
             constexpr uint kVec4PerLane = {vec4_per_lane}u;\n\
             uint q_head_base = tgid.x * kQGroup;\n\
             if (q_head_base >= kNumQHeads) return;\n\
             float q_nope_reg[kQPerWarp][kElemsR];\n\
             float q_pe_reg[kQPerWarp][kElemsPe];\n\
             float o_acc[kQPerWarp][kElemsR];\n\
             float m_w[kQPerWarp];\n\
             float l_w[kQPerWarp];\n\
             for (uint h = 0u; h < kQPerWarp; ++h) {{\n\
                 uint q_head = q_head_base + warp_id * kQPerWarp + h;\n\
                 for (uint hf = 0u; hf < kHalves; ++hf) {{\n\
                     uint4 _qv = *((device const uint4*)(q_nope + q_head * kKvLoraRank + hf * 256u + lane * 8u));\n\
                     decode_bf16x4(uint2(_qv.x, _qv.y), q_nope_reg[h] + hf * 8u);\n\
                     decode_bf16x4(uint2(_qv.z, _qv.w), q_nope_reg[h] + hf * 8u + 4u);\n\
                 }}\n\
                 {qp_load}\n\
                 {qp_decode}\n\
                 m_w[h] = -1.0e30f;\n\
                 l_w[h] = 0.0f;\n\
                 for (uint e = 0u; e < kElemsR; ++e) o_acc[h][e] = 0.0f;\n\
             }}\n\
             threadgroup float4 c_smem[kTileT][kVec4PerLane][32];\n\
             threadgroup float pe_smem[kTileT][kQkRopeDim];\n\
             threadgroup float sc_smem[kTileT];\n\
             uint tok_begin = (p.seq_len * split_id) / num_splits;\n\
             uint tok_end = (p.seq_len * (split_id + 1u)) / num_splits;\n\
             for (uint t_base = tok_begin; t_base < tok_end; t_base += kTileT) {{\n\
                 uint tile_len = (t_base + kTileT <= tok_end) ? kTileT : (tok_end - t_base);\n\
                 for (uint idx = tid; idx < tile_len * kChunksPerTok; idx += {threads}u) {{\n\
                     uint k = idx / kChunksPerTok;\n\
                     uint sub = idx - k * kChunksPerTok;\n\
                     uint t = t_base + k;\n\
                     uint hf = sub >> 5;\n\
                     uint ldst = sub & 31u;\n\
                     {c_load8}\n\
                     float _cf8[8];\n\
                     {c_decode8}\n\
                     c_smem[k][hf * 2u][ldst] = float4(_cf8[0], _cf8[1], _cf8[2], _cf8[3]);\n\
                     c_smem[k][hf * 2u + 1u][ldst] = float4(_cf8[4], _cf8[5], _cf8[6], _cf8[7]);\n\
                 }}\n\
                 for (uint idx = tid; idx < tile_len * kQkRopeDim; idx += {threads}u) {{\n\
                     uint k = idx / kQkRopeDim;\n\
                     uint d = idx - k * kQkRopeDim;\n\
                     pe_smem[k][d] = {kv_load}(k_pe[size_t(t_base + k) * kQkRopeDim + size_t(d)]);\n\
                 }}\n\
                 if (tid < tile_len) sc_smem[tid] = kv_scales[t_base + tid];\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 for (uint k = 0u; k < kTileT; ++k) {{\n\
                     if (k >= tile_len) break;\n\
                     float sc = sc_smem[k];\n\
                     float qk_scale = sc * p.inv_sqrt_d;\n\
                     float4 cv[kVec4PerLane];\n\
                     for (uint v = 0u; v < kVec4PerLane; ++v) cv[v] = c_smem[k][v][lane];\n\
                     float pe_f[kElemsPe];\n\
                     for (uint e = 0u; e < kElemsPe; ++e) pe_f[e] = pe_smem[k][lane * kElemsPe + e];\n\
                     for (uint h = 0u; h < kQPerWarp; ++h) {{\n\
                         float qk = 0.0f;\n\
                         for (uint v = 0u; v < kVec4PerLane; ++v) {{\n\
                             qk = fma(q_nope_reg[h][v * 4u + 0u], cv[v].x, qk);\n\
                             qk = fma(q_nope_reg[h][v * 4u + 1u], cv[v].y, qk);\n\
                             qk = fma(q_nope_reg[h][v * 4u + 2u], cv[v].z, qk);\n\
                             qk = fma(q_nope_reg[h][v * 4u + 3u], cv[v].w, qk);\n\
                         }}\n\
                         for (uint e = 0u; e < kElemsPe; ++e) {{\n\
                             qk = fma(q_pe_reg[h][e], pe_f[e], qk);\n\
                         }}\n\
                         qk = simd_sum(qk) * qk_scale;\n\
                         float m_old = m_w[h];\n\
                         float m_new = max(m_old, qk);\n\
                         float alpha = exp(m_old - m_new);\n\
                         float pv = exp(qk - m_new);\n\
                         m_w[h] = m_new;\n\
                         l_w[h] = l_w[h] * alpha + pv;\n\
                         float pv_sc = pv * sc;\n\
                         for (uint v = 0u; v < kVec4PerLane; ++v) {{\n\
                             o_acc[h][v * 4u + 0u] = fma(pv_sc, cv[v].x, o_acc[h][v * 4u + 0u] * alpha);\n\
                             o_acc[h][v * 4u + 1u] = fma(pv_sc, cv[v].y, o_acc[h][v * 4u + 1u] * alpha);\n\
                             o_acc[h][v * 4u + 2u] = fma(pv_sc, cv[v].z, o_acc[h][v * 4u + 2u] * alpha);\n\
                             o_acc[h][v * 4u + 3u] = fma(pv_sc, cv[v].w, o_acc[h][v * 4u + 3u] * alpha);\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             for (uint h = 0u; h < kQPerWarp; ++h) {{\n\
                 uint q_head = q_head_base + warp_id * kQPerWarp + h;\n\
                 float inv_l = (l_w[h] > 0.0f) ? (1.0f / l_w[h]) : 0.0f;\n\
                 for (uint hf = 0u; hf < kHalves; ++hf) {{\n\
                     for (uint e = 0u; e < 8u; ++e) {{\n\
                         uint r = hf * 256u + lane * 8u + e;\n\
                         uint out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + r;\n\
                         float val = o_acc[h][hf * 8u + e] * inv_l;"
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
            indent: "                ",
        };
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "            }}\n\
             }}\n\
             if (lane == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_w[h] + log(max(l_w[h], 1.0e-30f));\n\
             }}\n\
             }}\n\
             }}"
        );
        [(num_q_heads / q_group) as u32, 1, split_kv as u32]
    } else {
        let _ = writeln!(
            out,
            "    uint q_head = tgid.x;\n\
             if (q_head >= kNumQHeads) return;\n\
             threadgroup float q_nope_smem[kKvLoraRank];\n\
             threadgroup float q_pe_smem[kQkRopeDim];\n\
             threadgroup float o_smem[kKvLoraRank];\n\
             for (uint r = tid; r < kKvLoraRank; r += {threads}u) {{\n\
                 q_nope_smem[r] = float(q_nope[q_head * kKvLoraRank + r]);\n\
                 o_smem[r] = 0.0f;\n\
             }}\n\
             for (uint d = tid; d < kQkRopeDim; d += {threads}u) {{\n\
                 q_pe_smem[d] = float(q_pe[q_head * kQkRopeDim + d]);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             uint tok_begin = (p.seq_len * split_id) / num_splits;\n\
             uint tok_end = (p.seq_len * (split_id + 1u)) / num_splits;\n\
             float m_i = -1.0e30f;\n\
             float l_i = 0.0f;\n\
             for (uint t = tok_begin; t < tok_end; ++t) {{\n\
                 size_t c_base = size_t(t) * kKvLoraRank;\n\
                 size_t pe_base = size_t(t) * kQkRopeDim;\n\
                 float sc = kv_scales[t];\n\
                 float qk = 0.0f;\n\
                 for (uint r = lane; r < kKvLoraRank; r += 32u) {{\n\
                     qk = fma(q_nope_smem[r], {kv_load}(c_kv[c_base + r]) * sc, qk);\n\
                 }}\n\
                 for (uint d = lane; d < kQkRopeDim; d += 32u) {{\n\
                     qk = fma(q_pe_smem[d], {kv_load}(k_pe[pe_base + d]) * sc, qk);\n\
                 }}\n\
                 qk = simd_sum(qk) * p.inv_sqrt_d;\n\
                 float m_new = max(m_i, qk);\n\
                 float alpha = exp(m_i - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 l_i = l_i * alpha + pv;\n\
                 for (uint r = tid; r < kKvLoraRank; r += {threads}u) {{\n\
                     o_smem[r] = fma(pv, {kv_load}(c_kv[c_base + r]) * sc, o_smem[r] * alpha);\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             for (uint r = tid; r < kKvLoraRank; r += {threads}u) {{\n\
                 uint out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + r;\n\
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
    reason = "Passes unpacked KernelBody::RecurrentGdnStep fields directly for MSL codegen."
)]
fn emit_recurrent_gdn(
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

    let _ = writeln!(
        out,
        "kernel void {sym}(\n\
             {},\n\
             uint h [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumHeads = {num_heads}u;\n\
             constexpr uint kHeadRatio = {head_ratio}u;\n\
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
fn emit_causal_conv1d(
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
    reason = "Passes unpacked KernelBody::RecurrentSsmStep fields directly for MSL codegen."
)]
fn emit_recurrent_ssm(
    out: &mut String,
    sym: &str,
    num_heads: usize,
    head_dim: usize,
    d_state: usize,
    state_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let st_ty = state_enc.metal_storage_type();
    let threads = program.schedule.block_threads;
    let _ = writeln!(
        out,
        "kernel void {sym}(\n\
             device const bfloat* x [[buffer(0)]],\n\
             device const float* dt_in [[buffer(1)]],\n\
             device const float* dt_bias [[buffer(2)]],\n\
             device const float* a_param [[buffer(3)]],\n\
             device const float* b_in [[buffer(4)]],\n\
             device const float* c_in [[buffer(5)]],\n\
             device const float* d_skip [[buffer(6)]],\n\
             device {st_ty}* state [[buffer(7)]],\n\
             device float* out [[buffer(8)]],\n\
             uint h [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             constexpr uint kNumHeads = {num_heads}u;\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kDState = {d_state}u;\n\
             if (h >= kNumHeads) return;\n\
             threadgroup float b_smem[kDState];\n\
             threadgroup float c_smem[kDState];\n\
             for (uint s = tid; s < kDState; s += {threads}u) {{\n\
                 b_smem[s] = b_in[h * kDState + s];\n\
                 c_smem[s] = c_in[h * kDState + s];\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float dt = softplus_f32(dt_in[h] + dt_bias[h]);\n\
             float decay = exp(a_param[h] * dt);\n\
             float d_val = d_skip[h];\n\
             for (uint p = tid; p < kHeadDim; p += {threads}u) {{\n\
                 float x_val = float(x[h * kHeadDim + p]);\n\
                 float dt_x = dt * x_val;\n\
                 size_t s_base = (size_t(h) * kHeadDim + size_t(p)) * kDState;\n\
                 float y = d_val * x_val;\n\
                 for (uint s = 0u; s < kDState; ++s) {{\n\
                     float h_new = fma(dt_x, b_smem[s], decay * float(state[s_base + s]));\n\
                     state[s_base + s] = {st_ty}(h_new);\n\
                     y = fma(c_smem[s], h_new, y);\n\
                 }}\n\
                 uint out_idx = h * kHeadDim + p;"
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
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [num_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RopeQkNormKvWrite fields directly for MSL codegen."
)]
fn emit_rope_qknorm_kv_write(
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
    let is_fp8 = matches!(kv_enc, QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8);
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

    if is_fp8 {
        let k_st = msl_store_expr(kv_enc, "vec_smem[d] * inv_sc");
        let v_st = msl_store_expr(kv_enc, "v_smem[d] * inv_sc");
        let _ = writeln!(
            out,
            "        float local_max = 0.0f;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 local_max = max(local_max, max(abs(vec_smem[d]), abs(v_smem[d])));\n\
             }}\n\
             float amax = tg_reduce_max(local_max, tid, {threads}u, red_smem);\n\
             float sc = max(amax / 448.0f, 1.0e-6f);\n\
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

fn msl_scalar_type(ty: &str) -> &str {
    match ty.trim() {
        "int32_t" | "int" => "int",
        "uint32_t" | "uint" | "unsigned int" => "uint",
        "size_t" | "uint64_t" => "ulong",
        "int64_t" => "long",
        "float" => "float",
        other => other,
    }
}

fn emit_custom_metal(
    out: &mut String,
    sym: &str,
    custom: &CustomKernelOp,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> anyhow::Result<[u32; 3]> {
    let Some(InlineTarget::MetalMsl {
        helper_code,
        body_code,
    }) = custom.resolve_target(TargetArch::Metal)
    else {
        anyhow::bail!(
            "CustomKernelOp {} missing MetalMsl target for metal",
            custom.op_name
        );
    };

    if !custom.doc.is_empty() {
        let _ = writeln!(out, "\n// CustomKernelOp: {}", custom.op_name);
        for line in custom.doc.lines() {
            let _ = writeln!(out, "// {line}");
        }
    }

    if !custom.scalar_params.is_empty() {
        let _ = writeln!(out, "\nstruct {sym}_params {{");
        for (ty, name) in &custom.scalar_params {
            let _ = writeln!(out, "    {} {name};", msl_scalar_type(ty));
        }
        let _ = writeln!(out, "}};");
    }

    if !helper_code.trim().is_empty() {
        let _ = writeln!(out, "\n{helper_code}");
    }

    let mut params = Vec::new();
    for (idx, arg) in custom.args.iter().enumerate() {
        let cv = if arg.read_only { "const " } else { "" };
        let ty = arg.encoding.metal_storage_type();
        params.push(format!("device {cv}{ty}* {} [[buffer({idx})]]", arg.name));
    }
    if !custom.scalar_params.is_empty() {
        let buf_idx = custom.args.len();
        params.push(format!("constant {sym}_params& p [[buffer({buf_idx})]]"));
    }
    params.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    params.push("uint tid [[thread_index_in_threadgroup]]".to_owned());
    params.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
    params.push("uint lane [[thread_index_in_simdgroup]]".to_owned());

    let _ = writeln!(
        out,
        "\nkernel void {sym}(\n    {}\n) {{",
        params.join(",\n    ")
    );
    let _ = writeln!(out, "    (void)tgid; (void)tid; (void)sg; (void)lane;");

    let default_out_enc = req
        .quantize_out
        .or_else(|| {
            custom
                .args
                .iter()
                .find(|a| a.role == ArgRole::Output)
                .map(|a| a.encoding)
        })
        .unwrap_or(QuantEncoding::F32);
    let out_buf_name = custom
        .args
        .iter()
        .find(|a| a.role == ArgRole::Output)
        .map_or("out", |a| a.name.as_str());

    if body_code.contains("// @EPILOGUE") && !program.epilogue.is_empty() {
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "gate_val",
            outer_scale: "outer_scale",
            residual_expr: "residual_val",
            bias_expr: "bias_val",
            scatter_weight: "scatter_weight",
            out_buf: out_buf_name,
            out_scale_buf: "out_scales",
            out_idx: "out_idx",
            default_out_enc,
            indent: "    ",
        };
        let epilogue_code = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
        let spliced = body_code.replace("// @EPILOGUE", epilogue_code.trim_end());
        let _ = writeln!(out, "{spliced}");
    } else {
        let _ = writeln!(out, "{body_code}");
    }
    let _ = writeln!(out, "}}");
    Ok(custom.grid_expr)
}
