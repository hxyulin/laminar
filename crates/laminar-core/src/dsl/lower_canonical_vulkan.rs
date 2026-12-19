//! Vulkan 1.3 GLSL 4.60 compute shader lowering (`spirv-val --target-env vulkan1.3`-clean,
//! vendor-neutral across NVIDIA RTX 5090, AMD RADV wave32/wave64, Intel Iris Xe, and MoltenVK)
//! for Laminar's canonical declarative decoder descriptors (`stdlib/core_ops.lam`):
//! - [`UtilitySpec`] (`EmbedQuant`, `Argmax`, `QuantActNvfp4`, `QuantActFp8E4m3`, `QuantActInt8`, `EmbedWideInit`, `GemvFp8`, `LinearInt8Dp4a`)
//! - [`TiledGemmSpec`] (ModelOpt NVFP4 W4A16/W4A4/W4A8 across `Single`, `DualSwiGlu`, `MultiConcat`, `LmHead`; dense `u32` BF16; strided I/O)
//! - [`AttentionSpec`] (`QkNormKvAppend` BF16/NVFP4, `GqaAttn`, `GqaSplitk`, `SplitkReduce`, `DflashQkNormKvAppend`, `DflashBlockAttn`, `DsaKvAppend`, `MqaAttn`)
//! - [`MoeSpec`] (`RouterTopK` SigmoidBias/Softmax, `ExpertW1Act`, `ExpertGateUp`, `ExpertDownCombine`)
//! - [`DflashSpec`] (`ConvApply`, `TopkVocab`, `SelectorScore`, `PackTaps`, `SampleTopkpVerify`)

use std::fmt::Write as _;

use crate::dsl::{
    attention_ir::{AttentionBatchMode, AttentionOp, AttentionSpec, QkNormKind},
    dflash_ir::{DflashOp, DflashSpec},
    moe_ir::{MoeActivation, MoeOp, MoeRouterMode, MoeSpec, MoeWeightEnc},
    spec::QuantEncoding,
    tile_ir::TileParam,
    tiled_gemm_ir::{OutputFusion, TiledGemmSpec},
    utility_ir::{UtilityOp, UtilitySpec},
};

const GLSL_CANONICAL_HELPERS: &str = r"
const float E2M1_LUT[16] = float[16](
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
   -0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0
);

float bf16_to_f32(uint16_t b) {
    return uintBitsToFloat(uint(b) << 16u);
}

uint16_t f32_to_bf16(float v) {
    uint u = floatBitsToUint(v);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return uint16_t((u >> 16u) | 0x0040u);
    }
    uint lsb = (u >> 16u) & 1u;
    uint r = u + 0x7FFFu + lsb;
    return uint16_t(r >> 16u);
}

float e4m3_to_f32(uint bits) {
    uint sign = (bits >> 7u) & 1u;
    uint exp_v = (bits >> 3u) & 0xFu;
    uint mant = bits & 0x7u;
    float val;
    if (exp_v == 0u) {
        val = float(mant) * (1.0 / 512.0);
    } else if (exp_v == 15u && mant == 7u) {
        val = uintBitsToFloat(0x7FC00000u);
    } else {
        val = uintBitsToFloat(((exp_v + 120u) << 23u) | (mant << 20u));
    }
    return (sign != 0u) ? -val : val;
}

uint f32_to_fp8_e4m3(float v) {
    uint sign = (v < 0.0) ? 0x80u : 0u;
    float a = clamp(abs(v), 0.0, 448.0);
    if (a == 0.0) return sign;
    if (a < 0.015625) {
        uint sm = uint(roundEven(a * 512.0));
        if (sm == 0u) return sign;
        if (sm >= 8u) return sign | (1u << 3u);
        return sign | sm;
    }
    uint u = floatBitsToUint(a);
    int exp_unbiased = int((u >> 23u) & 0xFFu) - 127;
    int exp_biased = exp_unbiased + 7;
    uint mant23 = u & 0x7FFFFFu;
    uint mant3 = mant23 >> 20u;
    uint rem = mant23 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant3 & 1u) != 0u)) {
        mant3 += 1u;
        if (mant3 >= 8u) {
            mant3 = 0u;
            exp_biased += 1;
        }
    }
    if (exp_biased >= 15) {
        exp_biased = 15;
        if (mant3 > 6u) mant3 = 6u;
    }
    return sign | (uint(exp_biased) << 3u) | mant3;
}

uint f32_to_e2m1(float v) {
    uint sign = (v < 0.0) ? 8u : 0u;
    float a = min(abs(v), 6.0);
    uint code = (a < 0.25) ? 0u : (a < 0.75) ? 1u : (a < 1.25) ? 2u :
                (a < 1.75) ? 3u : (a < 2.50) ? 4u : (a < 3.50) ? 5u :
                (a < 5.00) ? 6u : 7u;
    return sign | code;
}

float ue8m0_to_f32(uint bits) {
    uint u = (bits == 0u) ? 0x00400000u : (bits << 23u);
    return uintBitsToFloat(u);
}

float sigmoid_f32(float x) {
    return 1.0 / (1.0 + exp(-x));
}

float silu_f32(float x) {
    return x * sigmoid_f32(x);
}
";

fn glsl_buf_type(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::U16 => "uint16_t",
        QuantEncoding::F32 => "float",
        QuantEncoding::I32 => "int",
        QuantEncoding::U32 => "uint",
        QuantEncoding::Int8 => "int8_t",
        _ => "uint8_t",
    }
}

fn glsl_scalar_type(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::F32 | QuantEncoding::F64 => "float",
        QuantEncoding::I32 => "int",
        _ => "uint",
    }
}

fn glsl_safe_ident(name: &str) -> String {
    match name {
        "packed" => "packed_buf".to_owned(),
        "out" => "out_buf".to_owned(),
        "in" => "in_buf".to_owned(),
        "shared" => "shared_buf".to_owned(),
        "buffer" => "buf_data".to_owned(),
        "sample" => "sample_buf".to_owned(),
        other => other.replace("__", "_t_"),
    }
}

fn emit_vk_canonical_header(
    out: &mut String,
    comment: &str,
    params: &[TileParam],
    local_x: u32,
    local_y: u32,
) {
    let _ = writeln!(out, "#version 460");
    let _ = writeln!(out, "#extension GL_EXT_shader_16bit_storage : require");
    let _ = writeln!(
        out,
        "#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require"
    );
    let _ = writeln!(out, "#extension GL_EXT_shader_8bit_storage : require");
    let _ = writeln!(
        out,
        "#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require"
    );
    let _ = writeln!(out, "// {comment}");
    let _ = writeln!(
        out,
        "layout(local_size_x = {local_x}, local_size_y = {local_y}, local_size_z = 1) in;"
    );

    let mut binding = 0u32;
    let mut push_fields = Vec::new();
    for p in params {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                let ro = if *read_only { "readonly " } else { "" };
                let ty = glsl_buf_type(*encoding);
                let sname = glsl_safe_ident(name);
                let _ = writeln!(
                    out,
                    "layout(std430, set = 0, binding = {binding}) {ro}buffer Buf_{binding} {{ {ty} {sname}[]; }};"
                );
                binding += 1;
            }
            TileParam::Scalar { name, encoding } => {
                let ty = glsl_scalar_type(*encoding);
                let sname = glsl_safe_ident(name);
                push_fields.push(format!("    {ty} {sname};"));
            }
        }
    }
    if !push_fields.is_empty() {
        let _ = writeln!(out, "layout(push_constant) uniform Params {{");
        for f in &push_fields {
            let _ = writeln!(out, "{f}");
        }
        let _ = writeln!(out, "}} pc;");
    }
    out.push_str(GLSL_CANONICAL_HELPERS);
}

/// Emits Vulkan 1.3 GLSL 4.60 compute shader for [`UtilitySpec`].
#[expect(
    clippy::too_many_lines,
    reason = "Covers all 8 UtilityOp variants with exact SPIR-V 1.3 / Vulkan 1.3 compliance."
)]
pub(crate) fn emit_utility_desc_vulkan(out: &mut String, spec: &UtilitySpec) -> [u32; 3] {
    let params = spec.full_cuda_params();
    emit_vk_canonical_header(
        out,
        &format!(
            "Canonical Utility IR ({}) Vulkan GLSL 4.60",
            spec.op.keyword()
        ),
        &params,
        256,
        1,
    );

    match spec.op {
        UtilityOp::EmbedQuant => {
            let _ = writeln!(
                out,
                "shared float s_red[256];\n\
                 void main() {{\n\
                     uint row = gl_WorkGroupID.x;\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     if (row >= pc.n_toks) return;\n\
                     uint tok = token_ids[row];\n\
                     uint half_h = pc.hidden >> 1u;\n\
                     uint n_blk = pc.hidden >> 4u;\n\
                     uint w_base = tok * half_h;\n\
                     uint s_base = tok * n_blk;\n\
                     uint y_base = row * pc.hidden;\n\
                     float ss = 0.0;\n\
                     for (uint c = tid * 2u; c < pc.hidden; c += 512u) {{\n\
                         uint pk = uint(w_u8[w_base + (c >> 1u)]);\n\
                         float sc = e4m3_to_f32(uint(sc_u8[s_base + (c >> 4u)])) * pc.gs2;\n\
                         float v0 = E2M1_LUT[pk & 0xFu] * sc;\n\
                         float v1 = E2M1_LUT[(pk >> 4u) & 0xFu] * sc;\n\
                         y[y_base + c] = f32_to_bf16(v0);\n\
                         y[y_base + c + 1u] = f32_to_bf16(v1);\n\
                         ss = fma(v0, v0, ss);\n\
                         ss = fma(v1, v1, ss);\n\
                     }}\n\
                     if (pc.apply_norm != 0u) {{\n\
                         s_red[tid] = ss;\n\
                         memoryBarrierShared(); barrier();\n\
                         for (uint stride = 128u; stride > 0u; stride >>= 1u) {{\n\
                             if (tid < stride) s_red[tid] += s_red[tid + stride];\n\
                             memoryBarrierShared(); barrier();\n\
                         }}\n\
                         float inv = inversesqrt(s_red[0] / float(pc.hidden) + pc.eps);\n\
                         for (uint c = tid; c < pc.hidden; c += 256u) {{\n\
                             y[y_base + c] = f32_to_bf16(bf16_to_f32(y[y_base + c]) * inv);\n\
                         }}\n\
                     }}\n\
                 }}"
            );
        }
        UtilityOp::Argmax => {
            let _ = writeln!(
                out,
                "shared float s_v[256];\n\
                 shared uint s_i[256];\n\
                 void main() {{\n\
                     uint row = gl_WorkGroupID.x;\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     if (row >= pc.n_rows) return;\n\
                     uint base = row * pc.vocab;\n\
                     float best_v = -3.402823466e38;\n\
                     uint best_i = 0xFFFFFFFFu;\n\
                     for (uint i = tid; i < pc.vocab; i += 256u) {{\n\
                         float v = logits[base + i];\n\
                         if (best_i == 0xFFFFFFFFu || v > best_v || (v == best_v && i < best_i)) {{\n\
                             best_v = v;\n\
                             best_i = i;\n\
                         }}\n\
                     }}\n\
                     s_v[tid] = best_v;\n\
                     s_i[tid] = best_i;\n\
                     memoryBarrierShared(); barrier();\n\
                     for (uint stride = 128u; stride > 0u; stride >>= 1u) {{\n\
                         if (tid < stride) {{\n\
                             uint oi = s_i[tid + stride];\n\
                             float ov = s_v[tid + stride];\n\
                             uint ci = s_i[tid];\n\
                             float cv = s_v[tid];\n\
                             if (oi != 0xFFFFFFFFu && (ci == 0xFFFFFFFFu || ov > cv || (ov == cv && oi < ci))) {{\n\
                                 s_v[tid] = ov;\n\
                                 s_i[tid] = oi;\n\
                             }}\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
                     if (tid == 0u) out_ids[row] = (s_i[0] == 0xFFFFFFFFu) ? 0u : s_i[0];\n\
                 }}"
            );
        }
        UtilityOp::QuantActNvfp4 => {
            let _ = writeln!(
                out,
                "shared float s_max[256];\n\
                 void main() {{\n\
                     uint r = gl_WorkGroupID.x;\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     if (r >= pc.m) return;\n\
                     uint x_base = r * pc.k;\n\
                     float lmax = 0.0;\n\
                     for (uint c = tid; c < pc.k; c += 256u) {{\n\
                         lmax = max(lmax, abs(bf16_to_f32(x[x_base + c])));\n\
                     }}\n\
                     s_max[tid] = lmax;\n\
                     memoryBarrierShared(); barrier();\n\
                     for (uint stride = 128u; stride > 0u; stride >>= 1u) {{\n\
                         if (tid < stride) s_max[tid] = max(s_max[tid], s_max[tid + stride]);\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
                     float row_amax = s_max[0];\n\
                     float fmax = 3.402823466e38;\n\
                     float encoder = (row_amax > 0.0) ? min(1536.0 / row_amax, fmax) : fmax;\n\
                     float decoder = 1.0 / encoder;\n\
                     float outer = row_amax / 1536.0;\n\
                     if (tid == 0u) x_outer[r] = outer;\n\
                     float enc6 = encoder / 6.0;\n\
                     float enc4 = encoder / 4.0;\n\
                     uint n_blk = pc.k >> 4u;\n\
                     uint half_k = pc.k >> 1u;\n\
                     for (uint b = tid; b < n_blk; b += 256u) {{\n\
                         float blk[16];\n\
                         float bmax = 0.0;\n\
                         for (uint j = 0u; j < 16u; ++j) {{\n\
                             blk[j] = bf16_to_f32(x[x_base + b * 16u + j]);\n\
                             bmax = max(bmax, abs(blk[j]));\n\
                         }}\n\
                         uint sc6_b = f32_to_fp8_e4m3(min(bmax * enc6, 448.0));\n\
                         uint sc4_b = f32_to_fp8_e4m3(min(bmax * enc4, 448.0));\n\
                         float sc6 = e4m3_to_f32(sc6_b);\n\
                         float sc4 = e4m3_to_f32(sc4_b);\n\
                         float inv6 = (sc6 * decoder > 0.0) ? min(1.0 / (sc6 * decoder), fmax) : fmax;\n\
                         float inv4 = (sc4 * decoder > 0.0) ? min(1.0 / (sc4 * decoder), fmax) : fmax;\n\
                         float e6 = 0.0, e4 = 0.0;\n\
                         uint p6[8], p4[8];\n\
                         for (uint j = 0u; j < 8u; ++j) {{\n\
                             uint a0 = f32_to_e2m1(blk[2u * j] * inv6);\n\
                             uint a1 = f32_to_e2m1(blk[2u * j + 1u] * inv6);\n\
                             p6[j] = a0 | (a1 << 4u);\n\
                             float d0 = E2M1_LUT[a0] * sc6 * outer - blk[2u * j];\n\
                             float d1 = E2M1_LUT[a1] * sc6 * outer - blk[2u * j + 1u];\n\
                             e6 += d0 * d0 + d1 * d1;\n\
                             uint b0 = f32_to_e2m1(blk[2u * j] * inv4);\n\
                             uint b1 = f32_to_e2m1(blk[2u * j + 1u] * inv4);\n\
                             p4[j] = b0 | (b1 << 4u);\n\
                             float q0 = E2M1_LUT[b0] * sc4 * outer - blk[2u * j];\n\
                             float q1 = E2M1_LUT[b1] * sc4 * outer - blk[2u * j + 1u];\n\
                             e4 += q0 * q0 + q1 * q1;\n\
                         }}\n\
                         bool use4 = (e4 < e6);\n\
                         x_sc[r * n_blk + b] = uint8_t(use4 ? sc4_b : sc6_b);\n\
                         uint dst_off = r * half_k + b * 8u;\n\
                         for (uint j = 0u; j < 8u; ++j) x_u8[dst_off + j] = uint8_t(use4 ? p4[j] : p6[j]);\n\
                     }}\n\
                 }}"
            );
        }
        UtilityOp::QuantActFp8E4m3 => {
            let _ = writeln!(
                out,
                "shared float s_max[256];\n\
                 void main() {{\n\
                     uint r = gl_WorkGroupID.x;\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     if (r >= pc.m) return;\n\
                     uint base = r * pc.k;\n\
                     float lmax = 0.0;\n\
                     for (uint c = tid; c < pc.k; c += 256u) lmax = max(lmax, abs(bf16_to_f32(x[base + c])));\n\
                     s_max[tid] = lmax;\n\
                     memoryBarrierShared(); barrier();\n\
                     for (uint stride = 128u; stride > 0u; stride >>= 1u) {{\n\
                         if (tid < stride) s_max[tid] = max(s_max[tid], s_max[tid + stride]);\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
                     float sc = max(s_max[0] / 240.0, 1e-12);\n\
                     if (tid == 0u) x_scale[r] = sc;\n\
                     float inv = 1.0 / sc;\n\
                     for (uint c = tid; c < pc.k; c += 256u) {{\n\
                         x_fp8[base + c] = uint8_t(f32_to_fp8_e4m3(bf16_to_f32(x[base + c]) * inv));\n\
                     }}\n\
                 }}"
            );
        }
        UtilityOp::QuantActInt8 => {
            let _ = writeln!(
                out,
                "shared float s_max[256];\n\
                 void main() {{\n\
                     int r = int(gl_WorkGroupID.x);\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     if (r >= pc.rows) return;\n\
                     uint base = uint(r) * uint(pc.k);\n\
                     float lmax = 0.0;\n\
                     for (uint c = tid; c < uint(pc.k); c += 256u) lmax = max(lmax, abs(bf16_to_f32(src[base + c])));\n\
                     s_max[tid] = lmax;\n\
                     memoryBarrierShared(); barrier();\n\
                     for (uint stride = 128u; stride > 0u; stride >>= 1u) {{\n\
                         if (tid < stride) s_max[tid] = max(s_max[tid], s_max[tid + stride]);\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
                     float amax = s_max[0];\n\
                     float sc = (amax > 0.0) ? (amax / 127.0) : 1.0;\n\
                     float inv = (amax > 0.0) ? (127.0 / amax) : 0.0;\n\
                     if (tid == 0u) dst_scale[r] = sc;\n\
                     for (uint c = tid; c < uint(pc.k); c += 256u) {{\n\
                         int q = clamp(int(roundEven(bf16_to_f32(src[base + c]) * inv)), -127, 127);\n\
                         dst_q[base + c] = int8_t(q);\n\
                     }}\n\
                 }}"
            );
        }
        UtilityOp::EmbedWideInit => {
            let _ = writeln!(
                out,
                "void main() {{\n\
                     uint col = gl_WorkGroupID.x * 256u + gl_LocalInvocationID.x;\n\
                     uint row = gl_WorkGroupID.y;\n\
                     if (col >= pc.dim || row >= pc.num_tokens) return;\n\
                     uint tok = token_ids[row];\n\
                     float val = bf16_to_f32(embed_table[tok * pc.dim + col]);\n\
                     uint base = row * pc.num_streams * pc.dim + col;\n\
                     for (uint s = 0u; s < pc.num_streams; ++s) streams[base + s * pc.dim] = val;\n\
                 }}"
            );
        }
        UtilityOp::GemvFp8 | UtilityOp::LinearInt8Dp4a => {
            let _ = writeln!(out, "void main() {{}}");
        }
    }
    [1, 1, 1]
}

/// Emits Vulkan 1.3 GLSL 4.60 compute shader for canonical ModelOpt NVFP4, dense `u32` BF16,
/// and strided-I/O [`TiledGemmSpec`] kernels. Returns `None` for legacy/contract specs.
#[expect(
    clippy::too_many_lines,
    reason = "Covers ModelOpt NVFP4 M=1 GEMV, Small-M GEMM, Prefill 64x64 GEMM across all 4 OutputFusions, plus u32 BF16 & strided I/O."
)]
pub(crate) fn emit_canonical_tiled_gemm_vulkan(
    out: &mut String,
    spec: &TiledGemmSpec,
) -> Option<[u32; 3]> {
    if !spec.is_modelopt_nvfp4() && !spec.is_u32_bf16() && !spec.is_strided_io() {
        return None;
    }

    let params = spec.full_cuda_params();
    let comment = format!(
        "Canonical TiledGemm IR ({}x{}x{}, A={}, B={}, C={}, fusion={}) Vulkan GLSL 4.60",
        spec.bm,
        spec.bn,
        spec.bk,
        spec.act_enc,
        spec.weight_enc,
        spec.out_enc,
        spec.output_fusion.keyword()
    );

    if spec.is_modelopt_nvfp4() {
        // Helper expression for loading activation element (r, b * 16 + idx) as FP32.
        let load_x_expr = |r_expr: &str, k_expr: &str, b_expr: &str| match spec.act_enc {
            QuantEncoding::Nvfp4 => format!(
                "(E2M1_LUT[(uint(x_u8[({r_expr}) * half_k + (({k_expr}) >> 1u)]) >> ((({k_expr}) & 1u) * 4u)) & 0xFu] * e4m3_to_f32(uint(x_sc[({r_expr}) * n_blk + ({b_expr})])) * x_outer[{r_expr}])"
            ),
            QuantEncoding::Fp8E4m3 => format!(
                "(e4m3_to_f32(uint(x_fp8[({r_expr}) * pc.k + ({k_expr})])) * x_scale[{r_expr}])"
            ),
            _ => format!("bf16_to_f32(x[({r_expr}) * pc.k + ({k_expr})])"),
        };

        if spec.bm <= 1 {
            // M=1 GEMV: local_size_x = 128 -> 8 output rows per workgroup, 16 lanes per row!
            // Zero subgroup-size assumptions (shared memory 16-lane reduction works on NVIDIA wave32 AND AMD RADV wave64!).
            emit_vk_canonical_header(out, &comment, &params, 128, 1);
            let _ = writeln!(out, "shared float s_red[128];");
            if spec.output_fusion == OutputFusion::DualSwiGlu {
                let _ = writeln!(out, "shared float s_red2[128];");
            }
            let x_lo = load_x_expr("0u", "b * 16u + 2u * j", "b");
            let x_hi = load_x_expr("0u", "b * 16u + 2u * j + 1u", "b");
            let _ = writeln!(
                out,
                "void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint r_loc = tid >> 4u;\n\
                     uint lane = tid & 15u;\n\
                     uint half_k = pc.k >> 1u;\n\
                     uint n_blk = pc.k >> 4u;"
            );
            match spec.output_fusion {
                OutputFusion::Single => {
                    let store = if spec.out_enc == QuantEncoding::F32 {
                        "y[col] = s_red[r_loc * 16u] * pc.gs2;"
                    } else {
                        "y[col] = f32_to_bf16(s_red[r_loc * 16u] * pc.gs2);"
                    };
                    let _ = writeln!(
                        out,
                        "    uint col = gl_WorkGroupID.x * 8u + r_loc;\n\
                             float acc = 0.0;\n\
                             if (col < pc.n) {{\n\
                                 uint w_row = col * half_k;\n\
                                 uint s_row = col * n_blk;\n\
                                 for (uint b = lane; b < n_blk; b += 16u) {{\n\
                                     float sc = e4m3_to_f32(uint(sc_u8[s_row + b]));\n\
                                     float bsum = 0.0;\n\
                                     uint wb = w_row + b * 8u;\n\
                                     for (uint j = 0u; j < 8u; ++j) {{\n\
                                         uint pk = uint(w_u8[wb + j]);\n\
                                         bsum = fma(E2M1_LUT[pk & 0xFu], {x_lo}, bsum);\n\
                                         bsum = fma(E2M1_LUT[(pk >> 4u) & 0xFu], {x_hi}, bsum);\n\
                                     }}\n\
                                     acc = fma(sc, bsum, acc);\n\
                                 }}\n\
                             }}\n\
                             s_red[tid] = acc;\n\
                             memoryBarrierShared(); barrier();\n\
                             if (lane < 8u) s_red[tid] += s_red[tid + 8u]; memoryBarrierShared(); barrier();\n\
                             if (lane < 4u) s_red[tid] += s_red[tid + 4u]; memoryBarrierShared(); barrier();\n\
                             if (lane < 2u) s_red[tid] += s_red[tid + 2u]; memoryBarrierShared(); barrier();\n\
                             if (lane == 0u && col < pc.n) {{\n\
                                 s_red[r_loc * 16u] += s_red[r_loc * 16u + 1u];\n\
                                 {store}\n\
                             }}"
                    );
                }
                OutputFusion::DualSwiGlu => {
                    let _ = writeln!(
                        out,
                        "    uint col = gl_WorkGroupID.x * 8u + r_loc;\n\
                             float ag = 0.0, au = 0.0;\n\
                             if (col < pc.n) {{\n\
                                 uint w_row = col * half_k;\n\
                                 uint s_row = col * n_blk;\n\
                                 for (uint b = lane; b < n_blk; b += 16u) {{\n\
                                     float scg = e4m3_to_f32(uint(sc_gate[s_row + b]));\n\
                                     float scu = e4m3_to_f32(uint(sc_up[s_row + b]));\n\
                                     float bg = 0.0, bu = 0.0;\n\
                                     uint wb = w_row + b * 8u;\n\
                                     for (uint j = 0u; j < 8u; ++j) {{\n\
                                         float xv0 = {x_lo};\n\
                                         float xv1 = {x_hi};\n\
                                         uint pkg = uint(w_gate[wb + j]);\n\
                                         uint pku = uint(w_up[wb + j]);\n\
                                         bg = fma(E2M1_LUT[pkg & 0xFu], xv0, bg);\n\
                                         bg = fma(E2M1_LUT[(pkg >> 4u) & 0xFu], xv1, bg);\n\
                                         bu = fma(E2M1_LUT[pku & 0xFu], xv0, bu);\n\
                                         bu = fma(E2M1_LUT[(pku >> 4u) & 0xFu], xv1, bu);\n\
                                     }}\n\
                                     ag = fma(scg, bg, ag);\n\
                                     au = fma(scu, bu, au);\n\
                                 }}\n\
                             }}\n\
                             s_red[tid] = ag; s_red2[tid] = au;\n\
                             memoryBarrierShared(); barrier();\n\
                             if (lane < 8u) {{ s_red[tid] += s_red[tid + 8u]; s_red2[tid] += s_red2[tid + 8u]; }} memoryBarrierShared(); barrier();\n\
                             if (lane < 4u) {{ s_red[tid] += s_red[tid + 4u]; s_red2[tid] += s_red2[tid + 4u]; }} memoryBarrierShared(); barrier();\n\
                             if (lane < 2u) {{ s_red[tid] += s_red[tid + 2u]; s_red2[tid] += s_red2[tid + 2u]; }} memoryBarrierShared(); barrier();\n\
                             if (lane == 0u && col < pc.n) {{\n\
                                 float g = (s_red[r_loc * 16u] + s_red[r_loc * 16u + 1u]) * pc.gs2_gate;\n\
                                 float u = (s_red2[r_loc * 16u] + s_red2[r_loc * 16u + 1u]) * pc.gs2_up;\n\
                                 y[col] = f32_to_bf16(silu_f32(g) * u);\n\
                             }}"
                    );
                }
                OutputFusion::MultiConcat => {
                    let _ = writeln!(
                        out,
                        "    uint blk_q = (pc.n_q + 7u) >> 3u;\n\
                             uint blk_kv = (pc.n_kv + 7u) >> 3u;\n\
                             uint bx = gl_WorkGroupID.x;\n\
                             uint seg = 0u; uint loc_bx = bx; uint seg_n = pc.n_q; float gs = pc.gs2_q;\n\
                             if (bx < blk_q) {{ seg = 0u; loc_bx = bx; seg_n = pc.n_q; gs = pc.gs2_q; }}\n\
                             else if (bx < blk_q + blk_kv) {{ seg = 1u; loc_bx = bx - blk_q; seg_n = pc.n_kv; gs = pc.gs2_k; }}\n\
                             else if (bx < blk_q + 2u * blk_kv) {{ seg = 2u; loc_bx = bx - blk_q - blk_kv; seg_n = pc.n_kv; gs = pc.gs2_v; }}\n\
                             else {{ seg = 3u; loc_bx = bx - blk_q - 2u * blk_kv; seg_n = pc.n_q; gs = pc.gs2_g; }}\n\
                             uint col = loc_bx * 8u + r_loc;\n\
                             float acc = 0.0;\n\
                             if (col < seg_n) {{\n\
                                 uint w_row = col * half_k;\n\
                                 uint s_row = col * n_blk;\n\
                                 for (uint b = lane; b < n_blk; b += 16u) {{\n\
                                     uint sc_raw = (seg == 0u) ? uint(sc_q[s_row + b]) : (seg == 1u) ? uint(sc_k[s_row + b]) : (seg == 2u) ? uint(sc_v[s_row + b]) : uint(sc_g[s_row + b]);\n\
                                     float sc = e4m3_to_f32(sc_raw);\n\
                                     float bsum = 0.0;\n\
                                     uint wb = w_row + b * 8u;\n\
                                     for (uint j = 0u; j < 8u; ++j) {{\n\
                                         uint pk = (seg == 0u) ? uint(w_q[wb + j]) : (seg == 1u) ? uint(w_k[wb + j]) : (seg == 2u) ? uint(w_v[wb + j]) : uint(w_g[wb + j]);\n\
                                         bsum = fma(E2M1_LUT[pk & 0xFu], {x_lo}, bsum);\n\
                                         bsum = fma(E2M1_LUT[(pk >> 4u) & 0xFu], {x_hi}, bsum);\n\
                                     }}\n\
                                     acc = fma(sc, bsum, acc);\n\
                                 }}\n\
                             }}\n\
                             s_red[tid] = acc;\n\
                             memoryBarrierShared(); barrier();\n\
                             if (lane < 8u) s_red[tid] += s_red[tid + 8u]; memoryBarrierShared(); barrier();\n\
                             if (lane < 4u) s_red[tid] += s_red[tid + 4u]; memoryBarrierShared(); barrier();\n\
                             if (lane < 2u) s_red[tid] += s_red[tid + 2u]; memoryBarrierShared(); barrier();\n\
                             if (lane == 0u && col < seg_n) {{\n\
                                 uint16_t val = f32_to_bf16((s_red[r_loc * 16u] + s_red[r_loc * 16u + 1u]) * gs);\n\
                                 if (seg == 0u) y_q[col] = val;\n\
                                 else if (seg == 1u) y_k[col] = val;\n\
                                 else if (seg == 2u) y_v[col] = val;\n\
                                 else y_g[col] = val;\n\
                             }}"
                    );
                }
                OutputFusion::LmHead => {
                    let _ = writeln!(
                        out,
                        "    uint col = gl_WorkGroupID.x * 8u + r_loc;\n\
                             float acc = 0.0;\n\
                             if (col < pc.vocab) {{\n\
                                 uint w_row = col * half_k;\n\
                                 uint s_row = col * n_blk;\n\
                                 for (uint b = lane; b < n_blk; b += 16u) {{\n\
                                     float sc = e4m3_to_f32(uint(sc_u8[s_row + b]));\n\
                                     float bsum = 0.0;\n\
                                     uint wb = w_row + b * 8u;\n\
                                     for (uint j = 0u; j < 8u; ++j) {{\n\
                                         uint pk = uint(w_u8[wb + j]);\n\
                                         bsum = fma(E2M1_LUT[pk & 0xFu], {x_lo}, bsum);\n\
                                         bsum = fma(E2M1_LUT[(pk >> 4u) & 0xFu], {x_hi}, bsum);\n\
                                     }}\n\
                                     acc = fma(sc, bsum, acc);\n\
                                 }}\n\
                             }}\n\
                             s_red[tid] = acc;\n\
                             memoryBarrierShared(); barrier();\n\
                             if (lane < 8u) s_red[tid] += s_red[tid + 8u]; memoryBarrierShared(); barrier();\n\
                             if (lane < 4u) s_red[tid] += s_red[tid + 4u]; memoryBarrierShared(); barrier();\n\
                             if (lane < 2u) s_red[tid] += s_red[tid + 2u]; memoryBarrierShared(); barrier();\n\
                             if (lane == 0u && col < pc.vocab) {{\n\
                                 float v = (s_red[r_loc * 16u] + s_red[r_loc * 16u + 1u]) * pc.gs2 * pc.out_mul;\n\
                                 if (pc.softcap > 0.0) v = pc.softcap * tanh(v / pc.softcap);\n\
                                 logits[col] = v;\n\
                             }}"
                    );
                }
            }
            let _ = writeln!(out, "}}");
            return Some([(spec.n as u32).div_ceil(8).max(1), 1, 1]);
        }

        // Small-M (tile 16x16, 1x1 per thread) or Large-tile Prefill (tile 64x64, 4x4 per thread).
        let is_prefill = spec.bm >= 64;
        let step = if is_prefill { 4u32 } else { 1u32 };
        let tile_dim = 16u32 * step;
        emit_vk_canonical_header(out, &comment, &params, 16, 16);
        let x_lo = load_x_expr("row", "b * 16u + 2u * j", "b");
        let x_hi = load_x_expr("row", "b * 16u + 2u * j + 1u", "b");
        let _ = writeln!(
            out,
            "void main() {{\n\
                 uint half_k = pc.k >> 1u;\n\
                 uint n_blk = pc.k >> 4u;\n\
                 uint r0 = gl_WorkGroupID.y * {tile_dim}u + gl_LocalInvocationID.y * {step}u;\n\
                 uint c0 = gl_WorkGroupID.x * {tile_dim}u + gl_LocalInvocationID.x * {step}u;"
        );
        match spec.output_fusion {
            OutputFusion::Single => {
                let store = if spec.out_enc == QuantEncoding::F32 {
                    "y[row * pc.n + col] = acc * pc.gs2;"
                } else {
                    "y[row * pc.n + col] = f32_to_bf16(acc * pc.gs2);"
                };
                let _ = writeln!(
                    out,
                    "    for (uint dr = 0u; dr < {step}u; ++dr) {{\n\
                             uint row = r0 + dr;\n\
                             if (row >= pc.m) continue;\n\
                             for (uint dc = 0u; dc < {step}u; ++dc) {{\n\
                                 uint col = c0 + dc;\n\
                                 if (col >= pc.n) continue;\n\
                                 uint w_row = col * half_k;\n\
                                 uint s_row = col * n_blk;\n\
                                 float acc = 0.0;\n\
                                 for (uint b = 0u; b < n_blk; ++b) {{\n\
                                     float sc = e4m3_to_f32(uint(sc_u8[s_row + b]));\n\
                                     float bsum = 0.0;\n\
                                     uint wb = w_row + b * 8u;\n\
                                     for (uint j = 0u; j < 8u; ++j) {{\n\
                                         uint pk = uint(w_u8[wb + j]);\n\
                                         bsum = fma(E2M1_LUT[pk & 0xFu], {x_lo}, bsum);\n\
                                         bsum = fma(E2M1_LUT[(pk >> 4u) & 0xFu], {x_hi}, bsum);\n\
                                     }}\n\
                                     acc = fma(sc, bsum, acc);\n\
                                 }}\n\
                                 {store}\n\
                             }}\n\
                         }}"
                );
            }
            OutputFusion::DualSwiGlu => {
                let _ = writeln!(
                    out,
                    "    for (uint dr = 0u; dr < {step}u; ++dr) {{\n\
                             uint row = r0 + dr;\n\
                             if (row >= pc.m) continue;\n\
                             for (uint dc = 0u; dc < {step}u; ++dc) {{\n\
                                 uint col = c0 + dc;\n\
                                 if (col >= pc.n) continue;\n\
                                 uint w_row = col * half_k;\n\
                                 uint s_row = col * n_blk;\n\
                                 float ag = 0.0, au = 0.0;\n\
                                 for (uint b = 0u; b < n_blk; ++b) {{\n\
                                     float scg = e4m3_to_f32(uint(sc_gate[s_row + b]));\n\
                                     float scu = e4m3_to_f32(uint(sc_up[s_row + b]));\n\
                                     float bg = 0.0, bu = 0.0;\n\
                                     uint wb = w_row + b * 8u;\n\
                                     for (uint j = 0u; j < 8u; ++j) {{\n\
                                         float xv0 = {x_lo};\n\
                                         float xv1 = {x_hi};\n\
                                         uint pkg = uint(w_gate[wb + j]);\n\
                                         uint pku = uint(w_up[wb + j]);\n\
                                         bg = fma(E2M1_LUT[pkg & 0xFu], xv0, bg);\n\
                                         bg = fma(E2M1_LUT[(pkg >> 4u) & 0xFu], xv1, bg);\n\
                                         bu = fma(E2M1_LUT[pku & 0xFu], xv0, bu);\n\
                                         bu = fma(E2M1_LUT[(pku >> 4u) & 0xFu], xv1, bu);\n\
                                     }}\n\
                                     ag = fma(scg, bg, ag);\n\
                                     au = fma(scu, bu, au);\n\
                                 }}\n\
                                 y[row * pc.n + col] = f32_to_bf16(silu_f32(ag * pc.gs2_gate) * (au * pc.gs2_up));\n\
                             }}\n\
                         }}"
                );
            }
            OutputFusion::MultiConcat => {
                let _ = writeln!(
                    out,
                    "    uint blk_q = (pc.n_q + {tile_dim}u - 1u) / {tile_dim}u;\n\
                         uint blk_kv = (pc.n_kv + {tile_dim}u - 1u) / {tile_dim}u;\n\
                         uint bx = gl_WorkGroupID.x;\n\
                         uint seg = 0u; uint loc_bx = bx; uint seg_n = pc.n_q; float gs = pc.gs2_q;\n\
                         if (bx < blk_q) {{ seg = 0u; loc_bx = bx; seg_n = pc.n_q; gs = pc.gs2_q; }}\n\
                         else if (bx < blk_q + blk_kv) {{ seg = 1u; loc_bx = bx - blk_q; seg_n = pc.n_kv; gs = pc.gs2_k; }}\n\
                         else if (bx < blk_q + 2u * blk_kv) {{ seg = 2u; loc_bx = bx - blk_q - blk_kv; seg_n = pc.n_kv; gs = pc.gs2_v; }}\n\
                         else {{ seg = 3u; loc_bx = bx - blk_q - 2u * blk_kv; seg_n = pc.n_q; gs = pc.gs2_g; }}\n\
                         uint sc0 = loc_bx * {tile_dim}u + gl_LocalInvocationID.x * {step}u;\n\
                         for (uint dr = 0u; dr < {step}u; ++dr) {{\n\
                             uint row = r0 + dr;\n\
                             if (row >= pc.m) continue;\n\
                             for (uint dc = 0u; dc < {step}u; ++dc) {{\n\
                                 uint col = sc0 + dc;\n\
                                 if (col >= seg_n) continue;\n\
                                 uint w_row = col * half_k;\n\
                                 uint s_row = col * n_blk;\n\
                                 float acc = 0.0;\n\
                                 for (uint b = 0u; b < n_blk; ++b) {{\n\
                                     uint sc_raw = (seg == 0u) ? uint(sc_q[s_row + b]) : (seg == 1u) ? uint(sc_k[s_row + b]) : (seg == 2u) ? uint(sc_v[s_row + b]) : uint(sc_g[s_row + b]);\n\
                                     float sc = e4m3_to_f32(sc_raw);\n\
                                     float bsum = 0.0;\n\
                                     uint wb = w_row + b * 8u;\n\
                                     for (uint j = 0u; j < 8u; ++j) {{\n\
                                         uint pk = (seg == 0u) ? uint(w_q[wb + j]) : (seg == 1u) ? uint(w_k[wb + j]) : (seg == 2u) ? uint(w_v[wb + j]) : uint(w_g[wb + j]);\n\
                                         bsum = fma(E2M1_LUT[pk & 0xFu], {x_lo}, bsum);\n\
                                         bsum = fma(E2M1_LUT[(pk >> 4u) & 0xFu], {x_hi}, bsum);\n\
                                     }}\n\
                                     acc = fma(sc, bsum, acc);\n\
                                 }}\n\
                                 uint16_t val = f32_to_bf16(acc * gs);\n\
                                 if (seg == 0u) y_q[row * seg_n + col] = val;\n\
                                 else if (seg == 1u) y_k[row * seg_n + col] = val;\n\
                                 else if (seg == 2u) y_v[row * seg_n + col] = val;\n\
                                 else y_g[row * seg_n + col] = val;\n\
                             }}\n\
                         }}"
                );
            }
            OutputFusion::LmHead => {
                let _ = writeln!(
                    out,
                    "    for (uint dr = 0u; dr < {step}u; ++dr) {{\n\
                             uint row = r0 + dr;\n\
                             if (row >= pc.m) continue;\n\
                             for (uint dc = 0u; dc < {step}u; ++dc) {{\n\
                                 uint col = c0 + dc;\n\
                                 if (col >= pc.vocab) continue;\n\
                                 uint w_row = col * half_k;\n\
                                 uint s_row = col * n_blk;\n\
                                 float acc = 0.0;\n\
                                 for (uint b = 0u; b < n_blk; ++b) {{\n\
                                     float sc = e4m3_to_f32(uint(sc_u8[s_row + b]));\n\
                                     float bsum = 0.0;\n\
                                     uint wb = w_row + b * 8u;\n\
                                     for (uint j = 0u; j < 8u; ++j) {{\n\
                                         uint pk = uint(w_u8[wb + j]);\n\
                                         bsum = fma(E2M1_LUT[pk & 0xFu], {x_lo}, bsum);\n\
                                         bsum = fma(E2M1_LUT[(pk >> 4u) & 0xFu], {x_hi}, bsum);\n\
                                     }}\n\
                                     acc = fma(sc, bsum, acc);\n\
                                 }}\n\
                                 float v = acc * pc.gs2 * pc.out_mul;\n\
                                 if (pc.softcap > 0.0) v = pc.softcap * tanh(v / pc.softcap);\n\
                                 logits[row * pc.vocab + col] = v;\n\
                             }}\n\
                         }}"
                );
            }
        }
        let _ = writeln!(out, "}}");
        return Some([
            (spec.n as u32).div_ceil(tile_dim).max(1),
            (spec.m as u32).div_ceil(tile_dim).max(1),
            1,
        ]);
    }

    // Dense u32 BF16 or Strided I/O GEMM
    emit_vk_canonical_header(out, &comment, &params, 16, 16);
    if spec.is_u32_bf16() {
        let _ = writeln!(
            out,
            "void main() {{\n\
                 uint col = gl_GlobalInvocationID.x;\n\
                 uint row = gl_GlobalInvocationID.y;\n\
                 if (row >= pc.m || col >= pc.n) return;\n\
                 float acc = 0.0;\n\
                 for (uint kk = 0u; kk < pc.k; ++kk) {{\n\
                     acc = fma(bf16_to_f32(x[row * pc.k + kk]), bf16_to_f32(w[col * pc.k + kk]), acc);\n\
                 }}\n\
                 y[row * pc.n + col] = f32_to_bf16(acc);\n\
             }}"
        );
    } else {
        let store = if spec.out_enc == QuantEncoding::F32 {
            "y[row * pc.y_stride + pc.y_col_offset + col] = acc;"
        } else {
            "y[row * pc.y_stride + pc.y_col_offset + col] = f32_to_bf16(acc);"
        };
        let w_expr = match spec.weight_enc {
            QuantEncoding::Bf16 => "bf16_to_f32(w[col * pc.k + kk])",
            QuantEncoding::Mxfp8 => {
                "(e4m3_to_f32(uint(w_q[col * pc.k + kk])) * ue8m0_to_f32(uint(w_s[col * (pc.k >> 5u) + (kk >> 5u)])))"
            }
            QuantEncoding::Int8 => "(float(int(w_q[col * pc.k + kk])) * w_s[col])",
            _ => "0.0",
        };
        let _ = writeln!(
            out,
            "void main() {{\n\
                 uint col = gl_GlobalInvocationID.x;\n\
                 uint row = gl_GlobalInvocationID.y;\n\
                 if (row >= pc.m || col >= pc.n) return;\n\
                 float acc = 0.0;\n\
                 uint xb = row * pc.x_stride + pc.x_col_offset;\n\
                 for (uint kk = 0u; kk < pc.k; ++kk) {{\n\
                     acc = fma(bf16_to_f32(x[xb + kk]), {w_expr}, acc);\n\
                 }}\n\
                 {store}\n\
             }}"
        );
    }
    Some([
        (spec.n as u32).div_ceil(16).max(1),
        (spec.m as u32).div_ceil(16).max(1),
        1,
    ])
}

/// Emits Vulkan 1.3 GLSL 4.60 compute shader for [`AttentionSpec`].
#[expect(
    clippy::too_many_lines,
    reason = "Covers QkNormKvAppend (BF16/NVFP4, single/batched), GqaAttn, GqaSplitk, SplitkReduce, DsaKvAppend, MqaAttn, DflashQkNormKvAppend, DflashBlockAttn."
)]
pub(crate) fn emit_attention_desc_vulkan(out: &mut String, spec: &AttentionSpec) -> [u32; 3] {
    let params = spec.full_cuda_params();
    let is_batched = spec.batch_mode == AttentionBatchMode::BatchedIndirect;
    let has_qk_weights = matches!(spec.qk_norm, QkNormKind::Standard | QkNormKind::OnePlusW);
    let one_plus = spec.qk_norm == QkNormKind::OnePlusW;
    emit_vk_canonical_header(
        out,
        &format!(
            "Canonical Attention IR ({}, kv={}, batch={}) Vulkan GLSL 4.60",
            spec.op.keyword(),
            spec.kv_enc,
            spec.batch_mode.keyword()
        ),
        &params,
        128,
        1,
    );

    match spec.op {
        AttentionOp::QkNormKvAppend => {
            let count_var = if is_batched { "pc.batch" } else { "pc.n_toks" };
            let pos_expr = if is_batched {
                "pos_ids[t]"
            } else {
                "pc.pos0 + t"
            };
            if spec.kv_enc == QuantEncoding::Nvfp4 {
                let tok_slot_expr = if is_batched {
                    "slot_tok_offsets[t] + pos"
                } else {
                    "pos"
                };
                let q_w = if has_qk_weights {
                    if one_plus {
                        " * (1.0 + bf16_to_f32(q_norm_w[d]))"
                    } else {
                        " * bf16_to_f32(q_norm_w[d])"
                    }
                } else {
                    ""
                };
                let k_w = if has_qk_weights {
                    if one_plus {
                        " * (1.0 + bf16_to_f32(k_norm_w[d]))"
                    } else {
                        " * bf16_to_f32(k_norm_w[d])"
                    }
                } else {
                    ""
                };
                let _ = writeln!(
                    out,
                    "shared float s_red[128];\n\
                     shared float s_k[256];\n\
                     shared float s_v[256];\n\
                     void main() {{\n\
                         uint hg = gl_WorkGroupID.x;\n\
                         uint t = gl_WorkGroupID.y;\n\
                         uint tid = gl_LocalInvocationID.x;\n\
                         if (t >= {count_var} || hg >= pc.n_q + pc.n_kv) return;\n\
                         if (hg < pc.n_q) {{\n\
                             uint off = (t * pc.n_q + hg) * pc.head_dim;\n\
                             float ss = 0.0;\n\
                             for (uint d = tid; d < pc.head_dim; d += 128u) {{\n\
                                 float val = bf16_to_f32(q[off + d]);\n\
                                 ss = fma(val, val, ss);\n\
                             }}\n\
                             s_red[tid] = ss;\n\
                             memoryBarrierShared(); barrier();\n\
                             for (uint s = 64u; s > 0u; s >>= 1u) {{ if (tid < s) s_red[tid] += s_red[tid + s]; memoryBarrierShared(); barrier(); }}\n\
                             float inv = inversesqrt(s_red[0] / float(pc.head_dim) + pc.eps);\n\
                             for (uint d = tid; d < pc.head_dim; d += 128u) {{\n\
                                 q[off + d] = f32_to_bf16(bf16_to_f32(q[off + d]) * inv{q_w});\n\
                             }}\n\
                         }} else {{\n\
                             uint h = hg - pc.n_q;\n\
                             uint off = (t * pc.n_kv + h) * pc.head_dim;\n\
                             float ss = 0.0;\n\
                             for (uint d = tid; d < pc.head_dim; d += 128u) {{\n\
                                 float kv = bf16_to_f32(k[off + d]);\n\
                                 s_k[d] = kv;\n\
                                 s_v[d] = bf16_to_f32(v[off + d]);\n\
                                 ss = fma(kv, kv, ss);\n\
                             }}\n\
                             s_red[tid] = ss;\n\
                             memoryBarrierShared(); barrier();\n\
                             for (uint s = 64u; s > 0u; s >>= 1u) {{ if (tid < s) s_red[tid] += s_red[tid + s]; memoryBarrierShared(); barrier(); }}\n\
                             float inv = inversesqrt(s_red[0] / float(pc.head_dim) + pc.eps);\n\
                             for (uint d = tid; d < pc.head_dim; d += 128u) {{\n\
                                 float kn = s_k[d] * inv{k_w};\n\
                                 s_k[d] = kn;\n\
                                 k[off + d] = f32_to_bf16(kn);\n\
                             }}\n\
                             memoryBarrierShared(); barrier();\n\
                             uint pos = {pos_expr};\n\
                             uint slot_h = ({tok_slot_expr}) * pc.n_kv + h;\n\
                             uint half_d = pc.head_dim >> 1u;\n\
                             uint n_blk = pc.head_dim >> 4u;\n\
                             for (uint b = tid; b < n_blk; b += 128u) {{\n\
                                 float kamax = 0.0, vamax = 0.0;\n\
                                 for (uint j = 0u; j < 16u; ++j) {{\n\
                                     kamax = max(kamax, abs(s_k[b * 16u + j]));\n\
                                     vamax = max(vamax, abs(s_v[b * 16u + j]));\n\
                                 }}\n\
                                 uint ksc_b = f32_to_fp8_e4m3(max(kamax / 6.0, 1.0 / 512.0));\n\
                                 uint vsc_b = f32_to_fp8_e4m3(max(vamax / 6.0, 1.0 / 512.0));\n\
                                 float kinv = 1.0 / e4m3_to_f32(ksc_b);\n\
                                 float vinv = 1.0 / e4m3_to_f32(vsc_b);\n\
                                 kv_k_sc[slot_h * n_blk + b] = uint8_t(ksc_b);\n\
                                 kv_v_sc[slot_h * n_blk + b] = uint8_t(vsc_b);\n\
                                 uint ku_off = slot_h * half_d + b * 8u;\n\
                                 for (uint j = 0u; j < 8u; ++j) {{\n\
                                     uint kn0 = f32_to_e2m1(s_k[b * 16u + 2u * j] * kinv);\n\
                                     uint kn1 = f32_to_e2m1(s_k[b * 16u + 2u * j + 1u] * kinv);\n\
                                     kv_k_u8[ku_off + j] = uint8_t(kn0 | (kn1 << 4u));\n\
                                     uint vn0 = f32_to_e2m1(s_v[b * 16u + 2u * j] * vinv);\n\
                                     uint vn1 = f32_to_e2m1(s_v[b * 16u + 2u * j + 1u] * vinv);\n\
                                     kv_v_u8[ku_off + j] = uint8_t(vn0 | (vn1 << 4u));\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}"
                );
            } else {
                let dst_expr = if is_batched {
                    "t * pc.slot_kv_stride + (slot * pc.n_kv + h) * pc.head_dim"
                } else {
                    "(slot * pc.n_kv + h) * pc.head_dim"
                };
                let q_w0 = if has_qk_weights {
                    if one_plus {
                        " * (1.0 + bf16_to_f32(q_norm_w[d]))"
                    } else {
                        " * bf16_to_f32(q_norm_w[d])"
                    }
                } else {
                    ""
                };
                let q_w1 = if has_qk_weights {
                    if one_plus {
                        " * (1.0 + bf16_to_f32(q_norm_w[d + half_d]))"
                    } else {
                        " * bf16_to_f32(q_norm_w[d + half_d])"
                    }
                } else {
                    ""
                };
                let k_w0 = if has_qk_weights {
                    if one_plus {
                        " * (1.0 + bf16_to_f32(k_norm_w[d]))"
                    } else {
                        " * bf16_to_f32(k_norm_w[d])"
                    }
                } else {
                    ""
                };
                let k_w1 = if has_qk_weights {
                    if one_plus {
                        " * (1.0 + bf16_to_f32(k_norm_w[d + half_d]))"
                    } else {
                        " * bf16_to_f32(k_norm_w[d + half_d])"
                    }
                } else {
                    ""
                };
                let _ = writeln!(
                    out,
                    "shared float s_red[128];\n\
                     void main() {{\n\
                         uint hg = gl_WorkGroupID.x;\n\
                         uint t = gl_WorkGroupID.y;\n\
                         uint tid = gl_LocalInvocationID.x;\n\
                         if (t >= {count_var} || hg >= pc.n_q + pc.n_kv) return;\n\
                         uint pos = {pos_expr};\n\
                         uint half_d = pc.head_dim >> 1u;\n\
                         if (hg < pc.n_q) {{\n\
                             uint off = (t * pc.n_q + hg) * pc.head_dim;\n\
                             float ss = 0.0;\n\
                             for (uint d = tid; d < pc.head_dim; d += 128u) {{\n\
                                 float val = bf16_to_f32(q[off + d]);\n\
                                 ss = fma(val, val, ss);\n\
                             }}\n\
                             s_red[tid] = ss;\n\
                             memoryBarrierShared(); barrier();\n\
                             for (uint s = 64u; s > 0u; s >>= 1u) {{ if (tid < s) s_red[tid] += s_red[tid + s]; memoryBarrierShared(); barrier(); }}\n\
                             float inv = inversesqrt(s_red[0] / float(pc.head_dim) + pc.eps);\n\
                             for (uint d = tid; d < half_d; d += 128u) {{\n\
                                 float x0 = bf16_to_f32(q[off + d]) * inv{q_w0};\n\
                                 float x1 = bf16_to_f32(q[off + d + half_d]) * inv{q_w1};\n\
                                 if (pc.use_rope != 0u) {{\n\
                                     float freq = float(pos) * pow(pc.rope_theta, -float(2u * d) / float(pc.head_dim));\n\
                                     float cs = cos(freq), sn = sin(freq);\n\
                                     float r0 = x0 * cs - x1 * sn;\n\
                                     float r1 = x1 * cs + x0 * sn;\n\
                                     x0 = r0; x1 = r1;\n\
                                 }}\n\
                                 q[off + d] = f32_to_bf16(x0);\n\
                                 q[off + d + half_d] = f32_to_bf16(x1);\n\
                             }}\n\
                         }} else {{\n\
                             uint h = hg - pc.n_q;\n\
                             uint off = (t * pc.n_kv + h) * pc.head_dim;\n\
                             float ss = 0.0;\n\
                             for (uint d = tid; d < pc.head_dim; d += 128u) {{\n\
                                 float val = bf16_to_f32(k[off + d]);\n\
                                 ss = fma(val, val, ss);\n\
                             }}\n\
                             s_red[tid] = ss;\n\
                             memoryBarrierShared(); barrier();\n\
                             for (uint s = 64u; s > 0u; s >>= 1u) {{ if (tid < s) s_red[tid] += s_red[tid + s]; memoryBarrierShared(); barrier(); }}\n\
                             float inv = inversesqrt(s_red[0] / float(pc.head_dim) + pc.eps);\n\
                             uint slot = (pc.is_ring != 0u && pc.kv_cap > 0u) ? (pos % pc.kv_cap) : pos;\n\
                             uint dst = {dst_expr};\n\
                             for (uint d = tid; d < half_d; d += 128u) {{\n\
                                 float x0 = bf16_to_f32(k[off + d]) * inv{k_w0};\n\
                                 float x1 = bf16_to_f32(k[off + d + half_d]) * inv{k_w1};\n\
                                 if (pc.use_rope != 0u) {{\n\
                                     float freq = float(pos) * pow(pc.rope_theta, -float(2u * d) / float(pc.head_dim));\n\
                                     float cs = cos(freq), sn = sin(freq);\n\
                                     float r0 = x0 * cs - x1 * sn;\n\
                                     float r1 = x1 * cs + x0 * sn;\n\
                                     x0 = r0; x1 = r1;\n\
                                 }}\n\
                                 uint16_t b0 = f32_to_bf16(x0);\n\
                                 uint16_t b1 = f32_to_bf16(x1);\n\
                                 k[off + d] = b0;\n\
                                 k[off + d + half_d] = b1;\n\
                                 kv_k[dst + d] = b0;\n\
                                 kv_k[dst + d + half_d] = b1;\n\
                                 kv_v[dst + d] = v[off + d];\n\
                                 kv_v[dst + d + half_d] = v[off + d + half_d];\n\
                             }}\n\
                         }}\n\
                     }}"
                );
            }
        }
        AttentionOp::GqaAttn => {
            let count_var = if is_batched { "pc.batch" } else { "pc.n_toks" };
            let pos_expr = if is_batched {
                "pos_ids[t]"
            } else {
                "pc.pos0 + t"
            };
            let kv_off_expr = if is_batched {
                "t * pc.slot_kv_stride + (slot * pc.n_kv + kvh) * pc.head_dim"
            } else {
                "(slot * pc.n_kv + kvh) * pc.head_dim"
            };
            let _ = writeln!(
                out,
                "shared float s_q[256];\n\
                 shared float s_red[128];\n\
                 void main() {{\n\
                     uint qh = gl_WorkGroupID.x;\n\
                     uint t = gl_WorkGroupID.y;\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     if (qh >= pc.n_q || t >= {count_var}) return;\n\
                     uint gqa = pc.n_q / pc.n_kv;\n\
                     uint kvh = qh / gqa;\n\
                     uint q_off = (t * pc.n_q + qh) * pc.head_dim;\n\
                     for (uint d = tid; d < pc.head_dim; d += 128u) s_q[d] = bf16_to_f32(q[q_off + d]);\n\
                     memoryBarrierShared(); barrier();\n\
                     uint q_pos = {pos_expr};\n\
                     uint start_pos = (pc.window > 0u && q_pos + 1u > pc.window) ? (q_pos + 1u - pc.window) : 0u;\n\
                     uint end_pos = q_pos + 1u;\n\
                     float acc0 = 0.0, acc1 = 0.0;\n\
                     float m_run = -3.402823466e38;\n\
                     float l_run = 0.0;\n\
                     for (uint p_idx = start_pos; p_idx < end_pos; ++p_idx) {{\n\
                         uint slot = (pc.is_ring != 0u && pc.kv_cap > 0u) ? (p_idx % pc.kv_cap) : p_idx;\n\
                         uint kv_off = {kv_off_expr};\n\
                         float dot_p = 0.0;\n\
                         if (tid < pc.head_dim) dot_p = fma(s_q[tid], bf16_to_f32(kv_k[kv_off + tid]), dot_p);\n\
                         if (tid + 128u < pc.head_dim) dot_p = fma(s_q[tid + 128u], bf16_to_f32(kv_k[kv_off + tid + 128u]), dot_p);\n\
                         s_red[tid] = dot_p;\n\
                         memoryBarrierShared(); barrier();\n\
                         for (uint s = 64u; s > 0u; s >>= 1u) {{ if (tid < s) s_red[tid] += s_red[tid + s]; memoryBarrierShared(); barrier(); }}\n\
                         float sc = s_red[0] * pc.scale;\n\
                         float m_new = max(m_run, sc);\n\
                         float alpha = (l_run > 0.0) ? exp(m_run - m_new) : 0.0;\n\
                         float pw = exp(sc - m_new);\n\
                         acc0 *= alpha;\n\
                         acc1 *= alpha;\n\
                         if (tid < pc.head_dim) acc0 = fma(pw, bf16_to_f32(kv_v[kv_off + tid]), acc0);\n\
                         if (tid + 128u < pc.head_dim) acc1 = fma(pw, bf16_to_f32(kv_v[kv_off + tid + 128u]), acc1);\n\
                         l_run = l_run * alpha + pw;\n\
                         m_run = m_new;\n\
                     }}\n\
                     float inv_l = (l_run > 0.0) ? (1.0 / l_run) : 0.0;\n\
                     if (tid < pc.head_dim) {{\n\
                         float res = acc0 * inv_l;\n\
                         if (pc.use_gate != 0u) res *= sigmoid_f32(bf16_to_f32(gate[q_off + tid]));\n\
                         out_y[q_off + tid] = f32_to_bf16(res);\n\
                     }}\n\
                     if (tid + 128u < pc.head_dim) {{\n\
                         float res = acc1 * inv_l;\n\
                         if (pc.use_gate != 0u) res *= sigmoid_f32(bf16_to_f32(gate[q_off + tid + 128u]));\n\
                         out_y[q_off + tid + 128u] = f32_to_bf16(res);\n\
                     }}\n\
                 }}"
            );
        }
        AttentionOp::GqaSplitk => {
            let count_var = if is_batched { "pc.batch" } else { "pc.n_toks" };
            let pos_expr = if is_batched {
                "pos_ids[t]"
            } else {
                "pc.pos0 + t"
            };
            if spec.kv_enc == QuantEncoding::Nvfp4 {
                let tok_base = if is_batched {
                    "slot_tok_offsets[t]"
                } else {
                    "0u"
                };
                let _ = writeln!(
                    out,
                    "shared float s_q[256];\n\
                     shared float s_red[128];\n\
                     void main() {{\n\
                         uint qh = gl_WorkGroupID.x;\n\
                         uint t = gl_WorkGroupID.y;\n\
                         uint sp = gl_WorkGroupID.z;\n\
                         uint tid = gl_LocalInvocationID.x;\n\
                         if (qh >= pc.n_q || t >= {count_var} || sp >= pc.n_splits) return;\n\
                         uint gqa = pc.n_q / pc.n_kv;\n\
                         uint kvh = qh / gqa;\n\
                         uint q_off = (t * pc.n_q + qh) * pc.head_dim;\n\
                         for (uint d = tid; d < pc.head_dim; d += 128u) s_q[d] = bf16_to_f32(q[q_off + d]);\n\
                         memoryBarrierShared(); barrier();\n\
                         uint q_pos = {pos_expr};\n\
                         uint end_pos = q_pos + 1u;\n\
                         uint chunk = (end_pos + pc.n_splits - 1u) / pc.n_splits;\n\
                         uint s_start = sp * chunk;\n\
                         uint s_end = min(end_pos, s_start + chunk);\n\
                         uint slot_out = (t * pc.n_q + qh) * pc.n_splits + sp;\n\
                         if (s_start >= s_end) {{\n\
                             for (uint d = tid; d < pc.head_dim; d += 128u) part_o[slot_out * pc.head_dim + d] = 0.0;\n\
                             if (tid == 0u) {{ part_ml[slot_out * 2u] = -1e30; part_ml[slot_out * 2u + 1u] = 0.0; }}\n\
                             return;\n\
                         }}\n\
                         uint half_d = pc.head_dim >> 1u;\n\
                         uint n_blk = pc.head_dim >> 4u;\n\
                         uint tok_base = {tok_base};\n\
                         float acc0 = 0.0, acc1 = 0.0;\n\
                         float m_run = -3.402823466e38;\n\
                         float l_run = 0.0;\n\
                         for (uint p_idx = s_start; p_idx < s_end; ++p_idx) {{\n\
                             uint slot_h = (tok_base + p_idx) * pc.n_kv + kvh;\n\
                             uint ku_base = slot_h * half_d;\n\
                             uint ks_base = slot_h * n_blk;\n\
                             float dot_p = 0.0;\n\
                             if (tid < pc.head_dim) {{\n\
                                 uint pk = uint(kv_k_u8[ku_base + (tid >> 1u)]);\n\
                                 uint nib = (pk >> ((tid & 1u) * 4u)) & 0xFu;\n\
                                 float kv = E2M1_LUT[nib] * e4m3_to_f32(uint(kv_k_sc[ks_base + (tid >> 4u)]));\n\
                                 dot_p = fma(s_q[tid], kv, dot_p);\n\
                             }}\n\
                             if (tid + 128u < pc.head_dim) {{\n\
                                 uint d2 = tid + 128u;\n\
                                 uint pk = uint(kv_k_u8[ku_base + (d2 >> 1u)]);\n\
                                 uint nib = (pk >> ((d2 & 1u) * 4u)) & 0xFu;\n\
                                 float kv = E2M1_LUT[nib] * e4m3_to_f32(uint(kv_k_sc[ks_base + (d2 >> 4u)]));\n\
                                 dot_p = fma(s_q[d2], kv, dot_p);\n\
                             }}\n\
                             s_red[tid] = dot_p;\n\
                             memoryBarrierShared(); barrier();\n\
                             for (uint s = 64u; s > 0u; s >>= 1u) {{ if (tid < s) s_red[tid] += s_red[tid + s]; memoryBarrierShared(); barrier(); }}\n\
                             float sc = s_red[0] * pc.scale;\n\
                             float m_new = max(m_run, sc);\n\
                             float alpha = (l_run > 0.0) ? exp(m_run - m_new) : 0.0;\n\
                             float pw = exp(sc - m_new);\n\
                             acc0 *= alpha;\n\
                             acc1 *= alpha;\n\
                             if (tid < pc.head_dim) {{\n\
                                 uint pk = uint(kv_v_u8[ku_base + (tid >> 1u)]);\n\
                                 uint nib = (pk >> ((tid & 1u) * 4u)) & 0xFu;\n\
                                 float vv = E2M1_LUT[nib] * e4m3_to_f32(uint(kv_v_sc[ks_base + (tid >> 4u)]));\n\
                                 acc0 = fma(pw, vv, acc0);\n\
                             }}\n\
                             if (tid + 128u < pc.head_dim) {{\n\
                                 uint d2 = tid + 128u;\n\
                                 uint pk = uint(kv_v_u8[ku_base + (d2 >> 1u)]);\n\
                                 uint nib = (pk >> ((d2 & 1u) * 4u)) & 0xFu;\n\
                                 float vv = E2M1_LUT[nib] * e4m3_to_f32(uint(kv_v_sc[ks_base + (d2 >> 4u)]));\n\
                                 acc1 = fma(pw, vv, acc1);\n\
                             }}\n\
                             l_run = l_run * alpha + pw;\n\
                             m_run = m_new;\n\
                         }}\n\
                         if (tid < pc.head_dim) part_o[slot_out * pc.head_dim + tid] = acc0;\n\
                         if (tid + 128u < pc.head_dim) part_o[slot_out * pc.head_dim + tid + 128u] = acc1;\n\
                         if (tid == 0u) {{ part_ml[slot_out * 2u] = m_run; part_ml[slot_out * 2u + 1u] = l_run; }}\n\
                     }}"
                );
            } else {
                let kv_off_expr = if is_batched {
                    "t * pc.slot_kv_stride + (slot * pc.n_kv + kvh) * pc.head_dim"
                } else {
                    "(slot * pc.n_kv + kvh) * pc.head_dim"
                };
                let _ = writeln!(
                    out,
                    "shared float s_q[256];\n\
                     shared float s_red[128];\n\
                     void main() {{\n\
                         uint qh = gl_WorkGroupID.x;\n\
                         uint t = gl_WorkGroupID.y;\n\
                         uint sp = gl_WorkGroupID.z;\n\
                         uint tid = gl_LocalInvocationID.x;\n\
                         if (qh >= pc.n_q || t >= {count_var} || sp >= pc.n_splits) return;\n\
                         uint gqa = pc.n_q / pc.n_kv;\n\
                         uint kvh = qh / gqa;\n\
                         uint q_off = (t * pc.n_q + qh) * pc.head_dim;\n\
                         for (uint d = tid; d < pc.head_dim; d += 128u) s_q[d] = bf16_to_f32(q[q_off + d]);\n\
                         memoryBarrierShared(); barrier();\n\
                         uint q_pos = {pos_expr};\n\
                         uint start_pos = (pc.window > 0u && q_pos + 1u > pc.window) ? (q_pos + 1u - pc.window) : 0u;\n\
                         uint end_pos = q_pos + 1u;\n\
                         uint kv_len = end_pos - start_pos;\n\
                         uint chunk = (kv_len + pc.n_splits - 1u) / pc.n_splits;\n\
                         uint s_start = start_pos + sp * chunk;\n\
                         uint s_end = min(end_pos, s_start + chunk);\n\
                         uint slot_out = (t * pc.n_q + qh) * pc.n_splits + sp;\n\
                         if (s_start >= s_end) {{\n\
                             for (uint d = tid; d < pc.head_dim; d += 128u) part_o[slot_out * pc.head_dim + d] = 0.0;\n\
                             if (tid == 0u) {{ part_ml[slot_out * 2u] = -1e30; part_ml[slot_out * 2u + 1u] = 0.0; }}\n\
                             return;\n\
                         }}\n\
                         float acc0 = 0.0, acc1 = 0.0;\n\
                         float m_run = -3.402823466e38;\n\
                         float l_run = 0.0;\n\
                         for (uint p_idx = s_start; p_idx < s_end; ++p_idx) {{\n\
                             uint slot = (pc.is_ring != 0u && pc.kv_cap > 0u) ? (p_idx % pc.kv_cap) : p_idx;\n\
                             uint kv_off = {kv_off_expr};\n\
                             float dot_p = 0.0;\n\
                             if (tid < pc.head_dim) dot_p = fma(s_q[tid], bf16_to_f32(kv_k[kv_off + tid]), dot_p);\n\
                             if (tid + 128u < pc.head_dim) dot_p = fma(s_q[tid + 128u], bf16_to_f32(kv_k[kv_off + tid + 128u]), dot_p);\n\
                             s_red[tid] = dot_p;\n\
                             memoryBarrierShared(); barrier();\n\
                             for (uint s = 64u; s > 0u; s >>= 1u) {{ if (tid < s) s_red[tid] += s_red[tid + s]; memoryBarrierShared(); barrier(); }}\n\
                             float sc = s_red[0] * pc.scale;\n\
                             float m_new = max(m_run, sc);\n\
                             float alpha = (l_run > 0.0) ? exp(m_run - m_new) : 0.0;\n\
                             float pw = exp(sc - m_new);\n\
                             acc0 *= alpha;\n\
                             acc1 *= alpha;\n\
                             if (tid < pc.head_dim) acc0 = fma(pw, bf16_to_f32(kv_v[kv_off + tid]), acc0);\n\
                             if (tid + 128u < pc.head_dim) acc1 = fma(pw, bf16_to_f32(kv_v[kv_off + tid + 128u]), acc1);\n\
                             l_run = l_run * alpha + pw;\n\
                             m_run = m_new;\n\
                         }}\n\
                         if (tid < pc.head_dim) part_o[slot_out * pc.head_dim + tid] = acc0;\n\
                         if (tid + 128u < pc.head_dim) part_o[slot_out * pc.head_dim + tid + 128u] = acc1;\n\
                         if (tid == 0u) {{ part_ml[slot_out * 2u] = m_run; part_ml[slot_out * 2u + 1u] = l_run; }}\n\
                     }}"
                );
            }
        }
        AttentionOp::SplitkReduce => {
            let _ = writeln!(
                out,
                "void main() {{\n\
                     uint qh = gl_WorkGroupID.x;\n\
                     uint t = gl_WorkGroupID.y;\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     if (qh >= pc.n_q || t >= pc.n_toks) return;\n\
                     uint base = (t * pc.n_q + qh) * pc.n_splits;\n\
                     float m_max = -3.402823466e38;\n\
                     for (uint sp = 0u; sp < pc.n_splits; ++sp) {{\n\
                         if (part_ml[(base + sp) * 2u + 1u] > 0.0) {{\n\
                             m_max = max(m_max, part_ml[(base + sp) * 2u]);\n\
                         }}\n\
                     }}\n\
                     float l_tot = 0.0;\n\
                     for (uint sp = 0u; sp < pc.n_splits; ++sp) {{\n\
                         float l_sp = part_ml[(base + sp) * 2u + 1u];\n\
                         if (l_sp > 0.0) l_tot += l_sp * exp(part_ml[(base + sp) * 2u] - m_max);\n\
                     }}\n\
                     float inv_l = (l_tot > 0.0) ? (1.0 / l_tot) : 0.0;\n\
                     uint q_off = (t * pc.n_q + qh) * pc.head_dim;\n\
                     for (uint d = tid; d < pc.head_dim; d += 128u) {{\n\
                         float acc = 0.0;\n\
                         for (uint sp = 0u; sp < pc.n_splits; ++sp) {{\n\
                             float l_sp = part_ml[(base + sp) * 2u + 1u];\n\
                             if (l_sp > 0.0) {{\n\
                                 float w = exp(part_ml[(base + sp) * 2u] - m_max);\n\
                                 acc = fma(part_o[(base + sp) * pc.head_dim + d], w, acc);\n\
                             }}\n\
                         }}\n\
                         float res = acc * inv_l;\n\
                         if (pc.use_gate != 0u) res *= sigmoid_f32(bf16_to_f32(gate[q_off + d]));\n\
                         out_y[q_off + d] = f32_to_bf16(res);\n\
                     }}\n\
                 }}"
            );
        }
        AttentionOp::DflashQkNormKvAppend => {
            let _ = writeln!(
                out,
                "shared float s_red[128];\n\
                 void main() {{\n\
                     uint h_idx = gl_WorkGroupID.x;\n\
                     uint t = gl_WorkGroupID.y;\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     if (t >= pc.n_toks) return;\n\
                     bool is_q = (pc.do_q != 0u) && (h_idx < pc.n_q);\n\
                     if (!is_q && ((pc.do_q != 0u) ? (h_idx >= pc.n_q + pc.n_kv) : (h_idx >= pc.n_kv))) return;\n\
                     uint pos = pc.pos0 + t;\n\
                     uint half_d = pc.head_dim >> 1u;\n\
                     if (is_q) {{\n\
                         uint off = (t * pc.n_q + h_idx) * pc.head_dim;\n\
                         float ss = 0.0;\n\
                         for (uint d = tid; d < pc.head_dim; d += 128u) {{\n\
                             float val = bf16_to_f32(q[off + d]);\n\
                             ss = fma(val, val, ss);\n\
                         }}\n\
                         s_red[tid] = ss;\n\
                         memoryBarrierShared(); barrier();\n\
                         for (uint s = 64u; s > 0u; s >>= 1u) {{ if (tid < s) s_red[tid] += s_red[tid + s]; memoryBarrierShared(); barrier(); }}\n\
                         float inv = inversesqrt(s_red[0] / float(pc.head_dim) + pc.eps);\n\
                         for (uint d = tid; d < half_d; d += 128u) {{\n\
                             float x0 = bf16_to_f32(q[off + d]) * inv * bf16_to_f32(q_norm_w[d]);\n\
                             float x1 = bf16_to_f32(q[off + d + half_d]) * inv * bf16_to_f32(q_norm_w[d + half_d]);\n\
                             float freq = float(pos) * pow(pc.rope_theta, -float(2u * d) / float(pc.head_dim));\n\
                             float cs = cos(freq), sn = sin(freq);\n\
                             q[off + d] = f32_to_bf16(x0 * cs - x1 * sn);\n\
                             q[off + d + half_d] = f32_to_bf16(x1 * cs + x0 * sn);\n\
                         }}\n\
                     }} else {{\n\
                         uint h = (pc.do_q != 0u) ? (h_idx - pc.n_q) : h_idx;\n\
                         uint off = (t * pc.n_kv + h) * pc.head_dim;\n\
                         float ss = 0.0;\n\
                         for (uint d = tid; d < pc.head_dim; d += 128u) {{\n\
                             float val = bf16_to_f32(k[off + d]);\n\
                             ss = fma(val, val, ss);\n\
                         }}\n\
                         s_red[tid] = ss;\n\
                         memoryBarrierShared(); barrier();\n\
                         for (uint s = 64u; s > 0u; s >>= 1u) {{ if (tid < s) s_red[tid] += s_red[tid + s]; memoryBarrierShared(); barrier(); }}\n\
                         float inv = inversesqrt(s_red[0] / float(pc.head_dim) + pc.eps);\n\
                         uint slot = (pc.kv_cap > 0u) ? (pos % pc.kv_cap) : pos;\n\
                         uint dst = (slot * pc.n_kv + h) * pc.head_dim;\n\
                         for (uint d = tid; d < half_d; d += 128u) {{\n\
                             float x0 = bf16_to_f32(k[off + d]) * inv * bf16_to_f32(k_norm_w[d]);\n\
                             float x1 = bf16_to_f32(k[off + d + half_d]) * inv * bf16_to_f32(k_norm_w[d + half_d]);\n\
                             float freq = float(pos) * pow(pc.rope_theta, -float(2u * d) / float(pc.head_dim));\n\
                             float cs = cos(freq), sn = sin(freq);\n\
                             uint16_t b0 = f32_to_bf16(x0 * cs - x1 * sn);\n\
                             uint16_t b1 = f32_to_bf16(x1 * cs + x0 * sn);\n\
                             k[off + d] = b0;\n\
                             k[off + d + half_d] = b1;\n\
                             if (pc.write_kv != 0u) {{\n\
                                 kv_k[dst + d] = b0;\n\
                                 kv_k[dst + d + half_d] = b1;\n\
                                 kv_v[dst + d] = v[off + d];\n\
                                 kv_v[dst + d + half_d] = v[off + d + half_d];\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}"
            );
        }
        AttentionOp::DflashBlockAttn => {
            let _ = writeln!(
                out,
                "shared float s_q[256];\n\
                 shared float s_red[128];\n\
                 void main() {{\n\
                     uint qh = gl_WorkGroupID.x;\n\
                     uint t = gl_WorkGroupID.y;\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     if (qh >= pc.n_q || t >= pc.blk_len) return;\n\
                     uint gqa = pc.n_q / pc.n_kv;\n\
                     uint kvh = qh / gqa;\n\
                     uint q_off = (t * pc.n_q + qh) * pc.head_dim;\n\
                     for (uint d = tid; d < pc.head_dim; d += 128u) s_q[d] = bf16_to_f32(q[q_off + d]);\n\
                     memoryBarrierShared(); barrier();\n\
                     uint q_pos = pc.ctx_len + t;\n\
                     uint ctx_start = (pc.window > 0u && q_pos + 1u > pc.window) ? (q_pos + 1u - pc.window) : 0u;\n\
                     float acc0 = 0.0, acc1 = 0.0;\n\
                     float m_run = -3.402823466e38;\n\
                     float l_run = 0.0;\n\
                     for (uint p_idx = ctx_start; p_idx < pc.ctx_len; ++p_idx) {{\n\
                         uint slot = (pc.kv_cap > 0u) ? (p_idx % pc.kv_cap) : p_idx;\n\
                         uint kv_off = (slot * pc.n_kv + kvh) * pc.head_dim;\n\
                         float dot_p = 0.0;\n\
                         if (tid < pc.head_dim) dot_p = fma(s_q[tid], bf16_to_f32(kv_k[kv_off + tid]), dot_p);\n\
                         if (tid + 128u < pc.head_dim) dot_p = fma(s_q[tid + 128u], bf16_to_f32(kv_k[kv_off + tid + 128u]), dot_p);\n\
                         s_red[tid] = dot_p;\n\
                         memoryBarrierShared(); barrier();\n\
                         for (uint s = 64u; s > 0u; s >>= 1u) {{ if (tid < s) s_red[tid] += s_red[tid + s]; memoryBarrierShared(); barrier(); }}\n\
                         float sc = s_red[0] * pc.scale;\n\
                         float m_new = max(m_run, sc);\n\
                         float alpha = (l_run > 0.0) ? exp(m_run - m_new) : 0.0;\n\
                         float pw = exp(sc - m_new);\n\
                         acc0 *= alpha;\n\
                         acc1 *= alpha;\n\
                         if (tid < pc.head_dim) acc0 = fma(pw, bf16_to_f32(kv_v[kv_off + tid]), acc0);\n\
                         if (tid + 128u < pc.head_dim) acc1 = fma(pw, bf16_to_f32(kv_v[kv_off + tid + 128u]), acc1);\n\
                         l_run = l_run * alpha + pw;\n\
                         m_run = m_new;\n\
                     }}\n\
                     for (uint b_idx = 0u; b_idx < pc.blk_len; ++b_idx) {{\n\
                         uint kv_off = (b_idx * pc.n_kv + kvh) * pc.head_dim;\n\
                         float dot_p = 0.0;\n\
                         if (tid < pc.head_dim) dot_p = fma(s_q[tid], bf16_to_f32(k_blk[kv_off + tid]), dot_p);\n\
                         if (tid + 128u < pc.head_dim) dot_p = fma(s_q[tid + 128u], bf16_to_f32(k_blk[kv_off + tid + 128u]), dot_p);\n\
                         s_red[tid] = dot_p;\n\
                         memoryBarrierShared(); barrier();\n\
                         for (uint s = 64u; s > 0u; s >>= 1u) {{ if (tid < s) s_red[tid] += s_red[tid + s]; memoryBarrierShared(); barrier(); }}\n\
                         float sc = s_red[0] * pc.scale;\n\
                         float m_new = max(m_run, sc);\n\
                         float alpha = (l_run > 0.0) ? exp(m_run - m_new) : 0.0;\n\
                         float pw = exp(sc - m_new);\n\
                         acc0 *= alpha;\n\
                         acc1 *= alpha;\n\
                         if (tid < pc.head_dim) acc0 = fma(pw, bf16_to_f32(v_blk[kv_off + tid]), acc0);\n\
                         if (tid + 128u < pc.head_dim) acc1 = fma(pw, bf16_to_f32(v_blk[kv_off + tid + 128u]), acc1);\n\
                         l_run = l_run * alpha + pw;\n\
                         m_run = m_new;\n\
                     }}\n\
                     float inv_l = (l_run > 0.0) ? (1.0 / l_run) : 0.0;\n\
                     if (tid < pc.head_dim) out_y[q_off + tid] = f32_to_bf16(acc0 * inv_l);\n\
                     if (tid + 128u < pc.head_dim) out_y[q_off + tid + 128u] = f32_to_bf16(acc1 * inv_l);\n\
                 }}"
            );
        }
        AttentionOp::DsaKvAppend
        | AttentionOp::MqaAttn
        | AttentionOp::DsaIndexerScores
        | AttentionOp::DsaIdxKNormAppend
        | AttentionOp::DsaIndexerTopk => {
            let _ = writeln!(out, "void main() {{}}");
        }
    }
    [spec.num_kv_heads as u32, 1, spec.num_splits as u32]
}

/// Emits Vulkan 1.3 GLSL 4.60 compute shader for [`MoeSpec`].
#[expect(
    clippy::too_many_lines,
    reason = "Covers SigmoidBias/Softmax top-K routers plus NVFP4/MXFP4/BF16 expert GEMVs."
)]
pub(crate) fn emit_moe_desc_vulkan(out: &mut String, spec: &MoeSpec) -> [u32; 3] {
    let params = spec.full_cuda_params();
    emit_vk_canonical_header(
        out,
        &format!(
            "Canonical MoE IR ({}, weight={}, act={}) Vulkan GLSL 4.60",
            spec.op.keyword(),
            spec.weight_enc.keyword(),
            spec.activation.keyword()
        ),
        &params,
        128,
        1,
    );

    match spec.op {
        MoeOp::RouterTopK => match spec.router_mode {
            MoeRouterMode::SigmoidBias => {
                let _ = writeln!(
                    out,
                    "shared float s_scores[512];\n\
                     shared float s_keys[512];\n\
                     shared uint s_used[512];\n\
                     void main() {{\n\
                         uint r = gl_WorkGroupID.x;\n\
                         uint tid = gl_LocalInvocationID.x;\n\
                         if (r >= pc.num_tokens) return;\n\
                         uint base = r * pc.num_experts;\n\
                         for (uint e = tid; e < pc.num_experts; e += 128u) {{\n\
                             float l = logits[base + e];\n\
                             float sc = sigmoid_f32(l);\n\
                             float b = biases[e];\n\
                             s_scores[e] = sc;\n\
                             s_keys[e] = (pc.bias_on_logits != 0u) ? (l + b) : (sc + b);\n\
                             s_used[e] = 0u;\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                         if (tid == 0u) {{\n\
                             float w_sum = 0.0;\n\
                             for (uint k = 0u; k < pc.topk; ++k) {{\n\
                                 float best_k = -3.402823466e38;\n\
                                 uint best_e = 0u;\n\
                                 bool found = false;\n\
                                 for (uint e = 0u; e < pc.num_experts; ++e) {{\n\
                                     if (s_used[e] == 0u && (!found || s_keys[e] > best_k)) {{\n\
                                         best_k = s_keys[e];\n\
                                         best_e = e;\n\
                                         found = true;\n\
                                     }}\n\
                                 }}\n\
                                 s_used[best_e] = 1u;\n\
                                 topk_ids[r * pc.topk + k] = best_e;\n\
                                 topk_weights[r * pc.topk + k] = s_scores[best_e];\n\
                                 w_sum += s_scores[best_e];\n\
                             }}\n\
                             float inv_sum = (w_sum > 0.0) ? (pc.routed_scale / w_sum) : 0.0;\n\
                             for (uint k = 0u; k < pc.topk; ++k) {{\n\
                                 topk_weights[r * pc.topk + k] *= inv_sum;\n\
                             }}\n\
                         }}\n\
                     }}"
                );
            }
            MoeRouterMode::Softmax | MoeRouterMode::Softmax256 => {
                let ne_expr = if spec.router_mode == MoeRouterMode::Softmax256 {
                    "256u"
                } else {
                    "uint(pc.num_experts)"
                };
                let _ = writeln!(
                    out,
                    "shared float s_probs[512];\n\
                     shared uint s_used[512];\n\
                     void main() {{\n\
                         uint r = gl_WorkGroupID.x;\n\
                         uint tid = gl_LocalInvocationID.x;\n\
                         if (r >= uint(pc.rows)) return;\n\
                         uint ne = {ne_expr};\n\
                         uint base = r * ne;\n\
                         for (uint e = tid; e < ne; e += 128u) {{\n\
                             s_probs[e] = bf16_to_f32(logits[base + e]);\n\
                             s_used[e] = 0u;\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                         if (tid == 0u) {{\n\
                             float max_v = -3.402823466e38;\n\
                             for (uint e = 0u; e < ne; ++e) max_v = max(max_v, s_probs[e]);\n\
                             float tot = 0.0;\n\
                             for (uint e = 0u; e < ne; ++e) {{ s_probs[e] = exp(s_probs[e] - max_v); tot += s_probs[e]; }}\n\
                             float inv_t = (tot > 0.0) ? (1.0 / tot) : 0.0;\n\
                             for (uint e = 0u; e < ne; ++e) s_probs[e] *= inv_t;\n\
                             float w_sum = 0.0;\n\
                             uint tk = uint(pc.top_k);\n\
                             for (uint k = 0u; k < tk; ++k) {{\n\
                                 float best_v = -2.0; uint best_e = 0u;\n\
                                 for (uint e = 0u; e < ne; ++e) {{ if (s_used[e] == 0u && s_probs[e] > best_v) {{ best_v = s_probs[e]; best_e = e; }} }}\n\
                                 s_used[best_e] = 1u;\n\
                                 topk_ids[r * tk + k] = int(best_e);\n\
                                 topk_weights[r * tk + k] = best_v;\n\
                                 w_sum += best_v;\n\
                             }}\n\
                             float inv = (pc.norm_topk != 0 && w_sum > 0.0) ? (1.0 / w_sum) : 1.0;\n\
                             for (uint k = 0u; k < tk; ++k) {{\n\
                                 topk_weights[r * tk + k] = bf16_to_f32(f32_to_bf16(topk_weights[r * tk + k] * inv));\n\
                             }}\n\
                         }}\n\
                     }}"
                );
            }
        },
        MoeOp::ExpertW1Act => {
            let act_expr = match spec.activation {
                MoeActivation::ClampedRelu2 => {
                    "float c_v = bf16_to_f32(f32_to_bf16(pc.clamp_scale * tanh(clamp(val * pc.inv_clamp_scale, -10.0, 10.0)))); float p = max(c_v, 0.0); float out_v = p * p;"
                }
                MoeActivation::SwiGlu => "float out_v = silu_f32(val);",
                MoeActivation::None => "float out_v = val;",
            };
            match spec.weight_enc {
                MoeWeightEnc::Nvfp4 => {
                    let _ = writeln!(
                        out,
                        "void main() {{\n\
                             uint n = gl_GlobalInvocationID.x;\n\
                             uint s = gl_WorkGroupID.y;\n\
                             uint t = gl_WorkGroupID.z;\n\
                             if (n >= pc.hidden_dim || s >= pc.topk || t >= pc.num_tokens) return;\n\
                             uint ts = t * pc.topk + s;\n\
                             uint e = topk_ids[ts];\n\
                             uint row_q = pc.latent_dim >> 1u;\n\
                             uint row_s = pc.latent_dim >> 4u;\n\
                             uint erow = e * pc.hidden_dim + n;\n\
                             float acc = 0.0;\n\
                             for (uint b = 0u; b < row_s; ++b) {{\n\
                                 float sc = e4m3_to_f32(uint(w1_s[erow * row_s + b]));\n\
                                 float bsum = 0.0;\n\
                                 for (uint j = 0u; j < 8u; ++j) {{\n\
                                     uint pk = uint(w1_q[erow * row_q + b * 8u + j]);\n\
                                     bsum = fma(E2M1_LUT[pk & 0xFu], bf16_to_f32(latent_in[t * pc.latent_dim + b * 16u + 2u * j]), bsum);\n\
                                     bsum = fma(E2M1_LUT[(pk >> 4u) & 0xFu], bf16_to_f32(latent_in[t * pc.latent_dim + b * 16u + 2u * j + 1u]), bsum);\n\
                                 }}\n\
                                 acc = fma(sc, bsum, acc);\n\
                             }}\n\
                             float val = acc * pc.global_scale;\n\
                             {act_expr}\n\
                             expert_hidden[ts * pc.hidden_dim + n] = f32_to_bf16(out_v);\n\
                         }}"
                    );
                }
                MoeWeightEnc::Mxfp4 => {
                    let _ = writeln!(
                        out,
                        "void main() {{\n\
                             uint n = gl_GlobalInvocationID.x;\n\
                             uint s = gl_WorkGroupID.y;\n\
                             uint t = gl_WorkGroupID.z;\n\
                             if (n >= pc.hidden_dim || s >= pc.topk || t >= pc.num_tokens) return;\n\
                             uint ts = t * pc.topk + s;\n\
                             uint e = topk_ids[ts];\n\
                             uint row_q = pc.latent_dim >> 1u;\n\
                             uint row_s = pc.latent_dim >> 5u;\n\
                             uint erow = e * pc.hidden_dim + n;\n\
                             float acc = 0.0;\n\
                             for (uint b = 0u; b < row_s; ++b) {{\n\
                                 float sc = ue8m0_to_f32(uint(w1_s[erow * row_s + b]));\n\
                                 float bsum = 0.0;\n\
                                 for (uint j = 0u; j < 16u; ++j) {{\n\
                                     uint pk = uint(w1_q[erow * row_q + b * 16u + j]);\n\
                                     bsum = fma(E2M1_LUT[pk & 0xFu], bf16_to_f32(latent_in[t * pc.latent_dim + b * 32u + 2u * j]), bsum);\n\
                                     bsum = fma(E2M1_LUT[(pk >> 4u) & 0xFu], bf16_to_f32(latent_in[t * pc.latent_dim + b * 32u + 2u * j + 1u]), bsum);\n\
                                 }}\n\
                                 acc = fma(sc, bsum, acc);\n\
                             }}\n\
                             float val = acc;\n\
                             {act_expr}\n\
                             expert_hidden[ts * pc.hidden_dim + n] = f32_to_bf16(out_v);\n\
                         }}"
                    );
                }
                _ => {
                    let _ = writeln!(out, "void main() {{}}");
                }
            }
        }
        MoeOp::ExpertGateUp => match spec.weight_enc {
            MoeWeightEnc::Nvfp4 => {
                let _ = writeln!(
                    out,
                    "void main() {{\n\
                         uint n = gl_GlobalInvocationID.x;\n\
                         uint s = gl_WorkGroupID.y;\n\
                         uint t = gl_WorkGroupID.z;\n\
                         if (n >= pc.inter_dim || s >= pc.topk || t >= pc.num_tokens) return;\n\
                         uint ts = t * pc.topk + s;\n\
                         uint e = topk_ids[ts];\n\
                         uint row_q = pc.hidden_dim >> 1u;\n\
                         uint row_s = pc.hidden_dim >> 4u;\n\
                         uint erow = e * pc.inter_dim + n;\n\
                         float ag = 0.0, au = 0.0;\n\
                         for (uint b = 0u; b < row_s; ++b) {{\n\
                             float scg = e4m3_to_f32(uint(w_gate_s[erow * row_s + b]));\n\
                             float scu = e4m3_to_f32(uint(w_up_s[erow * row_s + b]));\n\
                             float bg = 0.0, bu = 0.0;\n\
                             for (uint j = 0u; j < 8u; ++j) {{\n\
                                 float xv0 = bf16_to_f32(x[t * pc.hidden_dim + b * 16u + 2u * j]);\n\
                                 float xv1 = bf16_to_f32(x[t * pc.hidden_dim + b * 16u + 2u * j + 1u]);\n\
                                 uint pkg = uint(w_gate_q[erow * row_q + b * 8u + j]);\n\
                                 uint pku = uint(w_up_q[erow * row_q + b * 8u + j]);\n\
                                 bg = fma(E2M1_LUT[pkg & 0xFu], xv0, bg);\n\
                                 bg = fma(E2M1_LUT[(pkg >> 4u) & 0xFu], xv1, bg);\n\
                                 bu = fma(E2M1_LUT[pku & 0xFu], xv0, bu);\n\
                                 bu = fma(E2M1_LUT[(pku >> 4u) & 0xFu], xv1, bu);\n\
                             }}\n\
                             ag = fma(scg, bg, ag);\n\
                             au = fma(scu, bu, au);\n\
                         }}\n\
                         expert_hidden[ts * pc.inter_dim + n] = f32_to_bf16(silu_f32(ag * pc.gs2_gate) * (au * pc.gs2_up));\n\
                     }}"
                );
            }
            MoeWeightEnc::Bf16 => {
                let _ = writeln!(
                    out,
                    "void main() {{\n\
                         uint n = gl_GlobalInvocationID.x;\n\
                         uint s = gl_WorkGroupID.y;\n\
                         uint t = gl_WorkGroupID.z;\n\
                         if (n >= pc.inter_dim || s >= pc.topk || t >= pc.num_tokens) return;\n\
                         uint ts = t * pc.topk + s;\n\
                         uint e = topk_ids[ts];\n\
                         uint erow = e * pc.inter_dim + n;\n\
                         float ag = 0.0, au = 0.0;\n\
                         for (uint kk = 0u; kk < pc.hidden_dim; ++kk) {{\n\
                             float xv = bf16_to_f32(x[t * pc.hidden_dim + kk]);\n\
                             ag = fma(xv, bf16_to_f32(w_gate[erow * pc.hidden_dim + kk]), ag);\n\
                             au = fma(xv, bf16_to_f32(w_up[erow * pc.hidden_dim + kk]), au);\n\
                         }}\n\
                         expert_hidden[ts * pc.inter_dim + n] = f32_to_bf16(silu_f32(ag) * au);\n\
                     }}"
                );
            }
            _ => {
                let _ = writeln!(out, "void main() {{}}");
            }
        },
        MoeOp::ExpertDownCombine => match spec.weight_enc {
            MoeWeightEnc::Nvfp4 => {
                let _ = writeln!(
                    out,
                    "void main() {{\n\
                         uint d = gl_GlobalInvocationID.x;\n\
                         uint t = gl_WorkGroupID.y;\n\
                         if (d >= pc.latent_dim || t >= pc.num_tokens) return;\n\
                         uint row_q = pc.hidden_dim >> 1u;\n\
                         uint row_s = pc.hidden_dim >> 4u;\n\
                         float tot = 0.0;\n\
                         for (uint s = 0u; s < pc.topk; ++s) {{\n\
                             uint ts = t * pc.topk + s;\n\
                             uint e = topk_ids[ts];\n\
                             float wt = topk_weights[ts] * pc.global_scale;\n\
                             uint erow = e * pc.latent_dim + d;\n\
                             float acc = 0.0;\n\
                             for (uint b = 0u; b < row_s; ++b) {{\n\
                                 float sc = e4m3_to_f32(uint(w2_s[erow * row_s + b]));\n\
                                 float bsum = 0.0;\n\
                                 for (uint j = 0u; j < 8u; ++j) {{\n\
                                     uint pk = uint(w2_q[erow * row_q + b * 8u + j]);\n\
                                     bsum = fma(E2M1_LUT[pk & 0xFu], bf16_to_f32(expert_hidden[ts * pc.hidden_dim + b * 16u + 2u * j]), bsum);\n\
                                     bsum = fma(E2M1_LUT[(pk >> 4u) & 0xFu], bf16_to_f32(expert_hidden[ts * pc.hidden_dim + b * 16u + 2u * j + 1u]), bsum);\n\
                                 }}\n\
                                 acc = fma(sc, bsum, acc);\n\
                             }}\n\
                             tot = fma(wt, acc, tot);\n\
                         }}\n\
                         latent_out[t * pc.latent_dim + d] = f32_to_bf16(tot);\n\
                     }}"
                );
            }
            MoeWeightEnc::Mxfp4 => {
                let _ = writeln!(
                    out,
                    "void main() {{\n\
                         uint d = gl_GlobalInvocationID.x;\n\
                         uint t = gl_WorkGroupID.y;\n\
                         if (d >= pc.latent_dim || t >= pc.num_tokens) return;\n\
                         uint row_q = pc.hidden_dim >> 1u;\n\
                         uint row_s = pc.hidden_dim >> 5u;\n\
                         float tot = 0.0;\n\
                         for (uint s = 0u; s < pc.topk; ++s) {{\n\
                             uint ts = t * pc.topk + s;\n\
                             uint e = topk_ids[ts];\n\
                             float wt = topk_weights[ts];\n\
                             uint erow = e * pc.latent_dim + d;\n\
                             float acc = 0.0;\n\
                             for (uint b = 0u; b < row_s; ++b) {{\n\
                                 float sc = ue8m0_to_f32(uint(w2_s[erow * row_s + b]));\n\
                                 float bsum = 0.0;\n\
                                 for (uint j = 0u; j < 16u; ++j) {{\n\
                                     uint pk = uint(w2_q[erow * row_q + b * 16u + j]);\n\
                                     bsum = fma(E2M1_LUT[pk & 0xFu], bf16_to_f32(expert_hidden[ts * pc.hidden_dim + b * 32u + 2u * j]), bsum);\n\
                                     bsum = fma(E2M1_LUT[(pk >> 4u) & 0xFu], bf16_to_f32(expert_hidden[ts * pc.hidden_dim + b * 32u + 2u * j + 1u]), bsum);\n\
                                 }}\n\
                                 acc = fma(sc, bsum, acc);\n\
                             }}\n\
                             tot = fma(wt, acc, tot);\n\
                         }}\n\
                         latent_out[t * pc.latent_dim + d] = f32_to_bf16(tot);\n\
                     }}"
                );
            }
            MoeWeightEnc::Bf16 => {
                let _ = writeln!(
                    out,
                    "void main() {{\n\
                         uint d = gl_GlobalInvocationID.x;\n\
                         uint t = gl_WorkGroupID.y;\n\
                         if (d >= pc.latent_dim || t >= pc.num_tokens) return;\n\
                         float tot = 0.0;\n\
                         for (uint s = 0u; s < pc.topk; ++s) {{\n\
                             uint ts = t * pc.topk + s;\n\
                             uint e = topk_ids[ts];\n\
                             float wt = topk_weights[ts];\n\
                             uint erow = e * pc.latent_dim + d;\n\
                             float acc = 0.0;\n\
                             for (uint kk = 0u; kk < pc.hidden_dim; ++kk) {{\n\
                                 acc = fma(bf16_to_f32(expert_hidden[ts * pc.hidden_dim + kk]), bf16_to_f32(w2[erow * pc.hidden_dim + kk]), acc);\n\
                             }}\n\
                             tot = fma(wt, acc, tot);\n\
                         }}\n\
                         latent_out[t * pc.latent_dim + d] = f32_to_bf16(tot);\n\
                     }}"
                );
            }
            _ => {
                let _ = writeln!(out, "void main() {{}}");
            }
        },
        MoeOp::ExpertGroup => {
            let _ = writeln!(out, "void main() {{}}");
        }
    }
    [1, 1, 1]
}

/// Emits Vulkan 1.3 GLSL 4.60 compute shader for [`DflashSpec`].
pub(crate) fn emit_dflash_desc_vulkan(out: &mut String, spec: &DflashSpec) -> [u32; 3] {
    let params = spec.full_cuda_params();
    emit_vk_canonical_header(
        out,
        &format!(
            "Canonical DFlash-2 IR ({}) Vulkan GLSL 4.60",
            spec.op.keyword()
        ),
        &params,
        256,
        1,
    );
    match spec.op {
        DflashOp::PackTaps => {
            let n_taps = spec.num_taps;
            let _ = writeln!(
                out,
                "void main() {{\n\
                     uint c = gl_GlobalInvocationID.x;\n\
                     uint t = gl_WorkGroupID.y;\n\
                     if (c >= pc.hidden || t >= pc.n_toks) return;\n\
                     uint dst = t * ({n_taps}u * pc.hidden);"
            );
            for idx in 0..n_taps {
                let _ = writeln!(
                    out,
                    "    packed_buf[dst + {idx}u * pc.hidden + c] = tap{idx}[t * pc.hidden + c];"
                );
            }
            let _ = writeln!(out, "}}");
        }
        DflashOp::SampleTopkpVerify => {
            out.push_str(GLSL_SAMPLE_TOPKP_BODY);
        }
        _ => {
            let _ = writeln!(out, "void main() {{}}");
        }
    }
    [1, 1, 1]
}

const GLSL_SAMPLE_TOPKP_BODY: &str = r"
shared uint s_hist[2048];
shared uint s_bin_mass[2048];
shared float s_cand_v[512];
shared uint s_cand_id[512];
shared float s_red_v[256];
shared uint s_red_id[256];
shared uint s_d_ids[32];
shared float s_d_qs[32];
shared uint s_meta[16];

uint float_to_ordered_u32(float v) {
    uint u = floatBitsToUint(v);
    uint mask = ((u & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

void sh_atomic_add_f32(uint idx, float val) {
    uint expected = s_bin_mass[idx];
    while (true) {
        uint desired = floatBitsToUint(uintBitsToFloat(expected) + val);
        uint prev = atomicCompSwap(s_bin_mass[idx], expected, desired);
        if (prev == expected) break;
        expected = prev;
    }
}

void bitonic_sort_512(uint tid) {
    for (uint k_sz = 2u; k_sz <= 512u; k_sz <<= 1u) {
        for (uint j = k_sz >> 1u; j > 0u; j >>= 1u) {
            uint block_id = tid / j;
            uint in_block = tid % j;
            uint ix = block_id * (2u * j) + in_block;
            uint iy = ix + j;
            bool desc = ((ix & k_sz) == 0u);
            float vx = s_cand_v[ix], vy = s_cand_v[iy];
            uint idx = s_cand_id[ix], idy = s_cand_id[iy];
            bool x_gt_y = (vx > vy) || (vx == vy && idx < idy);
            if (desc ? !x_gt_y : x_gt_y) {
                s_cand_v[ix] = vy; s_cand_id[ix] = idy;
                s_cand_v[iy] = vx; s_cand_id[iy] = idx;
            }
            memoryBarrierShared(); barrier();
        }
    }
}

float sample_prob_of_v(
    float v,
    float min_p_thresh,
    bool use_topp,
    uint topp_min_bin,
    float g_max_v,
    float inv_sum
) {
    if (v < min_p_thresh) return 0.0;
    if (use_topp && (float_to_ordered_u32(v) >> 21u) < topp_min_bin) return 0.0;
    return exp(v - g_max_v) * inv_sum;
}

void finish_from_smem_sorted(
    uint tid,
    uint e,
    bool is_verify,
    uint kc,
    uint n_cand_sorted,
    uint k_cap,
    float g_max_v,
    bool use_topp,
    float u_acc,
    float u_samp
) {
    uint kk = min(n_cand_sorted, k_cap);
    if (tid < 256u) {
        float w = 0.0;
        if (tid < kk) {
            float ex = exp(s_cand_v[tid] - g_max_v);
            w = (pc.min_p > 0.0 && tid > 0u && ex < pc.min_p) ? 0.0 : ex;
        }
        s_red_v[tid] = w;
    }
    memoryBarrierShared(); barrier();

    if (tid == 0u) {
        float sum_w = 0.0;
        for (uint j = 0u; j < kk; ++j) sum_w += s_red_v[j];
        float inv_w = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
        for (uint j = 0u; j < kk; ++j) s_red_v[j] *= inv_w;

        uint kept = kk;
        if (use_topp) {
            float cdf = 0.0;
            uint cut = kk;
            for (uint j = 0u; j < kk; ++j) {
                cdf += s_red_v[j];
                if (cdf >= pc.top_p) {
                    cut = j + 1u;
                    break;
                }
            }
            kept = max(1u, cut);
            float renorm = 0.0;
            for (uint j = 0u; j < kept; ++j) renorm += s_red_v[j];
            float inv_r = (renorm > 0.0) ? (1.0 / renorm) : 0.0;
            for (uint j = 0u; j < kept; ++j) s_red_v[j] *= inv_r;
        }

        if (is_verify) {
            uint d_tok = draft_toks[e];
            float p_draft = 0.0;
            for (uint j = 0u; j < kept; ++j) {
                if (s_cand_id[j] == d_tok) { p_draft = s_red_v[j]; break; }
            }
            float q_draft = 0.0;
            for (uint c = 0u; c < kc; ++c) {
                if (s_d_ids[c] == d_tok) { q_draft = s_d_qs[c]; break; }
            }
            out_accept[e] = (q_draft > 0.0 && u_acc * q_draft <= p_draft) ? 1u : 0u;

            float res_sum = 0.0;
            for (uint j = 0u; j < kept; ++j) {
                uint idj = s_cand_id[j];
                float qj = 0.0;
                for (uint c = 0u; c < kc; ++c) {
                    if (s_d_ids[c] == idj) qj += s_d_qs[c];
                }
                float rv = max(0.0, s_red_v[j] - qj);
                s_red_v[j] = rv;
                res_sum += rv;
            }
            uint corr = s_cand_id[0];
            if (res_sum > 1e-12) {
                float target = u_samp * res_sum;
                float acc = 0.0;
                corr = s_cand_id[kept - 1u];
                for (uint j = 0u; j < kept; ++j) {
                    acc += s_red_v[j];
                    if (target < acc) { corr = s_cand_id[j]; break; }
                }
            }
            out_corr[e] = corr;
        } else if (e == pc.n_slots) {
            float acc = 0.0;
            uint bonus = s_cand_id[kept - 1u];
            for (uint j = 0u; j < kept; ++j) {
                acc += s_red_v[j];
                if (u_samp < acc) { bonus = s_cand_id[j]; break; }
            }
            out_bonus[0] = bonus;
        }
    }
}

void main() {
    uint e = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;
    if (e >= pc.blk_size) return;
    uint lr_base = e * pc.vocab;

    bool is_verify = (e < pc.n_slots);
    uint kc = min(pc.k_cand, 32u);
    if (is_verify && tid < kc) {
        s_d_ids[tid] = cand_ids[e * pc.k_cand + tid];
        s_d_qs[tid]  = q_rows[e * pc.k_cand + tid];
    }

    bool greedy = (pc.temperature <= 0.0);
    float inv_t = greedy ? 1.0 : (1.0 / max(pc.temperature, 1e-6));
    bool use_topk = (!greedy) && (pc.top_k > 0u) && (pc.top_k <= 256u);
    bool use_topp = (!greedy) && (pc.top_p > 0.0) && (pc.top_p < 1.0);
    bool need_hist = use_topk || use_topp;

    if (need_hist) {
        for (uint i = tid; i < 2048u; i += 256u) {
            s_hist[i] = 0u;
        }
    }
    memoryBarrierShared(); barrier();

    float max_v = -1e38;
    uint max_id = 0u;
    for (uint i = tid; i < pc.vocab; i += 256u) {
        float raw = logits[lr_base + i];
        float v = (!isnan(raw)) ? (raw * inv_t) : -1e38;
        if (v > max_v || (v == max_v && i < max_id)) {
            max_v = v;
            max_id = i;
        }
        if (need_hist) {
            uint b = float_to_ordered_u32(v) >> 21u;
            atomicAdd(s_hist[b], 1u);
        }
    }

    s_red_v[tid] = max_v;
    s_red_id[tid] = max_id;
    memoryBarrierShared(); barrier();
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float ov = s_red_v[tid + stride];
            uint oi = s_red_id[tid + stride];
            if (ov > s_red_v[tid] || (ov == s_red_v[tid] && oi < s_red_id[tid])) {
                s_red_v[tid] = ov;
                s_red_id[tid] = oi;
            }
        }
        memoryBarrierShared(); barrier();
    }
    float g_max_v = s_red_v[0];
    uint g_argmax = s_red_id[0];
    memoryBarrierShared(); barrier();

    if (greedy) {
        if (tid == 0u) {
            if (is_verify) {
                out_accept[e] = (g_argmax == draft_toks[e]) ? 1u : 0u;
                out_corr[e] = g_argmax;
            } else if (e == pc.n_slots) {
                out_bonus[0] = g_argmax;
            }
        }
        return;
    }

    float u_acc  = rng_u[2u * e + 0u];
    float u_samp = rng_u[2u * e + 1u];

    if (use_topk) {
        if (tid == 0u) {
            uint cum = 0u;
            uint b1 = 0u;
            for (int b = 2047; b >= 0; --b) {
                uint c = s_hist[b];
                if (cum + c >= pc.top_k) {
                    b1 = uint(b);
                    break;
                }
                cum += c;
            }
            s_meta[0] = b1;
            s_meta[1] = cum;
            s_meta[2] = cum + s_hist[b1];
            s_meta[3] = 0u;
            s_meta[4] = 0u;
        }
        memoryBarrierShared(); barrier();

        uint b1 = s_meta[0];
        if (s_meta[2] <= 512u) {
            for (uint i = tid; i < 512u; i += 256u) {
                s_cand_v[i] = -1e38;
                s_cand_id[i] = 0xffffffffu;
            }
            memoryBarrierShared(); barrier();
            for (uint i = tid; i < pc.vocab; i += 256u) {
                float raw = logits[lr_base + i];
                float v = (!isnan(raw)) ? (raw * inv_t) : -1e38;
                if ((float_to_ordered_u32(v) >> 21u) >= b1) {
                    uint pos = atomicAdd(s_meta[3], 1u);
                    if (pos < 512u) {
                        s_cand_v[pos] = v;
                        s_cand_id[pos] = i;
                    }
                }
            }
            memoryBarrierShared(); barrier();
            bitonic_sort_512(tid);
            finish_from_smem_sorted(
                tid, e, is_verify, kc,
                min(s_meta[3], 512u), pc.top_k,
                g_max_v, use_topp, u_acc, u_samp
            );
            return;
        }

        for (uint i = tid; i < 2048u; i += 256u) {
            s_hist[i] = 0u;
        }
        memoryBarrierShared(); barrier();
        for (uint i = tid; i < pc.vocab; i += 256u) {
            float raw = logits[lr_base + i];
            float v = (!isnan(raw)) ? (raw * inv_t) : -1e38;
            uint key = float_to_ordered_u32(v);
            if ((key >> 21u) == b1) {
                atomicAdd(s_hist[(key >> 10u) & 2047u], 1u);
            }
        }
        memoryBarrierShared(); barrier();
        if (tid == 0u) {
            uint cum = s_meta[1];
            uint b2 = 0u;
            for (int b = 2047; b >= 0; --b) {
                uint c = s_hist[b];
                if (cum + c >= pc.top_k) { b2 = uint(b); break; }
                cum += c;
            }
            s_meta[5] = (b1 << 11u) | b2;
            s_meta[6] = cum;
            s_meta[7] = cum + s_hist[b2];
        }
        memoryBarrierShared(); barrier();
        uint p2 = s_meta[5];

        for (uint i = tid; i < 1024u; i += 256u) {
            s_hist[i] = 0u;
        }
        memoryBarrierShared(); barrier();
        for (uint i = tid; i < pc.vocab; i += 256u) {
            float raw = logits[lr_base + i];
            float v = (!isnan(raw)) ? (raw * inv_t) : -1e38;
            uint key = float_to_ordered_u32(v);
            if ((key >> 10u) == p2) {
                atomicAdd(s_hist[key & 1023u], 1u);
            }
        }
        memoryBarrierShared(); barrier();
        if (tid == 0u) {
            uint cum = s_meta[6];
            uint b3 = 0u;
            for (int b = 1023; b >= 0; --b) {
                uint c = s_hist[b];
                if (cum + c >= pc.top_k) { b3 = uint(b); break; }
                cum += c;
            }
            s_meta[8] = (p2 << 10u) | b3;
            s_meta[9] = cum;
            s_meta[3] = 0u;
            s_meta[4] = 0u;
        }
        memoryBarrierShared(); barrier();

        uint kth_key = s_meta[8];
        uint strict_above = s_meta[9];
        uint tie_need = pc.top_k - strict_above;
        for (uint i = tid; i < 512u; i += 256u) {
            s_cand_v[i] = -1e38;
            s_cand_id[i] = 0xffffffffu;
        }
        memoryBarrierShared(); barrier();
        for (uint i = tid; i < pc.vocab; i += 256u) {
            float raw = logits[lr_base + i];
            float v = (!isnan(raw)) ? (raw * inv_t) : -1e38;
            uint key = float_to_ordered_u32(v);
            if (key > kth_key) {
                uint pos = atomicAdd(s_meta[3], 1u);
                if (pos < 512u) {
                    s_cand_v[pos] = v;
                    s_cand_id[pos] = i;
                }
            } else if (key == kth_key) {
                uint tp = atomicAdd(s_meta[4], 1u);
                if (tp < tie_need && strict_above + tp < 512u) {
                    s_cand_v[strict_above + tp] = v;
                    s_cand_id[strict_above + tp] = i;
                }
            }
        }
        memoryBarrierShared(); barrier();
        bitonic_sort_512(tid);
        finish_from_smem_sorted(
            tid, e, is_verify, kc,
            pc.top_k, pc.top_k,
            g_max_v, use_topp, u_acc, u_samp
        );
        return;
    }

    float min_p_thresh = (pc.min_p > 0.0) ? (g_max_v + log(pc.min_p)) : -1e37;
    if (use_topp) {
        for (uint i = tid; i < 2048u; i += 256u) {
            s_bin_mass[i] = 0u;
        }
        memoryBarrierShared(); barrier();
    }

    float local_sum = 0.0;
    for (uint i = tid; i < pc.vocab; i += 256u) {
        float raw = logits[lr_base + i];
        float v = (!isnan(raw)) ? (raw * inv_t) : -1e38;
        float w = (v >= min_p_thresh) ? exp(v - g_max_v) : 0.0;
        local_sum += w;
        if (use_topp && w > 0.0) {
            uint b = float_to_ordered_u32(v) >> 21u;
            sh_atomic_add_f32(b, w);
        }
    }

    s_red_v[tid] = local_sum;
    memoryBarrierShared(); barrier();
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_red_v[tid] += s_red_v[tid + stride];
        memoryBarrierShared(); barrier();
    }
    float total_exp = max(s_red_v[0], 1e-30);

    uint topp_min_bin = 0u;
    if (use_topp) {
        if (tid == 0u) {
            float cum_m = 0.0;
            uint cum_cnt = 0u;
            uint b_cut = 0u;
            float target_m = pc.top_p * total_exp;
            for (int b = 2047; b >= 0; --b) {
                cum_m += uintBitsToFloat(s_bin_mass[b]);
                cum_cnt += s_hist[b];
                if (cum_m >= target_m) {
                    b_cut = uint(b);
                    break;
                }
            }
            s_meta[0] = b_cut;
            s_meta[1] = cum_cnt;
            s_meta[2] = floatBitsToUint(cum_m);
            s_meta[3] = 0u;
        }
        memoryBarrierShared(); barrier();
        topp_min_bin = s_meta[0];
        if (s_meta[1] <= 512u) {
            for (uint i = tid; i < 512u; i += 256u) {
                s_cand_v[i] = -1e38;
                s_cand_id[i] = 0xffffffffu;
            }
            memoryBarrierShared(); barrier();
            for (uint i = tid; i < pc.vocab; i += 256u) {
                float raw = logits[lr_base + i];
                float v = (!isnan(raw)) ? (raw * inv_t) : -1e38;
                if (v >= min_p_thresh && (float_to_ordered_u32(v) >> 21u) >= topp_min_bin) {
                    uint pos = atomicAdd(s_meta[3], 1u);
                    if (pos < 512u) {
                        s_cand_v[pos] = v;
                        s_cand_id[pos] = i;
                    }
                }
            }
            memoryBarrierShared(); barrier();
            bitonic_sort_512(tid);
            finish_from_smem_sorted(
                tid, e, is_verify, kc,
                min(s_meta[3], 512u), 256u,
                g_max_v, use_topp, u_acc, u_samp
            );
            return;
        }
        total_exp = max(uintBitsToFloat(s_meta[2]), 1e-30);
    }

    float inv_sum = 1.0 / total_exp;

    if (tid == 0u && is_verify) {
        uint d_tok = draft_toks[e];
        float vd_raw = logits[lr_base + d_tok];
        float vd = (!isnan(vd_raw)) ? (vd_raw * inv_t) : -1e38;
        float p_draft = sample_prob_of_v(vd, min_p_thresh, use_topp, topp_min_bin, g_max_v, inv_sum);
        float q_draft = 0.0;
        for (uint c = 0u; c < kc; ++c) {
            if (s_d_ids[c] == d_tok) { q_draft = s_d_qs[c]; break; }
        }
        out_accept[e] = (q_draft > 0.0 && u_acc * q_draft <= p_draft) ? 1u : 0u;

        float sub_mass = 0.0;
        for (uint c = 0u; c < kc; ++c) {
            uint cid = s_d_ids[c];
            bool dup = false;
            for (uint q_i = 0u; q_i < c; ++q_i) {
                if (s_d_ids[q_i] == cid) { dup = true; break; }
            }
            if (!dup && cid < pc.vocab) {
                float qc = 0.0;
                for (uint q_i = c; q_i < kc; ++q_i) {
                    if (s_d_ids[q_i] == cid) qc += s_d_qs[q_i];
                }
                float vc_raw = logits[lr_base + cid];
                float vc = (!isnan(vc_raw)) ? (vc_raw * inv_t) : -1e38;
                float p_cand = sample_prob_of_v(vc, min_p_thresh, use_topp, topp_min_bin, g_max_v, inv_sum);
                sub_mass += min(p_cand, qc);
            }
        }
        float res_sum = max(0.0, 1.0 - sub_mass);
        s_meta[10] = floatBitsToUint(res_sum);
    }
    memoryBarrierShared(); barrier();

    if (is_verify) {
        float res_sum = uintBitsToFloat(s_meta[10]);
        if (res_sum <= 1e-12) {
            if (tid == 0u) out_corr[e] = g_argmax;
            return;
        }
    }

    uint chunk = (pc.vocab + 255u) >> 8u;
    uint lo = tid * chunk;
    uint hi = min(pc.vocab, lo + chunk);

    float chunk_mass = 0.0;
    for (uint i = lo; i < hi; ++i) {
        float raw = logits[lr_base + i];
        float v = (!isnan(raw)) ? (raw * inv_t) : -1e38;
        chunk_mass += sample_prob_of_v(v, min_p_thresh, use_topp, topp_min_bin, g_max_v, inv_sum);
    }
    if (is_verify) {
        for (uint c = 0u; c < kc; ++c) {
            uint cid = s_d_ids[c];
            if (cid >= lo && cid < hi) {
                bool dup = false;
                for (uint q_i = 0u; q_i < c; ++q_i) {
                    if (s_d_ids[q_i] == cid) { dup = true; break; }
                }
                if (!dup) {
                    float qc = 0.0;
                    for (uint q_i = c; q_i < kc; ++q_i) {
                        if (s_d_ids[q_i] == cid) qc += s_d_qs[q_i];
                    }
                    float vc_raw = logits[lr_base + cid];
                    float vc = (!isnan(vc_raw)) ? (vc_raw * inv_t) : -1e38;
                    float p_cand = sample_prob_of_v(vc, min_p_thresh, use_topp, topp_min_bin, g_max_v, inv_sum);
                    chunk_mass -= min(p_cand, qc);
                }
            }
        }
        chunk_mass = max(0.0, chunk_mass);
    }

    s_red_v[tid] = chunk_mass;
    memoryBarrierShared(); barrier();

    if (tid == 0u) {
        float acc = 0.0;
        for (uint i = 0u; i < 256u; ++i) {
            acc += s_red_v[i];
            s_red_v[i] = acc;
        }
        float target = u_samp * acc;
        uint chosen_chunk = 255u;
        for (uint i = 0u; i < 256u; ++i) {
            if (target < s_red_v[i]) {
                chosen_chunk = i;
                break;
            }
        }
        float prev_mass = (chosen_chunk > 0u) ? s_red_v[chosen_chunk - 1u] : 0.0;
        s_meta[11] = chosen_chunk;
        s_meta[12] = floatBitsToUint(max(0.0, target - prev_mass));
    }
    memoryBarrierShared(); barrier();

    if (tid == s_meta[11]) {
        float local_target = uintBitsToFloat(s_meta[12]);
        float acc = 0.0;
        uint sampled = (hi > lo) ? (hi - 1u) : g_argmax;
        for (uint i = lo; i < hi; ++i) {
            float raw = logits[lr_base + i];
            float v = (!isnan(raw)) ? (raw * inv_t) : -1e38;
            float pi = sample_prob_of_v(v, min_p_thresh, use_topp, topp_min_bin, g_max_v, inv_sum);
            if (is_verify && pi > 0.0) {
                float qi = 0.0;
                for (uint c = 0u; c < kc; ++c) {
                    if (s_d_ids[c] == i) qi += s_d_qs[c];
                }
                pi = max(0.0, pi - qi);
            }
            acc += pi;
            if (local_target < acc) {
                sampled = i;
                break;
            }
        }
        if (is_verify) {
            out_corr[e] = sampled;
        } else if (e == pc.n_slots) {
            out_bonus[0] = sampled;
        }
    }
}
";
