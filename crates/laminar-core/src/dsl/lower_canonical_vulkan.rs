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
    attention_ir::{AttentionBatchMode, AttentionOp, AttentionSpec},
    dflash_ir::{DflashOp, DflashSpec},
    moe_ir::{MoeActivation, MoeBatchMode, MoeOp, MoeRouterMode, MoeSpec, MoeWeightEnc},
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

vec4 bf16x4_from_uvec2(uvec2 u) {
    return vec4(
        uintBitsToFloat((u.x & 0xFFFFu) << 16u),
        uintBitsToFloat(u.x & 0xFFFF0000u),
        uintBitsToFloat((u.y & 0xFFFFu) << 16u),
        uintBitsToFloat(u.y & 0xFFFF0000u)
    );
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

fn emit_vk_canonical_header_ex(
    out: &mut String,
    comment: &str,
    params: &[TileParam],
    local_x: u32,
    local_y: u32,
    use_subgroup_shuffle: bool,
    buf_ty_fn: impl Fn(&str, QuantEncoding) -> &'static str,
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
    if use_subgroup_shuffle {
        let _ = writeln!(out, "#extension GL_KHR_shader_subgroup_basic : require");
        let _ = writeln!(out, "#extension GL_KHR_shader_subgroup_shuffle : require");
        let _ = writeln!(
            out,
            "#extension GL_KHR_shader_subgroup_arithmetic : require"
        );
    }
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
                let ty = buf_ty_fn(name, *encoding);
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

fn emit_vk_canonical_header(
    out: &mut String,
    comment: &str,
    params: &[TileParam],
    local_x: u32,
    local_y: u32,
) {
    emit_vk_canonical_header_ex(out, comment, params, local_x, local_y, false, |_, enc| {
        glsl_buf_type(enc)
    });
}

fn nvfp4_vec_buf_type(name: &str, enc: QuantEncoding) -> &'static str {
    match name {
        "w_u8" | "w_gate" | "w_up" | "w_q" | "w_k" | "w_v" | "w_g" | "x_u8" => "uvec2",
        "x" if enc == QuantEncoding::Bf16 => "uvec4",
        "x_fp8" => "uvec4",
        _ => glsl_buf_type(enc),
    }
}

const GLSL_NVFP4_VEC_HELPERS: &str = r"
float e4m3_fast(uint bits) {
    uint exp_v = (bits >> 3u) & 0xFu;
    uint mant = bits & 7u;
    float val = (exp_v == 0u)
        ? (float(mant) * (1.0 / 512.0))
        : uintBitsToFloat(((exp_v + 120u) << 23u) | (mant << 20u));
    return ((bits & 0x80u) != 0u) ? -val : val;
}

float e2m1_nib(uint nib) {
    uint mag = nib & 7u;
    uint bits = (mag < 2u) ? (mag * 0x3F000000u) : (0x3F000000u + (mag << 22u));
    return uintBitsToFloat(bits | ((nib & 8u) << 28u));
}

vec4 unpack_e2m1_x4(uint w16) {
    return vec4(
        e2m1_nib(w16 & 0xFu),
        e2m1_nib((w16 >> 4u) & 0xFu),
        e2m1_nib((w16 >> 8u) & 0xFu),
        e2m1_nib((w16 >> 12u) & 0xFu)
    );
}

vec4 fp8x4_from_u32(uint u) {
    return vec4(
        e4m3_fast(u & 0xFFu),
        e4m3_fast((u >> 8u) & 0xFFu),
        e4m3_fast((u >> 16u) & 0xFFu),
        e4m3_fast(u >> 24u)
    );
}

float dot16_nvfp4(uvec2 w, vec4 x0, vec4 x1, vec4 x2, vec4 x3) {
    return dot(unpack_e2m1_x4(w.x), x0)
         + dot(unpack_e2m1_x4(w.x >> 16u), x1)
         + dot(unpack_e2m1_x4(w.y), x2)
         + dot(unpack_e2m1_x4(w.y >> 16u), x3);
}
";

/// Emits Vulkan 1.3 GLSL 4.60 compute shader for [`UtilitySpec`].
#[expect(
    clippy::too_many_lines,
    reason = "Covers QuantActInt8, EmbedWideInit, Mamba2Conv1dSilu, Mamba2SsdScan, MambaRmsnormGated, and legacy utility stubs."
)]
pub(crate) fn emit_utility_desc_vulkan(out: &mut String, spec: &UtilitySpec) -> [u32; 3] {
    let params = spec.full_cuda_params();
    let local_x = if matches!(
        spec.op,
        UtilityOp::Mamba2SsdScan
            | UtilityOp::GemvInt8RowwiseF32
            | UtilityOp::QuantNvfp4ToAbsvq4d256
            | UtilityOp::QuantNvfp4ToAbsvq4096
            | UtilityOp::QuantNvfp4ToAbsvq8d256
            | UtilityOp::QuantNvfp4ToAbsvq8d16
    ) {
        128
    } else {
        256
    };
    let use_subgroups = matches!(
        spec.op,
        UtilityOp::Mamba2SsdScan | UtilityOp::MambaRmsnormGated
    );
    emit_vk_canonical_header_ex(
        out,
        &format!(
            "Canonical Utility IR ({}) Vulkan GLSL 4.60",
            spec.op.keyword()
        ),
        &params,
        local_x,
        1,
        use_subgroups,
        |_, enc| glsl_buf_type(enc),
    );

    match spec.op {
        UtilityOp::EmbedQuant
        | UtilityOp::Argmax
        | UtilityOp::QuantActNvfp4
        | UtilityOp::QuantActFp8E4m3
        | UtilityOp::AttnResMix
        | UtilityOp::MhcMix
        | UtilityOp::Conv1dShort
        | UtilityOp::DeltaRuleStep
        | UtilityOp::MhcSinkhorn
        | UtilityOp::MhcPre
        | UtilityOp::MhcPost
        | UtilityOp::GatedStreamInject
        | UtilityOp::GemmFp8B32Ue8m0
        | UtilityOp::QuantPackNvfp4B16 => unreachable!("lowered by BlockIr"),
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
        UtilityOp::Mamba2Conv1dSilu => {
            let _ = writeln!(
                out,
                "void main() {{\n\
                     uint c = gl_WorkGroupID.x * 256u + gl_LocalInvocationID.x;\n\
                     if (c >= pc.channels || pc.n_toks == 0u || pc.kernel_size == 0u) return;\n\
                     float bias = (pc.has_bias != 0u) ? conv_b[c] : 0.0;\n\
                     if (pc.kernel_size == 4u) {{\n\
                         uint st_base = c * 3u;\n\
                         uint w_base = c * 4u;\n\
                         float s0 = conv_state[st_base + 0u];\n\
                         float s1 = conv_state[st_base + 1u];\n\
                         float s2 = conv_state[st_base + 2u];\n\
                         float w0 = conv_w[w_base + 0u];\n\
                         float w1 = conv_w[w_base + 1u];\n\
                         float w2 = conv_w[w_base + 2u];\n\
                         float w3 = conv_w[w_base + 3u];\n\
                         for (uint t = 0u; t < pc.n_toks; ++t) {{\n\
                             float x_t = bf16_to_f32(x_in[t * pc.in_stride + pc.in_offset + c]);\n\
                             float acc = fma(x_t, w3, bias);\n\
                             acc = fma(s2, w2, acc);\n\
                             acc = fma(s1, w1, acc);\n\
                             acc = fma(s0, w0, acc);\n\
                             s0 = s1; s1 = s2; s2 = x_t;\n\
                             out_y[t * pc.channels + c] = f32_to_bf16(silu_f32(acc));\n\
                         }}\n\
                         conv_state[st_base + 0u] = s0;\n\
                         conv_state[st_base + 1u] = s1;\n\
                         conv_state[st_base + 2u] = s2;\n\
                     }} else {{\n\
                         uint state_len = pc.kernel_size - 1u;\n\
                         uint st_base = c * state_len;\n\
                         uint w_base = c * pc.kernel_size;\n\
                         for (uint t = 0u; t < pc.n_toks; ++t) {{\n\
                             float x_t = bf16_to_f32(x_in[t * pc.in_stride + pc.in_offset + c]);\n\
                             float acc = bias;\n\
                             for (uint k = 0u; k < state_len; ++k) {{\n\
                                 acc = fma(conv_state[st_base + k], conv_w[w_base + k], acc);\n\
                             }}\n\
                             acc = fma(x_t, conv_w[w_base + state_len], acc);\n\
                             if (state_len > 0u) {{\n\
                                 for (uint k = 0u; k + 1u < state_len; ++k) {{\n\
                                     conv_state[st_base + k] = conv_state[st_base + k + 1u];\n\
                                 }}\n\
                                 conv_state[st_base + state_len - 1u] = x_t;\n\
                             }}\n\
                             out_y[t * pc.channels + c] = f32_to_bf16(silu_f32(acc));\n\
                         }}\n\
                     }}\n\
                 }}"
            );
        }
        UtilityOp::Mamba2SsdScan => {
            let _ = writeln!(
                out,
                "shared float s_red[128];\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint grp = tid >> 5u;\n\
                     uint lane = tid & 31u;\n\
                     uint p_idx = gl_WorkGroupID.x * 4u + grp;\n\
                     uint h = gl_WorkGroupID.y;\n\
                     if (h >= pc.n_heads || pc.n_toks == 0u || pc.head_dim == 0u || pc.d_state == 0u || pc.n_groups == 0u) return;\n\
                     bool is_active = (p_idx < pc.head_dim);\n\
                     uint heads_per_group = pc.n_heads / pc.n_groups;\n\
                     uint g = h / heads_per_group;\n\
                     uint d_inner = pc.n_heads * pc.head_dim;\n\
                     uint ng_ds = pc.n_groups * pc.d_state;\n\
                     uint x_bc_stride = d_inner + 2u * ng_ds;\n\
                     float bias_h = dt_bias[h];\n\
                     float aneg_h = a_neg[h];\n\
                     float dskip_h = d_skip[h];\n\
                     uint st_base = is_active ? ((h * pc.head_dim + p_idx) * pc.d_state) : 0u;\n\
                     if (pc.d_state == 128u) {{\n\
                         float st0 = is_active ? ssm_state[st_base + lane] : 0.0;\n\
                         float st1 = is_active ? ssm_state[st_base + lane + 32u] : 0.0;\n\
                         float st2 = is_active ? ssm_state[st_base + lane + 64u] : 0.0;\n\
                         float st3 = is_active ? ssm_state[st_base + lane + 96u] : 0.0;\n\
                         for (uint t = 0u; t < pc.n_toks; ++t) {{\n\
                             float raw = bf16_to_f32(dt_in[t * pc.dt_stride + pc.dt_offset + h]) + bias_h;\n\
                             float sp = (raw > 20.0) ? raw : ((raw < -20.0) ? exp(raw) : log(1.0 + exp(raw)));\n\
                             float dt = clamp(sp, pc.dt_min, pc.dt_max);\n\
                             float dA = exp(dt * aneg_h);\n\
                             uint xbc_row = t * x_bc_stride;\n\
                             float x_val = is_active ? bf16_to_f32(x_bc[xbc_row + h * pc.head_dim + p_idx]) : 0.0;\n\
                             float dtx = dt * x_val;\n\
                             uint b_base = xbc_row + d_inner + g * 128u;\n\
                             uint c_base = b_base + ng_ds;\n\
                             float dot_p = 0.0;\n\
                             if (is_active) {{\n\
                                 st0 = fma(st0, dA, dtx * bf16_to_f32(x_bc[b_base + lane]));\n\
                                 st1 = fma(st1, dA, dtx * bf16_to_f32(x_bc[b_base + lane + 32u]));\n\
                                 st2 = fma(st2, dA, dtx * bf16_to_f32(x_bc[b_base + lane + 64u]));\n\
                                 st3 = fma(st3, dA, dtx * bf16_to_f32(x_bc[b_base + lane + 96u]));\n\
                                 dot_p = st0 * bf16_to_f32(x_bc[c_base + lane]);\n\
                                 dot_p = fma(st1, bf16_to_f32(x_bc[c_base + lane + 32u]), dot_p);\n\
                                 dot_p = fma(st2, bf16_to_f32(x_bc[c_base + lane + 64u]), dot_p);\n\
                                 dot_p = fma(st3, bf16_to_f32(x_bc[c_base + lane + 96u]), dot_p);\n\
                             }}\n\
                             float sum_y;\n\
                             if (gl_SubgroupSize >= 32u) {{\n\
                                 dot_p += subgroupShuffleXor(dot_p, 16u);\n\
                                 dot_p += subgroupShuffleXor(dot_p, 8u);\n\
                                 dot_p += subgroupShuffleXor(dot_p, 4u);\n\
                                 dot_p += subgroupShuffleXor(dot_p, 2u);\n\
                                 dot_p += subgroupShuffleXor(dot_p, 1u);\n\
                                 sum_y = dot_p;\n\
                             }} else {{\n\
                                 s_red[tid] = dot_p;\n\
                                 memoryBarrierShared(); barrier();\n\
                                 if (lane < 16u) s_red[tid] += s_red[tid + 16u]; memoryBarrierShared(); barrier();\n\
                                 if (lane < 8u)  s_red[tid] += s_red[tid + 8u];  memoryBarrierShared(); barrier();\n\
                                 if (lane < 4u)  s_red[tid] += s_red[tid + 4u];  memoryBarrierShared(); barrier();\n\
                                 if (lane < 2u)  s_red[tid] += s_red[tid + 2u];  memoryBarrierShared(); barrier();\n\
                                 sum_y = s_red[grp * 32u] + s_red[grp * 32u + 1u];\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                             if (is_active && lane == 0u) {{\n\
                                 y_out[t * d_inner + h * pc.head_dim + p_idx] = f32_to_bf16(fma(dskip_h, x_val, sum_y));\n\
                             }}\n\
                         }}\n\
                         if (is_active) {{\n\
                             ssm_state[st_base + lane] = st0;\n\
                             ssm_state[st_base + lane + 32u] = st1;\n\
                             ssm_state[st_base + lane + 64u] = st2;\n\
                             ssm_state[st_base + lane + 96u] = st3;\n\
                         }}\n\
                     }} else {{\n\
                         for (uint t = 0u; t < pc.n_toks; ++t) {{\n\
                             float raw = bf16_to_f32(dt_in[t * pc.dt_stride + pc.dt_offset + h]) + bias_h;\n\
                             float sp = (raw > 20.0) ? raw : ((raw < -20.0) ? exp(raw) : log(1.0 + exp(raw)));\n\
                             float dt = clamp(sp, pc.dt_min, pc.dt_max);\n\
                             float dA = exp(dt * aneg_h);\n\
                             uint xbc_row = t * x_bc_stride;\n\
                             float x_val = is_active ? bf16_to_f32(x_bc[xbc_row + h * pc.head_dim + p_idx]) : 0.0;\n\
                             float dtx = dt * x_val;\n\
                             uint b_base = xbc_row + d_inner + g * pc.d_state;\n\
                             uint c_base = b_base + ng_ds;\n\
                             float dot_p = 0.0;\n\
                             if (is_active) {{\n\
                                 for (uint s = lane; s < pc.d_state; s += 32u) {{\n\
                                     float ns = fma(ssm_state[st_base + s], dA, dtx * bf16_to_f32(x_bc[b_base + s]));\n\
                                     ssm_state[st_base + s] = ns;\n\
                                     dot_p = fma(ns, bf16_to_f32(x_bc[c_base + s]), dot_p);\n\
                                 }}\n\
                             }}\n\
                             float sum_y;\n\
                             if (gl_SubgroupSize >= 32u) {{\n\
                                 dot_p += subgroupShuffleXor(dot_p, 16u);\n\
                                 dot_p += subgroupShuffleXor(dot_p, 8u);\n\
                                 dot_p += subgroupShuffleXor(dot_p, 4u);\n\
                                 dot_p += subgroupShuffleXor(dot_p, 2u);\n\
                                 dot_p += subgroupShuffleXor(dot_p, 1u);\n\
                                 sum_y = dot_p;\n\
                             }} else {{\n\
                                 s_red[tid] = dot_p;\n\
                                 memoryBarrierShared(); barrier();\n\
                                 if (lane < 16u) s_red[tid] += s_red[tid + 16u]; memoryBarrierShared(); barrier();\n\
                                 if (lane < 8u)  s_red[tid] += s_red[tid + 8u];  memoryBarrierShared(); barrier();\n\
                                 if (lane < 4u)  s_red[tid] += s_red[tid + 4u];  memoryBarrierShared(); barrier();\n\
                                 if (lane < 2u)  s_red[tid] += s_red[tid + 2u];  memoryBarrierShared(); barrier();\n\
                                 sum_y = s_red[grp * 32u] + s_red[grp * 32u + 1u];\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                             if (is_active && lane == 0u) {{\n\
                                 y_out[t * d_inner + h * pc.head_dim + p_idx] = f32_to_bf16(fma(dskip_h, x_val, sum_y));\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}"
            );
        }
        UtilityOp::MambaRmsnormGated => {
            let _ = writeln!(
                out,
                "shared float s_red[32];\n\
                 void main() {{\n\
                     uint g = gl_WorkGroupID.x;\n\
                     uint t = gl_WorkGroupID.y;\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     if (g >= pc.n_groups || t >= pc.n_toks || pc.group_size == 0u) return;\n\
                     uint d_inner = pc.n_groups * pc.group_size;\n\
                     uint y_base = t * d_inner + g * pc.group_size;\n\
                     uint z_base = t * pc.gate_stride + pc.gate_offset + g * pc.group_size;\n\
                     uint w_base = g * pc.group_size;\n\
                     float ss = 0.0;\n\
                     for (uint i = tid; i < pc.group_size; i += 256u) {{\n\
                         float gv = bf16_to_f32(y[y_base + i]) * silu_f32(bf16_to_f32(z_in[z_base + i]));\n\
                         ss = fma(gv, gv, ss);\n\
                     }}\n\
                     float sg_ss = subgroupAdd(ss);\n\
                     if (gl_SubgroupInvocationID == 0u) s_red[gl_SubgroupID] = sg_ss;\n\
                     memoryBarrierShared(); barrier();\n\
                     float total_ss = 0.0;\n\
                     for (uint s = 0u; s < gl_NumSubgroups; ++s) total_ss += s_red[s];\n\
                     float inv_rms = inversesqrt(total_ss / float(pc.group_size) + pc.eps);\n\
                     for (uint i = tid; i < pc.group_size; i += 256u) {{\n\
                         float gv = bf16_to_f32(y[y_base + i]) * silu_f32(bf16_to_f32(z_in[z_base + i]));\n\
                         out_y[y_base + i] = f32_to_bf16(gv * inv_rms * w[w_base + i]);\n\
                     }}\n\
                 }}"
            );
        }
        UtilityOp::TopkF32I32 => {
            let _ = writeln!(
                out,
                "shared uint s_hist[2048];\n\
                 shared uint s_cand_id[512];\n\
                 shared uint s_tie_cnt[256];\n\
                 shared uint s_meta[16];\n\
                 uint vk_float_to_ordered_u32(float v) {{\n\
                     if (v == 0.0) v = 0.0;\n\
                     uint u = floatBitsToUint(v);\n\
                     return ((u & 0x80000000u) != 0u) ? (~u) : (u ^ 0x80000000u);\n\
                 }}\n\
                 void main() {{\n\
                     uint row = gl_WorkGroupID.x;\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     if (row >= pc.n_rows || pc.top_k == 0u) return;\n\
                     uint k_cap = min(pc.top_k, 512u);\n\
                     uint s_base = row * pc.score_stride;\n\
                     uint o_base = row * pc.top_k;\n\
                     for (uint i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;\n\
                     if (tid < 16u) s_meta[tid] = 0u;\n\
                     memoryBarrierShared(); barrier();\n\
                     uint local_valid = 0u;\n\
                     for (uint i = tid; i < pc.len; i += 256u) {{\n\
                         float v = scores[s_base + i];\n\
                         if (!isnan(v) && !isinf(v)) {{\n\
                             local_valid += 1u;\n\
                             uint key = vk_float_to_ordered_u32(v);\n\
                             atomicAdd(s_hist[key >> 21u], 1u);\n\
                         }}\n\
                     }}\n\
                     s_tie_cnt[tid] = local_valid;\n\
                     memoryBarrierShared(); barrier();\n\
                     if (tid == 0u) {{\n\
                         uint tot_v = 0u;\n\
                         for (uint i = 0u; i < 256u; ++i) tot_v += s_tie_cnt[i];\n\
                         s_meta[12] = tot_v;\n\
                     }}\n\
                     memoryBarrierShared(); barrier();\n\
                     uint valid_count = s_meta[12];\n\
                     if (valid_count == 0u) {{\n\
                         for (uint j = tid; j < pc.top_k; j += 256u) topk_out[o_base + j] = -1;\n\
                         return;\n\
                     }}\n\
                     s_cand_id[tid] = 0xffffffffu;\n\
                     s_cand_id[tid + 256u] = 0xffffffffu;\n\
                     memoryBarrierShared(); barrier();\n\
                     uint keep = min(valid_count, k_cap);\n\
                     if (valid_count <= k_cap) {{\n\
                         for (uint i = tid; i < pc.len; i += 256u) {{\n\
                             float v = scores[s_base + i];\n\
                             if (!isnan(v) && !isinf(v)) {{\n\
                                 uint pos = atomicAdd(s_meta[3], 1u);\n\
                                 if (pos < 512u) s_cand_id[pos] = i;\n\
                             }}\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                     }} else {{\n\
                         if (tid == 0u) {{\n\
                             uint cum = 0u, b1 = 0u;\n\
                             for (int b = 2047; b >= 0; --b) {{\n\
                                 uint c = s_hist[b];\n\
                                 if (cum + c >= k_cap) {{ b1 = uint(b); break; }}\n\
                                 cum += c;\n\
                             }}\n\
                             s_meta[0] = b1;\n\
                             s_meta[1] = cum;\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                         uint b1 = s_meta[0];\n\
                         for (uint i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;\n\
                         memoryBarrierShared(); barrier();\n\
                         for (uint i = tid; i < pc.len; i += 256u) {{\n\
                             float v = scores[s_base + i];\n\
                             if (!isnan(v) && !isinf(v)) {{\n\
                                 uint key = vk_float_to_ordered_u32(v);\n\
                                 if ((key >> 21u) == b1) atomicAdd(s_hist[(key >> 10u) & 2047u], 1u);\n\
                             }}\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                         if (tid == 0u) {{\n\
                             uint cum = s_meta[1], b2 = 0u;\n\
                             for (int b = 2047; b >= 0; --b) {{\n\
                                 uint c = s_hist[b];\n\
                                 if (cum + c >= k_cap) {{ b2 = uint(b); break; }}\n\
                                 cum += c;\n\
                             }}\n\
                             s_meta[5] = (b1 << 11u) | b2;\n\
                             s_meta[6] = cum;\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                         uint p2 = s_meta[5];\n\
                         for (uint i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;\n\
                         memoryBarrierShared(); barrier();\n\
                         for (uint i = tid; i < pc.len; i += 256u) {{\n\
                             float v = scores[s_base + i];\n\
                             if (!isnan(v) && !isinf(v)) {{\n\
                                 uint key = vk_float_to_ordered_u32(v);\n\
                                 if ((key >> 10u) == p2) atomicAdd(s_hist[key & 1023u], 1u);\n\
                             }}\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                         if (tid == 0u) {{\n\
                             uint cum = s_meta[6], b3 = 0u;\n\
                             for (int b = 1023; b >= 0; --b) {{\n\
                                 uint c = s_hist[b];\n\
                                 if (cum + c >= k_cap) {{ b3 = uint(b); break; }}\n\
                                 cum += c;\n\
                             }}\n\
                             s_meta[8] = (p2 << 10u) | b3;\n\
                             s_meta[9] = cum;\n\
                             s_meta[3] = 0u;\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                         uint kth_key = s_meta[8];\n\
                         uint strict_above = s_meta[9];\n\
                         uint tie_need = k_cap - strict_above;\n\
                         uint chunk = (pc.len + 255u) >> 8u;\n\
                         uint lo = tid * chunk;\n\
                         uint hi = min(pc.len, lo + chunk);\n\
                         uint local_ties = 0u;\n\
                         for (uint i = lo; i < hi; ++i) {{\n\
                             float v = scores[s_base + i];\n\
                             if (!isnan(v) && !isinf(v)) {{\n\
                                 uint key = vk_float_to_ordered_u32(v);\n\
                                 if (key > kth_key) {{\n\
                                     uint pos = atomicAdd(s_meta[3], 1u);\n\
                                     if (pos < strict_above) s_cand_id[pos] = i;\n\
                                 }} else if (key == kth_key) {{\n\
                                     local_ties += 1u;\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         s_tie_cnt[tid] = local_ties;\n\
                         memoryBarrierShared(); barrier();\n\
                         if (tid == 0u) {{\n\
                             uint pref = 0u;\n\
                             for (uint i = 0u; i < 256u; ++i) {{\n\
                                 uint c = s_tie_cnt[i];\n\
                                 s_tie_cnt[i] = pref;\n\
                                 pref += c;\n\
                             }}\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                         uint tie_off = s_tie_cnt[tid];\n\
                         if (local_ties > 0u && tie_off < tie_need) {{\n\
                             for (uint i = lo; i < hi && tie_off < tie_need; ++i) {{\n\
                                 float v = scores[s_base + i];\n\
                                 if (!isnan(v) && !isinf(v) && vk_float_to_ordered_u32(v) == kth_key) {{\n\
                                     s_cand_id[strict_above + tie_off] = i;\n\
                                     tie_off += 1u;\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
                     for (uint ks = 2u; ks <= 512u; ks <<= 1u) {{\n\
                         for (uint js = ks >> 1u; js > 0u; js >>= 1u) {{\n\
                             for (uint idx = tid; idx < 512u; idx += 256u) {{\n\
                                 uint ixj = idx ^ js;\n\
                                 if (ixj > idx) {{\n\
                                     uint a = s_cand_id[idx];\n\
                                     uint b = s_cand_id[ixj];\n\
                                     bool asc = ((idx & ks) == 0u);\n\
                                     if ((asc && a > b) || (!asc && a < b)) {{\n\
                                         s_cand_id[idx] = b;\n\
                                         s_cand_id[ixj] = a;\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                             memoryBarrierShared(); barrier();\n\
                         }}\n\
                     }}\n\
                     for (uint j = tid; j < pc.top_k; j += 256u) {{\n\
                         topk_out[o_base + j] = (j < keep) ? (int(s_cand_id[j]) + pc.index_offset) : -1;\n\
                     }}\n\
                 }}"
            );
        }
        UtilityOp::GemvInt8RowwiseF32 => {
            let _ = writeln!(
                out,
                "shared float s_red[4][128];\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint grp = tid >> 5u;\n\
                     uint lane = tid & 31u;\n\
                     uint out_n = gl_WorkGroupID.x * 4u + grp;\n\
                     uint t_base = gl_WorkGroupID.y * 4u;\n\
                     if (t_base >= pc.m) return;\n\
                     uint tc = min(4u, pc.m - t_base);\n\
                     float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;\n\
                     if (out_n < pc.n) {{\n\
                         uint wb = out_n * pc.k;\n\
                         uint x0 = t_base * pc.k;\n\
                         uint x1 = (tc >= 2u) ? (x0 + pc.k) : x0;\n\
                         uint x2 = (tc >= 3u) ? (x1 + pc.k) : x0;\n\
                         uint x3 = (tc >= 4u) ? (x2 + pc.k) : x0;\n\
                         for (uint c = lane; c < pc.k; c += 32u) {{\n\
                             float wf = float(int(w_q[wb + c]));\n\
                             acc0 = fma(wf, bf16_to_f32(x[x0 + c]), acc0);\n\
                             if (tc >= 2u) acc1 = fma(wf, bf16_to_f32(x[x1 + c]), acc1);\n\
                             if (tc >= 3u) acc2 = fma(wf, bf16_to_f32(x[x2 + c]), acc2);\n\
                             if (tc >= 4u) acc3 = fma(wf, bf16_to_f32(x[x3 + c]), acc3);\n\
                         }}\n\
                     }}\n\
                     s_red[0][tid] = acc0;\n\
                     s_red[1][tid] = acc1;\n\
                     s_red[2][tid] = acc2;\n\
                     s_red[3][tid] = acc3;\n\
                     memoryBarrierShared(); barrier();\n\
                     if (lane == 0u && out_n < pc.n) {{\n\
                         float r0 = 0.0, r1 = 0.0, r2 = 0.0, r3 = 0.0;\n\
                         uint base_t = grp * 32u;\n\
                         for (uint i = 0u; i < 32u; ++i) {{\n\
                             r0 += s_red[0][base_t + i];\n\
                             r1 += s_red[1][base_t + i];\n\
                             r2 += s_red[2][base_t + i];\n\
                             r3 += s_red[3][base_t + i];\n\
                         }}\n\
                         float sc = w_scale[out_n] * pc.out_mul;\n\
                         r0 *= sc; r1 *= sc; r2 *= sc; r3 *= sc;\n\
                         if (pc.softcap > 0.0) {{\n\
                             float inv_sc = 1.0 / pc.softcap;\n\
                             r0 = pc.softcap * tanh(r0 * inv_sc);\n\
                             r1 = pc.softcap * tanh(r1 * inv_sc);\n\
                             r2 = pc.softcap * tanh(r2 * inv_sc);\n\
                             r3 = pc.softcap * tanh(r3 * inv_sc);\n\
                         }}\n\
                         y[t_base * pc.n + out_n] = r0;\n\
                         if (tc >= 2u) y[(t_base + 1u) * pc.n + out_n] = r1;\n\
                         if (tc >= 3u) y[(t_base + 2u) * pc.n + out_n] = r2;\n\
                         if (tc >= 4u) y[(t_base + 3u) * pc.n + out_n] = r3;\n\
                     }}\n\
                 }}"
            );
        }
        UtilityOp::QuantNvfp4ToAbsvq4d256 => {
            let _ = writeln!(
                out,
                "shared float s_rot[4][256];\n\
                 shared vec4 s_cb[256];\n\
                 shared float s_hn2[256];\n\
                 shared float s_num[128];\n\
                 shared float s_den[128];\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint grp = tid >> 5u;\n\
                     uint lane = tid & 31u;\n\
                     for (uint i = tid; i < 256u; i += 128u) {{\n\
                         vec4 cf = vec4(float(uint(cb_u8[i * 4u])), float(uint(cb_u8[i * 4u + 1u])), float(uint(cb_u8[i * 4u + 2u])), float(uint(cb_u8[i * 4u + 3u])));\n\
                         s_cb[i] = cf;\n\
                         s_hn2[i] = 0.5 * dot(cf, cf);\n\
                     }}\n\
                     memoryBarrierShared(); barrier();\n\
                     uint n_chunks_row = pc.k >> 8u;\n\
                     uint total_chunks = pc.rows * n_chunks_row;\n\
                     uint chunk_id = gl_WorkGroupID.x * 4u + grp;\n\
                     bool active_c = (chunk_id < total_chunks && n_chunks_row > 0u);\n\
                     uint row = active_c ? (chunk_id / n_chunks_row) : 0u;\n\
                     uint ch = active_c ? (chunk_id % n_chunks_row) : 0u;\n\
                     uint c0 = (ch << 8u) + (lane << 3u);\n\
                     if (active_c) {{\n\
                         uint exp_idx = (pc.rows_per_expert > 0u) ? (row / pc.rows_per_expert) : 0u;\n\
                         float nv_sc = e4m3_to_f32(uint(w_s[row * (pc.k >> 4u) + (c0 >> 4u)])) * gs2_per_expert[exp_idx];\n\
                         uint qb = row * (pc.k >> 1u) + (c0 >> 1u);\n\
                         for (uint j = 0u; j < 4u; ++j) {{\n\
                             uint b = uint(w_q[qb + j]);\n\
                             s_rot[grp][lane * 8u + 2u * j] = E2M1_LUT[b & 0xFu] * nv_sc;\n\
                             s_rot[grp][lane * 8u + 2u * j + 1u] = E2M1_LUT[(b >> 4u) & 0xFu] * nv_sc;\n\
                         }}\n\
                     }}\n\
                     memoryBarrierShared(); barrier();\n\
                     for (uint st = 1u; st < 256u; st <<= 1u) {{\n\
                         if (active_c) {{\n\
                             for (uint p = lane; p < 128u; p += 32u) {{\n\
                                 uint g = p / st; uint off = p - g * st;\n\
                                 uint i0 = g * (st << 1u) + off; uint i1 = i0 + st;\n\
                                 float a = s_rot[grp][i0], b = s_rot[grp][i1];\n\
                                 s_rot[grp][i0] = a + b; s_rot[grp][i1] = a - b;\n\
                             }}\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
                     float v[8]; uint sgn = 0u;\n\
                     if (active_c) {{\n\
                         for (uint j = 0u; j < 8u; ++j) {{\n\
                             float val = s_rot[grp][lane * 8u + j] * 0.0625;\n\
                             if (val < 0.0) sgn |= (1u << j);\n\
                             v[j] = abs(val);\n\
                         }}\n\
                     }} else {{ for (uint j = 0u; j < 8u; ++j) v[j] = 0.0; }}\n\
                     vec4 av0 = vec4(v[0], v[1], v[2], v[3]);\n\
                     vec4 av1 = vec4(v[4], v[5], v[6], v[7]);\n\
                     uint group_lanes = 1u << (pc.group_shift - 3u);\n\
                     uint g_base = (lane & ~(group_lanes - 1u)) + grp * 32u;\n\
                     s_num[tid] = dot(av0, av0) + dot(av1, av1);\n\
                     memoryBarrierShared(); barrier();\n\
                     float g_ss = 0.0;\n\
                     for (uint i = 0u; i < group_lanes; ++i) g_ss += s_num[g_base + i];\n\
                     float rms = max(sqrt(g_ss / float(1u << pc.group_shift)), 1e-8);\n\
                     const float kGrid9[9] = float[9](0.82, 0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.13, 1.20);\n\
                     uint best_i0 = 0u, best_i1 = 0u;\n\
                     uint16_t best_sh = uint16_t(packHalf2x16(vec2(rms, 0.0)) & 0xFFFFu);\n\
                     float best_err = 3.402823466e38;\n\
                     for (int gi = 0; gi < 9; ++gi) {{\n\
                         float s = rms * kGrid9[gi];\n\
                         uint ci0 = 0u, ci1 = 0u;\n\
                         for (int cd = 0; cd < 2; ++cd) {{\n\
                             float inv_s64 = (s > 1e-12) ? (64.0 / s) : 0.0;\n\
                             vec4 uv0 = av0 * inv_s64, uv1 = av1 * inv_s64;\n\
                             float bs0 = -3.402823466e38, bs1 = -3.402823466e38;\n\
                             uint bi0 = 0u, bi1 = 0u;\n\
                             if (active_c) {{\n\
                                 for (uint idx = 0u; idx < 256u; ++idx) {{\n\
                                     vec4 cf = s_cb[idx]; float hn = s_hn2[idx];\n\
                                     float sc0 = dot(uv0, cf) - hn;\n\
                                     if (sc0 > bs0) {{ bs0 = sc0; bi0 = idx; }}\n\
                                     float sc1 = dot(uv1, cf) - hn;\n\
                                     if (sc1 > bs1) {{ bs1 = sc1; bi1 = idx; }}\n\
                                 }}\n\
                             }}\n\
                             ci0 = bi0; ci1 = bi1;\n\
                             vec4 q0v = s_cb[ci0], q1v = s_cb[ci1];\n\
                             s_num[tid] = dot(av0, q0v) + dot(av1, q1v);\n\
                             s_den[tid] = dot(q0v, q0v) + dot(q1v, q1v);\n\
                             memoryBarrierShared(); barrier();\n\
                             float num = 0.0, den = 0.0;\n\
                             for (uint i = 0u; i < group_lanes; ++i) {{ num += s_num[g_base + i]; den += s_den[g_base + i]; }}\n\
                             float opt_s = (den > 1e-12) ? ((num / den) * 64.0) : rms;\n\
                             s = unpackHalf2x16(packHalf2x16(vec2(opt_s, 0.0)) & 0xFFFFu).x;\n\
                             memoryBarrierShared(); barrier();\n\
                         }}\n\
                         float s64 = s * 0.015625;\n\
                         vec4 d0 = av0 - s_cb[ci0] * s64;\n\
                         vec4 d1 = av1 - s_cb[ci1] * s64;\n\
                         s_num[tid] = dot(d0, d0) + dot(d1, d1);\n\
                         memoryBarrierShared(); barrier();\n\
                         float err = 0.0;\n\
                         for (uint i = 0u; i < group_lanes; ++i) err += s_num[g_base + i];\n\
                         if (err < best_err) {{ best_err = err; best_sh = uint16_t(packHalf2x16(vec2(s, 0.0)) & 0xFFFFu); best_i0 = ci0; best_i1 = ci1; }}\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
                     if (active_c) {{\n\
                         uint dst_off = chunk_id * 96u;\n\
                         codes_out[dst_off + lane * 2u] = uint8_t(best_i0);\n\
                         codes_out[dst_off + lane * 2u + 1u] = uint8_t(best_i1);\n\
                         codes_out[dst_off + 64u + lane] = uint8_t(sgn);\n\
                         if ((lane & (group_lanes - 1u)) == 0u) {{\n\
                             scales_out[row * (pc.k >> pc.group_shift) + (c0 >> pc.group_shift)] = best_sh;\n\
                         }}\n\
                     }}\n\
                 }}"
            );
        }
        UtilityOp::QuantNvfp4ToAbsvq4096 => {
            let _ = writeln!(
                out,
                "shared float s_rot[4][256];\n\
                 shared float s_num[128];\n\
                 shared float s_den[128];\n\
                 shared uint s_idx_pair[128];\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint grp = tid >> 5u;\n\
                     uint lane = tid & 31u;\n\
                     uint n_chunks_row = pc.k >> 8u;\n\
                     uint total_chunks = pc.rows * n_chunks_row;\n\
                     uint chunk_id = gl_WorkGroupID.x * 4u + grp;\n\
                     bool active_c = (chunk_id < total_chunks && n_chunks_row > 0u);\n\
                     uint row = active_c ? (chunk_id / n_chunks_row) : 0u;\n\
                     uint ch = active_c ? (chunk_id % n_chunks_row) : 0u;\n\
                     uint c0 = (ch << 8u) + (lane << 3u);\n\
                     if (active_c) {{\n\
                         uint exp_idx = (pc.rows_per_expert > 0u) ? (row / pc.rows_per_expert) : 0u;\n\
                         float nv_sc = e4m3_to_f32(uint(w_s[row * (pc.k >> 4u) + (c0 >> 4u)])) * gs2_per_expert[exp_idx];\n\
                         uint qb = row * (pc.k >> 1u) + (c0 >> 1u);\n\
                         for (uint j = 0u; j < 4u; ++j) {{\n\
                             uint b = uint(w_q[qb + j]);\n\
                             s_rot[grp][lane * 8u + 2u * j] = E2M1_LUT[b & 0xFu] * nv_sc;\n\
                             s_rot[grp][lane * 8u + 2u * j + 1u] = E2M1_LUT[(b >> 4u) & 0xFu] * nv_sc;\n\
                         }}\n\
                     }}\n\
                     memoryBarrierShared(); barrier();\n\
                     for (uint st = 1u; st < 256u; st <<= 1u) {{\n\
                         if (active_c) {{\n\
                             for (uint p = lane; p < 128u; p += 32u) {{\n\
                                 uint g = p / st; uint off = p - g * st;\n\
                                 uint i0 = g * (st << 1u) + off; uint i1 = i0 + st;\n\
                                 float a = s_rot[grp][i0], b = s_rot[grp][i1];\n\
                                 s_rot[grp][i0] = a + b; s_rot[grp][i1] = a - b;\n\
                             }}\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
                     float v[8]; uint sgn = 0u;\n\
                     if (active_c) {{\n\
                         for (uint j = 0u; j < 8u; ++j) {{\n\
                             float val = s_rot[grp][lane * 8u + j] * 0.0625;\n\
                             if (val < 0.0) sgn |= (1u << j);\n\
                             v[j] = abs(val);\n\
                         }}\n\
                     }} else {{ for (uint j = 0u; j < 8u; ++j) v[j] = 0.0; }}\n\
                     vec4 av0 = vec4(v[0], v[1], v[2], v[3]);\n\
                     vec4 av1 = vec4(v[4], v[5], v[6], v[7]);\n\
                     uint group_lanes = 1u << (pc.group_shift - 3u);\n\
                     uint g_base = (lane & ~(group_lanes - 1u)) + grp * 32u;\n\
                     s_num[tid] = dot(av0, av0) + dot(av1, av1);\n\
                     memoryBarrierShared(); barrier();\n\
                     float g_ss = 0.0;\n\
                     for (uint i = 0u; i < group_lanes; ++i) g_ss += s_num[g_base + i];\n\
                     float rms = max(sqrt(g_ss / float(1u << pc.group_shift)), 1e-8);\n\
                     const float kGrid9[9] = float[9](0.82, 0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.13, 1.20);\n\
                     uint best_idx = 0u;\n\
                     uint16_t best_sh = uint16_t(packHalf2x16(vec2(rms, 0.0)) & 0xFFFFu);\n\
                     float best_err = 3.402823466e38;\n\
                     for (int gi = 0; gi < 9; ++gi) {{\n\
                         float s = rms * kGrid9[gi];\n\
                         uint ci = 0u;\n\
                         for (int cd = 0; cd < 2; ++cd) {{\n\
                             float inv_s64 = (s > 1e-12) ? (64.0 / s) : 0.0;\n\
                             vec4 uv0 = av0 * inv_s64, uv1 = av1 * inv_s64;\n\
                             float bs = -3.402823466e38;\n\
                             uint bi = 0u;\n\
                             if (active_c) {{\n\
                                 for (uint idx = 0u; idx < 4096u; ++idx) {{\n\
                                     uint b0 = idx * 8u;\n\
                                     vec4 c0v = vec4(float(uint(cb_u8[b0])), float(uint(cb_u8[b0 + 1u])), float(uint(cb_u8[b0 + 2u])), float(uint(cb_u8[b0 + 3u])));\n\
                                     vec4 c1v = vec4(float(uint(cb_u8[b0 + 4u])), float(uint(cb_u8[b0 + 5u])), float(uint(cb_u8[b0 + 6u])), float(uint(cb_u8[b0 + 7u])));\n\
                                     float sc = dot(uv0, c0v) + dot(uv1, c1v) - 0.5 * (dot(c0v, c0v) + dot(c1v, c1v));\n\
                                     if (sc > bs) {{ bs = sc; bi = idx; }}\n\
                                 }}\n\
                             }}\n\
                             ci = bi;\n\
                             uint cb_b = ci * 8u;\n\
                             vec4 q0v = vec4(float(uint(cb_u8[cb_b])), float(uint(cb_u8[cb_b + 1u])), float(uint(cb_u8[cb_b + 2u])), float(uint(cb_u8[cb_b + 3u])));\n\
                             vec4 q1v = vec4(float(uint(cb_u8[cb_b + 4u])), float(uint(cb_u8[cb_b + 5u])), float(uint(cb_u8[cb_b + 6u])), float(uint(cb_u8[cb_b + 7u])));\n\
                             s_num[tid] = dot(av0, q0v) + dot(av1, q1v);\n\
                             s_den[tid] = dot(q0v, q0v) + dot(q1v, q1v);\n\
                             memoryBarrierShared(); barrier();\n\
                             float num = 0.0, den = 0.0;\n\
                             for (uint i = 0u; i < group_lanes; ++i) {{ num += s_num[g_base + i]; den += s_den[g_base + i]; }}\n\
                             float opt_s = (den > 1e-12) ? ((num / den) * 64.0) : rms;\n\
                             s = unpackHalf2x16(packHalf2x16(vec2(opt_s, 0.0)) & 0xFFFFu).x;\n\
                             memoryBarrierShared(); barrier();\n\
                         }}\n\
                         float s64 = s * 0.015625;\n\
                         uint cb_b = ci * 8u;\n\
                         vec4 q0v = vec4(float(uint(cb_u8[cb_b])), float(uint(cb_u8[cb_b + 1u])), float(uint(cb_u8[cb_b + 2u])), float(uint(cb_u8[cb_b + 3u])));\n\
                         vec4 q1v = vec4(float(uint(cb_u8[cb_b + 4u])), float(uint(cb_u8[cb_b + 5u])), float(uint(cb_u8[cb_b + 6u])), float(uint(cb_u8[cb_b + 7u])));\n\
                         vec4 d0 = av0 - q0v * s64;\n\
                         vec4 d1 = av1 - q1v * s64;\n\
                         s_num[tid] = dot(d0, d0) + dot(d1, d1);\n\
                         memoryBarrierShared(); barrier();\n\
                         float err = 0.0;\n\
                         for (uint i = 0u; i < group_lanes; ++i) err += s_num[g_base + i];\n\
                         if (err < best_err) {{ best_err = err; best_sh = uint16_t(packHalf2x16(vec2(s, 0.0)) & 0xFFFFu); best_idx = ci; }}\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
                     s_idx_pair[tid] = best_idx;\n\
                     memoryBarrierShared(); barrier();\n\
                     if (active_c) {{\n\
                         uint dst_off = chunk_id * 80u;\n\
                         if ((lane & 1u) == 0u) {{\n\
                             uint partner_b = s_idx_pair[tid + 1u];\n\
                             uint po = (lane >> 1u) * 3u;\n\
                             codes_out[dst_off + po] = uint8_t(best_idx & 0xFFu);\n\
                             codes_out[dst_off + po + 1u] = uint8_t(((best_idx >> 8u) & 0xFu) | ((partner_b & 0xFu) << 4u));\n\
                             codes_out[dst_off + po + 2u] = uint8_t((partner_b >> 4u) & 0xFFu);\n\
                         }}\n\
                         codes_out[dst_off + 48u + lane] = uint8_t(sgn);\n\
                         if ((lane & (group_lanes - 1u)) == 0u) {{\n\
                             scales_out[row * (pc.k >> pc.group_shift) + (c0 >> pc.group_shift)] = best_sh;\n\
                         }}\n\
                     }}\n\
                 }}"
            );
        }
        UtilityOp::QuantNvfp4ToAbsvq8d256 | UtilityOp::QuantNvfp4ToAbsvq8d16 => {
            let is_256 = matches!(spec.op, UtilityOp::QuantNvfp4ToAbsvq8d256);
            let cb_k: u32 = if is_256 { 256 } else { 16 };
            let pack_code = if is_256 {
                "                     if (active_c) {\n\
                         uint dst_off = chunk_id * 64u;\n\
                         codes_out[dst_off + lane * 2u] = uint8_t(best_idx & 0xFFu);\n\
                         codes_out[dst_off + lane * 2u + 1u] = uint8_t(sgn);\n\
                         if ((lane & (group_lanes - 1u)) == 0u) {\n\
                             scales_out[row * (pc.k >> pc.group_shift) + (c0 >> pc.group_shift)] = best_sh;\n\
                         }\n\
                     }\n"
            } else {
                "                     s_idx_pair[tid] = best_idx;\n\
                     memoryBarrierShared(); barrier();\n\
                     if (active_c) {\n\
                         uint dst_off = chunk_id * 48u;\n\
                         if ((lane & 1u) == 0u) {\n\
                             uint partner_b = s_idx_pair[tid + 1u];\n\
                             codes_out[dst_off + (lane >> 1u)] = uint8_t((best_idx & 0xFu) | ((partner_b & 0xFu) << 4u));\n\
                         }\n\
                         codes_out[dst_off + 16u + lane] = uint8_t(sgn);\n\
                         if ((lane & (group_lanes - 1u)) == 0u) {\n\
                             scales_out[row * (pc.k >> pc.group_shift) + (c0 >> pc.group_shift)] = best_sh;\n\
                         }\n\
                     }\n"
            };
            let _ = writeln!(
                out,
                "shared float s_rot[4][256];\n\
                 shared vec4 s_cb0[{cb_k}];\n\
                 shared vec4 s_cb1[{cb_k}];\n\
                 shared float s_hn2[{cb_k}];\n\
                 shared float s_num[128];\n\
                 shared float s_den[128];\n\
                 shared uint s_idx_pair[128];\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint grp = tid >> 5u;\n\
                     uint lane = tid & 31u;\n\
                     for (uint i = tid; i < {cb_k}u; i += 128u) {{\n\
                         uint b0 = i * 8u;\n\
                         vec4 c0f = vec4(float(uint(cb_u8[b0])), float(uint(cb_u8[b0 + 1u])), float(uint(cb_u8[b0 + 2u])), float(uint(cb_u8[b0 + 3u])));\n\
                         vec4 c1f = vec4(float(uint(cb_u8[b0 + 4u])), float(uint(cb_u8[b0 + 5u])), float(uint(cb_u8[b0 + 6u])), float(uint(cb_u8[b0 + 7u])));\n\
                         s_cb0[i] = c0f;\n\
                         s_cb1[i] = c1f;\n\
                         s_hn2[i] = 0.5 * (dot(c0f, c0f) + dot(c1f, c1f));\n\
                     }}\n\
                     memoryBarrierShared(); barrier();\n\
                     uint n_chunks_row = pc.k >> 8u;\n\
                     uint total_chunks = pc.rows * n_chunks_row;\n\
                     uint chunk_id = gl_WorkGroupID.x * 4u + grp;\n\
                     bool active_c = (chunk_id < total_chunks && n_chunks_row > 0u);\n\
                     uint row = active_c ? (chunk_id / n_chunks_row) : 0u;\n\
                     uint ch = active_c ? (chunk_id % n_chunks_row) : 0u;\n\
                     uint c0 = (ch << 8u) + (lane << 3u);\n\
                     if (active_c) {{\n\
                         uint exp_idx = (pc.rows_per_expert > 0u) ? (row / pc.rows_per_expert) : 0u;\n\
                         float nv_sc = e4m3_to_f32(uint(w_s[row * (pc.k >> 4u) + (c0 >> 4u)])) * gs2_per_expert[exp_idx];\n\
                         uint qb = row * (pc.k >> 1u) + (c0 >> 1u);\n\
                         for (uint j = 0u; j < 4u; ++j) {{\n\
                             uint b = uint(w_q[qb + j]);\n\
                             s_rot[grp][lane * 8u + 2u * j] = E2M1_LUT[b & 0xFu] * nv_sc;\n\
                             s_rot[grp][lane * 8u + 2u * j + 1u] = E2M1_LUT[(b >> 4u) & 0xFu] * nv_sc;\n\
                         }}\n\
                     }}\n\
                     memoryBarrierShared(); barrier();\n\
                     for (uint st = 1u; st < 256u; st <<= 1u) {{\n\
                         if (active_c) {{\n\
                             for (uint p = lane; p < 128u; p += 32u) {{\n\
                                 uint g = p / st; uint off = p - g * st;\n\
                                 uint i0 = g * (st << 1u) + off; uint i1 = i0 + st;\n\
                                 float a = s_rot[grp][i0], b = s_rot[grp][i1];\n\
                                 s_rot[grp][i0] = a + b; s_rot[grp][i1] = a - b;\n\
                             }}\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
                     float v[8]; uint sgn = 0u;\n\
                     if (active_c) {{\n\
                         for (uint j = 0u; j < 8u; ++j) {{\n\
                             float val = s_rot[grp][lane * 8u + j] * 0.0625;\n\
                             if (val < 0.0) sgn |= (1u << j);\n\
                             v[j] = abs(val);\n\
                         }}\n\
                     }} else {{ for (uint j = 0u; j < 8u; ++j) v[j] = 0.0; }}\n\
                     vec4 av0 = vec4(v[0], v[1], v[2], v[3]);\n\
                     vec4 av1 = vec4(v[4], v[5], v[6], v[7]);\n\
                     uint group_lanes = 1u << (pc.group_shift - 3u);\n\
                     uint g_base = (lane & ~(group_lanes - 1u)) + grp * 32u;\n\
                     s_num[tid] = dot(av0, av0) + dot(av1, av1);\n\
                     memoryBarrierShared(); barrier();\n\
                     float g_ss = 0.0;\n\
                     for (uint i = 0u; i < group_lanes; ++i) g_ss += s_num[g_base + i];\n\
                     float rms = max(sqrt(g_ss / float(1u << pc.group_shift)), 1e-8);\n\
                     const float kGrid9[9] = float[9](0.82, 0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.13, 1.20);\n\
                     uint best_idx = 0u;\n\
                     uint16_t best_sh = uint16_t(packHalf2x16(vec2(rms, 0.0)) & 0xFFFFu);\n\
                     float best_err = 3.402823466e38;\n\
                     for (int gi = 0; gi < 9; ++gi) {{\n\
                         float s = rms * kGrid9[gi];\n\
                         uint ci = 0u;\n\
                         for (int cd = 0; cd < 2; ++cd) {{\n\
                             float inv_s64 = (s > 1e-12) ? (64.0 / s) : 0.0;\n\
                             vec4 uv0 = av0 * inv_s64, uv1 = av1 * inv_s64;\n\
                             float bs = -3.402823466e38;\n\
                             uint bi = 0u;\n\
                             if (active_c) {{\n\
                                 for (uint idx = 0u; idx < {cb_k}u; ++idx) {{\n\
                                     float sc = dot(uv0, s_cb0[idx]) + dot(uv1, s_cb1[idx]) - s_hn2[idx];\n\
                                     if (sc > bs) {{ bs = sc; bi = idx; }}\n\
                                 }}\n\
                             }}\n\
                             ci = bi;\n\
                             vec4 q0v = s_cb0[ci], q1v = s_cb1[ci];\n\
                             s_num[tid] = dot(av0, q0v) + dot(av1, q1v);\n\
                             s_den[tid] = dot(q0v, q0v) + dot(q1v, q1v);\n\
                             memoryBarrierShared(); barrier();\n\
                             float num = 0.0, den = 0.0;\n\
                             for (uint i = 0u; i < group_lanes; ++i) {{ num += s_num[g_base + i]; den += s_den[g_base + i]; }}\n\
                             float opt_s = (den > 1e-12) ? ((num / den) * 64.0) : rms;\n\
                             s = unpackHalf2x16(packHalf2x16(vec2(opt_s, 0.0)) & 0xFFFFu).x;\n\
                             memoryBarrierShared(); barrier();\n\
                         }}\n\
                         float s64 = s * 0.015625;\n\
                         vec4 d0 = av0 - s_cb0[ci] * s64;\n\
                         vec4 d1 = av1 - s_cb1[ci] * s64;\n\
                         s_num[tid] = dot(d0, d0) + dot(d1, d1);\n\
                         memoryBarrierShared(); barrier();\n\
                         float err = 0.0;\n\
                         for (uint i = 0u; i < group_lanes; ++i) err += s_num[g_base + i];\n\
                         if (err < best_err) {{ best_err = err; best_sh = uint16_t(packHalf2x16(vec2(s, 0.0)) & 0xFFFFu); best_idx = ci; }}\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
{pack_code}\
                 }}"
            );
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
        // Cooperative load of 128 blocks (2048 elements) of row 0 of `x` into `shared vec4 s_x[4][128]`.
        let emit_m1_load_sx_128 = |out: &mut String, act_enc: QuantEncoding, wg_threads: u32| {
            match act_enc {
                QuantEncoding::Nvfp4 => {
                    let _ = writeln!(
                        out,
                        "        if (tid < 128u && b_base + tid < n_blk) {{\n\
                                     uint b = b_base + tid;\n\
                                     uvec2 xv = x_u8[b];\n\
                                     float xsc = e4m3_fast(uint(x_sc[b])) * x_outer[0];\n\
                                     s_x[0][tid] = unpack_e2m1_x4(xv.x) * xsc;\n\
                                     s_x[1][tid] = unpack_e2m1_x4(xv.x >> 16u) * xsc;\n\
                                     s_x[2][tid] = unpack_e2m1_x4(xv.y) * xsc;\n\
                                     s_x[3][tid] = unpack_e2m1_x4(xv.y >> 16u) * xsc;\n\
                                 }}"
                    );
                }
                QuantEncoding::Fp8E4m3 => {
                    let _ = writeln!(
                        out,
                        "        if (tid < 128u && b_base + tid < n_blk) {{\n\
                                     uint b = b_base + tid;\n\
                                     uvec4 xv = x_fp8[b];\n\
                                     float xsc = x_scale[0];\n\
                                     s_x[0][tid] = fp8x4_from_u32(xv.x) * xsc;\n\
                                     s_x[1][tid] = fp8x4_from_u32(xv.y) * xsc;\n\
                                     s_x[2][tid] = fp8x4_from_u32(xv.z) * xsc;\n\
                                     s_x[3][tid] = fp8x4_from_u32(xv.w) * xsc;\n\
                                 }}"
                    );
                }
                _ => {
                    // Bf16: x[] is uvec4 (8 BF16s = 1/2 block per uvec4); 128 blocks = 256 uvec4s.
                    if wg_threads == 128 {
                        let _ = writeln!(
                            out,
                            "        uint u4_0 = (b_base << 1u) + tid;\n\
                                     if (u4_0 < total_u4) {{\n\
                                         uvec4 xv = x[u4_0];\n\
                                         uint bl = tid >> 1u;\n\
                                         uint q0 = (tid & 1u) << 1u;\n\
                                         s_x[q0][bl] = bf16x4_from_uvec2(xv.xy);\n\
                                         s_x[q0 + 1u][bl] = bf16x4_from_uvec2(xv.zw);\n\
                                     }}\n\
                                     uint u4_1 = u4_0 + 128u;\n\
                                     if (u4_1 < total_u4) {{\n\
                                         uvec4 xv = x[u4_1];\n\
                                         uint bl = (tid >> 1u) + 64u;\n\
                                         uint q0 = (tid & 1u) << 1u;\n\
                                         s_x[q0][bl] = bf16x4_from_uvec2(xv.xy);\n\
                                         s_x[q0 + 1u][bl] = bf16x4_from_uvec2(xv.zw);\n\
                                     }}"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "        uint u4_idx = (b_base << 1u) + tid;\n\
                                     if (u4_idx < total_u4) {{\n\
                                         uvec4 xv = x[u4_idx];\n\
                                         uint bl = tid >> 1u;\n\
                                         uint q0 = (tid & 1u) << 1u;\n\
                                         s_x[q0][bl] = bf16x4_from_uvec2(xv.xy);\n\
                                         s_x[q0 + 1u][bl] = bf16x4_from_uvec2(xv.zw);\n\
                                     }}"
                        );
                    }
                }
            }
        };

        if spec.bm <= 1 {
            // M=1 GEMV: local_size_x = 128 -> 8 output rows per workgroup, 16 lanes per row!
            // Coalesced 64-bit uvec2 weight loads (128B/half-warp), 128-bit uvec4 BF16 activation
            // loads into bank-conflict-free shared vec4 s_x[4][128] (8x reuse, half barrier count),
            // 4x K-unrolled ILP, pure-ALU E2M1 decode, and subgroupShuffleXor 16-lane reduction.
            emit_vk_canonical_header_ex(out, &comment, &params, 128, 1, true, nvfp4_vec_buf_type);
            out.push_str(GLSL_NVFP4_VEC_HELPERS);
            let _ = writeln!(out, "shared vec4 s_x[4][128];");
            let _ = writeln!(out, "shared float s_red[128];");
            if spec.output_fusion == OutputFusion::DualSwiGlu {
                let _ = writeln!(out, "shared float s_red2[128];");
            }
            let _ = writeln!(
                out,
                "void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint r_loc = tid >> 4u;\n\
                     uint lane = tid & 15u;\n\
                     uint n_blk = pc.k >> 4u;\n\
                     uint total_u4 = pc.k >> 3u;"
            );
            match spec.output_fusion {
                OutputFusion::Single | OutputFusion::LmHead => {
                    let n_lim = if spec.output_fusion == OutputFusion::LmHead {
                        "pc.vocab"
                    } else {
                        "pc.n"
                    };
                    let store = if spec.output_fusion == OutputFusion::LmHead {
                        "float v = res_sum * pc.gs2 * pc.out_mul;\n\
                         if (pc.softcap > 0.0) v = pc.softcap * tanh(v / pc.softcap);\n\
                         logits[col] = v;"
                    } else if spec.out_enc == QuantEncoding::F32 {
                        "y[col] = res_sum * pc.gs2;"
                    } else {
                        "y[col] = f32_to_bf16(res_sum * pc.gs2);"
                    };
                    let _ = writeln!(
                        out,
                        "    uint col = gl_WorkGroupID.x * 8u + r_loc;\n\
                             uint row_base = col * n_blk;\n\
                             float acc = 0.0;\n\
                             for (uint b_base = 0u; b_base < n_blk; b_base += 128u) {{"
                    );
                    emit_m1_load_sx_128(out, spec.act_enc, 128);
                    let _ = writeln!(
                        out,
                        "        memoryBarrierShared(); barrier();\n\
                                 if (col < {n_lim}) {{\n\
                                     if (b_base + 128u <= n_blk) {{\n\
                                         for (uint st = 0u; st < 128u; st += 64u) {{\n\
                                             uint rb = row_base + b_base + st + lane;\n\
                                             uvec2 w0 = w_u8[rb];\n\
                                             uvec2 w1 = w_u8[rb + 16u];\n\
                                             uvec2 w2 = w_u8[rb + 32u];\n\
                                             uvec2 w3 = w_u8[rb + 48u];\n\
                                             float sc0 = e4m3_fast(uint(sc_u8[rb]));\n\
                                             float sc1 = e4m3_fast(uint(sc_u8[rb + 16u]));\n\
                                             float sc2 = e4m3_fast(uint(sc_u8[rb + 32u]));\n\
                                             float sc3 = e4m3_fast(uint(sc_u8[rb + 48u]));\n\
                                             uint bl0 = st + lane;\n\
                                             acc = fma(sc0, dot16_nvfp4(w0, s_x[0][bl0], s_x[1][bl0], s_x[2][bl0], s_x[3][bl0]), acc);\n\
                                             uint bl1 = bl0 + 16u;\n\
                                             acc = fma(sc1, dot16_nvfp4(w1, s_x[0][bl1], s_x[1][bl1], s_x[2][bl1], s_x[3][bl1]), acc);\n\
                                             uint bl2 = bl0 + 32u;\n\
                                             acc = fma(sc2, dot16_nvfp4(w2, s_x[0][bl2], s_x[1][bl2], s_x[2][bl2], s_x[3][bl2]), acc);\n\
                                             uint bl3 = bl0 + 48u;\n\
                                             acc = fma(sc3, dot16_nvfp4(w3, s_x[0][bl3], s_x[1][bl3], s_x[2][bl3], s_x[3][bl3]), acc);\n\
                                         }}\n\
                                     }} else {{\n\
                                         for (uint bl = lane; bl < 128u && b_base + bl < n_blk; bl += 16u) {{\n\
                                             uint idx = row_base + b_base + bl;\n\
                                             acc = fma(e4m3_fast(uint(sc_u8[idx])), dot16_nvfp4(w_u8[idx], s_x[0][bl], s_x[1][bl], s_x[2][bl], s_x[3][bl]), acc);\n\
                                         }}\n\
                                     }}\n\
                                 }}\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                             float res_sum;\n\
                             if (gl_SubgroupSize >= 16u) {{\n\
                                 acc += subgroupShuffleXor(acc, 8u);\n\
                                 acc += subgroupShuffleXor(acc, 4u);\n\
                                 acc += subgroupShuffleXor(acc, 2u);\n\
                                 acc += subgroupShuffleXor(acc, 1u);\n\
                                 res_sum = acc;\n\
                             }} else {{\n\
                                 s_red[tid] = acc;\n\
                                 memoryBarrierShared(); barrier();\n\
                                 if (lane < 8u) s_red[tid] += s_red[tid + 8u]; memoryBarrierShared(); barrier();\n\
                                 if (lane < 4u) s_red[tid] += s_red[tid + 4u]; memoryBarrierShared(); barrier();\n\
                                 if (lane < 2u) s_red[tid] += s_red[tid + 2u]; memoryBarrierShared(); barrier();\n\
                                 res_sum = s_red[r_loc * 16u] + s_red[r_loc * 16u + 1u];\n\
                             }}\n\
                             if (lane == 0u && col < {n_lim}) {{\n\
                                 {store}\n\
                             }}"
                    );
                }
                OutputFusion::DualSwiGlu => {
                    let _ = writeln!(
                        out,
                        "    uint col = gl_WorkGroupID.x * 8u + r_loc;\n\
                             uint row_base = col * n_blk;\n\
                             float ag = 0.0, au = 0.0;\n\
                             for (uint b_base = 0u; b_base < n_blk; b_base += 128u) {{"
                    );
                    emit_m1_load_sx_128(out, spec.act_enc, 128);
                    let _ = writeln!(
                        out,
                        "        memoryBarrierShared(); barrier();\n\
                                 if (col < pc.n) {{\n\
                                     if (b_base + 128u <= n_blk) {{\n\
                                         for (uint st = 0u; st < 128u; st += 32u) {{\n\
                                             uint bl0 = st + lane;\n\
                                             uint bl1 = bl0 + 16u;\n\
                                             uint i0 = row_base + b_base + bl0;\n\
                                             uint i1 = i0 + 16u;\n\
                                             uvec2 wg0 = w_gate[i0]; uvec2 wu0 = w_up[i0];\n\
                                             uvec2 wg1 = w_gate[i1]; uvec2 wu1 = w_up[i1];\n\
                                             float scg0 = e4m3_fast(uint(sc_gate[i0]));\n\
                                             float scu0 = e4m3_fast(uint(sc_up[i0]));\n\
                                             float scg1 = e4m3_fast(uint(sc_gate[i1]));\n\
                                             float scu1 = e4m3_fast(uint(sc_up[i1]));\n\
                                             vec4 x0 = s_x[0][bl0], x1 = s_x[1][bl0], x2 = s_x[2][bl0], x3 = s_x[3][bl0];\n\
                                             ag = fma(scg0, dot16_nvfp4(wg0, x0, x1, x2, x3), ag);\n\
                                             au = fma(scu0, dot16_nvfp4(wu0, x0, x1, x2, x3), au);\n\
                                             vec4 y0 = s_x[0][bl1], y1 = s_x[1][bl1], y2 = s_x[2][bl1], y3 = s_x[3][bl1];\n\
                                             ag = fma(scg1, dot16_nvfp4(wg1, y0, y1, y2, y3), ag);\n\
                                             au = fma(scu1, dot16_nvfp4(wu1, y0, y1, y2, y3), au);\n\
                                         }}\n\
                                     }} else {{\n\
                                         for (uint bl = lane; bl < 128u && b_base + bl < n_blk; bl += 16u) {{\n\
                                             uint idx = row_base + b_base + bl;\n\
                                             vec4 x0 = s_x[0][bl], x1 = s_x[1][bl], x2 = s_x[2][bl], x3 = s_x[3][bl];\n\
                                             ag = fma(e4m3_fast(uint(sc_gate[idx])), dot16_nvfp4(w_gate[idx], x0, x1, x2, x3), ag);\n\
                                             au = fma(e4m3_fast(uint(sc_up[idx])), dot16_nvfp4(w_up[idx], x0, x1, x2, x3), au);\n\
                                         }}\n\
                                     }}\n\
                                 }}\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                             float res_g, res_u;\n\
                             if (gl_SubgroupSize >= 16u) {{\n\
                                 ag += subgroupShuffleXor(ag, 8u); au += subgroupShuffleXor(au, 8u);\n\
                                 ag += subgroupShuffleXor(ag, 4u); au += subgroupShuffleXor(au, 4u);\n\
                                 ag += subgroupShuffleXor(ag, 2u); au += subgroupShuffleXor(au, 2u);\n\
                                 ag += subgroupShuffleXor(ag, 1u); au += subgroupShuffleXor(au, 1u);\n\
                                 res_g = ag; res_u = au;\n\
                             }} else {{\n\
                                 s_red[tid] = ag; s_red2[tid] = au;\n\
                                 memoryBarrierShared(); barrier();\n\
                                 if (lane < 8u) {{ s_red[tid] += s_red[tid + 8u]; s_red2[tid] += s_red2[tid + 8u]; }} memoryBarrierShared(); barrier();\n\
                                 if (lane < 4u) {{ s_red[tid] += s_red[tid + 4u]; s_red2[tid] += s_red2[tid + 4u]; }} memoryBarrierShared(); barrier();\n\
                                 if (lane < 2u) {{ s_red[tid] += s_red[tid + 2u]; s_red2[tid] += s_red2[tid + 2u]; }} memoryBarrierShared(); barrier();\n\
                                 res_g = s_red[r_loc * 16u] + s_red[r_loc * 16u + 1u];\n\
                                 res_u = s_red2[r_loc * 16u] + s_red2[r_loc * 16u + 1u];\n\
                             }}\n\
                             if (lane == 0u && col < pc.n) {{\n\
                                 y[col] = f32_to_bf16(silu_f32(res_g * pc.gs2_gate) * (res_u * pc.gs2_up));\n\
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
                             uint row_base = col * n_blk;\n\
                             float acc = 0.0;\n\
                             for (uint b_base = 0u; b_base < n_blk; b_base += 128u) {{"
                    );
                    emit_m1_load_sx_128(out, spec.act_enc, 128);
                    let _ = writeln!(
                        out,
                        "        memoryBarrierShared(); barrier();\n\
                                 if (col < seg_n) {{\n\
                                     if (b_base + 128u <= n_blk) {{\n\
                                         for (uint st = 0u; st < 128u; st += 64u) {{\n\
                                             uint rb = row_base + b_base + st + lane;\n\
                                             uvec2 w0, w1, w2, w3;\n\
                                             uint s0, s1, s2, s3;\n\
                                             if (seg == 0u) {{\n\
                                                 w0 = w_q[rb]; w1 = w_q[rb + 16u]; w2 = w_q[rb + 32u]; w3 = w_q[rb + 48u];\n\
                                                 s0 = uint(sc_q[rb]); s1 = uint(sc_q[rb + 16u]); s2 = uint(sc_q[rb + 32u]); s3 = uint(sc_q[rb + 48u]);\n\
                                             }} else if (seg == 1u) {{\n\
                                                 w0 = w_k[rb]; w1 = w_k[rb + 16u]; w2 = w_k[rb + 32u]; w3 = w_k[rb + 48u];\n\
                                                 s0 = uint(sc_k[rb]); s1 = uint(sc_k[rb + 16u]); s2 = uint(sc_k[rb + 32u]); s3 = uint(sc_k[rb + 48u]);\n\
                                             }} else if (seg == 2u) {{\n\
                                                 w0 = w_v[rb]; w1 = w_v[rb + 16u]; w2 = w_v[rb + 32u]; w3 = w_v[rb + 48u];\n\
                                                 s0 = uint(sc_v[rb]); s1 = uint(sc_v[rb + 16u]); s2 = uint(sc_v[rb + 32u]); s3 = uint(sc_v[rb + 48u]);\n\
                                             }} else {{\n\
                                                 w0 = w_g[rb]; w1 = w_g[rb + 16u]; w2 = w_g[rb + 32u]; w3 = w_g[rb + 48u];\n\
                                                 s0 = uint(sc_g[rb]); s1 = uint(sc_g[rb + 16u]); s2 = uint(sc_g[rb + 32u]); s3 = uint(sc_g[rb + 48u]);\n\
                                             }}\n\
                                             uint bl0 = st + lane;\n\
                                             acc = fma(e4m3_fast(s0), dot16_nvfp4(w0, s_x[0][bl0], s_x[1][bl0], s_x[2][bl0], s_x[3][bl0]), acc);\n\
                                             uint bl1 = bl0 + 16u;\n\
                                             acc = fma(e4m3_fast(s1), dot16_nvfp4(w1, s_x[0][bl1], s_x[1][bl1], s_x[2][bl1], s_x[3][bl1]), acc);\n\
                                             uint bl2 = bl0 + 32u;\n\
                                             acc = fma(e4m3_fast(s2), dot16_nvfp4(w2, s_x[0][bl2], s_x[1][bl2], s_x[2][bl2], s_x[3][bl2]), acc);\n\
                                             uint bl3 = bl0 + 48u;\n\
                                             acc = fma(e4m3_fast(s3), dot16_nvfp4(w3, s_x[0][bl3], s_x[1][bl3], s_x[2][bl3], s_x[3][bl3]), acc);\n\
                                         }}\n\
                                     }} else {{\n\
                                         for (uint bl = lane; bl < 128u && b_base + bl < n_blk; bl += 16u) {{\n\
                                             uint idx = row_base + b_base + bl;\n\
                                             uvec2 wv = (seg == 0u) ? w_q[idx] : (seg == 1u) ? w_k[idx] : (seg == 2u) ? w_v[idx] : w_g[idx];\n\
                                             uint sc_raw = (seg == 0u) ? uint(sc_q[idx]) : (seg == 1u) ? uint(sc_k[idx]) : (seg == 2u) ? uint(sc_v[idx]) : uint(sc_g[idx]);\n\
                                             acc = fma(e4m3_fast(sc_raw), dot16_nvfp4(wv, s_x[0][bl], s_x[1][bl], s_x[2][bl], s_x[3][bl]), acc);\n\
                                         }}\n\
                                     }}\n\
                                 }}\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                             float res_sum;\n\
                             if (gl_SubgroupSize >= 16u) {{\n\
                                 acc += subgroupShuffleXor(acc, 8u);\n\
                                 acc += subgroupShuffleXor(acc, 4u);\n\
                                 acc += subgroupShuffleXor(acc, 2u);\n\
                                 acc += subgroupShuffleXor(acc, 1u);\n\
                                 res_sum = acc;\n\
                             }} else {{\n\
                                 s_red[tid] = acc;\n\
                                 memoryBarrierShared(); barrier();\n\
                                 if (lane < 8u) s_red[tid] += s_red[tid + 8u]; memoryBarrierShared(); barrier();\n\
                                 if (lane < 4u) s_red[tid] += s_red[tid + 4u]; memoryBarrierShared(); barrier();\n\
                                 if (lane < 2u) s_red[tid] += s_red[tid + 2u]; memoryBarrierShared(); barrier();\n\
                                 res_sum = s_red[r_loc * 16u] + s_red[r_loc * 16u + 1u];\n\
                             }}\n\
                             if (lane == 0u && col < seg_n) {{\n\
                                 uint16_t val = f32_to_bf16(res_sum * gs);\n\
                                 if (seg == 0u) y_q[col] = val;\n\
                                 else if (seg == 1u) y_k[col] = val;\n\
                                 else if (seg == 2u) y_v[col] = val;\n\
                                 else y_g[col] = val;\n\
                             }}"
                    );
                }
            }
            let _ = writeln!(out, "}}");
            return Some([(spec.n as u32).div_ceil(8).max(1), 1, 1]);
        }

        // Small-M (tile 16x16, local 16x16) or Large-tile Prefill (tile 64x64, local 16x16, 4x4/thread).
        // For Small-M (16x16), includes a full-workgroup cooperative M=1 GEMV fast path
        // (16 rows x 16 coalesced K-lanes = all 256 threads active, 128-block shared s_x[4][128]).
        // For M>1 (both 16x16 and 64x64), uses zero-bank-conflict transposed shared tiles s_a / s_b
        // with coalesced uvec4/uvec2 loads and coalesced stores.
        let is_prefill = spec.bm >= 64;
        let tile_dim = if is_prefill { 64u32 } else { 16u32 };
        let tile_blk = if is_prefill { 2u32 } else { 4u32 }; // BK = 32 (8 vec4s) for 64x64; BK = 64 (16 vec4s) for 16x16
        let k_vecs = tile_blk * 4u32;
        emit_vk_canonical_header_ex(
            out,
            &comment,
            &params,
            16,
            16,
            !is_prefill,
            nvfp4_vec_buf_type,
        );
        out.push_str(GLSL_NVFP4_VEC_HELPERS);
        if !is_prefill {
            let _ = writeln!(out, "shared vec4 s_x[4][128];");
            let _ = writeln!(out, "shared float s_red[256];");
            if spec.output_fusion == OutputFusion::DualSwiGlu {
                let _ = writeln!(out, "shared float s_red2[256];");
            }
        }
        let _ = writeln!(out, "shared vec4 s_a[{k_vecs}][{tile_dim}];");
        let _ = writeln!(out, "shared vec4 s_b[{k_vecs}][{tile_dim}];");
        if spec.output_fusion == OutputFusion::DualSwiGlu {
            let _ = writeln!(out, "shared vec4 s_b2[{k_vecs}][{tile_dim}];");
        }

        let _ = writeln!(
            out,
            "void main() {{\n\
                 uint lx = gl_LocalInvocationID.x;\n\
                 uint ly = gl_LocalInvocationID.y;\n\
                 uint tid = ly * 16u + lx;\n\
                 uint n_blk = pc.k >> 4u;\n\
                 uint total_u4 = pc.k >> 3u;"
        );

        // Segment selection for MultiConcat (CTA-uniform across both M=1 and M>1 paths).
        if spec.output_fusion == OutputFusion::MultiConcat {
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
                     uint wg_c0 = loc_bx * {tile_dim}u;"
            );
        } else {
            let _ = writeln!(out, "    uint wg_c0 = gl_WorkGroupID.x * {tile_dim}u;");
        }

        let n_lim = match spec.output_fusion {
            OutputFusion::LmHead => "pc.vocab",
            OutputFusion::MultiConcat => "seg_n",
            OutputFusion::Single | OutputFusion::DualSwiGlu => "pc.n",
        };

        // Cooperative M=1 fast path for all 16x16 small-M & LM-Head shaders!
        // Repurposes all 256 threads (16x16): ly = output row (0..15), lx = coalesced K-lane (0..15).
        if !is_prefill {
            let _ = writeln!(out, "    if (pc.m == 1u) {{");
            let _ = writeln!(out, "        if (gl_WorkGroupID.y > 0u) return;");
            let _ = writeln!(out, "        uint col = wg_c0 + ly;");
            let _ = writeln!(out, "        uint row_base = col * n_blk;");
            match spec.output_fusion {
                OutputFusion::Single | OutputFusion::LmHead => {
                    let store = if spec.output_fusion == OutputFusion::LmHead {
                        "float v = res_sum * pc.gs2 * pc.out_mul;\n\
                         if (pc.softcap > 0.0) v = pc.softcap * tanh(v / pc.softcap);\n\
                         logits[col] = v;"
                    } else if spec.out_enc == QuantEncoding::F32 {
                        "y[col] = res_sum * pc.gs2;"
                    } else {
                        "y[col] = f32_to_bf16(res_sum * pc.gs2);"
                    };
                    let _ = writeln!(
                        out,
                        "        float acc = 0.0;\n\
                                 for (uint b_base = 0u; b_base < n_blk; b_base += 128u) {{"
                    );
                    emit_m1_load_sx_128(out, spec.act_enc, 256);
                    let _ = writeln!(
                        out,
                        "            memoryBarrierShared(); barrier();\n\
                                     if (col < {n_lim}) {{\n\
                                         if (b_base + 128u <= n_blk) {{\n\
                                             for (uint step = 0u; step < 128u; step += 64u) {{\n\
                                                 uint rb = row_base + b_base + step + lx;\n\
                                                 uvec2 w0 = w_u8[rb];\n\
                                                 uvec2 w1 = w_u8[rb + 16u];\n\
                                                 uvec2 w2 = w_u8[rb + 32u];\n\
                                                 uvec2 w3 = w_u8[rb + 48u];\n\
                                                 float sc0 = e4m3_fast(uint(sc_u8[rb]));\n\
                                                 float sc1 = e4m3_fast(uint(sc_u8[rb + 16u]));\n\
                                                 float sc2 = e4m3_fast(uint(sc_u8[rb + 32u]));\n\
                                                 float sc3 = e4m3_fast(uint(sc_u8[rb + 48u]));\n\
                                                 uint bl0 = step + lx;\n\
                                                 acc = fma(sc0, dot16_nvfp4(w0, s_x[0][bl0], s_x[1][bl0], s_x[2][bl0], s_x[3][bl0]), acc);\n\
                                                 uint bl1 = bl0 + 16u;\n\
                                                 acc = fma(sc1, dot16_nvfp4(w1, s_x[0][bl1], s_x[1][bl1], s_x[2][bl1], s_x[3][bl1]), acc);\n\
                                                 uint bl2 = bl0 + 32u;\n\
                                                 acc = fma(sc2, dot16_nvfp4(w2, s_x[0][bl2], s_x[1][bl2], s_x[2][bl2], s_x[3][bl2]), acc);\n\
                                                 uint bl3 = bl0 + 48u;\n\
                                                 acc = fma(sc3, dot16_nvfp4(w3, s_x[0][bl3], s_x[1][bl3], s_x[2][bl3], s_x[3][bl3]), acc);\n\
                                             }}\n\
                                         }} else {{\n\
                                             for (uint bl = lx; bl < 128u && b_base + bl < n_blk; bl += 16u) {{\n\
                                                 uint idx = row_base + b_base + bl;\n\
                                                 acc = fma(e4m3_fast(uint(sc_u8[idx])), dot16_nvfp4(w_u8[idx], s_x[0][bl], s_x[1][bl], s_x[2][bl], s_x[3][bl]), acc);\n\
                                             }}\n\
                                         }}\n\
                                     }}\n\
                                     memoryBarrierShared(); barrier();\n\
                                 }}\n\
                                 float res_sum;\n\
                                 if (gl_SubgroupSize >= 16u) {{\n\
                                     acc += subgroupShuffleXor(acc, 8u);\n\
                                     acc += subgroupShuffleXor(acc, 4u);\n\
                                     acc += subgroupShuffleXor(acc, 2u);\n\
                                     acc += subgroupShuffleXor(acc, 1u);\n\
                                     res_sum = acc;\n\
                                 }} else {{\n\
                                     s_red[tid] = acc;\n\
                                     memoryBarrierShared(); barrier();\n\
                                     if (lx < 8u) s_red[tid] += s_red[tid + 8u]; memoryBarrierShared(); barrier();\n\
                                     if (lx < 4u) s_red[tid] += s_red[tid + 4u]; memoryBarrierShared(); barrier();\n\
                                     if (lx < 2u) s_red[tid] += s_red[tid + 2u]; memoryBarrierShared(); barrier();\n\
                                     res_sum = s_red[ly * 16u] + s_red[ly * 16u + 1u];\n\
                                 }}\n\
                                 if (lx == 0u && col < {n_lim}) {{\n\
                                     {store}\n\
                                 }}\n\
                                 return;"
                    );
                }
                OutputFusion::DualSwiGlu => {
                    let _ = writeln!(
                        out,
                        "        float ag = 0.0, au = 0.0;\n\
                                 for (uint b_base = 0u; b_base < n_blk; b_base += 128u) {{"
                    );
                    emit_m1_load_sx_128(out, spec.act_enc, 256);
                    let _ = writeln!(
                        out,
                        "            memoryBarrierShared(); barrier();\n\
                                     if (col < pc.n) {{\n\
                                         for (uint bl = lx; bl < 128u && b_base + bl < n_blk; bl += 16u) {{\n\
                                             uint idx = row_base + b_base + bl;\n\
                                             vec4 x0 = s_x[0][bl], x1 = s_x[1][bl], x2 = s_x[2][bl], x3 = s_x[3][bl];\n\
                                             ag = fma(e4m3_fast(uint(sc_gate[idx])), dot16_nvfp4(w_gate[idx], x0, x1, x2, x3), ag);\n\
                                             au = fma(e4m3_fast(uint(sc_up[idx])), dot16_nvfp4(w_up[idx], x0, x1, x2, x3), au);\n\
                                         }}\n\
                                     }}\n\
                                     memoryBarrierShared(); barrier();\n\
                                 }}\n\
                                 float res_g, res_u;\n\
                                 if (gl_SubgroupSize >= 16u) {{\n\
                                     ag += subgroupShuffleXor(ag, 8u); au += subgroupShuffleXor(au, 8u);\n\
                                     ag += subgroupShuffleXor(ag, 4u); au += subgroupShuffleXor(au, 4u);\n\
                                     ag += subgroupShuffleXor(ag, 2u); au += subgroupShuffleXor(au, 2u);\n\
                                     ag += subgroupShuffleXor(ag, 1u); au += subgroupShuffleXor(au, 1u);\n\
                                     res_g = ag; res_u = au;\n\
                                 }} else {{\n\
                                     s_red[tid] = ag; s_red2[tid] = au;\n\
                                     memoryBarrierShared(); barrier();\n\
                                     if (lx < 8u) {{ s_red[tid] += s_red[tid + 8u]; s_red2[tid] += s_red2[tid + 8u]; }} memoryBarrierShared(); barrier();\n\
                                     if (lx < 4u) {{ s_red[tid] += s_red[tid + 4u]; s_red2[tid] += s_red2[tid + 4u]; }} memoryBarrierShared(); barrier();\n\
                                     if (lx < 2u) {{ s_red[tid] += s_red[tid + 2u]; s_red2[tid] += s_red2[tid + 2u]; }} memoryBarrierShared(); barrier();\n\
                                     res_g = s_red[ly * 16u] + s_red[ly * 16u + 1u];\n\
                                     res_u = s_red2[ly * 16u] + s_red2[ly * 16u + 1u];\n\
                                 }}\n\
                                 if (lx == 0u && col < pc.n) {{\n\
                                     y[col] = f32_to_bf16(silu_f32(res_g * pc.gs2_gate) * (res_u * pc.gs2_up));\n\
                                 }}\n\
                                 return;"
                    );
                }
                OutputFusion::MultiConcat => {
                    let _ = writeln!(
                        out,
                        "        float acc = 0.0;\n\
                                 for (uint b_base = 0u; b_base < n_blk; b_base += 128u) {{"
                    );
                    emit_m1_load_sx_128(out, spec.act_enc, 256);
                    let _ = writeln!(
                        out,
                        "            memoryBarrierShared(); barrier();\n\
                                     if (col < seg_n) {{\n\
                                         for (uint bl = lx; bl < 128u && b_base + bl < n_blk; bl += 16u) {{\n\
                                             uint idx = row_base + b_base + bl;\n\
                                             uvec2 wv = (seg == 0u) ? w_q[idx] : (seg == 1u) ? w_k[idx] : (seg == 2u) ? w_v[idx] : w_g[idx];\n\
                                             uint sc_raw = (seg == 0u) ? uint(sc_q[idx]) : (seg == 1u) ? uint(sc_k[idx]) : (seg == 2u) ? uint(sc_v[idx]) : uint(sc_g[idx]);\n\
                                             acc = fma(e4m3_fast(sc_raw), dot16_nvfp4(wv, s_x[0][bl], s_x[1][bl], s_x[2][bl], s_x[3][bl]), acc);\n\
                                         }}\n\
                                     }}\n\
                                     memoryBarrierShared(); barrier();\n\
                                 }}\n\
                                 float res_sum;\n\
                                 if (gl_SubgroupSize >= 16u) {{\n\
                                     acc += subgroupShuffleXor(acc, 8u);\n\
                                     acc += subgroupShuffleXor(acc, 4u);\n\
                                     acc += subgroupShuffleXor(acc, 2u);\n\
                                     acc += subgroupShuffleXor(acc, 1u);\n\
                                     res_sum = acc;\n\
                                 }} else {{\n\
                                     s_red[tid] = acc;\n\
                                     memoryBarrierShared(); barrier();\n\
                                     if (lx < 8u) s_red[tid] += s_red[tid + 8u]; memoryBarrierShared(); barrier();\n\
                                     if (lx < 4u) s_red[tid] += s_red[tid + 4u]; memoryBarrierShared(); barrier();\n\
                                     if (lx < 2u) s_red[tid] += s_red[tid + 2u]; memoryBarrierShared(); barrier();\n\
                                     res_sum = s_red[ly * 16u] + s_red[ly * 16u + 1u];\n\
                                 }}\n\
                                 if (lx == 0u && col < seg_n) {{\n\
                                     uint16_t val = f32_to_bf16(res_sum * gs);\n\
                                     if (seg == 0u) y_q[col] = val;\n\
                                     else if (seg == 1u) y_k[col] = val;\n\
                                     else if (seg == 2u) y_v[col] = val;\n\
                                     else y_g[col] = val;\n\
                                 }}\n\
                                 return;"
                    );
                }
            }
            let _ = writeln!(out, "    }}");
        }

        // M > 1 (or Prefill 64x64) tiled GEMM with bank-conflict-free s_a[k_vecs][tile_dim] & s_b[k_vecs][tile_dim].
        let _ = writeln!(out, "    uint wg_r0 = gl_WorkGroupID.y * {tile_dim}u;");
        if is_prefill {
            let _ = writeln!(
                out,
                "    vec4 acc0 = vec4(0.0), acc1 = vec4(0.0), acc2 = vec4(0.0), acc3 = vec4(0.0);"
            );
            if spec.output_fusion == OutputFusion::DualSwiGlu {
                let _ = writeln!(
                    out,
                    "    vec4 acu0 = vec4(0.0), acu1 = vec4(0.0), acu2 = vec4(0.0), acu3 = vec4(0.0);"
                );
            }
        } else {
            let _ = writeln!(out, "    float acc = 0.0;");
            if spec.output_fusion == OutputFusion::DualSwiGlu {
                let _ = writeln!(out, "    float acu = 0.0;");
            }
        }

        let _ = writeln!(
            out,
            "    for (uint b_base = 0u; b_base < n_blk; b_base += {tile_blk}u) {{"
        );

        // 1. Cooperative load of s_a[k_vecs][tile_dim]
        let a_u4_cols = tile_blk * 2u32; // 4 for prefill (64x4=256), 8 for small-M (16x8=128)
        let a_u4_total = tile_dim * a_u4_cols;
        let a_blk_total = tile_dim * tile_blk; // 128 for prefill, 64 for small-M
        let a_u4_shift = a_u4_cols.trailing_zeros();
        let a_u4_mask = a_u4_cols - 1;
        let a_blk_shift = tile_blk.trailing_zeros();
        let a_blk_mask = tile_blk - 1;
        match spec.act_enc {
            QuantEncoding::Nvfp4 => {
                let _ = writeln!(
                    out,
                    "        if (tid < {a_blk_total}u) {{\n\
                                 uint ar = tid >> {a_blk_shift}u;\n\
                                 uint bl = tid & {a_blk_mask}u;\n\
                                 uint gr = wg_r0 + ar;\n\
                                 uint kv0 = bl << 2u;\n\
                                 if (gr < pc.m && b_base + bl < n_blk) {{\n\
                                     uint idx = gr * n_blk + b_base + bl;\n\
                                     uvec2 xv = x_u8[idx];\n\
                                     float xsc = e4m3_fast(uint(x_sc[idx])) * x_outer[gr];\n\
                                     s_a[kv0][ar] = unpack_e2m1_x4(xv.x) * xsc;\n\
                                     s_a[kv0 + 1u][ar] = unpack_e2m1_x4(xv.x >> 16u) * xsc;\n\
                                     s_a[kv0 + 2u][ar] = unpack_e2m1_x4(xv.y) * xsc;\n\
                                     s_a[kv0 + 3u][ar] = unpack_e2m1_x4(xv.y >> 16u) * xsc;\n\
                                 }} else {{\n\
                                     s_a[kv0][ar] = vec4(0.0); s_a[kv0 + 1u][ar] = vec4(0.0);\n\
                                     s_a[kv0 + 2u][ar] = vec4(0.0); s_a[kv0 + 3u][ar] = vec4(0.0);\n\
                                 }}\n\
                             }}"
                );
            }
            QuantEncoding::Fp8E4m3 => {
                let _ = writeln!(
                    out,
                    "        if (tid < {a_blk_total}u) {{\n\
                                 uint ar = tid >> {a_blk_shift}u;\n\
                                 uint bl = tid & {a_blk_mask}u;\n\
                                 uint gr = wg_r0 + ar;\n\
                                 uint kv0 = bl << 2u;\n\
                                 if (gr < pc.m && b_base + bl < n_blk) {{\n\
                                     uint idx = gr * n_blk + b_base + bl;\n\
                                     uvec4 xv = x_fp8[idx];\n\
                                     float xsc = x_scale[gr];\n\
                                     s_a[kv0][ar] = fp8x4_from_u32(xv.x) * xsc;\n\
                                     s_a[kv0 + 1u][ar] = fp8x4_from_u32(xv.y) * xsc;\n\
                                     s_a[kv0 + 2u][ar] = fp8x4_from_u32(xv.z) * xsc;\n\
                                     s_a[kv0 + 3u][ar] = fp8x4_from_u32(xv.w) * xsc;\n\
                                 }} else {{\n\
                                     s_a[kv0][ar] = vec4(0.0); s_a[kv0 + 1u][ar] = vec4(0.0);\n\
                                     s_a[kv0 + 2u][ar] = vec4(0.0); s_a[kv0 + 3u][ar] = vec4(0.0);\n\
                                 }}\n\
                             }}"
                );
            }
            _ => {
                // Bf16: each uvec4 holds 8 BF16s -> 2 vec4s along K.
                let guard_open = if a_u4_total < 256 {
                    format!("if (tid < {a_u4_total}u) {{")
                } else {
                    "{".to_owned()
                };
                let _ = writeln!(
                    out,
                    "        {guard_open}\n\
                                 uint ar = tid >> {a_u4_shift}u;\n\
                                 uint ac = tid & {a_u4_mask}u;\n\
                                 uint gr = wg_r0 + ar;\n\
                                 uint kv0 = ac << 1u;\n\
                                 if (gr < pc.m && b_base + (ac >> 1u) < n_blk) {{\n\
                                     uvec4 av = x[gr * total_u4 + (b_base << 1u) + ac];\n\
                                     s_a[kv0][ar] = bf16x4_from_uvec2(av.xy);\n\
                                     s_a[kv0 + 1u][ar] = bf16x4_from_uvec2(av.zw);\n\
                                 }} else {{\n\
                                     s_a[kv0][ar] = vec4(0.0);\n\
                                     s_a[kv0 + 1u][ar] = vec4(0.0);\n\
                                 }}\n\
                             }}"
                );
            }
        }

        // 2. Cooperative load & dequant of s_b[k_vecs][tile_dim] (and s_b2 for DualSwiGlu)
        match spec.output_fusion {
            OutputFusion::Single | OutputFusion::LmHead => {
                let _ = writeln!(
                    out,
                    "        if (tid < {a_blk_total}u) {{\n\
                                 uint bc = tid >> {a_blk_shift}u;\n\
                                 uint bl = tid & {a_blk_mask}u;\n\
                                 uint gc = wg_c0 + bc;\n\
                                 uint kv0 = bl << 2u;\n\
                                 if (gc < {n_lim} && b_base + bl < n_blk) {{\n\
                                     uint idx = gc * n_blk + b_base + bl;\n\
                                     uvec2 wv = w_u8[idx];\n\
                                     float sc = e4m3_fast(uint(sc_u8[idx]));\n\
                                     s_b[kv0][bc] = unpack_e2m1_x4(wv.x) * sc;\n\
                                     s_b[kv0 + 1u][bc] = unpack_e2m1_x4(wv.x >> 16u) * sc;\n\
                                     s_b[kv0 + 2u][bc] = unpack_e2m1_x4(wv.y) * sc;\n\
                                     s_b[kv0 + 3u][bc] = unpack_e2m1_x4(wv.y >> 16u) * sc;\n\
                                 }} else {{\n\
                                     s_b[kv0][bc] = vec4(0.0); s_b[kv0 + 1u][bc] = vec4(0.0);\n\
                                     s_b[kv0 + 2u][bc] = vec4(0.0); s_b[kv0 + 3u][bc] = vec4(0.0);\n\
                                 }}\n\
                             }}"
                );
            }
            OutputFusion::MultiConcat => {
                let _ = writeln!(
                    out,
                    "        if (tid < {a_blk_total}u) {{\n\
                                 uint bc = tid >> {a_blk_shift}u;\n\
                                 uint bl = tid & {a_blk_mask}u;\n\
                                 uint gc = wg_c0 + bc;\n\
                                 uint kv0 = bl << 2u;\n\
                                 if (gc < seg_n && b_base + bl < n_blk) {{\n\
                                     uint idx = gc * n_blk + b_base + bl;\n\
                                     uvec2 wv = (seg == 0u) ? w_q[idx] : (seg == 1u) ? w_k[idx] : (seg == 2u) ? w_v[idx] : w_g[idx];\n\
                                     uint sc_raw = (seg == 0u) ? uint(sc_q[idx]) : (seg == 1u) ? uint(sc_k[idx]) : (seg == 2u) ? uint(sc_v[idx]) : uint(sc_g[idx]);\n\
                                     float sc = e4m3_fast(sc_raw);\n\
                                     s_b[kv0][bc] = unpack_e2m1_x4(wv.x) * sc;\n\
                                     s_b[kv0 + 1u][bc] = unpack_e2m1_x4(wv.x >> 16u) * sc;\n\
                                     s_b[kv0 + 2u][bc] = unpack_e2m1_x4(wv.y) * sc;\n\
                                     s_b[kv0 + 3u][bc] = unpack_e2m1_x4(wv.y >> 16u) * sc;\n\
                                 }} else {{\n\
                                     s_b[kv0][bc] = vec4(0.0); s_b[kv0 + 1u][bc] = vec4(0.0);\n\
                                     s_b[kv0 + 2u][bc] = vec4(0.0); s_b[kv0 + 3u][bc] = vec4(0.0);\n\
                                 }}\n\
                             }}"
                );
            }
            OutputFusion::DualSwiGlu => {
                let dbl_total = a_blk_total * 2;
                let _ = writeln!(
                    out,
                    "        if (tid < {a_blk_total}u) {{\n\
                                 uint bc = tid >> {a_blk_shift}u;\n\
                                 uint bl = tid & {a_blk_mask}u;\n\
                                 uint gc = wg_c0 + bc;\n\
                                 uint kv0 = bl << 2u;\n\
                                 if (gc < pc.n && b_base + bl < n_blk) {{\n\
                                     uint idx = gc * n_blk + b_base + bl;\n\
                                     uvec2 wv = w_gate[idx];\n\
                                     float sc = e4m3_fast(uint(sc_gate[idx]));\n\
                                     s_b[kv0][bc] = unpack_e2m1_x4(wv.x) * sc;\n\
                                     s_b[kv0 + 1u][bc] = unpack_e2m1_x4(wv.x >> 16u) * sc;\n\
                                     s_b[kv0 + 2u][bc] = unpack_e2m1_x4(wv.y) * sc;\n\
                                     s_b[kv0 + 3u][bc] = unpack_e2m1_x4(wv.y >> 16u) * sc;\n\
                                 }} else {{\n\
                                     s_b[kv0][bc] = vec4(0.0); s_b[kv0 + 1u][bc] = vec4(0.0);\n\
                                     s_b[kv0 + 2u][bc] = vec4(0.0); s_b[kv0 + 3u][bc] = vec4(0.0);\n\
                                 }}\n\
                             }} else if (tid < {dbl_total}u) {{\n\
                                 uint lt = tid - {a_blk_total}u;\n\
                                 uint bc = lt >> {a_blk_shift}u;\n\
                                 uint bl = lt & {a_blk_mask}u;\n\
                                 uint gc = wg_c0 + bc;\n\
                                 uint kv0 = bl << 2u;\n\
                                 if (gc < pc.n && b_base + bl < n_blk) {{\n\
                                     uint idx = gc * n_blk + b_base + bl;\n\
                                     uvec2 wv = w_up[idx];\n\
                                     float sc = e4m3_fast(uint(sc_up[idx]));\n\
                                     s_b2[kv0][bc] = unpack_e2m1_x4(wv.x) * sc;\n\
                                     s_b2[kv0 + 1u][bc] = unpack_e2m1_x4(wv.x >> 16u) * sc;\n\
                                     s_b2[kv0 + 2u][bc] = unpack_e2m1_x4(wv.y) * sc;\n\
                                     s_b2[kv0 + 3u][bc] = unpack_e2m1_x4(wv.y >> 16u) * sc;\n\
                                 }} else {{\n\
                                     s_b2[kv0][bc] = vec4(0.0); s_b2[kv0 + 1u][bc] = vec4(0.0);\n\
                                     s_b2[kv0 + 2u][bc] = vec4(0.0); s_b2[kv0 + 3u][bc] = vec4(0.0);\n\
                                 }}\n\
                             }}"
                );
            }
        }

        let _ = writeln!(out, "        memoryBarrierShared(); barrier();");

        // 3. Register-blocked inner accumulation from SMEM (zero bank conflicts!)
        if is_prefill {
            let _ = writeln!(
                out,
                "        for (uint kv = 0u; kv < {k_vecs}u; ++kv) {{\n\
                             vec4 a0 = s_a[kv][ly];\n\
                             vec4 a1 = s_a[kv][ly + 16u];\n\
                             vec4 a2 = s_a[kv][ly + 32u];\n\
                             vec4 a3 = s_a[kv][ly + 48u];\n\
                             vec4 b0 = s_b[kv][lx];\n\
                             vec4 b1 = s_b[kv][lx + 16u];\n\
                             vec4 b2 = s_b[kv][lx + 32u];\n\
                             vec4 b3 = s_b[kv][lx + 48u];\n\
                             acc0 += vec4(dot(a0, b0), dot(a0, b1), dot(a0, b2), dot(a0, b3));\n\
                             acc1 += vec4(dot(a1, b0), dot(a1, b1), dot(a1, b2), dot(a1, b3));\n\
                             acc2 += vec4(dot(a2, b0), dot(a2, b1), dot(a2, b2), dot(a2, b3));\n\
                             acc3 += vec4(dot(a3, b0), dot(a3, b1), dot(a3, b2), dot(a3, b3));"
            );
            if spec.output_fusion == OutputFusion::DualSwiGlu {
                let _ = writeln!(
                    out,
                    "            vec4 u0 = s_b2[kv][lx];\n\
                                 vec4 u1 = s_b2[kv][lx + 16u];\n\
                                 vec4 u2 = s_b2[kv][lx + 32u];\n\
                                 vec4 u3 = s_b2[kv][lx + 48u];\n\
                                 acu0 += vec4(dot(a0, u0), dot(a0, u1), dot(a0, u2), dot(a0, u3));\n\
                                 acu1 += vec4(dot(a1, u0), dot(a1, u1), dot(a1, u2), dot(a1, u3));\n\
                                 acu2 += vec4(dot(a2, u0), dot(a2, u1), dot(a2, u2), dot(a2, u3));\n\
                                 acu3 += vec4(dot(a3, u0), dot(a3, u1), dot(a3, u2), dot(a3, u3));"
                );
            }
            let _ = writeln!(out, "        }}");
        } else {
            let _ = writeln!(
                out,
                "        for (uint kv = 0u; kv < {k_vecs}u; ++kv) {{\n\
                             vec4 av = s_a[kv][ly];\n\
                             acc += dot(av, s_b[kv][lx]);"
            );
            if spec.output_fusion == OutputFusion::DualSwiGlu {
                let _ = writeln!(out, "            acu += dot(av, s_b2[kv][lx]);");
            }
            let _ = writeln!(out, "        }}");
        }
        let _ = writeln!(out, "        memoryBarrierShared(); barrier();\n    }}");

        // 4. Coalesced output epilogue
        if is_prefill {
            let emit_store_row = |out: &mut String, r_off: u32, acc_v: &str, acu_v: &str| {
                let _ = writeln!(out, "    {{");
                let _ = writeln!(out, "        uint row = wg_r0 + ly + {r_off}u;");
                let _ = writeln!(out, "        if (row < pc.m) {{");
                for (j, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                    let c_off = (j as u32) * 16;
                    let _ = writeln!(
                        out,
                        "            uint c{j} = wg_c0 + lx + {c_off}u;\n\
                                     if (c{j} < {n_lim}) {{"
                    );
                    match spec.output_fusion {
                        OutputFusion::Single => {
                            if spec.out_enc == QuantEncoding::F32 {
                                let _ = writeln!(
                                    out,
                                    "                y[row * pc.n + c{j}] = {acc_v}.{comp} * pc.gs2;"
                                );
                            } else {
                                let _ = writeln!(
                                    out,
                                    "                y[row * pc.n + c{j}] = f32_to_bf16({acc_v}.{comp} * pc.gs2);"
                                );
                            }
                        }
                        OutputFusion::DualSwiGlu => {
                            let _ = writeln!(
                                out,
                                "                y[row * pc.n + c{j}] = f32_to_bf16(silu_f32({acc_v}.{comp} * pc.gs2_gate) * ({acu_v}.{comp} * pc.gs2_up));"
                            );
                        }
                        OutputFusion::MultiConcat => {
                            let _ = writeln!(
                                out,
                                "                uint16_t val = f32_to_bf16({acc_v}.{comp} * gs);\n\
                                                 if (seg == 0u) y_q[row * seg_n + c{j}] = val;\n\
                                                 else if (seg == 1u) y_k[row * seg_n + c{j}] = val;\n\
                                                 else if (seg == 2u) y_v[row * seg_n + c{j}] = val;\n\
                                                 else y_g[row * seg_n + c{j}] = val;"
                            );
                        }
                        OutputFusion::LmHead => {
                            let _ = writeln!(
                                out,
                                "                float v = {acc_v}.{comp} * pc.gs2 * pc.out_mul;\n\
                                                 if (pc.softcap > 0.0) v = pc.softcap * tanh(v / pc.softcap);\n\
                                                 logits[row * pc.vocab + c{j}] = v;"
                            );
                        }
                    }
                    let _ = writeln!(out, "            }}");
                }
                let _ = writeln!(out, "        }}");
                let _ = writeln!(out, "    }}");
            };
            emit_store_row(out, 0, "acc0", "acu0");
            emit_store_row(out, 16, "acc1", "acu1");
            emit_store_row(out, 32, "acc2", "acu2");
            emit_store_row(out, 48, "acc3", "acu3");
        } else {
            let _ = writeln!(
                out,
                "    uint row = wg_r0 + ly;\n\
                     uint col = wg_c0 + lx;\n\
                     if (row < pc.m && col < {n_lim}) {{"
            );
            match spec.output_fusion {
                OutputFusion::Single => {
                    if spec.out_enc == QuantEncoding::F32 {
                        let _ = writeln!(out, "        y[row * pc.n + col] = acc * pc.gs2;");
                    } else {
                        let _ = writeln!(
                            out,
                            "        y[row * pc.n + col] = f32_to_bf16(acc * pc.gs2);"
                        );
                    }
                }
                OutputFusion::DualSwiGlu => {
                    let _ = writeln!(
                        out,
                        "        y[row * pc.n + col] = f32_to_bf16(silu_f32(acc * pc.gs2_gate) * (acu * pc.gs2_up));"
                    );
                }
                OutputFusion::MultiConcat => {
                    let _ = writeln!(
                        out,
                        "        uint16_t val = f32_to_bf16(acc * gs);\n\
                                 if (seg == 0u) y_q[row * seg_n + col] = val;\n\
                                 else if (seg == 1u) y_k[row * seg_n + col] = val;\n\
                                 else if (seg == 2u) y_v[row * seg_n + col] = val;\n\
                                 else y_g[row * seg_n + col] = val;"
                    );
                }
                OutputFusion::LmHead => {
                    let _ = writeln!(
                        out,
                        "        float v = acc * pc.gs2 * pc.out_mul;\n\
                                 if (pc.softcap > 0.0) v = pc.softcap * tanh(v / pc.softcap);\n\
                                 logits[row * pc.vocab + col] = v;"
                    );
                }
            }
            let _ = writeln!(out, "    }}");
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

/// Emits subgroup-parallel, zero-inner-barrier, `uvec2`-vectorized BF16 GQA attention
/// (monolithic `GqaAttn` or `GqaSplitk`, single-slot or batched) with 1 final merge barrier.
#[expect(
    clippy::too_many_lines,
    reason = "Covers 1/2/4-vec4 register-direct uvec2 tiers + scalar fallback + single-barrier merge."
)]
fn emit_vk_bf16_gqa_body(out: &mut String, is_batched: bool, is_splitk: bool) {
    let count_var = if is_batched { "pc.batch" } else { "pc.n_toks" };
    let pos_expr = if is_batched {
        "pos_ids[t]"
    } else {
        "pc.pos0 + t"
    };
    let kv_base_expr = if is_batched {
        "t * pc.slot_kv_stride + kvh * pc.head_dim"
    } else {
        "kvh * pc.head_dim"
    };
    let vec_ok_expr = if is_batched {
        "((pc.head_dim | pc.slot_kv_stride) & 3u) == 0u"
    } else {
        "(pc.head_dim & 3u) == 0u"
    };
    let (sp_decl, bounds_guard, range_setup) = if is_splitk {
        (
            "    uint sp = gl_WorkGroupID.z;\n",
            format!(
                "    if (qh >= pc.n_q || t >= {count_var} || sp >= pc.n_splits || pc.head_dim == 0u) return;\n"
            ),
            "    uint kv_len = end_pos - start_pos;\n\
                 uint chunk = (kv_len + pc.n_splits - 1u) / pc.n_splits;\n\
                 uint range_start = start_pos + sp * chunk;\n\
                 uint range_end = min(end_pos, range_start + chunk);\n\
                 uint slot_out = (t * pc.n_q + qh) * pc.n_splits + sp;\n\
                 if (range_start >= range_end) {\n\
                     for (uint d = tid; d < pc.head_dim; d += 128u) part_o[slot_out * pc.head_dim + d] = 0.0;\n\
                     if (tid == 0u) { part_ml[slot_out * 2u] = -1e30; part_ml[slot_out * 2u + 1u] = 0.0; }\n\
                     return;\n\
                 }\n",
        )
    } else {
        (
            "",
            format!("    if (qh >= pc.n_q || t >= {count_var} || pc.head_dim == 0u) return;\n"),
            "    uint range_start = start_pos;\n\
                 uint range_end = end_pos;\n",
        )
    };
    let epilogue = if is_splitk {
        "    for (uint d = tid; d < pc.head_dim; d += 128u) {\n\
                 float m_tot = -3.402823466e38;\n\
                 for (uint s = 0u; s < active_sg; ++s) {\n\
                     if (s_l[s] > 0.0) m_tot = max(m_tot, s_m[s]);\n\
                 }\n\
                 float o_tot = 0.0;\n\
                 for (uint s = 0u; s < active_sg; ++s) {\n\
                     float ls = s_l[s];\n\
                     if (ls > 0.0) o_tot = fma(s_o[s * pc.head_dim + d], exp(s_m[s] - m_tot), o_tot);\n\
                 }\n\
                 part_o[slot_out * pc.head_dim + d] = o_tot;\n\
             }\n\
             if (tid == 0u) {\n\
                 float m_tot = -3.402823466e38;\n\
                 for (uint s = 0u; s < active_sg; ++s) {\n\
                     if (s_l[s] > 0.0) m_tot = max(m_tot, s_m[s]);\n\
                 }\n\
                 float l_tot = 0.0;\n\
                 for (uint s = 0u; s < active_sg; ++s) {\n\
                     float ls = s_l[s];\n\
                     if (ls > 0.0) l_tot += ls * exp(s_m[s] - m_tot);\n\
                 }\n\
                 part_ml[slot_out * 2u] = (l_tot > 0.0) ? m_tot : -1e30;\n\
                 part_ml[slot_out * 2u + 1u] = l_tot;\n\
             }\n"
    } else {
        "    for (uint d = tid; d < pc.head_dim; d += 128u) {\n\
                 float m_tot = -3.402823466e38;\n\
                 for (uint s = 0u; s < active_sg; ++s) {\n\
                     if (s_l[s] > 0.0) m_tot = max(m_tot, s_m[s]);\n\
                 }\n\
                 float l_tot = 0.0;\n\
                 float o_tot = 0.0;\n\
                 for (uint s = 0u; s < active_sg; ++s) {\n\
                     float ls = s_l[s];\n\
                     if (ls > 0.0) {\n\
                         float w = exp(s_m[s] - m_tot);\n\
                         l_tot += ls * w;\n\
                         o_tot = fma(s_o[s * pc.head_dim + d], w, o_tot);\n\
                     }\n\
                 }\n\
                 float inv_l = (l_tot > 0.0) ? (1.0 / l_tot) : 0.0;\n\
                 float res = o_tot * inv_l;\n\
                 if (pc.use_gate != 0u) res *= sigmoid_f32(bf16_to_f32(gate[q_off + d]));\n\
                 out_y[q_off + d] = f32_to_bf16(res);\n\
             }\n"
    };

    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer Buf_0_v4 {{ uvec2 q_v4[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer Buf_1_v4 {{ uvec2 kv_k_v4[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer Buf_2_v4 {{ uvec2 kv_v_v4[]; }};\n\
         shared float s_m[16];\n\
         shared float s_l[16];\n\
         shared float s_o[2048];\n\
         void main() {{\n\
             uint qh = gl_WorkGroupID.x;\n\
             uint t = gl_WorkGroupID.y;\n\
         {sp_decl}\
             uint tid = gl_LocalInvocationID.x;\n\
         {bounds_guard}\
             uint gqa = pc.n_q / pc.n_kv;\n\
             uint kvh = qh / gqa;\n\
             uint q_off = (t * pc.n_q + qh) * pc.head_dim;\n\
             uint q_pos = {pos_expr};\n\
             uint start_pos = (pc.window > 0u && q_pos + 1u > pc.window) ? (q_pos + 1u - pc.window) : 0u;\n\
             uint end_pos = q_pos + 1u;\n\
         {range_setup}\
             uint sg_size = gl_SubgroupSize;\n\
             uint sg_id = gl_SubgroupID;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint active_sg = min(min(gl_NumSubgroups, 16u), max(2048u / pc.head_dim, 1u));\n\
             uint range_len = range_end - range_start;\n\
             uint sg_chunk = (range_len + active_sg - 1u) / active_sg;\n\
             uint my_start = range_start + sg_id * sg_chunk;\n\
             uint my_end = min(range_end, my_start + sg_chunk);\n\
             bool use_ring = (pc.is_ring != 0u && pc.kv_cap > 0u);\n\
             uint kv_base = {kv_base_expr};\n\
             uint kv_stride = pc.n_kv * pc.head_dim;\n\
             bool vec_ok = {vec_ok_expr};\n\
             uint n_vec4 = pc.head_dim >> 2u;\n\
             if (sg_id < active_sg) {{\n\
                 float m_sg = -3.402823466e38;\n\
                 float l_sg = 0.0;\n\
                 uint o_base = sg_id * pc.head_dim;\n\
                 if (my_start < my_end) {{\n\
                     uint slot = use_ring ? (my_start % pc.kv_cap) : my_start;\n\
                     if (vec_ok && n_vec4 <= sg_size) {{\n\
                         uint q_v4_off = q_off >> 2u;\n\
                         uint kv_v4_base = kv_base >> 2u;\n\
                         uint kv_v4_stride = kv_stride >> 2u;\n\
                         vec4 q0 = (lane < n_vec4) ? bf16x4_from_uvec2(q_v4[q_v4_off + lane]) : vec4(0.0);\n\
                         vec4 acc0 = vec4(0.0);\n\
                         for (uint p_idx = my_start; p_idx < my_end; ++p_idx) {{\n\
                             uint kv_v4_off = kv_v4_base + slot * kv_v4_stride;\n\
                             float dot_p = (lane < n_vec4) ? dot(q0, bf16x4_from_uvec2(kv_k_v4[kv_v4_off + lane])) : 0.0;\n\
                             float sc = subgroupAdd(dot_p) * pc.scale;\n\
                             float m_new = max(m_sg, sc);\n\
                             float alpha = (l_sg > 0.0) ? exp(m_sg - m_new) : 0.0;\n\
                             float pw = exp(sc - m_new);\n\
                             if (lane < n_vec4) acc0 = fma(vec4(pw), bf16x4_from_uvec2(kv_v_v4[kv_v4_off + lane]), acc0 * alpha);\n\
                             l_sg = l_sg * alpha + pw;\n\
                             m_sg = m_new;\n\
                             slot += 1u;\n\
                             if (use_ring && slot == pc.kv_cap) slot = 0u;\n\
                         }}\n\
                         if (lane < n_vec4) {{\n\
                             uint d0 = o_base + (lane << 2u);\n\
                             s_o[d0 + 0u] = acc0.x; s_o[d0 + 1u] = acc0.y;\n\
                             s_o[d0 + 2u] = acc0.z; s_o[d0 + 3u] = acc0.w;\n\
                         }}\n\
                     }} else if (vec_ok && n_vec4 <= 2u * sg_size) {{\n\
                         uint q_v4_off = q_off >> 2u;\n\
                         uint kv_v4_base = kv_base >> 2u;\n\
                         uint kv_v4_stride = kv_stride >> 2u;\n\
                         uint i0 = lane;\n\
                         uint i1 = lane + sg_size;\n\
                         vec4 q0 = (i0 < n_vec4) ? bf16x4_from_uvec2(q_v4[q_v4_off + i0]) : vec4(0.0);\n\
                         vec4 q1 = (i1 < n_vec4) ? bf16x4_from_uvec2(q_v4[q_v4_off + i1]) : vec4(0.0);\n\
                         vec4 acc0 = vec4(0.0), acc1 = vec4(0.0);\n\
                         for (uint p_idx = my_start; p_idx < my_end; ++p_idx) {{\n\
                             uint kv_v4_off = kv_v4_base + slot * kv_v4_stride;\n\
                             float dot_p = 0.0;\n\
                             if (i0 < n_vec4) dot_p += dot(q0, bf16x4_from_uvec2(kv_k_v4[kv_v4_off + i0]));\n\
                             if (i1 < n_vec4) dot_p += dot(q1, bf16x4_from_uvec2(kv_k_v4[kv_v4_off + i1]));\n\
                             float sc = subgroupAdd(dot_p) * pc.scale;\n\
                             float m_new = max(m_sg, sc);\n\
                             float alpha = (l_sg > 0.0) ? exp(m_sg - m_new) : 0.0;\n\
                             float pw = exp(sc - m_new);\n\
                             if (i0 < n_vec4) acc0 = fma(vec4(pw), bf16x4_from_uvec2(kv_v_v4[kv_v4_off + i0]), acc0 * alpha);\n\
                             if (i1 < n_vec4) acc1 = fma(vec4(pw), bf16x4_from_uvec2(kv_v_v4[kv_v4_off + i1]), acc1 * alpha);\n\
                             l_sg = l_sg * alpha + pw;\n\
                             m_sg = m_new;\n\
                             slot += 1u;\n\
                             if (use_ring && slot == pc.kv_cap) slot = 0u;\n\
                         }}\n\
                         if (i0 < n_vec4) {{\n\
                             uint d0 = o_base + (i0 << 2u);\n\
                             s_o[d0 + 0u] = acc0.x; s_o[d0 + 1u] = acc0.y;\n\
                             s_o[d0 + 2u] = acc0.z; s_o[d0 + 3u] = acc0.w;\n\
                         }}\n\
                         if (i1 < n_vec4) {{\n\
                             uint d1 = o_base + (i1 << 2u);\n\
                             s_o[d1 + 0u] = acc1.x; s_o[d1 + 1u] = acc1.y;\n\
                             s_o[d1 + 2u] = acc1.z; s_o[d1 + 3u] = acc1.w;\n\
                         }}\n\
                     }} else if (vec_ok && n_vec4 <= 4u * sg_size) {{\n\
                         uint q_v4_off = q_off >> 2u;\n\
                         uint kv_v4_base = kv_base >> 2u;\n\
                         uint kv_v4_stride = kv_stride >> 2u;\n\
                         uint i0 = lane;\n\
                         uint i1 = lane + sg_size;\n\
                         uint i2 = lane + sg_size * 2u;\n\
                         uint i3 = lane + sg_size * 3u;\n\
                         vec4 q0 = (i0 < n_vec4) ? bf16x4_from_uvec2(q_v4[q_v4_off + i0]) : vec4(0.0);\n\
                         vec4 q1 = (i1 < n_vec4) ? bf16x4_from_uvec2(q_v4[q_v4_off + i1]) : vec4(0.0);\n\
                         vec4 q2 = (i2 < n_vec4) ? bf16x4_from_uvec2(q_v4[q_v4_off + i2]) : vec4(0.0);\n\
                         vec4 q3 = (i3 < n_vec4) ? bf16x4_from_uvec2(q_v4[q_v4_off + i3]) : vec4(0.0);\n\
                         vec4 acc0 = vec4(0.0), acc1 = vec4(0.0), acc2 = vec4(0.0), acc3 = vec4(0.0);\n\
                         for (uint p_idx = my_start; p_idx < my_end; ++p_idx) {{\n\
                             uint kv_v4_off = kv_v4_base + slot * kv_v4_stride;\n\
                             float dot_p = 0.0;\n\
                             if (i0 < n_vec4) dot_p += dot(q0, bf16x4_from_uvec2(kv_k_v4[kv_v4_off + i0]));\n\
                             if (i1 < n_vec4) dot_p += dot(q1, bf16x4_from_uvec2(kv_k_v4[kv_v4_off + i1]));\n\
                             if (i2 < n_vec4) dot_p += dot(q2, bf16x4_from_uvec2(kv_k_v4[kv_v4_off + i2]));\n\
                             if (i3 < n_vec4) dot_p += dot(q3, bf16x4_from_uvec2(kv_k_v4[kv_v4_off + i3]));\n\
                             float sc = subgroupAdd(dot_p) * pc.scale;\n\
                             float m_new = max(m_sg, sc);\n\
                             float alpha = (l_sg > 0.0) ? exp(m_sg - m_new) : 0.0;\n\
                             float pw = exp(sc - m_new);\n\
                             if (i0 < n_vec4) acc0 = fma(vec4(pw), bf16x4_from_uvec2(kv_v_v4[kv_v4_off + i0]), acc0 * alpha);\n\
                             if (i1 < n_vec4) acc1 = fma(vec4(pw), bf16x4_from_uvec2(kv_v_v4[kv_v4_off + i1]), acc1 * alpha);\n\
                             if (i2 < n_vec4) acc2 = fma(vec4(pw), bf16x4_from_uvec2(kv_v_v4[kv_v4_off + i2]), acc2 * alpha);\n\
                             if (i3 < n_vec4) acc3 = fma(vec4(pw), bf16x4_from_uvec2(kv_v_v4[kv_v4_off + i3]), acc3 * alpha);\n\
                             l_sg = l_sg * alpha + pw;\n\
                             m_sg = m_new;\n\
                             slot += 1u;\n\
                             if (use_ring && slot == pc.kv_cap) slot = 0u;\n\
                         }}\n\
                         if (i0 < n_vec4) {{ uint d0 = o_base + (i0 << 2u); s_o[d0] = acc0.x; s_o[d0 + 1u] = acc0.y; s_o[d0 + 2u] = acc0.z; s_o[d0 + 3u] = acc0.w; }}\n\
                         if (i1 < n_vec4) {{ uint d1 = o_base + (i1 << 2u); s_o[d1] = acc1.x; s_o[d1 + 1u] = acc1.y; s_o[d1 + 2u] = acc1.z; s_o[d1 + 3u] = acc1.w; }}\n\
                         if (i2 < n_vec4) {{ uint d2 = o_base + (i2 << 2u); s_o[d2] = acc2.x; s_o[d2 + 1u] = acc2.y; s_o[d2 + 2u] = acc2.z; s_o[d2 + 3u] = acc2.w; }}\n\
                         if (i3 < n_vec4) {{ uint d3 = o_base + (i3 << 2u); s_o[d3] = acc3.x; s_o[d3 + 1u] = acc3.y; s_o[d3 + 2u] = acc3.z; s_o[d3 + 3u] = acc3.w; }}\n\
                     }} else {{\n\
                         for (uint d = lane; d < pc.head_dim; d += sg_size) s_o[o_base + d] = 0.0;\n\
                         for (uint p_idx = my_start; p_idx < my_end; ++p_idx) {{\n\
                             uint kv_off = kv_base + slot * kv_stride;\n\
                             float dot_p = 0.0;\n\
                             for (uint d = lane; d < pc.head_dim; d += sg_size) {{\n\
                                 dot_p = fma(bf16_to_f32(q[q_off + d]), bf16_to_f32(kv_k[kv_off + d]), dot_p);\n\
                             }}\n\
                             float sc = subgroupAdd(dot_p) * pc.scale;\n\
                             float m_new = max(m_sg, sc);\n\
                             float alpha = (l_sg > 0.0) ? exp(m_sg - m_new) : 0.0;\n\
                             float pw = exp(sc - m_new);\n\
                             for (uint d = lane; d < pc.head_dim; d += sg_size) {{\n\
                                 s_o[o_base + d] = fma(pw, bf16_to_f32(kv_v[kv_off + d]), s_o[o_base + d] * alpha);\n\
                             }}\n\
                             l_sg = l_sg * alpha + pw;\n\
                             m_sg = m_new;\n\
                             slot += 1u;\n\
                             if (use_ring && slot == pc.kv_cap) slot = 0u;\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 if (lane == 0u) {{ s_m[sg_id] = m_sg; s_l[sg_id] = l_sg; }}\n\
             }}\n\
             memoryBarrierShared(); barrier();\n\
         {epilogue}\
         }}"
    );
}

/// Emits Vulkan 1.3 GLSL 4.60 compute shader for [`AttentionSpec`].
#[expect(
    clippy::too_many_lines,
    reason = "Covers QkNormKvAppend (BF16/NVFP4, single/batched), GqaAttn, GqaSplitk, SplitkReduce, DsaKvAppend, MqaAttn, DflashQkNormKvAppend, DflashBlockAttn."
)]
pub(crate) fn emit_attention_desc_vulkan(out: &mut String, spec: &AttentionSpec) -> [u32; 3] {
    let params = spec.full_cuda_params();
    let is_batched = spec.batch_mode == AttentionBatchMode::BatchedIndirect;
    let needs_subgroups = matches!(spec.op, AttentionOp::GqaAttn)
        || (spec.op == AttentionOp::GqaSplitk && spec.kv_enc != QuantEncoding::Nvfp4);
    emit_vk_canonical_header_ex(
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
        needs_subgroups,
        |_, enc| glsl_buf_type(enc),
    );

    match spec.op {
        AttentionOp::QkNormKvAppend => {
            unreachable!("AttentionOp::QkNormKvAppend is lowered by BlockIr Phase 2A/2B")
        }
        AttentionOp::GqaAttn => {
            emit_vk_bf16_gqa_body(out, is_batched, false);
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
                             memoryBarrierShared(); barrier();\n\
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
                emit_vk_bf16_gqa_body(out, is_batched, true);
            }
        }
        AttentionOp::SplitkReduce => unreachable!("lowered by BlockIr Phase 2A"),
        AttentionOp::DflashQkNormKvAppend => {
            unreachable!("AttentionOp::DflashQkNormKvAppend is lowered by BlockIr Phase 2B")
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
                         memoryBarrierShared(); barrier();\n\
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
                         memoryBarrierShared(); barrier();\n\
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
        | AttentionOp::DsaIdxKNormAppend
        | AttentionOp::GqaAttnSink
        | AttentionOp::RopeInterleavedPartial
        | AttentionOp::SparseKvAttnSink
        | AttentionOp::IndexerScore => {
            unreachable!("AttentionOp is lowered by BlockIr")
        }
        AttentionOp::MqaAttn | AttentionOp::DsaIndexerScores | AttentionOp::DsaIndexerTopk => {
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
    let local_x = if spec.op == MoeOp::ExpertCsrGroup {
        256
    } else {
        128
    };
    emit_vk_canonical_header(
        out,
        &format!(
            "Canonical MoE IR ({}, weight={}, act={}) Vulkan GLSL 4.60",
            spec.op.keyword(),
            spec.weight_enc.keyword(),
            spec.activation.keyword()
        ),
        &params,
        local_x,
        1,
    );

    match spec.op {
        MoeOp::RouterTopK => match spec.router_mode {
            MoeRouterMode::SigmoidBias | MoeRouterMode::Softmax | MoeRouterMode::GroupTopk => {
                unreachable!("lowered by BlockIr")
            }
            MoeRouterMode::Softmax256 => {
                let _ = writeln!(
                    out,
                    "shared float s_probs[512];\n\
                     shared uint s_used[512];\n\
                     void main() {{\n\
                         uint r = gl_WorkGroupID.x;\n\
                         uint tid = gl_LocalInvocationID.x;\n\
                         if (r >= uint(pc.rows)) return;\n\
                         uint ne = 256u;\n\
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
                MoeActivation::Relu2 => "float p = max(val, 0.0); float out_v = p * p;",
                MoeActivation::SwiGlu | MoeActivation::ClampedSwiGlu => {
                    "float out_v = silu_f32(val);"
                }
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
                MoeWeightEnc::Bf16 => {
                    let _ = writeln!(
                        out,
                        "void main() {{\n\
                             uint n = gl_GlobalInvocationID.x;\n\
                             uint s = gl_WorkGroupID.y;\n\
                             uint t = gl_WorkGroupID.z;\n\
                             if (n >= pc.hidden_dim || s >= pc.topk || t >= pc.num_tokens) return;\n\
                             uint ts = t * pc.topk + s;\n\
                             uint e = topk_ids[ts];\n\
                             uint erow = e * pc.hidden_dim + n;\n\
                             float acc = 0.0;\n\
                             for (uint k = 0u; k < pc.latent_dim; ++k) {{\n\
                                 acc = fma(bf16_to_f32(w1[erow * pc.latent_dim + k]), bf16_to_f32(latent_in[t * pc.latent_dim + k]), acc);\n\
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
        MoeOp::ExpertGateUp if spec.batch_mode == MoeBatchMode::Csr => {
            emit_vk_moe_gate_up_csr(out, spec);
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
            MoeWeightEnc::Nvfp4Pe => {
                let clamp_stmt = if spec.activation == MoeActivation::ClampedSwiGlu {
                    "if (pc.swiglu_limit > 0.0) { ag = min(ag, pc.swiglu_limit); au = clamp(au, -pc.swiglu_limit, pc.swiglu_limit); }\n                         "
                } else {
                    ""
                };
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
                         ag *= w_gate_gs2[e];\n\
                         au *= w_up_gs2[e];\n\
                         {clamp_stmt}expert_hidden[ts * pc.inter_dim + n] = f32_to_bf16(silu_f32(ag) * au);\n\
                     }}"
                );
            }
            MoeWeightEnc::Mxfp4 => {
                let clamp_stmt = if spec.activation == MoeActivation::ClampedSwiGlu {
                    "if (pc.swiglu_limit > 0.0) { ag = min(ag, pc.swiglu_limit); au = clamp(au, -pc.swiglu_limit, pc.swiglu_limit); }\n                         "
                } else {
                    ""
                };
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
                         uint row_s = pc.hidden_dim >> 5u;\n\
                         uint erow = e * pc.inter_dim + n;\n\
                         float ag = 0.0, au = 0.0;\n\
                         for (uint b = 0u; b < row_s; ++b) {{\n\
                             float scg = ue8m0_to_f32(uint(w_gate_s[erow * row_s + b]));\n\
                             float scu = ue8m0_to_f32(uint(w_up_s[erow * row_s + b]));\n\
                             float bg = 0.0, bu = 0.0;\n\
                             for (uint j = 0u; j < 16u; ++j) {{\n\
                                 float xv0 = bf16_to_f32(x[t * pc.hidden_dim + b * 32u + 2u * j]);\n\
                                 float xv1 = bf16_to_f32(x[t * pc.hidden_dim + b * 32u + 2u * j + 1u]);\n\
                                 uint pkg = uint(w_gate_q[erow * row_q + b * 16u + j]);\n\
                                 uint pku = uint(w_up_q[erow * row_q + b * 16u + j]);\n\
                                 bg = fma(E2M1_LUT[pkg & 0xFu], xv0, bg);\n\
                                 bg = fma(E2M1_LUT[(pkg >> 4u) & 0xFu], xv1, bg);\n\
                                 bu = fma(E2M1_LUT[pku & 0xFu], xv0, bu);\n\
                                 bu = fma(E2M1_LUT[(pku >> 4u) & 0xFu], xv1, bu);\n\
                             }}\n\
                             ag = fma(scg, bg, ag);\n\
                             au = fma(scu, bu, au);\n\
                         }}\n\
                         {clamp_stmt}expert_hidden[ts * pc.inter_dim + n] = f32_to_bf16(silu_f32(ag) * au);\n\
                     }}"
                );
            }
            MoeWeightEnc::AbsVq4d256 => {
                let clamp_stmt = if spec.activation == MoeActivation::ClampedSwiGlu {
                    "if (pc.swiglu_limit > 0.0) { ag = min(ag, pc.swiglu_limit); au = clamp(au, -pc.swiglu_limit, pc.swiglu_limit); }\n                         "
                } else {
                    ""
                };
                let _ = writeln!(
                    out,
                    "shared float s_rot[256];\n\
                     void main() {{\n\
                         uint tid = gl_LocalInvocationID.x;\n\
                         uint n = gl_GlobalInvocationID.x;\n\
                         uint s = gl_WorkGroupID.y;\n\
                         uint t = gl_WorkGroupID.z;\n\
                         if (s >= pc.topk || t >= pc.num_tokens) return;\n\
                         uint ts = t * pc.topk + s;\n\
                         uint e = topk_ids[ts];\n\
                         uint n_chunks = pc.hidden_dim >> 8u;\n\
                         uint row_bytes = n_chunks * 96u;\n\
                         uint row_scales = pc.hidden_dim >> pc.group_shift;\n\
                         uint erow = e * pc.inter_dim + min(n, pc.inter_dim - 1u);\n\
                         float ag = 0.0, au = 0.0;\n\
                         for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                             uint c0 = ch << 8u;\n\
                             s_rot[tid] = bf16_to_f32(x[t * pc.hidden_dim + c0 + tid]);\n\
                             s_rot[tid + 128u] = bf16_to_f32(x[t * pc.hidden_dim + c0 + tid + 128u]);\n\
                             memoryBarrierShared(); barrier();\n\
                             for (uint st = 1u; st < 256u; st <<= 1u) {{\n\
                                 uint grp = tid / st;\n\
                                 uint off = tid - grp * st;\n\
                                 uint i0 = grp * (st << 1u) + off;\n\
                                 uint i1 = i0 + st;\n\
                                 float a = s_rot[i0], b = s_rot[i1];\n\
                                 s_rot[i0] = a + b;\n\
                                 s_rot[i1] = a - b;\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                             if (n < pc.inter_dim) {{\n\
                                 uint q_base = erow * row_bytes + ch * 96u;\n\
                                 for (uint ln = 0u; ln < 32u; ++ln) {{\n\
                                     uint s_idx = erow * row_scales + ((c0 + ln * 8u) >> pc.group_shift);\n\
                                     float gsc = unpackHalf2x16(uint(w_gate_s[s_idx])).x * 0.015625;\n\
                                     float usc = unpackHalf2x16(uint(w_up_s[s_idx])).x * 0.015625;\n\
                                     uint gi0 = uint(w_gate_q[q_base + ln * 2u]);\n\
                                     uint gi1 = uint(w_gate_q[q_base + ln * 2u + 1u]);\n\
                                     uint gsgn = uint(w_gate_q[q_base + 64u + ln]);\n\
                                     uint ui0 = uint(w_up_q[q_base + ln * 2u]);\n\
                                     uint ui1 = uint(w_up_q[q_base + ln * 2u + 1u]);\n\
                                     uint usgn = uint(w_up_q[q_base + 64u + ln]);\n\
                                     float sg = 0.0, su = 0.0;\n\
                                     for (uint j = 0u; j < 4u; ++j) {{\n\
                                         float xv0 = s_rot[ln * 8u + j] * 0.0625;\n\
                                         float xv1 = s_rot[ln * 8u + 4u + j] * 0.0625;\n\
                                         float gc0 = float(uint(cb_u8[gi0 * 4u + j]));\n\
                                         float gc1 = float(uint(cb_u8[gi1 * 4u + j]));\n\
                                         float uc0 = float(uint(cb_u8[ui0 * 4u + j]));\n\
                                         float uc1 = float(uint(cb_u8[ui1 * 4u + j]));\n\
                                         sg = fma((((gsgn >> j) & 1u) != 0u ? -gc0 : gc0), xv0, sg);\n\
                                         sg = fma((((gsgn >> (j + 4u)) & 1u) != 0u ? -gc1 : gc1), xv1, sg);\n\
                                         su = fma((((usgn >> j) & 1u) != 0u ? -uc0 : uc0), xv0, su);\n\
                                         su = fma((((usgn >> (j + 4u)) & 1u) != 0u ? -uc1 : uc1), xv1, su);\n\
                                     }}\n\
                                     ag = fma(sg, gsc, ag);\n\
                                     au = fma(su, usc, au);\n\
                                 }}\n\
                             }}\n\
                             memoryBarrierShared(); barrier();\n\
                         }}\n\
                         if (n < pc.inter_dim) {{\n\
                             {clamp_stmt}expert_hidden[ts * pc.inter_dim + n] = f32_to_bf16(silu_f32(ag) * au);\n\
                         }}\n\
                     }}"
                );
            }
            MoeWeightEnc::AbsVq4096 => {
                let clamp_stmt = if spec.activation == MoeActivation::ClampedSwiGlu {
                    "if (pc.swiglu_limit > 0.0) { ag = min(ag, pc.swiglu_limit); au = clamp(au, -pc.swiglu_limit, pc.swiglu_limit); }\n                         "
                } else {
                    ""
                };
                let _ = writeln!(
                    out,
                    "shared float s_rot[256];\n\
                     void main() {{\n\
                         uint tid = gl_LocalInvocationID.x;\n\
                         uint n = gl_GlobalInvocationID.x;\n\
                         uint s = gl_WorkGroupID.y;\n\
                         uint t = gl_WorkGroupID.z;\n\
                         if (s >= pc.topk || t >= pc.num_tokens) return;\n\
                         uint ts = t * pc.topk + s;\n\
                         uint e = topk_ids[ts];\n\
                         uint n_chunks = pc.hidden_dim >> 8u;\n\
                         uint row_bytes = n_chunks * 80u;\n\
                         uint row_scales = pc.hidden_dim >> pc.group_shift;\n\
                         uint erow = e * pc.inter_dim + min(n, pc.inter_dim - 1u);\n\
                         float ag = 0.0, au = 0.0;\n\
                         for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                             uint c0 = ch << 8u;\n\
                             s_rot[tid] = bf16_to_f32(x[t * pc.hidden_dim + c0 + tid]);\n\
                             s_rot[tid + 128u] = bf16_to_f32(x[t * pc.hidden_dim + c0 + tid + 128u]);\n\
                             memoryBarrierShared(); barrier();\n\
                             for (uint st = 1u; st < 256u; st <<= 1u) {{\n\
                                 uint grp = tid / st;\n\
                                 uint off = tid - grp * st;\n\
                                 uint i0 = grp * (st << 1u) + off;\n\
                                 uint i1 = i0 + st;\n\
                                 float a = s_rot[i0], b = s_rot[i1];\n\
                                 s_rot[i0] = a + b;\n\
                                 s_rot[i1] = a - b;\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                             if (n < pc.inter_dim) {{\n\
                                 uint q_base = erow * row_bytes + ch * 80u;\n\
                                 for (uint ln = 0u; ln < 32u; ++ln) {{\n\
                                     uint pair_off = (ln >> 1u) * 3u;\n\
                                     uint gidx = ((ln & 1u) != 0u)\n\
                                         ? ((uint(w_gate_q[q_base + pair_off + 1u]) >> 4u) | (uint(w_gate_q[q_base + pair_off + 2u]) << 4u))\n\
                                         : (uint(w_gate_q[q_base + pair_off]) | ((uint(w_gate_q[q_base + pair_off + 1u]) & 0xFu) << 8u));\n\
                                     uint gsgn = uint(w_gate_q[q_base + 48u + ln]);\n\
                                     uint uidx = ((ln & 1u) != 0u)\n\
                                         ? ((uint(w_up_q[q_base + pair_off + 1u]) >> 4u) | (uint(w_up_q[q_base + pair_off + 2u]) << 4u))\n\
                                         : (uint(w_up_q[q_base + pair_off]) | ((uint(w_up_q[q_base + pair_off + 1u]) & 0xFu) << 8u));\n\
                                     uint usgn = uint(w_up_q[q_base + 48u + ln]);\n\
                                     uint s_idx = erow * row_scales + ((c0 + ln * 8u) >> pc.group_shift);\n\
                                     float gsc = unpackHalf2x16(uint(w_gate_s[s_idx])).x * 0.015625;\n\
                                     float usc = unpackHalf2x16(uint(w_up_s[s_idx])).x * 0.015625;\n\
                                     float sg = 0.0, su = 0.0;\n\
                                     for (uint j = 0u; j < 8u; ++j) {{\n\
                                         float xv = s_rot[ln * 8u + j] * 0.0625;\n\
                                         float gc = float(uint(cb_u8[gidx * 8u + j]));\n\
                                         float uc = float(uint(cb_u8[uidx * 8u + j]));\n\
                                         sg = fma((((gsgn >> j) & 1u) != 0u ? -gc : gc), xv, sg);\n\
                                         su = fma((((usgn >> j) & 1u) != 0u ? -uc : uc), xv, su);\n\
                                     }}\n\
                                     ag = fma(sg, gsc, ag);\n\
                                     au = fma(su, usc, au);\n\
                                 }}\n\
                             }}\n\
                             memoryBarrierShared(); barrier();\n\
                         }}\n\
                         if (n < pc.inter_dim) {{\n\
                             {clamp_stmt}expert_hidden[ts * pc.inter_dim + n] = f32_to_bf16(silu_f32(ag) * au);\n\
                         }}\n\
                     }}"
                );
            }
            MoeWeightEnc::AbsVq8d256 | MoeWeightEnc::AbsVq8d16 => {
                let is_8d16 = spec.weight_enc == MoeWeightEnc::AbsVq8d16;
                let (ch_bytes, extract_gu) = if is_8d16 {
                    (
                        48u32,
                        "uint gnb = uint(w_gate_q[q_base + (ln >> 1u)]);\n\
                                     uint gidx = ((ln & 1u) != 0u) ? (gnb >> 4u) : (gnb & 0xFu);\n\
                                     uint gsgn = uint(w_gate_q[q_base + 16u + ln]);\n\
                                     uint unb = uint(w_up_q[q_base + (ln >> 1u)]);\n\
                                     uint uidx = ((ln & 1u) != 0u) ? (unb >> 4u) : (unb & 0xFu);\n\
                                     uint usgn = uint(w_up_q[q_base + 16u + ln]);",
                    )
                } else {
                    (
                        64u32,
                        "uint gidx = uint(w_gate_q[q_base + ln * 2u]);\n\
                                     uint gsgn = uint(w_gate_q[q_base + ln * 2u + 1u]);\n\
                                     uint uidx = uint(w_up_q[q_base + ln * 2u]);\n\
                                     uint usgn = uint(w_up_q[q_base + ln * 2u + 1u]);",
                    )
                };
                let clamp_stmt = if spec.activation == MoeActivation::ClampedSwiGlu {
                    "if (pc.swiglu_limit > 0.0) { ag = min(ag, pc.swiglu_limit); au = clamp(au, -pc.swiglu_limit, pc.swiglu_limit); }\n                         "
                } else {
                    ""
                };
                let _ = writeln!(
                    out,
                    "shared float s_rot[256];\n\
                     void main() {{\n\
                         uint tid = gl_LocalInvocationID.x;\n\
                         uint n = gl_GlobalInvocationID.x;\n\
                         uint s = gl_WorkGroupID.y;\n\
                         uint t = gl_WorkGroupID.z;\n\
                         if (s >= pc.topk || t >= pc.num_tokens) return;\n\
                         uint ts = t * pc.topk + s;\n\
                         uint e = topk_ids[ts];\n\
                         uint n_chunks = pc.hidden_dim >> 8u;\n\
                         uint row_bytes = n_chunks * {ch_bytes}u;\n\
                         uint row_scales = pc.hidden_dim >> pc.group_shift;\n\
                         uint erow = e * pc.inter_dim + min(n, pc.inter_dim - 1u);\n\
                         float ag = 0.0, au = 0.0;\n\
                         for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                             uint c0 = ch << 8u;\n\
                             s_rot[tid] = bf16_to_f32(x[t * pc.hidden_dim + c0 + tid]);\n\
                             s_rot[tid + 128u] = bf16_to_f32(x[t * pc.hidden_dim + c0 + tid + 128u]);\n\
                             memoryBarrierShared(); barrier();\n\
                             for (uint st = 1u; st < 256u; st <<= 1u) {{\n\
                                 uint grp = tid / st;\n\
                                 uint off = tid - grp * st;\n\
                                 uint i0 = grp * (st << 1u) + off;\n\
                                 uint i1 = i0 + st;\n\
                                 float a = s_rot[i0], b = s_rot[i1];\n\
                                 s_rot[i0] = a + b;\n\
                                 s_rot[i1] = a - b;\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                             if (n < pc.inter_dim) {{\n\
                                 uint q_base = erow * row_bytes + ch * {ch_bytes}u;\n\
                                 for (uint ln = 0u; ln < 32u; ++ln) {{\n\
                                     {extract_gu}\n\
                                     uint s_idx = erow * row_scales + ((c0 + ln * 8u) >> pc.group_shift);\n\
                                     float gsc = unpackHalf2x16(uint(w_gate_s[s_idx])).x * 0.015625;\n\
                                     float usc = unpackHalf2x16(uint(w_up_s[s_idx])).x * 0.015625;\n\
                                     float sg = 0.0, su = 0.0;\n\
                                     for (uint j = 0u; j < 8u; ++j) {{\n\
                                         float xv = s_rot[ln * 8u + j] * 0.0625;\n\
                                         float gc = float(uint(cb_u8[gidx * 8u + j]));\n\
                                         float uc = float(uint(cb_u8[uidx * 8u + j]));\n\
                                         sg = fma((((gsgn >> j) & 1u) != 0u ? -gc : gc), xv, sg);\n\
                                         su = fma((((usgn >> j) & 1u) != 0u ? -uc : uc), xv, su);\n\
                                     }}\n\
                                     ag = fma(sg, gsc, ag);\n\
                                     au = fma(su, usc, au);\n\
                                 }}\n\
                             }}\n\
                             memoryBarrierShared(); barrier();\n\
                         }}\n\
                         if (n < pc.inter_dim) {{\n\
                             {clamp_stmt}expert_hidden[ts * pc.inter_dim + n] = f32_to_bf16(silu_f32(ag) * au);\n\
                         }}\n\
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
        MoeOp::ExpertDownCombine if spec.batch_mode == MoeBatchMode::Csr => {
            emit_vk_moe_w2_combine_csr(out, spec);
        }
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
            MoeWeightEnc::Nvfp4Pe => {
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
                             float wt = topk_weights[ts] * w_gs2[e];\n\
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
            MoeWeightEnc::AbsVq4d256 => {
                let _ = writeln!(
                    out,
                    "shared float s_rot[256];\n\
                     void main() {{\n\
                         uint tid = gl_LocalInvocationID.x;\n\
                         uint d = gl_GlobalInvocationID.x;\n\
                         uint t = gl_WorkGroupID.y;\n\
                         if (t >= pc.num_tokens) return;\n\
                         uint n_chunks = pc.hidden_dim >> 8u;\n\
                         uint row_bytes = n_chunks * 96u;\n\
                         uint row_scales = pc.hidden_dim >> pc.group_shift;\n\
                         float tot = 0.0;\n\
                         for (uint s = 0u; s < pc.topk; ++s) {{\n\
                             uint ts = t * pc.topk + s;\n\
                             uint e = topk_ids[ts];\n\
                             float wt = topk_weights[ts];\n\
                             uint erow = e * pc.latent_dim + min(d, pc.latent_dim - 1u);\n\
                             float acc = 0.0;\n\
                             for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                                 uint c0 = ch << 8u;\n\
                                 s_rot[tid] = bf16_to_f32(expert_hidden[ts * pc.hidden_dim + c0 + tid]);\n\
                                 s_rot[tid + 128u] = bf16_to_f32(expert_hidden[ts * pc.hidden_dim + c0 + tid + 128u]);\n\
                                 memoryBarrierShared(); barrier();\n\
                                 for (uint st = 1u; st < 256u; st <<= 1u) {{\n\
                                     uint grp = tid / st;\n\
                                     uint off = tid - grp * st;\n\
                                     uint i0 = grp * (st << 1u) + off;\n\
                                     uint i1 = i0 + st;\n\
                                     float a = s_rot[i0], b = s_rot[i1];\n\
                                     s_rot[i0] = a + b;\n\
                                     s_rot[i1] = a - b;\n\
                                     memoryBarrierShared(); barrier();\n\
                                 }}\n\
                                 if (d < pc.latent_dim) {{\n\
                                     uint q_base = erow * row_bytes + ch * 96u;\n\
                                     for (uint ln = 0u; ln < 32u; ++ln) {{\n\
                                         uint s_idx = erow * row_scales + ((c0 + ln * 8u) >> pc.group_shift);\n\
                                         float sc = unpackHalf2x16(uint(w2_s[s_idx])).x * 0.015625;\n\
                                         uint i0 = uint(w2_q[q_base + ln * 2u]);\n\
                                         uint i1 = uint(w2_q[q_base + ln * 2u + 1u]);\n\
                                         uint sgn = uint(w2_q[q_base + 64u + ln]);\n\
                                         float sub = 0.0;\n\
                                         for (uint j = 0u; j < 4u; ++j) {{\n\
                                             float xv0 = s_rot[ln * 8u + j] * 0.0625;\n\
                                             float xv1 = s_rot[ln * 8u + 4u + j] * 0.0625;\n\
                                             float c0v = float(uint(cb_u8[i0 * 4u + j]));\n\
                                             float c1v = float(uint(cb_u8[i1 * 4u + j]));\n\
                                             sub = fma((((sgn >> j) & 1u) != 0u ? -c0v : c0v), xv0, sub);\n\
                                             sub = fma((((sgn >> (j + 4u)) & 1u) != 0u ? -c1v : c1v), xv1, sub);\n\
                                         }}\n\
                                         acc = fma(sub, sc, acc);\n\
                                     }}\n\
                                 }}\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                             tot = fma(wt, acc, tot);\n\
                         }}\n\
                         if (d < pc.latent_dim) {{\n\
                             latent_out[t * pc.latent_dim + d] = f32_to_bf16(tot);\n\
                         }}\n\
                     }}"
                );
            }
            MoeWeightEnc::AbsVq4096 => {
                let _ = writeln!(
                    out,
                    "shared float s_rot[256];\n\
                     void main() {{\n\
                         uint tid = gl_LocalInvocationID.x;\n\
                         uint d = gl_GlobalInvocationID.x;\n\
                         uint t = gl_WorkGroupID.y;\n\
                         if (t >= pc.num_tokens) return;\n\
                         uint n_chunks = pc.hidden_dim >> 8u;\n\
                         uint row_bytes = n_chunks * 80u;\n\
                         uint row_scales = pc.hidden_dim >> pc.group_shift;\n\
                         float tot = 0.0;\n\
                         for (uint s = 0u; s < pc.topk; ++s) {{\n\
                             uint ts = t * pc.topk + s;\n\
                             uint e = topk_ids[ts];\n\
                             float wt = topk_weights[ts];\n\
                             uint erow = e * pc.latent_dim + min(d, pc.latent_dim - 1u);\n\
                             float acc = 0.0;\n\
                             for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                                 uint c0 = ch << 8u;\n\
                                 s_rot[tid] = bf16_to_f32(expert_hidden[ts * pc.hidden_dim + c0 + tid]);\n\
                                 s_rot[tid + 128u] = bf16_to_f32(expert_hidden[ts * pc.hidden_dim + c0 + tid + 128u]);\n\
                                 memoryBarrierShared(); barrier();\n\
                                 for (uint st = 1u; st < 256u; st <<= 1u) {{\n\
                                     uint grp = tid / st;\n\
                                     uint off = tid - grp * st;\n\
                                     uint i0 = grp * (st << 1u) + off;\n\
                                     uint i1 = i0 + st;\n\
                                     float a = s_rot[i0], b = s_rot[i1];\n\
                                     s_rot[i0] = a + b;\n\
                                     s_rot[i1] = a - b;\n\
                                     memoryBarrierShared(); barrier();\n\
                                 }}\n\
                                 if (d < pc.latent_dim) {{\n\
                                     uint q_base = erow * row_bytes + ch * 80u;\n\
                                     for (uint ln = 0u; ln < 32u; ++ln) {{\n\
                                         uint pair_off = (ln >> 1u) * 3u;\n\
                                         uint idx = ((ln & 1u) != 0u)\n\
                                             ? ((uint(w2_q[q_base + pair_off + 1u]) >> 4u) | (uint(w2_q[q_base + pair_off + 2u]) << 4u))\n\
                                             : (uint(w2_q[q_base + pair_off]) | ((uint(w2_q[q_base + pair_off + 1u]) & 0xFu) << 8u));\n\
                                         uint sgn = uint(w2_q[q_base + 48u + ln]);\n\
                                         uint s_idx = erow * row_scales + ((c0 + ln * 8u) >> pc.group_shift);\n\
                                         float sc = unpackHalf2x16(uint(w2_s[s_idx])).x * 0.015625;\n\
                                         float sub = 0.0;\n\
                                         for (uint j = 0u; j < 8u; ++j) {{\n\
                                             float xv = s_rot[ln * 8u + j] * 0.0625;\n\
                                             float cv = float(uint(cb_u8[idx * 8u + j]));\n\
                                             sub = fma((((sgn >> j) & 1u) != 0u ? -cv : cv), xv, sub);\n\
                                         }}\n\
                                         acc = fma(sub, sc, acc);\n\
                                     }}\n\
                                 }}\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                             tot = fma(wt, acc, tot);\n\
                         }}\n\
                         if (d < pc.latent_dim) {{\n\
                             latent_out[t * pc.latent_dim + d] = f32_to_bf16(tot);\n\
                         }}\n\
                     }}"
                );
            }
            MoeWeightEnc::AbsVq8d256 | MoeWeightEnc::AbsVq8d16 => {
                let is_8d16 = spec.weight_enc == MoeWeightEnc::AbsVq8d16;
                let (ch_bytes, extract_q) = if is_8d16 {
                    (
                        48u32,
                        "uint nb = uint(w2_q[q_base + (ln >> 1u)]);\n\
                                         uint idx = ((ln & 1u) != 0u) ? (nb >> 4u) : (nb & 0xFu);\n\
                                         uint sgn = uint(w2_q[q_base + 16u + ln]);",
                    )
                } else {
                    (
                        64u32,
                        "uint idx = uint(w2_q[q_base + ln * 2u]);\n\
                                         uint sgn = uint(w2_q[q_base + ln * 2u + 1u]);",
                    )
                };
                let _ = writeln!(
                    out,
                    "shared float s_rot[256];\n\
                     void main() {{\n\
                         uint tid = gl_LocalInvocationID.x;\n\
                         uint d = gl_GlobalInvocationID.x;\n\
                         uint t = gl_WorkGroupID.y;\n\
                         if (t >= pc.num_tokens) return;\n\
                         uint n_chunks = pc.hidden_dim >> 8u;\n\
                         uint row_bytes = n_chunks * {ch_bytes}u;\n\
                         uint row_scales = pc.hidden_dim >> pc.group_shift;\n\
                         float tot = 0.0;\n\
                         for (uint s = 0u; s < pc.topk; ++s) {{\n\
                             uint ts = t * pc.topk + s;\n\
                             uint e = topk_ids[ts];\n\
                             float wt = topk_weights[ts];\n\
                             uint erow = e * pc.latent_dim + min(d, pc.latent_dim - 1u);\n\
                             float acc = 0.0;\n\
                             for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                                 uint c0 = ch << 8u;\n\
                                 s_rot[tid] = bf16_to_f32(expert_hidden[ts * pc.hidden_dim + c0 + tid]);\n\
                                 s_rot[tid + 128u] = bf16_to_f32(expert_hidden[ts * pc.hidden_dim + c0 + tid + 128u]);\n\
                                 memoryBarrierShared(); barrier();\n\
                                 for (uint st = 1u; st < 256u; st <<= 1u) {{\n\
                                     uint grp = tid / st;\n\
                                     uint off = tid - grp * st;\n\
                                     uint i0 = grp * (st << 1u) + off;\n\
                                     uint i1 = i0 + st;\n\
                                     float a = s_rot[i0], b = s_rot[i1];\n\
                                     s_rot[i0] = a + b;\n\
                                     s_rot[i1] = a - b;\n\
                                     memoryBarrierShared(); barrier();\n\
                                 }}\n\
                                 if (d < pc.latent_dim) {{\n\
                                     uint q_base = erow * row_bytes + ch * {ch_bytes}u;\n\
                                     for (uint ln = 0u; ln < 32u; ++ln) {{\n\
                                         {extract_q}\n\
                                         uint s_idx = erow * row_scales + ((c0 + ln * 8u) >> pc.group_shift);\n\
                                         float sc = unpackHalf2x16(uint(w2_s[s_idx])).x * 0.015625;\n\
                                         float sub = 0.0;\n\
                                         for (uint j = 0u; j < 8u; ++j) {{\n\
                                             float xv = s_rot[ln * 8u + j] * 0.0625;\n\
                                             float cv = float(uint(cb_u8[idx * 8u + j]));\n\
                                             sub = fma((((sgn >> j) & 1u) != 0u ? -cv : cv), xv, sub);\n\
                                         }}\n\
                                         acc = fma(sub, sc, acc);\n\
                                     }}\n\
                                 }}\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                             tot = fma(wt, acc, tot);\n\
                         }}\n\
                         if (d < pc.latent_dim) {{\n\
                             latent_out[t * pc.latent_dim + d] = f32_to_bf16(tot);\n\
                         }}\n\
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
        MoeOp::ExpertCsrGroup => {
            let _ = writeln!(
                out,
                "shared uint s_counts[512];\n\
                 shared uint s_offsets[512];\n\
                 shared uint s_num_unique;\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint n_exp = min(pc.num_experts, 512u);\n\
                     s_counts[tid] = 0u;\n\
                     s_counts[tid + 256u] = 0u;\n\
                     memoryBarrierShared(); barrier();\n\
                     for (uint i = tid; i < pc.total_slots; i += 256u) {{\n\
                         uint e = topk_ids[i];\n\
                         if (e < n_exp) atomicAdd(s_counts[e], 1u);\n\
                     }}\n\
                     memoryBarrierShared(); barrier();\n\
                     if (tid == 0u) {{\n\
                         uint u = 0u;\n\
                         uint off = 0u;\n\
                         for (uint e = 0u; e < n_exp; ++e) {{\n\
                             uint c = s_counts[e];\n\
                             if (c > 0u) {{\n\
                                 unique_expert_ids[u] = e;\n\
                                 csr_offsets[u] = off;\n\
                                 s_offsets[e] = off;\n\
                                 u += 1u;\n\
                                 off += c;\n\
                             }}\n\
                         }}\n\
                         csr_offsets[u] = off;\n\
                         num_unique_out[0] = u;\n\
                         s_num_unique = u;\n\
                     }}\n\
                     memoryBarrierShared(); barrier();\n\
                     if (pc.total_slots <= 1024u) {{\n\
                         if (tid == 0u) {{\n\
                             for (uint i = 0u; i < pc.total_slots; ++i) {{\n\
                                 uint e = topk_ids[i];\n\
                                 if (e < n_exp) {{\n\
                                     uint pos = s_offsets[e];\n\
                                     s_offsets[e] = pos + 1u;\n\
                                     sorted_tok_slot[pos] = i;\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }} else {{\n\
                         for (uint i = tid; i < pc.total_slots; i += 256u) {{\n\
                             uint e = topk_ids[i];\n\
                             if (e < n_exp) {{\n\
                                 uint pos = atomicAdd(s_offsets[e], 1u);\n\
                                 sorted_tok_slot[pos] = i;\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     groupMemoryBarrier(); barrier();\n\
                     if (pc.total_slots > 1024u) {{\n\
                         uint nu = s_num_unique;\n\
                         for (uint u = tid; u < nu; u += 256u) {{\n\
                             uint lo = csr_offsets[u];\n\
                             uint hi = csr_offsets[u + 1u];\n\
                             for (uint a = lo + 1u; a < hi; ++a) {{\n\
                                 uint key = sorted_tok_slot[a];\n\
                                 uint b = a;\n\
                                 while (b > lo && sorted_tok_slot[b - 1u] > key) {{\n\
                                     sorted_tok_slot[b] = sorted_tok_slot[b - 1u];\n\
                                     b -= 1u;\n\
                                 }}\n\
                                 sorted_tok_slot[b] = key;\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}"
            );
        }
    }
    [1, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits Vulkan GLSL 4.60 CSR Gate+Up+SwiGLU for NVFP4-PE, MXFP4, AbsVQ-4D256, and AbsVQ-8D4096."
)]
fn emit_vk_moe_gate_up_csr(out: &mut String, spec: &MoeSpec) {
    let clamp_stmt = if spec.activation == MoeActivation::ClampedSwiGlu {
        "if (pc.swiglu_limit > 0.0) { ag = min(ag, pc.swiglu_limit); au = clamp(au, -pc.swiglu_limit, pc.swiglu_limit); }\n"
    } else {
        ""
    };
    match spec.weight_enc {
        MoeWeightEnc::Nvfp4Pe => {
            let _ = writeln!(
                out,
                "shared float s_ag[128];\n\
                 shared float s_au[128];\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint grp = tid >> 5u;\n\
                     uint lane = tid & 31u;\n\
                     uint out_n = gl_WorkGroupID.x * 4u + grp;\n\
                     uint u = gl_WorkGroupID.y;\n\
                     if (u >= num_unique_out[0] || pc.num_tokens == 0u || pc.topk == 0u) return;\n\
                     uint e = unique_expert_ids[u];\n\
                     uint start = csr_offsets[u];\n\
                     uint end = csr_offsets[u + 1u];\n\
                     uint row_q = pc.hidden_dim >> 1u;\n\
                     uint row_s = pc.hidden_dim >> 4u;\n\
                     uint erow = e * pc.inter_dim + min(out_n, pc.inter_dim - 1u);\n\
                     for (uint p = start; p < end; ++p) {{\n\
                         uint ts = sorted_tok_slot[p];\n\
                         uint tok = ts / pc.topk;\n\
                         float ag = 0.0, au = 0.0;\n\
                         if (out_n < pc.inter_dim) {{\n\
                             for (uint b = lane; b < row_s; b += 32u) {{\n\
                                 float scg = e4m3_to_f32(uint(w_gate_s[erow * row_s + b]));\n\
                                 float scu = e4m3_to_f32(uint(w_up_s[erow * row_s + b]));\n\
                                 float bg = 0.0, bu = 0.0;\n\
                                 for (uint j = 0u; j < 8u; ++j) {{\n\
                                     float xv0 = bf16_to_f32(x[tok * pc.hidden_dim + b * 16u + 2u * j]);\n\
                                     float xv1 = bf16_to_f32(x[tok * pc.hidden_dim + b * 16u + 2u * j + 1u]);\n\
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
                         }}\n\
                         s_ag[tid] = ag; s_au[tid] = au;\n\
                         memoryBarrierShared(); barrier();\n\
                         if (lane == 0u && out_n < pc.inter_dim) {{\n\
                             float sg = 0.0, su = 0.0;\n\
                             for (uint i = 0u; i < 32u; ++i) {{ sg += s_ag[grp * 32u + i]; su += s_au[grp * 32u + i]; }}\n\
                             ag = sg * w_gate_gs2[e]; au = su * w_up_gs2[e];\n\
                             {clamp_stmt}expert_hidden[ts * pc.inter_dim + out_n] = f32_to_bf16(silu_f32(ag) * au);\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
                 }}"
            );
        }
        MoeWeightEnc::Mxfp4 => {
            let _ = writeln!(
                out,
                "shared float s_ag[128];\n\
                 shared float s_au[128];\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint grp = tid >> 5u;\n\
                     uint lane = tid & 31u;\n\
                     uint out_n = gl_WorkGroupID.x * 4u + grp;\n\
                     uint u = gl_WorkGroupID.y;\n\
                     if (u >= num_unique_out[0] || pc.num_tokens == 0u || pc.topk == 0u) return;\n\
                     uint e = unique_expert_ids[u];\n\
                     uint start = csr_offsets[u];\n\
                     uint end = csr_offsets[u + 1u];\n\
                     uint row_q = pc.hidden_dim >> 1u;\n\
                     uint row_s = pc.hidden_dim >> 5u;\n\
                     uint erow = e * pc.inter_dim + min(out_n, pc.inter_dim - 1u);\n\
                     for (uint p = start; p < end; ++p) {{\n\
                         uint ts = sorted_tok_slot[p];\n\
                         uint tok = ts / pc.topk;\n\
                         float ag = 0.0, au = 0.0;\n\
                         if (out_n < pc.inter_dim) {{\n\
                             for (uint b = lane; b < row_s; b += 32u) {{\n\
                                 float scg = ue8m0_to_f32(uint(w_gate_s[erow * row_s + b]));\n\
                                 float scu = ue8m0_to_f32(uint(w_up_s[erow * row_s + b]));\n\
                                 float bg = 0.0, bu = 0.0;\n\
                                 for (uint j = 0u; j < 16u; ++j) {{\n\
                                     float xv0 = bf16_to_f32(x[tok * pc.hidden_dim + b * 32u + 2u * j]);\n\
                                     float xv1 = bf16_to_f32(x[tok * pc.hidden_dim + b * 32u + 2u * j + 1u]);\n\
                                     uint pkg = uint(w_gate_q[erow * row_q + b * 16u + j]);\n\
                                     uint pku = uint(w_up_q[erow * row_q + b * 16u + j]);\n\
                                     bg = fma(E2M1_LUT[pkg & 0xFu], xv0, bg);\n\
                                     bg = fma(E2M1_LUT[(pkg >> 4u) & 0xFu], xv1, bg);\n\
                                     bu = fma(E2M1_LUT[pku & 0xFu], xv0, bu);\n\
                                     bu = fma(E2M1_LUT[(pku >> 4u) & 0xFu], xv1, bu);\n\
                                 }}\n\
                                 ag = fma(scg, bg, ag);\n\
                                 au = fma(scu, bu, au);\n\
                             }}\n\
                         }}\n\
                         s_ag[tid] = ag; s_au[tid] = au;\n\
                         memoryBarrierShared(); barrier();\n\
                         if (lane == 0u && out_n < pc.inter_dim) {{\n\
                             float sg = 0.0, su = 0.0;\n\
                             for (uint i = 0u; i < 32u; ++i) {{ sg += s_ag[grp * 32u + i]; su += s_au[grp * 32u + i]; }}\n\
                             ag = sg; au = su;\n\
                             {clamp_stmt}expert_hidden[ts * pc.inter_dim + out_n] = f32_to_bf16(silu_f32(ag) * au);\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
                 }}"
            );
        }
        MoeWeightEnc::AbsVq4d256 => {
            let _ = writeln!(
                out,
                "shared float s_rot[256];\n\
                 shared float s_ag[128];\n\
                 shared float s_au[128];\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint grp = tid >> 5u;\n\
                     uint lane = tid & 31u;\n\
                     uint out_n = gl_WorkGroupID.x * 4u + grp;\n\
                     uint u = gl_WorkGroupID.y;\n\
                     if (u >= num_unique_out[0] || pc.num_tokens == 0u || pc.topk == 0u) return;\n\
                     uint e = unique_expert_ids[u];\n\
                     uint start = csr_offsets[u];\n\
                     uint end = csr_offsets[u + 1u];\n\
                     uint n_chunks = pc.hidden_dim >> 8u;\n\
                     uint row_bytes = n_chunks * 96u;\n\
                     uint row_scales = pc.hidden_dim >> pc.group_shift;\n\
                     uint erow = e * pc.inter_dim + min(out_n, pc.inter_dim - 1u);\n\
                     for (uint p = start; p < end; ++p) {{\n\
                         uint ts = sorted_tok_slot[p];\n\
                         uint tok = ts / pc.topk;\n\
                         float ag = 0.0, au = 0.0;\n\
                         for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                             uint c0 = ch << 8u;\n\
                             s_rot[tid] = bf16_to_f32(x[tok * pc.hidden_dim + c0 + tid]);\n\
                             s_rot[tid + 128u] = bf16_to_f32(x[tok * pc.hidden_dim + c0 + tid + 128u]);\n\
                             memoryBarrierShared(); barrier();\n\
                             if (pc.pre_rotated == 0u) {{\n\
                                 for (uint st = 1u; st < 256u; st <<= 1u) {{\n\
                                     uint g = tid / st;\n\
                                     uint off = tid - g * st;\n\
                                     uint i0 = g * (st << 1u) + off;\n\
                                     uint i1 = i0 + st;\n\
                                     float a = s_rot[i0], b = s_rot[i1];\n\
                                     s_rot[i0] = a + b;\n\
                                     s_rot[i1] = a - b;\n\
                                     memoryBarrierShared(); barrier();\n\
                                 }}\n\
                             }}\n\
                             if (out_n < pc.inter_dim) {{\n\
                                 uint q_base = erow * row_bytes + ch * 96u;\n\
                                 uint s_idx = erow * row_scales + ((c0 + lane * 8u) >> pc.group_shift);\n\
                                 float gsc = unpackHalf2x16(uint(w_gate_s[s_idx])).x * 0.015625;\n\
                                 float usc = unpackHalf2x16(uint(w_up_s[s_idx])).x * 0.015625;\n\
                                 uint gi0 = uint(w_gate_q[q_base + lane * 2u]);\n\
                                 uint gi1 = uint(w_gate_q[q_base + lane * 2u + 1u]);\n\
                                 uint gsgn = uint(w_gate_q[q_base + 64u + lane]);\n\
                                 uint ui0 = uint(w_up_q[q_base + lane * 2u]);\n\
                                 uint ui1 = uint(w_up_q[q_base + lane * 2u + 1u]);\n\
                                 uint usgn = uint(w_up_q[q_base + 64u + lane]);\n\
                                 float xmul = (pc.pre_rotated == 0u) ? 0.0625 : 1.0;\n\
                                 float sg = 0.0, su = 0.0;\n\
                                 for (uint j = 0u; j < 4u; ++j) {{\n\
                                     float xv0 = s_rot[lane * 8u + j] * xmul;\n\
                                     float xv1 = s_rot[lane * 8u + 4u + j] * xmul;\n\
                                     float gc0 = float(uint(cb_u8[gi0 * 4u + j]));\n\
                                     float gc1 = float(uint(cb_u8[gi1 * 4u + j]));\n\
                                     float uc0 = float(uint(cb_u8[ui0 * 4u + j]));\n\
                                     float uc1 = float(uint(cb_u8[ui1 * 4u + j]));\n\
                                     sg = fma((((gsgn >> j) & 1u) != 0u ? -gc0 : gc0), xv0, sg);\n\
                                     sg = fma((((gsgn >> (j + 4u)) & 1u) != 0u ? -gc1 : gc1), xv1, sg);\n\
                                     su = fma((((usgn >> j) & 1u) != 0u ? -uc0 : uc0), xv0, su);\n\
                                     su = fma((((usgn >> (j + 4u)) & 1u) != 0u ? -uc1 : uc1), xv1, su);\n\
                                 }}\n\
                                 ag = fma(sg, gsc, ag);\n\
                                 au = fma(su, usc, au);\n\
                             }}\n\
                             memoryBarrierShared(); barrier();\n\
                         }}\n\
                         s_ag[tid] = ag; s_au[tid] = au;\n\
                         memoryBarrierShared(); barrier();\n\
                         if (lane == 0u && out_n < pc.inter_dim) {{\n\
                             float sg = 0.0, su = 0.0;\n\
                             for (uint i = 0u; i < 32u; ++i) {{ sg += s_ag[grp * 32u + i]; su += s_au[grp * 32u + i]; }}\n\
                             ag = sg; au = su;\n\
                             {clamp_stmt}expert_hidden[ts * pc.inter_dim + out_n] = f32_to_bf16(silu_f32(ag) * au);\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
                 }}"
            );
        }
        MoeWeightEnc::AbsVq4096 => {
            let _ = writeln!(
                out,
                "shared float s_rot[256];\n\
                 shared float s_ag[128];\n\
                 shared float s_au[128];\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint grp = tid >> 5u;\n\
                     uint lane = tid & 31u;\n\
                     uint out_n = gl_WorkGroupID.x * 4u + grp;\n\
                     uint u = gl_WorkGroupID.y;\n\
                     if (u >= num_unique_out[0] || pc.num_tokens == 0u || pc.topk == 0u) return;\n\
                     uint e = unique_expert_ids[u];\n\
                     uint start = csr_offsets[u];\n\
                     uint end = csr_offsets[u + 1u];\n\
                     uint n_chunks = pc.hidden_dim >> 8u;\n\
                     uint row_bytes = n_chunks * 80u;\n\
                     uint row_scales = pc.hidden_dim >> pc.group_shift;\n\
                     uint erow = e * pc.inter_dim + min(out_n, pc.inter_dim - 1u);\n\
                     uint pair_off = (lane >> 1u) * 3u;\n\
                     for (uint p = start; p < end; ++p) {{\n\
                         uint ts = sorted_tok_slot[p];\n\
                         uint tok = ts / pc.topk;\n\
                         float ag = 0.0, au = 0.0;\n\
                         for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                             uint c0 = ch << 8u;\n\
                             s_rot[tid] = bf16_to_f32(x[tok * pc.hidden_dim + c0 + tid]);\n\
                             s_rot[tid + 128u] = bf16_to_f32(x[tok * pc.hidden_dim + c0 + tid + 128u]);\n\
                             memoryBarrierShared(); barrier();\n\
                             if (pc.pre_rotated == 0u) {{\n\
                                 for (uint st = 1u; st < 256u; st <<= 1u) {{\n\
                                     uint g = tid / st;\n\
                                     uint off = tid - g * st;\n\
                                     uint i0 = g * (st << 1u) + off;\n\
                                     uint i1 = i0 + st;\n\
                                     float a = s_rot[i0], b = s_rot[i1];\n\
                                     s_rot[i0] = a + b;\n\
                                     s_rot[i1] = a - b;\n\
                                     memoryBarrierShared(); barrier();\n\
                                 }}\n\
                             }}\n\
                             if (out_n < pc.inter_dim) {{\n\
                                 uint q_base = erow * row_bytes + ch * 80u;\n\
                                 uint gidx = ((lane & 1u) != 0u)\n\
                                     ? ((uint(w_gate_q[q_base + pair_off + 1u]) >> 4u) | (uint(w_gate_q[q_base + pair_off + 2u]) << 4u))\n\
                                     : (uint(w_gate_q[q_base + pair_off]) | ((uint(w_gate_q[q_base + pair_off + 1u]) & 0xFu) << 8u));\n\
                                 uint gsgn = uint(w_gate_q[q_base + 48u + lane]);\n\
                                 uint uidx = ((lane & 1u) != 0u)\n\
                                     ? ((uint(w_up_q[q_base + pair_off + 1u]) >> 4u) | (uint(w_up_q[q_base + pair_off + 2u]) << 4u))\n\
                                     : (uint(w_up_q[q_base + pair_off]) | ((uint(w_up_q[q_base + pair_off + 1u]) & 0xFu) << 8u));\n\
                                 uint usgn = uint(w_up_q[q_base + 48u + lane]);\n\
                                 uint s_idx = erow * row_scales + ((c0 + lane * 8u) >> pc.group_shift);\n\
                                 float gsc = unpackHalf2x16(uint(w_gate_s[s_idx])).x * 0.015625;\n\
                                 float usc = unpackHalf2x16(uint(w_up_s[s_idx])).x * 0.015625;\n\
                                 float xmul = (pc.pre_rotated == 0u) ? 0.0625 : 1.0;\n\
                                 float sg = 0.0, su = 0.0;\n\
                                 for (uint j = 0u; j < 8u; ++j) {{\n\
                                     float xv = s_rot[lane * 8u + j] * xmul;\n\
                                     float gc = float(uint(cb_u8[gidx * 8u + j]));\n\
                                     float uc = float(uint(cb_u8[uidx * 8u + j]));\n\
                                     sg = fma((((gsgn >> j) & 1u) != 0u ? -gc : gc), xv, sg);\n\
                                     su = fma((((usgn >> j) & 1u) != 0u ? -uc : uc), xv, su);\n\
                                 }}\n\
                                 ag = fma(sg, gsc, ag);\n\
                                 au = fma(su, usc, au);\n\
                             }}\n\
                             memoryBarrierShared(); barrier();\n\
                         }}\n\
                         s_ag[tid] = ag; s_au[tid] = au;\n\
                         memoryBarrierShared(); barrier();\n\
                         if (lane == 0u && out_n < pc.inter_dim) {{\n\
                             float sg = 0.0, su = 0.0;\n\
                             for (uint i = 0u; i < 32u; ++i) {{ sg += s_ag[grp * 32u + i]; su += s_au[grp * 32u + i]; }}\n\
                             ag = sg; au = su;\n\
                             {clamp_stmt}expert_hidden[ts * pc.inter_dim + out_n] = f32_to_bf16(silu_f32(ag) * au);\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
                 }}"
            );
        }
        MoeWeightEnc::AbsVq8d256 | MoeWeightEnc::AbsVq8d16 => {
            let is_8d16 = spec.weight_enc == MoeWeightEnc::AbsVq8d16;
            let (ch_bytes, extract_gu) = if is_8d16 {
                (
                    48u32,
                    "uint gnb = uint(w_gate_q[q_base + (lane >> 1u)]);\n\
                                 uint gidx = ((lane & 1u) != 0u) ? (gnb >> 4u) : (gnb & 0xFu);\n\
                                 uint gsgn = uint(w_gate_q[q_base + 16u + lane]);\n\
                                 uint unb = uint(w_up_q[q_base + (lane >> 1u)]);\n\
                                 uint uidx = ((lane & 1u) != 0u) ? (unb >> 4u) : (unb & 0xFu);\n\
                                 uint usgn = uint(w_up_q[q_base + 16u + lane]);",
                )
            } else {
                (
                    64u32,
                    "uint gidx = uint(w_gate_q[q_base + lane * 2u]);\n\
                                 uint gsgn = uint(w_gate_q[q_base + lane * 2u + 1u]);\n\
                                 uint uidx = uint(w_up_q[q_base + lane * 2u]);\n\
                                 uint usgn = uint(w_up_q[q_base + lane * 2u + 1u]);",
                )
            };
            let _ = writeln!(
                out,
                "shared float s_rot[256];\n\
                 shared float s_ag[128];\n\
                 shared float s_au[128];\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint grp = tid >> 5u;\n\
                     uint lane = tid & 31u;\n\
                     uint out_n = gl_WorkGroupID.x * 4u + grp;\n\
                     uint u = gl_WorkGroupID.y;\n\
                     if (u >= num_unique_out[0] || pc.num_tokens == 0u || pc.topk == 0u) return;\n\
                     uint e = unique_expert_ids[u];\n\
                     uint start = csr_offsets[u];\n\
                     uint end = csr_offsets[u + 1u];\n\
                     uint n_chunks = pc.hidden_dim >> 8u;\n\
                     uint row_bytes = n_chunks * {ch_bytes}u;\n\
                     uint row_scales = pc.hidden_dim >> pc.group_shift;\n\
                     uint erow = e * pc.inter_dim + min(out_n, pc.inter_dim - 1u);\n\
                     for (uint p = start; p < end; ++p) {{\n\
                         uint ts = sorted_tok_slot[p];\n\
                         uint tok = ts / pc.topk;\n\
                         float ag = 0.0, au = 0.0;\n\
                         for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                             uint c0 = ch << 8u;\n\
                             s_rot[tid] = bf16_to_f32(x[tok * pc.hidden_dim + c0 + tid]);\n\
                             s_rot[tid + 128u] = bf16_to_f32(x[tok * pc.hidden_dim + c0 + tid + 128u]);\n\
                             memoryBarrierShared(); barrier();\n\
                             if (pc.pre_rotated == 0u) {{\n\
                                 for (uint st = 1u; st < 256u; st <<= 1u) {{\n\
                                     uint g = tid / st;\n\
                                     uint off = tid - g * st;\n\
                                     uint i0 = g * (st << 1u) + off;\n\
                                     uint i1 = i0 + st;\n\
                                     float a = s_rot[i0], b = s_rot[i1];\n\
                                     s_rot[i0] = a + b;\n\
                                     s_rot[i1] = a - b;\n\
                                     memoryBarrierShared(); barrier();\n\
                                 }}\n\
                             }}\n\
                             if (out_n < pc.inter_dim) {{\n\
                                 uint q_base = erow * row_bytes + ch * {ch_bytes}u;\n\
                                 {extract_gu}\n\
                                 uint s_idx = erow * row_scales + ((c0 + lane * 8u) >> pc.group_shift);\n\
                                 float gsc = unpackHalf2x16(uint(w_gate_s[s_idx])).x * 0.015625;\n\
                                 float usc = unpackHalf2x16(uint(w_up_s[s_idx])).x * 0.015625;\n\
                                 float xmul = (pc.pre_rotated == 0u) ? 0.0625 : 1.0;\n\
                                 float sg = 0.0, su = 0.0;\n\
                                 for (uint j = 0u; j < 8u; ++j) {{\n\
                                     float xv = s_rot[lane * 8u + j] * xmul;\n\
                                     float gc = float(uint(cb_u8[gidx * 8u + j]));\n\
                                     float uc = float(uint(cb_u8[uidx * 8u + j]));\n\
                                     sg = fma((((gsgn >> j) & 1u) != 0u ? -gc : gc), xv, sg);\n\
                                     su = fma((((usgn >> j) & 1u) != 0u ? -uc : uc), xv, su);\n\
                                 }}\n\
                                 ag = fma(sg, gsc, ag);\n\
                                 au = fma(su, usc, au);\n\
                             }}\n\
                             memoryBarrierShared(); barrier();\n\
                         }}\n\
                         s_ag[tid] = ag; s_au[tid] = au;\n\
                         memoryBarrierShared(); barrier();\n\
                         if (lane == 0u && out_n < pc.inter_dim) {{\n\
                             float sg = 0.0, su = 0.0;\n\
                             for (uint i = 0u; i < 32u; ++i) {{ sg += s_ag[grp * 32u + i]; su += s_au[grp * 32u + i]; }}\n\
                             ag = sg; au = su;\n\
                             {clamp_stmt}expert_hidden[ts * pc.inter_dim + out_n] = f32_to_bf16(silu_f32(ag) * au);\n\
                         }}\n\
                         memoryBarrierShared(); barrier();\n\
                     }}\n\
                 }}"
            );
        }
        _ => {
            let _ = writeln!(out, "void main() {{}}");
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits Vulkan GLSL 4.60 0-atomic deterministic CSR W2+Combine for NVFP4-PE, MXFP4, AbsVQ-4D256, and AbsVQ-8D4096."
)]
fn emit_vk_moe_w2_combine_csr(out: &mut String, spec: &MoeSpec) {
    match spec.weight_enc {
        MoeWeightEnc::Nvfp4Pe => {
            let _ = writeln!(
                out,
                "shared float s_tot[4][8];\n\
                 shared float s_acc[128];\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint grp = tid >> 5u;\n\
                     uint lane = tid & 31u;\n\
                     uint out_d = gl_WorkGroupID.x * 4u + grp;\n\
                     uint t_base = gl_WorkGroupID.y * 8u;\n\
                     if (t_base >= pc.num_tokens || pc.topk == 0u) return;\n\
                     uint tc = min(8u, pc.num_tokens - t_base);\n\
                     uint t_end = t_base + tc;\n\
                     if (lane < 8u) s_tot[grp][lane] = 0.0;\n\
                     memoryBarrierShared(); barrier();\n\
                     uint n_uniq = num_unique_out[0];\n\
                     uint row_q = pc.hidden_dim >> 1u;\n\
                     uint row_s = pc.hidden_dim >> 4u;\n\
                     for (uint u = 0u; u < n_uniq; ++u) {{\n\
                         uint e = unique_expert_ids[u];\n\
                         uint start = csr_offsets[u];\n\
                         uint end = csr_offsets[u + 1u];\n\
                         uint erow = e * pc.latent_dim + min(out_d, pc.latent_dim - 1u);\n\
                         float gs = w_gs2[e];\n\
                         for (uint p = start; p < end; ++p) {{\n\
                             uint ts = sorted_tok_slot[p];\n\
                             uint tok = ts / pc.topk;\n\
                             if (tok >= t_base && tok < t_end) {{\n\
                                 float acc = 0.0;\n\
                                 if (out_d < pc.latent_dim) {{\n\
                                     for (uint b = lane; b < row_s; b += 32u) {{\n\
                                         float sc = e4m3_to_f32(uint(w2_s[erow * row_s + b]));\n\
                                         float bsum = 0.0;\n\
                                         for (uint j = 0u; j < 8u; ++j) {{\n\
                                             uint pk = uint(w2_q[erow * row_q + b * 8u + j]);\n\
                                             bsum = fma(E2M1_LUT[pk & 0xFu], bf16_to_f32(expert_hidden[ts * pc.hidden_dim + b * 16u + 2u * j]), bsum);\n\
                                             bsum = fma(E2M1_LUT[(pk >> 4u) & 0xFu], bf16_to_f32(expert_hidden[ts * pc.hidden_dim + b * 16u + 2u * j + 1u]), bsum);\n\
                                         }}\n\
                                         acc = fma(sc, bsum, acc);\n\
                                     }}\n\
                                 }}\n\
                                 s_acc[tid] = acc;\n\
                                 memoryBarrierShared(); barrier();\n\
                                 if (lane == 0u && out_d < pc.latent_dim) {{\n\
                                     float sum = 0.0;\n\
                                     for (uint i = 0u; i < 32u; ++i) sum += s_acc[grp * 32u + i];\n\
                                     s_tot[grp][tok - t_base] = fma(sum, topk_weights[ts] * gs, s_tot[grp][tok - t_base]);\n\
                                 }}\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     if (lane < tc && out_d < pc.latent_dim) {{\n\
                         latent_out[(t_base + lane) * pc.latent_dim + out_d] = f32_to_bf16(s_tot[grp][lane]);\n\
                     }}\n\
                 }}"
            );
        }
        MoeWeightEnc::Mxfp4 => {
            let _ = writeln!(
                out,
                "shared float s_tot[4][8];\n\
                 shared float s_acc[128];\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint grp = tid >> 5u;\n\
                     uint lane = tid & 31u;\n\
                     uint out_d = gl_WorkGroupID.x * 4u + grp;\n\
                     uint t_base = gl_WorkGroupID.y * 8u;\n\
                     if (t_base >= pc.num_tokens || pc.topk == 0u) return;\n\
                     uint tc = min(8u, pc.num_tokens - t_base);\n\
                     uint t_end = t_base + tc;\n\
                     if (lane < 8u) s_tot[grp][lane] = 0.0;\n\
                     memoryBarrierShared(); barrier();\n\
                     uint n_uniq = num_unique_out[0];\n\
                     uint row_q = pc.hidden_dim >> 1u;\n\
                     uint row_s = pc.hidden_dim >> 5u;\n\
                     for (uint u = 0u; u < n_uniq; ++u) {{\n\
                         uint e = unique_expert_ids[u];\n\
                         uint start = csr_offsets[u];\n\
                         uint end = csr_offsets[u + 1u];\n\
                         uint erow = e * pc.latent_dim + min(out_d, pc.latent_dim - 1u);\n\
                         for (uint p = start; p < end; ++p) {{\n\
                             uint ts = sorted_tok_slot[p];\n\
                             uint tok = ts / pc.topk;\n\
                             if (tok >= t_base && tok < t_end) {{\n\
                                 float acc = 0.0;\n\
                                 if (out_d < pc.latent_dim) {{\n\
                                     for (uint b = lane; b < row_s; b += 32u) {{\n\
                                         float sc = ue8m0_to_f32(uint(w2_s[erow * row_s + b]));\n\
                                         float bsum = 0.0;\n\
                                         for (uint j = 0u; j < 16u; ++j) {{\n\
                                             uint pk = uint(w2_q[erow * row_q + b * 16u + j]);\n\
                                             bsum = fma(E2M1_LUT[pk & 0xFu], bf16_to_f32(expert_hidden[ts * pc.hidden_dim + b * 32u + 2u * j]), bsum);\n\
                                             bsum = fma(E2M1_LUT[(pk >> 4u) & 0xFu], bf16_to_f32(expert_hidden[ts * pc.hidden_dim + b * 32u + 2u * j + 1u]), bsum);\n\
                                         }}\n\
                                         acc = fma(sc, bsum, acc);\n\
                                     }}\n\
                                 }}\n\
                                 s_acc[tid] = acc;\n\
                                 memoryBarrierShared(); barrier();\n\
                                 if (lane == 0u && out_d < pc.latent_dim) {{\n\
                                     float sum = 0.0;\n\
                                     for (uint i = 0u; i < 32u; ++i) sum += s_acc[grp * 32u + i];\n\
                                     s_tot[grp][tok - t_base] = fma(sum, topk_weights[ts], s_tot[grp][tok - t_base]);\n\
                                 }}\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     if (lane < tc && out_d < pc.latent_dim) {{\n\
                         latent_out[(t_base + lane) * pc.latent_dim + out_d] = f32_to_bf16(s_tot[grp][lane]);\n\
                     }}\n\
                 }}"
            );
        }
        MoeWeightEnc::AbsVq4d256 => {
            let _ = writeln!(
                out,
                "shared float s_tot[4][8];\n\
                 shared float s_rot[256];\n\
                 shared float s_acc[128];\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint grp = tid >> 5u;\n\
                     uint lane = tid & 31u;\n\
                     uint out_d = gl_WorkGroupID.x * 4u + grp;\n\
                     uint t_base = gl_WorkGroupID.y * 8u;\n\
                     if (t_base >= pc.num_tokens || pc.topk == 0u) return;\n\
                     uint tc = min(8u, pc.num_tokens - t_base);\n\
                     uint t_end = t_base + tc;\n\
                     if (lane < 8u) s_tot[grp][lane] = 0.0;\n\
                     memoryBarrierShared(); barrier();\n\
                     uint n_uniq = num_unique_out[0];\n\
                     uint n_chunks = pc.hidden_dim >> 8u;\n\
                     uint row_bytes = n_chunks * 96u;\n\
                     uint row_scales = pc.hidden_dim >> pc.group_shift;\n\
                     float xmul = (pc.pre_rotated == 0u) ? 0.0625 : 1.0;\n\
                     for (uint u = 0u; u < n_uniq; ++u) {{\n\
                         uint e = unique_expert_ids[u];\n\
                         uint start = csr_offsets[u];\n\
                         uint end = csr_offsets[u + 1u];\n\
                         uint erow = e * pc.latent_dim + min(out_d, pc.latent_dim - 1u);\n\
                         for (uint p = start; p < end; ++p) {{\n\
                             uint ts = sorted_tok_slot[p];\n\
                             uint tok = ts / pc.topk;\n\
                             if (tok >= t_base && tok < t_end) {{\n\
                                 float acc = 0.0;\n\
                                 for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                                     uint c0 = ch << 8u;\n\
                                     s_rot[tid] = bf16_to_f32(expert_hidden[ts * pc.hidden_dim + c0 + tid]);\n\
                                     s_rot[tid + 128u] = bf16_to_f32(expert_hidden[ts * pc.hidden_dim + c0 + tid + 128u]);\n\
                                     memoryBarrierShared(); barrier();\n\
                                     if (pc.pre_rotated == 0u) {{\n\
                                         for (uint st = 1u; st < 256u; st <<= 1u) {{\n\
                                             uint g = tid / st;\n\
                                             uint off = tid - g * st;\n\
                                             uint i0 = g * (st << 1u) + off;\n\
                                             uint i1 = i0 + st;\n\
                                             float a = s_rot[i0], b = s_rot[i1];\n\
                                             s_rot[i0] = a + b;\n\
                                             s_rot[i1] = a - b;\n\
                                             memoryBarrierShared(); barrier();\n\
                                         }}\n\
                                     }}\n\
                                     if (out_d < pc.latent_dim) {{\n\
                                         uint q_base = erow * row_bytes + ch * 96u;\n\
                                         uint s_idx = erow * row_scales + ((c0 + lane * 8u) >> pc.group_shift);\n\
                                         float sc = unpackHalf2x16(uint(w2_s[s_idx])).x * 0.015625;\n\
                                         uint i0 = uint(w2_q[q_base + lane * 2u]);\n\
                                         uint i1 = uint(w2_q[q_base + lane * 2u + 1u]);\n\
                                         uint sgn = uint(w2_q[q_base + 64u + lane]);\n\
                                         float sub = 0.0;\n\
                                         for (uint j = 0u; j < 4u; ++j) {{\n\
                                             float xv0 = s_rot[lane * 8u + j] * xmul;\n\
                                             float xv1 = s_rot[lane * 8u + 4u + j] * xmul;\n\
                                             float c0v = float(uint(cb_u8[i0 * 4u + j]));\n\
                                             float c1v = float(uint(cb_u8[i1 * 4u + j]));\n\
                                             sub = fma((((sgn >> j) & 1u) != 0u ? -c0v : c0v), xv0, sub);\n\
                                             sub = fma((((sgn >> (j + 4u)) & 1u) != 0u ? -c1v : c1v), xv1, sub);\n\
                                         }}\n\
                                         acc = fma(sub, sc, acc);\n\
                                     }}\n\
                                     memoryBarrierShared(); barrier();\n\
                                 }}\n\
                                 s_acc[tid] = acc;\n\
                                 memoryBarrierShared(); barrier();\n\
                                 if (lane == 0u && out_d < pc.latent_dim) {{\n\
                                     float sum = 0.0;\n\
                                     for (uint i = 0u; i < 32u; ++i) sum += s_acc[grp * 32u + i];\n\
                                     s_tot[grp][tok - t_base] = fma(sum, topk_weights[ts], s_tot[grp][tok - t_base]);\n\
                                 }}\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     if (lane < tc && out_d < pc.latent_dim) {{\n\
                         latent_out[(t_base + lane) * pc.latent_dim + out_d] = f32_to_bf16(s_tot[grp][lane]);\n\
                     }}\n\
                 }}"
            );
        }
        MoeWeightEnc::AbsVq4096 => {
            let _ = writeln!(
                out,
                "shared float s_tot[4][8];\n\
                 shared float s_rot[256];\n\
                 shared float s_acc[128];\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint grp = tid >> 5u;\n\
                     uint lane = tid & 31u;\n\
                     uint out_d = gl_WorkGroupID.x * 4u + grp;\n\
                     uint t_base = gl_WorkGroupID.y * 8u;\n\
                     if (t_base >= pc.num_tokens || pc.topk == 0u) return;\n\
                     uint tc = min(8u, pc.num_tokens - t_base);\n\
                     uint t_end = t_base + tc;\n\
                     if (lane < 8u) s_tot[grp][lane] = 0.0;\n\
                     memoryBarrierShared(); barrier();\n\
                     uint n_uniq = num_unique_out[0];\n\
                     uint n_chunks = pc.hidden_dim >> 8u;\n\
                     uint row_bytes = n_chunks * 80u;\n\
                     uint row_scales = pc.hidden_dim >> pc.group_shift;\n\
                     uint pair_off = (lane >> 1u) * 3u;\n\
                     float xmul = (pc.pre_rotated == 0u) ? 0.0625 : 1.0;\n\
                     for (uint u = 0u; u < n_uniq; ++u) {{\n\
                         uint e = unique_expert_ids[u];\n\
                         uint start = csr_offsets[u];\n\
                         uint end = csr_offsets[u + 1u];\n\
                         uint erow = e * pc.latent_dim + min(out_d, pc.latent_dim - 1u);\n\
                         for (uint p = start; p < end; ++p) {{\n\
                             uint ts = sorted_tok_slot[p];\n\
                             uint tok = ts / pc.topk;\n\
                             if (tok >= t_base && tok < t_end) {{\n\
                                 float acc = 0.0;\n\
                                 for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                                     uint c0 = ch << 8u;\n\
                                     s_rot[tid] = bf16_to_f32(expert_hidden[ts * pc.hidden_dim + c0 + tid]);\n\
                                     s_rot[tid + 128u] = bf16_to_f32(expert_hidden[ts * pc.hidden_dim + c0 + tid + 128u]);\n\
                                     memoryBarrierShared(); barrier();\n\
                                     if (pc.pre_rotated == 0u) {{\n\
                                         for (uint st = 1u; st < 256u; st <<= 1u) {{\n\
                                             uint g = tid / st;\n\
                                             uint off = tid - g * st;\n\
                                             uint i0 = g * (st << 1u) + off;\n\
                                             uint i1 = i0 + st;\n\
                                             float a = s_rot[i0], b = s_rot[i1];\n\
                                             s_rot[i0] = a + b;\n\
                                             s_rot[i1] = a - b;\n\
                                             memoryBarrierShared(); barrier();\n\
                                         }}\n\
                                     }}\n\
                                     if (out_d < pc.latent_dim) {{\n\
                                         uint q_base = erow * row_bytes + ch * 80u;\n\
                                         uint idx = ((lane & 1u) != 0u)\n\
                                             ? ((uint(w2_q[q_base + pair_off + 1u]) >> 4u) | (uint(w2_q[q_base + pair_off + 2u]) << 4u))\n\
                                             : (uint(w2_q[q_base + pair_off]) | ((uint(w2_q[q_base + pair_off + 1u]) & 0xFu) << 8u));\n\
                                         uint sgn = uint(w2_q[q_base + 48u + lane]);\n\
                                         uint s_idx = erow * row_scales + ((c0 + lane * 8u) >> pc.group_shift);\n\
                                         float sc = unpackHalf2x16(uint(w2_s[s_idx])).x * 0.015625;\n\
                                         float sub = 0.0;\n\
                                         for (uint j = 0u; j < 8u; ++j) {{\n\
                                             float xv = s_rot[lane * 8u + j] * xmul;\n\
                                             float cv = float(uint(cb_u8[idx * 8u + j]));\n\
                                             sub = fma((((sgn >> j) & 1u) != 0u ? -cv : cv), xv, sub);\n\
                                         }}\n\
                                         acc = fma(sub, sc, acc);\n\
                                     }}\n\
                                     memoryBarrierShared(); barrier();\n\
                                 }}\n\
                                 s_acc[tid] = acc;\n\
                                 memoryBarrierShared(); barrier();\n\
                                 if (lane == 0u && out_d < pc.latent_dim) {{\n\
                                     float sum = 0.0;\n\
                                     for (uint i = 0u; i < 32u; ++i) sum += s_acc[grp * 32u + i];\n\
                                     s_tot[grp][tok - t_base] = fma(sum, topk_weights[ts], s_tot[grp][tok - t_base]);\n\
                                 }}\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     if (lane < tc && out_d < pc.latent_dim) {{\n\
                         latent_out[(t_base + lane) * pc.latent_dim + out_d] = f32_to_bf16(s_tot[grp][lane]);\n\
                     }}\n\
                 }}"
            );
        }
        MoeWeightEnc::AbsVq8d256 | MoeWeightEnc::AbsVq8d16 => {
            let is_8d16 = spec.weight_enc == MoeWeightEnc::AbsVq8d16;
            let (ch_bytes, extract_q) = if is_8d16 {
                (
                    48u32,
                    "uint nb = uint(w2_q[q_base + (lane >> 1u)]);\n\
                                         uint idx = ((lane & 1u) != 0u) ? (nb >> 4u) : (nb & 0xFu);\n\
                                         uint sgn = uint(w2_q[q_base + 16u + lane]);",
                )
            } else {
                (
                    64u32,
                    "uint idx = uint(w2_q[q_base + lane * 2u]);\n\
                                         uint sgn = uint(w2_q[q_base + lane * 2u + 1u]);",
                )
            };
            let _ = writeln!(
                out,
                "shared float s_tot[4][8];\n\
                 shared float s_rot[256];\n\
                 shared float s_acc[128];\n\
                 void main() {{\n\
                     uint tid = gl_LocalInvocationID.x;\n\
                     uint grp = tid >> 5u;\n\
                     uint lane = tid & 31u;\n\
                     uint out_d = gl_WorkGroupID.x * 4u + grp;\n\
                     uint t_base = gl_WorkGroupID.y * 8u;\n\
                     if (t_base >= pc.num_tokens || pc.topk == 0u) return;\n\
                     uint tc = min(8u, pc.num_tokens - t_base);\n\
                     uint t_end = t_base + tc;\n\
                     if (lane < 8u) s_tot[grp][lane] = 0.0;\n\
                     memoryBarrierShared(); barrier();\n\
                     uint n_uniq = num_unique_out[0];\n\
                     uint n_chunks = pc.hidden_dim >> 8u;\n\
                     uint row_bytes = n_chunks * {ch_bytes}u;\n\
                     uint row_scales = pc.hidden_dim >> pc.group_shift;\n\
                     float xmul = (pc.pre_rotated == 0u) ? 0.0625 : 1.0;\n\
                     for (uint u = 0u; u < n_uniq; ++u) {{\n\
                         uint e = unique_expert_ids[u];\n\
                         uint start = csr_offsets[u];\n\
                         uint end = csr_offsets[u + 1u];\n\
                         uint erow = e * pc.latent_dim + min(out_d, pc.latent_dim - 1u);\n\
                         for (uint p = start; p < end; ++p) {{\n\
                             uint ts = sorted_tok_slot[p];\n\
                             uint tok = ts / pc.topk;\n\
                             if (tok >= t_base && tok < t_end) {{\n\
                                 float acc = 0.0;\n\
                                 for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                                     uint c0 = ch << 8u;\n\
                                     s_rot[tid] = bf16_to_f32(expert_hidden[ts * pc.hidden_dim + c0 + tid]);\n\
                                     s_rot[tid + 128u] = bf16_to_f32(expert_hidden[ts * pc.hidden_dim + c0 + tid + 128u]);\n\
                                     memoryBarrierShared(); barrier();\n\
                                     if (pc.pre_rotated == 0u) {{\n\
                                         for (uint st = 1u; st < 256u; st <<= 1u) {{\n\
                                             uint g = tid / st;\n\
                                             uint off = tid - g * st;\n\
                                             uint i0 = g * (st << 1u) + off;\n\
                                             uint i1 = i0 + st;\n\
                                             float a = s_rot[i0], b = s_rot[i1];\n\
                                             s_rot[i0] = a + b;\n\
                                             s_rot[i1] = a - b;\n\
                                             memoryBarrierShared(); barrier();\n\
                                         }}\n\
                                     }}\n\
                                     if (out_d < pc.latent_dim) {{\n\
                                         uint q_base = erow * row_bytes + ch * {ch_bytes}u;\n\
                                         {extract_q}\n\
                                         uint s_idx = erow * row_scales + ((c0 + lane * 8u) >> pc.group_shift);\n\
                                         float sc = unpackHalf2x16(uint(w2_s[s_idx])).x * 0.015625;\n\
                                         float sub = 0.0;\n\
                                         for (uint j = 0u; j < 8u; ++j) {{\n\
                                             float xv = s_rot[lane * 8u + j] * xmul;\n\
                                             float cv = float(uint(cb_u8[idx * 8u + j]));\n\
                                             sub = fma((((sgn >> j) & 1u) != 0u ? -cv : cv), xv, sub);\n\
                                         }}\n\
                                         acc = fma(sub, sc, acc);\n\
                                     }}\n\
                                     memoryBarrierShared(); barrier();\n\
                                 }}\n\
                                 s_acc[tid] = acc;\n\
                                 memoryBarrierShared(); barrier();\n\
                                 if (lane == 0u && out_d < pc.latent_dim) {{\n\
                                     float sum = 0.0;\n\
                                     for (uint i = 0u; i < 32u; ++i) sum += s_acc[grp * 32u + i];\n\
                                     s_tot[grp][tok - t_base] = fma(sum, topk_weights[ts], s_tot[grp][tok - t_base]);\n\
                                 }}\n\
                                 memoryBarrierShared(); barrier();\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     if (lane < tc && out_d < pc.latent_dim) {{\n\
                         latent_out[(t_base + lane) * pc.latent_dim + out_d] = f32_to_bf16(s_tot[grp][lane]);\n\
                     }}\n\
                 }}"
            );
        }
        _ => {
            let _ = writeln!(out, "void main() {{}}");
        }
    }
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
        DflashOp::ConvApply
        | DflashOp::TopkVocab
        | DflashOp::SelectorScore
        | DflashOp::PackTaps => unreachable!("lowered by BlockIr Phase 1"),
        DflashOp::SampleTopkpVerify => {
            out.push_str(GLSL_SAMPLE_TOPKP_BODY);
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
