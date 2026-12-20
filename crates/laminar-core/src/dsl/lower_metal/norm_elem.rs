//! RMSNorm, LayerNorm, elementwise, embedding, MXFP8 quantize, and softmax Metal MSL codegen.

use std::fmt::Write as _;

use crate::{
    dsl::{
        epilogue::EpilogueContext, epilogue::EpilogueRequirements, epilogue::emit_metal_epilogue,
        spec::KernelProgram, spec::QuantEncoding,
    },
    dtype::{PointwiseOp, PointwiseStep},
};

use super::{msl_load_fn, msl_store_fn};

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RmsNorm fields directly for vectorized MSL codegen."
)]
pub(super) fn emit_rms_norm(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    residual_add: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let act_ty = act_enc.metal_storage_type();
    let effective_out = req.quantize_out.unwrap_or(act_enc);
    let out_ty = effective_out.metal_storage_type();
    let x_vec4 = match act_enc {
        QuantEncoding::Bf16 => "bf16x4_to_f4(*((device const uint2*)(x + base + c)))",
        QuantEncoding::F16 => "float4(*((device const half4*)(x + base + c)))",
        _ => "*((device const float4*)(x + base + c))",
    };
    let res_vec4 = match act_enc {
        QuantEncoding::Bf16 => "bf16x4_to_f4(*((device const uint2*)(residual + base + c)))",
        QuantEncoding::F16 => "float4(*((device const half4*)(residual + base + c)))",
        _ => "*((device const float4*)(residual + base + c))",
    };
    let wt_vec4 = match act_enc {
        QuantEncoding::Bf16 => "bf16x4_to_f4(*((device const uint2*)(weight + c)))",
        QuantEncoding::F16 => "float4(*((device const half4*)(weight + c)))",
        _ => "*((device const float4*)(weight + c))",
    };
    let weight_expr = if one_plus_weight {
        "1.0f + float(weight[c])"
    } else {
        "float(weight[c])"
    };
    let weight_vec_expr = if one_plus_weight {
        format!("1.0f + {wt_vec4}")
    } else {
        wt_vec4.to_owned()
    };
    let fast_vec_out = (program.epilogue.is_empty()
        || (program.epilogue.len() == 1
            && matches!(program.epilogue[0], crate::dsl::EpilogueOp::QuantizeOut(_))))
        && matches!(
            effective_out,
            QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::F32
        );
    let store_x4 = match act_enc {
        QuantEncoding::F32 => "*((device float4*)(x + base + c)) = xv;",
        QuantEncoding::F16 => "*((device half4*)(x + base + c)) = half4(xv);",
        _ => "*((device bfloat4*)(x + base + c)) = bfloat4(xv);",
    };
    let store_out4 = match effective_out {
        QuantEncoding::F32 => "*((device float4*)(out + base + c)) = yv;",
        QuantEncoding::F16 => "*((device half4*)(out + base + c)) = half4(yv);",
        _ => "*((device bfloat4*)(out + base + c)) = bfloat4(yv);",
    };

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint rows;\n\
             uint hidden;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device {act_ty}* x [[buffer(0)]],\n\
             device const {act_ty}* weight [[buffer(1)]],\n\
             device {out_ty}* out [[buffer(2)]],\n\
             device const {act_ty}* residual [[buffer(3)]],\n\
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
             if ((p.hidden & 3u) == 0u) {{\n\
                 for (uint c = tid << 2; c < p.hidden; c += kBlockThreads << 2) {{\n\
                     float4 xv = {x_vec4};",
        sched.block_threads
    );
    if residual_add {
        let _ = writeln!(
            out,
            "            xv += {res_vec4};\n\
             {store_x4}"
        );
    }
    let _ = writeln!(
        out,
        "            sum_sq += dot(xv, xv);\n\
             }}\n\
         }} else {{\n\
             for (uint c = tid; c < p.hidden; c += kBlockThreads) {{\n\
                 float xv = float(x[base + c]);"
    );
    if residual_add {
        let _ = writeln!(
            out,
            "            xv += float(residual[base + c]);\n\
             x[base + c] = {act_ty}(xv);"
        );
    }
    let _ = writeln!(
        out,
        "            sum_sq = fma(xv, xv, sum_sq);\n\
             }}\n\
         }}\n\
         float ss = simd_sum(sum_sq);\n\
         if (lane == 0u) sg_sum[sg] = ss;\n\
         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         float total_sq = (lane < kSgs) ? sg_sum[lane] : 0.0f;\n\
         total_sq = simd_sum(total_sq);\n\
         float inv_rms = rsqrt(total_sq / float(p.hidden) + kEps);"
    );
    if fast_vec_out {
        let _ = writeln!(
            out,
            "    if ((p.hidden & 3u) == 0u) {{\n\
                 for (uint c = tid << 2; c < p.hidden; c += kBlockThreads << 2) {{\n\
                     float4 xv = {x_vec4};\n\
                     float4 wv = {weight_vec_expr};\n\
                     float4 yv = xv * inv_rms * wv;\n\
                     {store_out4}\n\
                 }}\n\
                 return;\n\
             }}"
        );
    }
    let _ = writeln!(
        out,
        "    for (uint c = tid; c < p.hidden; c += kBlockThreads) {{\n\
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

fn msl_pointwise_expr(op: PointwiseOp, args: &[String]) -> String {
    match op {
        PointwiseOp::Neg => format!("(-{})", args[0]),
        PointwiseOp::Abs => format!("fabs({})", args[0]),
        PointwiseOp::Exp => format!("exp({})", args[0]),
        PointwiseOp::Log => format!("log({})", args[0]),
        PointwiseOp::Sqrt => format!("sqrt({})", args[0]),
        PointwiseOp::Rsqrt => format!("rsqrt({})", args[0]),
        PointwiseOp::Sin => format!("sin({})", args[0]),
        PointwiseOp::Cos => format!("cos({})", args[0]),
        PointwiseOp::Tanh => format!("tanh({})", args[0]),
        PointwiseOp::Sigmoid => format!("(1.0f / (1.0f + exp(-{})))", args[0]),
        PointwiseOp::Relu => format!("max({}, 0.0f)", args[0]),
        PointwiseOp::Relu2 => format!("(max({a}, 0.0f) * max({a}, 0.0f))", a = args[0]),
        PointwiseOp::Silu => format!("({a} / (1.0f + exp(-{a})))", a = args[0]),
        PointwiseOp::Gelu => format!(
            "(0.5f * {a} * (1.0f + tanh(0.7978845608f * ({a} + 0.044715f * {a} * {a} * {a}))))",
            a = args[0]
        ),
        PointwiseOp::Square => format!("({a} * {a})", a = args[0]),
        PointwiseOp::Recip => format!("(1.0f / {})", args[0]),
        PointwiseOp::Scale(c) => format!("({} * {c:?}f)", args[0]),
        PointwiseOp::AddScalar(c) => format!("({} + {c:?}f)", args[0]),
        PointwiseOp::Clamp { min, max } => format!("clamp({}, {min:?}f, {max:?}f)", args[0]),
        PointwiseOp::LeakyRelu(alpha) => {
            format!("({a} >= 0.0f ? {a} : ({a} * {alpha:?}f))", a = args[0])
        }
        PointwiseOp::Cast(_) => args[0].clone(),
        PointwiseOp::Add => format!("({} + {})", args[0], args[1]),
        PointwiseOp::Sub => format!("({} - {})", args[0], args[1]),
        PointwiseOp::Mul => format!("({} * {})", args[0], args[1]),
        PointwiseOp::Div => format!("({} / {})", args[0], args[1]),
        PointwiseOp::Max => format!("max({}, {})", args[0], args[1]),
        PointwiseOp::Min => format!("min({}, {})", args[0], args[1]),
        PointwiseOp::Pow => format!("pow({}, {})", args[0], args[1]),
        PointwiseOp::Where => format!("({} != 0.0f ? {} : {})", args[0], args[1], args[2]),
    }
}

pub(super) fn emit_fused_elementwise(
    out: &mut String,
    sym: &str,
    num_inputs: usize,
    steps: &[PointwiseStep],
    output_steps: &[usize],
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    if let Some(sk) = crate::dsl::scalar_ir::ScalarKernelSpec::try_from_pointwise(
        num_inputs,
        steps,
        output_steps,
        act_enc,
    ) {
        return crate::dsl::scalar_helpers::emit_scalar_helper_metal(out, sym, &sk, program);
    }
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.metal_storage_type();
    let load = msl_load_fn(act_enc);
    let store = msl_store_fn(act_enc);
    let mut params = Vec::new();
    let mut buf_idx = 0usize;
    for i in 0..num_inputs {
        params.push(format!("device const {ty}* in_{i} [[buffer({buf_idx})]]"));
        buf_idx += 1;
    }
    for o in 0..output_steps.len() {
        params.push(format!("device {ty}* out_{o} [[buffer({buf_idx})]]"));
        buf_idx += 1;
    }
    params.push(format!("constant uint& num_elems [[buffer({buf_idx})]]"));
    params.push("uint gid [[thread_position_in_grid]]".to_owned());

    let mut body = String::new();
    for i in 0..num_inputs {
        let _ = writeln!(body, "    float v{i} = {load}(in_{i}[gid]);");
    }
    for (si, step) in steps.iter().enumerate() {
        let vid = num_inputs + si;
        let arg_names: Vec<String> = step.args.iter().map(|&a| format!("v{a}")).collect();
        let expr = msl_pointwise_expr(step.op, &arg_names);
        let _ = writeln!(body, "    float v{vid} = {expr};");
    }
    for (oi, &ostep) in output_steps.iter().enumerate() {
        let vid = num_inputs + ostep;
        let _ = writeln!(body, "    out_{oi}[gid] = {store}(v{vid});");
    }
    let _ = writeln!(
        out,
        "\nkernel void {sym}(\n    {}\n) {{\n    if (gid >= num_elems) return;\n{body}}}",
        params.join(",\n    ")
    );
    [threads.max(1), 1, 1]
}

pub(super) fn emit_embed_lookup(
    out: &mut String,
    sym: &str,
    vocab_size: usize,
    hidden: usize,
    weight_enc: QuantEncoding,
    out_enc: QuantEncoding,
    _program: &KernelProgram,
) -> [u32; 3] {
    let w_ty = weight_enc.metal_storage_type();
    let o_ty = out_enc.metal_storage_type();
    let w_load = msl_load_fn(weight_enc);
    let o_store = msl_store_fn(out_enc);
    let _ = writeln!(
        out,
        "\nstruct {sym}_params {{ uint num_tokens; uint hidden; uint vocab_size; }};\n\
         kernel void {sym}(\n\
             device const uint* token_ids [[buffer(0)]],\n\
             device const {w_ty}* weight [[buffer(1)]],\n\
             device {o_ty}* out [[buffer(2)]],\n\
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
                 out[(ulong)row * p.hidden + d] = {o_store}({w_load}(weight[(ulong)tok * p.hidden + d]));\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

pub(super) fn emit_layer_norm(
    out: &mut String,
    sym: &str,
    _hidden: usize,
    _eps: f32,
    has_bias: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let sk = crate::dsl::scalar_ir::ScalarKernelSpec::layer_norm(has_bias, act_enc);
    let _ = crate::dsl::scalar_helpers::emit_scalar_helper_metal(out, sym, &sk, program);
    [1, 1, 1]
}

pub(super) fn emit_quantize_mxfp8(
    out: &mut String,
    sym: &str,
    cols: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let ty = act_enc.metal_storage_type();
    let threads = program.schedule.block_threads.max(32);
    let _ = writeln!(
        out,
        "\nkernel void {sym}(\n\
             device const {ty}* x [[buffer(0)]],\n\
             device uchar* out_q [[buffer(1)]],\n\
             device uchar* out_scales [[buffer(2)]],\n\
             constant int& rows [[buffer(3)]],\n\
             constant int& cols [[buffer(4)]],\n\
             uint gid [[thread_position_in_grid]]\n\
         ) {{\n\
             const int total_blocks = (rows * cols) / 32;\n\
             const int blk = int(gid) / 32;\n\
             const int lane = int(gid) & 31;\n\
             if (blk >= total_blocks) return;\n\
             float v = float(x[size_t(blk) * 32 + lane]);\n\
             float amax = simd_max(fabs(v));\n\
             float scaled = max(amax / 448.0f, 1.17549435e-38f);\n\
             uint bits = as_type<uint>(scaled);\n\
             uint exp_u = (bits >> 23) & 0xffu;\n\
             if ((bits & 0x7fffffu) != 0u && exp_u < 254u) exp_u += 1u;\n\
             float inv_sc = 1.0f / as_type<float>(exp_u == 0u ? 0x00400000u : (exp_u << 23));\n\
             out_q[size_t(blk) * 32 + lane] = f32_to_fp8_e4m3_bits(v * inv_sc);\n\
             if (lane == 0) out_scales[blk] = uchar(exp_u);\n\
         }}"
    );
    let _ = (cols, threads);
    [1, 1, 1]
}

pub(super) fn emit_softmax(
    out: &mut String,
    sym: &str,
    _cols: usize,
    act_enc: QuantEncoding,
    backward: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    let sk = crate::dsl::scalar_ir::ScalarKernelSpec::softmax(backward, act_enc);
    let _ = crate::dsl::scalar_helpers::emit_scalar_helper_metal(out, sym, &sk, program);
    [1, 1, 1]
}
