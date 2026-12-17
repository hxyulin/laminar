//! Normalization, fused elementwise, Hyper-Connections, PLE, and custom inline CUDA codegen.

use std::fmt::Write as _;

use crate::{
    dsl::{
        epilogue::{EpilogueContext, EpilogueRequirements, emit_cuda_epilogue},
        ext::{CustomKernelOp, InlineTarget},
        schedule::{PdlTrigger, TargetArch},
        spec::{ArgRole, HcInjectMode, KernelProgram, QuantEncoding},
    },
    graph::{PointwiseOp, PointwiseStep},
};

use super::{
    cluster_attr, cuda_from_f32, cuda_load_fn, cuda_store_fn, cuda_to_f32, launch_bounds_attr,
    ptr_param,
};

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Passes unpacked KernelBody::RmsNorm fields directly for CUDA codegen."
)]
pub(super) fn emit_rms_norm(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    residual_add: bool,
    grouped: bool,
    round_normed_bf16: bool,
    program: &KernelProgram,
    arch: TargetArch,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let is_sm89 = arch == TargetArch::CudaSm89;
    if round_normed_bf16 {
        let tp = crate::dsl::tile_ir::TileProgramSpec::rms_norm_round_bf16(hidden, one_plus_weight);
        let _ = crate::dsl::lower_tile_cuda::emit_tile_program_cuda(
            out,
            sym,
            &tp,
            program,
            arch,
            is_sm89,
            pdl_enabled,
        );
        return [1, 1, 1];
    }
    if grouped {
        let tp = crate::dsl::tile_ir::TileProgramSpec::rms_norm_grouped(one_plus_weight);
        let _ = crate::dsl::lower_tile_cuda::emit_tile_program_cuda(
            out,
            sym,
            &tp,
            program,
            arch,
            is_sm89,
            pdl_enabled,
        );
        return [4, 1, 1];
    }
    let effective_out_enc = req.quantize_out.unwrap_or(QuantEncoding::Bf16);
    let out_ty = effective_out_enc.cuda_storage_type();

    let mut params = vec![
        ptr_param(
            "__nv_bfloat16",
            "x",
            ArgRole::ActivationIn,
            !residual_add,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "weight",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if residual_add {
        params.push(ptr_param(
            "__nv_bfloat16",
            "residual",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if req.quantize_out == Some(QuantEncoding::Mxfp8) {
        params.push(ptr_param(
            "uint8_t",
            "out_scales",
            ArgRole::Output,
            false,
            pdl_enabled,
        ));
    } else if req.quantize_out == Some(QuantEncoding::Int8) {
        params.push(ptr_param(
            "float",
            "out_scales",
            ArgRole::Output,
            false,
            pdl_enabled,
        ));
    }
    params.push("int rows".to_owned());
    params.push("int hidden".to_owned());
    params.push("int pdl_active".to_owned());

    let weight_expr = if one_plus_weight {
        "1.0f + __bfloat162float(weight[c])"
    } else {
        "__bfloat162float(weight[c])"
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kBlockThreads = {};\n\
         constexpr int kWarps = kBlockThreads / 32;\n\
         constexpr int kDefaultHidden = {hidden};\n\
         constexpr float kEps = {eps:.8e}f;\n\
         (void)kDefaultHidden;\n\
         const int row = static_cast<int>(blockIdx.x);\n\
         if (row >= rows) return;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int warp = tid >> 5;\n\
         const int lane = tid & 31;\n\
         __shared__ float warp_sum[kWarps];",
        sched.block_threads
    );

    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let rms_fast_bf16 = program.epilogue.is_empty() && effective_out_enc == QuantEncoding::Bf16;
    let rms_fast_fp8 =
        program.epilogue.len() == 1 && req.quantize_out == Some(QuantEncoding::Fp8E4m3);
    let rms_fast_int8 =
        program.epilogue.len() == 1 && req.quantize_out == Some(QuantEncoding::Int8);
    if rms_fast_bf16 || rms_fast_fp8 || rms_fast_int8 {
        let w_bias = if one_plus_weight { "1.0f + " } else { "" };
        let pdl_before_epi =
            if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
                "        siphon_dsl::pdl_trigger();\n"
            } else {
                ""
            };
        let pdl_after_store = if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore)
        {
            "        siphon_dsl::pdl_trigger();\n"
        } else {
            ""
        };
        let x_v_decl = if residual_add {
            "uint4* x_v = reinterpret_cast<uint4*>(x) + base_v;"
        } else {
            "const uint4* x_v = reinterpret_cast<const uint4*>(x) + base_v;"
        };
        let out_v_decl = if rms_fast_fp8 || rms_fast_int8 {
            "uint2* out_v = reinterpret_cast<uint2*>(out) + base_v;"
        } else {
            "uint4* out_v = reinterpret_cast<uint4*>(out) + base_v;"
        };
        let res_decl = if residual_add {
            "        const uint4* res_v = reinterpret_cast<const uint4*>(residual) + base_v;\n"
        } else {
            ""
        };
        let pass1_body = if residual_add {
            "                const uint4 rv = res_v[v];\n\
                             const float f0 = siphon_dsl::bf16_lo(xv.x) + siphon_dsl::bf16_lo(rv.x);\n\
                             const float f1 = siphon_dsl::bf16_hi(xv.x) + siphon_dsl::bf16_hi(rv.x);\n\
                             const float f2 = siphon_dsl::bf16_lo(xv.y) + siphon_dsl::bf16_lo(rv.y);\n\
                             const float f3 = siphon_dsl::bf16_hi(xv.y) + siphon_dsl::bf16_hi(rv.y);\n\
                             const float f4 = siphon_dsl::bf16_lo(xv.z) + siphon_dsl::bf16_lo(rv.z);\n\
                             const float f5 = siphon_dsl::bf16_hi(xv.z) + siphon_dsl::bf16_hi(rv.z);\n\
                             const float f6 = siphon_dsl::bf16_lo(xv.w) + siphon_dsl::bf16_lo(rv.w);\n\
                             const float f7 = siphon_dsl::bf16_hi(xv.w) + siphon_dsl::bf16_hi(rv.w);\n\
                             sum_sq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, sum_sq))));\n\
                             sum_sq = fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, sum_sq))));\n\
                             xv = make_uint4(pack_bf16x2(f0, f1), pack_bf16x2(f2, f3), pack_bf16x2(f4, f5), pack_bf16x2(f6, f7));\n\
                             x_v[v] = xv;"
        } else {
            "                const float f0 = siphon_dsl::bf16_lo(xv.x), f1 = siphon_dsl::bf16_hi(xv.x);\n\
                             const float f2 = siphon_dsl::bf16_lo(xv.y), f3 = siphon_dsl::bf16_hi(xv.y);\n\
                             const float f4 = siphon_dsl::bf16_lo(xv.z), f5 = siphon_dsl::bf16_hi(xv.z);\n\
                             const float f6 = siphon_dsl::bf16_lo(xv.w), f7 = siphon_dsl::bf16_hi(xv.w);\n\
                             sum_sq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, sum_sq))));\n\
                             sum_sq = fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, sum_sq))));"
        };
        let pack_bf16_decl = if (!rms_fast_fp8 && !rms_fast_int8) || residual_add {
            "                 auto pack_bf16x2 = [](float a, float b) -> uint32_t {\n\
                     const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);\n\
                     return *reinterpret_cast<const uint32_t*>(&p);\n\
                 };\n"
        } else {
            ""
        };
        let pass2_and_store = if rms_fast_int8 {
            format!(
                "                 float norm_vals[kMaxRegVecs][8];\n\
                 float local_amax = 0.0f;\n\
                 #pragma unroll\n\
                 for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                     const int v = tid + it * kBlockThreads;\n\
                     if (v < vecs) {{\n\
                         const uint4 xv = cached[it];\n\
                         const uint4 wv = __ldg(w_v + v);\n\
                         const float o0 = siphon_dsl::bf16_lo(xv.x) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.x));\n\
                         const float o1 = siphon_dsl::bf16_hi(xv.x) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.x));\n\
                         const float o2 = siphon_dsl::bf16_lo(xv.y) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.y));\n\
                         const float o3 = siphon_dsl::bf16_hi(xv.y) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.y));\n\
                         const float o4 = siphon_dsl::bf16_lo(xv.z) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.z));\n\
                         const float o5 = siphon_dsl::bf16_hi(xv.z) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.z));\n\
                         const float o6 = siphon_dsl::bf16_lo(xv.w) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.w));\n\
                         const float o7 = siphon_dsl::bf16_hi(xv.w) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.w));\n\
                         norm_vals[it][0] = o0; norm_vals[it][1] = o1; norm_vals[it][2] = o2; norm_vals[it][3] = o3;\n\
                         norm_vals[it][4] = o4; norm_vals[it][5] = o5; norm_vals[it][6] = o6; norm_vals[it][7] = o7;\n\
                         local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));\n\
                         local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7))));\n\
                     }}\n\
                 }}\n\
                 float wmax = siphon_dsl::warp_reduce_max(local_amax);\n\
                 __syncthreads();\n\
                 if (lane == 0) warp_sum[warp] = wmax;\n\
                 __syncthreads();\n\
                 float row_amax = (lane < kWarps) ? warp_sum[lane] : 0.0f;\n\
                 row_amax = siphon_dsl::warp_reduce_max(row_amax);\n\
                 const float row_scale = fmaxf(row_amax / 127.0f, 1.0e-20f);\n\
                 const float inv_scale = 1.0f / row_scale;\n\
                 if (tid == 0 && out_scales != nullptr) out_scales[row] = row_scale;\n\
                 #pragma unroll\n\
                 for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                     const int v = tid + it * kBlockThreads;\n\
                     if (v < vecs) {{\n\
                         const uint32_t lo = siphon_dsl::pack_i8x4_f32(\n\
                             norm_vals[it][0] * inv_scale, norm_vals[it][1] * inv_scale,\n\
                             norm_vals[it][2] * inv_scale, norm_vals[it][3] * inv_scale);\n\
                         const uint32_t hi = siphon_dsl::pack_i8x4_f32(\n\
                             norm_vals[it][4] * inv_scale, norm_vals[it][5] * inv_scale,\n\
                             norm_vals[it][6] * inv_scale, norm_vals[it][7] * inv_scale);\n\
                         out_v[v] = make_uint2(lo, hi);\n\
                     }}\n\
                 }}"
            )
        } else {
            let out_store_stmt = if rms_fast_fp8 {
                "const uint32_t p0 = siphon_dsl::pack_e4m3x2_f32(o0, o1);\n\
                 const uint32_t p1 = siphon_dsl::pack_e4m3x2_f32(o2, o3);\n\
                 const uint32_t p2 = siphon_dsl::pack_e4m3x2_f32(o4, o5);\n\
                 const uint32_t p3 = siphon_dsl::pack_e4m3x2_f32(o6, o7);\n\
                 out_v[v] = make_uint2(p0 | (p1 << 16), p2 | (p3 << 16));"
            } else {
                "out_v[v] = make_uint4(pack_bf16x2(o0, o1), pack_bf16x2(o2, o3), pack_bf16x2(o4, o5), pack_bf16x2(o6, o7));"
            };
            format!(
                "                 #pragma unroll\n\
                 for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                     const int v = tid + it * kBlockThreads;\n\
                     if (v < vecs) {{\n\
                         const uint4 xv = cached[it];\n\
                         const uint4 wv = __ldg(w_v + v);\n\
                         const float o0 = siphon_dsl::bf16_lo(xv.x) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.x));\n\
                         const float o1 = siphon_dsl::bf16_hi(xv.x) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.x));\n\
                         const float o2 = siphon_dsl::bf16_lo(xv.y) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.y));\n\
                         const float o3 = siphon_dsl::bf16_hi(xv.y) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.y));\n\
                         const float o4 = siphon_dsl::bf16_lo(xv.z) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.z));\n\
                         const float o5 = siphon_dsl::bf16_hi(xv.z) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.z));\n\
                         const float o6 = siphon_dsl::bf16_lo(xv.w) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.w));\n\
                         const float o7 = siphon_dsl::bf16_hi(xv.w) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.w));\n\
                         {out_store_stmt}\n\
                     }}\n\
                 }}"
            )
        };
        let _ = writeln!(
            out,
            "    // Vectorized uint4 (8x BF16) register-cached fast path (0 second pass over x; supports BF16, FP8 E4M3, and dynamic per-row INT8 out).\n\
             constexpr int kMaxRegVecs = 4;\n\
             if ((hidden & 7) == 0 && (hidden >> 3) <= kBlockThreads * kMaxRegVecs) {{\n\
{pack_bf16_decl}\
                 const int vecs = hidden >> 3;\n\
                 const size_t base_v = (static_cast<size_t>(row) * static_cast<size_t>(hidden)) >> 3;\n\
                 {x_v_decl}\n\
                 const uint4* w_v = reinterpret_cast<const uint4*>(weight);\n\
                 {out_v_decl}\n\
{res_decl}\
                 uint4 cached[kMaxRegVecs];\n\
                 float sum_sq = 0.0f;\n\
                 #pragma unroll\n\
                 for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                     const int v = tid + it * kBlockThreads;\n\
                     if (v < vecs) {{\n\
                         uint4 xv = x_v[v];\n\
{pass1_body}\n\
                         cached[it] = xv;\n\
                     }}\n\
                 }}\n\
                 float wsum = siphon_dsl::warp_reduce_sum(sum_sq);\n\
                 if (lane == 0) warp_sum[warp] = wsum;\n\
                 __syncthreads();\n\
                 float total_sq = (lane < kWarps) ? warp_sum[lane] : 0.0f;\n\
                 total_sq = siphon_dsl::warp_reduce_sum(total_sq);\n\
                 const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden) + kEps);\n\
{pdl_before_epi}\
{pass2_and_store}\n\
{pdl_after_store}\
                 return;\n\
             }}"
        );
    }

    let _ = writeln!(
        out,
        "    const int base = row * hidden;\n\
         float sum_sq = 0.0f;\n\
         for (int c = tid; c < hidden; c += kBlockThreads) {{\n\
             float xv = __bfloat162float(x[base + c]);"
    );
    if residual_add {
        let _ = writeln!(
            out,
            "        xv += __bfloat162float(residual[base + c]);\n\
             x[base + c] = __float2bfloat16_rn(xv);"
        );
    }
    let _ = writeln!(
        out,
        "        sum_sq = fmaf(xv, xv, sum_sq);\n\
         }}\n\
         float wsum = siphon_dsl::warp_reduce_sum(sum_sq);\n\
         if (lane == 0) warp_sum[warp] = wsum;\n\
         __syncthreads();\n\
         float total_sq = (lane < kWarps) ? warp_sum[lane] : 0.0f;\n\
         total_sq = siphon_dsl::warp_reduce_sum(total_sq);\n\
         const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden) + kEps);"
    );

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }

    if req.quantize_out == Some(QuantEncoding::Int8) {
        let _ = writeln!(
            out,
            "    float local_amax = 0.0f;\n\
             for (int c = tid; c < hidden; c += kBlockThreads) {{\n\
                 const float val = __bfloat162float(x[base + c]) * inv_rms * ({weight_expr});\n\
                 local_amax = fmaxf(local_amax, fabsf(val));\n\
             }}\n\
             float wmax = siphon_dsl::warp_reduce_max(local_amax);\n\
             __syncthreads();\n\
             if (lane == 0) warp_sum[warp] = wmax;\n\
             __syncthreads();\n\
             float row_amax = (lane < kWarps) ? warp_sum[lane] : 0.0f;\n\
             row_amax = siphon_dsl::warp_reduce_max(row_amax);\n\
             const float row_scale = fmaxf(row_amax / 127.0f, 1.0e-20f);\n\
             const float inv_scale = 1.0f / row_scale;\n\
             if (tid == 0 && out_scales != nullptr) out_scales[row] = row_scale;\n\
             for (int c = tid; c < hidden; c += kBlockThreads) {{\n\
                 const int out_idx = base + c;\n\
                 const float val = __bfloat162float(x[out_idx]) * inv_rms * ({weight_expr}) * inv_scale;\n\
                 siphon_dsl::store_elem(out, static_cast<size_t>(out_idx), val);\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    for (int c = tid; c < hidden; c += kBlockThreads) {{\n\
                 const int out_idx = base + c;\n\
                 float val = __bfloat162float(x[out_idx]) * inv_rms * ({weight_expr});"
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
            default_out_enc: effective_out_enc,
            indent: "        ",
        };
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(out, "    }}");
    }

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked CustomKernelOp context cleanly into CUDA codegen."
)]
pub(super) fn emit_custom_cuda(
    out: &mut String,
    sym: &str,
    custom: &CustomKernelOp,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> anyhow::Result<[u32; 3]> {
    let Some(InlineTarget::CudaPtx {
        min_sm,
        includes,
        helper_code,
        body_code,
        uses_pdl,
        pdl_mode,
        source_loc,
    }) = custom.resolve_target(arch)
    else {
        anyhow::bail!(
            "CustomKernelOp {} missing CudaPtx target for {arch}",
            custom.op_name
        );
    };

    let sched = &program.schedule;
    let effective_pdl_mode = pdl_mode.unwrap_or(if *uses_pdl {
        crate::dsl::PdlMode::Auto
    } else {
        crate::dsl::PdlMode::Off
    });
    let effective_pdl = !is_sm89 && (pdl_enabled || effective_pdl_mode != crate::dsl::PdlMode::Off);
    let explicit_manual_pdl = effective_pdl_mode == crate::dsl::PdlMode::Manual;
    let line_file = source_loc
        .file
        .as_deref()
        .map(|f| f.replace('\\', "/").replace('"', "\\\""));

    for inc in includes {
        let trimmed = inc.trim();
        if trimmed.starts_with('<') || trimmed.starts_with('"') {
            let _ = writeln!(out, "#include {trimmed}");
        } else {
            let _ = writeln!(out, "#include \"{trimmed}\"");
        }
    }

    if !custom.doc.is_empty() {
        let _ = writeln!(
            out,
            "\n// CustomKernelOp: {} (min_sm={min_sm})",
            custom.op_name
        );
        for line in custom.doc.lines() {
            let _ = writeln!(out, "// {line}");
        }
    }

    if !helper_code.trim().is_empty() {
        out.push('\n');
        if let Some(line) = source_loc.helper_line {
            let fname = line_file.as_deref().unwrap_or("<laminar>.lam");
            let _ = writeln!(out, "#line {line} \"{fname}\"");
        }
        let _ = writeln!(out, "{helper_code}");
    }

    let mut params: Vec<String> =
        Vec::with_capacity(custom.args.len() + custom.scalar_params.len());
    if custom.param_order.len() == custom.args.len() + custom.scalar_params.len()
        && !custom.param_order.is_empty()
    {
        let mut ai = 0usize;
        let mut si = 0usize;
        for &is_arg in &custom.param_order {
            if is_arg {
                let arg = &custom.args[ai];
                params.push(ptr_param(
                    arg.encoding.cuda_storage_type(),
                    &arg.name,
                    arg.role,
                    arg.read_only,
                    effective_pdl,
                ));
                ai += 1;
            } else {
                let (ty, name) = &custom.scalar_params[si];
                params.push(format!("{ty} {name}"));
                si += 1;
            }
        }
    } else {
        for arg in &custom.args {
            params.push(ptr_param(
                arg.encoding.cuda_storage_type(),
                &arg.name,
                arg.role,
                arg.read_only,
                effective_pdl,
            ));
        }
        for (ty, name) in &custom.scalar_params {
            params.push(format!("{ty} {name}"));
        }
    }

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );

    let prelude_manual_pdl = (body_code.contains("siphon_hint4::")
        || body_code.contains("siphon_qwen4_"))
        && sched.pdl.wait_after_preload;
    let has_manual_pdl_wait = explicit_manual_pdl
        || body_code.contains("pdl_wait")
        || helper_code.contains("pdl_wait")
        || prelude_manual_pdl;
    let has_pdl_active_param = custom.scalar_params.iter().any(|(_, n)| n == "pdl_active");
    if effective_pdl && !has_manual_pdl_wait {
        if has_pdl_active_param {
            let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
        } else {
            let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
        }
    }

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

    if let Some(line) = source_loc.body_line {
        let fname = line_file.as_deref().unwrap_or("<laminar>.lam");
        let _ = writeln!(out, "#line {line} \"{fname}\"");
    }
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
        let epilogue_code = emit_cuda_epilogue(&program.epilogue, &epilogue_ctx);
        let spliced = body_code.replace("// @EPILOGUE", epilogue_code.trim_end());
        let _ = writeln!(out, "{spliced}");
    } else {
        let _ = writeln!(out, "{body_code}");
    }

    let has_manual_pdl_trigger = explicit_manual_pdl
        || body_code.contains("pdl_trigger")
        || helper_code.contains("pdl_trigger")
        || prelude_manual_pdl;
    if effective_pdl && !has_manual_pdl_trigger && !matches!(sched.pdl.trigger, PdlTrigger::None) {
        if has_pdl_active_param {
            let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_trigger(); }}");
        } else {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
    }

    let _ = writeln!(out, "}}");
    Ok(custom.grid_expr)
}

fn cuda_pointwise_expr(op: PointwiseOp, args: &[String]) -> String {
    match op {
        PointwiseOp::Neg => format!("(-{})", args[0]),
        PointwiseOp::Abs => format!("fabsf({})", args[0]),
        PointwiseOp::Exp => format!("expf({})", args[0]),
        PointwiseOp::Log => format!("logf({})", args[0]),
        PointwiseOp::Sqrt => format!("sqrtf({})", args[0]),
        PointwiseOp::Rsqrt => format!("rsqrtf({})", args[0]),
        PointwiseOp::Sin => format!("sinf({})", args[0]),
        PointwiseOp::Cos => format!("cosf({})", args[0]),
        PointwiseOp::Tanh => format!("tanhf({})", args[0]),
        PointwiseOp::Sigmoid => format!("(1.0f / (1.0f + expf(-{})))", args[0]),
        PointwiseOp::Relu => format!("fmaxf({}, 0.0f)", args[0]),
        PointwiseOp::Relu2 => format!("(fmaxf({a}, 0.0f) * fmaxf({a}, 0.0f))", a = args[0]),
        PointwiseOp::Silu => format!("({a} / (1.0f + expf(-{a})))", a = args[0]),
        PointwiseOp::Gelu => format!(
            "(0.5f * {a} * (1.0f + tanhf(0.7978845608f * ({a} + 0.044715f * {a} * {a} * {a}))))",
            a = args[0]
        ),
        PointwiseOp::Square => format!("({a} * {a})", a = args[0]),
        PointwiseOp::Recip => format!("(1.0f / {})", args[0]),
        PointwiseOp::Scale(c) => format!("({} * {c:?}f)", args[0]),
        PointwiseOp::AddScalar(c) => format!("({} + {c:?}f)", args[0]),
        PointwiseOp::Clamp { min, max } => {
            format!("fminf(fmaxf({}, {min:?}f), {max:?}f)", args[0])
        }
        PointwiseOp::LeakyRelu(alpha) => {
            format!("({a} >= 0.0f ? {a} : ({a} * {alpha:?}f))", a = args[0])
        }
        PointwiseOp::Cast(_) => args[0].clone(),
        PointwiseOp::Add => format!("({} + {})", args[0], args[1]),
        PointwiseOp::Sub => format!("({} - {})", args[0], args[1]),
        PointwiseOp::Mul => format!("({} * {})", args[0], args[1]),
        PointwiseOp::Div => format!("({} / {})", args[0], args[1]),
        PointwiseOp::Max => format!("fmaxf({}, {})", args[0], args[1]),
        PointwiseOp::Min => format!("fminf({}, {})", args[0], args[1]),
        PointwiseOp::Pow => format!("powf({}, {})", args[0], args[1]),
        PointwiseOp::Where => format!("({} != 0.0f ? {} : {})", args[0], args[1], args[2]),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Delegates TileExpr-expressible fused elementwise DAGs to TileProgram and keeps a compact scalar fallback."
)]
pub(super) fn emit_fused_elementwise(
    out: &mut String,
    sym: &str,
    num_inputs: usize,
    steps: &[PointwiseStep],
    output_steps: &[usize],
    act_enc: QuantEncoding,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    if let Some(tp) = crate::dsl::tile_ir::TileProgramSpec::try_from_pointwise(
        num_inputs,
        steps,
        output_steps,
        act_enc,
    ) {
        return crate::dsl::lower_tile_cuda::emit_tile_program_cuda(
            out,
            sym,
            &tp,
            program,
            arch,
            is_sm89,
            pdl_enabled,
        );
    }
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.cuda_storage_type();
    let mut params = Vec::new();
    for i in 0..num_inputs {
        params.push(ptr_param(
            ty,
            &format!("in_{i}"),
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    for o in 0..output_steps.len() {
        params.push(ptr_param(
            ty,
            &format!("out_{o}"),
            ArgRole::Output,
            false,
            pdl_enabled,
        ));
    }
    params.push("int num_elems".to_owned());

    let mut body = String::new();
    for i in 0..num_inputs {
        let load = cuda_to_f32(act_enc, &format!("in_{i}[idx]"));
        let _ = writeln!(body, "        float v{i} = {load};");
    }
    for (si, step) in steps.iter().enumerate() {
        let vid = num_inputs + si;
        let arg_names: Vec<String> = step.args.iter().map(|&a| format!("v{a}")).collect();
        let expr = cuda_pointwise_expr(step.op, &arg_names);
        let _ = writeln!(body, "        float v{vid} = {expr};");
    }
    for (oi, &ostep) in output_steps.iter().enumerate() {
        let vid = num_inputs + ostep;
        let store = cuda_from_f32(act_enc, &format!("v{vid}"));
        let _ = writeln!(body, "        out_{oi}[idx] = {store};");
    }

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n    {}\n) {{\n\
             const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
             for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < num_elems; idx += stride) {{\n\
         {body}    }}\n\
         }}",
        params.join(",\n    ")
    );
    [64, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::EmbedLookup fields for CUDA codegen."
)]
pub(super) fn emit_embed_lookup(
    out: &mut String,
    sym: &str,
    vocab_size: usize,
    hidden: usize,
    weight_enc: QuantEncoding,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let w_ty = weight_enc.cuda_storage_type();
    let o_ty = out_enc.cuda_storage_type();
    let tok_p = ptr_param(
        "uint32_t",
        "token_ids",
        ArgRole::Metadata,
        true,
        pdl_enabled,
    );
    let w_p = ptr_param(w_ty, "weight", ArgRole::ReadOnlyWeight, true, pdl_enabled);
    let o_p = ptr_param(o_ty, "out", ArgRole::Output, false, pdl_enabled);
    let load = cuda_to_f32(weight_enc, "weight[static_cast<size_t>(tok) * hidden + d]");
    let store = cuda_from_f32(out_enc, &load);
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {tok_p}, {w_p}, {o_p}, int num_tokens, int hidden, int vocab_size\n\
         ) {{\n\
             (void)sizeof(int[{vocab_size}]); (void)sizeof(int[{hidden}]);\n\
             const int row = static_cast<int>(blockIdx.x);\n\
             if (row >= num_tokens) return;\n\
             const uint32_t tok = token_ids[row];\n\
             if (static_cast<int>(tok) >= vocab_size) return;\n\
             for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {{\n\
                 out[static_cast<size_t>(row) * hidden + d] = {store};\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Delegates LayerNorm directly through TileProgramSpec."
)]
pub(super) fn emit_layer_norm(
    out: &mut String,
    sym: &str,
    _hidden: usize,
    _eps: f32,
    has_bias: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let tp = crate::dsl::tile_ir::TileProgramSpec::layer_norm(has_bias, act_enc);
    let _ = crate::dsl::lower_tile_cuda::emit_tile_program_cuda(
        out,
        sym,
        &tp,
        program,
        arch,
        is_sm89,
        pdl_enabled,
    );
    [1, 1, 1]
}

pub(super) fn emit_quantize_mxfp8(
    out: &mut String,
    sym: &str,
    cols: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.clamp(32, 256);
    let warps = (threads / 32).max(1);
    let ty = act_enc.cuda_storage_type();
    let x_p = ptr_param(ty, "x", ArgRole::ActivationIn, true, pdl_enabled);
    let q_p = ptr_param("uint8_t", "out_q", ArgRole::Output, false, pdl_enabled);
    let sc_p = ptr_param("uint8_t", "out_scales", ArgRole::Output, false, pdl_enabled);
    let load_x = cuda_to_f32(act_enc, "x[idx]");
    let _ = writeln!(
        out,
        "\n// 1x32 OCP MXFP8 Quantizer: 1 warp (32 lanes) per 32-element block, 0 SMEM, coalesced E4M3 + UE8M0 stores.\n\
         // Dispatch grid: [ceil((rows * cols / 32) / {warps}), 1, 1], block: [{threads}, 1, 1].\n\
         extern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {x_p}, {q_p}, {sc_p},\n\
             int rows, int cols\n\
         ) {{\n\
             (void)sizeof(int[{cols}]);\n\
             const int lane = static_cast<int>(threadIdx.x) & 31;\n\
             const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
             const int blk = static_cast<int>(blockIdx.x) * {warps} + warp;\n\
             const int total_blocks = (rows * cols) >> 5;\n\
             if (blk >= total_blocks) return;\n\
             const size_t idx = static_cast<size_t>(blk) * 32 + lane;\n\
             const float v = {load_x};\n\
             float amax = fabsf(v);\n\
             #pragma unroll\n\
             for (int off = 16; off > 0; off >>= 1) {{\n\
                 amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));\n\
             }}\n\
             const uint8_t ue = siphon_dsl::amax_to_ue8m0(amax);\n\
             const float inv_sc = 1.0f / siphon_dsl::ue8m0_to_f32(ue);\n\
             out_q[idx] = siphon_dsl::f32_to_fp8_e4m3_bits(v * inv_sc);\n\
             if (lane == 0) out_scales[blk] = ue;\n\
         }}"
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Delegates Softmax forward/backward directly through TileProgramSpec."
)]
pub(super) fn emit_softmax(
    out: &mut String,
    sym: &str,
    _cols: usize,
    act_enc: QuantEncoding,
    backward: bool,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let tp = crate::dsl::tile_ir::TileProgramSpec::softmax(backward, act_enc);
    let _ = crate::dsl::lower_tile_cuda::emit_tile_program_cuda(
        out,
        sym,
        &tp,
        program,
        arch,
        is_sm89,
        pdl_enabled,
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked HyperConnectionsMix fields to TileProgram delegation and down-mix codegen."
)]
pub(super) fn emit_hyper_connections_mix_cuda(
    out: &mut String,
    sym: &str,
    hidden: usize,
    streams: usize,
    is_down: bool,
    _eps: f32,
    act_enc: QuantEncoding,
    inject_mode: HcInjectMode,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let sched = &program.schedule;
    let threads = sched.block_threads.max(32);
    if inject_mode == HcInjectMode::Inject {
        let tp = crate::dsl::tile_ir::TileProgramSpec::hc_inject(act_enc);
        let _ = crate::dsl::lower_tile_cuda::emit_tile_program_cuda(
            out,
            sym,
            &tp,
            program,
            arch,
            is_sm89,
            pdl_enabled,
        );
        return [1, streams as u32, 1];
    }
    if inject_mode == HcInjectMode::InjectRmsNorm1p {
        let tp = crate::dsl::tile_ir::TileProgramSpec::hc_inject_rms_norm_1p(act_enc);
        let _ = crate::dsl::lower_tile_cuda::emit_tile_program_cuda(
            out,
            sym,
            &tp,
            program,
            arch,
            is_sm89,
            pdl_enabled,
        );
        return [1, streams as u32, 1];
    }
    if !is_down {
        let tp = crate::dsl::tile_ir::TileProgramSpec::hc_up_mix(streams, act_enc);
        let _ = crate::dsl::lower_tile_cuda::emit_tile_program_cuda(
            out,
            sym,
            &tp,
            program,
            arch,
            is_sm89,
            pdl_enabled,
        );
        return [1, 1, 1];
    }
    let ty = act_enc.cuda_storage_type();
    let load = cuda_load_fn(act_enc);
    let store = cuda_store_fn(act_enc);
    let grid_x = (hidden as u32).div_ceil(threads).max(1);
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ void {sym}(\n\
             {ty}* __restrict__ hyper, const {ty}* __restrict__ branch_out,\n\
             const float* __restrict__ h_res, const float* __restrict__ h_post,\n\
             int rows, int hidden\n\
         ) {{\n\
             constexpr int kStreams = {streams};\n\
             int row = blockIdx.y; int c = blockIdx.x * blockDim.x + threadIdx.x;\n\
             if (row >= rows || c >= hidden) return;\n\
             {ty}* hb = hyper + static_cast<size_t>(row) * kStreams * hidden;\n\
             float s_in[kStreams];\n\
             for (int s = 0; s < kStreams; ++s) s_in[s] = {load}(hb[static_cast<size_t>(s) * hidden + c]);\n\
             float b = {load}(branch_out[static_cast<size_t>(row) * hidden + c]);\n\
             const float* hr = h_res + static_cast<size_t>(row) * kStreams * kStreams;\n\
             const float* hp = h_post + static_cast<size_t>(row) * kStreams;\n\
             for (int s = 0; s < kStreams; ++s) {{\n\
                 float acc = hp[s] * b;\n\
                 for (int k = 0; k < kStreams; ++k) acc += hr[s * kStreams + k] * s_in[k];\n\
                 hb[static_cast<size_t>(s) * hidden + c] = {store}(acc);\n\
             }}\n\
         }}"
    );
    [grid_x, 1, 1]
}

pub(super) fn emit_ple_gather_add_cuda(
    out: &mut String,
    sym: &str,
    hidden: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.cuda_storage_type();
    let load = cuda_load_fn(act_enc);
    let store = cuda_store_fn(act_enc);
    let grid_x = (hidden as u32).div_ceil(threads).max(1);
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ void {sym}(\n\
             {ty}* __restrict__ x, const {ty}* __restrict__ ple_table, const int* __restrict__ ple_ids,\n\
             int rows, int hidden, float scale\n\
         ) {{\n\
             int row = blockIdx.y; int c = blockIdx.x * blockDim.x + threadIdx.x;\n\
             if (row >= rows || c >= hidden) return;\n\
             int pid = ple_ids[row];\n\
             size_t idx = static_cast<size_t>(row) * hidden + c;\n\
             x[idx] = {store}(fmaf({load}(ple_table[static_cast<size_t>(pid) * hidden + c]), scale, {load}(x[idx])));\n\
         }}"
    );
    [grid_x, 1, 1]
}

pub(super) fn emit_h256_quant_b256f_cuda(
    out: &mut String,
    sym: &str,
    cols: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let warps = (threads / 32).max(1);
    let ty = act_enc.cuda_storage_type();
    let load = cuda_load_fn(act_enc);
    let grid_x = ((cols / 256) as u32).div_ceil(warps).max(1);
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ void {sym}(\n\
             const {ty}* __restrict__ x_in, int8_t* __restrict__ x_i8, float* __restrict__ x_scales,\n\
             int rows, int K\n\
         ) {{\n\
             int num_hblks = K >> 8; int total = rows * num_hblks;\n\
             int gb = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);\n\
             if (gb >= total) return;\n\
             int lane = threadIdx.x & 31; int row = gb / num_hblks; int hb = gb - row * num_hblks;\n\
             int k_base = (hb << 8) + (lane << 3);\n\
             float v[8];\n\
             for (int i = 0; i < 8; ++i) {{\n\
                 unsigned long long z = static_cast<unsigned long long>(k_base + i) + 0x9e3779b97f4a7c15ULL;\n\
                 z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; z ^= z >> 31;\n\
                 v[i] = {load}(x_in[static_cast<size_t>(row) * K + k_base + i]) * ((z & 1ULL) ? -1.0f : 1.0f);\n\
             }}\n\
             for (int i = 0; i < 8; i += 2) {{ float a = v[i], b = v[i+1]; v[i] = a+b; v[i+1] = a-b; }}\n\
             for (int i = 0; i < 8; i += 4) {{ float a0=v[i], b0=v[i+2], a1=v[i+1], b1=v[i+3]; v[i]=a0+b0; v[i+2]=a0-b0; v[i+1]=a1+b1; v[i+3]=a1-b1; }}\n\
             for (int i = 0; i < 4; ++i) {{ float a = v[i], b = v[i+4]; v[i] = a+b; v[i+4] = a-b; }}\n\
             for (int m = 1; m < 32; m <<= 1) {{\n\
                 bool up = (lane & m) != 0;\n\
                 for (int i = 0; i < 8; ++i) {{ float p = __shfl_xor_sync(0xffffffffu, v[i], m); v[i] = up ? (p - v[i]) : (v[i] + p); }}\n\
             }}\n\
             float amax = 0.0f;\n\
             for (int i = 0; i < 8; ++i) {{ v[i] *= 0.0625f; amax = fmaxf(amax, fabsf(v[i])); }}\n\
             for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));\n\
             float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;\n\
             if (lane == 0) x_scales[gb] = amax / 127.0f;\n\
             for (int i = 0; i < 8; ++i) x_i8[static_cast<size_t>(row) * K + k_base + i] = static_cast<int8_t>(rintf(v[i] * inv));\n\
         }}"
    );
    [grid_x, 1, 1]
}
