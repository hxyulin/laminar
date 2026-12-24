//! Custom inline CUDA codegen (`KernelBody::Custom`).

use std::fmt::Write as _;

use crate::dsl::{
    epilogue::{EpilogueContext, EpilogueRequirements, emit_cuda_epilogue},
    ext::{CustomKernelOp, InlineTarget},
    schedule::{PdlTrigger, TargetArch},
    spec::{ArgRole, KernelProgram, QuantEncoding},
};

use super::{cluster_attr, launch_bounds_attr, ptr_param};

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
