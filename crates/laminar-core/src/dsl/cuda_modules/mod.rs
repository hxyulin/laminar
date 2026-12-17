//! Self-contained CUDA stdlib translation units migrated from Siphon (`linear`, `linear_fp8`,
//! `linear_nvfp4`, `linear_rows`, `linear_nvfp4_rows`, etc.).
//!
//! Each module is emitted with all local `#include "*.cuh"` directives resolved and deduplicated
//! (`#pragma once`) from Laminar's embedded header set so the resulting `.cu` compiles standalone
//! on any supported CUDA target (`sm_80` through `sm_120a`) with zero external include paths.

use std::collections::BTreeSet;

use anyhow::{bail, ensure};

use crate::dsl::schedule::TargetArch;

/// Embedded shared CUDA headers resolved when emitting [`STDLIB_CUDA_MODULES`].
const HEADERS: &[(&str, &str)] = &[
    ("arch.cuh", include_str!("include/arch.cuh")),
    (
        "attention_common.cuh",
        include_str!("include/attention_common.cuh"),
    ),
    ("cluster_sm89.cuh", include_str!("include/cluster_sm89.cuh")),
    ("conv_step.cuh", include_str!("include/conv_step.cuh")),
    ("linear_int8.cuh", include_str!("include/linear_int8.cuh")),
    ("mlx_ops.cuh", include_str!("include/mlx_ops.cuh")),
    ("mxfp8.cuh", include_str!("include/mxfp8.cuh")),
    ("packed.cuh", include_str!("include/packed.cuh")),
    ("pdl.cuh", include_str!("include/pdl.cuh")),
    ("ptx_common.cuh", include_str!("include/ptx_common.cuh")),
    ("quant_common.cuh", include_str!("include/quant_common.cuh")),
    (
        "quant_epilogue.cuh",
        include_str!("include/quant_epilogue.cuh"),
    ),
    ("race.cuh", include_str!("include/race.cuh")),
];

/// Embedded CUDA stdlib translation units `(stem, source)`.
const MODULES: &[(&str, &str)] = &[
    ("attention_decode", include_str!("attention_decode.cu")),
    ("attention_prefill", include_str!("attention_prefill.cu")),
    ("attention_rows", include_str!("attention_rows.cu")),
    ("conv", include_str!("conv.cu")),
    ("draft", include_str!("draft.cu")),
    ("elementwise", include_str!("elementwise.cu")),
    ("expert_matmul", include_str!("expert_matmul.cu")),
    ("experts", include_str!("experts.cu")),
    ("experts_rows", include_str!("experts_rows.cu")),
    ("linear", include_str!("linear.cu")),
    ("linear_fp8", include_str!("linear_fp8.cu")),
    ("linear_nvfp4", include_str!("linear_nvfp4.cu")),
    ("linear_nvfp4_rows", include_str!("linear_nvfp4_rows.cu")),
    ("linear_rows", include_str!("linear_rows.cu")),
    ("megakernel", include_str!("megakernel.cu")),
    ("misc", include_str!("misc.cu")),
    ("norm", include_str!("norm.cu")),
    ("routing", include_str!("routing.cu")),
    ("sample", include_str!("sample.cu")),
    ("spec", include_str!("spec.cu")),
    ("vision", include_str!("vision.cu")),
];

/// Canonical list of all registered CUDA stdlib module stems.
pub const STDLIB_CUDA_MODULES: &[&str] = &[
    "attention_decode",
    "attention_prefill",
    "attention_rows",
    "conv",
    "draft",
    "elementwise",
    "expert_matmul",
    "experts",
    "experts_rows",
    "linear",
    "linear_fp8",
    "linear_nvfp4",
    "linear_nvfp4_rows",
    "linear_rows",
    "megakernel",
    "misc",
    "norm",
    "routing",
    "sample",
    "spec",
    "vision",
];

fn lookup_header(name: &str) -> Option<&'static str> {
    HEADERS.iter().find(|(k, _)| *k == name).map(|(_, v)| *v)
}

fn lookup_module(name: &str) -> Option<&'static str> {
    MODULES.iter().find(|(k, _)| *k == name).map(|(_, v)| *v)
}

fn inline_includes(
    source: &str,
    seen: &mut BTreeSet<String>,
    out: &mut String,
) -> anyhow::Result<()> {
    for line in source.lines() {
        let trimmed = line.trim();
        if trimmed == "#pragma once" {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("#include") {
            let rest = rest.trim();
            if let Some(after_open) = rest.strip_prefix('"')
                && let Some((header, _)) = after_open.split_once('"')
            {
                if seen.insert(header.to_owned()) {
                    let Some(hdr_src) = lookup_header(header) else {
                        bail!("unknown embedded CUDA stdlib header `{header}`");
                    };
                    out.push_str("// --- begin laminar stdlib header: ");
                    out.push_str(header);
                    out.push_str(" ---\n");
                    inline_includes(hdr_src, seen, out)?;
                    out.push_str("// --- end laminar stdlib header: ");
                    out.push_str(header);
                    out.push_str(" ---\n");
                }
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    Ok(())
}

/// Emits a self-contained CUDA translation unit for a registered stdlib CUDA module stem
/// (e.g. `"linear"`, `"linear_fp8"`, `"linear_nvfp4"`, `"linear_rows"`, `"linear_nvfp4_rows"`).
///
/// All local `#include "*.cuh"` headers are resolved and deduplicated in-place so the emitted
/// `.cu` file compiles standalone without external include paths.
///
/// # Errors
///
/// Returns an error if `arch` is not a CUDA target, `module` is unknown, or any local header
/// reference cannot be resolved.
pub fn emit_cuda_stdlib_module(module: &str, arch: TargetArch) -> anyhow::Result<String> {
    ensure!(
        arch.is_cuda(),
        "emit_cuda_stdlib_module requires a CUDA target arch, got {arch}"
    );
    let Some(src) = lookup_module(module) else {
        bail!("unknown Laminar CUDA stdlib module `{module}`");
    };
    let mut out = String::with_capacity(src.len() + 32_768);
    out.push_str("// Generated by Laminar stdlib CUDA module emitter\n");
    out.push_str("// Module: ");
    out.push_str(module);
    out.push_str(" | Target: ");
    out.push_str(&arch.to_string());
    out.push('\n');
    let mut seen = BTreeSet::new();
    inline_includes(src, &mut seen, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_stdlib_cuda_modules_emit_self_contained_without_local_includes() {
        for &module in STDLIB_CUDA_MODULES {
            for arch in [TargetArch::CudaSm120a, TargetArch::CudaSm89] {
                let emitted = emit_cuda_stdlib_module(module, arch)
                    .unwrap_or_else(|e| panic!("emit {module} for {arch}: {e:#}"));
                assert_ne!(emitted, "");
                assert!(
                    !emitted
                        .lines()
                        .any(|l| l.trim_start().starts_with("#include \"")),
                    "unresolved local #include in emitted `{module}`"
                );
            }
        }
    }
}
