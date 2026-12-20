//! Self-contained CUDA stdlib translation units migrated from Siphon (`linear`, `linear_fp8`,
//! `linear_nvfp4`, `linear_rows`, `linear_nvfp4_rows`, etc.).
//!
//! Each module is emitted with all local `#include "*.cuh"` directives resolved and deduplicated
//! (`#pragma once`) from Laminar's embedded header set so the resulting `.cu` compiles standalone
//! on any supported CUDA target (`sm_80` through `sm_120a`) with zero external include paths.

#[cfg(feature = "backend-cuda")]
use std::collections::BTreeSet;

#[cfg(feature = "backend-cuda")]
use anyhow::{bail, ensure};

use crate::dsl::schedule::TargetArch;

/// Embedded shared CUDA headers resolved when emitting [`STDLIB_CUDA_MODULES`].
#[cfg(feature = "backend-cuda")]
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
#[cfg(feature = "backend-cuda")]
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

#[cfg(feature = "backend-cuda")]
fn lookup_header(name: &str) -> Option<&'static str> {
    HEADERS.iter().find(|(k, _)| *k == name).map(|(_, v)| *v)
}

#[cfg(feature = "backend-cuda")]
fn lookup_module(name: &str) -> Option<&'static str> {
    MODULES.iter().find(|(k, _)| *k == name).map(|(_, v)| *v)
}

#[cfg(feature = "backend-cuda")]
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

/// Declarative Laminar `TileProgram` kernels that replaced handwritten CUDA in `elementwise.cu`.
#[cfg(feature = "backend-cuda")]
const ELEMENTWISE_DECLARATIVE_LAM: &str = r"
#[pdl(wait_after_preload = false, trigger = early_stage(0))]
#[occupancy(min_blocks = 0, max_spills = 0)]
kernel attention_gate_bf16(
    act attn: bf16,
    act gate: bf16,
    out out: bf16,
    param n: u64,
) {
    tile_program elements(count = n) {
        let a = load_tile(attn, 0);
        let g = load_tile(gate, 0);
        store_tile(out, 0, a * sigmoid(g));
    }
}

#[pdl(enabled = false, wait_after_preload = false, trigger = none)]
#[occupancy(min_blocks = 0, max_spills = 0)]
kernel log_scale_bf16(
    out x: bf16,
    param row_width: u32,
    act start: u32,
    param alpha: f32,
    param n_floor: f32,
) {
    tile_program rows(rows = grid_rows, width = row_width) {
        let pos = load_scalar(start, 0) + row;
        let ratio = max((pos + 1.0) / n_floor, 1.0);
        let tau = 1.0 + alpha * log(ratio);
        let xv = load_tile(x, row * row_width);
        store_tile(x, row * row_width, xv * tau);
    }
}
";

/// Declarative Laminar `TileProgram` kernels that replaced handwritten CUDA in `norm.cu`.
#[cfg(feature = "backend-cuda")]
const NORM_DECLARATIVE_LAM: &str = r"
#[pdl(enabled = false, wait_after_preload = false, trigger = none)]
#[occupancy(min_blocks = 0, max_spills = 0)]
kernel rms_norm_bf16_2304(
    act x: bf16,
    weight weight: bf16,
    out out: bf16,
    param eps: f32,
) {
    schedule {
        threads: 576,
    }

    tile_program rows(rows = grid_rows, width = 2304) {
        let xv = load_tile(x, row * 2304);
        let w = load_tile(weight, 0);
        let inv = rsqrt(mean(xv * xv) + eps);
        store_tile(out, row * 2304, round_to(bf16, xv * inv) * w);
    }
}

#[pdl(wait_after_preload = false, trigger = early_stage(0))]
#[occupancy(min_blocks = 0, max_spills = 0)]
kernel unweighted_rms_norm_bf16_f32_2304(
    act x: bf16,
    out out: f32,
    param eps: f32,
) {
    schedule {
        threads: 576,
    }

    tile_program rows(rows = grid_rows, width = 2304) {
        let xv = load_tile(x, row * 2304);
        let inv = rsqrt(mean(xv * xv) + eps);
        store_tile(out, row * 2304, xv * inv);
    }
}

#[pdl(wait_after_preload = false, trigger = early_stage(0))]
#[occupancy(min_blocks = 0, max_spills = 0)]
kernel unweighted_rms_norm_bf16_bf16_2304(
    act x: bf16,
    out out: bf16,
    param eps: f32,
) {
    schedule {
        threads: 576,
    }

    tile_program rows(rows = grid_rows, width = 2304) {
        let xv = load_tile(x, row * 2304);
        let inv = rsqrt(mean(xv * xv) + eps);
        store_tile(out, row * 2304, xv * inv);
    }
}
";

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
#[cfg(feature = "backend-cuda")]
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
    let declarative_lam = match module {
        "elementwise" => Some(ELEMENTWISE_DECLARATIVE_LAM),
        "norm" => Some(NORM_DECLARATIVE_LAM),
        _ => None,
    };
    if let Some(lam_src) = declarative_lam {
        let parsed = crate::lang::parse_lam_module(lam_src)
            .map_err(|e| anyhow::anyhow!("declarative `{module}` TileProgram parse failed: {e}"))?;
        let lowered = crate::dsl::lower_cuda::emit_cuda_bundle(&parsed.kernels, arch)?;
        out.push_str("\n// --- begin Laminar declarative TileProgram kernels ---\n");
        out.push_str(&lowered);
        out.push_str("// --- end Laminar declarative TileProgram kernels ---\n");
    }
    Ok(out)
}

/// Emits a self-contained CUDA translation unit for a registered stdlib CUDA module stem.
///
/// Returns an error when `laminar-core` is built without the `backend-cuda` feature.
#[cfg(not(feature = "backend-cuda"))]
pub fn emit_cuda_stdlib_module(_module: &str, _arch: TargetArch) -> anyhow::Result<String> {
    anyhow::bail!("laminar-core was built without the `backend-cuda` feature")
}

#[cfg(all(test, feature = "backend-cuda"))]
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

    #[test]
    fn retired_elementwise_and_norm_symbols_emit_declaratively() {
        for arch in [TargetArch::CudaSm120a, TargetArch::CudaSm89] {
            let elem = emit_cuda_stdlib_module("elementwise", arch).expect("emit elementwise");
            assert!(elem.contains("void attention_gate_bf16("));
            assert!(elem.contains("void log_scale_bf16("));
            assert!(elem.contains("namespace siphon_dsl"));

            let norm = emit_cuda_stdlib_module("norm", arch).expect("emit norm");
            assert!(norm.contains("void rms_norm_bf16_2304("));
            assert!(norm.contains("void unweighted_rms_norm_bf16_f32_2304("));
            assert!(norm.contains("void unweighted_rms_norm_bf16_bf16_2304("));
            assert!(norm.contains("namespace siphon_dsl"));
        }
    }
}
