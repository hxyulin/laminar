//! Built-in kernel presets backed directly by the self-hosted `stdlib/*.lam` sources.
//!
//! All 3 structured presets live in `stdlib/blackwell_sm120.lam` as the single source of truth
//! and are parsed via [`crate::dsl::stdlib::builtin_program`].

use crate::dsl::{spec::KernelProgram, stdlib::builtin_program};

/// Canonical names of all 3 built-in structured kernel presets.
pub const PRESET_NAMES: &[&str] = &[
    "qwen4_bf16_tiled_gemm_verify",
    "qwen4_nvfp4_tc_gemm_sm120",
    "qwen4_nvfp4_gemv_cluster16_sm120",
];

/// Returns all 3 built-in structured presets in canonical order.
#[must_use]
pub fn all_presets() -> Vec<KernelProgram> {
    PRESET_NAMES
        .iter()
        .map(|&name| preset_by_name(name).unwrap_or_else(|| panic!("missing preset {name}")))
        .collect()
}

/// Looks up a built-in preset by exact name (case-sensitive).
#[must_use]
pub fn preset_by_name(name: &str) -> Option<KernelProgram> {
    if PRESET_NAMES.contains(&name) {
        builtin_program(name)
    } else {
        None
    }
}

/// Qwen 4 BF16 tiled GEMM for speculative verification (`stdlib/blackwell_sm120.lam`).
#[must_use]
pub fn qwen4_bf16_tiled_gemm_verify() -> KernelProgram {
    builtin_program("qwen4_bf16_tiled_gemm_verify").expect("embedded qwen4_bf16_tiled_gemm_verify")
}

/// Qwen 4 Blackwell `sm_120a` block-scaled NVFP4 Tensor Core GEMM (`stdlib/blackwell_sm120.lam`).
#[must_use]
pub fn qwen4_nvfp4_tc_gemm_sm120() -> KernelProgram {
    builtin_program("qwen4_nvfp4_tc_gemm_sm120").expect("embedded qwen4_nvfp4_tc_gemm_sm120")
}

/// Qwen 4 Blackwell `sm_120a` 16-CTA cluster DSMEM cross-CTA split-K NVFP4 decode GEMV (`stdlib/blackwell_sm120.lam`).
#[must_use]
pub fn qwen4_nvfp4_gemv_cluster16_sm120() -> KernelProgram {
    builtin_program("qwen4_nvfp4_gemv_cluster16_sm120")
        .expect("embedded qwen4_nvfp4_gemv_cluster16_sm120")
}
