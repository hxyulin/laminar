//! Built-in kernel presets backed directly by the self-hosted `stdlib/*.lam` sources.
//!
//! All 9 structured presets live in `stdlib/qwen4_decode.lam` and `stdlib/blackwell_sm120.lam`
//! as the single source of truth and are parsed via [`crate::dsl::stdlib::builtin_program`].

use crate::dsl::{spec::KernelProgram, stdlib::builtin_program};

/// Canonical names of all 9 built-in structured kernel presets.
pub const PRESET_NAMES: &[&str] = &[
    "qwen4_nvfp4_gemv_k2048",
    "qwen4_nvfp4_gate_up_swiglu",
    "qwen4_bf16_tiled_gemm_verify",
    "qwen4_rms_norm_quant_mxfp8",
    "qwen4_moe_down_combine_nvfp4",
    "qwen4_qsa_decode_splitkv",
    "qwen4_nvfp4_tc_gemm_sm120",
    "qwen4_nvfp4_gemv_cluster16_sm120",
    "qwen4_experts_gate_up_nvfp4_decode",
];

/// Returns all 9 built-in structured presets in canonical order.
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

/// Qwen 4 decode NVFP4 GEMV (`K = 2048`, `stdlib/qwen4_decode.lam`).
#[must_use]
pub fn qwen4_nvfp4_gemv_k2048() -> KernelProgram {
    builtin_program("qwen4_nvfp4_gemv_k2048").expect("embedded qwen4_nvfp4_gemv_k2048")
}

/// Qwen 4 fused NVFP4 gate+up SwiGLU projection (`stdlib/qwen4_decode.lam`).
#[must_use]
pub fn qwen4_nvfp4_gate_up_swiglu() -> KernelProgram {
    builtin_program("qwen4_nvfp4_gate_up_swiglu").expect("embedded qwen4_nvfp4_gate_up_swiglu")
}

/// Qwen 4 BF16 tiled GEMM for speculative verification (`stdlib/blackwell_sm120.lam`).
#[must_use]
pub fn qwen4_bf16_tiled_gemm_verify() -> KernelProgram {
    builtin_program("qwen4_bf16_tiled_gemm_verify").expect("embedded qwen4_bf16_tiled_gemm_verify")
}

/// Qwen 4 fused residual-add + `(1 + weight)` RMSNorm + inline MXFP8 quantizer (`stdlib/qwen4_decode.lam`).
#[must_use]
pub fn qwen4_rms_norm_quant_mxfp8() -> KernelProgram {
    builtin_program("qwen4_rms_norm_quant_mxfp8").expect("embedded qwen4_rms_norm_quant_mxfp8")
}

/// Qwen 4 MoE top-8 expert NVFP4 down-projection + weighted scatter-add combine (`stdlib/qwen4_decode.lam`).
#[must_use]
pub fn qwen4_moe_down_combine_nvfp4() -> KernelProgram {
    builtin_program("qwen4_moe_down_combine_nvfp4").expect("embedded qwen4_moe_down_combine_nvfp4")
}

/// Qwen 4 QSA split-KV FP8 E4M3 grouped-query attention decode kernel (`stdlib/qwen4_decode.lam`).
#[must_use]
pub fn qwen4_qsa_decode_splitkv() -> KernelProgram {
    builtin_program("qwen4_qsa_decode_splitkv").expect("embedded qwen4_qsa_decode_splitkv")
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

/// Exact drop-in ABI-compatible Qwen 4 35B-A3B `B=1` decode routed expert gate+up+SwiGLU kernel (`stdlib/qwen4_decode.lam`).
#[must_use]
pub fn qwen4_experts_gate_up_nvfp4_decode() -> KernelProgram {
    builtin_program("qwen4_experts_gate_up_nvfp4_decode")
        .expect("embedded qwen4_experts_gate_up_nvfp4_decode")
}
