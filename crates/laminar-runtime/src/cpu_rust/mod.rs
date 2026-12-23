//! Zero-C++ Ahead-of-Time Rust Canonical CPU Kernel Engine (`RustCpuRuntime`).
//!
//! Executes all canonical kernels from `stdlib/core/mod.lam` natively in Rust
//! (`eval_block_ir` for `BlockIr` ops + SIMD/scalar runners for specialized MoE/GEMM/Attention)
//! with **0 ms startup compile latency** and **zero external C++ compiler (`clang++`/`g++`)
//! dependencies**.
//!
//! ### SIMD & Safety Architecture
//! - **ARM64 (`aarch64`)**: `std::arch::aarch64` NEON FMA (`vfmaq_f32`, `vaddvq_f32`, vectorized
//!   BF16 `u16 -> f32` widening via `vshll_n_u16`, and block-16/block-32 NVFP4/MXFP4 LUT dot
//!   products).
//! - **x86-64 (`x86_64`)**: runtime-dispatched `#[target_feature(enable = "avx512f")]` and
//!   `#[target_feature(enable = "avx2,fma")]` kernels via `is_x86_feature_detected!`, with
//!   portable scalar fallback.
//! - **Formal verification (`#[cfg(any(miri, kani))]`)**: forces 100% safe scalar paths so Kani
//!   CBMC and Miri verify pure safe Rust with checked slice bounds.
//! - **Bounded slice ABI**: every kernel executes over strictly bounded `&mut [u8]` logical slices
//!   (impossible to touch trailing guard canaries).

#[cfg(feature = "verify")]
use anyhow::ensure;
use anyhow::{Context as _, bail};

use crate::cpu_pool::RustHybridPool;

mod attn;
mod dflash;
mod gemm;
#[cfg(kani)]
mod kani_proofs;
mod moe;
mod moe_absvq;
mod moe_qtip;
mod moe_t16;
mod norm_elem;
mod quant;
mod simd;
#[cfg(all(test, feature = "verify"))]
mod tests;

use simd::{
    axpy_f32_bf16, axpy_f32_nvfp4, dot_bf16_f32, dot_f32, dot_f32_mxfp4_row, dot_f32_nvfp4_row,
};

/// All 95 canonical kernels natively accelerated by [`RustCpuRuntime`].
pub const RUST_CPU_CANONICAL_KERNELS: &[&str] = &[
    // Norm / Elementwise / Residual / Utility (25)
    "laminar_rmsnorm_bf16",
    "laminar_post_norm_add_rmsnorm_bf16",
    "laminar_layernorm_bf16",
    "laminar_swiglu_bf16",
    "laminar_relu2_bf16",
    "laminar_clipped_swiglu_bf16",
    "laminar_situ_bf16",
    "laminar_add_inplace_bf16",
    "laminar_add_bias_bf16",
    "laminar_attn_res_mix_bf16",
    "laminar_mhc_mix_bf16",
    "laminar_mhc_sinkhorn_f32",
    "laminar_mhc_pre_bf16",
    "laminar_mhc_post_bf16",
    "laminar_gated_stream_inject_bf16",
    "laminar_embed_nvfp4_bf16",
    "laminar_argmax_f32",
    "laminar_topk_f32_i32",
    "laminar_quant_act_nvfp4",
    "laminar_quant_act_fp8_e4m3",
    "laminar_quant_pack_nvfp4_b16_bf16",
    "laminar_quant_nvfp4_to_absvq4d256",
    "laminar_quant_nvfp4_to_absvq4096",
    "laminar_quant_nvfp4_to_absvq8d256",
    "laminar_quant_nvfp4_to_absvq8d16",
    "laminar_fwht256_bf16_to_f32",
    "laminar_fwht256_bf16",
    // NVFP4 W4A16 GEMV / GEMM / Prefill / LM-Head + Dense BF16, FP8 B32 & INT8 GEMV (14)
    "laminar_gemv_nvfp4_bf16",
    "laminar_gemv_nvfp4_qkvg_bf16",
    "laminar_gemv_nvfp4_gate_up_swiglu_bf16",
    "laminar_gemm_nvfp4_bf16",
    "laminar_gemm_nvfp4_qkvg_bf16",
    "laminar_gemm_nvfp4_gate_up_swiglu_bf16",
    "laminar_gemm_nvfp4_prefill_bf16",
    "laminar_gemm_nvfp4_prefill_qkvg_bf16",
    "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
    "laminar_lm_head_nvfp4_f32",
    "laminar_gemv_int8_rowwise_f32",
    "laminar_gemm_bf16",
    "laminar_gemm_bf16_small_n",
    "laminar_gemm_fp8_b32_ue8m0_bf16",
    // Attention & RoPE (16)
    "laminar_qk_norm_rope_kv_append_bf16",
    "laminar_qk_norm_rope_kv_append_bf16_batched",
    "laminar_qk_norm_kv_append_nvfp4",
    "laminar_qk_norm_kv_append_nvfp4_batched",
    "laminar_rope_interleaved_partial_bf16",
    "laminar_gqa_attn_bf16",
    "laminar_gqa_attn_bf16_batched",
    "laminar_gqa_attn_bf16_splitk",
    "laminar_gqa_attn_bf16_batched_splitk",
    "laminar_gqa_attn_nvfp4_splitk",
    "laminar_gqa_attn_nvfp4_splitk_batched",
    "laminar_gqa_attn_splitk_reduce",
    "laminar_gqa_attn_sink_bf16",
    "laminar_sparse_kv_attn_sink_bf16",
    "laminar_sparse_kv_attn_sink_nvfp4",
    "laminar_indexer_score_bf16",
    // MoE (28)
    "laminar_moe_router_sigmoid_bias_topk",
    "laminar_moe_router_softmax_topk",
    "laminar_moe_router_group_topk",
    "laminar_moe_csr_group_u32",
    "laminar_moe_mxfp4_w1_act",
    "laminar_moe_mxfp4_gate_up_swiglu",
    "laminar_moe_mxfp4_w2_combine",
    "laminar_moe_mxfp4_gate_up_swiglu_csr",
    "laminar_moe_mxfp4_w2_combine_csr",
    "laminar_moe_nvfp4_w1_act",
    "laminar_moe_nvfp4_w2_combine",
    "laminar_moe_nvfp4_gate_up_swiglu",
    "laminar_moe_nvfp4_pe_gate_up_swiglu",
    "laminar_moe_nvfp4_pe_w2_combine",
    "laminar_moe_nvfp4_pe_gate_up_swiglu_csr",
    "laminar_moe_nvfp4_pe_w2_combine_csr",
    "laminar_moe_bf16_gate_up_swiglu",
    "laminar_moe_bf16_down_combine",
    "laminar_moe_bf16_w1_relu2",
    "laminar_moe_nvfp4_w1_relu2",
    "laminar_moe_absvq4d256_gate_up_swiglu",
    "laminar_moe_absvq4d256_w2_combine",
    "laminar_moe_absvq4d256_gate_up_swiglu_csr",
    "laminar_moe_absvq4d256_w2_combine_csr",
    "laminar_moe_absvq4096_gate_up_swiglu",
    "laminar_moe_absvq4096_w2_combine",
    "laminar_moe_absvq4096_gate_up_swiglu_csr",
    "laminar_moe_absvq4096_w2_combine_csr",
    "laminar_moe_absvq8d256_gate_up_swiglu",
    "laminar_moe_absvq8d256_w2_combine",
    "laminar_moe_absvq8d256_gate_up_swiglu_csr",
    "laminar_moe_absvq8d256_w2_combine_csr",
    "laminar_moe_absvq8d16_gate_up_swiglu",
    "laminar_moe_absvq8d16_w2_combine",
    "laminar_moe_absvq8d16_gate_up_swiglu_csr",
    "laminar_moe_absvq8d16_w2_combine_csr",
    "laminar_moe_qtip_v2_k3_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k3_w2_combine_csr",
    "laminar_moe_qtip_v2_k4_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k4_w2_combine_csr",
    "laminar_moe_qtip_v2_k5_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k5_w2_combine_csr",
    "laminar_moe_qtip_v2_k6_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k6_w2_combine_csr",
    "laminar_moe_qtip_v2_k7_gate_up_swiglu_csr",
    "laminar_moe_qtip_v2_k7_w2_combine_csr",
    "laminar_moe_t16_k2_gate_up_swiglu_csr",
    "laminar_moe_t16_k2_w2_combine_csr",
    "laminar_moe_t16_k3_gate_up_swiglu_csr",
    "laminar_moe_t16_k3_w2_combine_csr",
    "laminar_moe_t16_k4_gate_up_swiglu_csr",
    "laminar_moe_t16_k4_w2_combine_csr",
    "laminar_moe_t16_k5_gate_up_swiglu_csr",
    "laminar_moe_t16_k5_w2_combine_csr",
    "laminar_moe_t16_k6_gate_up_swiglu_csr",
    "laminar_moe_t16_k6_w2_combine_csr",
    "laminar_moe_t16_k7_gate_up_swiglu_csr",
    "laminar_moe_t16_k7_w2_combine_csr",
    "laminar_moe_t16_k8_gate_up_swiglu_csr",
    "laminar_moe_t16_k8_w2_combine_csr",
    // SSM / Linear Attention (5)
    "laminar_mamba2_conv1d_silu",
    "laminar_mamba2_ssd_scan",
    "laminar_mamba_rmsnorm_gated_bf16",
    "laminar_conv1d_short_bf16",
    "laminar_delta_rule_step_bf16",
    // DFlash-2 (7)
    "laminar_dflash_qk_norm_rope_kv_append",
    "laminar_dflash_conv_apply",
    "laminar_dflash_attn_bf16",
    "laminar_dflash_topk_vocab",
    "laminar_dflash_selector_score",
    "laminar_dflash_pack_taps",
    "laminar_sample_topkp_dflash_f32",
];

/// Typed 4-byte scalar argument for [`RustCpuRuntime::dispatch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RustCpuScalar {
    /// Unsigned 32-bit integer parameter.
    U32(u32),
    /// IEEE binary32 floating-point parameter.
    F32(f32),
}

impl From<u32> for RustCpuScalar {
    fn from(v: u32) -> Self {
        Self::U32(v)
    }
}

impl From<f32> for RustCpuScalar {
    fn from(v: f32) -> Self {
        Self::F32(v)
    }
}

impl RustCpuScalar {
    pub(super) const fn as_u32(self) -> u32 {
        match self {
            Self::U32(v) => v,
            Self::F32(v) => v.to_bits(),
        }
    }

    const fn as_usize(self) -> usize {
        self.as_u32() as usize
    }

    const fn as_f32(self) -> f32 {
        match self {
            Self::F32(v) => v,
            Self::U32(v) => f32::from_bits(v),
        }
    }
}

/// Exact OCP/NVIDIA FP4 E2M1 lookup table (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`).
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Const-computable exact OCP FP8 E4M3FN byte decoder (`0x7F`/`0xFF` -> `NaN`, max `448.0`).
#[must_use]
pub const fn fp8_e4m3_to_f32_const(bits: u8) -> f32 {
    let sign = (bits & 0x80) != 0;
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    let mag: f32 = if exp == 0 {
        if mant == 0 {
            0.0
        } else {
            // Subnormal: mant * 2^-9
            (mant as f32) * (1.0 / 512.0)
        }
    } else {
        // Normal: (1 + mant / 8) * 2^(exp - 7)
        // Construct exact IEEE f32 bits: unbiased = exp - 7, f32_exp = exp - 7 + 127 = exp + 120.
        let f32_exp = (exp as u32 + 120) << 23;
        let f32_mant = (mant as u32) << 20;
        f32::from_bits(f32_exp | f32_mant)
    };
    if sign { -mag } else { mag }
}

const fn build_fp8_e4m3_lut() -> [f32; 256] {
    let mut table = [0.0_f32; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = fp8_e4m3_to_f32_const(i as u8);
        i += 1;
    }
    table
}

/// Compile-time 256-entry OCP FP8 E4M3FN lookup table.
pub const FP8_E4M3_LUT: [f32; 256] = build_fp8_e4m3_lut();

/// Const-computable exact OCP UE8M0 pure-exponent decoder (`2^(bits - 127)`, `0xFF` -> `NaN`).
#[must_use]
pub const fn ue8m0_to_f32_const(bits: u8) -> f32 {
    if bits == 0xFF {
        return f32::NAN;
    }
    if bits == 0 {
        // 2^-127 is an IEEE-754 f32 subnormal: bit 22 set (`0x0040_0000`).
        return f32::from_bits(0x0040_0000);
    }
    f32::from_bits((bits as u32) << 23)
}

const fn build_ue8m0_lut() -> [f32; 256] {
    let mut table = [0.0_f32; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = ue8m0_to_f32_const(i as u8);
        i += 1;
    }
    table
}

/// Compile-time 256-entry OCP UE8M0 power-of-two scale lookup table.
pub const UE8M0_LUT: [f32; 256] = build_ue8m0_lut();

/// Decodes IEEE/Google BF16 raw bits to `f32`.
#[inline]
#[must_use]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Encodes `f32` to BF16 raw bits using exact round-to-nearest-even.
#[inline]
#[must_use]
pub const fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = bits & 0x7F80_0000;
    let frac = bits & 0x007F_FFFF;
    if exp == 0x7F80_0000 && frac != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Encodes `f32` to OCP/NVIDIA FP4 E2M1 4-bit nibble matching Laminar's canonical thresholds.
#[inline]
#[must_use]
pub fn f32_to_e2m1(val: f32) -> u8 {
    let sign: u8 = if val.is_sign_negative() { 0x08 } else { 0x00 };
    let a = val.abs().min(6.0);
    let code: u8 = if a < 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a < 2.50 {
        4
    } else if a < 3.50 {
        5
    } else if a < 5.00 {
        6
    } else {
        7
    };
    sign | code
}

/// Encodes `f32` to OCP FP8 E4M3FN byte with exact round-to-nearest-even and saturation at `±448.0`.
#[inline]
#[must_use]
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7F;
    }
    let sign: u8 = if val.is_sign_negative() { 0x80 } else { 0x00 };
    let a = val.abs();
    if a == 0.0 {
        return sign;
    }
    if a >= 448.0 {
        return sign | 0x7E;
    }
    // Binary search over the strictly monotonic 127 finite non-negative codes `0..=126`, then pick
    // nearest with round-to-nearest-even tie breaking.
    let mut lo = 0usize;
    let mut hi = 0x7Eusize;
    while lo + 1 < hi {
        let mid = lo.midpoint(hi);
        if FP8_E4M3_LUT[mid] <= a {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let d_lo = (a - FP8_E4M3_LUT[lo]).abs();
    let d_hi = (FP8_E4M3_LUT[hi] - a).abs();
    let best = if d_lo < d_hi {
        lo
    } else if d_hi < d_lo {
        hi
    } else if (lo & 1) == 0 {
        lo
    } else {
        hi
    };
    sign | (best as u8)
}

/// Computes the sliding-window ring-buffer slot index `pos % kv_cap` (formally verified under Kani).
#[inline]
#[must_use]
pub const fn swa_ring_slot(pos: usize, kv_cap: usize) -> usize {
    pos % kv_cap
}

#[inline]
pub(super) fn read_bf16(bytes: &[u8], idx: usize) -> f32 {
    let off = idx * 2;
    let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
    bf16_to_f32(bits)
}

#[inline]
pub(super) fn write_bf16(bytes: &mut [u8], idx: usize, val: f32) {
    let off = idx * 2;
    let le = f32_to_bf16(val).to_le_bytes();
    bytes[off] = le[0];
    bytes[off + 1] = le[1];
}

#[inline]
pub(super) fn read_f32(bytes: &[u8], idx: usize) -> f32 {
    let off = idx * 4;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
pub(super) fn write_f32(bytes: &mut [u8], idx: usize, val: f32) {
    let off = idx * 4;
    let le = val.to_le_bytes();
    bytes[off] = le[0];
    bytes[off + 1] = le[1];
    bytes[off + 2] = le[2];
    bytes[off + 3] = le[3];
}

#[inline]
pub(super) fn read_u32(bytes: &[u8], idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
pub(super) fn write_u32(bytes: &mut [u8], idx: usize, val: u32) {
    let off = idx * 4;
    let le = val.to_le_bytes();
    bytes[off] = le[0];
    bytes[off + 1] = le[1];
    bytes[off + 2] = le[2];
    bytes[off + 3] = le[3];
}

#[inline]
pub(super) fn write_i32(bytes: &mut [u8], idx: usize, val: i32) {
    let off = idx * 4;
    let le = val.to_le_bytes();
    bytes[off] = le[0];
    bytes[off + 1] = le[1];
    bytes[off + 2] = le[2];
    bytes[off + 3] = le[3];
}

#[inline]
pub(super) fn write_f16_from_f32(bytes: &mut [u8], idx: usize, val: f32) {
    let off = idx * 2;
    let bits = laminar_core::dsl::f64_to_f16(f64::from(val));
    let le = bits.to_le_bytes();
    bytes[off] = le[0];
    bytes[off + 1] = le[1];
}

#[inline]
pub(super) fn decode_bf16_row_to_f32(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    debug_assert!(src.len() >= n * 2);
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = read_bf16(src, i);
    }
}

#[inline]
pub(super) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(super) fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

/// Zero-C++ Ahead-of-Time Rust CPU execution runtime supporting all 47 canonical Laminar kernels.
#[derive(Debug)]
pub struct RustCpuRuntime {
    pool: RustHybridPool,
}

impl Default for RustCpuRuntime {
    fn default() -> Self {
        Self::new()
    }
}

/// Safe helper that borrows distinct mutable sub-slices from `backing` according to `indices` and
/// `logical_lens` (guaranteeing every slice passed to [`RustCpuRuntime::dispatch`] is strictly
/// bounded to its logical length and never exposes guard canary tails).
#[cfg(feature = "verify")]
pub(crate) fn with_disjoint_logical_slices<R>(
    backing: &mut [Vec<u8>],
    indices: &[usize],
    logical_lens: &[usize],
    f: impl FnOnce(&mut [&mut [u8]]) -> anyhow::Result<R>,
) -> anyhow::Result<R> {
    // Verify all requested indices are in bounds and pairwise distinct.
    for (pos, &bi) in indices.iter().enumerate() {
        ensure!(
            bi < backing.len(),
            "buffer index {bi} out of bounds (len={})",
            backing.len()
        );
        ensure!(
            logical_lens[bi] <= backing[bi].len(),
            "logical len {} exceeds backing len {}",
            logical_lens[bi],
            backing[bi].len()
        );
        for &other in &indices[pos + 1..] {
            ensure!(
                bi != other,
                "duplicate buffer index {bi} in RustCpuRuntime dispatch"
            );
        }
    }

    // Extract disjoint mutable slices using safe `split_at_mut` over sorted indices, then
    // permute back into `indices` order (100% safe Rust, zero raw pointers!).
    let mut order: Vec<(usize, usize)> = indices
        .iter()
        .copied()
        .enumerate()
        .map(|(arg_pos, bi)| (bi, arg_pos))
        .collect();
    order.sort_unstable_by_key(|&(bi, _)| bi);

    let mut extracted: Vec<Option<&mut [u8]>> = (0..indices.len()).map(|_| None).collect();
    let mut cursor = 0usize;
    let mut rest: &mut [Vec<u8>] = backing;
    for (bi, arg_pos) in order {
        let skip = bi - cursor;
        let (_, tail) = rest.split_at_mut(skip);
        let (head, next) = tail.split_at_mut(1);
        extracted[arg_pos] = Some(&mut head[0][..logical_lens[bi]]);
        rest = next;
        cursor = bi + 1;
    }

    let mut ordered: Vec<&mut [u8]> = extracted
        .into_iter()
        .map(|opt| opt.context("internal disjoint slice extraction error"))
        .collect::<anyhow::Result<_>>()?;
    f(&mut ordered)
}

impl RustCpuRuntime {
    /// Creates a runtime backed by a host-sized [`RustHybridPool`] (**0 ms startup time**).
    #[must_use]
    pub fn new() -> Self {
        Self {
            pool: RustHybridPool::new(),
        }
    }

    /// Creates a runtime with an explicit worker thread count.
    #[must_use]
    pub fn with_threads(num_threads: usize) -> Self {
        Self {
            pool: RustHybridPool::with_threads(num_threads),
        }
    }

    /// Returns the active SIMD ISA string detected on this host.
    #[must_use]
    pub fn isa_name(&self) -> &'static str {
        #[cfg(any(miri, kani))]
        {
            "scalar-verified"
        }
        #[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
        {
            "aarch64-neon"
        }
        #[cfg(all(target_arch = "x86_64", not(any(miri, kani))))]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                "x86_64-avx512f"
            } else if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                "x86_64-avx2-fma"
            } else {
                "x86_64-scalar"
            }
        }
        #[cfg(all(
            not(any(target_arch = "aarch64", target_arch = "x86_64")),
            not(any(miri, kani))
        ))]
        {
            "scalar"
        }
    }

    /// Returns a human-readable device description string.
    #[must_use]
    pub fn device_name(&self) -> String {
        format!(
            "Rust CPU ({}, {}, {}T)",
            std::env::consts::ARCH,
            self.isa_name(),
            self.pool.num_threads()
        )
    }

    /// Lowers any `BlockIr`-supported [`laminar_core::dsl::KernelProgram`] (including any
    /// user-written `.lam` `ScalarKernel` `map` / `reduce_rows` kernel) through all 4 deterministic
    /// verification passes and executes it in pure Rust at the requested precision
    /// ([`laminar_core::dsl::EvalPrecision::F32`] or [`laminar_core::dsl::EvalPrecision::F64`]).
    ///
    /// When `grid` or `block` is `None`, launch geometry is derived automatically for
    /// `KernelBody::ScalarKernel` and canonical `BlockIr` kernels.
    ///
    /// # Errors
    /// Returns an error if the program does not lower to `BlockIr`, fails any verification pass,
    /// or fails execution (e.g. out-of-bounds access or missing scalar bound).
    pub fn eval_program(
        program: &laminar_core::dsl::KernelProgram,
        bufs: &mut [&mut [u8]],
        scalars: &[laminar_core::dsl::EvalScalar],
        grid: Option<[u32; 3]>,
        block: Option<[u32; 3]>,
        prec: laminar_core::dsl::EvalPrecision,
    ) -> anyhow::Result<()> {
        let (kernel, _report) = laminar_core::dsl::try_lower_to_block_ir(program)
            .with_context(|| format!("kernel `{}` does not lower to BlockIr", program.name))??;
        let (auto_grid, auto_block) = match &program.body {
            laminar_core::dsl::KernelBody::ScalarKernel(sk) => {
                sk.resolve_launch(scalars, kernel.launch.block_dim[0])?
            }
            _ => laminar_core::dsl::canonical_block_launch(&kernel.name, scalars)
                .unwrap_or((kernel.launch.default_grid, kernel.launch.block_dim)),
        };
        laminar_core::dsl::eval_block_ir(
            &kernel,
            bufs,
            scalars,
            grid.unwrap_or(auto_grid),
            block.unwrap_or(auto_block),
            prec,
        )
    }

    /// Executes any `BlockIr`-lowerable [`laminar_core::dsl::KernelProgram`] (including custom
    /// inline `.lam` `ScalarKernel`s) in single-precision (`f32`) pure Rust.
    ///
    /// # Errors
    /// Returns an error if lowering, verification, or execution fails.
    pub fn eval_program_f32(
        program: &laminar_core::dsl::KernelProgram,
        bufs: &mut [&mut [u8]],
        scalars: &[laminar_core::dsl::EvalScalar],
        grid: Option<[u32; 3]>,
        block: Option<[u32; 3]>,
    ) -> anyhow::Result<()> {
        Self::eval_program(
            program,
            bufs,
            scalars,
            grid,
            block,
            laminar_core::dsl::EvalPrecision::F32,
        )
    }

    /// Executes any `BlockIr`-lowerable [`laminar_core::dsl::KernelProgram`] (including custom
    /// inline `.lam` `ScalarKernel`s) as its own automatic `FP64` reference oracle.
    ///
    /// # Errors
    /// Returns an error if lowering, verification, or execution fails.
    pub fn eval_program_f64(
        program: &laminar_core::dsl::KernelProgram,
        bufs: &mut [&mut [u8]],
        scalars: &[laminar_core::dsl::EvalScalar],
        grid: Option<[u32; 3]>,
        block: Option<[u32; 3]>,
    ) -> anyhow::Result<()> {
        Self::eval_program(
            program,
            bufs,
            scalars,
            grid,
            block,
            laminar_core::dsl::EvalPrecision::F64,
        )
    }

    /// Dispatches one of the 47 canonical kernels over strictly bounded byte slices and typed
    /// scalars matching `stdlib/core/mod.lam` / `full_cuda_params()` ABI order.
    #[expect(
        clippy::too_many_lines,
        reason = "Central dispatch table mapping all 78 canonical kernel symbols to their native Rust CPU implementations."
    )]
    pub fn dispatch(
        &self,
        symbol: &str,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        // Fast native SIMD/parallel Rust CPU implementations run first for heavy compute ops
        // (GEMM, GQA attention, MoE, Mamba-2, DFlash-2); every other canonical `BlockIr` kernel
        // falls through to the universal `eval_canonical_block_ir` interpreter in the wildcard arm.
        match symbol {
            // --- NVFP4 W4A16 & Dense BF16 GEMV/GEMM (11) ---
            "laminar_gemv_nvfp4_bf16" => self.k_gemv_nvfp4_bf16(bufs, scalars),
            "laminar_gemv_nvfp4_qkvg_bf16" => self.k_gemv_nvfp4_qkvg_bf16(bufs, scalars),
            "laminar_gemv_nvfp4_gate_up_swiglu_bf16" => {
                self.k_gemv_nvfp4_gate_up_swiglu_bf16(bufs, scalars)
            }
            "laminar_gemm_nvfp4_bf16" | "laminar_gemm_nvfp4_prefill_bf16" => {
                self.k_gemm_nvfp4_bf16(bufs, scalars)
            }
            "laminar_gemm_nvfp4_qkvg_bf16" | "laminar_gemm_nvfp4_prefill_qkvg_bf16" => {
                self.k_gemm_nvfp4_qkvg_bf16(bufs, scalars)
            }
            "laminar_gemm_nvfp4_gate_up_swiglu_bf16"
            | "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16" => {
                self.k_gemm_nvfp4_gate_up_swiglu_bf16(bufs, scalars)
            }
            "laminar_lm_head_nvfp4_f32" => self.k_lm_head_nvfp4_f32(bufs, scalars),
            "laminar_gemm_bf16" => self.k_gemm_bf16(bufs, scalars),
            "laminar_gemv_int8_rowwise_f32" => Self::k_gemv_int8_rowwise_f32(bufs, scalars),

            // --- GQA Attention (6) ---
            "laminar_gqa_attn_bf16" => self.k_gqa_attn_bf16(bufs, scalars),
            "laminar_gqa_attn_bf16_batched" => self.k_gqa_attn_bf16_batched(bufs, scalars),
            "laminar_gqa_attn_bf16_splitk" => self.k_gqa_attn_bf16_splitk(bufs, scalars),
            "laminar_gqa_attn_bf16_batched_splitk" => {
                self.k_gqa_attn_bf16_batched_splitk(bufs, scalars)
            }
            "laminar_gqa_attn_nvfp4_splitk" => self.k_gqa_attn_nvfp4_splitk(bufs, scalars),
            "laminar_gqa_attn_nvfp4_splitk_batched" => {
                self.k_gqa_attn_nvfp4_splitk_batched(bufs, scalars)
            }

            // --- MoE Routed Experts (9) ---
            "laminar_moe_mxfp4_w1_act" => self.k_moe_mxfp4_w1_act(bufs, scalars),
            "laminar_moe_mxfp4_w2_combine" => self.k_moe_mxfp4_w2_combine(bufs, scalars),
            "laminar_moe_nvfp4_w1_act" => self.k_moe_nvfp4_w1_act(bufs, scalars),
            "laminar_moe_nvfp4_w2_combine" => self.k_moe_nvfp4_w2_combine(bufs, scalars),
            "laminar_moe_nvfp4_gate_up_swiglu" => self.k_moe_nvfp4_gate_up_swiglu(bufs, scalars),
            "laminar_moe_bf16_gate_up_swiglu" => self.k_moe_bf16_gate_up_swiglu(bufs, scalars),
            "laminar_moe_bf16_down_combine" => self.k_moe_bf16_down_combine(bufs, scalars),
            "laminar_moe_bf16_w1_relu2" => self.k_moe_bf16_w1_relu2(bufs, scalars),
            "laminar_moe_nvfp4_w1_relu2" => self.k_moe_nvfp4_w1_relu2(bufs, scalars),

            // --- Mamba-2 SSM & TopK (4) ---
            "laminar_mamba2_conv1d_silu" => self.k_mamba2_conv1d_silu(bufs, scalars),
            "laminar_mamba2_ssd_scan" => self.k_mamba2_ssd_scan(bufs, scalars),
            "laminar_mamba_rmsnorm_gated_bf16" => self.k_mamba_rmsnorm_gated_bf16(bufs, scalars),
            "laminar_topk_f32_i32" => Self::k_topk_f32_i32(bufs, scalars),

            // --- AbsVQ / MXFP4 / NVFP4-PE SwiGLU & CSR MoE + Quantizers (23) ---
            "laminar_fwht256_bf16_to_f32" => Self::k_fwht256_bf16_to_f32(bufs, scalars),
            "laminar_fwht256_bf16" => Self::k_fwht256_bf16(bufs, scalars),
            "laminar_moe_absvq4d256_gate_up_swiglu" => {
                Self::k_moe_absvq4d256_gate_up_swiglu(bufs, scalars)
            }
            "laminar_moe_absvq4d256_w2_combine" => Self::k_moe_absvq4d256_w2_combine(bufs, scalars),
            "laminar_moe_absvq4096_w2_combine" => Self::k_moe_absvq4096_w2_combine(bufs, scalars),
            "laminar_moe_absvq4096_gate_up_swiglu" => {
                Self::k_moe_absvq4096_gate_up_swiglu(bufs, scalars)
            }
            "laminar_moe_mxfp4_gate_up_swiglu" => Self::k_moe_mxfp4_gate_up_swiglu(bufs, scalars),
            "laminar_moe_nvfp4_pe_gate_up_swiglu" => {
                Self::k_moe_nvfp4_pe_gate_up_swiglu(bufs, scalars)
            }
            "laminar_moe_nvfp4_pe_w2_combine" => Self::k_moe_nvfp4_pe_w2_combine(bufs, scalars),
            "laminar_moe_csr_group_u32" => Self::k_moe_csr_group_u32(bufs, scalars),
            "laminar_moe_nvfp4_pe_gate_up_swiglu_csr" => {
                Self::k_moe_nvfp4_pe_gate_up_swiglu_csr(bufs, scalars)
            }
            "laminar_moe_nvfp4_pe_w2_combine_csr" => {
                Self::k_moe_nvfp4_pe_w2_combine_csr(bufs, scalars)
            }
            "laminar_moe_mxfp4_gate_up_swiglu_csr" => {
                Self::k_moe_mxfp4_gate_up_swiglu_csr(bufs, scalars)
            }
            "laminar_moe_mxfp4_w2_combine_csr" => Self::k_moe_mxfp4_w2_combine_csr(bufs, scalars),
            "laminar_moe_absvq4d256_gate_up_swiglu_csr" => {
                Self::k_moe_absvq4d256_gate_up_swiglu_csr(bufs, scalars)
            }
            "laminar_moe_absvq4d256_w2_combine_csr" => {
                Self::k_moe_absvq4d256_w2_combine_csr(bufs, scalars)
            }
            "laminar_moe_absvq4096_gate_up_swiglu_csr" => {
                Self::k_moe_absvq4096_gate_up_swiglu_csr(bufs, scalars)
            }
            "laminar_moe_absvq4096_w2_combine_csr" => {
                Self::k_moe_absvq4096_w2_combine_csr(bufs, scalars)
            }
            "laminar_moe_absvq8d256_gate_up_swiglu" => {
                Self::k_moe_absvq8d_small_gate_up_swiglu(bufs, scalars, false)
            }
            "laminar_moe_absvq8d256_w2_combine" => {
                Self::k_moe_absvq8d_small_w2_combine(bufs, scalars, false)
            }
            "laminar_moe_absvq8d256_gate_up_swiglu_csr" => {
                Self::k_moe_absvq8d_small_gate_up_swiglu_csr(bufs, scalars, false)
            }
            "laminar_moe_absvq8d256_w2_combine_csr" => {
                Self::k_moe_absvq8d_small_w2_combine_csr(bufs, scalars, false)
            }
            "laminar_moe_absvq8d16_gate_up_swiglu" => {
                Self::k_moe_absvq8d_small_gate_up_swiglu(bufs, scalars, true)
            }
            "laminar_moe_absvq8d16_w2_combine" => {
                Self::k_moe_absvq8d_small_w2_combine(bufs, scalars, true)
            }
            "laminar_moe_absvq8d16_gate_up_swiglu_csr" => {
                Self::k_moe_absvq8d_small_gate_up_swiglu_csr(bufs, scalars, true)
            }
            "laminar_moe_absvq8d16_w2_combine_csr" => {
                Self::k_moe_absvq8d_small_w2_combine_csr(bufs, scalars, true)
            }
            "laminar_moe_qtip_v2_k3_gate_up_swiglu_csr" => {
                Self::k_moe_qtip_v2_gate_up_swiglu_csr(bufs, scalars, 3)
            }
            "laminar_moe_qtip_v2_k3_w2_combine_csr" => {
                Self::k_moe_qtip_v2_w2_combine_csr(bufs, scalars, 3)
            }
            "laminar_moe_qtip_v2_k4_gate_up_swiglu_csr" => {
                Self::k_moe_qtip_v2_gate_up_swiglu_csr(bufs, scalars, 4)
            }
            "laminar_moe_qtip_v2_k4_w2_combine_csr" => {
                Self::k_moe_qtip_v2_w2_combine_csr(bufs, scalars, 4)
            }
            "laminar_moe_qtip_v2_k5_gate_up_swiglu_csr" => {
                Self::k_moe_qtip_v2_gate_up_swiglu_csr(bufs, scalars, 5)
            }
            "laminar_moe_qtip_v2_k5_w2_combine_csr" => {
                Self::k_moe_qtip_v2_w2_combine_csr(bufs, scalars, 5)
            }
            "laminar_moe_qtip_v2_k6_gate_up_swiglu_csr" => {
                Self::k_moe_qtip_v2_gate_up_swiglu_csr(bufs, scalars, 6)
            }
            "laminar_moe_qtip_v2_k6_w2_combine_csr" => {
                Self::k_moe_qtip_v2_w2_combine_csr(bufs, scalars, 6)
            }
            "laminar_moe_qtip_v2_k7_gate_up_swiglu_csr" => {
                Self::k_moe_qtip_v2_gate_up_swiglu_csr(bufs, scalars, 7)
            }
            "laminar_moe_qtip_v2_k7_w2_combine_csr" => {
                Self::k_moe_qtip_v2_w2_combine_csr(bufs, scalars, 7)
            }
            "laminar_moe_t16_k2_gate_up_swiglu_csr" => {
                Self::k_moe_t16_gate_up_swiglu_csr(bufs, scalars, 2)
            }
            "laminar_moe_t16_k2_w2_combine_csr" => Self::k_moe_t16_w2_combine_csr(bufs, scalars, 2),
            "laminar_moe_t16_k3_gate_up_swiglu_csr" => {
                Self::k_moe_t16_gate_up_swiglu_csr(bufs, scalars, 3)
            }
            "laminar_moe_t16_k3_w2_combine_csr" => Self::k_moe_t16_w2_combine_csr(bufs, scalars, 3),
            "laminar_moe_t16_k4_gate_up_swiglu_csr" => {
                Self::k_moe_t16_gate_up_swiglu_csr(bufs, scalars, 4)
            }
            "laminar_moe_t16_k4_w2_combine_csr" => Self::k_moe_t16_w2_combine_csr(bufs, scalars, 4),
            "laminar_moe_t16_k5_gate_up_swiglu_csr" => {
                Self::k_moe_t16_gate_up_swiglu_csr(bufs, scalars, 5)
            }
            "laminar_moe_t16_k5_w2_combine_csr" => Self::k_moe_t16_w2_combine_csr(bufs, scalars, 5),
            "laminar_moe_t16_k6_gate_up_swiglu_csr" => {
                Self::k_moe_t16_gate_up_swiglu_csr(bufs, scalars, 6)
            }
            "laminar_moe_t16_k6_w2_combine_csr" => Self::k_moe_t16_w2_combine_csr(bufs, scalars, 6),
            "laminar_moe_t16_k7_gate_up_swiglu_csr" => {
                Self::k_moe_t16_gate_up_swiglu_csr(bufs, scalars, 7)
            }
            "laminar_moe_t16_k7_w2_combine_csr" => Self::k_moe_t16_w2_combine_csr(bufs, scalars, 7),
            "laminar_moe_t16_k8_gate_up_swiglu_csr" => {
                Self::k_moe_t16_gate_up_swiglu_csr(bufs, scalars, 8)
            }
            "laminar_moe_t16_k8_w2_combine_csr" => Self::k_moe_t16_w2_combine_csr(bufs, scalars, 8),
            "laminar_quant_nvfp4_to_absvq4d256" => Self::k_quant_nvfp4_to_absvq4d256(bufs, scalars),
            "laminar_quant_nvfp4_to_absvq4096" => Self::k_quant_nvfp4_to_absvq4096(bufs, scalars),
            "laminar_quant_nvfp4_to_absvq8d256" => Self::k_quant_nvfp4_to_absvq8d256(bufs, scalars),
            "laminar_quant_nvfp4_to_absvq8d16" => Self::k_quant_nvfp4_to_absvq8d16(bufs, scalars),

            // --- DFlash-2 (2) ---
            "laminar_dflash_attn_bf16" => self.k_dflash_attn_bf16(bufs, scalars),
            "laminar_sample_topkp_dflash_f32" => Self::k_sample_topkp_dflash_f32(bufs, scalars),

            other => {
                if laminar_core::dsl::canonical_compiled_block_kernel(other).is_some() {
                    let eval_scalars: Vec<laminar_core::dsl::EvalScalar> = scalars
                        .iter()
                        .map(|&s| match s {
                            RustCpuScalar::U32(v) => laminar_core::dsl::EvalScalar::U32(v),
                            RustCpuScalar::F32(v) => laminar_core::dsl::EvalScalar::F32(v),
                        })
                        .collect();
                    return laminar_core::dsl::eval_canonical_block_ir(
                        other,
                        bufs,
                        &eval_scalars,
                        laminar_core::dsl::EvalPrecision::F32,
                    );
                }
                bail!("unsupported Rust CPU kernel symbol `{other}`")
            }
        }
    }
}
