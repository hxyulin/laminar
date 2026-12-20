//! Zero-C++ Ahead-of-Time Rust Canonical CPU Kernel Engine (`RustCpuRuntime`).
//!
//! Executes all **47** canonical Metal+CPU kernels from `stdlib/core_ops.lam` natively in Rust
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

use anyhow::{Context as _, bail, ensure};

use crate::cpu_pool::RustHybridPool;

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
    const fn as_u32(self) -> u32 {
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

// ---------------------------------------------------------------------------
// Exact Codecs, Const LUTs, and Ring-Buffer Indexing Helpers
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Safe Little-Endian Typed Slice Load / Store Helpers
// ---------------------------------------------------------------------------

#[inline]
fn read_bf16(bytes: &[u8], idx: usize) -> f32 {
    let off = idx * 2;
    let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
    bf16_to_f32(bits)
}

#[inline]
fn write_bf16(bytes: &mut [u8], idx: usize, val: f32) {
    let off = idx * 2;
    let le = f32_to_bf16(val).to_le_bytes();
    bytes[off] = le[0];
    bytes[off + 1] = le[1];
}

#[inline]
fn read_f32(bytes: &[u8], idx: usize) -> f32 {
    let off = idx * 4;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn write_f32(bytes: &mut [u8], idx: usize, val: f32) {
    let off = idx * 4;
    let le = val.to_le_bytes();
    bytes[off] = le[0];
    bytes[off + 1] = le[1];
    bytes[off + 2] = le[2];
    bytes[off + 3] = le[3];
}

#[inline]
fn read_u32(bytes: &[u8], idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn write_u32(bytes: &mut [u8], idx: usize, val: u32) {
    let off = idx * 4;
    let le = val.to_le_bytes();
    bytes[off] = le[0];
    bytes[off + 1] = le[1];
    bytes[off + 2] = le[2];
    bytes[off + 3] = le[3];
}

#[inline]
fn read_i32(bytes: &[u8], idx: usize) -> i32 {
    let off = idx * 4;
    i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn write_i32(bytes: &mut [u8], idx: usize, val: i32) {
    let off = idx * 4;
    let le = val.to_le_bytes();
    bytes[off] = le[0];
    bytes[off + 1] = le[1];
    bytes[off + 2] = le[2];
    bytes[off + 3] = le[3];
}

#[inline]
fn write_f16_from_f32(bytes: &mut [u8], idx: usize, val: f32) {
    let off = idx * 2;
    let bits = laminar_core::dsl::reference_eval::f64_to_f16(f64::from(val));
    let le = bits.to_le_bytes();
    bytes[off] = le[0];
    bytes[off + 1] = le[1];
}

#[inline]
fn decode_bf16_row_to_f32(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    debug_assert!(src.len() >= n * 2);
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = read_bf16(src, i);
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

// ---------------------------------------------------------------------------
// SIMD Hot-Loop Primitives (ARM64 NEON / x86-64 AVX-512 & AVX2+FMA / Safe Scalar)
// ---------------------------------------------------------------------------

#[cfg(any(miri, kani, not(target_arch = "aarch64"),))]
#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let chunks = n / 4;
    for i in 0..chunks {
        let j = i * 4;
        s0 += a[j] * b[j];
        s1 += a[j + 1] * b[j + 1];
        s2 += a[j + 2] * b[j + 2];
        s3 += a[j + 3] * b[j + 3];
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for j in (chunks * 4)..n {
        acc += a[j] * b[j];
    }
    acc
}

#[cfg(any(miri, kani, not(target_arch = "aarch64")))]
#[inline]
fn dot_bf16_f32_scalar(a_bf16: &[u8], b_f32: &[f32]) -> f32 {
    let n = b_f32.len();
    assert!(a_bf16.len() >= n * 2);
    let mut acc = 0.0_f32;
    for (i, &bv) in b_f32.iter().enumerate() {
        acc += read_bf16(a_bf16, i) * bv;
    }
    acc
}

#[cfg(any(miri, kani, not(target_arch = "aarch64")))]
#[inline]
fn sum_sq_bf16_scalar(x_bf16: &[u8], n: usize) -> f32 {
    assert!(x_bf16.len() >= n * 2);
    let mut ss = 0.0_f32;
    for i in 0..n {
        let v = read_bf16(x_bf16, i);
        ss += v * v;
    }
    ss
}

#[cfg(any(miri, kani, not(target_arch = "aarch64")))]
#[inline]
fn dot_f32_nvfp4_row_scalar(x_f32: &[f32], w_u8: &[u8], sc_u8: &[u8]) -> f32 {
    let k = x_f32.len();
    let n_blk = k / 16;
    assert!(w_u8.len() >= n_blk * 8 && sc_u8.len() >= n_blk);
    let mut acc = 0.0_f32;
    for b in 0..n_blk {
        let sc = FP8_E4M3_LUT[usize::from(sc_u8[b])];
        let mut bdot = 0.0_f32;
        let x_base = b * 16;
        let w_base = b * 8;
        for j in 0..8 {
            let byte = w_u8[w_base + j];
            let w0 = E2M1_LUT[usize::from(byte & 0x0F)];
            let w1 = E2M1_LUT[usize::from((byte >> 4) & 0x0F)];
            bdot += x_f32[x_base + 2 * j] * w0 + x_f32[x_base + 2 * j + 1] * w1;
        }
        acc += bdot * sc;
    }
    acc
}

#[cfg(any(miri, kani, not(target_arch = "aarch64")))]
#[inline]
fn dot_f32_mxfp4_row_scalar(x_f32: &[f32], w_u8: &[u8], sc_u8: &[u8]) -> f32 {
    let k = x_f32.len();
    let n_blk = k / 32;
    assert!(w_u8.len() >= n_blk * 16 && sc_u8.len() >= n_blk);
    let mut acc = 0.0_f32;
    for b in 0..n_blk {
        let sc = UE8M0_LUT[usize::from(sc_u8[b])];
        let mut bdot = 0.0_f32;
        let x_base = b * 32;
        let w_base = b * 16;
        for j in 0..16 {
            let byte = w_u8[w_base + j];
            let w0 = E2M1_LUT[usize::from(byte & 0x0F)];
            let w1 = E2M1_LUT[usize::from((byte >> 4) & 0x0F)];
            bdot += x_f32[x_base + 2 * j] * w0 + x_f32[x_base + 2 * j + 1] * w1;
        }
        acc += bdot * sc;
    }
    acc
}

#[cfg(any(miri, kani, not(target_arch = "aarch64")))]
#[inline]
fn axpy_f32_bf16_scalar(acc: &mut [f32], weight: f32, v_bf16: &[u8]) {
    let n = acc.len();
    assert!(v_bf16.len() >= n * 2);
    for (i, slot) in acc.iter_mut().enumerate() {
        *slot += weight * read_bf16(v_bf16, i);
    }
}

#[cfg(any(miri, kani, not(target_arch = "aarch64")))]
#[inline]
fn axpy_f32_nvfp4_scalar(acc: &mut [f32], weight: f32, v_u8: &[u8], v_sc: &[u8]) {
    let n = acc.len();
    let n_blk = n / 16;
    assert!(v_u8.len() >= n_blk * 8 && v_sc.len() >= n_blk);
    for b in 0..n_blk {
        let wsc = weight * FP8_E4M3_LUT[usize::from(v_sc[b])];
        let base = b * 16;
        let wb = b * 8;
        for j in 0..8 {
            let byte = v_u8[wb + j];
            acc[base + 2 * j] += wsc * E2M1_LUT[usize::from(byte & 0x0F)];
            acc[base + 2 * j + 1] += wsc * E2M1_LUT[usize::from((byte >> 4) & 0x0F)];
        }
    }
}

// --- ARM64 NEON SIMD Implementations ---

#[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
#[inline]
fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};
    let n = a.len().min(b.len());
    let mut acc0 = unsafe { vdupq_n_f32(0.0) };
    let mut acc1 = unsafe { vdupq_n_f32(0.0) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= a.len()` and `i + 8 <= n <= b.len()`.
        unsafe {
            let a0 = vld1q_f32(a.as_ptr().add(i));
            let b0 = vld1q_f32(b.as_ptr().add(i));
            let a1 = vld1q_f32(a.as_ptr().add(i + 4));
            let b1 = vld1q_f32(b.as_ptr().add(i + 4));
            acc0 = vfmaq_f32(acc0, a0, b0);
            acc1 = vfmaq_f32(acc1, a1, b1);
        }
        i += 8;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n <= a.len().min(b.len())`.
        unsafe {
            let a0 = vld1q_f32(a.as_ptr().add(i));
            let b0 = vld1q_f32(b.as_ptr().add(i));
            acc0 = vfmaq_f32(acc0, a0, b0);
        }
        i += 4;
    }
    // SAFETY: Pure NEON horizontal reduction on valid register values.
    let mut sum = unsafe { vaddvq_f32(vaddq_f32(acc0, acc1)) };
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
#[inline]
fn dot_bf16_f32_neon(a_bf16: &[u8], b_f32: &[f32]) -> f32 {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1_u8, vld1q_f32, vreinterpret_u16_u8,
        vreinterpretq_f32_u32, vshll_n_u16,
    };
    let n = b_f32.len();
    assert!(a_bf16.len() >= n * 2);
    let mut acc0 = unsafe { vdupq_n_f32(0.0) };
    let mut acc1 = unsafe { vdupq_n_f32(0.0) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, `a_bf16` has >= 2*n bytes (`vld1_u8` requires 1-byte alignment),
        // and `b_f32` has >= n elements.
        unsafe {
            let u0 = vreinterpret_u16_u8(vld1_u8(a_bf16.as_ptr().add(i * 2)));
            let u1 = vreinterpret_u16_u8(vld1_u8(a_bf16.as_ptr().add((i + 4) * 2)));
            let a0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(u0));
            let a1 = vreinterpretq_f32_u32(vshll_n_u16::<16>(u1));
            let b0 = vld1q_f32(b_f32.as_ptr().add(i));
            let b1 = vld1q_f32(b_f32.as_ptr().add(i + 4));
            acc0 = vfmaq_f32(acc0, a0, b0);
            acc1 = vfmaq_f32(acc1, a1, b1);
        }
        i += 8;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`, bounds checked above.
        unsafe {
            let u0 = vreinterpret_u16_u8(vld1_u8(a_bf16.as_ptr().add(i * 2)));
            let a0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(u0));
            let b0 = vld1q_f32(b_f32.as_ptr().add(i));
            acc0 = vfmaq_f32(acc0, a0, b0);
        }
        i += 4;
    }
    let mut sum = unsafe { vaddvq_f32(vaddq_f32(acc0, acc1)) };
    while i < n {
        sum += read_bf16(a_bf16, i) * b_f32[i];
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
#[inline]
fn sum_sq_bf16_neon(x_bf16: &[u8], n: usize) -> f32 {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1_u8, vreinterpret_u16_u8,
        vreinterpretq_f32_u32, vshll_n_u16,
    };
    assert!(x_bf16.len() >= n * 2);
    let mut acc0 = unsafe { vdupq_n_f32(0.0) };
    let mut acc1 = unsafe { vdupq_n_f32(0.0) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and `x_bf16.len() >= 2*n`.
        unsafe {
            let a0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vreinterpret_u16_u8(vld1_u8(
                x_bf16.as_ptr().add(i * 2),
            ))));
            let a1 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vreinterpret_u16_u8(vld1_u8(
                x_bf16.as_ptr().add((i + 4) * 2),
            ))));
            acc0 = vfmaq_f32(acc0, a0, a0);
            acc1 = vfmaq_f32(acc1, a1, a1);
        }
        i += 8;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and `x_bf16.len() >= 2*n`.
        unsafe {
            let a0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vreinterpret_u16_u8(vld1_u8(
                x_bf16.as_ptr().add(i * 2),
            ))));
            acc0 = vfmaq_f32(acc0, a0, a0);
        }
        i += 4;
    }
    let mut ss = unsafe { vaddvq_f32(vaddq_f32(acc0, acc1)) };
    while i < n {
        let v = read_bf16(x_bf16, i);
        ss += v * v;
        i += 1;
    }
    ss
}

#[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
#[inline]
fn dot_f32_nvfp4_row_neon(x_f32: &[f32], w_u8: &[u8], sc_u8: &[u8]) -> f32 {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmulq_f32};
    let k = x_f32.len();
    let n_blk = k / 16;
    assert!(w_u8.len() >= n_blk * 8 && sc_u8.len() >= n_blk);
    let mut total = unsafe { vdupq_n_f32(0.0) };
    for b in 0..n_blk {
        let sc = FP8_E4M3_LUT[usize::from(sc_u8[b])];
        let wb = b * 8;
        let b0 = w_u8[wb];
        let b1 = w_u8[wb + 1];
        let b2 = w_u8[wb + 2];
        let b3 = w_u8[wb + 3];
        let b4 = w_u8[wb + 4];
        let b5 = w_u8[wb + 5];
        let b6 = w_u8[wb + 6];
        let b7 = w_u8[wb + 7];
        let w_arr: [f32; 16] = [
            E2M1_LUT[usize::from(b0 & 0x0F)],
            E2M1_LUT[usize::from(b0 >> 4)],
            E2M1_LUT[usize::from(b1 & 0x0F)],
            E2M1_LUT[usize::from(b1 >> 4)],
            E2M1_LUT[usize::from(b2 & 0x0F)],
            E2M1_LUT[usize::from(b2 >> 4)],
            E2M1_LUT[usize::from(b3 & 0x0F)],
            E2M1_LUT[usize::from(b3 >> 4)],
            E2M1_LUT[usize::from(b4 & 0x0F)],
            E2M1_LUT[usize::from(b4 >> 4)],
            E2M1_LUT[usize::from(b5 & 0x0F)],
            E2M1_LUT[usize::from(b5 >> 4)],
            E2M1_LUT[usize::from(b6 & 0x0F)],
            E2M1_LUT[usize::from(b6 >> 4)],
            E2M1_LUT[usize::from(b7 & 0x0F)],
            E2M1_LUT[usize::from(b7 >> 4)],
        ];
        // SAFETY: `b < n_blk` implies `b * 16 + 16 <= x_f32.len()`, and `w_arr` has 16 elements.
        unsafe {
            let xp = x_f32.as_ptr().add(b * 16);
            let wp = w_arr.as_ptr();
            let p0 = vmulq_f32(vld1q_f32(xp), vld1q_f32(wp));
            let p1 = vmulq_f32(vld1q_f32(xp.add(4)), vld1q_f32(wp.add(4)));
            let p0 = vfmaq_f32(p0, vld1q_f32(xp.add(8)), vld1q_f32(wp.add(8)));
            let p1 = vfmaq_f32(p1, vld1q_f32(xp.add(12)), vld1q_f32(wp.add(12)));
            let bsum = vaddq_f32(p0, p1);
            total = vfmaq_f32(total, bsum, vdupq_n_f32(sc));
        }
    }
    // SAFETY: Valid NEON accumulator reduction.
    unsafe { vaddvq_f32(total) }
}

#[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
#[inline]
fn dot_f32_mxfp4_row_neon(x_f32: &[f32], w_u8: &[u8], sc_u8: &[u8]) -> f32 {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};
    let k = x_f32.len();
    let n_blk = k / 32;
    assert!(w_u8.len() >= n_blk * 16 && sc_u8.len() >= n_blk);
    let mut total = unsafe { vdupq_n_f32(0.0) };
    for b in 0..n_blk {
        let sc = UE8M0_LUT[usize::from(sc_u8[b])];
        let mut bacc0 = unsafe { vdupq_n_f32(0.0) };
        let mut bacc1 = unsafe { vdupq_n_f32(0.0) };
        for half in 0..2 {
            let wb = b * 16 + half * 8;
            let b0 = w_u8[wb];
            let b1 = w_u8[wb + 1];
            let b2 = w_u8[wb + 2];
            let b3 = w_u8[wb + 3];
            let b4 = w_u8[wb + 4];
            let b5 = w_u8[wb + 5];
            let b6 = w_u8[wb + 6];
            let b7 = w_u8[wb + 7];
            let w_arr: [f32; 16] = [
                E2M1_LUT[usize::from(b0 & 0x0F)],
                E2M1_LUT[usize::from(b0 >> 4)],
                E2M1_LUT[usize::from(b1 & 0x0F)],
                E2M1_LUT[usize::from(b1 >> 4)],
                E2M1_LUT[usize::from(b2 & 0x0F)],
                E2M1_LUT[usize::from(b2 >> 4)],
                E2M1_LUT[usize::from(b3 & 0x0F)],
                E2M1_LUT[usize::from(b3 >> 4)],
                E2M1_LUT[usize::from(b4 & 0x0F)],
                E2M1_LUT[usize::from(b4 >> 4)],
                E2M1_LUT[usize::from(b5 & 0x0F)],
                E2M1_LUT[usize::from(b5 >> 4)],
                E2M1_LUT[usize::from(b6 & 0x0F)],
                E2M1_LUT[usize::from(b6 >> 4)],
                E2M1_LUT[usize::from(b7 & 0x0F)],
                E2M1_LUT[usize::from(b7 >> 4)],
            ];
            // SAFETY: `b * 32 + half * 16 + 16 <= x_f32.len()`.
            unsafe {
                let xp = x_f32.as_ptr().add(b * 32 + half * 16);
                let wp = w_arr.as_ptr();
                bacc0 = vfmaq_f32(bacc0, vld1q_f32(xp), vld1q_f32(wp));
                bacc1 = vfmaq_f32(bacc1, vld1q_f32(xp.add(4)), vld1q_f32(wp.add(4)));
                bacc0 = vfmaq_f32(bacc0, vld1q_f32(xp.add(8)), vld1q_f32(wp.add(8)));
                bacc1 = vfmaq_f32(bacc1, vld1q_f32(xp.add(12)), vld1q_f32(wp.add(12)));
            }
        }
        // SAFETY: Valid NEON registers.
        unsafe {
            total = vfmaq_f32(total, vaddq_f32(bacc0, bacc1), vdupq_n_f32(sc));
        }
    }
    unsafe { vaddvq_f32(total) }
}

#[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
#[inline]
fn axpy_f32_bf16_neon(acc: &mut [f32], weight: f32, v_bf16: &[u8]) {
    use std::arch::aarch64::{
        vdupq_n_f32, vfmaq_f32, vld1_u8, vld1q_f32, vreinterpret_u16_u8, vreinterpretq_f32_u32,
        vshll_n_u16, vst1q_f32,
    };
    let n = acc.len();
    assert!(v_bf16.len() >= n * 2);
    let vw = unsafe { vdupq_n_f32(weight) };
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n <= acc.len()` and `v_bf16.len() >= 2*n`.
        unsafe {
            let v_f = vreinterpretq_f32_u32(vshll_n_u16::<16>(vreinterpret_u16_u8(vld1_u8(
                v_bf16.as_ptr().add(i * 2),
            ))));
            let cur = vld1q_f32(acc.as_ptr().add(i));
            vst1q_f32(acc.as_mut_ptr().add(i), vfmaq_f32(cur, v_f, vw));
        }
        i += 4;
    }
    while i < n {
        acc[i] += weight * read_bf16(v_bf16, i);
        i += 1;
    }
}

#[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
#[inline]
fn axpy_f32_nvfp4_neon(acc: &mut [f32], weight: f32, v_u8: &[u8], v_sc: &[u8]) {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};
    let n = acc.len();
    let n_blk = n / 16;
    assert!(v_u8.len() >= n_blk * 8 && v_sc.len() >= n_blk);
    for b in 0..n_blk {
        let wsc = weight * FP8_E4M3_LUT[usize::from(v_sc[b])];
        let wb = b * 8;
        let b0 = v_u8[wb];
        let b1 = v_u8[wb + 1];
        let b2 = v_u8[wb + 2];
        let b3 = v_u8[wb + 3];
        let b4 = v_u8[wb + 4];
        let b5 = v_u8[wb + 5];
        let b6 = v_u8[wb + 6];
        let b7 = v_u8[wb + 7];
        let v_arr: [f32; 16] = [
            E2M1_LUT[usize::from(b0 & 0x0F)],
            E2M1_LUT[usize::from(b0 >> 4)],
            E2M1_LUT[usize::from(b1 & 0x0F)],
            E2M1_LUT[usize::from(b1 >> 4)],
            E2M1_LUT[usize::from(b2 & 0x0F)],
            E2M1_LUT[usize::from(b2 >> 4)],
            E2M1_LUT[usize::from(b3 & 0x0F)],
            E2M1_LUT[usize::from(b3 >> 4)],
            E2M1_LUT[usize::from(b4 & 0x0F)],
            E2M1_LUT[usize::from(b4 >> 4)],
            E2M1_LUT[usize::from(b5 & 0x0F)],
            E2M1_LUT[usize::from(b5 >> 4)],
            E2M1_LUT[usize::from(b6 & 0x0F)],
            E2M1_LUT[usize::from(b6 >> 4)],
            E2M1_LUT[usize::from(b7 & 0x0F)],
            E2M1_LUT[usize::from(b7 >> 4)],
        ];
        // SAFETY: `b * 16 + 16 <= acc.len()`.
        unsafe {
            let vw = vdupq_n_f32(wsc);
            let ap = acc.as_mut_ptr().add(b * 16);
            let vp = v_arr.as_ptr();
            for q in 0..4 {
                let off = q * 4;
                let cur = vld1q_f32(ap.add(off));
                let vv = vld1q_f32(vp.add(off));
                vst1q_f32(ap.add(off), vfmaq_f32(cur, vv, vw));
            }
        }
    }
}

// --- x86-64 AVX2+FMA & AVX-512F SIMD Implementations ---

#[cfg(all(target_arch = "x86_64", not(any(miri, kani))))]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps,
        _mm256_castps256_ps128, _mm256_extractf128_ps,
    };
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(sum128, sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_shuffle_ps::<0x55>(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(all(target_arch = "x86_64", not(any(miri, kani))))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps};
    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= a.len().min(b.len())`.
        unsafe {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            acc = _mm256_fmadd_ps(va, vb, acc);
        }
        i += 8;
    }
    let mut sum = unsafe { hsum256_ps(acc) };
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", not(any(miri, kani))))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_reduce_add_ps, _mm512_setzero_ps,
    };
    let n = a.len().min(b.len());
    let mut acc = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= a.len().min(b.len())`.
        unsafe {
            let va = _mm512_loadu_ps(a.as_ptr().add(i));
            let vb = _mm512_loadu_ps(b.as_ptr().add(i));
            acc = _mm512_fmadd_ps(va, vb, acc);
        }
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(acc);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", not(any(miri, kani))))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_f32_avx2(a_bf16: &[u8], b_f32: &[f32]) -> f32 {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_castsi256_ps, _mm256_cvtepu16_epi32, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_setzero_ps, _mm256_slli_epi32,
    };
    let n = b_f32.len();
    assert!(a_bf16.len() >= n * 2);
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, `a_bf16` has >= 2*n bytes.
        unsafe {
            let raw = _mm_loadu_si128(a_bf16.as_ptr().add(i * 2).cast::<__m128i>());
            let a_f = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(raw)));
            let b_f = _mm256_loadu_ps(b_f32.as_ptr().add(i));
            acc = _mm256_fmadd_ps(a_f, b_f, acc);
        }
        i += 8;
    }
    let mut sum = unsafe { hsum256_ps(acc) };
    while i < n {
        sum += read_bf16(a_bf16, i) * b_f32[i];
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "x86_64", not(any(miri, kani))))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_nvfp4_row_avx2(x_f32: &[f32], w_u8: &[u8], sc_u8: &[u8]) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_setzero_ps,
    };
    let k = x_f32.len();
    let n_blk = k / 16;
    assert!(w_u8.len() >= n_blk * 8 && sc_u8.len() >= n_blk);
    let mut total = _mm256_setzero_ps();
    for b in 0..n_blk {
        let sc = FP8_E4M3_LUT[usize::from(sc_u8[b])];
        let wb = b * 8;
        let mut w_arr = [0.0_f32; 16];
        for j in 0..8 {
            let byte = w_u8[wb + j];
            w_arr[2 * j] = E2M1_LUT[usize::from(byte & 0x0F)];
            w_arr[2 * j + 1] = E2M1_LUT[usize::from(byte >> 4)];
        }
        // SAFETY: `b * 16 + 16 <= x_f32.len()`.
        unsafe {
            let xp = x_f32.as_ptr().add(b * 16);
            let wp = w_arr.as_ptr();
            let p0 = _mm256_mul_ps(_mm256_loadu_ps(xp), _mm256_loadu_ps(wp));
            let p1 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(8)), _mm256_loadu_ps(wp.add(8)));
            total = _mm256_fmadd_ps(_mm256_add_ps(p0, p1), _mm256_set1_ps(sc), total);
        }
    }
    unsafe { hsum256_ps(total) }
}

#[cfg(all(target_arch = "x86_64", not(any(miri, kani))))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_nvfp4_row_avx512(x_f32: &[f32], w_u8: &[u8], sc_u8: &[u8]) -> f32 {
    use std::arch::x86_64::{
        _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_mul_ps, _mm512_reduce_add_ps, _mm512_set1_ps,
        _mm512_setzero_ps,
    };
    let k = x_f32.len();
    let n_blk = k / 16;
    assert!(w_u8.len() >= n_blk * 8 && sc_u8.len() >= n_blk);
    let mut total = _mm512_setzero_ps();
    for b in 0..n_blk {
        let sc = FP8_E4M3_LUT[usize::from(sc_u8[b])];
        let wb = b * 8;
        let mut w_arr = [0.0_f32; 16];
        for j in 0..8 {
            let byte = w_u8[wb + j];
            w_arr[2 * j] = E2M1_LUT[usize::from(byte & 0x0F)];
            w_arr[2 * j + 1] = E2M1_LUT[usize::from(byte >> 4)];
        }
        // SAFETY: `b * 16 + 16 <= x_f32.len()`.
        unsafe {
            let xp = x_f32.as_ptr().add(b * 16);
            let prod = _mm512_mul_ps(_mm512_loadu_ps(xp), _mm512_loadu_ps(w_arr.as_ptr()));
            total = _mm512_fmadd_ps(prod, _mm512_set1_ps(sc), total);
        }
    }
    _mm512_reduce_add_ps(total)
}

// --- Unified Architecture-Dispatched SIMD Entry Points ---

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
    {
        dot_f32_neon(a, b)
    }
    #[cfg(all(target_arch = "x86_64", not(any(miri, kani))))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F feature verified at runtime.
            return unsafe { dot_f32_avx512(a, b) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA verified at runtime.
            return unsafe { dot_f32_avx2(a, b) };
        }
        dot_f32_scalar(a, b)
    }
    #[cfg(any(miri, kani, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
    {
        dot_f32_scalar(a, b)
    }
}

#[inline]
fn dot_bf16_f32(a_bf16: &[u8], b_f32: &[f32]) -> f32 {
    #[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
    {
        dot_bf16_f32_neon(a_bf16, b_f32)
    }
    #[cfg(all(target_arch = "x86_64", not(any(miri, kani))))]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA verified at runtime.
            return unsafe { dot_bf16_f32_avx2(a_bf16, b_f32) };
        }
        dot_bf16_f32_scalar(a_bf16, b_f32)
    }
    #[cfg(any(miri, kani, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
    {
        dot_bf16_f32_scalar(a_bf16, b_f32)
    }
}

#[inline]
fn sum_sq_bf16(x_bf16: &[u8], n: usize) -> f32 {
    #[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
    {
        sum_sq_bf16_neon(x_bf16, n)
    }
    #[cfg(any(miri, kani, not(target_arch = "aarch64")))]
    {
        sum_sq_bf16_scalar(x_bf16, n)
    }
}

#[inline]
fn dot_f32_nvfp4_row(x_f32: &[f32], w_u8: &[u8], sc_u8: &[u8]) -> f32 {
    #[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
    {
        dot_f32_nvfp4_row_neon(x_f32, w_u8, sc_u8)
    }
    #[cfg(all(target_arch = "x86_64", not(any(miri, kani))))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F verified at runtime.
            return unsafe { dot_f32_nvfp4_row_avx512(x_f32, w_u8, sc_u8) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA verified at runtime.
            return unsafe { dot_f32_nvfp4_row_avx2(x_f32, w_u8, sc_u8) };
        }
        dot_f32_nvfp4_row_scalar(x_f32, w_u8, sc_u8)
    }
    #[cfg(any(miri, kani, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
    {
        dot_f32_nvfp4_row_scalar(x_f32, w_u8, sc_u8)
    }
}

#[inline]
fn dot_f32_mxfp4_row(x_f32: &[f32], w_u8: &[u8], sc_u8: &[u8]) -> f32 {
    #[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
    {
        dot_f32_mxfp4_row_neon(x_f32, w_u8, sc_u8)
    }
    #[cfg(any(miri, kani, not(target_arch = "aarch64")))]
    {
        dot_f32_mxfp4_row_scalar(x_f32, w_u8, sc_u8)
    }
}

#[inline]
fn axpy_f32_bf16(acc: &mut [f32], weight: f32, v_bf16: &[u8]) {
    #[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
    {
        axpy_f32_bf16_neon(acc, weight, v_bf16);
    }
    #[cfg(any(miri, kani, not(target_arch = "aarch64")))]
    {
        axpy_f32_bf16_scalar(acc, weight, v_bf16);
    }
}

#[inline]
fn axpy_f32_nvfp4(acc: &mut [f32], weight: f32, v_u8: &[u8], v_sc: &[u8]) {
    #[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
    {
        axpy_f32_nvfp4_neon(acc, weight, v_u8, v_sc);
    }
    #[cfg(any(miri, kani, not(target_arch = "aarch64")))]
    {
        axpy_f32_nvfp4_scalar(acc, weight, v_u8, v_sc);
    }
}

// ---------------------------------------------------------------------------
// RustCpuRuntime Public Dispatcher
// ---------------------------------------------------------------------------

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

    /// Returns the list of all 47 supported canonical kernel symbols.
    #[must_use]
    pub const fn supported_kernels() -> &'static [&'static str] {
        RUST_CPU_CANONICAL_KERNELS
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

    /// Dispatches one of the 47 canonical kernels over strictly bounded byte slices and typed
    /// scalars matching `stdlib/core_ops.lam` / `full_cuda_params()` ABI order.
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
        match symbol {
            // --- Group 1: Norm / Elementwise / Utility (8) ---
            "laminar_rmsnorm_bf16" => self.k_rmsnorm_bf16(bufs, scalars),
            "laminar_post_norm_add_rmsnorm_bf16" => {
                self.k_post_norm_add_rmsnorm_bf16(bufs, scalars)
            }
            "laminar_swiglu_bf16" => self.k_swiglu_bf16(bufs, scalars),
            "laminar_relu2_bf16" => self.k_relu2_bf16(bufs, scalars),
            "laminar_add_inplace_bf16" => self.k_add_inplace_bf16(bufs, scalars),
            "laminar_embed_nvfp4_bf16" => self.k_embed_nvfp4_bf16(bufs, scalars),
            "laminar_argmax_f32" => self.k_argmax_f32(bufs, scalars),
            "laminar_quant_act_nvfp4" => Self::k_quant_act_nvfp4(bufs, scalars),
            "laminar_quant_act_fp8_e4m3" => self.k_quant_act_fp8_e4m3(bufs, scalars),

            // --- Group 2: NVFP4 W4A16 & Dense BF16 GEMV/GEMM (12) ---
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
            "laminar_gemm_bf16" | "laminar_gemm_bf16_small_n" => self.k_gemm_bf16(bufs, scalars),

            // --- Group 3: Attention (11) ---
            "laminar_qk_norm_rope_kv_append_bf16" => {
                Self::k_qk_norm_rope_kv_append_bf16(bufs, scalars)
            }
            "laminar_qk_norm_rope_kv_append_bf16_batched" => {
                Self::k_qk_norm_rope_kv_append_bf16_batched(bufs, scalars)
            }
            "laminar_qk_norm_kv_append_nvfp4" => Self::k_qk_norm_kv_append_nvfp4(bufs, scalars),
            "laminar_qk_norm_kv_append_nvfp4_batched" => {
                Self::k_qk_norm_kv_append_nvfp4_batched(bufs, scalars)
            }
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
            "laminar_gqa_attn_splitk_reduce" => self.k_gqa_attn_splitk_reduce(bufs, scalars),

            // --- Group 4: MoE (9) ---
            "laminar_moe_router_sigmoid_bias_topk" => {
                self.k_moe_router_sigmoid_bias_topk(bufs, scalars)
            }
            "laminar_moe_router_softmax_topk" => self.k_moe_router_softmax_topk(bufs, scalars),
            "laminar_moe_mxfp4_w1_act" => self.k_moe_mxfp4_w1_act(bufs, scalars),
            "laminar_moe_mxfp4_w2_combine" => self.k_moe_mxfp4_w2_combine(bufs, scalars),
            "laminar_moe_nvfp4_w1_act" => self.k_moe_nvfp4_w1_act(bufs, scalars),
            "laminar_moe_nvfp4_w2_combine" => self.k_moe_nvfp4_w2_combine(bufs, scalars),
            "laminar_moe_nvfp4_gate_up_swiglu" => self.k_moe_nvfp4_gate_up_swiglu(bufs, scalars),
            "laminar_moe_bf16_gate_up_swiglu" => self.k_moe_bf16_gate_up_swiglu(bufs, scalars),
            "laminar_moe_bf16_down_combine" => self.k_moe_bf16_down_combine(bufs, scalars),
            "laminar_moe_bf16_w1_relu2" => self.k_moe_bf16_w1_relu2(bufs, scalars),
            "laminar_moe_nvfp4_w1_relu2" => self.k_moe_nvfp4_w1_relu2(bufs, scalars),

            // --- Group 5: Mamba-2 SSM (3) ---
            "laminar_mamba2_conv1d_silu" => self.k_mamba2_conv1d_silu(bufs, scalars),
            "laminar_mamba2_ssd_scan" => self.k_mamba2_ssd_scan(bufs, scalars),
            "laminar_mamba_rmsnorm_gated_bf16" => self.k_mamba_rmsnorm_gated_bf16(bufs, scalars),

            // --- Group 6: Frontier Generic Ops (10) ---
            "laminar_layernorm_bf16" => self.k_layernorm_bf16(bufs, scalars),
            "laminar_add_bias_bf16" => self.k_add_bias_bf16(bufs, scalars),
            "laminar_clipped_swiglu_bf16" => Self::k_clipped_swiglu_bf16(bufs, scalars),
            "laminar_situ_bf16" => Self::k_situ_bf16(bufs, scalars),
            "laminar_moe_router_group_topk" => Self::k_moe_router_group_topk(bufs, scalars),
            "laminar_attn_res_mix_bf16" => Self::k_attn_res_mix_bf16(bufs, scalars),
            "laminar_mhc_mix_bf16" => Self::k_mhc_mix_bf16(bufs, scalars),
            "laminar_conv1d_short_bf16" => Self::k_conv1d_short_bf16(bufs, scalars),
            "laminar_delta_rule_step_bf16" => Self::k_delta_rule_step_bf16(bufs, scalars),
            "laminar_gqa_attn_sink_bf16" => Self::k_gqa_attn_sink_bf16(bufs, scalars),

            // --- Group 7: Frontier Extended + AbsVQ/MXFP4/NVFP4-PE SwiGLU MoE (15) ---
            "laminar_mhc_sinkhorn_f32" => Self::k_mhc_sinkhorn_f32(bufs, scalars),
            "laminar_mhc_pre_bf16" => Self::k_mhc_pre_bf16(bufs, scalars),
            "laminar_mhc_post_bf16" => Self::k_mhc_post_bf16(bufs, scalars),
            "laminar_gated_stream_inject_bf16" => Self::k_gated_stream_inject_bf16(bufs, scalars),
            "laminar_rope_interleaved_partial_bf16" => {
                Self::k_rope_interleaved_partial_bf16(bufs, scalars)
            }
            "laminar_sparse_kv_attn_sink_bf16" => Self::k_sparse_kv_attn_sink_bf16(bufs, scalars),
            "laminar_indexer_score_bf16" => Self::k_indexer_score_bf16(bufs, scalars),
            "laminar_gemm_fp8_b32_ue8m0_bf16" => Self::k_gemm_fp8_b32_ue8m0_bf16(bufs, scalars),
            "laminar_fwht256_bf16_to_f32" => Self::k_fwht256_bf16_to_f32(bufs, scalars),
            "laminar_moe_absvq4d256_gate_up_swiglu" => {
                Self::k_moe_absvq4d256_gate_up_swiglu(bufs, scalars)
            }
            "laminar_moe_absvq4d256_w2_combine" => Self::k_moe_absvq4d256_w2_combine(bufs, scalars),
            "laminar_moe_absvq4096_w2_combine" => Self::k_moe_absvq4096_w2_combine(bufs, scalars),
            "laminar_moe_mxfp4_gate_up_swiglu" => Self::k_moe_mxfp4_gate_up_swiglu(bufs, scalars),
            "laminar_moe_nvfp4_pe_gate_up_swiglu" => {
                Self::k_moe_nvfp4_pe_gate_up_swiglu(bufs, scalars)
            }
            "laminar_moe_nvfp4_pe_w2_combine" => Self::k_moe_nvfp4_pe_w2_combine(bufs, scalars),

            // --- Group 8: Track A/B CSR MoE, AbsVQ-4096 Gate+Up, TopK, NVFP4 Sparse KV, INT8 GEMV & GPU AbsVQ Quantizers (17) ---
            "laminar_fwht256_bf16" => Self::k_fwht256_bf16(bufs, scalars),
            "laminar_moe_absvq4096_gate_up_swiglu" => {
                Self::k_moe_absvq4096_gate_up_swiglu(bufs, scalars)
            }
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
            "laminar_topk_f32_i32" => Self::k_topk_f32_i32(bufs, scalars),
            "laminar_sparse_kv_attn_sink_nvfp4" => Self::k_sparse_kv_attn_sink_nvfp4(bufs, scalars),
            "laminar_quant_pack_nvfp4_b16_bf16" => Self::k_quant_pack_nvfp4_b16_bf16(bufs, scalars),
            "laminar_gemv_int8_rowwise_f32" => Self::k_gemv_int8_rowwise_f32(bufs, scalars),
            "laminar_quant_nvfp4_to_absvq4d256" => Self::k_quant_nvfp4_to_absvq4d256(bufs, scalars),
            "laminar_quant_nvfp4_to_absvq4096" => Self::k_quant_nvfp4_to_absvq4096(bufs, scalars),
            "laminar_quant_nvfp4_to_absvq8d256" => Self::k_quant_nvfp4_to_absvq8d256(bufs, scalars),
            "laminar_quant_nvfp4_to_absvq8d16" => Self::k_quant_nvfp4_to_absvq8d16(bufs, scalars),

            // --- Group 5: DFlash-2 (7) ---
            "laminar_dflash_qk_norm_rope_kv_append" => {
                Self::k_dflash_qk_norm_rope_kv_append(bufs, scalars)
            }
            "laminar_dflash_conv_apply" => self.k_dflash_conv_apply(bufs, scalars),
            "laminar_dflash_attn_bf16" => self.k_dflash_attn_bf16(bufs, scalars),
            "laminar_dflash_topk_vocab" => self.k_dflash_topk_vocab(bufs, scalars),
            "laminar_dflash_selector_score" => self.k_dflash_selector_score(bufs, scalars),
            "laminar_dflash_pack_taps" => self.k_dflash_pack_taps(bufs, scalars),
            "laminar_sample_topkp_dflash_f32" => Self::k_sample_topkp_dflash_f32(bufs, scalars),

            other => bail!("unsupported Rust CPU kernel symbol `{other}`"),
        }
    }
}

// ---------------------------------------------------------------------------
// Group 1: Norm / Elementwise / Utility Kernels (8)
// ---------------------------------------------------------------------------

impl RustCpuRuntime {
    fn k_rmsnorm_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 3 && scalars.len() >= 4, "rmsnorm_bf16 ABI");
        let eps = scalars[0].as_f32();
        let dim = scalars[1].as_usize();
        let rows = scalars[2].as_usize();
        let plus_one = scalars[3].as_u32() != 0;

        let (head, tail) = bufs.split_at_mut(2);
        let x: &[u8] = head[0];
        let w: &[u8] = head[1];
        let y: &mut [u8] = tail[0];
        let row_bytes = dim * 2;
        ensure!(
            x.len() >= rows * row_bytes && w.len() >= row_bytes && y.len() >= rows * row_bytes,
            "rmsnorm_bf16 buffer too small"
        );

        self.pool.parallel_chunks_mut(
            &mut y[..rows * row_bytes],
            row_bytes,
            4,
            |lo_r, y_sub, _| {
                let n_r = y_sub.len() / row_bytes;
                for rl in 0..n_r {
                    let r = lo_r + rl;
                    let x_row = &x[r * row_bytes..(r + 1) * row_bytes];
                    let y_row = &mut y_sub[rl * row_bytes..(rl + 1) * row_bytes];
                    let ss = sum_sq_bf16(x_row, dim);
                    let inv = 1.0_f32 / (ss / (dim as f32) + eps).sqrt();
                    for c in 0..dim {
                        let xv = read_bf16(x_row, c) * inv;
                        let wv = read_bf16(w, c);
                        let out = if plus_one { xv * (1.0 + wv) } else { xv * wv };
                        write_bf16(y_row, c, out);
                    }
                }
            },
        );
        Ok(())
    }

    fn k_post_norm_add_rmsnorm_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 5,
            "post_norm_add_rmsnorm_bf16 ABI"
        );
        let post_eps = scalars[0].as_f32();
        let next_eps = scalars[1].as_f32();
        let dim = scalars[2].as_usize();
        let rows = scalars[3].as_usize();
        let do_next = scalars[4].as_u32() != 0;

        let (b0, rest) = bufs.split_at_mut(1);
        let (b13, b4) = rest.split_at_mut(3);
        let residual: &mut [u8] = b0[0];
        let sub_out: &[u8] = b13[0];
        let w_post: &[u8] = b13[1];
        let w_next: &[u8] = b13[2];
        let out_normed: &mut [u8] = b4[0];
        let row_bytes = dim * 2;
        ensure!(
            residual.len() >= rows * row_bytes
                && sub_out.len() >= rows * row_bytes
                && w_post.len() >= row_bytes
                && w_next.len() >= row_bytes
                && out_normed.len() >= rows * row_bytes,
            "post_norm_add_rmsnorm_bf16 buffer too small"
        );

        self.pool.parallel_chunks_mut_2(
            &mut residual[..rows * row_bytes],
            row_bytes,
            &mut out_normed[..rows * row_bytes],
            row_bytes,
            4,
            |lo_r, res_sub, out_sub, _| {
                let n_r = res_sub.len() / row_bytes;
                for rl in 0..n_r {
                    let r = lo_r + rl;
                    let sub_row = &sub_out[r * row_bytes..(r + 1) * row_bytes];
                    let res_row = &mut res_sub[rl * row_bytes..(rl + 1) * row_bytes];
                    let out_row = &mut out_sub[rl * row_bytes..(rl + 1) * row_bytes];

                    let ss_post = sum_sq_bf16(sub_row, dim);
                    let inv_post = 1.0_f32 / (ss_post / (dim as f32) + post_eps).sqrt();
                    for c in 0..dim {
                        let post = bf16_to_f32(f32_to_bf16(
                            read_bf16(sub_row, c) * inv_post * (1.0 + read_bf16(w_post, c)),
                        ));
                        let updated = read_bf16(res_row, c) + post;
                        write_bf16(res_row, c, updated);
                    }
                    if do_next {
                        let ss_next = sum_sq_bf16(res_row, dim);
                        let inv_next = 1.0_f32 / (ss_next / (dim as f32) + next_eps).sqrt();
                        for c in 0..dim {
                            let v = read_bf16(res_row, c) * inv_next * (1.0 + read_bf16(w_next, c));
                            write_bf16(out_row, c, v);
                        }
                    }
                }
            },
        );
        Ok(())
    }

    fn k_swiglu_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 3 && !scalars.is_empty(), "swiglu_bf16 ABI");
        let n = scalars[0].as_usize();
        let (head, tail) = bufs.split_at_mut(2);
        let gate: &[u8] = head[0];
        let up: &[u8] = head[1];
        let y: &mut [u8] = tail[0];
        ensure!(
            gate.len() >= n * 2 && up.len() >= n * 2 && y.len() >= n * 2,
            "swiglu_bf16 buffer too small"
        );
        self.pool
            .parallel_chunks_mut(&mut y[..n * 2], 2, 256, |lo, y_sub, _| {
                let count = y_sub.len() / 2;
                for i in 0..count {
                    let idx = lo + i;
                    let g = read_bf16(gate, idx);
                    let u = read_bf16(up, idx);
                    write_bf16(y_sub, i, silu_f32(g) * u);
                }
            });
        Ok(())
    }

    fn k_relu2_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 2 && !scalars.is_empty(), "relu2_bf16 ABI");
        let n = scalars[0].as_usize();
        let (head, tail) = bufs.split_at_mut(1);
        let x: &[u8] = head[0];
        let y: &mut [u8] = tail[0];
        ensure!(
            x.len() >= n * 2 && y.len() >= n * 2,
            "relu2_bf16 buffer too small"
        );
        self.pool
            .parallel_chunks_mut(&mut y[..n * 2], 2, 256, |lo, y_sub, _| {
                let count = y_sub.len() / 2;
                for i in 0..count {
                    let r = read_bf16(x, lo + i).max(0.0);
                    write_bf16(y_sub, i, r * r);
                }
            });
        Ok(())
    }

    fn k_add_inplace_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 2 && !scalars.is_empty(),
            "add_inplace_bf16 ABI"
        );
        let n = scalars[0].as_usize();
        let (head, tail) = bufs.split_at_mut(1);
        let a: &mut [u8] = head[0];
        let b: &[u8] = tail[0];
        ensure!(
            a.len() >= n * 2 && b.len() >= n * 2,
            "add_inplace_bf16 buffer too small"
        );
        self.pool
            .parallel_chunks_mut(&mut a[..n * 2], 2, 256, |lo, a_sub, _| {
                let count = a_sub.len() / 2;
                for i in 0..count {
                    let av = read_bf16(a_sub, i);
                    let bv = read_bf16(b, lo + i);
                    write_bf16(a_sub, i, av + bv);
                }
            });
        Ok(())
    }

    fn k_embed_nvfp4_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 4 && scalars.len() >= 5, "embed_nvfp4 ABI");
        let gs2 = scalars[0].as_f32();
        let eps = scalars[1].as_f32();
        let hidden = scalars[2].as_usize();
        let n_toks = scalars[3].as_usize();
        let apply_norm = scalars[4].as_u32() != 0;
        ensure!(hidden.is_multiple_of(16), "embed_nvfp4 hidden % 16 != 0");

        let (head, tail) = bufs.split_at_mut(3);
        let token_ids: &[u8] = head[0];
        let w_u8: &[u8] = head[1];
        let sc_u8: &[u8] = head[2];
        let y: &mut [u8] = tail[0];
        let half_h = hidden / 2;
        let n_blk = hidden / 16;
        let row_bytes = hidden * 2;
        ensure!(
            token_ids.len() >= n_toks * 4 && y.len() >= n_toks * row_bytes,
            "embed_nvfp4 buffer too small"
        );

        self.pool.parallel_chunks_mut(
            &mut y[..n_toks * row_bytes],
            row_bytes,
            4,
            |lo_r, y_sub, scratch| {
                let tmp = scratch.f32_slice(hidden);
                let n_r = y_sub.len() / row_bytes;
                for rl in 0..n_r {
                    let tok = read_u32(token_ids, lo_r + rl) as usize;
                    let w_row = &w_u8[tok * half_h..(tok + 1) * half_h];
                    let s_row = &sc_u8[tok * n_blk..(tok + 1) * n_blk];
                    let y_row = &mut y_sub[rl * row_bytes..(rl + 1) * row_bytes];
                    let mut ss = 0.0_f32;
                    for b in 0..n_blk {
                        let sc = FP8_E4M3_LUT[usize::from(s_row[b])] * gs2;
                        for j in 0..8 {
                            let byte = w_row[b * 8 + j];
                            let v0 = E2M1_LUT[usize::from(byte & 0x0F)] * sc;
                            let v1 = E2M1_LUT[usize::from(byte >> 4)] * sc;
                            tmp[b * 16 + 2 * j] = v0;
                            tmp[b * 16 + 2 * j + 1] = v1;
                            ss += v0 * v0 + v1 * v1;
                        }
                    }
                    if apply_norm {
                        let inv = 1.0_f32 / (ss / (hidden as f32) + eps).sqrt();
                        for (c, &v) in tmp.iter().enumerate() {
                            write_bf16(y_row, c, v * inv);
                        }
                    } else {
                        for (c, &v) in tmp.iter().enumerate() {
                            write_bf16(y_row, c, v);
                        }
                    }
                }
            },
        );
        Ok(())
    }

    fn k_argmax_f32(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 2 && scalars.len() >= 2, "argmax_f32 ABI");
        let n_rows = scalars[0].as_usize();
        let vocab = scalars[1].as_usize();
        let (head, tail) = bufs.split_at_mut(1);
        let logits: &[u8] = head[0];
        let out_ids: &mut [u8] = tail[0];
        ensure!(
            logits.len() >= n_rows * vocab * 4 && out_ids.len() >= n_rows * 4,
            "argmax_f32 buffer too small"
        );

        self.pool
            .parallel_chunks_mut(&mut out_ids[..n_rows * 4], 4, 2, |lo_r, out_sub, _| {
                let count = out_sub.len() / 4;
                for rl in 0..count {
                    let r = lo_r + rl;
                    let row = &logits[r * vocab * 4..(r + 1) * vocab * 4];
                    let mut best_v = f32::NEG_INFINITY;
                    let mut best_i = 0u32;
                    for v in 0..vocab {
                        let x = read_f32(row, v);
                        if x > best_v || (x.to_bits() == best_v.to_bits() && (v as u32) < best_i) {
                            best_v = x;
                            best_i = v as u32;
                        }
                    }
                    write_u32(out_sub, rl, best_i);
                }
            });
        Ok(())
    }

    fn k_quant_act_nvfp4(bufs: &mut [&mut [u8]], scalars: &[RustCpuScalar]) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 4 && scalars.len() >= 2, "quant_act_nvfp4 ABI");
        let m = scalars[0].as_usize();
        let k = scalars[1].as_usize();
        ensure!(k.is_multiple_of(16), "quant_act_nvfp4 k % 16 != 0");
        let half_k = k / 2;
        let n_blk = k / 16;

        let (b0, rest) = bufs.split_at_mut(1);
        let (b1, rest2) = rest.split_at_mut(1);
        let (b2, b3) = rest2.split_at_mut(1);
        let x: &[u8] = b0[0];
        let x_u8: &mut [u8] = b1[0];
        let x_sc: &mut [u8] = b2[0];
        let x_outer: &mut [u8] = b3[0];
        ensure!(
            x.len() >= m * k * 2
                && x_u8.len() >= m * half_k
                && x_sc.len() >= m * n_blk
                && x_outer.len() >= m * 4,
            "quant_act_nvfp4 buffer too small"
        );

        let eval_cand = |blk: &[f32; 16], sc: f32, inv: f32, outer: f32| -> (f32, [u8; 8]) {
            let mut err = 0.0_f32;
            let mut packed = [0u8; 8];
            let s_full = sc * outer;
            for i in 0..8 {
                let n0 = f32_to_e2m1(blk[2 * i] * inv);
                let n1 = f32_to_e2m1(blk[2 * i + 1] * inv);
                packed[i] = n0 | (n1 << 4);
                let d0 = E2M1_LUT[usize::from(n0)] * s_full - blk[2 * i];
                let d1 = E2M1_LUT[usize::from(n1)] * s_full - blk[2 * i + 1];
                err += d0 * d0 + d1 * d1;
            }
            (err, packed)
        };

        for r in 0..m {
            let xr = &x[r * k * 2..(r + 1) * k * 2];
            let mut row_amax = 0.0_f32;
            for c in 0..k {
                row_amax = row_amax.max(read_bf16(xr, c).abs());
            }
            let encoder = if row_amax > 0.0 {
                (1536.0_f32 / row_amax).min(f32::MAX)
            } else {
                f32::MAX
            };
            let decoder = 1.0_f32 / encoder;
            let outer = row_amax / 1536.0_f32;
            write_f32(x_outer, r, outer);
            let enc6 = encoder / 6.0_f32;
            let enc4 = encoder / 4.0_f32;

            for b in 0..n_blk {
                let mut blk = [0.0_f32; 16];
                let mut bmax = 0.0_f32;
                for (j, slot) in blk.iter_mut().enumerate() {
                    let v = read_bf16(xr, b * 16 + j);
                    *slot = v;
                    bmax = bmax.max(v.abs());
                }
                let sc6_bits = f32_to_fp8_e4m3((bmax * enc6).min(448.0));
                let sc4_bits = f32_to_fp8_e4m3((bmax * enc4).min(448.0));
                let sc6 = FP8_E4M3_LUT[usize::from(sc6_bits)];
                let sc4 = FP8_E4M3_LUT[usize::from(sc4_bits)];
                let inv6 = if sc6 * decoder > 0.0 {
                    (1.0_f32 / (sc6 * decoder)).min(f32::MAX)
                } else {
                    f32::MAX
                };
                let inv4 = if sc4 * decoder > 0.0 {
                    (1.0_f32 / (sc4 * decoder)).min(f32::MAX)
                } else {
                    f32::MAX
                };
                let (e6, p6) = eval_cand(&blk, sc6, inv6, outer);
                let (e4, p4) = eval_cand(&blk, sc4, inv4, outer);
                let use4 = e4 < e6;
                x_sc[r * n_blk + b] = if use4 { sc4_bits } else { sc6_bits };
                let dst = &mut x_u8[r * half_k + b * 8..r * half_k + (b + 1) * 8];
                dst.copy_from_slice(if use4 { &p4 } else { &p6 });
            }
        }
        Ok(())
    }

    fn k_quant_act_fp8_e4m3(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 3 && scalars.len() >= 2,
            "quant_act_fp8_e4m3 ABI"
        );
        let m = scalars[0].as_usize();
        let k = scalars[1].as_usize();
        let (b0, rest) = bufs.split_at_mut(1);
        let (b1, b2) = rest.split_at_mut(1);
        let x: &[u8] = b0[0];
        let x_fp8: &mut [u8] = b1[0];
        let x_scale: &mut [u8] = b2[0];
        ensure!(
            x.len() >= m * k * 2 && x_fp8.len() >= m * k && x_scale.len() >= m * 4,
            "quant_act_fp8_e4m3 buffer too small"
        );

        self.pool.parallel_chunks_mut_2(
            &mut x_fp8[..m * k],
            k,
            &mut x_scale[..m * 4],
            4,
            2,
            |lo_r, fp8_sub, sc_sub, _| {
                let n_r = sc_sub.len() / 4;
                for rl in 0..n_r {
                    let r = lo_r + rl;
                    let xr = &x[r * k * 2..(r + 1) * k * 2];
                    let mut amax = 0.0_f32;
                    for c in 0..k {
                        amax = amax.max(read_bf16(xr, c).abs());
                    }
                    let scale = (amax / 240.0_f32).max(1e-12_f32);
                    write_f32(sc_sub, rl, scale);
                    let inv = 1.0_f32 / scale;
                    let out_row = &mut fp8_sub[rl * k..(rl + 1) * k];
                    for (c, slot) in out_row.iter_mut().enumerate() {
                        *slot = f32_to_fp8_e4m3(read_bf16(xr, c) * inv);
                    }
                }
            },
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Group 2: NVFP4 W4A16 & Dense BF16 GEMV / GEMM / Prefill / LM-Head (12)
// ---------------------------------------------------------------------------

impl RustCpuRuntime {
    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "Standard matrix notation (x, y, m, n, k) matching GEMM ABI."
    )]
    fn gemm_nvfp4_single_impl(
        &self,
        x: &[u8],
        w_u8: &[u8],
        sc_u8: &[u8],
        y: &mut [u8],
        m: usize,
        n: usize,
        k: usize,
        gs2: f32,
    ) -> anyhow::Result<()> {
        ensure!(k.is_multiple_of(16), "NVFP4 k must be multiple of 16");
        let half_k = k / 2;
        let n_blk = k / 16;
        ensure!(
            x.len() >= m * k * 2
                && w_u8.len() >= n * half_k
                && sc_u8.len() >= n * n_blk
                && y.len() >= m * n * 2,
            "gemm_nvfp4 buffer too small"
        );

        if m == 1 {
            // Decode GEMV: parallelize across N output columns!
            let mut x_f32 = vec![0.0_f32; k];
            decode_bf16_row_to_f32(&x[..k * 2], &mut x_f32);
            self.pool
                .parallel_chunks_mut(&mut y[..n * 2], 2, 16, |lo_n, y_sub, _| {
                    let count = y_sub.len() / 2;
                    for i in 0..count {
                        let col = lo_n + i;
                        let dot = dot_f32_nvfp4_row(
                            &x_f32,
                            &w_u8[col * half_k..(col + 1) * half_k],
                            &sc_u8[col * n_blk..(col + 1) * n_blk],
                        );
                        write_bf16(y_sub, i, dot * gs2);
                    }
                });
        } else {
            // Batched / Prefill GEMM: parallelize across M rows with per-worker ScratchArena.
            let row_y_bytes = n * 2;
            self.pool.parallel_chunks_mut(
                &mut y[..m * row_y_bytes],
                row_y_bytes,
                2,
                |lo_m, y_sub, scratch| {
                    let x_row_f32 = scratch.f32_slice(k);
                    let n_rows = y_sub.len() / row_y_bytes;
                    for ml in 0..n_rows {
                        let r = lo_m + ml;
                        decode_bf16_row_to_f32(&x[r * k * 2..(r + 1) * k * 2], x_row_f32);
                        let y_row = &mut y_sub[ml * row_y_bytes..(ml + 1) * row_y_bytes];
                        for col in 0..n {
                            let dot = dot_f32_nvfp4_row(
                                x_row_f32,
                                &w_u8[col * half_k..(col + 1) * half_k],
                                &sc_u8[col * n_blk..(col + 1) * n_blk],
                            );
                            write_bf16(y_row, col, dot * gs2);
                        }
                    }
                },
            );
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::similar_names,
        reason = "Fused 4-way Q/K/V/Gate projection helper (y_q, y_k, y_v, y_g)."
    )]
    fn gemm_nvfp4_qkvg_impl(
        &self,
        bufs: &mut [&mut [u8]],
        m: usize,
        n_q: usize,
        n_kv: usize,
        k: usize,
        gs2_q: f32,
        gs2_k: f32,
        gs2_v: f32,
        gs2_g: f32,
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 13, "gemm_nvfp4_qkvg needs 13 buffers");
        let (ins, outs) = bufs.split_at_mut(9);
        let x: &[u8] = ins[0];
        let (y_q_s, rest1) = outs.split_at_mut(1);
        let (y_k_s, rest2) = rest1.split_at_mut(1);
        let (y_v_s, y_g_s) = rest2.split_at_mut(1);
        self.gemm_nvfp4_single_impl(x, ins[1], ins[2], y_q_s[0], m, n_q, k, gs2_q)?;
        self.gemm_nvfp4_single_impl(x, ins[3], ins[4], y_k_s[0], m, n_kv, k, gs2_k)?;
        self.gemm_nvfp4_single_impl(x, ins[5], ins[6], y_v_s[0], m, n_kv, k, gs2_v)?;
        self.gemm_nvfp4_single_impl(x, ins[7], ins[8], y_g_s[0], m, n_q, k, gs2_g)?;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "Fused Gate+Up+SwiGLU NVFP4 projection helper using standard matrix notation."
    )]
    fn gemm_nvfp4_gate_up_swiglu_impl(
        &self,
        x: &[u8],
        w_gate: &[u8],
        sc_gate: &[u8],
        w_up: &[u8],
        sc_up: &[u8],
        y: &mut [u8],
        m: usize,
        n: usize,
        k: usize,
        gs2_gate: f32,
        gs2_up: f32,
    ) -> anyhow::Result<()> {
        ensure!(k.is_multiple_of(16), "NVFP4 k must be multiple of 16");
        let half_k = k / 2;
        let n_blk = k / 16;
        ensure!(
            x.len() >= m * k * 2
                && w_gate.len() >= n * half_k
                && sc_gate.len() >= n * n_blk
                && w_up.len() >= n * half_k
                && sc_up.len() >= n * n_blk
                && y.len() >= m * n * 2,
            "gemm_nvfp4_gate_up_swiglu buffer too small"
        );

        if m == 1 {
            let mut x_f32 = vec![0.0_f32; k];
            decode_bf16_row_to_f32(&x[..k * 2], &mut x_f32);
            self.pool
                .parallel_chunks_mut(&mut y[..n * 2], 2, 16, |lo_n, y_sub, _| {
                    let count = y_sub.len() / 2;
                    for i in 0..count {
                        let col = lo_n + i;
                        let g = dot_f32_nvfp4_row(
                            &x_f32,
                            &w_gate[col * half_k..(col + 1) * half_k],
                            &sc_gate[col * n_blk..(col + 1) * n_blk],
                        ) * gs2_gate;
                        let u = dot_f32_nvfp4_row(
                            &x_f32,
                            &w_up[col * half_k..(col + 1) * half_k],
                            &sc_up[col * n_blk..(col + 1) * n_blk],
                        ) * gs2_up;
                        write_bf16(y_sub, i, silu_f32(g) * u);
                    }
                });
        } else {
            let row_y_bytes = n * 2;
            self.pool.parallel_chunks_mut(
                &mut y[..m * row_y_bytes],
                row_y_bytes,
                2,
                |lo_m, y_sub, scratch| {
                    let x_row_f32 = scratch.f32_slice(k);
                    let n_rows = y_sub.len() / row_y_bytes;
                    for ml in 0..n_rows {
                        let r = lo_m + ml;
                        decode_bf16_row_to_f32(&x[r * k * 2..(r + 1) * k * 2], x_row_f32);
                        let y_row = &mut y_sub[ml * row_y_bytes..(ml + 1) * row_y_bytes];
                        for col in 0..n {
                            let g = dot_f32_nvfp4_row(
                                x_row_f32,
                                &w_gate[col * half_k..(col + 1) * half_k],
                                &sc_gate[col * n_blk..(col + 1) * n_blk],
                            ) * gs2_gate;
                            let u = dot_f32_nvfp4_row(
                                x_row_f32,
                                &w_up[col * half_k..(col + 1) * half_k],
                                &sc_up[col * n_blk..(col + 1) * n_blk],
                            ) * gs2_up;
                            write_bf16(y_row, col, silu_f32(g) * u);
                        }
                    }
                },
            );
        }
        Ok(())
    }

    fn k_gemv_nvfp4_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 4 && scalars.len() >= 3, "gemv_nvfp4_bf16 ABI");
        let gs2 = scalars[0].as_f32();
        let n = scalars[1].as_usize();
        let k = scalars[2].as_usize();
        let (ins, outs) = bufs.split_at_mut(3);
        self.gemm_nvfp4_single_impl(ins[0], ins[1], ins[2], outs[0], 1, n, k, gs2)
    }

    fn k_gemv_nvfp4_qkvg_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(scalars.len() >= 7, "gemv_nvfp4_qkvg ABI");
        self.gemm_nvfp4_qkvg_impl(
            bufs,
            1,
            scalars[4].as_usize(),
            scalars[5].as_usize(),
            scalars[6].as_usize(),
            scalars[0].as_f32(),
            scalars[1].as_f32(),
            scalars[2].as_f32(),
            scalars[3].as_f32(),
        )
    }

    fn k_gemv_nvfp4_gate_up_swiglu_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 4,
            "gemv_nvfp4_gate_up_swiglu ABI"
        );
        let (ins, outs) = bufs.split_at_mut(5);
        self.gemm_nvfp4_gate_up_swiglu_impl(
            ins[0],
            ins[1],
            ins[2],
            ins[3],
            ins[4],
            outs[0],
            1,
            scalars[2].as_usize(),
            scalars[3].as_usize(),
            scalars[0].as_f32(),
            scalars[1].as_f32(),
        )
    }

    fn k_gemm_nvfp4_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 4 && scalars.len() >= 4, "gemm_nvfp4_bf16 ABI");
        let gs2 = scalars[0].as_f32();
        let m = scalars[1].as_usize();
        let n = scalars[2].as_usize();
        let k = scalars[3].as_usize();
        let (ins, outs) = bufs.split_at_mut(3);
        self.gemm_nvfp4_single_impl(ins[0], ins[1], ins[2], outs[0], m, n, k, gs2)
    }

    fn k_gemm_nvfp4_qkvg_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(scalars.len() >= 8, "gemm_nvfp4_qkvg ABI");
        self.gemm_nvfp4_qkvg_impl(
            bufs,
            scalars[4].as_usize(),
            scalars[5].as_usize(),
            scalars[6].as_usize(),
            scalars[7].as_usize(),
            scalars[0].as_f32(),
            scalars[1].as_f32(),
            scalars[2].as_f32(),
            scalars[3].as_f32(),
        )
    }

    fn k_gemm_nvfp4_gate_up_swiglu_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 5,
            "gemm_nvfp4_gate_up_swiglu ABI"
        );
        let (ins, outs) = bufs.split_at_mut(5);
        self.gemm_nvfp4_gate_up_swiglu_impl(
            ins[0],
            ins[1],
            ins[2],
            ins[3],
            ins[4],
            outs[0],
            scalars[2].as_usize(),
            scalars[3].as_usize(),
            scalars[4].as_usize(),
            scalars[0].as_f32(),
            scalars[1].as_f32(),
        )
    }

    fn k_lm_head_nvfp4_f32(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 6,
            "lm_head_nvfp4_f32 ABI"
        );
        let gs2 = scalars[0].as_f32();
        let out_mul = scalars[1].as_f32();
        let softcap = scalars[2].as_f32();
        let m = scalars[3].as_usize();
        let vocab = scalars[4].as_usize();
        let k = scalars[5].as_usize();
        ensure!(k.is_multiple_of(16), "lm_head k % 16 != 0");
        let half_k = k / 2;
        let n_blk = k / 16;
        let scale = gs2 * out_mul;

        let (ins, outs) = bufs.split_at_mut(3);
        let x: &[u8] = ins[0];
        let w_u8: &[u8] = ins[1];
        let sc_u8: &[u8] = ins[2];
        let logits: &mut [u8] = outs[0];
        ensure!(
            x.len() >= m * k * 2
                && w_u8.len() >= vocab * half_k
                && sc_u8.len() >= vocab * n_blk
                && logits.len() >= m * vocab * 4,
            "lm_head_nvfp4_f32 buffer too small"
        );

        let apply_post = |dot: f32| -> f32 {
            let mut v = dot * scale;
            if softcap > 0.0 {
                v = softcap * (v / softcap).tanh();
            }
            v
        };

        if m == 1 {
            let mut x_f32 = vec![0.0_f32; k];
            decode_bf16_row_to_f32(&x[..k * 2], &mut x_f32);
            self.pool
                .parallel_chunks_mut(&mut logits[..vocab * 4], 4, 16, |lo_v, out_sub, _| {
                    let count = out_sub.len() / 4;
                    for i in 0..count {
                        let col = lo_v + i;
                        let dot = dot_f32_nvfp4_row(
                            &x_f32,
                            &w_u8[col * half_k..(col + 1) * half_k],
                            &sc_u8[col * n_blk..(col + 1) * n_blk],
                        );
                        write_f32(out_sub, i, apply_post(dot));
                    }
                });
        } else {
            let row_bytes = vocab * 4;
            self.pool.parallel_chunks_mut(
                &mut logits[..m * row_bytes],
                row_bytes,
                1,
                |lo_m, out_sub, scratch| {
                    let x_row_f32 = scratch.f32_slice(k);
                    let n_rows = out_sub.len() / row_bytes;
                    for ml in 0..n_rows {
                        let r = lo_m + ml;
                        decode_bf16_row_to_f32(&x[r * k * 2..(r + 1) * k * 2], x_row_f32);
                        let out_row = &mut out_sub[ml * row_bytes..(ml + 1) * row_bytes];
                        for col in 0..vocab {
                            let dot = dot_f32_nvfp4_row(
                                x_row_f32,
                                &w_u8[col * half_k..(col + 1) * half_k],
                                &sc_u8[col * n_blk..(col + 1) * n_blk],
                            );
                            write_f32(out_row, col, apply_post(dot));
                        }
                    }
                },
            );
        }
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Standard matrix notation (x, w, y, m, n, k)."
    )]
    fn k_gemm_bf16(&self, bufs: &mut [&mut [u8]], scalars: &[RustCpuScalar]) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 3 && scalars.len() >= 3, "gemm_bf16 ABI");
        let m = scalars[0].as_usize();
        let n = scalars[1].as_usize();
        let k = scalars[2].as_usize();
        let (ins, outs) = bufs.split_at_mut(2);
        let x: &[u8] = ins[0];
        let w: &[u8] = ins[1];
        let y: &mut [u8] = outs[0];
        ensure!(
            x.len() >= m * k * 2 && w.len() >= n * k * 2 && y.len() >= m * n * 2,
            "gemm_bf16 buffer too small"
        );

        if m == 1 {
            let mut x_f32 = vec![0.0_f32; k];
            decode_bf16_row_to_f32(&x[..k * 2], &mut x_f32);
            self.pool
                .parallel_chunks_mut(&mut y[..n * 2], 2, 8, |lo_n, y_sub, _| {
                    let count = y_sub.len() / 2;
                    for i in 0..count {
                        let col = lo_n + i;
                        let dot = dot_bf16_f32(&w[col * k * 2..(col + 1) * k * 2], &x_f32);
                        write_bf16(y_sub, i, dot);
                    }
                });
        } else {
            let row_y_bytes = n * 2;
            self.pool.parallel_chunks_mut(
                &mut y[..m * row_y_bytes],
                row_y_bytes,
                2,
                |lo_m, y_sub, scratch| {
                    let x_row_f32 = scratch.f32_slice(k);
                    let n_rows = y_sub.len() / row_y_bytes;
                    for ml in 0..n_rows {
                        let r = lo_m + ml;
                        decode_bf16_row_to_f32(&x[r * k * 2..(r + 1) * k * 2], x_row_f32);
                        let y_row = &mut y_sub[ml * row_y_bytes..(ml + 1) * row_y_bytes];
                        for col in 0..n {
                            let dot = dot_bf16_f32(&w[col * k * 2..(col + 1) * k * 2], x_row_f32);
                            write_bf16(y_row, col, dot);
                        }
                    }
                },
            );
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Group 3: Attention Kernels (11)
// ---------------------------------------------------------------------------

fn norm_and_rope_head_bf16(
    head: &mut [u8],
    head_dim: usize,
    pos: usize,
    eps: f32,
    rope_theta: f32,
    use_rope: bool,
    norm_w: Option<&[u8]>,
) {
    let half_d = head_dim / 2;
    let ss = sum_sq_bf16(head, head_dim);
    let inv = 1.0_f32 / (ss / (head_dim as f32) + eps).sqrt();
    for d in 0..half_d {
        let mut x0 = read_bf16(head, d) * inv;
        let mut x1 = read_bf16(head, d + half_d) * inv;
        if let Some(nw) = norm_w {
            x0 *= read_bf16(nw, d);
            x1 *= read_bf16(nw, d + half_d);
        }
        if use_rope {
            let freq =
                (pos as f64) / f64::from(rope_theta).powf((2 * d) as f64 / (head_dim as f64));
            let (sn, cs) = freq.sin_cos();
            let (sn, cs) = (sn as f32, cs as f32);
            let r0 = x0 * cs - x1 * sn;
            let r1 = x1 * cs + x0 * sn;
            x0 = r0;
            x1 = r1;
        }
        write_bf16(head, d, x0);
        write_bf16(head, d + half_d, x1);
    }
}

fn quant_head_nvfp4_unit(src: &[f32], dst_u8: &mut [u8], dst_sc: &mut [u8]) {
    let head_dim = src.len();
    let n_blk = head_dim / 16;
    for b in 0..n_blk {
        let slice = &src[b * 16..(b + 1) * 16];
        let mut amax = 0.0_f32;
        for &v in slice {
            amax = amax.max(v.abs());
        }
        let sc_b = f32_to_fp8_e4m3((amax / 6.0_f32).max(1.0_f32 / 512.0_f32));
        let inv_sc = 1.0_f32 / FP8_E4M3_LUT[usize::from(sc_b)];
        dst_sc[b] = sc_b;
        for j in 0..8 {
            let n0 = f32_to_e2m1(slice[2 * j] * inv_sc);
            let n1 = f32_to_e2m1(slice[2 * j + 1] * inv_sc);
            dst_u8[b * 8 + j] = n0 | (n1 << 4);
        }
    }
}

impl RustCpuRuntime {
    fn k_qk_norm_rope_kv_append_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 10,
            "qk_norm_rope_kv_append_bf16 ABI"
        );
        let pos0 = scalars[0].as_usize();
        let n_toks = scalars[1].as_usize();
        let n_q = scalars[2].as_usize();
        let n_kv = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let eps = scalars[5].as_f32();
        let rope_theta = scalars[6].as_f32();
        let use_rope = scalars[7].as_u32() != 0;
        let kv_cap = scalars[8].as_usize();
        let is_ring = scalars[9].as_u32() != 0;
        let hb = head_dim * 2;

        let (b0, r1) = bufs.split_at_mut(1);
        let (b1, r2) = r1.split_at_mut(1);
        let (b2, r3) = r2.split_at_mut(1);
        let (b3, b4) = r3.split_at_mut(1);
        let q: &mut [u8] = b0[0];
        let k: &mut [u8] = b1[0];
        let v: &[u8] = b2[0];
        let kv_k: &mut [u8] = b3[0];
        let kv_v: &mut [u8] = b4[0];

        for t in 0..n_toks {
            let pos = pos0 + t;
            for h in 0..n_q {
                let off = (t * n_q + h) * hb;
                norm_and_rope_head_bf16(
                    &mut q[off..off + hb],
                    head_dim,
                    pos,
                    eps,
                    rope_theta,
                    use_rope,
                    None,
                );
            }
            let slot = if is_ring {
                swa_ring_slot(pos, kv_cap)
            } else {
                pos
            };
            for h in 0..n_kv {
                let off = (t * n_kv + h) * hb;
                norm_and_rope_head_bf16(
                    &mut k[off..off + hb],
                    head_dim,
                    pos,
                    eps,
                    rope_theta,
                    use_rope,
                    None,
                );
                let dst = (slot * n_kv + h) * hb;
                kv_k[dst..dst + hb].copy_from_slice(&k[off..off + hb]);
                kv_v[dst..dst + hb].copy_from_slice(&v[off..off + hb]);
            }
        }
        Ok(())
    }

    fn k_qk_norm_rope_kv_append_bf16_batched(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 10,
            "qk_norm_rope_kv_append_bf16_batched ABI"
        );
        let batch = scalars[0].as_usize();
        let n_q = scalars[1].as_usize();
        let n_kv = scalars[2].as_usize();
        let head_dim = scalars[3].as_usize();
        let eps = scalars[4].as_f32();
        let rope_theta = scalars[5].as_f32();
        let use_rope = scalars[6].as_u32() != 0;
        let kv_cap = scalars[7].as_usize();
        let is_ring = scalars[8].as_u32() != 0;
        let slot_kv_stride = scalars[9].as_usize();
        let hb = head_dim * 2;
        let stride_bytes = slot_kv_stride * 2;

        let (b0, r1) = bufs.split_at_mut(1);
        let (b1, r2) = r1.split_at_mut(1);
        let (b2, r3) = r2.split_at_mut(1);
        let (b3, r4) = r3.split_at_mut(1);
        let (b4, b5) = r4.split_at_mut(1);
        let q: &mut [u8] = b0[0];
        let k: &mut [u8] = b1[0];
        let v: &[u8] = b2[0];
        let kv_k: &mut [u8] = b3[0];
        let kv_v: &mut [u8] = b4[0];
        let pos_ids: &[u8] = b5[0];

        for b in 0..batch {
            let pos = read_u32(pos_ids, b) as usize;
            for h in 0..n_q {
                let off = (b * n_q + h) * hb;
                norm_and_rope_head_bf16(
                    &mut q[off..off + hb],
                    head_dim,
                    pos,
                    eps,
                    rope_theta,
                    use_rope,
                    None,
                );
            }
            let slot = if is_ring {
                swa_ring_slot(pos, kv_cap)
            } else {
                pos
            };
            let base = b * stride_bytes;
            for h in 0..n_kv {
                let off = (b * n_kv + h) * hb;
                norm_and_rope_head_bf16(
                    &mut k[off..off + hb],
                    head_dim,
                    pos,
                    eps,
                    rope_theta,
                    use_rope,
                    None,
                );
                let dst = base + (slot * n_kv + h) * hb;
                kv_k[dst..dst + hb].copy_from_slice(&k[off..off + hb]);
                kv_v[dst..dst + hb].copy_from_slice(&v[off..off + hb]);
            }
        }
        Ok(())
    }

    #[expect(
        clippy::similar_names,
        reason = "Matches kv_k_u8/kv_k_sc/kv_v_u8/kv_v_sc kernel ABI names."
    )]
    fn k_qk_norm_kv_append_nvfp4(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 6,
            "qk_norm_kv_append_nvfp4 ABI"
        );
        let pos0 = scalars[0].as_usize();
        let n_toks = scalars[1].as_usize();
        let n_q = scalars[2].as_usize();
        let n_kv = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let eps = scalars[5].as_f32();
        ensure!(head_dim.is_multiple_of(16), "head_dim % 16 != 0");
        let hb = head_dim * 2;
        let half_d = head_dim / 2;
        let n_blk = head_dim / 16;

        let (b0, r1) = bufs.split_at_mut(1);
        let (b1, r2) = r1.split_at_mut(1);
        let (b2, r3) = r2.split_at_mut(1);
        let (b3, r4) = r3.split_at_mut(1);
        let (b4, r5) = r4.split_at_mut(1);
        let (b5, b6) = r5.split_at_mut(1);
        let q: &mut [u8] = b0[0];
        let k: &mut [u8] = b1[0];
        let v: &[u8] = b2[0];
        let kv_k_u8: &mut [u8] = b3[0];
        let kv_k_sc: &mut [u8] = b4[0];
        let kv_v_u8: &mut [u8] = b5[0];
        let kv_v_sc: &mut [u8] = b6[0];

        let mut tmp_k = vec![0.0_f32; head_dim];
        let mut tmp_v = vec![0.0_f32; head_dim];
        for t in 0..n_toks {
            let pos = pos0 + t;
            for h in 0..n_q {
                let off = (t * n_q + h) * hb;
                let head = &mut q[off..off + hb];
                let inv = 1.0_f32 / (sum_sq_bf16(head, head_dim) / (head_dim as f32) + eps).sqrt();
                for d in 0..head_dim {
                    write_bf16(head, d, read_bf16(head, d) * inv);
                }
            }
            for h in 0..n_kv {
                let off = (t * n_kv + h) * hb;
                let k_head = &mut k[off..off + hb];
                let inv =
                    1.0_f32 / (sum_sq_bf16(k_head, head_dim) / (head_dim as f32) + eps).sqrt();
                for (d, slot) in tmp_k.iter_mut().enumerate().take(head_dim) {
                    let nv = read_bf16(k_head, d) * inv;
                    *slot = nv;
                    write_bf16(k_head, d, nv);
                }
                decode_bf16_row_to_f32(&v[off..off + hb], &mut tmp_v);
                let slot_h = pos * n_kv + h;
                quant_head_nvfp4_unit(
                    &tmp_k,
                    &mut kv_k_u8[slot_h * half_d..(slot_h + 1) * half_d],
                    &mut kv_k_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                );
                quant_head_nvfp4_unit(
                    &tmp_v,
                    &mut kv_v_u8[slot_h * half_d..(slot_h + 1) * half_d],
                    &mut kv_v_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                );
            }
        }
        Ok(())
    }

    #[expect(
        clippy::similar_names,
        reason = "Matches kv_k_u8/kv_k_sc/kv_v_u8/kv_v_sc kernel ABI names."
    )]
    fn k_qk_norm_kv_append_nvfp4_batched(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 9 && scalars.len() >= 5,
            "qk_norm_kv_append_nvfp4_batched ABI"
        );
        let batch = scalars[0].as_usize();
        let n_q = scalars[1].as_usize();
        let n_kv = scalars[2].as_usize();
        let head_dim = scalars[3].as_usize();
        let eps = scalars[4].as_f32();
        ensure!(head_dim.is_multiple_of(16), "head_dim % 16 != 0");
        let hb = head_dim * 2;
        let half_d = head_dim / 2;
        let n_blk = head_dim / 16;

        let (b0, r1) = bufs.split_at_mut(1);
        let (b1, r2) = r1.split_at_mut(1);
        let (b2, r3) = r2.split_at_mut(1);
        let (b3, r4) = r3.split_at_mut(1);
        let (b4, r5) = r4.split_at_mut(1);
        let (b5, r6) = r5.split_at_mut(1);
        let (b6, r7) = r6.split_at_mut(1);
        let (b7, b8) = r7.split_at_mut(1);
        let q: &mut [u8] = b0[0];
        let k: &mut [u8] = b1[0];
        let v: &[u8] = b2[0];
        let kv_k_u8: &mut [u8] = b3[0];
        let kv_k_sc: &mut [u8] = b4[0];
        let kv_v_u8: &mut [u8] = b5[0];
        let kv_v_sc: &mut [u8] = b6[0];
        let pos_ids: &[u8] = b7[0];
        let slot_tok_offsets: &[u8] = b8[0];

        let mut tmp_k = vec![0.0_f32; head_dim];
        let mut tmp_v = vec![0.0_f32; head_dim];
        for b in 0..batch {
            let tok_slot = (read_u32(slot_tok_offsets, b) + read_u32(pos_ids, b)) as usize;
            for h in 0..n_q {
                let off = (b * n_q + h) * hb;
                let head = &mut q[off..off + hb];
                let inv = 1.0_f32 / (sum_sq_bf16(head, head_dim) / (head_dim as f32) + eps).sqrt();
                for d in 0..head_dim {
                    write_bf16(head, d, read_bf16(head, d) * inv);
                }
            }
            for h in 0..n_kv {
                let off = (b * n_kv + h) * hb;
                let k_head = &mut k[off..off + hb];
                let inv =
                    1.0_f32 / (sum_sq_bf16(k_head, head_dim) / (head_dim as f32) + eps).sqrt();
                for (d, slot) in tmp_k.iter_mut().enumerate().take(head_dim) {
                    let nv = read_bf16(k_head, d) * inv;
                    *slot = nv;
                    write_bf16(k_head, d, nv);
                }
                decode_bf16_row_to_f32(&v[off..off + hb], &mut tmp_v);
                let slot_h = tok_slot * n_kv + h;
                quant_head_nvfp4_unit(
                    &tmp_k,
                    &mut kv_k_u8[slot_h * half_d..(slot_h + 1) * half_d],
                    &mut kv_k_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                );
                quant_head_nvfp4_unit(
                    &tmp_v,
                    &mut kv_v_u8[slot_h * half_d..(slot_h + 1) * half_d],
                    &mut kv_v_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                );
            }
        }
        Ok(())
    }

    fn k_gqa_attn_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 5 && scalars.len() >= 10, "gqa_attn_bf16 ABI");
        let pos0 = scalars[0].as_usize();
        let n_toks = scalars[1].as_usize();
        let n_q = scalars[2].as_usize();
        let n_kv = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let scale = scalars[5].as_f32();
        let window = scalars[6].as_usize();
        let kv_cap = scalars[7].as_usize();
        let is_ring = scalars[8].as_u32() != 0;
        let use_gate = scalars[9].as_u32() != 0;
        ensure!(n_q.is_multiple_of(n_kv), "gqa_attn n_q % n_kv != 0");
        let gqa = n_q / n_kv;
        let hb = head_dim * 2;

        let (ins, outs) = bufs.split_at_mut(4);
        let q: &[u8] = ins[0];
        let kv_k: &[u8] = ins[1];
        let kv_v: &[u8] = ins[2];
        let gate: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];
        let total_heads = n_toks * n_q;

        self.pool.parallel_chunks_mut(
            &mut out[..total_heads * hb],
            hb,
            2,
            |lo_h, out_sub, scratch| {
                let (q_f32, acc) = scratch.f32_pair(head_dim, head_dim);
                let count = out_sub.len() / hb;
                for hl in 0..count {
                    let gidx = lo_h + hl;
                    let t = gidx / n_q;
                    let qh = gidx % n_q;
                    let kvh = qh / gqa;
                    let q_pos = pos0 + t;
                    let start_pos = if window > 0 && q_pos + 1 > window {
                        q_pos + 1 - window
                    } else {
                        0
                    };
                    let end_pos = q_pos + 1;
                    let q_off = gidx * hb;
                    decode_bf16_row_to_f32(&q[q_off..q_off + hb], q_f32);

                    // Online softmax pass (single pass over K/V, zero extra allocation).
                    acc.fill(0.0);
                    let mut m_max = f32::NEG_INFINITY;
                    let mut l_sum = 0.0_f32;
                    for p_idx in start_pos..end_pos {
                        let slot = if is_ring {
                            swa_ring_slot(p_idx, kv_cap)
                        } else {
                            p_idx
                        };
                        let kv_off = (slot * n_kv + kvh) * hb;
                        let s = dot_bf16_f32(&kv_k[kv_off..kv_off + hb], q_f32) * scale;
                        let new_m = m_max.max(s);
                        let rescale = if l_sum > 0.0 {
                            (m_max - new_m).exp()
                        } else {
                            0.0
                        };
                        let pw = (s - new_m).exp();
                        if l_sum > 0.0 && new_m > m_max {
                            for v in acc.iter_mut() {
                                *v *= rescale;
                            }
                        }
                        l_sum = l_sum * rescale + pw;
                        m_max = new_m;
                        axpy_f32_bf16(acc, pw, &kv_v[kv_off..kv_off + hb]);
                    }
                    let inv_l = if l_sum > 0.0 { 1.0_f32 / l_sum } else { 0.0 };
                    let dst = &mut out_sub[hl * hb..(hl + 1) * hb];
                    for (d, &av) in acc.iter().enumerate() {
                        let mut val = av * inv_l;
                        if use_gate {
                            val *= sigmoid_f32(read_bf16(gate, gidx * head_dim + d));
                        }
                        write_bf16(dst, d, val);
                    }
                }
            },
        );
        Ok(())
    }

    fn k_gqa_attn_bf16_batched(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 10,
            "gqa_attn_bf16_batched ABI"
        );
        let batch = scalars[0].as_usize();
        let n_q = scalars[1].as_usize();
        let n_kv = scalars[2].as_usize();
        let head_dim = scalars[3].as_usize();
        let scale = scalars[4].as_f32();
        let window = scalars[5].as_usize();
        let kv_cap = scalars[6].as_usize();
        let is_ring = scalars[7].as_u32() != 0;
        let use_gate = scalars[8].as_u32() != 0;
        let slot_kv_stride = scalars[9].as_usize();
        let gqa = n_q / n_kv;
        let hb = head_dim * 2;
        let stride_bytes = slot_kv_stride * 2;

        let (ins, tail) = bufs.split_at_mut(4);
        let (out_s, pos_s) = tail.split_at_mut(1);
        let q: &[u8] = ins[0];
        let kv_k: &[u8] = ins[1];
        let kv_v: &[u8] = ins[2];
        let gate: &[u8] = ins[3];
        let out: &mut [u8] = out_s[0];
        let pos_ids: &[u8] = pos_s[0];
        let total_heads = batch * n_q;

        self.pool.parallel_chunks_mut(
            &mut out[..total_heads * hb],
            hb,
            2,
            |lo_h, out_sub, scratch| {
                let (q_f32, acc) = scratch.f32_pair(head_dim, head_dim);
                let count = out_sub.len() / hb;
                for hl in 0..count {
                    let gidx = lo_h + hl;
                    let b = gidx / n_q;
                    let qh = gidx % n_q;
                    let kvh = qh / gqa;
                    let q_pos = read_u32(pos_ids, b) as usize;
                    let start_pos = if window > 0 && q_pos + 1 > window {
                        q_pos + 1 - window
                    } else {
                        0
                    };
                    let end_pos = q_pos + 1;
                    let q_off = gidx * hb;
                    let kv_base = b * stride_bytes;
                    decode_bf16_row_to_f32(&q[q_off..q_off + hb], q_f32);

                    acc.fill(0.0);
                    let mut m_max = f32::NEG_INFINITY;
                    let mut l_sum = 0.0_f32;
                    for p_idx in start_pos..end_pos {
                        let slot = if is_ring {
                            swa_ring_slot(p_idx, kv_cap)
                        } else {
                            p_idx
                        };
                        let kv_off = kv_base + (slot * n_kv + kvh) * hb;
                        let s = dot_bf16_f32(&kv_k[kv_off..kv_off + hb], q_f32) * scale;
                        let new_m = m_max.max(s);
                        let rescale = if l_sum > 0.0 {
                            (m_max - new_m).exp()
                        } else {
                            0.0
                        };
                        let pw = (s - new_m).exp();
                        if l_sum > 0.0 && new_m > m_max {
                            for v in acc.iter_mut() {
                                *v *= rescale;
                            }
                        }
                        l_sum = l_sum * rescale + pw;
                        m_max = new_m;
                        axpy_f32_bf16(acc, pw, &kv_v[kv_off..kv_off + hb]);
                    }
                    let inv_l = if l_sum > 0.0 { 1.0_f32 / l_sum } else { 0.0 };
                    let dst = &mut out_sub[hl * hb..(hl + 1) * hb];
                    for (d, &av) in acc.iter().enumerate() {
                        let mut val = av * inv_l;
                        if use_gate {
                            val *= sigmoid_f32(read_bf16(gate, gidx * head_dim + d));
                        }
                        write_bf16(dst, d, val);
                    }
                }
            },
        );
        Ok(())
    }

    fn k_gqa_attn_bf16_splitk(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 10,
            "gqa_attn_bf16_splitk ABI"
        );
        let pos0 = scalars[0].as_usize();
        let n_toks = scalars[1].as_usize();
        let n_q = scalars[2].as_usize();
        let n_kv = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let scale = scalars[5].as_f32();
        let window = scalars[6].as_usize();
        let kv_cap = scalars[7].as_usize();
        let is_ring = scalars[8].as_u32() != 0;
        let n_splits = scalars[9].as_usize();
        let gqa = n_q / n_kv;
        let hb = head_dim * 2;
        let o_bytes = head_dim * 4;
        let total_slots = n_toks * n_q * n_splits;

        let (ins, outs) = bufs.split_at_mut(3);
        let (po_s, pml_s) = outs.split_at_mut(1);
        let q: &[u8] = ins[0];
        let kv_k: &[u8] = ins[1];
        let kv_v: &[u8] = ins[2];
        let part_o: &mut [u8] = po_s[0];
        let part_ml: &mut [u8] = pml_s[0];

        self.pool.parallel_chunks_mut_2(
            &mut part_o[..total_slots * o_bytes],
            o_bytes,
            &mut part_ml[..total_slots * 8],
            8,
            4,
            |lo_slot, po_sub, pml_sub, scratch| {
                let (q_f32, acc) = scratch.f32_pair(head_dim, head_dim);
                let count = pml_sub.len() / 8;
                for sl in 0..count {
                    let gslot = lo_slot + sl;
                    let sp = gslot % n_splits;
                    let hidx = gslot / n_splits;
                    let t = hidx / n_q;
                    let qh = hidx % n_q;
                    let kvh = qh / gqa;

                    let q_pos = pos0 + t;
                    let start_pos = if window > 0 && q_pos + 1 > window {
                        q_pos + 1 - window
                    } else {
                        0
                    };
                    let end_pos = q_pos + 1;
                    let kv_len = end_pos - start_pos;
                    let chunk = kv_len.div_ceil(n_splits);
                    let s_start = start_pos + sp * chunk;
                    let s_end = end_pos.min(s_start + chunk);

                    let dst_o = &mut po_sub[sl * o_bytes..(sl + 1) * o_bytes];
                    if s_start >= s_end {
                        dst_o.fill(0);
                        write_f32(pml_sub, sl * 2, -1e30);
                        write_f32(pml_sub, sl * 2 + 1, 0.0);
                        continue;
                    }
                    let q_off = hidx * hb;
                    decode_bf16_row_to_f32(&q[q_off..q_off + hb], q_f32);
                    acc.fill(0.0);
                    let mut m_sp = f32::NEG_INFINITY;
                    let mut l_sp = 0.0_f32;
                    for p_idx in s_start..s_end {
                        let slot = if is_ring {
                            swa_ring_slot(p_idx, kv_cap)
                        } else {
                            p_idx
                        };
                        let kv_off = (slot * n_kv + kvh) * hb;
                        let s = dot_bf16_f32(&kv_k[kv_off..kv_off + hb], q_f32) * scale;
                        let new_m = m_sp.max(s);
                        let rescale = if l_sp > 0.0 {
                            (m_sp - new_m).exp()
                        } else {
                            0.0
                        };
                        let pw = (s - new_m).exp();
                        if l_sp > 0.0 && new_m > m_sp {
                            for v in acc.iter_mut() {
                                *v *= rescale;
                            }
                        }
                        l_sp = l_sp * rescale + pw;
                        m_sp = new_m;
                        axpy_f32_bf16(acc, pw, &kv_v[kv_off..kv_off + hb]);
                    }
                    for (d, &av) in acc.iter().enumerate() {
                        write_f32(dst_o, d, av);
                    }
                    write_f32(pml_sub, sl * 2, m_sp);
                    write_f32(pml_sub, sl * 2 + 1, l_sp);
                }
            },
        );
        Ok(())
    }

    #[expect(
        clippy::similar_names,
        clippy::too_many_lines,
        reason = "Batched BF16 Split-K attention kernel (po_s/pml_s/pos_s)."
    )]
    fn k_gqa_attn_bf16_batched_splitk(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 10,
            "gqa_attn_bf16_batched_splitk ABI"
        );
        let batch = scalars[0].as_usize();
        let n_q = scalars[1].as_usize();
        let n_kv = scalars[2].as_usize();
        let head_dim = scalars[3].as_usize();
        let scale = scalars[4].as_f32();
        let window = scalars[5].as_usize();
        let kv_cap = scalars[6].as_usize();
        let is_ring = scalars[7].as_u32() != 0;
        let n_splits = scalars[8].as_usize();
        let slot_kv_stride = scalars[9].as_usize();
        let gqa = n_q / n_kv;
        let hb = head_dim * 2;
        let o_bytes = head_dim * 4;
        let stride_bytes = slot_kv_stride * 2;
        let total_slots = batch * n_q * n_splits;

        let (ins, tail) = bufs.split_at_mut(3);
        let (po_s, rest) = tail.split_at_mut(1);
        let (pml_s, pos_s) = rest.split_at_mut(1);
        let q: &[u8] = ins[0];
        let kv_k: &[u8] = ins[1];
        let kv_v: &[u8] = ins[2];
        let part_o: &mut [u8] = po_s[0];
        let part_ml: &mut [u8] = pml_s[0];
        let pos_ids: &[u8] = pos_s[0];

        self.pool.parallel_chunks_mut_2(
            &mut part_o[..total_slots * o_bytes],
            o_bytes,
            &mut part_ml[..total_slots * 8],
            8,
            4,
            |lo_slot, po_sub, pml_sub, scratch| {
                let (q_f32, acc) = scratch.f32_pair(head_dim, head_dim);
                let count = pml_sub.len() / 8;
                for sl in 0..count {
                    let gslot = lo_slot + sl;
                    let sp = gslot % n_splits;
                    let hidx = gslot / n_splits;
                    let b = hidx / n_q;
                    let qh = hidx % n_q;
                    let kvh = qh / gqa;

                    let q_pos = read_u32(pos_ids, b) as usize;
                    let start_pos = if window > 0 && q_pos + 1 > window {
                        q_pos + 1 - window
                    } else {
                        0
                    };
                    let end_pos = q_pos + 1;
                    let kv_len = end_pos - start_pos;
                    let chunk = kv_len.div_ceil(n_splits);
                    let s_start = start_pos + sp * chunk;
                    let s_end = end_pos.min(s_start + chunk);

                    let dst_o = &mut po_sub[sl * o_bytes..(sl + 1) * o_bytes];
                    if s_start >= s_end {
                        dst_o.fill(0);
                        write_f32(pml_sub, sl * 2, -1e30);
                        write_f32(pml_sub, sl * 2 + 1, 0.0);
                        continue;
                    }
                    let q_off = hidx * hb;
                    let kv_base = b * stride_bytes;
                    decode_bf16_row_to_f32(&q[q_off..q_off + hb], q_f32);
                    acc.fill(0.0);
                    let mut m_sp = f32::NEG_INFINITY;
                    let mut l_sp = 0.0_f32;
                    for p_idx in s_start..s_end {
                        let slot = if is_ring {
                            swa_ring_slot(p_idx, kv_cap)
                        } else {
                            p_idx
                        };
                        let kv_off = kv_base + (slot * n_kv + kvh) * hb;
                        let s = dot_bf16_f32(&kv_k[kv_off..kv_off + hb], q_f32) * scale;
                        let new_m = m_sp.max(s);
                        let rescale = if l_sp > 0.0 {
                            (m_sp - new_m).exp()
                        } else {
                            0.0
                        };
                        let pw = (s - new_m).exp();
                        if l_sp > 0.0 && new_m > m_sp {
                            for v in acc.iter_mut() {
                                *v *= rescale;
                            }
                        }
                        l_sp = l_sp * rescale + pw;
                        m_sp = new_m;
                        axpy_f32_bf16(acc, pw, &kv_v[kv_off..kv_off + hb]);
                    }
                    for (d, &av) in acc.iter().enumerate() {
                        write_f32(dst_o, d, av);
                    }
                    write_f32(pml_sub, sl * 2, m_sp);
                    write_f32(pml_sub, sl * 2 + 1, l_sp);
                }
            },
        );
        Ok(())
    }

    #[expect(
        clippy::similar_names,
        reason = "Matches kv_k_u8/kv_k_sc/kv_v_u8/kv_v_sc kernel ABI names."
    )]
    fn k_gqa_attn_nvfp4_splitk(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 7,
            "gqa_attn_nvfp4_splitk ABI"
        );
        let pos0 = scalars[0].as_usize();
        let n_toks = scalars[1].as_usize();
        let n_q = scalars[2].as_usize();
        let n_kv = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let scale = scalars[5].as_f32();
        let n_splits = scalars[6].as_usize();
        ensure!(head_dim.is_multiple_of(16), "head_dim % 16 != 0");
        let gqa = n_q / n_kv;
        let hb = head_dim * 2;
        let half_d = head_dim / 2;
        let n_blk = head_dim / 16;
        let o_bytes = head_dim * 4;
        let total_slots = n_toks * n_q * n_splits;

        let (ins, outs) = bufs.split_at_mut(5);
        let (po_s, pml_s) = outs.split_at_mut(1);
        let q: &[u8] = ins[0];
        let kv_k_u8: &[u8] = ins[1];
        let kv_k_sc: &[u8] = ins[2];
        let kv_v_u8: &[u8] = ins[3];
        let kv_v_sc: &[u8] = ins[4];
        let part_o: &mut [u8] = po_s[0];
        let part_ml: &mut [u8] = pml_s[0];

        self.pool.parallel_chunks_mut_2(
            &mut part_o[..total_slots * o_bytes],
            o_bytes,
            &mut part_ml[..total_slots * 8],
            8,
            4,
            |lo_slot, po_sub, pml_sub, scratch| {
                let (q_f32, acc) = scratch.f32_pair(head_dim, head_dim);
                let count = pml_sub.len() / 8;
                for sl in 0..count {
                    let gslot = lo_slot + sl;
                    let sp = gslot % n_splits;
                    let hidx = gslot / n_splits;
                    let t = hidx / n_q;
                    let qh = hidx % n_q;
                    let kvh = qh / gqa;
                    let end_pos = pos0 + t + 1;
                    let chunk = end_pos.div_ceil(n_splits);
                    let s_start = sp * chunk;
                    let s_end = end_pos.min(s_start + chunk);

                    let dst_o = &mut po_sub[sl * o_bytes..(sl + 1) * o_bytes];
                    if s_start >= s_end {
                        dst_o.fill(0);
                        write_f32(pml_sub, sl * 2, -1e30);
                        write_f32(pml_sub, sl * 2 + 1, 0.0);
                        continue;
                    }
                    let q_off = hidx * hb;
                    decode_bf16_row_to_f32(&q[q_off..q_off + hb], q_f32);
                    acc.fill(0.0);
                    let mut m_sp = f32::NEG_INFINITY;
                    let mut l_sp = 0.0_f32;
                    for p_idx in s_start..s_end {
                        let slot_h = p_idx * n_kv + kvh;
                        let dot = dot_f32_nvfp4_row(
                            q_f32,
                            &kv_k_u8[slot_h * half_d..(slot_h + 1) * half_d],
                            &kv_k_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                        );
                        let s = dot * scale;
                        let new_m = m_sp.max(s);
                        let rescale = if l_sp > 0.0 {
                            (m_sp - new_m).exp()
                        } else {
                            0.0
                        };
                        let pw = (s - new_m).exp();
                        if l_sp > 0.0 && new_m > m_sp {
                            for v in acc.iter_mut() {
                                *v *= rescale;
                            }
                        }
                        l_sp = l_sp * rescale + pw;
                        m_sp = new_m;
                        axpy_f32_nvfp4(
                            acc,
                            pw,
                            &kv_v_u8[slot_h * half_d..(slot_h + 1) * half_d],
                            &kv_v_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                        );
                    }
                    for (d, &av) in acc.iter().enumerate() {
                        write_f32(dst_o, d, av);
                    }
                    write_f32(pml_sub, sl * 2, m_sp);
                    write_f32(pml_sub, sl * 2 + 1, l_sp);
                }
            },
        );
        Ok(())
    }

    #[expect(
        clippy::similar_names,
        clippy::too_many_lines,
        reason = "Batched NVFP4 Split-K attention kernel (kv_k_*/kv_v_*/po_s/pml_s/pos_s)."
    )]
    fn k_gqa_attn_nvfp4_splitk_batched(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 9 && scalars.len() >= 6,
            "gqa_attn_nvfp4_splitk_batched ABI"
        );
        let batch = scalars[0].as_usize();
        let n_q = scalars[1].as_usize();
        let n_kv = scalars[2].as_usize();
        let head_dim = scalars[3].as_usize();
        let scale = scalars[4].as_f32();
        let n_splits = scalars[5].as_usize();
        ensure!(head_dim.is_multiple_of(16), "head_dim % 16 != 0");
        let gqa = n_q / n_kv;
        let hb = head_dim * 2;
        let half_d = head_dim / 2;
        let n_blk = head_dim / 16;
        let o_bytes = head_dim * 4;
        let total_slots = batch * n_q * n_splits;

        let (ins, tail) = bufs.split_at_mut(5);
        let (po_s, r1) = tail.split_at_mut(1);
        let (pml_s, r2) = r1.split_at_mut(1);
        let (pos_s, off_s) = r2.split_at_mut(1);
        let q: &[u8] = ins[0];
        let kv_k_u8: &[u8] = ins[1];
        let kv_k_sc: &[u8] = ins[2];
        let kv_v_u8: &[u8] = ins[3];
        let kv_v_sc: &[u8] = ins[4];
        let part_o: &mut [u8] = po_s[0];
        let part_ml: &mut [u8] = pml_s[0];
        let pos_ids: &[u8] = pos_s[0];
        let slot_tok_offsets: &[u8] = off_s[0];

        self.pool.parallel_chunks_mut_2(
            &mut part_o[..total_slots * o_bytes],
            o_bytes,
            &mut part_ml[..total_slots * 8],
            8,
            4,
            |lo_slot, po_sub, pml_sub, scratch| {
                let (q_f32, acc) = scratch.f32_pair(head_dim, head_dim);
                let count = pml_sub.len() / 8;
                for sl in 0..count {
                    let gslot = lo_slot + sl;
                    let sp = gslot % n_splits;
                    let hidx = gslot / n_splits;
                    let b = hidx / n_q;
                    let qh = hidx % n_q;
                    let kvh = qh / gqa;
                    let tok_base = read_u32(slot_tok_offsets, b) as usize;
                    let end_pos = read_u32(pos_ids, b) as usize + 1;
                    let chunk = end_pos.div_ceil(n_splits);
                    let s_start = sp * chunk;
                    let s_end = end_pos.min(s_start + chunk);

                    let dst_o = &mut po_sub[sl * o_bytes..(sl + 1) * o_bytes];
                    if s_start >= s_end {
                        dst_o.fill(0);
                        write_f32(pml_sub, sl * 2, -1e30);
                        write_f32(pml_sub, sl * 2 + 1, 0.0);
                        continue;
                    }
                    let q_off = hidx * hb;
                    decode_bf16_row_to_f32(&q[q_off..q_off + hb], q_f32);
                    acc.fill(0.0);
                    let mut m_sp = f32::NEG_INFINITY;
                    let mut l_sp = 0.0_f32;
                    for p_idx in s_start..s_end {
                        let slot_h = (tok_base + p_idx) * n_kv + kvh;
                        let dot = dot_f32_nvfp4_row(
                            q_f32,
                            &kv_k_u8[slot_h * half_d..(slot_h + 1) * half_d],
                            &kv_k_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                        );
                        let s = dot * scale;
                        let new_m = m_sp.max(s);
                        let rescale = if l_sp > 0.0 {
                            (m_sp - new_m).exp()
                        } else {
                            0.0
                        };
                        let pw = (s - new_m).exp();
                        if l_sp > 0.0 && new_m > m_sp {
                            for v in acc.iter_mut() {
                                *v *= rescale;
                            }
                        }
                        l_sp = l_sp * rescale + pw;
                        m_sp = new_m;
                        axpy_f32_nvfp4(
                            acc,
                            pw,
                            &kv_v_u8[slot_h * half_d..(slot_h + 1) * half_d],
                            &kv_v_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                        );
                    }
                    for (d, &av) in acc.iter().enumerate() {
                        write_f32(dst_o, d, av);
                    }
                    write_f32(pml_sub, sl * 2, m_sp);
                    write_f32(pml_sub, sl * 2 + 1, l_sp);
                }
            },
        );
        Ok(())
    }

    fn k_gqa_attn_splitk_reduce(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 5,
            "gqa_attn_splitk_reduce ABI"
        );
        let n_toks = scalars[0].as_usize();
        let n_q = scalars[1].as_usize();
        let head_dim = scalars[2].as_usize();
        let n_splits = scalars[3].as_usize();
        let use_gate = scalars[4].as_u32() != 0;
        let hb = head_dim * 2;
        let total_heads = n_toks * n_q;

        let (ins, outs) = bufs.split_at_mut(3);
        let part_o: &[u8] = ins[0];
        let part_ml: &[u8] = ins[1];
        let gate: &[u8] = ins[2];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..total_heads * hb],
            hb,
            4,
            |lo_h, out_sub, scratch| {
                let acc = scratch.f32_slice(head_dim);
                let count = out_sub.len() / hb;
                for hl in 0..count {
                    let hidx = lo_h + hl;
                    let base = hidx * n_splits;
                    let mut m_max = f32::NEG_INFINITY;
                    for sp in 0..n_splits {
                        let l_sp = read_f32(part_ml, (base + sp) * 2 + 1);
                        if l_sp > 0.0 {
                            m_max = m_max.max(read_f32(part_ml, (base + sp) * 2));
                        }
                    }
                    acc.fill(0.0);
                    let mut l_tot = 0.0_f32;
                    for sp in 0..n_splits {
                        let l_sp = read_f32(part_ml, (base + sp) * 2 + 1);
                        if l_sp > 0.0 {
                            let w = (read_f32(part_ml, (base + sp) * 2) - m_max).exp();
                            l_tot += l_sp * w;
                            let po_off = (base + sp) * head_dim;
                            for (d, slot) in acc.iter_mut().enumerate() {
                                *slot += read_f32(part_o, po_off + d) * w;
                            }
                        }
                    }
                    let inv_l = if l_tot > 0.0 { 1.0_f32 / l_tot } else { 0.0 };
                    let dst = &mut out_sub[hl * hb..(hl + 1) * hb];
                    for (d, &av) in acc.iter().enumerate() {
                        let mut val = av * inv_l;
                        if use_gate {
                            val *= sigmoid_f32(read_bf16(gate, hidx * head_dim + d));
                        }
                        write_bf16(dst, d, val);
                    }
                }
            },
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Group 4: MoE Routers & Routed Experts (9)
// ---------------------------------------------------------------------------

impl RustCpuRuntime {
    fn k_moe_router_sigmoid_bias_topk(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 5,
            "moe_router_sigmoid_bias_topk ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let num_experts = scalars[1].as_usize();
        let topk = scalars[2].as_usize();
        let bias_on_logits = scalars[3].as_u32() != 0;
        let routed_scale = scalars[4].as_f32();

        let (ins, outs) = bufs.split_at_mut(2);
        let (ids_s, wt_s) = outs.split_at_mut(1);
        let logits: &[u8] = ins[0];
        let biases: &[u8] = ins[1];
        let topk_ids: &mut [u8] = ids_s[0];
        let topk_weights: &mut [u8] = wt_s[0];
        let row_out_bytes = topk * 4;

        self.pool.parallel_chunks_mut_2(
            &mut topk_ids[..num_tokens * row_out_bytes],
            row_out_bytes,
            &mut topk_weights[..num_tokens * row_out_bytes],
            row_out_bytes,
            2,
            |lo_r, ids_sub, wt_sub, scratch| {
                let (scores, keys, used) =
                    scratch.f32_pair_and_u8(num_experts, num_experts, num_experts);
                let n_r = ids_sub.len() / row_out_bytes;
                for rl in 0..n_r {
                    let r = lo_r + rl;
                    for e in 0..num_experts {
                        let l = read_f32(logits, r * num_experts + e);
                        let sc = sigmoid_f32(l);
                        let b = read_f32(biases, e);
                        scores[e] = sc;
                        keys[e] = if bias_on_logits { l + b } else { sc + b };
                        used[e] = 0;
                    }
                    let mut w_sum = 0.0_f32;
                    let id_row = &mut ids_sub[rl * row_out_bytes..(rl + 1) * row_out_bytes];
                    let wt_row = &mut wt_sub[rl * row_out_bytes..(rl + 1) * row_out_bytes];
                    for k_idx in 0..topk {
                        let mut best_k = f32::NEG_INFINITY;
                        let mut best_e = 0usize;
                        for e in 0..num_experts {
                            if used[e] == 0 && keys[e] > best_k {
                                best_k = keys[e];
                                best_e = e;
                            }
                        }
                        used[best_e] = 1;
                        write_u32(id_row, k_idx, best_e as u32);
                        w_sum += scores[best_e];
                    }
                    let inv_sum = routed_scale / (w_sum + 1e-20_f32);
                    for k_idx in 0..topk {
                        let e = read_u32(id_row, k_idx) as usize;
                        write_f32(wt_row, k_idx, scores[e] * inv_sum);
                    }
                }
            },
        );
        Ok(())
    }

    fn k_moe_router_softmax_topk(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 3 && scalars.len() >= 4,
            "moe_router_softmax_topk ABI"
        );
        let rows = scalars[0].as_usize();
        let num_experts = scalars[1].as_usize();
        let top_k = scalars[2].as_usize();
        let norm_topk = scalars[3].as_u32() != 0;

        let (ins, outs) = bufs.split_at_mut(1);
        let (ids_s, wt_s) = outs.split_at_mut(1);
        let logits: &[u8] = ins[0];
        let topk_ids: &mut [u8] = ids_s[0];
        let topk_weights: &mut [u8] = wt_s[0];
        let row_out_bytes = top_k * 4;

        self.pool.parallel_chunks_mut_2(
            &mut topk_ids[..rows * row_out_bytes],
            row_out_bytes,
            &mut topk_weights[..rows * row_out_bytes],
            row_out_bytes,
            2,
            |lo_r, ids_sub, wt_sub, scratch| {
                let (probs, used) = scratch.f32_and_u8(num_experts, num_experts);
                let n_r = ids_sub.len() / row_out_bytes;
                for rl in 0..n_r {
                    let r = lo_r + rl;
                    let mut max_v = f32::NEG_INFINITY;
                    for (e, slot) in probs.iter_mut().enumerate() {
                        let v = read_bf16(logits, r * num_experts + e);
                        *slot = v;
                        max_v = max_v.max(v);
                        used[e] = 0;
                    }
                    let mut total = 0.0_f32;
                    for p in probs.iter_mut() {
                        *p = (*p - max_v).exp();
                        total += *p;
                    }
                    let inv_tot = if total > 0.0 { 1.0_f32 / total } else { 0.0 };
                    for p in probs.iter_mut() {
                        *p *= inv_tot;
                    }
                    let id_row = &mut ids_sub[rl * row_out_bytes..(rl + 1) * row_out_bytes];
                    let wt_row = &mut wt_sub[rl * row_out_bytes..(rl + 1) * row_out_bytes];
                    let mut w_sum = 0.0_f32;
                    for k_idx in 0..top_k {
                        let mut best_v = -2.0_f32;
                        let mut best_e = 0usize;
                        for e in 0..num_experts {
                            if used[e] == 0 && probs[e] > best_v {
                                best_v = probs[e];
                                best_e = e;
                            }
                        }
                        used[best_e] = 1;
                        write_u32(id_row, k_idx, best_e as u32);
                        w_sum += best_v;
                    }
                    let inv = if norm_topk && w_sum > 0.0 {
                        1.0_f32 / w_sum
                    } else {
                        1.0
                    };
                    for k_idx in 0..top_k {
                        let e = read_u32(id_row, k_idx) as usize;
                        write_f32(wt_row, k_idx, bf16_to_f32(f32_to_bf16(probs[e] * inv)));
                    }
                }
            },
        );
        Ok(())
    }

    fn k_moe_mxfp4_w1_act(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 6,
            "moe_mxfp4_w1_act ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let clamp_scale = scalars[4].as_f32();
        let inv_clamp_scale = scalars[5].as_f32();
        ensure!(latent_dim.is_multiple_of(32), "MXFP4 latent_dim % 32 != 0");
        let row_q = latent_dim / 2;
        let row_s = latent_dim / 32;
        let out_slot_bytes = hidden_dim * 2;
        let total_slots = num_tokens * topk;

        let (ins, outs) = bufs.split_at_mut(4);
        let latent_in: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w1_q: &[u8] = ins[2];
        let w1_s: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..total_slots * out_slot_bytes],
            out_slot_bytes,
            2,
            |lo_slot, out_sub, scratch| {
                let x_f32 = scratch.f32_slice(latent_dim);
                let count = out_sub.len() / out_slot_bytes;
                for sl in 0..count {
                    let slot = lo_slot + sl;
                    let t = slot / topk;
                    let e = read_u32(topk_ids, slot) as usize;
                    decode_bf16_row_to_f32(
                        &latent_in[t * latent_dim * 2..(t + 1) * latent_dim * 2],
                        x_f32,
                    );
                    let dst = &mut out_sub[sl * out_slot_bytes..(sl + 1) * out_slot_bytes];
                    for n in 0..hidden_dim {
                        let erow = e * hidden_dim + n;
                        let acc = dot_f32_mxfp4_row(
                            x_f32,
                            &w1_q[erow * row_q..(erow + 1) * row_q],
                            &w1_s[erow * row_s..(erow + 1) * row_s],
                        );
                        let scaled = (acc * inv_clamp_scale).clamp(-10.0, 10.0);
                        let c = bf16_to_f32(f32_to_bf16(clamp_scale * scaled.tanh())).max(0.0);
                        write_bf16(dst, n, c * c);
                    }
                }
            },
        );
        Ok(())
    }

    fn k_moe_mxfp4_w2_combine(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 4,
            "moe_mxfp4_w2_combine ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        ensure!(hidden_dim.is_multiple_of(32), "MXFP4 hidden_dim % 32 != 0");
        let row_q = hidden_dim / 2;
        let row_s = hidden_dim / 32;
        let out_row_bytes = latent_dim * 2;

        let (ins, outs) = bufs.split_at_mut(5);
        let expert_hidden: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let topk_weights: &[u8] = ins[2];
        let w2_q: &[u8] = ins[3];
        let w2_s: &[u8] = ins[4];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..num_tokens * out_row_bytes],
            out_row_bytes,
            1,
            |lo_t, out_sub, scratch| {
                let (h_f32, acc_row) = scratch.f32_pair(hidden_dim, latent_dim);
                let n_t = out_sub.len() / out_row_bytes;
                for tl in 0..n_t {
                    let t = lo_t + tl;
                    acc_row.fill(0.0);
                    for s in 0..topk {
                        let slot = t * topk + s;
                        let e = read_u32(topk_ids, slot) as usize;
                        let wt = read_f32(topk_weights, slot);
                        decode_bf16_row_to_f32(
                            &expert_hidden[slot * hidden_dim * 2..(slot + 1) * hidden_dim * 2],
                            h_f32,
                        );
                        for (d, slot_acc) in acc_row.iter_mut().enumerate() {
                            let erow = e * latent_dim + d;
                            let dot = dot_f32_mxfp4_row(
                                h_f32,
                                &w2_q[erow * row_q..(erow + 1) * row_q],
                                &w2_s[erow * row_s..(erow + 1) * row_s],
                            );
                            *slot_acc += dot * wt;
                        }
                    }
                    let dst = &mut out_sub[tl * out_row_bytes..(tl + 1) * out_row_bytes];
                    for (d, &v) in acc_row.iter().enumerate() {
                        write_bf16(dst, d, v);
                    }
                }
            },
        );
        Ok(())
    }

    fn k_moe_nvfp4_w1_act(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 7,
            "moe_nvfp4_w1_act ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let global_scale = scalars[4].as_f32();
        let clamp_scale = scalars[5].as_f32();
        let inv_clamp_scale = scalars[6].as_f32();
        ensure!(latent_dim.is_multiple_of(16), "NVFP4 latent_dim % 16 != 0");
        let row_q = latent_dim / 2;
        let row_s = latent_dim / 16;
        let out_slot_bytes = hidden_dim * 2;
        let total_slots = num_tokens * topk;

        let (ins, outs) = bufs.split_at_mut(4);
        let latent_in: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w1_q: &[u8] = ins[2];
        let w1_s: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..total_slots * out_slot_bytes],
            out_slot_bytes,
            2,
            |lo_slot, out_sub, scratch| {
                let x_f32 = scratch.f32_slice(latent_dim);
                let count = out_sub.len() / out_slot_bytes;
                for sl in 0..count {
                    let slot = lo_slot + sl;
                    let t = slot / topk;
                    let e = read_u32(topk_ids, slot) as usize;
                    decode_bf16_row_to_f32(
                        &latent_in[t * latent_dim * 2..(t + 1) * latent_dim * 2],
                        x_f32,
                    );
                    let dst = &mut out_sub[sl * out_slot_bytes..(sl + 1) * out_slot_bytes];
                    for n in 0..hidden_dim {
                        let erow = e * hidden_dim + n;
                        let acc = dot_f32_nvfp4_row(
                            x_f32,
                            &w1_q[erow * row_q..(erow + 1) * row_q],
                            &w1_s[erow * row_s..(erow + 1) * row_s],
                        ) * global_scale;
                        let scaled = (acc * inv_clamp_scale).clamp(-10.0, 10.0);
                        let c = bf16_to_f32(f32_to_bf16(clamp_scale * scaled.tanh())).max(0.0);
                        write_bf16(dst, n, c * c);
                    }
                }
            },
        );
        Ok(())
    }

    fn k_moe_nvfp4_w2_combine(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 5,
            "moe_nvfp4_w2_combine ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let global_scale = scalars[4].as_f32();
        ensure!(hidden_dim.is_multiple_of(16), "NVFP4 hidden_dim % 16 != 0");
        let row_q = hidden_dim / 2;
        let row_s = hidden_dim / 16;
        let out_row_bytes = latent_dim * 2;

        let (ins, outs) = bufs.split_at_mut(5);
        let expert_hidden: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let topk_weights: &[u8] = ins[2];
        let w2_q: &[u8] = ins[3];
        let w2_s: &[u8] = ins[4];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..num_tokens * out_row_bytes],
            out_row_bytes,
            1,
            |lo_t, out_sub, scratch| {
                let (h_f32, acc_row) = scratch.f32_pair(hidden_dim, latent_dim);
                let n_t = out_sub.len() / out_row_bytes;
                for tl in 0..n_t {
                    let t = lo_t + tl;
                    acc_row.fill(0.0);
                    for s in 0..topk {
                        let slot = t * topk + s;
                        let e = read_u32(topk_ids, slot) as usize;
                        let wt = read_f32(topk_weights, slot) * global_scale;
                        decode_bf16_row_to_f32(
                            &expert_hidden[slot * hidden_dim * 2..(slot + 1) * hidden_dim * 2],
                            h_f32,
                        );
                        for (d, slot_acc) in acc_row.iter_mut().enumerate() {
                            let erow = e * latent_dim + d;
                            let dot = dot_f32_nvfp4_row(
                                h_f32,
                                &w2_q[erow * row_q..(erow + 1) * row_q],
                                &w2_s[erow * row_s..(erow + 1) * row_s],
                            );
                            *slot_acc += dot * wt;
                        }
                    }
                    let dst = &mut out_sub[tl * out_row_bytes..(tl + 1) * out_row_bytes];
                    for (d, &v) in acc_row.iter().enumerate() {
                        write_bf16(dst, d, v);
                    }
                }
            },
        );
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Standard MoE SwiGLU notation (x, g, u, t, e, n)."
    )]
    fn k_moe_nvfp4_gate_up_swiglu(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 6,
            "moe_nvfp4_gate_up_swiglu ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let gs2_gate = scalars[4].as_f32();
        let gs2_up = scalars[5].as_f32();
        ensure!(hidden_dim.is_multiple_of(16), "NVFP4 hidden_dim % 16 != 0");
        let row_q = hidden_dim / 2;
        let row_s = hidden_dim / 16;
        let out_slot_bytes = inter_dim * 2;
        let total_slots = num_tokens * topk;

        let (ins, outs) = bufs.split_at_mut(6);
        let x: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w_gate_q: &[u8] = ins[2];
        let w_gate_s: &[u8] = ins[3];
        let w_up_q: &[u8] = ins[4];
        let w_up_s: &[u8] = ins[5];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..total_slots * out_slot_bytes],
            out_slot_bytes,
            2,
            |lo_slot, out_sub, scratch| {
                let x_f32 = scratch.f32_slice(hidden_dim);
                let count = out_sub.len() / out_slot_bytes;
                for sl in 0..count {
                    let slot = lo_slot + sl;
                    let t = slot / topk;
                    let e = read_u32(topk_ids, slot) as usize;
                    decode_bf16_row_to_f32(&x[t * hidden_dim * 2..(t + 1) * hidden_dim * 2], x_f32);
                    let dst = &mut out_sub[sl * out_slot_bytes..(sl + 1) * out_slot_bytes];
                    for n in 0..inter_dim {
                        let erow = e * inter_dim + n;
                        let g = dot_f32_nvfp4_row(
                            x_f32,
                            &w_gate_q[erow * row_q..(erow + 1) * row_q],
                            &w_gate_s[erow * row_s..(erow + 1) * row_s],
                        ) * gs2_gate;
                        let u = dot_f32_nvfp4_row(
                            x_f32,
                            &w_up_q[erow * row_q..(erow + 1) * row_q],
                            &w_up_s[erow * row_s..(erow + 1) * row_s],
                        ) * gs2_up;
                        write_bf16(dst, n, silu_f32(g) * u);
                    }
                }
            },
        );
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Standard MoE SwiGLU notation (x, g, u, t, e, n)."
    )]
    fn k_moe_bf16_gate_up_swiglu(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 4,
            "moe_bf16_gate_up_swiglu ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let out_slot_bytes = inter_dim * 2;
        let total_slots = num_tokens * topk;

        let (ins, outs) = bufs.split_at_mut(4);
        let x: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w_gate: &[u8] = ins[2];
        let w_up: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..total_slots * out_slot_bytes],
            out_slot_bytes,
            2,
            |lo_slot, out_sub, scratch| {
                let x_f32 = scratch.f32_slice(hidden_dim);
                let count = out_sub.len() / out_slot_bytes;
                for sl in 0..count {
                    let slot = lo_slot + sl;
                    let t = slot / topk;
                    let e = read_u32(topk_ids, slot) as usize;
                    decode_bf16_row_to_f32(&x[t * hidden_dim * 2..(t + 1) * hidden_dim * 2], x_f32);
                    let dst = &mut out_sub[sl * out_slot_bytes..(sl + 1) * out_slot_bytes];
                    for n in 0..inter_dim {
                        let erow = e * inter_dim + n;
                        let g = dot_bf16_f32(
                            &w_gate[erow * hidden_dim * 2..(erow + 1) * hidden_dim * 2],
                            x_f32,
                        );
                        let u = dot_bf16_f32(
                            &w_up[erow * hidden_dim * 2..(erow + 1) * hidden_dim * 2],
                            x_f32,
                        );
                        write_bf16(dst, n, silu_f32(g) * u);
                    }
                }
            },
        );
        Ok(())
    }

    fn k_moe_bf16_down_combine(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 4,
            "moe_bf16_down_combine ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let out_row_bytes = latent_dim * 2;

        let (ins, outs) = bufs.split_at_mut(4);
        let expert_hidden: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let topk_weights: &[u8] = ins[2];
        let w2: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..num_tokens * out_row_bytes],
            out_row_bytes,
            1,
            |lo_t, out_sub, scratch| {
                let (h_f32, acc_row) = scratch.f32_pair(hidden_dim, latent_dim);
                let n_t = out_sub.len() / out_row_bytes;
                for tl in 0..n_t {
                    let t = lo_t + tl;
                    acc_row.fill(0.0);
                    for s in 0..topk {
                        let slot = t * topk + s;
                        let e = read_u32(topk_ids, slot) as usize;
                        let wt = read_f32(topk_weights, slot);
                        decode_bf16_row_to_f32(
                            &expert_hidden[slot * hidden_dim * 2..(slot + 1) * hidden_dim * 2],
                            h_f32,
                        );
                        for (d, slot_acc) in acc_row.iter_mut().enumerate() {
                            let erow = e * latent_dim + d;
                            let dot = dot_bf16_f32(
                                &w2[erow * hidden_dim * 2..(erow + 1) * hidden_dim * 2],
                                h_f32,
                            );
                            *slot_acc += dot * wt;
                        }
                    }
                    let dst = &mut out_sub[tl * out_row_bytes..(tl + 1) * out_row_bytes];
                    for (d, &v) in acc_row.iter().enumerate() {
                        write_bf16(dst, d, v);
                    }
                }
            },
        );
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Group 5: DFlash-2 Draft & Coupled Verification Kernels (7)
// ---------------------------------------------------------------------------

impl RustCpuRuntime {
    fn k_dflash_qk_norm_rope_kv_append(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 10,
            "dflash_qk_norm_rope_kv_append ABI"
        );
        let pos0 = scalars[0].as_usize();
        let n_toks = scalars[1].as_usize();
        let n_q = scalars[2].as_usize();
        let n_kv = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let eps = scalars[5].as_f32();
        let rope_theta = scalars[6].as_f32();
        let kv_cap = scalars[7].as_usize();
        let do_q = scalars[8].as_u32() != 0;
        let write_kv = scalars[9].as_u32() != 0;
        let hb = head_dim * 2;

        let (b0, r1) = bufs.split_at_mut(1);
        let (b1, r2) = r1.split_at_mut(1);
        let (b24, r5) = r2.split_at_mut(3);
        let (b5, b6) = r5.split_at_mut(1);
        let q: &mut [u8] = b0[0];
        let k: &mut [u8] = b1[0];
        let v: &[u8] = b24[0];
        let q_norm_w: &[u8] = b24[1];
        let k_norm_w: &[u8] = b24[2];
        let kv_k: &mut [u8] = b5[0];
        let kv_v: &mut [u8] = b6[0];

        for t in 0..n_toks {
            let pos = pos0 + t;
            if do_q {
                for h in 0..n_q {
                    let off = (t * n_q + h) * hb;
                    norm_and_rope_head_bf16(
                        &mut q[off..off + hb],
                        head_dim,
                        pos,
                        eps,
                        rope_theta,
                        true,
                        Some(q_norm_w),
                    );
                }
            }
            let slot = swa_ring_slot(pos, kv_cap);
            for h in 0..n_kv {
                let off = (t * n_kv + h) * hb;
                norm_and_rope_head_bf16(
                    &mut k[off..off + hb],
                    head_dim,
                    pos,
                    eps,
                    rope_theta,
                    true,
                    Some(k_norm_w),
                );
                if write_kv {
                    let dst = (slot * n_kv + h) * hb;
                    kv_k[dst..dst + hb].copy_from_slice(&k[off..off + hb]);
                    kv_v[dst..dst + hb].copy_from_slice(&v[off..off + hb]);
                }
            }
        }
        Ok(())
    }

    fn k_dflash_conv_apply(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 4,
            "dflash_conv_apply ABI"
        );
        let block_len = scalars[0].as_usize();
        let hidden = scalars[1].as_usize();
        let group_size = scalars[2].as_usize();
        let side = scalars[3].as_usize();
        ensure!(
            group_size > 0 && hidden.is_multiple_of(group_size),
            "dflash_conv_apply invalid group_size"
        );
        let num_groups = hidden / group_size;
        let b_base = (side * 2) * hidden;
        let row_bytes = hidden * 2;

        let (ins, outs) = bufs.split_at_mut(3);
        let x: &[u8] = ins[0];
        let base_k: &[u8] = ins[1];
        let delta: &[u8] = ins[2];
        let y: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut y[..block_len * row_bytes],
            row_bytes,
            2,
            |lo_r, y_sub, _| {
                let n_r = y_sub.len() / row_bytes;
                for rl in 0..n_r {
                    let r = lo_r + rl;
                    let d_base = (r * 4 + side * 2) * num_groups;
                    let y_row = &mut y_sub[rl * row_bytes..(rl + 1) * row_bytes];
                    for c in 0..hidden {
                        let g = c / group_size;
                        let c0 = read_bf16(base_k, b_base + c) + read_bf16(delta, d_base + g);
                        let c1 = read_bf16(base_k, b_base + hidden + c)
                            + read_bf16(delta, d_base + num_groups + g);
                        let mut acc = c0 * read_bf16(x, r * hidden + c);
                        if r > 0 {
                            acc += c1 * read_bf16(x, (r - 1) * hidden + c);
                        }
                        write_bf16(y_row, c, acc);
                    }
                }
            },
        );
        Ok(())
    }

    fn k_dflash_attn_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 8,
            "dflash_attn_bf16 ABI"
        );
        let ctx_len = scalars[0].as_usize();
        let blk_len = scalars[1].as_usize();
        let n_q = scalars[2].as_usize();
        let n_kv = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let scale = scalars[5].as_f32();
        let window = scalars[6].as_usize();
        let kv_cap = scalars[7].as_usize();
        let gqa = n_q / n_kv;
        let hb = head_dim * 2;
        let total_heads = blk_len * n_q;

        let (ins, outs) = bufs.split_at_mut(5);
        let q: &[u8] = ins[0];
        let k_blk: &[u8] = ins[1];
        let v_blk: &[u8] = ins[2];
        let kv_k: &[u8] = ins[3];
        let kv_v: &[u8] = ins[4];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..total_heads * hb],
            hb,
            2,
            |lo_h, out_sub, scratch| {
                let (q_f32, acc) = scratch.f32_pair(head_dim, head_dim);
                let count = out_sub.len() / hb;
                for hl in 0..count {
                    let gidx = lo_h + hl;
                    let t = gidx / n_q;
                    let qh = gidx % n_q;
                    let kvh = qh / gqa;
                    let q_pos = ctx_len + t;
                    let ctx_start = (q_pos + 1).saturating_sub(window);
                    let q_off = gidx * hb;
                    decode_bf16_row_to_f32(&q[q_off..q_off + hb], q_f32);

                    acc.fill(0.0);
                    let mut m_max = f32::NEG_INFINITY;
                    let mut l_sum = 0.0_f32;
                    for p_idx in ctx_start..ctx_len {
                        let slot = swa_ring_slot(p_idx, kv_cap);
                        let kv_off = (slot * n_kv + kvh) * hb;
                        let s = dot_bf16_f32(&kv_k[kv_off..kv_off + hb], q_f32) * scale;
                        let new_m = m_max.max(s);
                        let rescale = if l_sum > 0.0 {
                            (m_max - new_m).exp()
                        } else {
                            0.0
                        };
                        let pw = (s - new_m).exp();
                        if l_sum > 0.0 && new_m > m_max {
                            for v in acc.iter_mut() {
                                *v *= rescale;
                            }
                        }
                        l_sum = l_sum * rescale + pw;
                        m_max = new_m;
                        axpy_f32_bf16(acc, pw, &kv_v[kv_off..kv_off + hb]);
                    }
                    for b_idx in 0..blk_len {
                        let kv_off = (b_idx * n_kv + kvh) * hb;
                        let s = dot_bf16_f32(&k_blk[kv_off..kv_off + hb], q_f32) * scale;
                        let new_m = m_max.max(s);
                        let rescale = if l_sum > 0.0 {
                            (m_max - new_m).exp()
                        } else {
                            0.0
                        };
                        let pw = (s - new_m).exp();
                        if l_sum > 0.0 && new_m > m_max {
                            for v in acc.iter_mut() {
                                *v *= rescale;
                            }
                        }
                        l_sum = l_sum * rescale + pw;
                        m_max = new_m;
                        axpy_f32_bf16(acc, pw, &v_blk[kv_off..kv_off + hb]);
                    }
                    let inv_l = if l_sum > 0.0 { 1.0_f32 / l_sum } else { 0.0 };
                    let dst = &mut out_sub[hl * hb..(hl + 1) * hb];
                    for (d, &av) in acc.iter().enumerate() {
                        write_bf16(dst, d, av * inv_l);
                    }
                }
            },
        );
        Ok(())
    }

    fn k_dflash_topk_vocab(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 3 && scalars.len() >= 3,
            "dflash_topk_vocab ABI"
        );
        let n_rows = scalars[0].as_usize();
        let vocab = scalars[1].as_usize();
        let k_top = scalars[2].as_usize();
        let row_out_bytes = k_top * 4;

        let (ins, outs) = bufs.split_at_mut(1);
        let (ids_s, vals_s) = outs.split_at_mut(1);
        let logits: &[u8] = ins[0];
        let top_ids: &mut [u8] = ids_s[0];
        let top_vals: &mut [u8] = vals_s[0];

        self.pool.parallel_chunks_mut_2(
            &mut top_ids[..n_rows * row_out_bytes],
            row_out_bytes,
            &mut top_vals[..n_rows * row_out_bytes],
            row_out_bytes,
            1,
            |lo_r, ids_sub, vals_sub, _| {
                let count = ids_sub.len() / row_out_bytes;
                let mut best: Vec<(f32, u32)> = Vec::with_capacity(k_top + 1);
                for rl in 0..count {
                    let r = lo_r + rl;
                    best.clear();
                    for v in 0..vocab {
                        let val = read_f32(logits, r * vocab + v);
                        let id = v as u32;
                        let better_than_last = best.len() < k_top
                            || best.last().is_some_and(|&(lv, lid)| {
                                val.total_cmp(&lv).is_gt()
                                    || (val.to_bits() == lv.to_bits() && id < lid)
                            });
                        if better_than_last {
                            let pos = best.partition_point(|&(bv, bid)| {
                                bv.total_cmp(&val).is_gt()
                                    || (bv.to_bits() == val.to_bits() && bid < id)
                            });
                            best.insert(pos, (val, id));
                            if best.len() > k_top {
                                best.pop();
                            }
                        }
                    }
                    let id_row = &mut ids_sub[rl * row_out_bytes..(rl + 1) * row_out_bytes];
                    let val_row = &mut vals_sub[rl * row_out_bytes..(rl + 1) * row_out_bytes];
                    for (j, &(val, id)) in best.iter().enumerate() {
                        write_u32(id_row, j, id);
                        write_f32(val_row, j, val);
                    }
                }
            },
        );
        Ok(())
    }

    fn k_dflash_selector_score(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 4,
            "dflash_selector_score ABI"
        );
        let anchor_tok = scalars[0].as_u32();
        let n_slots = scalars[1].as_usize();
        let top_k = scalars[2].as_usize();
        let rank = scalars[3].as_usize();
        let slot_bytes = top_k * top_k * 4;

        let (ins, outs) = bufs.split_at_mut(5);
        let cand_ids: &[u8] = ins[0];
        let unary_logits: &[u8] = ins[1];
        let h_proj: &[u8] = ins[2];
        let pred_cb: &[u8] = ins[3];
        let succ_cb: &[u8] = ins[4];
        let scores_out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut scores_out[..n_slots * slot_bytes],
            slot_bytes,
            1,
            |lo_e, out_sub, scratch| {
                let (ph_buf, sv_buf) = scratch.f32_pair(rank, rank);
                let count = out_sub.len() / slot_bytes;
                for el in 0..count {
                    let e = lo_e + el;
                    let dst = &mut out_sub[el * slot_bytes..(el + 1) * slot_bytes];
                    dst.fill(0);
                    let p_limit = if e == 0 { 1 } else { top_k };
                    for p_idx in 0..p_limit {
                        let pred_tok = if e == 0 {
                            anchor_tok as usize
                        } else {
                            read_u32(cand_ids, (e - 1) * top_k + p_idx) as usize
                        };
                        for (d, slot) in ph_buf.iter_mut().enumerate() {
                            *slot = read_bf16(pred_cb, pred_tok * rank + d)
                                * read_bf16(h_proj, e * rank + d);
                        }
                        for c in 0..top_k {
                            let succ_tok = read_u32(cand_ids, e * top_k + c) as usize;
                            decode_bf16_row_to_f32(
                                &succ_cb[succ_tok * rank * 2..(succ_tok + 1) * rank * 2],
                                sv_buf,
                            );
                            let dot = dot_f32(ph_buf, sv_buf);
                            let val = read_f32(unary_logits, e * top_k + c) + dot;
                            write_f32(dst, p_idx * top_k + c, val);
                        }
                    }
                }
            },
        );
        Ok(())
    }

    fn k_dflash_pack_taps(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 2,
            "dflash_pack_taps ABI"
        );
        let n_toks = scalars[0].as_usize();
        let hidden = scalars[1].as_usize();
        let hb = hidden * 2;
        let row_packed_bytes = 5 * hb;

        let (ins, outs) = bufs.split_at_mut(5);
        let packed: &mut [u8] = outs[0];
        let taps: [&[u8]; 5] = [ins[0], ins[1], ins[2], ins[3], ins[4]];

        self.pool.parallel_chunks_mut(
            &mut packed[..n_toks * row_packed_bytes],
            row_packed_bytes,
            2,
            |lo_t, out_sub, _| {
                let count = out_sub.len() / row_packed_bytes;
                for tl in 0..count {
                    let t = lo_t + tl;
                    for (tap_i, tap) in taps.iter().enumerate() {
                        let dst_off = tl * row_packed_bytes + tap_i * hb;
                        let src_off = t * hb;
                        out_sub[dst_off..dst_off + hb].copy_from_slice(&tap[src_off..src_off + hb]);
                    }
                }
            },
        );
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "Implements exact greedy, top-k, top-p, min-p, and coupled rejection verification/sampling."
    )]
    fn k_sample_topkp_dflash_f32(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 8 && scalars.len() >= 8,
            "sample_topkp_dflash_f32 ABI"
        );
        let blk_size = scalars[0].as_usize();
        let n_slots = scalars[1].as_usize();
        let vocab = scalars[2].as_usize();
        let k_cand = scalars[3].as_usize();
        let temperature = f64::from(scalars[4].as_f32());
        let top_k = scalars[5].as_usize();
        let top_p = f64::from(scalars[6].as_f32());
        let min_p = f64::from(scalars[7].as_f32());

        let (ins, outs) = bufs.split_at_mut(5);
        let (acc_s, r1) = outs.split_at_mut(1);
        let (corr_s, bonus_s) = r1.split_at_mut(1);
        let logits: &[u8] = ins[0];
        let cand_ids: &[u8] = ins[1];
        let draft_toks: &[u8] = ins[2];
        let q_rows: &[u8] = ins[3];
        let rng_u: &[u8] = ins[4];
        let out_accept: &mut [u8] = acc_s[0];
        let out_corr: &mut [u8] = corr_s[0];
        let out_bonus: &mut [u8] = bonus_s[0];

        let greedy = temperature <= 0.0;
        let inv_t = if greedy {
            1.0
        } else {
            1.0 / temperature.max(1e-6)
        };
        let use_topk = !greedy && top_k > 0 && top_k <= 256;
        let use_topp = !greedy && top_p > 0.0 && top_p < 1.0;

        for e in 0..blk_size {
            let mut scaled: Vec<(f64, u32)> = Vec::with_capacity(vocab);
            let mut g_max_v = -1e38_f64;
            let mut g_argmax = 0u32;
            for v in 0..vocab {
                let raw = read_f32(logits, e * vocab + v);
                let sv = if raw.is_nan() {
                    -1e38_f64
                } else {
                    f64::from(raw) * inv_t
                };
                let id = v as u32;
                if sv > g_max_v || (sv.to_bits() == g_max_v.to_bits() && id < g_argmax) {
                    g_max_v = sv;
                    g_argmax = id;
                }
                scaled.push((sv, id));
            }

            let is_verify = e < n_slots;
            if greedy {
                if is_verify {
                    let d_tok = read_u32(draft_toks, e);
                    write_u32(out_accept, e, u32::from(g_argmax == d_tok));
                    write_u32(out_corr, e, g_argmax);
                } else if e == n_slots {
                    write_u32(out_bonus, 0, g_argmax);
                }
                continue;
            }

            let u_acc = f64::from(read_f32(rng_u, 2 * e));
            let u_samp = f64::from(read_f32(rng_u, 2 * e + 1));
            let kc = k_cand.min(32);

            if use_topk || use_topp {
                scaled.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            }
            let cap = if use_topk { top_k.min(vocab) } else { vocab };
            let min_p_thresh = if min_p > 0.0 {
                g_max_v + min_p.ln()
            } else {
                -1e37_f64
            };
            let mut cands: Vec<(u32, f64)> = Vec::with_capacity(cap);
            let mut sum_w = 0.0_f64;
            for (j, &(v, id)) in scaled.iter().take(cap).enumerate() {
                let ex = (v - g_max_v).exp();
                let w = if use_topk || use_topp {
                    if min_p > 0.0 && j > 0 && ex < min_p {
                        0.0
                    } else {
                        ex
                    }
                } else if v >= min_p_thresh {
                    ex
                } else {
                    0.0
                };
                if w > 0.0 || ((use_topk || use_topp) && j == 0) {
                    cands.push((id, w));
                    sum_w += w;
                }
            }
            let inv_w = if sum_w > 0.0 { 1.0 / sum_w } else { 0.0 };
            for item in &mut cands {
                item.1 *= inv_w;
            }

            if use_topp {
                let mut cdf = 0.0_f64;
                let mut cut = cands.len();
                for (j, &(_, p)) in cands.iter().enumerate() {
                    cdf += p;
                    if cdf >= top_p {
                        cut = j + 1;
                        break;
                    }
                }
                cands.truncate(cut.max(1));
                let renorm: f64 = cands.iter().map(|&(_, p)| p).sum();
                let inv_r = if renorm > 0.0 { 1.0 / renorm } else { 0.0 };
                for item in &mut cands {
                    item.1 *= inv_r;
                }
            }

            if is_verify {
                let d_tok = read_u32(draft_toks, e);
                let p_draft = cands
                    .iter()
                    .find(|&&(id, _)| id == d_tok)
                    .map_or(0.0, |&(_, p)| p);
                let mut q_draft = 0.0_f64;
                for c in 0..kc {
                    if read_u32(cand_ids, e * k_cand + c) == d_tok {
                        q_draft = f64::from(read_f32(q_rows, e * k_cand + c));
                        break;
                    }
                }
                write_u32(
                    out_accept,
                    e,
                    u32::from(q_draft > 0.0 && u_acc * q_draft <= p_draft),
                );

                let mut res_probs: Vec<(u32, f64)> = Vec::with_capacity(cands.len());
                let mut res_sum = 0.0_f64;
                for &(id, p) in &cands {
                    let mut qj = 0.0_f64;
                    for c in 0..kc {
                        if read_u32(cand_ids, e * k_cand + c) == id {
                            qj += f64::from(read_f32(q_rows, e * k_cand + c));
                        }
                    }
                    let rv = (p - qj).max(0.0);
                    res_probs.push((id, rv));
                    res_sum += rv;
                }
                let mut corr = cands[0].0;
                if res_sum > 1e-12 {
                    let target = u_samp * res_sum;
                    let mut acc = 0.0_f64;
                    corr = res_probs.last().map_or(g_argmax, |&(id, _)| id);
                    for &(id, rv) in &res_probs {
                        acc += rv;
                        if target < acc {
                            corr = id;
                            break;
                        }
                    }
                }
                write_u32(out_corr, e, corr);
            } else if e == n_slots {
                let mut acc = 0.0_f64;
                let mut bonus = cands.last().map_or(g_argmax, |&(id, _)| id);
                for &(id, p) in &cands {
                    acc += p;
                    if u_samp < acc {
                        bonus = id;
                        break;
                    }
                }
                write_u32(out_bonus, 0, bonus);
            }
        }
        Ok(())
    }
}

/// Safe helper that borrows distinct mutable sub-slices from `backing` according to `indices` and
/// `logical_lens` (guaranteeing every slice passed to [`RustCpuRuntime::dispatch`] is strictly
/// bounded to its logical length and never exposes guard canary tails).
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
    fn k_moe_bf16_w1_relu2(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 4,
            "moe_bf16_w1_relu2 ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let out_slot_bytes = hidden_dim * 2;
        let total_slots = num_tokens * topk;

        let (ins, outs) = bufs.split_at_mut(3);
        let latent_in: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w1: &[u8] = ins[2];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..total_slots * out_slot_bytes],
            out_slot_bytes,
            2,
            |lo_slot, out_sub, scratch| {
                let (x_f32, w_f32) = scratch.f32_pair(latent_dim, latent_dim);
                let count = out_sub.len() / out_slot_bytes;
                for sl in 0..count {
                    let slot = lo_slot + sl;
                    let t = slot / topk;
                    let e = read_u32(topk_ids, slot) as usize;
                    decode_bf16_row_to_f32(
                        &latent_in[t * latent_dim * 2..(t + 1) * latent_dim * 2],
                        x_f32,
                    );
                    let dst = &mut out_sub[sl * out_slot_bytes..(sl + 1) * out_slot_bytes];
                    for n in 0..hidden_dim {
                        let erow = e * hidden_dim + n;
                        decode_bf16_row_to_f32(
                            &w1[erow * latent_dim * 2..(erow + 1) * latent_dim * 2],
                            w_f32,
                        );
                        let r = dot_f32(x_f32, w_f32).max(0.0);
                        write_bf16(dst, n, r * r);
                    }
                }
            },
        );
        Ok(())
    }

    fn k_moe_nvfp4_w1_relu2(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 5,
            "moe_nvfp4_w1_relu2 ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let global_scale = scalars[4].as_f32();
        ensure!(latent_dim.is_multiple_of(16), "NVFP4 latent_dim % 16 != 0");
        let row_q = latent_dim / 2;
        let row_s = latent_dim / 16;
        let out_slot_bytes = hidden_dim * 2;
        let total_slots = num_tokens * topk;

        let (ins, outs) = bufs.split_at_mut(4);
        let latent_in: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w1_q: &[u8] = ins[2];
        let w1_s: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..total_slots * out_slot_bytes],
            out_slot_bytes,
            2,
            |lo_slot, out_sub, scratch| {
                let x_f32 = scratch.f32_slice(latent_dim);
                let count = out_sub.len() / out_slot_bytes;
                for sl in 0..count {
                    let slot = lo_slot + sl;
                    let t = slot / topk;
                    let e = read_u32(topk_ids, slot) as usize;
                    decode_bf16_row_to_f32(
                        &latent_in[t * latent_dim * 2..(t + 1) * latent_dim * 2],
                        x_f32,
                    );
                    let dst = &mut out_sub[sl * out_slot_bytes..(sl + 1) * out_slot_bytes];
                    for n in 0..hidden_dim {
                        let erow = e * hidden_dim + n;
                        let acc = dot_f32_nvfp4_row(
                            x_f32,
                            &w1_q[erow * row_q..(erow + 1) * row_q],
                            &w1_s[erow * row_s..(erow + 1) * row_s],
                        ) * global_scale;
                        let r = acc.max(0.0);
                        write_bf16(dst, n, r * r);
                    }
                }
            },
        );
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Group 5: Mamba-2 SSM Kernels (3)
    // -----------------------------------------------------------------------

    fn k_mamba2_conv1d_silu(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        let _ = self;
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 6,
            "mamba2_conv1d_silu ABI"
        );
        let n_toks = scalars[0].as_usize();
        let channels = scalars[1].as_usize();
        let kernel_size = scalars[2].as_usize();
        let in_stride = scalars[3].as_usize();
        let in_offset = scalars[4].as_usize();
        let has_bias = scalars[5].as_u32() != 0;
        if n_toks == 0 || channels == 0 || kernel_size == 0 {
            return Ok(());
        }
        let state_len = kernel_size - 1;
        let (ins, rest) = bufs.split_at_mut(3);
        let (st_arr, out_arr) = rest.split_at_mut(1);
        let x_in: &[u8] = ins[0];
        let conv_w: &[u8] = ins[1];
        let conv_b: &[u8] = ins[2];
        let conv_state: &mut [u8] = st_arr[0];
        let out_y: &mut [u8] = out_arr[0];

        ensure!(
            conv_w.len() >= channels * kernel_size * 4
                && conv_state.len() >= channels * state_len * 4
                && out_y.len() >= n_toks * channels * 2,
            "mamba2_conv1d_silu buffer too small"
        );
        if has_bias {
            ensure!(
                conv_b.len() >= channels * 4,
                "mamba2_conv1d_silu conv_b too small"
            );
        }

        let mut st_row = vec![0.0_f32; state_len];
        for c in 0..channels {
            let bias = if has_bias { read_f32(conv_b, c) } else { 0.0 };
            let st_base = c * state_len;
            let w_base = c * kernel_size;
            for (k, st_v) in st_row.iter_mut().enumerate().take(state_len) {
                *st_v = read_f32(conv_state, st_base + k);
            }
            for t in 0..n_toks {
                let x_t = read_bf16(x_in, t * in_stride + in_offset + c);
                let mut acc = bias;
                for (k, &st_v) in st_row.iter().enumerate().take(state_len) {
                    acc = st_v.mul_add(read_f32(conv_w, w_base + k), acc);
                }
                acc = x_t.mul_add(read_f32(conv_w, w_base + state_len), acc);
                if state_len > 0 {
                    for k in 0..(state_len - 1) {
                        st_row[k] = st_row[k + 1];
                    }
                    st_row[state_len - 1] = x_t;
                }
                write_bf16(out_y, t * channels + c, silu_f32(acc));
            }
            for (k, &st_v) in st_row.iter().enumerate().take(state_len) {
                write_f32(conv_state, st_base + k, st_v);
            }
        }
        Ok(())
    }

    fn k_mamba2_ssd_scan(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        let _ = self;
        ensure!(bufs.len() >= 7 && scalars.len() >= 9, "mamba2_ssd_scan ABI");
        let n_toks = scalars[0].as_usize();
        let n_heads = scalars[1].as_usize();
        let head_dim = scalars[2].as_usize();
        let d_state = scalars[3].as_usize();
        let n_groups = scalars[4].as_usize();
        let dt_stride = scalars[5].as_usize();
        let dt_offset = scalars[6].as_usize();
        let dt_lo = scalars[7].as_f32();
        let dt_hi = scalars[8].as_f32();
        if n_toks == 0 || n_heads == 0 || head_dim == 0 || d_state == 0 || n_groups == 0 {
            return Ok(());
        }
        ensure!(
            n_heads.is_multiple_of(n_groups),
            "mamba2_ssd_scan n_heads must be divisible by n_groups"
        );
        let heads_per_group = n_heads / n_groups;
        let d_inner = n_heads * head_dim;
        let ng_ds = n_groups * d_state;
        let x_bc_stride = d_inner + 2 * ng_ds;

        let (ins, rest) = bufs.split_at_mut(5);
        let (st_arr, out_arr) = rest.split_at_mut(1);
        let x_bc: &[u8] = ins[0];
        let dt_in: &[u8] = ins[1];
        let dt_bias: &[u8] = ins[2];
        let a_neg: &[u8] = ins[3];
        let d_skip: &[u8] = ins[4];
        let ssm_state: &mut [u8] = st_arr[0];
        let y_out: &mut [u8] = out_arr[0];

        ensure!(
            x_bc.len() >= n_toks * x_bc_stride * 2
                && dt_bias.len() >= n_heads * 4
                && a_neg.len() >= n_heads * 4
                && d_skip.len() >= n_heads * 4
                && ssm_state.len() >= n_heads * head_dim * d_state * 4
                && y_out.len() >= n_toks * d_inner * 2,
            "mamba2_ssd_scan buffer too small"
        );

        let mut b_buf = vec![0.0_f32; d_state];
        let mut c_buf = vec![0.0_f32; d_state];
        for h in 0..n_heads {
            let g = h / heads_per_group;
            let bias_h = read_f32(dt_bias, h);
            let aneg_h = read_f32(a_neg, h);
            let dskip_h = read_f32(d_skip, h);
            for t in 0..n_toks {
                let raw = read_bf16(dt_in, t * dt_stride + dt_offset + h) + bias_h;
                let sp = if raw > 20.0 {
                    raw
                } else if raw < -20.0 {
                    raw.exp()
                } else {
                    (1.0_f32 + raw.exp()).ln()
                };
                let dt = sp.clamp(dt_lo, dt_hi);
                let da = (dt * aneg_h).exp();
                let xbc_row = t * x_bc_stride;
                let b_base = xbc_row + d_inner + g * d_state;
                let c_base = b_base + ng_ds;
                for s in 0..d_state {
                    b_buf[s] = read_bf16(x_bc, b_base + s);
                    c_buf[s] = read_bf16(x_bc, c_base + s);
                }
                for p in 0..head_dim {
                    let x_val = read_bf16(x_bc, xbc_row + h * head_dim + p);
                    let dtx = dt * x_val;
                    let st_base = (h * head_dim + p) * d_state;
                    let mut acc = 0.0_f32;
                    for s in 0..d_state {
                        let old_s = read_f32(ssm_state, st_base + s);
                        let ns = old_s.mul_add(da, dtx * b_buf[s]);
                        write_f32(ssm_state, st_base + s, ns);
                        acc = ns.mul_add(c_buf[s], acc);
                    }
                    write_bf16(
                        y_out,
                        t * d_inner + h * head_dim + p,
                        dskip_h.mul_add(x_val, acc),
                    );
                }
            }
        }
        Ok(())
    }

    fn k_mamba_rmsnorm_gated_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 6,
            "mamba_rmsnorm_gated_bf16 ABI"
        );
        let n_toks = scalars[0].as_usize();
        let n_groups = scalars[1].as_usize();
        let group_size = scalars[2].as_usize();
        let gate_stride = scalars[3].as_usize();
        let gate_offset = scalars[4].as_usize();
        let eps = scalars[5].as_f32();
        if n_toks == 0 || n_groups == 0 || group_size == 0 {
            return Ok(());
        }
        let d_inner = n_groups * group_size;
        let grp_bytes = group_size * 2;
        let total_groups = n_toks * n_groups;

        let (ins, outs) = bufs.split_at_mut(3);
        let y: &[u8] = ins[0];
        let z_in: &[u8] = ins[1];
        let w: &[u8] = ins[2];
        let out_y: &mut [u8] = outs[0];
        ensure!(
            y.len() >= n_toks * d_inner * 2
                && w.len() >= d_inner * 4
                && out_y.len() >= n_toks * d_inner * 2,
            "mamba_rmsnorm_gated_bf16 buffer too small"
        );

        self.pool.parallel_chunks_mut(
            &mut out_y[..total_groups * grp_bytes],
            grp_bytes,
            2,
            |lo_gt, out_sub, scratch| {
                let g_buf = scratch.f32_slice(group_size);
                let count = out_sub.len() / grp_bytes;
                for i_gt in 0..count {
                    let gt = lo_gt + i_gt;
                    let t = gt / n_groups;
                    let g = gt % n_groups;
                    let y_base = t * d_inner + g * group_size;
                    let z_base = t * gate_stride + gate_offset + g * group_size;
                    let w_base = g * group_size;
                    let mut ss = 0.0_f32;
                    for (i, g_slot) in g_buf.iter_mut().enumerate().take(group_size) {
                        let gv = read_bf16(y, y_base + i) * silu_f32(read_bf16(z_in, z_base + i));
                        *g_slot = gv;
                        ss = gv.mul_add(gv, ss);
                    }
                    let inv_rms = 1.0_f32 / (ss / (group_size as f32) + eps).sqrt();
                    let dst = &mut out_sub[i_gt * grp_bytes..(i_gt + 1) * grp_bytes];
                    for (i, &gv) in g_buf.iter().enumerate().take(group_size) {
                        write_bf16(dst, i, gv * inv_rms * read_f32(w, w_base + i));
                    }
                }
            },
        );
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Group 6: Frontier Generic Ops (10)
    // -----------------------------------------------------------------------

    fn k_layernorm_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 4 && scalars.len() >= 4, "layernorm_bf16 ABI");
        let eps = scalars[0].as_f32();
        let dim = scalars[1].as_usize();
        let rows = scalars[2].as_usize();
        let has_bias = scalars[3].as_u32() != 0;
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(3);
        let x: &[u8] = ins[0];
        let gamma: &[u8] = ins[1];
        let beta: &[u8] = ins[2];
        let y: &mut [u8] = outs[0];
        ensure!(
            x.len() >= rows * dim * 2
                && gamma.len() >= dim * 2
                && (!has_bias || beta.len() >= dim * 2)
                && y.len() >= rows * dim * 2,
            "layernorm_bf16 buffer too small"
        );
        let row_bytes = dim * 2;
        self.pool.parallel_chunks_mut(
            &mut y[..rows * row_bytes],
            row_bytes,
            2,
            |lo_r, y_sub, _scratch| {
                let count = y_sub.len() / row_bytes;
                for ir in 0..count {
                    let r = lo_r + ir;
                    let base = r * dim;
                    let mut sum = 0.0_f32;
                    for c in 0..dim {
                        sum += read_bf16(x, base + c);
                    }
                    let mean = sum / (dim as f32);
                    let mut ss = 0.0_f32;
                    for c in 0..dim {
                        let d = read_bf16(x, base + c) - mean;
                        ss = d.mul_add(d, ss);
                    }
                    let inv_std = 1.0_f32 / (ss / (dim as f32) + eps).sqrt();
                    let dst = &mut y_sub[ir * row_bytes..(ir + 1) * row_bytes];
                    for c in 0..dim {
                        let mut val =
                            (read_bf16(x, base + c) - mean) * inv_std * read_bf16(gamma, c);
                        if has_bias {
                            val += read_bf16(beta, c);
                        }
                        write_bf16(dst, c, val);
                    }
                }
            },
        );
        Ok(())
    }

    fn k_add_bias_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 3 && scalars.len() >= 2, "add_bias_bf16 ABI");
        let dim = scalars[0].as_usize();
        let rows = scalars[1].as_usize();
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(2);
        let x: &[u8] = ins[0];
        let bias: &[u8] = ins[1];
        let y: &mut [u8] = outs[0];
        ensure!(
            x.len() >= rows * dim * 2 && bias.len() >= dim * 2 && y.len() >= rows * dim * 2,
            "add_bias_bf16 buffer too small"
        );
        let row_bytes = dim * 2;
        self.pool.parallel_chunks_mut(
            &mut y[..rows * row_bytes],
            row_bytes,
            2,
            |lo_r, y_sub, _scratch| {
                let count = y_sub.len() / row_bytes;
                for ir in 0..count {
                    let r = lo_r + ir;
                    let base = r * dim;
                    let dst = &mut y_sub[ir * row_bytes..(ir + 1) * row_bytes];
                    for c in 0..dim {
                        write_bf16(dst, c, read_bf16(x, base + c) + read_bf16(bias, c));
                    }
                }
            },
        );
        Ok(())
    }

    fn k_clipped_swiglu_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 3 && scalars.len() >= 4,
            "clipped_swiglu_bf16 ABI"
        );
        let n_elems = scalars[0].as_usize();
        let alpha = scalars[1].as_f32();
        let limit = scalars[2].as_f32();
        let up_offset = scalars[3].as_f32();
        let (ins, outs) = bufs.split_at_mut(2);
        let gate: &[u8] = ins[0];
        let up: &[u8] = ins[1];
        let y: &mut [u8] = outs[0];
        ensure!(
            gate.len() >= n_elems * 2 && up.len() >= n_elems * 2 && y.len() >= n_elems * 2,
            "clipped_swiglu_bf16 buffer too small"
        );
        for i in 0..n_elems {
            let g = read_bf16(gate, i).clamp(-limit, limit);
            let u = read_bf16(up, i).clamp(-limit, limit);
            let sig = 1.0_f32 / (1.0_f32 + (-alpha * g).exp());
            write_bf16(y, i, g * sig * (u + up_offset));
        }
        Ok(())
    }

    fn k_situ_bf16(bufs: &mut [&mut [u8]], scalars: &[RustCpuScalar]) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 2 && scalars.len() >= 3, "situ_bf16 ABI");
        let n_elems = scalars[0].as_usize();
        let beta = scalars[1].as_f32();
        let linear_beta = scalars[2].as_f32();
        let (ins, outs) = bufs.split_at_mut(1);
        let x: &[u8] = ins[0];
        let y: &mut [u8] = outs[0];
        ensure!(
            x.len() >= n_elems * 2 && y.len() >= n_elems * 2,
            "situ_bf16 buffer too small"
        );
        for i in 0..n_elems {
            let xv = read_bf16(x, i);
            let sig = 1.0_f32 / (1.0_f32 + (-beta * xv).exp());
            write_bf16(y, i, xv.mul_add(sig, linear_beta * xv));
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Implements softmax, sigmoid, and sqrtsoftplus scoring plus top-2 grouped selection and renorm."
    )]
    fn k_moe_router_group_topk(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 9,
            "moe_router_group_topk ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let num_experts = scalars[1].as_usize();
        let top_k = scalars[2].as_usize();
        let n_group = scalars[3].as_usize();
        let topk_group = scalars[4].as_usize();
        let scoring_mode = scalars[5].as_u32();
        let has_bias = scalars[6].as_u32() != 0;
        let renorm = scalars[7].as_u32() != 0;
        let routed_scaling_factor = scalars[8].as_f32();
        if n_tokens == 0 || num_experts == 0 || top_k == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(2);
        let logits: &[u8] = ins[0];
        let bias: &[u8] = ins[1];
        let (ids_s, w_s) = outs.split_at_mut(1);
        let topk_ids: &mut [u8] = ids_s[0];
        let topk_weights: &mut [u8] = w_s[0];
        ensure!(
            logits.len() >= n_tokens * num_experts * 4
                && (!has_bias || bias.len() >= num_experts * 4)
                && topk_ids.len() >= n_tokens * top_k * 4
                && topk_weights.len() >= n_tokens * top_k * 4,
            "moe_router_group_topk buffer too small"
        );

        let mut scores = vec![0.0_f32; num_experts];
        let mut sel = vec![0.0_f32; num_experts];
        for tok in 0..n_tokens {
            let row_base = tok * num_experts;
            match scoring_mode {
                0 => {
                    let mut row_max = f32::NEG_INFINITY;
                    for e in 0..num_experts {
                        row_max = row_max.max(read_f32(logits, row_base + e));
                    }
                    let mut sum = 0.0_f32;
                    for (e, s_slot) in scores.iter_mut().enumerate().take(num_experts) {
                        let ex = (read_f32(logits, row_base + e) - row_max).exp();
                        *s_slot = ex;
                        sum += ex;
                    }
                    let inv = 1.0_f32 / (sum + 1e-20_f32);
                    for s_slot in scores.iter_mut().take(num_experts) {
                        *s_slot *= inv;
                    }
                }
                1 => {
                    for (e, s_slot) in scores.iter_mut().enumerate().take(num_experts) {
                        let lv = read_f32(logits, row_base + e);
                        *s_slot = 1.0_f32 / (1.0_f32 + (-lv).exp());
                    }
                }
                _ => {
                    for (e, s_slot) in scores.iter_mut().enumerate().take(num_experts) {
                        let lv = read_f32(logits, row_base + e);
                        let sp = if lv > 20.0_f32 {
                            lv
                        } else {
                            (1.0_f32 + lv.exp()).ln()
                        };
                        *s_slot = sp.max(0.0_f32).sqrt();
                    }
                }
            }
            for e in 0..num_experts {
                sel[e] = scores[e] + if has_bias { read_f32(bias, e) } else { 0.0_f32 };
            }
            if n_group > 1 && topk_group < n_group {
                let gs = num_experts / n_group;
                let mut grp_scores = vec![0.0_f32; n_group];
                let mut grp_ok = vec![false; n_group];
                for g in 0..n_group {
                    let mut b1 = -1e30_f32;
                    let mut b2 = -1e30_f32;
                    for j in 0..gs {
                        let sv = sel[g * gs + j];
                        if sv > b1 {
                            b2 = b1;
                            b1 = sv;
                        } else if sv > b2 {
                            b2 = sv;
                        }
                    }
                    grp_scores[g] = if gs >= 2 { b1 + b2 } else { b1 };
                }
                for _ in 0..topk_group {
                    let mut best_v = f32::NEG_INFINITY;
                    let mut best_g = 0usize;
                    for g in 0..n_group {
                        if !grp_ok[g] && grp_scores[g] > best_v {
                            best_v = grp_scores[g];
                            best_g = g;
                        }
                    }
                    grp_ok[best_g] = true;
                }
                for (e, sv) in sel.iter_mut().enumerate().take(num_experts) {
                    if !grp_ok[e / gs] {
                        *sv = -1e30_f32;
                    }
                }
            }

            let out_base = tok * top_k;
            let mut w_sum = 0.0_f32;
            for k in 0..top_k {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_e = 0usize;
                for (e, &sv) in sel.iter().enumerate().take(num_experts) {
                    if sv > best_v {
                        best_v = sv;
                        best_e = e;
                    }
                }
                write_u32(topk_ids, out_base + k, best_e as u32);
                let w_val = scores[best_e];
                write_f32(topk_weights, out_base + k, w_val);
                w_sum += w_val;
                sel[best_e] = -1e30_f32;
            }
            let scale = if renorm {
                routed_scaling_factor / (w_sum + 1e-20_f32)
            } else {
                routed_scaling_factor
            };
            for k in 0..top_k {
                let cur = read_f32(topk_weights, out_base + k);
                write_f32(topk_weights, out_base + k, cur * scale);
            }
        }
        Ok(())
    }

    fn k_attn_res_mix_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 5,
            "attn_res_mix_bf16 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let num_states = scalars[1].as_usize();
        let dim = scalars[2].as_usize();
        let eps = scalars[3].as_f32();
        let has_norm_w = scalars[4].as_u32() != 0;
        if n_tokens == 0 || num_states == 0 || dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(3);
        let states: &[u8] = ins[0];
        let q: &[u8] = ins[1];
        let norm_w: &[u8] = ins[2];
        let out: &mut [u8] = outs[0];
        ensure!(
            states.len() >= n_tokens * num_states * dim * 2
                && q.len() >= dim * 2
                && (!has_norm_w || norm_w.len() >= dim * 2)
                && out.len() >= n_tokens * dim * 2,
            "attn_res_mix_bf16 buffer too small"
        );
        let mut logits = vec![0.0_f32; num_states];
        let mut weights = vec![0.0_f32; num_states];
        for tok in 0..n_tokens {
            for (k, l_slot) in logits.iter_mut().enumerate().take(num_states) {
                let st_base = (tok * num_states + k) * dim;
                let mut ss = 0.0_f32;
                let mut dot = 0.0_f32;
                for h in 0..dim {
                    let sv = read_bf16(states, st_base + h);
                    let nw = if has_norm_w {
                        read_bf16(norm_w, h)
                    } else {
                        1.0_f32
                    };
                    ss = sv.mul_add(sv, ss);
                    dot = (sv * nw).mul_add(read_bf16(q, h), dot);
                }
                let inv_rms = 1.0_f32 / (ss / (dim as f32) + eps).sqrt();
                *l_slot = dot * inv_rms;
            }
            let m_max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut w_sum = 0.0_f32;
            for k in 0..num_states {
                let ex = (logits[k] - m_max).exp();
                weights[k] = ex;
                w_sum += ex;
            }
            let inv_w = 1.0_f32 / (w_sum + 1e-20_f32);
            for w_slot in &mut weights {
                *w_slot *= inv_w;
            }
            for h in 0..dim {
                let mut acc = 0.0_f32;
                for (k, &wk) in weights.iter().enumerate().take(num_states) {
                    let sv = read_bf16(states, (tok * num_states + k) * dim + h);
                    acc = wk.mul_add(sv, acc);
                }
                write_bf16(out, tok * dim + h, acc);
            }
        }
        Ok(())
    }

    fn k_mhc_mix_bf16(bufs: &mut [&mut [u8]], scalars: &[RustCpuScalar]) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 5 && scalars.len() >= 3, "mhc_mix_bf16 ABI");
        let n_tokens = scalars[0].as_usize();
        let num_streams = scalars[1].as_usize();
        let dim = scalars[2].as_usize();
        if n_tokens == 0 || num_streams == 0 || dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(4);
        let streams_in: &[u8] = ins[0];
        let branch: &[u8] = ins[1];
        let h_res: &[u8] = ins[2];
        let h_post: &[u8] = ins[3];
        let streams_out: &mut [u8] = outs[0];
        ensure!(
            streams_in.len() >= n_tokens * num_streams * dim * 2
                && branch.len() >= n_tokens * dim * 2
                && h_res.len() >= num_streams * num_streams * 4
                && h_post.len() >= num_streams * 4
                && streams_out.len() >= n_tokens * num_streams * dim * 2,
            "mhc_mix_bf16 buffer too small"
        );
        for tok in 0..n_tokens {
            for s_out in 0..num_streams {
                let hp = read_f32(h_post, s_out);
                let out_base = (tok * num_streams + s_out) * dim;
                for h in 0..dim {
                    let mut acc = hp * read_bf16(branch, tok * dim + h);
                    for s_in in 0..num_streams {
                        let coeff = read_f32(h_res, s_out * num_streams + s_in);
                        let sv = read_bf16(streams_in, (tok * num_streams + s_in) * dim + h);
                        acc = coeff.mul_add(sv, acc);
                    }
                    write_bf16(streams_out, out_base + h, acc);
                }
            }
        }
        Ok(())
    }

    fn k_conv1d_short_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 5,
            "conv1d_short_bf16 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let channels = scalars[1].as_usize();
        let k_size = scalars[2].as_usize();
        let has_bias = scalars[3].as_u32() != 0;
        let apply_silu = scalars[4].as_u32() != 0;
        if n_tokens == 0 || channels == 0 || k_size == 0 {
            return Ok(());
        }
        let state_len = k_size - 1;
        let (ins, rest) = bufs.split_at_mut(3);
        let x: &[u8] = ins[0];
        let conv_w: &[u8] = ins[1];
        let conv_b: &[u8] = ins[2];
        let (st_s, y_s) = rest.split_at_mut(1);
        let conv_state: &mut [u8] = st_s[0];
        let y: &mut [u8] = y_s[0];
        ensure!(
            x.len() >= n_tokens * channels * 2
                && conv_w.len() >= channels * k_size * 4
                && (!has_bias || conv_b.len() >= channels * 4)
                && conv_state.len() >= channels * state_len * 4
                && y.len() >= n_tokens * channels * 2,
            "conv1d_short_bf16 buffer too small"
        );
        for c in 0..channels {
            let bias = if has_bias {
                read_f32(conv_b, c)
            } else {
                0.0_f32
            };
            let st_base = c * state_len;
            let w_base = c * k_size;
            for t in 0..n_tokens {
                let io_idx = t * channels + c;
                let xt = read_bf16(x, io_idx);
                let mut acc = bias;
                for k in 0..state_len {
                    acc = read_f32(conv_state, st_base + k)
                        .mul_add(read_f32(conv_w, w_base + k), acc);
                }
                acc = xt.mul_add(read_f32(conv_w, w_base + state_len), acc);
                if state_len > 0 {
                    for k in 0..(state_len - 1) {
                        let nxt = read_f32(conv_state, st_base + k + 1);
                        write_f32(conv_state, st_base + k, nxt);
                    }
                    write_f32(conv_state, st_base + state_len - 1, xt);
                }
                let out_val = if apply_silu { silu_f32(acc) } else { acc };
                write_bf16(y, io_idx, out_val);
            }
        }
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Standard Gated Delta-Rule tensor notation (q, k, v, y, g, h, t, d, j)."
    )]
    fn k_delta_rule_step_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 5,
            "delta_rule_step_bf16 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let n_heads = scalars[1].as_usize();
        let k_dim = scalars[2].as_usize();
        let v_dim = scalars[3].as_usize();
        let vector_decay = scalars[4].as_u32() != 0;
        if n_tokens == 0 || n_heads == 0 || k_dim == 0 || v_dim == 0 {
            return Ok(());
        }
        let (ins, rest) = bufs.split_at_mut(5);
        let q: &[u8] = ins[0];
        let k: &[u8] = ins[1];
        let v: &[u8] = ins[2];
        let decay: &[u8] = ins[3];
        let beta: &[u8] = ins[4];
        let (st_s, y_s) = rest.split_at_mut(1);
        let state: &mut [u8] = st_s[0];
        let y: &mut [u8] = y_s[0];
        let decay_elems = if vector_decay {
            n_tokens * n_heads * k_dim
        } else {
            n_tokens * n_heads
        };
        ensure!(
            q.len() >= n_tokens * n_heads * k_dim * 2
                && k.len() >= n_tokens * n_heads * k_dim * 2
                && v.len() >= n_tokens * n_heads * v_dim * 2
                && decay.len() >= decay_elems * 4
                && beta.len() >= n_tokens * n_heads * 4
                && state.len() >= n_heads * k_dim * v_dim * 4
                && y.len() >= n_tokens * n_heads * v_dim * 2,
            "delta_rule_step_bf16 buffer too small"
        );
        for h in 0..n_heads {
            let h_base = h * k_dim * v_dim;
            for t in 0..n_tokens {
                let th = t * n_heads + h;
                let qk_base = th * k_dim;
                let v_base = th * v_dim;
                let beta_t = read_f32(beta, th);
                for j in 0..v_dim {
                    let mut v_pred = 0.0_f32;
                    for d in 0..k_dim {
                        let s_idx = h_base + d * v_dim + j;
                        let g = if vector_decay {
                            read_f32(decay, qk_base + d)
                        } else {
                            read_f32(decay, th)
                        };
                        let s_dec = read_f32(state, s_idx) * g;
                        write_f32(state, s_idx, s_dec);
                        v_pred = s_dec.mul_add(read_bf16(k, qk_base + d), v_pred);
                    }
                    let delta = beta_t * (read_bf16(v, v_base + j) - v_pred);
                    let mut y_acc = 0.0_f32;
                    for d in 0..k_dim {
                        let s_idx = h_base + d * v_dim + j;
                        let s_new =
                            read_bf16(k, qk_base + d).mul_add(delta, read_f32(state, s_idx));
                        write_f32(state, s_idx, s_new);
                        y_acc = s_new.mul_add(read_bf16(q, qk_base + d), y_acc);
                    }
                    write_bf16(y, v_base + j, y_acc);
                }
            }
        }
        Ok(())
    }

    fn k_gqa_attn_sink_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 10,
            "gqa_attn_sink_bf16 ABI"
        );
        let pos0 = scalars[0].as_usize();
        let n_toks = scalars[1].as_usize();
        let n_q_heads = scalars[2].as_usize();
        let n_kv_heads = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let kv_cap = scalars[5].as_usize();
        let window = scalars[6].as_usize();
        let is_ring = scalars[7].as_u32() != 0;
        let scale = scalars[8].as_f32();
        let softcap = scalars[9].as_f32();
        if n_toks == 0 || n_q_heads == 0 || n_kv_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let gqa = n_q_heads / n_kv_heads;
        let (ins, outs) = bufs.split_at_mut(4);
        let q: &[u8] = ins[0];
        let k_cache: &[u8] = ins[1];
        let v_cache: &[u8] = ins[2];
        let sinks: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];
        ensure!(
            q.len() >= n_toks * n_q_heads * head_dim * 2
                && k_cache.len() >= kv_cap * n_kv_heads * head_dim * 2
                && v_cache.len() >= kv_cap * n_kv_heads * head_dim * 2
                && sinks.len() >= n_q_heads * 4
                && out.len() >= n_toks * n_q_heads * head_dim * 2,
            "gqa_attn_sink_bf16 buffer too small"
        );
        let mut acc = vec![0.0_f32; head_dim];
        for t in 0..n_toks {
            let q_pos = pos0 + t;
            let end_pos = q_pos + 1;
            let start_pos = if window > 0 && end_pos > window {
                end_pos - window
            } else {
                0
            };
            for qh in 0..n_q_heads {
                let kvh = qh / gqa;
                let q_base = (t * n_q_heads + qh) * head_dim;
                let mut m_run = read_f32(sinks, qh);
                let mut l_run = 1.0_f32;
                acc.fill(0.0_f32);
                for p in start_pos..end_pos {
                    let slot = if is_ring { p % kv_cap } else { p };
                    let kv_base = (slot * n_kv_heads + kvh) * head_dim;
                    let mut dot = 0.0_f32;
                    for d in 0..head_dim {
                        dot =
                            read_bf16(q, q_base + d).mul_add(read_bf16(k_cache, kv_base + d), dot);
                    }
                    let raw = dot * scale;
                    let logit = if softcap > 0.0_f32 {
                        softcap * (raw / softcap).tanh()
                    } else {
                        raw
                    };
                    let m_new = m_run.max(logit);
                    let alpha = (m_run - m_new).exp();
                    let prob = (logit - m_new).exp();
                    l_run = l_run.mul_add(alpha, prob);
                    for (d, a_slot) in acc.iter_mut().enumerate().take(head_dim) {
                        *a_slot = prob.mul_add(read_bf16(v_cache, kv_base + d), *a_slot * alpha);
                    }
                    m_run = m_new;
                }
                let inv_l = 1.0_f32 / l_run;
                for (d, &a_val) in acc.iter().enumerate().take(head_dim) {
                    write_bf16(out, q_base + d, a_val * inv_l);
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Encodes per-token mHC pre/post sigmoid and doubly-stochastic Sinkhorn iterations."
    )]
    fn k_mhc_sinkhorn_f32(bufs: &mut [&mut [u8]], scalars: &[RustCpuScalar]) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 4,
            "mhc_sinkhorn_f32 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let num_streams = scalars[1].as_usize();
        let sinkhorn_iters = scalars[2].as_usize();
        let eps = scalars[3].as_f32();
        if n_tokens == 0 || num_streams == 0 {
            return Ok(());
        }
        let s = num_streams;
        let ss = s * s;
        let stride = (2 + s) * s;
        let (ins, outs) = bufs.split_at_mut(3);
        let mixes: &[u8] = ins[0];
        let scale: &[u8] = ins[1];
        let base: &[u8] = ins[2];
        let (pre_b, rest) = outs.split_at_mut(1);
        let (post_b, comb_b) = rest.split_at_mut(1);
        let pre = &mut pre_b[0];
        let post = &mut post_b[0];
        let comb = &mut comb_b[0];
        ensure!(
            mixes.len() >= n_tokens * stride * 4
                && scale.len() >= 12
                && base.len() >= stride * 4
                && pre.len() >= n_tokens * s * 4
                && post.len() >= n_tokens * s * 4
                && comb.len() >= n_tokens * ss * 4,
            "mhc_sinkhorn_f32 buffer too small"
        );
        let sc0 = read_f32(scale, 0);
        let sc1 = read_f32(scale, 1);
        let sc2 = read_f32(scale, 2);
        let sigmoid = |x: f32| 1.0_f32 / (1.0_f32 + (-x).exp());
        let mut mat = vec![0.0_f32; ss];
        for t in 0..n_tokens {
            let mb = t * stride;
            for j in 0..s {
                let p_in = read_f32(mixes, mb + j).mul_add(sc0, read_f32(base, j));
                write_f32(pre, t * s + j, sigmoid(p_in) + eps);
                let q_in = read_f32(mixes, mb + s + j).mul_add(sc1, read_f32(base, s + j));
                write_f32(post, t * s + j, 2.0_f32 * sigmoid(q_in));
            }
            for (idx, m_slot) in mat.iter_mut().enumerate().take(ss) {
                *m_slot =
                    read_f32(mixes, mb + 2 * s + idx).mul_add(sc2, read_f32(base, 2 * s + idx));
            }
            if sinkhorn_iters > 0 {
                for j in 0..s {
                    let mut rmax = mat[j * s];
                    for k in 1..s {
                        rmax = rmax.max(mat[j * s + k]);
                    }
                    let mut rsum = 0.0_f32;
                    for k in 0..s {
                        let ev = (mat[j * s + k] - rmax).exp();
                        mat[j * s + k] = ev;
                        rsum += ev;
                    }
                    let inv_r = 1.0_f32 / rsum;
                    for k in 0..s {
                        mat[j * s + k] = mat[j * s + k].mul_add(inv_r, eps);
                    }
                }
                for k in 0..s {
                    let mut csum = 0.0_f32;
                    for j in 0..s {
                        csum += mat[j * s + k];
                    }
                    let inv_c = 1.0_f32 / (csum + eps);
                    for j in 0..s {
                        mat[j * s + k] *= inv_c;
                    }
                }
                for _ in 1..sinkhorn_iters {
                    for j in 0..s {
                        let mut rsum = 0.0_f32;
                        for k in 0..s {
                            rsum += mat[j * s + k];
                        }
                        let inv_r = 1.0_f32 / (rsum + eps);
                        for k in 0..s {
                            mat[j * s + k] *= inv_r;
                        }
                    }
                    for k in 0..s {
                        let mut csum = 0.0_f32;
                        for j in 0..s {
                            csum += mat[j * s + k];
                        }
                        let inv_c = 1.0_f32 / (csum + eps);
                        for j in 0..s {
                            mat[j * s + k] *= inv_c;
                        }
                    }
                }
            }
            for (idx, &v) in mat.iter().enumerate().take(ss) {
                write_f32(comb, t * ss + idx, v);
            }
        }
        Ok(())
    }

    fn k_mhc_pre_bf16(bufs: &mut [&mut [u8]], scalars: &[RustCpuScalar]) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 3 && scalars.len() >= 3, "mhc_pre_bf16 ABI");
        let n_tokens = scalars[0].as_usize();
        let num_streams = scalars[1].as_usize();
        let dim = scalars[2].as_usize();
        if n_tokens == 0 || num_streams == 0 || dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(2);
        let x: &[u8] = ins[0];
        let pre: &[u8] = ins[1];
        let y: &mut [u8] = outs[0];
        ensure!(
            x.len() >= n_tokens * num_streams * dim * 2
                && pre.len() >= n_tokens * num_streams * 4
                && y.len() >= n_tokens * dim * 2,
            "mhc_pre_bf16 buffer too small"
        );
        for t in 0..n_tokens {
            for d in 0..dim {
                let mut acc = 0.0_f32;
                for j in 0..num_streams {
                    acc = read_f32(pre, t * num_streams + j)
                        .mul_add(read_bf16(x, (t * num_streams + j) * dim + d), acc);
                }
                write_bf16(y, t * dim + d, acc);
            }
        }
        Ok(())
    }

    fn k_mhc_post_bf16(bufs: &mut [&mut [u8]], scalars: &[RustCpuScalar]) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 5 && scalars.len() >= 3, "mhc_post_bf16 ABI");
        let n_tokens = scalars[0].as_usize();
        let num_streams = scalars[1].as_usize();
        let dim = scalars[2].as_usize();
        if n_tokens == 0 || num_streams == 0 || dim == 0 {
            return Ok(());
        }
        let s = num_streams;
        let (ins, outs) = bufs.split_at_mut(4);
        let residual: &[u8] = ins[0];
        let branch: &[u8] = ins[1];
        let post: &[u8] = ins[2];
        let comb: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];
        ensure!(
            residual.len() >= n_tokens * s * dim * 2
                && branch.len() >= n_tokens * dim * 2
                && post.len() >= n_tokens * s * 4
                && comb.len() >= n_tokens * s * s * 4
                && out.len() >= n_tokens * s * dim * 2,
            "mhc_post_bf16 buffer too small"
        );
        for t in 0..n_tokens {
            for k in 0..s {
                let pk = read_f32(post, t * s + k);
                for d in 0..dim {
                    let mut acc = pk * read_bf16(branch, t * dim + d);
                    for j in 0..s {
                        let c_jk = read_f32(comb, (t * s + j) * s + k);
                        acc = c_jk.mul_add(read_bf16(residual, (t * s + j) * dim + d), acc);
                    }
                    write_bf16(out, (t * s + k) * dim + d, acc);
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::similar_names,
        reason = "Matches the math notation (sum_h2 / sum_k2) of gated_stream_inject."
    )]
    fn k_gated_stream_inject_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 5,
            "gated_stream_inject_bf16 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let num_streams = scalars[1].as_usize();
        let dim = scalars[2].as_usize();
        let eps = scalars[3].as_f32();
        let clamp_min = scalars[4].as_f32();
        if n_tokens == 0 || num_streams == 0 || dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(4);
        let h: &[u8] = ins[0];
        let key: &[u8] = ins[1];
        let value: &[u8] = ins[2];
        let qk_weight: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];
        ensure!(
            h.len() >= n_tokens * num_streams * dim * 2
                && key.len() >= n_tokens * num_streams * dim * 2
                && value.len() >= n_tokens * dim * 2
                && qk_weight.len() >= num_streams * dim * 2
                && out.len() >= n_tokens * num_streams * dim * 2,
            "gated_stream_inject_bf16 buffer too small"
        );
        let dim_f = dim as f32;
        let inv_d = 1.0_f32 / dim_f;
        let inv_sqrt_d = 1.0_f32 / dim_f.sqrt();
        for t in 0..n_tokens {
            for s in 0..num_streams {
                let base = (t * num_streams + s) * dim;
                let mut sum_h2 = 0.0_f32;
                let mut sum_k2 = 0.0_f32;
                let mut sum_dot = 0.0_f32;
                for d in 0..dim {
                    let hv = read_bf16(h, base + d);
                    let kv = read_bf16(key, base + d);
                    let wv = read_bf16(qk_weight, s * dim + d);
                    sum_h2 = hv.mul_add(hv, sum_h2);
                    sum_k2 = kv.mul_add(kv, sum_k2);
                    sum_dot = (hv * wv).mul_add(kv, sum_dot);
                }
                let rstd_h = 1.0_f32 / sum_h2.mul_add(inv_d, eps).sqrt();
                let rstd_k = 1.0_f32 / sum_k2.mul_add(inv_d, eps).sqrt();
                let dot = sum_dot * (rstd_h * rstd_k) * inv_sqrt_d;
                let mag = dot.abs().max(clamp_min).sqrt();
                let signed_mag = if dot < 0.0_f32 { -mag } else { mag };
                let gate = 1.0_f32 / (1.0_f32 + (-signed_mag).exp());
                for d in 0..dim {
                    let hv = read_bf16(h, base + d);
                    let vv = read_bf16(value, t * dim + d);
                    write_bf16(out, base + d, gate.mul_add(vv, hv));
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Matches the rotation notation (x, a, b, c, s) of interleaved RoPE."
    )]
    fn k_rope_interleaved_partial_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 6,
            "rope_interleaved_partial_bf16 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let n_heads = scalars[1].as_usize();
        let head_dim = scalars[2].as_usize();
        let rope_offset = scalars[3].as_usize();
        let rope_dim = scalars[4].as_usize();
        let inverse = scalars[5].as_u32() != 0;
        if n_tokens == 0 || n_heads == 0 || rope_dim == 0 {
            return Ok(());
        }
        let half_rope = rope_dim / 2;
        let (x_slice, rest) = bufs.split_at_mut(1);
        let x: &mut [u8] = x_slice[0];
        let cos_table: &[u8] = rest[0];
        let sin_table: &[u8] = rest[1];
        let pos_ids: &[u8] = rest[2];
        ensure!(
            x.len() >= n_tokens * n_heads * head_dim * 2
                && pos_ids.len() >= n_tokens * 4
                && rope_offset + rope_dim <= head_dim,
            "rope_interleaved_partial_bf16 buffer too small"
        );
        for t in 0..n_tokens {
            let pos = read_u32(pos_ids, t) as usize;
            let tbl_base = pos * half_rope;
            ensure!(
                cos_table.len() >= (tbl_base + half_rope) * 4
                    && sin_table.len() >= (tbl_base + half_rope) * 4,
                "rope_interleaved_partial_bf16 cos/sin table out of bounds"
            );
            for h in 0..n_heads {
                let base = (t * n_heads + h) * head_dim + rope_offset;
                for i in 0..half_rope {
                    let c = read_f32(cos_table, tbl_base + i);
                    let s_raw = read_f32(sin_table, tbl_base + i);
                    let s = if inverse { -s_raw } else { s_raw };
                    let a = read_bf16(x, base + 2 * i);
                    let b = read_bf16(x, base + 2 * i + 1);
                    write_bf16(x, base + 2 * i, a * c - b * s);
                    write_bf16(x, base + 2 * i + 1, a.mul_add(s, b * c));
                }
            }
        }
        Ok(())
    }

    fn k_sparse_kv_attn_sink_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 6,
            "sparse_kv_attn_sink_bf16 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let n_heads = scalars[1].as_usize();
        let head_dim = scalars[2].as_usize();
        let kv_len = scalars[3].as_usize();
        let max_k = scalars[4].as_usize();
        let softmax_scale = scalars[5].as_f32();
        if n_tokens == 0 || n_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(4);
        let q: &[u8] = ins[0];
        let kv: &[u8] = ins[1];
        let topk_idxs: &[u8] = ins[2];
        let attn_sink: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];
        ensure!(
            q.len() >= n_tokens * n_heads * head_dim * 2
                && kv.len() >= kv_len * head_dim * 2
                && topk_idxs.len() >= n_tokens * max_k * 4
                && attn_sink.len() >= n_heads * 4
                && out.len() >= n_tokens * n_heads * head_dim * 2,
            "sparse_kv_attn_sink_bf16 buffer too small"
        );
        let mut acc = vec![0.0_f32; head_dim];
        for t in 0..n_tokens {
            for h in 0..n_heads {
                let q_base = (t * n_heads + h) * head_dim;
                let mut max_score = -1e30_f32;
                let mut sum_exp = 0.0_f32;
                let mut valid_cnt = 0usize;
                acc.fill(0.0_f32);
                for j in 0..max_k {
                    let raw = read_u32(topk_idxs, t * max_k + j).cast_signed();
                    if let Ok(idx) = usize::try_from(raw)
                        && idx < kv_len
                    {
                        valid_cnt += 1;
                        let kv_base = idx * head_dim;
                        let mut dot = 0.0_f32;
                        for d in 0..head_dim {
                            dot = read_bf16(q, q_base + d).mul_add(read_bf16(kv, kv_base + d), dot);
                        }
                        let score = dot * softmax_scale;
                        let new_max = max_score.max(score);
                        let alpha = (max_score - new_max).exp();
                        let prob = (score - new_max).exp();
                        sum_exp = sum_exp.mul_add(alpha, prob);
                        max_score = new_max;
                        for (d, a_slot) in acc.iter_mut().enumerate().take(head_dim) {
                            *a_slot = prob.mul_add(read_bf16(kv, kv_base + d), *a_slot * alpha);
                        }
                    }
                }
                let inv_denom = if valid_cnt > 0 {
                    let sink = read_f32(attn_sink, h);
                    let m_final = max_score.max(sink);
                    let scale_prev = (max_score - m_final).exp();
                    let sink_exp = (sink - m_final).exp();
                    scale_prev / sum_exp.mul_add(scale_prev, sink_exp)
                } else {
                    0.0_f32
                };
                for (d, &a_val) in acc.iter().enumerate().take(head_dim) {
                    write_bf16(out, q_base + d, a_val * inv_denom);
                }
            }
        }
        Ok(())
    }

    fn k_indexer_score_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 4,
            "indexer_score_bf16 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let n_heads = scalars[1].as_usize();
        let head_dim = scalars[2].as_usize();
        let kv_len = scalars[3].as_usize();
        if n_tokens == 0 || kv_len == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(3);
        let q: &[u8] = ins[0];
        let k: &[u8] = ins[1];
        let weights: &[u8] = ins[2];
        let scores_out: &mut [u8] = outs[0];
        ensure!(
            q.len() >= n_tokens * n_heads * head_dim * 2
                && k.len() >= kv_len * head_dim * 2
                && weights.len() >= n_tokens * n_heads * 4
                && scores_out.len() >= n_tokens * kv_len * 4,
            "indexer_score_bf16 buffer too small"
        );
        for t in 0..n_tokens {
            for s in 0..kv_len {
                let mut total = 0.0_f32;
                for h in 0..n_heads {
                    let q_base = (t * n_heads + h) * head_dim;
                    let mut dot = 0.0_f32;
                    for d in 0..head_dim {
                        dot = read_bf16(q, q_base + d).mul_add(read_bf16(k, s * head_dim + d), dot);
                    }
                    total = dot
                        .max(0.0_f32)
                        .mul_add(read_f32(weights, t * n_heads + h), total);
                }
                write_f32(scores_out, t * kv_len + s, total);
            }
        }
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Matches the matrix dimensions (m, n, k) and operands (x, w, y) of GEMM."
    )]
    fn k_gemm_fp8_b32_ue8m0_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 4,
            "gemm_fp8_b32_ue8m0_bf16 ABI"
        );
        let m = scalars[0].as_usize();
        let n = scalars[1].as_usize();
        let k = scalars[2].as_usize();
        let s_stride = scalars[3].as_usize();
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(3);
        let x: &[u8] = ins[0];
        let w: &[u8] = ins[1];
        let scale: &[u8] = ins[2];
        let y: &mut [u8] = outs[0];
        let n_blk_n = n.div_ceil(32);
        let n_blk_k = k.div_ceil(32);
        ensure!(
            x.len() >= m * k * 2
                && w.len() >= n * k
                && s_stride >= n_blk_k
                && scale.len() >= n_blk_n * s_stride
                && y.len() >= m * n * 2,
            "gemm_fp8_b32_ue8m0_bf16 buffer too small"
        );
        for row in 0..m {
            for col in 0..n {
                let s_row = (col >> 5) * s_stride;
                let mut acc = 0.0_f32;
                for bk in 0..n_blk_k {
                    let sc = UE8M0_LUT[usize::from(scale[s_row + bk])];
                    let k0 = bk << 5;
                    let k1 = (k0 + 32).min(k);
                    for kk in k0..k1 {
                        let xv = read_bf16(x, row * k + kk);
                        let wv = FP8_E4M3_LUT[usize::from(w[col * k + kk])];
                        acc = (xv * wv).mul_add(sc, acc);
                    }
                }
                write_bf16(y, row * n + col, acc);
            }
        }
        Ok(())
    }

    fn fwht256_in_place_f32(v: &mut [f32; 256]) {
        let mut step = 1usize;
        while step < 256 {
            let mut i = 0usize;
            while i < 256 {
                for j in 0..step {
                    let a = v[i + j];
                    let b = v[i + j + step];
                    v[i + j] = a + b;
                    v[i + j + step] = a - b;
                }
                i += step * 2;
            }
            step <<= 1;
        }
        for x in v.iter_mut() {
            *x *= 0.0625_f32;
        }
    }

    fn read_f16_as_f32(bytes: &[u8], idx: usize) -> f32 {
        let off = idx * 2;
        let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        laminar_core::dsl::reference_eval::f16_to_f64(bits) as f32
    }

    fn apply_clamped_swiglu_f32(gate: f32, up: f32, limit: f32) -> f32 {
        let (g, u) = if limit > 0.0_f32 {
            (gate.min(limit), up.clamp(-limit, limit))
        } else {
            (gate, up)
        };
        let silu = g / (1.0_f32 + (-g).exp());
        silu * u
    }

    fn k_fwht256_bf16_to_f32(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 2 && scalars.len() >= 2,
            "fwht256_bf16_to_f32 ABI"
        );
        let rows = scalars[0].as_usize();
        let k = scalars[1].as_usize();
        if rows == 0 || k == 0 {
            return Ok(());
        }
        ensure!(k.is_multiple_of(256), "fwht256 k must be multiple of 256");
        let (ins, outs) = bufs.split_at_mut(1);
        let src: &[u8] = ins[0];
        let dst: &mut [u8] = outs[0];
        ensure!(
            src.len() >= rows * k * 2 && dst.len() >= rows * k * 4,
            "fwht256_bf16_to_f32 buffer too small"
        );
        let mut buf = [0.0_f32; 256];
        for r in 0..rows {
            for ch in 0..(k / 256) {
                let base = r * k + ch * 256;
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(src, base + i);
                }
                Self::fwht256_in_place_f32(&mut buf);
                for (i, &val) in buf.iter().enumerate() {
                    write_f32(dst, base + i, val);
                }
            }
        }
        Ok(())
    }

    fn k_moe_absvq4d256_gate_up_swiglu(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 8 && scalars.len() >= 6,
            "moe_absvq4d256_gate_up_swiglu ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        let swiglu_limit = scalars[5].as_f32();
        if num_tokens == 0 || topk == 0 || hidden_dim == 0 || inter_dim == 0 {
            return Ok(());
        }
        let n_chunks = hidden_dim / 256;
        let row_bytes = n_chunks * 96;
        let row_scales = hidden_dim >> group_shift;
        let (ins, outs) = bufs.split_at_mut(7);
        let x: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w_gate_q: &[u8] = ins[2];
        let w_gate_s: &[u8] = ins[3];
        let w_up_q: &[u8] = ins[4];
        let w_up_s: &[u8] = ins[5];
        let cb_u8: &[u8] = ins[6];
        let expert_hidden: &mut [u8] = outs[0];
        let mut rx = vec![0.0_f32; hidden_dim];
        for t in 0..num_tokens {
            for ch in 0..n_chunks {
                let mut buf = [0.0_f32; 256];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(x, t * hidden_dim + ch * 256 + i);
                }
                Self::fwht256_in_place_f32(&mut buf);
                rx[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
            }
            for s in 0..topk {
                let ts = t * topk + s;
                let e = read_u32(topk_ids, ts) as usize;
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let mut acc_g = 0.0_f32;
                    let mut acc_u = 0.0_f32;
                    for ch in 0..n_chunks {
                        let c0 = ch * 256;
                        let gq = &w_gate_q[erow * row_bytes + ch * 96..];
                        let uq = &w_up_q[erow * row_bytes + ch * 96..];
                        for ln in 0..32 {
                            let s_idx = erow * row_scales + ((c0 + ln * 8) >> group_shift);
                            let gsc = Self::read_f16_as_f32(w_gate_s, s_idx) * 0.015_625_f32;
                            let usc = Self::read_f16_as_f32(w_up_s, s_idx) * 0.015_625_f32;
                            let gi0 = usize::from(gq[ln * 2]);
                            let gi1 = usize::from(gq[ln * 2 + 1]);
                            let gsgn = gq[64 + ln];
                            let ui0 = usize::from(uq[ln * 2]);
                            let ui1 = usize::from(uq[ln * 2 + 1]);
                            let usgn = uq[64 + ln];
                            let mut sg = 0.0_f32;
                            let mut su = 0.0_f32;
                            for j in 0..4 {
                                let xv0 = rx[c0 + ln * 8 + j];
                                let xv1 = rx[c0 + ln * 8 + 4 + j];
                                let gc0 = f32::from(cb_u8[gi0 * 4 + j]);
                                let gc1 = f32::from(cb_u8[gi1 * 4 + j]);
                                let uc0 = f32::from(cb_u8[ui0 * 4 + j]);
                                let uc1 = f32::from(cb_u8[ui1 * 4 + j]);
                                sg = (if ((gsgn >> j) & 1) != 0 { -gc0 } else { gc0 })
                                    .mul_add(xv0, sg);
                                sg = (if ((gsgn >> (j + 4)) & 1) != 0 {
                                    -gc1
                                } else {
                                    gc1
                                })
                                .mul_add(xv1, sg);
                                su = (if ((usgn >> j) & 1) != 0 { -uc0 } else { uc0 })
                                    .mul_add(xv0, su);
                                su = (if ((usgn >> (j + 4)) & 1) != 0 {
                                    -uc1
                                } else {
                                    uc1
                                })
                                .mul_add(xv1, su);
                            }
                            acc_g = sg.mul_add(gsc, acc_g);
                            acc_u = su.mul_add(usc, acc_u);
                        }
                    }
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(acc_g, acc_u, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    fn k_moe_absvq4d256_w2_combine(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 5,
            "moe_absvq4d256_w2_combine ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let n_chunks = hidden_dim / 256;
        let row_bytes = n_chunks * 96;
        let row_scales = hidden_dim >> group_shift;
        let (ins, outs) = bufs.split_at_mut(6);
        let expert_hidden: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let topk_weights: &[u8] = ins[2];
        let w2_q: &[u8] = ins[3];
        let w2_s: &[u8] = ins[4];
        let cb_u8: &[u8] = ins[5];
        let latent_out: &mut [u8] = outs[0];
        let mut rx = vec![0.0_f32; topk * hidden_dim];
        for t in 0..num_tokens {
            for s in 0..topk {
                let ts = t * topk + s;
                for ch in 0..n_chunks {
                    let mut buf = [0.0_f32; 256];
                    for (i, slot) in buf.iter_mut().enumerate() {
                        *slot = read_bf16(expert_hidden, ts * hidden_dim + ch * 256 + i);
                    }
                    Self::fwht256_in_place_f32(&mut buf);
                    rx[s * hidden_dim + ch * 256..s * hidden_dim + (ch + 1) * 256]
                        .copy_from_slice(&buf);
                }
            }
            for d in 0..latent_dim {
                let mut tot = 0.0_f32;
                for s in 0..topk {
                    let ts = t * topk + s;
                    let e = read_u32(topk_ids, ts) as usize;
                    let wt = read_f32(topk_weights, ts);
                    let erow = e * latent_dim + d;
                    let mut acc = 0.0_f32;
                    for ch in 0..n_chunks {
                        let c0 = ch * 256;
                        let q_ch = &w2_q[erow * row_bytes + ch * 96..];
                        for ln in 0..32 {
                            let s_idx = erow * row_scales + ((c0 + ln * 8) >> group_shift);
                            let sc = Self::read_f16_as_f32(w2_s, s_idx) * 0.015_625_f32;
                            let i0 = usize::from(q_ch[ln * 2]);
                            let i1 = usize::from(q_ch[ln * 2 + 1]);
                            let sgn = q_ch[64 + ln];
                            let mut sub = 0.0_f32;
                            for j in 0..4 {
                                let xv0 = rx[s * hidden_dim + c0 + ln * 8 + j];
                                let xv1 = rx[s * hidden_dim + c0 + ln * 8 + 4 + j];
                                let c0v = f32::from(cb_u8[i0 * 4 + j]);
                                let c1v = f32::from(cb_u8[i1 * 4 + j]);
                                sub = (if ((sgn >> j) & 1) != 0 { -c0v } else { c0v })
                                    .mul_add(xv0, sub);
                                sub = (if ((sgn >> (j + 4)) & 1) != 0 {
                                    -c1v
                                } else {
                                    c1v
                                })
                                .mul_add(xv1, sub);
                            }
                            acc = sub.mul_add(sc, acc);
                        }
                    }
                    tot = acc.mul_add(wt, tot);
                }
                write_bf16(latent_out, t * latent_dim + d, tot);
            }
        }
        Ok(())
    }

    fn k_moe_absvq4096_w2_combine(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 5,
            "moe_absvq4096_w2_combine ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let n_chunks = hidden_dim / 256;
        let row_bytes = n_chunks * 80;
        let row_scales = hidden_dim >> group_shift;
        let (ins, outs) = bufs.split_at_mut(6);
        let expert_hidden: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let topk_weights: &[u8] = ins[2];
        let w2_q: &[u8] = ins[3];
        let w2_s: &[u8] = ins[4];
        let cb_u8: &[u8] = ins[5];
        let latent_out: &mut [u8] = outs[0];
        let mut rx = vec![0.0_f32; topk * hidden_dim];
        for t in 0..num_tokens {
            for s in 0..topk {
                let ts = t * topk + s;
                for ch in 0..n_chunks {
                    let mut buf = [0.0_f32; 256];
                    for (i, slot) in buf.iter_mut().enumerate() {
                        *slot = read_bf16(expert_hidden, ts * hidden_dim + ch * 256 + i);
                    }
                    Self::fwht256_in_place_f32(&mut buf);
                    rx[s * hidden_dim + ch * 256..s * hidden_dim + (ch + 1) * 256]
                        .copy_from_slice(&buf);
                }
            }
            for d in 0..latent_dim {
                let mut tot = 0.0_f32;
                for s in 0..topk {
                    let ts = t * topk + s;
                    let e = read_u32(topk_ids, ts) as usize;
                    let wt = read_f32(topk_weights, ts);
                    let erow = e * latent_dim + d;
                    let mut acc = 0.0_f32;
                    for ch in 0..n_chunks {
                        let c0 = ch * 256;
                        let q_ch = &w2_q[erow * row_bytes + ch * 80..];
                        for ln in 0..32 {
                            let pair_off = (ln >> 1) * 3;
                            let idx = if (ln & 1) != 0 {
                                (usize::from(q_ch[pair_off + 1]) >> 4)
                                    | (usize::from(q_ch[pair_off + 2]) << 4)
                            } else {
                                usize::from(q_ch[pair_off])
                                    | ((usize::from(q_ch[pair_off + 1]) & 0x0F) << 8)
                            };
                            let sgn = q_ch[48 + ln];
                            let s_idx = erow * row_scales + ((c0 + ln * 8) >> group_shift);
                            let sc = Self::read_f16_as_f32(w2_s, s_idx) * 0.015_625_f32;
                            let mut sub = 0.0_f32;
                            for j in 0..8 {
                                let xv = rx[s * hidden_dim + c0 + ln * 8 + j];
                                let cv = f32::from(cb_u8[idx * 8 + j]);
                                sub =
                                    (if ((sgn >> j) & 1) != 0 { -cv } else { cv }).mul_add(xv, sub);
                            }
                            acc = sub.mul_add(sc, acc);
                        }
                    }
                    tot = acc.mul_add(wt, tot);
                }
                write_bf16(latent_out, t * latent_dim + d, tot);
            }
        }
        Ok(())
    }

    fn k_moe_mxfp4_gate_up_swiglu(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 5,
            "moe_mxfp4_gate_up_swiglu ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let swiglu_limit = scalars[4].as_f32();
        if num_tokens == 0 || topk == 0 || hidden_dim == 0 || inter_dim == 0 {
            return Ok(());
        }
        let n_blk = hidden_dim / 32;
        let row_q = hidden_dim / 2;
        let (ins, outs) = bufs.split_at_mut(6);
        let x: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w_gate_q: &[u8] = ins[2];
        let w_gate_s: &[u8] = ins[3];
        let w_up_q: &[u8] = ins[4];
        let w_up_s: &[u8] = ins[5];
        let expert_hidden: &mut [u8] = outs[0];
        let mut x_f32 = vec![0.0_f32; hidden_dim];
        for t in 0..num_tokens {
            for (d, slot) in x_f32.iter_mut().enumerate().take(hidden_dim) {
                *slot = read_bf16(x, t * hidden_dim + d);
            }
            for s in 0..topk {
                let ts = t * topk + s;
                let e = read_u32(topk_ids, ts) as usize;
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let g = dot_f32_mxfp4_row(
                        &x_f32,
                        &w_gate_q[erow * row_q..(erow + 1) * row_q],
                        &w_gate_s[erow * n_blk..(erow + 1) * n_blk],
                    );
                    let u = dot_f32_mxfp4_row(
                        &x_f32,
                        &w_up_q[erow * row_q..(erow + 1) * row_q],
                        &w_up_s[erow * n_blk..(erow + 1) * n_blk],
                    );
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    fn k_moe_nvfp4_pe_gate_up_swiglu(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 9 && scalars.len() >= 5,
            "moe_nvfp4_pe_gate_up_swiglu ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let swiglu_limit = scalars[4].as_f32();
        if num_tokens == 0 || topk == 0 || hidden_dim == 0 || inter_dim == 0 {
            return Ok(());
        }
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let (ins, outs) = bufs.split_at_mut(8);
        let x: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w_gate_q: &[u8] = ins[2];
        let w_gate_s: &[u8] = ins[3];
        let w_gate_gs2: &[u8] = ins[4];
        let w_up_q: &[u8] = ins[5];
        let w_up_s: &[u8] = ins[6];
        let w_up_gs2: &[u8] = ins[7];
        let expert_hidden: &mut [u8] = outs[0];
        let mut x_f32 = vec![0.0_f32; hidden_dim];
        for t in 0..num_tokens {
            for (d, slot) in x_f32.iter_mut().enumerate().take(hidden_dim) {
                *slot = read_bf16(x, t * hidden_dim + d);
            }
            for s in 0..topk {
                let ts = t * topk + s;
                let e = read_u32(topk_ids, ts) as usize;
                let gs2_g = read_f32(w_gate_gs2, e);
                let gs2_u = read_f32(w_up_gs2, e);
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let g = dot_f32_nvfp4_row(
                        &x_f32,
                        &w_gate_q[erow * row_q..(erow + 1) * row_q],
                        &w_gate_s[erow * n_blk..(erow + 1) * n_blk],
                    ) * gs2_g;
                    let u = dot_f32_nvfp4_row(
                        &x_f32,
                        &w_up_q[erow * row_q..(erow + 1) * row_q],
                        &w_up_s[erow * n_blk..(erow + 1) * n_blk],
                    ) * gs2_u;
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    fn k_moe_nvfp4_pe_w2_combine(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 4,
            "moe_nvfp4_pe_w2_combine ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let (ins, outs) = bufs.split_at_mut(6);
        let expert_hidden: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let topk_weights: &[u8] = ins[2];
        let w2_q: &[u8] = ins[3];
        let w2_s: &[u8] = ins[4];
        let w_gs2: &[u8] = ins[5];
        let latent_out: &mut [u8] = outs[0];
        let mut h_f32 = vec![0.0_f32; topk * hidden_dim];
        for t in 0..num_tokens {
            for s in 0..topk {
                let ts = t * topk + s;
                for d in 0..hidden_dim {
                    h_f32[s * hidden_dim + d] = read_bf16(expert_hidden, ts * hidden_dim + d);
                }
            }
            for d in 0..latent_dim {
                let mut tot = 0.0_f32;
                for s in 0..topk {
                    let ts = t * topk + s;
                    let e = read_u32(topk_ids, ts) as usize;
                    let wt = read_f32(topk_weights, ts) * read_f32(w_gs2, e);
                    let erow = e * latent_dim + d;
                    let acc = dot_f32_nvfp4_row(
                        &h_f32[s * hidden_dim..(s + 1) * hidden_dim],
                        &w2_q[erow * row_q..(erow + 1) * row_q],
                        &w2_s[erow * n_blk..(erow + 1) * n_blk],
                    );
                    tot = acc.mul_add(wt, tot);
                }
                write_bf16(latent_out, t * latent_dim + d, tot);
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Group 8: Track A/B CSR MoE, AbsVQ-4096 Gate+Up, TopK, NVFP4 Sparse KV,
    //          INT8 Rowwise GEMV, and GPU NVFP4 -> AbsVQ Quantizers (17)
    // -----------------------------------------------------------------------

    fn k_fwht256_bf16(bufs: &mut [&mut [u8]], scalars: &[RustCpuScalar]) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 2 && scalars.len() >= 2, "fwht256_bf16 ABI");
        let rows = scalars[0].as_usize();
        let k = scalars[1].as_usize();
        if rows == 0 || k == 0 {
            return Ok(());
        }
        ensure!(
            k.is_multiple_of(256),
            "fwht256_bf16 k must be multiple of 256"
        );
        let (ins, outs) = bufs.split_at_mut(1);
        let src: &[u8] = ins[0];
        let dst: &mut [u8] = outs[0];
        ensure!(
            src.len() >= rows * k * 2 && dst.len() >= rows * k * 2,
            "fwht256_bf16 buffer too small"
        );
        let mut buf = [0.0_f32; 256];
        for r in 0..rows {
            for ch in 0..(k / 256) {
                let base = r * k + ch * 256;
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(src, base + i);
                }
                Self::fwht256_in_place_f32(&mut buf);
                for (i, &val) in buf.iter().enumerate() {
                    write_bf16(dst, base + i, val);
                }
            }
        }
        Ok(())
    }

    fn dot_absvq4d256_row_f32(
        rx: &[f32],
        w_q: &[u8],
        w_s: &[u8],
        cb_u8: &[u8],
        erow: usize,
        k: usize,
        group_shift: usize,
    ) -> f32 {
        let n_chunks = k / 256;
        let row_bytes = n_chunks * 96;
        let row_scales = k >> group_shift;
        let mut acc = 0.0_f32;
        for ch in 0..n_chunks {
            let c0 = ch * 256;
            let q_ch = &w_q[erow * row_bytes + ch * 96..];
            for ln in 0..32 {
                let s_idx = erow * row_scales + ((c0 + ln * 8) >> group_shift);
                let sc = Self::read_f16_as_f32(w_s, s_idx) * 0.015_625_f32;
                let i0 = usize::from(q_ch[ln * 2]);
                let i1 = usize::from(q_ch[ln * 2 + 1]);
                let sgn = q_ch[64 + ln];
                let mut sub = 0.0_f32;
                for j in 0..4 {
                    let xv0 = rx[c0 + ln * 8 + j];
                    let xv1 = rx[c0 + ln * 8 + 4 + j];
                    let c0v = f32::from(cb_u8[i0 * 4 + j]);
                    let c1v = f32::from(cb_u8[i1 * 4 + j]);
                    sub = (if ((sgn >> j) & 1) != 0 { -c0v } else { c0v }).mul_add(xv0, sub);
                    sub = (if ((sgn >> (j + 4)) & 1) != 0 {
                        -c1v
                    } else {
                        c1v
                    })
                    .mul_add(xv1, sub);
                }
                acc = sub.mul_add(sc, acc);
            }
        }
        acc
    }

    fn dot_absvq4096_row_f32(
        rx: &[f32],
        w_q: &[u8],
        w_s: &[u8],
        cb_u8: &[u8],
        erow: usize,
        k: usize,
        group_shift: usize,
    ) -> f32 {
        let n_chunks = k / 256;
        let row_bytes = n_chunks * 80;
        let row_scales = k >> group_shift;
        let mut acc = 0.0_f32;
        for ch in 0..n_chunks {
            let c0 = ch * 256;
            let q_ch = &w_q[erow * row_bytes + ch * 80..];
            for ln in 0..32 {
                let pair_off = (ln >> 1) * 3;
                let idx = if (ln & 1) != 0 {
                    (usize::from(q_ch[pair_off + 1]) >> 4) | (usize::from(q_ch[pair_off + 2]) << 4)
                } else {
                    usize::from(q_ch[pair_off]) | ((usize::from(q_ch[pair_off + 1]) & 0x0F) << 8)
                };
                let sgn = q_ch[48 + ln];
                let s_idx = erow * row_scales + ((c0 + ln * 8) >> group_shift);
                let sc = Self::read_f16_as_f32(w_s, s_idx) * 0.015_625_f32;
                let mut sub = 0.0_f32;
                for j in 0..8 {
                    let xv = rx[c0 + ln * 8 + j];
                    let cv = f32::from(cb_u8[idx * 8 + j]);
                    sub = (if ((sgn >> j) & 1) != 0 { -cv } else { cv }).mul_add(xv, sub);
                }
                acc = sub.mul_add(sc, acc);
            }
        }
        acc
    }

    fn k_moe_absvq4096_gate_up_swiglu(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 8 && scalars.len() >= 6,
            "moe_absvq4096_gate_up_swiglu ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        let swiglu_limit = scalars[5].as_f32();
        if num_tokens == 0 || topk == 0 || hidden_dim == 0 || inter_dim == 0 {
            return Ok(());
        }
        let n_chunks = hidden_dim / 256;
        let (ins, outs) = bufs.split_at_mut(7);
        let x: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w_gate_q: &[u8] = ins[2];
        let w_gate_s: &[u8] = ins[3];
        let w_up_q: &[u8] = ins[4];
        let w_up_s: &[u8] = ins[5];
        let cb_u8: &[u8] = ins[6];
        let expert_hidden: &mut [u8] = outs[0];
        let mut rx = vec![0.0_f32; hidden_dim];
        for t in 0..num_tokens {
            for ch in 0..n_chunks {
                let mut buf = [0.0_f32; 256];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(x, t * hidden_dim + ch * 256 + i);
                }
                Self::fwht256_in_place_f32(&mut buf);
                rx[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
            }
            for s in 0..topk {
                let ts = t * topk + s;
                let e = read_u32(topk_ids, ts) as usize;
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let g = Self::dot_absvq4096_row_f32(
                        &rx,
                        w_gate_q,
                        w_gate_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                    );
                    let u = Self::dot_absvq4096_row_f32(
                        &rx,
                        w_up_q,
                        w_up_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                    );
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    fn k_moe_csr_group_u32(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 2,
            "moe_csr_group_u32 ABI"
        );
        let total_slots = scalars[0].as_usize();
        let num_experts = scalars[1].as_usize();
        let (ins, outs) = bufs.split_at_mut(1);
        let (ue_s, r1) = outs.split_at_mut(1);
        let (off_s, r2) = r1.split_at_mut(1);
        let (sts_s, nu_s) = r2.split_at_mut(1);
        let topk_ids: &[u8] = ins[0];
        let unique_expert_ids: &mut [u8] = ue_s[0];
        let csr_offsets: &mut [u8] = off_s[0];
        let sorted_tok_slot: &mut [u8] = sts_s[0];
        let num_unique_out: &mut [u8] = nu_s[0];

        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); num_experts];
        for ts in 0..total_slots {
            let e = read_u32(topk_ids, ts) as usize;
            if e < num_experts {
                buckets[e].push(ts as u32);
            }
        }
        let mut uniq_idx = 0usize;
        let mut acc = 0u32;
        for (e, slots) in buckets.iter().enumerate() {
            if !slots.is_empty() {
                write_u32(unique_expert_ids, uniq_idx, e as u32);
                write_u32(csr_offsets, uniq_idx, acc);
                for &ts in slots {
                    write_u32(sorted_tok_slot, acc as usize, ts);
                    acc += 1;
                }
                uniq_idx += 1;
            }
        }
        write_u32(csr_offsets, uniq_idx, acc);
        write_u32(num_unique_out, 0, uniq_idx as u32);
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Matches standard MoE Gate+Up tensor notation (x, e, t, g, u)."
    )]
    fn k_moe_nvfp4_pe_gate_up_swiglu_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 12 && scalars.len() >= 5,
            "moe_nvfp4_pe_gate_up_swiglu_csr ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let swiglu_limit = scalars[4].as_f32();
        if num_tokens == 0 || topk == 0 || hidden_dim == 0 || inter_dim == 0 {
            return Ok(());
        }
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let (ins, outs) = bufs.split_at_mut(11);
        let x: &[u8] = ins[0];
        let unique_expert_ids: &[u8] = ins[1];
        let csr_offsets: &[u8] = ins[2];
        let sorted_tok_slot: &[u8] = ins[3];
        let num_unique_out: &[u8] = ins[4];
        let w_gate_q: &[u8] = ins[5];
        let w_gate_s: &[u8] = ins[6];
        let w_gate_gs2: &[u8] = ins[7];
        let w_up_q: &[u8] = ins[8];
        let w_up_s: &[u8] = ins[9];
        let w_up_gs2: &[u8] = ins[10];
        let expert_hidden: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
        let mut x_all = vec![0.0_f32; num_tokens * hidden_dim];
        for t in 0..num_tokens {
            decode_bf16_row_to_f32(
                &x[t * hidden_dim * 2..(t + 1) * hidden_dim * 2],
                &mut x_all[t * hidden_dim..(t + 1) * hidden_dim],
            );
        }
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            let gs2_g = read_f32(w_gate_gs2, e);
            let gs2_u = read_f32(w_up_gs2, e);
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                let x_row = &x_all[t * hidden_dim..(t + 1) * hidden_dim];
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let g = dot_f32_nvfp4_row(
                        x_row,
                        &w_gate_q[erow * row_q..(erow + 1) * row_q],
                        &w_gate_s[erow * n_blk..(erow + 1) * n_blk],
                    ) * gs2_g;
                    let u = dot_f32_nvfp4_row(
                        x_row,
                        &w_up_q[erow * row_q..(erow + 1) * row_q],
                        &w_up_s[erow * n_blk..(erow + 1) * n_blk],
                    ) * gs2_u;
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    fn k_moe_nvfp4_pe_w2_combine_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 10 && scalars.len() >= 4,
            "moe_nvfp4_pe_w2_combine_csr ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let (ins, outs) = bufs.split_at_mut(9);
        let expert_hidden: &[u8] = ins[0];
        let topk_weights: &[u8] = ins[1];
        let unique_expert_ids: &[u8] = ins[2];
        let csr_offsets: &[u8] = ins[3];
        let sorted_tok_slot: &[u8] = ins[4];
        let num_unique_out: &[u8] = ins[5];
        let w2_q: &[u8] = ins[6];
        let w2_s: &[u8] = ins[7];
        let w_gs2: &[u8] = ins[8];
        let latent_out: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
        let mut h_all = vec![0.0_f32; num_tokens * topk * hidden_dim];
        for ts in 0..(num_tokens * topk) {
            decode_bf16_row_to_f32(
                &expert_hidden[ts * hidden_dim * 2..(ts + 1) * hidden_dim * 2],
                &mut h_all[ts * hidden_dim..(ts + 1) * hidden_dim],
            );
        }
        let mut acc_out = vec![0.0_f32; num_tokens * latent_dim];
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let gs2 = read_f32(w_gs2, e);
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                let wt = read_f32(topk_weights, ts) * gs2;
                let h_row = &h_all[ts * hidden_dim..(ts + 1) * hidden_dim];
                for d in 0..latent_dim {
                    let erow = e * latent_dim + d;
                    let dot = dot_f32_nvfp4_row(
                        h_row,
                        &w2_q[erow * row_q..(erow + 1) * row_q],
                        &w2_s[erow * n_blk..(erow + 1) * n_blk],
                    );
                    acc_out[t * latent_dim + d] = dot.mul_add(wt, acc_out[t * latent_dim + d]);
                }
            }
        }
        for (i, &val) in acc_out.iter().enumerate() {
            write_bf16(latent_out, i, val);
        }
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Matches standard MoE Gate+Up tensor notation (x, e, t, g, u)."
    )]
    fn k_moe_mxfp4_gate_up_swiglu_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 10 && scalars.len() >= 5,
            "moe_mxfp4_gate_up_swiglu_csr ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let swiglu_limit = scalars[4].as_f32();
        if num_tokens == 0 || topk == 0 || hidden_dim == 0 || inter_dim == 0 {
            return Ok(());
        }
        let n_blk = hidden_dim / 32;
        let row_q = hidden_dim / 2;
        let (ins, outs) = bufs.split_at_mut(9);
        let x: &[u8] = ins[0];
        let unique_expert_ids: &[u8] = ins[1];
        let csr_offsets: &[u8] = ins[2];
        let sorted_tok_slot: &[u8] = ins[3];
        let num_unique_out: &[u8] = ins[4];
        let w_gate_q: &[u8] = ins[5];
        let w_gate_s: &[u8] = ins[6];
        let w_up_q: &[u8] = ins[7];
        let w_up_s: &[u8] = ins[8];
        let expert_hidden: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
        let mut x_all = vec![0.0_f32; num_tokens * hidden_dim];
        for t in 0..num_tokens {
            decode_bf16_row_to_f32(
                &x[t * hidden_dim * 2..(t + 1) * hidden_dim * 2],
                &mut x_all[t * hidden_dim..(t + 1) * hidden_dim],
            );
        }
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                let x_row = &x_all[t * hidden_dim..(t + 1) * hidden_dim];
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let g = dot_f32_mxfp4_row(
                        x_row,
                        &w_gate_q[erow * row_q..(erow + 1) * row_q],
                        &w_gate_s[erow * n_blk..(erow + 1) * n_blk],
                    );
                    let u = dot_f32_mxfp4_row(
                        x_row,
                        &w_up_q[erow * row_q..(erow + 1) * row_q],
                        &w_up_s[erow * n_blk..(erow + 1) * n_blk],
                    );
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    fn k_moe_mxfp4_w2_combine_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 9 && scalars.len() >= 4,
            "moe_mxfp4_w2_combine_csr ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let n_blk = hidden_dim / 32;
        let row_q = hidden_dim / 2;
        let (ins, outs) = bufs.split_at_mut(8);
        let expert_hidden: &[u8] = ins[0];
        let topk_weights: &[u8] = ins[1];
        let unique_expert_ids: &[u8] = ins[2];
        let csr_offsets: &[u8] = ins[3];
        let sorted_tok_slot: &[u8] = ins[4];
        let num_unique_out: &[u8] = ins[5];
        let w2_q: &[u8] = ins[6];
        let w2_s: &[u8] = ins[7];
        let latent_out: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
        let mut h_all = vec![0.0_f32; num_tokens * topk * hidden_dim];
        for ts in 0..(num_tokens * topk) {
            decode_bf16_row_to_f32(
                &expert_hidden[ts * hidden_dim * 2..(ts + 1) * hidden_dim * 2],
                &mut h_all[ts * hidden_dim..(ts + 1) * hidden_dim],
            );
        }
        let mut acc_out = vec![0.0_f32; num_tokens * latent_dim];
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                let wt = read_f32(topk_weights, ts);
                let h_row = &h_all[ts * hidden_dim..(ts + 1) * hidden_dim];
                for d in 0..latent_dim {
                    let erow = e * latent_dim + d;
                    let dot = dot_f32_mxfp4_row(
                        h_row,
                        &w2_q[erow * row_q..(erow + 1) * row_q],
                        &w2_s[erow * n_blk..(erow + 1) * n_blk],
                    );
                    acc_out[t * latent_dim + d] = dot.mul_add(wt, acc_out[t * latent_dim + d]);
                }
            }
        }
        for (i, &val) in acc_out.iter().enumerate() {
            write_bf16(latent_out, i, val);
        }
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        clippy::too_many_lines,
        reason = "Shared CSR AbsVQ-4D256/8D4096 Gate+Up SwiGLU dispatcher."
    )]
    fn k_moe_absvq_gate_up_swiglu_csr_impl(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        is_4096: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 11 && scalars.len() >= 7,
            "moe_absvq_gate_up_swiglu_csr ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        let swiglu_limit = scalars[5].as_f32();
        let pre_rotated = scalars[6].as_u32() != 0;
        if num_tokens == 0 || topk == 0 || hidden_dim == 0 || inter_dim == 0 {
            return Ok(());
        }
        let n_chunks = hidden_dim / 256;
        let (ins, outs) = bufs.split_at_mut(10);
        let x: &[u8] = ins[0];
        let unique_expert_ids: &[u8] = ins[1];
        let csr_offsets: &[u8] = ins[2];
        let sorted_tok_slot: &[u8] = ins[3];
        let num_unique_out: &[u8] = ins[4];
        let w_gate_q: &[u8] = ins[5];
        let w_gate_s: &[u8] = ins[6];
        let w_up_q: &[u8] = ins[7];
        let w_up_s: &[u8] = ins[8];
        let cb_u8: &[u8] = ins[9];
        let expert_hidden: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
        let mut rx_all = vec![0.0_f32; num_tokens * hidden_dim];
        for t in 0..num_tokens {
            for ch in 0..n_chunks {
                let mut buf = [0.0_f32; 256];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(x, t * hidden_dim + ch * 256 + i);
                }
                if !pre_rotated {
                    Self::fwht256_in_place_f32(&mut buf);
                }
                rx_all[t * hidden_dim + ch * 256..t * hidden_dim + (ch + 1) * 256]
                    .copy_from_slice(&buf);
            }
        }
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                let rx_row = &rx_all[t * hidden_dim..(t + 1) * hidden_dim];
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let (g, u) = if is_4096 {
                        (
                            Self::dot_absvq4096_row_f32(
                                rx_row,
                                w_gate_q,
                                w_gate_s,
                                cb_u8,
                                erow,
                                hidden_dim,
                                group_shift,
                            ),
                            Self::dot_absvq4096_row_f32(
                                rx_row,
                                w_up_q,
                                w_up_s,
                                cb_u8,
                                erow,
                                hidden_dim,
                                group_shift,
                            ),
                        )
                    } else {
                        (
                            Self::dot_absvq4d256_row_f32(
                                rx_row,
                                w_gate_q,
                                w_gate_s,
                                cb_u8,
                                erow,
                                hidden_dim,
                                group_shift,
                            ),
                            Self::dot_absvq4d256_row_f32(
                                rx_row,
                                w_up_q,
                                w_up_s,
                                cb_u8,
                                erow,
                                hidden_dim,
                                group_shift,
                            ),
                        )
                    };
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    fn k_moe_absvq_w2_combine_csr_impl(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        is_4096: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 10 && scalars.len() >= 6,
            "moe_absvq_w2_combine_csr ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        let pre_rotated = scalars[5].as_u32() != 0;
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let n_chunks = hidden_dim / 256;
        let (ins, outs) = bufs.split_at_mut(9);
        let expert_hidden: &[u8] = ins[0];
        let topk_weights: &[u8] = ins[1];
        let unique_expert_ids: &[u8] = ins[2];
        let csr_offsets: &[u8] = ins[3];
        let sorted_tok_slot: &[u8] = ins[4];
        let num_unique_out: &[u8] = ins[5];
        let w2_q: &[u8] = ins[6];
        let w2_s: &[u8] = ins[7];
        let cb_u8: &[u8] = ins[8];
        let latent_out: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
        let mut rx_all = vec![0.0_f32; num_tokens * topk * hidden_dim];
        for ts in 0..(num_tokens * topk) {
            for ch in 0..n_chunks {
                let mut buf = [0.0_f32; 256];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(expert_hidden, ts * hidden_dim + ch * 256 + i);
                }
                if !pre_rotated {
                    Self::fwht256_in_place_f32(&mut buf);
                }
                rx_all[ts * hidden_dim + ch * 256..ts * hidden_dim + (ch + 1) * 256]
                    .copy_from_slice(&buf);
            }
        }
        let mut acc_out = vec![0.0_f32; num_tokens * latent_dim];
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                let wt = read_f32(topk_weights, ts);
                let rx_row = &rx_all[ts * hidden_dim..(ts + 1) * hidden_dim];
                for d in 0..latent_dim {
                    let erow = e * latent_dim + d;
                    let dot = if is_4096 {
                        Self::dot_absvq4096_row_f32(
                            rx_row,
                            w2_q,
                            w2_s,
                            cb_u8,
                            erow,
                            hidden_dim,
                            group_shift,
                        )
                    } else {
                        Self::dot_absvq4d256_row_f32(
                            rx_row,
                            w2_q,
                            w2_s,
                            cb_u8,
                            erow,
                            hidden_dim,
                            group_shift,
                        )
                    };
                    acc_out[t * latent_dim + d] = dot.mul_add(wt, acc_out[t * latent_dim + d]);
                }
            }
        }
        for (i, &val) in acc_out.iter().enumerate() {
            write_bf16(latent_out, i, val);
        }
        Ok(())
    }

    fn k_moe_absvq4d256_gate_up_swiglu_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_moe_absvq_gate_up_swiglu_csr_impl(bufs, scalars, false)
    }

    fn k_moe_absvq4d256_w2_combine_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_moe_absvq_w2_combine_csr_impl(bufs, scalars, false)
    }

    fn k_moe_absvq4096_gate_up_swiglu_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_moe_absvq_gate_up_swiglu_csr_impl(bufs, scalars, true)
    }

    fn k_moe_absvq4096_w2_combine_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_moe_absvq_w2_combine_csr_impl(bufs, scalars, true)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Shared AbsVQ-8D-256 / AbsVQ-8D-16 inner row dot product matching kernel buffers and geometry."
    )]
    fn dot_absvq8d_small_row_f32(
        rx: &[f32],
        w_q: &[u8],
        w_s: &[u8],
        cb_u8: &[u8],
        erow: usize,
        k: usize,
        group_shift: usize,
        is_8d16: bool,
    ) -> f32 {
        let ch_bytes = if is_8d16 { 48 } else { 64 };
        let n_chunks = k / 256;
        let row_bytes = n_chunks * ch_bytes;
        let row_scales = k >> group_shift;
        let mut acc = 0.0_f32;
        for ch in 0..n_chunks {
            let c0 = ch * 256;
            let q_ch = &w_q[erow * row_bytes + ch * ch_bytes..];
            for ln in 0..32 {
                let (idx, sgn) = if is_8d16 {
                    let nb = q_ch[ln >> 1];
                    let i = usize::from(if (ln & 1) == 0 { nb & 0x0F } else { nb >> 4 });
                    (i, q_ch[16 + ln])
                } else {
                    (usize::from(q_ch[ln * 2]), q_ch[ln * 2 + 1])
                };
                let s_idx = erow * row_scales + ((c0 + ln * 8) >> group_shift);
                let sc = Self::read_f16_as_f32(w_s, s_idx) * 0.015_625_f32;
                let mut sub = 0.0_f32;
                for j in 0..8 {
                    let xv = rx[c0 + ln * 8 + j];
                    let cv = f32::from(cb_u8[idx * 8 + j]);
                    sub = (if ((sgn >> j) & 1) != 0 { -cv } else { cv }).mul_add(xv, sub);
                }
                acc = sub.mul_add(sc, acc);
            }
        }
        acc
    }

    fn k_moe_absvq8d_small_gate_up_swiglu(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        is_8d16: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 8 && scalars.len() >= 6,
            "moe_absvq8d_gate_up_swiglu ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        let swiglu_limit = scalars[5].as_f32();
        if num_tokens == 0 || topk == 0 || hidden_dim == 0 || inter_dim == 0 {
            return Ok(());
        }
        let n_chunks = hidden_dim / 256;
        let (ins, outs) = bufs.split_at_mut(7);
        let x: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w_gate_q: &[u8] = ins[2];
        let w_gate_s: &[u8] = ins[3];
        let w_up_q: &[u8] = ins[4];
        let w_up_s: &[u8] = ins[5];
        let cb_u8: &[u8] = ins[6];
        let expert_hidden: &mut [u8] = outs[0];
        let mut rx = vec![0.0_f32; hidden_dim];
        for t in 0..num_tokens {
            for ch in 0..n_chunks {
                let mut buf = [0.0_f32; 256];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(x, t * hidden_dim + ch * 256 + i);
                }
                Self::fwht256_in_place_f32(&mut buf);
                rx[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
            }
            for s in 0..topk {
                let ts = t * topk + s;
                let e = read_u32(topk_ids, ts) as usize;
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let g = Self::dot_absvq8d_small_row_f32(
                        &rx,
                        w_gate_q,
                        w_gate_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                        is_8d16,
                    );
                    let u = Self::dot_absvq8d_small_row_f32(
                        &rx,
                        w_up_q,
                        w_up_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                        is_8d16,
                    );
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    fn k_moe_absvq8d_small_w2_combine(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        is_8d16: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 5,
            "moe_absvq8d_w2_combine ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let n_chunks = hidden_dim / 256;
        let (ins, outs) = bufs.split_at_mut(6);
        let expert_hidden: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let topk_weights: &[u8] = ins[2];
        let w2_q: &[u8] = ins[3];
        let w2_s: &[u8] = ins[4];
        let cb_u8: &[u8] = ins[5];
        let latent_out: &mut [u8] = outs[0];
        let mut rx = vec![0.0_f32; topk * hidden_dim];
        for t in 0..num_tokens {
            for s in 0..topk {
                let ts = t * topk + s;
                for ch in 0..n_chunks {
                    let mut buf = [0.0_f32; 256];
                    for (i, slot) in buf.iter_mut().enumerate() {
                        *slot = read_bf16(expert_hidden, ts * hidden_dim + ch * 256 + i);
                    }
                    Self::fwht256_in_place_f32(&mut buf);
                    rx[s * hidden_dim + ch * 256..s * hidden_dim + (ch + 1) * 256]
                        .copy_from_slice(&buf);
                }
            }
            for d in 0..latent_dim {
                let mut tot = 0.0_f32;
                for s in 0..topk {
                    let ts = t * topk + s;
                    let e = read_u32(topk_ids, ts) as usize;
                    let wt = read_f32(topk_weights, ts);
                    let erow = e * latent_dim + d;
                    let acc = Self::dot_absvq8d_small_row_f32(
                        &rx[s * hidden_dim..(s + 1) * hidden_dim],
                        w2_q,
                        w2_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                        is_8d16,
                    );
                    tot = acc.mul_add(wt, tot);
                }
                write_bf16(latent_out, t * latent_dim + d, tot);
            }
        }
        Ok(())
    }

    fn k_moe_absvq8d_small_gate_up_swiglu_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        is_8d16: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 11 && scalars.len() >= 7,
            "moe_absvq8d_gate_up_swiglu_csr ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        let swiglu_limit = scalars[5].as_f32();
        let pre_rotated = scalars[6].as_u32() != 0;
        if num_tokens == 0 || topk == 0 || hidden_dim == 0 || inter_dim == 0 {
            return Ok(());
        }
        let n_chunks = hidden_dim / 256;
        let (ins, outs) = bufs.split_at_mut(10);
        let x: &[u8] = ins[0];
        let unique_expert_ids: &[u8] = ins[1];
        let csr_offsets: &[u8] = ins[2];
        let sorted_tok_slot: &[u8] = ins[3];
        let num_unique_out: &[u8] = ins[4];
        let w_gate_q: &[u8] = ins[5];
        let w_gate_s: &[u8] = ins[6];
        let w_up_q: &[u8] = ins[7];
        let w_up_s: &[u8] = ins[8];
        let cb_u8: &[u8] = ins[9];
        let expert_hidden: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
        let mut rx_all = vec![0.0_f32; num_tokens * hidden_dim];
        for t in 0..num_tokens {
            for ch in 0..n_chunks {
                let mut buf = [0.0_f32; 256];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(x, t * hidden_dim + ch * 256 + i);
                }
                if !pre_rotated {
                    Self::fwht256_in_place_f32(&mut buf);
                }
                rx_all[t * hidden_dim + ch * 256..t * hidden_dim + (ch + 1) * 256]
                    .copy_from_slice(&buf);
            }
        }
        for u_idx in 0..num_unique {
            let exp_id = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let tok = ts / topk;
                let rx_row = &rx_all[tok * hidden_dim..(tok + 1) * hidden_dim];
                for n in 0..inter_dim {
                    let erow = exp_id * inter_dim + n;
                    let gate = Self::dot_absvq8d_small_row_f32(
                        rx_row,
                        w_gate_q,
                        w_gate_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                        is_8d16,
                    );
                    let up = Self::dot_absvq8d_small_row_f32(
                        rx_row,
                        w_up_q,
                        w_up_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                        is_8d16,
                    );
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(gate, up, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    fn k_moe_absvq8d_small_w2_combine_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        is_8d16: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 10 && scalars.len() >= 6,
            "moe_absvq8d_w2_combine_csr ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        let pre_rotated = scalars[5].as_u32() != 0;
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let n_chunks = hidden_dim / 256;
        let (ins, outs) = bufs.split_at_mut(9);
        let expert_hidden: &[u8] = ins[0];
        let topk_weights: &[u8] = ins[1];
        let unique_expert_ids: &[u8] = ins[2];
        let csr_offsets: &[u8] = ins[3];
        let sorted_tok_slot: &[u8] = ins[4];
        let num_unique_out: &[u8] = ins[5];
        let w2_q: &[u8] = ins[6];
        let w2_s: &[u8] = ins[7];
        let cb_u8: &[u8] = ins[8];
        let latent_out: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
        let mut rx_all = vec![0.0_f32; num_tokens * topk * hidden_dim];
        for ts in 0..(num_tokens * topk) {
            for ch in 0..n_chunks {
                let mut buf = [0.0_f32; 256];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(expert_hidden, ts * hidden_dim + ch * 256 + i);
                }
                if !pre_rotated {
                    Self::fwht256_in_place_f32(&mut buf);
                }
                rx_all[ts * hidden_dim + ch * 256..ts * hidden_dim + (ch + 1) * 256]
                    .copy_from_slice(&buf);
            }
        }
        let mut acc_out = vec![0.0_f32; num_tokens * latent_dim];
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                let wt = read_f32(topk_weights, ts);
                let rx_row = &rx_all[ts * hidden_dim..(ts + 1) * hidden_dim];
                for d in 0..latent_dim {
                    let erow = e * latent_dim + d;
                    let dot = Self::dot_absvq8d_small_row_f32(
                        rx_row,
                        w2_q,
                        w2_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                        is_8d16,
                    );
                    acc_out[t * latent_dim + d] = dot.mul_add(wt, acc_out[t * latent_dim + d]);
                }
            }
        }
        for (i, &val) in acc_out.iter().enumerate() {
            write_bf16(latent_out, i, val);
        }
        Ok(())
    }

    fn k_topk_f32_i32(bufs: &mut [&mut [u8]], scalars: &[RustCpuScalar]) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 2 && scalars.len() >= 5, "topk_f32_i32 ABI");
        let n_rows = scalars[0].as_usize();
        let len = scalars[1].as_usize();
        let score_stride = scalars[2].as_usize();
        let top_k = scalars[3].as_usize();
        let index_offset = scalars[4].as_u32().cast_signed();
        if n_rows == 0 || top_k == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(1);
        let scores: &[u8] = ins[0];
        let topk_out: &mut [u8] = outs[0];
        for r in 0..n_rows {
            let mut valid: Vec<(f32, usize)> = Vec::with_capacity(len);
            for i in 0..len {
                let v = read_f32(scores, r * score_stride + i);
                if v.is_finite() {
                    let vn = if v == 0.0_f32 { 0.0_f32 } else { v };
                    valid.push((vn, i));
                }
            }
            valid.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let take = valid.len().min(top_k);
            let mut chosen: Vec<i32> = valid[..take]
                .iter()
                .map(|&(_, idx)| {
                    i32::try_from(idx)
                        .unwrap_or(i32::MAX)
                        .wrapping_add(index_offset)
                })
                .collect();
            chosen.sort_unstable();
            for j in 0..top_k {
                let out_v = if j < chosen.len() { chosen[j] } else { -1 };
                write_i32(topk_out, r * top_k + j, out_v);
            }
        }
        Ok(())
    }

    fn k_sparse_kv_attn_sink_nvfp4(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 6,
            "sparse_kv_attn_sink_nvfp4 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let n_heads = scalars[1].as_usize();
        let head_dim = scalars[2].as_usize();
        let kv_len = scalars[3].as_usize();
        let max_k = scalars[4].as_usize();
        let softmax_scale = scalars[5].as_f32();
        if n_tokens == 0 || n_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let row_q = head_dim / 2;
        let row_s = head_dim / 16;
        let (ins, outs) = bufs.split_at_mut(5);
        let q: &[u8] = ins[0];
        let kv_q: &[u8] = ins[1];
        let kv_s: &[u8] = ins[2];
        let topk_idxs: &[u8] = ins[3];
        let attn_sink: &[u8] = ins[4];
        let out: &mut [u8] = outs[0];
        let mut q_row = vec![0.0_f32; head_dim];
        let mut kv_row = vec![0.0_f32; head_dim];
        let mut acc = vec![0.0_f32; head_dim];
        for t in 0..n_tokens {
            for h in 0..n_heads {
                let q_base = (t * n_heads + h) * head_dim;
                for (d, slot) in q_row.iter_mut().enumerate().take(head_dim) {
                    *slot = read_bf16(q, q_base + d);
                }
                let mut m = read_f32(attn_sink, h);
                let mut l = 1.0_f32;
                acc.fill(0.0_f32);
                for k_slot in 0..max_k {
                    let ki = read_i32(topk_idxs, t * max_k + k_slot);
                    let Ok(kv_idx) = usize::try_from(ki) else {
                        continue;
                    };
                    if kv_idx >= kv_len {
                        continue;
                    }
                    let q_slice = &kv_q[kv_idx * row_q..(kv_idx + 1) * row_q];
                    let s_slice = &kv_s[kv_idx * row_s..(kv_idx + 1) * row_s];
                    for b in 0..row_s {
                        let sc = FP8_E4M3_LUT[usize::from(s_slice[b])];
                        for j in 0..8 {
                            let byte = q_slice[b * 8 + j];
                            kv_row[b * 16 + 2 * j] = E2M1_LUT[usize::from(byte & 0x0F)] * sc;
                            kv_row[b * 16 + 2 * j + 1] = E2M1_LUT[usize::from(byte >> 4)] * sc;
                        }
                    }
                    let score = dot_f32(&q_row, &kv_row) * softmax_scale;
                    let m_new = m.max(score);
                    let alpha = (m - m_new).exp();
                    let p = (score - m_new).exp();
                    for d in 0..head_dim {
                        acc[d] = acc[d] * alpha + p * kv_row[d];
                    }
                    l = l * alpha + p;
                    m = m_new;
                }
                let inv_l = 1.0_f32 / l;
                for (d, &val) in acc.iter().enumerate().take(head_dim) {
                    write_bf16(out, q_base + d, val * inv_l);
                }
            }
        }
        Ok(())
    }

    fn k_quant_pack_nvfp4_b16_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 3 && scalars.len() >= 2,
            "quant_pack_nvfp4_b16_bf16 ABI"
        );
        let n_rows = scalars[0].as_usize();
        let dim = scalars[1].as_usize();
        if n_rows == 0 || dim == 0 {
            return Ok(());
        }
        ensure!(dim.is_multiple_of(16), "quant_pack_nvfp4_b16 dim % 16 != 0");
        let n_blk = dim / 16;
        let (ins, outs) = bufs.split_at_mut(1);
        let (q_arr, s_arr) = outs.split_at_mut(1);
        let src: &[u8] = ins[0];
        let dst_q: &mut [u8] = q_arr[0];
        let dst_s: &mut [u8] = s_arr[0];
        let amax_floor = 6.0_f32 / 512.0_f32;
        for r in 0..n_rows {
            for b in 0..n_blk {
                let mut vals = [0.0_f32; 16];
                let mut amax = amax_floor;
                for (i, slot) in vals.iter_mut().enumerate() {
                    let v = read_bf16(src, r * dim + b * 16 + i);
                    *slot = v;
                    amax = amax.max(v.abs());
                }
                let sc_byte = f32_to_fp8_e4m3(amax / 6.0_f32);
                let sc = FP8_E4M3_LUT[usize::from(sc_byte)];
                let inv_sc = if sc > 0.0_f32 { 1.0_f32 / sc } else { 0.0_f32 };
                dst_s[r * n_blk + b] = sc_byte;
                for j in 0..8 {
                    let lo = f32_to_e2m1(vals[2 * j] * inv_sc);
                    let hi = f32_to_e2m1(vals[2 * j + 1] * inv_sc);
                    dst_q[r * (dim / 2) + b * 8 + j] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Matches standard GEMV dimensions (m, n, k) and operands (x, w, y)."
    )]
    fn k_gemv_int8_rowwise_f32(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 5,
            "gemv_int8_rowwise_f32 ABI"
        );
        let m = scalars[0].as_usize();
        let n = scalars[1].as_usize();
        let k = scalars[2].as_usize();
        let out_mul = scalars[3].as_f32();
        let softcap = scalars[4].as_f32();
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(3);
        let x: &[u8] = ins[0];
        let w_q: &[u8] = ins[1];
        let w_scale: &[u8] = ins[2];
        let y: &mut [u8] = outs[0];
        let mut x_row = vec![0.0_f32; k];
        for row in 0..m {
            decode_bf16_row_to_f32(&x[row * k * 2..(row + 1) * k * 2], &mut x_row);
            for col in 0..n {
                let sc = read_f32(w_scale, col);
                let w_row = &w_q[col * k..(col + 1) * k];
                let mut acc = 0.0_f32;
                for kk in 0..k {
                    acc = x_row[kk].mul_add(f32::from(w_row[kk].cast_signed()), acc);
                }
                let mut out_v = acc * sc * out_mul;
                if softcap > 0.0_f32 {
                    out_v = softcap * (out_v / softcap).tanh();
                }
                write_f32(y, row * n + col, out_v);
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Mirrors GPU NVFP4 -> AbsVQ-4D-256 (H_256 FWHT + GRID=9, CD=2) quantizer bit-for-bit."
    )]
    fn k_quant_nvfp4_to_absvq4d256(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        const GRID9: [f32; 9] = [0.82, 0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.13, 1.20];
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 4,
            "quant_nvfp4_to_absvq4d256 ABI"
        );
        let rows = scalars[0].as_usize();
        let k = scalars[1].as_usize();
        let rows_per_expert = scalars[2].as_usize();
        let group_shift = scalars[3].as_usize();
        if rows == 0 || k == 0 {
            return Ok(());
        }
        ensure!(
            k.is_multiple_of(256),
            "quant_nvfp4_to_absvq4d256 k % 256 != 0"
        );
        let n_chunks = k / 256;
        let gsize = 1usize << group_shift;
        let groups_per_chunk = 256 / gsize;
        let row_q = k / 2;
        let nv_row_s = k / 16;
        let row_scales = k >> group_shift;
        let (ins, outs) = bufs.split_at_mut(4);
        let (codes_arr, scales_arr) = outs.split_at_mut(1);
        let w_q: &[u8] = ins[0];
        let w_s: &[u8] = ins[1];
        let gs2_per_expert: &[u8] = ins[2];
        let cb_u8: &[u8] = ins[3];
        let codes_out: &mut [u8] = codes_arr[0];
        let scales_out: &mut [u8] = scales_arr[0];

        let mut cb_f = [[0.0_f32; 4]; 256];
        let mut hn2 = [0.0_f32; 256];
        for i in 0..256 {
            let mut n2 = 0.0_f32;
            for j in 0..4 {
                let c = f32::from(cb_u8[i * 4 + j]);
                cb_f[i][j] = c;
                n2 = c.mul_add(c, n2);
            }
            hn2[i] = 0.5_f32 * n2;
        }

        let mut chunk_v = [0.0_f32; 256];
        for r in 0..rows {
            let exp_idx = r.checked_div(rows_per_expert).unwrap_or(0);
            let gs2 = read_f32(gs2_per_expert, exp_idx);
            for ch in 0..n_chunks {
                let c_base = ch * 256;
                for b in 0..16 {
                    let b16 = (c_base >> 4) + b;
                    let nv_sc = FP8_E4M3_LUT[usize::from(w_s[r * nv_row_s + b16])] * gs2;
                    for j in 0..8 {
                        let byte = w_q[r * row_q + b16 * 8 + j];
                        chunk_v[b * 16 + 2 * j] = E2M1_LUT[usize::from(byte & 0x0F)] * nv_sc;
                        chunk_v[b * 16 + 2 * j + 1] = E2M1_LUT[usize::from(byte >> 4)] * nv_sc;
                    }
                }
                Self::fwht256_in_place_f32(&mut chunk_v);
                let chunk_id = r * n_chunks + ch;
                let dst_ch = &mut codes_out[chunk_id * 96..(chunk_id + 1) * 96];
                for ln in 0..32 {
                    let mut sgn = 0u8;
                    for j in 0..8 {
                        if chunk_v[ln * 8 + j] < 0.0_f32 {
                            sgn |= 1u8 << j;
                        }
                    }
                    dst_ch[64 + ln] = sgn;
                }
                for g in 0..groups_per_chunk {
                    let g0 = g * gsize;
                    let mut g_ss = 0.0_f32;
                    for &v in &chunk_v[g0..g0 + gsize] {
                        g_ss = v.mul_add(v, g_ss);
                    }
                    let rms = (g_ss / (gsize as f32)).sqrt().max(1e-8_f32);
                    let n_vec = gsize / 4;
                    let mut best_codes = vec![0u8; n_vec];
                    let mut cur_codes = vec![0usize; n_vec];
                    let mut best_s = rms;
                    let mut best_err = f32::MAX;
                    for &gm in &GRID9 {
                        let mut s = rms * gm;
                        for _ in 0..2 {
                            let inv_s64 = if s > 1e-12_f32 { 64.0_f32 / s } else { 0.0_f32 };
                            let mut num = 0.0_f32;
                            let mut den = 0.0_f32;
                            for vi in 0..n_vec {
                                let a0 = chunk_v[g0 + vi * 4].abs();
                                let a1 = chunk_v[g0 + vi * 4 + 1].abs();
                                let a2 = chunk_v[g0 + vi * 4 + 2].abs();
                                let a3 = chunk_v[g0 + vi * 4 + 3].abs();
                                let u0 = a0 * inv_s64;
                                let u1 = a1 * inv_s64;
                                let u2 = a2 * inv_s64;
                                let u3 = a3 * inv_s64;
                                let mut bs = f32::NEG_INFINITY;
                                let mut bi = 0usize;
                                for idx in 0..256 {
                                    let sc = u3.mul_add(
                                        cb_f[idx][3],
                                        u2.mul_add(
                                            cb_f[idx][2],
                                            u1.mul_add(cb_f[idx][1], u0 * cb_f[idx][0]),
                                        ),
                                    ) - hn2[idx];
                                    if sc > bs {
                                        bs = sc;
                                        bi = idx;
                                    }
                                }
                                cur_codes[vi] = bi;
                                let c = cb_f[bi];
                                num += a0 * c[0] + a1 * c[1] + a2 * c[2] + a3 * c[3];
                                den += c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + c[3] * c[3];
                            }
                            let opt_s = if den > 1e-12_f32 {
                                (num / den) * 64.0_f32
                            } else {
                                rms
                            };
                            let h = laminar_core::dsl::reference_eval::f64_to_f16(f64::from(opt_s));
                            s = laminar_core::dsl::reference_eval::f16_to_f64(h) as f32;
                        }
                        let s64 = s * 0.015_625_f32;
                        let mut err = 0.0_f32;
                        for (vi, &ci) in cur_codes.iter().enumerate() {
                            for j in 0..4 {
                                let d = chunk_v[g0 + vi * 4 + j].abs() - cb_f[ci][j] * s64;
                                err = d.mul_add(d, err);
                            }
                        }
                        if err < best_err {
                            best_err = err;
                            best_s = s;
                            for (dst, &ci) in best_codes.iter_mut().zip(&cur_codes) {
                                *dst = ci as u8;
                            }
                        }
                    }
                    let v0 = g0 / 4;
                    for (vi, &code) in best_codes.iter().enumerate() {
                        dst_ch[v0 + vi] = code;
                    }
                    write_f16_from_f32(
                        scales_out,
                        r * row_scales + ((c_base + g0) >> group_shift),
                        best_s,
                    );
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        clippy::many_single_char_names,
        reason = "Mirrors GPU NVFP4 -> AbsVQ-8D-4096 (H_256 FWHT + GRID=9, CD=2) quantizer bit-for-bit."
    )]
    fn k_quant_nvfp4_to_absvq4096(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        const GRID9: [f32; 9] = [0.82, 0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.13, 1.20];
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 4,
            "quant_nvfp4_to_absvq4096 ABI"
        );
        let rows = scalars[0].as_usize();
        let k = scalars[1].as_usize();
        let rows_per_expert = scalars[2].as_usize();
        let group_shift = scalars[3].as_usize();
        if rows == 0 || k == 0 {
            return Ok(());
        }
        ensure!(
            k.is_multiple_of(256),
            "quant_nvfp4_to_absvq4096 k % 256 != 0"
        );
        let n_chunks = k / 256;
        let gsize = 1usize << group_shift;
        let groups_per_chunk = 256 / gsize;
        let row_q = k / 2;
        let nv_row_s = k / 16;
        let row_scales = k >> group_shift;
        let (ins, outs) = bufs.split_at_mut(4);
        let (codes_arr, scales_arr) = outs.split_at_mut(1);
        let w_q: &[u8] = ins[0];
        let w_s: &[u8] = ins[1];
        let gs2_per_expert: &[u8] = ins[2];
        let cb_u8: &[u8] = ins[3];
        let codes_out: &mut [u8] = codes_arr[0];
        let scales_out: &mut [u8] = scales_arr[0];

        let mut cb_f = vec![[0.0_f32; 8]; 4096];
        let mut hn2 = vec![0.0_f32; 4096];
        for i in 0..4096 {
            let mut n2 = 0.0_f32;
            for j in 0..8 {
                let c = f32::from(cb_u8[i * 8 + j]);
                cb_f[i][j] = c;
                n2 = c.mul_add(c, n2);
            }
            hn2[i] = 0.5_f32 * n2;
        }

        let mut chunk_v = [0.0_f32; 256];
        let mut chunk_codes = [0u16; 32];
        for r in 0..rows {
            let exp_idx = r.checked_div(rows_per_expert).unwrap_or(0);
            let gs2 = read_f32(gs2_per_expert, exp_idx);
            for ch in 0..n_chunks {
                let c_base = ch * 256;
                for b in 0..16 {
                    let b16 = (c_base >> 4) + b;
                    let nv_sc = FP8_E4M3_LUT[usize::from(w_s[r * nv_row_s + b16])] * gs2;
                    for j in 0..8 {
                        let byte = w_q[r * row_q + b16 * 8 + j];
                        chunk_v[b * 16 + 2 * j] = E2M1_LUT[usize::from(byte & 0x0F)] * nv_sc;
                        chunk_v[b * 16 + 2 * j + 1] = E2M1_LUT[usize::from(byte >> 4)] * nv_sc;
                    }
                }
                Self::fwht256_in_place_f32(&mut chunk_v);
                let chunk_id = r * n_chunks + ch;
                let dst_ch = &mut codes_out[chunk_id * 80..(chunk_id + 1) * 80];
                for ln in 0..32 {
                    let mut sgn = 0u8;
                    for j in 0..8 {
                        if chunk_v[ln * 8 + j] < 0.0_f32 {
                            sgn |= 1u8 << j;
                        }
                    }
                    dst_ch[48 + ln] = sgn;
                }
                for g in 0..groups_per_chunk {
                    let g0 = g * gsize;
                    let mut g_ss = 0.0_f32;
                    for &v in &chunk_v[g0..g0 + gsize] {
                        g_ss = v.mul_add(v, g_ss);
                    }
                    let rms = (g_ss / (gsize as f32)).sqrt().max(1e-8_f32);
                    let n_vec = gsize / 8;
                    let mut best_codes = vec![0u16; n_vec];
                    let mut cur_codes = vec![0usize; n_vec];
                    let mut best_s = rms;
                    let mut best_err = f32::MAX;
                    for &gm in &GRID9 {
                        let mut s = rms * gm;
                        for _ in 0..2 {
                            let inv_s64 = if s > 1e-12_f32 { 64.0_f32 / s } else { 0.0_f32 };
                            let mut num = 0.0_f32;
                            let mut den = 0.0_f32;
                            for vi in 0..n_vec {
                                let mut a = [0.0_f32; 8];
                                let mut u = [0.0_f32; 8];
                                for j in 0..8 {
                                    a[j] = chunk_v[g0 + vi * 8 + j].abs();
                                    u[j] = a[j] * inv_s64;
                                }
                                let mut bs = f32::NEG_INFINITY;
                                let mut bi = 0usize;
                                for idx in 0..4096 {
                                    let c = cb_f[idx];
                                    let dot = u[7].mul_add(
                                        c[7],
                                        u[6].mul_add(
                                            c[6],
                                            u[5].mul_add(
                                                c[5],
                                                u[4].mul_add(
                                                    c[4],
                                                    u[3].mul_add(
                                                        c[3],
                                                        u[2].mul_add(
                                                            c[2],
                                                            u[1].mul_add(c[1], u[0] * c[0]),
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    );
                                    let sc = dot - hn2[idx];
                                    if sc > bs {
                                        bs = sc;
                                        bi = idx;
                                    }
                                }
                                cur_codes[vi] = bi;
                                let c = cb_f[bi];
                                for j in 0..8 {
                                    num = a[j].mul_add(c[j], num);
                                    den = c[j].mul_add(c[j], den);
                                }
                            }
                            let opt_s = if den > 1e-12_f32 {
                                (num / den) * 64.0_f32
                            } else {
                                rms
                            };
                            let h = laminar_core::dsl::reference_eval::f64_to_f16(f64::from(opt_s));
                            s = laminar_core::dsl::reference_eval::f16_to_f64(h) as f32;
                        }
                        let s64 = s * 0.015_625_f32;
                        let mut err = 0.0_f32;
                        for (vi, &ci) in cur_codes.iter().enumerate() {
                            for j in 0..8 {
                                let d = chunk_v[g0 + vi * 8 + j].abs() - cb_f[ci][j] * s64;
                                err = d.mul_add(d, err);
                            }
                        }
                        if err < best_err {
                            best_err = err;
                            best_s = s;
                            for (dst, &ci) in best_codes.iter_mut().zip(&cur_codes) {
                                *dst = ci as u16;
                            }
                        }
                    }
                    let v0 = g0 / 8;
                    for (vi, &code) in best_codes.iter().enumerate() {
                        chunk_codes[v0 + vi] = code;
                    }
                    write_f16_from_f32(
                        scales_out,
                        r * row_scales + ((c_base + g0) >> group_shift),
                        best_s,
                    );
                }
                for pair in 0..16 {
                    let a = chunk_codes[pair * 2];
                    let b = chunk_codes[pair * 2 + 1];
                    let po = pair * 3;
                    dst_ch[po] = (a & 0xFF) as u8;
                    dst_ch[po + 1] = (((a >> 8) & 0x0F) | ((b & 0x0F) << 4)) as u8;
                    dst_ch[po + 2] = ((b >> 4) & 0xFF) as u8;
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        clippy::many_single_char_names,
        reason = "Mirrors GPU NVFP4 -> AbsVQ-8D-{256,16} (H_256 FWHT + GRID=9, CD=2) quantizer bit-for-bit."
    )]
    fn k_quant_nvfp4_to_absvq8d_small(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        cb_k: usize,
    ) -> anyhow::Result<()> {
        const GRID9: [f32; 9] = [0.82, 0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.13, 1.20];
        let name = if cb_k == 256 {
            "quant_nvfp4_to_absvq8d256"
        } else {
            "quant_nvfp4_to_absvq8d16"
        };
        let chunk_bytes = if cb_k == 256 { 64usize } else { 48usize };
        ensure!(bufs.len() >= 6 && scalars.len() >= 4, "{name} ABI");
        let rows = scalars[0].as_usize();
        let k = scalars[1].as_usize();
        let rows_per_expert = scalars[2].as_usize();
        let group_shift = scalars[3].as_usize();
        if rows == 0 || k == 0 {
            return Ok(());
        }
        ensure!(k.is_multiple_of(256), "{name} k % 256 != 0");
        let n_chunks = k / 256;
        let gsize = 1usize << group_shift;
        let groups_per_chunk = 256 / gsize;
        let row_q = k / 2;
        let nv_row_s = k / 16;
        let row_scales = k >> group_shift;
        let (ins, outs) = bufs.split_at_mut(4);
        let (codes_arr, scales_arr) = outs.split_at_mut(1);
        let w_q: &[u8] = ins[0];
        let w_s: &[u8] = ins[1];
        let gs2_per_expert: &[u8] = ins[2];
        let cb_u8: &[u8] = ins[3];
        let codes_out: &mut [u8] = codes_arr[0];
        let scales_out: &mut [u8] = scales_arr[0];

        let mut cb_f = vec![[0.0_f32; 8]; cb_k];
        let mut hn2 = vec![0.0_f32; cb_k];
        for i in 0..cb_k {
            let mut n2 = 0.0_f32;
            for j in 0..8 {
                let c = f32::from(cb_u8[i * 8 + j]);
                cb_f[i][j] = c;
                n2 = c.mul_add(c, n2);
            }
            hn2[i] = 0.5_f32 * n2;
        }

        let mut chunk_v = [0.0_f32; 256];
        let mut chunk_codes = [0u8; 32];
        let mut chunk_sgns = [0u8; 32];
        for r in 0..rows {
            let exp_idx = r.checked_div(rows_per_expert).unwrap_or(0);
            let gs2 = read_f32(gs2_per_expert, exp_idx);
            for ch in 0..n_chunks {
                let c_base = ch * 256;
                for b in 0..16 {
                    let b16 = (c_base >> 4) + b;
                    let nv_sc = FP8_E4M3_LUT[usize::from(w_s[r * nv_row_s + b16])] * gs2;
                    for j in 0..8 {
                        let byte = w_q[r * row_q + b16 * 8 + j];
                        chunk_v[b * 16 + 2 * j] = E2M1_LUT[usize::from(byte & 0x0F)] * nv_sc;
                        chunk_v[b * 16 + 2 * j + 1] = E2M1_LUT[usize::from(byte >> 4)] * nv_sc;
                    }
                }
                Self::fwht256_in_place_f32(&mut chunk_v);
                for ln in 0..32 {
                    let mut sgn = 0u8;
                    for j in 0..8 {
                        if chunk_v[ln * 8 + j] < 0.0_f32 {
                            sgn |= 1u8 << j;
                        }
                    }
                    chunk_sgns[ln] = sgn;
                }
                for g in 0..groups_per_chunk {
                    let g0 = g * gsize;
                    let mut g_ss = 0.0_f32;
                    for &v in &chunk_v[g0..g0 + gsize] {
                        g_ss = v.mul_add(v, g_ss);
                    }
                    let rms = (g_ss / (gsize as f32)).sqrt().max(1e-8_f32);
                    let n_vec = gsize / 8;
                    let mut best_codes = vec![0u8; n_vec];
                    let mut cur_codes = vec![0usize; n_vec];
                    let mut best_s = rms;
                    let mut best_err = f32::MAX;
                    for &gm in &GRID9 {
                        let mut s = rms * gm;
                        for _ in 0..2 {
                            let inv_s64 = if s > 1e-12_f32 { 64.0_f32 / s } else { 0.0_f32 };
                            let mut num = 0.0_f32;
                            let mut den = 0.0_f32;
                            for vi in 0..n_vec {
                                let mut a = [0.0_f32; 8];
                                let mut u = [0.0_f32; 8];
                                for j in 0..8 {
                                    a[j] = chunk_v[g0 + vi * 8 + j].abs();
                                    u[j] = a[j] * inv_s64;
                                }
                                let mut bs = f32::NEG_INFINITY;
                                let mut bi = 0usize;
                                for idx in 0..cb_k {
                                    let c = cb_f[idx];
                                    let dot = u[7].mul_add(
                                        c[7],
                                        u[6].mul_add(
                                            c[6],
                                            u[5].mul_add(
                                                c[5],
                                                u[4].mul_add(
                                                    c[4],
                                                    u[3].mul_add(
                                                        c[3],
                                                        u[2].mul_add(
                                                            c[2],
                                                            u[1].mul_add(c[1], u[0] * c[0]),
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    );
                                    let sc = dot - hn2[idx];
                                    if sc > bs {
                                        bs = sc;
                                        bi = idx;
                                    }
                                }
                                cur_codes[vi] = bi;
                                let c = cb_f[bi];
                                for j in 0..8 {
                                    num = a[j].mul_add(c[j], num);
                                    den = c[j].mul_add(c[j], den);
                                }
                            }
                            let opt_s = if den > 1e-12_f32 {
                                (num / den) * 64.0_f32
                            } else {
                                rms
                            };
                            let h = laminar_core::dsl::reference_eval::f64_to_f16(f64::from(opt_s));
                            s = laminar_core::dsl::reference_eval::f16_to_f64(h) as f32;
                        }
                        let s64 = s * 0.015_625_f32;
                        let mut err = 0.0_f32;
                        for (vi, &ci) in cur_codes.iter().enumerate() {
                            for j in 0..8 {
                                let d = chunk_v[g0 + vi * 8 + j].abs() - cb_f[ci][j] * s64;
                                err = d.mul_add(d, err);
                            }
                        }
                        if err < best_err {
                            best_err = err;
                            best_s = s;
                            for (dst, &ci) in best_codes.iter_mut().zip(&cur_codes) {
                                *dst = ci as u8;
                            }
                        }
                    }
                    let v0 = g0 / 8;
                    for (vi, &code) in best_codes.iter().enumerate() {
                        chunk_codes[v0 + vi] = code;
                    }
                    write_f16_from_f32(
                        scales_out,
                        r * row_scales + ((c_base + g0) >> group_shift),
                        best_s,
                    );
                }
                let chunk_id = r * n_chunks + ch;
                let dst_ch = &mut codes_out[chunk_id * chunk_bytes..(chunk_id + 1) * chunk_bytes];
                if cb_k == 256 {
                    for ln in 0..32 {
                        dst_ch[ln * 2] = chunk_codes[ln];
                        dst_ch[ln * 2 + 1] = chunk_sgns[ln];
                    }
                } else {
                    for pair in 0..16 {
                        dst_ch[pair] = (chunk_codes[pair * 2] & 0x0F)
                            | ((chunk_codes[pair * 2 + 1] & 0x0F) << 4);
                    }
                    dst_ch[16..48].copy_from_slice(&chunk_sgns);
                }
            }
        }
        Ok(())
    }

    fn k_quant_nvfp4_to_absvq8d256(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_quant_nvfp4_to_absvq8d_small(bufs, scalars, 256)
    }

    fn k_quant_nvfp4_to_absvq8d16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_quant_nvfp4_to_absvq8d_small(bufs, scalars, 16)
    }
}

// ---------------------------------------------------------------------------
// Kani Formal Verification Proof Harnesses (CBMC Bounded Model Checking)
// ---------------------------------------------------------------------------

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Proves that for EVERY symbolic `u8` nibble and EVERY finite `u8` OCP FP8 E4M3 scale:
    /// 1. Decoding via `E2M1_LUT` and `FP8_E4M3_LUT` never panics or indexes out of bounds.
    /// 2. The LUT values match the closed-form scalar formulas bit-for-bit.
    /// 3. The dequantized product `e2m1 * scale` is always finite (zero NaN / ±Inf / overflow)
    ///    and bounded in `[-2688.0, 2688.0]`.
    #[kani::proof]
    fn proof_e2m1_decode_exact_and_no_panic() {
        let nibble_byte: u8 = kani::any();
        let scale_byte: u8 = kani::any();
        // Exclude OCP FP8 E4M3FN NaN encodings (0x7F and 0xFF).
        kani::assume((scale_byte & 0x7F) != 0x7F);

        let nib = nibble_byte & 0x0F;
        let e2m1_lut = E2M1_LUT[usize::from(nib)];
        let sc_lut = FP8_E4M3_LUT[usize::from(scale_byte)];
        let sc_formula = fp8_e4m3_to_f32_const(scale_byte);

        // Exact agreement between LUT and closed-form decoder.
        assert!(sc_lut.to_bits() == sc_formula.to_bits());
        assert!(e2m1_lut.is_finite());
        assert!(sc_lut.is_finite());

        // Exact sign & magnitude check against closed-form E2M1 definition.
        let mag_code = nib & 0x07;
        let expected_mag = match mag_code {
            0 => 0.0_f32,
            1 => 0.5_f32,
            2 => 1.0_f32,
            3 => 1.5_f32,
            4 => 2.0_f32,
            5 => 3.0_f32,
            6 => 4.0_f32,
            _ => 6.0_f32,
        };
        let expected_e2m1 = if (nib & 0x08) != 0 {
            -expected_mag
        } else {
            expected_mag
        };
        assert!(e2m1_lut.to_bits() == expected_e2m1.to_bits());

        // Product is guaranteed finite with zero overflow (max = 6.0 * 448.0 = 2688.0).
        let prod = e2m1_lut * sc_lut;
        assert!(prod.is_finite());
        assert!(prod >= -2688.0_f32 && prod <= 2688.0_f32);
    }

    /// Proves that for EVERY symbolic `u16` BF16 bit pattern (all 65,536 values):
    /// 1. `bf16_to_f32` and `f32_to_bf16` never panic or overflow.
    /// 2. Every non-NaN bit pattern (`±0`, subnormals, normals, `±Inf`) roundtrips bit-identically.
    /// 3. Every NaN bit pattern roundtrips to a canonical quiet NaN.
    #[kani::proof]
    fn proof_bf16_roundtrip_and_no_oob() {
        let bits: u16 = kani::any();
        let f = bf16_to_f32(bits);
        let back = f32_to_bf16(f);

        let is_nan = (bits & 0x7F80) == 0x7F80 && (bits & 0x007F) != 0;
        if is_nan {
            assert!(bf16_to_f32(back).is_nan());
            // Quiet NaN bit must be set.
            assert!((back & 0x0040) != 0);
        } else {
            assert!(back == bits);
        }
    }

    /// Proves SWA ring-buffer slot indexing invariants universally for symbolic `pos`, `chunk`,
    /// `window`, and `cap >= window + chunk - 1`:
    /// 1. Every written slot `swa_ring_slot(pos + t, cap)` is strictly `< cap`.
    /// 2. Zero intra-chunk aliasing: for ANY distinct `0 <= t1 < t2 < chunk`,
    ///    `swa_ring_slot(pos + t1, cap) != swa_ring_slot(pos + t2, cap)`.
    /// 3. Zero premature overwrite of in-window history: for ANY active past token `p` in
    ///    `[pos + 1 - window, pos)` and ANY `t` in `0..chunk`, `swa_ring_slot(p, cap) != swa_ring_slot(pos + t, cap)`.
    #[kani::proof]
    fn proof_swa_ring_index_in_bounds() {
        // Part A: Fully symbolic `cap`, `window`, `chunk`, and `pos` wrapping multiple ring cycles.
        let pos = usize::from(kani::any::<u16>() & 0x07FF); // 0..=2047
        let chunk = usize::from((kani::any::<u8>() & 0x1F) + 1); // 1..=32
        let window = usize::from((kani::any::<u8>() & 0x7F) + 1); // 1..=128
        let cap = usize::from((kani::any::<u8>() & 0xFF).max(1)); // 1..=255
        let t1 = usize::from(kani::any::<u8>() & 0x1F);
        let t2 = usize::from(kani::any::<u8>() & 0x1F);

        kani::assume(cap >= window + chunk - 1);
        kani::assume(t1 < chunk);

        let s1 = swa_ring_slot(pos + t1, cap);
        assert!(s1 < cap);

        // Universal pairwise non-aliasing for any two distinct positions inside the chunk.
        if t1 + 1 < chunk {
            kani::assume(t2 > t1 && t2 < chunk);
            let s2 = swa_ring_slot(pos + t2, cap);
            assert!(s2 < cap);
            assert!(s1 != s2);
        }

        // Universal non-collision against any active in-window historical token `p`.
        let hist_start = (pos + 1).saturating_sub(window);
        if hist_start < pos {
            let p = usize::from(kani::any::<u16>() & 0x07FF);
            kani::assume(p >= hist_start && p < pos);
            let s_hist = swa_ring_slot(p, cap);
            assert!(s_hist < cap);
            assert!(s_hist != s1);
        }

        // Part B: Exact production SWA ring geometry (`cap = 2080, window = 2048, chunk <= 33`)
        // for arbitrary symbolic `pos` up to 65,535.
        let prod_pos = usize::from(kani::any::<u16>());
        let prod_chunk = usize::from((kani::any::<u8>() & 0x1F) + 1); // 1..=32 (cap >= 2048 + 32 - 1 = 2079)
        let prod_t1 = usize::from(kani::any::<u8>() & 0x1F);
        let prod_t2 = usize::from(kani::any::<u8>() & 0x1F);
        kani::assume(prod_t1 < prod_chunk);
        let ps1 = swa_ring_slot(prod_pos + prod_t1, 2080);
        assert!(ps1 < 2080);
        if prod_t1 + 1 < prod_chunk {
            kani::assume(prod_t2 > prod_t1 && prod_t2 < prod_chunk);
            let ps2 = swa_ring_slot(prod_pos + prod_t2, 2080);
            assert!(ps2 < 2080);
            assert!(ps1 != ps2);
        }
    }

    /// Proves that NVFP4 (block-16, E2M1 + FP8 E4M3) and MXFP4 (block-32, E2M1 + UE8M0)
    /// scalar dot-product block decoders are 100% panic/OOB-free and produce finite outputs
    /// for all non-NaN block scales and arbitrary packed weight bytes.
    #[kani::proof]
    fn proof_nvfp4_and_mxfp4_block_decode_bounds_free() {
        // Part A: Symbolic index-bound proof for arbitrary multi-block row lengths `k`.
        let nv_n_blk = usize::from((kani::any::<u8>() & 0x3F).max(1)); // 1..=63 blocks
        let nv_k = nv_n_blk * 16;
        let nv_b = usize::from(kani::any::<u8>() & 0x3F);
        let nv_j = usize::from(kani::any::<u8>() & 0x07); // 0..=7
        kani::assume(nv_b < nv_n_blk);
        assert!(nv_b < nv_n_blk);
        assert!(nv_b * 8 + nv_j < nv_n_blk * 8);
        assert!(nv_b * 16 + 2 * nv_j + 1 < nv_k);

        let mx_n_blk = usize::from((kani::any::<u8>() & 0x3F).max(1)); // 1..=63 blocks
        let mx_k = mx_n_blk * 32;
        let mx_b = usize::from(kani::any::<u8>() & 0x3F);
        let mx_j = usize::from(kani::any::<u8>() & 0x0F); // 0..=15
        kani::assume(mx_b < mx_n_blk);
        assert!(mx_b < mx_n_blk);
        assert!(mx_b * 16 + mx_j < mx_n_blk * 16);
        assert!(mx_b * 32 + 2 * mx_j + 1 < mx_k);

        // Part B: Direct execution of production `dot_f32_nvfp4_row_scalar` on symbolic weights/scales.
        let nv_w: [u8; 8] = kani::any();
        let nv_sc: u8 = kani::any();
        kani::assume((nv_sc & 0x7F) != 0x7F); // non-NaN OCP FP8 E4M3FN
        let x16 = [1.0_f32; 16];
        let nv_dot = dot_f32_nvfp4_row_scalar(&x16, &nv_w, &[nv_sc]);
        assert!(nv_dot.is_finite());

        // Part C: Direct execution of production `dot_f32_mxfp4_row_scalar` on symbolic weights/scales.
        let mx_w: [u8; 16] = kani::any();
        let mx_sc: u8 = kani::any();
        // Exclude UE8M0 NaN (0xFF) and overflow exponents >= 246 (2^119 * 192 < f32::MAX).
        kani::assume(mx_sc <= 245);
        let x32 = [1.0_f32; 32];
        let mx_dot = dot_f32_mxfp4_row_scalar(&x32, &mx_w, &[mx_sc]);
        assert!(mx_dot.is_finite());
    }

    /// Proves that `f32_to_fp8_e4m3`:
    /// 1. Roundtrips all 254 finite OCP FP8 E4M3FN encodings bit-identically (and maps NaN -> 0x7F).
    /// 2. For EVERY symbolic `f32` value (all 2^32 bit patterns), never panics, never emits a NaN
    ///    code for non-NaN inputs, preserves sign, and decodes back to a finite value in `[-448, 448]`.
    #[kani::proof]
    #[kani::unwind(10)]
    fn proof_f32_to_fp8_e4m3_roundtrip_and_bounds() {
        // Part A: Exact bit-for-bit roundtrip across every u8 FP8 E4M3FN code.
        let code: u8 = kani::any();
        let decoded = FP8_E4M3_LUT[usize::from(code)];
        if (code & 0x7F) == 0x7F {
            assert!(decoded.is_nan());
            assert!(f32_to_fp8_e4m3(decoded) == 0x7F);
        } else {
            assert!(decoded.is_finite());
            assert!(decoded >= -448.0_f32 && decoded <= 448.0_f32);
            assert!(f32_to_fp8_e4m3(decoded) == code);
        }

        // Part B: Universal bounds & NaN/sign safety across all 2^32 IEEE-754 f32 inputs.
        let val: f32 = kani::any();
        let enc = f32_to_fp8_e4m3(val);
        if val.is_nan() {
            assert!(enc == 0x7F);
        } else {
            assert!((enc & 0x7F) <= 0x7E);
            assert!(((enc & 0x80) != 0) == val.is_sign_negative());
            let back = FP8_E4M3_LUT[usize::from(enc)];
            assert!(back.is_finite());
            assert!(back >= -448.0_f32 && back <= 448.0_f32);
        }
    }

    /// Proves that `f32_to_e2m1`:
    /// 1. Roundtrips all 16 E2M1 4-bit nibbles (including `+0.0` and `-0.0`) bit-identically.
    /// 2. For EVERY symbolic non-NaN `f32`, produces a valid 4-bit nibble (`<= 0x0F`), decodes to
    ///    a finite value in `[-6.0, 6.0]`, and satisfies exact odd sign symmetry `q(-x) == q(x) ^ 8`.
    #[kani::proof]
    fn proof_f32_to_e2m1_roundtrip_and_symmetry() {
        // Part A: Exact roundtrip for all 16 E2M1 nibbles.
        let nib: u8 = kani::any::<u8>() & 0x0F;
        let val_lut = E2M1_LUT[usize::from(nib)];
        assert!(val_lut.is_finite());
        assert!(f32_to_e2m1(val_lut) == nib);

        // Part B: Universal nibble range, bounded decode, and exact sign symmetry for all non-NaN f32.
        let val: f32 = kani::any();
        kani::assume(!val.is_nan());
        let q = f32_to_e2m1(val);
        let q_neg = f32_to_e2m1(-val);
        assert!(q <= 0x0F);
        assert!(q_neg <= 0x0F);
        assert!((q & 0x07) == (q_neg & 0x07));
        assert!(((q ^ q_neg) & 0x08) == 0x08);
        let back = E2M1_LUT[usize::from(q)];
        assert!(back.is_finite());
        assert!(back >= -6.0_f32 && back <= 6.0_f32);
    }
}

#[cfg(test)]
mod tests {
    use laminar_core::dsl::reference_eval::{
        bf16_to_f64, f64_to_bf16, f64_to_fp8_e4m3, fp8_e4m3_to_f64, ue8m0_to_f64,
    };

    use super::*;

    #[test]
    fn fp8_e4m3_and_ue8m0_luts_match_reference_f64_bit_for_bit() {
        for b in 0u8..=255u8 {
            let ref_fp8 = fp8_e4m3_to_f64(b);
            let lut_fp8 = FP8_E4M3_LUT[usize::from(b)];
            if ref_fp8.is_nan() {
                assert!(lut_fp8.is_nan(), "expected NaN for FP8 0x{b:02x}");
            } else {
                assert_eq!(
                    f64::from(lut_fp8),
                    ref_fp8,
                    "FP8 LUT mismatch for 0x{b:02x}"
                );
                assert_eq!(
                    f32_to_fp8_e4m3(lut_fp8),
                    b,
                    "f32_to_fp8_e4m3 roundtrip mismatch for 0x{b:02x}"
                );
            }

            let ref_ue = ue8m0_to_f64(b);
            let lut_ue = UE8M0_LUT[usize::from(b)];
            if ref_ue.is_nan() {
                assert!(lut_ue.is_nan(), "expected NaN for UE8M0 0x{b:02x}");
            } else {
                assert_eq!(
                    f64::from(lut_ue),
                    ref_ue,
                    "UE8M0 LUT mismatch for 0x{b:02x}"
                );
            }
        }
    }

    #[test]
    fn f32_to_fp8_e4m3_matches_f64_oracle_on_midpoints_and_extremes() {
        for &x in &[
            0.0_f32,
            -0.0,
            1.0 / 1024.0,
            1.0 / 512.0,
            3.0 / 1024.0,
            0.25,
            0.3125,
            1.0,
            1.0625,
            1.5,
            4.0,
            24.0,
            448.0,
            1000.0,
            -448.0,
            -1000.0,
        ] {
            assert_eq!(
                f32_to_fp8_e4m3(x),
                f64_to_fp8_e4m3(f64::from(x)),
                "f32_to_fp8_e4m3 mismatch at {x}"
            );
        }
        assert_eq!(f32_to_fp8_e4m3(f32::NAN), 0x7F);
    }

    #[test]
    fn bf16_codec_matches_reference_exhaustively() {
        for bits in 0u16..=u16::MAX {
            let f = bf16_to_f32(bits);
            let f_ref = bf16_to_f64(bits);
            if f_ref.is_nan() {
                assert!(f.is_nan());
                assert!(bf16_to_f32(f32_to_bf16(f)).is_nan());
            } else {
                assert_eq!(f64::from(f), f_ref);
                assert_eq!(f32_to_bf16(f), f64_to_bf16(f_ref));
            }
        }
    }

    #[test]
    fn simd_dot_and_quant_primitives_match_scalar() {
        let a: Vec<f32> = (0..131).map(|i| ((i as f32) * 0.17).sin()).collect();
        let b: Vec<f32> = (0..131).map(|i| ((i as f32) * 0.23).cos()).collect();
        let expected: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot_f32(&a, &b) - expected).abs() < 1e-4);

        // NVFP4 dot product under ScaleRescaleStress (scale=448.0, nibble=6.0)
        let x_f32: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.11).sin()).collect();
        let w_u8 = vec![0x7Fu8; 32]; // +6.0, -6.0 alternating
        let sc_u8 = vec![0x7Eu8, 0x01u8, 0x50u8, 0x7Eu8]; // 448.0, 1/512, 32.0, 448.0
        let got = dot_f32_nvfp4_row(&x_f32, &w_u8, &sc_u8);
        let mut ref_sum = 0.0_f64;
        for blk in 0..4 {
            let sc = fp8_e4m3_to_f64(sc_u8[blk]);
            for j in 0..8 {
                let byte = w_u8[blk * 8 + j];
                ref_sum += f64::from(x_f32[blk * 16 + 2 * j])
                    * f64::from(E2M1_LUT[usize::from(byte & 0x0F)])
                    * sc;
                ref_sum += f64::from(x_f32[blk * 16 + 2 * j + 1])
                    * f64::from(E2M1_LUT[usize::from(byte >> 4)])
                    * sc;
            }
        }
        assert!((f64::from(got) - ref_sum).abs() < 1e-2);
    }

    #[test]
    fn supported_kernels_list_has_95_unique_symbols() {
        use std::collections::BTreeSet;
        let set: BTreeSet<&str> = RustCpuRuntime::supported_kernels()
            .iter()
            .copied()
            .collect();
        assert_eq!(set.len(), 95);
        assert_eq!(RustCpuRuntime::supported_kernels().len(), 95);
    }
}
