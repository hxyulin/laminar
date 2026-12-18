//! C++20 multi-threaded CPU SIMD vision kernel emitter targeting Intel x86_64
//! (`AVX2 + FMA + AVX-VNNI` + OpenMP) and Apple Silicon / ARM64 (`NEON`).
//!
//! Emits a single self-contained, content-addressed cached C++20 shared library providing:
//! - [`CpuVisionOpKind::BgrLetterboxStemFp32`] / [`CpuVisionOpKind::BgrLetterboxStemU8`]: fused
//!   `u8` BGR bilinear letterbox resize + RGB swap + `/255.0` + stem Conv (`3×3 s=2` or `6×6 s=4`)
//!   writing directly to NHWC-padded `f32` (`C_pad % 8 == 0`) or `u8` (`C_pad % 16 == 0`).
//! - [`CpuVisionOpKind::Conv2dFp32`]: blocked `oc8`/`oc16` AVX2+FMA (`OC_BLK=16 × OW_BLK=5`) and
//!   ARM64 NEON (`OC_BLK=8 × OW_BLK=4`) convolution (`1×1`, `3×3`, `6×6`) with fused bias,
//!   optional PreAct residual add, and ReLU.
//! - [`CpuVisionOpKind::Conv2dVnniU8`]: hardware Intel `AVX-VNNI` (`_mm256_dpbusd_epi32`, `u8`
//!   ReLU activations × `i8` per-channel weights, `OC_BLK=16 × OW_BLK=6`, 0 register spills) with
//!   vectorized AVX2 requantization epilogue and portable AVX2/NEON/scalar fallbacks.
//! - [`CpuVisionOpKind::BilinearUpsampleAddFp32`] / [`CpuVisionOpKind::BilinearUpsampleAddU8`]:
//!   `half_pixel` 2× bilinear upsample + lateral add.
//! - [`CpuVisionOpKind::HeadConv1x1Fp32`] / [`CpuVisionOpKind::HeadConv1x1U8`]: full-FP32-weight
//!   1×1 detection head writing contiguous NCHW FP32 `[out_ch, H, W]`.
//! - [`CpuVisionOpKind::WarpAffineCropFp32`]: batched 2-frame `[I_t, I_{t-1}]` `u8` BGR bilinear
//!   projective crop directly into NHWC-padded `[K, P, P, 8]` FP32.
//! - [`CpuVisionOpKind::Dsnt2dSoftArgmax`], [`CpuVisionOpKind::GapGmpMlp`], and
//!   [`CpuVisionOpKind::MaskedPoolMlp`]: batched 2D DSNT soft-argmax and v2/v3 semantic heads.
//!
//! All operators in a graph execute inside a **single `#pragma omp parallel` region** with
//! hybrid-core `schedule(guided)` work distribution to eliminate per-layer OpenMP fork/join
//! overhead and balance heterogeneous P-core / E-core CPUs.

use anyhow::ensure;

use crate::dsl::{EmittedKernelSource, TargetArch};

/// C ABI operator tag matching `LaminarCpuOp::kind` inside the emitted C++20 kernel library.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuVisionOpKind {
    BgrLetterboxStemFp32 = 1,
    BgrLetterboxStemU8 = 2,
    NchwStemFp32 = 3,
    NchwStemU8 = 4,
    Conv2dFp32 = 5,
    Conv2dVnniU8 = 6,
    BilinearUpsampleAddFp32 = 7,
    BilinearUpsampleAddU8 = 8,
    HeadConv1x1Fp32 = 9,
    HeadConv1x1U8 = 10,
    WarpAffineCropFp32 = 11,
    Dsnt2dSoftArgmax = 12,
    GapGmpMlp = 13,
    MaskedPoolMlp = 14,
}

/// C ABI descriptor passed to `laminar_cpu_vision_run_graph` in the compiled C++20 shared library.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LaminarCpuOp {
    pub kind: i32,
    pub batch: i32,
    pub in_ch: i32,
    pub out_ch: i32,
    pub in_h: i32,
    pub in_w: i32,
    pub out_h: i32,
    pub out_w: i32,
    pub kernel_size: i32,
    pub stride: i32,
    pub pad: i32,
    pub relu: i32,
    pub has_residual: i32,
    pub extra0: i32, // src_h / pad_value / hidden / s16_ch
    pub extra1: i32, // src_w / out_dim / f8_ch
    pub extra2: i32, // pad_value / f8_h
    pub extra3: i32, // f8_w
    pub scale0: f32, // inv_out_scale / res_scale / s_low / act_scale
    pub scale1: f32, // res_scale / s_lat
    pub scale2: f32, // inv_out_scale (upsample)
    pub in_ptr: *const u8,
    pub res_ptr: *const u8,
    pub w_ptr: *const u8,
    pub b_ptr: *const f32,
    pub scale_ptr: *const f32,
    pub aux0_ptr: *const u8,
    pub aux1_ptr: *const u8,
    pub out_ptr: *mut u8,
    pub out1_ptr: *mut u8,
}

impl Default for LaminarCpuOp {
    fn default() -> Self {
        Self {
            kind: 0,
            batch: 1,
            in_ch: 0,
            out_ch: 0,
            in_h: 0,
            in_w: 0,
            out_h: 0,
            out_w: 0,
            kernel_size: 1,
            stride: 1,
            pad: 0,
            relu: 0,
            has_residual: 0,
            extra0: 0,
            extra1: 0,
            extra2: 0,
            extra3: 0,
            scale0: 1.0,
            scale1: 1.0,
            scale2: 1.0,
            in_ptr: std::ptr::null(),
            res_ptr: std::ptr::null(),
            w_ptr: std::ptr::null(),
            b_ptr: std::ptr::null(),
            scale_ptr: std::ptr::null(),
            aux0_ptr: std::ptr::null(),
            aux1_ptr: std::ptr::null(),
            out_ptr: std::ptr::null_mut(),
            out1_ptr: std::ptr::null_mut(),
        }
    }
}

/// Packs OIHW `[out_ch, in_ch, kh, kw]` FP32 weights into CPU SIMD layout
/// `[ceil(out_ch/8), kh, kw, in_ch, 8]` for contiguous AVX2+FMA / NEON streaming.
pub fn pack_weights_oihw_to_cpu_f32_oc8(
    weights: &[f32],
    out_ch: usize,
    in_ch: usize,
    kernel_size: usize,
) -> anyhow::Result<Vec<f32>> {
    let kk = kernel_size * kernel_size;
    ensure!(
        weights.len() == out_ch * in_ch * kk,
        "cpu_f32_oc8 weight len mismatch: got {}, expected {}",
        weights.len(),
        out_ch * in_ch * kk
    );
    let oc_blocks = out_ch.div_ceil(8);
    let mut out = vec![0.0_f32; oc_blocks * kk * in_ch * 8];
    for ob in 0..oc_blocks {
        for ky in 0..kernel_size {
            for kx in 0..kernel_size {
                let k = ky * kernel_size + kx;
                for ic in 0..in_ch {
                    let dst = ((ob * kk + k) * in_ch + ic) * 8;
                    for ol in 0..8 {
                        let oc = ob * 8 + ol;
                        if oc < out_ch {
                            out[dst + ol] = weights[(oc * in_ch + ic) * kk + k];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Packs OIHW `[out_ch, in_ch, kh, kw]` `i8` weights into AVX-VNNI `dpbusd` layout
/// `[ceil(out_ch/16), kh, kw, ceil(in_ch/4), 2 (oc_half8), 8 (oc_lane), 4 (ic_sub)]` (`i8`).
pub fn pack_weights_oihw_to_cpu_vnni_oc16_ic4(
    weights_i8: &[i8],
    out_ch: usize,
    in_ch: usize,
    kernel_size: usize,
) -> anyhow::Result<Vec<i8>> {
    let kk = kernel_size * kernel_size;
    ensure!(
        weights_i8.len() == out_ch * in_ch * kk,
        "cpu_vnni_oc16_ic4 weight len mismatch: got {}, expected {}",
        weights_i8.len(),
        out_ch * in_ch * kk
    );
    let oc16 = out_ch.div_ceil(16);
    let ic4 = in_ch.div_ceil(4);
    let mut out = vec![0i8; oc16 * kk * ic4 * 64];
    for ob in 0..oc16 {
        for k in 0..kk {
            for ig in 0..ic4 {
                let dst = ((ob * kk + k) * ic4 + ig) * 64;
                for half in 0..2 {
                    for ol in 0..8 {
                        let oc = ob * 16 + half * 8 + ol;
                        if oc >= out_ch {
                            continue;
                        }
                        for sub in 0..4 {
                            let ic = ig * 4 + sub;
                            if ic < in_ch {
                                out[dst + half * 32 + ol * 4 + sub] =
                                    weights_i8[(oc * in_ch + ic) * kk + k];
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Emits the reusable multi-threaded C++20 CPU SIMD vision kernel library (`AVX2 + FMA + AVX-VNNI`
/// on x86_64 Linux, `NEON` on ARM64 macOS/Linux) ready for [`CpuSimdRuntime::compile_emitted`].
#[must_use]
pub fn emit_cpu_vision_library(arch: TargetArch) -> EmittedKernelSource {
    let compile_flags = if cfg!(target_os = "macos") {
        vec![
            "-std=c++20".to_owned(),
            "-O3".to_owned(),
            "-mcpu=native".to_owned(),
            "-ffast-math".to_owned(),
            "-fno-finite-math-only".to_owned(),
        ]
    } else {
        vec![
            "-std=c++20".to_owned(),
            "-O3".to_owned(),
            "-march=native".to_owned(),
            "-fopenmp".to_owned(),
            "-fno-trapping-math".to_owned(),
        ]
    };

    EmittedKernelSource {
        program_name: "laminar_cpu_vision_lib".to_owned(),
        arch,
        file_ext: "cpp".to_owned(),
        entry_symbol: "laminar_cpu_vision_run_graph".to_owned(),
        source: CPU_VISION_CPP_SOURCE.to_owned(),
        compile_flags,
        launch_grid: [1, 1, 1],
        launch_block: [1, 1, 1],
        dynamic_smem_bytes: 0,
        pdl_safe: true,
    }
}

const CPU_VISION_CPP_SOURCE: &str = r#"// Auto-generated by Laminar CPU SIMD Vision Lowerer (AVX2 + FMA + AVX-VNNI / ARM64 NEON + OpenMP)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

struct LaminarCpuOp {
    int32_t kind;
    int32_t batch;
    int32_t in_ch;
    int32_t out_ch;
    int32_t in_h;
    int32_t in_w;
    int32_t out_h;
    int32_t out_w;
    int32_t kernel_size;
    int32_t stride;
    int32_t pad;
    int32_t relu;
    int32_t has_residual;
    int32_t extra0;
    int32_t extra1;
    int32_t extra2;
    int32_t extra3;
    float scale0;
    float scale1;
    float scale2;
    const uint8_t* in_ptr;
    const uint8_t* res_ptr;
    const uint8_t* w_ptr;
    const float* b_ptr;
    const float* scale_ptr;
    const uint8_t* aux0_ptr;
    const uint8_t* aux1_ptr;
    uint8_t* out_ptr;
    uint8_t* out1_ptr;
};

enum CpuVisionOpKind : int32_t {
    OP_BGR_LETTERBOX_STEM_FP32 = 1,
    OP_BGR_LETTERBOX_STEM_U8 = 2,
    OP_NCHW_STEM_FP32 = 3,
    OP_NCHW_STEM_U8 = 4,
    OP_CONV2D_FP32 = 5,
    OP_CONV2D_VNNI_U8 = 6,
    OP_UPSAMPLE_ADD_FP32 = 7,
    OP_UPSAMPLE_ADD_U8 = 8,
    OP_HEAD_1X1_FP32 = 9,
    OP_HEAD_1X1_U8 = 10,
    OP_WARP_AFFINE_CROP_FP32 = 11,
    OP_DSNT_2D_SOFTMAX = 12,
    OP_GAP_GMP_MLP = 13,
    OP_MASKED_POOL_MLP = 14,
};

static inline int32_t pad_up(int32_t v, int32_t a) {
    return ((v + a - 1) / a) * a;
}

static inline uint8_t quant_u8(float v, float inv_s) {
    float q = std::nearbyintf(v * inv_s);
    if (q <= 0.0f) return 0u;
    if (q >= 255.0f) return 255u;
    return static_cast<uint8_t>(q);
}

// ============================================================================
// 1. Fused u8 BGR Bilinear Letterbox Resize + Stem Conv (3x3 s=2 or 6x6 s=4)
// ============================================================================

struct BilinearXEntry {
    int32_t x0_3;
    int32_t x1_3;
    float wx;
    float iwx;
};

static inline const std::vector<BilinearXEntry>& get_x_lut(
    int32_t src_w, int32_t lb_w, float inv_sx
) {
    thread_local static int32_t cached_sw = -1;
    thread_local static int32_t cached_lw = -1;
    thread_local static std::vector<BilinearXEntry> lut;
    if (cached_sw != src_w || cached_lw != lb_w) {
        lut.resize(static_cast<size_t>(lb_w));
        const float max_x = static_cast<float>(src_w - 1);
        for (int32_t ix = 0; ix < lb_w; ++ix) {
            float fx = (static_cast<float>(ix) + 0.5f) * inv_sx - 0.5f;
            if (fx < 0.0f) fx = 0.0f;
            if (fx > max_x) fx = max_x;
            int32_t x0 = static_cast<int32_t>(fx);
            int32_t x1 = (x0 + 1 < src_w) ? (x0 + 1) : (src_w - 1);
            float wx = fx - static_cast<float>(x0);
            lut[ix] = {x0 * 3, x1 * 3, wx, 1.0f - wx};
        }
        cached_sw = src_w;
        cached_lw = lb_w;
    }
    return lut;
}

static inline void sample_letterbox_row(
    const uint8_t* __restrict__ src_bgr,
    int32_t src_h,
    int32_t src_w,
    int32_t dst_w,
    int32_t lb_h,
    int32_t lb_w,
    int32_t iy,
    int32_t dst_h,
    float inv_sy,
    float pad_f,
    const BilinearXEntry* __restrict__ xlut,
    float* __restrict__ dst_rgb
) {
    constexpr float INV255 = 1.0f / 255.0f;
    if (iy < 0 || iy >= dst_h) {
        std::memset(dst_rgb, 0, static_cast<size_t>(dst_w) * 3 * sizeof(float));
        return;
    }
    if (iy >= lb_h) {
        for (int32_t i = 0; i < dst_w * 3; ++i) dst_rgb[i] = pad_f;
        return;
    }
    float fy = (static_cast<float>(iy) + 0.5f) * inv_sy - 0.5f;
    if (fy < 0.0f) fy = 0.0f;
    const float max_y = static_cast<float>(src_h - 1);
    if (fy > max_y) fy = max_y;
    int32_t y0 = static_cast<int32_t>(fy);
    int32_t y1 = (y0 + 1 < src_h) ? (y0 + 1) : (src_h - 1);
    const float wy = fy - static_cast<float>(y0);
    const float iwy = 1.0f - wy;
    const float iwy_s = iwy * INV255;
    const float wy_s = wy * INV255;
    const uint8_t* __restrict__ r0 = src_bgr + static_cast<size_t>(y0) * src_w * 3;
    const uint8_t* __restrict__ r1 = src_bgr + static_cast<size_t>(y1) * src_w * 3;
    for (int32_t ix = 0; ix < lb_w; ++ix) {
        const auto e = xlut[ix];
        const float w00 = iwy_s * e.iwx;
        const float w01 = iwy_s * e.wx;
        const float w10 = wy_s * e.iwx;
        const float w11 = wy_s * e.wx;
        const uint8_t* p00 = r0 + e.x0_3;
        const uint8_t* p01 = r0 + e.x1_3;
        const uint8_t* p10 = r1 + e.x0_3;
        const uint8_t* p11 = r1 + e.x1_3;
        dst_rgb[ix * 3 + 0] = w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2];
        dst_rgb[ix * 3 + 1] = w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1];
        dst_rgb[ix * 3 + 2] = w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0];
    }
    for (int32_t ix = lb_w; ix < dst_w; ++ix) {
        dst_rgb[ix * 3 + 0] = pad_f;
        dst_rgb[ix * 3 + 1] = pad_f;
        dst_rgb[ix * 3 + 2] = pad_f;
    }
}

static void run_bgr_letterbox_stem(const LaminarCpuOp& op, bool out_u8) {
    const int32_t src_h = op.extra0;
    const int32_t src_w = op.extra1;
    const int32_t dst_h = op.in_h;
    const int32_t dst_w = op.in_w;
    const int32_t out_ch = op.out_ch;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t ks = op.kernel_size;
    const int32_t stride = op.stride;
    const int32_t pad = op.pad;
    const int32_t oc_blocks = (out_ch + 7) / 8;
    const int32_t out_c_pad = out_u8 ? pad_up(out_ch, 16) : pad_up(out_ch, 8);

    const double scale = std::min(static_cast<double>(dst_w) / src_w, static_cast<double>(dst_h) / src_h);
    const int32_t lb_w = std::clamp(static_cast<int32_t>(std::llround(src_w * scale)), 1, dst_w);
    const int32_t lb_h = std::clamp(static_cast<int32_t>(std::llround(src_h * scale)), 1, dst_h);
    const float inv_sx = static_cast<float>(static_cast<double>(src_w) / lb_w);
    const float inv_sy = static_cast<float>(static_cast<double>(src_h) / lb_h);
    const float pad_f = static_cast<float>(op.extra2) / 255.0f;
    const float inv_out_s = op.scale0;

    const float* __restrict__ w_p = reinterpret_cast<const float*>(op.w_ptr);
    const float* __restrict__ b_p = op.b_ptr;
    const int32_t kk = ks * ks;

    const auto& xlut = get_x_lut(src_w, lb_w, inv_sx);
    thread_local static std::vector<float> row_buf;
    const size_t need = static_cast<size_t>(ks) * dst_w * 3;
    if (row_buf.size() < need) row_buf.resize(need);

#if defined(_OPENMP)
    #pragma omp for schedule(guided, 2)
#endif
    for (int32_t oy = 0; oy < out_h; ++oy) {
        for (int32_t ky = 0; ky < ks; ++ky) {
            int32_t iy = oy * stride + ky - pad;
            sample_letterbox_row(
                op.in_ptr, src_h, src_w, dst_w, lb_h, lb_w, iy, dst_h,
                inv_sy, pad_f, xlut.data(), row_buf.data() + static_cast<size_t>(ky) * dst_w * 3
            );
        }
        float* __restrict__ out_f = reinterpret_cast<float*>(op.out_ptr) + static_cast<size_t>(oy) * out_w * out_c_pad;
        uint8_t* __restrict__ out_b = op.out_ptr + static_cast<size_t>(oy) * out_w * out_c_pad;

#if defined(__AVX2__) && defined(__FMA__)
        const __m256 vzero = _mm256_setzero_ps();
        const __m256 v255 = _mm256_set1_ps(255.0f);
        const __m256 v_inv_s = _mm256_set1_ps(inv_out_s);
        const int32_t ox_lo = (pad + stride - 1) / stride;
        const int32_t ox_hi = std::min(out_w, (dst_w + pad - ks) / stride + 1);
        const size_t x_step = static_cast<size_t>(stride) * 3;

        auto store_16 = [&](int32_t x, int32_t ob, __m256 a0, __m256 a1, __m128i ch_mask) {
            if (op.relu) {
                a0 = _mm256_max_ps(a0, vzero);
                a1 = _mm256_max_ps(a1, vzero);
            }
            if (out_u8) {
                a0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(a0, v_inv_s), vzero), v255);
                a1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(a1, v_inv_s), vzero), v255);
                __m256i p16 = _mm256_permute4x64_epi64(
                    _mm256_packus_epi32(_mm256_cvtps_epi32(a0), _mm256_cvtps_epi32(a1)), 0xD8);
                __m128i p8 = _mm_and_si128(
                    _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1)),
                    ch_mask);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out_b + x * out_c_pad + ob * 8), p8);
            } else {
                _mm256_storeu_ps(out_f + x * out_c_pad + ob * 8, a0);
                _mm256_storeu_ps(out_f + x * out_c_pad + (ob + 1) * 8, a1);
            }
        };

        int32_t ob = 0;
        for (; ob + 1 < oc_blocks; ob += 2) {
            const float* wb0 = w_p + static_cast<size_t>(ob) * kk * 24;
            const float* wb1 = wb0 + static_cast<size_t>(kk) * 24;
            const __m256 bv0 = _mm256_loadu_ps(b_p + ob * 8);
            const __m256 bv1 = _mm256_loadu_ps(b_p + (ob + 1) * 8);
            alignas(16) uint8_t mask_arr[16];
            for (int32_t l = 0; l < 16; ++l) mask_arr[l] = (ob * 8 + l < out_ch) ? 0xFFu : 0x00u;
            const __m128i ch_mask = _mm_load_si128(reinterpret_cast<const __m128i*>(mask_arr));

            auto do_px = [&](int32_t x) {
                __m256 a0 = bv0, a1 = bv1;
                const int32_t ix0 = x * stride - pad;
                for (int32_t ky = 0; ky < ks; ++ky) {
                    const float* rptr = row_buf.data() + static_cast<size_t>(ky) * dst_w * 3;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(dst_w)) continue;
                        const float* px = rptr + ix * 3;
                        const float* wp0 = wb0 + (ky * ks + kx) * 24;
                        const float* wp1 = wb1 + (ky * ks + kx) * 24;
                        __m256 r = _mm256_broadcast_ss(px + 0);
                        __m256 g = _mm256_broadcast_ss(px + 1);
                        __m256 b = _mm256_broadcast_ss(px + 2);
                        a0 = _mm256_fmadd_ps(r, _mm256_loadu_ps(wp0 + 0), a0);
                        a1 = _mm256_fmadd_ps(r, _mm256_loadu_ps(wp1 + 0), a1);
                        a0 = _mm256_fmadd_ps(g, _mm256_loadu_ps(wp0 + 8), a0);
                        a1 = _mm256_fmadd_ps(g, _mm256_loadu_ps(wp1 + 8), a1);
                        a0 = _mm256_fmadd_ps(b, _mm256_loadu_ps(wp0 + 16), a0);
                        a1 = _mm256_fmadd_ps(b, _mm256_loadu_ps(wp1 + 16), a1);
                    }
                }
                store_16(x, ob, a0, a1, ch_mask);
            };

            int32_t ox = 0;
            for (; ox < ox_lo && ox < out_w; ++ox) do_px(ox);
            // Interior OW_BLK=4 x OC_BLK=16 AVX2+FMA stem loop (8 acc + 2 w + 1 x = 11 YMM)
            for (; ox + 4 <= ox_hi; ox += 4) {
                __m256 a00 = bv0, a01 = bv0, a02 = bv0, a03 = bv0;
                __m256 a10 = bv1, a11 = bv1, a12 = bv1, a13 = bv1;
                const int32_t ix0 = ox * stride - pad;
                for (int32_t ky = 0; ky < ks; ++ky) {
                    const float* rptr = row_buf.data() + static_cast<size_t>(ky) * dst_w * 3;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        const float* p0 = rptr + static_cast<size_t>(ix0 + kx) * 3;
                        const float* p1 = p0 + x_step;
                        const float* p2 = p1 + x_step;
                        const float* p3 = p2 + x_step;
                        const float* wp0 = wb0 + (ky * ks + kx) * 24;
                        const float* wp1 = wb1 + (ky * ks + kx) * 24;
                        for (int32_t c = 0; c < 3; ++c) {
                            __m256 w0 = _mm256_loadu_ps(wp0 + c * 8);
                            __m256 w1 = _mm256_loadu_ps(wp1 + c * 8);
                            __m256 x0 = _mm256_broadcast_ss(p0 + c);
                            a00 = _mm256_fmadd_ps(x0, w0, a00); a10 = _mm256_fmadd_ps(x0, w1, a10);
                            __m256 x1 = _mm256_broadcast_ss(p1 + c);
                            a01 = _mm256_fmadd_ps(x1, w0, a01); a11 = _mm256_fmadd_ps(x1, w1, a11);
                            __m256 x2 = _mm256_broadcast_ss(p2 + c);
                            a02 = _mm256_fmadd_ps(x2, w0, a02); a12 = _mm256_fmadd_ps(x2, w1, a12);
                            __m256 x3 = _mm256_broadcast_ss(p3 + c);
                            a03 = _mm256_fmadd_ps(x3, w0, a03); a13 = _mm256_fmadd_ps(x3, w1, a13);
                        }
                    }
                }
                store_16(ox + 0, ob, a00, a10, ch_mask);
                store_16(ox + 1, ob, a01, a11, ch_mask);
                store_16(ox + 2, ob, a02, a12, ch_mask);
                store_16(ox + 3, ob, a03, a13, ch_mask);
            }
            for (; ox < out_w; ++ox) do_px(ox);
        }
        for (; ob < oc_blocks; ++ob) {
            const float* wb_base = w_p + static_cast<size_t>(ob) * kk * 24;
            const __m256 bv = _mm256_loadu_ps(b_p + ob * 8);
            for (int32_t ox = 0; ox < out_w; ++ox) {
                const int32_t ix0 = ox * stride - pad;
                __m256 acc = bv;
                for (int32_t ky = 0; ky < ks; ++ky) {
                    const float* rptr = row_buf.data() + static_cast<size_t>(ky) * dst_w * 3;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(dst_w)) continue;
                        const float* wp = wb_base + (ky * ks + kx) * 24;
                        const float* px = rptr + ix * 3;
                        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(px + 0), _mm256_loadu_ps(wp + 0), acc);
                        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(px + 1), _mm256_loadu_ps(wp + 8), acc);
                        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(px + 2), _mm256_loadu_ps(wp + 16), acc);
                    }
                }
                if (op.relu) acc = _mm256_max_ps(acc, vzero);
                if (out_u8) {
                    alignas(32) float tmp[8];
                    _mm256_store_ps(tmp, acc);
                    uint8_t* dst = out_b + ox * out_c_pad + ob * 8;
                    for (int32_t l = 0; l < 8; ++l) {
                        dst[l] = (ob * 8 + l < out_ch) ? quant_u8(tmp[l], inv_out_s) : 0u;
                    }
                    for (int32_t c = (ob + 1) * 8; c < out_c_pad; ++c) out_b[ox * out_c_pad + c] = 0u;
                } else {
                    _mm256_storeu_ps(out_f + ox * out_c_pad + ob * 8, acc);
                }
            }
        }
#else
        for (int32_t ox = 0; ox < out_w; ++ox) {
            const int32_t ix0 = ox * stride - pad;
            for (int32_t ob = 0; ob < oc_blocks; ++ob) {
                const float* wb_base = w_p + static_cast<size_t>(ob) * kk * 24;
#if defined(__ARM_NEON) || defined(__aarch64__)
                float32x4_t acc0 = vld1q_f32(b_p + ob * 8);
                float32x4_t acc1 = vld1q_f32(b_p + ob * 8 + 4);
                for (int32_t ky = 0; ky < ks; ++ky) {
                    const float* rptr = row_buf.data() + static_cast<size_t>(ky) * dst_w * 3;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(dst_w)) continue;
                        const float* wp = wb_base + (ky * ks + kx) * 24;
                        const float* px = rptr + ix * 3;
                        acc0 = vfmaq_n_f32(acc0, vld1q_f32(wp + 0), px[0]);
                        acc1 = vfmaq_n_f32(acc1, vld1q_f32(wp + 4), px[0]);
                        acc0 = vfmaq_n_f32(acc0, vld1q_f32(wp + 8), px[1]);
                        acc1 = vfmaq_n_f32(acc1, vld1q_f32(wp + 12), px[1]);
                        acc0 = vfmaq_n_f32(acc0, vld1q_f32(wp + 16), px[2]);
                        acc1 = vfmaq_n_f32(acc1, vld1q_f32(wp + 20), px[2]);
                    }
                }
                if (op.relu) {
                    float32x4_t z = vdupq_n_f32(0.0f);
                    acc0 = vmaxq_f32(acc0, z);
                    acc1 = vmaxq_f32(acc1, z);
                }
                if (out_u8) {
                    float tmp[8];
                    vst1q_f32(tmp, acc0);
                    vst1q_f32(tmp + 4, acc1);
                    uint8_t* dst = out_b + ox * out_c_pad + ob * 8;
                    for (int32_t l = 0; l < 8; ++l) {
                        dst[l] = (ob * 8 + l < out_ch) ? quant_u8(tmp[l], inv_out_s) : 0u;
                    }
                } else {
                    vst1q_f32(out_f + ox * out_c_pad + ob * 8, acc0);
                    vst1q_f32(out_f + ox * out_c_pad + ob * 8 + 4, acc1);
                }
#else
                float acc[8];
                for (int32_t l = 0; l < 8; ++l) acc[l] = b_p[ob * 8 + l];
                for (int32_t ky = 0; ky < ks; ++ky) {
                    const float* rptr = row_buf.data() + static_cast<size_t>(ky) * dst_w * 3;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(dst_w)) continue;
                        const float* wp = wb_base + (ky * ks + kx) * 24;
                        const float* px = rptr + ix * 3;
                        for (int32_t l = 0; l < 8; ++l) {
                            acc[l] += px[0] * wp[l] + px[1] * wp[8 + l] + px[2] * wp[16 + l];
                        }
                    }
                }
                for (int32_t l = 0; l < 8; ++l) {
                    if (op.relu && acc[l] < 0.0f) acc[l] = 0.0f;
                    if (out_u8) {
                        out_b[ox * out_c_pad + ob * 8 + l] =
                            (ob * 8 + l < out_ch) ? quant_u8(acc[l], inv_out_s) : 0u;
                    } else {
                        out_f[ox * out_c_pad + ob * 8 + l] = acc[l];
                    }
                }
#endif
            }
            if (out_u8) {
                for (int32_t c = oc_blocks * 8; c < out_c_pad; ++c) {
                    out_b[ox * out_c_pad + c] = 0u;
                }
            }
        }
#endif
    }
}

static void run_nchw_stem(const LaminarCpuOp& op, bool out_u8) {
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_ch = op.out_ch;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t ks = op.kernel_size;
    const int32_t stride = op.stride;
    const int32_t pad = op.pad;
    const int32_t oc_blocks = (out_ch + 7) / 8;
    const int32_t out_c_pad = out_u8 ? pad_up(out_ch, 16) : pad_up(out_ch, 8);
    const int32_t plane = in_h * in_w;
    const int32_t kk = ks * ks;
    const float inv_out_s = op.scale0;

    const float* __restrict__ in_f = reinterpret_cast<const float*>(op.in_ptr);
    const float* __restrict__ w_p = reinterpret_cast<const float*>(op.w_ptr);
    const float* __restrict__ b_p = op.b_ptr;

#if defined(_OPENMP)
    #pragma omp for schedule(guided, 2)
#endif
    for (int32_t oy = 0; oy < out_h; ++oy) {
        float* __restrict__ out_f = reinterpret_cast<float*>(op.out_ptr) + static_cast<size_t>(oy) * out_w * out_c_pad;
        uint8_t* __restrict__ out_b = op.out_ptr + static_cast<size_t>(oy) * out_w * out_c_pad;
        for (int32_t ox = 0; ox < out_w; ++ox) {
            const int32_t ix0 = ox * stride - pad;
            for (int32_t ob = 0; ob < oc_blocks; ++ob) {
                const float* wb_base = w_p + static_cast<size_t>(ob) * kk * 24;
                float acc[8];
                for (int32_t l = 0; l < 8; ++l) acc[l] = b_p[ob * 8 + l];
                for (int32_t ky = 0; ky < ks; ++ky) {
                    int32_t iy = oy * stride + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    int32_t row = iy * in_w;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                        const float* wp = wb_base + (ky * ks + kx) * 24;
                        float r = in_f[row + ix];
                        float g = in_f[plane + row + ix];
                        float b = in_f[2 * plane + row + ix];
                        for (int32_t l = 0; l < 8; ++l) {
                            acc[l] += r * wp[l] + g * wp[8 + l] + b * wp[16 + l];
                        }
                    }
                }
                for (int32_t l = 0; l < 8; ++l) {
                    if (op.relu && acc[l] < 0.0f) acc[l] = 0.0f;
                    if (out_u8) {
                        out_b[ox * out_c_pad + ob * 8 + l] =
                            (ob * 8 + l < out_ch) ? quant_u8(acc[l], inv_out_s) : 0u;
                    } else {
                        out_f[ox * out_c_pad + ob * 8 + l] = acc[l];
                    }
                }
            }
            if (out_u8) {
                for (int32_t c = oc_blocks * 8; c < out_c_pad; ++c) {
                    out_b[ox * out_c_pad + c] = 0u;
                }
            }
        }
    }
}

// ============================================================================
// 2. Blocked FP32 Conv2D (AVX2+FMA OC_BLK=16 x OW_BLK=5 / ARM64 NEON OC_BLK=8 x OW_BLK=4)
// ============================================================================

#if defined(__AVX2__) && defined(__FMA__)
template <int KS, int STRIDE>
static void run_conv2d_fp32_avx2_spec(const LaminarCpuOp& op) {
    const int32_t batch = op.batch;
    const int32_t in_ch = op.in_ch;
    const int32_t out_ch = op.out_ch;
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t pad = op.pad;
    const int32_t in_c_pad = pad_up(in_ch, 8);
    const int32_t out_c_pad = pad_up(out_ch, 8);
    const int32_t oc_blocks = (out_ch + 7) / 8;
    const int32_t oc_groups = (oc_blocks + 1) / 2;
    constexpr int32_t KK = KS * KS;
    const size_t w_ob_stride = static_cast<size_t>(KK) * in_ch * 8;
    const size_t x_step = static_cast<size_t>(STRIDE) * in_c_pad;

    const float* __restrict__ in_all = reinterpret_cast<const float*>(op.in_ptr);
    const float* __restrict__ res_all = op.has_residual ? reinterpret_cast<const float*>(op.res_ptr) : nullptr;
    const float* __restrict__ w_p = reinterpret_cast<const float*>(op.w_ptr);
    const float* __restrict__ b_p = op.b_ptr;
    float* __restrict__ out_all = reinterpret_cast<float*>(op.out_ptr);

    const int32_t ox_lo = (pad + STRIDE - 1) / STRIDE;
    const int32_t ox_hi = std::min(out_w, (in_w + pad - KS) / STRIDE + 1);
    const int32_t total_work = batch * out_h * oc_groups;
    const __m256 vzero = _mm256_setzero_ps();

#if defined(_OPENMP)
    #pragma omp for schedule(guided, 1)
#endif
    for (int32_t wi = 0; wi < total_work; ++wi) {
        const int32_t og = wi % oc_groups;
        const int32_t br = wi / oc_groups;
        const int32_t bi = br / out_h;
        const int32_t oy = br - bi * out_h;
        const int32_t ob = og * 2;
        const bool has_pair = (ob + 1 < oc_blocks);

        const float* __restrict__ in_b = in_all + static_cast<size_t>(bi) * in_h * in_w * in_c_pad;
        float* __restrict__ out_row = out_all + (static_cast<size_t>(bi) * out_h + oy) * out_w * out_c_pad;
        const float* __restrict__ res_row = res_all ? (res_all + (static_cast<size_t>(bi) * out_h + oy) * out_w * out_c_pad) : nullptr;
        const float* __restrict__ wb0 = w_p + static_cast<size_t>(ob) * w_ob_stride;
        const __m256 bv0 = _mm256_loadu_ps(b_p + ob * 8);

        if (has_pair) {
            const float* __restrict__ wb1 = wb0 + w_ob_stride;
            const __m256 bv1 = _mm256_loadu_ps(b_p + (ob + 1) * 8);

            auto store_pair = [&](int32_t x, __m256 a0, __m256 a1) {
                const size_t off0 = static_cast<size_t>(x) * out_c_pad + ob * 8;
                if (res_row) {
                    a0 = _mm256_add_ps(a0, _mm256_loadu_ps(res_row + off0));
                    a1 = _mm256_add_ps(a1, _mm256_loadu_ps(res_row + off0 + 8));
                }
                if (op.relu) {
                    a0 = _mm256_max_ps(a0, vzero);
                    a1 = _mm256_max_ps(a1, vzero);
                }
                _mm256_storeu_ps(out_row + off0, a0);
                _mm256_storeu_ps(out_row + off0 + 8, a1);
            };

            auto do_px1 = [&](int32_t x) {
                __m256 a0 = bv0, a1 = bv1;
                const int32_t ix0 = x * STRIDE - pad;
                for (int32_t ky = 0; ky < KS; ++ky) {
                    int32_t iy = oy * STRIDE + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const float* in_row = in_b + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < KS; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                        const float* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                        const float* wp0 = wb0 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                        const float* wp1 = wb1 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                        for (int32_t ic = 0; ic < in_ch; ++ic) {
                            __m256 xv = _mm256_broadcast_ss(px + ic);
                            a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp0 + ic * 8), a0);
                            a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp1 + ic * 8), a1);
                        }
                    }
                }
                store_pair(x, a0, a1);
            };

            int32_t ox = 0;
            for (; ox < ox_lo && ox < out_w; ++ox) do_px1(ox);
            // OW_BLK=4 x OC_BLK=16 interior kernel (handles out_w >= 6)
            for (; ox + 4 <= ox_hi; ox += 4) {
                __m256 a00 = bv0, a01 = bv0, a02 = bv0, a03 = bv0;
                __m256 a10 = bv1, a11 = bv1, a12 = bv1, a13 = bv1;
                const int32_t ix0 = ox * STRIDE - pad;
                for (int32_t ky = 0; ky < KS; ++ky) {
                    int32_t iy = oy * STRIDE + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const float* in_row = in_b + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < KS; ++kx) {
                        const float* p0 = in_row + static_cast<size_t>(ix0 + kx) * in_c_pad;
                        const float* p1 = p0 + x_step;
                        const float* p2 = p1 + x_step;
                        const float* p3 = p2 + x_step;
                        const float* wp0 = wb0 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                        const float* wp1 = wb1 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                        for (int32_t ic = 0; ic < in_ch; ++ic) {
                            __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8);
                            __m256 w1 = _mm256_loadu_ps(wp1 + ic * 8);
                            __m256 x0 = _mm256_broadcast_ss(p0 + ic);
                            a00 = _mm256_fmadd_ps(x0, w0, a00); a10 = _mm256_fmadd_ps(x0, w1, a10);
                            __m256 x1 = _mm256_broadcast_ss(p1 + ic);
                            a01 = _mm256_fmadd_ps(x1, w0, a01); a11 = _mm256_fmadd_ps(x1, w1, a11);
                            __m256 x2 = _mm256_broadcast_ss(p2 + ic);
                            a02 = _mm256_fmadd_ps(x2, w0, a02); a12 = _mm256_fmadd_ps(x2, w1, a12);
                            __m256 x3 = _mm256_broadcast_ss(p3 + ic);
                            a03 = _mm256_fmadd_ps(x3, w0, a03); a13 = _mm256_fmadd_ps(x3, w1, a13);
                        }
                    }
                }
                store_pair(ox + 0, a00, a10);
                store_pair(ox + 1, a01, a11);
                store_pair(ox + 2, a02, a12);
                store_pair(ox + 3, a03, a13);
            }
            // OW_BLK=2 x OC_BLK=16 interior kernel (vectorizes 4x4 & 8x8 layers!)
            for (; ox + 2 <= ox_hi; ox += 2) {
                __m256 a00 = bv0, a01 = bv0, a10 = bv1, a11 = bv1;
                const int32_t ix0 = ox * STRIDE - pad;
                for (int32_t ky = 0; ky < KS; ++ky) {
                    int32_t iy = oy * STRIDE + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const float* in_row = in_b + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < KS; ++kx) {
                        const float* p0 = in_row + static_cast<size_t>(ix0 + kx) * in_c_pad;
                        const float* p1 = p0 + x_step;
                        const float* wp0 = wb0 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                        const float* wp1 = wb1 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                        for (int32_t ic = 0; ic < in_ch; ++ic) {
                            __m256 w0 = _mm256_loadu_ps(wp0 + ic * 8);
                            __m256 w1 = _mm256_loadu_ps(wp1 + ic * 8);
                            __m256 x0 = _mm256_broadcast_ss(p0 + ic);
                            a00 = _mm256_fmadd_ps(x0, w0, a00); a10 = _mm256_fmadd_ps(x0, w1, a10);
                            __m256 x1 = _mm256_broadcast_ss(p1 + ic);
                            a01 = _mm256_fmadd_ps(x1, w0, a01); a11 = _mm256_fmadd_ps(x1, w1, a11);
                        }
                    }
                }
                store_pair(ox + 0, a00, a10);
                store_pair(ox + 1, a01, a11);
            }
            for (; ox < out_w; ++ox) do_px1(ox);
        } else {
            for (int32_t ox = 0; ox < out_w; ++ox) {
                __m256 a0 = bv0;
                const int32_t ix0 = ox * STRIDE - pad;
                for (int32_t ky = 0; ky < KS; ++ky) {
                    int32_t iy = oy * STRIDE + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const float* in_row = in_b + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < KS; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                        const float* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                        const float* wp0 = wb0 + static_cast<size_t>(ky * KS + kx) * in_ch * 8;
                        for (int32_t ic = 0; ic < in_ch; ++ic) {
                            a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(px + ic), _mm256_loadu_ps(wp0 + ic * 8), a0);
                        }
                    }
                }
                const size_t off0 = static_cast<size_t>(ox) * out_c_pad + ob * 8;
                if (res_row) a0 = _mm256_add_ps(a0, _mm256_loadu_ps(res_row + off0));
                if (op.relu) a0 = _mm256_max_ps(a0, vzero);
                _mm256_storeu_ps(out_row + off0, a0);
            }
        }
    }
}
#endif

static void run_conv2d_fp32(const LaminarCpuOp& op) {
#if defined(__AVX2__) && defined(__FMA__)
    if (op.kernel_size == 3 && op.stride == 1) { run_conv2d_fp32_avx2_spec<3, 1>(op); return; }
    if (op.kernel_size == 3 && op.stride == 2) { run_conv2d_fp32_avx2_spec<3, 2>(op); return; }
    if (op.kernel_size == 1 && op.stride == 1) { run_conv2d_fp32_avx2_spec<1, 1>(op); return; }
#endif
    const int32_t batch = op.batch;
    const int32_t in_ch = op.in_ch;
    const int32_t out_ch = op.out_ch;
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t ks = op.kernel_size;
    const int32_t stride = op.stride;
    const int32_t pad = op.pad;
    const int32_t in_c_pad = pad_up(in_ch, 8);
    const int32_t out_c_pad = pad_up(out_ch, 8);
    const int32_t oc_blocks = (out_ch + 7) / 8;
    const int32_t kk = ks * ks;
    const size_t w_ob_stride = static_cast<size_t>(kk) * in_ch * 8;

    const float* __restrict__ in_all = reinterpret_cast<const float*>(op.in_ptr);
    const float* __restrict__ res_all = op.has_residual ? reinterpret_cast<const float*>(op.res_ptr) : nullptr;
    const float* __restrict__ w_p = reinterpret_cast<const float*>(op.w_ptr);
    const float* __restrict__ b_p = op.b_ptr;
    float* __restrict__ out_all = reinterpret_cast<float*>(op.out_ptr);

    const int32_t total_rows = batch * out_h;

#if defined(_OPENMP)
    #pragma omp for schedule(guided, 2)
#endif
    for (int32_t br = 0; br < total_rows; ++br) {
        const int32_t bi = br / out_h;
        const int32_t oy = br - bi * out_h;
        const float* __restrict__ in_b = in_all + static_cast<size_t>(bi) * in_h * in_w * in_c_pad;
        float* __restrict__ out_row = out_all + (static_cast<size_t>(bi) * out_h + oy) * out_w * out_c_pad;
        const float* __restrict__ res_row = res_all ? (res_all + (static_cast<size_t>(bi) * out_h + oy) * out_w * out_c_pad) : nullptr;

        int32_t ob = 0;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 vzero = _mm256_setzero_ps();
        for (; ob < oc_blocks; ++ob) {
            const float* wb0 = w_p + static_cast<size_t>(ob) * w_ob_stride;
            const __m256 bv0 = _mm256_loadu_ps(b_p + ob * 8);
            for (int32_t ox = 0; ox < out_w; ++ox) {
                __m256 a0 = bv0;
                const int32_t ix0 = ox * stride - pad;
                for (int32_t ky = 0; ky < ks; ++ky) {
                    int32_t iy = oy * stride + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const float* in_row = in_b + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                        const float* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                        const float* wp0 = wb0 + static_cast<size_t>(ky * ks + kx) * in_ch * 8;
                        for (int32_t ic = 0; ic < in_ch; ++ic) {
                            a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(px + ic), _mm256_loadu_ps(wp0 + ic * 8), a0);
                        }
                    }
                }
                const size_t off0 = static_cast<size_t>(ox) * out_c_pad + ob * 8;
                if (res_row) a0 = _mm256_add_ps(a0, _mm256_loadu_ps(res_row + off0));
                if (op.relu) a0 = _mm256_max_ps(a0, vzero);
                _mm256_storeu_ps(out_row + off0, a0);
            }
        }
#elif defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t vzero = vdupq_n_f32(0.0f);
        for (; ob < oc_blocks; ++ob) {
            const float* wb0 = w_p + static_cast<size_t>(ob) * w_ob_stride;
            const float32x4_t bv0 = vld1q_f32(b_p + ob * 8);
            const float32x4_t bv1 = vld1q_f32(b_p + ob * 8 + 4);
            const int32_t ox_lo = (pad + stride - 1) / stride;
            const int32_t ox_hi = std::min(out_w, (in_w + pad - ks) / stride + 1);

            auto do_px = [&](int32_t x) {
                float32x4_t a0 = bv0, a1 = bv1;
                const int32_t ix0 = x * stride - pad;
                for (int32_t ky = 0; ky < ks; ++ky) {
                    int32_t iy = oy * stride + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const float* in_row = in_b + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                        const float* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                        const float* wp = wb0 + static_cast<size_t>(ky * ks + kx) * in_ch * 8;
                        for (int32_t ic = 0; ic < in_ch; ++ic) {
                            float xv = px[ic];
                            a0 = vfmaq_n_f32(a0, vld1q_f32(wp + ic * 8), xv);
                            a1 = vfmaq_n_f32(a1, vld1q_f32(wp + ic * 8 + 4), xv);
                        }
                    }
                }
                const size_t off0 = static_cast<size_t>(x) * out_c_pad + ob * 8;
                if (res_row) {
                    a0 = vaddq_f32(a0, vld1q_f32(res_row + off0));
                    a1 = vaddq_f32(a1, vld1q_f32(res_row + off0 + 4));
                }
                if (op.relu) {
                    a0 = vmaxq_f32(a0, vzero);
                    a1 = vmaxq_f32(a1, vzero);
                }
                vst1q_f32(out_row + off0, a0);
                vst1q_f32(out_row + off0 + 4, a1);
            };

            int32_t ox = 0;
            for (; ox < ox_lo && ox < out_w; ++ox) do_px(ox);
            for (; ox + 4 <= ox_hi; ox += 4) {
                float32x4_t a00 = bv0, a10 = bv1, a01 = bv0, a11 = bv1;
                float32x4_t a02 = bv0, a12 = bv1, a03 = bv0, a13 = bv1;
                const int32_t ix0 = ox * stride - pad;
                const size_t x_step = static_cast<size_t>(stride) * in_c_pad;
                for (int32_t ky = 0; ky < ks; ++ky) {
                    int32_t iy = oy * stride + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const float* in_row = in_b + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        const float* p0 = in_row + static_cast<size_t>(ix0 + kx) * in_c_pad;
                        const float* p1 = p0 + x_step;
                        const float* p2 = p1 + x_step;
                        const float* p3 = p2 + x_step;
                        const float* wp = wb0 + static_cast<size_t>(ky * ks + kx) * in_ch * 8;
                        for (int32_t ic = 0; ic < in_ch; ++ic) {
                            float32x4_t w0 = vld1q_f32(wp + ic * 8);
                            float32x4_t w1 = vld1q_f32(wp + ic * 8 + 4);
                            a00 = vfmaq_n_f32(a00, w0, p0[ic]);
                            a10 = vfmaq_n_f32(a10, w1, p0[ic]);
                            a01 = vfmaq_n_f32(a01, w0, p1[ic]);
                            a11 = vfmaq_n_f32(a11, w1, p1[ic]);
                            a02 = vfmaq_n_f32(a02, w0, p2[ic]);
                            a12 = vfmaq_n_f32(a12, w1, p2[ic]);
                            a03 = vfmaq_n_f32(a03, w0, p3[ic]);
                            a13 = vfmaq_n_f32(a13, w1, p3[ic]);
                        }
                    }
                }
                float32x4_t v0[4] = {a00, a01, a02, a03};
                float32x4_t v1[4] = {a10, a11, a12, a13};
                for (int32_t p = 0; p < 4; ++p) {
                    const size_t off0 = static_cast<size_t>(ox + p) * out_c_pad + ob * 8;
                    if (res_row) {
                        v0[p] = vaddq_f32(v0[p], vld1q_f32(res_row + off0));
                        v1[p] = vaddq_f32(v1[p], vld1q_f32(res_row + off0 + 4));
                    }
                    if (op.relu) {
                        v0[p] = vmaxq_f32(v0[p], vzero);
                        v1[p] = vmaxq_f32(v1[p], vzero);
                    }
                    vst1q_f32(out_row + off0, v0[p]);
                    vst1q_f32(out_row + off0 + 4, v1[p]);
                }
            }
            for (; ox < out_w; ++ox) do_px(ox);
        }
#else
        for (; ob < oc_blocks; ++ob) {
            const float* wb0 = w_p + static_cast<size_t>(ob) * w_ob_stride;
            for (int32_t ox = 0; ox < out_w; ++ox) {
                float acc[8];
                for (int32_t l = 0; l < 8; ++l) acc[l] = b_p[ob * 8 + l];
                const int32_t ix0 = ox * stride - pad;
                for (int32_t ky = 0; ky < ks; ++ky) {
                    int32_t iy = oy * stride + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const float* in_row = in_b + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                        const float* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                        const float* wp = wb0 + static_cast<size_t>(ky * ks + kx) * in_ch * 8;
                        for (int32_t ic = 0; ic < in_ch; ++ic) {
                            float xv = px[ic];
                            for (int32_t l = 0; l < 8; ++l) acc[l] += xv * wp[ic * 8 + l];
                        }
                    }
                }
                const size_t off0 = static_cast<size_t>(ox) * out_c_pad + ob * 8;
                for (int32_t l = 0; l < 8; ++l) {
                    if (res_row) acc[l] += res_row[off0 + l];
                    if (op.relu && acc[l] < 0.0f) acc[l] = 0.0f;
                    out_row[off0 + l] = acc[l];
                }
            }
        }
#endif
    }
}

// ============================================================================
// 3. Hardware AVX-VNNI INT8 Conv2D (_mm256_dpbusd_epi32, OC_BLK=16 x OW_BLK=6)
// ============================================================================

#if defined(__AVX2__)
static inline __m256i vnni_dpbusd(__m256i acc, __m256i a_u8, __m256i b_i8) {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_epi32(acc, a_u8, b_i8);
#else
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i prod16 = _mm256_maddubs_epi16(a_u8, b_i8);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, ones));
#endif
}

static inline void epilogue_store_16u8(
    __m256i a0,
    __m256i a1,
    __m256 sc0,
    __m256 sc1,
    __m256 b0,
    __m256 b1,
    __m256 inv_out_s,
    __m256 res_s,
    const uint8_t* res_ptr,
    int32_t relu,
    __m128i ch_mask,
    uint8_t* dst_ptr
) {
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 v255 = _mm256_set1_ps(255.0f);
    __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), sc0, b0);
    __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1), sc1, b1);
    if (res_ptr) {
        __m128i rb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(res_ptr));
        __m256 r0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(rb));
        __m256 r1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(rb, 8)));
        f0 = _mm256_fmadd_ps(r0, res_s, f0);
        f1 = _mm256_fmadd_ps(r1, res_s, f1);
    }
    if (relu) {
        f0 = _mm256_max_ps(f0, vzero);
        f1 = _mm256_max_ps(f1, vzero);
    }
    f0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f0, inv_out_s), vzero), v255);
    f1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(f1, inv_out_s), vzero), v255);
    __m256i q0 = _mm256_cvtps_epi32(f0);
    __m256i q1 = _mm256_cvtps_epi32(f1);
    // Pack [q0(8xi32), q1(8xi32)] -> 16xu8 in lane order [0..15]
    __m256i p16 = _mm256_packus_epi32(q0, q1);
    p16 = _mm256_permute4x64_epi64(p16, 0xD8);
    __m128i lo16 = _mm256_castsi256_si128(p16);
    __m128i hi16 = _mm256_extracti128_si256(p16, 1);
    __m128i p8 = _mm_and_si128(_mm_packus_epi16(lo16, hi16), ch_mask);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_ptr), p8);
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
template <int KS, int STRIDE, int IC4_CONST>
static void run_conv2d_vnni_u8_spec(const LaminarCpuOp& op) {
    const int32_t in_ch = op.in_ch;
    const int32_t out_ch = op.out_ch;
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t pad = op.pad;
    const int32_t in_c_pad = (IC4_CONST > 0) ? (((IC4_CONST * 4 + 15) / 16) * 16) : pad_up(in_ch, 16);
    const int32_t out_c_pad = pad_up(out_ch, 16);
    const int32_t oc16 = (out_ch + 15) / 16;
    const int32_t ic4 = (IC4_CONST > 0) ? IC4_CONST : ((in_ch + 3) / 4);
    constexpr int32_t KK = KS * KS;
    const size_t w_ob_stride = static_cast<size_t>(KK) * ic4 * 64;
    const size_t x_step = static_cast<size_t>(STRIDE) * in_c_pad;

    const uint8_t* __restrict__ in_all = op.in_ptr;
    const uint8_t* __restrict__ res_all = op.has_residual ? op.res_ptr : nullptr;
    const int8_t* __restrict__ w_all = reinterpret_cast<const int8_t*>(op.w_ptr);
    const float* __restrict__ b_all = op.b_ptr;
    const float* __restrict__ sc_all = op.scale_ptr;
    uint8_t* __restrict__ out_all = op.out_ptr;
    const __m256 v_inv_out = _mm256_set1_ps(op.scale0);
    const __m256 v_res_s = _mm256_set1_ps(op.scale1);
    const int32_t ox_lo = (pad + STRIDE - 1) / STRIDE;
    const int32_t ox_hi = std::min(out_w, (in_w + pad - KS) / STRIDE + 1);
    const int32_t total_work = out_h * oc16;

#if defined(_OPENMP)
    #pragma omp for schedule(guided, 2)
#endif
    for (int32_t wi = 0; wi < total_work; ++wi) {
        const int32_t oy = wi / oc16;
        const int32_t ob = wi - oy * oc16;
        uint8_t* __restrict__ out_row = out_all + static_cast<size_t>(oy) * out_w * out_c_pad;
        const uint8_t* __restrict__ res_row = res_all ? (res_all + static_cast<size_t>(oy) * out_w * out_c_pad) : nullptr;
        const int8_t* __restrict__ wb = w_all + static_cast<size_t>(ob) * w_ob_stride;
        const __m256 sc0 = _mm256_loadu_ps(sc_all + ob * 16);
        const __m256 sc1 = _mm256_loadu_ps(sc_all + ob * 16 + 8);
        const __m256 b0 = _mm256_loadu_ps(b_all + ob * 16);
        const __m256 b1 = _mm256_loadu_ps(b_all + ob * 16 + 8);
        alignas(16) uint8_t mask_arr[16];
        for (int32_t l = 0; l < 16; ++l) {
            mask_arr[l] = (ob * 16 + l < out_ch) ? 0xFFu : 0x00u;
        }
        const __m128i ch_mask = _mm_load_si128(reinterpret_cast<const __m128i*>(mask_arr));

        auto do_px = [&](int32_t x) {
            __m256i a0 = _mm256_setzero_si256();
            __m256i a1 = _mm256_setzero_si256();
            const int32_t ix0 = x * STRIDE - pad;
            for (int32_t ky = 0; ky < KS; ++ky) {
                int32_t iy = oy * STRIDE + ky - pad;
                if constexpr (KS > 1) {
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                }
                const uint8_t* in_row = in_all + static_cast<size_t>(iy) * in_w * in_c_pad;
                for (int32_t kx = 0; kx < KS; ++kx) {
                    int32_t ix = ix0 + kx;
                    if constexpr (KS > 1) {
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                    }
                    const uint8_t* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                    const int8_t* wp = wb + static_cast<size_t>(ky * KS + kx) * ic4 * 64;
                    for (int32_t ig = 0; ig < ic4; ++ig) {
                        int32_t v4;
                        std::memcpy(&v4, px + ig * 4, 4);
                        __m256i xv = _mm256_set1_epi32(v4);
                        __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + ig * 64));
                        __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + ig * 64 + 32));
                        a0 = vnni_dpbusd(a0, xv, w0);
                        a1 = vnni_dpbusd(a1, xv, w1);
                    }
                }
            }
            const size_t off = static_cast<size_t>(x) * out_c_pad + ob * 16;
            epilogue_store_16u8(
                a0, a1, sc0, sc1, b0, b1, v_inv_out, v_res_s,
                res_row ? (res_row + off) : nullptr, op.relu, ch_mask, out_row + off
            );
        };

        int32_t ox = 0;
        for (; ox < ox_lo && ox < out_w; ++ox) do_px(ox);
        // Compile-time unrolled OW_BLK=6 x OC_BLK=16 AVX-VNNI microkernel (12 acc + 2 w + 1 x = 15 YMM)
        for (; ox + 6 <= ox_hi; ox += 6) {
            __m256i a00 = _mm256_setzero_si256(), a10 = _mm256_setzero_si256();
            __m256i a01 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
            __m256i a02 = _mm256_setzero_si256(), a12 = _mm256_setzero_si256();
            __m256i a03 = _mm256_setzero_si256(), a13 = _mm256_setzero_si256();
            __m256i a04 = _mm256_setzero_si256(), a14 = _mm256_setzero_si256();
            __m256i a05 = _mm256_setzero_si256(), a15 = _mm256_setzero_si256();
            const int32_t ix0 = ox * STRIDE - pad;
            for (int32_t ky = 0; ky < KS; ++ky) {
                int32_t iy = oy * STRIDE + ky - pad;
                if constexpr (KS > 1) {
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                }
                const uint8_t* __restrict__ in_row = in_all + static_cast<size_t>(iy) * in_w * in_c_pad;
                for (int32_t kx = 0; kx < KS; ++kx) {
                    const uint8_t* __restrict__ p0 = in_row + static_cast<size_t>(ix0 + kx) * in_c_pad;
                    const uint8_t* __restrict__ p1 = p0 + x_step;
                    const uint8_t* __restrict__ p2 = p1 + x_step;
                    const uint8_t* __restrict__ p3 = p2 + x_step;
                    const uint8_t* __restrict__ p4 = p3 + x_step;
                    const uint8_t* __restrict__ p5 = p4 + x_step;
                    const int8_t* __restrict__ wp = wb + static_cast<size_t>(ky * KS + kx) * ic4 * 64;
                    if constexpr (IC4_CONST > 0) {
                        #pragma GCC unroll 16
                        for (int32_t ig = 0; ig < IC4_CONST; ++ig) {
                            __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + ig * 64));
                            __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + ig * 64 + 32));
                            int32_t v;
                            std::memcpy(&v, p0 + ig * 4, 4);
                            __m256i x = _mm256_set1_epi32(v);
                            a00 = vnni_dpbusd(a00, x, w0); a10 = vnni_dpbusd(a10, x, w1);
                            std::memcpy(&v, p1 + ig * 4, 4);
                            x = _mm256_set1_epi32(v);
                            a01 = vnni_dpbusd(a01, x, w0); a11 = vnni_dpbusd(a11, x, w1);
                            std::memcpy(&v, p2 + ig * 4, 4);
                            x = _mm256_set1_epi32(v);
                            a02 = vnni_dpbusd(a02, x, w0); a12 = vnni_dpbusd(a12, x, w1);
                            std::memcpy(&v, p3 + ig * 4, 4);
                            x = _mm256_set1_epi32(v);
                            a03 = vnni_dpbusd(a03, x, w0); a13 = vnni_dpbusd(a13, x, w1);
                            std::memcpy(&v, p4 + ig * 4, 4);
                            x = _mm256_set1_epi32(v);
                            a04 = vnni_dpbusd(a04, x, w0); a14 = vnni_dpbusd(a14, x, w1);
                            std::memcpy(&v, p5 + ig * 4, 4);
                            x = _mm256_set1_epi32(v);
                            a05 = vnni_dpbusd(a05, x, w0); a15 = vnni_dpbusd(a15, x, w1);
                        }
                    } else {
                        for (int32_t ig = 0; ig < ic4; ++ig) {
                            __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + ig * 64));
                            __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + ig * 64 + 32));
                            int32_t v;
                            std::memcpy(&v, p0 + ig * 4, 4);
                            __m256i x = _mm256_set1_epi32(v);
                            a00 = vnni_dpbusd(a00, x, w0); a10 = vnni_dpbusd(a10, x, w1);
                            std::memcpy(&v, p1 + ig * 4, 4);
                            x = _mm256_set1_epi32(v);
                            a01 = vnni_dpbusd(a01, x, w0); a11 = vnni_dpbusd(a11, x, w1);
                            std::memcpy(&v, p2 + ig * 4, 4);
                            x = _mm256_set1_epi32(v);
                            a02 = vnni_dpbusd(a02, x, w0); a12 = vnni_dpbusd(a12, x, w1);
                            std::memcpy(&v, p3 + ig * 4, 4);
                            x = _mm256_set1_epi32(v);
                            a03 = vnni_dpbusd(a03, x, w0); a13 = vnni_dpbusd(a13, x, w1);
                            std::memcpy(&v, p4 + ig * 4, 4);
                            x = _mm256_set1_epi32(v);
                            a04 = vnni_dpbusd(a04, x, w0); a14 = vnni_dpbusd(a14, x, w1);
                            std::memcpy(&v, p5 + ig * 4, 4);
                            x = _mm256_set1_epi32(v);
                            a05 = vnni_dpbusd(a05, x, w0); a15 = vnni_dpbusd(a15, x, w1);
                        }
                    }
                }
            }
            const __m256i v0[6] = {a00, a01, a02, a03, a04, a05};
            const __m256i v1[6] = {a10, a11, a12, a13, a14, a15};
            for (int32_t p = 0; p < 6; ++p) {
                const size_t off = static_cast<size_t>(ox + p) * out_c_pad + ob * 16;
                epilogue_store_16u8(
                    v0[p], v1[p], sc0, sc1, b0, b1, v_inv_out, v_res_s,
                    res_row ? (res_row + off) : nullptr, op.relu, ch_mask, out_row + off
                );
            }
        }
        for (; ox < out_w; ++ox) do_px(ox);
    }
}
#endif

static void run_conv2d_vnni_u8(const LaminarCpuOp& op) {
#if defined(__AVX2__) && defined(__FMA__)
    const int32_t ic4 = (op.in_ch + 3) / 4;
    if (op.kernel_size == 3 && op.stride == 1) {
        switch (ic4) {
            case 4:  run_conv2d_vnni_u8_spec<3, 1, 4>(op); return;
            case 6:  run_conv2d_vnni_u8_spec<3, 1, 6>(op); return;
            case 8:  run_conv2d_vnni_u8_spec<3, 1, 8>(op); return;
            case 12: run_conv2d_vnni_u8_spec<3, 1, 12>(op); return;
            case 16: run_conv2d_vnni_u8_spec<3, 1, 16>(op); return;
            default: run_conv2d_vnni_u8_spec<3, 1, 0>(op); return;
        }
    }
    if (op.kernel_size == 3 && op.stride == 2) {
        switch (ic4) {
            case 4:  run_conv2d_vnni_u8_spec<3, 2, 4>(op); return;
            case 8:  run_conv2d_vnni_u8_spec<3, 2, 8>(op); return;
            case 12: run_conv2d_vnni_u8_spec<3, 2, 12>(op); return;
            default: run_conv2d_vnni_u8_spec<3, 2, 0>(op); return;
        }
    }
    if (op.kernel_size == 1 && op.stride == 1) {
        switch (ic4) {
            case 6:  run_conv2d_vnni_u8_spec<1, 1, 6>(op); return;
            case 8:  run_conv2d_vnni_u8_spec<1, 1, 8>(op); return;
            case 12: run_conv2d_vnni_u8_spec<1, 1, 12>(op); return;
            case 16: run_conv2d_vnni_u8_spec<1, 1, 16>(op); return;
            default: run_conv2d_vnni_u8_spec<1, 1, 0>(op); return;
        }
    }
#endif
    const int32_t in_ch = op.in_ch;
    const int32_t out_ch = op.out_ch;
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t ks = op.kernel_size;
    const int32_t stride = op.stride;
    const int32_t pad = op.pad;
    const int32_t in_c_pad = pad_up(in_ch, 16);
    const int32_t out_c_pad = pad_up(out_ch, 16);
    const int32_t oc16 = (out_ch + 15) / 16;
    const int32_t ic4_rt = (in_ch + 3) / 4;
    const int32_t kk = ks * ks;
    const size_t w_ob_stride = static_cast<size_t>(kk) * ic4_rt * 64;

    const uint8_t* __restrict__ in_all = op.in_ptr;
    const uint8_t* __restrict__ res_all = op.has_residual ? op.res_ptr : nullptr;
    const int8_t* __restrict__ w_all = reinterpret_cast<const int8_t*>(op.w_ptr);
    const float* __restrict__ b_all = op.b_ptr;
    const float* __restrict__ sc_all = op.scale_ptr;
    uint8_t* __restrict__ out_all = op.out_ptr;
    const float inv_out_s = op.scale0;
    const float res_s = op.scale1;

#if defined(_OPENMP)
    #pragma omp for schedule(guided, 2)
#endif
    for (int32_t oy = 0; oy < out_h; ++oy) {
        uint8_t* __restrict__ out_row = out_all + static_cast<size_t>(oy) * out_w * out_c_pad;
        const uint8_t* __restrict__ res_row = res_all ? (res_all + static_cast<size_t>(oy) * out_w * out_c_pad) : nullptr;
        // Portable exact integer fallback (ARM64 / non-AVX2) matching dpbusd bit-for-bit
        for (int32_t ob = 0; ob < oc16; ++ob) {
            const int8_t* wb = w_all + static_cast<size_t>(ob) * w_ob_stride;
            for (int32_t ox = 0; ox < out_w; ++ox) {
                int32_t acc[16] = {};
                const int32_t ix0 = ox * stride - pad;
                for (int32_t ky = 0; ky < ks; ++ky) {
                    int32_t iy = oy * stride + ky - pad;
                    if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in_h)) continue;
                    const uint8_t* in_row = in_all + static_cast<size_t>(iy) * in_w * in_c_pad;
                    for (int32_t kx = 0; kx < ks; ++kx) {
                        int32_t ix = ix0 + kx;
                        if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(in_w)) continue;
                        const uint8_t* px = in_row + static_cast<size_t>(ix) * in_c_pad;
                        const int8_t* wp = wb + static_cast<size_t>(ky * ks + kx) * ic4_rt * 64;
                        for (int32_t ig = 0; ig < ic4_rt; ++ig) {
                            const uint8_t x0 = px[ig * 4 + 0];
                            const uint8_t x1 = px[ig * 4 + 1];
                            const uint8_t x2 = px[ig * 4 + 2];
                            const uint8_t x3 = px[ig * 4 + 3];
                            const int8_t* wbase = wp + ig * 64;
                            for (int32_t half = 0; half < 2; ++half) {
                                const int8_t* wh = wbase + half * 32;
                                for (int32_t ol = 0; ol < 8; ++ol) {
                                    acc[half * 8 + ol] +=
                                        static_cast<int32_t>(x0) * static_cast<int32_t>(wh[ol * 4 + 0]) +
                                        static_cast<int32_t>(x1) * static_cast<int32_t>(wh[ol * 4 + 1]) +
                                        static_cast<int32_t>(x2) * static_cast<int32_t>(wh[ol * 4 + 2]) +
                                        static_cast<int32_t>(x3) * static_cast<int32_t>(wh[ol * 4 + 3]);
                                }
                            }
                        }
                    }
                }
                const size_t off = static_cast<size_t>(ox) * out_c_pad + ob * 16;
                for (int32_t l = 0; l < 16; ++l) {
                    if (ob * 16 + l >= out_ch) {
                        out_row[off + l] = 0u;
                        continue;
                    }
                    float f = static_cast<float>(acc[l]) * sc_all[ob * 16 + l] + b_all[ob * 16 + l];
                    if (res_row) f += static_cast<float>(res_row[off + l]) * res_s;
                    if (op.relu && f < 0.0f) f = 0.0f;
                    out_row[off + l] = quant_u8(f, inv_out_s);
                }
            }
        }
    }
}

// ============================================================================
// 4. Bilinear 2x Upsample + Lateral Add (FP32 and INT8 u8)
// ============================================================================

static void run_upsample_add_fp32(const LaminarCpuOp& op) {
    const int32_t batch = op.batch;
    const int32_t ch = op.in_ch;
    const int32_t c_pad = pad_up(ch, 8);
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const float* __restrict__ low_all = reinterpret_cast<const float*>(op.in_ptr);
    const float* __restrict__ lat_all = reinterpret_cast<const float*>(op.res_ptr);
    float* __restrict__ out_all = reinterpret_cast<float*>(op.out_ptr);
    const int32_t total_rows = batch * out_h;

#if defined(_OPENMP)
    #pragma omp for schedule(guided, 2)
#endif
    for (int32_t br = 0; br < total_rows; ++br) {
        const int32_t bi = br / out_h;
        const int32_t oy = br - bi * out_h;
        const float* low_b = low_all + static_cast<size_t>(bi) * in_h * in_w * c_pad;
        const float* lat_row = lat_all + (static_cast<size_t>(bi) * out_h + oy) * out_w * c_pad;
        float* out_row = out_all + (static_cast<size_t>(bi) * out_h + oy) * out_w * c_pad;

        float sy = std::clamp((static_cast<float>(oy) + 0.5f) * 0.5f - 0.5f, 0.0f, static_cast<float>(in_h - 1));
        int32_t y0 = static_cast<int32_t>(std::floor(sy));
        int32_t y1 = std::min(y0 + 1, in_h - 1);
        float wy = sy - static_cast<float>(y0);
        float iwy = 1.0f - wy;
        const float* r0 = low_b + static_cast<size_t>(y0) * in_w * c_pad;
        const float* r1 = low_b + static_cast<size_t>(y1) * in_w * c_pad;

        for (int32_t ox = 0; ox < out_w; ++ox) {
            float sx = std::clamp((static_cast<float>(ox) + 0.5f) * 0.5f - 0.5f, 0.0f, static_cast<float>(in_w - 1));
            int32_t x0 = static_cast<int32_t>(std::floor(sx));
            int32_t x1 = std::min(x0 + 1, in_w - 1);
            float wx = sx - static_cast<float>(x0);
            float iwx = 1.0f - wx;
            float w00 = iwy * iwx, w01 = iwy * wx, w10 = wy * iwx, w11 = wy * wx;
            const float* p00 = r0 + x0 * c_pad;
            const float* p01 = r0 + x1 * c_pad;
            const float* p10 = r1 + x0 * c_pad;
            const float* p11 = r1 + x1 * c_pad;
            const float* lp = lat_row + ox * c_pad;
            float* op_px = out_row + ox * c_pad;
            for (int32_t c = 0; c < c_pad; ++c) {
                op_px[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c] + lp[c];
            }
        }
    }
}

static void run_upsample_add_u8(const LaminarCpuOp& op) {
    const int32_t ch = op.in_ch;
    const int32_t c_pad = pad_up(ch, 16);
    const int32_t in_h = op.in_h;
    const int32_t in_w = op.in_w;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const float s_low = op.scale0;
    const float s_lat = op.scale1;
    const float inv_out = op.scale2;
    const uint8_t* __restrict__ low_all = op.in_ptr;
    const uint8_t* __restrict__ lat_all = op.res_ptr;
    uint8_t* __restrict__ out_all = op.out_ptr;

#if defined(_OPENMP)
    #pragma omp for schedule(guided, 2)
#endif
    for (int32_t oy = 0; oy < out_h; ++oy) {
        const uint8_t* lat_row = lat_all + static_cast<size_t>(oy) * out_w * c_pad;
        uint8_t* out_row = out_all + static_cast<size_t>(oy) * out_w * c_pad;
        float sy = std::clamp((static_cast<float>(oy) + 0.5f) * 0.5f - 0.5f, 0.0f, static_cast<float>(in_h - 1));
        int32_t y0 = static_cast<int32_t>(std::floor(sy));
        int32_t y1 = std::min(y0 + 1, in_h - 1);
        float wy = sy - static_cast<float>(y0);
        float iwy = 1.0f - wy;
        const uint8_t* r0 = low_all + static_cast<size_t>(y0) * in_w * c_pad;
        const uint8_t* r1 = low_all + static_cast<size_t>(y1) * in_w * c_pad;

        for (int32_t ox = 0; ox < out_w; ++ox) {
            float sx = std::clamp((static_cast<float>(ox) + 0.5f) * 0.5f - 0.5f, 0.0f, static_cast<float>(in_w - 1));
            int32_t x0 = static_cast<int32_t>(std::floor(sx));
            int32_t x1 = std::min(x0 + 1, in_w - 1);
            float wx = sx - static_cast<float>(x0);
            float iwx = 1.0f - wx;
            float w00 = iwy * iwx * s_low;
            float w01 = iwy * wx * s_low;
            float w10 = wy * iwx * s_low;
            float w11 = wy * wx * s_low;
            const uint8_t* p00 = r0 + x0 * c_pad;
            const uint8_t* p01 = r0 + x1 * c_pad;
            const uint8_t* p10 = r1 + x0 * c_pad;
            const uint8_t* p11 = r1 + x1 * c_pad;
            const uint8_t* lp = lat_row + ox * c_pad;
            uint8_t* op_px = out_row + ox * c_pad;
            for (int32_t c = 0; c < ch; ++c) {
                float v = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c] + s_lat * lp[c];
                op_px[c] = quant_u8(v, inv_out);
            }
            for (int32_t c = ch; c < c_pad; ++c) op_px[c] = 0u;
        }
    }
}

// ============================================================================
// 5. Final 1x1 FP32-Weight Detection Head -> NCHW FP32 [out_ch, H, W]
// ============================================================================

static void run_head_1x1(const LaminarCpuOp& op, bool in_u8) {
    const int32_t in_ch = op.in_ch;
    const int32_t out_ch = op.out_ch;
    const int32_t h = op.in_h;
    const int32_t w = op.in_w;
    const int32_t hw = h * w;
    const int32_t in_c_pad = in_u8 ? pad_up(in_ch, 16) : pad_up(in_ch, 8);
    const float act_s = op.scale0;
    const float* __restrict__ w_oihw = reinterpret_cast<const float*>(op.w_ptr);
    const float* __restrict__ b_p = op.b_ptr;
    float* __restrict__ out_nchw = reinterpret_cast<float*>(op.out_ptr);

#if defined(_OPENMP)
    #pragma omp for schedule(guided, 2)
#endif
    for (int32_t oy = 0; oy < h; ++oy) {
        if (in_u8) {
            const uint8_t* in_row = op.in_ptr + static_cast<size_t>(oy) * w * in_c_pad;
            for (int32_t ox = 0; ox < w; ++ox) {
                const uint8_t* px = in_row + ox * in_c_pad;
                const int32_t pix = oy * w + ox;
                for (int32_t oc = 0; oc < out_ch; ++oc) {
                    float acc = b_p[oc];
                    const float* wr = w_oihw + oc * in_ch;
                    float dot = 0.0f;
                    for (int32_t ic = 0; ic < in_ch; ++ic) {
                        dot += static_cast<float>(px[ic]) * wr[ic];
                    }
                    out_nchw[oc * hw + pix] = acc + dot * act_s;
                }
            }
        } else {
            const float* in_row = reinterpret_cast<const float*>(op.in_ptr) + static_cast<size_t>(oy) * w * in_c_pad;
            for (int32_t ox = 0; ox < w; ++ox) {
                const float* px = in_row + ox * in_c_pad;
                const int32_t pix = oy * w + ox;
                for (int32_t oc = 0; oc < out_ch; ++oc) {
                    float acc = b_p[oc];
                    const float* wr = w_oihw + oc * in_ch;
                    for (int32_t ic = 0; ic < in_ch; ++ic) {
                        acc += px[ic] * wr[ic];
                    }
                    out_nchw[oc * hw + pix] = acc;
                }
            }
        }
    }
}

// ============================================================================
// 6. Batched 2-Frame WarpAffineCrop, 2D DSNT Soft-Argmax, and v2/v3 Semantic Heads
// ============================================================================

static inline void sample_bgr_rgb(
    const uint8_t* frame, int32_t x, int32_t y, int32_t w, int32_t h, float out[3]
) {
    if (static_cast<uint32_t>(x) >= static_cast<uint32_t>(w) ||
        static_cast<uint32_t>(y) >= static_cast<uint32_t>(h)) {
        out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f;
        return;
    }
    constexpr float INV255 = 1.0f / 255.0f;
    const uint8_t* p = frame + (static_cast<size_t>(y) * w + x) * 3;
    out[0] = p[2] * INV255;
    out[1] = p[1] * INV255;
    out[2] = p[0] * INV255;
}

static inline void sample_bilinear_bgr(
    const uint8_t* frame, float sx, float sy, int32_t w, int32_t h, float out[3]
) {
    int32_t ix = static_cast<int32_t>(std::floor(sx));
    int32_t iy = static_cast<int32_t>(std::floor(sy));
    float fx = sx - static_cast<float>(ix);
    float fy = sy - static_cast<float>(iy);
    float ifx = 1.0f - fx, ify = 1.0f - fy;
    float c00[3], c01[3], c10[3], c11[3];
    sample_bgr_rgb(frame, ix, iy, w, h, c00);
    sample_bgr_rgb(frame, ix + 1, iy, w, h, c01);
    sample_bgr_rgb(frame, ix, iy + 1, w, h, c10);
    sample_bgr_rgb(frame, ix + 1, iy + 1, w, h, c11);
    float w00 = ify * ifx, w01 = ify * fx, w10 = fy * ifx, w11 = fy * fx;
    for (int c = 0; c < 3; ++c) {
        out[c] = w00 * c00[c] + w01 * c01[c] + w10 * c10[c] + w11 * c11[c];
    }
}

static void run_warp_affine_crop_fp32(const LaminarCpuOp& op) {
    const int32_t batch = op.batch;
    const int32_t out_h = op.out_h;
    const int32_t out_w = op.out_w;
    const int32_t src_h = op.extra0;
    const int32_t src_w = op.extra1;
    const uint8_t* frame_t = op.in_ptr;
    const uint8_t* frame_p = op.res_ptr;
    const float* h_inv = reinterpret_cast<const float*>(op.w_ptr);
    float* out_all = reinterpret_cast<float*>(op.out_ptr);
    const int32_t total_rows = batch * out_h;

#if defined(_OPENMP)
    #pragma omp for schedule(static)
#endif
    for (int32_t br = 0; br < total_rows; ++br) {
        const int32_t k = br / out_h;
        const int32_t oy = br - k * out_h;
        const float* h0 = h_inv + k * 18;
        const float* h1 = h0 + 9;
        float* out_row = out_all + (static_cast<size_t>(k) * out_h + oy) * out_w * 8;
        float v = static_cast<float>(oy);
        for (int32_t ox = 0; ox < out_w; ++ox) {
            float u = static_cast<float>(ox);
            float inv_w0 = 1.0f / (h0[6] * u + h0[7] * v + h0[8]);
            float sx0 = (h0[0] * u + h0[1] * v + h0[2]) * inv_w0;
            float sy0 = (h0[3] * u + h0[4] * v + h0[5]) * inv_w0;
            float rgb_t[3];
            sample_bilinear_bgr(frame_t, sx0, sy0, src_w, src_h, rgb_t);

            float inv_w1 = 1.0f / (h1[6] * u + h1[7] * v + h1[8]);
            float sx1 = (h1[0] * u + h1[1] * v + h1[2]) * inv_w1;
            float sy1 = (h1[3] * u + h1[4] * v + h1[5]) * inv_w1;
            float rgb_p[3];
            sample_bilinear_bgr(frame_p, sx1, sy1, src_w, src_h, rgb_p);

            float* dst = out_row + ox * 8;
            dst[0] = rgb_t[0]; dst[1] = rgb_t[1]; dst[2] = rgb_t[2];
            dst[3] = rgb_p[0]; dst[4] = rgb_p[1]; dst[5] = rgb_p[2];
            dst[6] = 0.0f;     dst[7] = 0.0f;
        }
    }
}

static void run_dsnt2d_soft_argmax(const LaminarCpuOp& op) {
    const int32_t batch = op.batch;
    const int32_t num_kp = op.in_ch;
    const int32_t h = op.in_h;
    const int32_t w = op.in_w;
    const int32_t c_pad = pad_up(num_kp, 8);
    const int32_t hw = h * w;
    const float inv_w = 1.0f / static_cast<float>(w);
    const float inv_h = 1.0f / static_cast<float>(h);
    const float* logits = reinterpret_cast<const float*>(op.in_ptr);
    float* corners = reinterpret_cast<float*>(op.out_ptr);
    float* vars = reinterpret_cast<float*>(op.out1_ptr);
    const int32_t total = batch * num_kp;

#if defined(_OPENMP)
    #pragma omp for schedule(static)
#endif
    for (int32_t idx = 0; idx < total; ++idx) {
        const int32_t b = idx / num_kp;
        const int32_t kp = idx - b * num_kp;
        const float* base = logits + static_cast<size_t>(b) * hw * c_pad;
        float gmax = -3.402823466e+38f;
        for (int32_t i = 0; i < hw; ++i) {
            float v = base[i * c_pad + kp];
            if (v > gmax) gmax = v;
        }
        float sum_w = 0.0f, sum_x = 0.0f, sum_y = 0.0f;
        for (int32_t y = 0; y < h; ++y) {
            float cy = (static_cast<float>(y) + 0.5f) * inv_h;
            for (int32_t x = 0; x < w; ++x) {
                float ew = std::exp(base[(y * w + x) * c_pad + kp] - gmax);
                sum_w += ew;
                sum_x += ew * ((static_cast<float>(x) + 0.5f) * inv_w);
                sum_y += ew * cy;
            }
        }
        float inv_t = 1.0f / std::max(sum_w, 1e-30f);
        float ex = sum_x * inv_t;
        float ey = sum_y * inv_t;
        float vx = 0.0f, vy = 0.0f;
        for (int32_t y = 0; y < h; ++y) {
            float dy = (static_cast<float>(y) + 0.5f) * inv_h - ey;
            for (int32_t x = 0; x < w; ++x) {
                float p = std::exp(base[(y * w + x) * c_pad + kp] - gmax) * inv_t;
                float dx = (static_cast<float>(x) + 0.5f) * inv_w - ex;
                vx += p * dx * dx;
                vy += p * dy * dy;
            }
        }
        corners[idx * 2 + 0] = ex;
        corners[idx * 2 + 1] = ey;
        vars[idx * 2 + 0] = vx;
        vars[idx * 2 + 1] = vy;
    }
}

static void run_gap_gmp_mlp(const LaminarCpuOp& op) {
    const int32_t batch = op.batch;
    const int32_t ch = op.in_ch;
    const int32_t c_pad = pad_up(ch, 8);
    const int32_t hw = op.in_h * op.in_w;
    const int32_t hidden = op.extra0;
    const int32_t out_dim = op.extra1;
    const int32_t feat_dim = ch * 2;
    const float* feat_in = reinterpret_cast<const float*>(op.in_ptr);
    const float* w1 = reinterpret_cast<const float*>(op.w_ptr);
    const float* b1 = op.b_ptr;
    const float* w2 = reinterpret_cast<const float*>(op.aux0_ptr);
    const float* b2 = reinterpret_cast<const float*>(op.aux1_ptr);
    float* out_sem = reinterpret_cast<float*>(op.out_ptr);

    thread_local static std::vector<float> feat;
    thread_local static std::vector<float> hid;
    if (feat.size() < static_cast<size_t>(feat_dim)) feat.resize(static_cast<size_t>(feat_dim));
    if (hid.size() < static_cast<size_t>(hidden)) hid.resize(static_cast<size_t>(hidden));

#if defined(_OPENMP)
    #pragma omp for schedule(static)
#endif
    for (int32_t b = 0; b < batch; ++b) {
        const float* base = feat_in + static_cast<size_t>(b) * hw * c_pad;
        for (int32_t c = 0; c < ch; ++c) {
            float sum = 0.0f;
            float mx = -3.402823466e+38f;
            for (int32_t i = 0; i < hw; ++i) {
                float v = base[i * c_pad + c];
                sum += v;
                if (v > mx) mx = v;
            }
            feat[c] = sum / static_cast<float>(hw);
            feat[ch + c] = mx;
        }
        for (int32_t h = 0; h < hidden; ++h) {
            float acc = b1[h];
            const float* wr = w1 + h * feat_dim;
            for (int32_t i = 0; i < feat_dim; ++i) acc += wr[i] * feat[i];
            hid[h] = (acc > 0.0f) ? acc : 0.0f;
        }
        float* dst = out_sem + b * out_dim;
        for (int32_t o = 0; o < out_dim; ++o) {
            float acc = b2[o];
            const float* wr = w2 + o * hidden;
            for (int32_t i = 0; i < hidden; ++i) acc += wr[i] * hid[i];
            dst[o] = acc;
        }
    }
}

static void run_masked_pool_mlp(const LaminarCpuOp& op) {
    const int32_t batch = op.batch;
    const int32_t s16_ch = op.in_ch;
    const int32_t s16_c_pad = pad_up(s16_ch, 8);
    const int32_t s16_hw = op.in_h * op.in_w;
    const int32_t f8_ch = op.out_ch;
    const int32_t f8_c_pad = pad_up(f8_ch, 8);
    const int32_t f8_h = op.extra2;
    const int32_t f8_w = op.extra3;
    const int32_t f8_hw = f8_h * f8_w;
    const int32_t hidden = op.extra0;
    const int32_t out_dim = op.extra1;
    const int32_t feat_dim = s16_ch * 2 + f8_ch * 2;

    const float* s16_in = reinterpret_cast<const float*>(op.in_ptr);
    const float* f8_in = reinterpret_cast<const float*>(op.res_ptr);
    const float* corners = op.scale_ptr;
    const float* w1 = reinterpret_cast<const float*>(op.w_ptr);
    const float* b1 = op.b_ptr;
    const float* w2 = reinterpret_cast<const float*>(op.aux0_ptr);
    const float* b2 = reinterpret_cast<const float*>(op.aux1_ptr);
    float* out_sem = reinterpret_cast<float*>(op.out_ptr);

    thread_local static std::vector<float> mask;
    thread_local static std::vector<float> feat;
    thread_local static std::vector<float> hid;
    if (mask.size() < static_cast<size_t>(f8_hw)) mask.resize(static_cast<size_t>(f8_hw));
    if (feat.size() < static_cast<size_t>(feat_dim)) feat.resize(static_cast<size_t>(feat_dim));
    if (hid.size() < static_cast<size_t>(hidden)) hid.resize(static_cast<size_t>(hidden));

#if defined(_OPENMP)
    #pragma omp for schedule(static)
#endif
    for (int32_t b = 0; b < batch; ++b) {
        const float* cb = corners + b * 8;
        float x0 = cb[0], y0 = cb[1], x1 = cb[2], y1 = cb[3];
        float x2 = cb[4], y2 = cb[5], x3 = cb[6], y3 = cb[7];
        float cx = 0.25f * (x0 + x1 + x2 + x3);
        float cy = 0.25f * (y0 + y1 + y2 + y3);
        float min_x = std::min({x0, x1, x2, x3});
        float max_x = std::max({x0, x1, x2, x3});
        float min_y = std::min({y0, y1, y2, y3});
        float max_y = std::max({y0, y1, y2, y3});
        float sx = std::clamp((max_x - min_x) * 0.5f, 0.14f, 0.5f);
        float sy = std::clamp((max_y - min_y) * 0.5f, 0.14f, 0.5f);
        float msum = 0.0f;
        for (int32_t gy = 0; gy < f8_h; ++gy) {
            float fy = (static_cast<float>(gy) + 0.5f) / static_cast<float>(f8_h);
            float dy = (fy - cy) / sy;
            for (int32_t gx = 0; gx < f8_w; ++gx) {
                float fx = (static_cast<float>(gx) + 0.5f) / static_cast<float>(f8_w);
                float dx = (fx - cx) / sx;
                float m = std::exp(-0.5f * (dx * dx + dy * dy));
                mask[gy * f8_w + gx] = m;
                msum += m;
            }
        }
        msum = std::max(msum, 1e-4f);

        const float* s16_b = s16_in + static_cast<size_t>(b) * s16_hw * s16_c_pad;
        for (int32_t c = 0; c < s16_ch; ++c) {
            float sum = 0.0f, mx = -3.402823466e+38f;
            for (int32_t i = 0; i < s16_hw; ++i) {
                float v = s16_b[i * s16_c_pad + c];
                sum += v;
                if (v > mx) mx = v;
            }
            feat[c] = sum / static_cast<float>(s16_hw);
            feat[s16_ch + c] = mx;
        }
        const float* f8_b = f8_in + static_cast<size_t>(b) * f8_hw * f8_c_pad;
        const int32_t f8_off = s16_ch * 2;
        for (int32_t c = 0; c < f8_ch; ++c) {
            float sum = 0.0f, mx = -3.402823466e+38f;
            for (int32_t i = 0; i < f8_hw; ++i) {
                float v = f8_b[i * f8_c_pad + c] * mask[i];
                sum += v;
                if (v > mx) mx = v;
            }
            feat[f8_off + c] = sum / msum;
            feat[f8_off + f8_ch + c] = mx;
        }
        for (int32_t h = 0; h < hidden; ++h) {
            float acc = b1[h];
            const float* wr = w1 + h * feat_dim;
            for (int32_t i = 0; i < feat_dim; ++i) acc += wr[i] * feat[i];
            hid[h] = (acc > 0.0f) ? acc : 0.0f;
        }
        float* dst = out_sem + b * out_dim;
        for (int32_t o = 0; o < out_dim; ++o) {
            float acc = b2[o];
            const float* wr = w2 + o * hidden;
            for (int32_t i = 0; i < hidden; ++i) acc += wr[i] * hid[i];
            dst[o] = acc;
        }
    }
}

// ============================================================================
// Single Parallel-Region Graph Executor (Zero Per-Layer OpenMP Fork/Join!)
// ============================================================================

extern "C" void laminar_cpu_vision_run_graph(
    const LaminarCpuOp* ops,
    int32_t num_ops,
    int32_t num_threads
) {
#if defined(_OPENMP)
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
    #pragma omp parallel
#else
    (void)num_threads;
#endif
    {
        for (int32_t i = 0; i < num_ops; ++i) {
            const LaminarCpuOp& op = ops[i];
            switch (op.kind) {
                case OP_BGR_LETTERBOX_STEM_FP32:
                    run_bgr_letterbox_stem(op, false);
                    break;
                case OP_BGR_LETTERBOX_STEM_U8:
                    run_bgr_letterbox_stem(op, true);
                    break;
                case OP_NCHW_STEM_FP32:
                    run_nchw_stem(op, false);
                    break;
                case OP_NCHW_STEM_U8:
                    run_nchw_stem(op, true);
                    break;
                case OP_CONV2D_FP32:
                    run_conv2d_fp32(op);
                    break;
                case OP_CONV2D_VNNI_U8:
                    run_conv2d_vnni_u8(op);
                    break;
                case OP_UPSAMPLE_ADD_FP32:
                    run_upsample_add_fp32(op);
                    break;
                case OP_UPSAMPLE_ADD_U8:
                    run_upsample_add_u8(op);
                    break;
                case OP_HEAD_1X1_FP32:
                    run_head_1x1(op, false);
                    break;
                case OP_HEAD_1X1_U8:
                    run_head_1x1(op, true);
                    break;
                case OP_WARP_AFFINE_CROP_FP32:
                    run_warp_affine_crop_fp32(op);
                    break;
                case OP_DSNT_2D_SOFTMAX:
                    run_dsnt2d_soft_argmax(op);
                    break;
                case OP_GAP_GMP_MLP:
                    run_gap_gmp_mlp(op);
                    break;
                case OP_MASKED_POOL_MLP:
                    run_masked_pool_mlp(op);
                    break;
                default:
                    break;
            }
        }
    }
}

extern "C" int32_t laminar_cpu_vision_isa_flags() {
    int32_t f = 0;
#if defined(__AVX2__)
    f |= 1;
#endif
#if defined(__FMA__)
    f |= 2;
#endif
#if defined(__AVXVNNI__)
    f |= 4;
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
    f |= 8;
#endif
#if defined(_OPENMP)
    f |= 16;
#endif
    return f;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_vision_emitter_and_packers_are_well_formed() {
        let em = emit_cpu_vision_library(TargetArch::CpuAvx2);
        assert_eq!(em.entry_symbol, "laminar_cpu_vision_run_graph");
        assert!(em.source.contains("_mm256_dpbusd_epi32"));
        assert!(em.source.contains("vfmaq_n_f32"));
        assert!(em.source.contains("laminar_cpu_vision_isa_flags"));

        let w_f32: Vec<f32> = (0..12 * 6 * 9).map(|i| i as f32 * 0.01).collect();
        let pf = pack_weights_oihw_to_cpu_f32_oc8(&w_f32, 12, 6, 3).expect("pack f32");
        assert_eq!(pf.len(), 2 * 9 * 6 * 8);

        let w_i8: Vec<i8> = (0..24 * 16 * 9).map(|i| ((i % 13) as i8) - 6).collect();
        let pi = pack_weights_oihw_to_cpu_vnni_oc16_ic4(&w_i8, 24, 16, 3).expect("pack vnni");
        assert_eq!(pi.len(), 2 * 9 * 4 * 64);
    }
}
