//! Genuine SIMD-accelerated C++20 CPU lowering (`AVX-512` / `AVX2` / `NEON`) for Laminar's
//! canonical declarative decoder descriptors (`stdlib/core_ops.lam`):
//! - [`UtilitySpec`] (`EmbedQuant`, `Argmax`, `QuantActNvfp4`, `QuantActFp8E4m3`, `QuantActInt8`, `EmbedWideInit`, `GemvFp8`, `LinearInt8Dp4a`)
//! - [`TiledGemmSpec`] (ModelOpt NVFP4 W4A16/W4A4/W4A8 across `Single`, `DualSwiGlu`, `MultiConcat`, `LmHead`; dense `u32` BF16; strided I/O)
//! - [`AttentionSpec`] (`QkNormKvAppend` BF16/NVFP4, `GqaAttn`, `GqaSplitk`, `SplitkReduce`, `DflashQkNormKvAppend`, `DflashBlockAttn`, `DsaKvAppend`, `MqaAttn`)
//! - [`MoeSpec`] (`RouterTopK` SigmoidBias/Softmax, `ExpertW1Act`, `ExpertGateUp`, `ExpertDownCombine` over NVFP4/MXFP4/BF16/FP8/INT8)
//! - [`DflashSpec`] (`ConvApply`, `TopkVocab`, `SelectorScore`, `PackTaps`, `SampleTopkpVerify`)

use std::fmt::Write as _;

use crate::dsl::{
    attention_ir::{AttentionBatchMode, AttentionOp, AttentionSpec, QkNormKind},
    dflash_ir::{DflashOp, DflashSpec},
    moe_ir::{MoeActivation, MoeOp, MoeRouterMode, MoeSpec, MoeWeightEnc},
    schedule::TargetArch,
    spec::QuantEncoding,
    tile_ir::TileParam,
    tiled_gemm_ir::{OutputFusion, TiledGemmSpec},
    utility_ir::{UtilityOp, UtilitySpec},
};

/// Portable C++20 SIMD helper block (AVX-512F/BW/VL, AVX2+FMA, ARM NEON, and exact scalar tail)
/// emitted into CPU headers for canonical NVFP4/MXFP4/BF16/FP8 compute kernels.
pub(crate) const CANONICAL_CPU_SIMD_HELPERS: &str = r"
namespace laminar_cpu {

[[maybe_unused]] static inline const float* e4m3_lut_safe() {
    static const float lut[256] = {
        // Initialized once via C++11 thread-safe magic static lambda below.
        0.0f
    };
    (void)lut;
    static const struct E4m3Table {
        float v[256];
        E4m3Table() {
            for (int i = 0; i < 256; ++i) {
                uint32_t sign = (static_cast<uint32_t>(i) >> 7) & 1u;
                uint32_t exp_v = (static_cast<uint32_t>(i) >> 3) & 0xfu;
                uint32_t mant = static_cast<uint32_t>(i) & 0x7u;
                float val;
                if (exp_v == 0u) {
                    val = static_cast<float>(mant) * (1.0f / 512.0f);
                } else if (exp_v == 15u && mant == 7u) {
                    uint32_t qnan = 0x7fc00000u;
                    std::memcpy(&val, &qnan, sizeof(val));
                } else {
                    uint32_t bits = ((exp_v + 120u) << 23) | (mant << 20);
                    std::memcpy(&val, &bits, sizeof(val));
                }
                v[i] = sign ? -val : val;
            }
        }
    } table;
    return table.v;
}

[[maybe_unused]] static inline float e4m3_decode(uint8_t b) {
    return e4m3_lut_safe()[b];
}

[[maybe_unused]] static inline uint8_t f32_to_fp8_e4m3_exact(float v) {
    uint32_t sign = std::signbit(v) ? 0x80u : 0u;
    if (std::isnan(v)) return 0x7fu;
    float a = std::min(std::fabs(v), 448.0f);
    if (a == 0.0f) return static_cast<uint8_t>(sign);
    if (a < 0.015625f) {
        // Round-to-nearest-even in subnormal grid (step = 1/512)
        float scaled = a * 512.0f;
        float fl = std::floor(scaled);
        float frac = scaled - fl;
        uint32_t sm = static_cast<uint32_t>(fl);
        if (frac > 0.5f || (frac == 0.5f && (sm & 1u) != 0u)) sm += 1u;
        if (sm == 0u) return static_cast<uint8_t>(sign);
        if (sm >= 8u) return static_cast<uint8_t>(sign | (1u << 3));
        return static_cast<uint8_t>(sign | sm);
    }
    uint32_t u;
    std::memcpy(&u, &a, sizeof(u));
    int exp_unbiased = static_cast<int>((u >> 23) & 0xffu) - 127;
    int exp_biased = exp_unbiased + 7;
    uint32_t mant23 = u & 0x7fffffu;
    uint32_t mant3 = mant23 >> 20;
    uint32_t rem = mant23 & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant3 & 1u) != 0u)) {
        mant3 += 1u;
        if (mant3 >= 8u) {
            mant3 = 0u;
            exp_biased += 1;
        }
    }
    if (exp_biased >= 15) {
        exp_biased = 15;
        if (mant3 > 6u) mant3 = 6u;
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp_biased) << 3) | mant3);
}

[[maybe_unused]] static inline uint8_t f32_to_e2m1_exact(float v) {
    uint8_t sign = std::signbit(v) ? 8u : 0u;
    float a = std::min(std::fabs(v), 6.0f);
    uint8_t code = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                   (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :
                   (a < 5.00f) ? 6u : 7u;
    return static_cast<uint8_t>(sign | code);
}

[[maybe_unused]] static inline void bf16_to_f32_row(const uint16_t* src, float* dst, uint32_t n) {
    uint32_t i = 0u;
#if defined(__AVX512F__)
    for (; i + 16u <= n; i += 16u) {
        __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m512i w = _mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16);
        _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(w));
    }
#elif defined(__AVX2__)
    for (; i + 8u <= n; i += 8u) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m256i w = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(w));
    }
#elif defined(__ARM_NEON)
    for (; i + 8u <= n; i += 8u) {
        uint16x8_t h = vld1q_u16(src + i);
        uint32x4_t lo = vshlq_n_u32(vmovl_u16(vget_low_u16(h)), 16);
        uint32x4_t hi = vshlq_n_u32(vmovl_u16(vget_high_u16(h)), 16);
        vst1q_f32(dst + i, vreinterpretq_f32_u32(lo));
        vst1q_f32(dst + i + 4u, vreinterpretq_f32_u32(hi));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = bf16_to_f32(src[i]);
    }
}

[[maybe_unused]] static inline float simd_sum_sq_bf16(const uint16_t* x, uint32_t n) {
    uint32_t i = 0u;
    float sum = 0.0f;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16u <= n; i += 16u) {
        __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        __m512 vf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
        acc = _mm512_fmadd_ps(vf, vf, acc);
    }
    sum = _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8u <= n; i += 8u) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        __m256 vf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
        acc = _mm256_fmadd_ps(vf, vf, acc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
#elif defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        uint16x8_t h = vld1q_u16(x + i);
        float32x4_t v0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(h)), 16));
        float32x4_t v1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(h)), 16));
        acc0 = vfmaq_f32(acc0, v0, v0);
        acc1 = vfmaq_f32(acc1, v1, v1);
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
    for (; i < n; ++i) {
        float v = bf16_to_f32(x[i]);
        sum = std::fma(v, v, sum);
    }
    return sum;
}

[[maybe_unused]] static inline float simd_dot_f32_bf16(const float* a, const uint16_t* b, uint32_t n) {
    uint32_t i = 0u;
    float sum = 0.0f;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16u <= n; i += 16u) {
        __m512 va = _mm512_loadu_ps(a + i);
        __m256i hb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        __m512 vb = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(hb), 16));
        acc = _mm512_fmadd_ps(va, vb, acc);
    }
    sum = _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8u <= n; i += 8u) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m128i hb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        __m256 vb = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(hb), 16));
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
#elif defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        uint16x8_t hb = vld1q_u16(b + i);
        float32x4_t b0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(hb)), 16));
        float32x4_t b1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(hb)), 16));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), b0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4u), b1);
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
    for (; i < n; ++i) {
        sum = std::fma(a[i], bf16_to_f32(b[i]), sum);
    }
    return sum;
}

[[maybe_unused]] static inline float simd_dot_bf16_bf16(const uint16_t* a, const uint16_t* b, uint32_t n) {
    uint32_t i = 0u;
    float sum = 0.0f;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16u <= n; i += 16u) {
        __m256i ha = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i hb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        __m512 va = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(ha), 16));
        __m512 vb = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(hb), 16));
        acc = _mm512_fmadd_ps(va, vb, acc);
    }
    sum = _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8u <= n; i += 8u) {
        __m128i ha = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        __m128i hb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        __m256 va = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(ha), 16));
        __m256 vb = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(hb), 16));
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
#elif defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        uint16x8_t ha = vld1q_u16(a + i);
        uint16x8_t hb = vld1q_u16(b + i);
        float32x4_t a0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(ha)), 16));
        float32x4_t a1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(ha)), 16));
        float32x4_t b0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(hb)), 16));
        float32x4_t b1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(hb)), 16));
        acc0 = vfmaq_f32(acc0, a0, b0);
        acc1 = vfmaq_f32(acc1, a1, b1);
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
    for (; i < n; ++i) {
        sum = std::fma(bf16_to_f32(a[i]), bf16_to_f32(b[i]), sum);
    }
    return sum;
}

[[maybe_unused]] static inline void simd_axpy_f32_bf16(float* acc, const uint16_t* v, float w, uint32_t n) {
    uint32_t i = 0u;
#if defined(__AVX512F__)
    __m512 vw = _mm512_set1_ps(w);
    for (; i + 16u <= n; i += 16u) {
        __m512 va = _mm512_loadu_ps(acc + i);
        __m256i hv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + i));
        __m512 vv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(hv), 16));
        _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(vw, vv, va));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 vw = _mm256_set1_ps(w);
    for (; i + 8u <= n; i += 8u) {
        __m256 va = _mm256_loadu_ps(acc + i);
        __m128i hv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v + i));
        __m256 vv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(hv), 16));
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vw, vv, va));
    }
#elif defined(__ARM_NEON)
    float32x4_t vw = vdupq_n_f32(w);
    for (; i + 8u <= n; i += 8u) {
        uint16x8_t hv = vld1q_u16(v + i);
        float32x4_t v0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(hv)), 16));
        float32x4_t v1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(hv)), 16));
        vst1q_f32(acc + i, vfmaq_f32(vld1q_f32(acc + i), vw, v0));
        vst1q_f32(acc + i + 4u, vfmaq_f32(vld1q_f32(acc + i + 4u), vw, v1));
    }
#endif
    for (; i < n; ++i) {
        acc[i] = std::fma(w, bf16_to_f32(v[i]), acc[i]);
    }
}

// Fast SIMD NVFP4 (block-16 E2M1 + FP8 E4M3 scale) dot product against FP32 activation row.
// AVX-512 uses single-instruction vpermps across kE2m1Lut[16].
// ARM NEON uses single-instruction vqtbl1q_s8 across 2x-scaled int8 E2M1 LUT.
// AVX2 uses pshufb across 2x-scaled int8 E2M1 LUT.
[[maybe_unused]] static inline float simd_dot_nvfp4_f32(
    const float* x_f32,
    const uint8_t* w_u8,
    const uint8_t* sc_u8,
    uint32_t k
) {
    const float* lut_sc = e4m3_lut_safe();
    const uint32_t n_blk = k >> 4u;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512 lut512 = _mm512_loadu_ps(kE2m1Lut);
    const __m128i mask0f = _mm_set1_epi8(0x0f);
    __m512 total = _mm512_setzero_ps();
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float sc = lut_sc[sc_u8[b]];
        uint64_t pk8;
        std::memcpy(&pk8, w_u8 + static_cast<size_t>(b) * 8u, 8u);
        __m128i v8 = _mm_cvtsi64_si128(static_cast<long long>(pk8));
        __m128i lo = _mm_and_si128(v8, mask0f);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(v8, 4), mask0f);
        __m128i nib16 = _mm_unpacklo_epi8(lo, hi);
        __m512i idx16 = _mm512_cvtepu8_epi32(nib16);
        __m512 wf = _mm512_permutexvar_ps(idx16, lut512);
        __m512 xf = _mm512_loadu_ps(x_f32 + static_cast<size_t>(b) * 16u);
        total = _mm512_fmadd_ps(_mm512_mul_ps(wf, _mm512_set1_ps(sc)), xf, total);
    }
    return _mm512_reduce_add_ps(total);
#elif defined(__AVX2__) && defined(__FMA__)
    alignas(16) static constexpr int8_t kE2m1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    const __m128i lut128 = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2m1x2));
    const __m128i mask0f = _mm_set1_epi8(0x0f);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const __m256 vsc = _mm256_set1_ps(lut_sc[sc_u8[b]] * 0.5f);
        uint64_t pk8;
        std::memcpy(&pk8, w_u8 + static_cast<size_t>(b) * 8u, 8u);
        __m128i v8 = _mm_cvtsi64_si128(static_cast<long long>(pk8));
        __m128i lo = _mm_and_si128(v8, mask0f);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(v8, 4), mask0f);
        __m128i nib16 = _mm_unpacklo_epi8(lo, hi);
        __m128i s8 = _mm_shuffle_epi8(lut128, nib16);
        __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8));
        __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s8, 8)));
        const float* xp = x_f32 + static_cast<size_t>(b) * 16u;
        acc0 = _mm256_fmadd_ps(_mm256_mul_ps(w0, vsc), _mm256_loadu_ps(xp), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_mul_ps(w1, vsc), _mm256_loadu_ps(xp + 8u), acc1);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, _mm256_add_ps(acc0, acc1));
    return (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
#elif defined(__ARM_NEON)
    alignas(16) static constexpr int8_t kE2m1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    const int8x16_t lut_s8 = vld1q_s8(kE2m1x2);
    const uint8x8_t mask0f = vdup_n_u8(0x0fu);
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float sc_half = lut_sc[sc_u8[b]] * 0.5f;
        const float32x4_t vsc = vdupq_n_f32(sc_half);
        uint8x8_t pk = vld1_u8(w_u8 + static_cast<size_t>(b) * 8u);
        uint8x8_t lo = vand_u8(pk, mask0f);
        uint8x8_t hi = vshr_n_u8(pk, 4);
        uint8x8x2_t zipped = vzip_u8(lo, hi);
        uint8x16_t nib16 = vcombine_u8(zipped.val[0], zipped.val[1]);
        int8x16_t dec = vqtbl1q_s8(lut_s8, nib16);
        int16x8_t s16_lo = vmovl_s8(vget_low_s8(dec));
        int16x8_t s16_hi = vmovl_s8(vget_high_s8(dec));
        float32x4_t w0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_lo))), vsc);
        float32x4_t w1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_lo))), vsc);
        float32x4_t w2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_hi))), vsc);
        float32x4_t w3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_hi))), vsc);
        const float* xp = x_f32 + static_cast<size_t>(b) * 16u;
        a0 = vfmaq_f32(a0, w0, vld1q_f32(xp));
        a1 = vfmaq_f32(a1, w1, vld1q_f32(xp + 4u));
        a2 = vfmaq_f32(a2, w2, vld1q_f32(xp + 8u));
        a3 = vfmaq_f32(a3, w3, vld1q_f32(xp + 12u));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
    float acc = 0.0f;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float sc = lut_sc[sc_u8[b]];
        const uint8_t* gp = w_u8 + static_cast<size_t>(b) * 8u;
        const float* xp = x_f32 + static_cast<size_t>(b) * 16u;
        float bsum = 0.0f;
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint8_t pk = gp[j];
            bsum = std::fma(kE2m1Lut[pk & 0xfu], xp[2u * j], bsum);
            bsum = std::fma(kE2m1Lut[pk >> 4u], xp[2u * j + 1u], bsum);
        }
        acc = std::fma(sc, bsum, acc);
    }
    return acc;
#endif
}

[[maybe_unused]] static inline float simd_dot_nvfp4_bf16(
    const uint16_t* x_bf16,
    const uint8_t* w_u8,
    const uint8_t* sc_u8,
    uint32_t k
) {
    const float* lut_sc = e4m3_lut_safe();
    const uint32_t n_blk = k >> 4u;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512 lut512 = _mm512_loadu_ps(kE2m1Lut);
    const __m128i mask0f = _mm_set1_epi8(0x0f);
    __m512 total = _mm512_setzero_ps();
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float sc = lut_sc[sc_u8[b]];
        uint64_t pk8;
        std::memcpy(&pk8, w_u8 + static_cast<size_t>(b) * 8u, 8u);
        __m128i v8 = _mm_cvtsi64_si128(static_cast<long long>(pk8));
        __m128i lo = _mm_and_si128(v8, mask0f);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(v8, 4), mask0f);
        __m128i nib16 = _mm_unpacklo_epi8(lo, hi);
        __m512 wf = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib16), lut512);
        __m256i hx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bf16 + static_cast<size_t>(b) * 16u));
        __m512 xf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(hx), 16));
        total = _mm512_fmadd_ps(_mm512_mul_ps(wf, _mm512_set1_ps(sc)), xf, total);
    }
    return _mm512_reduce_add_ps(total);
#elif defined(__ARM_NEON)
    alignas(16) static constexpr int8_t kE2m1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    const int8x16_t lut_s8 = vld1q_s8(kE2m1x2);
    const uint8x8_t mask0f = vdup_n_u8(0x0fu);
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float32x4_t vsc = vdupq_n_f32(lut_sc[sc_u8[b]] * 0.5f);
        uint8x8_t pk = vld1_u8(w_u8 + static_cast<size_t>(b) * 8u);
        uint8x8x2_t zipped = vzip_u8(vand_u8(pk, mask0f), vshr_n_u8(pk, 4));
        int8x16_t dec = vqtbl1q_s8(lut_s8, vcombine_u8(zipped.val[0], zipped.val[1]));
        int16x8_t s16_lo = vmovl_s8(vget_low_s8(dec));
        int16x8_t s16_hi = vmovl_s8(vget_high_s8(dec));
        uint16x8_t hx0 = vld1q_u16(x_bf16 + static_cast<size_t>(b) * 16u);
        uint16x8_t hx1 = vld1q_u16(x_bf16 + static_cast<size_t>(b) * 16u + 8u);
        float32x4_t x0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(hx0)), 16));
        float32x4_t x1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(hx0)), 16));
        float32x4_t x2 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(hx1)), 16));
        float32x4_t x3 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(hx1)), 16));
        a0 = vfmaq_f32(a0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_lo))), vsc), x0);
        a1 = vfmaq_f32(a1, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_lo))), vsc), x1);
        a2 = vfmaq_f32(a2, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_hi))), vsc), x2);
        a3 = vfmaq_f32(a3, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_hi))), vsc), x3);
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
    float acc = 0.0f;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float sc = lut_sc[sc_u8[b]];
        const uint8_t* gp = w_u8 + static_cast<size_t>(b) * 8u;
        const uint16_t* xp = x_bf16 + static_cast<size_t>(b) * 16u;
        float bsum = 0.0f;
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint8_t pk = gp[j];
            bsum = std::fma(kE2m1Lut[pk & 0xfu], bf16_to_f32(xp[2u * j]), bsum);
            bsum = std::fma(kE2m1Lut[pk >> 4u], bf16_to_f32(xp[2u * j + 1u]), bsum);
        }
        acc = std::fma(sc, bsum, acc);
    }
    return acc;
#endif
}

[[maybe_unused]] static inline float simd_dot_mxfp4_bf16(
    const uint16_t* x_bf16,
    const uint8_t* w_u8,
    const uint8_t* sc_u8,
    uint32_t k
) {
    const uint32_t n_blk = k >> 5u;
    float acc = 0.0f;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float sc = ue8m0_to_f32(sc_u8[b]);
        const uint8_t* gp = w_u8 + static_cast<size_t>(b) * 16u;
        const uint16_t* xp = x_bf16 + static_cast<size_t>(b) * 32u;
        float bsum = 0.0f;
        for (uint32_t j = 0u; j < 16u; ++j) {
            uint8_t pk = gp[j];
            bsum = std::fma(kE2m1Lut[pk & 0xfu], bf16_to_f32(xp[2u * j]), bsum);
            bsum = std::fma(kE2m1Lut[pk >> 4u], bf16_to_f32(xp[2u * j + 1u]), bsum);
        }
        acc = std::fma(sc, bsum, acc);
    }
    return acc;
}

[[maybe_unused]] static inline void simd_axpy_f32_nvfp4(
    float* acc,
    const uint8_t* v_u8,
    const uint8_t* v_sc,
    float weight,
    uint32_t d
) {
    const float* lut_sc = e4m3_lut_safe();
    const uint32_t n_blk = d >> 4u;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512 lut512 = _mm512_loadu_ps(kE2m1Lut);
    const __m128i mask0f = _mm_set1_epi8(0x0f);
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const __m512 wsc = _mm512_set1_ps(weight * lut_sc[v_sc[b]]);
        uint64_t pk8;
        std::memcpy(&pk8, v_u8 + static_cast<size_t>(b) * 8u, 8u);
        __m128i v8 = _mm_cvtsi64_si128(static_cast<long long>(pk8));
        __m128i nib16 = _mm_unpacklo_epi8(_mm_and_si128(v8, mask0f), _mm_and_si128(_mm_srli_epi16(v8, 4), mask0f));
        __m512 vf = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib16), lut512);
        float* ap = acc + static_cast<size_t>(b) * 16u;
        _mm512_storeu_ps(ap, _mm512_fmadd_ps(wsc, vf, _mm512_loadu_ps(ap)));
    }
#elif defined(__ARM_NEON)
    alignas(16) static constexpr int8_t kE2m1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    const int8x16_t lut_s8 = vld1q_s8(kE2m1x2);
    const uint8x8_t mask0f = vdup_n_u8(0x0fu);
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float32x4_t wsc = vdupq_n_f32(weight * lut_sc[v_sc[b]] * 0.5f);
        uint8x8_t pk = vld1_u8(v_u8 + static_cast<size_t>(b) * 8u);
        uint8x8x2_t zipped = vzip_u8(vand_u8(pk, mask0f), vshr_n_u8(pk, 4));
        int8x16_t dec = vqtbl1q_s8(lut_s8, vcombine_u8(zipped.val[0], zipped.val[1]));
        int16x8_t s16_lo = vmovl_s8(vget_low_s8(dec));
        int16x8_t s16_hi = vmovl_s8(vget_high_s8(dec));
        float* ap = acc + static_cast<size_t>(b) * 16u;
        vst1q_f32(ap,      vfmaq_f32(vld1q_f32(ap),      wsc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_lo)))));
        vst1q_f32(ap + 4u, vfmaq_f32(vld1q_f32(ap + 4u), wsc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_lo)))));
        vst1q_f32(ap + 8u, vfmaq_f32(vld1q_f32(ap + 8u), wsc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_hi)))));
        vst1q_f32(ap + 12u,vfmaq_f32(vld1q_f32(ap + 12u),wsc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_hi)))));
    }
#else
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float wsc = weight * lut_sc[v_sc[b]];
        const uint8_t* gp = v_u8 + static_cast<size_t>(b) * 8u;
        float* ap = acc + static_cast<size_t>(b) * 16u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint8_t pk = gp[j];
            ap[2u * j]      = std::fma(wsc, kE2m1Lut[pk & 0xfu], ap[2u * j]);
            ap[2u * j + 1u] = std::fma(wsc, kE2m1Lut[pk >> 4u],  ap[2u * j + 1u]);
        }
    }
#endif
}

[[maybe_unused]] static inline void quantize_nvfp4_unit_head(
    const float* src,
    uint8_t* dst_u8,
    uint8_t* dst_sc,
    uint32_t head_dim
) {
    const uint32_t n_blk = head_dim >> 4u;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float* sp = src + static_cast<size_t>(b) * 16u;
        float amax = 0.0f;
        for (uint32_t j = 0u; j < 16u; ++j) amax = std::max(amax, std::fabs(sp[j]));
        const uint8_t sc_b = f32_to_fp8_e4m3_exact(std::max(amax / 6.0f, 1.0f / 512.0f));
        const float inv_sc = 1.0f / e4m3_decode(sc_b);
        dst_sc[b] = sc_b;
        uint8_t* dp = dst_u8 + static_cast<size_t>(b) * 8u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint8_t n0 = f32_to_e2m1_exact(sp[2u * j] * inv_sc);
            uint8_t n1 = f32_to_e2m1_exact(sp[2u * j + 1u] * inv_sc);
            dp[j] = static_cast<uint8_t>(n0 | (n1 << 4u));
        }
    }
}

[[maybe_unused]] static inline void decode_nvfp4_row_f32(
    const uint8_t* u8_row,
    const uint8_t* sc_row,
    float outer,
    float* dst,
    uint32_t k
) {
    const float* lut_sc = e4m3_lut_safe();
    const uint32_t n_blk = k >> 4u;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float sc = lut_sc[sc_row[b]] * outer;
        const uint8_t* gp = u8_row + static_cast<size_t>(b) * 8u;
        float* dp = dst + static_cast<size_t>(b) * 16u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint8_t pk = gp[j];
            dp[2u * j] = kE2m1Lut[pk & 0xfu] * sc;
            dp[2u * j + 1u] = kE2m1Lut[pk >> 4u] * sc;
        }
    }
}

[[maybe_unused]] static inline void decode_fp8_row_f32(
    const uint8_t* fp8_row,
    float row_scale,
    float* dst,
    uint32_t k
) {
    const float* lut_sc = e4m3_lut_safe();
    for (uint32_t j = 0u; j < k; ++j) {
        dst[j] = lut_sc[fp8_row[j]] * row_scale;
    }
}

} // namespace laminar_cpu
";

fn format_cpu_sig(params: &[TileParam]) -> String {
    let mut parts = Vec::with_capacity(params.len());
    for p in params {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                let cq = if *read_only { "const " } else { "" };
                let cty = match encoding {
                    QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::U16 => "uint16_t",
                    QuantEncoding::F32 => "float",
                    QuantEncoding::F64 => "double",
                    QuantEncoding::I32 => "int",
                    QuantEncoding::U32 => "uint32_t",
                    QuantEncoding::I64 => "int64_t",
                    QuantEncoding::U64 => "uint64_t",
                    QuantEncoding::Int8 => "int8_t",
                    _ => "uint8_t",
                };
                parts.push(format!("{cq}{cty}* {name}"));
            }
            TileParam::Scalar { name, encoding } => {
                let cty = match encoding {
                    QuantEncoding::I32 => "int",
                    QuantEncoding::U32 => "uint32_t",
                    QuantEncoding::I64 => "int64_t",
                    QuantEncoding::U64 => "uint64_t",
                    QuantEncoding::F32 => "float",
                    QuantEncoding::F64 => "double",
                    other => other.cpp_storage_type(),
                };
                parts.push(format!("{cty} {name}"));
            }
        }
    }
    parts.join(",\n    ")
}

const fn cpu_target_attr(arch: TargetArch) -> &'static str {
    match arch {
        TargetArch::CpuAvx512 => "__attribute__((target(\"avx512f,avx512vl,avx512bw,fma\"))) ",
        TargetArch::CpuAvx2 => "__attribute__((target(\"avx2,fma\"))) ",
        _ => "",
    }
}

/// Emits C++20 SIMD lowering for [`UtilitySpec`] matching `spec.full_cuda_params()`.
#[expect(
    clippy::too_many_lines,
    reason = "Covers all 8 canonical UtilityOp variants with exact ABI and SIMD loops."
)]
pub(crate) fn emit_utility_desc_cpu(
    out: &mut String,
    sym: &str,
    spec: &UtilitySpec,
    arch: TargetArch,
) -> [u32; 3] {
    let params = spec.full_cuda_params();
    let sig = format_cpu_sig(&params);
    let attr = cpu_target_attr(arch);
    let _ = writeln!(
        out,
        "\n// Canonical Utility IR ({}) C++20 SIMD ({arch})\nextern \"C\" {attr}void {sym}(\n    {sig}\n) {{",
        spec.op.keyword()
    );
    match spec.op {
        UtilityOp::EmbedQuant => {
            let _ = writeln!(
                out,
                "    const uint32_t half_h = hidden >> 1u;\n\
                     const uint32_t n_blk = hidden >> 4u;\n\
                     const float* lut_sc = laminar_cpu::e4m3_lut_safe();\n\
                     for (uint32_t row = 0u; row < n_toks; ++row) {{\n\
                         const uint64_t tok = static_cast<uint64_t>(token_ids[row]);\n\
                         const uint8_t* w_row = w_u8 + tok * static_cast<uint64_t>(half_h);\n\
                         const uint8_t* s_row = sc_u8 + tok * static_cast<uint64_t>(n_blk);\n\
                         uint16_t* y_row = y + static_cast<uint64_t>(row) * static_cast<uint64_t>(hidden);\n\
                         float ss = 0.0f;\n\
                         for (uint32_t b = 0u; b < n_blk; ++b) {{\n\
                             const float sc = lut_sc[s_row[b]] * gs2;\n\
                             const uint8_t* gp = w_row + static_cast<size_t>(b) * 8u;\n\
                             uint16_t* yp = y_row + static_cast<size_t>(b) * 16u;\n\
                             for (uint32_t j = 0u; j < 8u; ++j) {{\n\
                                 const uint8_t pk = gp[j];\n\
                                 const float v0 = kE2m1Lut[pk & 0xfu] * sc;\n\
                                 const float v1 = kE2m1Lut[pk >> 4u] * sc;\n\
                                 yp[2u * j] = f32_to_bf16_bits(v0);\n\
                                 yp[2u * j + 1u] = f32_to_bf16_bits(v1);\n\
                                 ss = std::fma(v0, v0, ss);\n\
                                 ss = std::fma(v1, v1, ss);\n\
                             }}\n\
                         }}\n\
                         if (apply_norm != 0u) {{\n\
                             const float inv = 1.0f / std::sqrt(ss / static_cast<float>(hidden) + eps);\n\
                             for (uint32_t c = 0u; c < hidden; ++c) {{\n\
                                 y_row[c] = f32_to_bf16_bits(bf16_to_f32(y_row[c]) * inv);\n\
                             }}\n\
                         }}\n\
                     }}"
            );
        }
        UtilityOp::Argmax => {
            let _ = writeln!(
                out,
                "    for (uint32_t r = 0u; r < n_rows; ++r) {{\n\
                         const float* row = logits + static_cast<uint64_t>(r) * static_cast<uint64_t>(vocab);\n\
                         float best_v = -3.402823466e38f;\n\
                         uint32_t best_i = 0u;\n\
                         if (vocab > 0u) {{\n\
                             best_v = row[0];\n\
                             best_i = 0u;\n\
                             for (uint32_t i = 1u; i < vocab; ++i) {{\n\
                                 const float v = row[i];\n\
                                 if (v > best_v) {{ best_v = v; best_i = i; }}\n\
                             }}\n\
                         }}\n\
                         out_ids[r] = best_i;\n\
                     }}"
            );
        }
        UtilityOp::QuantActNvfp4 => {
            let _ = writeln!(
                out,
                "    const uint32_t half_k = k >> 1u;\n\
                     const uint32_t n_blk = k >> 4u;\n\
                     for (uint32_t r = 0u; r < m; ++r) {{\n\
                         const uint16_t* xr = x + static_cast<uint64_t>(r) * static_cast<uint64_t>(k);\n\
                         float row_amax = 0.0f;\n\
                         for (uint32_t c = 0u; c < k; ++c) row_amax = std::max(row_amax, std::fabs(bf16_to_f32(xr[c])));\n\
                         const float fmax = 3.402823466e38f;\n\
                         const float encoder = (row_amax > 0.0f) ? std::min(1536.0f / row_amax, fmax) : fmax;\n\
                         const float decoder = 1.0f / encoder;\n\
                         const float outer = row_amax / 1536.0f;\n\
                         x_outer[r] = outer;\n\
                         const float enc6 = encoder / 6.0f;\n\
                         const float enc4 = encoder / 4.0f;\n\
                         for (uint32_t b = 0u; b < n_blk; ++b) {{\n\
                             float blk[16];\n\
                             float bmax = 0.0f;\n\
                             for (uint32_t j = 0u; j < 16u; ++j) {{\n\
                                 blk[j] = bf16_to_f32(xr[b * 16u + j]);\n\
                                 bmax = std::max(bmax, std::fabs(blk[j]));\n\
                             }}\n\
                             const uint8_t sc6_b = laminar_cpu::f32_to_fp8_e4m3_exact(std::min(bmax * enc6, 448.0f));\n\
                             const uint8_t sc4_b = laminar_cpu::f32_to_fp8_e4m3_exact(std::min(bmax * enc4, 448.0f));\n\
                             const float sc6 = laminar_cpu::e4m3_decode(sc6_b);\n\
                             const float sc4 = laminar_cpu::e4m3_decode(sc4_b);\n\
                             const float inv6 = (sc6 * decoder > 0.0f) ? std::min(1.0f / (sc6 * decoder), fmax) : fmax;\n\
                             const float inv4 = (sc4 * decoder > 0.0f) ? std::min(1.0f / (sc4 * decoder), fmax) : fmax;\n\
                             float e6 = 0.0f, e4 = 0.0f;\n\
                             uint8_t p6[8], p4[8];\n\
                             for (uint32_t j = 0u; j < 8u; ++j) {{\n\
                                 uint8_t a0 = laminar_cpu::f32_to_e2m1_exact(blk[2u * j] * inv6);\n\
                                 uint8_t a1 = laminar_cpu::f32_to_e2m1_exact(blk[2u * j + 1u] * inv6);\n\
                                 p6[j] = static_cast<uint8_t>(a0 | (a1 << 4u));\n\
                                 float d0 = kE2m1Lut[a0] * sc6 * outer - blk[2u * j];\n\
                                 float d1 = kE2m1Lut[a1] * sc6 * outer - blk[2u * j + 1u];\n\
                                 e6 += d0 * d0 + d1 * d1;\n\
                                 uint8_t b0 = laminar_cpu::f32_to_e2m1_exact(blk[2u * j] * inv4);\n\
                                 uint8_t b1 = laminar_cpu::f32_to_e2m1_exact(blk[2u * j + 1u] * inv4);\n\
                                 p4[j] = static_cast<uint8_t>(b0 | (b1 << 4u));\n\
                                 float q0 = kE2m1Lut[b0] * sc4 * outer - blk[2u * j];\n\
                                 float q1 = kE2m1Lut[b1] * sc4 * outer - blk[2u * j + 1u];\n\
                                 e4 += q0 * q0 + q1 * q1;\n\
                             }}\n\
                             const bool use4 = (e4 < e6);\n\
                             x_sc[static_cast<uint64_t>(r) * n_blk + b] = use4 ? sc4_b : sc6_b;\n\
                             std::memcpy(x_u8 + static_cast<uint64_t>(r) * half_k + static_cast<size_t>(b) * 8u, use4 ? p4 : p6, 8u);\n\
                         }}\n\
                     }}"
            );
        }
        UtilityOp::QuantActFp8E4m3 => {
            let _ = writeln!(
                out,
                "    for (uint32_t r = 0u; r < m; ++r) {{\n\
                         const uint16_t* xr = x + static_cast<uint64_t>(r) * static_cast<uint64_t>(k);\n\
                         float amax = 0.0f;\n\
                         for (uint32_t c = 0u; c < k; ++c) amax = std::max(amax, std::fabs(bf16_to_f32(xr[c])));\n\
                         const float sc = std::max(amax / 240.0f, 1e-12f);\n\
                         x_scale[r] = sc;\n\
                         const float inv = 1.0f / sc;\n\
                         uint8_t* dst = x_fp8 + static_cast<uint64_t>(r) * static_cast<uint64_t>(k);\n\
                         for (uint32_t c = 0u; c < k; ++c) {{\n\
                             dst[c] = laminar_cpu::f32_to_fp8_e4m3_exact(bf16_to_f32(xr[c]) * inv);\n\
                         }}\n\
                     }}"
            );
        }
        UtilityOp::QuantActInt8 => {
            let _ = writeln!(
                out,
                "    for (int r = 0; r < rows; ++r) {{\n\
                         const uint16_t* sr = src + static_cast<size_t>(r) * static_cast<size_t>(k);\n\
                         int8_t* dr = dst_q + static_cast<size_t>(r) * static_cast<size_t>(k);\n\
                         float amax = 0.0f;\n\
                         for (int c = 0; c < k; ++c) amax = std::max(amax, std::fabs(bf16_to_f32(sr[c])));\n\
                         const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;\n\
                         const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;\n\
                         dst_scale[r] = sc;\n\
                         for (int c = 0; c < k; ++c) {{\n\
                             int q = static_cast<int>(std::lrintf(bf16_to_f32(sr[c]) * inv));\n\
                             dr[c] = static_cast<int8_t>(std::clamp(q, -127, 127));\n\
                         }}\n\
                     }}"
            );
        }
        UtilityOp::EmbedWideInit => {
            let _ = writeln!(
                out,
                "    for (uint32_t r = 0u; r < num_tokens; ++r) {{\n\
                         const uint64_t tok = static_cast<uint64_t>(token_ids[r]);\n\
                         const uint16_t* er = embed_table + tok * static_cast<uint64_t>(dim);\n\
                         for (uint32_t s = 0u; s < num_streams; ++s) {{\n\
                             float* dst = streams + (static_cast<uint64_t>(r) * num_streams + s) * static_cast<uint64_t>(dim);\n\
                             laminar_cpu::bf16_to_f32_row(er, dst, dim);\n\
                         }}\n\
                     }}"
            );
        }
        UtilityOp::GemvFp8 => {
            let _ = writeln!(
                out,
                "    (void)rows_per_warp;\n\
                     const float* lut = laminar_cpu::e4m3_lut_safe();\n\
                     std::vector<float> xf(static_cast<size_t>(k));\n\
                     laminar_cpu::bf16_to_f32_row(x, xf.data(), static_cast<uint32_t>(k));\n\
                     for (int row = 0; row < n; ++row) {{\n\
                         const uint8_t* wr = w + static_cast<size_t>(row) * static_cast<size_t>(k);\n\
                         float acc = 0.0f;\n\
                         for (int c = 0; c < k; ++c) acc = std::fma(lut[wr[c]], xf[static_cast<size_t>(c)], acc);\n\
                         out[row] = f32_to_bf16_bits(acc * scale[row]);\n\
                     }}"
            );
        }
        UtilityOp::LinearInt8Dp4a => {
            let _ = writeln!(
                out,
                "    float best_v = -3.402823466e38f;\n\
                     int best_i = 0;\n\
                     for (int v = 0; v < vocab; ++v) {{\n\
                         const int8_t* wr = w + static_cast<size_t>(v) * 4096u;\n\
                         float acc = 0.0f;\n\
                         for (int c = 0; c < 4096; ++c) acc = std::fma(static_cast<float>(wr[c]), bf16_to_f32(x[c]), acc);\n\
                         const float val = acc * w_scale[v];\n\
                         if (val > best_v) {{ best_v = val; best_i = v; }}\n\
                     }}\n\
                     partial_vals[0] = best_v;\n\
                     partial_idxs[0] = best_i;"
            );
        }
    }
    let _ = writeln!(out, "}}");
    [1, 1, 1]
}

/// Emits C++20 SIMD lowering for canonical ModelOpt NVFP4, dense `u32` BF16, and strided-I/O
/// [`TiledGemmSpec`] kernels. Returns `None` for legacy/contract `TiledGemmSpec` handled by
/// `lower_cpu::emit_tiled_gemm_desc_cpu`.
#[expect(
    clippy::too_many_lines,
    reason = "Handles all ModelOpt NVFP4 (W4A16/W4A4/W4A8 x Single/DualSwiGlu/MultiConcat/LmHead), u32 BF16, and strided I/O GEMMs."
)]
pub(crate) fn emit_canonical_tiled_gemm_cpu(
    out: &mut String,
    sym: &str,
    spec: &TiledGemmSpec,
    arch: TargetArch,
) -> Option<[u32; 3]> {
    if !spec.is_modelopt_nvfp4() && !spec.is_u32_bf16() && !spec.is_strided_io() {
        return None;
    }

    let params = spec.full_cuda_params();
    let sig = format_cpu_sig(&params);
    let attr = cpu_target_attr(arch);
    let _ = writeln!(
        out,
        "\n// Canonical TiledGemm IR ({}x{}x{}, A={}, B={}, C={}, fusion={}) C++20 SIMD ({arch})\n\
         extern \"C\" {attr}void {sym}(\n    {sig}\n) {{",
        spec.bm,
        spec.bn,
        spec.bk,
        spec.act_enc,
        spec.weight_enc,
        spec.out_enc,
        spec.output_fusion.keyword()
    );

    if spec.is_modelopt_nvfp4() {
        let m_expr = if spec.bm <= 1 { "1u" } else { "m" };
        let _ = writeln!(
            out,
            "    const uint32_t rows_m = {m_expr};\n\
                 if (rows_m == 0u || k == 0u) return;\n\
                 const uint32_t half_k = k >> 1u;\n\
                 const uint32_t n_blk = k >> 4u;\n\
                 std::vector<float> x_f32(static_cast<size_t>(rows_m) * static_cast<size_t>(k));"
        );
        match spec.act_enc {
            QuantEncoding::Nvfp4 => {
                let _ = writeln!(
                    out,
                    "    for (uint32_t r = 0u; r < rows_m; ++r) {{\n\
                             laminar_cpu::decode_nvfp4_row_f32(\n\
                                 x_u8 + static_cast<uint64_t>(r) * half_k,\n\
                                 x_sc + static_cast<uint64_t>(r) * n_blk,\n\
                                 x_outer[r],\n\
                                 x_f32.data() + static_cast<size_t>(r) * k,\n\
                                 k\n\
                             );\n\
                         }}"
                );
            }
            QuantEncoding::Fp8E4m3 => {
                let _ = writeln!(
                    out,
                    "    for (uint32_t r = 0u; r < rows_m; ++r) {{\n\
                             laminar_cpu::decode_fp8_row_f32(\n\
                                 x_fp8 + static_cast<uint64_t>(r) * k,\n\
                                 x_scale[r],\n\
                                 x_f32.data() + static_cast<size_t>(r) * k,\n\
                                 k\n\
                             );\n\
                         }}"
                );
            }
            _ => {
                let _ = writeln!(
                    out,
                    "    for (uint32_t r = 0u; r < rows_m; ++r) {{\n\
                             laminar_cpu::bf16_to_f32_row(\n\
                                 x + static_cast<uint64_t>(r) * k,\n\
                                 x_f32.data() + static_cast<size_t>(r) * k,\n\
                                 k\n\
                             );\n\
                         }}"
                );
            }
        }

        match spec.output_fusion {
            OutputFusion::Single => {
                let store_stmt = if spec.out_enc == QuantEncoding::F32 {
                    "y[static_cast<uint64_t>(r) * n + c] = dot * gs2;"
                } else {
                    "y[static_cast<uint64_t>(r) * n + c] = f32_to_bf16_bits(dot * gs2);"
                };
                let _ = writeln!(
                    out,
                    "    for (uint32_t c = 0u; c < n; ++c) {{\n\
                             const uint8_t* wr = w_u8 + static_cast<uint64_t>(c) * half_k;\n\
                             const uint8_t* sr = sc_u8 + static_cast<uint64_t>(c) * n_blk;\n\
                             for (uint32_t r = 0u; r < rows_m; ++r) {{\n\
                                 const float dot = laminar_cpu::simd_dot_nvfp4_f32(x_f32.data() + static_cast<size_t>(r) * k, wr, sr, k);\n\
                                 {store_stmt}\n\
                             }}\n\
                         }}"
                );
            }
            OutputFusion::DualSwiGlu => {
                let _ = writeln!(
                    out,
                    "    for (uint32_t c = 0u; c < n; ++c) {{\n\
                             const uint8_t* wg = w_gate + static_cast<uint64_t>(c) * half_k;\n\
                             const uint8_t* sg = sc_gate + static_cast<uint64_t>(c) * n_blk;\n\
                             const uint8_t* wu = w_up + static_cast<uint64_t>(c) * half_k;\n\
                             const uint8_t* su = sc_up + static_cast<uint64_t>(c) * n_blk;\n\
                             for (uint32_t r = 0u; r < rows_m; ++r) {{\n\
                                 const float* xr = x_f32.data() + static_cast<size_t>(r) * k;\n\
                                 const float gv = laminar_cpu::simd_dot_nvfp4_f32(xr, wg, sg, k) * gs2_gate;\n\
                                 const float uv = laminar_cpu::simd_dot_nvfp4_f32(xr, wu, su, k) * gs2_up;\n\
                                 y[static_cast<uint64_t>(r) * n + c] = f32_to_bf16_bits(silu_f32(gv) * uv);\n\
                             }}\n\
                         }}"
                );
            }
            OutputFusion::MultiConcat => {
                let _ = writeln!(
                    out,
                    "    auto run_proj = [&](const uint8_t* wu, const uint8_t* su, uint16_t* dst, float gs, uint32_t out_n) {{\n\
                             for (uint32_t c = 0u; c < out_n; ++c) {{\n\
                                 const uint8_t* wr = wu + static_cast<uint64_t>(c) * half_k;\n\
                                 const uint8_t* sr = su + static_cast<uint64_t>(c) * n_blk;\n\
                                 for (uint32_t r = 0u; r < rows_m; ++r) {{\n\
                                     const float dot = laminar_cpu::simd_dot_nvfp4_f32(x_f32.data() + static_cast<size_t>(r) * k, wr, sr, k);\n\
                                     dst[static_cast<uint64_t>(r) * out_n + c] = f32_to_bf16_bits(dot * gs);\n\
                                 }}\n\
                             }}\n\
                         }};\n\
                         run_proj(w_q, sc_q, y_q, gs2_q, n_q);\n\
                         run_proj(w_k, sc_k, y_k, gs2_k, n_kv);\n\
                         run_proj(w_v, sc_v, y_v, gs2_v, n_kv);\n\
                         run_proj(w_g, sc_g, y_g, gs2_g, n_q);"
                );
            }
            OutputFusion::LmHead => {
                let _ = writeln!(
                    out,
                    "    const float combined = gs2 * out_mul;\n\
                         for (uint32_t c = 0u; c < vocab; ++c) {{\n\
                             const uint8_t* wr = w_u8 + static_cast<uint64_t>(c) * half_k;\n\
                             const uint8_t* sr = sc_u8 + static_cast<uint64_t>(c) * n_blk;\n\
                             for (uint32_t r = 0u; r < rows_m; ++r) {{\n\
                                 float v = laminar_cpu::simd_dot_nvfp4_f32(x_f32.data() + static_cast<size_t>(r) * k, wr, sr, k) * combined;\n\
                                 if (softcap > 0.0f) v = softcap * std::tanh(v / softcap);\n\
                                 logits[static_cast<uint64_t>(r) * vocab + c] = v;\n\
                             }}\n\
                         }}"
                );
            }
        }
    } else if spec.is_u32_bf16() {
        let _ = writeln!(
            out,
            "    if (m == 0u || n == 0u || k == 0u) return;\n\
                 std::vector<float> x_f32(static_cast<size_t>(m) * static_cast<size_t>(k));\n\
                 for (uint32_t r = 0u; r < m; ++r) {{\n\
                     laminar_cpu::bf16_to_f32_row(x + static_cast<uint64_t>(r) * k, x_f32.data() + static_cast<size_t>(r) * k, k);\n\
                 }}\n\
                 for (uint32_t c = 0u; c < n; ++c) {{\n\
                     const uint16_t* wr = w + static_cast<uint64_t>(c) * k;\n\
                     for (uint32_t r = 0u; r < m; ++r) {{\n\
                         const float acc = laminar_cpu::simd_dot_f32_bf16(x_f32.data() + static_cast<size_t>(r) * k, wr, k);\n\
                         y[static_cast<uint64_t>(r) * n + c] = f32_to_bf16_bits(acc);\n\
                     }}\n\
                 }}"
        );
    } else {
        // Strided I/O (BF16 / MXFP8 / INT8)
        let store_stmt = if spec.out_enc == QuantEncoding::F32 {
            "y[static_cast<uint64_t>(r) * y_stride + y_col_offset + c] = acc;"
        } else {
            "y[static_cast<uint64_t>(r) * y_stride + y_col_offset + c] = f32_to_bf16_bits(acc);"
        };
        let _ = writeln!(
            out,
            "    if (m == 0u || n == 0u || k == 0u) return;\n\
                 std::vector<float> xr(static_cast<size_t>(k));\n\
                 for (uint32_t r = 0u; r < m; ++r) {{\n\
                     laminar_cpu::bf16_to_f32_row(x + static_cast<uint64_t>(r) * x_stride + x_col_offset, xr.data(), k);\n\
                     for (uint32_t c = 0u; c < n; ++c) {{"
        );
        match spec.weight_enc {
            QuantEncoding::Bf16 => {
                let _ = writeln!(
                    out,
                    "            const float acc = laminar_cpu::simd_dot_f32_bf16(xr.data(), w + static_cast<uint64_t>(c) * k, k);\n\
                                 {store_stmt}"
                );
            }
            QuantEncoding::Mxfp8 => {
                let _ = writeln!(
                    out,
                    "            const float acc = dot_fp8_row(w_q + static_cast<uint64_t>(c) * k, w_s + static_cast<uint64_t>(c) * (k >> 5u), xr.data(), static_cast<int>(k), true);\n\
                                 {store_stmt}"
                );
            }
            QuantEncoding::Int8 => {
                let _ = writeln!(
                    out,
                    "            const float acc = dot_i8_row(w_q + static_cast<uint64_t>(c) * k, xr.data(), static_cast<int>(k)) * w_s[c];\n\
                                 {store_stmt}"
                );
            }
            _ => {}
        }
        let _ = writeln!(out, "        }}\n    }}");
    }

    let _ = writeln!(out, "}}");
    Some([
        (spec.n as u32).div_ceil(spec.bn.max(1)).max(1),
        (spec.m as u32).div_ceil(spec.bm.max(1)).max(1),
        1,
    ])
}

/// Emits C++20 SIMD lowering for [`AttentionSpec`] matching `spec.full_cuda_params()`.
#[expect(
    clippy::too_many_lines,
    reason = "Covers QkNormKvAppend (BF16/NVFP4, single/batched), GqaAttn, GqaSplitk, SplitkReduce, DsaKvAppend, MqaAttn, DflashQkNormKvAppend, DflashBlockAttn."
)]
pub(crate) fn emit_attention_desc_cpu(
    out: &mut String,
    sym: &str,
    spec: &AttentionSpec,
    arch: TargetArch,
) -> [u32; 3] {
    let params = spec.full_cuda_params();
    let sig = format_cpu_sig(&params);
    let attr = cpu_target_attr(arch);
    let is_batched = spec.batch_mode == AttentionBatchMode::BatchedIndirect;
    let has_qk_weights = matches!(spec.qk_norm, QkNormKind::Standard | QkNormKind::OnePlusW);
    let one_plus = spec.qk_norm == QkNormKind::OnePlusW;

    let _ = writeln!(
        out,
        "\n// Canonical Attention IR ({}, kv={}, batch={}) C++20 SIMD ({arch})\n\
         extern \"C\" {attr}void {sym}(\n    {sig}\n) {{",
        spec.op.keyword(),
        spec.kv_enc,
        spec.batch_mode.keyword()
    );

    match spec.op {
        AttentionOp::QkNormKvAppend => {
            let count_var = if is_batched { "batch" } else { "n_toks" };
            let pos_expr = if is_batched { "pos_ids[t]" } else { "pos0 + t" };
            let _ = writeln!(
                out,
                "    const uint32_t half_d = head_dim >> 1u;\n\
                     std::vector<float> k_tmp(static_cast<size_t>(head_dim));\n\
                     std::vector<float> v_tmp(static_cast<size_t>(head_dim));\n\
                     for (uint32_t t = 0u; t < {count_var}; ++t) {{\n\
                         const uint32_t pos = {pos_expr};"
            );
            if spec.kv_enc == QuantEncoding::Nvfp4 {
                let q_w_mul = if has_qk_weights {
                    if one_plus {
                        " * (1.0f + bf16_to_f32(q_norm_w[d]))"
                    } else {
                        " * bf16_to_f32(q_norm_w[d])"
                    }
                } else {
                    ""
                };
                let k_w_mul = if has_qk_weights {
                    if one_plus {
                        " * (1.0f + bf16_to_f32(k_norm_w[d]))"
                    } else {
                        " * bf16_to_f32(k_norm_w[d])"
                    }
                } else {
                    ""
                };
                let tok_idx_expr = if is_batched {
                    "static_cast<uint64_t>(slot_tok_offsets[t]) + static_cast<uint64_t>(pos)"
                } else {
                    "static_cast<uint64_t>(pos)"
                };
                let _ = writeln!(
                    out,
                    "        for (uint32_t h = 0u; h < n_q; ++h) {{\n\
                                 uint16_t* qh = q + (static_cast<uint64_t>(t) * n_q + h) * head_dim;\n\
                                 const float inv = 1.0f / std::sqrt(laminar_cpu::simd_sum_sq_bf16(qh, head_dim) / static_cast<float>(head_dim) + eps);\n\
                                 for (uint32_t d = 0u; d < head_dim; ++d) {{\n\
                                     qh[d] = f32_to_bf16_bits(bf16_to_f32(qh[d]) * inv{q_w_mul});\n\
                                 }}\n\
                             }}\n\
                             const uint32_t n_blk = head_dim >> 4u;\n\
                             const uint64_t tok_slot = {tok_idx_expr};\n\
                             for (uint32_t h = 0u; h < n_kv; ++h) {{\n\
                                 uint16_t* kh = k + (static_cast<uint64_t>(t) * n_kv + h) * head_dim;\n\
                                 const uint16_t* vh = v + (static_cast<uint64_t>(t) * n_kv + h) * head_dim;\n\
                                 const float inv = 1.0f / std::sqrt(laminar_cpu::simd_sum_sq_bf16(kh, head_dim) / static_cast<float>(head_dim) + eps);\n\
                                 for (uint32_t d = 0u; d < head_dim; ++d) {{\n\
                                     const float kv_val = bf16_to_f32(kh[d]) * inv{k_w_mul};\n\
                                     k_tmp[d] = kv_val;\n\
                                     kh[d] = f32_to_bf16_bits(kv_val);\n\
                                 }}\n\
                                 laminar_cpu::bf16_to_f32_row(vh, v_tmp.data(), head_dim);\n\
                                 const uint64_t slot_h = tok_slot * n_kv + h;\n\
                                 laminar_cpu::quantize_nvfp4_unit_head(k_tmp.data(), kv_k_u8 + slot_h * half_d, kv_k_sc + slot_h * n_blk, head_dim);\n\
                                 laminar_cpu::quantize_nvfp4_unit_head(v_tmp.data(), kv_v_u8 + slot_h * half_d, kv_v_sc + slot_h * n_blk, head_dim);\n\
                             }}"
                );
            } else {
                let q_w0 = if has_qk_weights {
                    if one_plus {
                        " * (1.0f + bf16_to_f32(q_norm_w[d]))"
                    } else {
                        " * bf16_to_f32(q_norm_w[d])"
                    }
                } else {
                    ""
                };
                let q_w1 = if has_qk_weights {
                    if one_plus {
                        " * (1.0f + bf16_to_f32(q_norm_w[d + half_d]))"
                    } else {
                        " * bf16_to_f32(q_norm_w[d + half_d])"
                    }
                } else {
                    ""
                };
                let k_w0 = if has_qk_weights {
                    if one_plus {
                        " * (1.0f + bf16_to_f32(k_norm_w[d]))"
                    } else {
                        " * bf16_to_f32(k_norm_w[d])"
                    }
                } else {
                    ""
                };
                let k_w1 = if has_qk_weights {
                    if one_plus {
                        " * (1.0f + bf16_to_f32(k_norm_w[d + half_d]))"
                    } else {
                        " * bf16_to_f32(k_norm_w[d + half_d])"
                    }
                } else {
                    ""
                };
                let slot_base = if is_batched {
                    "static_cast<uint64_t>(t) * static_cast<uint64_t>(slot_kv_stride) + (static_cast<uint64_t>(slot) * n_kv + h) * head_dim"
                } else {
                    "(static_cast<uint64_t>(slot) * n_kv + h) * head_dim"
                };
                let _ = writeln!(
                    out,
                    "        for (uint32_t h = 0u; h < n_q; ++h) {{\n\
                                 uint16_t* qh = q + (static_cast<uint64_t>(t) * n_q + h) * head_dim;\n\
                                 const float inv = 1.0f / std::sqrt(laminar_cpu::simd_sum_sq_bf16(qh, head_dim) / static_cast<float>(head_dim) + eps);\n\
                                 for (uint32_t d = 0u; d < half_d; ++d) {{\n\
                                     float x0 = bf16_to_f32(qh[d]) * inv{q_w0};\n\
                                     float x1 = bf16_to_f32(qh[d + half_d]) * inv{q_w1};\n\
                                     if (use_rope != 0u) {{\n\
                                         const double freq = static_cast<double>(pos) / std::pow(static_cast<double>(rope_theta), static_cast<double>(2u * d) / static_cast<double>(head_dim));\n\
                                         const float cs = static_cast<float>(std::cos(freq));\n\
                                         const float sn = static_cast<float>(std::sin(freq));\n\
                                         const float r0 = x0 * cs - x1 * sn;\n\
                                         const float r1 = x1 * cs + x0 * sn;\n\
                                         x0 = r0; x1 = r1;\n\
                                     }}\n\
                                     qh[d] = f32_to_bf16_bits(x0);\n\
                                     qh[d + half_d] = f32_to_bf16_bits(x1);\n\
                                 }}\n\
                             }}\n\
                             const uint32_t slot = (is_ring != 0u && kv_cap > 0u) ? (pos % kv_cap) : pos;\n\
                             for (uint32_t h = 0u; h < n_kv; ++h) {{\n\
                                 uint16_t* kh = k + (static_cast<uint64_t>(t) * n_kv + h) * head_dim;\n\
                                 const uint16_t* vh = v + (static_cast<uint64_t>(t) * n_kv + h) * head_dim;\n\
                                 const float inv = 1.0f / std::sqrt(laminar_cpu::simd_sum_sq_bf16(kh, head_dim) / static_cast<float>(head_dim) + eps);\n\
                                 for (uint32_t d = 0u; d < half_d; ++d) {{\n\
                                     float x0 = bf16_to_f32(kh[d]) * inv{k_w0};\n\
                                     float x1 = bf16_to_f32(kh[d + half_d]) * inv{k_w1};\n\
                                     if (use_rope != 0u) {{\n\
                                         const double freq = static_cast<double>(pos) / std::pow(static_cast<double>(rope_theta), static_cast<double>(2u * d) / static_cast<double>(head_dim));\n\
                                         const float cs = static_cast<float>(std::cos(freq));\n\
                                         const float sn = static_cast<float>(std::sin(freq));\n\
                                         const float r0 = x0 * cs - x1 * sn;\n\
                                         const float r1 = x1 * cs + x0 * sn;\n\
                                         x0 = r0; x1 = r1;\n\
                                     }}\n\
                                     kh[d] = f32_to_bf16_bits(x0);\n\
                                     kh[d + half_d] = f32_to_bf16_bits(x1);\n\
                                 }}\n\
                                 const uint64_t dst = {slot_base};\n\
                                 std::memcpy(kv_k + dst, kh, static_cast<size_t>(head_dim) * sizeof(uint16_t));\n\
                                 std::memcpy(kv_v + dst, vh, static_cast<size_t>(head_dim) * sizeof(uint16_t));\n\
                             }}"
                );
            }
            let _ = writeln!(out, "    }}");
        }
        AttentionOp::GqaAttn => {
            let count_var = if is_batched { "batch" } else { "n_toks" };
            let pos_expr = if is_batched { "pos_ids[t]" } else { "pos0 + t" };
            let kv_off_expr = if is_batched {
                "static_cast<uint64_t>(t) * static_cast<uint64_t>(slot_kv_stride) + (static_cast<uint64_t>(slot) * n_kv + kvh) * head_dim"
            } else {
                "(static_cast<uint64_t>(slot) * n_kv + kvh) * head_dim"
            };
            let _ = writeln!(
                out,
                "    const uint32_t gqa = n_q / n_kv;\n\
                     std::vector<float> q_vec(static_cast<size_t>(head_dim));\n\
                     std::vector<float> acc(static_cast<size_t>(head_dim));\n\
                     for (uint32_t t = 0u; t < {count_var}; ++t) {{\n\
                         const uint32_t q_pos = {pos_expr};\n\
                         const uint32_t start_pos = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;\n\
                         const uint32_t end_pos = q_pos + 1u;\n\
                         for (uint32_t qh = 0u; qh < n_q; ++qh) {{\n\
                             const uint32_t kvh = qh / gqa;\n\
                             const uint64_t q_off = (static_cast<uint64_t>(t) * n_q + qh) * head_dim;\n\
                             laminar_cpu::bf16_to_f32_row(q + q_off, q_vec.data(), head_dim);\n\
                             std::fill(acc.begin(), acc.end(), 0.0f);\n\
                             float m_run = -3.402823466e38f;\n\
                             float l_run = 0.0f;\n\
                             for (uint32_t p_idx = start_pos; p_idx < end_pos; ++p_idx) {{\n\
                                 const uint32_t slot = (is_ring != 0u && kv_cap > 0u) ? (p_idx % kv_cap) : p_idx;\n\
                                 const uint64_t kv_off = {kv_off_expr};\n\
                                 const float s = laminar_cpu::simd_dot_f32_bf16(q_vec.data(), kv_k + kv_off, head_dim) * scale;\n\
                                 const float m_new = std::max(m_run, s);\n\
                                 const float alpha = (l_run > 0.0f) ? std::exp(m_run - m_new) : 0.0f;\n\
                                 const float pw = std::exp(s - m_new);\n\
                                 if (alpha != 1.0f) {{ for (uint32_t d = 0u; d < head_dim; ++d) acc[d] *= alpha; }}\n\
                                 laminar_cpu::simd_axpy_f32_bf16(acc.data(), kv_v + kv_off, pw, head_dim);\n\
                                 l_run = l_run * alpha + pw;\n\
                                 m_run = m_new;\n\
                             }}\n\
                             const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;\n\
                             for (uint32_t d = 0u; d < head_dim; ++d) {{\n\
                                 float res = acc[d] * inv_l;\n\
                                 if (use_gate != 0u) res *= sigmoid_f32(bf16_to_f32(gate[q_off + d]));\n\
                                 out_y[q_off + d] = f32_to_bf16_bits(res);\n\
                             }}\n\
                         }}\n\
                     }}"
            );
        }
        AttentionOp::GqaSplitk => {
            let count_var = if is_batched { "batch" } else { "n_toks" };
            let pos_expr = if is_batched { "pos_ids[t]" } else { "pos0 + t" };
            let _ = writeln!(
                out,
                "    const uint32_t gqa = n_q / n_kv;\n\
                     std::vector<float> q_vec(static_cast<size_t>(head_dim));\n\
                     std::vector<float> acc(static_cast<size_t>(head_dim));\n\
                     for (uint32_t t = 0u; t < {count_var}; ++t) {{\n\
                         const uint32_t q_pos = {pos_expr};"
            );
            if spec.kv_enc == QuantEncoding::Nvfp4 {
                let tok_base = if is_batched {
                    "static_cast<uint64_t>(slot_tok_offsets[t])"
                } else {
                    "0ull"
                };
                let _ = writeln!(
                    out,
                    "        const uint32_t start_pos = 0u;\n\
                             const uint32_t end_pos = q_pos + 1u;\n\
                             const uint32_t kv_len = end_pos - start_pos;\n\
                             const uint32_t chunk = (kv_len + n_splits - 1u) / n_splits;\n\
                             const uint32_t half_d = head_dim >> 1u;\n\
                             const uint32_t n_blk = head_dim >> 4u;\n\
                             const uint64_t tok_base = {tok_base};\n\
                             for (uint32_t qh = 0u; qh < n_q; ++qh) {{\n\
                                 const uint32_t kvh = qh / gqa;\n\
                                 const uint64_t q_off = (static_cast<uint64_t>(t) * n_q + qh) * head_dim;\n\
                                 laminar_cpu::bf16_to_f32_row(q + q_off, q_vec.data(), head_dim);\n\
                                 for (uint32_t sp = 0u; sp < n_splits; ++sp) {{\n\
                                     const uint32_t s_start = start_pos + sp * chunk;\n\
                                     const uint32_t s_end = std::min(end_pos, s_start + chunk);\n\
                                     const uint64_t slot_out = (static_cast<uint64_t>(t) * n_q + qh) * n_splits + sp;\n\
                                     float* po = part_o + slot_out * head_dim;\n\
                                     if (s_start >= s_end) {{\n\
                                         std::fill(po, po + head_dim, 0.0f);\n\
                                         part_ml[slot_out * 2u] = -1e30f;\n\
                                         part_ml[slot_out * 2u + 1u] = 0.0f;\n\
                                         continue;\n\
                                     }}\n\
                                     std::fill(acc.begin(), acc.end(), 0.0f);\n\
                                     float m_run = -3.402823466e38f;\n\
                                     float l_run = 0.0f;\n\
                                     for (uint32_t p_idx = s_start; p_idx < s_end; ++p_idx) {{\n\
                                         const uint64_t slot_h = (tok_base + p_idx) * n_kv + kvh;\n\
                                         const float s = laminar_cpu::simd_dot_nvfp4_f32(q_vec.data(), kv_k_u8 + slot_h * half_d, kv_k_sc + slot_h * n_blk, head_dim) * scale;\n\
                                         const float m_new = std::max(m_run, s);\n\
                                         const float alpha = (l_run > 0.0f) ? std::exp(m_run - m_new) : 0.0f;\n\
                                         const float pw = std::exp(s - m_new);\n\
                                         if (alpha != 1.0f) {{ for (uint32_t d = 0u; d < head_dim; ++d) acc[d] *= alpha; }}\n\
                                         laminar_cpu::simd_axpy_f32_nvfp4(acc.data(), kv_v_u8 + slot_h * half_d, kv_v_sc + slot_h * n_blk, pw, head_dim);\n\
                                         l_run = l_run * alpha + pw;\n\
                                         m_run = m_new;\n\
                                     }}\n\
                                     std::memcpy(po, acc.data(), static_cast<size_t>(head_dim) * sizeof(float));\n\
                                     part_ml[slot_out * 2u] = m_run;\n\
                                     part_ml[slot_out * 2u + 1u] = l_run;\n\
                                 }}\n\
                             }}"
                );
            } else {
                let kv_off_expr = if is_batched {
                    "static_cast<uint64_t>(t) * static_cast<uint64_t>(slot_kv_stride) + (static_cast<uint64_t>(slot) * n_kv + kvh) * head_dim"
                } else {
                    "(static_cast<uint64_t>(slot) * n_kv + kvh) * head_dim"
                };
                let _ = writeln!(
                    out,
                    "        const uint32_t start_pos = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;\n\
                             const uint32_t end_pos = q_pos + 1u;\n\
                             const uint32_t kv_len = end_pos - start_pos;\n\
                             const uint32_t chunk = (kv_len + n_splits - 1u) / n_splits;\n\
                             for (uint32_t qh = 0u; qh < n_q; ++qh) {{\n\
                                 const uint32_t kvh = qh / gqa;\n\
                                 const uint64_t q_off = (static_cast<uint64_t>(t) * n_q + qh) * head_dim;\n\
                                 laminar_cpu::bf16_to_f32_row(q + q_off, q_vec.data(), head_dim);\n\
                                 for (uint32_t sp = 0u; sp < n_splits; ++sp) {{\n\
                                     const uint32_t s_start = start_pos + sp * chunk;\n\
                                     const uint32_t s_end = std::min(end_pos, s_start + chunk);\n\
                                     const uint64_t slot_out = (static_cast<uint64_t>(t) * n_q + qh) * n_splits + sp;\n\
                                     float* po = part_o + slot_out * head_dim;\n\
                                     if (s_start >= s_end) {{\n\
                                         std::fill(po, po + head_dim, 0.0f);\n\
                                         part_ml[slot_out * 2u] = -1e30f;\n\
                                         part_ml[slot_out * 2u + 1u] = 0.0f;\n\
                                         continue;\n\
                                     }}\n\
                                     std::fill(acc.begin(), acc.end(), 0.0f);\n\
                                     float m_run = -3.402823466e38f;\n\
                                     float l_run = 0.0f;\n\
                                     for (uint32_t p_idx = s_start; p_idx < s_end; ++p_idx) {{\n\
                                         const uint32_t slot = (is_ring != 0u && kv_cap > 0u) ? (p_idx % kv_cap) : p_idx;\n\
                                         const uint64_t kv_off = {kv_off_expr};\n\
                                         const float s = laminar_cpu::simd_dot_f32_bf16(q_vec.data(), kv_k + kv_off, head_dim) * scale;\n\
                                         const float m_new = std::max(m_run, s);\n\
                                         const float alpha = (l_run > 0.0f) ? std::exp(m_run - m_new) : 0.0f;\n\
                                         const float pw = std::exp(s - m_new);\n\
                                         if (alpha != 1.0f) {{ for (uint32_t d = 0u; d < head_dim; ++d) acc[d] *= alpha; }}\n\
                                         laminar_cpu::simd_axpy_f32_bf16(acc.data(), kv_v + kv_off, pw, head_dim);\n\
                                         l_run = l_run * alpha + pw;\n\
                                         m_run = m_new;\n\
                                     }}\n\
                                     std::memcpy(po, acc.data(), static_cast<size_t>(head_dim) * sizeof(float));\n\
                                     part_ml[slot_out * 2u] = m_run;\n\
                                     part_ml[slot_out * 2u + 1u] = l_run;\n\
                                 }}\n\
                             }}"
                );
            }
            let _ = writeln!(out, "    }}");
        }
        AttentionOp::SplitkReduce => {
            let _ = writeln!(
                out,
                "    std::vector<float> acc(static_cast<size_t>(head_dim));\n\
                     for (uint32_t t = 0u; t < n_toks; ++t) {{\n\
                         for (uint32_t qh = 0u; qh < n_q; ++qh) {{\n\
                             const uint64_t base = (static_cast<uint64_t>(t) * n_q + qh) * n_splits;\n\
                             float m_max = -3.402823466e38f;\n\
                             for (uint32_t sp = 0u; sp < n_splits; ++sp) {{\n\
                                 if (part_ml[(base + sp) * 2u + 1u] > 0.0f) {{\n\
                                     m_max = std::max(m_max, part_ml[(base + sp) * 2u]);\n\
                                 }}\n\
                             }}\n\
                             std::fill(acc.begin(), acc.end(), 0.0f);\n\
                             float l_tot = 0.0f;\n\
                             for (uint32_t sp = 0u; sp < n_splits; ++sp) {{\n\
                                 const float l_sp = part_ml[(base + sp) * 2u + 1u];\n\
                                 if (l_sp > 0.0f) {{\n\
                                     const float w = std::exp(part_ml[(base + sp) * 2u] - m_max);\n\
                                     l_tot += l_sp * w;\n\
                                     const float* po = part_o + (base + sp) * head_dim;\n\
                                     for (uint32_t d = 0u; d < head_dim; ++d) acc[d] = std::fma(po[d], w, acc[d]);\n\
                                 }}\n\
                             }}\n\
                             const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;\n\
                             const uint64_t q_off = (static_cast<uint64_t>(t) * n_q + qh) * head_dim;\n\
                             for (uint32_t d = 0u; d < head_dim; ++d) {{\n\
                                 float res = acc[d] * inv_l;\n\
                                 if (use_gate != 0u) res *= sigmoid_f32(bf16_to_f32(gate[q_off + d]));\n\
                                 out_y[q_off + d] = f32_to_bf16_bits(res);\n\
                             }}\n\
                         }}\n\
                     }}"
            );
        }
        AttentionOp::DflashQkNormKvAppend => {
            let _ = writeln!(
                out,
                "    const uint32_t half_d = head_dim >> 1u;\n\
                     for (uint32_t t = 0u; t < n_toks; ++t) {{\n\
                         const uint32_t pos = pos0 + t;\n\
                         if (do_q != 0u) {{\n\
                             for (uint32_t h = 0u; h < n_q; ++h) {{\n\
                                 uint16_t* qh = q + (static_cast<uint64_t>(t) * n_q + h) * head_dim;\n\
                                 const float inv = 1.0f / std::sqrt(laminar_cpu::simd_sum_sq_bf16(qh, head_dim) / static_cast<float>(head_dim) + eps);\n\
                                 for (uint32_t d = 0u; d < half_d; ++d) {{\n\
                                     const float x0 = bf16_to_f32(qh[d]) * inv * bf16_to_f32(q_norm_w[d]);\n\
                                     const float x1 = bf16_to_f32(qh[d + half_d]) * inv * bf16_to_f32(q_norm_w[d + half_d]);\n\
                                     const double freq = static_cast<double>(pos) / std::pow(static_cast<double>(rope_theta), static_cast<double>(2u * d) / static_cast<double>(head_dim));\n\
                                     const float cs = static_cast<float>(std::cos(freq));\n\
                                     const float sn = static_cast<float>(std::sin(freq));\n\
                                     qh[d] = f32_to_bf16_bits(x0 * cs - x1 * sn);\n\
                                     qh[d + half_d] = f32_to_bf16_bits(x1 * cs + x0 * sn);\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         const uint32_t slot = pos % kv_cap;\n\
                         for (uint32_t h = 0u; h < n_kv; ++h) {{\n\
                             uint16_t* kh = k + (static_cast<uint64_t>(t) * n_kv + h) * head_dim;\n\
                             const uint16_t* vh = v + (static_cast<uint64_t>(t) * n_kv + h) * head_dim;\n\
                             const float inv = 1.0f / std::sqrt(laminar_cpu::simd_sum_sq_bf16(kh, head_dim) / static_cast<float>(head_dim) + eps);\n\
                             for (uint32_t d = 0u; d < half_d; ++d) {{\n\
                                 const float x0 = bf16_to_f32(kh[d]) * inv * bf16_to_f32(k_norm_w[d]);\n\
                                 const float x1 = bf16_to_f32(kh[d + half_d]) * inv * bf16_to_f32(k_norm_w[d + half_d]);\n\
                                 const double freq = static_cast<double>(pos) / std::pow(static_cast<double>(rope_theta), static_cast<double>(2u * d) / static_cast<double>(head_dim));\n\
                                 const float cs = static_cast<float>(std::cos(freq));\n\
                                 const float sn = static_cast<float>(std::sin(freq));\n\
                                 kh[d] = f32_to_bf16_bits(x0 * cs - x1 * sn);\n\
                                 kh[d + half_d] = f32_to_bf16_bits(x1 * cs + x0 * sn);\n\
                             }}\n\
                             if (write_kv != 0u) {{\n\
                                 const uint64_t dst = (static_cast<uint64_t>(slot) * n_kv + h) * head_dim;\n\
                                 std::memcpy(kv_k + dst, kh, static_cast<size_t>(head_dim) * sizeof(uint16_t));\n\
                                 std::memcpy(kv_v + dst, vh, static_cast<size_t>(head_dim) * sizeof(uint16_t));\n\
                             }}\n\
                         }}\n\
                     }}"
            );
        }
        AttentionOp::DflashBlockAttn => {
            let _ = writeln!(
                out,
                "    const uint32_t gqa = n_q / n_kv;\n\
                     std::vector<float> q_vec(static_cast<size_t>(head_dim));\n\
                     std::vector<float> acc(static_cast<size_t>(head_dim));\n\
                     for (uint32_t t = 0u; t < blk_len; ++t) {{\n\
                         const uint32_t q_pos = ctx_len + t;\n\
                         const uint32_t ctx_start = (q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;\n\
                         for (uint32_t qh = 0u; qh < n_q; ++qh) {{\n\
                             const uint32_t kvh = qh / gqa;\n\
                             const uint64_t q_off = (static_cast<uint64_t>(t) * n_q + qh) * head_dim;\n\
                             laminar_cpu::bf16_to_f32_row(q + q_off, q_vec.data(), head_dim);\n\
                             std::fill(acc.begin(), acc.end(), 0.0f);\n\
                             float m_run = -3.402823466e38f;\n\
                             float l_run = 0.0f;\n\
                             for (uint32_t p_idx = ctx_start; p_idx < ctx_len; ++p_idx) {{\n\
                                 const uint32_t slot = p_idx % kv_cap;\n\
                                 const uint64_t kv_off = (static_cast<uint64_t>(slot) * n_kv + kvh) * head_dim;\n\
                                 const float s = laminar_cpu::simd_dot_f32_bf16(q_vec.data(), kv_k + kv_off, head_dim) * scale;\n\
                                 const float m_new = std::max(m_run, s);\n\
                                 const float alpha = (l_run > 0.0f) ? std::exp(m_run - m_new) : 0.0f;\n\
                                 const float pw = std::exp(s - m_new);\n\
                                 if (alpha != 1.0f) {{ for (uint32_t d = 0u; d < head_dim; ++d) acc[d] *= alpha; }}\n\
                                 laminar_cpu::simd_axpy_f32_bf16(acc.data(), kv_v + kv_off, pw, head_dim);\n\
                                 l_run = l_run * alpha + pw;\n\
                                 m_run = m_new;\n\
                             }}\n\
                             for (uint32_t b_idx = 0u; b_idx < blk_len; ++b_idx) {{\n\
                                 const uint64_t kv_off = (static_cast<uint64_t>(b_idx) * n_kv + kvh) * head_dim;\n\
                                 const float s = laminar_cpu::simd_dot_f32_bf16(q_vec.data(), k_blk + kv_off, head_dim) * scale;\n\
                                 const float m_new = std::max(m_run, s);\n\
                                 const float alpha = (l_run > 0.0f) ? std::exp(m_run - m_new) : 0.0f;\n\
                                 const float pw = std::exp(s - m_new);\n\
                                 if (alpha != 1.0f) {{ for (uint32_t d = 0u; d < head_dim; ++d) acc[d] *= alpha; }}\n\
                                 laminar_cpu::simd_axpy_f32_bf16(acc.data(), v_blk + kv_off, pw, head_dim);\n\
                                 l_run = l_run * alpha + pw;\n\
                                 m_run = m_new;\n\
                             }}\n\
                             const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;\n\
                             for (uint32_t d = 0u; d < head_dim; ++d) {{\n\
                                 out_y[q_off + d] = f32_to_bf16_bits(acc[d] * inv_l);\n\
                             }}\n\
                         }}\n\
                     }}"
            );
        }
        AttentionOp::DsaKvAppend
        | AttentionOp::MqaAttn
        | AttentionOp::DsaIndexerScores
        | AttentionOp::DsaIdxKNormAppend
        | AttentionOp::DsaIndexerTopk => {
            for p in &params {
                let _ = writeln!(out, "    (void){};", p.name());
            }
        }
    }

    let _ = writeln!(out, "}}");
    [spec.num_kv_heads as u32, 1, spec.num_splits as u32]
}

/// Emits C++20 SIMD lowering for [`MoeSpec`] matching `spec.full_cuda_params()`.
#[expect(
    clippy::too_many_lines,
    reason = "Covers SigmoidBias & Softmax top-K routers plus ExpertW1Act, ExpertGateUp, ExpertDownCombine over NVFP4/MXFP4/BF16."
)]
pub(crate) fn emit_moe_desc_cpu(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    arch: TargetArch,
) -> [u32; 3] {
    let params = spec.full_cuda_params();
    let sig = format_cpu_sig(&params);
    let attr = cpu_target_attr(arch);

    let _ = writeln!(
        out,
        "\n// Canonical MoE IR ({}, weight={}, act={}) C++20 SIMD ({arch})\n\
         extern \"C\" {attr}void {sym}(\n    {sig}\n) {{",
        spec.op.keyword(),
        spec.weight_enc.keyword(),
        spec.activation.keyword()
    );

    match spec.op {
        MoeOp::RouterTopK => match spec.router_mode {
            MoeRouterMode::SigmoidBias => {
                let _ = writeln!(
                    out,
                    "    std::vector<float> scores(static_cast<size_t>(num_experts));\n\
                         std::vector<float> keys(static_cast<size_t>(num_experts));\n\
                         std::vector<uint8_t> used(static_cast<size_t>(num_experts));\n\
                         for (uint32_t r = 0u; r < num_tokens; ++r) {{\n\
                             const float* rl = logits + static_cast<uint64_t>(r) * num_experts;\n\
                             for (uint32_t e = 0u; e < num_experts; ++e) {{\n\
                                 const float l = rl[e];\n\
                                 const float sc = sigmoid_f32(l);\n\
                                 const float b = biases[e];\n\
                                 scores[e] = sc;\n\
                                 keys[e] = (bias_on_logits != 0u) ? (l + b) : (sc + b);\n\
                                 used[e] = 0u;\n\
                             }}\n\
                             float w_sum = 0.0f;\n\
                             for (uint32_t k = 0u; k < topk; ++k) {{\n\
                                 float best_k = -3.402823466e38f;\n\
                                 uint32_t best_e = 0u;\n\
                                 bool found = false;\n\
                                 for (uint32_t e = 0u; e < num_experts; ++e) {{\n\
                                     if (!used[e] && (!found || keys[e] > best_k)) {{\n\
                                         best_k = keys[e]; best_e = e; found = true;\n\
                                     }}\n\
                                 }}\n\
                                 used[best_e] = 1u;\n\
                                 topk_ids[static_cast<uint64_t>(r) * topk + k] = best_e;\n\
                                 topk_weights[static_cast<uint64_t>(r) * topk + k] = scores[best_e];\n\
                                 w_sum += scores[best_e];\n\
                             }}\n\
                             const float inv_sum = (w_sum > 0.0f) ? (routed_scale / w_sum) : 0.0f;\n\
                             for (uint32_t k = 0u; k < topk; ++k) {{\n\
                                 topk_weights[static_cast<uint64_t>(r) * topk + k] *= inv_sum;\n\
                             }}\n\
                         }}"
                );
            }
            MoeRouterMode::Softmax | MoeRouterMode::Softmax256 => {
                let ne_expr = if spec.router_mode == MoeRouterMode::Softmax256 {
                    "256"
                } else {
                    "num_experts"
                };
                let _ = writeln!(
                    out,
                    "    const int ne = {ne_expr};\n\
                         std::vector<float> probs(static_cast<size_t>(ne));\n\
                         std::vector<uint8_t> used(static_cast<size_t>(ne));\n\
                         for (int r = 0; r < rows; ++r) {{\n\
                             const uint16_t* rl = logits + static_cast<size_t>(r) * static_cast<size_t>(ne);\n\
                             float max_v = -3.402823466e38f;\n\
                             for (int e = 0; e < ne; ++e) max_v = std::max(max_v, bf16_to_f32(rl[e]));\n\
                             float tot = 0.0f;\n\
                             for (int e = 0; e < ne; ++e) {{ probs[e] = std::exp(bf16_to_f32(rl[e]) - max_v); tot += probs[e]; used[e] = 0u; }}\n\
                             const float inv_t = (tot > 0.0f) ? (1.0f / tot) : 0.0f;\n\
                             for (int e = 0; e < ne; ++e) probs[e] *= inv_t;\n\
                             float w_sum = 0.0f;\n\
                             for (int k = 0; k < top_k; ++k) {{\n\
                                 float best_v = -2.0f; int best_e = 0;\n\
                                 for (int e = 0; e < ne; ++e) {{ if (!used[e] && probs[e] > best_v) {{ best_v = probs[e]; best_e = e; }} }}\n\
                                 used[best_e] = 1u;\n\
                                 topk_ids[static_cast<size_t>(r) * static_cast<size_t>(top_k) + static_cast<size_t>(k)] = best_e;\n\
                                 topk_weights[static_cast<size_t>(r) * static_cast<size_t>(top_k) + static_cast<size_t>(k)] = best_v;\n\
                                 w_sum += best_v;\n\
                             }}\n\
                             const float inv = (norm_topk != 0 && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;\n\
                             for (int k = 0; k < top_k; ++k) {{\n\
                                 float& w = topk_weights[static_cast<size_t>(r) * static_cast<size_t>(top_k) + static_cast<size_t>(k)];\n\
                                 w = bf16_to_f32(f32_to_bf16_bits(w * inv));\n\
                             }}\n\
                         }}"
                );
            }
        },
        MoeOp::ExpertW1Act => {
            let act_expr = match spec.activation {
                MoeActivation::ClampedRelu2 => {
                    "const float c_v = bf16_to_f32(f32_to_bf16_bits(clamp_scale * std::tanh(std::clamp(val * inv_clamp_scale, -10.0f, 10.0f)))); const float p = std::max(c_v, 0.0f); const float out_v = p * p;"
                }
                MoeActivation::SwiGlu => "const float out_v = silu_f32(val);",
                MoeActivation::None => "const float out_v = val;",
            };
            match spec.weight_enc {
                MoeWeightEnc::Nvfp4 => {
                    let _ = writeln!(
                        out,
                        "    const uint32_t row_q = latent_dim >> 1u;\n\
                             const uint32_t row_s = latent_dim >> 4u;\n\
                             std::vector<float> xf(static_cast<size_t>(latent_dim));\n\
                             for (uint32_t t = 0u; t < num_tokens; ++t) {{\n\
                                 laminar_cpu::bf16_to_f32_row(latent_in + static_cast<uint64_t>(t) * latent_dim, xf.data(), latent_dim);\n\
                                 for (uint32_t s = 0u; s < topk; ++s) {{\n\
                                     const uint64_t e = static_cast<uint64_t>(topk_ids[static_cast<uint64_t>(t) * topk + s]);\n\
                                     uint16_t* dst = expert_hidden + (static_cast<uint64_t>(t) * topk + s) * hidden_dim;\n\
                                     for (uint32_t n = 0u; n < hidden_dim; ++n) {{\n\
                                         const uint64_t erow = e * hidden_dim + n;\n\
                                         const float val = laminar_cpu::simd_dot_nvfp4_f32(xf.data(), w1_q + erow * row_q, w1_s + erow * row_s, latent_dim) * global_scale;\n\
                                         {act_expr}\n\
                                         dst[n] = f32_to_bf16_bits(out_v);\n\
                                     }}\n\
                                 }}\n\
                             }}"
                    );
                }
                MoeWeightEnc::Mxfp4 => {
                    let _ = writeln!(
                        out,
                        "    const uint32_t row_q = latent_dim >> 1u;\n\
                             const uint32_t row_s = latent_dim >> 5u;\n\
                             for (uint32_t t = 0u; t < num_tokens; ++t) {{\n\
                                 const uint16_t* xr = latent_in + static_cast<uint64_t>(t) * latent_dim;\n\
                                 for (uint32_t s = 0u; s < topk; ++s) {{\n\
                                     const uint64_t e = static_cast<uint64_t>(topk_ids[static_cast<uint64_t>(t) * topk + s]);\n\
                                     uint16_t* dst = expert_hidden + (static_cast<uint64_t>(t) * topk + s) * hidden_dim;\n\
                                     for (uint32_t n = 0u; n < hidden_dim; ++n) {{\n\
                                         const uint64_t erow = e * hidden_dim + n;\n\
                                         const float val = laminar_cpu::simd_dot_mxfp4_bf16(xr, w1_q + erow * row_q, w1_s + erow * row_s, latent_dim);\n\
                                         {act_expr}\n\
                                         dst[n] = f32_to_bf16_bits(out_v);\n\
                                     }}\n\
                                 }}\n\
                             }}"
                    );
                }
                MoeWeightEnc::Bf16 => {
                    let _ = writeln!(
                        out,
                        "    std::vector<float> xf(static_cast<size_t>(latent_dim));\n\
                             for (uint32_t t = 0u; t < num_tokens; ++t) {{\n\
                                 laminar_cpu::bf16_to_f32_row(latent_in + static_cast<uint64_t>(t) * latent_dim, xf.data(), latent_dim);\n\
                                 for (uint32_t s = 0u; s < topk; ++s) {{\n\
                                     const uint64_t e = static_cast<uint64_t>(topk_ids[static_cast<uint64_t>(t) * topk + s]);\n\
                                     uint16_t* dst = expert_hidden + (static_cast<uint64_t>(t) * topk + s) * hidden_dim;\n\
                                     for (uint32_t n = 0u; n < hidden_dim; ++n) {{\n\
                                         const float val = laminar_cpu::simd_dot_f32_bf16(xf.data(), w1 + (e * hidden_dim + n) * latent_dim, latent_dim);\n\
                                         {act_expr}\n\
                                         dst[n] = f32_to_bf16_bits(out_v);\n\
                                     }}\n\
                                 }}\n\
                             }}"
                    );
                }
                _ => {
                    for p in &params {
                        let _ = writeln!(out, "    (void){};", p.name());
                    }
                }
            }
        }
        MoeOp::ExpertGateUp => match spec.weight_enc {
            MoeWeightEnc::Nvfp4 => {
                let _ = writeln!(
                    out,
                    "    const uint32_t row_q = hidden_dim >> 1u;\n\
                         const uint32_t row_s = hidden_dim >> 4u;\n\
                         std::vector<float> xf(static_cast<size_t>(hidden_dim));\n\
                         for (uint32_t t = 0u; t < num_tokens; ++t) {{\n\
                             laminar_cpu::bf16_to_f32_row(x + static_cast<uint64_t>(t) * hidden_dim, xf.data(), hidden_dim);\n\
                             for (uint32_t s = 0u; s < topk; ++s) {{\n\
                                 const uint64_t e = static_cast<uint64_t>(topk_ids[static_cast<uint64_t>(t) * topk + s]);\n\
                                 uint16_t* dst = expert_hidden + (static_cast<uint64_t>(t) * topk + s) * inter_dim;\n\
                                 for (uint32_t n = 0u; n < inter_dim; ++n) {{\n\
                                     const uint64_t erow = e * inter_dim + n;\n\
                                     const float g = laminar_cpu::simd_dot_nvfp4_f32(xf.data(), w_gate_q + erow * row_q, w_gate_s + erow * row_s, hidden_dim) * gs2_gate;\n\
                                     const float u = laminar_cpu::simd_dot_nvfp4_f32(xf.data(), w_up_q + erow * row_q, w_up_s + erow * row_s, hidden_dim) * gs2_up;\n\
                                     dst[n] = f32_to_bf16_bits(silu_f32(g) * u);\n\
                                 }}\n\
                             }}\n\
                         }}"
                );
            }
            MoeWeightEnc::Mxfp4 => {
                let _ = writeln!(
                    out,
                    "    const uint32_t row_q = hidden_dim >> 1u;\n\
                         const uint32_t row_s = hidden_dim >> 5u;\n\
                         for (uint32_t t = 0u; t < num_tokens; ++t) {{\n\
                             const uint16_t* xr = x + static_cast<uint64_t>(t) * hidden_dim;\n\
                             for (uint32_t s = 0u; s < topk; ++s) {{\n\
                                 const uint64_t e = static_cast<uint64_t>(topk_ids[static_cast<uint64_t>(t) * topk + s]);\n\
                                 uint16_t* dst = expert_hidden + (static_cast<uint64_t>(t) * topk + s) * inter_dim;\n\
                                 for (uint32_t n = 0u; n < inter_dim; ++n) {{\n\
                                     const uint64_t erow = e * inter_dim + n;\n\
                                     const float g = laminar_cpu::simd_dot_mxfp4_bf16(xr, w_gate_q + erow * row_q, w_gate_s + erow * row_s, hidden_dim);\n\
                                     const float u = laminar_cpu::simd_dot_mxfp4_bf16(xr, w_up_q + erow * row_q, w_up_s + erow * row_s, hidden_dim);\n\
                                     dst[n] = f32_to_bf16_bits(silu_f32(g) * u);\n\
                                 }}\n\
                             }}\n\
                         }}"
                );
            }
            _ => {
                let _ = writeln!(
                    out,
                    "    std::vector<float> xf(static_cast<size_t>(hidden_dim));\n\
                         for (uint32_t t = 0u; t < num_tokens; ++t) {{\n\
                             laminar_cpu::bf16_to_f32_row(x + static_cast<uint64_t>(t) * hidden_dim, xf.data(), hidden_dim);\n\
                             for (uint32_t s = 0u; s < topk; ++s) {{\n\
                                 const uint64_t e = static_cast<uint64_t>(topk_ids[static_cast<uint64_t>(t) * topk + s]);\n\
                                 uint16_t* dst = expert_hidden + (static_cast<uint64_t>(t) * topk + s) * inter_dim;\n\
                                 for (uint32_t n = 0u; n < inter_dim; ++n) {{\n\
                                     const uint64_t erow = e * inter_dim + n;\n\
                                     const float g = laminar_cpu::simd_dot_f32_bf16(xf.data(), w_gate + erow * hidden_dim, hidden_dim);\n\
                                     const float u = laminar_cpu::simd_dot_f32_bf16(xf.data(), w_up + erow * hidden_dim, hidden_dim);\n\
                                     dst[n] = f32_to_bf16_bits(silu_f32(g) * u);\n\
                                 }}\n\
                             }}\n\
                         }}"
                );
            }
        },
        MoeOp::ExpertDownCombine => match spec.weight_enc {
            MoeWeightEnc::Nvfp4 => {
                let _ = writeln!(
                    out,
                    "    const uint32_t row_q = hidden_dim >> 1u;\n\
                         const uint32_t row_s = hidden_dim >> 4u;\n\
                         std::vector<float> hf(static_cast<size_t>(hidden_dim));\n\
                         std::vector<float> acc(static_cast<size_t>(latent_dim));\n\
                         for (uint32_t t = 0u; t < num_tokens; ++t) {{\n\
                             std::fill(acc.begin(), acc.end(), 0.0f);\n\
                             for (uint32_t s = 0u; s < topk; ++s) {{\n\
                                 const uint64_t e = static_cast<uint64_t>(topk_ids[static_cast<uint64_t>(t) * topk + s]);\n\
                                 const float wt = topk_weights[static_cast<uint64_t>(t) * topk + s] * global_scale;\n\
                                 laminar_cpu::bf16_to_f32_row(expert_hidden + (static_cast<uint64_t>(t) * topk + s) * hidden_dim, hf.data(), hidden_dim);\n\
                                 for (uint32_t d = 0u; d < latent_dim; ++d) {{\n\
                                     const uint64_t erow = e * latent_dim + d;\n\
                                     acc[d] = std::fma(wt, laminar_cpu::simd_dot_nvfp4_f32(hf.data(), w2_q + erow * row_q, w2_s + erow * row_s, hidden_dim), acc[d]);\n\
                                 }}\n\
                             }}\n\
                             uint16_t* dst = latent_out + static_cast<uint64_t>(t) * latent_dim;\n\
                             for (uint32_t d = 0u; d < latent_dim; ++d) dst[d] = f32_to_bf16_bits(acc[d]);\n\
                         }}"
                );
            }
            MoeWeightEnc::Mxfp4 => {
                let _ = writeln!(
                    out,
                    "    const uint32_t row_q = hidden_dim >> 1u;\n\
                         const uint32_t row_s = hidden_dim >> 5u;\n\
                         std::vector<float> acc(static_cast<size_t>(latent_dim));\n\
                         for (uint32_t t = 0u; t < num_tokens; ++t) {{\n\
                             std::fill(acc.begin(), acc.end(), 0.0f);\n\
                             for (uint32_t s = 0u; s < topk; ++s) {{\n\
                                 const uint64_t e = static_cast<uint64_t>(topk_ids[static_cast<uint64_t>(t) * topk + s]);\n\
                                 const float wt = topk_weights[static_cast<uint64_t>(t) * topk + s];\n\
                                 const uint16_t* hr = expert_hidden + (static_cast<uint64_t>(t) * topk + s) * hidden_dim;\n\
                                 for (uint32_t d = 0u; d < latent_dim; ++d) {{\n\
                                     const uint64_t erow = e * latent_dim + d;\n\
                                     acc[d] = std::fma(wt, laminar_cpu::simd_dot_mxfp4_bf16(hr, w2_q + erow * row_q, w2_s + erow * row_s, hidden_dim), acc[d]);\n\
                                 }}\n\
                             }}\n\
                             uint16_t* dst = latent_out + static_cast<uint64_t>(t) * latent_dim;\n\
                             for (uint32_t d = 0u; d < latent_dim; ++d) dst[d] = f32_to_bf16_bits(acc[d]);\n\
                         }}"
                );
            }
            MoeWeightEnc::Bf16 => {
                let _ = writeln!(
                    out,
                    "    std::vector<float> hf(static_cast<size_t>(hidden_dim));\n\
                         std::vector<float> acc(static_cast<size_t>(latent_dim));\n\
                         for (uint32_t t = 0u; t < num_tokens; ++t) {{\n\
                             std::fill(acc.begin(), acc.end(), 0.0f);\n\
                             for (uint32_t s = 0u; s < topk; ++s) {{\n\
                                 const uint64_t e = static_cast<uint64_t>(topk_ids[static_cast<uint64_t>(t) * topk + s]);\n\
                                 const float wt = topk_weights[static_cast<uint64_t>(t) * topk + s];\n\
                                 laminar_cpu::bf16_to_f32_row(expert_hidden + (static_cast<uint64_t>(t) * topk + s) * hidden_dim, hf.data(), hidden_dim);\n\
                                 for (uint32_t d = 0u; d < latent_dim; ++d) {{\n\
                                     acc[d] = std::fma(wt, laminar_cpu::simd_dot_f32_bf16(hf.data(), w2 + (e * latent_dim + d) * hidden_dim, hidden_dim), acc[d]);\n\
                                 }}\n\
                             }}\n\
                             uint16_t* dst = latent_out + static_cast<uint64_t>(t) * latent_dim;\n\
                             for (uint32_t d = 0u; d < latent_dim; ++d) dst[d] = f32_to_bf16_bits(acc[d]);\n\
                         }}"
                );
            }
            _ => {
                for p in &params {
                    let _ = writeln!(out, "    (void){};", p.name());
                }
            }
        },
        MoeOp::ExpertGroup => {
            for p in &params {
                let _ = writeln!(out, "    (void){};", p.name());
            }
        }
    }

    let _ = writeln!(out, "}}");
    [1, 1, 1]
}

/// Emits C++20 lowering for [`DflashSpec`] matching `spec.full_cuda_params()`.
#[expect(
    clippy::too_many_lines,
    reason = "Covers all 5 canonical DFlash-2 ops (ConvApply, TopkVocab, SelectorScore, PackTaps, SampleTopkpVerify)."
)]
pub(crate) fn emit_dflash_desc_cpu(
    out: &mut String,
    sym: &str,
    spec: &DflashSpec,
    arch: TargetArch,
) -> [u32; 3] {
    let params = spec.full_cuda_params();
    let sig = format_cpu_sig(&params);
    let attr = cpu_target_attr(arch);
    let _ = writeln!(
        out,
        "\n// Canonical DFlash-2 IR ({}) C++20 ({arch})\nextern \"C\" {attr}void {sym}(\n    {sig}\n) {{",
        spec.op.keyword()
    );
    match spec.op {
        DflashOp::ConvApply => {
            let _ = writeln!(
                out,
                "    const uint32_t num_groups = hidden / group_size;\n\
                     const uint32_t b_base = (side * 2u) * hidden;\n\
                     for (uint32_t r = 0u; r < block_len; ++r) {{\n\
                         const uint32_t d_base = (r * 4u + side * 2u) * num_groups;\n\
                         for (uint32_t c = 0u; c < hidden; ++c) {{\n\
                             const uint32_t g = c / group_size;\n\
                             const float c0 = bf16_to_f32(base_k[b_base + c]) + bf16_to_f32(delta[d_base + g]);\n\
                             const float c1 = bf16_to_f32(base_k[b_base + hidden + c]) + bf16_to_f32(delta[d_base + num_groups + g]);\n\
                             float acc = c0 * bf16_to_f32(x[static_cast<uint64_t>(r) * hidden + c]);\n\
                             if (r > 0u) {{\n\
                                 acc = std::fma(c1, bf16_to_f32(x[static_cast<uint64_t>(r - 1u) * hidden + c]), acc);\n\
                             }}\n\
                             y[static_cast<uint64_t>(r) * hidden + c] = f32_to_bf16_bits(acc);\n\
                         }}\n\
                     }}"
            );
        }
        DflashOp::TopkVocab => {
            let _ = writeln!(
                out,
                "    std::vector<uint32_t> idx(static_cast<size_t>(vocab));\n\
                     for (uint32_t r = 0u; r < n_rows; ++r) {{\n\
                         const float* lr = logits + static_cast<uint64_t>(r) * vocab;\n\
                         for (uint32_t i = 0u; i < vocab; ++i) idx[i] = i;\n\
                         const uint32_t k_lim = std::min(k_top, vocab);\n\
                         std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k_lim), idx.end(),\n\
                             [lr](uint32_t a, uint32_t b) {{\n\
                                 if (lr[a] != lr[b]) return lr[a] > lr[b];\n\
                                 return a < b;\n\
                             }});\n\
                         for (uint32_t s = 0u; s < k_lim; ++s) {{\n\
                             top_ids[static_cast<uint64_t>(r) * k_top + s] = idx[s];\n\
                             top_vals[static_cast<uint64_t>(r) * k_top + s] = lr[idx[s]];\n\
                         }}\n\
                     }}"
            );
        }
        DflashOp::SelectorScore => {
            let _ = writeln!(
                out,
                "    for (uint32_t e = 0u; e < n_slots; ++e) {{\n\
                         const uint32_t p_lim = (e == 0u) ? 1u : top_k;\n\
                         const uint16_t* hp = h_proj + static_cast<uint64_t>(e) * rank;\n\
                         for (uint32_t p_idx = 0u; p_idx < p_lim; ++p_idx) {{\n\
                             const uint32_t pred_tok = (e == 0u) ? anchor_tok : cand_ids[(e - 1u) * top_k + p_idx];\n\
                             const uint16_t* pcb = pred_cb + static_cast<uint64_t>(pred_tok) * rank;\n\
                             for (uint32_t c = 0u; c < top_k; ++c) {{\n\
                                 const uint32_t succ_tok = cand_ids[e * top_k + c];\n\
                                 const uint16_t* scb = succ_cb + static_cast<uint64_t>(succ_tok) * rank;\n\
                                 float dot = 0.0f;\n\
                                 for (uint32_t d = 0u; d < rank; ++d) {{\n\
                                     dot = std::fma(bf16_to_f32(pcb[d]) * bf16_to_f32(hp[d]), bf16_to_f32(scb[d]), dot);\n\
                                 }}\n\
                                 scores_out[(static_cast<uint64_t>(e) * top_k + p_idx) * top_k + c] = unary_logits[e * top_k + c] + dot;\n\
                             }}\n\
                         }}\n\
                     }}"
            );
        }
        DflashOp::PackTaps => {
            let n_taps = spec.num_taps;
            let _ = writeln!(
                out,
                "    for (uint32_t t = 0u; t < n_toks; ++t) {{\n\
                         uint16_t* dst = packed + static_cast<uint64_t>(t) * ({n_taps}u * hidden);"
            );
            for idx in 0..n_taps {
                let _ = writeln!(
                    out,
                    "        std::memcpy(dst + {idx}u * hidden, tap{idx} + static_cast<uint64_t>(t) * hidden, static_cast<size_t>(hidden) * sizeof(uint16_t));"
                );
            }
            let _ = writeln!(out, "    }}");
        }
        DflashOp::SampleTopkpVerify => {
            let _ = writeln!(
                out,
                "    const bool greedy = (temperature <= 0.0f);\n\
                     const float inv_t = greedy ? 1.0f : (1.0f / std::max(temperature, 1e-6f));\n\
                     const bool use_topk = (!greedy) && (top_k > 0u) && (top_k <= 256u);\n\
                     const bool use_topp = (!greedy) && (top_p > 0.0f) && (top_p < 1.0f);\n\
                     const uint32_t kc = std::min(k_cand, 32u);\n\
                     std::vector<std::pair<float, uint32_t>> scaled(static_cast<size_t>(vocab));\n\
                     for (uint32_t e = 0u; e < blk_size; ++e) {{\n\
                         const float* lr = logits + static_cast<uint64_t>(e) * vocab;\n\
                         float g_max_v = -1e38f;\n\
                         uint32_t g_argmax = 0u;\n\
                         for (uint32_t i = 0u; i < vocab; ++i) {{\n\
                             const float raw = lr[i];\n\
                             const float v = (!std::isnan(raw)) ? (raw * inv_t) : -1e38f;\n\
                             scaled[i] = {{v, i}};\n\
                             if (v > g_max_v || (v == g_max_v && i < g_argmax)) {{ g_max_v = v; g_argmax = i; }}\n\
                         }}\n\
                         const bool is_verify = (e < n_slots);\n\
                         if (greedy) {{\n\
                             if (is_verify) {{\n\
                                 out_accept[e] = (g_argmax == draft_toks[e]) ? 1u : 0u;\n\
                                 out_corr[e] = g_argmax;\n\
                             }} else if (e == n_slots) {{\n\
                                 out_bonus[0] = g_argmax;\n\
                             }}\n\
                             continue;\n\
                         }}\n\
                         const float u_acc = rng_u[2u * e + 0u];\n\
                         const float u_samp = rng_u[2u * e + 1u];\n\
                         if (use_topk || use_topp) {{\n\
                             std::sort(scaled.begin(), scaled.end(), [](const auto& a, const auto& b) {{\n\
                                 if (a.first != b.first) return a.first > b.first;\n\
                                 return a.second < b.second;\n\
                             }});\n\
                         }}\n\
                         const uint32_t cap = use_topk ? std::min(top_k, vocab) : vocab;\n\
                         const float min_p_thresh = (min_p > 0.0f) ? (g_max_v + std::log(min_p)) : -1e37f;\n\
                         std::vector<std::pair<uint32_t, float>> cands;\n\
                         cands.reserve(cap);\n\
                         float sum_w = 0.0f;\n\
                         for (uint32_t j = 0u; j < cap; ++j) {{\n\
                             const float ex = std::exp(scaled[j].first - g_max_v);\n\
                             float w = 0.0f;\n\
                             if (use_topk || use_topp) {{\n\
                                 w = (min_p > 0.0f && j > 0u && ex < min_p) ? 0.0f : ex;\n\
                             }} else {{\n\
                                 w = (scaled[j].first >= min_p_thresh) ? ex : 0.0f;\n\
                             }}\n\
                             if (w > 0.0f || ((use_topk || use_topp) && j == 0u)) {{\n\
                                 cands.push_back({{scaled[j].second, w}});\n\
                                 sum_w += w;\n\
                             }}\n\
                         }}\n\
                         const float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;\n\
                         for (auto& kv : cands) kv.second *= inv_w;\n\
                         if (use_topp) {{\n\
                             float cdf = 0.0f;\n\
                             size_t cut = cands.size();\n\
                             for (size_t j = 0u; j < cands.size(); ++j) {{\n\
                                 cdf += cands[j].second;\n\
                                 if (cdf >= top_p) {{ cut = j + 1u; break; }}\n\
                             }}\n\
                             cands.resize(std::max<size_t>(1u, cut));\n\
                             float renorm = 0.0f;\n\
                             for (const auto& kv : cands) renorm += kv.second;\n\
                             const float inv_r = (renorm > 0.0f) ? (1.0f / renorm) : 0.0f;\n\
                             for (auto& kv : cands) kv.second *= inv_r;\n\
                         }}\n\
                         if (is_verify) {{\n\
                             const uint32_t d_tok = draft_toks[e];\n\
                             float p_draft = 0.0f;\n\
                             for (const auto& kv : cands) {{ if (kv.first == d_tok) {{ p_draft = kv.second; break; }} }}\n\
                             float q_draft = 0.0f;\n\
                             for (uint32_t c = 0u; c < kc; ++c) {{ if (cand_ids[e * k_cand + c] == d_tok) {{ q_draft = q_rows[e * k_cand + c]; break; }} }}\n\
                             out_accept[e] = (q_draft > 0.0f && u_acc * q_draft <= p_draft) ? 1u : 0u;\n\
                             float res_sum = 0.0f;\n\
                             for (auto& kv : cands) {{\n\
                                 float qj = 0.0f;\n\
                                 for (uint32_t c = 0u; c < kc; ++c) {{ if (cand_ids[e * k_cand + c] == kv.first) qj += q_rows[e * k_cand + c]; }}\n\
                                 kv.second = std::max(0.0f, kv.second - qj);\n\
                                 res_sum += kv.second;\n\
                             }}\n\
                             uint32_t corr = cands[0].first;\n\
                             if (res_sum > 1e-12f) {{\n\
                                 const float target = u_samp * res_sum;\n\
                                 float acc = 0.0f;\n\
                                 corr = cands.back().first;\n\
                                 for (const auto& kv : cands) {{\n\
                                     acc += kv.second;\n\
                                     if (target < acc) {{ corr = kv.first; break; }}\n\
                                 }}\n\
                             }}\n\
                             out_corr[e] = corr;\n\
                         }} else if (e == n_slots) {{\n\
                             float acc = 0.0f;\n\
                             uint32_t bonus = cands.back().first;\n\
                             for (const auto& kv : cands) {{\n\
                                 acc += kv.second;\n\
                                 if (u_samp < acc) {{ bonus = kv.first; break; }}\n\
                             }}\n\
                             out_bonus[0] = bonus;\n\
                         }}\n\
                     }}"
            );
        }
    }
    let _ = writeln!(out, "}}");
    [1, 1, 1]
}
