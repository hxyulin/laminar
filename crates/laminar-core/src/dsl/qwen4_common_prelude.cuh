// Auto-bundled canonical Qwen 4 device helpers for Laminar CUDA lowering.
// Lazily emitted once per translation unit when any kernel references `siphon_qwen4::`.

#if !defined(__CUDACC_RTC__)
#include <cfloat>
#endif
#if !SIPHON_SM89
#include <cuda_fp4.h>
#else
using siphon_dsl::e2m1x2_to_f16x2_sm89;
#endif

// Shared low-level PTX primitives and reductions used across Siphon's CUDA kernels:
// shared-memory address conversion, L2 evict-first policy, cp.async, ldmatrix, BF16 MMA,
// Hopper/Blackwell mbarrier + 2D TMA, and NaN-first/lowest-index argmax tie-breaking.




namespace siphon_ptx {

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint64_t evict_first_policy() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_addr(dst)), "l"(src)
                 : "memory");
}

__device__ __forceinline__ void cp_async16_cg_evict(void* dst, const void* src, uint64_t policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(
                     smem_addr(dst)),
                 "l"(src), "l"(policy)
                 : "memory");
}

__device__ __forceinline__ void cp_async16_cg_zfill(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src),
                 "r"(src_bytes));
}

__device__ __forceinline__ void cp_async16_cg_evict_zfill(uint32_t dst, const void* src,
                                                          int src_bytes, uint64_t policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(dst),
                 "l"(src), "r"(src_bytes), "l"(policy));
}

__device__ __forceinline__ void cp_async16_ca_zfill(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(smem_addr(dst)), "l"(src),
                 "r"(src_bytes));
}

__device__ __forceinline__ void cp_async8_ca_zfill(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(smem_addr(dst)), "l"(src),
                 "r"(src_bytes));
}

__device__ __forceinline__ void cp_async4_ca_zfill(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src),
                 "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int kPending>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(kPending) : "memory");
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t (&r)[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float* c, uint32_t a0, uint32_t a1, uint32_t a2,
                                                  uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 128-byte opaque CUtensorMap matching CUDA driver ABI (`alignas(128)`).
struct alignas(128) TensorMap {
    uint64_t opaque[16];
};

#if !SIPHON_SM89
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(bar),
                 "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
    asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile(
        "{\n.reg .pred p;\n"
        "wait_mbar_%=:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra wait_mbar_%=;\n}" ::"r"(bar),
        "r"(parity)
        : "memory");
}

__device__ __forceinline__ void tma_load_2d(uint32_t dst_smem, const TensorMap* tmap, int32_t c0,
                                            int32_t c1, uint32_t bar_smem) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];" ::"r"(dst_smem),
        "l"(tmap), "r"(c0), "r"(c1), "r"(bar_smem)
        : "memory");
}
#endif

// True if (a, ia) beats (b, ib) under argmax_f32's rule: larger value wins, ties go to the
// smaller index, and NaN beats every number (first NaN wins).
__device__ __forceinline__ bool argmax_better(float a, int ia, float b, int ib) {
    const bool a_nan = isnan(a);
    const bool b_nan = isnan(b);
    if (a_nan || b_nan) {
        return a_nan && (!b_nan || ia < ib);
    }
    return a > b || (a == b && ia < ib);
}

}  // namespace siphon_ptx

// Shared FP8 (E4M3), MXFP8 (UE8M0), and NVFP4 (E2M1 + Four-Over-Six) conversion,
// quantization, and Ada sm_89 E2M1 -> E4M3 LUT decoding helpers.


#if !SIPHON_SM89
#endif


namespace siphon_quant {

constexpr float kFp32Max = 3.4028234663852886e38f;

// Two F16 values whose low 7 mantissa bits are zero (as E2M1 and E4M3 values are) widened
// to two BF16 values 2^-112 times as large.
__device__ __forceinline__ uint32_t f16x2_to_scaled_bf16x2(uint32_t u) {
    return ((u & 0x7fff7fffu) >> 3) | (u & 0x80008000u);
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
    __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a),
                               *reinterpret_cast<__nv_bfloat162*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}

// Two E4M3 values (low byte first) as F16x2 bits or float2, exactly.
// On Ada+ (`sm_89+`): native `cvt.rn.f16x2.e4m3x2`.
// On Ampere (`sm_80`/`sm_86`): 4-instruction branchless shift + `hmul2(256.0h)` that is
// 0-ULP bit-exact across all 254 finite E4M3 values (normals, subnormals, and +/-0.0)
// without `<cuda_fp8.h>`'s branchy software CFG.
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(bits), __NV_E4M3);
    return uint32_t(h.x) | (uint32_t(h.y) << 16);
#else
    uint32_t p;
    asm("prmt.b32 %0, %1, 0, 0x1404;" : "=r"(p) : "r"(bits));
    const uint32_t raw = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);
    const uint32_t scale256 = 0x5c005c00u;
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&raw),
                              *reinterpret_cast<const __half2*>(&scale256));
    return *reinterpret_cast<const uint32_t*>(&r);
#endif
}

// Pinned E4M3x2 -> F16x2 conversion: native `cvt.rn.f16x2.e4m3x2` on Ada+ (`sm_89+`),
// 4-instruction branchless `e4m3x2_to_f16x2` on Ampere (`sm_80`/`sm_86`).
__device__ __forceinline__ uint32_t cvt_e4m3x2_f16x2_pin(uint32_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(uint16_t(pair)));
    return out;
#else
    return e4m3x2_to_f16x2(pair);
#endif
}

// Packs 2 or 4 floats / 4 F16s to E4M3 bytes: native `cvt.rn.satfinite.e4m3x2.*` on `sm_89+`,
// 0-ULP software fallback on Ampere `sm_80`/`sm_86`.
__device__ __forceinline__ uint16_t pack_e4m3x2_f32(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
#else
    return uint16_t(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
#endif
}

__device__ __forceinline__ uint32_t pack_e4m3x4_f32(float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("{\n.reg .b16 lo, hi;\n"
        "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
        "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
        "mov.b32 %0, {lo, hi};\n}"
        : "=r"(r)
        : "f"(a), "f"(b), "f"(c), "f"(d));
    return r;
#else
    const uint32_t lo = uint32_t(pack_e4m3x2_f32(a, b));
    const uint32_t hi = uint32_t(pack_e4m3x2_f32(c, d));
    return lo | (hi << 16);
#endif
}

__device__ __forceinline__ uint32_t pack_e4m3x4_f16x2(uint32_t h0, uint32_t h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("{\n.reg .b16 lo, hi;\n"
        "cvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\n"
        "cvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\n"
        "mov.b32 %0, {lo, hi};\n}"
        : "=r"(r)
        : "r"(h0), "r"(h1));
    return r;
#else
    const uint32_t lo = uint32_t(
        __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h0), __NV_SATFINITE, __NV_E4M3));
    const uint32_t hi = uint32_t(
        __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h1), __NV_SATFINITE, __NV_E4M3));
    return lo | (hi << 16);
#endif
}

// Drop-in portable `m16n8k32` E4M3 MMA (F16-acc and F32-acc):
// - On Ada/Hopper/Blackwell (`sm_89+`): single native `mma.sync.aligned.m16n8k32.*.e4m3.e4m3.*`.
// - On Ampere (`sm_80`/`sm_86`): zero-shuffle split into 2x native `mma.sync.aligned.m16n8k16.*.f16.f16.*`
//   (142 TF/s F16-acc on RTX 3090), pairing even K-pairs (lo 16b) and odd K-pairs (hi 16b) identically
//   across A and B fragments for exact dot-product equivalence without lane shuffles.
__device__ __forceinline__ void mma_fp8_m16n8k32_f16_acc(uint32_t& h0, uint32_t& h1,
                                                         const uint32_t (&a)[4], uint32_t b0,
                                                         uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(h0), "+r"(h1)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    const uint32_t a0_lo = e4m3x2_to_f16x2(a[0] & 0xffffu);
    const uint32_t a1_lo = e4m3x2_to_f16x2(a[1] & 0xffffu);
    const uint32_t a2_lo = e4m3x2_to_f16x2(a[2] & 0xffffu);
    const uint32_t a3_lo = e4m3x2_to_f16x2(a[3] & 0xffffu);
    const uint32_t b0_lo = e4m3x2_to_f16x2(b0 & 0xffffu);
    const uint32_t b1_lo = e4m3x2_to_f16x2(b1 & 0xffffu);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(h0), "+r"(h1)
        : "r"(a0_lo), "r"(a1_lo), "r"(a2_lo), "r"(a3_lo), "r"(b0_lo), "r"(b1_lo));
    const uint32_t a0_hi = e4m3x2_to_f16x2(a[0] >> 16);
    const uint32_t a1_hi = e4m3x2_to_f16x2(a[1] >> 16);
    const uint32_t a2_hi = e4m3x2_to_f16x2(a[2] >> 16);
    const uint32_t a3_hi = e4m3x2_to_f16x2(a[3] >> 16);
    const uint32_t b0_hi = e4m3x2_to_f16x2(b0 >> 16);
    const uint32_t b1_hi = e4m3x2_to_f16x2(b1 >> 16);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(h0), "+r"(h1)
        : "r"(a0_hi), "r"(a1_hi), "r"(a2_hi), "r"(a3_hi), "r"(b0_hi), "r"(b1_hi));
#endif
}

__device__ __forceinline__ void mma_fp8_m16n8k32_f16_init(uint32_t& h0, uint32_t& h1,
                                                          const uint32_t (&a)[4], uint32_t b0,
                                                          uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint32_t zero = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};"
        : "=r"(h0), "=r"(h1)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(zero));
#else
    h0 = 0u;
    h1 = 0u;
    mma_fp8_m16n8k32_f16_acc(h0, h1, a, b0, b1);
#endif
}

__device__ __forceinline__ void mma_fp8_m16n8k32_f32_acc(float (&c)[4], const uint32_t (&a)[4],
                                                         uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    const uint32_t a0_lo = e4m3x2_to_f16x2(a[0] & 0xffffu);
    const uint32_t a1_lo = e4m3x2_to_f16x2(a[1] & 0xffffu);
    const uint32_t a2_lo = e4m3x2_to_f16x2(a[2] & 0xffffu);
    const uint32_t a3_lo = e4m3x2_to_f16x2(a[3] & 0xffffu);
    const uint32_t b0_lo = e4m3x2_to_f16x2(b0 & 0xffffu);
    const uint32_t b1_lo = e4m3x2_to_f16x2(b1 & 0xffffu);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0_lo), "r"(a1_lo), "r"(a2_lo), "r"(a3_lo), "r"(b0_lo), "r"(b1_lo));
    const uint32_t a0_hi = e4m3x2_to_f16x2(a[0] >> 16);
    const uint32_t a1_hi = e4m3x2_to_f16x2(a[1] >> 16);
    const uint32_t a2_hi = e4m3x2_to_f16x2(a[2] >> 16);
    const uint32_t a3_hi = e4m3x2_to_f16x2(a[3] >> 16);
    const uint32_t b0_hi = e4m3x2_to_f16x2(b0 >> 16);
    const uint32_t b1_hi = e4m3x2_to_f16x2(b1 >> 16);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0_hi), "r"(a1_hi), "r"(a2_hi), "r"(a3_hi), "r"(b0_hi), "r"(b1_hi));
#endif
}

__device__ __forceinline__ uint16_t e4m3_to_f16_bits(uint8_t bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return __nv_cvt_fp8_to_halfraw(bits, __NV_E4M3).x;
#else
    const uint16_t raw = uint16_t((uint32_t(bits & 0x80u) << 8) | (uint32_t(bits & 0x7fu) << 7));
    const __half r = __hmul(__ushort_as_half(raw), __ushort_as_half(uint16_t(0x5c00u)));
    return __half_as_ushort(r);
#endif
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(bits, __NV_E4M3)));
#else
    const uint16_t raw = uint16_t((uint32_t(bits & 0x80u) << 8) | (uint32_t(bits & 0x7fu) << 7));
    return __half2float(__ushort_as_half(raw)) * 256.0f;
#endif
}

__device__ __forceinline__ float2 e4m3x2_to_float2(uint32_t pair) {
    const uint32_t u = e4m3x2_to_f16x2(pair);
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
}

// UE8M0 scale (`2^(bits - 127)`, with 0 mapped to `2^-127`) as float or as `scale * 2^112`
// duplicated into a BF16x2 pair.
__device__ __forceinline__ float e8m0_to_float(uint32_t bits) {
    return __uint_as_float(bits == 0 ? 0x400000u : bits << 23);
}

__device__ __forceinline__ uint32_t e8m0_scale_pair(uint32_t bits) {
    const uint32_t exp = bits == 0 ? 112u : min(bits + 112u, 255u);
    const uint32_t b = exp << 7;
    return b | (b << 16);
}

// Two E4M3 values (low byte first) as two BF16 values scaled by `scale_pair` (`0x77807780u`
// for unit scale, or `e8m0_scale_pair` for MXFP8).
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2_scaled(uint32_t pair, uint32_t scale_pair) {
    const uint32_t r = f16x2_to_scaled_bf16x2(e4m3x2_to_f16x2(pair));
    return bf16x2_mul(r, scale_pair);
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t pair) {
    return e4m3x2_to_bf16x2_scaled(pair, 0x77807780u);
}

// Two E4M3 block scales (low byte, high byte) each multiplied by 2^112 and duplicated into
// a BF16x2 pair (`0x7780` is BF16 2^112), exact for all 254 finite E4M3 values.
__device__ __forceinline__ void e4m3x2_scale_pairs(uint32_t bits, uint32_t& lo_pair,
                                                   uint32_t& hi_pair) {
    const uint32_t scaled = f16x2_to_scaled_bf16x2(e4m3x2_to_f16x2(bits));
    const uint32_t lifted = bf16x2_mul(bf16x2_mul(scaled, 0x77807780u), 0x77807780u);
    const uint32_t lo = lifted & 0xffffu;
    const uint32_t hi = lifted >> 16;
    lo_pair = lo | (lo << 16);
    hi_pair = hi | (hi << 16);
}

// Two E2M1 values (low nibble first) widened to float2 or scaled BF16x2 (2^-112 times value).
__device__ __forceinline__ float2 e2m1x2_to_float2(uint32_t byte) {
#if SIPHON_SM89
    __half2_raw h;
    const uint32_t v = e2m1x2_to_f16x2_sm89(byte);
    h.x = uint16_t(v);
    h.y = uint16_t(v >> 16);
    return __half22float2(__half2(h));
#else
    const __half2_raw h = __nv_cvt_fp4x2_to_halfraw2(uint8_t(byte), __NV_E2M1);
    return __half22float2(__half2(h));
#endif
}

__device__ __forceinline__ uint32_t e2m1x2_to_scaled_bf16x2(uint32_t byte) {
#if SIPHON_SM89
    const uint32_t select = ((byte & 0x7u) << 4) | ((byte & 0x70u) << 8);
    uint32_t h;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(h) : "r"(0x3e3c3800u), "r"(0x46444240u), "r"(select));
    return (h >> 3) | ((byte & 0x8u) << 12) | ((byte & 0x80u) << 24);
#else
    const __half2_raw h = __nv_cvt_fp4x2_to_halfraw2(uint8_t(byte), __NV_E2M1);
    return f16x2_to_scaled_bf16x2(uint32_t(h.x) | (uint32_t(h.y) << 16));
#endif
}

// Four-Over-Six NVFP4 quantization helpers.
__device__ __forceinline__ float e4m3_round(float x) {
    const __nv_fp8_e4m3 q(x);
    return float(q);
}

__device__ __forceinline__ void load8_bf16_to_f32(const __nv_bfloat16* p, float* x) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        x[2 * i] = f.x;
        x[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ uint32_t cvt_e2m1x2_val(float lo_in, float hi_in, float& lo_val,
                                                   float& hi_val) {
#if SIPHON_SM89
    auto code = [](float y) -> uint32_t {
        const float a = fabsf(y);
        const uint32_t c = uint32_t(a > 0.25f) + uint32_t(a >= 0.75f) + uint32_t(a > 1.25f) +
                           uint32_t(a >= 1.75f) + uint32_t(a > 2.5f) + uint32_t(a >= 3.5f) +
                           uint32_t(a > 5.f);
        return isnan(y) ? 7u : c | (__float_as_uint(y) >> 31 << 3);
    };
    const uint32_t byte = code(lo_in) | (code(hi_in) << 4);
    const float2 vals = e2m1x2_to_float2(byte);
    lo_val = vals.x;
    hi_val = vals.y;
    return byte;
#else
    uint32_t byte;
    uint32_t halves;
    asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %3, %2; cvt.u32.u8 %0, b; "
        "cvt.rn.f16x2.e2m1x2 %1, b; }"
        : "=r"(byte), "=r"(halves)
        : "f"(lo_in), "f"(hi_in));
    const __half2 h = *reinterpret_cast<const __half2*>(&halves);
    lo_val = __low2float(h);
    hi_val = __high2float(h);
    return byte;
#endif
}

template <bool kL2Error>
__device__ __forceinline__ float fp4_candidate(const float (&x)[16], float scale, float inverse,
                                               float outer, uint2& packed) {
    float error[16];
    uint32_t bytes[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float lv, hv;
        bytes[i] =
            cvt_e2m1x2_val(__fmul_rn(x[2 * i], inverse), __fmul_rn(x[2 * i + 1], inverse), lv, hv);
        const float d0 = __fsub_rn(__fmul_rn(__fmul_rn(lv, scale), outer), x[2 * i]);
        const float d1 = __fsub_rn(__fmul_rn(__fmul_rn(hv, scale), outer), x[2 * i + 1]);
        if constexpr (kL2Error) {
            error[2 * i] = __fmul_rn(d0, d0);
            error[2 * i + 1] = __fmul_rn(d1, d1);
        } else {
            error[2 * i] = fabsf(d0);
            error[2 * i + 1] = fabsf(d1);
        }
    }
    packed.x = bytes[0] | bytes[1] << 8 | bytes[2] << 16 | bytes[3] << 24;
    packed.y = bytes[4] | bytes[5] << 8 | bytes[6] << 16 | bytes[7] << 24;
#pragma unroll
    for (int width = 8; width >= 1; width /= 2) {
#pragma unroll
        for (int i = 0; i < width; ++i) {
            error[i] = __fadd_rn(error[2 * i], error[2 * i + 1]);
        }
    }
    return error[0];
}

template <bool kL2Error>
__device__ __forceinline__ void quantize_block_nvfp4(const __nv_bfloat16* src, float encoder6,
                                                     float encoder4, float decoder,
                                                     float outer_scale, uint8_t* dst_v,
                                                     uint8_t* dst_s) {
    float x[16];
    load8_bf16_to_f32(src, x);
    load8_bf16_to_f32(src + 8, x + 8);
    float block_max = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        block_max = fmaxf(block_max, fabsf(x[i]));
    }
    const float scale6 = e4m3_round(fminf(__fmul_rn(block_max, encoder6), 448.f));
    const float scale4 = e4m3_round(fminf(__fmul_rn(block_max, encoder4), 448.f));
    const float inverse6 = fminf(__fdiv_rn(1.f, __fmul_rn(scale6, decoder)), kFp32Max);
    const float inverse4 = fminf(__fdiv_rn(1.f, __fmul_rn(scale4, decoder)), kFp32Max);
    uint2 packed6, packed4;
    const float error6 = fp4_candidate<kL2Error>(x, scale6, inverse6, outer_scale, packed6);
    const float error4 = fp4_candidate<kL2Error>(x, scale4, inverse4, outer_scale, packed4);
    const bool choose4 = error4 < error6;
    const uint2 packed = choose4 ? packed4 : packed6;
    const __nv_fp8_e4m3 scale(choose4 ? scale4 : scale6);
    *dst_s = scale.__x;
    *reinterpret_cast<uint2*>(dst_v) = packed;
}

template <bool kL2Error>
__device__ __forceinline__ void quantize_row_nvfp4(const __nv_bfloat16* __restrict__ row, int k,
                                                   uint8_t* __restrict__ values,
                                                   uint8_t* __restrict__ scales,
                                                   float* __restrict__ outer) {
    float amax = 0.f;
    for (int b = threadIdx.x % 32; b < k / 16; b += 32) {
        float x[16];
        load8_bf16_to_f32(row + b * 16, x);
        load8_bf16_to_f32(row + b * 16 + 8, x + 8);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            amax = fmaxf(amax, fabsf(x[i]));
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    const float encoder = fminf(__fdiv_rn(1536.f, amax), kFp32Max);
    const float decoder = __fdiv_rn(1.f, encoder);
    const float outer_scale = __fmul_rn(amax, 1.f / 1536.f);
    if (threadIdx.x % 32 == 0) {
        *outer = outer_scale;
    }
    const float encoder6 = __fmul_rn(encoder, 1.f / 6.f);
    const float encoder4 = __fmul_rn(encoder, 0.25f);
    for (int b = threadIdx.x % 32; b < k / 16; b += 32) {
        quantize_block_nvfp4<kL2Error>(row + b * 16, encoder6, encoder4, decoder, outer_scale,
                                       values + b * 8, scales + b);
    }
}

// Ada sm_89 E2M1x8 -> rounded E4M3x8 LUT table & decode helpers (shared by linear_nvfp4
// and expert_matmul for overflow-proof 660 TFLOP/s f16-acc FP8 MMA).
__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t selector) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(selector));
    return d;
}

__device__ __forceinline__ uint32_t e4m3_scale_field(uint32_t byte) {
    return max((byte & 0x7fu) >> 3, 1u);
}

#if SIPHON_SM89
constexpr int kSm89Fp4MaxSpread = 10;
constexpr int kSm89Fp4TableEntries = 16 * (kSm89Fp4MaxSpread + 1);

__device__ __forceinline__ void sm89_fp4_table_entry(uint8_t* entry, int index) {
    const float magnitudes[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const int m = index / (kSm89Fp4MaxSpread + 1);
    const int d = index % (kSm89Fp4MaxSpread + 1);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const float w = magnitudes[v] * float(m) * exp2f(float(-1 - d));
        entry[v] = __nv_fp8_e4m3(w).__x;
    }
}

__device__ __forceinline__ void sm89_decode_e2m1x8(uint32_t x, uint2 entry, uint32_t (&rn)[2]) {
    const uint32_t magnitude = x & 0x77777777u;
    const uint32_t up = x << 4;
    const uint32_t sign0 = prmt_b32(up, x, 0xd9c8u) & 0x80808080u;
    const uint32_t sign1 = prmt_b32(up, x, 0xfbeau) & 0x80808080u;
    rn[0] = prmt_b32(entry.x, entry.y, magnitude) | sign0;
    rn[1] = prmt_b32(entry.x, entry.y, magnitude >> 16) | sign1;
}

__device__ __forceinline__ void sm89_mma_fp8_f16_fma(float (&c)[4], const uint32_t (&a)[4],
                                                     uint32_t b0, uint32_t b1, float s0, float s1) {
    uint32_t h0, h1;
    mma_fp8_m16n8k32_f16_init(h0, h1, a, b0, b1);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    c[0] = __fmaf_rn(f0.x, s0, c[0]);
    c[1] = __fmaf_rn(f0.y, s0, c[1]);
    c[2] = __fmaf_rn(f1.x, s1, c[2]);
    c[3] = __fmaf_rn(f1.y, s1, c[3]);
}
#endif

}  // namespace siphon_quant

// The noise of the exponential race that draws a sampled token (sample.cu), shared with
// the draft's coupled picks (draft.cu), so that the two cannot diverge.
//
// Token i of a row scores x_i / T - ln E_i, with E_i an Exp(1) variable hashed from the
// request's seed, the position the token takes and i. sample_race keeps the best score
// among the filtered tokens. A sampling draft takes the best score over its own logits
// with the same seed and position, so it proposes the target's draw whenever its logits
// are close enough to the target's (docs/engine.md, "Speculative sampling").
// crates/siphon/src/race.rs ports these functions to the host.


namespace race {

// More than the largest -ln E_i can reach: E_i >= 2^-65, so -ln E_i < 45.1.
constexpr float kMaxBoost = 46.0f;

__device__ __forceinline__ unsigned long long mix64(unsigned long long z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// The key of a row's draw: its seed and the position its token takes.
__device__ __forceinline__ unsigned long long draw_key(unsigned seed_lo, unsigned seed_hi,
                                                       unsigned position) {
    const unsigned long long seed = (static_cast<unsigned long long>(seed_hi) << 32) | seed_lo;
    return mix64(seed ^ mix64(position + 0x632be59bd9b4e019ull));
}

// z / 2^64 for z below 2^63, at least 2^-65, from two 32-bit conversions: 64-bit ones run
// at the FP64 rate on this GPU.
__device__ __forceinline__ float unit(unsigned long long z) {
    const float v = static_cast<float>(static_cast<unsigned>(z >> 32)) * 0x1p-32f +
                    static_cast<float>(static_cast<unsigned>(z)) * 0x1p-64f;
    return fmaxf(v, 0x1p-65f);
}

// -ln E_i for an Exp(1) variable E_i. 64 bits split into a uniform v below 1/2 or its
// complement, so that both small v (small E) and v near 1 keep 24 significant bits.
__device__ __forceinline__ float race_boost(unsigned long long key, int i) {
    const unsigned long long z = mix64(key + (static_cast<unsigned long long>(i) + 1) * 0x9e3779b97f4a7c15ull);
    float e;
    if ((z >> 63) == 0) {
        e = -log1pf(-unit(z));
    } else {
        e = -logf(unit(~z));
    }
    return -logf(e);
}

// Independent RNG domain-separation salts for beta-relaxed / maximal-coupling rejection
// sampling (sample.cu): primary acceptance uniform, secondary tree-branch acceptance
// uniform, and residual resampling race.
constexpr unsigned long long kAcceptSalt = 0x517cc1b727220a95ull;
constexpr unsigned long long kAccept2Salt = 0x2545f4914f6cdd1dull;
constexpr unsigned long long kResidSalt = 0x94d049bb133111ebull;

// A request's sampling as the draft reads it, RACE_WORDS (= 8) in ops/draft.rs:
// temperature 0 drafts greedily. DFlash 2's 16-candidate selector applies the target's
// filters (top_k, top_p, min_p) and draft temperature scale `temp_scale` (default 0.85)
// in registers before the coupled Gumbel-Max race, preserving exact target losslessness.
struct DraftRace {
    float temperature;
    unsigned seed_lo;
    unsigned seed_hi;
    int top_k;
    float top_p;
    float min_p;
    float temp_scale;
    unsigned pad;
};

}  // namespace race

namespace siphon_qwen4 {

using siphon_dsl::pdl_trigger;
using siphon_dsl::pdl_wait;

using siphon_quant::e2m1x2_to_float2;
using siphon_quant::e4m3x2_to_float2;

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16_rn(v); }

__device__ __forceinline__ float bf16_lo(uint32_t pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t pair) { return __uint_as_float(pair & 0xffff0000u); }

__device__ __forceinline__ float round_bf16_f32(float x) {
    return bf16_to_f32(f32_to_bf16(x));
}

__device__ __forceinline__ uint32_t pack_bf16x2_f32(float lo, float hi) {
    const uint16_t a = __bfloat16_as_ushort(f32_to_bf16(lo));
    const uint16_t b = __bfloat16_as_ushort(f32_to_bf16(hi));
    return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ void unpack_bf16x8_f32(uint4 packed, float (&v)[8]) {
    v[0] = bf16_lo(packed.x);
    v[1] = bf16_hi(packed.x);
    v[2] = bf16_lo(packed.y);
    v[3] = bf16_hi(packed.y);
    v[4] = bf16_lo(packed.z);
    v[5] = bf16_hi(packed.z);
    v[6] = bf16_lo(packed.w);
    v[7] = bf16_hi(packed.w);
}

__device__ __forceinline__ uint4 pack_bf16x8_f32(const float (&v)[8]) {
    return make_uint4(pack_bf16x2_f32(v[0], v[1]), pack_bf16x2_f32(v[2], v[3]),
                      pack_bf16x2_f32(v[4], v[5]), pack_bf16x2_f32(v[6], v[7]));
}

__device__ __forceinline__ float sigmoidf_fast(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x * sigmoidf_fast(x); }
__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float e4m3_to_f32(uint8_t bits) {
    return siphon_quant::e4m3_to_f32(bits);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_sum_u32(uint32_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ double block_sum_1024_f64(double v, double* smem) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    v = warp_sum_f64(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        double tot = smem[lane];
        tot = warp_sum_f64(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    const double res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ uint32_t block_sum_1024_u32(uint32_t v, uint32_t* smem) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    v = warp_sum_u32(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        uint32_t tot = smem[lane];
        tot = warp_sum_u32(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    const uint32_t res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float dot8_bf16_u4(uint4 a, uint4 b, float acc) {
    acc = fmaf(bf16_lo(a.x), bf16_lo(b.x), acc);
    acc = fmaf(bf16_hi(a.x), bf16_hi(b.x), acc);
    acc = fmaf(bf16_lo(a.y), bf16_lo(b.y), acc);
    acc = fmaf(bf16_hi(a.y), bf16_hi(b.y), acc);
    acc = fmaf(bf16_lo(a.z), bf16_lo(b.z), acc);
    acc = fmaf(bf16_hi(a.z), bf16_hi(b.z), acc);
    acc = fmaf(bf16_lo(a.w), bf16_lo(b.w), acc);
    acc = fmaf(bf16_hi(a.w), bf16_hi(b.w), acc);
    return acc;
}

__device__ __forceinline__ void cp_async16_cg_w(void* dst, const void* src, uint64_t pol) {
#if SIPHON_SM89
    siphon_ptx::cp_async16_cg_evict(dst, src, pol);
#else
    (void)pol;
    siphon_ptx::cp_async16_cg(dst, src);
#endif
}

__device__ __forceinline__ uint4 load_weight_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 load_weight_u4_evict(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint4 load_kv_u4_evict_256b(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile(
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint4 load_kv_u4_evict(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint2 load_kv_u2_evict(const void* p, uint64_t pol) {
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(pol));
    return v;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t f32_to_e2m1_code(float y) {
    const float a = fabsf(y);
    const uint32_t c = uint32_t(a > 0.25f) + uint32_t(a >= 0.75f) + uint32_t(a > 1.25f) +
                       uint32_t(a >= 1.75f) + uint32_t(a > 2.5f) + uint32_t(a >= 3.5f) +
                       uint32_t(a > 5.0f);
    return isnan(y) ? 7u : (c | ((__float_as_uint(y) >> 31) << 3));
}

__device__ __forceinline__ uint8_t pack_e2m1x2_f32(float lo, float hi) {
#if SIPHON_SM89
    return static_cast<uint8_t>(f32_to_e2m1_code(lo) | (f32_to_e2m1_code(hi) << 4));
#else
    uint32_t b;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(b)
        : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(b);
#endif
}

__device__ __forceinline__ uint2 e2m1x8_to_e4m3x8(uint32_t w) {
    // Bit-exact E2M1x8 -> E4M3x8 using 4 PRMT instructions (0 branches, 0 memory):
    // magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} -> E4M3 {0x00,0x30,0x38,0x3c,0x40,0x44,0x48,0x4c}.
    using siphon_quant::prmt_b32;
    const uint32_t mag = w & 0x77777777u;
    const uint32_t up = w << 4;
    const uint32_t sign0 = prmt_b32(up, w, 0x5140u) & 0x80808080u;
    const uint32_t sign1 = prmt_b32(up, w, 0x7362u) & 0x80808080u;
    const uint32_t e0 = prmt_b32(0x3c383000u, 0x4c484440u, mag) | sign0;
    const uint32_t e1 = prmt_b32(0x3c383000u, 0x4c484440u, mag >> 16) | sign1;
    return make_uint2(e0, e1);
}

__device__ __forceinline__ uint4 e2m1x16_to_e4m3x16(uint2 w) {
    const uint2 lo = e2m1x8_to_e4m3x8(w.x);
    const uint2 hi = e2m1x8_to_e4m3x8(w.y);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint2 load_weight_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 load_weight_u2_evict(const void* p, uint64_t pol) {
    uint2 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y)
        : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint16_t ld_global_cs_u16(const void* p) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_global_cs_u16(void* p, uint16_t v) {
    asm volatile("st.global.cs.u16 [%0], %1;" ::"l"(p), "h"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_global_cs_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_global_cs_u32(void* p, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// Per-head FP8 E4M3 GDN recurrent state layout (`128x128` uint8 data + `128` FP32 v-col scales).
constexpr uint64_t kGdnFp8HeadBytes = 128ull * 128ull + 128ull * sizeof(float);  // 16,896 B

// Guard against subnormal scales where `1.0f / sc` would overflow to `+inf` and poison zeros to NaN.
__device__ __forceinline__ float gdn_fp8_col_scale(float col_max) {
    return (col_max > 1e-30f) ? (col_max * (1.0f / 448.0f)) : 0.0f;
}

__device__ __forceinline__ uint16_t pack_e4m3x2_f32(float a, float b) {
    return static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float2 unpack_e4m3x2_scaled(uint16_t raw, float s0, float s1) {
    const float2 v = e4m3x2_to_float2(raw);
    return make_float2(v.x * s0, v.y * s1);
}

__device__ __forceinline__ uint32_t pack_e4m3x4_f32(float a, float b, float c, float d) {
    const uint32_t lo = pack_e4m3x2_f32(a, b);
    const uint32_t hi = pack_e4m3x2_f32(c, d);
    return lo | (hi << 16);
}

__device__ __forceinline__ float4 unpack_e4m3x4_scaled(uint32_t raw, float4 sc) {
    const float2 lo = e4m3x2_to_float2(raw & 0xffffu);
    const float2 hi = e4m3x2_to_float2(raw >> 16);
    return make_float4(lo.x * sc.x, lo.y * sc.y, hi.x * sc.z, hi.y * sc.w);
}

__device__ __forceinline__ uint2 ld_global_cs_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_global_cs_u2(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}

template <bool kBf16>
__device__ __forceinline__ float unpack_state1(uint16_t raw) {
    if constexpr (kBf16) {
        return bf16_to_f32(__ushort_as_bfloat16(raw));
    } else {
        return __half2float(__ushort_as_half(raw));
    }
}

template <bool kBf16>
__device__ __forceinline__ float round_state1(float v) {
    if constexpr (kBf16) {
        return bf16_to_f32(f32_to_bf16(v));
    } else {
        return __half2float(__float2half_rn(v));
    }
}

template <bool kBf16>
__device__ __forceinline__ float2 unpack_state2(uint32_t raw) {
    if constexpr (kBf16) {
        return make_float2(bf16_lo(raw), bf16_hi(raw));
    } else {
        return __half22float2(*reinterpret_cast<const __half2*>(&raw));
    }
}

template <bool kBf16>
__device__ __forceinline__ uint32_t pack_state2(float a, float b) {
    if constexpr (kBf16) {
        return pack_bf16x2_f32(a, b);
    } else {
        const __half2 h = __float22half2_rn(make_float2(a, b));
        return *reinterpret_cast<const uint32_t*>(&h);
    }
}

__device__ __forceinline__ float dot16_e4m3_bf16(const uint32_t* xp, uint4 wv) {
    float acc = 0.0f;
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = e4m3x2_to_float2(words[j] & 0xffffu);
        const float2 f1 = e4m3x2_to_float2(words[j] >> 16);
        acc = fmaf(bf16_lo(xp[j * 2]), f0.x, acc);
        acc = fmaf(bf16_hi(xp[j * 2]), f0.y, acc);
        acc = fmaf(bf16_lo(xp[j * 2 + 1]), f1.x, acc);
        acc = fmaf(bf16_hi(xp[j * 2 + 1]), f1.y, acc);
    }
    return acc;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = lane < 8 ? smem[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ int mrope_pair_pos(int i, int pt, int ph, int pw) {
    // Qwen 4 interleaved 3D M-RoPE (`mrope_section = [11, 11, 10]`, rotary_dim = 64 -> 32 pairs):
    //   H: i % 3 == 1             (11 pairs: 1, 4, ..., 31)
    //   W: i % 3 == 2 && i < 30   (10 pairs: 2, 5, ..., 29)
    //   T: otherwise              (11 pairs: 0, 3, ..., 30)
    const int rem = i % 3;
    if (rem == 1) return ph;
    if (rem == 2 && i < 30) return pw;
    return pt;
}

__device__ __forceinline__ void apply_partial_rope_64(float* x_rot, int pos, float rope_theta) {
    // Rotates indices [0..64): pair (i, i + 32) for i in 0..32 with inv_freq = theta^(-2i/64).
    // Uses F64 angle + sincos to preserve exact phase up to 1M+ token positions.
    const int i = threadIdx.x;
    if (i < 32) {
        const double inv_freq =
            pow(static_cast<double>(rope_theta), -static_cast<double>(2 * i) / 64.0);
        double sd, cd;
        sincos(static_cast<double>(pos) * inv_freq, &sd, &cd);
        const float s = static_cast<float>(sd);
        const float c = static_cast<float>(cd);
        const float x0 = x_rot[i];
        const float x1 = x_rot[i + 32];
        x_rot[i] = fmaf(x0, c, -x1 * s);
        x_rot[i + 32] = fmaf(x1, c, x0 * s);
    }
}

__device__ __forceinline__ void apply_partial_mrope_64(float* x_rot, int pt, int ph, int pw,
                                                       float rope_theta) {
    const int i = threadIdx.x;
    if (i < 32) {
        const double inv_freq =
            pow(static_cast<double>(rope_theta), -static_cast<double>(2 * i) / 64.0);
        const int p = mrope_pair_pos(i, pt, ph, pw);
        double sd, cd;
        sincos(static_cast<double>(p) * inv_freq, &sd, &cd);
        const float s = static_cast<float>(sd);
        const float c = static_cast<float>(cd);
        const float x0 = x_rot[i];
        const float x1 = x_rot[i + 32];
        x_rot[i] = fmaf(x0, c, -x1 * s);
        x_rot[i + 32] = fmaf(x1, c, x0 * s);
    }
}


__device__ __forceinline__ uint4 e2m1x8_to_bf16x8(uint32_t w) {
    // Bit-exact E2M1x8 -> BF16x8 (top 16 bits of IEEE-754 F32) using full-rate INT32 PRMT/LOP3
    // with ZERO slow F2F.F32.F16 conversion instructions on both Ada (sm_89) and Blackwell.
    // Magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} -> BF16 hi bytes {00,3f,3f,3f,40,40,40,40}
    // and lo bytes {00,00,80,c0,00,40,80,c0}.
    using siphon_quant::prmt_b32;
    const uint32_t mag = w & 0x77777777u;
    const uint32_t up = w << 4;
    const uint32_t sign0 = prmt_b32(up, w, 0xd9c8u) & 0x80808080u;
    const uint32_t sign1 = prmt_b32(up, w, 0xfbeau) & 0x80808080u;
    const uint32_t hi0 = prmt_b32(0x3f3f3f00u, 0x40404040u, mag) | sign0;
    const uint32_t lo0 = prmt_b32(0xc0800000u, 0xc0804000u, mag);
    const uint32_t hi1 = prmt_b32(0x3f3f3f00u, 0x40404040u, mag >> 16) | sign1;
    const uint32_t lo1 = prmt_b32(0xc0800000u, 0xc0804000u, mag >> 16);
    return make_uint4(prmt_b32(lo0, hi0, 0x5140u), prmt_b32(lo0, hi0, 0x7362u),
                      prmt_b32(lo1, hi1, 0x5140u), prmt_b32(lo1, hi1, 0x7362u));
}

__device__ __forceinline__ void e4m3x2_bf16_pairs(uint32_t bits, uint32_t& lo_pair,
                                                  uint32_t& hi_pair) {
    const uint32_t pair = siphon_quant::e4m3x2_to_bf16x2(bits);
    const uint32_t lo = pair & 0xffffu;
    const uint32_t hi = pair >> 16;
    lo_pair = lo | (lo << 16);
    hi_pair = hi | (hi << 16);
}

#if SIPHON_SM89
__device__ __forceinline__ uint4 e2m1x8_to_bf16x8_sm89(uint32_t w) {
    return e2m1x8_to_bf16x8(w);
}
#endif

__device__ __forceinline__ float dot16_e2m1_bf16(const uint32_t* x_bf16x2, const uint32_t w0,
                                                 const uint32_t w1) {
    // 16 values = 8 packed E2M1 bytes (w0, w1) dotted with 16 BF16 values (2 x LDS.128 uint4)
    // using 4-way ILP accumulators (4x shorter FMA latency chain vs single serial chain).
    const uint4 x0 = reinterpret_cast<const uint4*>(x_bf16x2)[0];
    const uint4 x1 = reinterpret_cast<const uint4*>(x_bf16x2)[1];
#if SIPHON_SM89
    const uint4 bw0 = e2m1x8_to_bf16x8_sm89(w0);
    float a0 = fmaf(bf16_lo(x0.x), bf16_lo(bw0.x), 0.0f);
    float a1 = fmaf(bf16_hi(x0.x), bf16_hi(bw0.x), 0.0f);
    float a2 = fmaf(bf16_lo(x0.y), bf16_lo(bw0.y), 0.0f);
    float a3 = fmaf(bf16_hi(x0.y), bf16_hi(bw0.y), 0.0f);
    a0 = fmaf(bf16_lo(x0.z), bf16_lo(bw0.z), a0);
    a1 = fmaf(bf16_hi(x0.z), bf16_hi(bw0.z), a1);
    a2 = fmaf(bf16_lo(x0.w), bf16_lo(bw0.w), a2);
    a3 = fmaf(bf16_hi(x0.w), bf16_hi(bw0.w), a3);

    const uint4 bw1 = e2m1x8_to_bf16x8_sm89(w1);
    a0 = fmaf(bf16_lo(x1.x), bf16_lo(bw1.x), a0);
    a1 = fmaf(bf16_hi(x1.x), bf16_hi(bw1.x), a1);
    a2 = fmaf(bf16_lo(x1.y), bf16_lo(bw1.y), a2);
    a3 = fmaf(bf16_hi(x1.y), bf16_hi(bw1.y), a3);
    a0 = fmaf(bf16_lo(x1.z), bf16_lo(bw1.z), a0);
    a1 = fmaf(bf16_hi(x1.z), bf16_hi(bw1.z), a1);
    a2 = fmaf(bf16_lo(x1.w), bf16_lo(bw1.w), a2);
    a3 = fmaf(bf16_hi(x1.w), bf16_hi(bw1.w), a3);
    return (a0 + a1) + (a2 + a3);
#else
    const float2 w00 = e2m1x2_to_float2(w0 & 0xffu);
    const float2 w01 = e2m1x2_to_float2((w0 >> 8) & 0xffu);
    const float2 w02 = e2m1x2_to_float2((w0 >> 16) & 0xffu);
    const float2 w03 = e2m1x2_to_float2(w0 >> 24);
    const float2 w10 = e2m1x2_to_float2(w1 & 0xffu);
    const float2 w11 = e2m1x2_to_float2((w1 >> 8) & 0xffu);
    const float2 w12 = e2m1x2_to_float2((w1 >> 16) & 0xffu);
    const float2 w13 = e2m1x2_to_float2(w1 >> 24);

    float a0 = fmaf(bf16_lo(x0.x), w00.x, 0.0f);
    float a1 = fmaf(bf16_hi(x0.x), w00.y, 0.0f);
    float a2 = fmaf(bf16_lo(x0.y), w01.x, 0.0f);
    float a3 = fmaf(bf16_hi(x0.y), w01.y, 0.0f);
    a0 = fmaf(bf16_lo(x0.z), w02.x, a0);
    a1 = fmaf(bf16_hi(x0.z), w02.y, a1);
    a2 = fmaf(bf16_lo(x0.w), w03.x, a2);
    a3 = fmaf(bf16_hi(x0.w), w03.y, a3);
    a0 = fmaf(bf16_lo(x1.x), w10.x, a0);
    a1 = fmaf(bf16_hi(x1.x), w10.y, a1);
    a2 = fmaf(bf16_lo(x1.y), w11.x, a2);
    a3 = fmaf(bf16_hi(x1.y), w11.y, a3);
    a0 = fmaf(bf16_lo(x1.z), w12.x, a0);
    a1 = fmaf(bf16_hi(x1.z), w12.y, a1);
    a2 = fmaf(bf16_lo(x1.w), w13.x, a2);
    a3 = fmaf(bf16_hi(x1.w), w13.y, a3);
    return (a0 + a1) + (a2 + a3);
#endif
}

__device__ __forceinline__ void mma_fp8_f16_init_sm89(uint32_t& h0, uint32_t& h1,
                                                      const uint32_t (&a)[4], uint32_t b0,
                                                      uint32_t b1) {
    siphon_quant::mma_fp8_m16n8k32_f16_init(h0, h1, a, b0, b1);
}

__device__ __forceinline__ void mma_fp8_f16_acc_sm89(uint32_t& h0, uint32_t& h1,
                                                     const uint32_t (&a)[4], uint32_t b0,
                                                     uint32_t b1) {
    siphon_quant::mma_fp8_m16n8k32_f16_acc(h0, h1, a, b0, b1);
}

__device__ __forceinline__ void mma_f16_m16n8k16_init_sm89(uint32_t& h0, uint32_t& h1, uint32_t a0,
                                                           uint32_t a1, uint32_t a2, uint32_t a3,
                                                           uint32_t b0, uint32_t b1) {
    const uint32_t zero = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, "
        "{%2, %3, %4, %5}, {%6, %7}, {%8, %8};"
        : "=r"(h0), "=r"(h1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(zero));
}

__device__ __forceinline__ void mma_f16_m16n8k16_acc_sm89(uint32_t& h0, uint32_t& h1, uint32_t a0,
                                                          uint32_t a1, uint32_t a2, uint32_t a3,
                                                          uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, "
        "{%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(h0), "+r"(h1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_scaled_sm89(uint32_t pair16, __half2 scale_h2) {
    const uint32_t u = siphon_quant::e4m3x2_to_f16x2(pair16);
    const __half2 prod = __hmul2(*reinterpret_cast<const __half2*>(&u), scale_h2);
    return *reinterpret_cast<const uint32_t*>(&prod);
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_scaled_sm89(uint32_t pair, float scale) {
    const __half2 h = __floats2half2_rn(bf16_lo(pair) * scale, bf16_hi(pair) * scale);
    return *reinterpret_cast<const uint32_t*>(&h);
}

}  // namespace siphon_qwen4
