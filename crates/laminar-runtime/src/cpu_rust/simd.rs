//! SIMD hot-loop primitives (ARM64 NEON / x86-64 AVX-512 & AVX2+FMA / safe scalar).

use super::{E2M1_LUT, FP8_E4M3_LUT, UE8M0_LUT, read_bf16};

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

#[inline]
pub(super) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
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
pub(super) fn dot_bf16_f32(a_bf16: &[u8], b_f32: &[f32]) -> f32 {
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
pub(super) fn sum_sq_bf16(x_bf16: &[u8], n: usize) -> f32 {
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
pub(super) fn dot_f32_nvfp4_row(x_f32: &[f32], w_u8: &[u8], sc_u8: &[u8]) -> f32 {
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
pub(super) fn dot_f32_mxfp4_row(x_f32: &[f32], w_u8: &[u8], sc_u8: &[u8]) -> f32 {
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
pub(super) fn axpy_f32_bf16(acc: &mut [f32], weight: f32, v_bf16: &[u8]) {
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
pub(super) fn axpy_f32_nvfp4(acc: &mut [f32], weight: f32, v_u8: &[u8], v_sc: &[u8]) {
    #[cfg(all(target_arch = "aarch64", not(any(miri, kani))))]
    {
        axpy_f32_nvfp4_neon(acc, weight, v_u8, v_sc);
    }
    #[cfg(any(miri, kani, not(target_arch = "aarch64")))]
    {
        axpy_f32_nvfp4_scalar(acc, weight, v_u8, v_sc);
    }
}
