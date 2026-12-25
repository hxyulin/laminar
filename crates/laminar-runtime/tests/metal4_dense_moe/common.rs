//! Shared test helpers, deterministic PRNG, and ABI parameter structs for Metal 4 dense/MoE tests.

use laminar_runtime::{MetalBuffer, MetalRuntime};

pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) const fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub(crate) fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    pub(crate) fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

#[inline]
pub(crate) fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

#[inline]
pub(crate) fn bf16_bits_to_f64(b: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(b) << 16))
}

pub(crate) fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    // SAFETY: `T` is a plain `#[repr(C)]` `Copy` POD struct.
    unsafe { std::slice::from_raw_parts(std::ptr::from_ref::<T>(val).cast::<u8>(), size_of::<T>()) }
}

pub(crate) fn upload_slice<T: Copy>(rt: &MetalRuntime, data: &[T]) -> MetalBuffer {
    let byte_len = std::mem::size_of_val(data);
    let mut buf = rt.alloc_buffer(byte_len.max(4)).expect("alloc_buffer");
    if byte_len > 0 {
        // SAFETY: `T` is plain `Copy` numeric data.
        let src = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) };
        buf.as_bytes_mut()[..byte_len].copy_from_slice(src);
    }
    buf
}

pub(crate) fn read_bf16_f64(buf: &MetalBuffer, len: usize) -> Vec<f64> {
    let raw = buf.as_bytes();
    (0..len)
        .map(|i| bf16_bits_to_f64(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])))
        .collect()
}

pub(crate) fn read_f32(buf: &MetalBuffer, len: usize) -> Vec<f32> {
    let raw = &buf.as_bytes()[..len * 4];
    raw.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

pub(crate) fn read_u32(buf: &MetalBuffer, len: usize) -> Vec<u32> {
    let raw = &buf.as_bytes()[..len * 4];
    raw.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

pub(crate) fn assert_bf16_close(
    label: &str,
    got: &[f64],
    expected: &[f64],
    rel_tol: f64,
    abs_tol: f64,
) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: non-finite output {g}");
        let err = (g - e).abs();
        let rel = err / e.abs().max(1e-6);
        max_abs = max_abs.max(err);
        max_rel = max_rel.max(rel);
        assert!(
            err <= abs_tol.max(rel_tol * e.abs()),
            "{label}[{i}]: got={g} expected={e} abs_err={err:.4e} rel_err={rel:.4e}"
        );
    }
    eprintln!("  PASS {label}: max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GemmDims {
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct BmmDims {
    pub(crate) m: u32,
    pub(crate) h: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) sx: u32,
    pub(crate) sy: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MoeGuDims {
    pub(crate) nt: u32,
    pub(crate) tk: u32,
    pub(crate) hd: u32,
    pub(crate) id: u32,
    pub(crate) ne: u32,
    pub(crate) lim: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MoeDnDims {
    pub(crate) nt: u32,
    pub(crate) tk: u32,
    pub(crate) hd: u32,
    pub(crate) id: u32,
    pub(crate) ne: u32,
}
