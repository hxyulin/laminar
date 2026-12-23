//! Live Apple Silicon Metal 4 (`MTLLanguageVersion4_0`, `mpp::tensor_ops::matmul2d`) compile
//! and FP64 oracle parity tests for all canonical Metal 4 fast-path kernels emitted by
//! `laminar-core`.

use laminar_core::dsl::{
    CANONICAL_CORE_KERNEL_NAMES, CANONICAL_METAL4_AUX_KERNEL_NAMES, CANONICAL_METAL4_KERNEL_NAMES,
    CanonicalBundleSpec, LaminarBf16GemmScaleM4Params, LaminarFp8GateUp2rH4Params,
    LaminarFp8GateUpM4Params, LaminarFp8Gemm4rH4Params, LaminarFp8Gemm4rH4RopeParams,
    LaminarFp8GemmM4Params, LaminarFwht256Params, LaminarGroupedFp8M4Params,
    LaminarGroupedFp84rH4Params, LaminarInt8RowwiseAddBaseParams, LaminarInt8RowwiseM4Params,
    LaminarMhcPostPreRmsParams, LaminarMhcProjM4Params, LaminarSparseKvAttnNvfp4M4Params,
    LaminarT16GatherSortedParams, LaminarT16PrefillGuParams, LaminarT16PrefillW2Params,
    LaminarT16SlotCombineParams, LaminarT16VerifyGuParams, LaminarT16VerifyW2Params,
    LaminarWkvNormRopeSwaNvfp4Params, T16_GAUSS_INV_RMS_F64, T16_GAUSS_S12_FLAG, T16_INV_RMS_F64,
    T16_SCALE_UE4M4_FLAG, build_t12_metal_pair_lut_32k_raw_bytes, build_t12_metal_pair_lut_bytes,
    build_t12_metal_pair_lut_i8_bytes, build_t16_metal_lut_bytes, build_t16_metal_lut_bytes_gauss,
    build_t16_metal_pair_lut_8k_raw_bytes, build_t16_metal_pair_lut_8k_raw_bytes_gauss,
    build_t16_metal_pair_lut_bytes, e4m3_to_f32_alu, emit_canonical_decoder_metal_source,
    emit_canonical_metal4_fast_paths_source, t16_decode_i8, t16_f32_to_ue4m4, t16_gauss_decode_i8,
    t16_ue4m4_to_f16_bits, t16_ue4m4_to_f32,
};
use laminar_runtime::{KernelCache, MetalBuffer, MetalLanguageVersion, MetalRuntime};

struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

#[inline]
fn bf16_bits_to_f64(b: u16) -> f64 {
    f64::from(bf16_bits_to_f32(b))
}

#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    // Simple exact-enough encoder for bounded test scales (|v| in [0.01, 4.0]).
    if v == 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF).cast_signed() - 127 + 15;
    let mant = (bits & 0x007F_FFFF) >> 13;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        let exp_u16 = u16::try_from(exp).expect("exp in 1..31");
        sign | (exp_u16 << 10) | (mant as u16)
    }
}

#[inline]
fn f16_bits_to_f64(h: u16) -> f64 {
    let sign = if (h & 0x8000) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = i32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);
    if exp == 0 {
        sign * f64::from(mant) * 2.0f64.powi(-24)
    } else {
        sign * (1.0 + f64::from(mant) / 1024.0) * 2.0f64.powi(exp - 15)
    }
}

#[inline]
fn ue8m0_to_f64(bits: u8) -> f64 {
    let u = if bits == 0 {
        0x0040_0000u32
    } else {
        u32::from(bits) << 23
    };
    f64::from(f32::from_bits(u))
}

#[inline]
fn e2m1_nib_to_f64(nib: u8) -> f64 {
    const LUT: [f64; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nib & 0x0F) as usize]
}

fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    // SAFETY: `T` is a plain `#[repr(C)]` `Copy` ABI struct with no padding hazards.
    unsafe { std::slice::from_raw_parts(std::ptr::from_ref::<T>(val).cast::<u8>(), size_of::<T>()) }
}

fn upload_slice<T: Copy>(rt: &MetalRuntime, data: &[T]) -> MetalBuffer {
    let byte_len = std::mem::size_of_val(data);
    let mut buf = rt.alloc_buffer(byte_len.max(4)).expect("alloc_buffer");
    if byte_len > 0 {
        // SAFETY: `T` is plain `Copy` numeric data.
        let src = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) };
        buf.as_bytes_mut()[..byte_len].copy_from_slice(src);
    }
    buf
}

fn read_bf16_as_f64(buf: &MetalBuffer, len: usize) -> Vec<f64> {
    let bytes = buf.as_bytes();
    (0..len)
        .map(|i| {
            let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
            bf16_bits_to_f64(bits)
        })
        .collect()
}

fn read_f16_as_f64(buf: &MetalBuffer, len: usize) -> Vec<f64> {
    let bytes = buf.as_bytes();
    (0..len)
        .map(|i| {
            let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
            f16_bits_to_f64(bits)
        })
        .collect()
}

fn fwht256_in_place_f64(v: &mut [f64; 256]) {
    let mut step = 1usize;
    while step < 256 {
        let mut base = 0usize;
        while base < 256 {
            for i in 0..step {
                let a = v[base + i];
                let b = v[base + i + step];
                v[base + i] = a + b;
                v[base + i + step] = a - b;
            }
            base += step * 2;
        }
        step *= 2;
    }
    for x in v.iter_mut() {
        *x *= 0.0625;
    }
}

fn build_rope_tables(max_pos: usize, rope_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let half = rope_dim / 2;
    let mut cos_tbl = vec![0.0f32; max_pos * half];
    let mut sin_tbl = vec![0.0f32; max_pos * half];
    for pos in 0..max_pos {
        for p in 0..half {
            let inv_freq = 10_000.0f64.powf(-2.0 * (p as f64) / (rope_dim as f64));
            let theta = (pos as f64) * inv_freq;
            cos_tbl[pos * half + p] = theta.cos() as f32;
            sin_tbl[pos * half + p] = theta.sin() as f32;
        }
    }
    (cos_tbl, sin_tbl)
}

fn read_f32_as_f64(buf: &MetalBuffer, len: usize) -> Vec<f64> {
    let bytes = buf.as_bytes();
    (0..len)
        .map(|i| {
            let v = f32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ]);
            f64::from(v)
        })
        .collect()
}

fn assert_fp64_parity(label: &str, got: &[f64], expected: &[f64], max_abs: f64, max_rel: f64) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    let mut worst_abs = 0.0f64;
    let mut worst_rel = 0.0f64;
    let mut worst_idx = 0usize;
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(g.is_finite(), "{label}: non-finite output at [{i}]: {g}");
        let abs = (g - e).abs();
        let rel = abs / e.abs().max(1e-6);
        assert!(
            !(abs > max_abs && rel > max_rel),
            "{label}: parity failure at [{i}]: got={g:.6}, expected={e:.6}, abs={abs:.6}, rel={rel:.6} (limits abs={max_abs}, rel={max_rel})"
        );
        if abs > worst_abs {
            worst_abs = abs;
            worst_rel = rel;
            worst_idx = i;
        }
    }
    let _ = (worst_abs, worst_rel, worst_idx);
}

fn init_metal4_runtime() -> Option<(tempfile::TempDir, MetalRuntime)> {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path()).expect("KernelCache::new");
    if !MetalRuntime::is_available(&cache) {
        eprintln!("skipping live Metal 4 test (no Metal GPU)");
        return None;
    }
    let rt = MetalRuntime::new(&cache).expect("MetalRuntime::new");
    if !rt.supports_metal4_mpp() {
        eprintln!(
            "skipping live Metal 4 test (`{}` does not support MTLLanguageVersion4_0 + __HAVE_TENSOR__)",
            rt.device_name()
        );
        return None;
    }
    Some((dir, rt))
}

#[test]
fn test_live_metal4_canonical_bundle_compiles_m4_and_msl31_fallback() {
    let Some((_dir, rt)) = init_metal4_runtime() else {
        return;
    };

    let spec = CanonicalBundleSpec::full();
    let full_msl = emit_canonical_decoder_metal_source(&spec)
        .expect("emit_canonical_decoder_metal_source(full)");
    let standalone_msl = emit_canonical_metal4_fast_paths_source(&spec)
        .expect("emit_canonical_metal4_fast_paths_source(full)");

    // 1. Compile full canonical bundle under Metal 4.0 and instantiate ALL core + Metal 4 + aux pipelines.
    let lib_m4 = rt
        .compile_library_with_version(&full_msl, MetalLanguageVersion::Auto)
        .expect("compile full canonical Metal 4 library");
    for &name in CANONICAL_CORE_KERNEL_NAMES {
        rt.library_pipeline(&lib_m4, name)
            .unwrap_or_else(|e| panic!("core Metal pipeline `{name}` failed: {e}"));
    }
    for &name in CANONICAL_METAL4_KERNEL_NAMES {
        let pipe = rt
            .library_pipeline(&lib_m4, name)
            .unwrap_or_else(|e| panic!("Metal 4 pipeline `{name}` failed: {e}"));
        let min_tg = if name.contains("sparse_kv_attn") {
            256
        } else {
            128
        };
        assert!(
            pipe.stats().max_total_threads_per_threadgroup >= min_tg,
            "Metal 4 pipeline `{name}` max_tg={} < required {min_tg}",
            pipe.stats().max_total_threads_per_threadgroup
        );
    }
    for &name in CANONICAL_METAL4_AUX_KERNEL_NAMES {
        rt.library_pipeline(&lib_m4, name)
            .unwrap_or_else(|e| panic!("Metal aux pipeline `{name}` failed: {e}"));
    }

    // 2. Compile full canonical bundle under forced MSL 3.1 fallback (0 errors, aux pipelines intact).
    let lib_msl31 = rt
        .compile_library_with_version(&full_msl, MetalLanguageVersion::Msl31)
        .expect("compile full canonical MSL 3.1 fallback library");
    for &name in CANONICAL_METAL4_AUX_KERNEL_NAMES {
        rt.library_pipeline(&lib_msl31, name)
            .unwrap_or_else(|e| panic!("MSL 3.1 aux pipeline `{name}` failed: {e}"));
    }

    // 3. Standalone Metal 4 fast-paths bundle compiles cleanly under both Auto and Msl31.
    let lib_standalone = rt
        .compile_library_with_version(&standalone_msl, MetalLanguageVersion::Auto)
        .expect("compile standalone Metal 4 fast-paths library");
    for &name in CANONICAL_METAL4_KERNEL_NAMES {
        rt.library_pipeline(&lib_standalone, name)
            .unwrap_or_else(|e| panic!("standalone Metal 4 pipeline `{name}` failed: {e}"));
    }
    rt.compile_library_with_version(&standalone_msl, MetalLanguageVersion::Msl31)
        .expect("compile standalone MSL 3.1 fallback");
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::many_single_char_names,
    reason = "Exercises all 6 linear/GEMM/mHC Metal 4 fast paths against independent FP64 oracles."
)]
fn test_live_metal4_fp8_int8_bf16_mhc_fp64_parity() {
    let Some((_dir, rt)) = init_metal4_runtime() else {
        return;
    };
    let spec = CanonicalBundleSpec::full();
    let msl = emit_canonical_metal4_fast_paths_source(&spec).expect("emit standalone Metal 4");
    let lib = rt
        .compile_library_with_version(&msl, MetalLanguageVersion::Auto)
        .expect("compile Metal 4 library");

    let mut rng = Rng::new(0x4D34_4650_3800_0001);

    // -----------------------------------------------------------------------
    // 1. FP8 B32 UE8M0 GEMM (64x32x64 + 128x64x64, overwrite & add_inplace)
    // -----------------------------------------------------------------------
    for (kname, bm, bn, m, n, k, add_inplace) in [
        (
            "laminar_fp8_b32_gemm_m4_64x32x64",
            64u32,
            32u32,
            71usize,
            45usize,
            128usize,
            false,
        ),
        (
            "laminar_fp8_b32_gemm_m4_64x32x64",
            64u32,
            32u32,
            71usize,
            45usize,
            128usize,
            true,
        ),
        (
            "laminar_fp8_b32_gemm_m4_128x64x64",
            128u32,
            64u32,
            137usize,
            77usize,
            192usize,
            false,
        ),
    ] {
        let pipe = rt.library_pipeline(&lib, kname).expect(kname);
        let s_stride = k / 32;
        let x: Vec<u16> = (0..m * k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.5, 1.5)))
            .collect();
        let w: Vec<u8> = (0..n * k)
            .map(|_| {
                let b = (rng.next_u32() & 0xFF) as u8;
                if (b & 0x7F) >= 120 { b & 0xBF } else { b }
            })
            .collect();
        let sc: Vec<u8> = (0..n.div_ceil(32) * s_stride)
            .map(|_| (122 + (rng.next_u32() % 8)) as u8)
            .collect();
        let y_init: Vec<u16> = (0..m * n)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-2.0, 2.0)))
            .collect();

        let bx = upload_slice(&rt, &x);
        let bw = upload_slice(&rt, &w);
        let bsc = upload_slice(&rt, &sc);
        let by = upload_slice(&rt, &y_init);
        let params = LaminarFp8GemmM4Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            s_stride: s_stride as u32,
            add_inplace: u32::from(add_inplace),
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&bx, &bw, &bsc, &by],
            as_bytes(&params),
            [(n as u32).div_ceil(bn), (m as u32).div_ceil(bm), 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch fp8 gemm");

        let got = read_bf16_as_f64(&by, m * n);
        let mut expected = vec![0.0f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    let xv = bf16_bits_to_f64(x[r * k + kk]);
                    let wv = f64::from(e4m3_to_f32_alu(w[c * k + kk]));
                    let sv = ue8m0_to_f64(sc[(c / 32) * s_stride + (kk / 32)]);
                    acc += xv * wv * sv;
                }
                if add_inplace {
                    acc += bf16_bits_to_f64(y_init[r * n + c]);
                }
                expected[r * n + c] = acc;
            }
        }
        assert_fp64_parity(kname, &got, &expected, 0.25, 0.03);
    }

    // -----------------------------------------------------------------------
    // 2. Grouped FP8 B32 UE8M0 GEMM (64x32x64 & 128x64x64)
    // -----------------------------------------------------------------------
    for (kname, bm, bn, m, o_groups, o_rank, group_in) in [
        (
            "laminar_grouped_fp8_b32_m4_64x32x64",
            64u32,
            32u32,
            53usize,
            4usize,
            40usize,
            128usize,
        ),
        (
            "laminar_grouped_fp8_b32_m4_128x64x64",
            128u32,
            64u32,
            131usize,
            3usize,
            70usize,
            128usize,
        ),
    ] {
        let pipe = rt.library_pipeline(&lib, kname).expect(kname);
        let s_stride = group_in / 32;
        let x: Vec<u16> = (0..m * o_groups * group_in)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.0, 1.0)))
            .collect();
        let total_n = o_groups * o_rank;
        let w: Vec<u8> = (0..total_n * group_in)
            .map(|_| (rng.next_u32() & 0x77) as u8)
            .collect();
        let sc: Vec<u8> = (0..total_n.div_ceil(32) * s_stride)
            .map(|_| (124 + (rng.next_u32() % 5)) as u8)
            .collect();
        let y_zero = vec![0u16; m * total_n];

        let bx = upload_slice(&rt, &x);
        let bw = upload_slice(&rt, &w);
        let bsc = upload_slice(&rt, &sc);
        let by = upload_slice(&rt, &y_zero);
        let params = LaminarGroupedFp8M4Params {
            m: m as u32,
            o_groups: o_groups as u32,
            o_rank: o_rank as u32,
            group_in: group_in as u32,
            s_stride: s_stride as u32,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&bx, &bw, &bsc, &by],
            as_bytes(&params),
            [
                (o_rank as u32).div_ceil(bn),
                (m as u32).div_ceil(bm),
                o_groups as u32,
            ],
            [128, 1, 1],
            1,
        )
        .expect("dispatch grouped fp8");

        let got = read_bf16_as_f64(&by, m * total_n);
        let mut expected = vec![0.0f64; m * total_n];
        for r in 0..m {
            for g in 0..o_groups {
                for ln in 0..o_rank {
                    let out_row = g * o_rank + ln;
                    let mut acc = 0.0f64;
                    for kk in 0..group_in {
                        let xv = bf16_bits_to_f64(x[r * o_groups * group_in + g * group_in + kk]);
                        let wv = f64::from(e4m3_to_f32_alu(w[out_row * group_in + kk]));
                        let sv = ue8m0_to_f64(sc[(out_row / 32) * s_stride + (kk / 32)]);
                        acc += xv * wv * sv;
                    }
                    expected[r * total_n + out_row] = acc;
                }
            }
        }
        assert_fp64_parity(kname, &got, &expected, 0.25, 0.03);
    }

    // -----------------------------------------------------------------------
    // 3. FP8 B32 Gate+Up+ClippedSwiGLU (64x32x64 & 128x64x64)
    // -----------------------------------------------------------------------
    for (kname, bm, bn, m, n, k, limit) in [
        (
            "laminar_fp8_b32_gate_up_swiglu_m4_64x32x64",
            64u32,
            32u32,
            47usize,
            41usize,
            128usize,
            7.0f32,
        ),
        (
            "laminar_fp8_b32_gate_up_swiglu_m4_128x64x64",
            128u32,
            64u32,
            130usize,
            73usize,
            128usize,
            0.0f32,
        ),
    ] {
        let pipe = rt.library_pipeline(&lib, kname).expect(kname);
        let s_stride = k / 32;
        let x: Vec<u16> = (0..m * k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.8, 0.8)))
            .collect();
        let w1: Vec<u8> = (0..n * k).map(|_| (rng.next_u32() & 0x77) as u8).collect();
        let s1: Vec<u8> = (0..n.div_ceil(32) * s_stride)
            .map(|_| (124 + (rng.next_u32() % 4)) as u8)
            .collect();
        let w3: Vec<u8> = (0..n * k).map(|_| (rng.next_u32() & 0x77) as u8).collect();
        let s3: Vec<u8> = (0..n.div_ceil(32) * s_stride)
            .map(|_| (124 + (rng.next_u32() % 4)) as u8)
            .collect();
        let y_zero = vec![0u16; m * n];

        let bx = upload_slice(&rt, &x);
        let bw1 = upload_slice(&rt, &w1);
        let bs1 = upload_slice(&rt, &s1);
        let bw3 = upload_slice(&rt, &w3);
        let bs3 = upload_slice(&rt, &s3);
        let by = upload_slice(&rt, &y_zero);
        let params = LaminarFp8GateUpM4Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            s_stride: s_stride as u32,
            limit,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&bx, &bw1, &bs1, &bw3, &bs3, &by],
            as_bytes(&params),
            [(n as u32).div_ceil(bn), (m as u32).div_ceil(bm), 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch fp8 gate_up");

        let got = read_bf16_as_f64(&by, m * n);
        let mut expected = vec![0.0f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut g = 0.0f64;
                let mut u = 0.0f64;
                for kk in 0..k {
                    let xv = bf16_bits_to_f64(x[r * k + kk]);
                    let s_idx = (c / 32) * s_stride + (kk / 32);
                    g += xv * f64::from(e4m3_to_f32_alu(w1[c * k + kk])) * ue8m0_to_f64(s1[s_idx]);
                    u += xv * f64::from(e4m3_to_f32_alu(w3[c * k + kk])) * ue8m0_to_f64(s3[s_idx]);
                }
                if limit > 0.0 {
                    let lim = f64::from(limit);
                    g = g.clamp(-lim, lim);
                    u = u.clamp(-lim, lim);
                }
                expected[r * n + c] = (g / (1.0 + (-g).exp())) * u;
            }
        }
        assert_fp64_parity(kname, &got, &expected, 0.3, 0.04);
    }

    // -----------------------------------------------------------------------
    // 4. INT8 Rowwise LM Head GEMM (64x32x64)
    // -----------------------------------------------------------------------
    {
        let kname = "laminar_gemm_int8_rowwise_m4_64x32x64";
        let pipe = rt.library_pipeline(&lib, kname).expect(kname);
        let (m, n, k) = (70usize, 50usize, 192usize);
        let x: Vec<u16> = (0..m * k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.5, 1.5)))
            .collect();
        let w_q: Vec<i8> = (0..n * k)
            .map(|_| (rng.next_u32().cast_signed() % 127) as i8)
            .collect();
        let w_scale: Vec<f32> = (0..n).map(|_| rng.next_f32(0.005, 0.05)).collect();
        let y_zero = vec![0.0f32; m * n];

        let bx = upload_slice(&rt, &x);
        let bw = upload_slice(&rt, &w_q);
        let bs = upload_slice(&rt, &w_scale);
        let by = upload_slice(&rt, &y_zero);
        let params = LaminarInt8RowwiseM4Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&bx, &bw, &bs, &by],
            as_bytes(&params),
            [(n as u32).div_ceil(32), (m as u32).div_ceil(64), 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch int8 rowwise");

        let got = read_f32_as_f64(&by, m * n);
        let mut expected = vec![0.0f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += bf16_bits_to_f64(x[r * k + kk]) * f64::from(w_q[c * k + kk]);
                }
                expected[r * n + c] = acc * f64::from(w_scale[c]);
            }
        }
        assert_fp64_parity(kname, &got, &expected, 0.05, 0.01);
    }

    // -----------------------------------------------------------------------
    // 5. Direct-Device BF16 GEMM -> F32 * scale (64x32x64)
    // -----------------------------------------------------------------------
    {
        let kname = "laminar_bf16_gemm_f32_scale_m4_64x32x64";
        let pipe = rt.library_pipeline(&lib, kname).expect(kname);
        let (m, n, k, scale) = (67usize, 39usize, 128usize, 0.125f32);
        let x: Vec<u16> = (0..m * k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.5, 1.5)))
            .collect();
        let w: Vec<u16> = (0..n * k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.5, 1.5)))
            .collect();
        let y_zero = vec![0.0f32; m * n];

        let bx = upload_slice(&rt, &x);
        let bw = upload_slice(&rt, &w);
        let by = upload_slice(&rt, &y_zero);
        let params = LaminarBf16GemmScaleM4Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            scale,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&bx, &bw, &by],
            as_bytes(&params),
            [(n as u32).div_ceil(32), (m as u32).div_ceil(64), 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch bf16 scale");

        let got = read_f32_as_f64(&by, m * n);
        let mut expected = vec![0.0f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += bf16_bits_to_f64(x[r * k + kk]) * bf16_bits_to_f64(w[c * k + kk]);
                }
                expected[r * n + c] = acc * f64::from(scale);
            }
        }
        assert_fp64_parity(kname, &got, &expected, 0.02, 0.005);
    }

    // -----------------------------------------------------------------------
    // 6. Split-K Direct-Device BF16 mHC Projection + Row Sum-Squares
    // -----------------------------------------------------------------------
    {
        let p_proj = rt
            .library_pipeline(&lib, "laminar_mhc_proj_m4_64x32x64")
            .expect("mhc_proj");
        let p_ssq = rt
            .library_pipeline(&lib, "laminar_mhc_row_sumsq_bf16")
            .expect("mhc_sumsq");
        let (m, mix_hc, hc_dim, k_split) = (68usize, 24usize, 512usize, 4usize);
        let h: Vec<u16> = (0..m * hc_dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.2, 1.2)))
            .collect();
        let fn_w: Vec<u16> = (0..mix_hc * hc_dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.2, 1.2)))
            .collect();
        let out_len = m * (mix_hc + 1) * k_split;
        let mixes_zero = vec![0.0f32; out_len];

        let bh = upload_slice(&rt, &h);
        let bw = upload_slice(&rt, &fn_w);
        let bout = upload_slice(&rt, &mixes_zero);
        let params = LaminarMhcProjM4Params {
            m: m as u32,
            mix_hc: mix_hc as u32,
            hc_dim: hc_dim as u32,
            k_split: k_split as u32,
        };
        rt.dispatch_device_buffers(
            &p_proj,
            &[&bh, &bw, &bout],
            as_bytes(&params),
            [
                (mix_hc as u32).div_ceil(32),
                (m as u32).div_ceil(64),
                k_split as u32,
            ],
            [128, 1, 1],
            1,
        )
        .expect("dispatch mhc_proj");
        rt.dispatch_device_buffers(
            &p_ssq,
            &[&bh, &bout],
            as_bytes(&params),
            [m as u32, k_split as u32, 1],
            [256, 1, 1],
            1,
        )
        .expect("dispatch mhc_sumsq");

        let got = read_f32_as_f64(&bout, out_len);
        let mut expected = vec![0.0f64; out_len];
        let chunk_k = hc_dim / k_split;
        for r in 0..m {
            for s in 0..k_split {
                let k0 = s * chunk_k;
                let k1 = k0 + chunk_k;
                for c in 0..mix_hc {
                    let mut acc = 0.0f64;
                    for kk in k0..k1 {
                        acc += bf16_bits_to_f64(h[r * hc_dim + kk])
                            * bf16_bits_to_f64(fn_w[c * hc_dim + kk]);
                    }
                    expected[(r * (mix_hc + 1) + c) * k_split + s] = acc;
                }
                let mut ss = 0.0f64;
                for kk in k0..k1 {
                    let v = bf16_bits_to_f64(h[r * hc_dim + kk]);
                    ss += v * v;
                }
                expected[(r * (mix_hc + 1) + mix_hc) * k_split + s] = ss;
            }
        }
        assert_fp64_parity("laminar_mhc_proj+sumsq", &got, &expected, 0.05, 0.005);
    }
}

fn t16_dequant_row_f64(
    q_bytes: &[u8],
    scales_f16: &[u16],
    k_bits: u32,
    dim: usize,
    group_shift: u32,
) -> Vec<f64> {
    let n_chunks = dim / 256;
    let ch_bytes = 16usize * k_bits as usize;
    let mut out = vec![0.0f64; dim];
    let k_lo = k_bits / 2;
    let words_per_chunk = 4 * k_bits as usize;
    for ch in 0..n_chunks {
        let base = ch * ch_bytes;
        let mut w32 = vec![0u32; words_per_chunk];
        for wi in 0..words_per_chunk {
            w32[wi] = u32::from_le_bytes([
                q_bytes[base + wi * 4],
                q_bytes[base + wi * 4 + 1],
                q_bytes[base + wi * 4 + 2],
                q_bytes[base + wi * 4 + 3],
            ]);
        }
        for lane in 0..32usize {
            let bit_off = lane * (4 * k_bits as usize);
            let w0 = bit_off >> 5;
            let w1 = if w0 + 1 == words_per_chunk { 0 } else { w0 + 1 };
            let sh = bit_off & 31;
            let pair = (u64::from(w32[w1]) << 32) | u64::from(w32[w0]);
            let w = (pair >> sh) as u32;
            let wins = [w, w >> (2 * k_bits)];
            let c0 = ch * 256 + lane * 8;
            let sc = f16_bits_to_f64(scales_f16[c0 >> group_shift]);
            for (half_i, &win) in wins.iter().enumerate() {
                let sts = [
                    win & 0x3FF,
                    (win >> k_lo) & 0x3FF,
                    (win >> k_bits) & 0x3FF,
                    (win >> (k_bits + k_lo)) & 0x3FF,
                ];
                for (j, &st) in sts.iter().enumerate() {
                    out[c0 + half_i * 4 + j] = f64::from(t16_decode_i8(st)) * sc * T16_INV_RMS_F64;
                }
            }
        }
    }
    out
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Exercises full 4-bucket T16 K=2/K=3 prefill pipeline (gather, GU, W2, combine) vs FP64 oracle."
)]
fn test_live_metal4_t16_prefill_4bucket_k2_k3_fp64_parity() {
    let Some((_dir, rt)) = init_metal4_runtime() else {
        return;
    };
    let spec = CanonicalBundleSpec::full();
    let msl = emit_canonical_metal4_fast_paths_source(&spec).expect("emit standalone Metal 4");
    let lib = rt
        .compile_library_with_version(&msl, MetalLanguageVersion::Auto)
        .expect("compile Metal 4 library");

    let p_gather = rt
        .library_pipeline(&lib, "laminar_t16_gather_x_sorted_bf16")
        .expect("gather");
    let p_combine = rt
        .library_pipeline(&lib, "laminar_t16_slot_combine_bf16")
        .expect("combine");

    let mut rng = Rng::new(0x5431_3650_4D34_0002);

    // 4 experts exercising ALL 4 buckets simultaneously:
    //   expert 0: bc = 3  (Bucket A: scalar R=2 / R=4, bc in 1..=4)
    //   expert 1: bc = 11 (Bucket B: Metal 4 BM=16, bc in 5..=16)
    //   expert 2: bc = 23 (Bucket C: Metal 4 BM=32, bc in 17..=32)
    //   expert 3: bc = 41 (Bucket D: Metal 4 BM=64, bc >= 33)
    // Total slots = 3 + 11 + 23 + 41 = 78 -> num_tokens = 39, topk = 2.
    let num_tokens = 39usize;
    let topk = 2usize;
    let total_slots = num_tokens * topk;
    let num_experts = 4usize;
    let hidden_dim = 256usize;
    let inter_dim = 256usize;
    let latent_dim = 40usize;
    let group_shift = 5u32; // group_size = 32
    let swiglu_limit = 7.0f32;

    let unique_expert_ids: Vec<u32> = vec![0, 1, 2, 3];
    let csr_offsets: Vec<u32> = vec![0, 3, 14, 37, 78];
    let sorted_tok_slot: Vec<u32> = (0..total_slots as u32).collect();
    let num_unique_out: Vec<u32> = vec![num_experts as u32];

    let x: Vec<u16> = (0..num_tokens * hidden_dim)
        .map(|_| f32_to_bf16_bits(rng.next_f32(-0.6, 0.6)))
        .collect();
    let topk_weights: Vec<f32> = (0..total_slots).map(|_| rng.next_f32(0.15, 0.85)).collect();

    for (k_bits, use_headered_lut) in [(2u32, false), (3u32, true)] {
        let lut_bytes = if use_headered_lut {
            build_t16_metal_pair_lut_bytes(k_bits)
        } else {
            build_t16_metal_pair_lut_8k_raw_bytes()
        };
        let ch_bytes = 16usize * k_bits as usize;
        let rb_h = (hidden_dim / 256) * ch_bytes;
        let rs_h = hidden_dim >> group_shift;
        let rb_i = (inter_dim / 256) * ch_bytes;
        let rs_i = inter_dim >> group_shift;

        let w_gate_q: Vec<u8> = (0..num_experts * inter_dim * rb_h)
            .map(|_| (rng.next_u32() & 0xFF) as u8)
            .collect();
        let w_gate_s: Vec<u16> = (0..num_experts * inter_dim * rs_h)
            .map(|_| f32_to_f16_bits(rng.next_f32(0.05, 0.25)))
            .collect();
        let w_up_q: Vec<u8> = (0..num_experts * inter_dim * rb_h)
            .map(|_| (rng.next_u32() & 0xFF) as u8)
            .collect();
        let w_up_s: Vec<u16> = (0..num_experts * inter_dim * rs_h)
            .map(|_| f32_to_f16_bits(rng.next_f32(0.05, 0.25)))
            .collect();
        let w2_q: Vec<u8> = (0..num_experts * latent_dim * rb_i)
            .map(|_| (rng.next_u32() & 0xFF) as u8)
            .collect();
        let w2_s: Vec<u16> = (0..num_experts * latent_dim * rs_i)
            .map(|_| f32_to_f16_bits(rng.next_f32(0.05, 0.25)))
            .collect();

        let bx = upload_slice(&rt, &x);
        let b_ue = upload_slice(&rt, &unique_expert_ids);
        let b_csr = upload_slice(&rt, &csr_offsets);
        let b_sts = upload_slice(&rt, &sorted_tok_slot);
        let b_nu = upload_slice(&rt, &num_unique_out);
        let b_tw = upload_slice(&rt, &topk_weights);
        let b_wgq = upload_slice(&rt, &w_gate_q);
        let b_wgs = upload_slice(&rt, &w_gate_s);
        let b_wuq = upload_slice(&rt, &w_up_q);
        let b_wus = upload_slice(&rt, &w_up_s);
        let b_w2q = upload_slice(&rt, &w2_q);
        let b_w2s = upload_slice(&rt, &w2_s);
        let b_lut = upload_slice(&rt, &lut_bytes);
        let b_x_sorted = upload_slice(&rt, &vec![0u16; total_slots * hidden_dim]);
        let b_eh_sorted = upload_slice(&rt, &vec![0u16; total_slots * inter_dim]);
        let b_slot_out = upload_slice(&rt, &vec![0u16; total_slots * latent_dim]);
        let b_out = upload_slice(&rt, &vec![0u16; num_tokens * latent_dim]);

        // Step 0: Gather X into CSR-sorted order.
        let gp = LaminarT16GatherSortedParams {
            total_slots: total_slots as u32,
            topk: topk as u32,
            hidden_dim: hidden_dim as u32,
        };
        rt.dispatch_device_buffers(
            &p_gather,
            &[&bx, &b_sts, &b_x_sorted],
            as_bytes(&gp),
            [(hidden_dim as u32 / 4).div_ceil(128), total_slots as u32, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch gather");

        // Step 1: 4-bucket Gate+Up+SwiGLU.
        let gu_buckets: [(&str, u32, u32, u32, u32); 4] = [
            (
                if k_bits == 2 {
                    "laminar_t16_k2_gu_prefill_sc_r2"
                } else {
                    "laminar_t16_k3_gu_prefill_sc_r2"
                },
                1,
                5,
                8,
                1,
            ),
            (
                if k_bits == 2 {
                    "laminar_t16_k2_gu_prefill_m4_16"
                } else {
                    "laminar_t16_k3_gu_prefill_m4_16"
                },
                5,
                17,
                32,
                1,
            ),
            (
                if k_bits == 2 {
                    "laminar_t16_k2_gu_prefill_m4_32"
                } else {
                    "laminar_t16_k3_gu_prefill_m4_32"
                },
                17,
                33,
                32,
                1,
            ),
            (
                if k_bits == 2 {
                    "laminar_t16_k2_gu_prefill_m4_64"
                } else {
                    "laminar_t16_k3_gu_prefill_m4_64"
                },
                33,
                u32::MAX,
                32,
                1,
            ),
        ];
        for (name, min_bc, max_bc_excl, tile_n, gz) in gu_buckets {
            let pipe = rt.library_pipeline(&lib, name).expect(name);
            let p = LaminarT16PrefillGuParams {
                num_tokens: num_tokens as u32,
                topk: topk as u32,
                hidden_dim: hidden_dim as u32,
                inter_dim: inter_dim as u32,
                group_shift,
                swiglu_limit,
                min_bc,
                max_bc_excl,
                grid_z: gz,
            };
            rt.dispatch_device_buffers(
                &pipe,
                &[
                    &b_x_sorted,
                    &b_ue,
                    &b_csr,
                    &b_sts,
                    &b_nu,
                    &b_wgq,
                    &b_wgs,
                    &b_wuq,
                    &b_wus,
                    &b_lut,
                    &b_eh_sorted,
                ],
                as_bytes(&p),
                [(inter_dim as u32).div_ceil(tile_n), num_experts as u32, gz],
                [128, 1, 1],
                1,
            )
            .expect("dispatch t16 gu");
        }

        // Step 2: 4-bucket Expert-Parallel W2.
        let w2_buckets: [(&str, u32, u32, u32, u32); 4] = [
            (
                if k_bits == 2 {
                    "laminar_t16_k2_w2_prefill_ep_r4"
                } else {
                    "laminar_t16_k3_w2_prefill_ep_r4"
                },
                1,
                5,
                16,
                1,
            ),
            (
                if k_bits == 2 {
                    "laminar_t16_k2_w2_prefill_m4_16"
                } else {
                    "laminar_t16_k3_w2_prefill_m4_16"
                },
                5,
                17,
                32,
                1,
            ),
            (
                if k_bits == 2 {
                    "laminar_t16_k2_w2_prefill_m4_32"
                } else {
                    "laminar_t16_k3_w2_prefill_m4_32"
                },
                17,
                33,
                32,
                1,
            ),
            (
                if k_bits == 2 {
                    "laminar_t16_k2_w2_prefill_m4_64"
                } else {
                    "laminar_t16_k3_w2_prefill_m4_64"
                },
                33,
                u32::MAX,
                32,
                1,
            ),
        ];
        for (name, min_bc, max_bc_excl, tile_d, gz) in w2_buckets {
            let pipe = rt.library_pipeline(&lib, name).expect(name);
            let p = LaminarT16PrefillW2Params {
                num_tokens: num_tokens as u32,
                topk: topk as u32,
                latent_dim: latent_dim as u32,
                hidden_dim: inter_dim as u32,
                group_shift,
                min_bc,
                max_bc_excl,
                grid_z: gz,
            };
            rt.dispatch_device_buffers(
                &pipe,
                &[
                    &b_eh_sorted,
                    &b_tw,
                    &b_ue,
                    &b_csr,
                    &b_sts,
                    &b_nu,
                    &b_w2q,
                    &b_w2s,
                    &b_lut,
                    &b_slot_out,
                ],
                as_bytes(&p),
                [(latent_dim as u32).div_ceil(tile_d), num_experts as u32, gz],
                [128, 1, 1],
                1,
            )
            .expect("dispatch t16 w2");
        }

        // Step 3: Vectorized Top-K Slot Combine.
        let cp = LaminarT16SlotCombineParams {
            num_tokens: num_tokens as u32,
            topk: topk as u32,
            latent_dim: latent_dim as u32,
        };
        rt.dispatch_device_buffers(
            &p_combine,
            &[&b_slot_out, &b_out],
            as_bytes(&cp),
            [
                (latent_dim as u32).div_ceil(4).div_ceil(128),
                num_tokens as u32,
                1,
            ],
            [128, 1, 1],
            1,
        )
        .expect("dispatch combine");

        // FP64 reference oracle across all 4 experts & all 39 tokens.
        let mut ref_eh = vec![0.0f64; total_slots * inter_dim];
        let mut ref_out = vec![0.0f64; num_tokens * latent_dim];
        for u in 0..num_experts {
            let e = unique_expert_ids[u] as usize;
            let lo = csr_offsets[u] as usize;
            let hi = csr_offsets[u + 1] as usize;
            let wg: Vec<Vec<f64>> = (0..inter_dim)
                .map(|n| {
                    let er = e * inter_dim + n;
                    t16_dequant_row_f64(
                        &w_gate_q[er * rb_h..(er + 1) * rb_h],
                        &w_gate_s[er * rs_h..(er + 1) * rs_h],
                        k_bits,
                        hidden_dim,
                        group_shift,
                    )
                })
                .collect();
            let wu: Vec<Vec<f64>> = (0..inter_dim)
                .map(|n| {
                    let er = e * inter_dim + n;
                    t16_dequant_row_f64(
                        &w_up_q[er * rb_h..(er + 1) * rb_h],
                        &w_up_s[er * rs_h..(er + 1) * rs_h],
                        k_bits,
                        hidden_dim,
                        group_shift,
                    )
                })
                .collect();
            let w2: Vec<Vec<f64>> = (0..latent_dim)
                .map(|d| {
                    let er = e * latent_dim + d;
                    t16_dequant_row_f64(
                        &w2_q[er * rb_i..(er + 1) * rb_i],
                        &w2_s[er * rs_i..(er + 1) * rs_i],
                        k_bits,
                        inter_dim,
                        group_shift,
                    )
                })
                .collect();

            for pos in lo..hi {
                let ts = sorted_tok_slot[pos] as usize;
                let tok = ts / topk;
                for n in 0..inter_dim {
                    let mut gv = 0.0f64;
                    let mut uv = 0.0f64;
                    for c in 0..hidden_dim {
                        let xv = bf16_bits_to_f64(x[tok * hidden_dim + c]);
                        gv += xv * wg[n][c];
                        uv += xv * wu[n][c];
                    }
                    let lim = f64::from(swiglu_limit);
                    let gv = gv.min(lim);
                    let uv = uv.clamp(-lim, lim);
                    let sw = (gv / (1.0 + (-gv).exp())) * uv;
                    ref_eh[pos * inter_dim + n] = bf16_bits_to_f64(f32_to_bf16_bits(sw as f32));
                }
                let tw = f64::from(topk_weights[ts]);
                for d in 0..latent_dim {
                    let mut acc = 0.0f64;
                    for n in 0..inter_dim {
                        acc += ref_eh[pos * inter_dim + n] * w2[d][n];
                    }
                    ref_out[tok * latent_dim + d] += acc * tw;
                }
            }
        }

        let got_eh = read_bf16_as_f64(&b_eh_sorted, total_slots * inter_dim);
        let got_out = read_bf16_as_f64(&b_out, num_tokens * latent_dim);
        assert_fp64_parity(
            &format!("t16_k{k_bits}_gu_4bucket"),
            &got_eh,
            &ref_eh,
            0.2,
            0.03,
        );
        assert_fp64_parity(
            &format!("t16_k{k_bits}_w2_combine_4bucket"),
            &got_out,
            &ref_out,
            0.2,
            0.03,
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Exercises 32Q and 64Q NVFP4 shared-KV FlashAttention (unwrapped + wrapped SWA + compressed top-K) vs FP64 oracle."
)]
fn test_live_metal4_sparse_kv_attn_32q_and_64q_nvfp4_hd512_fp64_parity() {
    let Some((_dir, rt)) = init_metal4_runtime() else {
        return;
    };
    let spec = CanonicalBundleSpec::full();
    let msl = emit_canonical_metal4_fast_paths_source(&spec).expect("emit standalone Metal 4");
    let lib = rt
        .compile_library_with_version(&msl, MetalLanguageVersion::Auto)
        .expect("compile Metal 4 library");

    let mut rng = Rng::new(0x4154_544E_4D34_0512);
    let hd = 512usize;
    let softmax_scale = 1.0f32 / (hd as f32).sqrt();

    let dequant_nvfp4_row = |q_buf: &[u8], s_buf: &[u8], row: usize| -> Vec<f64> {
        let mut out = vec![0.0f64; hd];
        for b in 0..32usize {
            let sc = f64::from(e4m3_to_f32_alu(s_buf[row * 32 + b] & 0x7F));
            for byte_i in 0..8usize {
                let packed = q_buf[row * 256 + b * 8 + byte_i];
                out[b * 16 + byte_i * 2] = e2m1_nib_to_f64(packed & 0x0F) * sc;
                out[b * 16 + byte_i * 2 + 1] = e2m1_nib_to_f64(packed >> 4) * sc;
            }
        }
        out
    };

    for (kname, bq, n_heads, n_tokens, start_pos, win, wrapped, inv_rope_dim) in [
        (
            "laminar_sparse_kv_attn_32q_m4_nvfp4_hd512",
            32u32,
            64usize,
            6usize,
            20usize,
            64usize,
            false,
            0usize,
        ),
        (
            "laminar_sparse_kv_attn_32q_m4_nvfp4_hd512",
            32u32,
            48usize,
            5usize,
            70usize,
            32usize,
            true,
            64usize,
        ),
        (
            "laminar_sparse_kv_attn_64q_m4_nvfp4_hd512",
            64u32,
            64usize,
            6usize,
            20usize,
            64usize,
            false,
            32usize,
        ),
        (
            "laminar_sparse_kv_attn_64q_m4_nvfp4_hd512",
            64u32,
            64usize,
            5usize,
            70usize,
            32usize,
            true,
            64usize,
        ),
    ] {
        let pipe = rt.library_pipeline(&lib, kname).expect(kname);
        let n_comp_slots = 24usize;
        let comp_len = 30usize;

        let q: Vec<u16> = (0..n_tokens * n_heads * hd)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.8, 0.8)))
            .collect();
        let swa_rows = win.max(start_pos + n_tokens);
        let swa_q: Vec<u8> = (0..swa_rows * 256)
            .map(|_| (rng.next_u32() & 0xFF) as u8)
            .collect();
        let swa_s: Vec<u8> = (0..swa_rows * 32)
            .map(|_| (32 + (rng.next_u32() % 32)) as u8)
            .collect();
        let new_q: Vec<u8> = (0..n_tokens * 256)
            .map(|_| (rng.next_u32() & 0xFF) as u8)
            .collect();
        let new_s: Vec<u8> = (0..n_tokens * 32)
            .map(|_| (32 + (rng.next_u32() % 32)) as u8)
            .collect();
        let comp_q: Vec<u8> = (0..comp_len * 256)
            .map(|_| (rng.next_u32() & 0xFF) as u8)
            .collect();
        let comp_s: Vec<u8> = (0..comp_len * 32)
            .map(|_| (32 + (rng.next_u32() % 32)) as u8)
            .collect();
        let mut active_topk = vec![-1i32; n_tokens * n_comp_slots];
        for t in 0..n_tokens {
            let valid_k = 19usize.min(n_comp_slots);
            for k in 0..valid_k {
                active_topk[t * n_comp_slots + k] =
                    i32::try_from((t * 5 + k) % comp_len).expect("comp_len fits i32");
            }
        }
        let attn_sink: Vec<f32> = (0..n_heads).map(|_| rng.next_f32(-1.5, 1.5)).collect();
        let out_zero = vec![0u16; n_tokens * n_heads * hd];
        let rope_tbl_dim = inv_rope_dim.max(2);
        let (cos_tbl, sin_tbl) = build_rope_tables(start_pos + n_tokens + 8, rope_tbl_dim);
        let pos_ids: Vec<u32> = (0..n_tokens).map(|t| (start_pos + t) as u32).collect();

        let bq_buf = upload_slice(&rt, &q);
        let b_swaq = upload_slice(&rt, &swa_q);
        let b_swas = upload_slice(&rt, &swa_s);
        let b_newq = upload_slice(&rt, &new_q);
        let b_news = upload_slice(&rt, &new_s);
        let b_cmpq = upload_slice(&rt, &comp_q);
        let b_cmps = upload_slice(&rt, &comp_s);
        let b_topk = upload_slice(&rt, &active_topk);
        let b_sink = upload_slice(&rt, &attn_sink);
        let b_out = upload_slice(&rt, &out_zero);
        let b_cos = upload_slice(&rt, &cos_tbl);
        let b_sin = upload_slice(&rt, &sin_tbl);
        let b_pos = upload_slice(&rt, &pos_ids);

        let params = LaminarSparseKvAttnNvfp4M4Params {
            n_tokens: n_tokens as u32,
            n_heads: n_heads as u32,
            start_pos: start_pos as u32,
            win: win as u32,
            n_comp_slots: n_comp_slots as u32,
            comp_len: comp_len as u32,
            wrapped: u32::from(wrapped),
            softmax_scale,
            inv_rope_dim: inv_rope_dim as u32,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[
                &bq_buf, &b_swaq, &b_swas, &b_newq, &b_news, &b_cmpq, &b_cmps, &b_topk, &b_sink,
                &b_out, &b_cos, &b_sin, &b_pos,
            ],
            as_bytes(&params),
            [(n_heads as u32).div_ceil(bq), n_tokens as u32, 1],
            [256, 1, 1],
            1,
        )
        .expect("dispatch sparse kv attn m4");

        let got = read_bf16_as_f64(&b_out, n_tokens * n_heads * hd);
        let mut expected = vec![0.0f64; n_tokens * n_heads * hd];
        for t in 0..n_tokens {
            let valid_t = (start_pos + t + 1).min(win);
            let pos = start_pos + t;
            let win_lo = (pos + 1).saturating_sub(win);
            let mut kv_vecs: Vec<Vec<f64>> = Vec::with_capacity(valid_t + n_comp_slots);
            for j in 0..valid_t {
                if wrapped {
                    let pr = win_lo + j;
                    if pr >= start_pos {
                        kv_vecs.push(dequant_nvfp4_row(&new_q, &new_s, pr - start_pos));
                    } else {
                        kv_vecs.push(dequant_nvfp4_row(&swa_q, &swa_s, pr % win));
                    }
                } else {
                    kv_vecs.push(dequant_nvfp4_row(&swa_q, &swa_s, j));
                }
            }
            for k in 0..n_comp_slots.min(comp_len) {
                let idx = active_topk[t * n_comp_slots + k];
                if let Ok(row_idx) = usize::try_from(idx)
                    && row_idx < comp_len
                {
                    kv_vecs.push(dequant_nvfp4_row(&comp_q, &comp_s, row_idx));
                }
            }

            for (h, &sink_h) in attn_sink.iter().enumerate().take(n_heads) {
                let q_off = (t * n_heads + h) * hd;
                let mut scores = Vec::with_capacity(kv_vecs.len());
                let mut max_s = f64::from(sink_h);
                for kv in &kv_vecs {
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += bf16_bits_to_f64(q[q_off + d]) * kv[d];
                    }
                    let sc = dot * f64::from(softmax_scale);
                    if sc > max_s {
                        max_s = sc;
                    }
                    scores.push(sc);
                }
                let mut denom = (f64::from(sink_h) - max_s).exp();
                let mut acc = vec![0.0f64; hd];
                for (sc, kv) in scores.iter().zip(kv_vecs.iter()) {
                    let w = (*sc - max_s).exp();
                    denom += w;
                    for d in 0..hd {
                        acc[d] += w * kv[d];
                    }
                }
                for d in 0..hd {
                    expected[q_off + d] = acc[d] / denom;
                }
                if inv_rope_dim > 0 {
                    let rope_start = hd - inv_rope_dim;
                    let half_rope = inv_rope_dim / 2;
                    let cs_off = (pos_ids[t] as usize) * half_rope;
                    for pair in 0..half_rope {
                        let d0 = rope_start + pair * 2;
                        let v_even = expected[q_off + d0];
                        let v_odd = expected[q_off + d0 + 1];
                        let cos_v = f64::from(cos_tbl[cs_off + pair]);
                        let sin_v = f64::from(sin_tbl[cs_off + pair]);
                        expected[q_off + d0] = v_even * cos_v + v_odd * sin_v;
                        expected[q_off + d0 + 1] = -v_even * sin_v + v_odd * cos_v;
                    }
                }
            }
        }
        assert_fp64_parity(
            &format!("{kname}_wrap{wrapped}_invrope{inv_rope_dim}"),
            &got,
            &expected,
            0.03,
            0.02,
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "Exercises all t1..t8 overflow-proof 4r_h4/2r_h4 FP8 fast paths + INT8 add_base vs FP64 oracles."
)]
fn test_live_metal4_fp8_4r_h4_and_int8_add_base_fp64_parity() {
    let Some((_dir, rt)) = init_metal4_runtime() else {
        return;
    };
    let spec = CanonicalBundleSpec::full();
    let msl = emit_canonical_metal4_fast_paths_source(&spec).expect("emit standalone Metal 4");
    let lib = rt
        .compile_library_with_version(&msl, MetalLanguageVersion::Auto)
        .expect("compile Metal 4 library");

    let mut rng = Rng::new(0x4650_3834_5248_3401);

    // 1. Overflow-proof 4r_h4 FP8 GEMM (t1..t8):
    //    First test realistic activations across all t1..t8 + add_inplace in {false, true},
    //    then explicitly verify overflow-proof extreme inputs (x ~ +120, w = +448 -> dot = 215k > 65504)
    //    remain finite and accurate via FP8_E4M3_H256 / 16.0h + exact UE8M0 (b + 4) << 23.
    let n_gemm = 67usize; // intentionally non-multiple of 16 and 4 to test tail ok1..ok3
    let k_gemm = 256usize;
    let s_stride = k_gemm / 32;
    let s_rows = n_gemm.div_ceil(32);
    let w_fp8: Vec<u8> = (0..n_gemm * k_gemm)
        .map(|_| {
            let b = (rng.next_u32() & 0xFF) as u8;
            if (b & 0x7F) >= 120 { b & 0xBF } else { b }
        })
        .collect();
    let sc_ue8m0: Vec<u8> = (0..s_rows * s_stride)
        .map(|_| (115 + (rng.next_u32() % 8)) as u8)
        .collect();
    let bw = upload_slice(&rt, &w_fp8);
    let bsc = upload_slice(&rt, &sc_ue8m0);

    for nt in 1usize..=8 {
        let m = nt;
        let x: Vec<u16> = (0..m * k_gemm)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.5, 1.5)))
            .collect();
        let y_init: Vec<u16> = (0..m * n_gemm)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-2.0, 2.0)))
            .collect();
        let bx = upload_slice(&rt, &x);
        let pipe = rt
            .library_pipeline(&lib, &format!("laminar_fp8_b32_gemm_4r_h4_bf16_t{nt}"))
            .expect("fp8 4r_h4 pipeline");

        for add_inplace in [false, true] {
            let by = upload_slice(&rt, &y_init);
            let params = LaminarFp8Gemm4rH4Params {
                n: n_gemm as u32,
                k: k_gemm as u32,
                s_stride: s_stride as u32,
                add_inplace: u32::from(add_inplace),
            };
            rt.dispatch_device_buffers(
                &pipe,
                &[&bx, &bw, &bsc, &by],
                as_bytes(&params),
                [(n_gemm as u32).div_ceil(16), 1, 1],
                [128, 1, 1],
                1,
            )
            .expect("dispatch fp8 4r_h4");

            let got = read_bf16_as_f64(&by, m * n_gemm);
            let mut expected = vec![0.0f64; m * n_gemm];
            for mi in 0..m {
                for ni in 0..n_gemm {
                    let mut acc = 0.0f64;
                    for ki in 0..k_gemm {
                        let xv = bf16_bits_to_f64(x[mi * k_gemm + ki]);
                        let wv = f64::from(e4m3_to_f32_alu(w_fp8[ni * k_gemm + ki]));
                        let sv = ue8m0_to_f64(sc_ue8m0[(ni / 32) * s_stride + (ki / 32)]);
                        acc += xv * wv * sv;
                    }
                    if add_inplace {
                        acc += bf16_bits_to_f64(y_init[mi * n_gemm + ni]);
                    }
                    expected[mi * n_gemm + ni] = acc;
                }
            }
            assert_fp64_parity(
                &format!("fp8_4r_h4_t{nt}_add{add_inplace}"),
                &got,
                &expected,
                0.25,
                0.03,
            );
        }
    }

    // 1b. Explicit FP16-overflow stress test: x = +120.0, w = +448.0 (naive half4 dot = 215,040 -> Inf!)
    {
        let n_ovf = 32usize;
        let k_ovf = 128usize;
        let sr_ovf = k_ovf / 32;
        let x_ovf = vec![f32_to_bf16_bits(120.0); k_ovf];
        let w_ovf = vec![0x7Eu8; n_ovf * k_ovf]; // +448.0
        let sc_ovf = vec![118u8; sr_ovf]; // 2^-9 -> exact (118 + 4) << 23 = 2^-5
        let bx_ovf = upload_slice(&rt, &x_ovf);
        let bw_ovf = upload_slice(&rt, &w_ovf);
        let bsc_ovf = upload_slice(&rt, &sc_ovf);
        let by_ovf = upload_slice(&rt, &vec![0u16; n_ovf]);
        let pipe = rt
            .library_pipeline(&lib, "laminar_fp8_b32_gemm_4r_h4_bf16_t1")
            .expect("fp8 4r_h4 t1 pipeline");
        let params = LaminarFp8Gemm4rH4Params {
            n: n_ovf as u32,
            k: k_ovf as u32,
            s_stride: sr_ovf as u32,
            add_inplace: 0,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&bx_ovf, &bw_ovf, &bsc_ovf, &by_ovf],
            as_bytes(&params),
            [(n_ovf as u32).div_ceil(16), 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch fp8 4r_h4 overflow stress");
        let got = read_bf16_as_f64(&by_ovf, n_ovf);
        let exp_val = (k_ovf as f64) * 120.0 * 448.0 * ue8m0_to_f64(118);
        let expected = vec![exp_val; n_ovf];
        assert_fp64_parity("fp8_4r_h4_overflow_proof", &got, &expected, 1.0, 0.01);
    }

    // 2. Fused 4r_h4 FP8 GEMM + Tail Interleaved Forward RoPE (t1..t8)
    let head_dim = 128usize;
    let rope_dim = 64usize;
    let n_rope = 256usize; // 2 heads x 128
    let k_rope = 128usize;
    let sr_rope = k_rope / 32;
    let w_rope: Vec<u8> = (0..n_rope * k_rope)
        .map(|_| {
            let b = (rng.next_u32() & 0xFF) as u8;
            if (b & 0x7F) >= 120 { b & 0xBF } else { b }
        })
        .collect();
    let sc_rope: Vec<u8> = (0..(n_rope / 32) * sr_rope)
        .map(|_| (115 + (rng.next_u32() % 8)) as u8)
        .collect();
    let (cos_tbl, sin_tbl) = build_rope_tables(64, rope_dim);
    let bw_r = upload_slice(&rt, &w_rope);
    let bsc_r = upload_slice(&rt, &sc_rope);
    let b_cos = upload_slice(&rt, &cos_tbl);
    let b_sin = upload_slice(&rt, &sin_tbl);

    for nt in 1usize..=8 {
        let x: Vec<u16> = (0..nt * k_rope)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.5, 1.5)))
            .collect();
        let pos_ids: Vec<u32> = (0..nt).map(|t| (7 + t * 3) as u32).collect();
        let bx = upload_slice(&rt, &x);
        let b_pos = upload_slice(&rt, &pos_ids);
        let by = upload_slice(&rt, &vec![0u16; nt * n_rope]);
        let pipe = rt
            .library_pipeline(&lib, &format!("laminar_fp8_b32_gemm_4r_h4_rope_bf16_t{nt}"))
            .expect("fp8 4r_h4 rope pipeline");
        let params = LaminarFp8Gemm4rH4RopeParams {
            n: n_rope as u32,
            k: k_rope as u32,
            s_stride: sr_rope as u32,
            head_dim: head_dim as u32,
            rope_dim: rope_dim as u32,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&bx, &bw_r, &bsc_r, &by, &b_cos, &b_sin, &b_pos],
            as_bytes(&params),
            [(n_rope as u32).div_ceil(16), 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch fp8 4r_h4 rope");

        let got = read_bf16_as_f64(&by, nt * n_rope);
        let mut expected = vec![0.0f64; nt * n_rope];
        let rope_start = head_dim - rope_dim;
        let half_rope = rope_dim / 2;
        for mi in 0..nt {
            for ni in 0..n_rope {
                let mut acc = 0.0f64;
                for ki in 0..k_rope {
                    let xv = bf16_bits_to_f64(x[mi * k_rope + ki]);
                    let wv = f64::from(e4m3_to_f32_alu(w_rope[ni * k_rope + ki]));
                    let sv = ue8m0_to_f64(sc_rope[(ni / 32) * sr_rope + (ki / 32)]);
                    acc += xv * wv * sv;
                }
                expected[mi * n_rope + ni] = acc;
            }
            let pos = pos_ids[mi] as usize;
            for h in 0..(n_rope / head_dim) {
                for pair in 0..half_rope {
                    let idx0 = mi * n_rope + h * head_dim + rope_start + pair * 2;
                    let a = expected[idx0];
                    let b = expected[idx0 + 1];
                    let c = f64::from(cos_tbl[pos * half_rope + pair]);
                    let s = f64::from(sin_tbl[pos * half_rope + pair]);
                    expected[idx0] = a * c - b * s;
                    expected[idx0 + 1] = a * s + b * c;
                }
            }
        }
        assert_fp64_parity(
            &format!("fp8_4r_h4_rope_t{nt}"),
            &got,
            &expected,
            0.2,
            0.025,
        );
    }

    // 3. Grouped 4r_h4 FP8 GEMM (t1..t8)
    let o_groups = 4usize;
    let o_rank = 20usize;
    let group_in = 128usize;
    let sr_g = group_in / 32;
    let total_rows = o_groups * o_rank;
    let w_grp: Vec<u8> = (0..total_rows * group_in)
        .map(|_| {
            let b = (rng.next_u32() & 0xFF) as u8;
            if (b & 0x7F) >= 120 { b & 0xBF } else { b }
        })
        .collect();
    let sc_grp: Vec<u8> = (0..total_rows.div_ceil(32) * sr_g)
        .map(|_| (115 + (rng.next_u32() % 8)) as u8)
        .collect();
    let bw_g = upload_slice(&rt, &w_grp);
    let bsc_g = upload_slice(&rt, &sc_grp);

    for nt in 1usize..=8 {
        let x: Vec<u16> = (0..nt * o_groups * group_in)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.5, 1.5)))
            .collect();
        let bx = upload_slice(&rt, &x);
        let by = upload_slice(&rt, &vec![0u16; nt * total_rows]);
        let pipe = rt
            .library_pipeline(&lib, &format!("laminar_grouped_fp8_4r_h4_bf16_t{nt}"))
            .expect("grouped fp8 4r_h4 pipeline");
        let params = LaminarGroupedFp84rH4Params {
            o_groups: o_groups as u32,
            o_rank: o_rank as u32,
            group_in: group_in as u32,
            s_stride: sr_g as u32,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&bx, &bw_g, &bsc_g, &by],
            as_bytes(&params),
            [(o_rank as u32).div_ceil(16), 1, o_groups as u32],
            [128, 1, 1],
            1,
        )
        .expect("dispatch grouped fp8 4r_h4");

        let got = read_bf16_as_f64(&by, nt * total_rows);
        let mut expected = vec![0.0f64; nt * total_rows];
        for mi in 0..nt {
            for g in 0..o_groups {
                for r in 0..o_rank {
                    let out_n = g * o_rank + r;
                    let mut acc = 0.0f64;
                    for ki in 0..group_in {
                        let xv =
                            bf16_bits_to_f64(x[mi * (o_groups * group_in) + g * group_in + ki]);
                        let wv = f64::from(e4m3_to_f32_alu(w_grp[out_n * group_in + ki]));
                        let sv = ue8m0_to_f64(sc_grp[(out_n / 32) * sr_g + (ki / 32)]);
                        acc += xv * wv * sv;
                    }
                    expected[mi * total_rows + out_n] = acc;
                }
            }
        }
        assert_fp64_parity(
            &format!("grouped_fp8_4r_h4_t{nt}"),
            &got,
            &expected,
            0.2,
            0.025,
        );
    }

    // 4. Shared Gate+Up+SwiGLU 2r_h4 FP8 (t1..t8)
    let n_gu = 35usize; // odd to test ok1 tail
    let k_gu = 128usize;
    let sr_gu = k_gu / 32;
    let w1: Vec<u8> = (0..n_gu * k_gu)
        .map(|_| {
            let b = (rng.next_u32() & 0xFF) as u8;
            if (b & 0x7F) >= 120 { b & 0xBF } else { b }
        })
        .collect();
    let s1: Vec<u8> = (0..n_gu.div_ceil(32) * sr_gu)
        .map(|_| (115 + (rng.next_u32() % 8)) as u8)
        .collect();
    let w3: Vec<u8> = (0..n_gu * k_gu)
        .map(|_| {
            let b = (rng.next_u32() & 0xFF) as u8;
            if (b & 0x7F) >= 120 { b & 0xBF } else { b }
        })
        .collect();
    let s3: Vec<u8> = (0..n_gu.div_ceil(32) * sr_gu)
        .map(|_| (115 + (rng.next_u32() % 8)) as u8)
        .collect();
    let bw1 = upload_slice(&rt, &w1);
    let bs1 = upload_slice(&rt, &s1);
    let bw3 = upload_slice(&rt, &w3);
    let bs3 = upload_slice(&rt, &s3);

    for nt in 1usize..=8 {
        let limit = if nt % 2 == 0 { 7.0f32 } else { 0.0f32 };
        let x: Vec<u16> = (0..nt * k_gu)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.2, 1.2)))
            .collect();
        let bx = upload_slice(&rt, &x);
        let by = upload_slice(&rt, &vec![0u16; nt * n_gu]);
        let pipe = rt
            .library_pipeline(
                &lib,
                &format!("laminar_fp8_gate_up_swiglu_2r_h4_bf16_t{nt}"),
            )
            .expect("fp8 gate_up 2r_h4 pipeline");
        let params = LaminarFp8GateUp2rH4Params {
            n: n_gu as u32,
            k: k_gu as u32,
            s_stride: sr_gu as u32,
            limit,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[&bx, &bw1, &bs1, &bw3, &bs3, &by],
            as_bytes(&params),
            [(n_gu as u32).div_ceil(8), 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch fp8 gate_up 2r_h4");

        let got = read_bf16_as_f64(&by, nt * n_gu);
        let mut expected = vec![0.0f64; nt * n_gu];
        for mi in 0..nt {
            for ni in 0..n_gu {
                let mut g = 0.0f64;
                let mut u = 0.0f64;
                for ki in 0..k_gu {
                    let xv = bf16_bits_to_f64(x[mi * k_gu + ki]);
                    let sb = (ni / 32) * sr_gu + (ki / 32);
                    g += xv * f64::from(e4m3_to_f32_alu(w1[ni * k_gu + ki])) * ue8m0_to_f64(s1[sb]);
                    u += xv * f64::from(e4m3_to_f32_alu(w3[ni * k_gu + ki])) * ue8m0_to_f64(s3[sb]);
                }
                let (gc, uc) = if limit > 0.0 {
                    let lim = f64::from(limit);
                    (g.clamp(-lim, lim), u.clamp(-lim, lim))
                } else {
                    (g, u)
                };
                expected[mi * n_gu + ni] = (gc / (1.0 + (-gc).exp())) * uc;
            }
        }
        assert_fp64_parity(
            &format!("fp8_gate_up_2r_h4_t{nt}_lim{limit}"),
            &got,
            &expected,
            0.2,
            0.03,
        );
    }

    // 5. Fused T=1 4r_h4 Rowwise INT8 GEMV + F32 Base Logits Add
    let n_i8 = 70usize; // non-multiple of 16 and 4 to test tail ok1..ok3
    let k_i8 = 256usize;
    let x_i8: Vec<u16> = (0..k_i8)
        .map(|_| f32_to_bf16_bits(rng.next_f32(-1.5, 1.5)))
        .collect();
    let w_i8: Vec<i8> = (0..n_i8 * k_i8)
        .map(|_| ((rng.next_u32() % 255).cast_signed() - 127) as i8)
        .collect();
    let sc_i8: Vec<f32> = (0..n_i8).map(|_| rng.next_f32(0.005, 0.05)).collect();
    let base_f32: Vec<f32> = (0..n_i8).map(|_| rng.next_f32(-5.0, 5.0)).collect();
    let bx_i8 = upload_slice(&rt, &x_i8);
    let bw_i8 = upload_slice(&rt, &w_i8);
    let bsc_i8 = upload_slice(&rt, &sc_i8);
    let b_base = upload_slice(&rt, &base_f32);
    let by_i8 = upload_slice(&rt, &vec![0.0f32; n_i8]);
    let pipe_i8 = rt
        .library_pipeline(&lib, "laminar_gemv_int8_rowwise_add_base_f32")
        .expect("int8 add_base pipeline");
    let params_i8 = LaminarInt8RowwiseAddBaseParams {
        n: n_i8 as u32,
        k: k_i8 as u32,
    };
    rt.dispatch_device_buffers(
        &pipe_i8,
        &[&bx_i8, &bw_i8, &bsc_i8, &b_base, &by_i8],
        as_bytes(&params_i8),
        [(n_i8 as u32).div_ceil(16), 1, 1],
        [128, 1, 1],
        1,
    )
    .expect("dispatch int8 add_base");

    let got_i8 = read_f32_as_f64(&by_i8, n_i8);
    let mut exp_i8 = vec![0.0f64; n_i8];
    for ni in 0..n_i8 {
        let mut dot = 0.0f64;
        for ki in 0..k_i8 {
            dot += bf16_bits_to_f64(x_i8[ki]) * f64::from(w_i8[ni * k_i8 + ki]);
        }
        exp_i8[ni] = f64::from(base_f32[ni]) + dot * f64::from(sc_i8[ni]);
    }
    assert_fp64_parity(
        "gemv_int8_rowwise_add_base_f32",
        &got_i8,
        &exp_i8,
        0.05,
        0.01,
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Exercises laminar_fwht256_bf16_to_f16 and T16 K=2,3 Quad-LUT verify (BC=1..8 + 10, BF16 & F16 inputs) vs FP64 oracles."
)]
fn test_live_metal4_t16_verify_and_fwht256_f16_fp64_parity() {
    let Some((_dir, rt)) = init_metal4_runtime() else {
        return;
    };
    let spec = CanonicalBundleSpec::full();
    let msl = emit_canonical_metal4_fast_paths_source(&spec).expect("emit standalone Metal 4");
    let lib = rt
        .compile_library_with_version(&msl, MetalLanguageVersion::Auto)
        .expect("compile Metal 4 library");

    let mut rng = Rng::new(0x5431_3656_4552_4946);

    // 1. Standalone parity check for `laminar_fwht256_bf16_to_f16`
    let fwht_rows = 5usize;
    let fwht_k = 512usize;
    let fwht_in: Vec<u16> = (0..fwht_rows * fwht_k)
        .map(|_| f32_to_bf16_bits(rng.next_f32(-1.5, 1.5)))
        .collect();
    let b_fwht_in = upload_slice(&rt, &fwht_in);
    let b_fwht_out = upload_slice(&rt, &vec![0u16; fwht_rows * fwht_k]);
    let pipe_fwht = rt
        .library_pipeline(&lib, "laminar_fwht256_bf16_to_f16")
        .expect("fwht256_bf16_to_f16 pipeline");
    let fwht_params = LaminarFwht256Params {
        rows: fwht_rows as u32,
        k: fwht_k as u32,
    };
    rt.dispatch_device_buffers(
        &pipe_fwht,
        &[&b_fwht_in, &b_fwht_out],
        as_bytes(&fwht_params),
        [(fwht_k / 256) as u32, fwht_rows as u32, 1],
        [32, 1, 1],
        1,
    )
    .expect("dispatch fwht256_bf16_to_f16");

    let got_fwht = read_f16_as_f64(&b_fwht_out, fwht_rows * fwht_k);
    let mut exp_fwht = vec![0.0f64; fwht_rows * fwht_k];
    for r in 0..fwht_rows {
        for ch in 0..(fwht_k / 256) {
            let mut buf = [0.0f64; 256];
            for i in 0..256 {
                buf[i] = bf16_bits_to_f64(fwht_in[r * fwht_k + ch * 256 + i]);
            }
            fwht256_in_place_f64(&mut buf);
            for i in 0..256 {
                exp_fwht[r * fwht_k + ch * 256 + i] = buf[i];
            }
        }
    }
    assert_fp64_parity("fwht256_bf16_to_f16", &got_fwht, &exp_fwht, 0.01, 0.005);

    // 2. T16 K=2 and K=3 Quad-LUT Verify (BC = 1..=8 + BC = 10 to hit every hot/cold branch)
    //    Tested with BOTH BF16 inputs and F16 inputs (produced via laminar_fwht256_bf16_to_f16).
    let bc_list: [usize; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 10];
    let total_slots: usize = bc_list.iter().sum(); // 46 slots
    let topk = 2usize;
    let num_tokens = total_slots / topk; // 23 tokens
    let num_experts = bc_list.len();
    let hidden_dim = 256usize;
    let inter_dim = 256usize; // W2 requires inter_dim % 256 == 0
    let latent_dim = 34usize; // non-multiple of 4 to test W2 tail rem_d
    let group_shift = 5u32; // group_size = 32
    let swiglu_limit = 7.0f32;

    let mut csr_offsets = Vec::with_capacity(num_experts + 1);
    let mut acc_off = 0u32;
    csr_offsets.push(0u32);
    for &bc in &bc_list {
        acc_off += bc as u32;
        csr_offsets.push(acc_off);
    }
    let unique_expert_ids: Vec<u32> = (0..num_experts as u32).collect();
    // Permuted tok-slot mapping across tokens & slots
    let sorted_tok_slot: Vec<u32> = (0..total_slots)
        .map(|i| ((i * 7 + 3) % total_slots) as u32)
        .collect();
    let num_unique = [num_experts as u32];
    let topk_weights: Vec<f32> = (0..total_slots).map(|_| rng.next_f32(0.15, 0.85)).collect();
    let x_raw_bf16: Vec<u16> = (0..num_tokens * hidden_dim)
        .map(|_| f32_to_bf16_bits(rng.next_f32(-1.2, 1.2)))
        .collect();

    // Rotate x_raw_bf16 via FP64 -> BF16 (for BF16 variant) and via GPU fwht256_bf16_to_f16 (for F16 variant)
    let mut x_rot_f64 = vec![0.0f64; num_tokens * hidden_dim];
    let mut x_rot_bf16 = vec![0u16; num_tokens * hidden_dim];
    for t in 0..num_tokens {
        let mut buf = [0.0f64; 256];
        for c in 0..256 {
            buf[c] = bf16_bits_to_f64(x_raw_bf16[t * hidden_dim + c]);
        }
        fwht256_in_place_f64(&mut buf);
        for c in 0..256 {
            x_rot_f64[t * hidden_dim + c] = buf[c];
            x_rot_bf16[t * hidden_dim + c] = f32_to_bf16_bits(buf[c] as f32);
        }
    }
    let b_x_raw = upload_slice(&rt, &x_raw_bf16);
    let b_x_rot_bf16 = upload_slice(&rt, &x_rot_bf16);
    let b_x_rot_f16 = upload_slice(&rt, &vec![0u16; num_tokens * hidden_dim]);
    rt.dispatch_device_buffers(
        &pipe_fwht,
        &[&b_x_raw, &b_x_rot_f16],
        as_bytes(&LaminarFwht256Params {
            rows: num_tokens as u32,
            k: hidden_dim as u32,
        }),
        [(hidden_dim / 256) as u32, num_tokens as u32, 1],
        [32, 1, 1],
        1,
    )
    .expect("dispatch fwht x_rot_f16");

    let b_uid = upload_slice(&rt, &unique_expert_ids);
    let b_csr = upload_slice(&rt, &csr_offsets);
    let b_sts = upload_slice(&rt, &sorted_tok_slot);
    let b_nu = upload_slice(&rt, &num_unique);
    let b_tw = upload_slice(&rt, &topk_weights);

    for k_bits in [2u32, 3u32] {
        let ch_bytes = (16 * k_bits) as usize;
        let rb_h = (hidden_dim / 256) * ch_bytes;
        let rs_h = hidden_dim >> group_shift;
        let rb_i = (inter_dim / 256) * ch_bytes;
        let rs_i = inter_dim >> group_shift;

        let w_gate_q: Vec<u8> = (0..num_experts * inter_dim * rb_h)
            .map(|_| (rng.next_u32() & 0xFF) as u8)
            .collect();
        let w_gate_s: Vec<u16> = (0..num_experts * inter_dim * rs_h)
            .map(|_| f32_to_f16_bits(rng.next_f32(0.05, 0.25)))
            .collect();
        let w_up_q: Vec<u8> = (0..num_experts * inter_dim * rb_h)
            .map(|_| (rng.next_u32() & 0xFF) as u8)
            .collect();
        let w_up_s: Vec<u16> = (0..num_experts * inter_dim * rs_h)
            .map(|_| f32_to_f16_bits(rng.next_f32(0.05, 0.25)))
            .collect();
        let w2_q: Vec<u8> = (0..num_experts * latent_dim * rb_i)
            .map(|_| (rng.next_u32() & 0xFF) as u8)
            .collect();
        let w2_s: Vec<u16> = (0..num_experts * latent_dim * rs_i)
            .map(|_| f32_to_f16_bits(rng.next_f32(0.05, 0.25)))
            .collect();

        let qlut = build_t16_metal_lut_bytes(k_bits);
        let b_wgq = upload_slice(&rt, &w_gate_q);
        let b_wgs = upload_slice(&rt, &w_gate_s);
        let b_wuq = upload_slice(&rt, &w_up_q);
        let b_wus = upload_slice(&rt, &w_up_s);
        let b_w2q = upload_slice(&rt, &w2_q);
        let b_w2s = upload_slice(&rt, &w2_s);
        let b_qlut = upload_slice(&rt, &qlut);

        // FP64 reference oracle for GU and W2
        let mut ref_eh = vec![0.0f64; total_slots * inter_dim];
        let mut ref_eh_rot = vec![0.0f64; total_slots * inter_dim];
        let mut ref_eh_rot_bf16 = vec![0u16; total_slots * inter_dim];
        let mut ref_slot_out = vec![0.0f64; total_slots * latent_dim];

        for u in 0..num_experts {
            let e = unique_expert_ids[u] as usize;
            let lo = csr_offsets[u] as usize;
            let hi = csr_offsets[u + 1] as usize;
            let wg: Vec<Vec<f64>> = (0..inter_dim)
                .map(|n| {
                    let er = e * inter_dim + n;
                    t16_dequant_row_f64(
                        &w_gate_q[er * rb_h..(er + 1) * rb_h],
                        &w_gate_s[er * rs_h..(er + 1) * rs_h],
                        k_bits,
                        hidden_dim,
                        group_shift,
                    )
                })
                .collect();
            let wu: Vec<Vec<f64>> = (0..inter_dim)
                .map(|n| {
                    let er = e * inter_dim + n;
                    t16_dequant_row_f64(
                        &w_up_q[er * rb_h..(er + 1) * rb_h],
                        &w_up_s[er * rs_h..(er + 1) * rs_h],
                        k_bits,
                        hidden_dim,
                        group_shift,
                    )
                })
                .collect();
            let w2: Vec<Vec<f64>> = (0..latent_dim)
                .map(|d| {
                    let er = e * latent_dim + d;
                    t16_dequant_row_f64(
                        &w2_q[er * rb_i..(er + 1) * rb_i],
                        &w2_s[er * rs_i..(er + 1) * rs_i],
                        k_bits,
                        inter_dim,
                        group_shift,
                    )
                })
                .collect();

            for &ts_u32 in &sorted_tok_slot[lo..hi] {
                let ts = ts_u32 as usize;
                let tok = ts / topk;
                let mut eh_row = [0.0f64; 256];
                for n in 0..inter_dim {
                    let mut gv = 0.0f64;
                    let mut uv = 0.0f64;
                    for c in 0..hidden_dim {
                        let xv = x_rot_f64[tok * hidden_dim + c];
                        gv += xv * wg[n][c];
                        uv += xv * wu[n][c];
                    }
                    let lim = f64::from(swiglu_limit);
                    let gv = gv.min(lim);
                    let uv = uv.clamp(-lim, lim);
                    let sw = (gv / (1.0 + (-gv).exp())) * uv;
                    let sw_bf16 = bf16_bits_to_f64(f32_to_bf16_bits(sw as f32));
                    ref_eh[ts * inter_dim + n] = sw_bf16;
                    eh_row[n] = sw_bf16;
                }
                fwht256_in_place_f64(&mut eh_row);
                for n in 0..inter_dim {
                    ref_eh_rot[ts * inter_dim + n] = eh_row[n];
                    ref_eh_rot_bf16[ts * inter_dim + n] = f32_to_bf16_bits(eh_row[n] as f32);
                }
                let tw = f64::from(topk_weights[ts]);
                for d in 0..latent_dim {
                    let mut acc = 0.0f64;
                    for n in 0..inter_dim {
                        acc += ref_eh_rot[ts * inter_dim + n] * w2[d][n];
                    }
                    ref_slot_out[ts * latent_dim + d] = acc * tw;
                }
            }
        }

        let gu_params = LaminarT16VerifyGuParams {
            num_tokens: num_tokens as u32,
            topk: topk as u32,
            hidden_dim: hidden_dim as u32,
            inter_dim: inter_dim as u32,
            group_shift,
            swiglu_limit,
        };
        let w2_params = LaminarT16VerifyW2Params {
            num_tokens: num_tokens as u32,
            topk: topk as u32,
            latent_dim: latent_dim as u32,
            hidden_dim: inter_dim as u32,
            group_shift,
        };

        for (suffix, is_f16) in [("", false), ("_f16", true)] {
            let b_eh = upload_slice(&rt, &vec![0u16; total_slots * inter_dim]);
            let pipe_gu = rt
                .library_pipeline(
                    &lib,
                    &format!("laminar_t16_k{k_bits}_gu_verify_quad_r2{suffix}"),
                )
                .expect("t16 verify gu pipeline");
            let x_buf = if is_f16 { &b_x_rot_f16 } else { &b_x_rot_bf16 };
            rt.dispatch_device_buffers(
                &pipe_gu,
                &[
                    x_buf, &b_uid, &b_csr, &b_sts, &b_nu, &b_wgq, &b_wgs, &b_wuq, &b_wus, &b_qlut,
                    &b_eh,
                ],
                as_bytes(&gu_params),
                [(inter_dim as u32).div_ceil(8), num_experts as u32, 1],
                [128, 1, 1],
                1,
            )
            .expect("dispatch t16 verify gu");

            let got_eh = read_bf16_as_f64(&b_eh, total_slots * inter_dim);
            assert_fp64_parity(
                &format!("t16_k{k_bits}_gu_verify_quad_r2{suffix}"),
                &got_eh,
                &ref_eh,
                0.2,
                0.03,
            );

            // Feed rotated expert_hidden into W2 (via GPU fwht256_bf16_to_f16 for f16 variant)
            let b_eh_rot_f16 = upload_slice(&rt, &vec![0u16; total_slots * inter_dim]);
            let b_eh_rot_bf16 = upload_slice(&rt, &ref_eh_rot_bf16);
            if is_f16 {
                rt.dispatch_device_buffers(
                    &pipe_fwht,
                    &[&b_eh, &b_eh_rot_f16],
                    as_bytes(&LaminarFwht256Params {
                        rows: total_slots as u32,
                        k: inter_dim as u32,
                    }),
                    [(inter_dim / 256) as u32, total_slots as u32, 1],
                    [32, 1, 1],
                    1,
                )
                .expect("dispatch fwht eh_rot_f16");
            }
            let b_slot_out = upload_slice(&rt, &vec![0u16; total_slots * latent_dim]);
            let pipe_w2 = rt
                .library_pipeline(
                    &lib,
                    &format!("laminar_t16_k{k_bits}_w2_ep_verify_quad_r4{suffix}"),
                )
                .expect("t16 verify w2 pipeline");
            let eh_rot_buf = if is_f16 {
                &b_eh_rot_f16
            } else {
                &b_eh_rot_bf16
            };
            rt.dispatch_device_buffers(
                &pipe_w2,
                &[
                    eh_rot_buf,
                    &b_tw,
                    &b_uid,
                    &b_csr,
                    &b_sts,
                    &b_nu,
                    &b_w2q,
                    &b_w2s,
                    &b_qlut,
                    &b_slot_out,
                ],
                as_bytes(&w2_params),
                [(latent_dim as u32).div_ceil(16), num_experts as u32, 1],
                [128, 1, 1],
                1,
            )
            .expect("dispatch t16 verify w2");

            let got_slot = read_bf16_as_f64(&b_slot_out, total_slots * latent_dim);
            assert_fp64_parity(
                &format!("t16_k{k_bits}_w2_ep_verify_quad_r4{suffix}"),
                &got_slot,
                &ref_slot_out,
                0.25,
                0.035,
            );
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Exercises macro-fused mhc_post_and_pre_rmsnorm_hc4_bf16 (1- & 2-branch, normal & >8192) and wkv_norm_rope_swa_nvfp4_hd512 vs FP64 oracles."
)]
fn test_live_metal4_macro_fused_fp64_parity() {
    let Some((_dir, rt)) = init_metal4_runtime() else {
        return;
    };
    let spec = CanonicalBundleSpec::full();
    let msl = emit_canonical_metal4_fast_paths_source(&spec).expect("emit standalone Metal 4");
    let lib = rt
        .compile_library_with_version(&msl, MetalLanguageVersion::Auto)
        .expect("compile Metal 4 library");

    let mut rng = Rng::new(0x4D41_4352_4F46_5553);

    // 1. `laminar_mhc_post_and_pre_rmsnorm_hc4_bf16`:
    //    test 1-branch & 2-branch, normal dim (1280 <= 8192) AND reload path (8704 > 8192).
    let pipe_mhc = rt
        .library_pipeline(&lib, "laminar_mhc_post_and_pre_rmsnorm_hc4_bf16")
        .expect("mhc macro fused pipeline");
    let eps = 1e-6f32;
    for (dim, has_branch_b) in [(1280usize, false), (1280usize, true), (8704usize, true)] {
        let n_tokens = 3usize;
        let h_in: Vec<u16> = (0..n_tokens * 4 * dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.5, 1.5)))
            .collect();
        let branch_a: Vec<u16> = (0..n_tokens * dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.0, 1.0)))
            .collect();
        let branch_b: Vec<u16> = (0..n_tokens * dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.0, 1.0)))
            .collect();
        let post: Vec<f32> = (0..n_tokens * 4).map(|_| rng.next_f32(-0.5, 1.5)).collect();
        let comb: Vec<f32> = (0..n_tokens * 16)
            .map(|_| rng.next_f32(-0.4, 0.8))
            .collect();
        let pre_mix: Vec<f32> = (0..n_tokens * 4).map(|_| rng.next_f32(0.1, 0.9)).collect();
        let norm_w: Vec<u16> = (0..dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(0.5, 1.5)))
            .collect();

        let bh_in = upload_slice(&rt, &h_in);
        let b_bra = upload_slice(&rt, &branch_a);
        let b_brb = upload_slice(&rt, &branch_b);
        let b_post = upload_slice(&rt, &post);
        let b_comb = upload_slice(&rt, &comb);
        let b_pre = upload_slice(&rt, &pre_mix);
        let b_nw = upload_slice(&rt, &norm_w);
        let bh_out = upload_slice(&rt, &vec![0u16; n_tokens * 4 * dim]);
        let bx_out = upload_slice(&rt, &vec![0u16; n_tokens * dim]);

        let params = LaminarMhcPostPreRmsParams {
            n_tokens: n_tokens as u32,
            dim: dim as u32,
            has_branch_b: u32::from(has_branch_b),
            eps,
        };
        rt.dispatch_device_buffers(
            &pipe_mhc,
            &[
                &bh_in, &b_bra, &b_brb, &b_post, &b_comb, &b_pre, &b_nw, &bh_out, &bx_out,
            ],
            as_bytes(&params),
            [n_tokens as u32, 1, 1],
            [256, 1, 1],
            1,
        )
        .expect("dispatch mhc_post_and_pre_rmsnorm");

        let got_h = read_bf16_as_f64(&bh_out, n_tokens * 4 * dim);
        let got_x = read_bf16_as_f64(&bx_out, n_tokens * dim);

        let mut exp_h = vec![0.0f64; n_tokens * 4 * dim];
        let mut exp_x = vec![0.0f64; n_tokens * dim];
        for t in 0..n_tokens {
            let mut pre_vec = vec![0.0f64; dim];
            let mut ss = 0.0f64;
            for d in 0..dim {
                let mut br = bf16_bits_to_f64(branch_a[t * dim + d]);
                if has_branch_b {
                    br += bf16_bits_to_f64(branch_b[t * dim + d]);
                }
                let mut r = [0.0f64; 4];
                for s in 0..4 {
                    r[s] = bf16_bits_to_f64(h_in[(t * 4 + s) * dim + d]);
                }
                let mut o = [0.0f64; 4];
                for j in 0..4 {
                    let mut val = br * f64::from(post[t * 4 + j]);
                    for s in 0..4 {
                        val += r[s] * f64::from(comb[t * 16 + s * 4 + j]);
                    }
                    let o_bf = bf16_bits_to_f64(f32_to_bf16_bits(val as f32));
                    o[j] = o_bf;
                    exp_h[(t * 4 + j) * dim + d] = o_bf;
                }
                let mut pv = 0.0f64;
                for j in 0..4 {
                    pv += o[j] * f64::from(pre_mix[t * 4 + j]);
                }
                let pv_bf = bf16_bits_to_f64(f32_to_bf16_bits(pv as f32));
                pre_vec[d] = pv_bf;
                ss += pv_bf * pv_bf;
            }
            let inv = 1.0 / (ss / (dim as f64) + f64::from(eps)).sqrt();
            for d in 0..dim {
                exp_x[t * dim + d] = (pre_vec[d] * inv) * bf16_bits_to_f64(norm_w[d]);
            }
        }
        assert_fp64_parity(
            &format!("mhc_post_pre_rmsnorm_h_d{dim}_b{has_branch_b}"),
            &got_h,
            &exp_h,
            0.03,
            0.015,
        );
        assert_fp64_parity(
            &format!("mhc_post_pre_rmsnorm_x_d{dim}_b{has_branch_b}"),
            &got_x,
            &exp_x,
            0.03,
            0.015,
        );
    }

    // 2. `laminar_wkv_norm_rope_swa_nvfp4_hd512`:
    //    Tests RMSNorm + tail interleaved RoPE [448..512) + block-16 NVFP4 quant + ring wrap + undo + stage.
    let pipe_wkv = rt
        .library_pipeline(&lib, "laminar_wkv_norm_rope_swa_nvfp4_hd512")
        .expect("wkv_norm_rope_swa_nvfp4 pipeline");
    let n_rows = 4usize;
    let hd = 512usize;
    let rope_dim = 64usize;
    let win_size = 6usize;
    let start_pos = 4usize; // wraps slots 4, 5, 0, 1
    let stage_row_offset = 2usize;

    let wkv_raw: Vec<u16> = (0..n_rows * hd)
        .map(|_| f32_to_bf16_bits(rng.next_f32(-2.0, 2.0)))
        .collect();
    let kv_norm_w: Vec<u16> = (0..hd)
        .map(|_| f32_to_bf16_bits(rng.next_f32(0.5, 1.5)))
        .collect();
    let (cos_tbl, sin_tbl) = build_rope_tables(32, rope_dim);
    let pos_ids: Vec<u32> = (0..n_rows).map(|t| (start_pos + t) as u32).collect();

    // Seed ring with distinctive pre-existing bytes to verify undo captures them bit-for-bit!
    let ring_q_init: Vec<u8> = (0..win_size * 256)
        .map(|i| ((i * 37 + 11) & 0xFF) as u8)
        .collect();
    let ring_s_init: Vec<u8> = (0..win_size * 32).map(|i| (32 + (i % 40)) as u8).collect();

    let b_wkv = upload_slice(&rt, &wkv_raw);
    let b_kvnw = upload_slice(&rt, &kv_norm_w);
    let b_cos = upload_slice(&rt, &cos_tbl);
    let b_sin = upload_slice(&rt, &sin_tbl);
    let b_pos = upload_slice(&rt, &pos_ids);
    let b_rq = upload_slice(&rt, &ring_q_init);
    let b_rs = upload_slice(&rt, &ring_s_init);
    let b_uq = upload_slice(&rt, &vec![0u8; n_rows * 256]);
    let b_us = upload_slice(&rt, &vec![0u8; n_rows * 32]);
    let b_sq = upload_slice(&rt, &vec![0u8; (stage_row_offset + n_rows) * 256]);
    let b_ss = upload_slice(&rt, &vec![0u8; (stage_row_offset + n_rows) * 32]);

    let params_wkv = LaminarWkvNormRopeSwaNvfp4Params {
        n_rows: n_rows as u32,
        head_dim: hd as u32,
        rope_dim: rope_dim as u32,
        start_pos: start_pos as u32,
        win_size: win_size as u32,
        write_ring: 1,
        record_undo: 1,
        do_stage: 1,
        stage_row_offset: stage_row_offset as u32,
        eps,
    };
    rt.dispatch_device_buffers(
        &pipe_wkv,
        &[
            &b_wkv, &b_kvnw, &b_cos, &b_sin, &b_pos, &b_rq, &b_rs, &b_uq, &b_us, &b_sq, &b_ss,
        ],
        as_bytes(&params_wkv),
        [n_rows as u32, 1, 1],
        [256, 1, 1],
        1,
    )
    .expect("dispatch wkv_norm_rope_swa_nvfp4");

    let ring_q_after = b_rq.as_bytes();
    let ring_s_after = b_rs.as_bytes();
    let undo_q_after = b_uq.as_bytes();
    let undo_s_after = b_us.as_bytes();
    let stage_q_after = b_sq.as_bytes();
    let stage_s_after = b_ss.as_bytes();

    for t in 0..n_rows {
        let slot = (start_pos + t) % win_size;
        // 1. Undo must exactly equal pre-existing ring row
        assert_eq!(
            &undo_q_after[t * 256..(t + 1) * 256],
            &ring_q_init[slot * 256..(slot + 1) * 256],
            "undo_q mismatch at row {t}"
        );
        assert_eq!(
            &undo_s_after[t * 32..(t + 1) * 32],
            &ring_s_init[slot * 32..(slot + 1) * 32],
            "undo_s mismatch at row {t}"
        );
        // 2. Stage row must bit-for-bit match updated ring row
        let sr = stage_row_offset + t;
        assert_eq!(
            &stage_q_after[sr * 256..(sr + 1) * 256],
            &ring_q_after[slot * 256..(slot + 1) * 256],
            "stage_q vs ring_q mismatch at row {t}"
        );
        assert_eq!(
            &stage_s_after[sr * 32..(sr + 1) * 32],
            &ring_s_after[slot * 32..(slot + 1) * 32],
            "stage_s vs ring_s mismatch at row {t}"
        );

        // 3. Dequantize ring row and verify against FP64 RMSNorm + tail interleaved RoPE oracle
        let mut deq = vec![0.0f64; hd];
        for b in 0..32usize {
            let sc = f64::from(e4m3_to_f32_alu(ring_s_after[slot * 32 + b] & 0x7F));
            for j in 0..8usize {
                let packed = ring_q_after[slot * 256 + b * 8 + j];
                deq[b * 16 + j * 2] = e2m1_nib_to_f64(packed & 0x0F) * sc;
                deq[b * 16 + j * 2 + 1] = e2m1_nib_to_f64(packed >> 4) * sc;
            }
        }
        let mut ss = 0.0f64;
        for d in 0..hd {
            let v = bf16_bits_to_f64(wkv_raw[t * hd + d]);
            ss += v * v;
        }
        let inv = 1.0 / (ss / (hd as f64) + f64::from(eps)).sqrt();
        let mut exp_row = vec![0.0f64; hd];
        for d in 0..hd {
            let normed =
                (bf16_bits_to_f64(wkv_raw[t * hd + d]) * inv) * bf16_bits_to_f64(kv_norm_w[d]);
            exp_row[d] = bf16_bits_to_f64(f32_to_bf16_bits(normed as f32));
        }
        let rope_start = hd - rope_dim;
        let half_rope = rope_dim / 2;
        let pos = pos_ids[t] as usize;
        for pair in 0..half_rope {
            let idx0 = rope_start + pair * 2;
            let a = exp_row[idx0];
            let b = exp_row[idx0 + 1];
            let c = f64::from(cos_tbl[pos * half_rope + pair]);
            let s = f64::from(sin_tbl[pos * half_rope + pair]);
            exp_row[idx0] = a * c - b * s;
            exp_row[idx0 + 1] = a * s + b * c;
        }

        // Check cosine similarity > 0.99 and per-block bounded NVFP4 quantization error
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for d in 0..hd {
            dot += deq[d] * exp_row[d];
            na += deq[d] * deq[d];
            nb += exp_row[d] * exp_row[d];
        }
        let cos_sim = dot / (na.sqrt() * nb.sqrt());
        assert!(
            cos_sim > 0.99,
            "wkv_norm_rope_swa_nvfp4 row {t} cosine similarity too low: {cos_sim:.6}"
        );
        // Also verify tail RoPE region specifically has cosine similarity > 0.99!
        let mut r_dot = 0.0f64;
        let mut r_na = 0.0f64;
        let mut r_nb = 0.0f64;
        for d in rope_start..hd {
            r_dot += deq[d] * exp_row[d];
            r_na += deq[d] * deq[d];
            r_nb += exp_row[d] * exp_row[d];
        }
        let rope_cos = r_dot / (r_na.sqrt() * r_nb.sqrt());
        assert!(
            rope_cos > 0.99,
            "wkv_norm_rope_swa_nvfp4 row {t} tail RoPE cosine similarity too low: {rope_cos:.6}"
        );
    }
}

#[test]
#[expect(
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "parity test covers verify/prefill/CSR F16 vs UE4M4 kernels in one fixture"
)]
fn metal4_t16_ue4m4_scale_bit_exact_parity() {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CsrGuParams {
        num_tokens: u32,
        topk: u32,
        hidden_dim: u32,
        inter_dim: u32,
        group_shift: u32,
        swiglu_limit: f32,
        pre_rotated: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CsrW2Params {
        num_tokens: u32,
        topk: u32,
        latent_dim: u32,
        hidden_dim: u32,
        group_shift: u32,
        pre_rotated: u32,
    }

    // 1. Pure-Rust UE4M4 codec roundtrip across all 256 byte values.
    assert_eq!(t16_ue4m4_to_f16_bits(0), 0);
    assert_eq!(t16_ue4m4_to_f32(0), 0.0);
    for b in 1u8..=255 {
        let f = t16_ue4m4_to_f32(b);
        assert!(f > 0.0 && f.is_finite(), "invalid ue4m4({b})={f}");
        assert_eq!(
            t16_f32_to_ue4m4(f),
            b,
            "UE4M4 roundtrip mismatch for b={b}, f={f}"
        );
    }

    let Some((_dir, rt)) = init_metal4_runtime() else {
        return;
    };
    let spec = CanonicalBundleSpec::full();
    let m4_src = emit_canonical_metal4_fast_paths_source(&spec).expect("emit standalone Metal 4");
    let lib_m4 = rt
        .compile_library_with_version(&m4_src, MetalLanguageVersion::Auto)
        .expect("compile Metal 4 library");
    let core_src = emit_canonical_decoder_metal_source(&spec).expect("emit canonical metal core");
    let lib_core = rt
        .compile_library(&core_src)
        .expect("compile canonical metal core");

    let mut rng = Rng::new(0x51a7_cafe_0044);
    let num_tokens = 6usize;
    let topk = 2usize;
    let total_slots = num_tokens * topk;
    let num_experts = 2usize;
    let hidden_dim = 512usize;
    let inter_dim = 256usize;
    let latent_dim = 64usize;
    let group_shift = 8u32;
    let swiglu_limit = 7.0f32;
    let k_bits = 3u32;
    let rb_h = (hidden_dim / 256) * (16 * k_bits as usize);
    let rs_h = hidden_dim >> group_shift;
    let rb_i = (inter_dim / 256) * (16 * k_bits as usize);
    let rs_i = inter_dim >> group_shift;

    let x_rot: Vec<u16> = (0..num_tokens * hidden_dim)
        .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
        .collect();
    let eh_rot: Vec<u16> = (0..total_slots * inter_dim)
        .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
        .collect();
    let unique_expert_ids: Vec<u32> = vec![0, 1];
    let csr_offsets: Vec<u32> = vec![0, 6, 12];
    let sorted_tok_slot: Vec<u32> = vec![0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11];
    let num_unique: Vec<u32> = vec![2];
    let topk_weights: Vec<f32> = (0..total_slots).map(|_| rng.next_f32(0.1, 0.9)).collect();

    let w_gate_q: Vec<u8> = (0..num_experts * inter_dim * rb_h)
        .map(|_| (rng.next_u32() & 0xFF) as u8)
        .collect();
    let w_up_q: Vec<u8> = (0..num_experts * inter_dim * rb_h)
        .map(|_| (rng.next_u32() & 0xFF) as u8)
        .collect();
    let w2_q: Vec<u8> = (0..num_experts * latent_dim * rb_i)
        .map(|_| (rng.next_u32() & 0xFF) as u8)
        .collect();

    let w_gate_s_u8: Vec<u8> = (0..num_experts * inter_dim * rs_h)
        .map(|_| t16_f32_to_ue4m4(rng.next_f32(0.01, 0.4)))
        .collect();
    let w_up_s_u8: Vec<u8> = (0..num_experts * inter_dim * rs_h)
        .map(|_| t16_f32_to_ue4m4(rng.next_f32(0.01, 0.4)))
        .collect();
    let w2_s_u8: Vec<u8> = (0..num_experts * latent_dim * rs_i)
        .map(|_| t16_f32_to_ue4m4(rng.next_f32(0.01, 0.4)))
        .collect();
    let w_gate_s_f16: Vec<u16> = w_gate_s_u8
        .iter()
        .map(|&b| t16_ue4m4_to_f16_bits(b))
        .collect();
    let w_up_s_f16: Vec<u16> = w_up_s_u8
        .iter()
        .map(|&b| t16_ue4m4_to_f16_bits(b))
        .collect();
    let w2_s_f16: Vec<u16> = w2_s_u8.iter().map(|&b| t16_ue4m4_to_f16_bits(b)).collect();

    let qlut = build_t16_metal_lut_bytes(k_bits);
    let plut = build_t16_metal_pair_lut_8k_raw_bytes();
    let b_x = upload_slice(&rt, &x_rot);
    let b_eh_in = upload_slice(&rt, &eh_rot);
    let b_uid = upload_slice(&rt, &unique_expert_ids);
    let b_csr = upload_slice(&rt, &csr_offsets);
    let b_sts = upload_slice(&rt, &sorted_tok_slot);
    let b_nu = upload_slice(&rt, &num_unique);
    let b_tw = upload_slice(&rt, &topk_weights);
    let b_wgq = upload_slice(&rt, &w_gate_q);
    let b_wuq = upload_slice(&rt, &w_up_q);
    let b_w2q = upload_slice(&rt, &w2_q);
    let b_wgs_f16 = upload_slice(&rt, &w_gate_s_f16);
    let b_wus_f16 = upload_slice(&rt, &w_up_s_f16);
    let b_w2s_f16 = upload_slice(&rt, &w2_s_f16);
    let b_wgs_u8 = upload_slice(&rt, &w_gate_s_u8);
    let b_wus_u8 = upload_slice(&rt, &w_up_s_u8);
    let b_w2s_u8 = upload_slice(&rt, &w2_s_u8);
    let b_qlut = upload_slice(&rt, &qlut);
    let b_plut = upload_slice(&rt, &plut);

    // 2. Verify GU + W2 Verify Quad-LUT kernels: F16 vs UE4M4 bit-exact.
    let gu_p_f16 = LaminarT16VerifyGuParams {
        num_tokens: num_tokens as u32,
        topk: topk as u32,
        hidden_dim: hidden_dim as u32,
        inter_dim: inter_dim as u32,
        group_shift,
        swiglu_limit,
    };
    let gu_p_u8 = LaminarT16VerifyGuParams {
        group_shift: group_shift | T16_SCALE_UE4M4_FLAG,
        ..gu_p_f16
    };
    let pipe_vgu = rt
        .library_pipeline(&lib_m4, "laminar_t16_k3_gu_verify_quad_r2")
        .expect("vgu");
    let out_f16 = upload_slice(&rt, &vec![0u16; total_slots * inter_dim]);
    let out_u8 = upload_slice(&rt, &vec![0u16; total_slots * inter_dim]);
    rt.dispatch_device_buffers(
        &pipe_vgu,
        &[
            &b_x, &b_uid, &b_csr, &b_sts, &b_nu, &b_wgq, &b_wgs_f16, &b_wuq, &b_wus_f16, &b_qlut,
            &out_f16,
        ],
        as_bytes(&gu_p_f16),
        [(inter_dim as u32).div_ceil(8), num_experts as u32, 1],
        [128, 1, 1],
        1,
    )
    .expect("vgu f16");
    rt.dispatch_device_buffers(
        &pipe_vgu,
        &[
            &b_x, &b_uid, &b_csr, &b_sts, &b_nu, &b_wgq, &b_wgs_u8, &b_wuq, &b_wus_u8, &b_qlut,
            &out_u8,
        ],
        as_bytes(&gu_p_u8),
        [(inter_dim as u32).div_ceil(8), num_experts as u32, 1],
        [128, 1, 1],
        1,
    )
    .expect("vgu ue4m4");
    assert_eq!(
        out_f16.as_bytes(),
        out_u8.as_bytes(),
        "verify GU F16 vs UE4M4 must be bit-exact"
    );

    let w2_p_f16 = LaminarT16VerifyW2Params {
        num_tokens: num_tokens as u32,
        topk: topk as u32,
        latent_dim: latent_dim as u32,
        hidden_dim: inter_dim as u32,
        group_shift,
    };
    let w2_p_u8 = LaminarT16VerifyW2Params {
        group_shift: group_shift | T16_SCALE_UE4M4_FLAG,
        ..w2_p_f16
    };
    let pipe_vw2 = rt
        .library_pipeline(&lib_m4, "laminar_t16_k3_w2_ep_verify_quad_r4")
        .expect("vw2");
    let so_f16 = upload_slice(&rt, &vec![0u16; total_slots * latent_dim]);
    let so_u8 = upload_slice(&rt, &vec![0u16; total_slots * latent_dim]);
    rt.dispatch_device_buffers(
        &pipe_vw2,
        &[
            &b_eh_in, &b_tw, &b_uid, &b_csr, &b_sts, &b_nu, &b_w2q, &b_w2s_f16, &b_qlut, &so_f16,
        ],
        as_bytes(&w2_p_f16),
        [(latent_dim as u32).div_ceil(16), num_experts as u32, 1],
        [128, 1, 1],
        1,
    )
    .expect("vw2 f16");
    rt.dispatch_device_buffers(
        &pipe_vw2,
        &[
            &b_eh_in, &b_tw, &b_uid, &b_csr, &b_sts, &b_nu, &b_w2q, &b_w2s_u8, &b_qlut, &so_u8,
        ],
        as_bytes(&w2_p_u8),
        [(latent_dim as u32).div_ceil(16), num_experts as u32, 1],
        [128, 1, 1],
        1,
    )
    .expect("vw2 ue4m4");
    assert_eq!(
        so_f16.as_bytes(),
        so_u8.as_bytes(),
        "verify W2 F16 vs UE4M4 must be bit-exact"
    );

    // 3. Verify Prefill GU + W2 (scalar & M4_16): F16 vs UE4M4 bit-exact.
    let x_sorted: Vec<u16> = sorted_tok_slot
        .iter()
        .flat_map(|&ts| {
            let tok = (ts as usize) / topk;
            x_rot[tok * hidden_dim..(tok + 1) * hidden_dim]
                .iter()
                .copied()
        })
        .collect();
    let b_xs = upload_slice(&rt, &x_sorted);
    for (name, grid) in [
        (
            "laminar_t16_k3_gu_prefill_sc_r2",
            [(inter_dim as u32).div_ceil(8), 2, 1],
        ),
        (
            "laminar_t16_k3_gu_prefill_m4_16",
            [(inter_dim as u32).div_ceil(32), 2, 1],
        ),
    ] {
        let Ok(pipe) = rt.library_pipeline(&lib_m4, name) else {
            continue;
        };
        let pf_f16 = LaminarT16PrefillGuParams {
            num_tokens: num_tokens as u32,
            topk: topk as u32,
            hidden_dim: hidden_dim as u32,
            inter_dim: inter_dim as u32,
            group_shift,
            swiglu_limit,
            min_bc: 1,
            max_bc_excl: 100,
            grid_z: 1,
        };
        let pf_u8 = LaminarT16PrefillGuParams {
            group_shift: group_shift | T16_SCALE_UE4M4_FLAG,
            ..pf_f16
        };
        let o1 = upload_slice(&rt, &vec![0u16; total_slots * inter_dim]);
        let o2 = upload_slice(&rt, &vec![0u16; total_slots * inter_dim]);
        rt.dispatch_device_buffers(
            &pipe,
            &[
                &b_xs, &b_uid, &b_csr, &b_sts, &b_nu, &b_wgq, &b_wgs_f16, &b_wuq, &b_wus_f16,
                &b_plut, &o1,
            ],
            as_bytes(&pf_f16),
            grid,
            [128, 1, 1],
            1,
        )
        .expect(name);
        rt.dispatch_device_buffers(
            &pipe,
            &[
                &b_xs, &b_uid, &b_csr, &b_sts, &b_nu, &b_wgq, &b_wgs_u8, &b_wuq, &b_wus_u8,
                &b_plut, &o2,
            ],
            as_bytes(&pf_u8),
            grid,
            [128, 1, 1],
            1,
        )
        .expect(name);
        assert_eq!(
            o1.as_bytes(),
            o2.as_bytes(),
            "{name} F16 vs UE4M4 must be bit-exact"
        );
    }

    for (name, grid) in [
        (
            "laminar_t16_k3_w2_prefill_ep_r4",
            [(latent_dim as u32).div_ceil(16), 2, 1],
        ),
        (
            "laminar_t16_k3_w2_prefill_m4_16",
            [(latent_dim as u32).div_ceil(32), 2, 1],
        ),
    ] {
        let Ok(pipe) = rt.library_pipeline(&lib_m4, name) else {
            continue;
        };
        let pf_f16 = LaminarT16PrefillW2Params {
            num_tokens: num_tokens as u32,
            topk: topk as u32,
            latent_dim: latent_dim as u32,
            hidden_dim: inter_dim as u32,
            group_shift,
            min_bc: 1,
            max_bc_excl: 100,
            grid_z: 1,
        };
        let pf_u8 = LaminarT16PrefillW2Params {
            group_shift: group_shift | T16_SCALE_UE4M4_FLAG,
            ..pf_f16
        };
        let o1 = upload_slice(&rt, &vec![0u16; total_slots * latent_dim]);
        let o2 = upload_slice(&rt, &vec![0u16; total_slots * latent_dim]);
        rt.dispatch_device_buffers(
            &pipe,
            &[
                &b_eh_in, &b_tw, &b_uid, &b_csr, &b_sts, &b_nu, &b_w2q, &b_w2s_f16, &b_plut, &o1,
            ],
            as_bytes(&pf_f16),
            grid,
            [128, 1, 1],
            1,
        )
        .expect(name);
        rt.dispatch_device_buffers(
            &pipe,
            &[
                &b_eh_in, &b_tw, &b_uid, &b_csr, &b_sts, &b_nu, &b_w2q, &b_w2s_u8, &b_plut, &o2,
            ],
            as_bytes(&pf_u8),
            grid,
            [128, 1, 1],
            1,
        )
        .expect(name);
        assert_eq!(
            o1.as_bytes(),
            o2.as_bytes(),
            "{name} F16 vs UE4M4 must be bit-exact"
        );
    }

    // 4. Verify canonical CSR decode GU + W2 (`laminar_moe_t16_k3_*_csr`): bit-exact.
    let pipe_cgu = rt
        .library_pipeline(&lib_core, "laminar_moe_t16_k3_gate_up_swiglu_csr")
        .expect("cgu");
    for pre_rot in [0u32, 1u32] {
        let p1 = CsrGuParams {
            num_tokens: num_tokens as u32,
            topk: topk as u32,
            hidden_dim: hidden_dim as u32,
            inter_dim: inter_dim as u32,
            group_shift,
            swiglu_limit,
            pre_rotated: pre_rot,
        };
        let p2 = CsrGuParams {
            group_shift: group_shift | T16_SCALE_UE4M4_FLAG,
            ..p1
        };
        let o1 = upload_slice(&rt, &vec![0u16; total_slots * inter_dim]);
        let o2 = upload_slice(&rt, &vec![0u16; total_slots * inter_dim]);
        rt.dispatch_device_buffers(
            &pipe_cgu,
            &[
                &b_x, &b_uid, &b_csr, &b_sts, &b_nu, &b_wgq, &b_wgs_f16, &b_wuq, &b_wus_f16,
                &b_qlut, &o1,
            ],
            as_bytes(&p1),
            [(inter_dim as u32).div_ceil(4), 2, 1],
            [128, 1, 1],
            1,
        )
        .expect("cgu f16");
        rt.dispatch_device_buffers(
            &pipe_cgu,
            &[
                &b_x, &b_uid, &b_csr, &b_sts, &b_nu, &b_wgq, &b_wgs_u8, &b_wuq, &b_wus_u8, &b_qlut,
                &o2,
            ],
            as_bytes(&p2),
            [(inter_dim as u32).div_ceil(4), 2, 1],
            [128, 1, 1],
            1,
        )
        .expect("cgu ue4m4");
        assert_eq!(
            o1.as_bytes(),
            o2.as_bytes(),
            "CSR GU (pre_rot={pre_rot}) F16 vs UE4M4 must be bit-exact"
        );
    }

    let pipe_cw2 = rt
        .library_pipeline(&lib_core, "laminar_moe_t16_k3_w2_combine_csr")
        .expect("cw2");
    for (nt, pre_rot) in [
        (1u32, 1u32),
        (1u32, 0u32),
        (num_tokens as u32, 1u32),
        (num_tokens as u32, 0u32),
    ] {
        let p1 = CsrW2Params {
            num_tokens: nt,
            topk: topk as u32,
            latent_dim: latent_dim as u32,
            hidden_dim: inter_dim as u32,
            group_shift,
            pre_rotated: pre_rot,
        };
        let p2 = CsrW2Params {
            group_shift: group_shift | T16_SCALE_UE4M4_FLAG,
            ..p1
        };
        let o1 = upload_slice(&rt, &vec![0u16; (nt as usize) * latent_dim]);
        let o2 = upload_slice(&rt, &vec![0u16; (nt as usize) * latent_dim]);
        rt.dispatch_device_buffers(
            &pipe_cw2,
            &[
                &b_eh_in, &b_tw, &b_uid, &b_csr, &b_sts, &b_nu, &b_w2q, &b_w2s_f16, &b_qlut, &o1,
            ],
            as_bytes(&p1),
            [(latent_dim as u32).div_ceil(4), nt.div_ceil(8), 1],
            [128, 1, 1],
            1,
        )
        .expect("cw2 f16");
        rt.dispatch_device_buffers(
            &pipe_cw2,
            &[
                &b_eh_in, &b_tw, &b_uid, &b_csr, &b_sts, &b_nu, &b_w2q, &b_w2s_u8, &b_qlut, &o2,
            ],
            as_bytes(&p2),
            [(latent_dim as u32).div_ceil(4), nt.div_ceil(8), 1],
            [128, 1, 1],
            1,
        )
        .expect("cw2 ue4m4");
        assert_eq!(
            o1.as_bytes(),
            o2.as_bytes(),
            "CSR W2 (nt={nt}, pre_rot={pre_rot}) F16 vs UE4M4 must be bit-exact"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Live Apple Silicon Metal 4 FP64 oracle parity test for S=10 Gaussian and S=12 Gaussian T16 across CSR, Verify, and Prefill."
)]
fn metal4_t16_gauss_s10_and_s12_fp64_parity() {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CsrGuParams {
        num_tokens: u32,
        topk: u32,
        hidden_dim: u32,
        inter_dim: u32,
        group_shift: u32,
        swiglu_limit: f32,
        pre_rotated: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CsrW2Params {
        num_tokens: u32,
        topk: u32,
        latent_dim: u32,
        hidden_dim: u32,
        group_shift: u32,
        pre_rotated: u32,
    }

    let Some((_dir, rt)) = init_metal4_runtime() else {
        return;
    };
    let spec = CanonicalBundleSpec::full();
    let m4_src = emit_canonical_metal4_fast_paths_source(&spec).expect("emit standalone Metal 4");
    let lib_m4 = rt
        .compile_library_with_version(&m4_src, MetalLanguageVersion::Auto)
        .expect("compile Metal 4 library");
    let core_src = emit_canonical_decoder_metal_source(&spec).expect("emit canonical metal core");
    let lib_core = rt
        .compile_library(&core_src)
        .expect("compile canonical metal core");

    let decode_chunk_gauss = |codes: &[u8], k_bits: u32, s_bits: u32, sc_u8: u8| -> [f64; 256] {
        let sc = f64::from(t16_ue4m4_to_f32(sc_u8)) * T16_GAUSS_INV_RMS_F64;
        let k_lo = k_bits / 2;
        let k_hi = k_bits - k_lo;
        let total_bits = 128 * k_bits;
        let mut out = [0.0f64; 256];
        let mut bit_pos = 0u32;
        for (idx, slot) in out.iter_mut().enumerate() {
            let mut st = 0u32;
            for b in 0..s_bits {
                let bp = (bit_pos + b) % total_bits;
                let bit = u32::from((codes[(bp >> 3) as usize] >> (bp & 7)) & 1);
                st |= bit << b;
            }
            *slot = f64::from(t16_gauss_decode_i8(st, s_bits)) * sc;
            bit_pos += if (idx & 1) == 0 { k_lo } else { k_hi };
        }
        out
    };

    let mut rng = Rng::new(0x5120_6a05_cafe_babe);
    let num_tokens = 6usize;
    let topk = 2usize;
    let total_slots = num_tokens * topk;
    let num_experts = 2usize;
    let hidden_dim = 256usize;
    let inter_dim = 256usize;
    let latent_dim = 64usize;
    let group_shift = 8u32;
    let swiglu_limit = 7.0f32;

    let x_f32: Vec<f32> = (0..num_tokens * hidden_dim)
        .map(|_| rng.next_f32(-0.6, 0.6))
        .collect();
    let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
    let eh_f32: Vec<f32> = (0..total_slots * inter_dim)
        .map(|_| rng.next_f32(-0.6, 0.6))
        .collect();
    let eh_bf16: Vec<u16> = eh_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
    let topk_weights: Vec<f32> = (0..total_slots).map(|_| rng.next_f32(0.15, 0.85)).collect();

    let unique_expert_ids = vec![0u32, 1u32];
    let csr_offsets = vec![0u32, 6u32, 12u32];
    let sorted_tok_slot: Vec<u32> = (0..num_tokens as u32)
        .map(|t| t * 2)
        .chain((0..num_tokens as u32).map(|t| t * 2 + 1))
        .collect();
    let num_unique = vec![2u32];

    let b_x = upload_slice(&rt, &x_bf16);
    let b_eh = upload_slice(&rt, &eh_bf16);
    let b_uid = upload_slice(&rt, &unique_expert_ids);
    let b_csr = upload_slice(&rt, &csr_offsets);
    let b_sts = upload_slice(&rt, &sorted_tok_slot);
    let b_nu = upload_slice(&rt, &num_unique);
    let b_tw = upload_slice(&rt, &topk_weights);

    for (k_bits, s_bits, use_t12c) in [
        (3u32, 10u32, false),
        (3u32, 12u32, false),
        (3u32, 12u32, true),
        (2u32, 12u32, true),
    ] {
        let ch_bytes = (16 * k_bits) as usize;
        let w_gate_q: Vec<u8> = (0..num_experts * inter_dim * ch_bytes)
            .map(|_| (rng.next_u64() & 0xFF) as u8)
            .collect();
        let w_up_q: Vec<u8> = (0..num_experts * inter_dim * ch_bytes)
            .map(|_| (rng.next_u64() & 0xFF) as u8)
            .collect();
        let w2_q: Vec<u8> = (0..num_experts * latent_dim * ch_bytes)
            .map(|_| (rng.next_u64() & 0xFF) as u8)
            .collect();
        let w_gate_s: Vec<u8> = (0..num_experts * inter_dim)
            .map(|_| t16_f32_to_ue4m4(rng.next_f32(0.01, 0.08)))
            .collect();
        let w_up_s: Vec<u8> = (0..num_experts * inter_dim)
            .map(|_| t16_f32_to_ue4m4(rng.next_f32(0.01, 0.08)))
            .collect();
        let w2_s: Vec<u8> = (0..num_experts * latent_dim)
            .map(|_| t16_f32_to_ue4m4(rng.next_f32(0.01, 0.08)))
            .collect();

        // Independent FP64 reference for Gate+Up+SwiGLU and W2+Combine.
        let mut ref_eh = vec![0.0f64; total_slots * inter_dim];
        let mut ref_slot_out = vec![0.0f64; total_slots * latent_dim];
        let mut ref_w2_comb = vec![0.0f64; num_tokens * latent_dim];
        for (u, &eid) in unique_expert_ids.iter().enumerate() {
            let e = eid as usize;
            for &ts_u32 in &sorted_tok_slot[csr_offsets[u] as usize..csr_offsets[u + 1] as usize] {
                let ts = ts_u32 as usize;
                let tok = ts / topk;
                for n in 0..inter_dim {
                    let row = e * inter_dim + n;
                    let wg = decode_chunk_gauss(
                        &w_gate_q[row * ch_bytes..(row + 1) * ch_bytes],
                        k_bits,
                        s_bits,
                        w_gate_s[row],
                    );
                    let wu = decode_chunk_gauss(
                        &w_up_q[row * ch_bytes..(row + 1) * ch_bytes],
                        k_bits,
                        s_bits,
                        w_up_s[row],
                    );
                    let (mut ag, mut au) = (0.0f64, 0.0f64);
                    for i in 0..hidden_dim {
                        let xv = bf16_bits_to_f64(x_bf16[tok * hidden_dim + i]);
                        ag += wg[i] * xv;
                        au += wu[i] * xv;
                    }
                    let gv = ag.min(f64::from(swiglu_limit));
                    let uv = au.clamp(-f64::from(swiglu_limit), f64::from(swiglu_limit));
                    ref_eh[ts * inter_dim + n] = (gv / (1.0 + (-gv).exp())) * uv;
                }
                for d in 0..latent_dim {
                    let row = e * latent_dim + d;
                    let w2 = decode_chunk_gauss(
                        &w2_q[row * ch_bytes..(row + 1) * ch_bytes],
                        k_bits,
                        s_bits,
                        w2_s[row],
                    );
                    let mut acc = 0.0f64;
                    for i in 0..inter_dim {
                        let hv = bf16_bits_to_f64(eh_bf16[ts * inter_dim + i]);
                        acc += w2[i] * hv;
                    }
                    let contrib = acc * f64::from(topk_weights[ts]);
                    ref_slot_out[ts * latent_dim + d] = contrib;
                    ref_w2_comb[tok * latent_dim + d] += contrib;
                }
            }
        }

        let (lut_main, lut_prefill_raw, gs_flags) = if s_bits == 12 && use_t12c {
            (
                build_t12_metal_pair_lut_i8_bytes(k_bits),
                build_t12_metal_pair_lut_i8_bytes(k_bits),
                group_shift | T16_SCALE_UE4M4_FLAG | T16_GAUSS_S12_FLAG,
            )
        } else if s_bits == 12 {
            (
                build_t12_metal_pair_lut_bytes(k_bits),
                build_t12_metal_pair_lut_32k_raw_bytes(),
                group_shift | T16_SCALE_UE4M4_FLAG | T16_GAUSS_S12_FLAG,
            )
        } else {
            (
                build_t16_metal_lut_bytes_gauss(k_bits),
                build_t16_metal_pair_lut_8k_raw_bytes_gauss(),
                group_shift | T16_SCALE_UE4M4_FLAG,
            )
        };

        let b_wgq = upload_slice(&rt, &w_gate_q);
        let b_wuq = upload_slice(&rt, &w_up_q);
        let b_w2q = upload_slice(&rt, &w2_q);
        let b_wgs = upload_slice(&rt, &w_gate_s);
        let b_wus = upload_slice(&rt, &w_up_s);
        let b_w2s = upload_slice(&rt, &w2_s);
        let b_lut = upload_slice(&rt, &lut_main);
        let b_plut_raw = upload_slice(&rt, &lut_prefill_raw);

        let check_bf16 = |label: &str, buf: &MetalBuffer, expected: &[f64]| {
            let got = read_bf16_as_f64(buf, expected.len());
            let mut max_err = 0.0f64;
            for (&g, &e) in got.iter().zip(expected.iter()) {
                max_err = max_err.max((g - e).abs());
            }
            assert!(
                max_err < 0.03,
                "{label} (K={k_bits}, S={s_bits}) max_err={max_err:.5} exceeded 0.03"
            );
        };

        // 1. CSR Gate+Up & W2+Combine
        let pipe_cgu = rt
            .library_pipeline(
                &lib_core,
                &format!("laminar_moe_t16_k{k_bits}_gate_up_swiglu_csr"),
            )
            .expect("cgu");
        let out_cgu = upload_slice(&rt, &vec![0u16; total_slots * inter_dim]);
        let cgu_p = CsrGuParams {
            num_tokens: num_tokens as u32,
            topk: topk as u32,
            hidden_dim: hidden_dim as u32,
            inter_dim: inter_dim as u32,
            group_shift: gs_flags,
            swiglu_limit,
            pre_rotated: 1,
        };
        rt.dispatch_device_buffers(
            &pipe_cgu,
            &[
                &b_x, &b_uid, &b_csr, &b_sts, &b_nu, &b_wgq, &b_wgs, &b_wuq, &b_wus, &b_lut,
                &out_cgu,
            ],
            as_bytes(&cgu_p),
            [(inter_dim as u32).div_ceil(4), 2, 1],
            [128, 1, 1],
            1,
        )
        .expect("cgu");
        check_bf16("CSR GU", &out_cgu, &ref_eh);

        let pipe_cw2 = rt
            .library_pipeline(
                &lib_core,
                &format!("laminar_moe_t16_k{k_bits}_w2_combine_csr"),
            )
            .expect("cw2");
        let out_cw2 = upload_slice(&rt, &vec![0u16; num_tokens * latent_dim]);
        let cw2_p = CsrW2Params {
            num_tokens: num_tokens as u32,
            topk: topk as u32,
            latent_dim: latent_dim as u32,
            hidden_dim: inter_dim as u32,
            group_shift: gs_flags,
            pre_rotated: 1,
        };
        rt.dispatch_device_buffers(
            &pipe_cw2,
            &[
                &b_eh, &b_tw, &b_uid, &b_csr, &b_sts, &b_nu, &b_w2q, &b_w2s, &b_lut, &out_cw2,
            ],
            as_bytes(&cw2_p),
            [(latent_dim as u32).div_ceil(4), 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("cw2");
        check_bf16("CSR W2", &out_cw2, &ref_w2_comb);

        // 2. Verify GU & W2
        let pipe_vgu = rt
            .library_pipeline(&lib_m4, &format!("laminar_t16_k{k_bits}_gu_verify_quad_r2"))
            .expect("vgu");
        let out_vgu = upload_slice(&rt, &vec![0u16; total_slots * inter_dim]);
        let vgu_p = LaminarT16VerifyGuParams {
            num_tokens: num_tokens as u32,
            topk: topk as u32,
            hidden_dim: hidden_dim as u32,
            inter_dim: inter_dim as u32,
            group_shift: gs_flags,
            swiglu_limit,
        };
        rt.dispatch_device_buffers(
            &pipe_vgu,
            &[
                &b_x, &b_uid, &b_csr, &b_sts, &b_nu, &b_wgq, &b_wgs, &b_wuq, &b_wus, &b_lut,
                &out_vgu,
            ],
            as_bytes(&vgu_p),
            [(inter_dim as u32).div_ceil(8), 2, 1],
            [128, 1, 1],
            1,
        )
        .expect("vgu");
        check_bf16("Verify GU", &out_vgu, &ref_eh);

        let pipe_vw2 = rt
            .library_pipeline(
                &lib_m4,
                &format!("laminar_t16_k{k_bits}_w2_ep_verify_quad_r4"),
            )
            .expect("vw2");
        let out_vw2 = upload_slice(&rt, &vec![0u16; total_slots * latent_dim]);
        let vw2_p = LaminarT16VerifyW2Params {
            num_tokens: num_tokens as u32,
            topk: topk as u32,
            latent_dim: latent_dim as u32,
            hidden_dim: inter_dim as u32,
            group_shift: gs_flags,
        };
        rt.dispatch_device_buffers(
            &pipe_vw2,
            &[
                &b_eh, &b_tw, &b_uid, &b_csr, &b_sts, &b_nu, &b_w2q, &b_w2s, &b_lut, &out_vw2,
            ],
            as_bytes(&vw2_p),
            [(latent_dim as u32).div_ceil(16), 2, 1],
            [128, 1, 1],
            1,
        )
        .expect("vw2");
        check_bf16("Verify W2", &out_vw2, &ref_slot_out);

        // 3. Prefill (M4 BM=16 with raw 8K/32K LUT + headered LUT parity)
        let mut x_sorted_bf16 = vec![0u16; total_slots * hidden_dim];
        let mut eh_sorted_bf16 = vec![0u16; total_slots * inter_dim];
        let mut ref_eh_sorted = vec![0.0f64; total_slots * inter_dim];
        for (pos, &ts) in sorted_tok_slot.iter().enumerate() {
            let tok = (ts as usize) / topk;
            x_sorted_bf16[pos * hidden_dim..(pos + 1) * hidden_dim]
                .copy_from_slice(&x_bf16[tok * hidden_dim..(tok + 1) * hidden_dim]);
            eh_sorted_bf16[pos * inter_dim..(pos + 1) * inter_dim].copy_from_slice(
                &eh_bf16[(ts as usize) * inter_dim..(ts as usize + 1) * inter_dim],
            );
            ref_eh_sorted[pos * inter_dim..(pos + 1) * inter_dim]
                .copy_from_slice(&ref_eh[(ts as usize) * inter_dim..(ts as usize + 1) * inter_dim]);
        }
        let b_xs = upload_slice(&rt, &x_sorted_bf16);
        let b_ehs = upload_slice(&rt, &eh_sorted_bf16);

        let pipe_pgu = rt
            .library_pipeline(&lib_m4, &format!("laminar_t16_k{k_bits}_gu_prefill_m4_16"))
            .expect("pgu m4_16");
        let out_pgu = upload_slice(&rt, &vec![0u16; total_slots * inter_dim]);
        let pgu_p = LaminarT16PrefillGuParams {
            num_tokens: num_tokens as u32,
            topk: topk as u32,
            hidden_dim: hidden_dim as u32,
            inter_dim: inter_dim as u32,
            group_shift: gs_flags,
            swiglu_limit,
            min_bc: 1,
            max_bc_excl: 100,
            grid_z: 1,
        };
        rt.dispatch_device_buffers(
            &pipe_pgu,
            &[
                &b_xs,
                &b_uid,
                &b_csr,
                &b_sts,
                &b_nu,
                &b_wgq,
                &b_wgs,
                &b_wuq,
                &b_wus,
                &b_plut_raw,
                &out_pgu,
            ],
            as_bytes(&pgu_p),
            [(inter_dim as u32).div_ceil(32), 2, 1],
            [128, 1, 1],
            1,
        )
        .expect("pgu m4_16");
        check_bf16("Prefill M4_16 GU (raw LUT)", &out_pgu, &ref_eh_sorted);

        let pipe_pw2 = rt
            .library_pipeline(&lib_m4, &format!("laminar_t16_k{k_bits}_w2_prefill_m4_16"))
            .expect("pw2 m4_16");
        let out_pw2 = upload_slice(&rt, &vec![0u16; total_slots * latent_dim]);
        let pw2_p = LaminarT16PrefillW2Params {
            num_tokens: num_tokens as u32,
            topk: topk as u32,
            latent_dim: latent_dim as u32,
            hidden_dim: inter_dim as u32,
            group_shift: gs_flags,
            min_bc: 1,
            max_bc_excl: 100,
            grid_z: 1,
        };
        rt.dispatch_device_buffers(
            &pipe_pw2,
            &[
                &b_ehs,
                &b_tw,
                &b_uid,
                &b_csr,
                &b_sts,
                &b_nu,
                &b_w2q,
                &b_w2s,
                &b_plut_raw,
                &out_pw2,
            ],
            as_bytes(&pw2_p),
            [(latent_dim as u32).div_ceil(32), 2, 1],
            [128, 1, 1],
            1,
        )
        .expect("pw2 m4_16");
        check_bf16("Prefill M4_16 W2 (raw LUT)", &out_pw2, &ref_slot_out);
    }
}
