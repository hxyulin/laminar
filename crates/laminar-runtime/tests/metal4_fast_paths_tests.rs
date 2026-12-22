//! Live Apple Silicon Metal 4 (`MTLLanguageVersion4_0`, `mpp::tensor_ops::matmul2d`) compile
//! and FP64 oracle parity tests for all canonical Metal 4 fast-path kernels emitted by
//! `laminar-core`.

use laminar_core::dsl::{
    CANONICAL_CORE_KERNEL_NAMES, CANONICAL_METAL4_AUX_KERNEL_NAMES, CANONICAL_METAL4_KERNEL_NAMES,
    CanonicalBundleSpec, LaminarBf16GemmScaleM4Params, LaminarFp8GateUpM4Params,
    LaminarFp8GemmM4Params, LaminarGroupedFp8M4Params, LaminarInt8RowwiseM4Params,
    LaminarMhcProjM4Params, LaminarSparseKvAttnNvfp4M4Params, LaminarT16GatherSortedParams,
    LaminarT16PrefillGuParams, LaminarT16PrefillW2Params, LaminarT16SlotCombineParams,
    T16_INV_RMS_F64, build_t16_metal_pair_lut_8k_raw_bytes, build_t16_metal_pair_lut_bytes,
    e4m3_to_f32_alu, emit_canonical_decoder_metal_source, emit_canonical_metal4_fast_paths_source,
    t16_decode_i8,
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

    for (kname, bq, n_heads, n_tokens, start_pos, win, wrapped) in [
        (
            "laminar_sparse_kv_attn_32q_m4_nvfp4_hd512",
            32u32,
            64usize,
            6usize,
            20usize,
            64usize,
            false,
        ),
        (
            "laminar_sparse_kv_attn_32q_m4_nvfp4_hd512",
            32u32,
            48usize,
            5usize,
            70usize,
            32usize,
            true,
        ),
        (
            "laminar_sparse_kv_attn_64q_m4_nvfp4_hd512",
            64u32,
            64usize,
            6usize,
            20usize,
            64usize,
            false,
        ),
        (
            "laminar_sparse_kv_attn_64q_m4_nvfp4_hd512",
            64u32,
            64usize,
            5usize,
            70usize,
            32usize,
            true,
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

        let params = LaminarSparseKvAttnNvfp4M4Params {
            n_tokens: n_tokens as u32,
            n_heads: n_heads as u32,
            start_pos: start_pos as u32,
            win: win as u32,
            n_comp_slots: n_comp_slots as u32,
            comp_len: comp_len as u32,
            wrapped: u32::from(wrapped),
            softmax_scale,
        };
        rt.dispatch_device_buffers(
            &pipe,
            &[
                &bq_buf, &b_swaq, &b_swas, &b_newq, &b_news, &b_cmpq, &b_cmps, &b_topk, &b_sink,
                &b_out,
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
            }
        }
        assert_fp64_parity(
            &format!("{kname}_wrap{wrapped}"),
            &got,
            &expected,
            0.03,
            0.02,
        );
    }
}
