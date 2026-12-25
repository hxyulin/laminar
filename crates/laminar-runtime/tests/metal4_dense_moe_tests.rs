//! Live Apple Silicon Metal 3.1+ & Metal 4 (`mpp::tensor_ops::matmul2d`) FP64 oracle parity
//! tests for the Dense BF16, FP8-B128, Strided BMM, and INT4-G128 MoE fast paths.

#![cfg(target_os = "macos")]

use laminar_core::dsl::{
    CanonicalBundleSpec, CanonicalWeightPrecision, e4m3_to_f32_alu,
    emit_canonical_decoder_metal_source, emit_canonical_metal4_fast_paths_source,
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
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

#[inline]
fn bf16_bits_to_f64(b: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(b) << 16))
}

fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    // SAFETY: `T` is a plain `#[repr(C)]` `Copy` POD struct.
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

fn read_bf16_f64(buf: &MetalBuffer, len: usize) -> Vec<f64> {
    let raw = buf.as_bytes();
    (0..len)
        .map(|i| bf16_bits_to_f64(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])))
        .collect()
}

fn assert_bf16_close(label: &str, got: &[f64], expected: &[f64], rel_tol: f64, abs_tol: f64) {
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
struct GemmDims {
    m: u32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BmmDims {
    m: u32,
    h: u32,
    n: u32,
    k: u32,
    sx: u32,
    sy: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeGuDims {
    nt: u32,
    tk: u32,
    hd: u32,
    id: u32,
    ne: u32,
    lim: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeDnDims {
    nt: u32,
    tk: u32,
    hd: u32,
    id: u32,
    ne: u32,
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "Exhaustively verifies all 35 Dense BF16, FP8-B128, BMM, and INT4-G128 MoE Metal fast paths vs FP64."
)]
fn metal4_dense_moe_fast_paths_match_fp64_oracle() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path()).expect("KernelCache::new");
    if !MetalRuntime::is_available(&cache) {
        return;
    }
    let rt = MetalRuntime::new(&cache).expect("MetalRuntime::new");
    let has_m4 = rt.supports_metal4_mpp();

    let mut spec = CanonicalBundleSpec::default();
    spec.weight_precisions.push(CanonicalWeightPrecision::Bf16);
    spec.include_frontier_ops = true;

    let full_src = emit_canonical_decoder_metal_source(&spec).expect("emit full decoder metal");
    let standalone_src =
        emit_canonical_metal4_fast_paths_source(&spec).expect("emit standalone fast paths");

    let full_lib = rt
        .compile_library_with_version(&full_src, MetalLanguageVersion::Auto)
        .expect("compile full Metal bundle");
    let _standalone_lib = rt
        .compile_library_with_version(&standalone_src, MetalLanguageVersion::Auto)
        .expect("compile standalone Metal4 fast paths");

    let mut rng = Rng::new(0xD4_5E_A0_E4);
    eprintln!("Testing dense_moe_fast kernels on Metal (has_m4={has_m4})");

    // 1. Dense BF16 GEMV (1r, 2r, 4r, coop, t2..t8) + Metal 4 matmul2d
    {
        let k = 128usize;
        let n = 139usize; // non-multiple of 4/8/16/32/64 to exercise tail bounds
        let w_bf: Vec<u16> = (0..n * k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let w_buf = upload_slice(&rt, &w_bf);

        let check_bf16 = |entry: &str, m: usize, grid: [u32; 3], rng: &mut Rng| {
            let x_bf: Vec<u16> = (0..m * k)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
                .collect();
            let mut expected = vec![0.0f64; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut s = 0.0f64;
                    for ki in 0..k {
                        s += bf16_bits_to_f64(x_bf[mi * k + ki])
                            * bf16_bits_to_f64(w_bf[ni * k + ki]);
                    }
                    expected[mi * n + ni] = s;
                }
            }
            let x_buf = upload_slice(&rt, &x_bf);
            let y_buf = rt.alloc_buffer(m * n * 2).expect("y_buf");
            let p = GemmDims {
                m: m as u32,
                n: n as u32,
                k: k as u32,
            };
            let pipe = rt.library_pipeline(&full_lib, entry).expect(entry);
            rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, &w_buf, &y_buf],
                as_bytes(&p),
                grid,
                [128, 1, 1],
                1,
            )
            .expect(entry);
            let got = read_bf16_f64(&y_buf, m * n);
            assert_bf16_close(entry, &got, &expected, 2e-2, 2e-2);
        };

        check_bf16(
            "laminar_gemm_bf16_fast_1r_128b",
            1,
            [(n as u32).div_ceil(4), 1, 1],
            &mut rng,
        );
        check_bf16(
            "laminar_gemm_bf16_fast_2r_128b",
            1,
            [(n as u32).div_ceil(8), 1, 1],
            &mut rng,
        );
        check_bf16(
            "laminar_gemm_bf16_fast_4r_128b",
            1,
            [(n as u32).div_ceil(16), 1, 1],
            &mut rng,
        );
        check_bf16(
            "laminar_gemm_bf16_fast_coop_1r",
            1,
            [n as u32, 1, 1],
            &mut rng,
        );
        for nt in 2usize..=8usize {
            let name = format!("laminar_gemm_bf16_fast_t{nt}");
            check_bf16(&name, nt, [(n as u32).div_ceil(8), 1, 1], &mut rng);
        }
        if has_m4 {
            check_bf16(
                "laminar_gemm_bf16_m4_16x32x64",
                19,
                [(n as u32).div_ceil(32), 19u32.div_ceil(16), 1],
                &mut rng,
            );
            check_bf16(
                "laminar_gemm_bf16_m4_64x32x64",
                71,
                [(n as u32).div_ceil(32), 71u32.div_ceil(64), 1],
                &mut rng,
            );
            check_bf16(
                "laminar_gemm_bf16_m4_128x64x64",
                135,
                [(n as u32).div_ceil(64), 135u32.div_ceil(128), 1],
                &mut rng,
            );
        }
    }

    // 2. FP8 B128 (2r_u4, 4r_u4, t2..t8) + Metal 4 matmul2d
    {
        let k = 256usize;
        let n = 139usize; // crosses 128-row scale block boundary
        let nb = n.div_ceil(128);
        let kb = k.div_ceil(128);
        let mut w_u8 = vec![0u8; n * k];
        for b in &mut w_u8 {
            let mut v = (rng.next_u32() & 0xff) as u8;
            if (v & 0x7f) == 0x7f {
                v = 0x38;
            }
            v = (v & 0x80) | ((v & 0x7f) % 0x58);
            *b = v;
        }
        let s_f32: Vec<f32> = (0..nb * kb).map(|_| rng.next_f32(0.05, 0.25)).collect();
        let w_buf = upload_slice(&rt, &w_u8);
        let s_buf = upload_slice(&rt, &s_f32);

        let check_fp8 = |entry: &str, m: usize, grid: [u32; 3], rng: &mut Rng| {
            let x_bf: Vec<u16> = (0..m * k)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
                .collect();
            let mut expected = vec![0.0f64; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut sum = 0.0f64;
                    for ki in 0..k {
                        let sc = f64::from(s_f32[(ni / 128) * kb + (ki / 128)]);
                        let wv = f64::from(e4m3_to_f32_alu(w_u8[ni * k + ki])) * sc;
                        sum += bf16_bits_to_f64(x_bf[mi * k + ki]) * wv;
                    }
                    expected[mi * n + ni] = sum;
                }
            }
            let x_buf = upload_slice(&rt, &x_bf);
            let y_buf = rt.alloc_buffer(m * n * 2).expect("y_buf");
            let p = GemmDims {
                m: m as u32,
                n: n as u32,
                k: k as u32,
            };
            let pipe = rt.library_pipeline(&full_lib, entry).expect(entry);
            rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, &w_buf, &s_buf, &y_buf],
                as_bytes(&p),
                grid,
                [128, 1, 1],
                1,
            )
            .expect(entry);
            let got = read_bf16_f64(&y_buf, m * n);
            assert_bf16_close(entry, &got, &expected, 2.5e-2, 2.5e-2);
        };

        check_fp8(
            "laminar_gemm_fp8_b128_fast_2r_u4",
            1,
            [(n as u32).div_ceil(8), 1, 1],
            &mut rng,
        );
        check_fp8(
            "laminar_gemm_fp8_b128_fast_4r_u4",
            1,
            [(n as u32).div_ceil(16), 1, 1],
            &mut rng,
        );
        {
            let x_bf: Vec<u16> = (0..k)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
                .collect();
            let mut expected = vec![0.0f64; n];
            for ni in 0..n {
                let mut sum = 0.0f64;
                for ki in 0..k {
                    let sc = f64::from(s_f32[(ni / 128) * kb + (ki / 128)]);
                    let wv = f64::from(e4m3_to_f32_alu(w_u8[ni * k + ki])) * sc;
                    sum += bf16_bits_to_f64(x_bf[ki]) * wv;
                }
                expected[ni] = sum;
            }
            let x_buf = upload_slice(&rt, &x_bf);
            let y_buf = rt.alloc_buffer(n * 2).expect("y_buf");
            let p = GemmDims {
                m: 1,
                n: n as u32,
                k: k as u32,
            };
            for entry in [
                "laminar_gemm_fp8_b128_fast_2r_u4_256",
                "laminar_gemm_fp8_b128_fast_2r_u2_256",
            ] {
                let pipe = rt.library_pipeline(&full_lib, entry).expect(entry);
                rt.dispatch_device_buffers(
                    &pipe,
                    &[&x_buf, &w_buf, &s_buf, &y_buf],
                    as_bytes(&p),
                    [(n as u32).div_ceil(16), 1, 1],
                    [256, 1, 1],
                    1,
                )
                .expect(entry);
                let got = read_bf16_f64(&y_buf, n);
                assert_bf16_close(entry, &got, &expected, 2.5e-2, 2.5e-2);
            }
            {
                let entry = "laminar_gemm_fp8_b128_fast_2r_u2";
                let pipe = rt.library_pipeline(&full_lib, entry).expect(entry);
                rt.dispatch_device_buffers(
                    &pipe,
                    &[&x_buf, &w_buf, &s_buf, &y_buf],
                    as_bytes(&p),
                    [(n as u32).div_ceil(8), 1, 1],
                    [128, 1, 1],
                    1,
                )
                .expect(entry);
                let got = read_bf16_f64(&y_buf, n);
                assert_bf16_close(entry, &got, &expected, 2.5e-2, 2.5e-2);
            }
        }
        for nt in 2usize..=8usize {
            let name = format!("laminar_gemm_fp8_b128_fast_t{nt}");
            check_fp8(&name, nt, [(n as u32).div_ceil(8), 1, 1], &mut rng);
            let name_u4 = format!("laminar_gemm_fp8_b128_fast_u4_t{nt}");
            check_fp8(&name_u4, nt, [(n as u32).div_ceil(4), 1, 1], &mut rng);
        }
        if has_m4 {
            check_fp8(
                "laminar_gemm_fp8_b128_m4_16x32x64",
                19,
                [(n as u32).div_ceil(32), 19u32.div_ceil(16), 1],
                &mut rng,
            );
            check_fp8(
                "laminar_gemm_fp8_b128_m4_64x32x64",
                71,
                [(n as u32).div_ceil(32), 71u32.div_ceil(64), 1],
                &mut rng,
            );
            check_fp8(
                "laminar_gemm_fp8_b128_m4_128x64x64",
                135,
                [(n as u32).div_ceil(64), 135u32.div_ceil(128), 1],
                &mut rng,
            );
        }
    }

    // 3. Strided Batched BF16 BMM (fast_2r + Metal 4)
    {
        let h = 4usize;
        let k = 128usize;
        let n = 73usize;
        let sx = 160usize;
        let sy = 96usize;
        let w_bf: Vec<u16> = (0..h * n * k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
            .collect();
        let w_buf = upload_slice(&rt, &w_bf);

        let check_bmm = |entry: &str, m: usize, grid: [u32; 3], rng: &mut Rng| {
            let x_bf: Vec<u16> = (0..m * h * sx)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
                .collect();
            let mut expected = vec![0.0f64; m * h * sy];
            for mi in 0..m {
                for hi in 0..h {
                    for ni in 0..n {
                        let mut sum = 0.0f64;
                        for ki in 0..k {
                            let xv = bf16_bits_to_f64(x_bf[(mi * h + hi) * sx + ki]);
                            let wv = bf16_bits_to_f64(w_bf[(hi * n + ni) * k + ki]);
                            sum += xv * wv;
                        }
                        expected[(mi * h + hi) * sy + ni] = sum;
                    }
                }
            }
            let x_buf = upload_slice(&rt, &x_bf);
            let y_buf = upload_slice(&rt, &vec![0u16; m * h * sy]);
            let p = BmmDims {
                m: m as u32,
                h: h as u32,
                n: n as u32,
                k: k as u32,
                sx: sx as u32,
                sy: sy as u32,
            };
            let pipe = rt.library_pipeline(&full_lib, entry).expect(entry);
            rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, &w_buf, &y_buf],
                as_bytes(&p),
                grid,
                [128, 1, 1],
                1,
            )
            .expect(entry);
            let got = read_bf16_f64(&y_buf, m * h * sy);
            assert_bf16_close(entry, &got, &expected, 2e-2, 2e-2);
        };

        check_bmm(
            "laminar_bmm_strided_bf16_fast_m1_2r_128b",
            1,
            [(n as u32).div_ceil(8), h as u32, 1],
            &mut rng,
        );
        for nt in 2usize..=8 {
            let name = format!("laminar_bmm_strided_bf16_fast_128b_t{nt}");
            check_bmm(&name, nt, [(n as u32).div_ceil(8), h as u32, 1], &mut rng);
        }
        check_bmm(
            "laminar_bmm_strided_bf16_fast_2r",
            6,
            [(n as u32).div_ceil(8), h as u32, 1],
            &mut rng,
        );
        if has_m4 {
            check_bmm(
                "laminar_bmm_strided_bf16_m4_16x32x64",
                19,
                [(n as u32).div_ceil(32), h as u32, 19u32.div_ceil(16)],
                &mut rng,
            );
            check_bmm(
                "laminar_bmm_strided_bf16_m4_64x32x64",
                71,
                [(n as u32).div_ceil(32), h as u32, 71u32.div_ceil(64)],
                &mut rng,
            );
        }
    }

    // 4. INT4-G128 MoE (M=1 fast_2r_u2 + CSR fast_u2 + Metal 4 CSR)
    {
        let ne = 6usize;
        let hd = 128usize;
        let id = 128usize;
        let tk = 3usize;
        let kw_h = hd / 8;
        let kg_h = hd / 128;
        let kw_i = id / 8;
        let kg_i = id / 128;

        let gu_p: Vec<u32> = (0..ne * 2 * id * kw_h).map(|_| rng.next_u32()).collect();
        let gu_s: Vec<u16> = (0..ne * 2 * id * kg_h)
            .map(|_| f32_to_bf16_bits(rng.next_f32(0.02, 0.08)))
            .collect();
        let dn_p: Vec<u32> = (0..ne * hd * kw_i).map(|_| rng.next_u32()).collect();
        let dn_s: Vec<u16> = (0..ne * hd * kg_i)
            .map(|_| f32_to_bf16_bits(rng.next_f32(0.02, 0.08)))
            .collect();
        let gup_buf = upload_slice(&rt, &gu_p);
        let gus_buf = upload_slice(&rt, &gu_s);
        let dnp_buf = upload_slice(&rt, &dn_p);
        let dns_buf = upload_slice(&rt, &dn_s);

        let ref_gu = |x_bf: &[u16], ids: &[u32], nt: usize, lim: f32| -> Vec<f64> {
            let mut out = vec![0.0f64; nt * tk * id];
            for t in 0..nt {
                for s in 0..tk {
                    let eid = ids[t * tk + s] as usize;
                    if eid >= ne {
                        continue;
                    }
                    for c in 0..id {
                        let gr = eid * 2 * id + c;
                        let ur = gr + id;
                        let mut ga = 0.0f64;
                        let mut ua = 0.0f64;
                        for wi in 0..kw_h {
                            let gw = gu_p[gr * kw_h + wi];
                            let uw = gu_p[ur * kw_h + wi];
                            let gsc = bf16_bits_to_f64(gu_s[gr * kg_h + wi / 16]);
                            let usc = bf16_bits_to_f64(gu_s[ur * kg_h + wi / 16]);
                            for nb in 0..8 {
                                let xv = bf16_bits_to_f64(x_bf[t * hd + wi * 8 + nb]);
                                let gq = f64::from(((gw >> (nb * 4)) & 0xf) as i32 - 8);
                                let uq = f64::from(((uw >> (nb * 4)) & 0xf) as i32 - 8);
                                ga += xv * gq * gsc;
                                ua += xv * uq * usc;
                            }
                        }
                        if lim > 0.0 {
                            ga = ga.min(f64::from(lim));
                            ua = ua.clamp(-f64::from(lim), f64::from(lim));
                        }
                        out[(t * tk + s) * id + c] = (ga / (1.0 + (-ga).exp())) * ua;
                    }
                }
            }
            out
        };

        // 4A. M=1 fast_2r_u2 GU + DN (including u32::MAX sentinel & swiglu_limit = 5.0)
        {
            let nt = 1usize;
            let x_bf: Vec<u16> = (0..nt * hd)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
                .collect();
            let ids = vec![2u32, u32::MAX, 5u32];
            let wts = vec![0.6f32, 0.0f32, 0.4f32];
            let exp_gu = ref_gu(&x_bf, &ids, nt, 5.0);

            let x_buf = upload_slice(&rt, &x_bf);
            let ids_buf = upload_slice(&rt, &ids);
            let wts_buf = upload_slice(&rt, &wts);
            let h_buf = rt.alloc_buffer(nt * tk * id * 2).expect("h_buf");
            let pg = MoeGuDims {
                nt: 1,
                tk: tk as u32,
                hd: hd as u32,
                id: id as u32,
                ne: ne as u32,
                lim: 5.0,
            };
            let p_gu = rt
                .library_pipeline(&full_lib, "laminar_moe_int4_g128_gu_fast_2r_u2")
                .expect("p_gu");
            rt.dispatch_device_buffers(
                &p_gu,
                &[&x_buf, &gup_buf, &gus_buf, &ids_buf, &h_buf],
                as_bytes(&pg),
                [(id as u32).div_ceil(8), tk as u32, 1],
                [128, 1, 1],
                1,
            )
            .expect("gu m1");
            let got_gu = read_bf16_f64(&h_buf, nt * tk * id);
            assert_bf16_close(
                "laminar_moe_int4_g128_gu_fast_2r_u2",
                &got_gu,
                &exp_gu,
                2.5e-2,
                2.5e-2,
            );

            let h_u4_buf = rt.alloc_buffer(nt * tk * id * 2).expect("h_u4_buf");
            let p_gu_u4 = rt
                .library_pipeline(&full_lib, "laminar_moe_int4_g128_gu_fast_u4_16l")
                .expect("p_gu_u4");
            rt.dispatch_device_buffers(
                &p_gu_u4,
                &[&x_buf, &gup_buf, &gus_buf, &ids_buf, &h_u4_buf],
                as_bytes(&pg),
                [(id as u32).div_ceil(8), tk as u32, 1],
                [128, 1, 1],
                1,
            )
            .expect("gu m1 u4_16l");
            let got_gu_u4 = read_bf16_f64(&h_u4_buf, nt * tk * id);
            assert_bf16_close(
                "laminar_moe_int4_g128_gu_fast_u4_16l",
                &got_gu_u4,
                &exp_gu,
                2.5e-2,
                2.5e-2,
            );

            let h_bf_in: Vec<u16> = exp_gu.iter().map(|&v| f32_to_bf16_bits(v as f32)).collect();
            let h_in_buf = upload_slice(&rt, &h_bf_in);
            let y_buf = rt.alloc_buffer(nt * hd * 2).expect("y_buf");
            let mut exp_dn = vec![0.0f64; nt * hd];
            for (c, out_slot) in exp_dn.iter_mut().enumerate().take(hd) {
                let mut tot = 0.0f64;
                for s in 0..tk {
                    let eid = ids[s] as usize;
                    if eid >= ne {
                        continue;
                    }
                    let dr = eid * hd + c;
                    let mut acc = 0.0f64;
                    for wi in 0..kw_i {
                        let dw = dn_p[dr * kw_i + wi];
                        let dsc = bf16_bits_to_f64(dn_s[dr * kg_i + wi / 16]);
                        for nb in 0..8 {
                            let hv = bf16_bits_to_f64(h_bf_in[s * id + wi * 8 + nb]);
                            let dq = f64::from(((dw >> (nb * 4)) & 0xf) as i32 - 8);
                            acc += hv * dq * dsc;
                        }
                    }
                    tot += f64::from(wts[s]) * acc;
                }
                *out_slot = tot;
            }
            let pd = MoeDnDims {
                nt: 1,
                tk: tk as u32,
                hd: hd as u32,
                id: id as u32,
                ne: ne as u32,
            };
            let p_dn = rt
                .library_pipeline(&full_lib, "laminar_moe_int4_g128_dn_fast_2r_u2")
                .expect("p_dn");
            rt.dispatch_device_buffers(
                &p_dn,
                &[&h_in_buf, &dnp_buf, &dns_buf, &ids_buf, &wts_buf, &y_buf],
                as_bytes(&pd),
                [(hd as u32).div_ceil(8), 1, 1],
                [128, 1, 1],
                1,
            )
            .expect("dn m1");
            let got_dn = read_bf16_f64(&y_buf, nt * hd);
            assert_bf16_close(
                "laminar_moe_int4_g128_dn_fast_2r_u2",
                &got_dn,
                &exp_dn,
                2.5e-2,
                2.5e-2,
            );

            let tmp_buf = rt.alloc_buffer(nt * tk * hd * 2).expect("tmp_buf");
            let y2_buf = rt.alloc_buffer(nt * hd * 2).expect("y2_buf");
            let p_dn_pe = rt
                .library_pipeline(&full_lib, "laminar_moe_int4_g128_dn_per_exp_u4_16l_2r")
                .expect("p_dn_pe");
            rt.dispatch_device_buffers(
                &p_dn_pe,
                &[&h_in_buf, &dnp_buf, &dns_buf, &ids_buf, &tmp_buf],
                as_bytes(&pd),
                [(hd as u32).div_ceil(16), tk as u32, 1],
                [128, 1, 1],
                1,
            )
            .expect("dn per_exp");
            let p_comb = rt
                .library_pipeline(&full_lib, "laminar_moe_weighted_combine_fast_bf4")
                .expect("p_comb");
            rt.dispatch_device_buffers(
                &p_comb,
                &[&tmp_buf, &ids_buf, &wts_buf, &y2_buf],
                as_bytes(&pd),
                [(hd as u32 / 4).div_ceil(128), 1, 1],
                [128, 1, 1],
                1,
            )
            .expect("dn comb");
            let got_dn2 = read_bf16_f64(&y2_buf, nt * hd);
            assert_bf16_close(
                "laminar_moe_int4_g128_dn_per_exp_u4_16l_2r+combine",
                &got_dn2,
                &exp_dn,
                2.5e-2,
                2.5e-2,
            );
        }

        // 4B. CSR fast_u2 + Metal 4 CSR (M = 70 so expert 0 crosses BM=64 tile boundary!)
        {
            let nt = 70usize;
            let x_bf: Vec<u16> = (0..nt * hd)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
                .collect();
            let mut ids = Vec::with_capacity(nt * tk);
            for t in 0..nt {
                ids.push(0u32);
                ids.push(((t % (ne - 2)) + 1) as u32);
                ids.push((ne - 1) as u32);
            }
            let mut by_e: Vec<Vec<u32>> = vec![Vec::new(); ne];
            for (slot, &e) in ids.iter().enumerate() {
                by_e[e as usize].push(slot as u32);
            }
            let mut uniq = Vec::new();
            let mut offs = Vec::new();
            let mut srt = Vec::new();
            for (e, slots) in by_e.iter().enumerate() {
                if !slots.is_empty() {
                    uniq.push(e as u32);
                    offs.push(srt.len() as u32);
                    srt.extend_from_slice(slots);
                }
            }
            offs.push(srt.len() as u32);
            let nu = uniq.len() as u32;

            let exp_gu = ref_gu(&x_bf, &ids, nt, 0.0);
            let h_bf_in: Vec<u16> = exp_gu.iter().map(|&v| f32_to_bf16_bits(v as f32)).collect();
            let mut exp_dn_slots = vec![0.0f64; nt * tk * hd];
            for (slot, &eid_u32) in ids.iter().enumerate() {
                let eid = eid_u32 as usize;
                for c in 0..hd {
                    let dr = eid * hd + c;
                    let mut acc = 0.0f64;
                    for wi in 0..kw_i {
                        let dw = dn_p[dr * kw_i + wi];
                        let dsc = bf16_bits_to_f64(dn_s[dr * kg_i + wi / 16]);
                        for nb in 0..8 {
                            let hv = bf16_bits_to_f64(h_bf_in[slot * id + wi * 8 + nb]);
                            let dq = f64::from(((dw >> (nb * 4)) & 0xf) as i32 - 8);
                            acc += hv * dq * dsc;
                        }
                    }
                    exp_dn_slots[slot * hd + c] = acc;
                }
            }

            let x_buf = upload_slice(&rt, &x_bf);
            let h_in_buf = upload_slice(&rt, &h_bf_in);
            let u_buf = upload_slice(&rt, &uniq);
            let o_buf = upload_slice(&rt, &offs);
            let s_buf = upload_slice(&rt, &srt);
            let nu_buf = upload_slice(&rt, &[nu]);
            let pg = MoeGuDims {
                nt: nt as u32,
                tk: tk as u32,
                hd: hd as u32,
                id: id as u32,
                ne: ne as u32,
                lim: 0.0,
            };
            let pd = MoeDnDims {
                nt: nt as u32,
                tk: tk as u32,
                hd: hd as u32,
                id: id as u32,
                ne: ne as u32,
            };

            for (entry, grid) in [
                (
                    "laminar_moe_int4_g128_gu_csr_fast_u2",
                    [(id as u32).div_ceil(8), nu, 1],
                ),
                (
                    "laminar_moe_int4_g128_gu_csr_fast_u4_16l",
                    [(id as u32).div_ceil(8), nu, 1],
                ),
                (
                    "laminar_moe_int4_g128_gu_csr_m4",
                    [(id as u32).div_ceil(32), nu, 1],
                ),
                (
                    "laminar_moe_int4_g128_gu_csr_m4_32",
                    [(id as u32).div_ceil(32), nu, 1],
                ),
            ] {
                if (entry.ends_with("_m4") || entry.ends_with("_m4_32")) && !has_m4 {
                    continue;
                }
                let out_buf = rt.alloc_buffer(nt * tk * id * 2).expect("out_buf");
                let pipe = rt.library_pipeline(&full_lib, entry).expect(entry);
                rt.dispatch_device_buffers(
                    &pipe,
                    &[
                        &x_buf, &gup_buf, &gus_buf, &u_buf, &o_buf, &s_buf, &nu_buf, &out_buf,
                    ],
                    as_bytes(&pg),
                    grid,
                    [128, 1, 1],
                    1,
                )
                .expect(entry);
                let got = read_bf16_f64(&out_buf, nt * tk * id);
                assert_bf16_close(entry, &got, &exp_gu, 2.5e-2, 2.5e-2);
            }

            for (entry, grid) in [
                (
                    "laminar_moe_int4_g128_dn_csr_fast_u2",
                    [(hd as u32).div_ceil(8), nu, 1],
                ),
                (
                    "laminar_moe_int4_g128_dn_csr_fast_u4_16l",
                    [(hd as u32).div_ceil(16), nu, 1],
                ),
                (
                    "laminar_moe_int4_g128_dn_csr_m4",
                    [(hd as u32).div_ceil(32), nu, 1],
                ),
                (
                    "laminar_moe_int4_g128_dn_csr_m4_32",
                    [(hd as u32).div_ceil(32), nu, 1],
                ),
            ] {
                if (entry.ends_with("_m4") || entry.ends_with("_m4_32")) && !has_m4 {
                    continue;
                }
                let out_buf = rt.alloc_buffer(nt * tk * hd * 2).expect("out_buf");
                let pipe = rt.library_pipeline(&full_lib, entry).expect(entry);
                rt.dispatch_device_buffers(
                    &pipe,
                    &[
                        &h_in_buf, &dnp_buf, &dns_buf, &u_buf, &o_buf, &s_buf, &nu_buf, &out_buf,
                    ],
                    as_bytes(&pd),
                    grid,
                    [128, 1, 1],
                    1,
                )
                .expect(entry);
                let got = read_bf16_f64(&out_buf, nt * tk * hd);
                assert_bf16_close(entry, &got, &exp_dn_slots, 2.5e-2, 2.5e-2);
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MlaSparseParams {
    n_tokens: u32,
    n_heads: u32,
    qk_dim: u32,
    v_dim: u32,
    kv_len: u32,
    topk: u32,
    q_pos0: u32,
    causal: u32,
    softmax_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RouterGroupTopkParams {
    n_tokens: u32,
    num_experts: u32,
    top_k: u32,
    n_group: u32,
    topk_group: u32,
    scoring_mode: u32,
    has_bias: u32,
    renorm: u32,
    routed_scaling_factor: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormParams {
    eps: f32,
    dim: u32,
    rows: u32,
    plus_one: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IhcFusedParams {
    n_tokens: u32,
    num_streams: u32,
    dim: u32,
    rms_eps: f32,
    hc_eps: f32,
    hc_mag: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CompressedIndexerScoreParams {
    n_queries: u32,
    n_groups: u32,
    n_heads: u32,
    head_dim: u32,
    scale: f32,
}

fn read_f32(buf: &MetalBuffer, len: usize) -> Vec<f32> {
    let raw = &buf.as_bytes()[..len * 4];
    raw.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

fn read_u32(buf: &MetalBuffer, len: usize) -> Vec<u32> {
    let raw = &buf.as_bytes()[..len * 4];
    raw.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "end-to-end live Metal 4 FP64 oracle parity test across all 14 Pass 4b Hy4.1 fast-path kernels"
)]
fn metal4_hy41_ops_fast_paths_fp64_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path()).expect("KernelCache::new");
    if !MetalRuntime::is_available(&cache) {
        return;
    }
    let rt = MetalRuntime::new(&cache).expect("MetalRuntime::new");
    let has_m4 = rt.supports_metal4_mpp();
    let mut spec = CanonicalBundleSpec::default();
    spec.weight_precisions.push(CanonicalWeightPrecision::Bf16);
    spec.include_frontier_ops = true;
    let src = emit_canonical_metal4_fast_paths_source(&spec).expect("emit standalone fast paths");
    let lib = rt
        .compile_library_with_version(&src, MetalLanguageVersion::Auto)
        .expect("compile dense_moe_fast Metal library");
    let mut rng = Rng::new(0x2026_1225_004b_cafe);

    // 1. MLA shared-KV sparse attention (qk_dim=576, v_dim=512, causal + -1 sentinel + sink)
    {
        let n_tokens = 5usize;
        let n_heads = 32usize;
        let qk_dim = 576usize;
        let v_dim = 512usize;
        let kv_len = 24usize;
        let topk = 16usize;
        let q_pos0 = 10usize;
        let scale = 1.0f32 / (qk_dim as f32).sqrt();

        let q_bf: Vec<u16> = (0..n_tokens * n_heads * qk_dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
            .collect();
        let kv_bf: Vec<u16> = (0..kv_len * qk_dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
            .collect();
        let sink: Vec<f32> = (0..n_heads).map(|_| rng.next_f32(-2.0, 1.0)).collect();
        let mut idx = vec![-1i32; n_tokens * topk];
        for t in 0..n_tokens {
            if t == n_tokens - 1 {
                // Leave last token completely masked to test valid == 0 edge case.
                continue;
            }
            for j in 0..topk {
                idx[t * topk + j] = if j % 5 == 0 {
                    -1
                } else {
                    ((j * 2 + t) % (kv_len + 2)) as i32
                };
            }
        }
        let mut expected = vec![0.0f64; n_tokens * n_heads * v_dim];
        for t in 0..n_tokens {
            let max_pos = q_pos0 + t;
            for h in 0..n_heads {
                let mut scores = Vec::new();
                for j in 0..topk {
                    let Ok(row) = usize::try_from(idx[t * topk + j]) else {
                        continue;
                    };
                    if row >= kv_len || row > max_pos {
                        continue;
                    }
                    let mut dot = 0.0f64;
                    for d in 0..qk_dim {
                        let qv = bf16_bits_to_f64(q_bf[(t * n_heads + h) * qk_dim + d]);
                        let kv = bf16_bits_to_f64(kv_bf[row * qk_dim + d]);
                        dot += qv * kv;
                    }
                    scores.push((row, dot * f64::from(scale)));
                }
                if scores.is_empty() {
                    continue;
                }
                let mut m = f64::from(sink[h]);
                for &(_, sc) in &scores {
                    m = m.max(sc);
                }
                let mut denom = (f64::from(sink[h]) - m).exp();
                for &(_, sc) in &scores {
                    denom += (sc - m).exp();
                }
                for &(row, sc) in &scores {
                    let w = (sc - m).exp() / denom;
                    for d in 0..v_dim {
                        expected[(t * n_heads + h) * v_dim + d] +=
                            w * bf16_bits_to_f64(kv_bf[row * qk_dim + d]);
                    }
                }
            }
        }

        let q_buf = upload_slice(&rt, &q_bf);
        let kv_buf = upload_slice(&rt, &kv_bf);
        let idx_buf = upload_slice(&rt, &idx);
        let sk_buf = upload_slice(&rt, &sink);
        let out_buf = rt
            .alloc_buffer(n_tokens * n_heads * v_dim * 2)
            .expect("out");
        let p = MlaSparseParams {
            n_tokens: n_tokens as u32,
            n_heads: n_heads as u32,
            qk_dim: qk_dim as u32,
            v_dim: v_dim as u32,
            kv_len: kv_len as u32,
            topk: topk as u32,
            q_pos0: q_pos0 as u32,
            causal: 1,
            softmax_scale: scale,
        };
        let pipe = rt
            .library_pipeline(&lib, "laminar_mla_sparse_kv_share_attn_sink_fast_1q")
            .expect("mla_fast_1q");
        rt.dispatch_device_buffers(
            &pipe,
            &[&q_buf, &kv_buf, &idx_buf, &sk_buf, &out_buf],
            as_bytes(&p),
            [(n_heads as u32).div_ceil(4), n_tokens as u32, 1],
            [128, 1, 1],
            1,
        )
        .expect("mla_fast_1q");
        let got = read_bf16_f64(&out_buf, n_tokens * n_heads * v_dim);
        assert_bf16_close("mla_fast_1q", &got, &expected, 1.5e-2, 1.5e-2);

        let out_split4 = rt
            .alloc_buffer(n_tokens * n_heads * v_dim * 2)
            .expect("out_split4");
        let pipe_s4 = rt
            .library_pipeline(&lib, "laminar_mla_sparse_kv_share_attn_sink_fast_split4")
            .expect("mla_fast_split4");
        rt.dispatch_device_buffers(
            &pipe_s4,
            &[&q_buf, &kv_buf, &idx_buf, &sk_buf, &out_split4],
            as_bytes(&p),
            [n_heads as u32, n_tokens as u32, 1],
            [128, 1, 1],
            1,
        )
        .expect("mla_fast_split4");
        let got_s4 = read_bf16_f64(&out_split4, n_tokens * n_heads * v_dim);
        assert_bf16_close("mla_fast_split4", &got_s4, &expected, 1.5e-2, 1.5e-2);

        if has_m4 {
            let out_m4 = rt
                .alloc_buffer(n_tokens * n_heads * v_dim * 2)
                .expect("out_m4");
            let pipe_m4 = rt
                .library_pipeline(&lib, "laminar_mla_sparse_kv_share_attn_sink_m4_32h")
                .expect("mla_m4_32h");
            rt.dispatch_device_buffers(
                &pipe_m4,
                &[&q_buf, &kv_buf, &idx_buf, &sk_buf, &out_m4],
                as_bytes(&p),
                [(n_heads as u32) / 32, n_tokens as u32, 1],
                [128, 1, 1],
                1,
            )
            .expect("mla_m4_32h");
            let got_m4 = read_bf16_f64(&out_m4, n_tokens * n_heads * v_dim);
            assert_bf16_close("mla_m4_32h", &got_m4, &expected, 2.0e-2, 2.0e-2);
        }
    }

    // 2. FP32-output MoE Router GEMM (coop_1r, t2..t8, m4_16x32x64, m4_64x32x64)
    {
        let n = 137usize;
        let k = 256usize;
        let w_bf: Vec<u16> = (0..n * k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let w_buf = upload_slice(&rt, &w_bf);
        let check_rg = |entry: &str, m: usize, grid: [u32; 3], rng: &mut Rng| {
            let x_bf: Vec<u16> = (0..m * k)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
                .collect();
            let mut expected = vec![0.0f64; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut sum = 0.0f64;
                    for ki in 0..k {
                        sum += bf16_bits_to_f64(x_bf[mi * k + ki])
                            * bf16_bits_to_f64(w_bf[ni * k + ki]);
                    }
                    expected[mi * n + ni] = sum;
                }
            }
            let x_buf = upload_slice(&rt, &x_bf);
            let y_buf = rt.alloc_buffer(m * n * 4).expect("y_buf");
            let p = GemmDims {
                m: m as u32,
                n: n as u32,
                k: k as u32,
            };
            let pipe = rt.library_pipeline(&lib, entry).expect(entry);
            rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, &w_buf, &y_buf],
                as_bytes(&p),
                grid,
                [128, 1, 1],
                1,
            )
            .expect(entry);
            let got: Vec<f64> = read_f32(&y_buf, m * n).into_iter().map(f64::from).collect();
            assert_bf16_close(entry, &got, &expected, 2e-3, 2e-3);
        };
        check_rg(
            "laminar_moe_router_gemm_fast_coop_1r",
            1,
            [n as u32, 1, 1],
            &mut rng,
        );
        for nt in 2usize..=8usize {
            let name = format!("laminar_moe_router_gemm_fast_t{nt}");
            check_rg(&name, nt, [(n as u32).div_ceil(8), 1, 1], &mut rng);
        }
        if has_m4 {
            check_rg(
                "laminar_moe_router_gemm_m4_16x32x64",
                19,
                [(n as u32).div_ceil(32), 19u32.div_ceil(16), 1],
                &mut rng,
            );
            check_rg(
                "laminar_moe_router_gemm_m4_64x32x64",
                71,
                [(n as u32).div_ceil(32), 71u32.div_ceil(64), 1],
                &mut rng,
            );
        }
    }

    // 3. Parallel SIMD Router Group Top-K (all 3 scoring modes: softmax, sigmoid, sqrtsoftplus)
    {
        let n_tokens = 4usize;
        let num_experts = 512usize;
        let top_k = 16usize;
        let logits: Vec<f32> = (0..n_tokens * num_experts)
            .map(|_| rng.next_f32(-3.0, 3.0))
            .collect();
        let bias: Vec<f32> = (0..num_experts).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let l_buf = upload_slice(&rt, &logits);
        let b_buf = upload_slice(&rt, &bias);
        let pipe = rt
            .library_pipeline(&lib, "laminar_moe_router_group_topk_fast")
            .expect("router_group_topk_fast");
        for scoring_mode in 0u32..=2u32 {
            let ids_buf = rt.alloc_buffer(n_tokens * top_k * 4).expect("ids");
            let wts_buf = rt.alloc_buffer(n_tokens * top_k * 4).expect("wts");
            let p = RouterGroupTopkParams {
                n_tokens: n_tokens as u32,
                num_experts: num_experts as u32,
                top_k: top_k as u32,
                n_group: 1,
                topk_group: 1,
                scoring_mode,
                has_bias: 1,
                renorm: 1,
                routed_scaling_factor: 2.5,
            };
            rt.dispatch_device_buffers(
                &pipe,
                &[&l_buf, &b_buf, &ids_buf, &wts_buf],
                as_bytes(&p),
                [n_tokens as u32, 1, 1],
                [128, 1, 1],
                1,
            )
            .expect("router_group_topk_fast");
            let got_ids = read_u32(&ids_buf, n_tokens * top_k);
            let got_wts = read_f32(&wts_buf, n_tokens * top_k);
            for t in 0..n_tokens {
                let row = &logits[t * num_experts..(t + 1) * num_experts];
                let mut scores = vec![0.0f64; num_experts];
                if scoring_mode == 0 {
                    let rmax = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
                    let mut sum = 0.0f64;
                    for (e, &l) in row.iter().enumerate() {
                        let ex = (f64::from(l) - rmax).exp();
                        scores[e] = ex;
                        sum += ex;
                    }
                    for s in &mut scores {
                        *s /= sum + 1e-20;
                    }
                } else if scoring_mode == 1 {
                    for (e, &l) in row.iter().enumerate() {
                        scores[e] = 1.0 / (1.0 + (-f64::from(l)).exp());
                    }
                } else {
                    for (e, &l) in row.iter().enumerate() {
                        let lf = f64::from(l);
                        let sp = if lf > 20.0 { lf } else { (1.0 + lf.exp()).ln() };
                        scores[e] = sp.max(0.0).sqrt();
                    }
                }
                let mut order: Vec<(usize, f64)> = scores
                    .iter()
                    .enumerate()
                    .map(|(e, &sc)| (e, sc + f64::from(bias[e])))
                    .collect();
                order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let wsum: f64 = order[..top_k].iter().map(|&(e, _)| scores[e]).sum();
                let scale = 2.5 / (wsum + 1e-20);
                for k in 0..top_k {
                    let exp_e = order[k].0 as u32;
                    let exp_w = scores[order[k].0] * scale;
                    assert_eq!(
                        got_ids[t * top_k + k],
                        exp_e,
                        "router topk id mismatch mode={scoring_mode} t={t} k={k}"
                    );
                    assert!(
                        (f64::from(got_wts[t * top_k + k]) - exp_w).abs() < 1e-4,
                        "router topk weight mismatch mode={scoring_mode} t={t} k={k}"
                    );
                }
            }
        }
    }

    // 4. Vectorized bfloat4 RMSNorm (plus_one=0 and plus_one=1)
    {
        let rows = 5usize;
        let dim = 3072usize;
        let eps = 1e-6f32;
        let x_bf: Vec<u16> = (0..rows * dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.0, 1.0)))
            .collect();
        let w_bf: Vec<u16> = (0..dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 1.5)))
            .collect();
        let x_buf = upload_slice(&rt, &x_bf);
        let w_buf = upload_slice(&rt, &w_bf);
        let pipe = rt
            .library_pipeline(&lib, "laminar_rmsnorm_bf16_fast_bf4")
            .expect("rmsnorm_bf4");
        for plus_one in [0u32, 1u32] {
            let mut expected = vec![0.0f64; rows * dim];
            for r in 0..rows {
                let mut ssq = 0.0f64;
                for d in 0..dim {
                    let v = bf16_bits_to_f64(x_bf[r * dim + d]);
                    ssq += v * v;
                }
                let inv = 1.0 / (ssq / (dim as f64) + f64::from(eps)).sqrt();
                for d in 0..dim {
                    let v = bf16_bits_to_f64(x_bf[r * dim + d]);
                    let wt = bf16_bits_to_f64(w_bf[d]);
                    let sc = if plus_one != 0 { 1.0 + wt } else { wt };
                    expected[r * dim + d] = v * inv * sc;
                }
            }
            let y_buf = rt.alloc_buffer(rows * dim * 2).expect("y_buf");
            let p = RmsNormParams {
                eps,
                dim: dim as u32,
                rows: rows as u32,
                plus_one,
            };
            rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, &w_buf, &y_buf],
                as_bytes(&p),
                [rows as u32, 1, 1],
                [128, 1, 1],
                1,
            )
            .expect("rmsnorm_bf4");
            let got = read_bf16_f64(&y_buf, rows * dim);
            assert_bf16_close("rmsnorm_bf4", &got, &expected, 1.5e-2, 1.5e-2);
        }
    }

    // 5. Vectorized single-barrier fused iHC post-inject + pre-mix (num_streams=4)
    {
        let n_tokens = 3usize;
        let ns = 4usize;
        let dim = 256usize;
        let flat = ns * dim;
        let rms_eps = 1e-6f32;
        let hc_eps = 0.01f32;
        let hc_mag = 2.0f32;
        let streams_init: Vec<u16> = (0..n_tokens * flat)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let block_out: Vec<u16> = (0..n_tokens * dim)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let prev_post: Vec<f32> = (0..n_tokens * ns).map(|_| rng.next_f32(0.1, 1.5)).collect();
        let fn_w: Vec<f32> = (0..8 * flat).map(|_| rng.next_f32(-0.05, 0.05)).collect();
        let base: Vec<f32> = (0..8).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let scale = [0.25f32, 0.35f32];

        let mut exp_streams = vec![0.0f64; n_tokens * flat];
        let mut exp_hidden = vec![0.0f64; n_tokens * dim];
        let mut exp_post = vec![0.0f64; n_tokens * ns];
        for t in 0..n_tokens {
            let mut ssq = 0.0f64;
            let mut p_acc = [0.0f64; 4];
            let mut q_acc = [0.0f64; 4];
            for s in 0..ns {
                let pp = f64::from(prev_post[t * ns + s]);
                for d in 0..dim {
                    let o = s * dim + d;
                    let updated = f32_to_bf16_bits(
                        (bf16_bits_to_f64(streams_init[t * flat + o])
                            + pp * bf16_bits_to_f64(block_out[t * dim + d]))
                            as f32,
                    );
                    let v = bf16_bits_to_f64(updated);
                    exp_streams[t * flat + o] = v;
                    ssq += v * v;
                    for r in 0..4 {
                        p_acc[r] += f64::from(fn_w[r * flat + o]) * v;
                        q_acc[r] += f64::from(fn_w[(4 + r) * flat + o]) * v;
                    }
                }
            }
            let inv_rms = 1.0 / (ssq / (flat as f64) + f64::from(rms_eps)).sqrt();
            let mut pre = [0.0f64; 4];
            for r in 0..4 {
                let xpre = p_acc[r] * inv_rms * f64::from(scale[0]) + f64::from(base[r]);
                pre[r] = 1.0 / (1.0 + (-xpre).exp()) + f64::from(hc_eps);
                let xpost = q_acc[r] * inv_rms * f64::from(scale[1]) + f64::from(base[4 + r]);
                exp_post[t * ns + r] =
                    f64::from(hc_mag) / (1.0 + (-xpost).exp()) + f64::from(hc_eps);
            }
            for d in 0..dim {
                let mut acc = 0.0f64;
                for r in 0..4 {
                    acc += pre[r] * exp_streams[t * flat + r * dim + d];
                }
                exp_hidden[t * dim + d] = acc;
            }
        }

        let st_buf = upload_slice(&rt, &streams_init);
        let bo_buf = upload_slice(&rt, &block_out);
        let pp_buf = upload_slice(&rt, &prev_post);
        let fw_buf = upload_slice(&rt, &fn_w);
        let bs_buf = upload_slice(&rt, &base);
        let sc_buf = upload_slice(&rt, &scale);
        let oh_buf = rt.alloc_buffer(n_tokens * dim * 2).expect("oh");
        let op_buf = rt.alloc_buffer(n_tokens * ns * 4).expect("op");
        let p = IhcFusedParams {
            n_tokens: n_tokens as u32,
            num_streams: ns as u32,
            dim: dim as u32,
            rms_eps,
            hc_eps,
            hc_mag,
        };
        let pipe = rt
            .library_pipeline(&lib, "laminar_ihc_post_inject_pre_mix_bf16_fast_f4")
            .expect("ihc_fused_f4");
        rt.dispatch_device_buffers(
            &pipe,
            &[
                &st_buf, &bo_buf, &pp_buf, &fw_buf, &bs_buf, &sc_buf, &oh_buf, &op_buf,
            ],
            as_bytes(&p),
            [n_tokens as u32, 1, 1],
            [256, 1, 1],
            1,
        )
        .expect("ihc_fused_f4");
        let got_st = read_bf16_f64(&st_buf, n_tokens * flat);
        let got_oh = read_bf16_f64(&oh_buf, n_tokens * dim);
        let got_op: Vec<f64> = read_f32(&op_buf, n_tokens * ns)
            .into_iter()
            .map(f64::from)
            .collect();
        assert_bf16_close("ihc_streams", &got_st, &exp_streams, 1e-2, 1e-2);
        assert_bf16_close("ihc_hidden", &got_oh, &exp_hidden, 1.5e-2, 1.5e-2);
        assert_bf16_close("ihc_post", &got_op, &exp_post, 1e-3, 1e-3);
    }

    // 6. Vectorized SIMD Compressed Indexer Group Scorer (head_dim=128)
    {
        let n_queries = 5usize;
        let n_groups = 37usize;
        let n_heads = 16usize;
        let head_dim = 128usize;
        let scale = 1.0f32 / ((n_heads * head_dim) as f32).sqrt();
        let q: Vec<f32> = (0..n_queries * n_heads * head_dim)
            .map(|_| rng.next_f32(-0.8, 0.8))
            .collect();
        let kg: Vec<f32> = (0..n_groups * head_dim)
            .map(|_| rng.next_f32(-0.8, 0.8))
            .collect();
        let w: Vec<f32> = (0..n_queries * n_heads)
            .map(|_| rng.next_f32(-0.5, 1.2))
            .collect();
        let mut expected = vec![0.0f64; n_queries * n_groups];
        for qi in 0..n_queries {
            for g in 0..n_groups {
                let mut tot = 0.0f64;
                for h in 0..n_heads {
                    let mut d = 0.0f64;
                    for c in 0..head_dim {
                        d += f64::from(q[(qi * n_heads + h) * head_dim + c])
                            * f64::from(kg[g * head_dim + c]);
                    }
                    tot += d.max(0.0) * f64::from(w[qi * n_heads + h]) * f64::from(scale);
                }
                expected[qi * n_groups + g] = tot;
            }
        }
        let q_buf = upload_slice(&rt, &q);
        let k_buf = upload_slice(&rt, &kg);
        let w_buf = upload_slice(&rt, &w);
        let o_buf = rt.alloc_buffer(n_queries * n_groups * 4).expect("o_buf");
        let p = CompressedIndexerScoreParams {
            n_queries: n_queries as u32,
            n_groups: n_groups as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            scale,
        };
        let pipe = rt
            .library_pipeline(&lib, "laminar_compressed_indexer_group_score_fast_f4")
            .expect("idx_score_fast_f4");
        rt.dispatch_device_buffers(
            &pipe,
            &[&q_buf, &k_buf, &w_buf, &o_buf],
            as_bytes(&p),
            [(n_groups as u32).div_ceil(4), n_queries as u32, 1],
            [128, 1, 1],
            1,
        )
        .expect("idx_score_fast_f4");
        let got: Vec<f64> = read_f32(&o_buf, n_queries * n_groups)
            .into_iter()
            .map(f64::from)
            .collect();
        assert_bf16_close("idx_score_fast_f4", &got, &expected, 1e-4, 1e-4);
    }

    // 7. Dense INT4-G128 fast_u4_16l (M=1) & fast_u4_m8 (M=5)
    {
        let (n, k) = (73usize, 256usize);
        let kg = k / 128;
        let kw = k / 8;
        let mut w_p = vec![0u32; n * kw];
        let mut w_s = vec![0u16; n * kg];
        for r in 0..n {
            for g in 0..kg {
                w_s[r * kg + g] = f32_to_bf16_bits(rng.next_f32(0.02, 0.2));
            }
            for w in 0..kw {
                let mut pack = 0u32;
                for nib in 0..8 {
                    let q = (rng.next_u32() % 15) + 1; // 1..=15 -> -7..=+7
                    pack |= (q & 0xFu32) << (nib * 4);
                }
                w_p[r * kw + w] = pack;
            }
        }
        let wp_buf = upload_slice(&rt, &w_p);
        let ws_buf = upload_slice(&rt, &w_s);
        for (entry, m) in [
            ("laminar_gemm_int4_g128_fast_u4_16l", 1usize),
            ("laminar_gemm_int4_g128_fast_u4_m8", 5usize),
        ] {
            let x_bf: Vec<u16> = (0..m * k)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
                .collect();
            let mut expected = vec![0.0f64; m * n];
            for mi in 0..m {
                for r in 0..n {
                    let mut sum = 0.0f64;
                    for ci in 0..k {
                        let word = w_p[r * kw + ci / 8];
                        let q = ((word >> ((ci % 8) * 4)) & 0xFu32) as i32 - 8;
                        let sc = bf16_bits_to_f64(w_s[r * kg + ci / 128]);
                        let xv = bf16_bits_to_f64(x_bf[mi * k + ci]);
                        sum += xv * f64::from(q) * sc;
                    }
                    expected[mi * n + r] = sum;
                }
            }
            let x_buf = upload_slice(&rt, &x_bf);
            let y_buf = upload_slice(&rt, &vec![0u16; m * n]);
            let p = GemmDims {
                m: m as u32,
                n: n as u32,
                k: k as u32,
            };
            let pipe = rt.library_pipeline(&lib, entry).expect(entry);
            rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, &wp_buf, &ws_buf, &y_buf],
                as_bytes(&p),
                [(n as u32).div_ceil(8), 1, 1],
                [128, 1, 1],
                1,
            )
            .expect(entry);
            let got = read_bf16_f64(&y_buf, m * n);
            assert_bf16_close(entry, &got, &expected, 3e-2, 2e-2);
        }
    }

    // 8. Vectorized SwiGLU BF4, AddInplace BF4, and Parallel DFly2.1 LC Argmax+Conf
    {
        let n = 4096usize;
        let g_bf: Vec<u16> = (0..n)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-3.0, 3.0)))
            .collect();
        let u_bf: Vec<u16> = (0..n)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-2.0, 2.0)))
            .collect();
        let exp_sw: Vec<f64> = g_bf
            .iter()
            .zip(&u_bf)
            .map(|(&g, &u)| {
                let gf = bf16_bits_to_f64(g);
                (gf / (1.0 + (-gf).exp())) * bf16_bits_to_f64(u)
            })
            .collect();
        let g_buf = upload_slice(&rt, &g_bf);
        let u_buf = upload_slice(&rt, &u_bf);
        let y_buf = upload_slice(&rt, &vec![0u16; n]);
        let n32 = n as u32;
        let p_sw = rt
            .library_pipeline(&lib, "laminar_swiglu_bf16_fast_bf4")
            .expect("swiglu_bf4");
        rt.dispatch_device_buffers(
            &p_sw,
            &[&g_buf, &u_buf, &y_buf],
            as_bytes(&n32),
            [((n as u32) >> 2).div_ceil(128), 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("swiglu_bf4");
        assert_bf16_close("swiglu_bf4", &read_bf16_f64(&y_buf, n), &exp_sw, 2e-2, 2e-2);

        let exp_add: Vec<f64> = g_bf
            .iter()
            .zip(&u_bf)
            .map(|(&a, &b)| bf16_bits_to_f64(a) + bf16_bits_to_f64(b))
            .collect();
        let a_buf = upload_slice(&rt, &g_bf);
        let p_add = rt
            .library_pipeline(&lib, "laminar_add_inplace_bf16_fast_bf4")
            .expect("add_bf4");
        rt.dispatch_device_buffers(
            &p_add,
            &[&a_buf, &u_buf],
            as_bytes(&n32),
            [((n as u32) >> 2).div_ceil(128), 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("add_bf4");
        assert_bf16_close("add_bf4", &read_bf16_f64(&a_buf, n), &exp_add, 2e-2, 2e-2);

        // Parallel 2-stage DFly2.1 LC Add + Argmax + Conf
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct LcP {
                vocab: u32,
                h_dim: u32,
                lc_rank: u32,
                scale: f32,
                conf_bias: f32,
                compute_conf: u32,
            }
            let (vocab, h_dim, lc_rank) = (4096usize, 128usize, 32usize);
            let scale = 1.25f32;
            let conf_bias = -0.3f32;
            let mut bl: Vec<u16> = (0..vocab)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-2.0, 2.0)))
                .collect();
            let dl: Vec<u16> = (0..vocab)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
                .collect();
            bl[3117] = f32_to_bf16_bits(9.5);
            let hr: Vec<u16> = (0..h_dim)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
                .collect();
            let lf: Vec<u16> = (0..lc_rank)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
                .collect();
            let cw: Vec<f32> = (0..h_dim + lc_rank)
                .map(|_| rng.next_f32(-0.2, 0.2))
                .collect();
            let mut dot = f64::from(conf_bias);
            for d in 0..h_dim {
                dot += f64::from(cw[d]) * bf16_bits_to_f64(hr[d]);
            }
            for r in 0..lc_rank {
                dot += f64::from(cw[h_dim + r]) * bf16_bits_to_f64(lf[r]);
            }
            let exp_conf = 1.0 / (1.0 + (-dot).exp());
            let bl_buf = upload_slice(&rt, &bl);
            let dl_buf = upload_slice(&rt, &dl);
            let pv_buf = rt.alloc_buffer(64 * 4).expect("pv");
            let pi_buf = rt.alloc_buffer(64 * 4).expect("pi");
            let hr_buf = upload_slice(&rt, &hr);
            let lf_buf = upload_slice(&rt, &lf);
            let cw_buf = upload_slice(&rt, &cw);
            let out_res = rt.alloc_buffer(8).expect("out_res");
            let lp = LcP {
                vocab: vocab as u32,
                h_dim: h_dim as u32,
                lc_rank: lc_rank as u32,
                scale,
                conf_bias,
                compute_conf: 1,
            };
            let p_part = rt
                .library_pipeline(&lib, "laminar_dfly_lc_add_argmax_part_bf4")
                .expect("lc_part");
            let p_red = rt
                .library_pipeline(&lib, "laminar_dfly_lc_add_argmax_reduce_conf_bf4")
                .expect("lc_red");
            rt.dispatch_device_buffers(
                &p_part,
                &[&bl_buf, &dl_buf, &pv_buf, &pi_buf],
                as_bytes(&lp),
                [64, 1, 1],
                [128, 1, 1],
                1,
            )
            .expect("lc_part");
            rt.dispatch_device_buffers(
                &p_red,
                &[&pv_buf, &pi_buf, &hr_buf, &lf_buf, &cw_buf, &out_res],
                as_bytes(&lp),
                [1, 1, 1],
                [128, 1, 1],
                1,
            )
            .expect("lc_red");
            let raw_out = out_res.as_bytes();
            let got_tok = u32::from_le_bytes(raw_out[0..4].try_into().unwrap());
            let got_conf = f32::from_le_bytes(raw_out[4..8].try_into().unwrap());
            assert_eq!(got_tok, 3117, "lc parallel argmax mismatch");
            assert!(
                (f64::from(got_conf) - exp_conf).abs() < 1e-3,
                "lc conf mismatch: got={got_conf} exp={exp_conf}"
            );
        }
    }
}
