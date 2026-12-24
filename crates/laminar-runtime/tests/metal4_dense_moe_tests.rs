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
        let s_bf: Vec<u16> = (0..nb * kb)
            .map(|_| f32_to_bf16_bits(rng.next_f32(0.05, 0.25)))
            .collect();
        let w_buf = upload_slice(&rt, &w_u8);
        let s_buf = upload_slice(&rt, &s_bf);

        let check_fp8 = |entry: &str, m: usize, grid: [u32; 3], rng: &mut Rng| {
            let x_bf: Vec<u16> = (0..m * k)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
                .collect();
            let mut expected = vec![0.0f64; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut sum = 0.0f64;
                    for ki in 0..k {
                        let sc = bf16_bits_to_f64(s_bf[(ni / 128) * kb + (ki / 128)]);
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
        for nt in 2usize..=8usize {
            let name = format!("laminar_gemm_fp8_b128_fast_t{nt}");
            check_fp8(&name, nt, [(n as u32).div_ceil(8), 1, 1], &mut rng);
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
        }

        // 4B. CSR fast_u2 + Metal 4 CSR (M = 20 so expert 0 crosses BM=16 boundary!)
        {
            let nt = 20usize;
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
                    [(id as u32).div_ceil(4), nu, 1],
                ),
                (
                    "laminar_moe_int4_g128_gu_csr_m4",
                    [(id as u32).div_ceil(32), nu, 1],
                ),
            ] {
                if entry.ends_with("_m4") && !has_m4 {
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
                    [(hd as u32).div_ceil(4), nu, 1],
                ),
                (
                    "laminar_moe_int4_g128_dn_csr_m4",
                    [(hd as u32).div_ceil(32), nu, 1],
                ),
            ] {
                if entry.ends_with("_m4") && !has_m4 {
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
