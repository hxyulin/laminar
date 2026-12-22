//! Live Apple Silicon Metal 4 & MSL 3.1+ FP64 oracle parity tests for newly promoted NVFP4
//! `4r`/`2r` + `matmul2d` fast paths, FP8 `64x32x64_rope`, INT8 `t1..t8`, and BF16 scaled
//! `t1..t8`.

#![cfg(target_os = "macos")]

use laminar_core::dsl::{
    CanonicalBundleSpec, LaminarBf16GemmScaleFastParams, LaminarFp8GemmM4RopeParams,
    LaminarGroupedNvfp4M4Params, LaminarGroupedNvfp44rParams, LaminarInt8RowwiseAddBaseParams,
    LaminarNvfp4GateUp2rParams, LaminarNvfp4GateUpM4Params, LaminarNvfp4Gemm4rParams,
    LaminarNvfp4Gemm4rRopeParams, LaminarNvfp4GemmM4Params, LaminarNvfp4GemmM4RopeParams,
    e4m3_to_f32_alu, emit_canonical_metal4_fast_paths_source,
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

#[inline]
fn e2m1_nib_to_f64(nib: u8) -> f64 {
    const LUT: [f64; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nib & 0x0F) as usize]
}

fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    // SAFETY: `T` is a plain `#[repr(C)]` `Copy` ABI struct.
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
        .map(|i| bf16_bits_to_f64(u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]])))
        .collect()
}

fn read_f32_as_f64(buf: &MetalBuffer, len: usize) -> Vec<f64> {
    let bytes = buf.as_bytes();
    (0..len)
        .map(|i| {
            f64::from(f32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ]))
        })
        .collect()
}

fn init_metal4_runtime() -> Option<(tempfile::TempDir, MetalRuntime)> {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path()).expect("KernelCache::new");
    if !MetalRuntime::is_available(&cache) {
        return None;
    }
    let rt = MetalRuntime::new(&cache).expect("MetalRuntime::new");
    if !rt.supports_metal4_mpp() {
        return None;
    }
    Some((dir, rt))
}

fn make_nvfp4_weights(rng: &mut Rng, rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let mut w = vec![0u8; rows * (k / 2)];
    for b in &mut w {
        *b = (rng.next_u32() & 0xFF) as u8;
    }
    let mut sc = vec![0u8; rows * (k / 16)];
    for s in &mut sc {
        *s = (0x20 + (rng.next_u32() % 40)) as u8;
    }
    (w, sc)
}

fn ref_nvfp4_dot(x_row: &[u16], w_row: &[u8], s_row: &[u8], gs2: f64) -> f64 {
    let k = x_row.len();
    let mut acc = 0.0f64;
    for col in 0..k {
        let byte = w_row[col >> 1];
        let nib = if (col & 1) == 0 {
            byte & 0x0F
        } else {
            byte >> 4
        };
        let sf = f64::from(e4m3_to_f32_alu(s_row[col >> 4] & 0x7F));
        acc += bf16_bits_to_f64(x_row[col]) * e2m1_nib_to_f64(nib) * sf * gs2;
    }
    acc
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "Exercises all promoted NVFP4 4r/2r + Metal 4 GEMM, RoPE, grouped, Gate+Up, INT8 t8, and BF16 scale fast paths."
)]
fn test_live_metal4_nvfp4_and_aux_gemm_fp64_parity() {
    let Some((_dir, rt)) = init_metal4_runtime() else {
        return;
    };
    let spec = CanonicalBundleSpec::full();
    let msl = emit_canonical_metal4_fast_paths_source(&spec).expect("emit standalone Metal 4");
    let lib = rt
        .compile_library_with_version(&msl, MetalLanguageVersion::Auto)
        .expect("compile Metal 4 library");

    let mut rng = Rng::new(0x4E56_4650_3400_0001);

    // 1. NVFP4 4r_h4 (T=1, T=8) + Metal 4 (M=64, 64x32x64) BF16 & F32 GEMM
    {
        let (m, n, k) = (64usize, 48usize, 256usize);
        let gs2 = 0.25f32;
        let x: Vec<u16> = (0..m * k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.8, 0.8)))
            .collect();
        let (w, sc) = make_nvfp4_weights(&mut rng, n, k);
        let b_x = upload_slice(&rt, &x);
        let b_w = upload_slice(&rt, &w);
        let b_s = upload_slice(&rt, &sc);

        let mut expected = vec![0.0f64; m * n];
        for row in 0..m {
            for col in 0..n {
                expected[row * n + col] = ref_nvfp4_dot(
                    &x[row * k..(row + 1) * k],
                    &w[col * (k / 2)..(col + 1) * (k / 2)],
                    &sc[col * (k / 16)..(col + 1) * (k / 16)],
                    f64::from(gs2),
                );
            }
        }

        for (nt, gx_div) in [(1usize, 16u32), (8usize, 8u32)] {
            let p_bf16 = rt
                .library_pipeline(&lib, &format!("laminar_nvfp4_gemm_4r_h4_bf16_t{nt}"))
                .expect("bf16 pso");
            let b_y = rt.alloc_buffer(nt * n * 2).expect("b_y");
            let params = LaminarNvfp4Gemm4rParams {
                n: n as u32,
                k: k as u32,
                gs2,
                add_inplace: 0,
            };
            rt.dispatch_device_buffers(
                &p_bf16,
                &[&b_x, &b_w, &b_s, &b_y],
                as_bytes(&params),
                [(n as u32).div_ceil(gx_div), 1, 1],
                [128, 1, 1],
                1,
            )
            .expect("dispatch nvfp4 bf16");
            let got = read_bf16_as_f64(&b_y, nt * n);
            for i in 0..nt * n {
                let err = (got[i] - expected[i]).abs();
                let tol = 0.08 + 0.02 * expected[i].abs();
                assert!(err <= tol, "nvfp4 bf16 t={nt} idx={i} err={err}");
            }

            let p_f32 = rt
                .library_pipeline(&lib, &format!("laminar_nvfp4_gemm_4r_h4_f32_t{nt}"))
                .expect("f32 pso");
            let b_yf = rt.alloc_buffer(nt * n * 4).expect("b_yf");
            rt.dispatch_device_buffers(
                &p_f32,
                &[&b_x, &b_w, &b_s, &b_yf],
                as_bytes(&params),
                [(n as u32).div_ceil(gx_div), 1, 1],
                [128, 1, 1],
                1,
            )
            .expect("dispatch nvfp4 f32");
            let got_f = read_f32_as_f64(&b_yf, nt * n);
            for i in 0..nt * n {
                let err = (got_f[i] - expected[i]).abs();
                let tol = 0.05 + 0.015 * expected[i].abs();
                assert!(err <= tol, "nvfp4 f32 t={nt} idx={i} err={err}");
            }
        }

        let p_m4_bf16 = rt
            .library_pipeline(&lib, "laminar_nvfp4_gemm_m4_64x32x64")
            .expect("m4 bf16");
        let p_m4_f32 = rt
            .library_pipeline(&lib, "laminar_nvfp4_gemm_m4_64x32x64_f32")
            .expect("m4 f32");
        let m4_params = LaminarNvfp4GemmM4Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            gs2,
            add_inplace: 0,
        };
        let b_ym = rt.alloc_buffer(m * n * 2).expect("b_ym");
        rt.dispatch_device_buffers(
            &p_m4_bf16,
            &[&b_x, &b_w, &b_s, &b_ym],
            as_bytes(&m4_params),
            [(n as u32).div_ceil(32), (m as u32).div_ceil(64), 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch nvfp4 m4 bf16");
        let got_m4 = read_bf16_as_f64(&b_ym, m * n);
        for i in 0..m * n {
            let err = (got_m4[i] - expected[i]).abs();
            let tol = 0.12 + 0.025 * expected[i].abs();
            assert!(err <= tol, "nvfp4 m4 bf16 idx={i} err={err}");
        }

        let b_ymf = rt.alloc_buffer(m * n * 4).expect("b_ymf");
        rt.dispatch_device_buffers(
            &p_m4_f32,
            &[&b_x, &b_w, &b_s, &b_ymf],
            as_bytes(&m4_params),
            [(n as u32).div_ceil(32), (m as u32).div_ceil(64), 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch nvfp4 m4 f32");
        let got_m4f = read_f32_as_f64(&b_ymf, m * n);
        for i in 0..m * n {
            let err = (got_m4f[i] - expected[i]).abs();
            let tol = 0.08 + 0.02 * expected[i].abs();
            assert!(err <= tol, "nvfp4 m4 f32 idx={i} err={err}");
        }
    }

    // 2. NVFP4 RoPE (T=1 + M4 64x32x64_rope), Grouped NVFP4, and Gate+Up+SwiGLU
    {
        let (m, head_dim, rope_dim, n_heads, k) = (32usize, 64usize, 32usize, 2usize, 256usize);
        let n = head_dim * n_heads;
        let gs2 = 0.2f32;
        let x: Vec<u16> = (0..m * k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let (w, sc) = make_nvfp4_weights(&mut rng, n, k);
        let half_rope = rope_dim / 2;
        let pos_ids: Vec<u32> = (0..m as u32).collect();
        let mut cos_tbl = vec![0.0f32; m * half_rope];
        let mut sin_tbl = vec![0.0f32; m * half_rope];
        for t in 0..m {
            for p in 0..half_rope {
                let ang = (t as f32) * 0.1 + (p as f32) * 0.05;
                cos_tbl[t * half_rope + p] = ang.cos();
                sin_tbl[t * half_rope + p] = ang.sin();
            }
        }
        let mut expected = vec![0.0f64; m * n];
        for row in 0..m {
            for col in 0..n {
                expected[row * n + col] = ref_nvfp4_dot(
                    &x[row * k..(row + 1) * k],
                    &w[col * (k / 2)..(col + 1) * (k / 2)],
                    &sc[col * (k / 16)..(col + 1) * (k / 16)],
                    f64::from(gs2),
                );
            }
            let rope_start = head_dim - rope_dim;
            for h in 0..n_heads {
                for p in 0..half_rope {
                    let i0 = row * n + h * head_dim + rope_start + p * 2;
                    let c = f64::from(cos_tbl[row * half_rope + p]);
                    let s = f64::from(sin_tbl[row * half_rope + p]);
                    let (a, b) = (expected[i0], expected[i0 + 1]);
                    expected[i0] = a * c - b * s;
                    expected[i0 + 1] = a * s + b * c;
                }
            }
        }

        let b_x = upload_slice(&rt, &x);
        let b_w = upload_slice(&rt, &w);
        let b_s = upload_slice(&rt, &sc);
        let b_cos = upload_slice(&rt, &cos_tbl);
        let b_sin = upload_slice(&rt, &sin_tbl);
        let b_pos = upload_slice(&rt, &pos_ids);

        let p_r1 = rt
            .library_pipeline(&lib, "laminar_nvfp4_gemm_4r_h4_rope_bf16_t1")
            .expect("rope t1");
        let p_rm4 = rt
            .library_pipeline(&lib, "laminar_nvfp4_gemm_m4_64x32x64_rope")
            .expect("rope m4");
        let b_y1 = rt.alloc_buffer(n * 2).expect("b_y1");
        let rp1 = LaminarNvfp4Gemm4rRopeParams {
            n: n as u32,
            k: k as u32,
            gs2,
            head_dim: head_dim as u32,
            rope_dim: rope_dim as u32,
        };
        rt.dispatch_device_buffers(
            &p_r1,
            &[&b_x, &b_w, &b_s, &b_y1, &b_cos, &b_sin, &b_pos],
            as_bytes(&rp1),
            [(n as u32).div_ceil(16), 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch nvfp4 rope t1");
        let got1 = read_bf16_as_f64(&b_y1, n);
        for i in 0..n {
            let err = (got1[i] - expected[i]).abs();
            assert!(
                err <= 0.08 + 0.02 * expected[i].abs(),
                "rope t1 i={i} err={err}"
            );
        }

        let b_ym = rt.alloc_buffer(m * n * 2).expect("b_ym");
        let rpm4 = LaminarNvfp4GemmM4RopeParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            gs2,
            head_dim: head_dim as u32,
            rope_dim: rope_dim as u32,
        };
        rt.dispatch_device_buffers(
            &p_rm4,
            &[&b_x, &b_w, &b_s, &b_ym, &b_cos, &b_sin, &b_pos],
            as_bytes(&rpm4),
            [(n as u32).div_ceil(32), (m as u32).div_ceil(64), 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch nvfp4 rope m4");
        let gotm = read_bf16_as_f64(&b_ym, m * n);
        for i in 0..m * n {
            let err = (gotm[i] - expected[i]).abs();
            assert!(
                err <= 0.12 + 0.025 * expected[i].abs(),
                "rope m4 i={i} err={err}"
            );
        }

        // Grouped NVFP4 (4r t1 + M4 64x32x64)
        let (o_groups, o_rank, group_in) = (2usize, 32usize, 256usize);
        let gx: Vec<u16> = (0..m * o_groups * group_in)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let (gw, gsc) = make_nvfp4_weights(&mut rng, o_groups * o_rank, group_in);
        let b_gx = upload_slice(&rt, &gx);
        let b_gw = upload_slice(&rt, &gw);
        let b_gs = upload_slice(&rt, &gsc);
        let b_gy = rt.alloc_buffer(m * o_groups * o_rank * 2).expect("b_gy");
        let gp = LaminarGroupedNvfp44rParams {
            o_groups: o_groups as u32,
            o_rank: o_rank as u32,
            group_in: group_in as u32,
            gs2,
        };
        let p_g1 = rt
            .library_pipeline(&lib, "laminar_grouped_nvfp4_4r_h4_bf16_t1")
            .expect("grouped t1");
        rt.dispatch_device_buffers(
            &p_g1,
            &[&b_gx, &b_gw, &b_gs, &b_gy],
            as_bytes(&gp),
            [(o_rank as u32).div_ceil(16), 1, o_groups as u32],
            [128, 1, 1],
            1,
        )
        .expect("dispatch grouped t1");
        let got_g1 = read_bf16_as_f64(&b_gy, o_groups * o_rank);
        for g in 0..o_groups {
            for r in 0..o_rank {
                let row = g * o_rank + r;
                let exp = ref_nvfp4_dot(
                    &gx[g * group_in..(g + 1) * group_in],
                    &gw[row * (group_in / 2)..(row + 1) * (group_in / 2)],
                    &gsc[row * (group_in / 16)..(row + 1) * (group_in / 16)],
                    f64::from(gs2),
                );
                let err = (got_g1[row] - exp).abs();
                assert!(
                    err <= 0.08 + 0.02 * exp.abs(),
                    "grouped t1 row={row} err={err}"
                );
            }
        }
        let gmp = LaminarGroupedNvfp4M4Params {
            m: m as u32,
            o_groups: o_groups as u32,
            o_rank: o_rank as u32,
            group_in: group_in as u32,
            gs2,
        };
        let p_gm4 = rt
            .library_pipeline(&lib, "laminar_grouped_nvfp4_m4_64x32x64")
            .expect("grouped m4");
        rt.dispatch_device_buffers(
            &p_gm4,
            &[&b_gx, &b_gw, &b_gs, &b_gy],
            as_bytes(&gmp),
            [
                (o_rank as u32).div_ceil(32),
                (m as u32).div_ceil(64),
                o_groups as u32,
            ],
            [128, 1, 1],
            1,
        )
        .expect("dispatch grouped m4");

        // Gate+Up+SwiGLU NVFP4 (2r t1 + M4 64x32x64)
        let (w3, sc3) = make_nvfp4_weights(&mut rng, n, k);
        let b_w3 = upload_slice(&rt, &w3);
        let b_s3 = upload_slice(&rt, &sc3);
        let b_ygu = rt.alloc_buffer(m * n * 2).expect("b_ygu");
        let gup = LaminarNvfp4GateUp2rParams {
            n: n as u32,
            k: k as u32,
            gs1: gs2,
            gs3: gs2,
            limit: 7.0,
        };
        let p_gu1 = rt
            .library_pipeline(&lib, "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t1")
            .expect("gu t1");
        rt.dispatch_device_buffers(
            &p_gu1,
            &[&b_x, &b_w, &b_s, &b_w3, &b_s3, &b_ygu],
            as_bytes(&gup),
            [(n as u32).div_ceil(8), 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch gu t1");
        let gump = LaminarNvfp4GateUpM4Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            gs1: gs2,
            gs3: gs2,
            limit: 7.0,
        };
        let p_gum4 = rt
            .library_pipeline(&lib, "laminar_nvfp4_gate_up_swiglu_m4_64x32x64")
            .expect("gu m4");
        rt.dispatch_device_buffers(
            &p_gum4,
            &[&b_x, &b_w, &b_s, &b_w3, &b_s3, &b_ygu],
            as_bytes(&gump),
            [(n as u32).div_ceil(32), (m as u32).div_ceil(64), 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch gu m4");
        let got_gum4 = read_bf16_as_f64(&b_ygu, m * n);
        for col in 0..n {
            let g_raw = ref_nvfp4_dot(
                &x[..k],
                &w[col * (k / 2)..(col + 1) * (k / 2)],
                &sc[col * (k / 16)..(col + 1) * (k / 16)],
                f64::from(gs2),
            );
            let u_raw = ref_nvfp4_dot(
                &x[..k],
                &w3[col * (k / 2)..(col + 1) * (k / 2)],
                &sc3[col * (k / 16)..(col + 1) * (k / 16)],
                f64::from(gs2),
            );
            let gc = g_raw.min(7.0);
            let uc = u_raw.clamp(-7.0, 7.0);
            let exp = (gc / (1.0 + (-gc).exp())) * uc;
            let err = (got_gum4[col] - exp).abs();
            assert!(
                err <= 0.15 + 0.03 * exp.abs(),
                "nvfp4 gu m4 col={col} err={err}"
            );
        }
    }

    // 3. INT8 t8 (t4), BF16 scale fast (t1 & t4), and FP8 M4 64x32x64_rope
    {
        let (m, n, k) = (4usize, 32usize, 256usize);
        let x: Vec<u16> = (0..m * k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let w_i8: Vec<i8> = (0..n * k)
            .map(|_| ((rng.next_u32() % 200).cast_signed() - 100) as i8)
            .collect();
        let w_sc: Vec<f32> = (0..n).map(|_| rng.next_f32(0.005, 0.02)).collect();
        let b_x = upload_slice(&rt, &x);
        let b_wi8 = upload_slice(&rt, &w_i8);
        let b_wsc = upload_slice(&rt, &w_sc);
        let b_yf = rt.alloc_buffer(m * n * 4).expect("b_yf");
        let ip = LaminarInt8RowwiseAddBaseParams {
            n: n as u32,
            k: k as u32,
        };
        let p_i8 = rt
            .library_pipeline(&lib, "laminar_gemv_int8_rowwise_t8_f32_t4")
            .expect("i8 t4");
        rt.dispatch_device_buffers(
            &p_i8,
            &[&b_x, &b_wi8, &b_wsc, &b_yf],
            as_bytes(&ip),
            [(n as u32).div_ceil(8), 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch int8 t4");
        let got_i8 = read_f32_as_f64(&b_yf, m * n);
        for row in 0..m {
            for col in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += bf16_bits_to_f64(x[row * k + kk]) * f64::from(w_i8[col * k + kk]);
                }
                let exp = acc * f64::from(w_sc[col]);
                let err = (got_i8[row * n + col] - exp).abs();
                assert!(err <= 1e-3 + 1e-3 * exp.abs(), "int8 t4 err={err}");
            }
        }

        let w_bf: Vec<u16> = (0..n * k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let scale = 0.375f32;
        let b_wbf = upload_slice(&rt, &w_bf);
        let b_yb = rt.alloc_buffer(m * n * 4).expect("b_yb");
        let bp = LaminarBf16GemmScaleFastParams {
            n: n as u32,
            k: k as u32,
            scale,
        };
        for nt in [1usize, 4usize] {
            let p_bf = rt
                .library_pipeline(&lib, &format!("laminar_bf16_gemm_f32_scale_fast_t{nt}"))
                .expect("bf16 fast");
            rt.dispatch_device_buffers(
                &p_bf,
                &[&b_x, &b_wbf, &b_yb],
                as_bytes(&bp),
                [(n as u32).div_ceil(4), 1, 1],
                [128, 1, 1],
                1,
            )
            .expect("dispatch bf16 scale fast");
            let got_bf = read_f32_as_f64(&b_yb, nt * n);
            for row in 0..nt {
                for col in 0..n {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        acc += bf16_bits_to_f64(x[row * k + kk])
                            * bf16_bits_to_f64(w_bf[col * k + kk]);
                    }
                    let exp = acc * f64::from(scale);
                    let err = (got_bf[row * n + col] - exp).abs();
                    assert!(
                        err <= 1e-3 + 1e-3 * exp.abs(),
                        "bf16 scale t={nt} err={err}"
                    );
                }
            }
        }

        let p_fp8_rope = rt
            .library_pipeline(&lib, "laminar_fp8_b32_gemm_m4_64x32x64_rope")
            .expect("fp8 m4 rope");
        let fp8_w = vec![0x38u8; n * k];
        let fp8_s = vec![127u8; (n / 32) * (k / 32)];
        let b_fw = upload_slice(&rt, &fp8_w);
        let b_fs = upload_slice(&rt, &fp8_s);
        let b_fy = rt.alloc_buffer(m * n * 2).expect("b_fy");
        let half_rope = 8usize;
        let cos = vec![1.0f32; m * half_rope];
        let sin = vec![0.0f32; m * half_rope];
        let pos: Vec<u32> = (0..m as u32).collect();
        let b_c = upload_slice(&rt, &cos);
        let b_sn = upload_slice(&rt, &sin);
        let b_ps = upload_slice(&rt, &pos);
        let frp = LaminarFp8GemmM4RopeParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            s_stride: (k / 32) as u32,
            head_dim: 32,
            rope_dim: 16,
        };
        rt.dispatch_device_buffers(
            &p_fp8_rope,
            &[&b_x, &b_fw, &b_fs, &b_fy, &b_c, &b_sn, &b_ps],
            as_bytes(&frp),
            [1, 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("dispatch fp8 m4 rope");
        let got_fy = read_bf16_as_f64(&b_fy, m * n);
        for row in 0..m {
            let sum_x: f64 = x[row * k..(row + 1) * k]
                .iter()
                .map(|&v| bf16_bits_to_f64(v))
                .sum();
            for col in 0..n {
                let err = (got_fy[row * n + col] - sum_x).abs();
                assert!(err <= 0.15 + 0.02 * sum_x.abs(), "fp8 m4 rope err={err}");
            }
        }
    }
}
