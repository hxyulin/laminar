//! FP8 8l2r/16l1r/8l1r, BF16 16l2r, BMM 2r/8l2r, INT4 t2..t8/4l/coop, CSR group, and ReLU2 sparse parity tests.

use laminar_core::dsl::{
    CanonicalBundleSpec, CanonicalWeightPrecision, e4m3_to_f32_alu,
    emit_canonical_metal4_fast_paths_source,
};
use laminar_runtime::{KernelCache, MetalLanguageVersion, MetalRuntime};

use super::common::{
    BmmDims, GemmDims, Rng, as_bytes, assert_bf16_close, bf16_bits_to_f64, f32_to_bf16_bits,
    read_bf16_f64, read_u32, upload_slice,
};

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "end-to-end FP64 parity test covering FP8 8l2r/sn, INT4 t2..t8, BMM 2r, elementwise bf4, and ReLU2 sparse kernels"
)]
fn metal4_fp8_8l2r_int4_t_bmm_2r_and_relu2_sparse_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path()).expect("KernelCache::new");
    let rt = MetalRuntime::new(&cache).expect("Apple Silicon Metal runtime");
    let mut spec = CanonicalBundleSpec::default();
    spec.weight_precisions.push(CanonicalWeightPrecision::Bf16);
    spec.include_frontier_ops = true;
    let src = emit_canonical_metal4_fast_paths_source(&spec).expect("emit fast paths");
    let lib = rt
        .compile_library_with_version(&src, MetalLanguageVersion::Auto)
        .expect("compile Metal library");
    let mut rng = Rng::new(0x9e37_79b9_7f4a_7c15);

    // 1. FP8-B128 8l2r & sn t2..t8 parity (non-multiple-of-32 N=259, K=384)
    {
        let (n, k) = (259usize, 384usize);
        let kb = k.div_ceil(128);
        let nb = n.div_ceil(128);
        let w_u8: Vec<u8> = (0..n * k).map(|_| rng.next_u32() as u8 & 0x77).collect();
        let s_f32: Vec<f32> = (0..nb * kb).map(|_| rng.next_f32(0.01, 0.2)).collect();
        let w_buf = upload_slice(&rt, &w_u8);
        let s_buf = upload_slice(&rt, &s_f32);
        for nt in [2usize, 5, 6, 8] {
            let x_bf: Vec<u16> = (0..nt * k)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
                .collect();
            let mut expected = vec![0.0f64; nt * n];
            for m in 0..nt {
                for ni in 0..n {
                    let mut sum = 0.0f64;
                    for ki in 0..k {
                        let sc = f64::from(s_f32[(ni / 128) * kb + (ki / 128)]);
                        let wv = f64::from(e4m3_to_f32_alu(w_u8[ni * k + ki])) * sc;
                        sum += bf16_bits_to_f64(x_bf[m * k + ki]) * wv;
                    }
                    expected[m * n + ni] = sum;
                }
            }
            let x_buf = upload_slice(&rt, &x_bf);
            let y_buf = rt.alloc_buffer(nt * n * 2).expect("y_buf");
            let p = GemmDims {
                m: nt as u32,
                n: n as u32,
                k: k as u32,
            };
            let entry_8l = format!("laminar_gemm_fp8_b128_fast_u4_8l2r_t{nt}");
            let pipe_8l = rt.library_pipeline(&lib, &entry_8l).expect(&entry_8l);
            rt.dispatch_device_buffers(
                &pipe_8l,
                &[&x_buf, &w_buf, &s_buf, &y_buf],
                as_bytes(&p),
                [(n as u32).div_ceil(32), 1, 1],
                [128, 1, 1],
                1,
            )
            .expect(&entry_8l);
            assert_bf16_close(
                &entry_8l,
                &read_bf16_f64(&y_buf, nt * n),
                &expected,
                2.5e-2,
                2.5e-2,
            );

            let entry_sn = format!("laminar_gemm_fp8_b128_fast_u4_sn_t{nt}");
            let pipe_sn = rt.library_pipeline(&lib, &entry_sn).expect(&entry_sn);
            rt.dispatch_device_buffers(
                &pipe_sn,
                &[&x_buf, &w_buf, &s_buf, &y_buf],
                as_bytes(&p),
                [(n as u32).div_ceil(4), 1, 1],
                [64, 1, 1],
                1,
            )
            .expect(&entry_sn);
            assert_bf16_close(
                &entry_sn,
                &read_bf16_f64(&y_buf, nt * n),
                &expected,
                2.5e-2,
                2.5e-2,
            );
        }
    }

    // 2. Dense INT4-G128 compile-time specialized t2..t8 parity (N=133, K=256)
    {
        let (n, k) = (133usize, 256usize);
        let kw = k / 8;
        let kg = k.div_ceil(128);
        let wp: Vec<u32> = (0..n * kw).map(|_| rng.next_u32()).collect();
        let sc: Vec<u16> = (0..n * kg)
            .map(|_| f32_to_bf16_bits(rng.next_f32(0.01, 0.25)))
            .collect();
        let wp_buf = upload_slice(&rt, &wp);
        let sc_buf = upload_slice(&rt, &sc);
        for nt in [2usize, 5, 6, 8] {
            let x_bf: Vec<u16> = (0..nt * k)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
                .collect();
            let mut expected = vec![0.0f64; nt * n];
            for m in 0..nt {
                for ni in 0..n {
                    let mut sum = 0.0f64;
                    for ki in 0..k {
                        let word = wp[ni * kw + (ki / 8)];
                        let q = (((word >> ((ki % 8) * 4)) & 0xf) as i32) - 8;
                        let s = bf16_bits_to_f64(sc[ni * kg + (ki / 128)]);
                        sum += bf16_bits_to_f64(x_bf[m * k + ki]) * f64::from(q) * s;
                    }
                    expected[m * n + ni] = sum;
                }
            }
            let x_buf = upload_slice(&rt, &x_bf);
            let y_buf = rt.alloc_buffer(nt * n * 2).expect("y_buf");
            let p = GemmDims {
                m: nt as u32,
                n: n as u32,
                k: k as u32,
            };
            let entry = format!("laminar_gemm_int4_g128_fast_u4_t{nt}");
            let pipe = rt.library_pipeline(&lib, &entry).expect(&entry);
            rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, &wp_buf, &sc_buf, &y_buf],
                as_bytes(&p),
                [(n as u32).div_ceil(8), 1, 1],
                [128, 1, 1],
                1,
            )
            .expect(&entry);
            assert_bf16_close(
                &entry,
                &read_bf16_f64(&y_buf, nt * n),
                &expected,
                3e-2,
                3e-2,
            );
        }
    }

    // 3. Strided BMM 2r t2..t8 parity (H=4, N=73, K=128)
    {
        let (h, n, k, sx, sy) = (4usize, 73usize, 128usize, 160usize, 96usize);
        let w_bf: Vec<u16> = (0..h * n * k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.4, 0.4)))
            .collect();
        let w_buf = upload_slice(&rt, &w_bf);
        for nt in [2usize, 6, 8] {
            let x_bf: Vec<u16> = (0..nt * h * sx)
                .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
                .collect();
            let mut expected = vec![0.0f64; nt * h * sy];
            for t in 0..nt {
                for hi in 0..h {
                    for ni in 0..n {
                        let mut sum = 0.0f64;
                        for ki in 0..k {
                            sum += bf16_bits_to_f64(x_bf[(t * h + hi) * sx + ki])
                                * bf16_bits_to_f64(w_bf[(hi * n + ni) * k + ki]);
                        }
                        expected[(t * h + hi) * sy + ni] = sum;
                    }
                }
            }
            let x_buf = upload_slice(&rt, &x_bf);
            let mut y_buf = rt.alloc_buffer(nt * h * sy * 2).expect("y_buf");
            y_buf.as_bytes_mut().fill(0);
            let p = BmmDims {
                m: nt as u32,
                h: h as u32,
                n: n as u32,
                k: k as u32,
                sx: sx as u32,
                sy: sy as u32,
            };
            let entry = format!("laminar_bmm_strided_bf16_fast_128b_2r_t{nt}");
            let pipe = rt.library_pipeline(&lib, &entry).expect(&entry);
            rt.dispatch_device_buffers(
                &pipe,
                &[&x_buf, &w_buf, &y_buf],
                as_bytes(&p),
                [(n as u32).div_ceil(16), h as u32, 1],
                [128, 1, 1],
                1,
            )
            .expect(&entry);
            assert_bf16_close(
                &entry,
                &read_bf16_f64(&y_buf, nt * h * sy),
                &expected,
                2.5e-2,
                2.5e-2,
            );
        }
    }

    // 4. Vectorized Relu2, AttnSigmoidGate, and 4-param MoeWeightedCombine
    {
        let n = 512usize;
        let x: Vec<u16> = (0..n)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-2.0, 2.0)))
            .collect();
        let g: Vec<u16> = (0..n)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-2.0, 2.0)))
            .collect();
        let exp_r2: Vec<f64> = x
            .iter()
            .map(|&v| {
                let r = bf16_bits_to_f64(v).max(0.0);
                r * r
            })
            .collect();
        let exp_sg: Vec<f64> = x
            .iter()
            .zip(&g)
            .map(|(&a, &gv)| bf16_bits_to_f64(a) / (1.0 + (-bf16_bits_to_f64(gv)).exp()))
            .collect();
        let x_buf = upload_slice(&rt, &x);
        let g_buf = upload_slice(&rt, &g);
        let y_buf = rt.alloc_buffer(n * 2).expect("y");
        let n32 = n as u32;
        let p_r2 = rt
            .library_pipeline(&lib, "laminar_relu2_bf16_fast_bf4")
            .expect("relu2_bf4");
        rt.dispatch_device_buffers(
            &p_r2,
            &[&x_buf, &y_buf],
            as_bytes(&n32),
            [(n32 >> 2).div_ceil(128), 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("relu2_bf4");
        assert_bf16_close("relu2_bf4", &read_bf16_f64(&y_buf, n), &exp_r2, 2e-2, 2e-2);

        let p_sg = rt
            .library_pipeline(&lib, "laminar_attn_sigmoid_gate_bf16_fast_bf4")
            .expect("sig_gate_bf4");
        rt.dispatch_device_buffers(
            &p_sg,
            &[&x_buf, &g_buf, &y_buf],
            as_bytes(&n32),
            [(n32 >> 2).div_ceil(128), 1, 1],
            [128, 1, 1],
            1,
        )
        .expect("sig_gate_bf4");
        assert_bf16_close(
            "sig_gate_bf4",
            &read_bf16_f64(&y_buf, n),
            &exp_sg,
            2e-2,
            2e-2,
        );
    }
    {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeComb4P {
            nt: u32,
            tk: u32,
            hd: u32,
            ne: u32,
        }
        let (nt, tk, hd, ne) = (6usize, 4usize, 128usize, 8usize);
        let tmp: Vec<u16> = (0..nt * tk * hd)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.0, 1.0)))
            .collect();
        let ids: Vec<u32> = (0..nt * tk).map(|i| (i % (ne + 1)) as u32).collect();
        let wts: Vec<f32> = (0..nt * tk).map(|_| rng.next_f32(0.1, 0.5)).collect();
        let mut exp_c = vec![0.0f64; nt * hd];
        for t in 0..nt {
            for c in 0..hd {
                let mut acc = 0.0f64;
                for s in 0..tk {
                    if ids[t * tk + s] < ne as u32 {
                        acc += f64::from(wts[t * tk + s])
                            * bf16_bits_to_f64(tmp[(t * tk + s) * hd + c]);
                    }
                }
                exp_c[t * hd + c] = acc;
            }
        }
        let tmp_b = upload_slice(&rt, &tmp);
        let ids_b = upload_slice(&rt, &ids);
        let wts_b = upload_slice(&rt, &wts);
        let out_b = rt.alloc_buffer(nt * hd * 2).expect("comb_out");
        let cp = MoeComb4P {
            nt: nt as u32,
            tk: tk as u32,
            hd: hd as u32,
            ne: ne as u32,
        };
        let p_comb = rt
            .library_pipeline(&lib, "laminar_moe_weighted_combine_4p_fast_bf4")
            .expect("comb4p");
        rt.dispatch_device_buffers(
            &p_comb,
            &[&tmp_b, &ids_b, &wts_b, &out_b],
            as_bytes(&cp),
            [((hd as u32) >> 2).div_ceil(128), nt as u32, 1],
            [128, 1, 1],
            1,
        )
        .expect("comb4p");
        assert_bf16_close(
            "comb4p",
            &read_bf16_f64(&out_b, nt * hd),
            &exp_c,
            2e-2,
            2e-2,
        );
    }

    // 5. Experimental ReLU² Split-K Column-Major Zero-Skip (BF16 & INT8 at 0%, 90%, 100% sparsity)
    {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SpP {
            n: u32,
            k: u32,
            splits: u32,
        }
        let (n, k, splits) = (512usize, 1024usize, 8usize);
        let w_bf16_kn: Vec<u16> = (0..k * n)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let w_i8_kn: Vec<i8> = (0..k * n)
            .map(|_| ((rng.next_u32() % 201) as i32 - 100) as i8)
            .collect();
        let sc_i8: Vec<f32> = (0..n).map(|_| rng.next_f32(0.002, 0.02)).collect();
        let w_bf_buf = upload_slice(&rt, &w_bf16_kn);
        let w_i8_buf = upload_slice(&rt, &w_i8_kn);
        let sc_i8_buf = upload_slice(&rt, &sc_i8);
        let nz_idx = rt.alloc_buffer(k * 4).expect("nz_idx");
        let nz_val = rt.alloc_buffer(k * 2).expect("nz_val");
        let nz_cnt = rt.alloc_buffer(4).expect("nz_cnt");
        let partial = rt.alloc_buffer(splits * n * 4).expect("partial");
        let y_buf = rt.alloc_buffer(n * 2).expect("y_sp");
        let p_comp = rt
            .library_pipeline(&lib, "laminar_relu2_compact_nz_bf16")
            .expect("compact_nz");
        let p_bf = rt
            .library_pipeline(&lib, "laminar_gemv_bf16_colmajor_sparse_splitk")
            .expect("sp_bf16");
        let p_i8 = rt
            .library_pipeline(&lib, "laminar_gemv_int8_colmajor_sparse_splitk")
            .expect("sp_i8");
        let p_red_bf = rt
            .library_pipeline(&lib, "laminar_sparse_splitk_reduce_bf16")
            .expect("red_bf16");
        let p_red_i8 = rt
            .library_pipeline(&lib, "laminar_sparse_splitk_reduce_int8_bf16")
            .expect("red_i8");
        let sp = SpP {
            n: n as u32,
            k: k as u32,
            splits: splits as u32,
        };
        let k32 = k as u32;

        for mode in [0usize, 1, 2] {
            let x: Vec<u16> = (0..k)
                .map(|i| match mode {
                    0 => f32_to_bf16_bits(rng.next_f32(0.05, 1.5)),
                    1 => {
                        if i % 10 == 0 {
                            f32_to_bf16_bits(rng.next_f32(0.05, 1.5))
                        } else if i % 10 == 1 {
                            0x8000u16 // -0.0 must also be skipped!
                        } else {
                            0u16
                        }
                    }
                    _ => 0u16, // 100% sparse!
                })
                .collect();
            let mut exp_bf = vec![0.0f64; n];
            let mut exp_i8 = vec![0.0f64; n];
            for ki in 0..k {
                let xv = bf16_bits_to_f64(x[ki]);
                if xv == 0.0 {
                    continue;
                }
                for ni in 0..n {
                    exp_bf[ni] += xv * bf16_bits_to_f64(w_bf16_kn[ki * n + ni]);
                    exp_i8[ni] += xv * f64::from(w_i8_kn[ki * n + ni]);
                }
            }
            for ni in 0..n {
                exp_i8[ni] *= f64::from(sc_i8[ni]);
            }
            let x_buf = upload_slice(&rt, &x);
            rt.dispatch_device_buffers(
                &p_comp,
                &[&x_buf, &nz_idx, &nz_val, &nz_cnt],
                as_bytes(&k32),
                [1, 1, 1],
                [256, 1, 1],
                1,
            )
            .expect("compact");
            rt.dispatch_device_buffers(
                &p_bf,
                &[&nz_idx, &nz_val, &nz_cnt, &w_bf_buf, &partial],
                as_bytes(&sp),
                [(n as u32).div_ceil(256), splits as u32, 1],
                [64, 1, 1],
                1,
            )
            .expect("sp_bf16");
            rt.dispatch_device_buffers(
                &p_red_bf,
                &[&partial, &y_buf],
                as_bytes(&sp),
                [((n as u32) >> 2).div_ceil(128), 1, 1],
                [128, 1, 1],
                1,
            )
            .expect("red_bf16");
            assert_bf16_close(
                "relu2_sp_bf16",
                &read_bf16_f64(&y_buf, n),
                &exp_bf,
                3e-2,
                3e-2,
            );

            rt.dispatch_device_buffers(
                &p_i8,
                &[&nz_idx, &nz_val, &nz_cnt, &w_i8_buf, &partial],
                as_bytes(&sp),
                [(n as u32).div_ceil(256), splits as u32, 1],
                [64, 1, 1],
                1,
            )
            .expect("sp_i8");
            rt.dispatch_device_buffers(
                &p_red_i8,
                &[&partial, &sc_i8_buf, &y_buf],
                as_bytes(&sp),
                [((n as u32) >> 2).div_ceil(128), 1, 1],
                [128, 1, 1],
                1,
            )
            .expect("red_i8");
            assert_bf16_close(
                "relu2_sp_i8",
                &read_bf16_f64(&y_buf, n),
                &exp_i8,
                3e-2,
                3e-2,
            );
        }
    }

    // 6. Experimental NVFP4 MoE W2 Combine with 16-element ReLU² zero-block skipping
    {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct NvW2P {
            nt: u32,
            tk: u32,
            ld: u32,
            hd: u32,
            gs: f32,
        }
        const E2M1: [f64; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let (nt, tk, ld, hd, ne) = (3usize, 4usize, 67usize, 256usize, 6usize);
        let gs = 0.05f32;
        let mut h_bf = vec![0u16; nt * tk * hd];
        // Leave 75% of 16-element blocks strictly all-zero (and mix -0.0) to exercise zero-skip!
        for slot in 0..nt * tk {
            for b in 0..hd / 16 {
                if (slot + b) % 4 == 0 {
                    for j in 0..16 {
                        h_bf[slot * hd + b * 16 + j] = f32_to_bf16_bits(rng.next_f32(0.0, 1.5));
                    }
                } else if (slot + b) % 4 == 1 {
                    h_bf[slot * hd + b * 16] = 0x8000u16; // -0.0 block
                }
            }
        }
        let ids: Vec<u32> = (0..nt * tk).map(|i| (i % ne) as u32).collect();
        let wts: Vec<f32> = (0..nt * tk).map(|_| rng.next_f32(0.1, 0.5)).collect();
        let w2_q: Vec<u8> = (0..ne * ld * (hd / 2))
            .map(|_| rng.next_u32() as u8)
            .collect();
        let w2_s: Vec<u8> = (0..ne * ld * (hd / 16))
            .map(|_| (rng.next_u32() as u8) & 0x77)
            .collect();
        let mut expected = vec![0.0f64; nt * ld];
        for t in 0..nt {
            for d in 0..ld {
                let mut tot = 0.0f64;
                for s in 0..tk {
                    let slot = t * tk + s;
                    let eid = ids[slot] as usize;
                    let er = eid * ld + d;
                    let mut acc = 0.0f64;
                    for b in 0..hd / 16 {
                        let sc = f64::from(e4m3_to_f32_alu(w2_s[er * (hd / 16) + b]));
                        let mut sub = 0.0f64;
                        for j in 0..8 {
                            let pk = w2_q[er * (hd / 2) + b * 8 + j];
                            sub += E2M1[(pk & 0xf) as usize]
                                * bf16_bits_to_f64(h_bf[slot * hd + b * 16 + j * 2]);
                            sub += E2M1[(pk >> 4) as usize]
                                * bf16_bits_to_f64(h_bf[slot * hd + b * 16 + j * 2 + 1]);
                        }
                        acc += sub * sc;
                    }
                    tot += acc * f64::from(wts[slot]) * f64::from(gs);
                }
                expected[t * ld + d] = tot;
            }
        }
        let h_b = upload_slice(&rt, &h_bf);
        let id_b = upload_slice(&rt, &ids);
        let wt_b = upload_slice(&rt, &wts);
        let wq_b = upload_slice(&rt, &w2_q);
        let ws_b = upload_slice(&rt, &w2_s);
        let out_b = rt.alloc_buffer(nt * ld * 2).expect("nv_w2_out");
        let np = NvW2P {
            nt: nt as u32,
            tk: tk as u32,
            ld: ld as u32,
            hd: hd as u32,
            gs,
        };
        let p_nv = rt
            .library_pipeline(&lib, "laminar_moe_nvfp4_w2_combine_sparse_skip")
            .expect("nv_w2_skip");
        rt.dispatch_device_buffers(
            &p_nv,
            &[&h_b, &id_b, &wt_b, &wq_b, &ws_b, &out_b],
            as_bytes(&np),
            [(ld as u32).div_ceil(8), nt as u32, 1],
            [128, 1, 1],
            1,
        )
        .expect("nv_w2_skip");
        assert_bf16_close(
            "nvfp4_w2_skip",
            &read_bf16_f64(&out_b, nt * ld),
            &expected,
            3e-2,
            3e-2,
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CsrGroupP {
    total_slots: u32,
    num_experts: u32,
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "end-to-end FP64 parity test covering BF16 16l2r, FP8 16l1r/8l1r, BMM 8l2r, INT4 4l/coop, and parallel CSR group kernels"
)]
fn metal_apple10_fp8_16l1r_8l1r_bf16_16l2r_bmm_8l2r_int4_4l_csr_fast_fp64_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path()).expect("KernelCache::new");
    let rt = MetalRuntime::new(&cache).expect("Apple Silicon Metal runtime");
    let mut spec = CanonicalBundleSpec::default();
    spec.weight_precisions.push(CanonicalWeightPrecision::Bf16);
    spec.include_frontier_ops = true;
    let msl = emit_canonical_metal4_fast_paths_source(&spec).expect("emit fast paths");
    let lib = rt
        .compile_library_with_version(&msl, MetalLanguageVersion::Auto)
        .expect("compile dense_moe_fast MSL");
    let mut rng = Rng::new(0xA10F_2026);

    // 1. BF16 16l2r_t{2..8} FP64 parity (covers odd/unaligned N edge cases too)
    for nt in 2usize..=8usize {
        let (rows_n, cols_k) = (97usize, 128usize);
        let x_bf: Vec<u16> = (0..nt * cols_k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.8, 0.8)))
            .collect();
        let w_bf: Vec<u16> = (0..rows_n * cols_k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.8, 0.8)))
            .collect();
        let mut expected = vec![0.0f64; nt * rows_n];
        for t in 0..nt {
            for r in 0..rows_n {
                let mut acc = 0.0f64;
                for c in 0..cols_k {
                    acc += bf16_bits_to_f64(x_bf[t * cols_k + c])
                        * bf16_bits_to_f64(w_bf[r * cols_k + c]);
                }
                expected[t * rows_n + r] = acc;
            }
        }
        let xb = upload_slice(&rt, &x_bf);
        let wb = upload_slice(&rt, &w_bf);
        let yb = rt.alloc_buffer(nt * rows_n * 2).expect("bf16_16l2r_y");
        let dims = GemmDims {
            m: nt as u32,
            n: rows_n as u32,
            k: cols_k as u32,
        };
        let entry = format!("laminar_gemm_bf16_fast_16l2r_t{nt}");
        let pipe = rt.library_pipeline(&lib, &entry).expect(&entry);
        rt.dispatch_device_buffers(
            &pipe,
            &[&xb, &wb, &yb],
            as_bytes(&dims),
            [(rows_n as u32).div_ceil(16), 1, 1],
            [128, 1, 1],
            1,
        )
        .expect(&entry);
        assert_bf16_close(
            &entry,
            &read_bf16_f64(&yb, nt * rows_n),
            &expected,
            2e-2,
            2e-2,
        );
    }

    // 2. FP8-B128 16l1r_t{2..8} and 8l1r_t{2..8} FP64 parity
    for nt in 2usize..=8usize {
        let (rows_n, cols_k) = (257usize, 256usize);
        let kb = cols_k.div_ceil(128);
        let nb = rows_n.div_ceil(128);
        let x_bf: Vec<u16> = (0..nt * cols_k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-1.0, 1.0)))
            .collect();
        let w_u8: Vec<u8> = (0..rows_n * cols_k)
            .map(|_| {
                let mut byte = (rng.next_u32() & 0xff) as u8;
                if (byte & 0x7f) == 0x7f {
                    byte = 0;
                }
                byte
            })
            .collect();
        let sc_f32: Vec<f32> = (0..nb * kb).map(|_| rng.next_f32(0.01, 0.25)).collect();
        let mut expected = vec![0.0f64; nt * rows_n];
        for t in 0..nt {
            for r in 0..rows_n {
                let mut acc = 0.0f64;
                for c in 0..cols_k {
                    let sc = f64::from(sc_f32[(r / 128) * kb + (c / 128)]);
                    let wf = f64::from(e4m3_to_f32_alu(w_u8[r * cols_k + c])) * sc;
                    acc += bf16_bits_to_f64(x_bf[t * cols_k + c]) * wf;
                }
                expected[t * rows_n + r] = acc;
            }
        }
        let xb = upload_slice(&rt, &x_bf);
        let wb = upload_slice(&rt, &w_u8);
        let sb = upload_slice(&rt, &sc_f32);
        let dims = GemmDims {
            m: nt as u32,
            n: rows_n as u32,
            k: cols_k as u32,
        };
        for (suffix, rpt) in [("16l1r", 8u32), ("8l1r", 16u32)] {
            let yb = rt.alloc_buffer(nt * rows_n * 2).expect("fp8_y");
            let entry = format!("laminar_gemm_fp8_b128_fast_u4_{suffix}_t{nt}");
            let pipe = rt.library_pipeline(&lib, &entry).expect(&entry);
            rt.dispatch_device_buffers(
                &pipe,
                &[&xb, &wb, &sb, &yb],
                as_bytes(&dims),
                [(rows_n as u32).div_ceil(rpt), 1, 1],
                [128, 1, 1],
                1,
            )
            .expect(&entry);
            assert_bf16_close(
                &entry,
                &read_bf16_f64(&yb, nt * rows_n),
                &expected,
                2e-2,
                2e-2,
            );
        }
    }

    // 3. Strided BF16 BMM 8l2r_t{2..8} FP64 parity (exact Hy4.1 w_kc_t K=192 shape!)
    for nt in 2usize..=8usize {
        let (heads, rows_n, cols_k, sx, sy) = (4usize, 97usize, 192usize, 256usize, 576usize);
        let x_bf: Vec<u16> = (0..nt * heads * sx)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let w_bf: Vec<u16> = (0..heads * rows_n * cols_k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
            .collect();
        let mut expected = vec![0.0f64; nt * heads * rows_n];
        for t in 0..nt {
            for hi in 0..heads {
                for r in 0..rows_n {
                    let mut acc = 0.0f64;
                    for c in 0..cols_k {
                        acc += bf16_bits_to_f64(x_bf[(t * heads + hi) * sx + c])
                            * bf16_bits_to_f64(w_bf[(hi * rows_n + r) * cols_k + c]);
                    }
                    expected[(t * heads + hi) * rows_n + r] = acc;
                }
            }
        }
        let xb = upload_slice(&rt, &x_bf);
        let wb = upload_slice(&rt, &w_bf);
        let yb = rt.alloc_buffer(nt * heads * sy * 2).expect("bmm_8l2r_y");
        let bp = BmmDims {
            m: nt as u32,
            h: heads as u32,
            n: rows_n as u32,
            k: cols_k as u32,
            sx: sx as u32,
            sy: sy as u32,
        };
        let entry = format!("laminar_bmm_strided_bf16_fast_128b_8l2r_t{nt}");
        let pipe = rt.library_pipeline(&lib, &entry).expect(&entry);
        rt.dispatch_device_buffers(
            &pipe,
            &[&xb, &wb, &yb],
            as_bytes(&bp),
            [(rows_n as u32).div_ceil(32), heads as u32, 1],
            [128, 1, 1],
            1,
        )
        .expect(&entry);
        let raw_y = read_bf16_f64(&yb, nt * heads * sy);
        let mut got = Vec::with_capacity(nt * heads * rows_n);
        for t in 0..nt {
            for hi in 0..heads {
                let base = (t * heads + hi) * sy;
                got.extend_from_slice(&raw_y[base..base + rows_n]);
            }
        }
        assert_bf16_close(&entry, &got, &expected, 2e-2, 2e-2);
    }

    // 4. INT4-G128 M=1 4l (K=128) & coop (N=67, K=512) FP64 parity
    for (entry, rows_n, cols_k, gx) in [
        (
            "laminar_gemm_int4_g128_fast_u4_4l",
            131usize,
            128usize,
            131u32.div_ceil(32),
        ),
        (
            "laminar_gemm_int4_g128_fast_u4_coop",
            67usize,
            512usize,
            67u32,
        ),
    ] {
        let kw = cols_k / 8;
        let kg = cols_k.div_ceil(128);
        let x_bf: Vec<u16> = (0..cols_k)
            .map(|_| f32_to_bf16_bits(rng.next_f32(-0.8, 0.8)))
            .collect();
        let wp: Vec<u32> = (0..rows_n * kw).map(|_| rng.next_u32()).collect();
        let sc: Vec<u16> = (0..rows_n * kg)
            .map(|_| f32_to_bf16_bits(rng.next_f32(0.02, 0.25)))
            .collect();
        let mut expected = vec![0.0f64; rows_n];
        for r in 0..rows_n {
            let mut acc = 0.0f64;
            for c in 0..cols_k {
                let word = wp[r * kw + (c / 8)];
                let q = f64::from(((word >> ((c % 8) * 4)) & 0xf).cast_signed() - 8);
                let sv = bf16_bits_to_f64(sc[r * kg + (c / 128)]);
                acc += bf16_bits_to_f64(x_bf[c]) * q * sv;
            }
            expected[r] = acc;
        }
        let xb = upload_slice(&rt, &x_bf);
        let wpb = upload_slice(&rt, &wp);
        let scb = upload_slice(&rt, &sc);
        let yb = rt.alloc_buffer(rows_n * 2).expect("int4_y");
        let dims = GemmDims {
            m: 1,
            n: rows_n as u32,
            k: cols_k as u32,
        };
        let pipe = rt.library_pipeline(&lib, entry).expect(entry);
        rt.dispatch_device_buffers(
            &pipe,
            &[&xb, &wpb, &scb, &yb],
            as_bytes(&dims),
            [gx, 1, 1],
            [128, 1, 1],
            1,
        )
        .expect(entry);
        assert_bf16_close(entry, &read_bf16_f64(&yb, rows_n), &expected, 2e-2, 2e-2);
    }

    // 5. Parallel 256-thread MoE CSR grouping bit-exact parity (including masked u32::MAX slots)
    let pipe_csr = rt
        .library_pipeline(&lib, "laminar_moe_csr_group_u32_fast")
        .expect("csr_group_fast");
    for &(total_slots, num_experts) in &[(64usize, 512usize), (128, 512), (720, 512), (37, 128)] {
        let topk_ids: Vec<u32> = (0..total_slots)
            .map(|i| {
                if i % 19 == 0 {
                    u32::MAX
                } else {
                    rng.next_u32() % (num_experts as u32)
                }
            })
            .collect();
        let mut buckets = vec![Vec::<u32>::new(); num_experts];
        for (slot, &e) in topk_ids.iter().enumerate() {
            if (e as usize) < num_experts {
                buckets[e as usize].push(slot as u32);
            }
        }
        let mut exp_u = Vec::new();
        let mut exp_o = Vec::new();
        let mut exp_s = Vec::new();
        for (e, slots) in buckets.iter().enumerate() {
            if !slots.is_empty() {
                exp_u.push(e as u32);
                exp_o.push(exp_s.len() as u32);
                exp_s.extend_from_slice(slots);
            }
        }
        exp_o.push(exp_s.len() as u32);

        let id_b = upload_slice(&rt, &topk_ids);
        let u_b = rt.alloc_buffer(num_experts * 4).expect("uniq");
        let o_b = rt.alloc_buffer((num_experts + 1) * 4).expect("offs");
        let s_b = rt.alloc_buffer(total_slots * 4).expect("srt");
        let nu_b = rt.alloc_buffer(4).expect("nu");
        let cp = CsrGroupP {
            total_slots: total_slots as u32,
            num_experts: num_experts as u32,
        };
        rt.dispatch_device_buffers(
            &pipe_csr,
            &[&id_b, &u_b, &o_b, &s_b, &nu_b],
            as_bytes(&cp),
            [1, 1, 1],
            [256, 1, 1],
            1,
        )
        .expect("csr_group_fast");
        let nu = read_u32(&nu_b, 1)[0] as usize;
        assert_eq!(nu, exp_u.len(), "csr num_unique mismatch");
        assert_eq!(read_u32(&u_b, nu), exp_u, "csr unique_expert_ids mismatch");
        assert_eq!(read_u32(&o_b, nu + 1), exp_o, "csr_offsets mismatch");
        assert_eq!(
            read_u32(&s_b, exp_s.len()),
            exp_s,
            "sorted_tok_slot mismatch"
        );
    }
}
