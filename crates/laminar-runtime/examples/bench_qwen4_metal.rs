//! Live Apple Silicon M5 Max parity verification & microbenchmark for ALL 18 kernels in
//! `stdlib/qwen4_metal.lam` (Hyper-Connections, NVFP4 & HINT4XL MoE decode, H256 quant,
//! Metal 4.1 MPP HINT4XL prefill GEMMs, Dense FP8/NVFP4 GEMV, Shared Expert SwiGLU,
//! GDN Conv1d + FP16 Recurrent Delta-Rule, QSA M-RoPE + GQA-8 Split-KV, and PLE gather).

#![expect(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::chunks_exact_to_as_chunks,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    reason = "Standalone Qwen 4 Metal parity reference & microbenchmark example."
)]

use laminar_core::dsl::{KernelProgram, embedded_program};
use laminar_runtime::{KernelCache, MetalRuntime};

const QWEN4_METAL_KERNELS: &[&str] = &[
    "qwen4_metal_hc_up_mix_bf16",
    "qwen4_metal_hc_down_mix_bf16",
    "qwen4_metal_moe_gate_up_swiglu_nvfp4_decode",
    "qwen4_metal_moe_down_combine_nvfp4_decode",
    "qwen4_metal_h256_quant_b256f_bf16",
    "qwen4_metal_moe_gate_up_swiglu_hint4xl_decode",
    "qwen4_metal_moe_down_combine_hint4xl_decode",
    "qwen4_metal_hint4xl_gemm_mpp",
    "qwen4_metal_hint4xl_gemm_perrow_mpp",
    "qwen4_metal_linear_fp8_gemv_bf16",
    "qwen4_metal_linear_nvfp4_gemv_bf16",
    "qwen4_metal_shared_expert_swiglu_fp8_decode",
    "qwen4_metal_gemm_nvfp4_mpp",
    "qwen4_metal_gdn_conv1d_silu_bf16",
    "qwen4_metal_gdn_recurrent_step_f16",
    "qwen4_metal_qsa_rope_qknorm_kv_write_bf16",
    "qwen4_metal_qsa_gqa8_decode_splitkv",
    "qwen4_metal_qsa_gqa8_reduce_gated_bf16",
    "qwen4_metal_ple_gather_add_bf16",
];

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            f32::from_bits(sign | (e << 23) | ((m & 0x03ff) << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
    }
}

fn e4m3_to_f32(bits: u8) -> f32 {
    let sign = u32::from(bits & 0x80) << 24;
    let em = u32::from(bits & 0x7f);
    if em == 127 {
        0.0
    } else if em < 8 {
        f32::from_bits(sign | (em as f32 * 0.001_953_125_f32).to_bits())
    } else {
        f32::from_bits(sign | ((em + 960) << 20))
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn h256_sign(k: u64) -> f32 {
    let mut z = k.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    if (z & 1) != 0 { -1.0 } else { 1.0 }
}

fn cpu_h256_quant_b256f(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let n = x.len();
    assert_eq!(n % 256, 0);
    let num_blks = n / 256;
    let mut q = vec![0i8; n];
    let mut sc = vec![0.0f32; num_blks];
    for b in 0..num_blks {
        let mut buf = [0.0f32; 256];
        for i in 0..256 {
            buf[i] = x[b * 256 + i] * h256_sign((b * 256 + i) as u64);
        }
        let mut step = 1usize;
        while step < 256 {
            let mut idx = 0usize;
            while idx < 256 {
                for j in 0..step {
                    let a = buf[idx + j];
                    let c = buf[idx + j + step];
                    buf[idx + j] = a + c;
                    buf[idx + j + step] = a - c;
                }
                idx += step * 2;
            }
            step <<= 1;
        }
        let mut amax = 0.0f32;
        for v in &mut buf {
            *v *= 0.0625;
            amax = amax.max(v.abs());
        }
        let inv_s = if amax > 1e-8 { 127.0 / amax } else { 0.0 };
        sc[b] = amax / 127.0;
        for i in 0..256 {
            q[b * 256 + i] = (buf[i] * inv_s).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
    }
    (q, sc)
}

fn write_bf16_slice(dst: &mut [u8], src: &[f32]) -> Vec<f32> {
    let mut rounded = Vec::with_capacity(src.len());
    for (i, &v) in src.iter().enumerate() {
        let b = f32_to_bf16(v);
        rounded.push(bf16_to_f32(b));
        dst[i * 2..(i + 1) * 2].copy_from_slice(&b.to_le_bytes());
    }
    rounded
}

fn read_bf16_slice(src: &[u8]) -> Vec<f32> {
    src.chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn write_f16_slice(dst: &mut [u8], src: &[f32]) -> Vec<f32> {
    let mut rounded = Vec::with_capacity(src.len());
    for (i, &v) in src.iter().enumerate() {
        let h = f32_to_f16(v);
        rounded.push(f16_to_f32(h));
        dst[i * 2..(i + 1) * 2].copy_from_slice(&h.to_le_bytes());
    }
    rounded
}

fn read_f16_slice(src: &[u8]) -> Vec<f32> {
    src.chunks_exact(2)
        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn write_f32_slice(dst: &mut [u8], src: &[f32]) {
    for (i, &v) in src.iter().enumerate() {
        dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
}

fn read_f32_slice(src: &[u8]) -> Vec<f32> {
    src.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn write_i32_slice(dst: &mut [u8], src: &[i32]) {
    for (i, &v) in src.iter().enumerate() {
        dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
}

fn bench_min_us(
    rt: &MetalRuntime,
    pipe: &laminar_runtime::MetalPipeline,
    bufs: &[&laminar_runtime::MetalBuffer],
    params: &[u8],
    grid: [u32; 3],
    tg: [u32; 3],
    iters: u32,
) -> anyhow::Result<f64> {
    rt.dispatch_device_buffers(pipe, bufs, params, grid, tg, 3)?;
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let secs = rt.dispatch_device_buffers(pipe, bufs, params, grid, tg, iters)?;
        best = best.min(secs / f64::from(iters));
    }
    Ok(best * 1e6)
}

#[expect(
    clippy::too_many_lines,
    reason = "End-to-end parity & benchmark suite for all 18 Qwen 4 Metal kernels."
)]
fn main() -> anyhow::Result<()> {
    let cache = KernelCache::default_dir()?;
    if !MetalRuntime::is_available(&cache) {
        eprintln!("No Metal device available");
        return Ok(());
    }
    let rt = MetalRuntime::new(&cache)?;
    println!(
        "=== Qwen 4 35B-A3B Laminar Metal Suite ({} kernels) on {} (metal4_mpp={}) ===",
        QWEN4_METAL_KERNELS.len(),
        rt.device_name(),
        rt.supports_metal4_mpp()
    );

    let progs: Vec<KernelProgram> = QWEN4_METAL_KERNELS
        .iter()
        .map(|name| embedded_program(name).unwrap_or_else(|| panic!("missing {name}")))
        .collect();
    let t0 = std::time::Instant::now();
    let lib = rt.compile_bundle(&progs)?;
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Compiled single {}-kernel Qwen 4 MetalLibrary bundle in {compile_ms:.1} ms\n",
        QWEN4_METAL_KERNELS.len()
    );

    let p_hc_up = rt.library_pipeline(&lib, "qwen4_metal_hc_up_mix_bf16")?;
    let p_hc_dn = rt.library_pipeline(&lib, "qwen4_metal_hc_down_mix_bf16")?;
    let p_nv_gu = rt.library_pipeline(&lib, "qwen4_metal_moe_gate_up_swiglu_nvfp4_decode")?;
    let p_nv_dn = rt.library_pipeline(&lib, "qwen4_metal_moe_down_combine_nvfp4_decode")?;
    let p_h256 = rt.library_pipeline(&lib, "qwen4_metal_h256_quant_b256f_bf16")?;
    let p_hx_gu = rt.library_pipeline(&lib, "qwen4_metal_moe_gate_up_swiglu_hint4xl_decode")?;
    let p_hx_dn = rt.library_pipeline(&lib, "qwen4_metal_moe_down_combine_hint4xl_decode")?;
    let p_hx_mm = rt.library_pipeline(&lib, "qwen4_metal_hint4xl_gemm_mpp")?;
    let p_hx_pr = rt.library_pipeline(&lib, "qwen4_metal_hint4xl_gemm_perrow_mpp")?;
    let p_fp8_gv = rt.library_pipeline(&lib, "qwen4_metal_linear_fp8_gemv_bf16")?;
    let p_nv4_gv = rt.library_pipeline(&lib, "qwen4_metal_linear_nvfp4_gemv_bf16")?;
    let p_sh_gu = rt.library_pipeline(&lib, "qwen4_metal_shared_expert_swiglu_fp8_decode")?;
    let p_nv4_mm = rt.library_pipeline(&lib, "qwen4_metal_gemm_nvfp4_mpp")?;
    let p_conv = rt.library_pipeline(&lib, "qwen4_metal_gdn_conv1d_silu_bf16")?;
    let p_gdn = rt.library_pipeline(&lib, "qwen4_metal_gdn_recurrent_step_f16")?;
    let p_rope = rt.library_pipeline(&lib, "qwen4_metal_qsa_rope_qknorm_kv_write_bf16")?;
    let p_gqa1 = rt.library_pipeline(&lib, "qwen4_metal_qsa_gqa8_decode_splitkv")?;
    let p_gqa2 = rt.library_pipeline(&lib, "qwen4_metal_qsa_gqa8_reduce_gated_bf16")?;
    let p_ple = rt.library_pipeline(&lib, "qwen4_metal_ple_gather_add_bf16")?;

    let h = 2048usize;
    let inter = 512usize;
    let num_experts = 256usize;
    let top_k = 8usize;
    let topk_ids: [i32; 8] = [3, 19, 47, 88, 121, 165, 204, 249];
    let topk_wts: [f32; 8] = [0.22, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05];

    // Warm up Apple M5 Max GPU clocks (~20 ms compute) so early micro-kernels run at full turbo P-state.
    {
        let w_w = rt.alloc_buffer(4096 * 2048)?;
        let w_s = rt.alloc_buffer(64)?;
        let w_o_sc = rt.alloc_buffer(4096 * 4)?;
        let w_x = rt.alloc_buffer(2048 * 2)?;
        let w_out = rt.alloc_buffer(4096 * 2)?;
        let w_res = rt.alloc_buffer(64)?;
        let w_bias = rt.alloc_buffer(64)?;
        let wp = [4096u32.to_le_bytes(), 2048u32.to_le_bytes()].concat();
        rt.dispatch_device_buffers(
            &p_fp8_gv,
            &[&w_w, &w_s, &w_o_sc, &w_x, &w_out, &w_res, &w_bias],
            &wp,
            [1024, 1, 1],
            [64, 1, 1],
            400,
        )?;
    }

    // --- 1 & 2. Hyper-Connections ---
    {
        let rows = 4usize;
        let mut b_hyper = rt.alloc_buffer(rows * 4 * h * 2)?;
        let mut b_hpre = rt.alloc_buffer(rows * 4 * 4)?;
        let mut b_nw = rt.alloc_buffer(h * 2)?;
        let b_out = rt.alloc_buffer(rows * h * 2)?;

        let hyper_raw: Vec<f32> = (0..rows * 4 * h)
            .map(|i| (((i * 17) % 31) as f32 - 15.0) * 0.05)
            .collect();
        let hyper_ref = write_bf16_slice(b_hyper.as_bytes_mut(), &hyper_raw);
        let hpre_ref: Vec<f32> = (0..rows * 4).map(|i| 0.25 + (i % 4) as f32 * 0.1).collect();
        write_f32_slice(b_hpre.as_bytes_mut(), &hpre_ref);
        let nw_raw: Vec<f32> = (0..h).map(|i| ((i % 19) as f32 - 9.0) * 0.01).collect();
        let nw_ref = write_bf16_slice(b_nw.as_bytes_mut(), &nw_raw);

        let eps = 1e-6f32;
        let params = [
            (rows as u32).to_le_bytes(),
            (h as u32).to_le_bytes(),
            eps.to_le_bytes(),
        ]
        .concat();
        rt.dispatch_device_buffers(
            &p_hc_up,
            &[&b_hyper, &b_hpre, &b_nw, &b_out],
            &params,
            [rows as u32, 1, 1],
            [256, 1, 1],
            1,
        )?;
        let got = read_bf16_slice(b_out.as_bytes());
        let mut max_err = 0.0f32;
        for r in 0..rows {
            let mut mixed = vec![0.0f32; h];
            let mut sq = 0.0f32;
            for c in 0..h {
                let mut v = 0.0f32;
                for s in 0..4 {
                    v += hyper_ref[(r * 4 + s) * h + c] * hpre_ref[r * 4 + s];
                }
                mixed[c] = v;
                sq += v * v;
            }
            let inv = (sq / h as f32 + eps).sqrt().recip();
            for c in 0..h {
                max_err = max_err.max((got[r * h + c] - mixed[c] * inv * (1.0 + nw_ref[c])).abs());
            }
        }
        assert!(max_err < 0.02);
        let us_1 = bench_min_us(
            &rt,
            &p_hc_up,
            &[&b_hyper, &b_hpre, &b_nw, &b_out],
            &[
                1u32.to_le_bytes(),
                (h as u32).to_le_bytes(),
                eps.to_le_bytes(),
            ]
            .concat(),
            [1, 1, 1],
            [256, 1, 1],
            50,
        )?;
        println!(
            "  [PASS] hc_up_mix_bf16 (H=2048, B=1)           err={max_err:.5} | {us_1:6.2} us"
        );

        let mut b_branch = rt.alloc_buffer(rows * h * 2)?;
        let mut b_hres = rt.alloc_buffer(rows * 16 * 4)?;
        let mut b_hpost = rt.alloc_buffer(rows * 4 * 4)?;
        let br_ref = write_bf16_slice(
            b_branch.as_bytes_mut(),
            &(0..rows * h)
                .map(|i| (((i * 23) % 27) as f32 - 13.0) * 0.05)
                .collect::<Vec<_>>(),
        );
        let hres_ref: Vec<f32> = (0..rows * 16)
            .map(|i| if (i % 16) % 5 == 0 { 0.8 } else { 0.05 })
            .collect();
        write_f32_slice(b_hres.as_bytes_mut(), &hres_ref);
        let hpost_ref: Vec<f32> = (0..rows * 4).map(|i| 0.3 + (i % 4) as f32 * 0.15).collect();
        write_f32_slice(b_hpost.as_bytes_mut(), &hpost_ref);

        rt.dispatch_device_buffers(
            &p_hc_dn,
            &[&b_hyper, &b_branch, &b_hres, &b_hpost],
            &[(rows as u32).to_le_bytes(), (h as u32).to_le_bytes()].concat(),
            [(h / 4).div_ceil(256) as u32, rows as u32, 1],
            [256, 1, 1],
            1,
        )?;
        let got_h = read_bf16_slice(b_hyper.as_bytes());
        let mut dn_err = 0.0f32;
        for r in 0..rows {
            for s in 0..4 {
                for c in 0..h {
                    let mut acc = hpost_ref[r * 4 + s] * br_ref[r * h + c];
                    for k in 0..4 {
                        acc += hres_ref[r * 16 + s * 4 + k] * hyper_ref[(r * 4 + k) * h + c];
                    }
                    dn_err = dn_err.max((got_h[(r * 4 + s) * h + c] - acc).abs());
                }
            }
        }
        assert!(dn_err < 0.02);
        let us_dn = bench_min_us(
            &rt,
            &p_hc_dn,
            &[&b_hyper, &b_branch, &b_hres, &b_hpost],
            &[1u32.to_le_bytes(), (h as u32).to_le_bytes()].concat(),
            [(h / 4).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            50,
        )?;
        println!(
            "  [PASS] hc_down_mix_bf16 (H=2048, B=1)         err={dn_err:.5} | {us_dn:6.2} us"
        );
    }

    // --- 3 & 4. NVFP4 MoE Decode (Declarative SwiGluFused + MoeCombine) ---
    {
        let mut b_x = rt.alloc_buffer(h * 2)?;
        let mut b_ids = rt.alloc_buffer(top_k * 4)?;
        let mut b_wts = rt.alloc_buffer(top_k * 4)?;
        let mut b_wg = rt.alloc_buffer(num_experts * inter * (h / 2))?;
        let mut b_sg = rt.alloc_buffer(num_experts * inter * (h / 16))?;
        let mut b_s2g = rt.alloc_buffer(num_experts * inter * 4)?;
        let mut b_wu = rt.alloc_buffer(num_experts * inter * (h / 2))?;
        let mut b_su = rt.alloc_buffer(num_experts * inter * (h / 16))?;
        let mut b_s2u = rt.alloc_buffer(num_experts * inter * 4)?;
        let b_mid = rt.alloc_buffer(top_k * inter * 2)?;
        let mut b_wdn = rt.alloc_buffer(num_experts * h * (inter / 2))?;
        let mut b_sdn = rt.alloc_buffer(num_experts * h * (inter / 16))?;
        let mut b_s2dn = rt.alloc_buffer(num_experts * h * 4)?;
        let b_out = rt.alloc_buffer(h * 2)?;

        let x_ref = write_bf16_slice(
            b_x.as_bytes_mut(),
            &(0..h)
                .map(|i| (((i * 29) % 23) as f32 - 11.0) * 0.04)
                .collect::<Vec<_>>(),
        );
        write_i32_slice(b_ids.as_bytes_mut(), &topk_ids);
        write_f32_slice(b_wts.as_bytes_mut(), &topk_wts);

        for &eid in &topk_ids {
            let e = eid as usize;
            for r in 0..inter {
                let ri = e * inter + r;
                let s2g = 0.015 + ((r % 11) as f32) * 0.002;
                let s2u = 0.017 + (((r + 3) % 11) as f32) * 0.002;
                b_s2g.as_bytes_mut()[ri * 4..(ri + 1) * 4].copy_from_slice(&s2g.to_le_bytes());
                b_s2u.as_bytes_mut()[ri * 4..(ri + 1) * 4].copy_from_slice(&s2u.to_le_bytes());
                for blk in 0..(h / 16) {
                    b_sg.as_bytes_mut()[ri * (h / 16) + blk] = 0x38u8 + ((r + blk + e) % 8) as u8;
                    b_su.as_bytes_mut()[ri * (h / 16) + blk] =
                        0x38u8 + ((r + blk + e + 3) % 8) as u8;
                    for j in 0..8 {
                        let lo_g = ((r * 3 + blk * 5 + j + e) % 16) as u8;
                        let hi_g = ((r * 7 + blk * 3 + j * 2 + e) % 16) as u8;
                        b_wg.as_bytes_mut()[ri * (h / 2) + blk * 8 + j] = lo_g | (hi_g << 4);
                        let lo_u = ((r * 5 + blk * 3 + j + e + 1) % 16) as u8;
                        let hi_u = ((r * 3 + blk * 7 + j * 2 + e + 2) % 16) as u8;
                        b_wu.as_bytes_mut()[ri * (h / 2) + blk * 8 + j] = lo_u | (hi_u << 4);
                    }
                }
            }
            for col in 0..h {
                let ri = e * h + col;
                let s2 = 0.02 + ((col % 9) as f32) * 0.002;
                b_s2dn.as_bytes_mut()[ri * 4..(ri + 1) * 4].copy_from_slice(&s2.to_le_bytes());
                for blk in 0..(inter / 16) {
                    b_sdn.as_bytes_mut()[ri * (inter / 16) + blk] =
                        0x38u8 + ((col + blk + e) % 8) as u8;
                    for j in 0..8 {
                        let lo = ((col * 5 + blk * 7 + j + e) % 16) as u8;
                        let hi = ((col * 3 + blk * 11 + j + e) % 16) as u8;
                        b_wdn.as_bytes_mut()[ri * (inter / 2) + blk * 8 + j] = lo | (hi << 4);
                    }
                }
            }
        }

        // Declarative SwiGluFused params: { intermediate, hidden }
        let gu_p = [(inter as u32).to_le_bytes(), (h as u32).to_le_bytes()].concat();
        rt.dispatch_device_buffers(
            &p_nv_gu,
            &[
                &b_wg, &b_sg, &b_s2g, &b_wu, &b_su, &b_s2u, &b_x, &b_mid, &b_ids,
            ],
            &gu_p,
            [(inter / 4) as u32, top_k as u32, 1],
            [64, 1, 1],
            1,
        )?;
        let got_mid = read_bf16_slice(b_mid.as_bytes());
        let mut gu_err = 0.0f32;
        for (slot, &eid) in topk_ids.iter().enumerate() {
            let e = eid as usize;
            for r in 0..inter {
                let ri = e * inter + r;
                let (mut ga, mut ua) = (0.0f32, 0.0f32);
                for blk in 0..(h / 16) {
                    let sg = e4m3_to_f32(b_sg.as_bytes()[ri * (h / 16) + blk]);
                    let su = e4m3_to_f32(b_su.as_bytes()[ri * (h / 16) + blk]);
                    for j in 0..8 {
                        let bg = b_wg.as_bytes()[ri * (h / 2) + blk * 8 + j];
                        let bu = b_wu.as_bytes()[ri * (h / 2) + blk * 8 + j];
                        let k0 = blk * 16 + j * 2;
                        ga += sg * E2M1_LUT[usize::from(bg & 0xf)] * x_ref[k0]
                            + sg * E2M1_LUT[usize::from(bg >> 4)] * x_ref[k0 + 1];
                        ua += su * E2M1_LUT[usize::from(bu & 0xf)] * x_ref[k0]
                            + su * E2M1_LUT[usize::from(bu >> 4)] * x_ref[k0 + 1];
                    }
                }
                let s2g =
                    f32::from_le_bytes(b_s2g.as_bytes()[ri * 4..(ri + 1) * 4].try_into().unwrap());
                let s2u =
                    f32::from_le_bytes(b_s2u.as_bytes()[ri * 4..(ri + 1) * 4].try_into().unwrap());
                gu_err =
                    gu_err.max((got_mid[slot * inter + r] - silu(ga * s2g) * (ua * s2u)).abs());
            }
        }
        assert!(gu_err < 0.02, "nvfp4 moe gu_err={gu_err}");

        // Declarative MoeCombine params: { hidden, inter }, buffers: [w, w_scales, w_outer, x, expert_ids, expert_weights, out]
        let dn_p = [(h as u32).to_le_bytes(), (inter as u32).to_le_bytes()].concat();
        rt.dispatch_device_buffers(
            &p_nv_dn,
            &[&b_wdn, &b_sdn, &b_s2dn, &b_mid, &b_ids, &b_wts, &b_out],
            &dn_p,
            [(h / 4) as u32, 1, 1],
            [64, 1, 1],
            1,
        )?;
        let got_out = read_bf16_slice(b_out.as_bytes());
        let mut dn_err = 0.0f32;
        for col in 0..h {
            let mut tot = 0.0f32;
            for (slot, &eid) in topk_ids.iter().enumerate() {
                let ri = (eid as usize) * h + col;
                let mut acc = 0.0f32;
                for blk in 0..(inter / 16) {
                    let sd = e4m3_to_f32(b_sdn.as_bytes()[ri * (inter / 16) + blk]);
                    for j in 0..8 {
                        let bd = b_wdn.as_bytes()[ri * (inter / 2) + blk * 8 + j];
                        let k0 = blk * 16 + j * 2;
                        acc += sd * E2M1_LUT[usize::from(bd & 0xf)] * got_mid[slot * inter + k0]
                            + sd * E2M1_LUT[usize::from(bd >> 4)] * got_mid[slot * inter + k0 + 1];
                    }
                }
                let s2d =
                    f32::from_le_bytes(b_s2dn.as_bytes()[ri * 4..(ri + 1) * 4].try_into().unwrap());
                tot += acc * s2d * topk_wts[slot];
            }
            dn_err = dn_err.max((got_out[col] - tot).abs());
        }
        assert!(dn_err < 0.02, "nvfp4 moe dn_err={dn_err}");

        let us_gu = bench_min_us(
            &rt,
            &p_nv_gu,
            &[
                &b_wg, &b_sg, &b_s2g, &b_wu, &b_su, &b_s2u, &b_x, &b_mid, &b_ids,
            ],
            &gu_p,
            [(inter / 4) as u32, top_k as u32, 1],
            [64, 1, 1],
            30,
        )?;
        let us_dn = bench_min_us(
            &rt,
            &p_nv_dn,
            &[&b_wdn, &b_sdn, &b_s2dn, &b_mid, &b_ids, &b_wts, &b_out],
            &dn_p,
            [(h / 4) as u32, 1, 1],
            [64, 1, 1],
            30,
        )?;
        let gu_b = (top_k * 2 * inter * (h / 2 + h / 16)) as f64;
        let dn_b = (top_k * h * (inter / 2 + inter / 16)) as f64;
        println!(
            "  [PASS] moe_gate_up_nvfp4 (8x2048x512, decl)   err={gu_err:.5} | {us_gu:6.2} us | {:5.1} GB/s",
            gu_b / (us_gu * 1e-6) / 1e9
        );
        println!(
            "  [PASS] moe_down_combine_nvfp4 (8x512x2048)    err={dn_err:.5} | {us_dn:6.2} us | {:5.1} GB/s",
            dn_b / (us_dn * 1e-6) / 1e9
        );
    }

    // --- 5, 6, 7. Standalone H256 Quant + HINT4XL MoE Decode ---
    {
        let mut b_x = rt.alloc_buffer(h * 2)?;
        let b_xi8 = rt.alloc_buffer(h)?;
        let b_xsc = rt.alloc_buffer((h / 256) * 4)?;
        let mut b_ids = rt.alloc_buffer(top_k * 4)?;
        let mut b_wts = rt.alloc_buffer(top_k * 4)?;
        let mut b_lut = rt.alloc_buffer(4096)?;
        let mut b_wgu = rt.alloc_buffer(num_experts * 2 * inter * (h / 2))?;
        let mut b_selgu = rt.alloc_buffer(num_experts * 2 * inter * (h / 16))?;
        let mut b_scgu = rt.alloc_buffer(num_experts * 2 * inter * 4)?;
        let b_mid = rt.alloc_buffer(top_k * inter * 2)?;
        let b_midi8 = rt.alloc_buffer(top_k * inter)?;
        let b_midsc = rt.alloc_buffer(top_k * (inter / 256) * 4)?;
        let mut b_wdn = rt.alloc_buffer(num_experts * h * (inter / 2))?;
        let mut b_seldn = rt.alloc_buffer(num_experts * h * (inter / 16))?;
        let mut b_scdn = rt.alloc_buffer(num_experts * h * 4)?;
        let b_out = rt.alloc_buffer(h * 2)?;

        let mut lut_ref = [0i8; 4096];
        for (i, slot) in lut_ref.iter_mut().enumerate() {
            *slot = (((i % 16) as i32 - 8) * 14 + ((i / 16) % 7) as i32 - 3).clamp(-127, 127) as i8;
            b_lut.as_bytes_mut()[i] = *slot as u8;
        }
        let x_ref = write_bf16_slice(
            b_x.as_bytes_mut(),
            &(0..h)
                .map(|i| (((i * 31) % 29) as f32 - 14.0) * 0.04)
                .collect::<Vec<_>>(),
        );
        write_i32_slice(b_ids.as_bytes_mut(), &topk_ids);
        write_f32_slice(b_wts.as_bytes_mut(), &topk_wts);

        // Standalone H256 quant on x_bf16 [1, 2048]
        let q1_p = [1u32.to_le_bytes(), (h as u32).to_le_bytes()].concat();
        rt.dispatch_device_buffers(
            &p_h256,
            &[&b_x, &b_xi8, &b_xsc],
            &q1_p,
            [((h / 256).div_ceil(4)) as u32, 1, 1],
            [128, 1, 1],
            1,
        )?;
        let (xq_ref, xsc_ref) = cpu_h256_quant_b256f(&x_ref);
        let mut q_max_diff = 0i32;
        for i in 0..h {
            q_max_diff =
                q_max_diff.max((i32::from(b_xi8.as_bytes()[i] as i8) - i32::from(xq_ref[i])).abs());
        }
        assert!(q_max_diff <= 1, "h256_quant i8 diff={q_max_diff}");
        let us_h256 = bench_min_us(
            &rt,
            &p_h256,
            &[&b_x, &b_xi8, &b_xsc],
            &q1_p,
            [((h / 256).div_ceil(4)) as u32, 1, 1],
            [128, 1, 1],
            50,
        )?;
        println!(
            "  [PASS] h256_quant_b256f_bf16 (1x2048)         diff={q_max_diff} i8  | {us_h256:6.2} us"
        );

        for &eid in &topk_ids {
            let e = eid as usize;
            for r in 0..(2 * inter) {
                let ri = e * 2 * inter + r;
                let sc = 0.0004 + ((r % 9) as f32) * 0.00005;
                b_scgu.as_bytes_mut()[ri * 4..(ri + 1) * 4].copy_from_slice(&sc.to_le_bytes());
                for blk in 0..(h / 16) {
                    b_selgu.as_bytes_mut()[ri * (h / 16) + blk] = ((r + blk * 3 + e) % 256) as u8;
                    for j in 0..8 {
                        let lo = ((r * 5 + blk * 3 + j + e) % 16) as u8;
                        let hi = ((r * 7 + blk * 5 + j + e) % 16) as u8;
                        b_wgu.as_bytes_mut()[ri * (h / 2) + blk * 8 + j] = lo | (hi << 4);
                    }
                }
            }
            for col in 0..h {
                let ri = e * h + col;
                let sc = 0.0005 + ((col % 7) as f32) * 0.00005;
                b_scdn.as_bytes_mut()[ri * 4..(ri + 1) * 4].copy_from_slice(&sc.to_le_bytes());
                for blk in 0..(inter / 16) {
                    b_seldn.as_bytes_mut()[ri * (inter / 16) + blk] =
                        ((col + blk * 5 + e) % 256) as u8;
                    for j in 0..8 {
                        let lo = ((col * 3 + blk * 7 + j + e) % 16) as u8;
                        let hi = ((col * 11 + blk * 3 + j + e) % 16) as u8;
                        b_wdn.as_bytes_mut()[ri * (inter / 2) + blk * 8 + j] = lo | (hi << 4);
                    }
                }
            }
        }

        let gu_p = [(h as u32).to_le_bytes(), (inter as u32).to_le_bytes()].concat();
        rt.dispatch_device_buffers(
            &p_hx_gu,
            &[
                &b_xi8, &b_xsc, &b_ids, &b_wgu, &b_selgu, &b_scgu, &b_lut, &b_mid,
            ],
            &gu_p,
            [(inter / 4) as u32, top_k as u32, 1],
            [128, 1, 1],
            1,
        )?;
        let got_mid = read_bf16_slice(b_mid.as_bytes());
        let mut gu_err = 0.0f32;
        for (slot, &eid) in topk_ids.iter().enumerate() {
            let e = eid as usize;
            for r in 0..inter {
                let g_idx = e * 2 * inter + r;
                let u_idx = g_idx + inter;
                let (mut ga, mut ua) = (0.0f32, 0.0f32);
                for hb in 0..(h / 256) {
                    let (mut dg, mut du) = (0i32, 0i32);
                    for sub in 0..16 {
                        let blk = hb * 16 + sub;
                        let sg_o = usize::from(b_selgu.as_bytes()[g_idx * (h / 16) + blk]) << 4;
                        let su_o = usize::from(b_selgu.as_bytes()[u_idx * (h / 16) + blk]) << 4;
                        for j in 0..8 {
                            let bg = b_wgu.as_bytes()[g_idx * (h / 2) + blk * 8 + j];
                            let bu = b_wgu.as_bytes()[u_idx * (h / 2) + blk * 8 + j];
                            let k0 = blk * 16 + j * 2;
                            dg += i32::from(xq_ref[k0])
                                * i32::from(lut_ref[sg_o | usize::from(bg & 0xf)])
                                + i32::from(xq_ref[k0 + 1])
                                    * i32::from(lut_ref[sg_o | usize::from(bg >> 4)]);
                            du += i32::from(xq_ref[k0])
                                * i32::from(lut_ref[su_o | usize::from(bu & 0xf)])
                                + i32::from(xq_ref[k0 + 1])
                                    * i32::from(lut_ref[su_o | usize::from(bu >> 4)]);
                        }
                    }
                    ga += (dg as f32) * xsc_ref[hb];
                    ua += (du as f32) * xsc_ref[hb];
                }
                let scg = f32::from_le_bytes(
                    b_scgu.as_bytes()[g_idx * 4..(g_idx + 1) * 4]
                        .try_into()
                        .unwrap(),
                );
                let scu = f32::from_le_bytes(
                    b_scgu.as_bytes()[u_idx * 4..(u_idx + 1) * 4]
                        .try_into()
                        .unwrap(),
                );
                gu_err =
                    gu_err.max((got_mid[slot * inter + r] - silu(ga * scg) * (ua * scu)).abs());
            }
        }
        assert!(gu_err < 0.05);

        // Quantize mid [8, 512] via standalone H256 kernel
        let qm_p = [(top_k as u32).to_le_bytes(), (inter as u32).to_le_bytes()].concat();
        rt.dispatch_device_buffers(
            &p_h256,
            &[&b_mid, &b_midi8, &b_midsc],
            &qm_p,
            [((top_k * (inter / 256)).div_ceil(4)) as u32, 1, 1],
            [128, 1, 1],
            1,
        )?;
        let dn_p = [
            (h as u32).to_le_bytes(),
            (inter as u32).to_le_bytes(),
            (top_k as u32).to_le_bytes(),
        ]
        .concat();
        rt.dispatch_device_buffers(
            &p_hx_dn,
            &[
                &b_midi8, &b_midsc, &b_ids, &b_wts, &b_wdn, &b_seldn, &b_scdn, &b_lut, &b_out,
            ],
            &dn_p,
            [(h / 4) as u32, 1, 1],
            [64, 1, 1],
            1,
        )?;
        let got_out = read_bf16_slice(b_out.as_bytes());
        let mut slot_q = Vec::new();
        let mut slot_sc = Vec::new();
        for slot in 0..top_k {
            let (mq, msc) = cpu_h256_quant_b256f(&got_mid[slot * inter..(slot + 1) * inter]);
            slot_q.push(mq);
            slot_sc.push(msc);
        }
        let mut dn_err = 0.0f32;
        for col in 0..h {
            let mut tot = 0.0f32;
            for (slot, &eid) in topk_ids.iter().enumerate() {
                let ri = (eid as usize) * h + col;
                let mut acc = 0.0f32;
                for hb in 0..(inter / 256) {
                    let mut d = 0i32;
                    for sub in 0..16 {
                        let blk = hb * 16 + sub;
                        let so = usize::from(b_seldn.as_bytes()[ri * (inter / 16) + blk]) << 4;
                        for j in 0..8 {
                            let bd = b_wdn.as_bytes()[ri * (inter / 2) + blk * 8 + j];
                            let k0 = blk * 16 + j * 2;
                            d += i32::from(slot_q[slot][k0])
                                * i32::from(lut_ref[so | usize::from(bd & 0xf)])
                                + i32::from(slot_q[slot][k0 + 1])
                                    * i32::from(lut_ref[so | usize::from(bd >> 4)]);
                        }
                    }
                    acc += (d as f32) * slot_sc[slot][hb];
                }
                let scd =
                    f32::from_le_bytes(b_scdn.as_bytes()[ri * 4..(ri + 1) * 4].try_into().unwrap());
                tot += acc * scd * topk_wts[slot];
            }
            dn_err = dn_err.max((got_out[col] - tot).abs());
        }
        assert!(dn_err < 0.05);

        let us_gu = bench_min_us(
            &rt,
            &p_hx_gu,
            &[
                &b_xi8, &b_xsc, &b_ids, &b_wgu, &b_selgu, &b_scgu, &b_lut, &b_mid,
            ],
            &gu_p,
            [(inter / 4) as u32, top_k as u32, 1],
            [128, 1, 1],
            30,
        )?;
        let us_dn = bench_min_us(
            &rt,
            &p_hx_dn,
            &[
                &b_midi8, &b_midsc, &b_ids, &b_wts, &b_wdn, &b_seldn, &b_scdn, &b_lut, &b_out,
            ],
            &dn_p,
            [(h / 4) as u32, 1, 1],
            [64, 1, 1],
            30,
        )?;
        let gu_b = (top_k * 2 * inter * (h / 2 + h / 16)) as f64;
        let dn_b = (top_k * h * (inter / 2 + inter / 16)) as f64;
        println!(
            "  [PASS] moe_gate_up_hint4xl (8x2048x512,2r/u2) err={gu_err:.5} | {us_gu:6.2} us | {:5.1} GB/s",
            gu_b / (us_gu * 1e-6) / 1e9
        );
        println!(
            "  [PASS] moe_down_combine_hint4xl (8x512x2048)  err={dn_err:.5} | {us_dn:6.2} us | {:5.1} GB/s",
            dn_b / (us_dn * 1e-6) / 1e9
        );
    }

    // --- 8 & 9. Metal 4.1 MPP HINT4XL Prefill GEMMs (B256F & Per-Row) ---
    {
        let (pm, pn, pk) = (135usize, 141usize, 512usize);
        let num_hb = pk / 256;
        let mut b_a = rt.alloc_buffer(pm * pk)?;
        let mut b_asc = rt.alloc_buffer(pm * num_hb * 4)?;
        let mut b_arow = rt.alloc_buffer(pm * 4)?;
        let mut b_codes = rt.alloc_buffer(pn * (pk / 2))?;
        let mut b_sels = rt.alloc_buffer(pn * (pk / 16))?;
        let mut b_wsc = rt.alloc_buffer(pn * 4)?;
        let mut b_lut = rt.alloc_buffer(4096)?;
        let b_c = rt.alloc_buffer(pm * pn * 2)?;

        let mut lut_ref = [0i8; 4096];
        for (i, slot) in lut_ref.iter_mut().enumerate() {
            *slot = (((i % 16) as i32 - 8) * 12).clamp(-127, 127) as i8;
            b_lut.as_bytes_mut()[i] = *slot as u8;
        }
        let mut a_ref = vec![0i8; pm * pk];
        for (i, slot) in a_ref.iter_mut().enumerate() {
            *slot = (((i * 19) % 41) as i32 - 20) as i8;
            b_a.as_bytes_mut()[i] = *slot as u8;
        }
        let asc_ref: Vec<f32> = (0..pm * num_hb)
            .map(|i| 0.002 + ((i % 7) as f32) * 0.0005)
            .collect();
        write_f32_slice(b_asc.as_bytes_mut(), &asc_ref);
        let arow_ref: Vec<f32> = (0..pm).map(|i| 0.002 + ((i % 7) as f32) * 0.0004).collect();
        write_f32_slice(b_arow.as_bytes_mut(), &arow_ref);
        let wsc_ref: Vec<f32> = (0..pn).map(|i| 0.003 + ((i % 5) as f32) * 0.0004).collect();
        write_f32_slice(b_wsc.as_bytes_mut(), &wsc_ref);
        for r in 0..pn {
            for blk in 0..(pk / 16) {
                b_sels.as_bytes_mut()[r * (pk / 16) + blk] = ((r * 3 + blk * 7) % 256) as u8;
                for j in 0..8 {
                    let lo = ((r * 5 + blk * 3 + j) % 16) as u8;
                    let hi = ((r * 7 + blk * 5 + j + 1) % 16) as u8;
                    b_codes.as_bytes_mut()[r * (pk / 2) + blk * 8 + j] = lo | (hi << 4);
                }
            }
        }
        let p_sm = [
            (pm as u32).to_le_bytes(),
            (pn as u32).to_le_bytes(),
            (pk as u32).to_le_bytes(),
        ]
        .concat();
        rt.dispatch_device_buffers(
            &p_hx_mm,
            &[&b_a, &b_asc, &b_codes, &b_sels, &b_wsc, &b_lut, &b_c],
            &p_sm,
            [pn.div_ceil(64) as u32, pm.div_ceil(128) as u32, 1],
            [256, 1, 1],
            1,
        )?;
        let got_b256 = read_bf16_slice(b_c.as_bytes());
        let mut e_b256 = 0.0f32;
        for r in 0..pm {
            for c in 0..pn {
                let mut acc = 0.0f32;
                for hb in 0..num_hb {
                    let mut d = 0i32;
                    for sub in 0..16 {
                        let blk = hb * 16 + sub;
                        let sel = usize::from(b_sels.as_bytes()[c * (pk / 16) + blk]) << 4;
                        for j in 0..8 {
                            let b = b_codes.as_bytes()[c * (pk / 2) + blk * 8 + j];
                            let k0 = blk * 16 + j * 2;
                            d += i32::from(a_ref[r * pk + k0])
                                * i32::from(lut_ref[sel | usize::from(b & 0xf)])
                                + i32::from(a_ref[r * pk + k0 + 1])
                                    * i32::from(lut_ref[sel | usize::from(b >> 4)]);
                        }
                    }
                    acc += (d as f32) * asc_ref[r * num_hb + hb];
                }
                e_b256 = e_b256.max((got_b256[r * pn + c] - acc * wsc_ref[c]).abs());
            }
        }
        assert!(e_b256 < 0.05);

        rt.dispatch_device_buffers(
            &p_hx_pr,
            &[&b_a, &b_arow, &b_codes, &b_sels, &b_wsc, &b_lut, &b_c],
            &p_sm,
            [pn.div_ceil(64) as u32, pm.div_ceil(128) as u32, 1],
            [256, 1, 1],
            1,
        )?;
        let got_pr = read_bf16_slice(b_c.as_bytes());
        let mut e_pr = 0.0f32;
        for r in 0..pm {
            for c in 0..pn {
                let mut d = 0i32;
                for blk in 0..(pk / 16) {
                    let sel = usize::from(b_sels.as_bytes()[c * (pk / 16) + blk]) << 4;
                    for j in 0..8 {
                        let b = b_codes.as_bytes()[c * (pk / 2) + blk * 8 + j];
                        let k0 = blk * 16 + j * 2;
                        d += i32::from(a_ref[r * pk + k0])
                            * i32::from(lut_ref[sel | usize::from(b & 0xf)])
                            + i32::from(a_ref[r * pk + k0 + 1])
                                * i32::from(lut_ref[sel | usize::from(b >> 4)]);
                    }
                }
                e_pr = e_pr.max((got_pr[r * pn + c] - (d as f32) * arow_ref[r] * wsc_ref[c]).abs());
            }
        }
        assert!(e_pr < 0.05);

        let (bm, bn, bk) = (4096usize, 4096usize, 2048usize);
        let ba = rt.alloc_buffer(bm * bk)?;
        let basc = rt.alloc_buffer(bm * (bk / 256) * 4)?;
        let barow = rt.alloc_buffer(bm * 4)?;
        let bcodes = rt.alloc_buffer(bn * (bk / 2))?;
        let bsels = rt.alloc_buffer(bn * (bk / 16))?;
        let bwsc = rt.alloc_buffer(bn * 4)?;
        let bc = rt.alloc_buffer(bm * bn * 2)?;
        let bp = [
            (bm as u32).to_le_bytes(),
            (bn as u32).to_le_bytes(),
            (bk as u32).to_le_bytes(),
        ]
        .concat();
        let us_b256 = bench_min_us(
            &rt,
            &p_hx_mm,
            &[&ba, &basc, &bcodes, &bsels, &bwsc, &b_lut, &bc],
            &bp,
            [(bn / 64) as u32, (bm / 128) as u32, 1],
            [256, 1, 1],
            10,
        )?;
        let us_pr = bench_min_us(
            &rt,
            &p_hx_pr,
            &[&ba, &barow, &bcodes, &bsels, &bwsc, &b_lut, &bc],
            &bp,
            [(bn / 64) as u32, (bm / 128) as u32, 1],
            [256, 1, 1],
            10,
        )?;
        let ops = 2.0 * bm as f64 * bn as f64 * bk as f64;
        println!(
            "  [PASS] hint4xl_gemm_mpp B256F (4096x4096x2048) err={e_b256:.5} | {us_b256:6.1} us | {:5.2} TOPS",
            ops / (us_b256 * 1e-6) / 1e12
        );
        println!(
            "  [PASS] hint4xl_gemm_perrow_mpp (4096x4096x2048)err={e_pr:.5} | {us_pr:6.1} us | {:5.2} TOPS",
            ops / (us_pr * 1e-6) / 1e12
        );
    }

    // --- 10, 11, 12, 12b. Dense FP8/NVFP4 GEMV, Shared Expert SwiGLU & NVFP4 MPP Prefill GEMM ---
    {
        let n_out = 4096usize;
        let mut b_x = rt.alloc_buffer(h * 2)?;
        let mut b_wfp8 = rt.alloc_buffer(n_out * h)?;
        let mut b_sfp8 = rt.alloc_buffer(n_out * 4)?;
        let b_dummy_s = rt.alloc_buffer(64)?;
        let b_dummy_res = rt.alloc_buffer(64)?;
        let b_dummy_bias = rt.alloc_buffer(64)?;
        let b_out = rt.alloc_buffer(n_out * 2)?;
        let x_ref = write_bf16_slice(
            b_x.as_bytes_mut(),
            &(0..h)
                .map(|i| (((i * 13) % 23) as f32 - 11.0) * 0.04)
                .collect::<Vec<_>>(),
        );
        let s_ref: Vec<f32> = (0..n_out).map(|r| 0.02 + (r % 9) as f32 * 0.003).collect();
        write_f32_slice(b_sfp8.as_bytes_mut(), &s_ref);
        for r in 0..n_out {
            for k in 0..h {
                let sign = if (r + k) % 2 == 0 { 0u8 } else { 0x80u8 };
                b_wfp8.as_bytes_mut()[r * h + k] = sign | (0x28 + ((r * 7 + k * 3) % 24) as u8);
            }
        }
        // Declarative QuantGemv params: { M, K }, buffers: [w, w_scales, w_outer, x, out, residual, bias]
        let gp = [(n_out as u32).to_le_bytes(), (h as u32).to_le_bytes()].concat();
        rt.dispatch_device_buffers(
            &p_fp8_gv,
            &[
                &b_wfp8,
                &b_dummy_s,
                &b_sfp8,
                &b_x,
                &b_out,
                &b_dummy_res,
                &b_dummy_bias,
            ],
            &gp,
            [(n_out / 4) as u32, 1, 1],
            [64, 1, 1],
            1,
        )?;
        let got = read_bf16_slice(b_out.as_bytes());
        let mut err = 0.0f32;
        for r in (0..n_out).step_by(37) {
            let mut acc = 0.0f32;
            for k in 0..h {
                acc += e4m3_to_f32(b_wfp8.as_bytes()[r * h + k]) * x_ref[k];
            }
            err = err.max((got[r] - acc * s_ref[r]).abs());
        }
        assert!(err < 0.05, "fp8 gemv err={err}");
        let us_fp8 = bench_min_us(
            &rt,
            &p_fp8_gv,
            &[
                &b_wfp8,
                &b_dummy_s,
                &b_sfp8,
                &b_x,
                &b_out,
                &b_dummy_res,
                &b_dummy_bias,
            ],
            &gp,
            [(n_out / 4) as u32, 1, 1],
            [64, 1, 1],
            30,
        )?;
        println!(
            "  [PASS] linear_fp8_gemv_bf16 (4096x2048)       err={err:.5} | {us_fp8:6.2} us | {:5.1} GB/s",
            (n_out * h) as f64 / (us_fp8 * 1e-6) / 1e9
        );

        let mut b_wnv = rt.alloc_buffer(n_out * (h / 2))?;
        let mut b_snv = rt.alloc_buffer(n_out * (h / 16))?;
        for r in 0..n_out {
            for blk in 0..(h / 16) {
                b_snv.as_bytes_mut()[r * (h / 16) + blk] = 0x38 + ((r + blk) % 8) as u8;
                for j in 0..8 {
                    let lo = ((r * 3 + blk * 5 + j) % 16) as u8;
                    let hi = ((r * 7 + blk * 3 + j) % 16) as u8;
                    b_wnv.as_bytes_mut()[r * (h / 2) + blk * 8 + j] = lo | (hi << 4);
                }
            }
        }
        rt.dispatch_device_buffers(
            &p_nv4_gv,
            &[
                &b_wnv,
                &b_snv,
                &b_sfp8,
                &b_x,
                &b_out,
                &b_dummy_res,
                &b_dummy_bias,
            ],
            &gp,
            [(n_out / 4) as u32, 1, 1],
            [64, 1, 1],
            1,
        )?;
        let got_nv = read_bf16_slice(b_out.as_bytes());
        let mut err_nv = 0.0f32;
        for r in (0..n_out).step_by(37) {
            let mut acc = 0.0f32;
            for blk in 0..(h / 16) {
                let sc = e4m3_to_f32(b_snv.as_bytes()[r * (h / 16) + blk]);
                for j in 0..8 {
                    let bd = b_wnv.as_bytes()[r * (h / 2) + blk * 8 + j];
                    acc += sc * E2M1_LUT[usize::from(bd & 0xf)] * x_ref[blk * 16 + j * 2]
                        + sc * E2M1_LUT[usize::from(bd >> 4)] * x_ref[blk * 16 + j * 2 + 1];
                }
            }
            err_nv = err_nv.max((got_nv[r] - acc * s_ref[r]).abs());
        }
        assert!(err_nv < 0.05, "nvfp4 gemv err={err_nv}");
        let us_nv = bench_min_us(
            &rt,
            &p_nv4_gv,
            &[
                &b_wnv,
                &b_snv,
                &b_sfp8,
                &b_x,
                &b_out,
                &b_dummy_res,
                &b_dummy_bias,
            ],
            &gp,
            [(n_out / 4) as u32, 1, 1],
            [64, 1, 1],
            30,
        )?;
        println!(
            "  [PASS] linear_nvfp4_gemv_bf16 (4096x2048)     err={err_nv:.5} | {us_nv:6.2} us | {:5.1} GB/s",
            (n_out * (h / 2 + h / 16)) as f64 / (us_nv * 1e-6) / 1e9
        );

        let mut b_wg = rt.alloc_buffer(inter * h)?;
        let mut b_wu = rt.alloc_buffer(inter * h)?;
        let mut b_sg = rt.alloc_buffer(inter * 4)?;
        let mut b_su = rt.alloc_buffer(inter * 4)?;
        let b_smid = rt.alloc_buffer(inter * 2)?;
        b_wg.as_bytes_mut()
            .copy_from_slice(&b_wfp8.as_bytes()[..inter * h]);
        b_wu.as_bytes_mut()
            .copy_from_slice(&b_wfp8.as_bytes()[inter * h..2 * inter * h]);
        write_f32_slice(b_sg.as_bytes_mut(), &s_ref[..inter]);
        write_f32_slice(b_su.as_bytes_mut(), &s_ref[inter..2 * inter]);
        // Declarative SwiGluFused params: { intermediate, hidden }
        let shp = [(inter as u32).to_le_bytes(), (h as u32).to_le_bytes()].concat();
        rt.dispatch_device_buffers(
            &p_sh_gu,
            &[
                &b_wg, &b_dummy_s, &b_sg, &b_wu, &b_dummy_s, &b_su, &b_x, &b_smid,
            ],
            &shp,
            [(inter / 4) as u32, 1, 1],
            [64, 1, 1],
            1,
        )?;
        let got_sh = read_bf16_slice(b_smid.as_bytes());
        let mut err_sh = 0.0f32;
        for r in (0..inter).step_by(11) {
            let (mut ga, mut ua) = (0.0f32, 0.0f32);
            for k in 0..h {
                ga += e4m3_to_f32(b_wg.as_bytes()[r * h + k]) * x_ref[k];
                ua += e4m3_to_f32(b_wu.as_bytes()[r * h + k]) * x_ref[k];
            }
            err_sh = err_sh.max((got_sh[r] - silu(ga * s_ref[r]) * (ua * s_ref[inter + r])).abs());
        }
        assert!(err_sh < 0.05, "shared swiglu err={err_sh}");
        let us_sh = bench_min_us(
            &rt,
            &p_sh_gu,
            &[
                &b_wg, &b_dummy_s, &b_sg, &b_wu, &b_dummy_s, &b_su, &b_x, &b_smid,
            ],
            &shp,
            [(inter / 4) as u32, 1, 1],
            [64, 1, 1],
            50,
        )?;
        println!(
            "  [PASS] shared_expert_swiglu_fp8 (512x2048)    err={err_sh:.5} | {us_sh:6.2} us | {:5.1} GB/s",
            (2 * inter * h) as f64 / (us_sh * 1e-6) / 1e9
        );

        // Declarative NVFP4 MPP Prefill GEMM: parity on (77x99x128) + benchmark on (4096x4096x2048)
        // ABI: [a(0), b(1), out(2), residual(3), params(4), w_scales(5), w_outer(6)]
        let (pm, pn, pk) = (77usize, 99usize, 128usize);
        let mut b_ap = rt.alloc_buffer(pm * pk * 2)?;
        let mut b_wp = rt.alloc_buffer(pn * (pk / 2))?;
        let b_cp = rt.alloc_buffer(pm * pn * 2)?;
        let b_resp = rt.alloc_buffer(64)?;
        let mut b_parp = rt.alloc_buffer(12)?;
        let mut b_sp = rt.alloc_buffer(pn * (pk / 16))?;
        let mut b_op = rt.alloc_buffer(pn * 4)?;
        let ap_ref = write_bf16_slice(
            b_ap.as_bytes_mut(),
            &(0..pm * pk)
                .map(|i| (((i * 29) % 23) as f32 - 11.0) * 0.05)
                .collect::<Vec<_>>(),
        );
        let mut wp_ref = vec![0.0f32; pn * pk];
        let op_ref: Vec<f32> = (0..pn).map(|r| 0.02 + (r % 7) as f32 * 0.005).collect();
        write_f32_slice(b_op.as_bytes_mut(), &op_ref);
        for r in 0..pn {
            for blk in 0..(pk / 16) {
                let sc_b = 0x38 + ((r + blk * 3) % 8) as u8;
                b_sp.as_bytes_mut()[r * (pk / 16) + blk] = sc_b;
                let sc = e4m3_to_f32(sc_b);
                for j in 0..8 {
                    let lo = ((r * 5 + blk * 7 + j * 3) % 16) as u8;
                    let hi = ((r * 3 + blk * 11 + j * 5 + 1) % 16) as u8;
                    b_wp.as_bytes_mut()[r * (pk / 2) + blk * 8 + j] = lo | (hi << 4);
                    wp_ref[r * pk + blk * 16 + j * 2] = E2M1_LUT[usize::from(lo)] * sc;
                    wp_ref[r * pk + blk * 16 + j * 2 + 1] = E2M1_LUT[usize::from(hi)] * sc;
                }
            }
        }
        b_parp.as_bytes_mut().copy_from_slice(
            &[
                (pm as u32).to_le_bytes(),
                (pn as u32).to_le_bytes(),
                (pk as u32).to_le_bytes(),
            ]
            .concat(),
        );
        rt.dispatch_device_buffers(
            &p_nv4_mm,
            &[&b_ap, &b_wp, &b_cp, &b_resp, &b_parp, &b_sp, &b_op],
            &[],
            [pn.div_ceil(64) as u32, pm.div_ceil(64) as u32, 1],
            [128, 1, 1],
            1,
        )?;
        let got_cp = read_bf16_slice(b_cp.as_bytes());
        let mut err_mm = 0.0f32;
        for r in 0..pm {
            for c in 0..pn {
                let mut acc = 0.0f32;
                for kk in 0..pk {
                    acc += ap_ref[r * pk + kk] * wp_ref[c * pk + kk];
                }
                err_mm = err_mm.max((got_cp[r * pn + c] - acc * op_ref[c]).abs());
            }
        }
        assert!(err_mm < 0.05, "gemm_nvfp4_mpp err={err_mm}");

        let (bm, bn, bk) = (4096usize, 4096usize, 2048usize);
        let b_a = rt.alloc_buffer(bm * bk * 2)?;
        let b_c = rt.alloc_buffer(bm * bn * 2)?;
        let b_res = rt.alloc_buffer(64)?;
        let mut b_par = rt.alloc_buffer(12)?;
        b_par.as_bytes_mut().copy_from_slice(
            &[
                (bm as u32).to_le_bytes(),
                (bn as u32).to_le_bytes(),
                (bk as u32).to_le_bytes(),
            ]
            .concat(),
        );
        let us_nv4_mm = bench_min_us(
            &rt,
            &p_nv4_mm,
            &[&b_a, &b_wnv, &b_c, &b_res, &b_par, &b_snv, &b_sfp8],
            &[],
            [(bn / 64) as u32, (bm / 64) as u32, 1],
            [128, 1, 1],
            10,
        )?;
        let ops = 2.0 * bm as f64 * bn as f64 * bk as f64;
        println!(
            "  [PASS] gemm_nvfp4_mpp (4096x4096x2048, decl)  err={err_mm:.5} | {us_nv4_mm:6.1} us | {:5.2} TFLOPS",
            ops / (us_nv4_mm * 1e-6) / 1e12
        );
    }

    // --- 13 & 14. Gated DeltaNet (GDN) Conv1d + FP16 Recurrent Step (Declarative) ---
    {
        let conv_dim = 4096usize;
        let mut b_x = rt.alloc_buffer(conv_dim * 2)?;
        let mut b_w = rt.alloc_buffer(conv_dim * 4 * 4)?;
        let mut b_bias = rt.alloc_buffer(conv_dim * 4)?;
        let mut b_st = rt.alloc_buffer(conv_dim * 3 * 4)?;
        let b_o = rt.alloc_buffer(conv_dim * 2)?;
        let x_ref = write_bf16_slice(
            b_x.as_bytes_mut(),
            &(0..conv_dim)
                .map(|i| (((i * 11) % 21) as f32 - 10.0) * 0.05)
                .collect::<Vec<_>>(),
        );
        let st_ref: Vec<f32> = (0..conv_dim * 3)
            .map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.04)
            .collect();
        write_f32_slice(b_st.as_bytes_mut(), &st_ref);
        let w_ref: Vec<f32> = (0..conv_dim * 4)
            .map(|i| (((i * 5) % 17) as f32 - 8.0) * 0.03)
            .collect();
        write_f32_slice(b_w.as_bytes_mut(), &w_ref);
        let bias_ref: Vec<f32> = (0..conv_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.01)
            .collect();
        write_f32_slice(b_bias.as_bytes_mut(), &bias_ref);

        // Declarative CausalConv1dStep: [x, weight, bias, conv_state, out] (no params)
        rt.dispatch_device_buffers(
            &p_conv,
            &[&b_x, &b_w, &b_bias, &b_st, &b_o],
            &[],
            [(conv_dim / 128) as u32, 1, 1],
            [128, 1, 1],
            1,
        )?;
        let got_c = read_bf16_slice(b_o.as_bytes());
        let mut c_err = 0.0f32;
        for ch in 0..conv_dim {
            let acc = bias_ref[ch]
                + st_ref[ch * 3] * w_ref[ch * 4]
                + st_ref[ch * 3 + 1] * w_ref[ch * 4 + 1]
                + st_ref[ch * 3 + 2] * w_ref[ch * 4 + 2]
                + x_ref[ch] * w_ref[ch * 4 + 3];
            c_err = c_err.max((got_c[ch] - silu(acc)).abs());
        }
        assert!(c_err < 0.02, "conv1d err={c_err}");
        let us_conv = bench_min_us(
            &rt,
            &p_conv,
            &[&b_x, &b_w, &b_bias, &b_st, &b_o],
            &[],
            [(conv_dim / 128) as u32, 1, 1],
            [128, 1, 1],
            50,
        )?;
        println!(
            "  [PASS] gdn_conv1d_silu_bf16 (conv_dim=4096)   err={c_err:.5} | {us_conv:6.2} us"
        );

        // Declarative RecurrentGdnStep: [q, k, v, alpha_gate, beta_gate, state, out(f32), z_gate, norm_weight]
        let (nk, nv, hd) = (16usize, 32usize, 128usize);
        let mut b_q = rt.alloc_buffer(nk * hd * 2)?;
        let mut b_k = rt.alloc_buffer(nk * hd * 2)?;
        let mut b_v = rt.alloc_buffer(nv * hd * 2)?;
        let mut b_alpha = rt.alloc_buffer(nv * 4)?;
        let mut b_beta = rt.alloc_buffer(nv * 4)?;
        let mut b_state = rt.alloc_buffer(nv * hd * hd * 2)?;
        let b_out = rt.alloc_buffer(nv * hd * 4)?;
        let mut b_z = rt.alloc_buffer(nv * hd * 2)?;
        let mut b_nw = rt.alloc_buffer(hd * 2)?;

        let q_ref = write_bf16_slice(
            b_q.as_bytes_mut(),
            &(0..nk * hd)
                .map(|i| (((i * 19) % 29) as f32 - 14.0) * 0.05)
                .collect::<Vec<_>>(),
        );
        let k_ref = write_bf16_slice(
            b_k.as_bytes_mut(),
            &(0..nk * hd)
                .map(|i| (((i * 17) % 29) as f32 - 14.0) * 0.05)
                .collect::<Vec<_>>(),
        );
        let v_ref = write_bf16_slice(
            b_v.as_bytes_mut(),
            &(0..nv * hd)
                .map(|i| (((i * 13) % 27) as f32 - 13.0) * 0.05)
                .collect::<Vec<_>>(),
        );
        let z_ref = write_bf16_slice(
            b_z.as_bytes_mut(),
            &(0..nv * hd)
                .map(|i| (((i * 7) % 23) as f32 - 11.0) * 0.06)
                .collect::<Vec<_>>(),
        );
        let alpha_ref: Vec<f32> = (0..nv).map(|i| 0.85 + (i % 7) as f32 * 0.015).collect();
        let beta_ref: Vec<f32> = (0..nv).map(|i| 0.35 + (i % 5) as f32 * 0.06).collect();
        write_f32_slice(b_alpha.as_bytes_mut(), &alpha_ref);
        write_f32_slice(b_beta.as_bytes_mut(), &beta_ref);
        let nw_ref = write_bf16_slice(
            b_nw.as_bytes_mut(),
            &(0..hd)
                .map(|i| 0.8 + (i % 9) as f32 * 0.03)
                .collect::<Vec<_>>(),
        );
        let mut state_ref = write_f16_slice(
            b_state.as_bytes_mut(),
            &(0..nv * hd * hd)
                .map(|i| (((i * 23) % 31) as f32 - 15.0) * 0.01)
                .collect::<Vec<_>>(),
        );

        let eps = 1e-6f32;
        rt.dispatch_device_buffers(
            &p_gdn,
            &[
                &b_q, &b_k, &b_v, &b_alpha, &b_beta, &b_state, &b_out, &b_z, &b_nw,
            ],
            &[],
            [nv as u32, 1, 1],
            [256, 1, 1],
            1,
        )?;
        let got_gdn = read_f32_slice(b_out.as_bytes());
        let mut gdn_err = 0.0f32;
        for vh in 0..nv {
            let kh = vh / (nv / nk);
            let q_slice = &q_ref[kh * hd..(kh + 1) * hd];
            let k_slice = &k_ref[kh * hd..(kh + 1) * hd];
            let v_slice = &v_ref[vh * hd..(vh + 1) * hd];
            let q_inv = (q_slice.iter().map(|v| v * v).sum::<f32>() + eps)
                .sqrt()
                .recip();
            let k_inv = (k_slice.iter().map(|v| v * v).sum::<f32>() + eps)
                .sqrt()
                .recip();
            let g = alpha_ref[vh];
            let beta = beta_ref[vh];
            let mut o_vec = vec![0.0f32; hd];
            for r in 0..hd {
                let row = &mut state_ref[(vh * hd + r) * hd..(vh * hd + r + 1) * hd];
                let mut sk = 0.0f32;
                for c in 0..hd {
                    row[c] *= g;
                    sk += row[c] * k_slice[c] * k_inv;
                }
                let delta = beta * (v_slice[r] - sk);
                let mut o_r = 0.0f32;
                for c in 0..hd {
                    row[c] += delta * k_slice[c] * k_inv;
                    o_r += row[c] * q_slice[c] * q_inv;
                }
                o_vec[r] = o_r;
            }
            let o_inv = (o_vec.iter().map(|v| v * v).sum::<f32>() / hd as f32 + eps)
                .sqrt()
                .recip();
            for r in 0..hd {
                let exp = o_vec[r] * o_inv * nw_ref[r] * silu(z_ref[vh * hd + r]);
                gdn_err = gdn_err.max((got_gdn[vh * hd + r] - exp).abs());
            }
        }
        assert!(gdn_err < 0.03, "gdn_err={gdn_err}");
        let us_gdn = bench_min_us(
            &rt,
            &p_gdn,
            &[
                &b_q, &b_k, &b_v, &b_alpha, &b_beta, &b_state, &b_out, &b_z, &b_nw,
            ],
            &[],
            [nv as u32, 1, 1],
            [256, 1, 1],
            50,
        )?;
        let gdn_rw_bytes = (2 * nv * hd * hd * 2) as f64; // 1 MB read + 1 MB write
        println!(
            "  [PASS] gdn_recurrent_step_f16 (32x128x128)    err={gdn_err:.5} | {us_gdn:6.2} us | {:5.1} GB/s",
            gdn_rw_bytes / (us_gdn * 1e-6) / 1e9
        );
    }

    // --- 15, 16, 17, 18. QSA M-RoPE + GQA-8 Split-KV Attention (@ 8K ctx) + PLE Gather ---
    {
        let (nq, nkv, hd, rot_dim) = (16usize, 2usize, 256usize, 64usize);
        let cap = 8192usize;
        let seq_len = 8192usize;
        let pos = 137usize;
        let mut b_q = rt.alloc_buffer(nq * hd * 2)?;
        let mut b_kin = rt.alloc_buffer(nkv * hd * 2)?;
        let mut b_vin = rt.alloc_buffer(nkv * hd * 2)?;
        let mut b_qn = rt.alloc_buffer(hd * 2)?;
        let mut b_kn = rt.alloc_buffer(hd * 2)?;
        let mut b_kc = rt.alloc_buffer(cap * nkv * hd * 2)?;
        let mut b_vc = rt.alloc_buffer(cap * nkv * hd * 2)?;
        let mut b_kvsc = rt.alloc_buffer(cap * nkv * 4)?;
        write_f32_slice(b_kvsc.as_bytes_mut(), &vec![1.0f32; cap * nkv]);

        let q_init = write_bf16_slice(
            b_q.as_bytes_mut(),
            &(0..nq * hd)
                .map(|i| (((i * 17) % 23) as f32 - 11.0) * 0.04)
                .collect::<Vec<_>>(),
        );
        let k_init = write_bf16_slice(
            b_kin.as_bytes_mut(),
            &(0..nkv * hd)
                .map(|i| (((i * 13) % 19) as f32 - 9.0) * 0.04)
                .collect::<Vec<_>>(),
        );
        let _v_init = write_bf16_slice(
            b_vin.as_bytes_mut(),
            &(0..nkv * hd)
                .map(|i| (((i * 11) % 29) as f32 - 14.0) * 0.03)
                .collect::<Vec<_>>(),
        );
        let qn_ref = write_bf16_slice(
            b_qn.as_bytes_mut(),
            &(0..hd)
                .map(|i| ((i % 15) as f32 - 7.0) * 0.01)
                .collect::<Vec<_>>(),
        );
        let kn_ref = write_bf16_slice(
            b_kn.as_bytes_mut(),
            &(0..hd)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.01)
                .collect::<Vec<_>>(),
        );

        // Declarative RopeQkNormKvWrite: [q, k, v, q_norm_w, k_norm_w, k_cache, v_cache, kv_scales], params: { pos, eps }
        let theta = 1_000_000.0f32;
        let eps = 1e-6f32;
        let rp = [(pos as u32).to_le_bytes(), eps.to_le_bytes()].concat();
        rt.dispatch_device_buffers(
            &p_rope,
            &[&b_q, &b_kin, &b_vin, &b_qn, &b_kn, &b_kc, &b_vc, &b_kvsc],
            &rp,
            [(nq + nkv) as u32, 1, 1],
            [256, 1, 1],
            1,
        )?;
        let got_q = read_bf16_slice(b_q.as_bytes());
        let kc_off0 = (pos * nkv) * hd;
        let got_kc_pos = read_f16_slice(&b_kc.as_bytes()[kc_off0 * 2..(kc_off0 + hd) * 2]);
        let mut rope_err = 0.0f32;
        // Declarative RoPE uses split-half (i, i + half_rot)
        let half_rot = rot_dim / 2;
        for is_q in [true, false] {
            let src = if is_q { &q_init[..hd] } else { &k_init[..hd] };
            let nw = if is_q { &qn_ref } else { &kn_ref };
            let inv = (src.iter().map(|v| v * v).sum::<f32>() / hd as f32 + eps)
                .sqrt()
                .recip();
            let mut normed: Vec<f32> = (0..hd).map(|d| src[d] * inv * (1.0 + nw[d])).collect();
            for i in 0..half_rot {
                let freq = theta.powf(-2.0 * i as f32 / rot_dim as f32);
                let angle = pos as f32 * freq;
                let (sn, cs) = (angle.sin(), angle.cos());
                let (x0, x1) = (normed[i], normed[i + half_rot]);
                normed[i] = x0 * cs - x1 * sn;
                normed[i + half_rot] = x0 * sn + x1 * cs;
            }
            for d in 0..hd {
                let got_v = if is_q { got_q[d] } else { got_kc_pos[d] };
                rope_err = rope_err.max((got_v - normed[d]).abs());
            }
        }
        assert!(rope_err < 0.02, "rope_err={rope_err}");
        let us_rope = bench_min_us(
            &rt,
            &p_rope,
            &[&b_q, &b_kin, &b_vin, &b_qn, &b_kn, &b_kc, &b_vc, &b_kvsc],
            &rp,
            [(nq + nkv) as u32, 1, 1],
            [256, 1, 1],
            50,
        )?;
        println!(
            "  [PASS] qsa_rope_qknorm_kv_write (16Q/2KVx256) err={rope_err:.5} | {us_rope:6.2} us"
        );

        // GQA-8 Shared-KV Split-KV parity on seq_len=300 (non-multiple) + benchmark on seq_len=8192
        let test_seq = 300usize;
        let num_splits = 32usize;
        let b_po = rt.alloc_buffer(num_splits * nq * hd * 4)?;
        let b_plse = rt.alloc_buffer(num_splits * nq * 4)?;
        let mut b_gate = rt.alloc_buffer(nq * hd * 2)?;
        let b_aout = rt.alloc_buffer(nq * hd * 2)?;
        let gate_ref = write_bf16_slice(
            b_gate.as_bytes_mut(),
            &(0..nq * hd)
                .map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.1)
                .collect::<Vec<_>>(),
        );
        // Declarative KV cache layout: [pos, kv_head, head_dim]
        let mut kc_ref = vec![0.0f32; test_seq * nkv * hd];
        let mut vc_ref = vec![0.0f32; test_seq * nkv * hd];
        for t in 0..test_seq {
            for kvh in 0..nkv {
                let kv_off = (t * nkv + kvh) * hd;
                for c in 0..hd {
                    let kv = (((kvh * 131 + t * 17 + c * 7) % 29) as f32 - 14.0) * 0.03;
                    let vv = (((kvh * 97 + t * 23 + c * 5) % 27) as f32 - 13.0) * 0.03;
                    let kh = f32_to_f16(kv);
                    let vh = f32_to_f16(vv);
                    b_kc.as_bytes_mut()[(kv_off + c) * 2..(kv_off + c + 1) * 2]
                        .copy_from_slice(&kh.to_le_bytes());
                    b_vc.as_bytes_mut()[(kv_off + c) * 2..(kv_off + c + 1) * 2]
                        .copy_from_slice(&vh.to_le_bytes());
                    kc_ref[kv_off + c] = f16_to_f32(kh);
                    vc_ref[kv_off + c] = f16_to_f32(vh);
                }
            }
        }
        // Declarative AttentionDecode: [q, k_cache, v_cache, kv_scales, out_partial, lse_partial], params: { seq_len, inv_sqrt_d }, grid=[nkv, 1, num_splits]
        let inv_sq = (hd as f32).sqrt().recip();
        let g1_p = [(test_seq as u32).to_le_bytes(), inv_sq.to_le_bytes()].concat();
        // Declarative AttentionSplitReduce (output_gate=true): [out_partial, lse_partial, out, gate], params: { num_splits }
        let g2_p = (num_splits as u32).to_le_bytes().to_vec();
        rt.dispatch_device_buffers(
            &p_gqa1,
            &[&b_q, &b_kc, &b_vc, &b_kvsc, &b_po, &b_plse],
            &g1_p,
            [nkv as u32, 1, num_splits as u32],
            [256, 1, 1],
            1,
        )?;
        rt.dispatch_device_buffers(
            &p_gqa2,
            &[&b_po, &b_plse, &b_aout, &b_gate],
            &g2_p,
            [nq as u32, 1, 1],
            [64, 1, 1],
            1,
        )?;
        let got_attn = read_bf16_slice(b_aout.as_bytes());
        let mut attn_err = 0.0f32;
        for qh in 0..nq {
            let kvh = qh / (nq / nkv);
            let mut scores = vec![0.0f32; test_seq];
            let mut m = f32::NEG_INFINITY;
            for t in 0..test_seq {
                let mut dot = 0.0f32;
                for c in 0..hd {
                    dot += got_q[qh * hd + c] * kc_ref[(t * nkv + kvh) * hd + c];
                }
                scores[t] = dot * inv_sq;
                m = m.max(scores[t]);
            }
            let mut l = 0.0f32;
            for s in &mut scores {
                *s = (*s - m).exp();
                l += *s;
            }
            for c in 0..hd {
                let mut o = 0.0f32;
                for t in 0..test_seq {
                    o += (scores[t] / l) * vc_ref[(t * nkv + kvh) * hd + c];
                }
                let exp = o * sigmoid(gate_ref[qh * hd + c]);
                attn_err = attn_err.max((got_attn[qh * hd + c] - exp).abs());
            }
        }
        let _ = read_f32_slice(b_plse.as_bytes());
        assert!(attn_err < 0.01, "attn_err={attn_err}");

        // Benchmark Split-KV at 8K context (8192 tokens -> 16 MB FP16 KV cache!)
        let g1_8k = [(seq_len as u32).to_le_bytes(), inv_sq.to_le_bytes()].concat();
        let us_gqa1 = bench_min_us(
            &rt,
            &p_gqa1,
            &[&b_q, &b_kc, &b_vc, &b_kvsc, &b_po, &b_plse],
            &g1_8k,
            [nkv as u32, 1, num_splits as u32],
            [256, 1, 1],
            30,
        )?;
        let us_gqa2 = bench_min_us(
            &rt,
            &p_gqa2,
            &[&b_po, &b_plse, &b_aout, &b_gate],
            &g2_p,
            [nq as u32, 1, 1],
            [64, 1, 1],
            50,
        )?;
        let kv_bytes = (2 * nkv * seq_len * hd * 2) as f64; // 16.78 MB
        println!(
            "  [PASS] qsa_gqa8_splitkv (8K ctx, shared-KV)   err={attn_err:.5} | {us_gqa1:6.2} us + {us_gqa2:4.2} us | {:5.1} GB/s",
            kv_bytes / (us_gqa1 * 1e-6) / 1e9
        );

        // PLE gather + residual add
        let rows = 4usize;
        let vocab = 128usize;
        let mut b_px = rt.alloc_buffer(rows * h * 2)?;
        let mut b_ptbl = rt.alloc_buffer(vocab * h * 2)?;
        let mut b_pids = rt.alloc_buffer(rows * 4)?;
        let px_ref = write_bf16_slice(
            b_px.as_bytes_mut(),
            &(0..rows * h)
                .map(|i| (i % 19) as f32 * 0.05)
                .collect::<Vec<_>>(),
        );
        let ptbl_ref = write_bf16_slice(
            b_ptbl.as_bytes_mut(),
            &(0..vocab * h)
                .map(|i| ((i * 7) % 23) as f32 * 0.03)
                .collect::<Vec<_>>(),
        );
        let pids = [5i32, 42, 99, 127];
        write_i32_slice(b_pids.as_bytes_mut(), &pids);
        let scale = 0.5f32;
        let ple_p = [
            (rows as u32).to_le_bytes(),
            (h as u32).to_le_bytes(),
            scale.to_le_bytes(),
        ]
        .concat();
        rt.dispatch_device_buffers(
            &p_ple,
            &[&b_px, &b_ptbl, &b_pids],
            &ple_p,
            [(h / 256) as u32, rows as u32, 1],
            [256, 1, 1],
            1,
        )?;
        let got_ple = read_bf16_slice(b_px.as_bytes());
        let mut ple_err = 0.0f32;
        for r in 0..rows {
            let pid = pids[r] as usize;
            for c in 0..h {
                ple_err = ple_err.max(
                    (got_ple[r * h + c] - (px_ref[r * h + c] + scale * ptbl_ref[pid * h + c]))
                        .abs(),
                );
            }
        }
        assert!(ple_err < 0.02);
        let us_ple = bench_min_us(
            &rt,
            &p_ple,
            &[&b_px, &b_ptbl, &b_pids],
            &[
                1u32.to_le_bytes(),
                (h as u32).to_le_bytes(),
                scale.to_le_bytes(),
            ]
            .concat(),
            [(h / 256) as u32, 1, 1],
            [256, 1, 1],
            50,
        )?;
        println!(
            "  [PASS] ple_gather_add_bf16 (H=2048, B=1)      err={ple_err:.5} | {us_ple:6.2} us"
        );
    }

    Ok(())
}
