//! NVFP4 block-16 packing and NVFP4-to-AbsVQ re-quantization CPU kernels.

use anyhow::ensure;

use super::{
    E2M1_LUT, FP8_E4M3_LUT, RustCpuRuntime, RustCpuScalar, f32_to_e2m1, f32_to_fp8_e4m3, read_bf16,
    read_f32, write_f16_from_f32,
};

impl RustCpuRuntime {
    pub(super) fn k_quant_pack_nvfp4_b16_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 3 && scalars.len() >= 2,
            "quant_pack_nvfp4_b16_bf16 ABI"
        );
        let n_rows = scalars[0].as_usize();
        let dim = scalars[1].as_usize();
        if n_rows == 0 || dim == 0 {
            return Ok(());
        }
        ensure!(dim.is_multiple_of(16), "quant_pack_nvfp4_b16 dim % 16 != 0");
        let n_blk = dim / 16;
        let (ins, outs) = bufs.split_at_mut(1);
        let (q_arr, s_arr) = outs.split_at_mut(1);
        let src: &[u8] = ins[0];
        let dst_q: &mut [u8] = q_arr[0];
        let dst_s: &mut [u8] = s_arr[0];
        let amax_floor = 6.0_f32 / 512.0_f32;
        for r in 0..n_rows {
            for b in 0..n_blk {
                let mut vals = [0.0_f32; 16];
                let mut amax = amax_floor;
                for (i, slot) in vals.iter_mut().enumerate() {
                    let v = read_bf16(src, r * dim + b * 16 + i);
                    *slot = v;
                    amax = amax.max(v.abs());
                }
                let sc_byte = f32_to_fp8_e4m3(amax / 6.0_f32);
                let sc = FP8_E4M3_LUT[usize::from(sc_byte)];
                let inv_sc = if sc > 0.0_f32 { 1.0_f32 / sc } else { 0.0_f32 };
                dst_s[r * n_blk + b] = sc_byte;
                for j in 0..8 {
                    let lo = f32_to_e2m1(vals[2 * j] * inv_sc);
                    let hi = f32_to_e2m1(vals[2 * j + 1] * inv_sc);
                    dst_q[r * (dim / 2) + b * 8 + j] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Mirrors GPU NVFP4 -> AbsVQ-4D-256 (H_256 FWHT + GRID=9, CD=2) quantizer bit-for-bit."
    )]
    pub(super) fn k_quant_nvfp4_to_absvq4d256(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        const GRID9: [f32; 9] = [0.82, 0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.13, 1.20];
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 4,
            "quant_nvfp4_to_absvq4d256 ABI"
        );
        let rows = scalars[0].as_usize();
        let k = scalars[1].as_usize();
        let rows_per_expert = scalars[2].as_usize();
        let group_shift = scalars[3].as_usize();
        if rows == 0 || k == 0 {
            return Ok(());
        }
        ensure!(
            k.is_multiple_of(256),
            "quant_nvfp4_to_absvq4d256 k % 256 != 0"
        );
        let n_chunks = k / 256;
        let gsize = 1usize << group_shift;
        let groups_per_chunk = 256 / gsize;
        let row_q = k / 2;
        let nv_row_s = k / 16;
        let row_scales = k >> group_shift;
        let (ins, outs) = bufs.split_at_mut(4);
        let (codes_arr, scales_arr) = outs.split_at_mut(1);
        let w_q: &[u8] = ins[0];
        let w_s: &[u8] = ins[1];
        let gs2_per_expert: &[u8] = ins[2];
        let cb_u8: &[u8] = ins[3];
        let codes_out: &mut [u8] = codes_arr[0];
        let scales_out: &mut [u8] = scales_arr[0];

        let mut cb_f = [[0.0_f32; 4]; 256];
        let mut hn2 = [0.0_f32; 256];
        for i in 0..256 {
            let mut n2 = 0.0_f32;
            for j in 0..4 {
                let c = f32::from(cb_u8[i * 4 + j]);
                cb_f[i][j] = c;
                n2 = c.mul_add(c, n2);
            }
            hn2[i] = 0.5_f32 * n2;
        }

        let mut chunk_v = [0.0_f32; 256];
        for r in 0..rows {
            let exp_idx = r.checked_div(rows_per_expert).unwrap_or(0);
            let gs2 = read_f32(gs2_per_expert, exp_idx);
            for ch in 0..n_chunks {
                let c_base = ch * 256;
                for b in 0..16 {
                    let b16 = (c_base >> 4) + b;
                    let nv_sc = FP8_E4M3_LUT[usize::from(w_s[r * nv_row_s + b16])] * gs2;
                    for j in 0..8 {
                        let byte = w_q[r * row_q + b16 * 8 + j];
                        chunk_v[b * 16 + 2 * j] = E2M1_LUT[usize::from(byte & 0x0F)] * nv_sc;
                        chunk_v[b * 16 + 2 * j + 1] = E2M1_LUT[usize::from(byte >> 4)] * nv_sc;
                    }
                }
                Self::fwht256_in_place_f32(&mut chunk_v);
                let chunk_id = r * n_chunks + ch;
                let dst_ch = &mut codes_out[chunk_id * 96..(chunk_id + 1) * 96];
                for ln in 0..32 {
                    let mut sgn = 0u8;
                    for j in 0..8 {
                        if chunk_v[ln * 8 + j] < 0.0_f32 {
                            sgn |= 1u8 << j;
                        }
                    }
                    dst_ch[64 + ln] = sgn;
                }
                for g in 0..groups_per_chunk {
                    let g0 = g * gsize;
                    let mut g_ss = 0.0_f32;
                    for &v in &chunk_v[g0..g0 + gsize] {
                        g_ss = v.mul_add(v, g_ss);
                    }
                    let rms = (g_ss / (gsize as f32)).sqrt().max(1e-8_f32);
                    let n_vec = gsize / 4;
                    let mut best_codes = vec![0u8; n_vec];
                    let mut cur_codes = vec![0usize; n_vec];
                    let mut best_s = rms;
                    let mut best_err = f32::MAX;
                    for &gm in &GRID9 {
                        let mut s = rms * gm;
                        for _ in 0..2 {
                            let inv_s64 = if s > 1e-12_f32 { 64.0_f32 / s } else { 0.0_f32 };
                            let mut num = 0.0_f32;
                            let mut den = 0.0_f32;
                            for vi in 0..n_vec {
                                let a0 = chunk_v[g0 + vi * 4].abs();
                                let a1 = chunk_v[g0 + vi * 4 + 1].abs();
                                let a2 = chunk_v[g0 + vi * 4 + 2].abs();
                                let a3 = chunk_v[g0 + vi * 4 + 3].abs();
                                let u0 = a0 * inv_s64;
                                let u1 = a1 * inv_s64;
                                let u2 = a2 * inv_s64;
                                let u3 = a3 * inv_s64;
                                let mut bs = f32::NEG_INFINITY;
                                let mut bi = 0usize;
                                for idx in 0..256 {
                                    let sc = u3.mul_add(
                                        cb_f[idx][3],
                                        u2.mul_add(
                                            cb_f[idx][2],
                                            u1.mul_add(cb_f[idx][1], u0 * cb_f[idx][0]),
                                        ),
                                    ) - hn2[idx];
                                    if sc > bs {
                                        bs = sc;
                                        bi = idx;
                                    }
                                }
                                cur_codes[vi] = bi;
                                let c = cb_f[bi];
                                num += a0 * c[0] + a1 * c[1] + a2 * c[2] + a3 * c[3];
                                den += c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + c[3] * c[3];
                            }
                            let opt_s = if den > 1e-12_f32 {
                                (num / den) * 64.0_f32
                            } else {
                                rms
                            };
                            let h = laminar_core::dsl::reference_eval::f64_to_f16(f64::from(opt_s));
                            s = laminar_core::dsl::reference_eval::f16_to_f64(h) as f32;
                        }
                        let s64 = s * 0.015_625_f32;
                        let mut err = 0.0_f32;
                        for (vi, &ci) in cur_codes.iter().enumerate() {
                            for j in 0..4 {
                                let d = chunk_v[g0 + vi * 4 + j].abs() - cb_f[ci][j] * s64;
                                err = d.mul_add(d, err);
                            }
                        }
                        if err < best_err {
                            best_err = err;
                            best_s = s;
                            for (dst, &ci) in best_codes.iter_mut().zip(&cur_codes) {
                                *dst = ci as u8;
                            }
                        }
                    }
                    let v0 = g0 / 4;
                    for (vi, &code) in best_codes.iter().enumerate() {
                        dst_ch[v0 + vi] = code;
                    }
                    write_f16_from_f32(
                        scales_out,
                        r * row_scales + ((c_base + g0) >> group_shift),
                        best_s,
                    );
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        clippy::many_single_char_names,
        reason = "Mirrors GPU NVFP4 -> AbsVQ-8D-4096 (H_256 FWHT + GRID=9, CD=2) quantizer bit-for-bit."
    )]
    pub(super) fn k_quant_nvfp4_to_absvq4096(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        const GRID9: [f32; 9] = [0.82, 0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.13, 1.20];
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 4,
            "quant_nvfp4_to_absvq4096 ABI"
        );
        let rows = scalars[0].as_usize();
        let k = scalars[1].as_usize();
        let rows_per_expert = scalars[2].as_usize();
        let group_shift = scalars[3].as_usize();
        if rows == 0 || k == 0 {
            return Ok(());
        }
        ensure!(
            k.is_multiple_of(256),
            "quant_nvfp4_to_absvq4096 k % 256 != 0"
        );
        let n_chunks = k / 256;
        let gsize = 1usize << group_shift;
        let groups_per_chunk = 256 / gsize;
        let row_q = k / 2;
        let nv_row_s = k / 16;
        let row_scales = k >> group_shift;
        let (ins, outs) = bufs.split_at_mut(4);
        let (codes_arr, scales_arr) = outs.split_at_mut(1);
        let w_q: &[u8] = ins[0];
        let w_s: &[u8] = ins[1];
        let gs2_per_expert: &[u8] = ins[2];
        let cb_u8: &[u8] = ins[3];
        let codes_out: &mut [u8] = codes_arr[0];
        let scales_out: &mut [u8] = scales_arr[0];

        let mut cb_f = vec![[0.0_f32; 8]; 4096];
        let mut hn2 = vec![0.0_f32; 4096];
        for i in 0..4096 {
            let mut n2 = 0.0_f32;
            for j in 0..8 {
                let c = f32::from(cb_u8[i * 8 + j]);
                cb_f[i][j] = c;
                n2 = c.mul_add(c, n2);
            }
            hn2[i] = 0.5_f32 * n2;
        }

        let mut chunk_v = [0.0_f32; 256];
        let mut chunk_codes = [0u16; 32];
        for r in 0..rows {
            let exp_idx = r.checked_div(rows_per_expert).unwrap_or(0);
            let gs2 = read_f32(gs2_per_expert, exp_idx);
            for ch in 0..n_chunks {
                let c_base = ch * 256;
                for b in 0..16 {
                    let b16 = (c_base >> 4) + b;
                    let nv_sc = FP8_E4M3_LUT[usize::from(w_s[r * nv_row_s + b16])] * gs2;
                    for j in 0..8 {
                        let byte = w_q[r * row_q + b16 * 8 + j];
                        chunk_v[b * 16 + 2 * j] = E2M1_LUT[usize::from(byte & 0x0F)] * nv_sc;
                        chunk_v[b * 16 + 2 * j + 1] = E2M1_LUT[usize::from(byte >> 4)] * nv_sc;
                    }
                }
                Self::fwht256_in_place_f32(&mut chunk_v);
                let chunk_id = r * n_chunks + ch;
                let dst_ch = &mut codes_out[chunk_id * 80..(chunk_id + 1) * 80];
                for ln in 0..32 {
                    let mut sgn = 0u8;
                    for j in 0..8 {
                        if chunk_v[ln * 8 + j] < 0.0_f32 {
                            sgn |= 1u8 << j;
                        }
                    }
                    dst_ch[48 + ln] = sgn;
                }
                for g in 0..groups_per_chunk {
                    let g0 = g * gsize;
                    let mut g_ss = 0.0_f32;
                    for &v in &chunk_v[g0..g0 + gsize] {
                        g_ss = v.mul_add(v, g_ss);
                    }
                    let rms = (g_ss / (gsize as f32)).sqrt().max(1e-8_f32);
                    let n_vec = gsize / 8;
                    let mut best_codes = vec![0u16; n_vec];
                    let mut cur_codes = vec![0usize; n_vec];
                    let mut best_s = rms;
                    let mut best_err = f32::MAX;
                    for &gm in &GRID9 {
                        let mut s = rms * gm;
                        for _ in 0..2 {
                            let inv_s64 = if s > 1e-12_f32 { 64.0_f32 / s } else { 0.0_f32 };
                            let mut num = 0.0_f32;
                            let mut den = 0.0_f32;
                            for vi in 0..n_vec {
                                let mut a = [0.0_f32; 8];
                                let mut u = [0.0_f32; 8];
                                for j in 0..8 {
                                    a[j] = chunk_v[g0 + vi * 8 + j].abs();
                                    u[j] = a[j] * inv_s64;
                                }
                                let mut bs = f32::NEG_INFINITY;
                                let mut bi = 0usize;
                                for idx in 0..4096 {
                                    let c = cb_f[idx];
                                    let dot = u[7].mul_add(
                                        c[7],
                                        u[6].mul_add(
                                            c[6],
                                            u[5].mul_add(
                                                c[5],
                                                u[4].mul_add(
                                                    c[4],
                                                    u[3].mul_add(
                                                        c[3],
                                                        u[2].mul_add(
                                                            c[2],
                                                            u[1].mul_add(c[1], u[0] * c[0]),
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    );
                                    let sc = dot - hn2[idx];
                                    if sc > bs {
                                        bs = sc;
                                        bi = idx;
                                    }
                                }
                                cur_codes[vi] = bi;
                                let c = cb_f[bi];
                                for j in 0..8 {
                                    num = a[j].mul_add(c[j], num);
                                    den = c[j].mul_add(c[j], den);
                                }
                            }
                            let opt_s = if den > 1e-12_f32 {
                                (num / den) * 64.0_f32
                            } else {
                                rms
                            };
                            let h = laminar_core::dsl::reference_eval::f64_to_f16(f64::from(opt_s));
                            s = laminar_core::dsl::reference_eval::f16_to_f64(h) as f32;
                        }
                        let s64 = s * 0.015_625_f32;
                        let mut err = 0.0_f32;
                        for (vi, &ci) in cur_codes.iter().enumerate() {
                            for j in 0..8 {
                                let d = chunk_v[g0 + vi * 8 + j].abs() - cb_f[ci][j] * s64;
                                err = d.mul_add(d, err);
                            }
                        }
                        if err < best_err {
                            best_err = err;
                            best_s = s;
                            for (dst, &ci) in best_codes.iter_mut().zip(&cur_codes) {
                                *dst = ci as u16;
                            }
                        }
                    }
                    let v0 = g0 / 8;
                    for (vi, &code) in best_codes.iter().enumerate() {
                        chunk_codes[v0 + vi] = code;
                    }
                    write_f16_from_f32(
                        scales_out,
                        r * row_scales + ((c_base + g0) >> group_shift),
                        best_s,
                    );
                }
                for pair in 0..16 {
                    let a = chunk_codes[pair * 2];
                    let b = chunk_codes[pair * 2 + 1];
                    let po = pair * 3;
                    dst_ch[po] = (a & 0xFF) as u8;
                    dst_ch[po + 1] = (((a >> 8) & 0x0F) | ((b & 0x0F) << 4)) as u8;
                    dst_ch[po + 2] = ((b >> 4) & 0xFF) as u8;
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        clippy::many_single_char_names,
        reason = "Mirrors GPU NVFP4 -> AbsVQ-8D-{256,16} (H_256 FWHT + GRID=9, CD=2) quantizer bit-for-bit."
    )]
    pub(super) fn k_quant_nvfp4_to_absvq8d_small(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        cb_k: usize,
    ) -> anyhow::Result<()> {
        const GRID9: [f32; 9] = [0.82, 0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.13, 1.20];
        let name = if cb_k == 256 {
            "quant_nvfp4_to_absvq8d256"
        } else {
            "quant_nvfp4_to_absvq8d16"
        };
        let chunk_bytes = if cb_k == 256 { 64usize } else { 48usize };
        ensure!(bufs.len() >= 6 && scalars.len() >= 4, "{name} ABI");
        let rows = scalars[0].as_usize();
        let k = scalars[1].as_usize();
        let rows_per_expert = scalars[2].as_usize();
        let group_shift = scalars[3].as_usize();
        if rows == 0 || k == 0 {
            return Ok(());
        }
        ensure!(k.is_multiple_of(256), "{name} k % 256 != 0");
        let n_chunks = k / 256;
        let gsize = 1usize << group_shift;
        let groups_per_chunk = 256 / gsize;
        let row_q = k / 2;
        let nv_row_s = k / 16;
        let row_scales = k >> group_shift;
        let (ins, outs) = bufs.split_at_mut(4);
        let (codes_arr, scales_arr) = outs.split_at_mut(1);
        let w_q: &[u8] = ins[0];
        let w_s: &[u8] = ins[1];
        let gs2_per_expert: &[u8] = ins[2];
        let cb_u8: &[u8] = ins[3];
        let codes_out: &mut [u8] = codes_arr[0];
        let scales_out: &mut [u8] = scales_arr[0];

        let mut cb_f = vec![[0.0_f32; 8]; cb_k];
        let mut hn2 = vec![0.0_f32; cb_k];
        for i in 0..cb_k {
            let mut n2 = 0.0_f32;
            for j in 0..8 {
                let c = f32::from(cb_u8[i * 8 + j]);
                cb_f[i][j] = c;
                n2 = c.mul_add(c, n2);
            }
            hn2[i] = 0.5_f32 * n2;
        }

        let mut chunk_v = [0.0_f32; 256];
        let mut chunk_codes = [0u8; 32];
        let mut chunk_sgns = [0u8; 32];
        for r in 0..rows {
            let exp_idx = r.checked_div(rows_per_expert).unwrap_or(0);
            let gs2 = read_f32(gs2_per_expert, exp_idx);
            for ch in 0..n_chunks {
                let c_base = ch * 256;
                for b in 0..16 {
                    let b16 = (c_base >> 4) + b;
                    let nv_sc = FP8_E4M3_LUT[usize::from(w_s[r * nv_row_s + b16])] * gs2;
                    for j in 0..8 {
                        let byte = w_q[r * row_q + b16 * 8 + j];
                        chunk_v[b * 16 + 2 * j] = E2M1_LUT[usize::from(byte & 0x0F)] * nv_sc;
                        chunk_v[b * 16 + 2 * j + 1] = E2M1_LUT[usize::from(byte >> 4)] * nv_sc;
                    }
                }
                Self::fwht256_in_place_f32(&mut chunk_v);
                for ln in 0..32 {
                    let mut sgn = 0u8;
                    for j in 0..8 {
                        if chunk_v[ln * 8 + j] < 0.0_f32 {
                            sgn |= 1u8 << j;
                        }
                    }
                    chunk_sgns[ln] = sgn;
                }
                for g in 0..groups_per_chunk {
                    let g0 = g * gsize;
                    let mut g_ss = 0.0_f32;
                    for &v in &chunk_v[g0..g0 + gsize] {
                        g_ss = v.mul_add(v, g_ss);
                    }
                    let rms = (g_ss / (gsize as f32)).sqrt().max(1e-8_f32);
                    let n_vec = gsize / 8;
                    let mut best_codes = vec![0u8; n_vec];
                    let mut cur_codes = vec![0usize; n_vec];
                    let mut best_s = rms;
                    let mut best_err = f32::MAX;
                    for &gm in &GRID9 {
                        let mut s = rms * gm;
                        for _ in 0..2 {
                            let inv_s64 = if s > 1e-12_f32 { 64.0_f32 / s } else { 0.0_f32 };
                            let mut num = 0.0_f32;
                            let mut den = 0.0_f32;
                            for vi in 0..n_vec {
                                let mut a = [0.0_f32; 8];
                                let mut u = [0.0_f32; 8];
                                for j in 0..8 {
                                    a[j] = chunk_v[g0 + vi * 8 + j].abs();
                                    u[j] = a[j] * inv_s64;
                                }
                                let mut bs = f32::NEG_INFINITY;
                                let mut bi = 0usize;
                                for idx in 0..cb_k {
                                    let c = cb_f[idx];
                                    let dot = u[7].mul_add(
                                        c[7],
                                        u[6].mul_add(
                                            c[6],
                                            u[5].mul_add(
                                                c[5],
                                                u[4].mul_add(
                                                    c[4],
                                                    u[3].mul_add(
                                                        c[3],
                                                        u[2].mul_add(
                                                            c[2],
                                                            u[1].mul_add(c[1], u[0] * c[0]),
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    );
                                    let sc = dot - hn2[idx];
                                    if sc > bs {
                                        bs = sc;
                                        bi = idx;
                                    }
                                }
                                cur_codes[vi] = bi;
                                let c = cb_f[bi];
                                for j in 0..8 {
                                    num = a[j].mul_add(c[j], num);
                                    den = c[j].mul_add(c[j], den);
                                }
                            }
                            let opt_s = if den > 1e-12_f32 {
                                (num / den) * 64.0_f32
                            } else {
                                rms
                            };
                            let h = laminar_core::dsl::reference_eval::f64_to_f16(f64::from(opt_s));
                            s = laminar_core::dsl::reference_eval::f16_to_f64(h) as f32;
                        }
                        let s64 = s * 0.015_625_f32;
                        let mut err = 0.0_f32;
                        for (vi, &ci) in cur_codes.iter().enumerate() {
                            for j in 0..8 {
                                let d = chunk_v[g0 + vi * 8 + j].abs() - cb_f[ci][j] * s64;
                                err = d.mul_add(d, err);
                            }
                        }
                        if err < best_err {
                            best_err = err;
                            best_s = s;
                            for (dst, &ci) in best_codes.iter_mut().zip(&cur_codes) {
                                *dst = ci as u8;
                            }
                        }
                    }
                    let v0 = g0 / 8;
                    for (vi, &code) in best_codes.iter().enumerate() {
                        chunk_codes[v0 + vi] = code;
                    }
                    write_f16_from_f32(
                        scales_out,
                        r * row_scales + ((c_base + g0) >> group_shift),
                        best_s,
                    );
                }
                let chunk_id = r * n_chunks + ch;
                let dst_ch = &mut codes_out[chunk_id * chunk_bytes..(chunk_id + 1) * chunk_bytes];
                if cb_k == 256 {
                    for ln in 0..32 {
                        dst_ch[ln * 2] = chunk_codes[ln];
                        dst_ch[ln * 2 + 1] = chunk_sgns[ln];
                    }
                } else {
                    for pair in 0..16 {
                        dst_ch[pair] = (chunk_codes[pair * 2] & 0x0F)
                            | ((chunk_codes[pair * 2 + 1] & 0x0F) << 4);
                    }
                    dst_ch[16..48].copy_from_slice(&chunk_sgns);
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_quant_nvfp4_to_absvq8d256(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_quant_nvfp4_to_absvq8d_small(bufs, scalars, 256)
    }

    pub(super) fn k_quant_nvfp4_to_absvq8d16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_quant_nvfp4_to_absvq8d_small(bufs, scalars, 16)
    }
}
