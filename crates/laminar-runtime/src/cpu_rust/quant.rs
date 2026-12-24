//! NVFP4-to-AbsVQ re-quantization CPU kernels (BlockIr-backed `quant_pack_nvfp4_b16_bf16` runs via `eval_block_ir`).

use anyhow::ensure;

use super::{E2M1_LUT, FP8_E4M3_LUT, RustCpuRuntime, RustCpuScalar, read_f32, write_f16_from_f32};

impl RustCpuRuntime {
    #[expect(
        clippy::too_many_lines,
        reason = "Unified NVFP4 -> AbsVQ (4D-256 / 8D-4096 / 8D-256 / 8D-16) GRID=9 CD=2 quantizer."
    )]
    fn k_quant_nvfp4_to_absvq(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        vec_dim: usize,
        cb_k: usize,
        chunk_bytes: usize,
    ) -> anyhow::Result<()> {
        const GRID9: [f32; 9] = [0.82, 0.88, 0.93, 0.97, 1.00, 1.03, 1.07, 1.13, 1.20];
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 4,
            "quant_nvfp4_to_absvq ABI"
        );
        let rows = scalars[0].as_usize();
        let k = scalars[1].as_usize();
        let rows_per_expert = scalars[2].as_usize();
        let group_shift = scalars[3].as_usize();
        if rows == 0 || k == 0 {
            return Ok(());
        }
        ensure!(k.is_multiple_of(256), "quant_nvfp4_to_absvq k % 256 != 0");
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

        let mut cb_f = vec![0.0_f32; cb_k * vec_dim];
        let mut hn2 = vec![0.0_f32; cb_k];
        for i in 0..cb_k {
            let mut n2 = 0.0_f32;
            for j in 0..vec_dim {
                let c = f32::from(cb_u8[i * vec_dim + j]);
                cb_f[i * vec_dim + j] = c;
                n2 = c.mul_add(c, n2);
            }
            hn2[i] = 0.5_f32 * n2;
        }

        let mut chunk_v = [0.0_f32; 256];
        for r in 0..rows {
            let gs2 = read_f32(gs2_per_expert, r.checked_div(rows_per_expert).unwrap_or(0));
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
                let mut sgns = [0u8; 32];
                for (ln, slot) in sgns.iter_mut().enumerate() {
                    let mut sgn = 0u8;
                    for j in 0..8 {
                        if chunk_v[ln * 8 + j] < 0.0_f32 {
                            sgn |= 1u8 << j;
                        }
                    }
                    *slot = sgn;
                }
                let mut idxs = [0u16; 64];
                for g in 0..groups_per_chunk {
                    let g0 = g * gsize;
                    let mut g_ss = 0.0_f32;
                    for &v in &chunk_v[g0..g0 + gsize] {
                        g_ss = v.mul_add(v, g_ss);
                    }
                    let rms = (g_ss / (gsize as f32)).sqrt().max(1e-8_f32);
                    let n_vec = gsize / vec_dim;
                    let mut best_codes = [0u16; 64];
                    let mut cur_codes = [0usize; 64];
                    let mut best_s = rms;
                    let mut best_err = f32::MAX;
                    for &gm in &GRID9 {
                        let mut s = rms * gm;
                        for _ in 0..2 {
                            let inv_s64 = if s > 1e-12_f32 { 64.0_f32 / s } else { 0.0_f32 };
                            let mut num = 0.0_f32;
                            let mut den = 0.0_f32;
                            for (vi, code_slot) in cur_codes.iter_mut().enumerate().take(n_vec) {
                                let off = g0 + vi * vec_dim;
                                let mut bs = f32::NEG_INFINITY;
                                let mut bi = 0usize;
                                for idx in 0..cb_k {
                                    let c = &cb_f[idx * vec_dim..(idx + 1) * vec_dim];
                                    let mut dot = 0.0_f32;
                                    for j in 0..vec_dim {
                                        dot = (chunk_v[off + j].abs() * inv_s64).mul_add(c[j], dot);
                                    }
                                    let sc = dot - hn2[idx];
                                    if sc > bs {
                                        bs = sc;
                                        bi = idx;
                                    }
                                }
                                *code_slot = bi;
                                let c = &cb_f[bi * vec_dim..(bi + 1) * vec_dim];
                                for j in 0..vec_dim {
                                    num = chunk_v[off + j].abs().mul_add(c[j], num);
                                    den = c[j].mul_add(c[j], den);
                                }
                            }
                            let opt_s = if den > 1e-12_f32 {
                                (num / den) * 64.0_f32
                            } else {
                                rms
                            };
                            let h = laminar_core::dsl::f64_to_f16(f64::from(opt_s));
                            s = laminar_core::dsl::f16_to_f64(h) as f32;
                        }
                        let s64 = s * 0.015_625_f32;
                        let mut err = 0.0_f32;
                        for (vi, &ci) in cur_codes.iter().enumerate().take(n_vec) {
                            let off = g0 + vi * vec_dim;
                            let c = &cb_f[ci * vec_dim..(ci + 1) * vec_dim];
                            for j in 0..vec_dim {
                                let d = chunk_v[off + j].abs() - c[j] * s64;
                                err = d.mul_add(d, err);
                            }
                        }
                        if err < best_err {
                            best_err = err;
                            best_s = s;
                            for vi in 0..n_vec {
                                best_codes[vi] = cur_codes[vi] as u16;
                            }
                        }
                    }
                    let v0 = g0 / vec_dim;
                    idxs[v0..v0 + n_vec].copy_from_slice(&best_codes[..n_vec]);
                    write_f16_from_f32(
                        scales_out,
                        r * row_scales + ((c_base + g0) >> group_shift),
                        best_s,
                    );
                }
                let chunk_id = r * n_chunks + ch;
                let dst_ch = &mut codes_out[chunk_id * chunk_bytes..(chunk_id + 1) * chunk_bytes];
                match chunk_bytes {
                    96 => {
                        for ln in 0..32 {
                            dst_ch[ln * 2] = idxs[ln * 2] as u8;
                            dst_ch[ln * 2 + 1] = idxs[ln * 2 + 1] as u8;
                            dst_ch[64 + ln] = sgns[ln];
                        }
                    }
                    80 => {
                        for p in 0..16 {
                            let i0 = idxs[2 * p];
                            let i1 = idxs[2 * p + 1];
                            dst_ch[p * 3] = (i0 & 0xFF) as u8;
                            dst_ch[p * 3 + 1] = (((i0 >> 8) & 0x0F) | ((i1 & 0x0F) << 4)) as u8;
                            dst_ch[p * 3 + 2] = ((i1 >> 4) & 0xFF) as u8;
                        }
                        dst_ch[48..80].copy_from_slice(&sgns);
                    }
                    64 => {
                        for ln in 0..32 {
                            dst_ch[ln * 2] = idxs[ln] as u8;
                            dst_ch[ln * 2 + 1] = sgns[ln];
                        }
                    }
                    48 => {
                        for p in 0..16 {
                            dst_ch[p] =
                                ((idxs[2 * p] & 0x0F) | ((idxs[2 * p + 1] & 0x0F) << 4)) as u8;
                        }
                        dst_ch[16..48].copy_from_slice(&sgns);
                    }
                    _ => unreachable!(),
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_quant_nvfp4_to_absvq4d256(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_quant_nvfp4_to_absvq(bufs, scalars, 4, 256, 96)
    }

    pub(super) fn k_quant_nvfp4_to_absvq4096(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_quant_nvfp4_to_absvq(bufs, scalars, 8, 4096, 80)
    }

    pub(super) fn k_quant_nvfp4_to_absvq8d256(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_quant_nvfp4_to_absvq(bufs, scalars, 8, 256, 64)
    }

    pub(super) fn k_quant_nvfp4_to_absvq8d16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_quant_nvfp4_to_absvq(bufs, scalars, 8, 16, 48)
    }
}
