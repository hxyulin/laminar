//! Normalization, elementwise, Mamba-2/GDN, mHC, Conv1D, RoPE, and top-k CPU kernels.

use anyhow::ensure;

use super::{
    E2M1_LUT, FP8_E4M3_LUT, RUST_CPU_CANONICAL_KERNELS, RustCpuRuntime, RustCpuScalar, bf16_to_f32,
    f32_to_bf16, f32_to_e2m1, f32_to_fp8_e4m3, read_bf16, read_f32, read_u32, silu_f32,
    sum_sq_bf16, write_bf16, write_f32, write_i32, write_u32,
};

impl RustCpuRuntime {
    /// Returns the list of all 47 supported canonical kernel symbols.
    #[must_use]
    pub const fn supported_kernels() -> &'static [&'static str] {
        RUST_CPU_CANONICAL_KERNELS
    }

    pub(super) fn k_rmsnorm_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 3 && scalars.len() >= 4, "rmsnorm_bf16 ABI");
        let eps = scalars[0].as_f32();
        let dim = scalars[1].as_usize();
        let rows = scalars[2].as_usize();
        let plus_one = scalars[3].as_u32() != 0;

        let (head, tail) = bufs.split_at_mut(2);
        let x: &[u8] = head[0];
        let w: &[u8] = head[1];
        let y: &mut [u8] = tail[0];
        let row_bytes = dim * 2;
        ensure!(
            x.len() >= rows * row_bytes && w.len() >= row_bytes && y.len() >= rows * row_bytes,
            "rmsnorm_bf16 buffer too small"
        );

        self.pool.parallel_chunks_mut(
            &mut y[..rows * row_bytes],
            row_bytes,
            4,
            |lo_r, y_sub, _| {
                let n_r = y_sub.len() / row_bytes;
                for rl in 0..n_r {
                    let r = lo_r + rl;
                    let x_row = &x[r * row_bytes..(r + 1) * row_bytes];
                    let y_row = &mut y_sub[rl * row_bytes..(rl + 1) * row_bytes];
                    let ss = sum_sq_bf16(x_row, dim);
                    let inv = 1.0_f32 / (ss / (dim as f32) + eps).sqrt();
                    for c in 0..dim {
                        let xv = read_bf16(x_row, c) * inv;
                        let wv = read_bf16(w, c);
                        let out = if plus_one { xv * (1.0 + wv) } else { xv * wv };
                        write_bf16(y_row, c, out);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_post_norm_add_rmsnorm_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 5,
            "post_norm_add_rmsnorm_bf16 ABI"
        );
        let post_eps = scalars[0].as_f32();
        let next_eps = scalars[1].as_f32();
        let dim = scalars[2].as_usize();
        let rows = scalars[3].as_usize();
        let do_next = scalars[4].as_u32() != 0;

        let (b0, rest) = bufs.split_at_mut(1);
        let (b13, b4) = rest.split_at_mut(3);
        let residual: &mut [u8] = b0[0];
        let sub_out: &[u8] = b13[0];
        let w_post: &[u8] = b13[1];
        let w_next: &[u8] = b13[2];
        let out_normed: &mut [u8] = b4[0];
        let row_bytes = dim * 2;
        ensure!(
            residual.len() >= rows * row_bytes
                && sub_out.len() >= rows * row_bytes
                && w_post.len() >= row_bytes
                && w_next.len() >= row_bytes
                && out_normed.len() >= rows * row_bytes,
            "post_norm_add_rmsnorm_bf16 buffer too small"
        );

        self.pool.parallel_chunks_mut_2(
            &mut residual[..rows * row_bytes],
            row_bytes,
            &mut out_normed[..rows * row_bytes],
            row_bytes,
            4,
            |lo_r, res_sub, out_sub, _| {
                let n_r = res_sub.len() / row_bytes;
                for rl in 0..n_r {
                    let r = lo_r + rl;
                    let sub_row = &sub_out[r * row_bytes..(r + 1) * row_bytes];
                    let res_row = &mut res_sub[rl * row_bytes..(rl + 1) * row_bytes];
                    let out_row = &mut out_sub[rl * row_bytes..(rl + 1) * row_bytes];

                    let ss_post = sum_sq_bf16(sub_row, dim);
                    let inv_post = 1.0_f32 / (ss_post / (dim as f32) + post_eps).sqrt();
                    for c in 0..dim {
                        let post = bf16_to_f32(f32_to_bf16(
                            read_bf16(sub_row, c) * inv_post * (1.0 + read_bf16(w_post, c)),
                        ));
                        let updated = read_bf16(res_row, c) + post;
                        write_bf16(res_row, c, updated);
                    }
                    if do_next {
                        let ss_next = sum_sq_bf16(res_row, dim);
                        let inv_next = 1.0_f32 / (ss_next / (dim as f32) + next_eps).sqrt();
                        for c in 0..dim {
                            let v = read_bf16(res_row, c) * inv_next * (1.0 + read_bf16(w_next, c));
                            write_bf16(out_row, c, v);
                        }
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_swiglu_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 3 && !scalars.is_empty(), "swiglu_bf16 ABI");
        let n = scalars[0].as_usize();
        let (head, tail) = bufs.split_at_mut(2);
        let gate: &[u8] = head[0];
        let up: &[u8] = head[1];
        let y: &mut [u8] = tail[0];
        ensure!(
            gate.len() >= n * 2 && up.len() >= n * 2 && y.len() >= n * 2,
            "swiglu_bf16 buffer too small"
        );
        self.pool
            .parallel_chunks_mut(&mut y[..n * 2], 2, 256, |lo, y_sub, _| {
                let count = y_sub.len() / 2;
                for i in 0..count {
                    let idx = lo + i;
                    let g = read_bf16(gate, idx);
                    let u = read_bf16(up, idx);
                    write_bf16(y_sub, i, silu_f32(g) * u);
                }
            });
        Ok(())
    }

    pub(super) fn k_relu2_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 2 && !scalars.is_empty(), "relu2_bf16 ABI");
        let n = scalars[0].as_usize();
        let (head, tail) = bufs.split_at_mut(1);
        let x: &[u8] = head[0];
        let y: &mut [u8] = tail[0];
        ensure!(
            x.len() >= n * 2 && y.len() >= n * 2,
            "relu2_bf16 buffer too small"
        );
        self.pool
            .parallel_chunks_mut(&mut y[..n * 2], 2, 256, |lo, y_sub, _| {
                let count = y_sub.len() / 2;
                for i in 0..count {
                    let r = read_bf16(x, lo + i).max(0.0);
                    write_bf16(y_sub, i, r * r);
                }
            });
        Ok(())
    }

    pub(super) fn k_add_inplace_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 2 && !scalars.is_empty(),
            "add_inplace_bf16 ABI"
        );
        let n = scalars[0].as_usize();
        let (head, tail) = bufs.split_at_mut(1);
        let a: &mut [u8] = head[0];
        let b: &[u8] = tail[0];
        ensure!(
            a.len() >= n * 2 && b.len() >= n * 2,
            "add_inplace_bf16 buffer too small"
        );
        self.pool
            .parallel_chunks_mut(&mut a[..n * 2], 2, 256, |lo, a_sub, _| {
                let count = a_sub.len() / 2;
                for i in 0..count {
                    let av = read_bf16(a_sub, i);
                    let bv = read_bf16(b, lo + i);
                    write_bf16(a_sub, i, av + bv);
                }
            });
        Ok(())
    }

    pub(super) fn k_embed_nvfp4_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 4 && scalars.len() >= 5, "embed_nvfp4 ABI");
        let gs2 = scalars[0].as_f32();
        let eps = scalars[1].as_f32();
        let hidden = scalars[2].as_usize();
        let n_toks = scalars[3].as_usize();
        let apply_norm = scalars[4].as_u32() != 0;
        ensure!(hidden.is_multiple_of(16), "embed_nvfp4 hidden % 16 != 0");

        let (head, tail) = bufs.split_at_mut(3);
        let token_ids: &[u8] = head[0];
        let w_u8: &[u8] = head[1];
        let sc_u8: &[u8] = head[2];
        let y: &mut [u8] = tail[0];
        let half_h = hidden / 2;
        let n_blk = hidden / 16;
        let row_bytes = hidden * 2;
        ensure!(
            token_ids.len() >= n_toks * 4 && y.len() >= n_toks * row_bytes,
            "embed_nvfp4 buffer too small"
        );

        self.pool.parallel_chunks_mut(
            &mut y[..n_toks * row_bytes],
            row_bytes,
            4,
            |lo_r, y_sub, scratch| {
                let tmp = scratch.f32_slice(hidden);
                let n_r = y_sub.len() / row_bytes;
                for rl in 0..n_r {
                    let tok = read_u32(token_ids, lo_r + rl) as usize;
                    let w_row = &w_u8[tok * half_h..(tok + 1) * half_h];
                    let s_row = &sc_u8[tok * n_blk..(tok + 1) * n_blk];
                    let y_row = &mut y_sub[rl * row_bytes..(rl + 1) * row_bytes];
                    let mut ss = 0.0_f32;
                    for b in 0..n_blk {
                        let sc = FP8_E4M3_LUT[usize::from(s_row[b])] * gs2;
                        for j in 0..8 {
                            let byte = w_row[b * 8 + j];
                            let v0 = E2M1_LUT[usize::from(byte & 0x0F)] * sc;
                            let v1 = E2M1_LUT[usize::from(byte >> 4)] * sc;
                            tmp[b * 16 + 2 * j] = v0;
                            tmp[b * 16 + 2 * j + 1] = v1;
                            ss += v0 * v0 + v1 * v1;
                        }
                    }
                    if apply_norm {
                        let inv = 1.0_f32 / (ss / (hidden as f32) + eps).sqrt();
                        for (c, &v) in tmp.iter().enumerate() {
                            write_bf16(y_row, c, v * inv);
                        }
                    } else {
                        for (c, &v) in tmp.iter().enumerate() {
                            write_bf16(y_row, c, v);
                        }
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_argmax_f32(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 2 && scalars.len() >= 2, "argmax_f32 ABI");
        let n_rows = scalars[0].as_usize();
        let vocab = scalars[1].as_usize();
        let (head, tail) = bufs.split_at_mut(1);
        let logits: &[u8] = head[0];
        let out_ids: &mut [u8] = tail[0];
        ensure!(
            logits.len() >= n_rows * vocab * 4 && out_ids.len() >= n_rows * 4,
            "argmax_f32 buffer too small"
        );

        self.pool
            .parallel_chunks_mut(&mut out_ids[..n_rows * 4], 4, 2, |lo_r, out_sub, _| {
                let count = out_sub.len() / 4;
                for rl in 0..count {
                    let r = lo_r + rl;
                    let row = &logits[r * vocab * 4..(r + 1) * vocab * 4];
                    let mut best_v = f32::NEG_INFINITY;
                    let mut best_i = 0u32;
                    for v in 0..vocab {
                        let x = read_f32(row, v);
                        if x > best_v || (x.to_bits() == best_v.to_bits() && (v as u32) < best_i) {
                            best_v = x;
                            best_i = v as u32;
                        }
                    }
                    write_u32(out_sub, rl, best_i);
                }
            });
        Ok(())
    }

    pub(super) fn k_quant_act_nvfp4(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 4 && scalars.len() >= 2, "quant_act_nvfp4 ABI");
        let m = scalars[0].as_usize();
        let k = scalars[1].as_usize();
        ensure!(k.is_multiple_of(16), "quant_act_nvfp4 k % 16 != 0");
        let half_k = k / 2;
        let n_blk = k / 16;

        let (b0, rest) = bufs.split_at_mut(1);
        let (b1, rest2) = rest.split_at_mut(1);
        let (b2, b3) = rest2.split_at_mut(1);
        let x: &[u8] = b0[0];
        let x_u8: &mut [u8] = b1[0];
        let x_sc: &mut [u8] = b2[0];
        let x_outer: &mut [u8] = b3[0];
        ensure!(
            x.len() >= m * k * 2
                && x_u8.len() >= m * half_k
                && x_sc.len() >= m * n_blk
                && x_outer.len() >= m * 4,
            "quant_act_nvfp4 buffer too small"
        );

        let eval_cand = |blk: &[f32; 16], sc: f32, inv: f32, outer: f32| -> (f32, [u8; 8]) {
            let mut err = 0.0_f32;
            let mut packed = [0u8; 8];
            let s_full = sc * outer;
            for i in 0..8 {
                let n0 = f32_to_e2m1(blk[2 * i] * inv);
                let n1 = f32_to_e2m1(blk[2 * i + 1] * inv);
                packed[i] = n0 | (n1 << 4);
                let d0 = E2M1_LUT[usize::from(n0)] * s_full - blk[2 * i];
                let d1 = E2M1_LUT[usize::from(n1)] * s_full - blk[2 * i + 1];
                err += d0 * d0 + d1 * d1;
            }
            (err, packed)
        };

        for r in 0..m {
            let xr = &x[r * k * 2..(r + 1) * k * 2];
            let mut row_amax = 0.0_f32;
            for c in 0..k {
                row_amax = row_amax.max(read_bf16(xr, c).abs());
            }
            let encoder = if row_amax > 0.0 {
                (1536.0_f32 / row_amax).min(f32::MAX)
            } else {
                f32::MAX
            };
            let decoder = 1.0_f32 / encoder;
            let outer = row_amax / 1536.0_f32;
            write_f32(x_outer, r, outer);
            let enc6 = encoder / 6.0_f32;
            let enc4 = encoder / 4.0_f32;

            for b in 0..n_blk {
                let mut blk = [0.0_f32; 16];
                let mut bmax = 0.0_f32;
                for (j, slot) in blk.iter_mut().enumerate() {
                    let v = read_bf16(xr, b * 16 + j);
                    *slot = v;
                    bmax = bmax.max(v.abs());
                }
                let sc6_bits = f32_to_fp8_e4m3((bmax * enc6).min(448.0));
                let sc4_bits = f32_to_fp8_e4m3((bmax * enc4).min(448.0));
                let sc6 = FP8_E4M3_LUT[usize::from(sc6_bits)];
                let sc4 = FP8_E4M3_LUT[usize::from(sc4_bits)];
                let inv6 = if sc6 * decoder > 0.0 {
                    (1.0_f32 / (sc6 * decoder)).min(f32::MAX)
                } else {
                    f32::MAX
                };
                let inv4 = if sc4 * decoder > 0.0 {
                    (1.0_f32 / (sc4 * decoder)).min(f32::MAX)
                } else {
                    f32::MAX
                };
                let (e6, p6) = eval_cand(&blk, sc6, inv6, outer);
                let (e4, p4) = eval_cand(&blk, sc4, inv4, outer);
                let use4 = e4 < e6;
                x_sc[r * n_blk + b] = if use4 { sc4_bits } else { sc6_bits };
                let dst = &mut x_u8[r * half_k + b * 8..r * half_k + (b + 1) * 8];
                dst.copy_from_slice(if use4 { &p4 } else { &p6 });
            }
        }
        Ok(())
    }

    pub(super) fn k_quant_act_fp8_e4m3(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 3 && scalars.len() >= 2,
            "quant_act_fp8_e4m3 ABI"
        );
        let m = scalars[0].as_usize();
        let k = scalars[1].as_usize();
        let (b0, rest) = bufs.split_at_mut(1);
        let (b1, b2) = rest.split_at_mut(1);
        let x: &[u8] = b0[0];
        let x_fp8: &mut [u8] = b1[0];
        let x_scale: &mut [u8] = b2[0];
        ensure!(
            x.len() >= m * k * 2 && x_fp8.len() >= m * k && x_scale.len() >= m * 4,
            "quant_act_fp8_e4m3 buffer too small"
        );

        self.pool.parallel_chunks_mut_2(
            &mut x_fp8[..m * k],
            k,
            &mut x_scale[..m * 4],
            4,
            2,
            |lo_r, fp8_sub, sc_sub, _| {
                let n_r = sc_sub.len() / 4;
                for rl in 0..n_r {
                    let r = lo_r + rl;
                    let xr = &x[r * k * 2..(r + 1) * k * 2];
                    let mut amax = 0.0_f32;
                    for c in 0..k {
                        amax = amax.max(read_bf16(xr, c).abs());
                    }
                    let scale = (amax / 240.0_f32).max(1e-12_f32);
                    write_f32(sc_sub, rl, scale);
                    let inv = 1.0_f32 / scale;
                    let out_row = &mut fp8_sub[rl * k..(rl + 1) * k];
                    for (c, slot) in out_row.iter_mut().enumerate() {
                        *slot = f32_to_fp8_e4m3(read_bf16(xr, c) * inv);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_mamba2_conv1d_silu(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        let _ = self;
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 6,
            "mamba2_conv1d_silu ABI"
        );
        let n_toks = scalars[0].as_usize();
        let channels = scalars[1].as_usize();
        let kernel_size = scalars[2].as_usize();
        let in_stride = scalars[3].as_usize();
        let in_offset = scalars[4].as_usize();
        let has_bias = scalars[5].as_u32() != 0;
        if n_toks == 0 || channels == 0 || kernel_size == 0 {
            return Ok(());
        }
        let state_len = kernel_size - 1;
        let (ins, rest) = bufs.split_at_mut(3);
        let (st_arr, out_arr) = rest.split_at_mut(1);
        let x_in: &[u8] = ins[0];
        let conv_w: &[u8] = ins[1];
        let conv_b: &[u8] = ins[2];
        let conv_state: &mut [u8] = st_arr[0];
        let out_y: &mut [u8] = out_arr[0];

        ensure!(
            conv_w.len() >= channels * kernel_size * 4
                && conv_state.len() >= channels * state_len * 4
                && out_y.len() >= n_toks * channels * 2,
            "mamba2_conv1d_silu buffer too small"
        );
        if has_bias {
            ensure!(
                conv_b.len() >= channels * 4,
                "mamba2_conv1d_silu conv_b too small"
            );
        }

        let mut st_row = vec![0.0_f32; state_len];
        for c in 0..channels {
            let bias = if has_bias { read_f32(conv_b, c) } else { 0.0 };
            let st_base = c * state_len;
            let w_base = c * kernel_size;
            for (k, st_v) in st_row.iter_mut().enumerate().take(state_len) {
                *st_v = read_f32(conv_state, st_base + k);
            }
            for t in 0..n_toks {
                let x_t = read_bf16(x_in, t * in_stride + in_offset + c);
                let mut acc = bias;
                for (k, &st_v) in st_row.iter().enumerate().take(state_len) {
                    acc = st_v.mul_add(read_f32(conv_w, w_base + k), acc);
                }
                acc = x_t.mul_add(read_f32(conv_w, w_base + state_len), acc);
                if state_len > 0 {
                    for k in 0..(state_len - 1) {
                        st_row[k] = st_row[k + 1];
                    }
                    st_row[state_len - 1] = x_t;
                }
                write_bf16(out_y, t * channels + c, silu_f32(acc));
            }
            for (k, &st_v) in st_row.iter().enumerate().take(state_len) {
                write_f32(conv_state, st_base + k, st_v);
            }
        }
        Ok(())
    }

    pub(super) fn k_mamba2_ssd_scan(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        let _ = self;
        ensure!(bufs.len() >= 7 && scalars.len() >= 9, "mamba2_ssd_scan ABI");
        let n_toks = scalars[0].as_usize();
        let n_heads = scalars[1].as_usize();
        let head_dim = scalars[2].as_usize();
        let d_state = scalars[3].as_usize();
        let n_groups = scalars[4].as_usize();
        let dt_stride = scalars[5].as_usize();
        let dt_offset = scalars[6].as_usize();
        let dt_lo = scalars[7].as_f32();
        let dt_hi = scalars[8].as_f32();
        if n_toks == 0 || n_heads == 0 || head_dim == 0 || d_state == 0 || n_groups == 0 {
            return Ok(());
        }
        ensure!(
            n_heads.is_multiple_of(n_groups),
            "mamba2_ssd_scan n_heads must be divisible by n_groups"
        );
        let heads_per_group = n_heads / n_groups;
        let d_inner = n_heads * head_dim;
        let ng_ds = n_groups * d_state;
        let x_bc_stride = d_inner + 2 * ng_ds;

        let (ins, rest) = bufs.split_at_mut(5);
        let (st_arr, out_arr) = rest.split_at_mut(1);
        let x_bc: &[u8] = ins[0];
        let dt_in: &[u8] = ins[1];
        let dt_bias: &[u8] = ins[2];
        let a_neg: &[u8] = ins[3];
        let d_skip: &[u8] = ins[4];
        let ssm_state: &mut [u8] = st_arr[0];
        let y_out: &mut [u8] = out_arr[0];

        ensure!(
            x_bc.len() >= n_toks * x_bc_stride * 2
                && dt_bias.len() >= n_heads * 4
                && a_neg.len() >= n_heads * 4
                && d_skip.len() >= n_heads * 4
                && ssm_state.len() >= n_heads * head_dim * d_state * 4
                && y_out.len() >= n_toks * d_inner * 2,
            "mamba2_ssd_scan buffer too small"
        );

        let mut b_buf = vec![0.0_f32; d_state];
        let mut c_buf = vec![0.0_f32; d_state];
        for h in 0..n_heads {
            let g = h / heads_per_group;
            let bias_h = read_f32(dt_bias, h);
            let aneg_h = read_f32(a_neg, h);
            let dskip_h = read_f32(d_skip, h);
            for t in 0..n_toks {
                let raw = read_bf16(dt_in, t * dt_stride + dt_offset + h) + bias_h;
                let sp = if raw > 20.0 {
                    raw
                } else if raw < -20.0 {
                    raw.exp()
                } else {
                    (1.0_f32 + raw.exp()).ln()
                };
                let dt = sp.clamp(dt_lo, dt_hi);
                let da = (dt * aneg_h).exp();
                let xbc_row = t * x_bc_stride;
                let b_base = xbc_row + d_inner + g * d_state;
                let c_base = b_base + ng_ds;
                for s in 0..d_state {
                    b_buf[s] = read_bf16(x_bc, b_base + s);
                    c_buf[s] = read_bf16(x_bc, c_base + s);
                }
                for p in 0..head_dim {
                    let x_val = read_bf16(x_bc, xbc_row + h * head_dim + p);
                    let dtx = dt * x_val;
                    let st_base = (h * head_dim + p) * d_state;
                    let mut acc = 0.0_f32;
                    for s in 0..d_state {
                        let old_s = read_f32(ssm_state, st_base + s);
                        let ns = old_s.mul_add(da, dtx * b_buf[s]);
                        write_f32(ssm_state, st_base + s, ns);
                        acc = ns.mul_add(c_buf[s], acc);
                    }
                    write_bf16(
                        y_out,
                        t * d_inner + h * head_dim + p,
                        dskip_h.mul_add(x_val, acc),
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_mamba_rmsnorm_gated_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 6,
            "mamba_rmsnorm_gated_bf16 ABI"
        );
        let n_toks = scalars[0].as_usize();
        let n_groups = scalars[1].as_usize();
        let group_size = scalars[2].as_usize();
        let gate_stride = scalars[3].as_usize();
        let gate_offset = scalars[4].as_usize();
        let eps = scalars[5].as_f32();
        if n_toks == 0 || n_groups == 0 || group_size == 0 {
            return Ok(());
        }
        let d_inner = n_groups * group_size;
        let grp_bytes = group_size * 2;
        let total_groups = n_toks * n_groups;

        let (ins, outs) = bufs.split_at_mut(3);
        let y: &[u8] = ins[0];
        let z_in: &[u8] = ins[1];
        let w: &[u8] = ins[2];
        let out_y: &mut [u8] = outs[0];
        ensure!(
            y.len() >= n_toks * d_inner * 2
                && w.len() >= d_inner * 4
                && out_y.len() >= n_toks * d_inner * 2,
            "mamba_rmsnorm_gated_bf16 buffer too small"
        );

        self.pool.parallel_chunks_mut(
            &mut out_y[..total_groups * grp_bytes],
            grp_bytes,
            2,
            |lo_gt, out_sub, scratch| {
                let g_buf = scratch.f32_slice(group_size);
                let count = out_sub.len() / grp_bytes;
                for i_gt in 0..count {
                    let gt = lo_gt + i_gt;
                    let t = gt / n_groups;
                    let g = gt % n_groups;
                    let y_base = t * d_inner + g * group_size;
                    let z_base = t * gate_stride + gate_offset + g * group_size;
                    let w_base = g * group_size;
                    let mut ss = 0.0_f32;
                    for (i, g_slot) in g_buf.iter_mut().enumerate().take(group_size) {
                        let gv = read_bf16(y, y_base + i) * silu_f32(read_bf16(z_in, z_base + i));
                        *g_slot = gv;
                        ss = gv.mul_add(gv, ss);
                    }
                    let inv_rms = 1.0_f32 / (ss / (group_size as f32) + eps).sqrt();
                    let dst = &mut out_sub[i_gt * grp_bytes..(i_gt + 1) * grp_bytes];
                    for (i, &gv) in g_buf.iter().enumerate().take(group_size) {
                        write_bf16(dst, i, gv * inv_rms * read_f32(w, w_base + i));
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_layernorm_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 4 && scalars.len() >= 4, "layernorm_bf16 ABI");
        let eps = scalars[0].as_f32();
        let dim = scalars[1].as_usize();
        let rows = scalars[2].as_usize();
        let has_bias = scalars[3].as_u32() != 0;
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(3);
        let x: &[u8] = ins[0];
        let gamma: &[u8] = ins[1];
        let beta: &[u8] = ins[2];
        let y: &mut [u8] = outs[0];
        ensure!(
            x.len() >= rows * dim * 2
                && gamma.len() >= dim * 2
                && (!has_bias || beta.len() >= dim * 2)
                && y.len() >= rows * dim * 2,
            "layernorm_bf16 buffer too small"
        );
        let row_bytes = dim * 2;
        self.pool.parallel_chunks_mut(
            &mut y[..rows * row_bytes],
            row_bytes,
            2,
            |lo_r, y_sub, _scratch| {
                let count = y_sub.len() / row_bytes;
                for ir in 0..count {
                    let r = lo_r + ir;
                    let base = r * dim;
                    let mut sum = 0.0_f32;
                    for c in 0..dim {
                        sum += read_bf16(x, base + c);
                    }
                    let mean = sum / (dim as f32);
                    let mut ss = 0.0_f32;
                    for c in 0..dim {
                        let d = read_bf16(x, base + c) - mean;
                        ss = d.mul_add(d, ss);
                    }
                    let inv_std = 1.0_f32 / (ss / (dim as f32) + eps).sqrt();
                    let dst = &mut y_sub[ir * row_bytes..(ir + 1) * row_bytes];
                    for c in 0..dim {
                        let mut val =
                            (read_bf16(x, base + c) - mean) * inv_std * read_bf16(gamma, c);
                        if has_bias {
                            val += read_bf16(beta, c);
                        }
                        write_bf16(dst, c, val);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_add_bias_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 3 && scalars.len() >= 2, "add_bias_bf16 ABI");
        let dim = scalars[0].as_usize();
        let rows = scalars[1].as_usize();
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(2);
        let x: &[u8] = ins[0];
        let bias: &[u8] = ins[1];
        let y: &mut [u8] = outs[0];
        ensure!(
            x.len() >= rows * dim * 2 && bias.len() >= dim * 2 && y.len() >= rows * dim * 2,
            "add_bias_bf16 buffer too small"
        );
        let row_bytes = dim * 2;
        self.pool.parallel_chunks_mut(
            &mut y[..rows * row_bytes],
            row_bytes,
            2,
            |lo_r, y_sub, _scratch| {
                let count = y_sub.len() / row_bytes;
                for ir in 0..count {
                    let r = lo_r + ir;
                    let base = r * dim;
                    let dst = &mut y_sub[ir * row_bytes..(ir + 1) * row_bytes];
                    for c in 0..dim {
                        write_bf16(dst, c, read_bf16(x, base + c) + read_bf16(bias, c));
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_clipped_swiglu_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 3 && scalars.len() >= 4,
            "clipped_swiglu_bf16 ABI"
        );
        let n_elems = scalars[0].as_usize();
        let alpha = scalars[1].as_f32();
        let limit = scalars[2].as_f32();
        let up_offset = scalars[3].as_f32();
        let (ins, outs) = bufs.split_at_mut(2);
        let gate: &[u8] = ins[0];
        let up: &[u8] = ins[1];
        let y: &mut [u8] = outs[0];
        ensure!(
            gate.len() >= n_elems * 2 && up.len() >= n_elems * 2 && y.len() >= n_elems * 2,
            "clipped_swiglu_bf16 buffer too small"
        );
        for i in 0..n_elems {
            let g = read_bf16(gate, i).clamp(-limit, limit);
            let u = read_bf16(up, i).clamp(-limit, limit);
            let sig = 1.0_f32 / (1.0_f32 + (-alpha * g).exp());
            write_bf16(y, i, g * sig * (u + up_offset));
        }
        Ok(())
    }

    pub(super) fn k_situ_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 2 && scalars.len() >= 3, "situ_bf16 ABI");
        let n_elems = scalars[0].as_usize();
        let beta = scalars[1].as_f32();
        let linear_beta = scalars[2].as_f32();
        let (ins, outs) = bufs.split_at_mut(1);
        let x: &[u8] = ins[0];
        let y: &mut [u8] = outs[0];
        ensure!(
            x.len() >= n_elems * 2 && y.len() >= n_elems * 2,
            "situ_bf16 buffer too small"
        );
        for i in 0..n_elems {
            let xv = read_bf16(x, i);
            let sig = 1.0_f32 / (1.0_f32 + (-beta * xv).exp());
            write_bf16(y, i, xv.mul_add(sig, linear_beta * xv));
        }
        Ok(())
    }

    pub(super) fn k_attn_res_mix_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 5,
            "attn_res_mix_bf16 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let num_states = scalars[1].as_usize();
        let dim = scalars[2].as_usize();
        let eps = scalars[3].as_f32();
        let has_norm_w = scalars[4].as_u32() != 0;
        if n_tokens == 0 || num_states == 0 || dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(3);
        let states: &[u8] = ins[0];
        let q: &[u8] = ins[1];
        let norm_w: &[u8] = ins[2];
        let out: &mut [u8] = outs[0];
        ensure!(
            states.len() >= n_tokens * num_states * dim * 2
                && q.len() >= dim * 2
                && (!has_norm_w || norm_w.len() >= dim * 2)
                && out.len() >= n_tokens * dim * 2,
            "attn_res_mix_bf16 buffer too small"
        );
        let mut logits = vec![0.0_f32; num_states];
        let mut weights = vec![0.0_f32; num_states];
        for tok in 0..n_tokens {
            for (k, l_slot) in logits.iter_mut().enumerate().take(num_states) {
                let st_base = (tok * num_states + k) * dim;
                let mut ss = 0.0_f32;
                let mut dot = 0.0_f32;
                for h in 0..dim {
                    let sv = read_bf16(states, st_base + h);
                    let nw = if has_norm_w {
                        read_bf16(norm_w, h)
                    } else {
                        1.0_f32
                    };
                    ss = sv.mul_add(sv, ss);
                    dot = (sv * nw).mul_add(read_bf16(q, h), dot);
                }
                let inv_rms = 1.0_f32 / (ss / (dim as f32) + eps).sqrt();
                *l_slot = dot * inv_rms;
            }
            let m_max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut w_sum = 0.0_f32;
            for k in 0..num_states {
                let ex = (logits[k] - m_max).exp();
                weights[k] = ex;
                w_sum += ex;
            }
            let inv_w = 1.0_f32 / (w_sum + 1e-20_f32);
            for w_slot in &mut weights {
                *w_slot *= inv_w;
            }
            for h in 0..dim {
                let mut acc = 0.0_f32;
                for (k, &wk) in weights.iter().enumerate().take(num_states) {
                    let sv = read_bf16(states, (tok * num_states + k) * dim + h);
                    acc = wk.mul_add(sv, acc);
                }
                write_bf16(out, tok * dim + h, acc);
            }
        }
        Ok(())
    }

    pub(super) fn k_mhc_mix_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 5 && scalars.len() >= 3, "mhc_mix_bf16 ABI");
        let n_tokens = scalars[0].as_usize();
        let num_streams = scalars[1].as_usize();
        let dim = scalars[2].as_usize();
        if n_tokens == 0 || num_streams == 0 || dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(4);
        let streams_in: &[u8] = ins[0];
        let branch: &[u8] = ins[1];
        let h_res: &[u8] = ins[2];
        let h_post: &[u8] = ins[3];
        let streams_out: &mut [u8] = outs[0];
        ensure!(
            streams_in.len() >= n_tokens * num_streams * dim * 2
                && branch.len() >= n_tokens * dim * 2
                && h_res.len() >= num_streams * num_streams * 4
                && h_post.len() >= num_streams * 4
                && streams_out.len() >= n_tokens * num_streams * dim * 2,
            "mhc_mix_bf16 buffer too small"
        );
        for tok in 0..n_tokens {
            for s_out in 0..num_streams {
                let hp = read_f32(h_post, s_out);
                let out_base = (tok * num_streams + s_out) * dim;
                for h in 0..dim {
                    let mut acc = hp * read_bf16(branch, tok * dim + h);
                    for s_in in 0..num_streams {
                        let coeff = read_f32(h_res, s_out * num_streams + s_in);
                        let sv = read_bf16(streams_in, (tok * num_streams + s_in) * dim + h);
                        acc = coeff.mul_add(sv, acc);
                    }
                    write_bf16(streams_out, out_base + h, acc);
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_conv1d_short_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 5,
            "conv1d_short_bf16 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let channels = scalars[1].as_usize();
        let k_size = scalars[2].as_usize();
        let has_bias = scalars[3].as_u32() != 0;
        let apply_silu = scalars[4].as_u32() != 0;
        if n_tokens == 0 || channels == 0 || k_size == 0 {
            return Ok(());
        }
        let state_len = k_size - 1;
        let (ins, rest) = bufs.split_at_mut(3);
        let x: &[u8] = ins[0];
        let conv_w: &[u8] = ins[1];
        let conv_b: &[u8] = ins[2];
        let (st_s, y_s) = rest.split_at_mut(1);
        let conv_state: &mut [u8] = st_s[0];
        let y: &mut [u8] = y_s[0];
        ensure!(
            x.len() >= n_tokens * channels * 2
                && conv_w.len() >= channels * k_size * 4
                && (!has_bias || conv_b.len() >= channels * 4)
                && conv_state.len() >= channels * state_len * 4
                && y.len() >= n_tokens * channels * 2,
            "conv1d_short_bf16 buffer too small"
        );
        for c in 0..channels {
            let bias = if has_bias {
                read_f32(conv_b, c)
            } else {
                0.0_f32
            };
            let st_base = c * state_len;
            let w_base = c * k_size;
            for t in 0..n_tokens {
                let io_idx = t * channels + c;
                let xt = read_bf16(x, io_idx);
                let mut acc = bias;
                for k in 0..state_len {
                    acc = read_f32(conv_state, st_base + k)
                        .mul_add(read_f32(conv_w, w_base + k), acc);
                }
                acc = xt.mul_add(read_f32(conv_w, w_base + state_len), acc);
                if state_len > 0 {
                    for k in 0..(state_len - 1) {
                        let nxt = read_f32(conv_state, st_base + k + 1);
                        write_f32(conv_state, st_base + k, nxt);
                    }
                    write_f32(conv_state, st_base + state_len - 1, xt);
                }
                let out_val = if apply_silu { silu_f32(acc) } else { acc };
                write_bf16(y, io_idx, out_val);
            }
        }
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Standard Gated Delta-Rule tensor notation (q, k, v, y, g, h, t, d, j)."
    )]
    pub(super) fn k_delta_rule_step_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 5,
            "delta_rule_step_bf16 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let n_heads = scalars[1].as_usize();
        let k_dim = scalars[2].as_usize();
        let v_dim = scalars[3].as_usize();
        let vector_decay = scalars[4].as_u32() != 0;
        if n_tokens == 0 || n_heads == 0 || k_dim == 0 || v_dim == 0 {
            return Ok(());
        }
        let (ins, rest) = bufs.split_at_mut(5);
        let q: &[u8] = ins[0];
        let k: &[u8] = ins[1];
        let v: &[u8] = ins[2];
        let decay: &[u8] = ins[3];
        let beta: &[u8] = ins[4];
        let (st_s, y_s) = rest.split_at_mut(1);
        let state: &mut [u8] = st_s[0];
        let y: &mut [u8] = y_s[0];
        let decay_elems = if vector_decay {
            n_tokens * n_heads * k_dim
        } else {
            n_tokens * n_heads
        };
        ensure!(
            q.len() >= n_tokens * n_heads * k_dim * 2
                && k.len() >= n_tokens * n_heads * k_dim * 2
                && v.len() >= n_tokens * n_heads * v_dim * 2
                && decay.len() >= decay_elems * 4
                && beta.len() >= n_tokens * n_heads * 4
                && state.len() >= n_heads * k_dim * v_dim * 4
                && y.len() >= n_tokens * n_heads * v_dim * 2,
            "delta_rule_step_bf16 buffer too small"
        );
        for h in 0..n_heads {
            let h_base = h * k_dim * v_dim;
            for t in 0..n_tokens {
                let th = t * n_heads + h;
                let qk_base = th * k_dim;
                let v_base = th * v_dim;
                let beta_t = read_f32(beta, th);
                for j in 0..v_dim {
                    let mut v_pred = 0.0_f32;
                    for d in 0..k_dim {
                        let s_idx = h_base + d * v_dim + j;
                        let g = if vector_decay {
                            read_f32(decay, qk_base + d)
                        } else {
                            read_f32(decay, th)
                        };
                        let s_dec = read_f32(state, s_idx) * g;
                        write_f32(state, s_idx, s_dec);
                        v_pred = s_dec.mul_add(read_bf16(k, qk_base + d), v_pred);
                    }
                    let delta = beta_t * (read_bf16(v, v_base + j) - v_pred);
                    let mut y_acc = 0.0_f32;
                    for d in 0..k_dim {
                        let s_idx = h_base + d * v_dim + j;
                        let s_new =
                            read_bf16(k, qk_base + d).mul_add(delta, read_f32(state, s_idx));
                        write_f32(state, s_idx, s_new);
                        y_acc = s_new.mul_add(read_bf16(q, qk_base + d), y_acc);
                    }
                    write_bf16(y, v_base + j, y_acc);
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Encodes per-token mHC pre/post sigmoid and doubly-stochastic Sinkhorn iterations."
    )]
    pub(super) fn k_mhc_sinkhorn_f32(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 4,
            "mhc_sinkhorn_f32 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let num_streams = scalars[1].as_usize();
        let sinkhorn_iters = scalars[2].as_usize();
        let eps = scalars[3].as_f32();
        if n_tokens == 0 || num_streams == 0 {
            return Ok(());
        }
        let s = num_streams;
        let ss = s * s;
        let stride = (2 + s) * s;
        let (ins, outs) = bufs.split_at_mut(3);
        let mixes: &[u8] = ins[0];
        let scale: &[u8] = ins[1];
        let base: &[u8] = ins[2];
        let (pre_b, rest) = outs.split_at_mut(1);
        let (post_b, comb_b) = rest.split_at_mut(1);
        let pre = &mut pre_b[0];
        let post = &mut post_b[0];
        let comb = &mut comb_b[0];
        ensure!(
            mixes.len() >= n_tokens * stride * 4
                && scale.len() >= 12
                && base.len() >= stride * 4
                && pre.len() >= n_tokens * s * 4
                && post.len() >= n_tokens * s * 4
                && comb.len() >= n_tokens * ss * 4,
            "mhc_sinkhorn_f32 buffer too small"
        );
        let sc0 = read_f32(scale, 0);
        let sc1 = read_f32(scale, 1);
        let sc2 = read_f32(scale, 2);
        let sigmoid = |x: f32| 1.0_f32 / (1.0_f32 + (-x).exp());
        let mut mat = vec![0.0_f32; ss];
        for t in 0..n_tokens {
            let mb = t * stride;
            for j in 0..s {
                let p_in = read_f32(mixes, mb + j).mul_add(sc0, read_f32(base, j));
                write_f32(pre, t * s + j, sigmoid(p_in) + eps);
                let q_in = read_f32(mixes, mb + s + j).mul_add(sc1, read_f32(base, s + j));
                write_f32(post, t * s + j, 2.0_f32 * sigmoid(q_in));
            }
            for (idx, m_slot) in mat.iter_mut().enumerate().take(ss) {
                *m_slot =
                    read_f32(mixes, mb + 2 * s + idx).mul_add(sc2, read_f32(base, 2 * s + idx));
            }
            if sinkhorn_iters > 0 {
                for j in 0..s {
                    let mut rmax = mat[j * s];
                    for k in 1..s {
                        rmax = rmax.max(mat[j * s + k]);
                    }
                    let mut rsum = 0.0_f32;
                    for k in 0..s {
                        let ev = (mat[j * s + k] - rmax).exp();
                        mat[j * s + k] = ev;
                        rsum += ev;
                    }
                    let inv_r = 1.0_f32 / rsum;
                    for k in 0..s {
                        mat[j * s + k] = mat[j * s + k].mul_add(inv_r, eps);
                    }
                }
                for k in 0..s {
                    let mut csum = 0.0_f32;
                    for j in 0..s {
                        csum += mat[j * s + k];
                    }
                    let inv_c = 1.0_f32 / (csum + eps);
                    for j in 0..s {
                        mat[j * s + k] *= inv_c;
                    }
                }
                for _ in 1..sinkhorn_iters {
                    for j in 0..s {
                        let mut rsum = 0.0_f32;
                        for k in 0..s {
                            rsum += mat[j * s + k];
                        }
                        let inv_r = 1.0_f32 / (rsum + eps);
                        for k in 0..s {
                            mat[j * s + k] *= inv_r;
                        }
                    }
                    for k in 0..s {
                        let mut csum = 0.0_f32;
                        for j in 0..s {
                            csum += mat[j * s + k];
                        }
                        let inv_c = 1.0_f32 / (csum + eps);
                        for j in 0..s {
                            mat[j * s + k] *= inv_c;
                        }
                    }
                }
            }
            for (idx, &v) in mat.iter().enumerate().take(ss) {
                write_f32(comb, t * ss + idx, v);
            }
        }
        Ok(())
    }

    pub(super) fn k_mhc_pre_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 3 && scalars.len() >= 3, "mhc_pre_bf16 ABI");
        let n_tokens = scalars[0].as_usize();
        let num_streams = scalars[1].as_usize();
        let dim = scalars[2].as_usize();
        if n_tokens == 0 || num_streams == 0 || dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(2);
        let x: &[u8] = ins[0];
        let pre: &[u8] = ins[1];
        let y: &mut [u8] = outs[0];
        ensure!(
            x.len() >= n_tokens * num_streams * dim * 2
                && pre.len() >= n_tokens * num_streams * 4
                && y.len() >= n_tokens * dim * 2,
            "mhc_pre_bf16 buffer too small"
        );
        for t in 0..n_tokens {
            for d in 0..dim {
                let mut acc = 0.0_f32;
                for j in 0..num_streams {
                    acc = read_f32(pre, t * num_streams + j)
                        .mul_add(read_bf16(x, (t * num_streams + j) * dim + d), acc);
                }
                write_bf16(y, t * dim + d, acc);
            }
        }
        Ok(())
    }

    pub(super) fn k_mhc_post_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 5 && scalars.len() >= 3, "mhc_post_bf16 ABI");
        let n_tokens = scalars[0].as_usize();
        let num_streams = scalars[1].as_usize();
        let dim = scalars[2].as_usize();
        if n_tokens == 0 || num_streams == 0 || dim == 0 {
            return Ok(());
        }
        let s = num_streams;
        let (ins, outs) = bufs.split_at_mut(4);
        let residual: &[u8] = ins[0];
        let branch: &[u8] = ins[1];
        let post: &[u8] = ins[2];
        let comb: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];
        ensure!(
            residual.len() >= n_tokens * s * dim * 2
                && branch.len() >= n_tokens * dim * 2
                && post.len() >= n_tokens * s * 4
                && comb.len() >= n_tokens * s * s * 4
                && out.len() >= n_tokens * s * dim * 2,
            "mhc_post_bf16 buffer too small"
        );
        for t in 0..n_tokens {
            for k in 0..s {
                let pk = read_f32(post, t * s + k);
                for d in 0..dim {
                    let mut acc = pk * read_bf16(branch, t * dim + d);
                    for j in 0..s {
                        let c_jk = read_f32(comb, (t * s + j) * s + k);
                        acc = c_jk.mul_add(read_bf16(residual, (t * s + j) * dim + d), acc);
                    }
                    write_bf16(out, (t * s + k) * dim + d, acc);
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::similar_names,
        reason = "Matches the math notation (sum_h2 / sum_k2) of gated_stream_inject."
    )]
    pub(super) fn k_gated_stream_inject_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 5,
            "gated_stream_inject_bf16 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let num_streams = scalars[1].as_usize();
        let dim = scalars[2].as_usize();
        let eps = scalars[3].as_f32();
        let clamp_min = scalars[4].as_f32();
        if n_tokens == 0 || num_streams == 0 || dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(4);
        let h: &[u8] = ins[0];
        let key: &[u8] = ins[1];
        let value: &[u8] = ins[2];
        let qk_weight: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];
        ensure!(
            h.len() >= n_tokens * num_streams * dim * 2
                && key.len() >= n_tokens * num_streams * dim * 2
                && value.len() >= n_tokens * dim * 2
                && qk_weight.len() >= num_streams * dim * 2
                && out.len() >= n_tokens * num_streams * dim * 2,
            "gated_stream_inject_bf16 buffer too small"
        );
        let dim_f = dim as f32;
        let inv_d = 1.0_f32 / dim_f;
        let inv_sqrt_d = 1.0_f32 / dim_f.sqrt();
        for t in 0..n_tokens {
            for s in 0..num_streams {
                let base = (t * num_streams + s) * dim;
                let mut sum_h2 = 0.0_f32;
                let mut sum_k2 = 0.0_f32;
                let mut sum_dot = 0.0_f32;
                for d in 0..dim {
                    let hv = read_bf16(h, base + d);
                    let kv = read_bf16(key, base + d);
                    let wv = read_bf16(qk_weight, s * dim + d);
                    sum_h2 = hv.mul_add(hv, sum_h2);
                    sum_k2 = kv.mul_add(kv, sum_k2);
                    sum_dot = (hv * wv).mul_add(kv, sum_dot);
                }
                let rstd_h = 1.0_f32 / sum_h2.mul_add(inv_d, eps).sqrt();
                let rstd_k = 1.0_f32 / sum_k2.mul_add(inv_d, eps).sqrt();
                let dot = sum_dot * (rstd_h * rstd_k) * inv_sqrt_d;
                let mag = dot.abs().max(clamp_min).sqrt();
                let signed_mag = if dot < 0.0_f32 { -mag } else { mag };
                let gate = 1.0_f32 / (1.0_f32 + (-signed_mag).exp());
                for d in 0..dim {
                    let hv = read_bf16(h, base + d);
                    let vv = read_bf16(value, t * dim + d);
                    write_bf16(out, base + d, gate.mul_add(vv, hv));
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Matches the rotation notation (x, a, b, c, s) of interleaved RoPE."
    )]
    pub(super) fn k_rope_interleaved_partial_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 6,
            "rope_interleaved_partial_bf16 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let n_heads = scalars[1].as_usize();
        let head_dim = scalars[2].as_usize();
        let rope_offset = scalars[3].as_usize();
        let rope_dim = scalars[4].as_usize();
        let inverse = scalars[5].as_u32() != 0;
        if n_tokens == 0 || n_heads == 0 || rope_dim == 0 {
            return Ok(());
        }
        let half_rope = rope_dim / 2;
        let (x_slice, rest) = bufs.split_at_mut(1);
        let x: &mut [u8] = x_slice[0];
        let cos_table: &[u8] = rest[0];
        let sin_table: &[u8] = rest[1];
        let pos_ids: &[u8] = rest[2];
        ensure!(
            x.len() >= n_tokens * n_heads * head_dim * 2
                && pos_ids.len() >= n_tokens * 4
                && rope_offset + rope_dim <= head_dim,
            "rope_interleaved_partial_bf16 buffer too small"
        );
        for t in 0..n_tokens {
            let pos = read_u32(pos_ids, t) as usize;
            let tbl_base = pos * half_rope;
            ensure!(
                cos_table.len() >= (tbl_base + half_rope) * 4
                    && sin_table.len() >= (tbl_base + half_rope) * 4,
                "rope_interleaved_partial_bf16 cos/sin table out of bounds"
            );
            for h in 0..n_heads {
                let base = (t * n_heads + h) * head_dim + rope_offset;
                for i in 0..half_rope {
                    let c = read_f32(cos_table, tbl_base + i);
                    let s_raw = read_f32(sin_table, tbl_base + i);
                    let s = if inverse { -s_raw } else { s_raw };
                    let a = read_bf16(x, base + 2 * i);
                    let b = read_bf16(x, base + 2 * i + 1);
                    write_bf16(x, base + 2 * i, a * c - b * s);
                    write_bf16(x, base + 2 * i + 1, a.mul_add(s, b * c));
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_topk_f32_i32(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 2 && scalars.len() >= 5, "topk_f32_i32 ABI");
        let n_rows = scalars[0].as_usize();
        let len = scalars[1].as_usize();
        let score_stride = scalars[2].as_usize();
        let top_k = scalars[3].as_usize();
        let index_offset = scalars[4].as_u32().cast_signed();
        if n_rows == 0 || top_k == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(1);
        let scores: &[u8] = ins[0];
        let topk_out: &mut [u8] = outs[0];
        for r in 0..n_rows {
            let mut valid: Vec<(f32, usize)> = Vec::with_capacity(len);
            for i in 0..len {
                let v = read_f32(scores, r * score_stride + i);
                if v.is_finite() {
                    let vn = if v == 0.0_f32 { 0.0_f32 } else { v };
                    valid.push((vn, i));
                }
            }
            valid.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let take = valid.len().min(top_k);
            let mut chosen: Vec<i32> = valid[..take]
                .iter()
                .map(|&(_, idx)| {
                    i32::try_from(idx)
                        .unwrap_or(i32::MAX)
                        .wrapping_add(index_offset)
                })
                .collect();
            chosen.sort_unstable();
            for j in 0..top_k {
                let out_v = if j < chosen.len() { chosen[j] } else { -1 };
                write_i32(topk_out, r * top_k + j, out_v);
            }
        }
        Ok(())
    }
}
