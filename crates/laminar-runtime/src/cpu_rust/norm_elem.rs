//! Mamba-2 SSM and top-k CPU kernels (all BlockIr-backed norm/elementwise/frontier ops run via `eval_block_ir`).

use anyhow::ensure;

use super::{
    RUST_CPU_CANONICAL_KERNELS, RustCpuRuntime, RustCpuScalar, read_bf16, read_f32, silu_f32,
    write_bf16, write_f32, write_i32,
};

impl RustCpuRuntime {
    /// Returns the list of all 47 supported canonical kernel symbols.
    #[must_use]
    pub const fn supported_kernels() -> &'static [&'static str] {
        RUST_CPU_CANONICAL_KERNELS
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
