//! NVFP4 W4A16, FP8, INT8, and dense BF16 GEMV/GEMM/LM-head CPU kernels.

use anyhow::ensure;

use super::{
    FP8_E4M3_LUT, RustCpuRuntime, RustCpuScalar, UE8M0_LUT, decode_bf16_row_to_f32, dot_bf16_f32,
    dot_f32_nvfp4_row, read_bf16, read_f32, silu_f32, write_bf16, write_f32,
};

impl RustCpuRuntime {
    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "Standard matrix notation (x, y, m, n, k) matching GEMM ABI."
    )]
    pub(super) fn gemm_nvfp4_single_impl(
        &self,
        x: &[u8],
        w_u8: &[u8],
        sc_u8: &[u8],
        y: &mut [u8],
        m: usize,
        n: usize,
        k: usize,
        gs2: f32,
    ) -> anyhow::Result<()> {
        ensure!(k.is_multiple_of(16), "NVFP4 k must be multiple of 16");
        let half_k = k / 2;
        let n_blk = k / 16;
        ensure!(
            x.len() >= m * k * 2
                && w_u8.len() >= n * half_k
                && sc_u8.len() >= n * n_blk
                && y.len() >= m * n * 2,
            "gemm_nvfp4 buffer too small"
        );

        if m == 1 {
            // Decode GEMV: parallelize across N output columns!
            let mut x_f32 = vec![0.0_f32; k];
            decode_bf16_row_to_f32(&x[..k * 2], &mut x_f32);
            self.pool
                .parallel_chunks_mut(&mut y[..n * 2], 2, 16, |lo_n, y_sub, _| {
                    let count = y_sub.len() / 2;
                    for i in 0..count {
                        let col = lo_n + i;
                        let dot = dot_f32_nvfp4_row(
                            &x_f32,
                            &w_u8[col * half_k..(col + 1) * half_k],
                            &sc_u8[col * n_blk..(col + 1) * n_blk],
                        );
                        write_bf16(y_sub, i, dot * gs2);
                    }
                });
        } else {
            // Batched / Prefill GEMM: parallelize across M rows with per-worker ScratchArena.
            let row_y_bytes = n * 2;
            self.pool.parallel_chunks_mut(
                &mut y[..m * row_y_bytes],
                row_y_bytes,
                2,
                |lo_m, y_sub, scratch| {
                    let x_row_f32 = scratch.f32_slice(k);
                    let n_rows = y_sub.len() / row_y_bytes;
                    for ml in 0..n_rows {
                        let r = lo_m + ml;
                        decode_bf16_row_to_f32(&x[r * k * 2..(r + 1) * k * 2], x_row_f32);
                        let y_row = &mut y_sub[ml * row_y_bytes..(ml + 1) * row_y_bytes];
                        for col in 0..n {
                            let dot = dot_f32_nvfp4_row(
                                x_row_f32,
                                &w_u8[col * half_k..(col + 1) * half_k],
                                &sc_u8[col * n_blk..(col + 1) * n_blk],
                            );
                            write_bf16(y_row, col, dot * gs2);
                        }
                    }
                },
            );
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::similar_names,
        reason = "Fused 4-way Q/K/V/Gate projection helper (y_q, y_k, y_v, y_g)."
    )]
    pub(super) fn gemm_nvfp4_qkvg_impl(
        &self,
        bufs: &mut [&mut [u8]],
        m: usize,
        n_q: usize,
        n_kv: usize,
        k: usize,
        gs2_q: f32,
        gs2_k: f32,
        gs2_v: f32,
        gs2_g: f32,
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 13, "gemm_nvfp4_qkvg needs 13 buffers");
        let (ins, outs) = bufs.split_at_mut(9);
        let x: &[u8] = ins[0];
        let (y_q_s, rest1) = outs.split_at_mut(1);
        let (y_k_s, rest2) = rest1.split_at_mut(1);
        let (y_v_s, y_g_s) = rest2.split_at_mut(1);
        self.gemm_nvfp4_single_impl(x, ins[1], ins[2], y_q_s[0], m, n_q, k, gs2_q)?;
        self.gemm_nvfp4_single_impl(x, ins[3], ins[4], y_k_s[0], m, n_kv, k, gs2_k)?;
        self.gemm_nvfp4_single_impl(x, ins[5], ins[6], y_v_s[0], m, n_kv, k, gs2_v)?;
        self.gemm_nvfp4_single_impl(x, ins[7], ins[8], y_g_s[0], m, n_q, k, gs2_g)?;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "Fused Gate+Up+SwiGLU NVFP4 projection helper using standard matrix notation."
    )]
    pub(super) fn gemm_nvfp4_gate_up_swiglu_impl(
        &self,
        x: &[u8],
        w_gate: &[u8],
        sc_gate: &[u8],
        w_up: &[u8],
        sc_up: &[u8],
        y: &mut [u8],
        m: usize,
        n: usize,
        k: usize,
        gs2_gate: f32,
        gs2_up: f32,
    ) -> anyhow::Result<()> {
        ensure!(k.is_multiple_of(16), "NVFP4 k must be multiple of 16");
        let half_k = k / 2;
        let n_blk = k / 16;
        ensure!(
            x.len() >= m * k * 2
                && w_gate.len() >= n * half_k
                && sc_gate.len() >= n * n_blk
                && w_up.len() >= n * half_k
                && sc_up.len() >= n * n_blk
                && y.len() >= m * n * 2,
            "gemm_nvfp4_gate_up_swiglu buffer too small"
        );

        if m == 1 {
            let mut x_f32 = vec![0.0_f32; k];
            decode_bf16_row_to_f32(&x[..k * 2], &mut x_f32);
            self.pool
                .parallel_chunks_mut(&mut y[..n * 2], 2, 16, |lo_n, y_sub, _| {
                    let count = y_sub.len() / 2;
                    for i in 0..count {
                        let col = lo_n + i;
                        let g = dot_f32_nvfp4_row(
                            &x_f32,
                            &w_gate[col * half_k..(col + 1) * half_k],
                            &sc_gate[col * n_blk..(col + 1) * n_blk],
                        ) * gs2_gate;
                        let u = dot_f32_nvfp4_row(
                            &x_f32,
                            &w_up[col * half_k..(col + 1) * half_k],
                            &sc_up[col * n_blk..(col + 1) * n_blk],
                        ) * gs2_up;
                        write_bf16(y_sub, i, silu_f32(g) * u);
                    }
                });
        } else {
            let row_y_bytes = n * 2;
            self.pool.parallel_chunks_mut(
                &mut y[..m * row_y_bytes],
                row_y_bytes,
                2,
                |lo_m, y_sub, scratch| {
                    let x_row_f32 = scratch.f32_slice(k);
                    let n_rows = y_sub.len() / row_y_bytes;
                    for ml in 0..n_rows {
                        let r = lo_m + ml;
                        decode_bf16_row_to_f32(&x[r * k * 2..(r + 1) * k * 2], x_row_f32);
                        let y_row = &mut y_sub[ml * row_y_bytes..(ml + 1) * row_y_bytes];
                        for col in 0..n {
                            let g = dot_f32_nvfp4_row(
                                x_row_f32,
                                &w_gate[col * half_k..(col + 1) * half_k],
                                &sc_gate[col * n_blk..(col + 1) * n_blk],
                            ) * gs2_gate;
                            let u = dot_f32_nvfp4_row(
                                x_row_f32,
                                &w_up[col * half_k..(col + 1) * half_k],
                                &sc_up[col * n_blk..(col + 1) * n_blk],
                            ) * gs2_up;
                            write_bf16(y_row, col, silu_f32(g) * u);
                        }
                    }
                },
            );
        }
        Ok(())
    }

    pub(super) fn k_gemv_nvfp4_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 4 && scalars.len() >= 3, "gemv_nvfp4_bf16 ABI");
        let gs2 = scalars[0].as_f32();
        let n = scalars[1].as_usize();
        let k = scalars[2].as_usize();
        let (ins, outs) = bufs.split_at_mut(3);
        self.gemm_nvfp4_single_impl(ins[0], ins[1], ins[2], outs[0], 1, n, k, gs2)
    }

    pub(super) fn k_gemv_nvfp4_qkvg_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(scalars.len() >= 7, "gemv_nvfp4_qkvg ABI");
        self.gemm_nvfp4_qkvg_impl(
            bufs,
            1,
            scalars[4].as_usize(),
            scalars[5].as_usize(),
            scalars[6].as_usize(),
            scalars[0].as_f32(),
            scalars[1].as_f32(),
            scalars[2].as_f32(),
            scalars[3].as_f32(),
        )
    }

    pub(super) fn k_gemv_nvfp4_gate_up_swiglu_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 4,
            "gemv_nvfp4_gate_up_swiglu ABI"
        );
        let (ins, outs) = bufs.split_at_mut(5);
        self.gemm_nvfp4_gate_up_swiglu_impl(
            ins[0],
            ins[1],
            ins[2],
            ins[3],
            ins[4],
            outs[0],
            1,
            scalars[2].as_usize(),
            scalars[3].as_usize(),
            scalars[0].as_f32(),
            scalars[1].as_f32(),
        )
    }

    pub(super) fn k_gemm_nvfp4_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 4 && scalars.len() >= 4, "gemm_nvfp4_bf16 ABI");
        let gs2 = scalars[0].as_f32();
        let m = scalars[1].as_usize();
        let n = scalars[2].as_usize();
        let k = scalars[3].as_usize();
        let (ins, outs) = bufs.split_at_mut(3);
        self.gemm_nvfp4_single_impl(ins[0], ins[1], ins[2], outs[0], m, n, k, gs2)
    }

    pub(super) fn k_gemm_nvfp4_qkvg_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(scalars.len() >= 8, "gemm_nvfp4_qkvg ABI");
        self.gemm_nvfp4_qkvg_impl(
            bufs,
            scalars[4].as_usize(),
            scalars[5].as_usize(),
            scalars[6].as_usize(),
            scalars[7].as_usize(),
            scalars[0].as_f32(),
            scalars[1].as_f32(),
            scalars[2].as_f32(),
            scalars[3].as_f32(),
        )
    }

    pub(super) fn k_gemm_nvfp4_gate_up_swiglu_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 5,
            "gemm_nvfp4_gate_up_swiglu ABI"
        );
        let (ins, outs) = bufs.split_at_mut(5);
        self.gemm_nvfp4_gate_up_swiglu_impl(
            ins[0],
            ins[1],
            ins[2],
            ins[3],
            ins[4],
            outs[0],
            scalars[2].as_usize(),
            scalars[3].as_usize(),
            scalars[4].as_usize(),
            scalars[0].as_f32(),
            scalars[1].as_f32(),
        )
    }

    pub(super) fn k_lm_head_nvfp4_f32(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 6,
            "lm_head_nvfp4_f32 ABI"
        );
        let gs2 = scalars[0].as_f32();
        let out_mul = scalars[1].as_f32();
        let softcap = scalars[2].as_f32();
        let m = scalars[3].as_usize();
        let vocab = scalars[4].as_usize();
        let k = scalars[5].as_usize();
        ensure!(k.is_multiple_of(16), "lm_head k % 16 != 0");
        let half_k = k / 2;
        let n_blk = k / 16;
        let scale = gs2 * out_mul;

        let (ins, outs) = bufs.split_at_mut(3);
        let x: &[u8] = ins[0];
        let w_u8: &[u8] = ins[1];
        let sc_u8: &[u8] = ins[2];
        let logits: &mut [u8] = outs[0];
        ensure!(
            x.len() >= m * k * 2
                && w_u8.len() >= vocab * half_k
                && sc_u8.len() >= vocab * n_blk
                && logits.len() >= m * vocab * 4,
            "lm_head_nvfp4_f32 buffer too small"
        );

        let apply_post = |dot: f32| -> f32 {
            let mut v = dot * scale;
            if softcap > 0.0 {
                v = softcap * (v / softcap).tanh();
            }
            v
        };

        if m == 1 {
            let mut x_f32 = vec![0.0_f32; k];
            decode_bf16_row_to_f32(&x[..k * 2], &mut x_f32);
            self.pool
                .parallel_chunks_mut(&mut logits[..vocab * 4], 4, 16, |lo_v, out_sub, _| {
                    let count = out_sub.len() / 4;
                    for i in 0..count {
                        let col = lo_v + i;
                        let dot = dot_f32_nvfp4_row(
                            &x_f32,
                            &w_u8[col * half_k..(col + 1) * half_k],
                            &sc_u8[col * n_blk..(col + 1) * n_blk],
                        );
                        write_f32(out_sub, i, apply_post(dot));
                    }
                });
        } else {
            let row_bytes = vocab * 4;
            self.pool.parallel_chunks_mut(
                &mut logits[..m * row_bytes],
                row_bytes,
                1,
                |lo_m, out_sub, scratch| {
                    let x_row_f32 = scratch.f32_slice(k);
                    let n_rows = out_sub.len() / row_bytes;
                    for ml in 0..n_rows {
                        let r = lo_m + ml;
                        decode_bf16_row_to_f32(&x[r * k * 2..(r + 1) * k * 2], x_row_f32);
                        let out_row = &mut out_sub[ml * row_bytes..(ml + 1) * row_bytes];
                        for col in 0..vocab {
                            let dot = dot_f32_nvfp4_row(
                                x_row_f32,
                                &w_u8[col * half_k..(col + 1) * half_k],
                                &sc_u8[col * n_blk..(col + 1) * n_blk],
                            );
                            write_f32(out_row, col, apply_post(dot));
                        }
                    }
                },
            );
        }
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Standard matrix notation (x, w, y, m, n, k)."
    )]
    pub(super) fn k_gemm_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 3 && scalars.len() >= 3, "gemm_bf16 ABI");
        let m = scalars[0].as_usize();
        let n = scalars[1].as_usize();
        let k = scalars[2].as_usize();
        let (ins, outs) = bufs.split_at_mut(2);
        let x: &[u8] = ins[0];
        let w: &[u8] = ins[1];
        let y: &mut [u8] = outs[0];
        ensure!(
            x.len() >= m * k * 2 && w.len() >= n * k * 2 && y.len() >= m * n * 2,
            "gemm_bf16 buffer too small"
        );

        if m == 1 {
            let mut x_f32 = vec![0.0_f32; k];
            decode_bf16_row_to_f32(&x[..k * 2], &mut x_f32);
            self.pool
                .parallel_chunks_mut(&mut y[..n * 2], 2, 8, |lo_n, y_sub, _| {
                    let count = y_sub.len() / 2;
                    for i in 0..count {
                        let col = lo_n + i;
                        let dot = dot_bf16_f32(&w[col * k * 2..(col + 1) * k * 2], &x_f32);
                        write_bf16(y_sub, i, dot);
                    }
                });
        } else {
            let row_y_bytes = n * 2;
            self.pool.parallel_chunks_mut(
                &mut y[..m * row_y_bytes],
                row_y_bytes,
                2,
                |lo_m, y_sub, scratch| {
                    let x_row_f32 = scratch.f32_slice(k);
                    let n_rows = y_sub.len() / row_y_bytes;
                    for ml in 0..n_rows {
                        let r = lo_m + ml;
                        decode_bf16_row_to_f32(&x[r * k * 2..(r + 1) * k * 2], x_row_f32);
                        let y_row = &mut y_sub[ml * row_y_bytes..(ml + 1) * row_y_bytes];
                        for col in 0..n {
                            let dot = dot_bf16_f32(&w[col * k * 2..(col + 1) * k * 2], x_row_f32);
                            write_bf16(y_row, col, dot);
                        }
                    }
                },
            );
        }
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Matches the matrix dimensions (m, n, k) and operands (x, w, y) of GEMM."
    )]
    pub(super) fn k_gemm_fp8_b32_ue8m0_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 4,
            "gemm_fp8_b32_ue8m0_bf16 ABI"
        );
        let m = scalars[0].as_usize();
        let n = scalars[1].as_usize();
        let k = scalars[2].as_usize();
        let s_stride = scalars[3].as_usize();
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(3);
        let x: &[u8] = ins[0];
        let w: &[u8] = ins[1];
        let scale: &[u8] = ins[2];
        let y: &mut [u8] = outs[0];
        let n_blk_n = n.div_ceil(32);
        let n_blk_k = k.div_ceil(32);
        ensure!(
            x.len() >= m * k * 2
                && w.len() >= n * k
                && s_stride >= n_blk_k
                && scale.len() >= n_blk_n * s_stride
                && y.len() >= m * n * 2,
            "gemm_fp8_b32_ue8m0_bf16 buffer too small"
        );
        for row in 0..m {
            for col in 0..n {
                let s_row = (col >> 5) * s_stride;
                let mut acc = 0.0_f32;
                for bk in 0..n_blk_k {
                    let sc = UE8M0_LUT[usize::from(scale[s_row + bk])];
                    let k0 = bk << 5;
                    let k1 = (k0 + 32).min(k);
                    for kk in k0..k1 {
                        let xv = read_bf16(x, row * k + kk);
                        let wv = FP8_E4M3_LUT[usize::from(w[col * k + kk])];
                        acc = (xv * wv).mul_add(sc, acc);
                    }
                }
                write_bf16(y, row * n + col, acc);
            }
        }
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Matches standard GEMV dimensions (m, n, k) and operands (x, w, y)."
    )]
    pub(super) fn k_gemv_int8_rowwise_f32(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 5,
            "gemv_int8_rowwise_f32 ABI"
        );
        let m = scalars[0].as_usize();
        let n = scalars[1].as_usize();
        let k = scalars[2].as_usize();
        let out_mul = scalars[3].as_f32();
        let softcap = scalars[4].as_f32();
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(3);
        let x: &[u8] = ins[0];
        let w_q: &[u8] = ins[1];
        let w_scale: &[u8] = ins[2];
        let y: &mut [u8] = outs[0];
        let mut x_row = vec![0.0_f32; k];
        for row in 0..m {
            decode_bf16_row_to_f32(&x[row * k * 2..(row + 1) * k * 2], &mut x_row);
            for col in 0..n {
                let sc = read_f32(w_scale, col);
                let w_row = &w_q[col * k..(col + 1) * k];
                let mut acc = 0.0_f32;
                for kk in 0..k {
                    acc = x_row[kk].mul_add(f32::from(w_row[kk].cast_signed()), acc);
                }
                let mut out_v = acc * sc * out_mul;
                if softcap > 0.0_f32 {
                    out_v = softcap * (out_v / softcap).tanh();
                }
                write_f32(y, row * n + col, out_v);
            }
        }
        Ok(())
    }
}
