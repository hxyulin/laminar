//! Standard MXFP4/NVFP4/BF16 routed expert CPU kernels (all BlockIr-backed MoE routers run via `eval_block_ir`).

use anyhow::ensure;

use super::{
    RustCpuRuntime, RustCpuScalar, bf16_to_f32, decode_bf16_row_to_f32, dot_bf16_f32, dot_f32,
    dot_f32_mxfp4_row, dot_f32_nvfp4_row, f32_to_bf16, read_f32, read_u32, silu_f32, write_bf16,
};

impl RustCpuRuntime {
    pub(super) fn k_moe_mxfp4_w1_act(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 6,
            "moe_mxfp4_w1_act ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let clamp_scale = scalars[4].as_f32();
        let inv_clamp_scale = scalars[5].as_f32();
        ensure!(latent_dim.is_multiple_of(32), "MXFP4 latent_dim % 32 != 0");
        let row_q = latent_dim / 2;
        let row_s = latent_dim / 32;
        let out_slot_bytes = hidden_dim * 2;
        let total_slots = num_tokens * topk;

        let (ins, outs) = bufs.split_at_mut(4);
        let latent_in: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w1_q: &[u8] = ins[2];
        let w1_s: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..total_slots * out_slot_bytes],
            out_slot_bytes,
            2,
            |lo_slot, out_sub, scratch| {
                let x_f32 = scratch.f32_slice(latent_dim);
                let count = out_sub.len() / out_slot_bytes;
                for sl in 0..count {
                    let slot = lo_slot + sl;
                    let t = slot / topk;
                    let e = read_u32(topk_ids, slot) as usize;
                    decode_bf16_row_to_f32(
                        &latent_in[t * latent_dim * 2..(t + 1) * latent_dim * 2],
                        x_f32,
                    );
                    let dst = &mut out_sub[sl * out_slot_bytes..(sl + 1) * out_slot_bytes];
                    for n in 0..hidden_dim {
                        let erow = e * hidden_dim + n;
                        let acc = dot_f32_mxfp4_row(
                            x_f32,
                            &w1_q[erow * row_q..(erow + 1) * row_q],
                            &w1_s[erow * row_s..(erow + 1) * row_s],
                        );
                        let scaled = (acc * inv_clamp_scale).clamp(-10.0, 10.0);
                        let c = bf16_to_f32(f32_to_bf16(clamp_scale * scaled.tanh())).max(0.0);
                        write_bf16(dst, n, c * c);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_moe_mxfp4_w2_combine(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 4,
            "moe_mxfp4_w2_combine ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        ensure!(hidden_dim.is_multiple_of(32), "MXFP4 hidden_dim % 32 != 0");
        let row_q = hidden_dim / 2;
        let row_s = hidden_dim / 32;
        let out_row_bytes = latent_dim * 2;

        let (ins, outs) = bufs.split_at_mut(5);
        let expert_hidden: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let topk_weights: &[u8] = ins[2];
        let w2_q: &[u8] = ins[3];
        let w2_s: &[u8] = ins[4];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..num_tokens * out_row_bytes],
            out_row_bytes,
            1,
            |lo_t, out_sub, scratch| {
                let (h_f32, acc_row) = scratch.f32_pair(hidden_dim, latent_dim);
                let n_t = out_sub.len() / out_row_bytes;
                for tl in 0..n_t {
                    let t = lo_t + tl;
                    acc_row.fill(0.0);
                    for s in 0..topk {
                        let slot = t * topk + s;
                        let e = read_u32(topk_ids, slot) as usize;
                        let wt = read_f32(topk_weights, slot);
                        decode_bf16_row_to_f32(
                            &expert_hidden[slot * hidden_dim * 2..(slot + 1) * hidden_dim * 2],
                            h_f32,
                        );
                        for (d, slot_acc) in acc_row.iter_mut().enumerate() {
                            let erow = e * latent_dim + d;
                            let dot = dot_f32_mxfp4_row(
                                h_f32,
                                &w2_q[erow * row_q..(erow + 1) * row_q],
                                &w2_s[erow * row_s..(erow + 1) * row_s],
                            );
                            *slot_acc += dot * wt;
                        }
                    }
                    let dst = &mut out_sub[tl * out_row_bytes..(tl + 1) * out_row_bytes];
                    for (d, &v) in acc_row.iter().enumerate() {
                        write_bf16(dst, d, v);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_moe_nvfp4_w1_act(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 7,
            "moe_nvfp4_w1_act ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let global_scale = scalars[4].as_f32();
        let clamp_scale = scalars[5].as_f32();
        let inv_clamp_scale = scalars[6].as_f32();
        ensure!(latent_dim.is_multiple_of(16), "NVFP4 latent_dim % 16 != 0");
        let row_q = latent_dim / 2;
        let row_s = latent_dim / 16;
        let out_slot_bytes = hidden_dim * 2;
        let total_slots = num_tokens * topk;

        let (ins, outs) = bufs.split_at_mut(4);
        let latent_in: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w1_q: &[u8] = ins[2];
        let w1_s: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..total_slots * out_slot_bytes],
            out_slot_bytes,
            2,
            |lo_slot, out_sub, scratch| {
                let x_f32 = scratch.f32_slice(latent_dim);
                let count = out_sub.len() / out_slot_bytes;
                for sl in 0..count {
                    let slot = lo_slot + sl;
                    let t = slot / topk;
                    let e = read_u32(topk_ids, slot) as usize;
                    decode_bf16_row_to_f32(
                        &latent_in[t * latent_dim * 2..(t + 1) * latent_dim * 2],
                        x_f32,
                    );
                    let dst = &mut out_sub[sl * out_slot_bytes..(sl + 1) * out_slot_bytes];
                    for n in 0..hidden_dim {
                        let erow = e * hidden_dim + n;
                        let acc = dot_f32_nvfp4_row(
                            x_f32,
                            &w1_q[erow * row_q..(erow + 1) * row_q],
                            &w1_s[erow * row_s..(erow + 1) * row_s],
                        ) * global_scale;
                        let scaled = (acc * inv_clamp_scale).clamp(-10.0, 10.0);
                        let c = bf16_to_f32(f32_to_bf16(clamp_scale * scaled.tanh())).max(0.0);
                        write_bf16(dst, n, c * c);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_moe_nvfp4_w2_combine(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 5,
            "moe_nvfp4_w2_combine ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let global_scale = scalars[4].as_f32();
        ensure!(hidden_dim.is_multiple_of(16), "NVFP4 hidden_dim % 16 != 0");
        let row_q = hidden_dim / 2;
        let row_s = hidden_dim / 16;
        let out_row_bytes = latent_dim * 2;

        let (ins, outs) = bufs.split_at_mut(5);
        let expert_hidden: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let topk_weights: &[u8] = ins[2];
        let w2_q: &[u8] = ins[3];
        let w2_s: &[u8] = ins[4];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..num_tokens * out_row_bytes],
            out_row_bytes,
            1,
            |lo_t, out_sub, scratch| {
                let (h_f32, acc_row) = scratch.f32_pair(hidden_dim, latent_dim);
                let n_t = out_sub.len() / out_row_bytes;
                for tl in 0..n_t {
                    let t = lo_t + tl;
                    acc_row.fill(0.0);
                    for s in 0..topk {
                        let slot = t * topk + s;
                        let e = read_u32(topk_ids, slot) as usize;
                        let wt = read_f32(topk_weights, slot) * global_scale;
                        decode_bf16_row_to_f32(
                            &expert_hidden[slot * hidden_dim * 2..(slot + 1) * hidden_dim * 2],
                            h_f32,
                        );
                        for (d, slot_acc) in acc_row.iter_mut().enumerate() {
                            let erow = e * latent_dim + d;
                            let dot = dot_f32_nvfp4_row(
                                h_f32,
                                &w2_q[erow * row_q..(erow + 1) * row_q],
                                &w2_s[erow * row_s..(erow + 1) * row_s],
                            );
                            *slot_acc += dot * wt;
                        }
                    }
                    let dst = &mut out_sub[tl * out_row_bytes..(tl + 1) * out_row_bytes];
                    for (d, &v) in acc_row.iter().enumerate() {
                        write_bf16(dst, d, v);
                    }
                }
            },
        );
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Standard MoE SwiGLU notation (x, g, u, t, e, n)."
    )]
    pub(super) fn k_moe_nvfp4_gate_up_swiglu(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 6,
            "moe_nvfp4_gate_up_swiglu ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let gs2_gate = scalars[4].as_f32();
        let gs2_up = scalars[5].as_f32();
        ensure!(hidden_dim.is_multiple_of(16), "NVFP4 hidden_dim % 16 != 0");
        let row_q = hidden_dim / 2;
        let row_s = hidden_dim / 16;
        let out_slot_bytes = inter_dim * 2;
        let total_slots = num_tokens * topk;

        let (ins, outs) = bufs.split_at_mut(6);
        let x: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w_gate_q: &[u8] = ins[2];
        let w_gate_s: &[u8] = ins[3];
        let w_up_q: &[u8] = ins[4];
        let w_up_s: &[u8] = ins[5];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..total_slots * out_slot_bytes],
            out_slot_bytes,
            2,
            |lo_slot, out_sub, scratch| {
                let x_f32 = scratch.f32_slice(hidden_dim);
                let count = out_sub.len() / out_slot_bytes;
                for sl in 0..count {
                    let slot = lo_slot + sl;
                    let t = slot / topk;
                    let e = read_u32(topk_ids, slot) as usize;
                    decode_bf16_row_to_f32(&x[t * hidden_dim * 2..(t + 1) * hidden_dim * 2], x_f32);
                    let dst = &mut out_sub[sl * out_slot_bytes..(sl + 1) * out_slot_bytes];
                    for n in 0..inter_dim {
                        let erow = e * inter_dim + n;
                        let g = dot_f32_nvfp4_row(
                            x_f32,
                            &w_gate_q[erow * row_q..(erow + 1) * row_q],
                            &w_gate_s[erow * row_s..(erow + 1) * row_s],
                        ) * gs2_gate;
                        let u = dot_f32_nvfp4_row(
                            x_f32,
                            &w_up_q[erow * row_q..(erow + 1) * row_q],
                            &w_up_s[erow * row_s..(erow + 1) * row_s],
                        ) * gs2_up;
                        write_bf16(dst, n, silu_f32(g) * u);
                    }
                }
            },
        );
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Standard MoE SwiGLU notation (x, g, u, t, e, n)."
    )]
    pub(super) fn k_moe_bf16_gate_up_swiglu(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 4,
            "moe_bf16_gate_up_swiglu ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let out_slot_bytes = inter_dim * 2;
        let total_slots = num_tokens * topk;

        let (ins, outs) = bufs.split_at_mut(4);
        let x: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w_gate: &[u8] = ins[2];
        let w_up: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..total_slots * out_slot_bytes],
            out_slot_bytes,
            2,
            |lo_slot, out_sub, scratch| {
                let x_f32 = scratch.f32_slice(hidden_dim);
                let count = out_sub.len() / out_slot_bytes;
                for sl in 0..count {
                    let slot = lo_slot + sl;
                    let t = slot / topk;
                    let e = read_u32(topk_ids, slot) as usize;
                    decode_bf16_row_to_f32(&x[t * hidden_dim * 2..(t + 1) * hidden_dim * 2], x_f32);
                    let dst = &mut out_sub[sl * out_slot_bytes..(sl + 1) * out_slot_bytes];
                    for n in 0..inter_dim {
                        let erow = e * inter_dim + n;
                        let g = dot_bf16_f32(
                            &w_gate[erow * hidden_dim * 2..(erow + 1) * hidden_dim * 2],
                            x_f32,
                        );
                        let u = dot_bf16_f32(
                            &w_up[erow * hidden_dim * 2..(erow + 1) * hidden_dim * 2],
                            x_f32,
                        );
                        write_bf16(dst, n, silu_f32(g) * u);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_moe_bf16_down_combine(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 4,
            "moe_bf16_down_combine ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let out_row_bytes = latent_dim * 2;

        let (ins, outs) = bufs.split_at_mut(4);
        let expert_hidden: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let topk_weights: &[u8] = ins[2];
        let w2: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..num_tokens * out_row_bytes],
            out_row_bytes,
            1,
            |lo_t, out_sub, scratch| {
                let (h_f32, acc_row) = scratch.f32_pair(hidden_dim, latent_dim);
                let n_t = out_sub.len() / out_row_bytes;
                for tl in 0..n_t {
                    let t = lo_t + tl;
                    acc_row.fill(0.0);
                    for s in 0..topk {
                        let slot = t * topk + s;
                        let e = read_u32(topk_ids, slot) as usize;
                        let wt = read_f32(topk_weights, slot);
                        decode_bf16_row_to_f32(
                            &expert_hidden[slot * hidden_dim * 2..(slot + 1) * hidden_dim * 2],
                            h_f32,
                        );
                        for (d, slot_acc) in acc_row.iter_mut().enumerate() {
                            let erow = e * latent_dim + d;
                            let dot = dot_bf16_f32(
                                &w2[erow * hidden_dim * 2..(erow + 1) * hidden_dim * 2],
                                h_f32,
                            );
                            *slot_acc += dot * wt;
                        }
                    }
                    let dst = &mut out_sub[tl * out_row_bytes..(tl + 1) * out_row_bytes];
                    for (d, &v) in acc_row.iter().enumerate() {
                        write_bf16(dst, d, v);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_moe_bf16_w1_relu2(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 4,
            "moe_bf16_w1_relu2 ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let out_slot_bytes = hidden_dim * 2;
        let total_slots = num_tokens * topk;

        let (ins, outs) = bufs.split_at_mut(3);
        let latent_in: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w1: &[u8] = ins[2];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..total_slots * out_slot_bytes],
            out_slot_bytes,
            2,
            |lo_slot, out_sub, scratch| {
                let (x_f32, w_f32) = scratch.f32_pair(latent_dim, latent_dim);
                let count = out_sub.len() / out_slot_bytes;
                for sl in 0..count {
                    let slot = lo_slot + sl;
                    let t = slot / topk;
                    let e = read_u32(topk_ids, slot) as usize;
                    decode_bf16_row_to_f32(
                        &latent_in[t * latent_dim * 2..(t + 1) * latent_dim * 2],
                        x_f32,
                    );
                    let dst = &mut out_sub[sl * out_slot_bytes..(sl + 1) * out_slot_bytes];
                    for n in 0..hidden_dim {
                        let erow = e * hidden_dim + n;
                        decode_bf16_row_to_f32(
                            &w1[erow * latent_dim * 2..(erow + 1) * latent_dim * 2],
                            w_f32,
                        );
                        let r = dot_f32(x_f32, w_f32).max(0.0);
                        write_bf16(dst, n, r * r);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_moe_nvfp4_w1_relu2(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 5,
            "moe_nvfp4_w1_relu2 ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let global_scale = scalars[4].as_f32();
        ensure!(latent_dim.is_multiple_of(16), "NVFP4 latent_dim % 16 != 0");
        let row_q = latent_dim / 2;
        let row_s = latent_dim / 16;
        let out_slot_bytes = hidden_dim * 2;
        let total_slots = num_tokens * topk;

        let (ins, outs) = bufs.split_at_mut(4);
        let latent_in: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w1_q: &[u8] = ins[2];
        let w1_s: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..total_slots * out_slot_bytes],
            out_slot_bytes,
            2,
            |lo_slot, out_sub, scratch| {
                let x_f32 = scratch.f32_slice(latent_dim);
                let count = out_sub.len() / out_slot_bytes;
                for sl in 0..count {
                    let slot = lo_slot + sl;
                    let t = slot / topk;
                    let e = read_u32(topk_ids, slot) as usize;
                    decode_bf16_row_to_f32(
                        &latent_in[t * latent_dim * 2..(t + 1) * latent_dim * 2],
                        x_f32,
                    );
                    let dst = &mut out_sub[sl * out_slot_bytes..(sl + 1) * out_slot_bytes];
                    for n in 0..hidden_dim {
                        let erow = e * hidden_dim + n;
                        let acc = dot_f32_nvfp4_row(
                            x_f32,
                            &w1_q[erow * row_q..(erow + 1) * row_q],
                            &w1_s[erow * row_s..(erow + 1) * row_s],
                        ) * global_scale;
                        let r = acc.max(0.0);
                        write_bf16(dst, n, r * r);
                    }
                }
            },
        );
        Ok(())
    }
}
