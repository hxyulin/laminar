//! MoE routers and standard MXFP4/NVFP4/BF16 routed expert CPU kernels.

use anyhow::ensure;

use super::{
    RustCpuRuntime, RustCpuScalar, bf16_to_f32, decode_bf16_row_to_f32, dot_bf16_f32, dot_f32,
    dot_f32_mxfp4_row, dot_f32_nvfp4_row, f32_to_bf16, read_bf16, read_f32, read_u32, sigmoid_f32,
    silu_f32, write_bf16, write_f32, write_u32,
};

impl RustCpuRuntime {
    pub(super) fn k_moe_router_sigmoid_bias_topk(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 5,
            "moe_router_sigmoid_bias_topk ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let num_experts = scalars[1].as_usize();
        let topk = scalars[2].as_usize();
        let bias_on_logits = scalars[3].as_u32() != 0;
        let routed_scale = scalars[4].as_f32();

        let (ins, outs) = bufs.split_at_mut(2);
        let (ids_s, wt_s) = outs.split_at_mut(1);
        let logits: &[u8] = ins[0];
        let biases: &[u8] = ins[1];
        let topk_ids: &mut [u8] = ids_s[0];
        let topk_weights: &mut [u8] = wt_s[0];
        let row_out_bytes = topk * 4;

        self.pool.parallel_chunks_mut_2(
            &mut topk_ids[..num_tokens * row_out_bytes],
            row_out_bytes,
            &mut topk_weights[..num_tokens * row_out_bytes],
            row_out_bytes,
            2,
            |lo_r, ids_sub, wt_sub, scratch| {
                let (scores, keys, used) =
                    scratch.f32_pair_and_u8(num_experts, num_experts, num_experts);
                let n_r = ids_sub.len() / row_out_bytes;
                for rl in 0..n_r {
                    let r = lo_r + rl;
                    for e in 0..num_experts {
                        let l = read_f32(logits, r * num_experts + e);
                        let sc = sigmoid_f32(l);
                        let b = read_f32(biases, e);
                        scores[e] = sc;
                        keys[e] = if bias_on_logits { l + b } else { sc + b };
                        used[e] = 0;
                    }
                    let mut w_sum = 0.0_f32;
                    let id_row = &mut ids_sub[rl * row_out_bytes..(rl + 1) * row_out_bytes];
                    let wt_row = &mut wt_sub[rl * row_out_bytes..(rl + 1) * row_out_bytes];
                    for k_idx in 0..topk {
                        let mut best_k = f32::NEG_INFINITY;
                        let mut best_e = 0usize;
                        for e in 0..num_experts {
                            if used[e] == 0 && keys[e] > best_k {
                                best_k = keys[e];
                                best_e = e;
                            }
                        }
                        used[best_e] = 1;
                        write_u32(id_row, k_idx, best_e as u32);
                        w_sum += scores[best_e];
                    }
                    let inv_sum = routed_scale / (w_sum + 1e-20_f32);
                    for k_idx in 0..topk {
                        let e = read_u32(id_row, k_idx) as usize;
                        write_f32(wt_row, k_idx, scores[e] * inv_sum);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_moe_router_softmax_topk(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 3 && scalars.len() >= 4,
            "moe_router_softmax_topk ABI"
        );
        let rows = scalars[0].as_usize();
        let num_experts = scalars[1].as_usize();
        let top_k = scalars[2].as_usize();
        let norm_topk = scalars[3].as_u32() != 0;

        let (ins, outs) = bufs.split_at_mut(1);
        let (ids_s, wt_s) = outs.split_at_mut(1);
        let logits: &[u8] = ins[0];
        let topk_ids: &mut [u8] = ids_s[0];
        let topk_weights: &mut [u8] = wt_s[0];
        let row_out_bytes = top_k * 4;

        self.pool.parallel_chunks_mut_2(
            &mut topk_ids[..rows * row_out_bytes],
            row_out_bytes,
            &mut topk_weights[..rows * row_out_bytes],
            row_out_bytes,
            2,
            |lo_r, ids_sub, wt_sub, scratch| {
                let (probs, used) = scratch.f32_and_u8(num_experts, num_experts);
                let n_r = ids_sub.len() / row_out_bytes;
                for rl in 0..n_r {
                    let r = lo_r + rl;
                    let mut max_v = f32::NEG_INFINITY;
                    for (e, slot) in probs.iter_mut().enumerate() {
                        let v = read_bf16(logits, r * num_experts + e);
                        *slot = v;
                        max_v = max_v.max(v);
                        used[e] = 0;
                    }
                    let mut total = 0.0_f32;
                    for p in probs.iter_mut() {
                        *p = (*p - max_v).exp();
                        total += *p;
                    }
                    let inv_tot = if total > 0.0 { 1.0_f32 / total } else { 0.0 };
                    for p in probs.iter_mut() {
                        *p *= inv_tot;
                    }
                    let id_row = &mut ids_sub[rl * row_out_bytes..(rl + 1) * row_out_bytes];
                    let wt_row = &mut wt_sub[rl * row_out_bytes..(rl + 1) * row_out_bytes];
                    let mut w_sum = 0.0_f32;
                    for k_idx in 0..top_k {
                        let mut best_v = -2.0_f32;
                        let mut best_e = 0usize;
                        for e in 0..num_experts {
                            if used[e] == 0 && probs[e] > best_v {
                                best_v = probs[e];
                                best_e = e;
                            }
                        }
                        used[best_e] = 1;
                        write_u32(id_row, k_idx, best_e as u32);
                        w_sum += best_v;
                    }
                    let inv = if norm_topk && w_sum > 0.0 {
                        1.0_f32 / w_sum
                    } else {
                        1.0
                    };
                    for k_idx in 0..top_k {
                        let e = read_u32(id_row, k_idx) as usize;
                        write_f32(wt_row, k_idx, bf16_to_f32(f32_to_bf16(probs[e] * inv)));
                    }
                }
            },
        );
        Ok(())
    }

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

    #[expect(
        clippy::too_many_lines,
        reason = "Implements softmax, sigmoid, and sqrtsoftplus scoring plus top-2 grouped selection and renorm."
    )]
    pub(super) fn k_moe_router_group_topk(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 9,
            "moe_router_group_topk ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let num_experts = scalars[1].as_usize();
        let top_k = scalars[2].as_usize();
        let n_group = scalars[3].as_usize();
        let topk_group = scalars[4].as_usize();
        let scoring_mode = scalars[5].as_u32();
        let has_bias = scalars[6].as_u32() != 0;
        let renorm = scalars[7].as_u32() != 0;
        let routed_scaling_factor = scalars[8].as_f32();
        if n_tokens == 0 || num_experts == 0 || top_k == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(2);
        let logits: &[u8] = ins[0];
        let bias: &[u8] = ins[1];
        let (ids_s, w_s) = outs.split_at_mut(1);
        let topk_ids: &mut [u8] = ids_s[0];
        let topk_weights: &mut [u8] = w_s[0];
        ensure!(
            logits.len() >= n_tokens * num_experts * 4
                && (!has_bias || bias.len() >= num_experts * 4)
                && topk_ids.len() >= n_tokens * top_k * 4
                && topk_weights.len() >= n_tokens * top_k * 4,
            "moe_router_group_topk buffer too small"
        );

        let mut scores = vec![0.0_f32; num_experts];
        let mut sel = vec![0.0_f32; num_experts];
        for tok in 0..n_tokens {
            let row_base = tok * num_experts;
            match scoring_mode {
                0 => {
                    let mut row_max = f32::NEG_INFINITY;
                    for e in 0..num_experts {
                        row_max = row_max.max(read_f32(logits, row_base + e));
                    }
                    let mut sum = 0.0_f32;
                    for (e, s_slot) in scores.iter_mut().enumerate().take(num_experts) {
                        let ex = (read_f32(logits, row_base + e) - row_max).exp();
                        *s_slot = ex;
                        sum += ex;
                    }
                    let inv = 1.0_f32 / (sum + 1e-20_f32);
                    for s_slot in scores.iter_mut().take(num_experts) {
                        *s_slot *= inv;
                    }
                }
                1 => {
                    for (e, s_slot) in scores.iter_mut().enumerate().take(num_experts) {
                        let lv = read_f32(logits, row_base + e);
                        *s_slot = 1.0_f32 / (1.0_f32 + (-lv).exp());
                    }
                }
                _ => {
                    for (e, s_slot) in scores.iter_mut().enumerate().take(num_experts) {
                        let lv = read_f32(logits, row_base + e);
                        let sp = if lv > 20.0_f32 {
                            lv
                        } else {
                            (1.0_f32 + lv.exp()).ln()
                        };
                        *s_slot = sp.max(0.0_f32).sqrt();
                    }
                }
            }
            for e in 0..num_experts {
                sel[e] = scores[e] + if has_bias { read_f32(bias, e) } else { 0.0_f32 };
            }
            if n_group > 1 && topk_group < n_group {
                let gs = num_experts / n_group;
                let mut grp_scores = vec![0.0_f32; n_group];
                let mut grp_ok = vec![false; n_group];
                for g in 0..n_group {
                    let mut b1 = -1e30_f32;
                    let mut b2 = -1e30_f32;
                    for j in 0..gs {
                        let sv = sel[g * gs + j];
                        if sv > b1 {
                            b2 = b1;
                            b1 = sv;
                        } else if sv > b2 {
                            b2 = sv;
                        }
                    }
                    grp_scores[g] = if gs >= 2 { b1 + b2 } else { b1 };
                }
                for _ in 0..topk_group {
                    let mut best_v = f32::NEG_INFINITY;
                    let mut best_g = 0usize;
                    for g in 0..n_group {
                        if !grp_ok[g] && grp_scores[g] > best_v {
                            best_v = grp_scores[g];
                            best_g = g;
                        }
                    }
                    grp_ok[best_g] = true;
                }
                for (e, sv) in sel.iter_mut().enumerate().take(num_experts) {
                    if !grp_ok[e / gs] {
                        *sv = -1e30_f32;
                    }
                }
            }

            let out_base = tok * top_k;
            let mut w_sum = 0.0_f32;
            for k in 0..top_k {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_e = 0usize;
                for (e, &sv) in sel.iter().enumerate().take(num_experts) {
                    if sv > best_v {
                        best_v = sv;
                        best_e = e;
                    }
                }
                write_u32(topk_ids, out_base + k, best_e as u32);
                let w_val = scores[best_e];
                write_f32(topk_weights, out_base + k, w_val);
                w_sum += w_val;
                sel[best_e] = -1e30_f32;
            }
            let scale = if renorm {
                routed_scaling_factor / (w_sum + 1e-20_f32)
            } else {
                routed_scaling_factor
            };
            for k in 0..top_k {
                let cur = read_f32(topk_weights, out_base + k);
                write_f32(topk_weights, out_base + k, cur * scale);
            }
        }
        Ok(())
    }
}
