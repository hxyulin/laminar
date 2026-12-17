// Canonical Qwen 4 `mtp` device helpers for Laminar CUDA lowering.
// Lazily emitted once per translation unit when any kernel references `siphon_qwen4_mtp`.

namespace siphon_qwen4_mtp {

using namespace siphon_qwen4;

// Qwen 4 MTP, DFlash 2, speculative verify, argmax, LM head, and FlashHead CUDA kernels.



// Single-kernel inter-draft chaining for MTP Phase A: copies `hyper_out -> hyper_in` (`hc_h` BF16),
// feeds `pending_t1_tok -> token_ids[0]`, records `pending_t1_tok -> draft_tokens[prev_draft_slot]`
// (when `prev_draft_slot >= 0`), and updates `mtp_pos_dev` + optional `mtp_sample_pos_dev`.
// Replaces 5–6 separate H2D/D2D memcpys between consecutive MTP draft steps.
// Grid: 4, Block: 256.


// GPU-side speculative acceptance + Phase C input staging (1 warp, PDL-chained after verify).
// Compares `draft_tokens[0..drafted)` against `target_preds[0..drafted]`, computes `accepted` and
// `keep = accepted + 1`, writes `slot_dev[0] = accepted`, updates `ple_hist_out[0..2]`, stages
// `emitted[0..keep)` into `token_ids_out` plus `mtp_pos_dev` / `mtp_sample_pos_dev` for zero-copy
// `MTP_FUSED` launch, and packs `[accepted, keep, emitted[0..keep), last_conf_bits]` into
// `accept_out_dev` for a single 44-byte pinned D2H readback.
// Grid: 1, Block: 32.


// Single-launch batched QSA `idx_tail` + PLE `conv` + PLE `token_hist` post-verify commit.
// Replaces 10+ separate D2D memcpys + H2D `token_hist` copy inside `commit_graphs` (~30 us -> <2 us).
// `qsa_ptrs`: `[num_qsa * 2]` u64 pairs `[src_hist_base, dst_idx_tail]`.
// `ple_ptrs`: `[num_ple * 3]` u64 triples `[src_conv_hist_base, dst_conv, dst_token_hist]`.
// When `slot_ptr != nullptr`, reads `slot = slot_ptr[0]` from device memory (zero host sync).
// Grid: num_qsa + num_ple * 8, Block: 256.


// Packs `verify_tokens = [root_token, draft_ids[0..k]]` and writes `pos_dev[0] = start_pos`
// directly on GPU so DFlash 2 draft and target verify CUDA graphs run back-to-back with zero
// mid-round CPU synchronization.
// Grid: 1, Block: 32.


// Packs `verify_tokens = [root_token, *t1_ptr, tail_ids[0..tail_k]]` and writes
// `pos_dev[0] = start_pos` directly on GPU for zero-sync DMTP (MTP T1 + DFlash2 tail) verify.
// Grid: 1, Block: 32.


// Vectorized device argmax over `[vocab]` BF16 logits into `out_id[0]` (for greedy decode).
// Grid: 1, Block: 1024 (32 warps, uint4 8-BF16 loads).


// Increments `*pos_ptr += delta` on device (keeps CUDA graph capture free of H2D copies).


// ---------------------------------------------------------------------------
// 7. Per-row FP8-E4M3 dense weight quantization & high-bandwidth decode GEMV
// ---------------------------------------------------------------------------

// Quantizes a row-major BF16 weight `[rows, k]` into E4M3 `[rows, k]` + per-row F32 scale.
// Grid: rows, Block: 256.



template <bool kL2Error>
__device__ __forceinline__ void quantize_block_nvfp4_f32(const float (&x)[16], float encoder6,
                                                         float encoder4, float decoder,
                                                         float outer_scale, uint8_t* dst_v,
                                                         uint8_t* dst_s) {
    float block_max = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        block_max = fmaxf(block_max, fabsf(x[i]));
    }
    const float scale6 = siphon_quant::e4m3_round(fminf(__fmul_rn(block_max, encoder6), 448.f));
    const float scale4 = siphon_quant::e4m3_round(fminf(__fmul_rn(block_max, encoder4), 448.f));
    const float inverse6 = fminf(__fdiv_rn(1.f, __fmul_rn(scale6, decoder)), siphon_quant::kFp32Max);
    const float inverse4 = fminf(__fdiv_rn(1.f, __fmul_rn(scale4, decoder)), siphon_quant::kFp32Max);
    uint2 packed6, packed4;
    const float error6 =
        siphon_quant::fp4_candidate<kL2Error>(x, scale6, inverse6, outer_scale, packed6);
    const float error4 =
        siphon_quant::fp4_candidate<kL2Error>(x, scale4, inverse4, outer_scale, packed4);
    const bool choose4 = error4 < error6;
    const uint2 packed = choose4 ? packed4 : packed6;
    const __nv_fp8_e4m3 scale(choose4 ? scale4 : scale6);
    *dst_s = scale.__x;
    *reinterpret_cast<uint2*>(dst_v) = packed;
}


// Quantizes BF16 routed experts `[experts, rows_per_expert, k]` into ModelOpt NVFP4 format
// (Four-Over-Six L2-optimal E2M1 pairs + E4M3 group-16 scales + per-expert F32 outer scale `s2`).
// Grid: experts, Block: 256.


// Quantizes BF16 rows `[rows, k]` (`k % 16 == 0`) into per-row Four-Over-Six NVFP4.
// Grid: ceil(rows / 4), Block: 128 (4 warps, 1 warp per row).


// Quantizes per-row FP8-E4M3 rows `[rows, k]` (`k % 16 == 0`) into per-row Four-Over-Six NVFP4.
// Grid: ceil(rows / 4), Block: 128 (4 warps, 1 warp per row).


// High-bandwidth PDL 1-row NVFP4 draft/target LM head (`K = 2048`) emitting per-16-row tile
// `(max_logit, argmax_idx, sum_exp)` partials. Supports full vocab (`head_limit == vocab`) or
// two-range shortlist `[0..head_limit) U [tail_start..vocab)` for fast MTP drafting with zero
// extra VRAM (e.g. top-64K BPE merges + Qwen 4 special tokens `[248000..248320)`).
// Grid: ceil(head_limit / 16) + ceil((vocab - tail_start) / 16), Block: 256.

// Fused PDL 1-row NVFP4 draft LM head (`K = 2048`) writing L2-resident compact BF16 logits
// (`[tiles * 16]`) and per-16-row tile maxima (`partial_vals[tile]`) for single-CTA coupled
// Gumbel-max sampling (`qwen4_sample_compact_1row`). Supports full vocab (`head_limit == vocab`)
// or two-range shortlist `[0..head_limit) U [tail_start..vocab)`.
// Grid: ceil(head_limit / 16) + ceil((vocab - tail_start) / 16), Block: 256.


// Single-CTA PDL coupled Gumbel-max sampler over compact L2-resident BF16 logits emitted by
// `qwen4_lm_head_nvfp4_logits_1row`. Prunes >98.5% of tiles using `partial_vals[tile]`, runs
// an in-SMEM 2048-bin histogram for `temperature / top_k / top_p / min_p`, and draws using the
// exact `race.cuh` exponential race (`x_i / T - ln E_i`) coupled to `sample_pos_dev[0]`.
// Grid: 1, Block: 512.


// ============================================================================
// FlashHead: clustered draft LM head (spherical K-means tile selection +
// coalesced 16-row NVFP4 GEMV over top-scored semantic clusters).
// ============================================================================

// Load-time helper: dequantizes NVFP4 `[rows, 2048]` rows into unit-L2-normalized BF16 rows
// for GPU spherical K-means clustering. Grid: `rows`, Block: 256.


// Load-time helper: L2-normalizes BF16 `[rows, 2048]` rows into unit-norm BF16 rows.
// Grid: `rows`, Block: 256.


// Single-CTA PDL cluster selector for FlashHead: sorts `num_clusters <= 2048` centroid dot
// products descending via in-SMEM bitonic sort and emits physical tile indices into
// `active_tiles[0..budget_tiles)` until the fixed tile budget is filled.
// Grid: 1, Block: 256.
// Fast 1-CTA PDL FlashHead tile selector (~3 us vs 28 us 2048-element bitonic sort):
// uses a 256-bin score histogram over `centroid_scores[0..num_clusters)` to accept all clusters
// strictly above the tile-budget cutoff bin in O(1) barriers without sorting, then sorts only the
// small boundary bin (`b_cut`) by score so tile selection matches exact top-scored clusters.
// Grid: 1, Block: 256.


// Fused PDL 1-row NVFP4 FlashHead LM head (`K = 2048`) + per-16-row tile argmax + `sum_exp`.
// Each CTA reads one selected cluster tile `phys_tile = active_tiles[blockIdx.x]`, looks up the
// 16 original vocab row IDs in `vocab_id_perm[phys_tile * 16 .. +16)`, and executes coalesced
// 512-byte warp loads against the unpermuted NVFP4 `lm_head`.
// Grid: `budget_tiles`, Block: 256.


// Fused PDL 1-row NVFP4 FlashHead LM head (`K = 2048`) writing compact BF16 logits +
// original vocab IDs (`cand_ids`) + per-tile max (`partial_vals`) for `qwen4_sample_compact_1row`.
// Grid: `budget_tiles`, Block: 256.


// Load-time helper: gathers `n` BF16 rows of width 2048 from `src` by `row_ids[0..n)`.
// Grid: `n`, Block: 256.


// Load-time helper: vectorized `uint4` split-N centroid accumulation for small `k <= 64`.
// Each CTA `(c = blockIdx.x, sp = blockIdx.y)` accumulates all 2048 dims (256 threads x 8 BF16)
// for centroid `c` across its contiguous row slice in registers, writing directly when `splits == 1`
// or doing a single coalesced `atomicAdd` per dim when `splits > 1`.
// Grid: (k, splits, 1), Block: 256.


// Load-time helper: accumulates BF16 `[n, 2048]` rows into F32 `centroids_f32[assign[i], :]`
// and increments `counts[assign[i]]` using a bounded grid-stride loop for large `k > 64`.
// Grid: min(n, 2048), Block: 256.


// Load-time helper: L2-normalizes F32 `centroids_f32[k, 2048]` into BF16 `centroids_bf16[k, 2048]`.
// Empty clusters (`counts[c] == 0`) copy fallback row `rows[c % n]`. Grid: `k`, Block: 256.


// Multi-row (`rows = 1..=16`) fused PDL NVFP4 LM head (`K = 2048`) + per-16-row tile argmax
// using Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (both `sm_120a` and
// `sm_89`). Each CTA processes `128` vocab rows (8 warps x 16 vocab rows/warp, 1,940 CTAs total),
// staging `x` ONCE per K=128 stage into bank-conflict-free SMEM shared across all 128 vocab rows
// (64x lower L2 traffic for `x` vs 16-row CTAs) and double-buffering `W` via `cp.async.cg.evict`
// (20–24 KiB SMEM = 4 CTAs/SM = 32 warps/SM, 0 cross-warp reduction). Each warp emits one 16-row
// partial `(max, argmax)` matching `partial_vals[col * ceil(vocab / 16) + tile]`.
// Grid: ceil(vocab / 128), Block: 256 (8 warps x 16 vocab rows/warp).


// Multi-row NVFP4 LM head (`K = 2048`) emitting BF16 logits `[rows, vocab]` using Tensor Core
// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (3-stage `cp.async`, PDL, 0 spills),
// 0-ULP bit-exact with `qwen4_lm_head_nvfp4_argmax_rows`.
// Grid: (ceil(vocab / 128), ceil(rows / 8), 1), Block: 256 (8 warps x 16 vocab rows/warp).


// PDL reduction of `[count]` tile `(max, argmax, sum_exp)` partials into `(out_id[0], out_conf[0])`,
// where `out_conf[0] = 1 / sum_j exp(logit[j] - max_logit)` is the exact full-vocab top-1 probability.
// Grid: 1, Block: 256.


// High-bandwidth decode (B=1) FP8-E4M3 GEMV: `out[n] = bf16(scale[n] * dot(w[n, :], x[:]))`.
// Supports any `k` multiple of 16 up to 8192 (16 KiB dynamic SMEM for `x`).
// Launch configuration adapts to matrix shape:
// - `rows_per_warp == 1` with `blockDim.x == 32` for small `n` (maximizes SM occupancy).
// - `rows_per_warp == 4` with `blockDim.x == 128` (16 rows/block) for large `n` (amortizes `x`
//   SMEM staging & reads by 4x and keeps 4 independent FP8 weight streams in flight per warp).



// Fast 1-warp-per-row argmax over `[rows, vocab]` BF16 logits for small `vocab <= 256`
// (used by FlashHead spherical K-means with `k in 2..=64`), bit-exact with `qwen4_argmax_bf16_rows`.
// Grid: ceil(rows / 8), Block: 256 (8 warps = 8 rows/CTA).


// PDL reduction of `[rows, stride]` (val, idx) partials from `rows_*_argmax` into `out_ids[rows]`.
// Grid: rows, Block: 256.

// Read-only verify variant of PLE dilated causal conv1d: reads `conv_in` without mutating it
// and writes each post-token state `r in 0..rows` to `conv_hist[r, 9, channels]`.
// Grid: ceil(channels / 256), Block: 256.


// 2-tap grouped dynamic convolution over 8 contiguous channels [c0 .. c0 + 7] (all inside
// conv group `c0 / conv_group`, `conv_group = 16`), bit-exact with `draft.cu`'s `conv_vec8`.
__device__ __forceinline__ void dflash2_conv_vec8(const __nv_bfloat16* x,
                                                  const __nv_bfloat16* coef, int side,
                                                  const float (&b0)[8], const float (&b1)[8],
                                                  int row, int c0, int hidden, int conv_group,
                                                  float (&out)[8]) {
    const int conv_groups = hidden / conv_group;
    const int conv_coeffs = 4 * conv_groups;  // 2 sides * 2 taps * conv_groups
    const __nv_bfloat16* d = coef + static_cast<uint64_t>(row) * conv_coeffs +
                             static_cast<uint64_t>(side) * (2 * conv_groups);
    const int g = c0 / conv_group;
    const float d0 = bf16_to_f32(d[g]);
    float x0[8];
    unpack_bf16x8_f32(
        *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(row) * hidden + c0), x0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = __fmul_rn(__fadd_rn(b0[i], d0), x0[i]);
    }
    if (row > 0) {
        const float d1 = bf16_to_f32(d[conv_groups + g]);
        float x1[8];
        unpack_bf16x8_f32(
            *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(row - 1) * hidden + c0), x1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = fmaf(__fadd_rn(b1[i], d1), x1[i], out[i]);
        }
    }
}

// Per-head standard RMSNorm (NO +1) rounded to BF16, then NeoX half-rotation RoPE with
// BF16 cosine/sine and BF16-rounded products/sums (matching `draft.cu`'s `kRopeBf16Ops`).
// Block: 64 threads (`head_dim = 128`, thread i rotates elements i and i + 64).
__device__ __forceinline__ void dflash2_norm_rope_head_128(const __nv_bfloat16* in,
                                                           __nv_bfloat16* out,
                                                           const __nv_bfloat16* weight,
                                                           const float* inv_freq, int pos,
                                                           float eps) {
    constexpr int kHeadDim = 128;
    constexpr int kHalf = 64;
    __shared__ float partial[2];
    const int i = threadIdx.x;
    const float x1 = bf16_to_f32(in[i]);
    const float x2 = bf16_to_f32(in[i + kHalf]);
    const float s = warp_sum(fmaf(x1, x1, x2 * x2));
    if ((i & 31) == 0) partial[i >> 5] = s;
    __syncthreads();
    const float inv = 1.0f / sqrtf((partial[0] + partial[1]) / static_cast<float>(kHeadDim) + eps);
    const float n1 = round_bf16_f32(__fmul_rn(__fmul_rn(x1, inv), bf16_to_f32(weight[i])));
    const float n2 = round_bf16_f32(__fmul_rn(__fmul_rn(x2, inv), bf16_to_f32(weight[i + kHalf])));
    double sin_d, cos_d;
    sincos(static_cast<double>(pos) * static_cast<double>(inv_freq[i]), &sin_d, &cos_d);
    const float sin_f = round_bf16_f32(static_cast<float>(sin_d));
    const float cos_f = round_bf16_f32(static_cast<float>(cos_d));
    out[i] = f32_to_bf16(
        __fsub_rn(round_bf16_f32(__fmul_rn(n1, cos_f)), round_bf16_f32(__fmul_rn(n2, sin_f))));
    out[i + kHalf] = f32_to_bf16(
        __fadd_rn(round_bf16_f32(__fmul_rn(n2, cos_f)), round_bf16_f32(__fmul_rn(n1, sin_f))));
}


// Copies a single-stream hidden state `[rows, hidden]` (e.g. `post_next_hc_mix` output)
// into tap slot `tap_idx` of `taps [rows, num_taps, hidden]`.
// Grid: (rows, 1, 1), Block: 256.


// Collapses 4-stream hyper-connection hidden state `[rows, hc_count, hidden]` via unweighted F32
// arithmetic mean into tap slot `tap_idx` of `taps [rows, num_taps, hidden]`.
// Grid: (rows, 1, 1), Block: 256.


// Standard RMSNorm for DFlash 2: `out = bf16((x_f32 * inv_rms) * w_f32)` (NO `+ 1.0f`).
// Grid: (rows, 1, 1), Block: 256.


// Builds DFlash 2 block input `[block_size, hidden]`:
// row 0 = raw `embed[*anchor_ptr]` (NO embed_norm), rows `1..block_size` = raw `embed[mask_token_id]`.
// Grid: (block_size, ceil(hidden / 256), 1), Block: 256.


// Builds DMTP dual-anchor block input `[block_size, hc_count, hidden]`:
// - row 0 = `embed[*anchor_ptr]`
// - row 1 = `bf16(embed[*t1_ptr] + t1_delta)` (low-rank MTP residual on T1 only)
// - rows `2..block_size` = `embed[mask_token_id]`
// Repeats each row across `hc_count` hyper-connection streams and writes
// `select_control[2] = *t1_ptr` so the candidate selector anchors on T1 with zero CPU sync.
// Grid: (block_size, ceil(hidden / 256), 1), Block: 256.


// DFlash 2 2-tap grouped dynamic convolution for `side` (0 = input mix, 1 = output mix).
// When `clip_abs > 0.0f`, clamps output elements to `[-clip_abs, clip_abs]` (for `clip_mlp_output`).
// `x`: BF16 `[rows, hidden]`, `coef`: BF16 `[rows, 4 * (hidden / conv_group)]`,
// `base_kernel`: BF16 `[2, 2, hidden]`, `out`: BF16 `[rows, hidden]`.
// Grid: (rows, 1, 1), Block: 256. Requires `hidden % 8 == 0` and `conv_group % 8 == 0`.


// DFlash 2 fused side-1 output convolution + residual add + standard RMSNorm (NO +1),
// bit-exact with `draft_conv_add_rms_norm` in `draft.cu`.
// Grid: (rows, 1, 1), Block: 256. Requires `hidden % 8 == 0` and `conv_group % 8 == 0`.


// DFlash 2 per-head standard RMSNorm + NeoX RoPE (head_dim = 128) + sliding ring KV store.
// When `q != nullptr`, norms + rotates Q heads in-place AND norms + rotates K & stores K/V.
// When `q == nullptr`, only norms + rotates K & stores K/V (context commit).
// Grid: (rows, (q != nullptr ? q_heads : 0) + kv_heads, 1), Block: 64.


// DFlash 2 sliding-window GQA block attention (`head_dim = 128`, `q_heads = 16`, `kv_heads = 2`,
// `sliding_window = 2048`, `ring_slots = 2056`).
// For anchor `P = *start_pos_ptr`, row `r in 0..rows` attends to `[max(0, P + r - (window - 1)), end_k)`
// where `end_k = causal_block ? (P + r + 1) : (P + rows)`.
// Each CTA processes up to 8 query rows for one Q-head (8x less K/V ring traffic than 1-row CTAs).
// 8 warps split the KV window in 16-token tiles with zero `__syncthreads()` inside the KV loop,
// using `cp.async` + `ldmatrix` + Tensor Core `mma_bf16_m16n8k16` for both `K @ Q^T` and split-BF16
// `V^T @ (P_hi + P_lo)^T` (15-bit mantissa accuracy on P, <1e-4 vs F32 CPU reference), followed by
// one cross-warp online-softmax merge in SMEM.
// Grid: (ceil(rows / 8), q_heads, 1), Block: 256.


// DMTP per-head Gemma `+1` RMSNorm + 64-dim partial NeoX RoPE (`head_dim = 256`,
// `rotary_percent = 0.25`) + sliding-ring or full KV store.
// When `q != nullptr`, norms + rotates Q heads in-place AND norms + rotates K & stores K/V.
// When `q == nullptr`, only norms + rotates K & stores K/V (context commit).
// Grid: (rows, (q != nullptr ? q_heads : 0) + kv_heads, 1), Block: 256.


// DMTP sliding-window or full GQA block attention (`head_dim = 256`, `kScale = 1/sqrt(256) = 0.0625`)
// with optional fused sigmoid output gate (`attn_out = attn * sigmoid(gate)`).
// 8 warps split the key range stride-8; each lane owns 8 contiguous dims (`uint4` coalesced loads).
// Grid: (rows, q_heads, 1), Block: 256.


// In-place output-space directional projection (abliteration):
//   y[row] <- y[row] - strength * sum_{r=0..rank-1} (b_r . y[row]) * b_r
// where `y` is `[rows, hidden]` BF16 and `basis` is `[rank, hidden]` F32 (row-major).
// Computing every dot product against the original `y[row]` guarantees exact
// `y - s * B (B^T y)` even if `B` is not strictly orthonormal.
// Grid: (rows, 1, 1), Block: 256.



// Gather (`to_slot == 0`: `packed[i] = ptr_table[slot_ids[i]]`) or scatter
// (`to_slot != 0`: `ptr_table[slot_ids[i]] = packed[packed_rows[i]]`) BF16 rows (`row_elems % 8 == 0`).
// Grid: (count, ceil((row_elems / 8) / 128)), Block: 128.


// Copy per-slot BF16 buffers (`row_elems % 8 == 0`): `dst_ptrs[s] = src_ptrs[s]` for `s = slot_ids[i]`.
// Grid: (count, ceil((row_elems / 8) / 128)), Block: 128.


// Pack `[root_tokens[i], draft_steps[0*batch + i], ..., draft_steps[(k-1)*batch + i]]` into
// `out_verify_tokens[i * (k + 1) + j]` on GPU so greedy batched drafting needs zero host syncs.
// Grid: 1, Block: 256.


// ===========================================================================
// Native Per-Row Symmetric INT8 Dense Projection Kernels (Ampere sm_80/sm_86,
// Ada sm_89, Blackwell sm_120a):
// - `qwen4_quantize_int8_rows`: per-row symmetric INT8 (`[-127, 127]`, F32 scale)
// - `qwen4_linear_int8_dp4a_1row`: multi-segment B=1 fused-SMEM-quant `dp4a` GEMV
// - `qwen4_lm_head_int8_argmax_1row`: fused B=1 K=2048 INT8 `dp4a` LM head + argmax
// - `qwen4_linear_int8_dp4a_rows`: multi-segment `m=1..=32` `dp4a` (bit-exact with m=1)
// - `qwen4_gemm_int8_tc_64x128`: native `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
// ===========================================================================

}  // namespace siphon_qwen4_mtp
