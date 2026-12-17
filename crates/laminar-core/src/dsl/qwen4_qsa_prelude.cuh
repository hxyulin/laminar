// Canonical Qwen 4 `qsa` device helpers for Laminar CUDA lowering.
// Lazily emitted once per translation unit when any kernel references `siphon_qwen4_qsa`.

namespace siphon_qwen4_qsa {

using namespace siphon_qwen4;

// Qwen 4 Qwen Sparse Attention (QSA) KV prep, indexer, staging, and sparse/dense GQA CUDA kernels.



// Per-32-element group FP8-E4M3 variant of `qwen4_qsa_prep_kv`: writes quantized K/V bytes
// (`[cap, num_kv_heads, 256]`) and BF16 group scales (`[cap, num_kv_heads, 8]`) to either GPU
// VRAM or page-locked, device-mapped host RAM (`HostMapped`).
// Grid: (rows, num_q_heads + num_kv_heads), Block: 256 (= head_dim = 8 warps of 32).

// Per-32-element group NVFP4 (E2M1) variant of `qwen4_qsa_prep_kv_fp8`: writes packed E2M1
// bytes (`[cap, num_kv_heads, 128]`, half of FP8) and BF16 group scales (`[cap, num_kv_heads, 8]`)
// to `HostMapped` RAM (or GPU VRAM), halving host RAM and PCIe transfer bytes.
// Grid: (rows, num_q_heads + num_kv_heads), Block: 256.


// Fused QSA `prep_kv_fp8` + `indexer_update_k` for dense decode/verify (`rows <= 8`, `!run_select`):
// adds 1 extra CTA (`bh == num_q_heads + num_kv_heads`, `r == 0`, `d < 128`) running exact
// sequential `qwen4_qsa_indexer_update_k`, eliminating the `aux_stream` fork/join and 10 kernel
// launches per step while preserving an unbroken PDL chain into QSA attention.
// Grid: (rows, num_q_heads + num_kv_heads + 1), Block: 256.
// FP8 compressed indexer key cache layout: 8 groups (32 tokens) per 1,056-byte superblock
// (33 exact 32-byte L2 sectors, 32-byte aligned):
//   bytes [0..1024):   8 x 128 E4M3 elements (128B per group, 16B aligned)
//   bytes [1024..1056): 8 x f32 per-group absmax/448 scales (32B sector)
// Total: 132 B/group = 33 B/tok/layer = 330 B/tok across 10 QSA layers (~1.94x smaller than BF16).
constexpr uint64_t kIdxFp8BlockBytes = 1056ull;

__device__ __forceinline__ uint4 e4m3x8_to_bf16x8(uint2 raw) {
    using siphon_quant::e4m3x2_to_bf16x2;
    return make_uint4(
        e4m3x2_to_bf16x2(raw.x & 0xffffu),
        e4m3x2_to_bf16x2(raw.x >> 16),
        e4m3x2_to_bf16x2(raw.y & 0xffffu),
        e4m3x2_to_bf16x2(raw.y >> 16));
}

template <bool kFp8Idx>
__device__ __forceinline__ void store_k_comp_group(
    void* __restrict__ k_comp_cache, int g, int d, float val, float* smem4) {
    if constexpr (!kFp8Idx) {
        reinterpret_cast<__nv_bfloat16*>(k_comp_cache)[static_cast<uint64_t>(g) * 128 + d] =
            f32_to_bf16(val);
    } else {
        const int warp = d >> 5;
        const int lane = d & 31;
        const float wm = warp_max(fabsf(val));
        if (lane == 0) smem4[warp] = wm;
        __syncthreads();
        const float gmax = fmaxf(fmaxf(smem4[0], smem4[1]), fmaxf(smem4[2], smem4[3]));
        const float scale = fmaxf(gmax * (1.0f / 448.0f), 1e-12f);
        const float inv_scale = 1.0f / scale;
        const uint64_t blk_off = static_cast<uint64_t>(g >> 3) * kIdxFp8BlockBytes;
        const int sub = g & 7;
        uint8_t* base = reinterpret_cast<uint8_t*>(k_comp_cache) + blk_off;
        base[static_cast<uint64_t>(sub) * 128 + d] = static_cast<uint8_t>(
            __nv_cvt_float_to_fp8(val * inv_scale, __NV_SATFINITE, __NV_E4M3));
        if (d == 0) {
            reinterpret_cast<float*>(base + 1024)[sub] = scale;
        }
    }
}

// Quantizes a single 128-dim BF16 leaf compressed indexer key into FP8 group `g`.
// Grid: 1, Block: 128.


template <bool kFp8Idx>
__device__ __forceinline__ void qsa_prep_kv_idx_k_fp8_body(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_proj_out,
    const __nv_bfloat16* v_proj_out, const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* __restrict__ q_norm_w, const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ idx_k_ln_w, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out, uint8_t* __restrict__ k_q_cache,
    __nv_bfloat16* __restrict__ k_s_cache, uint8_t* __restrict__ v_q_cache,
    __nv_bfloat16* __restrict__ v_s_cache, __nv_bfloat16* idx_tail,
    void* __restrict__ k_comp_cache, const int32_t* start_pos_ptr,
    const int32_t* rope_delta_ptr, int rows, int num_q_heads, int num_kv_heads, float eps,
    float rope_theta) {
    constexpr int kHeadDim = 256;
    constexpr int kIdxDim = 128;
    const int r = blockIdx.x;
    const int bh = blockIdx.y;
    const int d = threadIdx.x;
    if (r >= rows || d >= kHeadDim) return;

    const int kv_end = num_q_heads + num_kv_heads;
    const bool is_idx = (bh == kv_end);
    if (is_idx && r > 0) return;

    const float qnw = (bh < num_q_heads) ? (1.0f + bf16_to_f32(q_norm_w[d])) : 0.0f;
    const float knw =
        (bh >= num_q_heads && bh < kv_end) ? (1.0f + bf16_to_f32(k_norm_w[d])) : 0.0f;
    const float idx_k_ln =
        (is_idx && d < kIdxDim) ? (1.0f + bf16_to_f32(idx_k_ln_w[d])) : 0.0f;
    const double inv_freq =
        (d < 32) ? pow(static_cast<double>(rope_theta), -static_cast<double>(2 * d) / 64.0) : 0.0;
    pdl_wait();
    pdl_trigger();

    __shared__ float smem[8];
    __shared__ float rot_buf[64];
    const int start_pos = start_pos_ptr[0];
    const int rope_delta = (rope_delta_ptr != nullptr) ? rope_delta_ptr[0] : 0;

    if (is_idx) {
        const int warp = d >> 5;
        const int lane = d & 31;
        for (int rr = 0; rr < rows; ++rr) {
            const int pos = start_pos + rr;
            const int slot = pos & 3;
            if (d < kIdxDim) {
                idx_tail[slot * kIdxDim + d] =
                    idx_qk[static_cast<uint64_t>(rr) * (5 * kIdxDim) + 4 * kIdxDim + d];
            }
            if (slot == 3) {
                float km = 0.0f;
                if (d < kIdxDim) {
                    const float mean_v = 0.25f * (bf16_to_f32(idx_tail[0 * kIdxDim + d]) +
                                                  bf16_to_f32(idx_tail[1 * kIdxDim + d]) +
                                                  bf16_to_f32(idx_tail[2 * kIdxDim + d]) +
                                                  bf16_to_f32(idx_tail[3 * kIdxDim + d]));
                    km = bf16_to_f32(f32_to_bf16(mean_v));
                    const float wsum = warp_sum(km * km);
                    if (lane == 0) smem[warp] = wsum;
                }
                __syncthreads();
                float kn = 0.0f;
                if (d < kIdxDim) {
                    const float inv_rms =
                        rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
                    kn = bf16_to_f32(f32_to_bf16(km * inv_rms * idx_k_ln));
                    if (d < 64) rot_buf[d] = kn;
                }
                __syncthreads();
                const int g = pos >> 2;
                if (d < 32) {
                    double sd, cd;
                    sincos(static_cast<double>(g * 4 + rope_delta) * inv_freq, &sd, &cd);
                    const float s = static_cast<float>(sd);
                    const float c = static_cast<float>(cd);
                    const float x0 = rot_buf[d];
                    const float x1 = rot_buf[d + 32];
                    rot_buf[d] = fmaf(x0, c, -x1 * s);
                    rot_buf[d + 32] = fmaf(x1, c, x0 * s);
                }
                __syncthreads();
                if constexpr (!kFp8Idx) {
                    if (d < kIdxDim) {
                        reinterpret_cast<__nv_bfloat16*>(
                            k_comp_cache)[static_cast<uint64_t>(g) * kIdxDim + d] =
                            f32_to_bf16(d < 64 ? rot_buf[d] : kn);
                    }
                } else {
                    const float out_v = (d < kIdxDim) ? (d < 64 ? rot_buf[d] : kn) : 0.0f;
                    if (d < kIdxDim) {
                        const float wm = warp_max(fabsf(out_v));
                        if (lane == 0) smem[warp] = wm;
                    }
                    __syncthreads();
                    if (d < kIdxDim) {
                        const float gmax = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
                        const float scale = fmaxf(gmax * (1.0f / 448.0f), 1e-12f);
                        const uint64_t blk_off = static_cast<uint64_t>(g >> 3) * kIdxFp8BlockBytes;
                        const int sub = g & 7;
                        uint8_t* base = reinterpret_cast<uint8_t*>(k_comp_cache) + blk_off;
                        base[static_cast<uint64_t>(sub) * 128 + d] = static_cast<uint8_t>(
                            __nv_cvt_float_to_fp8(out_v / scale, __NV_SATFINITE, __NV_E4M3));
                        if (d == 0) reinterpret_cast<float*>(base + 1024)[sub] = scale;
                    }
                }
                __syncthreads();
            }
        }
        return;
    }

    const int pos = start_pos + r;
    float rope_s = 0.0f;
    float rope_c = 1.0f;
    if (d < 32) {
        double sd, cd;
        sincos(static_cast<double>(pos + rope_delta) * inv_freq, &sd, &cd);
        rope_s = static_cast<float>(sd);
        rope_c = static_cast<float>(cd);
    }

    if (bh < num_q_heads) {
        const uint64_t in_base =
            (static_cast<uint64_t>(r) * num_q_heads + bh) * (2 * kHeadDim);
        const uint64_t out_base = (static_cast<uint64_t>(r) * num_q_heads + bh) * kHeadDim;
        const float qv = bf16_to_f32(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + kHeadDim + d];

        const float inv_rms =
            rsqrtf(block_sum_256(qv * qv, smem) / static_cast<float>(kHeadDim) + eps);
        const float qn = bf16_to_f32(f32_to_bf16(qv * inv_rms * qnw));
        if (d < 64) rot_buf[d] = qn;
        __syncthreads();
        if (d < 32) {
            const float x0 = rot_buf[d];
            const float x1 = rot_buf[d + 32];
            rot_buf[d] = fmaf(x0, rope_c, -x1 * rope_s);
            rot_buf[d + 32] = fmaf(x1, rope_c, x0 * rope_s);
        }
        __syncthreads();
        q_out[out_base + d] = f32_to_bf16(d < 64 ? rot_buf[d] : qn);
    } else {
        const int kh = bh - num_q_heads;
        if (kh >= num_kv_heads) return;
        const int warp = d >> 5;
        const int lane = d & 31;
        const uint64_t in_base = (static_cast<uint64_t>(r) * num_kv_heads + kh) * kHeadDim;
        const uint64_t cache_base =
            (static_cast<uint64_t>(pos) * num_kv_heads + kh) * kHeadDim;
        const uint64_t scale_base = (static_cast<uint64_t>(pos) * num_kv_heads + kh) * 8;

        const float vv = bf16_to_f32(v_proj_out[in_base + d]);
        const float v_amax = warp_max(fabsf(vv));
        const __nv_bfloat16 v_s_bf16 = f32_to_bf16(fmaxf(v_amax / 448.0f, 1e-12f));
        const float v_s = fmaxf(bf16_to_f32(v_s_bf16), 1e-12f);
        v_q_cache[cache_base + d] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(vv / v_s, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) v_s_cache[scale_base + warp] = v_s_bf16;

        const float kv = bf16_to_f32(k_proj_out[in_base + d]);
        const float inv_rms =
            rsqrtf(block_sum_256(kv * kv, smem) / static_cast<float>(kHeadDim) + eps);
        const float kn = bf16_to_f32(f32_to_bf16(kv * inv_rms * knw));
        if (d < 64) rot_buf[d] = kn;
        __syncthreads();
        if (d < 32) {
            const float x0 = rot_buf[d];
            const float x1 = rot_buf[d + 32];
            rot_buf[d] = fmaf(x0, rope_c, -x1 * rope_s);
            rot_buf[d + 32] = fmaf(x1, rope_c, x0 * rope_s);
        }
        __syncthreads();
        const float kf = d < 64 ? rot_buf[d] : kn;
        const float k_amax = warp_max(fabsf(kf));
        const __nv_bfloat16 k_s_bf16 = f32_to_bf16(fmaxf(k_amax / 448.0f, 1e-12f));
        const float k_s = fmaxf(bf16_to_f32(k_s_bf16), 1e-12f);
        k_q_cache[cache_base + d] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(kf / k_s, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) k_s_cache[scale_base + warp] = k_s_bf16;
    }
}





// Fused QSA indexer query prep (`blockIdx.x < rows * 4`) + sequential key tail/group update
// (`blockIdx.x == rows * 4`) for small batches (`rows < 4`, decode/verify) in sparse mode.
// Saves 1 kernel launch + serial dependency per QSA layer while staying bit-exact.
// Grid: rows * 4 + 1, Block: 128.
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_prep_q_update_k_body(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ q_ln_w,
    const __nv_bfloat16* __restrict__ k_ln_w, __nv_bfloat16* __restrict__ q_idx_out,
    __nv_bfloat16* idx_tail, void* __restrict__ k_comp_cache,
    const int32_t* start_pos_ptr, const int32_t* rope_delta_ptr, int rows, float eps,
    float rope_theta) {
    constexpr int kDim = 128;
    const int bid = blockIdx.x;
    const int d = threadIdx.x;
    const int q_blocks = rows * 4;
    if (bid > q_blocks || d >= kDim) return;

    const float ln_w =
        1.0f + bf16_to_f32((bid < q_blocks) ? q_ln_w[d] : k_ln_w[d]);
    const double inv_freq =
        (d < 32) ? pow(static_cast<double>(rope_theta), -static_cast<double>(2 * d) / 64.0) : 0.0;
    pdl_wait();
    pdl_trigger();

    __shared__ float smem[4];
    __shared__ float rot_buf[64];
    const int start_pos = start_pos_ptr[0];
    const int rope_delta = (rope_delta_ptr != nullptr) ? rope_delta_ptr[0] : 0;
    const int warp = d >> 5;
    const int lane = d & 31;

    if (bid < q_blocks) {
        const int r = bid >> 2;
        const int h = bid & 3;
        const int pos = start_pos + r;
        const float qv = bf16_to_f32(idx_qk[static_cast<uint64_t>(r) * (5 * kDim) + h * kDim + d]);
        const float wsum = warp_sum(qv * qv);
        if (lane == 0) smem[warp] = wsum;
        __syncthreads();
        const float inv_rms = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
        const float qn = bf16_to_f32(f32_to_bf16(qv * inv_rms * ln_w));
        if (d < 64) rot_buf[d] = qn;
        __syncthreads();
        if (d < 32) {
            double sd, cd;
            sincos(static_cast<double>(pos + rope_delta) * inv_freq, &sd, &cd);
            const float rope_s = static_cast<float>(sd);
            const float rope_c = static_cast<float>(cd);
            const float x0 = rot_buf[d];
            const float x1 = rot_buf[d + 32];
            rot_buf[d] = fmaf(x0, rope_c, -x1 * rope_s);
            rot_buf[d + 32] = fmaf(x1, rope_c, x0 * rope_s);
        }
        __syncthreads();
        q_idx_out[static_cast<uint64_t>(bid) * kDim + d] = f32_to_bf16(d < 64 ? rot_buf[d] : qn);
    } else {
        for (int r = 0; r < rows; ++r) {
            const int pos = start_pos + r;
            const int slot = pos & 3;
            idx_tail[slot * kDim + d] =
                idx_qk[static_cast<uint64_t>(r) * (5 * kDim) + 4 * kDim + d];
            if (slot == 3) {
                const float mean_v = 0.25f * (bf16_to_f32(idx_tail[0 * kDim + d]) +
                                              bf16_to_f32(idx_tail[1 * kDim + d]) +
                                              bf16_to_f32(idx_tail[2 * kDim + d]) +
                                              bf16_to_f32(idx_tail[3 * kDim + d]));
                const float km = bf16_to_f32(f32_to_bf16(mean_v));
                const float wsum = warp_sum(km * km);
                if (lane == 0) smem[warp] = wsum;
                __syncthreads();
                const float inv_rms =
                    rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
                const float kn = bf16_to_f32(f32_to_bf16(km * inv_rms * ln_w));
                if (d < 64) rot_buf[d] = kn;
                __syncthreads();
                const int g = pos >> 2;
                if (d < 32) {
                    double sd, cd;
                    sincos(static_cast<double>(g * 4 + rope_delta) * inv_freq, &sd, &cd);
                    const float s = static_cast<float>(sd);
                    const float c = static_cast<float>(cd);
                    const float x0 = rot_buf[d];
                    const float x1 = rot_buf[d + 32];
                    rot_buf[d] = fmaf(x0, c, -x1 * s);
                    rot_buf[d + 32] = fmaf(x1, c, x0 * s);
                }
                __syncthreads();
                store_k_comp_group<kFp8Idx>(k_comp_cache, g, d, d < 64 ? rot_buf[d] : kn, smem);
                __syncthreads();
            }
        }
    }
}





// Prefill-optimized QSA Q/K/V prep (1 CTA per row, 8 warps, 1 warp per 256-dim head):
// computes FP64 RoPE sin/cos ONCE per row (18x fewer FP64 pow+sincos), uses coalesced uint4
// loads/stores & uint2 FP8 cache stores, and performs RMSNorm + partial RoPE via warp shuffles.
// Grid: (rows, 1, 1), Block: 256.


// Prefill-optimized QSA Q/K/V prep for NVFP4-g32 host/GPU KV cache (`128 B` per KV head).
// Grid: (rows, 1, 1), Block: 256.


// Prepares QSA indexer queries (`q_layernorm` + partial RoPE 64) into `q_idx_out [rows, 4, 128]`.
// Grid: rows * 4, Block: 128.


// Prefill-optimized QSA indexer query prep (1 CTA per row, 4 warps = 4 indexer heads):
// computes FP64 RoPE sin/cos ONCE per row (4x fewer FP64 pow+sincos), uses coalesced uint2
// loads/stores and warp-shuffle RMSNorm + partial RoPE.
// Grid: (rows, 1, 1), Block: 128.


// Parallel prefill QSA indexer key group compression (read-only on `idx_tail`):
// computes all completed 4-token groups `g in [start_pos >> 2, (start_pos + rows) >> 2)` in
// parallel across blocks. Follow with `qwen4_qsa_indexer_update_tail` to update `idx_tail`.
// Grid: (rows + 3) / 4, Block: 128.
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_update_k_groups_body(
    const __nv_bfloat16* __restrict__ idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const __nv_bfloat16* __restrict__ idx_tail, void* __restrict__ k_comp_cache,
    const int32_t* __restrict__ start_pos_ptr, const int32_t* rope_delta_ptr,
    const int32_t* mrope_t, const int32_t* mrope_h, const int32_t* mrope_w, int mrope_base,
    int rows, float eps, float rope_theta) {
    constexpr int kDim = 128;
    const int d = threadIdx.x;
    if (d >= kDim) return;

    const int start_pos = start_pos_ptr[0];
    const int rope_delta = (rope_delta_ptr != nullptr) ? rope_delta_ptr[0] : 0;
    const int g_start = start_pos >> 2;
    const int g_end = (start_pos + rows) >> 2;
    const int g = g_start + static_cast<int>(blockIdx.x);
    if (g >= g_end) return;

    __shared__ float smem[4];
    __shared__ float rot_buf[64];
    const int warp = d >> 5;
    const int lane = d & 31;

    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int pos = g * 4 + s;
        const __nv_bfloat16 v =
            pos < start_pos
                ? idx_tail[s * kDim + d]
                : idx_qk[static_cast<uint64_t>(pos - start_pos) * (5 * kDim) + 4 * kDim + d];
        sum += bf16_to_f32(v);
    }
    const float km = bf16_to_f32(f32_to_bf16(0.25f * sum));
    const float wsum = warp_sum(km * km);
    if (lane == 0) smem[warp] = wsum;
    __syncthreads();
    const float inv_rms = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
    const float kn = bf16_to_f32(f32_to_bf16(km * inv_rms * (1.0f + bf16_to_f32(k_ln_w[d]))));
    if (d < 64) rot_buf[d] = kn;
    __syncthreads();
    const int g_pos = g * 4;
    if (mrope_t != nullptr && g_pos >= mrope_base) {
        const int mi = g_pos - mrope_base;
        apply_partial_mrope_64(rot_buf, mrope_t[mi], mrope_h[mi], mrope_w[mi], rope_theta);
    } else {
        apply_partial_rope_64(rot_buf, g_pos + rope_delta, rope_theta);
    }
    __syncthreads();
    store_k_comp_group<kFp8Idx>(k_comp_cache, g, d, d < 64 ? rot_buf[d] : kn, smem);
}





// Updates `idx_tail[4, 128]` after `qwen4_qsa_indexer_update_k_groups` for `rows` tokens.
// Grid: 1, Block: 128.


// Scores all complete groups `g in 0..((pos + 1) / 4)` for each query row `r` when
// `num_complete > group_budget (512)`, and writes top-512 group IDs into `selected_groups[r, 512]`
// using an exact 4-pass 8-bit radix select over non-negative F32 scores.
// Grid: rows, Block: 256.


// Parallel multi-block QSA indexer scoring pass: tiles up to 8 query rows in SMEM and streams
// `k_comp_cache[g, 128]` with coalesced 16-lane `uint4` reads (256 B per half-warp).
// Fixed grid (`gridDim.x` capped independent of runtime `*start_pos_ptr`) for CUDA-graph safety.
// Grid: (g_blocks, ceil(rows / 8), 1), Block: 256 (16 half-warps of 16 lanes).
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_score_body(
    const __nv_bfloat16* q_idx, const void* k_comp_cache,
    float* __restrict__ score_scratch, const int32_t* start_pos_ptr, int row_offset,
    int rows, int group_budget, int max_groups) {
    pdl_wait();
    pdl_trigger();
    const int r_base = static_cast<int>(blockIdx.y) * 8;
    const int rb_cnt = min(8, rows - r_base);
    if (rb_cnt <= 0) return;

    const int start_pos = start_pos_ptr[0] + row_offset;
    const int max_complete = (start_pos + r_base + rb_cnt) >> 2;
    if (max_complete <= group_budget) return;

    __shared__ __align__(16) uint4 smem_q[8][4][16];
    const int tid = threadIdx.x;
    const int total_q_vecs = rb_cnt * 64;
    const uint4* q_base_ptr =
        reinterpret_cast<const uint4*>(q_idx + static_cast<uint64_t>(r_base) * 512);
    for (int i = tid; i < total_q_vecs; i += 256) {
        const int rr = i >> 6;
        const int h = (i >> 4) & 3;
        const int v = i & 15;
        smem_q[rr][h][v] = q_base_ptr[i];
    }
    __syncthreads();

    constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const unsigned hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const int g_stride = static_cast<int>(gridDim.x) * 16;
    const uint64_t pol = siphon_ptx::evict_first_policy();

    for (int g = static_cast<int>(blockIdx.x) * 16 + hw; g < max_complete; g += g_stride) {
        uint4 kv;
        float g_scale = 1.0f;
        if constexpr (!kFp8Idx) {
            kv = load_kv_u4_evict_256b(
                reinterpret_cast<const uint4*>(
                    reinterpret_cast<const __nv_bfloat16*>(k_comp_cache) +
                    static_cast<uint64_t>(g) * 128) +
                    hl,
                pol);
        } else {
            const uint64_t blk_off = static_cast<uint64_t>(g >> 3) * kIdxFp8BlockBytes;
            const int sub = g & 7;
            const uint8_t* base = reinterpret_cast<const uint8_t*>(k_comp_cache) + blk_off;
            const uint2 raw = load_kv_u2_evict(
                base + static_cast<uint64_t>(sub) * 128 + hl * 8, pol);
            kv = e4m3x8_to_bf16x8(raw);
            if (hl == 0) {
                g_scale = reinterpret_cast<const float*>(base + 1024)[sub];
            }
        }
        for (int rr = 0; rr < rb_cnt; ++rr) {
            float d0 = dot8_bf16_u4(smem_q[rr][0][hl], kv, 0.0f);
            float d1 = dot8_bf16_u4(smem_q[rr][1][hl], kv, 0.0f);
            float d2 = dot8_bf16_u4(smem_q[rr][2][hl], kv, 0.0f);
            float d3 = dot8_bf16_u4(smem_q[rr][3][hl], kv, 0.0f);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(hw_mask, d0, off, 16);
                d1 += __shfl_xor_sync(hw_mask, d1, off, 16);
                d2 += __shfl_xor_sync(hw_mask, d2, off, 16);
                d3 += __shfl_xor_sync(hw_mask, d3, off, 16);
            }
            if (hl == 0) {
                const int r = r_base + rr;
                const int r_complete = (start_pos + r + 1) >> 2;
                if (r_complete > group_budget && g < r_complete) {
                    const float sc =
                        (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) *
                        (kScale * g_scale);
                    score_scratch[static_cast<uint64_t>(r) * max_groups + g] = sc;
                }
            }
        }
    }
}





// Tensor Core QSA indexer scoring pass (`mma.m16n8k16`) for prefill (`rows >= 16`):
// 1 CTA = 4 warps = 16 query rows (`64` Q vectors `[16, 4, 128]`) x 64 key groups per step.
// Each warp keeps its 4 query rows (`16 x 128` Q) resident in 32 registers across the entire
// key-group sweep, streams `K[64, 128]` through 17.4 KiB SMEM, and fuses ReLU + 4-head sum
// in registers via 2 warp shuffles (`xor 4`, `xor 8`).
// Grid: (g_blocks, ceil(rows / 16), 1), Block: 128.
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_score_tc_body(
    const __nv_bfloat16* __restrict__ q_idx, const void* __restrict__ k_comp_cache,
    float* __restrict__ score_scratch, const int32_t* __restrict__ start_pos_ptr, int row_offset,
    int rows, int group_budget, int max_groups) {
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_ptx::smem_addr;

    const int r_base = static_cast<int>(blockIdx.y) * 16;
    const int rb_cnt = min(16, rows - r_base);
    if (rb_cnt <= 0) return;

    const int start_pos = start_pos_ptr[0] + row_offset;
    const int max_complete = (start_pos + r_base + rb_cnt) >> 2;
    if (max_complete <= group_budget) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gr = lane >> 2;  // 0..7
    const int t = lane & 3;    // 0..3

    // Shared 17.4 KiB staging tile: first loads Q[64, 128] into per-warp registers, then
    // streams K[64, 128] tiles across the key-group sweep (stride 136 = bank-conflict-free).
    __shared__ __align__(16) __nv_bfloat16 s_buf[64][136];
    __shared__ float s_kscale[kFp8Idx ? 64 : 1];

    const int total_q_rows = rb_cnt * 4;
#pragma unroll
    for (int i = tid; i < 64 * 16; i += 128) {
        const int qr = i >> 4;
        const int qv = i & 15;
        reinterpret_cast<uint4*>(s_buf[qr])[qv] =
            (qr < total_q_rows)
                ? reinterpret_cast<const uint4*>(
                      q_idx + static_cast<uint64_t>(r_base * 4 + qr) * 128)[qv]
                : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    uint32_t q_reg[8][4];
    const int q_ldm_row = warp * 16 + (lane & 15);
    const int q_ldm_col_off = (lane >> 4) * 8;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldmatrix_x4(q_reg[ks], smem_addr(&s_buf[q_ldm_row][ks * 16 + q_ldm_col_off]));
    }
    __syncthreads();

    constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)
    const int k_ldm_row_off = ((lane >> 4) * 8) + (lane & 7);
    const int k_ldm_col_off = ((lane >> 3) & 1) * 8;
    const int g_stride = static_cast<int>(gridDim.x) * 64;

    const int r_lo = r_base + warp * 4 + (gr >> 2);
    const int r_hi = r_lo + 2;
    const int rc_lo = (r_lo < rows) ? ((start_pos + r_lo + 1) >> 2) : 0;
    const int rc_hi = (r_hi < rows) ? ((start_pos + r_hi + 1) >> 2) : 0;
    const bool en_lo = (r_lo < rows) && (rc_lo > group_budget);
    const bool en_hi = (r_hi < rows) && (rc_hi > group_budget);

    auto reduce4 = [](float v) -> float {
        v = fmaxf(0.0f, v);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        return v * kScale;
    };

    for (int g_base = static_cast<int>(blockIdx.x) * 64; g_base < max_complete;
         g_base += g_stride) {
        if constexpr (!kFp8Idx) {
#pragma unroll
            for (int i = tid; i < 64 * 16; i += 128) {
                const int kg = i >> 4;
                const int kv = i & 15;
                const int g_idx = g_base + kg;
                reinterpret_cast<uint4*>(s_buf[kg])[kv] =
                    (g_idx < max_complete)
                        ? reinterpret_cast<const uint4*>(
                              reinterpret_cast<const __nv_bfloat16*>(k_comp_cache) +
                              static_cast<uint64_t>(g_idx) * 128)[kv]
                        : make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            if (tid < 64) {
                const int g_idx = g_base + tid;
                if (g_idx < max_complete) {
                    const uint64_t blk_off = static_cast<uint64_t>(g_idx >> 3) * kIdxFp8BlockBytes;
                    s_kscale[tid] = reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(k_comp_cache) + blk_off + 1024)[g_idx & 7];
                } else {
                    s_kscale[tid] = 0.0f;
                }
            }
#pragma unroll
            for (int i = tid; i < 64 * 16; i += 128) {
                const int kg = i >> 4;
                const int kv = i & 15;
                const int g_idx = g_base + kg;
                uint4 dst_v = make_uint4(0u, 0u, 0u, 0u);
                if (g_idx < max_complete) {
                    const uint64_t blk_off = static_cast<uint64_t>(g_idx >> 3) * kIdxFp8BlockBytes;
                    const uint8_t* base =
                        reinterpret_cast<const uint8_t*>(k_comp_cache) + blk_off;
                    const uint2 raw = reinterpret_cast<const uint2*>(
                        base + static_cast<uint64_t>(g_idx & 7) * 128)[kv];
                    dst_v = e4m3x8_to_bf16x8(raw);
                }
                reinterpret_cast<uint4*>(s_buf[kg])[kv] = dst_v;
            }
        }
        __syncthreads();

#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int k_row = nb * 16 + k_ldm_row_off;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b[4];
                ldmatrix_x4(b, smem_addr(&s_buf[k_row][ks * 16 + k_ldm_col_off]));
                mma_bf16_m16n8k16(d0, q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b[0],
                                  b[1]);
                mma_bf16_m16n8k16(d1, q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b[2],
                                  b[3]);
            }
            const float s00 = reduce4(d0[0]);
            const float s01 = reduce4(d0[1]);
            const float s02 = reduce4(d0[2]);
            const float s03 = reduce4(d0[3]);
            const float s10 = reduce4(d1[0]);
            const float s11 = reduce4(d1[1]);
            const float s12 = reduce4(d1[2]);
            const float s13 = reduce4(d1[3]);

            if ((gr & 3) == 0) {
                const int lg0 = nb * 16 + 2 * t;
                const int lg1 = lg0 + 8;
                const int g0 = g_base + lg0;
                const int g1 = g_base + lg1;
                const float sc_g0 = kFp8Idx ? s_kscale[lg0] : 1.0f;
                const float sc_g0p = kFp8Idx ? s_kscale[lg0 + 1] : 1.0f;
                const float sc_g1 = kFp8Idx ? s_kscale[lg1] : 1.0f;
                const float sc_g1p = kFp8Idx ? s_kscale[lg1 + 1] : 1.0f;
                if (en_lo) {
                    float* dst = score_scratch + static_cast<uint64_t>(r_lo) * max_groups;
                    if (g0 < rc_lo) dst[g0] = s00 * sc_g0;
                    if (g0 + 1 < rc_lo) dst[g0 + 1] = s01 * sc_g0p;
                    if (g1 < rc_lo) dst[g1] = s10 * sc_g1;
                    if (g1 + 1 < rc_lo) dst[g1 + 1] = s11 * sc_g1p;
                }
                if (en_hi) {
                    float* dst = score_scratch + static_cast<uint64_t>(r_hi) * max_groups;
                    if (g0 < rc_hi) dst[g0] = s02 * sc_g0;
                    if (g0 + 1 < rc_hi) dst[g0 + 1] = s03 * sc_g0p;
                    if (g1 < rc_hi) dst[g1] = s12 * sc_g1;
                    if (g1 + 1 < rc_hi) dst[g1 + 1] = s13 * sc_g1p;
                }
            }
        }
        __syncthreads();
    }
}





// 1024-thread exact 4-pass 8-bit MSB-first radix top-k over pre-computed `score_scratch[r, :]`,
// using parallel 8-warp reverse bucket scan (eliminating 4x256 serial loops) and register key
// caching for `num_complete <= 4096` (up to 16K context).
// Grid: rows, Block: 1024.


// Causal GQA (`16Q / 2KV, head_dim = 256`) + fused `* sigmoid(gate)`.
// Supports both dense mode (`num_complete <= group_budget`) and sparse indexed mode
// (`selected_groups[r, 512]` + tail tokens).
// 8 warps split the KV dimension stride-8 with ZERO `__syncthreads()` inside the KV loop;
// each lane holds 8 contiguous head dims (`uint4` vectorized K/V loads), followed by one
// cross-warp online-softmax merge at the end.
// Grid: (rows, num_q_heads), Block: 256.


// Per-32-element group FP8-E4M3 variant of `qwen4_qsa_attention`: reads 256-byte coalesced
// FP8 K/V vectors (`uint2` per lane) + BF16 group scales from GPU VRAM or `HostMapped` RAM.
// Grid: (rows, num_q_heads), Block: 256.


// Deduplicates `selected_groups[rows, group_budget]` (for `rows <= 8`, `group_budget <= 512`,
// so at most 4096 entries) into `unique_groups[0..U]` and writes remapped slot indices into
// `remapped_sel[rows, group_budget]`. When any row in the tile is dense (`min_complete <= budget`),
// sets `*num_unique_out = 0` to signal contiguous staging of `[0..start_pos + rows)`.
// Grid: 1, Block: 256.


// Wide lock-free epoch-stamped group deduplication for prefill (`rows` up to 256, `rows * 512`
// up to 131,072 entries). Uses `epoch_stamp[max_groups]` + `group_to_slot[max_groups]` in device
// memory so there is no 48 KiB SMEM hash-table limit and no per-tile memset.
// Grid: 1, Block: 1024.


// Copies active FP8-g32 K/V tokens from `HostMapped` pinned host RAM into a small reusable GPU
// staging buffer so `qwen4_qsa_attention_fp8_staged` hits GPU L2 across all Q heads and rows.
// Requires `num_kv_heads == 2, head_dim == 256` (512 B = 32 uint4 per token; 32 B = 2 uint4 scales).
// Grid: 256, Block: 256 (8 warps/block).


// NVFP4-g32 Host-KV staging kernel: reads packed 4-bit E2M1 K/V from `HostMapped` RAM at HALF
// the PCIe bandwidth (`256 B/tok` vs `512 B/tok` for FP8), unpacks E2M1 -> bit-exact E4M3 in
// registers via 4-instruction PRMT, and writes `QsaHostStage`'s existing FP8 GPU staging buffers.
// Grid: 256, Block: 256 (8 warps/block).


// Staged GPU-L2 variant of `qwen4_qsa_attention_fp8` reading from `qwen4_qsa_stage_kv_fp8`'s
// compact device staging buffer.
// Grid: (rows, num_q_heads), Block: 256.



template <int kGqaHeads>
__device__ __forceinline__ void qsa_attention_fp8_gqa_impl(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_q_buf, const __nv_bfloat16* __restrict__ k_s_buf,
    const uint8_t* __restrict__ v_q_buf, const __nv_bfloat16* __restrict__ v_s_buf,
    const int32_t* __restrict__ selected_groups, const int32_t* __restrict__ remapped_sel,
    const int32_t* __restrict__ num_unique_dev, __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ start_pos_ptr, int row_offset, int rows, int num_q_heads,
    int num_kv_heads, int group_budget) {
    constexpr int kHeadDim = 256;
    constexpr float kScale = 0.0625f;  // 1 / sqrt(256)
    const int r = static_cast<int>(blockIdx.x);
    const int q_group = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    if (r >= rows) return;

    const int q_per_kv = num_q_heads / num_kv_heads;
    const int groups_per_kv = q_per_kv / kGqaHeads;
    const int kh = q_group / groups_per_kv;
    const int qh = q_group * kGqaHeads + warp;
    if (qh >= num_q_heads) return;

    const int start_pos = start_pos_ptr[0] + row_offset;
    const int min_complete = (start_pos + 1) >> 2;
    const bool staged_sparse = (num_unique_dev != nullptr) && (min_complete > group_budget);
    const int pos = start_pos + r;
    const int num_complete = (pos + 1) >> 2;
    const bool sparse = num_complete > group_budget;
    const int total_keys = sparse ? (group_budget * 4 + ((pos + 1) & 3)) : (pos + 1);
    const int32_t* sel =
        sparse ? ((staged_sparse ? remapped_sel : selected_groups) +
                  static_cast<uint64_t>(r) * group_budget)
               : nullptr;
    const int tail_stage_base =
        staged_sparse ? (num_unique_dev[0] * 4 + (num_complete - min_complete) * 4)
                      : (num_complete * 4);

    const uint64_t q_row_base = (static_cast<uint64_t>(r) * num_q_heads + qh) * kHeadDim;
    const uint4 q_vec = reinterpret_cast<const uint4*>(q + q_row_base)[lane];
    const float q_r[8] = {
        bf16_lo(q_vec.x) * kScale, bf16_hi(q_vec.x) * kScale,
        bf16_lo(q_vec.y) * kScale, bf16_hi(q_vec.y) * kScale,
        bf16_lo(q_vec.z) * kScale, bf16_hi(q_vec.z) * kScale,
        bf16_lo(q_vec.w) * kScale, bf16_hi(q_vec.w) * kScale,
    };

    // Bank-conflict-free transposed SMEM tile: [token][elem_in_lane][lane].
    __shared__ float s_k[kGqaHeads][8][32];
    __shared__ float s_v[kGqaHeads][8][32];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int base = 0; base < total_keys; base += kGqaHeads) {
        const int idx = base + warp;
        if (idx < total_keys) {
            int k_pos;
            if (!sparse) {
                k_pos = idx;
            } else if (idx < group_budget * 4) {
                k_pos = sel[idx >> 2] * 4 + (idx & 3);
            } else {
                k_pos = tail_stage_base + (idx - group_budget * 4);
            }
            const uint64_t head_idx = static_cast<uint64_t>(k_pos) * num_kv_heads + kh;
            const uint64_t kv_base = head_idx * kHeadDim;
            const uint64_t s_off = head_idx * 8 + grp;

            const uint2 kq = reinterpret_cast<const uint2*>(k_q_buf + kv_base)[lane];
            const float ks = bf16_to_f32(k_s_buf[s_off]);
            const float2 k0 = e4m3x2_to_float2(kq.x & 0xffffu);
            const float2 k1 = e4m3x2_to_float2(kq.x >> 16);
            const float2 k2 = e4m3x2_to_float2(kq.y & 0xffffu);
            const float2 k3 = e4m3x2_to_float2(kq.y >> 16);
            s_k[warp][0][lane] = k0.x * ks;
            s_k[warp][1][lane] = k0.y * ks;
            s_k[warp][2][lane] = k1.x * ks;
            s_k[warp][3][lane] = k1.y * ks;
            s_k[warp][4][lane] = k2.x * ks;
            s_k[warp][5][lane] = k2.y * ks;
            s_k[warp][6][lane] = k3.x * ks;
            s_k[warp][7][lane] = k3.y * ks;

            const uint2 vq = reinterpret_cast<const uint2*>(v_q_buf + kv_base)[lane];
            const float vs = bf16_to_f32(v_s_buf[s_off]);
            const float2 v0 = e4m3x2_to_float2(vq.x & 0xffffu);
            const float2 v1 = e4m3x2_to_float2(vq.x >> 16);
            const float2 v2 = e4m3x2_to_float2(vq.y & 0xffffu);
            const float2 v3 = e4m3x2_to_float2(vq.y >> 16);
            s_v[warp][0][lane] = v0.x * vs;
            s_v[warp][1][lane] = v0.y * vs;
            s_v[warp][2][lane] = v1.x * vs;
            s_v[warp][3][lane] = v1.y * vs;
            s_v[warp][4][lane] = v2.x * vs;
            s_v[warp][5][lane] = v2.y * vs;
            s_v[warp][6][lane] = v3.x * vs;
            s_v[warp][7][lane] = v3.y * vs;
        }
        __syncthreads();

        const int valid = min(kGqaHeads, total_keys - base);
        float dots[kGqaHeads];
        float m_new = m_i;
#pragma unroll
        for (int t = 0; t < kGqaHeads; ++t) {
            if (t < valid) {
                float dot = q_r[0] * s_k[t][0][lane];
                dot = fmaf(q_r[1], s_k[t][1][lane], dot);
                dot = fmaf(q_r[2], s_k[t][2][lane], dot);
                dot = fmaf(q_r[3], s_k[t][3][lane], dot);
                dot = fmaf(q_r[4], s_k[t][4][lane], dot);
                dot = fmaf(q_r[5], s_k[t][5][lane], dot);
                dot = fmaf(q_r[6], s_k[t][6][lane], dot);
                dot = fmaf(q_r[7], s_k[t][7][lane], dot);
                dot = warp_sum(dot);
                dots[t] = dot;
                m_new = fmaxf(m_new, dot);
            }
        }
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        l_i *= alpha;
#pragma unroll
        for (int j = 0; j < 8; ++j) o_r[j] *= alpha;
#pragma unroll
        for (int t = 0; t < kGqaHeads; ++t) {
            if (t < valid) {
                const float p = expf(dots[t] - m_new);
                l_i += p;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o_r[j] = fmaf(p, s_v[t][j][lane], o_r[j]);
                }
            }
        }
        m_i = m_new;
        __syncthreads();
    }

    const float inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f;
    const uint4 g_vec = reinterpret_cast<const uint4*>(gate + q_row_base)[lane];
    auto pack2 = [inv_l](float a, float b, uint32_t gpair) -> uint32_t {
        const __nv_bfloat16 ba = f32_to_bf16((a * inv_l) * sigmoidf_fast(bf16_lo(gpair)));
        const __nv_bfloat16 bb = f32_to_bf16((b * inv_l) * sigmoidf_fast(bf16_hi(gpair)));
        const uint16_t ua = *reinterpret_cast<const uint16_t*>(&ba);
        const uint16_t ub = *reinterpret_cast<const uint16_t*>(&bb);
        return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
    };
    uint4 out_vec;
    out_vec.x = pack2(o_r[0], o_r[1], g_vec.x);
    out_vec.y = pack2(o_r[2], o_r[3], g_vec.y);
    out_vec.z = pack2(o_r[4], o_r[5], g_vec.z);
    out_vec.w = pack2(o_r[6], o_r[7], g_vec.w);
    reinterpret_cast<uint4*>(attn_out + q_row_base)[lane] = out_vec;
    pdl_trigger();
}


// GQA-4 shared-KV FP8 QSA attention (4 Q-heads per CTA sharing dequantized K/V tiles in SMEM).
// Works for both staged host KV (`num_unique_dev != nullptr`) and direct GPU FP8 KV (`nullptr`).
// Grid: (rows, num_q_heads / 4), Block: 128.


// Hybrid FP8-Score (`m16n8k32`) + Lifted-BF16-Value (`m16n8k16`) GQA-8 FP8 QSA attention:
// - Quantizes Q[8, 256] once per CTA per 32-dim scale group into E4M3 (`s_q_u32`).
// - Score GEMM uses coalesced `uint4` (`ldg.128`) K_fp8 prefetch into XOR-swizzled SMEM +
//   `ldmatrix.x4` + FP8 `mma.sync.aligned.m16n8k32` (ZERO K dequant, 2x Tensor Core rate).
// - Value GEMM uses coalesced `uint4` V_fp8 prefetch + single-HMUL2 lifted `e4m3x2_to_bf16x2_scaled`
//   + `ldmatrix.x4.trans` + `m16n8k16`.
// Works for both staged host KV (`num_unique_dev != nullptr`) and direct GPU FP8 KV (`nullptr`),
// and compiles cleanly on both sm_89 and sm_120a with 0 spills.
// Grid: (rows, num_kv_heads), Block: 128 (4 warps).


// Multi-query (8 adjacent query rows / CTA) group-union sparse QSA FP8 attention for GQA-8
// (`num_q_heads = 16, num_kv_heads = 2, head_dim = 256, compress_ratio = 4`):
// - Each of the 8 warps owns 1 complete query row (`r = r_block * 8 + warp`, 8 GQA heads) ->
//   ZERO cross-warp merge epilogue, identical grid (`ceil(rows / 8), 2`) to `dense_gqa8`.
// - Builds an exact 8-bit per-group union mask across the 8 adjacent queries in 512-group
//   windows (`2,048` tokens/window, streaming arbitrarily long contexts), sharing K/V loads
//   and native hardware `cvt.rn.f16x2.e4m3x2` dequants across all 8 queries (up to 8x less
//   L2/DRAM + dequant work) and running 2x peak F16-acc FP16-MMA (`m16n8k16.f16.f16.f16.f16`).
// - Works for both staged host KV (`num_unique_dev != nullptr`) and direct GPU FP8 KV (`nullptr`),
//   and fits in 49,108 B static SMEM (< 48 KiB -> 2 CTAs/SM) with 0 spills on sm_89 and sm_120a.
// Grid: (ceil(rows / 8), num_kv_heads), Block: 256 (8 warps).

template <int kBr, bool kRegQ>
__device__ __forceinline__ void qsa_attention_fp8_sparse_gqa8_impl(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_q_buf, const __nv_bfloat16* __restrict__ k_s_buf,
    const uint8_t* __restrict__ v_q_buf, const __nv_bfloat16* __restrict__ v_s_buf,
    const int32_t* __restrict__ selected_groups, const int32_t* __restrict__ remapped_sel,
    const int32_t* __restrict__ num_unique_dev, __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ start_pos_ptr, int row_offset, int rows, int num_q_heads,
    int num_kv_heads, int group_budget) {
    static_assert(kBr == 4 || kBr == 8, "kBr must be 4 or 8");
    using siphon_ptx::ldmatrix_x2;
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::ldmatrix_x4_trans;
    using siphon_ptx::smem_addr;

    constexpr int kHeadDim = 256;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr int kWinGroups = (kBr == 8) ? 4096 : 8192;
    constexpr int kKvBufs = kRegQ ? 2 : 1;

    const int r_block = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (kh >= num_kv_heads) return;

    const int warp = tid >> 5;  // 0..kBr-1 -> query row `r = r_block * kBr + warp`
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r_base = r_block * kBr;
    const int r = r_base + warp;
    const int q_head_base = kh * 8;

    const int start_pos = start_pos_ptr[0] + row_offset;
    const int min_complete = (start_pos + 1) >> 2;
    const bool staged_sparse = (num_unique_dev != nullptr) && (min_complete > group_budget);
    const int num_unique = staged_sparse ? num_unique_dev[0] : 0;
    const int cta_rows_end = min(r_base + kBr, rows);
    const int max_grp_idx = staged_sparse ? num_unique : ((start_pos + cta_rows_end) >> 2);

    const int pos = start_pos + r;
    const int num_complete = (pos + 1) >> 2;
    const bool sparse_w = (r < rows) && (num_complete > group_budget);
    const int32_t* sel_w =
        sparse_w ? ((staged_sparse ? remapped_sel : selected_groups) +
                    static_cast<uint64_t>(r) * group_budget)
                 : nullptr;

    // - kRegQ == true (`q4_gqa8` on sm_120a): register-resident Q (0 Q SMEM, 0 Q ldmatrix) +
    //   double-buffered 0-bank-conflict XOR-swizzled s_kv_f16[2][32][128] (22.2 KiB SMEM -> 3
    //   CTAs/SM + large L1, 5 barriers/tile).
    // - kRegQ == false (`q8_gqa8` / sm_89 `q4_gqa8`): SMEM s_q_f16 + s_kv_f16 (0-bank-conflict
    //   XOR-swizzled [1][32][128] on sm_120a; 16B-padded [1][32][136] on sm_89/sm_86 for
    //   compile-time immediate ldmatrix offsets -> 0 bytes stack / 0 spills across all arches).
#if SIPHON_SM89
    constexpr bool kSwizKv = (kBr == 4);
    constexpr int kKvRowElems = (kBr == 4) ? 128 : 136;
#else
    constexpr bool kSwizKv = true;
    constexpr int kKvRowElems = 128;
#endif
    __shared__ __align__(16) __half s_q_f16[kRegQ ? 1 : kBr][kRegQ ? 1 : 8][kRegQ ? 8 : 264];
    __shared__ __align__(16) __half s_kv_f16[kKvBufs][32][kKvRowElems];
    __shared__ __align__(16) __half s_ks[32][8];
    __shared__ __align__(16) __half s_vs[32][8];
    __shared__ uint32_t s_mask_u32[1024];
    __shared__ uint32_t s_batch[136];
    __shared__ int32_t s_kpos[32];
    __shared__ uint8_t s_kmask[32];
    __shared__ int s_warp_cnt[4];
    __shared__ uint32_t s_slice_mask[2];
    __shared__ int s_tail_cnt;
    // Park per-warp online-softmax state in SMEM on sm_89 `q8_gqa8` (256 threads -> 128-reg cap;
    // m_h/l_h are uniform across all 8 lanes sharing `t = lane & 3`, so only 512 B SMEM is needed,
    // keeping total SMEM <= 48.9 KiB for 2 CTAs/SM while eliminating all stack spills).
#if SIPHON_SM89
    constexpr bool kSmemML = (kBr == 8);
#else
    constexpr bool kSmemML = false;
#endif
    __shared__ float s_ml[kSmemML ? kBr : 1][kSmemML ? 4 : 1][4];

    // 0-bank-conflict XOR swizzle on 16-byte chunks c in 0..15 for BOTH STS.128 and ldmatrix:
    // - kBr == 4: 8 lanes cover 2 adjacent tokens (v_tok & 1) x 4 chunks {0,4,8,12}, so shifting
    //   the upper half (c >= 8) by bit 1 (`<< 1`) keeps all 32 SMEM banks disjoint (0 conflicts).
    // - kBr == 8: 8 lanes cover 1 token x 8 even chunks {0,2,4,6,8,10,12,14}, so shifting c >= 8
    //   by bit 0 keeps all 32 SMEM banks disjoint (0 conflicts).
    auto swiz_kv = [](int tok, int c) -> int {
        if constexpr (!kSwizKv) {
            (void)tok;
            return c;
        } else if constexpr (kBr == 4) {
            return c ^ (((c >> 3) & 1) << 1) ^ (tok & 7);
        } else {
            return c ^ ((c >> 3) & 1) ^ (tok & 7);
        }
    };

    uint32_t q_reg[kRegQ ? 16 : 1][2];
    if constexpr (kRegQ) {
        if (r < rows) {
            const uint64_t q_h_base =
                (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + g)) * kHeadDim;
            const uint32_t* const q_u32 = reinterpret_cast<const uint32_t*>(q + q_h_base);
#pragma unroll
            for (int sk = 0; sk < 16; ++sk) {
                q_reg[sk][0] = bf16x2_to_f16x2_scaled_sm89(q_u32[sk * 8 + t], 0.0625f);
                q_reg[sk][1] = bf16x2_to_f16x2_scaled_sm89(q_u32[sk * 8 + 4 + t], 0.0625f);
            }
        } else {
#pragma unroll
            for (int sk = 0; sk < 16; ++sk) {
                q_reg[sk][0] = 0u;
                q_reg[sk][1] = 0u;
            }
        }
    } else {
        q_reg[0][0] = 0u;
        q_reg[0][1] = 0u;
        if (r < rows) {
            const uint64_t q_group_base =
                (static_cast<uint64_t>(r) * num_q_heads + q_head_base) * kHeadDim;
#pragma unroll
            for (int h_loc = 0; h_loc < 8; ++h_loc) {
                const uint4 qv =
                    reinterpret_cast<const uint4*>(q + q_group_base + h_loc * kHeadDim)[lane];
                reinterpret_cast<uint4*>(s_q_f16[warp][h_loc])[lane] = make_uint4(
                    bf16x2_to_f16x2_scaled_sm89(qv.x, 0.0625f),
                    bf16x2_to_f16x2_scaled_sm89(qv.y, 0.0625f),
                    bf16x2_to_f16x2_scaled_sm89(qv.z, 0.0625f),
                    bf16x2_to_f16x2_scaled_sm89(qv.w, 0.0625f));
            }
        }
    }

    float m_h[2] = {-FLT_MAX, -FLT_MAX};
    float l_h[2] = {0.0f, 0.0f};
    if constexpr (kSmemML) {
        if (g == 0) {
            s_ml[warp][t][0] = -FLT_MAX;
            s_ml[warp][t][1] = -FLT_MAX;
            s_ml[warp][t][2] = 0.0f;
            s_ml[warp][t][3] = 0.0f;
        }
        __syncwarp();
    }
    float o_acc[16][4];
#pragma unroll
    for (int dk = 0; dk < 16; ++dk) {
        o_acc[dk][0] = 0.0f;
        o_acc[dk][1] = 0.0f;
        o_acc[dk][2] = 0.0f;
        o_acc[dk][3] = 0.0f;
    }

    const uint8_t my_bit = static_cast<uint8_t>(1u << warp);
    const int v_tok = (kBr == 8) ? (tid >> 3) : (tid >> 2);
    const int v_chunk = (kBr == 8) ? (tid & 7) : 0;
    const int v_grp_loc = (kBr == 8) ? (v_chunk >> 1) : (tid & 3);
    const int v_h16 = (kBr == 8) ? (v_chunk & 1) : 0;
    constexpr uint32_t kBufStride = sizeof(s_kv_f16[0]);  // 8,192 B

    int win_base = 0;
    int cur_win_base = 0;
    uint32_t active_lo = 0u;
    uint32_t active_hi = 0u;
    int batch_cnt = 0;
    int batch_pos = 0;
    bool tail_done = false;

    auto dequant_to_buf = [&](int buf_idx, __half scale, int kv_kp, uint4 q0, uint4 q1) {
        const int b = kRegQ ? buf_idx : 0;
        const int wr_c0 = (kBr == 8) ? swiz_kv(v_tok, 2 * v_chunk) : swiz_kv(v_tok, 4 * v_grp_loc);
        const int wr_c1 =
            (kBr == 8) ? swiz_kv(v_tok, 2 * v_chunk + 1) : swiz_kv(v_tok, 4 * v_grp_loc + 1);
        const int wr_c2 = (kBr == 4) ? swiz_kv(v_tok, 4 * v_grp_loc + 2) : 0;
        const int wr_c3 = (kBr == 4) ? swiz_kv(v_tok, 4 * v_grp_loc + 3) : 0;
        uint4* const dst = reinterpret_cast<uint4*>(s_kv_f16[b][v_tok]);
        if (kv_kp >= 0) {
            const __half2 sc = __half2half2(scale);
            dst[wr_c0] = make_uint4(
                e4m3x2_to_f16x2_scaled_sm89(q0.x & 0xffffu, sc),
                e4m3x2_to_f16x2_scaled_sm89(q0.x >> 16, sc),
                e4m3x2_to_f16x2_scaled_sm89(q0.y & 0xffffu, sc),
                e4m3x2_to_f16x2_scaled_sm89(q0.y >> 16, sc));
            dst[wr_c1] = make_uint4(
                e4m3x2_to_f16x2_scaled_sm89(q0.z & 0xffffu, sc),
                e4m3x2_to_f16x2_scaled_sm89(q0.z >> 16, sc),
                e4m3x2_to_f16x2_scaled_sm89(q0.w & 0xffffu, sc),
                e4m3x2_to_f16x2_scaled_sm89(q0.w >> 16, sc));
            if constexpr (kBr == 4) {
                dst[wr_c2] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(q1.x & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(q1.x >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(q1.y & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(q1.y >> 16, sc));
                dst[wr_c3] = make_uint4(
                    e4m3x2_to_f16x2_scaled_sm89(q1.z & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(q1.z >> 16, sc),
                    e4m3x2_to_f16x2_scaled_sm89(q1.w & 0xffffu, sc),
                    e4m3x2_to_f16x2_scaled_sm89(q1.w >> 16, sc));
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dst[wr_c0] = z;
            dst[wr_c1] = z;
            if constexpr (kBr == 4) {
                dst[wr_c2] = z;
                dst[wr_c3] = z;
            }
        }
    };

    auto run_qk_half = [&](int half_d, bool active0, bool active1, float (&s_acc0)[4],
                           float (&s_acc1)[4]) {
        const int ldm_k_row = lane & 15;
        const int ldm_k_col_c = lane >> 4;
        const int ldm_q_h = lane & 7;
        const int ldm_q_c8 = ((lane >> 3) & 1) * 8;
        const uint32_t k0_base =
            smem_addr(s_kv_f16[0][ldm_k_row]) + ((kRegQ && half_d) ? kBufStride : 0u);
        const uint32_t k1_base =
            smem_addr(s_kv_f16[0][16 + ldm_k_row]) + ((kRegQ && half_d) ? kBufStride : 0u);
        const int sk_base = half_d * 8;
        auto load_q_slice = [&](uint32_t (&qb)[2], int sk) {
            if constexpr (kRegQ) {
                qb[0] = q_reg[sk_base + sk][0];
                qb[1] = q_reg[sk_base + sk][1];
            } else {
                const int k_off = half_d * 128 + sk * 16;
                ldmatrix_x2(qb, smem_addr(&s_q_f16[warp][ldm_q_h][k_off + ldm_q_c8]));
            }
        };
        if (active0 && active1) {
            uint32_t sh00 = 0u, sh01 = 0u, sh10 = 0u, sh11 = 0u;
            uint32_t qb[2];
#if SIPHON_SM89
            uint32_t a[4];
#pragma unroll
            for (int sub_k = 0; sub_k < 8; ++sub_k) {
                load_q_slice(qb, sub_k);
                const uint32_t koff =
                    static_cast<uint32_t>(swiz_kv(ldm_k_row, 2 * sub_k + ldm_k_col_c) << 4);
                ldmatrix_x4(a, k0_base + koff);
                if (sub_k == 0) {
                    mma_f16_m16n8k16_init_sm89(sh00, sh01, a[0], a[1], a[2], a[3], qb[0], qb[1]);
                } else {
                    mma_f16_m16n8k16_acc_sm89(sh00, sh01, a[0], a[1], a[2], a[3], qb[0], qb[1]);
                }
                ldmatrix_x4(a, k1_base + koff);
                if (sub_k == 0) {
                    mma_f16_m16n8k16_init_sm89(sh10, sh11, a[0], a[1], a[2], a[3], qb[0], qb[1]);
                } else {
                    mma_f16_m16n8k16_acc_sm89(sh10, sh11, a[0], a[1], a[2], a[3], qb[0], qb[1]);
                }
            }
#else
            uint32_t a0[4], a1[4];
            const uint32_t koff0 = static_cast<uint32_t>(swiz_kv(ldm_k_row, ldm_k_col_c) << 4);
            ldmatrix_x4(a0, k0_base + koff0);
            ldmatrix_x4(a1, k1_base + koff0);
#pragma unroll
            for (int sub_k = 0; sub_k < 8; ++sub_k) {
                load_q_slice(qb, sub_k);
                const uint32_t koff_nxt =
                    (sub_k + 1 < 8)
                        ? static_cast<uint32_t>(swiz_kv(ldm_k_row, 2 * (sub_k + 1) + ldm_k_col_c)
                                                << 4)
                        : 0u;
                if (sub_k == 0) {
                    mma_f16_m16n8k16_init_sm89(sh00, sh01, a0[0], a0[1], a0[2], a0[3], qb[0],
                                               qb[1]);
                } else {
                    mma_f16_m16n8k16_acc_sm89(sh00, sh01, a0[0], a0[1], a0[2], a0[3], qb[0], qb[1]);
                }
                if (sub_k + 1 < 8) {
                    ldmatrix_x4(a0, k0_base + koff_nxt);
                }
                if (sub_k == 0) {
                    mma_f16_m16n8k16_init_sm89(sh10, sh11, a1[0], a1[1], a1[2], a1[3], qb[0],
                                               qb[1]);
                } else {
                    mma_f16_m16n8k16_acc_sm89(sh10, sh11, a1[0], a1[1], a1[2], a1[3], qb[0], qb[1]);
                }
                if (sub_k + 1 < 8) {
                    ldmatrix_x4(a1, k1_base + koff_nxt);
                }
            }
#endif
            const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&sh00));
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh01));
            const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&sh10));
            const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&sh11));
            s_acc0[0] += f00.x;
            s_acc0[1] += f00.y;
            s_acc0[2] += f01.x;
            s_acc0[3] += f01.y;
            s_acc1[0] += f10.x;
            s_acc1[1] += f10.y;
            s_acc1[2] += f11.x;
            s_acc1[3] += f11.y;
        } else if (active0) {
            uint32_t sh0 = 0u, sh1 = 0u;
            uint32_t qb[2];
            uint32_t a0[4];
#pragma unroll
            for (int sub_k = 0; sub_k < 8; ++sub_k) {
                load_q_slice(qb, sub_k);
                const uint32_t koff =
                    static_cast<uint32_t>(swiz_kv(ldm_k_row, 2 * sub_k + ldm_k_col_c) << 4);
                ldmatrix_x4(a0, k0_base + koff);
                if (sub_k == 0) {
                    mma_f16_m16n8k16_init_sm89(sh0, sh1, a0[0], a0[1], a0[2], a0[3], qb[0], qb[1]);
                } else {
                    mma_f16_m16n8k16_acc_sm89(sh0, sh1, a0[0], a0[1], a0[2], a0[3], qb[0], qb[1]);
                }
            }
            const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&sh0));
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh1));
            s_acc0[0] += f00.x;
            s_acc0[1] += f00.y;
            s_acc0[2] += f01.x;
            s_acc0[3] += f01.y;
        } else if (active1) {
            uint32_t sh0 = 0u, sh1 = 0u;
            uint32_t qb[2];
            uint32_t a1[4];
#pragma unroll
            for (int sub_k = 0; sub_k < 8; ++sub_k) {
                load_q_slice(qb, sub_k);
                const uint32_t koff =
                    static_cast<uint32_t>(swiz_kv(ldm_k_row, 2 * sub_k + ldm_k_col_c) << 4);
                ldmatrix_x4(a1, k1_base + koff);
                if (sub_k == 0) {
                    mma_f16_m16n8k16_init_sm89(sh0, sh1, a1[0], a1[1], a1[2], a1[3], qb[0], qb[1]);
                } else {
                    mma_f16_m16n8k16_acc_sm89(sh0, sh1, a1[0], a1[1], a1[2], a1[3], qb[0], qb[1]);
                }
            }
            const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&sh0));
            const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&sh1));
            s_acc1[0] += f10.x;
            s_acc1[1] += f10.y;
            s_acc1[2] += f11.x;
            s_acc1[3] += f11.y;
        }
    };

    auto run_pv_half = [&](int half_d, bool active0, bool active1, uint32_t pb0_0, uint32_t pb1_0,
                           uint32_t pb0_1, uint32_t pb1_1) {
        const int ldm_v_tok = ((lane >> 4) * 8) + (lane & 7);
        const int ldm_v_dim_c = (lane >> 3) & 1;
        const uint32_t v0_base =
            smem_addr(s_kv_f16[0][ldm_v_tok]) + ((kRegQ && half_d) ? kBufStride : 0u);
        const uint32_t v1_base =
            smem_addr(s_kv_f16[0][16 + ldm_v_tok]) + ((kRegQ && half_d) ? kBufStride : 0u);
        if (active0 && active1) {
#if SIPHON_SM89
            uint32_t a[4];
#pragma unroll
            for (int sub_d = 0; sub_d < 8; ++sub_d) {
                const uint32_t voff =
                    static_cast<uint32_t>(swiz_kv(ldm_v_tok, 2 * sub_d + ldm_v_dim_c) << 4);
                uint32_t oh0, oh1;
                ldmatrix_x4_trans(a, v0_base + voff);
                mma_f16_m16n8k16_init_sm89(oh0, oh1, a[0], a[1], a[2], a[3], pb0_0, pb1_0);
                ldmatrix_x4_trans(a, v1_base + voff);
                mma_f16_m16n8k16_acc_sm89(oh0, oh1, a[0], a[1], a[2], a[3], pb0_1, pb1_1);
                const int dk = half_d * 8 + sub_d;
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh0));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh1));
                o_acc[dk][0] += f0.x;
                o_acc[dk][1] += f0.y;
                o_acc[dk][2] += f1.x;
                o_acc[dk][3] += f1.y;
            }
#else
            uint32_t a0[4], a1[4];
            const uint32_t voff0 = static_cast<uint32_t>(swiz_kv(ldm_v_tok, ldm_v_dim_c) << 4);
            ldmatrix_x4_trans(a0, v0_base + voff0);
            ldmatrix_x4_trans(a1, v1_base + voff0);
            uint32_t prev_oh0 = 0u, prev_oh1 = 0u;
#pragma unroll
            for (int sub_d = 0; sub_d < 8; ++sub_d) {
                const uint32_t voff_nxt =
                    (sub_d + 1 < 8)
                        ? static_cast<uint32_t>(swiz_kv(ldm_v_tok, 2 * (sub_d + 1) + ldm_v_dim_c)
                                                << 4)
                        : 0u;
                uint32_t oh0, oh1;
                mma_f16_m16n8k16_init_sm89(oh0, oh1, a0[0], a0[1], a0[2], a0[3], pb0_0, pb1_0);
                if (sub_d + 1 < 8) {
                    ldmatrix_x4_trans(a0, v0_base + voff_nxt);
                }
                mma_f16_m16n8k16_acc_sm89(oh0, oh1, a1[0], a1[1], a1[2], a1[3], pb0_1, pb1_1);
                if (sub_d + 1 < 8) {
                    ldmatrix_x4_trans(a1, v1_base + voff_nxt);
                }
                if (sub_d > 0) {
                    const int pdk = half_d * 8 + sub_d - 1;
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&prev_oh0));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&prev_oh1));
                    o_acc[pdk][0] += f0.x;
                    o_acc[pdk][1] += f0.y;
                    o_acc[pdk][2] += f1.x;
                    o_acc[pdk][3] += f1.y;
                }
                prev_oh0 = oh0;
                prev_oh1 = oh1;
            }
            const int last_dk = half_d * 8 + 7;
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&prev_oh0));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&prev_oh1));
            o_acc[last_dk][0] += f0.x;
            o_acc[last_dk][1] += f0.y;
            o_acc[last_dk][2] += f1.x;
            o_acc[last_dk][3] += f1.y;
#endif
        } else if (active0) {
            uint32_t a0[4];
#pragma unroll
            for (int sub_d = 0; sub_d < 8; ++sub_d) {
                const uint32_t voff =
                    static_cast<uint32_t>(swiz_kv(ldm_v_tok, 2 * sub_d + ldm_v_dim_c) << 4);
                ldmatrix_x4_trans(a0, v0_base + voff);
                uint32_t oh0, oh1;
                mma_f16_m16n8k16_init_sm89(oh0, oh1, a0[0], a0[1], a0[2], a0[3], pb0_0, pb1_0);
                const int dk = half_d * 8 + sub_d;
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh0));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh1));
                o_acc[dk][0] += f0.x;
                o_acc[dk][1] += f0.y;
                o_acc[dk][2] += f1.x;
                o_acc[dk][3] += f1.y;
            }
        } else if (active1) {
            uint32_t a1[4];
#pragma unroll
            for (int sub_d = 0; sub_d < 8; ++sub_d) {
                const uint32_t voff =
                    static_cast<uint32_t>(swiz_kv(ldm_v_tok, 2 * sub_d + ldm_v_dim_c) << 4);
                ldmatrix_x4_trans(a1, v1_base + voff);
                uint32_t oh0, oh1;
                mma_f16_m16n8k16_init_sm89(oh0, oh1, a1[0], a1[1], a1[2], a1[3], pb0_1, pb1_1);
                const int dk = half_d * 8 + sub_d;
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&oh0));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&oh1));
                o_acc[dk][0] += f0.x;
                o_acc[dk][1] += f0.y;
                o_acc[dk][2] += f1.x;
                o_acc[dk][3] += f1.y;
            }
        }
    };

    while (true) {
        // Refill `s_batch` until >= 8 union groups (32 keys) or all windows are drained.
        while ((batch_cnt - batch_pos) < 8 &&
               ((active_lo | active_hi) != 0u || win_base < max_grp_idx)) {
            if ((active_lo | active_hi) == 0u) {
                cur_win_base = win_base;
                win_base += kWinGroups;
                reinterpret_cast<uint4*>(s_mask_u32)[tid] = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (kBr == 4) {
                    reinterpret_cast<uint4*>(s_mask_u32)[tid + 128] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (tid < 2) {
                    s_slice_mask[tid] = 0u;
                }
                __syncthreads();
                uint32_t sbit_lo = 0u;
                uint32_t sbit_hi = 0u;
                if (r < rows) {
                    if (sparse_w) {
                        for (int i = lane; i < group_budget; i += 32) {
                            const int grp_id = sel_w[i];
                            const int lg = grp_id - cur_win_base;
                            if (static_cast<unsigned>(lg) < static_cast<unsigned>(kWinGroups)) {
                                if constexpr (kBr == 8) {
                                    atomicOr(&s_mask_u32[lg >> 2], 1u << (((lg & 3) << 3) + warp));
                                    sbit_lo |= 1u << (lg >> 7);
                                } else {
                                    atomicOr(&s_mask_u32[lg >> 3], 1u << (((lg & 7) << 2) + warp));
                                    const int sl = lg >> 7;
                                    if (sl < 32) {
                                        sbit_lo |= 1u << sl;
                                    } else {
                                        sbit_hi |= 1u << (sl - 32);
                                    }
                                }
                            }
                        }
                    } else {
                        const int lim = min(kWinGroups, max(0, num_complete - cur_win_base));
                        for (int lg = lane; lg < lim; lg += 32) {
                            if constexpr (kBr == 8) {
                                atomicOr(&s_mask_u32[lg >> 2], 1u << (((lg & 3) << 3) + warp));
                                sbit_lo |= 1u << (lg >> 7);
                            } else {
                                atomicOr(&s_mask_u32[lg >> 3], 1u << (((lg & 7) << 2) + warp));
                                const int sl = lg >> 7;
                                if (sl < 32) {
                                    sbit_lo |= 1u << sl;
                                } else {
                                    sbit_hi |= 1u << (sl - 32);
                                }
                            }
                        }
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sbit_lo |= __shfl_xor_sync(0xffffffffu, sbit_lo, off);
                    if constexpr (kBr == 4) {
                        sbit_hi |= __shfl_xor_sync(0xffffffffu, sbit_hi, off);
                    }
                }
                if (lane == 0) {
                    if (sbit_lo != 0u) atomicOr(&s_slice_mask[0], sbit_lo);
                    if constexpr (kBr == 4) {
                        if (sbit_hi != 0u) atomicOr(&s_slice_mask[1], sbit_hi);
                    }
                }
                __syncthreads();
                active_lo = s_slice_mask[0];
                active_hi = (kBr == 4) ? s_slice_mask[1] : 0u;
                if ((active_lo | active_hi) == 0u) continue;
            }

            int slice;
            if (active_lo != 0u) {
                slice = __ffs(active_lo) - 1;
                active_lo &= active_lo - 1u;
            } else {
                slice = 32 + (__ffs(active_hi) - 1);
                active_hi &= active_hi - 1u;
            }

            const int rem = batch_cnt - batch_pos;
            if (batch_pos > 0) {
                const uint32_t keep_val = (tid < rem) ? s_batch[batch_pos + tid] : 0u;
                __syncthreads();
                if (tid < rem) s_batch[tid] = keep_val;
            }

            uint32_t m = 0u;
            if constexpr (kBr == 8) {
                if (tid < 128) {
                    const uint32_t mw = s_mask_u32[slice * 32 + (tid >> 2)];
                    m = (mw >> ((tid & 3) * 8)) & 0xffu;
                }
            } else {
                const uint32_t mw = s_mask_u32[slice * 16 + (tid >> 3)];
                m = (mw >> ((tid & 7) * 4)) & 0xfu;
            }
            const uint32_t bm = __ballot_sync(0xffffffffu, m != 0u);
            if (warp < 4 && lane == 0) {
                s_warp_cnt[warp] = __popc(bm);
            }
            __syncthreads();

            if (tid < 128 && m != 0u) {
                int w_off = rem + __popc(bm & ((1u << lane) - 1u));
                if (warp > 0) w_off += s_warp_cnt[0];
                if (warp > 1) w_off += s_warp_cnt[1];
                if (warp > 2) w_off += s_warp_cnt[2];
                s_batch[w_off] =
                    (static_cast<uint32_t>(cur_win_base + slice * 128 + tid) << 8) | m;
            }
            batch_cnt = rem + s_warp_cnt[0] + s_warp_cnt[1] + s_warp_cnt[2] + s_warp_cnt[3];
            batch_pos = 0;
            __syncthreads();
        }

        // With four lanes per token, each lane owns a complete 32-element scale group.
        // Read membership directly from the union and skip the scale staging barrier.
        int kv_kp = -1;
        uint64_t kv_base0 = 0ull;
        uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t masks[4] = {};
        if (kRegQ && batch_pos < batch_cnt) {
            const int take_g = min(8, batch_cnt - batch_pos);
            const int v_gi = v_tok >> 2;
            if (v_gi < take_g) {
                kv_kp = static_cast<int>(s_batch[batch_pos + v_gi] >> 8) * 4 + (v_tok & 3);
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int gi = (g >> 2) + m * 2;
                masks[m] = gi < take_g ? s_batch[batch_pos + gi] : 0;
            }
            batch_pos += take_g;
        } else if (batch_pos < batch_cnt) {
            const int take_g = min(8, batch_cnt - batch_pos);
            const int v_gi = v_tok >> 2;
            if (v_gi < take_g) {
                kv_kp = static_cast<int>(s_batch[batch_pos + v_gi] >> 8) * 4 + (v_tok & 3);
                const uint64_t kv_kh_idx = static_cast<uint64_t>(kv_kp) * num_kv_heads + kh;
                kv_base0 = kv_kh_idx * kHeadDim + v_grp_loc * 32 + v_h16 * 16;
                q0 = *reinterpret_cast<const uint4*>(k_q_buf + kv_base0);
                if constexpr (kBr == 4) {
                    q1 = *reinterpret_cast<const uint4*>(k_q_buf + kv_base0 + 16);
                }
            }
            if (tid < 32) {
                const int gi = tid >> 2;
                if (gi < take_g) {
                    const uint32_t pk = s_batch[batch_pos + gi];
                    const int kp = static_cast<int>(pk >> 8) * 4 + (tid & 3);
#if SIPHON_SM89
                    s_kpos[tid] = kp;
#endif
                    s_kmask[tid] = static_cast<uint8_t>(pk & 0xffu);
                    const uint4 ks_bf = *reinterpret_cast<const uint4*>(
                        k_s_buf + (static_cast<uint64_t>(kp) * num_kv_heads + kh) * 8);
                    *reinterpret_cast<uint4*>(s_ks[tid]) = make_uint4(
                        bf16x2_to_f16x2_scaled_sm89(ks_bf.x, 1.0f),
                        bf16x2_to_f16x2_scaled_sm89(ks_bf.y, 1.0f),
                        bf16x2_to_f16x2_scaled_sm89(ks_bf.z, 1.0f),
                        bf16x2_to_f16x2_scaled_sm89(ks_bf.w, 1.0f));
                } else {
#if SIPHON_SM89
                    s_kpos[tid] = -1;
#endif
                    s_kmask[tid] = 0u;
                    *reinterpret_cast<uint4*>(s_ks[tid]) = make_uint4(0u, 0u, 0u, 0u);
                }
            } else if (tid < 64) {
                const int kt = tid - 32;
                const int gi = kt >> 2;
                if (gi < take_g) {
                    const int kp = static_cast<int>(s_batch[batch_pos + gi] >> 8) * 4 + (kt & 3);
                    const uint4 vs_bf = *reinterpret_cast<const uint4*>(
                        v_s_buf + (static_cast<uint64_t>(kp) * num_kv_heads + kh) * 8);
                    *reinterpret_cast<uint4*>(s_vs[kt]) = make_uint4(
                        bf16x2_to_f16x2_scaled_sm89(vs_bf.x, 1.0f),
                        bf16x2_to_f16x2_scaled_sm89(vs_bf.y, 1.0f),
                        bf16x2_to_f16x2_scaled_sm89(vs_bf.z, 1.0f),
                        bf16x2_to_f16x2_scaled_sm89(vs_bf.w, 1.0f));
                } else {
                    *reinterpret_cast<uint4*>(s_vs[kt]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            batch_pos += take_g;
            __syncthreads();  // Barrier 1
        } else if (!tail_done) {
            tail_done = true;
            if (tid == 0) {
                int nt = 0;
                for (int w = 0; w < kBr; ++w) {
                    const int rw = r_base + w;
                    if (rw >= rows) continue;
                    const int pw = start_pos + rw;
                    const int ncw = (pw + 1) >> 2;
                    const int tc = (pw + 1) & 3;
                    const int tb = staged_sparse ? (num_unique * 4 + (ncw - min_complete) * 4)
                                                 : (ncw * 4);
                    for (int j = 0; j < tc; ++j) {
                        const int kp = tb + j;
                        int found = -1;
                        for (int u = 0; u < nt; ++u) {
                            if (s_kpos[u] == kp) {
                                found = u;
                                break;
                            }
                        }
                        if (found >= 0) {
                            s_kmask[found] |= static_cast<uint8_t>(1u << w);
                        } else {
                            s_kpos[nt] = kp;
                            s_kmask[nt] = static_cast<uint8_t>(1u << w);
                            ++nt;
                        }
                    }
                }
                for (int u = nt; u < 32; ++u) {
                    s_kpos[u] = -1;
                    s_kmask[u] = 0u;
                }
                s_tail_cnt = nt;
            }
            __syncthreads();
            if (s_tail_cnt == 0) break;
            kv_kp = s_kpos[v_tok];
            if constexpr (kRegQ) {
#pragma unroll
                for (int m = 0; m < 4; ++m) masks[m] = s_kmask[g + 8 * m];
            } else {
                if (kv_kp >= 0) {
                    const uint64_t kv_kh_idx = static_cast<uint64_t>(kv_kp) * num_kv_heads + kh;
                    kv_base0 = kv_kh_idx * kHeadDim + v_grp_loc * 32 + v_h16 * 16;
                    q0 = *reinterpret_cast<const uint4*>(k_q_buf + kv_base0);
                    if constexpr (kBr == 4) {
                        q1 = *reinterpret_cast<const uint4*>(k_q_buf + kv_base0 + 16);
                    }
                }
                if (tid < 32) {
                    const int kp = s_kpos[tid];
                    if (kp >= 0) {
                        const uint4 ks_bf = *reinterpret_cast<const uint4*>(
                            k_s_buf + (static_cast<uint64_t>(kp) * num_kv_heads + kh) * 8);
                        *reinterpret_cast<uint4*>(s_ks[tid]) = make_uint4(
                            bf16x2_to_f16x2_scaled_sm89(ks_bf.x, 1.0f),
                            bf16x2_to_f16x2_scaled_sm89(ks_bf.y, 1.0f),
                            bf16x2_to_f16x2_scaled_sm89(ks_bf.z, 1.0f),
                            bf16x2_to_f16x2_scaled_sm89(ks_bf.w, 1.0f));
                    } else {
                        *reinterpret_cast<uint4*>(s_ks[tid]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                } else if (tid < 64) {
                    const int kt = tid - 32;
                    const int kp = s_kpos[kt];
                    if (kp >= 0) {
                        const uint4 vs_bf = *reinterpret_cast<const uint4*>(
                            v_s_buf + (static_cast<uint64_t>(kp) * num_kv_heads + kh) * 8);
                        *reinterpret_cast<uint4*>(s_vs[kt]) = make_uint4(
                            bf16x2_to_f16x2_scaled_sm89(vs_bf.x, 1.0f),
                            bf16x2_to_f16x2_scaled_sm89(vs_bf.y, 1.0f),
                            bf16x2_to_f16x2_scaled_sm89(vs_bf.z, 1.0f),
                            bf16x2_to_f16x2_scaled_sm89(vs_bf.w, 1.0f));
                    } else {
                        *reinterpret_cast<uint4*>(s_vs[kt]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();  // Barrier 1
            }
        } else {
            break;
        }

        auto valid = [&](int i) {
            const uint32_t bits = kRegQ ? masks[i] : s_kmask[g + 8 * i];
            return r < rows && (bits & my_bit) != 0;
        };
        const bool v00 = valid(0), v01 = valid(1), v10 = valid(2), v11 = valid(3);
        const bool active0 = (__ballot_sync(0xffffffffu, v00 || v01) != 0u);
        const bool active1 = (__ballot_sync(0xffffffffu, v10 || v11) != 0u);
        const bool warp_active = active0 || active1;

        uint4 v0a = {}, v0b = {}, v1a = {}, v1b = {};
        __half vs0 = {}, vs1 = {};
        float s_acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s_acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if constexpr (kRegQ) {
            // Fetch both K and V while the first half of K is being dequantized.
            uint4 k1a = {}, k1b = {};
            __half ks0 = {}, ks1 = {};
            if (kv_kp >= 0) {
                const uint64_t row = static_cast<uint64_t>(kv_kp) * num_kv_heads + kh;
                const uint64_t off = row * kHeadDim + v_grp_loc * 32;
                const uint64_t scale = row * 8 + v_grp_loc;
                q0 = *reinterpret_cast<const uint4*>(k_q_buf + off);
                q1 = *reinterpret_cast<const uint4*>(k_q_buf + off + 16);
                ks0 = __float2half_rn(bf16_to_f32(k_s_buf[scale]));
                ks1 = __float2half_rn(bf16_to_f32(k_s_buf[scale + 4]));
                vs0 = __float2half_rn(bf16_to_f32(v_s_buf[scale]));
                vs1 = __float2half_rn(bf16_to_f32(v_s_buf[scale + 4]));
                k1a = *reinterpret_cast<const uint4*>(k_q_buf + off + 128);
                k1b = *reinterpret_cast<const uint4*>(k_q_buf + off + 144);
                v0a = *reinterpret_cast<const uint4*>(v_q_buf + off);
                v0b = *reinterpret_cast<const uint4*>(v_q_buf + off + 16);
                v1a = *reinterpret_cast<const uint4*>(v_q_buf + off + 128);
                v1b = *reinterpret_cast<const uint4*>(v_q_buf + off + 144);
            }
            dequant_to_buf(0, ks0, kv_kp, q0, q1);
            __syncthreads();  // K0 ready.

            run_qk_half(0, active0, active1, s_acc0, s_acc1);
            dequant_to_buf(1, ks1, kv_kp, k1a, k1b);
            __syncthreads();  // K1 ready and buffer 0 free.

            run_qk_half(1, active0, active1, s_acc0, s_acc1);
        } else {
            // Single-buffer `s_kv_f16[1][32][kKvRowElems]` (<= 48.9 KiB -> 2 CTAs/SM).
#pragma unroll
            for (int half_d = 0; half_d < 2; ++half_d) {
#if SIPHON_SM89
                const int kp_h = (half_d == 0) ? kv_kp : s_kpos[v_tok];
                if (half_d == 1 && kp_h >= 0) {
                    const uint64_t kb = (static_cast<uint64_t>(kp_h) * num_kv_heads + kh) *
                                            kHeadDim +
                                        v_grp_loc * 32 + v_h16 * 16;
                    q0 = *reinterpret_cast<const uint4*>(k_q_buf + kb + 128);
                    if constexpr (kBr == 4) {
                        q1 = *reinterpret_cast<const uint4*>(k_q_buf + kb + 144);
                    }
                }
                dequant_to_buf(0, s_ks[v_tok][half_d * 4 + v_grp_loc], kp_h, q0, q1);
#else
                dequant_to_buf(0, s_ks[v_tok][half_d * 4 + v_grp_loc], kv_kp, q0, q1);
#endif
                __syncthreads();
#if !SIPHON_SM89
                if (kv_kp >= 0) {
                    if (half_d == 0) {
                        q0 = *reinterpret_cast<const uint4*>(k_q_buf + kv_base0 + 128);
                        if constexpr (kBr == 4) {
                            q1 = *reinterpret_cast<const uint4*>(k_q_buf + kv_base0 + 144);
                        }
                    } else {
                        q0 = *reinterpret_cast<const uint4*>(v_q_buf + kv_base0);
                        if constexpr (kBr == 4) {
                            q1 = *reinterpret_cast<const uint4*>(v_q_buf + kv_base0 + 16);
                        }
                    }
                }
#endif
                run_qk_half(half_d, active0, active1, s_acc0, s_acc1);
                __syncthreads();
            }
        }

        uint32_t pb0_0 = 0u, pb1_0 = 0u, pb0_1 = 0u, pb1_1 = 0u;
        if (warp_active) {
            const float sc00 = v00 ? (s_acc0[0] * kLog2E) : -FLT_MAX;
            const float sc01 = v00 ? (s_acc0[1] * kLog2E) : -FLT_MAX;
            const float sc02 = v01 ? (s_acc0[2] * kLog2E) : -FLT_MAX;
            const float sc03 = v01 ? (s_acc0[3] * kLog2E) : -FLT_MAX;
            const float sc10 = v10 ? (s_acc1[0] * kLog2E) : -FLT_MAX;
            const float sc11 = v10 ? (s_acc1[1] * kLog2E) : -FLT_MAX;
            const float sc12 = v11 ? (s_acc1[2] * kLog2E) : -FLT_MAX;
            const float sc13 = v11 ? (s_acc1[3] * kLog2E) : -FLT_MAX;

            float m_tile0 = fmaxf(fmaxf(sc00, sc02), fmaxf(sc10, sc12));
            float m_tile1 = fmaxf(fmaxf(sc01, sc03), fmaxf(sc11, sc13));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 16));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 8));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 4));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 16));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 8));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 4));

            float m_old0, m_old1;
            if constexpr (kSmemML) {
                m_old0 = s_ml[warp][t][0];
                m_old1 = s_ml[warp][t][1];
            } else {
                m_old0 = m_h[0];
                m_old1 = m_h[1];
            }
            const float m_new0 = fmaxf(m_old0, m_tile0);
            const float m_new1 = fmaxf(m_old1, m_tile1);
            const bool need_rescale = (m_new0 > m_old0) || (m_new1 > m_old1);
            float alpha0 = 1.0f;
            float alpha1 = 1.0f;
            if (__any_sync(0xffffffffu, need_rescale)) {
                alpha0 = (m_old0 == -FLT_MAX) ? 0.0f : exp2f(m_old0 - m_new0);
                alpha1 = (m_old1 == -FLT_MAX) ? 0.0f : exp2f(m_old1 - m_new1);
#pragma unroll
                for (int dk = 0; dk < 16; ++dk) {
                    o_acc[dk][0] *= alpha0;
                    o_acc[dk][2] *= alpha0;
                    o_acc[dk][1] *= alpha1;
                    o_acc[dk][3] *= alpha1;
                }
            }

            const float p00 = v00 ? exp2f(sc00 - m_new0) : 0.0f;
            const float p01 = v00 ? exp2f(sc01 - m_new1) : 0.0f;
            const float p02 = v01 ? exp2f(sc02 - m_new0) : 0.0f;
            const float p03 = v01 ? exp2f(sc03 - m_new1) : 0.0f;
            const float p10 = v10 ? exp2f(sc10 - m_new0) : 0.0f;
            const float p11 = v10 ? exp2f(sc11 - m_new1) : 0.0f;
            const float p12 = v11 ? exp2f(sc12 - m_new0) : 0.0f;
            const float p13 = v11 ? exp2f(sc13 - m_new1) : 0.0f;

            float sum_p0 = (p00 + p02) + (p10 + p12);
            float sum_p1 = (p01 + p03) + (p11 + p13);
            sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 16);
            sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 8);
            sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 4);
            sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 16);
            sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 8);
            sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 4);

            if constexpr (kSmemML) {
                if (g == 0) {
                    s_ml[warp][t][0] = m_new0;
                    s_ml[warp][t][1] = m_new1;
                    s_ml[warp][t][2] = fmaf(s_ml[warp][t][2], alpha0, sum_p0);
                    s_ml[warp][t][3] = fmaf(s_ml[warp][t][3], alpha1, sum_p1);
                }
                __syncwarp();
            } else {
                l_h[0] = fmaf(l_h[0], alpha0, sum_p0);
                l_h[1] = fmaf(l_h[1], alpha1, sum_p1);
                m_h[0] = m_new0;
                m_h[1] = m_new1;
            }

            const __half2 q0_h = __floats2half2_rn(p00, p01);
            const __half2 q1_h = __floats2half2_rn(p02, p03);
            const __half2 q2_h = __floats2half2_rn(p10, p11);
            const __half2 q3_h = __floats2half2_rn(p12, p13);
            const uint32_t q0_u = *reinterpret_cast<const uint32_t*>(&q0_h);
            const uint32_t q1_u = *reinterpret_cast<const uint32_t*>(&q1_h);
            const uint32_t q2_u = *reinterpret_cast<const uint32_t*>(&q2_h);
            const uint32_t q3_u = *reinterpret_cast<const uint32_t*>(&q3_h);
            const int src_a = (2 * t) * 4 + (g >> 1);
            const int src_b = src_a + 4;
            const uint32_t sel_p = (g & 1) ? 0x7632u : 0x5410u;
            pb0_0 = __byte_perm(__shfl_sync(0xffffffffu, q0_u, src_a),
                                __shfl_sync(0xffffffffu, q0_u, src_b), sel_p);
            pb1_0 = __byte_perm(__shfl_sync(0xffffffffu, q1_u, src_a),
                                __shfl_sync(0xffffffffu, q1_u, src_b), sel_p);
            pb0_1 = __byte_perm(__shfl_sync(0xffffffffu, q2_u, src_a),
                                __shfl_sync(0xffffffffu, q2_u, src_b), sel_p);
            pb1_1 = __byte_perm(__shfl_sync(0xffffffffu, q3_u, src_a),
                                __shfl_sync(0xffffffffu, q3_u, src_b), sel_p);
        }

        if constexpr (kRegQ) {
            dequant_to_buf(0, vs0, kv_kp, v0a, v0b);
            __syncthreads();  // V0 ready and buffer 1 free.

            run_pv_half(0, active0, active1, pb0_0, pb1_0, pb0_1, pb1_1);
            dequant_to_buf(1, vs1, kv_kp, v1a, v1b);
            __syncthreads();  // V1 ready and buffer 0 free.

            run_pv_half(1, active0, active1, pb0_0, pb1_0, pb0_1, pb1_1);
        } else {
#pragma unroll
            for (int half_d = 0; half_d < 2; ++half_d) {
#if SIPHON_SM89
                const int kp_v = s_kpos[v_tok];
                if (kp_v >= 0) {
                    const uint64_t vb = (static_cast<uint64_t>(kp_v) * num_kv_heads + kh) *
                                            kHeadDim +
                                        v_grp_loc * 32 + v_h16 * 16;
                    q0 = *reinterpret_cast<const uint4*>(v_q_buf + vb + half_d * 128);
                    if constexpr (kBr == 4) {
                        q1 = *reinterpret_cast<const uint4*>(v_q_buf + vb + half_d * 128 + 16);
                    }
                }
                dequant_to_buf(0, s_vs[v_tok][half_d * 4 + v_grp_loc], kp_v, q0, q1);
#else
                dequant_to_buf(0, s_vs[v_tok][half_d * 4 + v_grp_loc], kv_kp, q0, q1);
#endif
                __syncthreads();
#if !SIPHON_SM89
                if (half_d == 0 && kv_kp >= 0) {
                    q0 = *reinterpret_cast<const uint4*>(v_q_buf + kv_base0 + 128);
                    if constexpr (kBr == 4) {
                        q1 = *reinterpret_cast<const uint4*>(v_q_buf + kv_base0 + 144);
                    }
                }
#endif
                run_pv_half(half_d, active0, active1, pb0_0, pb1_0, pb0_1, pb1_1);
                __syncthreads();
            }
        }
    }

    // 5. Direct per-warp epilogue: normalize + `* sigmoid(gate)` + store.
    if (r < rows) {
        float l0_fin, l1_fin;
        if constexpr (kSmemML) {
            l0_fin = s_ml[warp][t][2];
            l1_fin = s_ml[warp][t][3];
        } else {
            l0_fin = l_h[0];
            l1_fin = l_h[1];
        }
        const float inv_l0 = (l0_fin > 0.0f) ? (1.0f / l0_fin) : 0.0f;
        const float inv_l1 = (l1_fin > 0.0f) ? (1.0f / l1_fin) : 0.0f;
        const uint64_t row_base = static_cast<uint64_t>(r) * num_q_heads;
        const uint64_t h0_base = (row_base + (q_head_base + 2 * t)) * kHeadDim;
        const uint64_t h1_base = (row_base + (q_head_base + 2 * t + 1)) * kHeadDim;
#pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            const int d0 = dk * 16 + g;
            const int d1 = d0 + 8;
            attn_out[h0_base + d0] = f32_to_bf16((o_acc[dk][0] * inv_l0) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h0_base + d0])));
            attn_out[h0_base + d1] = f32_to_bf16((o_acc[dk][2] * inv_l0) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h0_base + d1])));
            attn_out[h1_base + d0] = f32_to_bf16((o_acc[dk][1] * inv_l1) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h1_base + d0])));
            attn_out[h1_base + d1] = f32_to_bf16((o_acc[dk][3] * inv_l1) *
                                                 sigmoidf_fast(bf16_to_f32(gate[h1_base + d1])));
        }
    }
}




// 4-row Sparse FlashAttention-2 GQA-8 FP8 QSA prefill (`Br = 4` rows/CTA, `Bc = 32` union keys/tile,
// 4 warps = 128 threads, register-resident Q + double-buffered XOR-swizzled s_kv_f16[2][32][128],
// 22.2 KiB SMEM -> 3 CTAs/SM with 0 spills and 5 barriers/tile!).
// Grid: (ceil(rows / 4), num_kv_heads), Block: 128 (4 warps).


// Multi-row Dense Causal FlashAttention-2 GQA-8 FP8 QSA prefill (`Br = 8` rows/CTA, `Bc = 32`
// keys/step, 8 warps = 256 threads):
// - All 8 warps cooperatively load K_fp8[32, 256] (8x less KV bandwidth) and dequantize V_bf16
//   in two 128-dim passes (8x less V bandwidth & 8x less dequant ALU).
// - Each warp owns 1 complete query row (8 Q heads) -> ZERO cross-warp merge epilogue.
// - Reverse block order (`r_block = gridDim.x - 1 - blockIdx.x`) schedules longest causal rows
//   first for optimal SM load balance.
// Requires `!sparse` for all rows in the chunk (`start_pos + rows <= group_budget * 4`).
// Grid: (ceil(rows / 8), num_kv_heads), Block: 256 (8 warps). Static SMEM: 33,792 B (2 CTAs/SM).


// Split-KV Tensor Core (`mma.sync.aligned.m16n8k16`) GQA-8 FP8 QSA attention for small batches
// (`rows = 1..8`, decode & speculative verify). Splits the key dimension across `kSplits = 32`
// CTAs per `(row, kv_head)` (64 CTAs for B=1, 512 CTAs for W=8), sharing each FP8 KV load across
// all 8 Q heads (8x less KV bandwidth than per-head scalar attention) with identical split math
// for `rows = 1` and `rows = 2..8` (100% bit-exact row invariance).

template <bool kNvfp4 = false, bool kDirect = false>
__device__ __forceinline__ void qsa_attention_fp8_split_gqa8_body(
    const __nv_bfloat16* q, const uint8_t* k_q_buf,
    const __nv_bfloat16* k_s_buf, const uint8_t* v_q_buf,
    const __nv_bfloat16* v_s_buf, const int32_t* sel,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    const __nv_bfloat16* gate, __nv_bfloat16* __restrict__ attn_out, int r,
    int kh, int split, int pos, bool sparse, int tail_stage_base, int num_q_heads,
    int num_kv_heads, int group_budget, int leaf_self_idx = -1, int leaf_self_slot = -1,
    int num_splits = 64) {
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::ldmatrix_x4_trans;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_ptx::smem_addr;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e4m3x2_to_bf16x2_scaled;

    constexpr int kHeadDim = 256;
    const int kSplits = kDirect ? 1 : num_splits;
    constexpr float kScaleLog2E = 0.0625f * 1.4426950408889634f;  // (1 / sqrt(256)) * log2(e)
    const int tid = static_cast<int>(threadIdx.x);
    const int q_head_base = kh * 8;
    const int total_keys = sparse ? (group_budget * 4 + ((pos + 1) & 3)) : (pos + 1);

    if constexpr (!kDirect) {
        if (split * 32 >= total_keys) {
            if (tid < 8) {
                const uint64_t ml_off =
                    (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + tid)) * kSplits + split;
                part_m[ml_off] = -FLT_MAX;
                part_l[ml_off] = 0.0f;
            }
            return;
        }
    }

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    __shared__ union {
        struct {
            uint32_t s_q[8][132];
            __nv_bfloat16 s_p[2][8][24];
            __align__(16) __nv_bfloat16 s_kv[2][2][16][40];
            int32_t s_kpos[2][16];
        } main;
        // 8 heads x 260 floats (16B aligned for float4, 260 % 32 == 4 -> bank-conflict-free).
        __align__(16) float merge_o[8][260];
    } smem;
    __shared__ float s_merge_m[2][8];
    __shared__ float s_merge_l[2][8];
    __shared__ float s_l_all[8];

    const uint64_t q_group_base = (static_cast<uint64_t>(r) * num_q_heads + q_head_base) * kHeadDim;
    const uint4* q_u4 = reinterpret_cast<const uint4*>(q + q_group_base);
#pragma unroll
    for (int i = tid; i < 8 * 32; i += 64) {
        reinterpret_cast<uint4*>(&smem.main.s_q[i >> 5][(i & 31) * 4])[0] = q_u4[i];
    }
    __syncthreads();

    float m_h[2] = {-FLT_MAX, -FLT_MAX};
    float l_h[2] = {0.0f, 0.0f};
    float o_acc[16][4];
#pragma unroll
    for (int dk = 0; dk < 16; ++dk) {
        o_acc[dk][0] = 0.0f;
        o_acc[dk][1] = 0.0f;
        o_acc[dk][2] = 0.0f;
        o_acc[dk][3] = 0.0f;
    }

    const int kv_tok = lane >> 1;
    const int kv_half = lane & 1;
    const int ldm_k_row = lane & 15;
    const int ldm_k_col = (lane >> 4) * 8;
    const int ldm_v_tok = ((lane >> 4) * 8) + (lane & 7);
    const int ldm_v_dim = ((lane >> 3) & 1) * 8;

    auto scale_pair_lifted = [&](const uint4& s_all, int grp) -> uint32_t {
        const uint32_t word = (grp < 2) ? s_all.x : (grp < 4) ? s_all.y : (grp < 6) ? s_all.z : s_all.w;
        const uint32_t su = (grp & 1) ? (word >> 16) : (word & 0xffffu);
        return bf16x2_mul(su | (su << 16), 0x77807780u);
    };
    auto dequant_store_prefetched = [&](int buf, const uint4& qv, uint32_t sp_lifted, int tv) {
        uint4* dst_u4 = reinterpret_cast<uint4*>(&smem.main.s_kv[warp][buf][kv_tok][kv_half * 16]);
        if (tv >= 0) {
            uint4 d0, d1;
            d0.x = e4m3x2_to_bf16x2_scaled(qv.x & 0xffffu, sp_lifted);
            d0.y = e4m3x2_to_bf16x2_scaled(qv.x >> 16, sp_lifted);
            d0.z = e4m3x2_to_bf16x2_scaled(qv.y & 0xffffu, sp_lifted);
            d0.w = e4m3x2_to_bf16x2_scaled(qv.y >> 16, sp_lifted);
            d1.x = e4m3x2_to_bf16x2_scaled(qv.z & 0xffffu, sp_lifted);
            d1.y = e4m3x2_to_bf16x2_scaled(qv.z >> 16, sp_lifted);
            d1.z = e4m3x2_to_bf16x2_scaled(qv.w & 0xffffu, sp_lifted);
            d1.w = e4m3x2_to_bf16x2_scaled(qv.w >> 16, sp_lifted);
            dst_u4[0] = d0;
            dst_u4[1] = d1;
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dst_u4[0] = z;
            dst_u4[1] = z;
        }
    };

    for (int base = split * 32 + warp * 16; base < total_keys; base += kSplits * 32) {
        if (lane < 16) {
            const int idx = base + lane;
            int kp = -1;
            if (idx < total_keys) {
                if (!sparse) {
                    kp = (idx == leaf_self_idx) ? leaf_self_slot : idx;
                } else if (idx < group_budget * 4) {
                    kp = sel[idx >> 2] * 4 + (idx & 3);
                } else {
                    kp = tail_stage_base + (idx - group_budget * 4);
                }
            }
            smem.main.s_kpos[warp][lane] = kp;
        }
        __syncwarp();

        const int tv = smem.main.s_kpos[warp][kv_tok];
        const uint64_t kv_head =
            tv >= 0 ? (static_cast<uint64_t>(tv) * num_kv_heads + kh) : 0ull;
        constexpr int kHeadBytes = kNvfp4 ? (kHeadDim / 2) : kHeadDim;
        constexpr int kGrpBytes = kNvfp4 ? 16 : 32;
        constexpr int kHalfBytes = kNvfp4 ? 8 : 16;
        const uint8_t* kq_ptr = k_q_buf + kv_head * kHeadBytes;
        const __nv_bfloat16* ks_ptr = k_s_buf + kv_head * 8;
        const uint8_t* vq_ptr = v_q_buf + kv_head * kHeadBytes;
        const __nv_bfloat16* vs_ptr = v_s_buf + kv_head * 8;

        auto load_q_chunk = [&](const uint8_t* ptr) -> uint4 {
            if constexpr (kNvfp4) {
                return e2m1x16_to_e4m3x16(load_kv_u2_evict(ptr, pol));
            } else {
                return load_kv_u4_evict_256b(ptr, pol);
            }
        };

        const uint4 ks_all =
            (tv >= 0) ? load_kv_u4_evict(ks_ptr, pol) : make_uint4(0u, 0u, 0u, 0u);
        uint4 cur_q = (tv >= 0) ? load_q_chunk(kq_ptr + kv_half * kHalfBytes)
                                : make_uint4(0u, 0u, 0u, 0u);
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const int buf = grp & 1;
            uint4 nxt_q = make_uint4(0u, 0u, 0u, 0u);
            if (grp < 7 && tv >= 0) {
                nxt_q = load_q_chunk(kq_ptr + (grp + 1) * kGrpBytes + kv_half * kHalfBytes);
            }
            dequant_store_prefetched(buf, cur_q, scale_pair_lifted(ks_all, grp), tv);
            __syncwarp();
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kk = grp * 2 + sub;
                uint32_t a[4];
                ldmatrix_x4(a, smem_addr(&smem.main.s_kv[warp][buf][ldm_k_row][sub * 16 + ldm_k_col]));
                const uint32_t b0 = smem.main.s_q[g][kk * 8 + t];
                const uint32_t b1 = smem.main.s_q[g][kk * 8 + t + 4];
                mma_bf16_m16n8k16(s_acc, a[0], a[1], a[2], a[3], b0, b1);
            }
            cur_q = nxt_q;
        }

        // Preload V scales + first V chunk before softmax so HBM latency overlaps softmax math.
        const uint4 vs_all =
            (tv >= 0) ? load_kv_u4_evict(vs_ptr, pol) : make_uint4(0u, 0u, 0u, 0u);
        cur_q = (tv >= 0) ? load_q_chunk(vq_ptr + kv_half * kHalfBytes)
                          : make_uint4(0u, 0u, 0u, 0u);

        const int tok0 = smem.main.s_kpos[warp][g];
        const int tok1 = smem.main.s_kpos[warp][g + 8];
        const float sc0 = tok0 >= 0 ? (s_acc[0] * kScaleLog2E) : -FLT_MAX;
        const float sc1 = tok0 >= 0 ? (s_acc[1] * kScaleLog2E) : -FLT_MAX;
        const float sc2 = tok1 >= 0 ? (s_acc[2] * kScaleLog2E) : -FLT_MAX;
        const float sc3 = tok1 >= 0 ? (s_acc[3] * kScaleLog2E) : -FLT_MAX;

        float m_tile0 = fmaxf(sc0, sc2);
        float m_tile1 = fmaxf(sc1, sc3);
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 16));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 8));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 4));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 16));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 8));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 4));

        const float m_new0 = fmaxf(m_h[0], m_tile0);
        const float m_new1 = fmaxf(m_h[1], m_tile1);
        const float alpha0 = (m_h[0] == -FLT_MAX) ? 0.0f : exp2f(m_h[0] - m_new0);
        const float alpha1 = (m_h[1] == -FLT_MAX) ? 0.0f : exp2f(m_h[1] - m_new1);
#pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            o_acc[dk][0] *= alpha0;
            o_acc[dk][2] *= alpha0;
            o_acc[dk][1] *= alpha1;
            o_acc[dk][3] *= alpha1;
        }

        const float p0 = tok0 >= 0 ? exp2f(sc0 - m_new0) : 0.0f;
        const float p1 = tok0 >= 0 ? exp2f(sc1 - m_new1) : 0.0f;
        const float p2 = tok1 >= 0 ? exp2f(sc2 - m_new0) : 0.0f;
        const float p3 = tok1 >= 0 ? exp2f(sc3 - m_new1) : 0.0f;

        float sum_p0 = p0 + p2;
        float sum_p1 = p1 + p3;
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 16);
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 8);
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 4);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 16);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 8);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 4);

        l_h[0] = fmaf(l_h[0], alpha0, sum_p0);
        l_h[1] = fmaf(l_h[1], alpha1, sum_p1);
        m_h[0] = m_new0;
        m_h[1] = m_new1;

        smem.main.s_p[warp][2 * t][g] = f32_to_bf16(p0);
        smem.main.s_p[warp][2 * t + 1][g] = f32_to_bf16(p1);
        smem.main.s_p[warp][2 * t][g + 8] = f32_to_bf16(p2);
        smem.main.s_p[warp][2 * t + 1][g + 8] = f32_to_bf16(p3);
        __syncwarp();
        const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_p[warp][g][2 * t]);
        const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_p[warp][g][2 * t + 8]);

#pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const int buf = grp & 1;
            uint4 nxt_q = make_uint4(0u, 0u, 0u, 0u);
            if (grp < 7 && tv >= 0) {
                nxt_q = load_q_chunk(vq_ptr + (grp + 1) * kGrpBytes + kv_half * kHalfBytes);
            }
            dequant_store_prefetched(buf, cur_q, scale_pair_lifted(vs_all, grp), tv);
            __syncwarp();
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int dk = grp * 2 + sub;
                uint32_t a[4];
                ldmatrix_x4_trans(
                    a, smem_addr(&smem.main.s_kv[warp][buf][ldm_v_tok][sub * 16 + ldm_v_dim]));
                mma_bf16_m16n8k16(o_acc[dk], a[0], a[1], a[2], a[3], pb0, pb1);
            }
            cur_q = nxt_q;
        }
    }

    // 3-barrier unioned-SMEM merge + coalesced writeback across all 8 heads (was 16 barriers).
    if (g == 0) {
        s_merge_m[warp][2 * t] = m_h[0];
        s_merge_m[warp][2 * t + 1] = m_h[1];
        s_merge_l[warp][2 * t] = l_h[0];
        s_merge_l[warp][2 * t + 1] = l_h[1];
    }
    __syncthreads();

    if (warp == 0) {
        const int h0 = 2 * t;
        const int h1 = h0 + 1;
#pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            smem.merge_o[h0][dk * 16 + g] = o_acc[dk][0];
            smem.merge_o[h0][dk * 16 + g + 8] = o_acc[dk][2];
            smem.merge_o[h1][dk * 16 + g] = o_acc[dk][1];
            smem.merge_o[h1][dk * 16 + g + 8] = o_acc[dk][3];
        }
    }
    __syncthreads();

    if (warp == 1) {
        const int h0 = 2 * t;
        const int h1 = h0 + 1;
        const float l0_0 = s_merge_l[0][h0], l1_0 = s_merge_l[1][h0];
        const float l0_1 = s_merge_l[0][h1], l1_1 = s_merge_l[1][h1];
        float m_all0 = -FLT_MAX;
        if (l0_0 > 0.0f) m_all0 = fmaxf(m_all0, s_merge_m[0][h0]);
        if (l1_0 > 0.0f) m_all0 = fmaxf(m_all0, s_merge_m[1][h0]);
        const float w0_0 = (l0_0 > 0.0f) ? exp2f(s_merge_m[0][h0] - m_all0) : 0.0f;
        const float w1_0 = (l1_0 > 0.0f) ? exp2f(s_merge_m[1][h0] - m_all0) : 0.0f;
        const float l_all0 = fmaf(l0_0, w0_0, l1_0 * w1_0);

        float m_all1 = -FLT_MAX;
        if (l0_1 > 0.0f) m_all1 = fmaxf(m_all1, s_merge_m[0][h1]);
        if (l1_1 > 0.0f) m_all1 = fmaxf(m_all1, s_merge_m[1][h1]);
        const float w0_1 = (l0_1 > 0.0f) ? exp2f(s_merge_m[0][h1] - m_all1) : 0.0f;
        const float w1_1 = (l1_1 > 0.0f) ? exp2f(s_merge_m[1][h1] - m_all1) : 0.0f;
        const float l_all1 = fmaf(l0_1, w0_1, l1_1 * w1_1);

        if (g == 0) {
            if constexpr (!kDirect) {
                const uint64_t ml0 =
                    (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + h0)) * kSplits + split;
                const uint64_t ml1 = ml0 + kSplits;
                part_m[ml0] = m_all0;
                part_l[ml0] = l_all0;
                part_m[ml1] = m_all1;
                part_l[ml1] = l_all1;
            }
            s_l_all[h0] = l_all0;
            s_l_all[h1] = l_all1;
        }
        if (l1_0 > 0.0f || l1_1 > 0.0f) {
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                const int d0 = dk * 16 + g;
                const int d8 = d0 + 8;
                smem.merge_o[h0][d0] = fmaf(smem.merge_o[h0][d0], w0_0, o_acc[dk][0] * w1_0);
                smem.merge_o[h0][d8] = fmaf(smem.merge_o[h0][d8], w0_0, o_acc[dk][2] * w1_0);
                smem.merge_o[h1][d0] = fmaf(smem.merge_o[h1][d0], w0_1, o_acc[dk][1] * w1_1);
                smem.merge_o[h1][d8] = fmaf(smem.merge_o[h1][d8], w0_1, o_acc[dk][3] * w1_1);
            }
        }
    }
    __syncthreads();

    if constexpr (kDirect) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float l_all = s_l_all[h];
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            const float4 o4 = reinterpret_cast<const float4*>(smem.merge_o[h])[tid];
            const uint64_t q_off =
                (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + h)) * kHeadDim + tid * 4;
            const uint2 g_raw = *reinterpret_cast<const uint2*>(gate + q_off);
            const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&g_raw);
            __nv_bfloat16 out4[4];
            out4[0] = f32_to_bf16((o4.x * inv_l) * sigmoidf_fast(bf16_to_f32(gp[0])));
            out4[1] = f32_to_bf16((o4.y * inv_l) * sigmoidf_fast(bf16_to_f32(gp[1])));
            out4[2] = f32_to_bf16((o4.z * inv_l) * sigmoidf_fast(bf16_to_f32(gp[2])));
            out4[3] = f32_to_bf16((o4.w * inv_l) * sigmoidf_fast(bf16_to_f32(gp[3])));
            *reinterpret_cast<uint2*>(attn_out + q_off) = *reinterpret_cast<const uint2*>(out4);
        }
    } else {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (s_l_all[h] > 0.0f) {
                const uint64_t ml_off =
                    (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + h)) * kSplits + split;
                reinterpret_cast<float4*>(part_o + ml_off * kHeadDim)[tid] =
                    reinterpret_cast<const float4*>(smem.merge_o[h])[tid];
            }
        }
    }
}

// PCIe-coalesced batched Host-KV GQA-8 attention body for NVFP4 (`kNvfp4=true`: 128B aligned
// 8-lane `uint4` bursts with V preloaded across K-MMA + Softmax, 12.0 KiB SMEM -> 8 CTAs/SM)
// and FP8 (`kNvfp4=false`: 256B aligned 16-lane `uint4` bursts, 16.0 KiB SMEM -> 6 CTAs/SM).
// Eliminates uncoalesced 16B/32B scattered PCIe reads and `L2::256B`/`L1::no_allocate` sysmem
// sector amplification. Supports both split-KV (`kDirect=false`) and direct single-split writeback
// (`kDirect=true`, zero `part_o` traffic and zero `reduce_n` launch).
template <bool kNvfp4, bool kDirect>
__device__ __forceinline__ void qsa_attention_host_gqa8_body(
    const __nv_bfloat16* q, const uint8_t* k_q_buf,
    const __nv_bfloat16* k_s_buf, const uint8_t* v_q_buf,
    const __nv_bfloat16* v_s_buf, const int32_t* sel,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    const __nv_bfloat16* gate, __nv_bfloat16* __restrict__ attn_out, int r,
    int kh, int split, int pos, bool sparse, int tail_stage_base, int num_q_heads,
    int num_kv_heads, int group_budget, int num_splits) {
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::ldmatrix_x4_trans;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_ptx::smem_addr;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e4m3x2_to_bf16x2_scaled;

    constexpr int kHeadDim = 256;
    constexpr int kRawCols = kNvfp4 ? 8 : 16;  // uint4s per token head (128B NVFP4, 256B FP8)
    const int kSplits = kDirect ? 1 : num_splits;
    constexpr float kScaleLog2E = 0.0625f * 1.4426950408889634f;  // (1 / sqrt(256)) * log2(e)
    const int tid = static_cast<int>(threadIdx.x);
    const int q_head_base = kh * 8;
    const int total_keys = sparse ? (group_budget * 4 + ((pos + 1) & 3)) : (pos + 1);

    if constexpr (!kDirect) {
        if (split * 32 >= total_keys) {
            if (tid < 8) {
                const uint64_t ml_off =
                    (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + tid)) * kSplits + split;
                part_m[ml_off] = -FLT_MAX;
                part_l[ml_off] = 0.0f;
            }
            return;
        }
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    __shared__ union {
        struct {
            uint32_t s_q[8][132];
            __nv_bfloat16 s_p[2][8][24];
            __align__(16) __nv_bfloat16 s_kv[2][16][40];
            __align__(16) uint4 s_raw[2][16][kRawCols];
            __align__(16) uint4 s_sc[2][16];
            int32_t s_kpos[2][16];
        } main;
        __align__(16) float merge_o[8][260];
    } smem;
    __shared__ float s_merge_m[2][8];
    __shared__ float s_merge_l[2][8];
    __shared__ float s_l_all[8];

    const uint64_t q_group_base = (static_cast<uint64_t>(r) * num_q_heads + q_head_base) * kHeadDim;
    const uint4* q_u4 = reinterpret_cast<const uint4*>(q + q_group_base);
#pragma unroll
    for (int i = tid; i < 8 * 32; i += 64) {
        reinterpret_cast<uint4*>(&smem.main.s_q[i >> 5][(i & 31) * 4])[0] = q_u4[i];
    }
    __syncthreads();

    float m_h[2] = {-FLT_MAX, -FLT_MAX};
    float l_h[2] = {0.0f, 0.0f};
    float o_acc[16][4];
#pragma unroll
    for (int dk = 0; dk < 16; ++dk) {
        o_acc[dk][0] = 0.0f;
        o_acc[dk][1] = 0.0f;
        o_acc[dk][2] = 0.0f;
        o_acc[dk][3] = 0.0f;
    }

    const int kv_tok = lane >> 1;
    const int kv_half = lane & 1;
    const int ldm_k_row = lane & 15;
    const int ldm_k_col = (lane >> 4) * 8;
    const int ldm_v_tok = ((lane >> 4) * 8) + (lane & 7);
    const int ldm_v_dim = ((lane >> 3) & 1) * 8;

    auto scale_pair_lifted = [&](const uint4& s_all, int grp) -> uint32_t {
        const uint32_t word = (grp < 2) ? s_all.x : (grp < 4) ? s_all.y : (grp < 6) ? s_all.z : s_all.w;
        const uint32_t su = (grp & 1) ? (word >> 16) : (word & 0xffffu);
        return bf16x2_mul(su | (su << 16), 0x77807780u);
    };
    auto dequant_store_smem = [&](const uint4& qv, uint32_t sp_lifted, int tv) {
        uint4* dst_u4 = reinterpret_cast<uint4*>(&smem.main.s_kv[warp][kv_tok][kv_half * 16]);
        if (tv >= 0) {
            uint4 d0, d1;
            d0.x = e4m3x2_to_bf16x2_scaled(qv.x & 0xffffu, sp_lifted);
            d0.y = e4m3x2_to_bf16x2_scaled(qv.x >> 16, sp_lifted);
            d0.z = e4m3x2_to_bf16x2_scaled(qv.y & 0xffffu, sp_lifted);
            d0.w = e4m3x2_to_bf16x2_scaled(qv.y >> 16, sp_lifted);
            d1.x = e4m3x2_to_bf16x2_scaled(qv.z & 0xffffu, sp_lifted);
            d1.y = e4m3x2_to_bf16x2_scaled(qv.z >> 16, sp_lifted);
            d1.z = e4m3x2_to_bf16x2_scaled(qv.w & 0xffffu, sp_lifted);
            d1.w = e4m3x2_to_bf16x2_scaled(qv.w >> 16, sp_lifted);
            dst_u4[0] = d0;
            dst_u4[1] = d1;
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dst_u4[0] = z;
            dst_u4[1] = z;
        }
    };
    auto unpack_raw_grp = [&](int grp) -> uint4 {
        if constexpr (kNvfp4) {
            const uint4 raw = smem.main.s_raw[warp][kv_tok][grp ^ (kv_tok & 7)];
            const uint2 half_w = (kv_half == 0) ? make_uint2(raw.x, raw.y) : make_uint2(raw.z, raw.w);
            return e2m1x16_to_e4m3x16(half_w);
        } else {
            return smem.main.s_raw[warp][kv_tok][(grp * 2 + kv_half) ^ (kv_tok & 7)];
        }
    };

    const int base_start = split * 32 + warp * 16;
    const int base_step = kSplits * 32;
    auto fill_kpos = [&](int base_pos) {
        if (lane < 16) {
            const int idx = base_pos + lane;
            int kp = -1;
            if (idx < total_keys) {
                if (!sparse) {
                    kp = idx;
                } else if (idx < group_budget * 4) {
                    kp = sel[idx >> 2] * 4 + (idx & 3);
                } else {
                    kp = tail_stage_base + (idx - group_budget * 4);
                }
            }
            smem.main.s_kpos[warp][lane] = kp;
        }
        __syncwarp();
    };

    uint4 pf_raw[kNvfp4 ? 4 : 1];
    uint4 pf_sc = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kNvfp4) {
        if (base_start < total_keys) {
            fill_kpos(base_start);
            const int t_in_4 = lane >> 3;  // 0..3
            const int c_u4 = lane & 7;     // 0..7 (8 lanes x 16B = 128B aligned burst)
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                const int tok = t4 * 4 + t_in_4;
                const int kp = smem.main.s_kpos[warp][tok];
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    pf_raw[t4] = reinterpret_cast<const uint4*>(k_q_buf + kv_head * 128)[c_u4];
                } else {
                    pf_raw[t4] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (lane < 16) {
                const int kp = smem.main.s_kpos[warp][lane];
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    pf_sc = *reinterpret_cast<const uint4*>(k_s_buf + kv_head * 8);
                }
            }
        }
    }

    for (int base = base_start; base < total_keys; base += base_step) {
        // Store prefetched K (NVFP4) or load K coalesced (FP8), then issue V preload.
        if constexpr (kNvfp4) {
            const int t_in_4 = lane >> 3;
            const int c_u4 = lane & 7;
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                const int tok = t4 * 4 + t_in_4;
                smem.main.s_raw[warp][tok][c_u4 ^ (tok & 7)] = pf_raw[t4];
            }
            if (lane < 16) {
                smem.main.s_sc[warp][lane] = pf_sc;
            }
            // Issue all 4 coalesced 128B V loads + V scales immediately so V's PCIe roundtrip
            // overlaps all 8 K-MMAs and online softmax!
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                const int tok = t4 * 4 + t_in_4;
                const int kp = smem.main.s_kpos[warp][tok];
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    pf_raw[t4] = reinterpret_cast<const uint4*>(v_q_buf + kv_head * 128)[c_u4];
                } else {
                    pf_raw[t4] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            pf_sc = make_uint4(0u, 0u, 0u, 0u);
            if (lane < 16) {
                const int kp = smem.main.s_kpos[warp][lane];
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    pf_sc = *reinterpret_cast<const uint4*>(v_s_buf + kv_head * 8);
                }
            }
        } else {
            fill_kpos(base);
            const int t_in_2 = lane >> 4;  // 0..1
            const int c_u4 = lane & 15;    // 0..15 (16 lanes x 16B = 256B aligned burst)
            uint4 ks_reg = make_uint4(0u, 0u, 0u, 0u);
            if (lane < 16) {
                const int kp = smem.main.s_kpos[warp][lane];
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    ks_reg = *reinterpret_cast<const uint4*>(k_s_buf + kv_head * 8);
                }
            }
#pragma unroll
            for (int t2 = 0; t2 < 8; ++t2) {
                const int tok = t2 * 2 + t_in_2;
                const int kp = smem.main.s_kpos[warp][tok];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    v = reinterpret_cast<const uint4*>(k_q_buf + kv_head * 256)[c_u4];
                }
                smem.main.s_raw[warp][tok][c_u4 ^ (tok & 7)] = v;
            }
            if (lane < 16) {
                smem.main.s_sc[warp][lane] = ks_reg;
            }
        }
        __syncwarp();

        const int tv = smem.main.s_kpos[warp][kv_tok];
        const uint4 ks_all = smem.main.s_sc[warp][kv_tok];
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const uint4 qv = (tv >= 0) ? unpack_raw_grp(grp) : make_uint4(0u, 0u, 0u, 0u);
            dequant_store_smem(qv, scale_pair_lifted(ks_all, grp), tv);
            __syncwarp();
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kk = grp * 2 + sub;
                uint32_t a[4];
                ldmatrix_x4(a, smem_addr(&smem.main.s_kv[warp][ldm_k_row][sub * 16 + ldm_k_col]));
                const uint32_t b0 = smem.main.s_q[g][kk * 8 + t];
                const uint32_t b1 = smem.main.s_q[g][kk * 8 + t + 4];
                mma_bf16_m16n8k16(s_acc, a[0], a[1], a[2], a[3], b0, b1);
            }
        }

        if constexpr (!kNvfp4) {
            // `s_raw` and `s_sc` are dead after K-MMA; load V coalesced 256B bursts before softmax.
            const int t_in_2 = lane >> 4;
            const int c_u4 = lane & 15;
            pf_sc = make_uint4(0u, 0u, 0u, 0u);
            if (lane < 16) {
                const int kp = smem.main.s_kpos[warp][lane];
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    pf_sc = *reinterpret_cast<const uint4*>(v_s_buf + kv_head * 8);
                }
            }
#pragma unroll
            for (int t2 = 0; t2 < 8; ++t2) {
                const int tok = t2 * 2 + t_in_2;
                const int kp = smem.main.s_kpos[warp][tok];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (kp >= 0) {
                    const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                    v = reinterpret_cast<const uint4*>(v_q_buf + kv_head * 256)[c_u4];
                }
                smem.main.s_raw[warp][tok][c_u4 ^ (tok & 7)] = v;
            }
            if (lane < 16) {
                smem.main.s_sc[warp][lane] = pf_sc;
            }
        }

        const int tok0 = smem.main.s_kpos[warp][g];
        const int tok1 = smem.main.s_kpos[warp][g + 8];
        const float sc0 = tok0 >= 0 ? (s_acc[0] * kScaleLog2E) : -FLT_MAX;
        const float sc1 = tok0 >= 0 ? (s_acc[1] * kScaleLog2E) : -FLT_MAX;
        const float sc2 = tok1 >= 0 ? (s_acc[2] * kScaleLog2E) : -FLT_MAX;
        const float sc3 = tok1 >= 0 ? (s_acc[3] * kScaleLog2E) : -FLT_MAX;

        float m_tile0 = fmaxf(sc0, sc2);
        float m_tile1 = fmaxf(sc1, sc3);
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 16));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 8));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 4));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 16));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 8));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 4));

        const float m_new0 = fmaxf(m_h[0], m_tile0);
        const float m_new1 = fmaxf(m_h[1], m_tile1);
        const float alpha0 = (m_h[0] == -FLT_MAX) ? 0.0f : exp2f(m_h[0] - m_new0);
        const float alpha1 = (m_h[1] == -FLT_MAX) ? 0.0f : exp2f(m_h[1] - m_new1);
#pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            o_acc[dk][0] *= alpha0;
            o_acc[dk][2] *= alpha0;
            o_acc[dk][1] *= alpha1;
            o_acc[dk][3] *= alpha1;
        }

        const float p0 = tok0 >= 0 ? exp2f(sc0 - m_new0) : 0.0f;
        const float p1 = tok0 >= 0 ? exp2f(sc1 - m_new1) : 0.0f;
        const float p2 = tok1 >= 0 ? exp2f(sc2 - m_new0) : 0.0f;
        const float p3 = tok1 >= 0 ? exp2f(sc3 - m_new1) : 0.0f;

        float sum_p0 = p0 + p2;
        float sum_p1 = p1 + p3;
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 16);
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 8);
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 4);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 16);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 8);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 4);

        l_h[0] = fmaf(l_h[0], alpha0, sum_p0);
        l_h[1] = fmaf(l_h[1], alpha1, sum_p1);
        m_h[0] = m_new0;
        m_h[1] = m_new1;

        smem.main.s_p[warp][2 * t][g] = f32_to_bf16(p0);
        smem.main.s_p[warp][2 * t + 1][g] = f32_to_bf16(p1);
        smem.main.s_p[warp][2 * t][g + 8] = f32_to_bf16(p2);
        smem.main.s_p[warp][2 * t + 1][g + 8] = f32_to_bf16(p3);
        if constexpr (kNvfp4) {
            const int t_in_4 = lane >> 3;
            const int c_u4 = lane & 7;
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                const int tok = t4 * 4 + t_in_4;
                smem.main.s_raw[warp][tok][c_u4 ^ (tok & 7)] = pf_raw[t4];
            }
            if (lane < 16) {
                smem.main.s_sc[warp][lane] = pf_sc;
            }
            // Software-pipeline NEXT tile's K across current tile's 8 V-MMAs!
            const int next_base = base + base_step;
            if (next_base < total_keys) {
                fill_kpos(next_base);
#pragma unroll
                for (int t4 = 0; t4 < 4; ++t4) {
                    const int tok = t4 * 4 + t_in_4;
                    const int kp = smem.main.s_kpos[warp][tok];
                    if (kp >= 0) {
                        const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                        pf_raw[t4] = reinterpret_cast<const uint4*>(k_q_buf + kv_head * 128)[c_u4];
                    } else {
                        pf_raw[t4] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                pf_sc = make_uint4(0u, 0u, 0u, 0u);
                if (lane < 16) {
                    const int kp = smem.main.s_kpos[warp][lane];
                    if (kp >= 0) {
                        const uint64_t kv_head = static_cast<uint64_t>(kp) * num_kv_heads + kh;
                        pf_sc = *reinterpret_cast<const uint4*>(k_s_buf + kv_head * 8);
                    }
                }
            }
        }
        __syncwarp();
        const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_p[warp][g][2 * t]);
        const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_p[warp][g][2 * t + 8]);
        const uint4 vs_all = smem.main.s_sc[warp][kv_tok];

#pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const uint4 qv = (tv >= 0) ? unpack_raw_grp(grp) : make_uint4(0u, 0u, 0u, 0u);
            dequant_store_smem(qv, scale_pair_lifted(vs_all, grp), tv);
            __syncwarp();
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int dk = grp * 2 + sub;
                uint32_t a[4];
                ldmatrix_x4_trans(
                    a, smem_addr(&smem.main.s_kv[warp][ldm_v_tok][sub * 16 + ldm_v_dim]));
                mma_bf16_m16n8k16(o_acc[dk], a[0], a[1], a[2], a[3], pb0, pb1);
            }
        }
    }

    if (g == 0) {
        s_merge_m[warp][2 * t] = m_h[0];
        s_merge_m[warp][2 * t + 1] = m_h[1];
        s_merge_l[warp][2 * t] = l_h[0];
        s_merge_l[warp][2 * t + 1] = l_h[1];
    }
    __syncthreads();

    if (warp == 0) {
        const int h0 = 2 * t;
        const int h1 = h0 + 1;
#pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            smem.merge_o[h0][dk * 16 + g] = o_acc[dk][0];
            smem.merge_o[h0][dk * 16 + g + 8] = o_acc[dk][2];
            smem.merge_o[h1][dk * 16 + g] = o_acc[dk][1];
            smem.merge_o[h1][dk * 16 + g + 8] = o_acc[dk][3];
        }
    }
    __syncthreads();

    if (warp == 1) {
        const int h0 = 2 * t;
        const int h1 = h0 + 1;
        const float l0_0 = s_merge_l[0][h0], l1_0 = s_merge_l[1][h0];
        const float l0_1 = s_merge_l[0][h1], l1_1 = s_merge_l[1][h1];
        float m_all0 = -FLT_MAX;
        if (l0_0 > 0.0f) m_all0 = fmaxf(m_all0, s_merge_m[0][h0]);
        if (l1_0 > 0.0f) m_all0 = fmaxf(m_all0, s_merge_m[1][h0]);
        const float w0_0 = (l0_0 > 0.0f) ? exp2f(s_merge_m[0][h0] - m_all0) : 0.0f;
        const float w1_0 = (l1_0 > 0.0f) ? exp2f(s_merge_m[1][h0] - m_all0) : 0.0f;
        const float l_all0 = fmaf(l0_0, w0_0, l1_0 * w1_0);

        float m_all1 = -FLT_MAX;
        if (l0_1 > 0.0f) m_all1 = fmaxf(m_all1, s_merge_m[0][h1]);
        if (l1_1 > 0.0f) m_all1 = fmaxf(m_all1, s_merge_m[1][h1]);
        const float w0_1 = (l0_1 > 0.0f) ? exp2f(s_merge_m[0][h1] - m_all1) : 0.0f;
        const float w1_1 = (l1_1 > 0.0f) ? exp2f(s_merge_m[1][h1] - m_all1) : 0.0f;
        const float l_all1 = fmaf(l0_1, w0_1, l1_1 * w1_1);

        if (g == 0) {
            if constexpr (!kDirect) {
                const uint64_t ml0 =
                    (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + h0)) * kSplits + split;
                const uint64_t ml1 = ml0 + kSplits;
                part_m[ml0] = m_all0;
                part_l[ml0] = l_all0;
                part_m[ml1] = m_all1;
                part_l[ml1] = l_all1;
            }
            s_l_all[h0] = l_all0;
            s_l_all[h1] = l_all1;
        }
        if (l1_0 > 0.0f || l1_1 > 0.0f) {
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                const int d0 = dk * 16 + g;
                const int d8 = d0 + 8;
                smem.merge_o[h0][d0] = fmaf(smem.merge_o[h0][d0], w0_0, o_acc[dk][0] * w1_0);
                smem.merge_o[h0][d8] = fmaf(smem.merge_o[h0][d8], w0_0, o_acc[dk][2] * w1_0);
                smem.merge_o[h1][d0] = fmaf(smem.merge_o[h1][d0], w0_1, o_acc[dk][1] * w1_1);
                smem.merge_o[h1][d8] = fmaf(smem.merge_o[h1][d8], w0_1, o_acc[dk][3] * w1_1);
            }
        }
    }
    __syncthreads();

    if constexpr (kDirect) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float l_all = s_l_all[h];
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            const float4 o4 = reinterpret_cast<const float4*>(smem.merge_o[h])[tid];
            const uint64_t q_off =
                (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + h)) * kHeadDim + tid * 4;
            const uint2 g_raw = *reinterpret_cast<const uint2*>(gate + q_off);
            const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&g_raw);
            __nv_bfloat16 out4[4];
            out4[0] = f32_to_bf16((o4.x * inv_l) * sigmoidf_fast(bf16_to_f32(gp[0])));
            out4[1] = f32_to_bf16((o4.y * inv_l) * sigmoidf_fast(bf16_to_f32(gp[1])));
            out4[2] = f32_to_bf16((o4.z * inv_l) * sigmoidf_fast(bf16_to_f32(gp[2])));
            out4[3] = f32_to_bf16((o4.w * inv_l) * sigmoidf_fast(bf16_to_f32(gp[3])));
            *reinterpret_cast<uint2*>(attn_out + q_off) = *reinterpret_cast<const uint2*>(out4);
        }
    } else {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (s_l_all[h] > 0.0f) {
                const uint64_t ml_off =
                    (static_cast<uint64_t>(r) * num_q_heads + (q_head_base + h)) * kSplits + split;
                reinterpret_cast<float4*>(part_o + ml_off * kHeadDim)[tid] =
                    reinterpret_cast<const float4*>(smem.merge_o[h])[tid];
            }
        }
    }
}


// Grid: (rows, num_kv_heads, 64), Block: 64 (2 warps).

// Multi-slot batched variant of `qwen4_qsa_attention_fp8_split_gqa8` with adaptive `num_splits`
// (64 for B<=8 -> 100% 0-ULP bit-exact with B=1; 16/8/4 for B=16/32/<64).
// Grid: (batch, num_kv_heads, num_splits), Block: 64 (2 warps).


// Single-split direct GPU FP8 batched QSA attention (`B >= 64`): writes `* sigmoid(gate)`
// directly to `attn_out`, eliminating `part_m/l/o` DRAM traffic and the `split_reduce_n` kernel.
// Grid: (batch, num_kv_heads, 1), Block: 64 (2 warps).


// Multi-slot batched Host-KV FP8 split-KV variant using coalesced 256B PCIe bursts.
// Grid: (batch, num_kv_heads, num_splits), Block: 64 (2 warps).


// Single-split direct Host-KV FP8 batched QSA attention (`B >= 64`) using coalesced 256B PCIe bursts.
// Grid: (batch, num_kv_heads, 1), Block: 64 (2 warps).


// Multi-slot batched NVFP4-g32 Host-KV variant reading packed 4-bit E2M1 KV via coalesced 128B
// PCIe bursts (0-ULP bit-exact with staged single-stream when `num_splits = 64`).
// Grid: (batch, num_kv_heads, num_splits), Block: 64 (2 warps).


// Single-split direct Host-KV NVFP4-g32 batched QSA attention (`B >= 64`): coalesced 128B PCIe
// bursts + direct `* sigmoid(gate)` writeback (zero `part_o` traffic, zero `reduce_n` launch).
// Grid: (batch, num_kv_heads, 1), Block: 64 (2 warps).


// Reduces the 64 split-KV partials from `qwen4_qsa_attention_fp8_split_gqa8` in deterministic
// ascending split order and applies `* sigmoid(gate)`.
// 8 CTAs/head (32 dims/CTA, 1 warp = 32 threads, zero SMEM, zero __syncthreads()) -> 128 CTAs at
// T=1 with 8-way pipelined loads for sparse mode (100% 0-ULP bit-exact ascending FMA order).
// Grid: (rows, num_q_heads, 8), Block: 32.

// Adaptive-split (`num_splits <= 32`) variant of `qwen4_qsa_attention_fp8_split_reduce`
// for batched decode (`B >= 16`), cutting `part_o` DRAM reads 4x-32x.
// Grid: (rows, num_q_heads, 8), Block: 32.


// ---------------------------------------------------------------------------
// 6. Qwen4 MoE: Router, Shared Expert SwiGLU, NVFP4 Routed Experts
// ---------------------------------------------------------------------------

// Softmax over `num_experts` (<= 256) logits -> parallel top-k `(expert_id, norm_weight)`.
// Grid: rows, Block: 256.

template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_update_k_verify_body(
    const __nv_bfloat16* __restrict__ idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const __nv_bfloat16* __restrict__ idx_tail_in, __nv_bfloat16* __restrict__ idx_tail_hist,
    void* __restrict__ k_comp_cache, __nv_bfloat16* __restrict__ leaf_k_comp_out,
    const int32_t* __restrict__ start_pos_ptr, const int32_t* branch_parent_ptr,
    const int32_t* rope_delta_ptr, int rows, float eps, float rope_theta) {
    constexpr int kDim = 128;
    const int d = threadIdx.x;
    if (d >= kDim) return;

    __shared__ float smem[4];
    __shared__ float rot_buf[64];
    const int start_pos = start_pos_ptr[0];
    const int rope_delta = (rope_delta_ptr != nullptr) ? rope_delta_ptr[0] : 0;
    const int bp = (branch_parent_ptr != nullptr) ? branch_parent_ptr[0] : (rows - 2);
    const bool has_branch = (bp >= 0 && bp < rows - 2);
    const int warp = d >> 5;
    const int lane = d & 31;

    __nv_bfloat16 t[4];
    __nv_bfloat16 t_bp[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        t[i] = idx_tail_in[i * kDim + d];
    }

    for (int r = 0; r < rows; ++r) {
        const bool is_leaf = has_branch && (r == rows - 1);
        if (is_leaf) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                t[i] = t_bp[i];
            }
        }
        const int pos = is_leaf ? (start_pos + bp + 1) : (start_pos + r);
        const int slot = pos & 3;
        t[slot] = idx_qk[static_cast<uint64_t>(r) * (5 * kDim) + 4 * kDim + d];
        if (slot == 3) {
            const float mean_v = 0.25f * (bf16_to_f32(t[0]) + bf16_to_f32(t[1]) +
                                          bf16_to_f32(t[2]) + bf16_to_f32(t[3]));
            const float km = bf16_to_f32(f32_to_bf16(mean_v));
            const float wsum = warp_sum(km * km);
            if (lane == 0) smem[warp] = wsum;
            __syncthreads();
            const float inv_rms =
                rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
            const float kn =
                bf16_to_f32(f32_to_bf16(km * inv_rms * (1.0f + bf16_to_f32(k_ln_w[d]))));
            if (d < 64) rot_buf[d] = kn;
            __syncthreads();
            const int g = pos >> 2;
            apply_partial_rope_64(rot_buf, g * 4 + rope_delta, rope_theta);
            __syncthreads();
            const float out_v = d < 64 ? rot_buf[d] : kn;
            if (is_leaf) {
                if (leaf_k_comp_out != nullptr) leaf_k_comp_out[d] = f32_to_bf16(out_v);
            } else {
                store_k_comp_group<kFp8Idx>(k_comp_cache, g, d, out_v, smem);
            }
            __syncthreads();
        }
        if (has_branch && r == bp) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                t_bp[i] = t[i];
            }
        }
        __nv_bfloat16* dst = idx_tail_hist + static_cast<uint64_t>(r) * (4 * kDim);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[i * kDim + d] = t[i];
        }
    }
}





// ---------------------------------------------------------------------------
// 9. Official BF16 & Block-128x128 FP8 Routed MoE Expert Kernels
// ---------------------------------------------------------------------------

// Decode (B=1) stacked BF16 routed expert gate + up + SwiGLU.
// `gate_up_w` layout: `[num_experts, 2 * inter, hidden]` (first `inter` rows = gate, next = up).
// Grid: (top_k, ceil(inter / 4)), Block: 128.



// Batched QSA KV prep (FP8 KV cache): per-slot `positions[r]` and per-slot FP8 KV pointers.
// Grid: (batch, num_q_heads + num_kv_heads), Block: 256.


// Batched QSA KV prep (NVFP4-g32 KV cache): per-slot `positions[r]` and per-slot packed E2M1
// KV pointers (`128 B` per KV head, half of FP8).
// Grid: (batch, num_q_heads + num_kv_heads), Block: 256.


// Batched QSA indexer query prep using per-row `positions[r]`.
// Grid: batch * 4, Block: 128.


// Batched QSA indexer key update across `batch` independent slots (1 token per slot).
// Grid: batch, Block: 128.
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_update_k_batch_body(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const uint64_t* __restrict__ tail_ptrs, const uint64_t* __restrict__ k_comp_ptrs,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ positions,
    const int32_t* rope_deltas, int batch, float eps, float rope_theta) {
    constexpr int kDim = 128;
    const int r = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (r >= batch || d >= kDim) return;
    pdl_wait();
    pdl_trigger();

    __shared__ float smem[4];
    __shared__ float rot_buf[64];
    const int slot = slot_ids[r];
    const int pos = positions[r];
    const int rope_delta = (rope_deltas != nullptr) ? rope_deltas[r] : 0;
    __nv_bfloat16* idx_tail = reinterpret_cast<__nv_bfloat16*>(tail_ptrs[slot]);
    void* k_comp_cache = reinterpret_cast<void*>(k_comp_ptrs[slot]);

    const int tail_slot = pos & 3;
    idx_tail[tail_slot * kDim + d] = idx_qk[static_cast<uint64_t>(r) * (5 * kDim) + 4 * kDim + d];
    if (tail_slot == 3) {
        const float mean_v = 0.25f * (bf16_to_f32(idx_tail[0 * kDim + d]) +
                                      bf16_to_f32(idx_tail[1 * kDim + d]) +
                                      bf16_to_f32(idx_tail[2 * kDim + d]) +
                                      bf16_to_f32(idx_tail[3 * kDim + d]));
        const int warp = d >> 5;
        const int lane = d & 31;
        const float wsum = warp_sum(mean_v * mean_v);
        if (lane == 0) smem[warp] = wsum;
        __syncthreads();
        const float inv_rms = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
        const float kn =
            bf16_to_f32(f32_to_bf16(mean_v * inv_rms * (1.0f + bf16_to_f32(k_ln_w[d]))));
        if (d < 64) rot_buf[d] = kn;
        __syncthreads();
        const int g = pos >> 2;
        apply_partial_rope_64(rot_buf, g * 4 + rope_delta, rope_theta);
        __syncthreads();
        store_k_comp_group<kFp8Idx>(k_comp_cache, g, d, d < 64 ? rot_buf[d] : kn, smem);
    }
}





// Batched QSA indexer score across `rows` independent slots starting at `row_offset`.
// Grid: (g_blocks, rows), Block: 256.
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_score_batch_body(
    const __nv_bfloat16* __restrict__ q_idx, const uint64_t* __restrict__ k_comp_ptrs,
    float* __restrict__ score_scratch, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions, int row_offset, int rows, int group_budget,
    int max_groups) {
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows) return;
    const int row = row_offset + r;
    const int pos = positions[row];
    const int num_complete = (pos + 1) >> 2;
    if (num_complete <= group_budget) return;

    const void* k_comp_cache = reinterpret_cast<const void*>(k_comp_ptrs[slot_ids[row]]);
    __shared__ __align__(16) uint4 smem_q[4][16];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 64) {
        const uint4* q_base_ptr =
            reinterpret_cast<const uint4*>(q_idx + static_cast<uint64_t>(row) * 512);
        smem_q[tid >> 4][tid & 15] = q_base_ptr[tid];
    }
    __syncthreads();

    constexpr float kScale = 0.08838834764831845f;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const unsigned hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const int g_stride = static_cast<int>(gridDim.x) * 16;

    for (int g = static_cast<int>(blockIdx.x) * 16 + hw; g < num_complete; g += g_stride) {
        uint4 kv;
        float g_scale = 1.0f;
        if constexpr (!kFp8Idx) {
            kv = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(k_comp_cache) +
                static_cast<uint64_t>(g) * 128)[hl];
        } else {
            const uint64_t blk_off = static_cast<uint64_t>(g >> 3) * kIdxFp8BlockBytes;
            const int sub = g & 7;
            const uint8_t* base = reinterpret_cast<const uint8_t*>(k_comp_cache) + blk_off;
            const uint2 raw =
                reinterpret_cast<const uint2*>(base + static_cast<uint64_t>(sub) * 128)[hl];
            kv = e4m3x8_to_bf16x8(raw);
            if (hl == 0) {
                g_scale = reinterpret_cast<const float*>(base + 1024)[sub];
            }
        }
        float d0 = dot8_bf16_u4(smem_q[0][hl], kv, 0.0f);
        float d1 = dot8_bf16_u4(smem_q[1][hl], kv, 0.0f);
        float d2 = dot8_bf16_u4(smem_q[2][hl], kv, 0.0f);
        float d3 = dot8_bf16_u4(smem_q[3][hl], kv, 0.0f);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            d0 += __shfl_xor_sync(hw_mask, d0, off, 16);
            d1 += __shfl_xor_sync(hw_mask, d1, off, 16);
            d2 += __shfl_xor_sync(hw_mask, d2, off, 16);
            d3 += __shfl_xor_sync(hw_mask, d3, off, 16);
        }
        if (hl == 0) {
            const float sc =
                (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) *
                (kScale * g_scale);
            score_scratch[static_cast<uint64_t>(r) * max_groups + g] = sc;
        }
    }
}





// Batched QSA indexer radix top-k using per-row `positions[row_offset + r]` (100% bit-exact with B=1).
// Grid: rows, Block: 1024.


// Batched BF16 QSA attention across `batch` independent slots (bit-exact with `qwen4_qsa_attention`).
// Grid: (batch, num_q_heads), Block: 256.


// ============================================================================
// NVFP4-4o6 Dense Projection Kernels (Ada sm_89 & Blackwell sm_120a)
// ============================================================================
// Uses exact BF16 scaled E2M1xE4M3 decoding (`e2m1x2_to_scaled_bf16x2` * `e4m3x2_scale_pairs`)
// with `mma.sync.aligned.m16n8k16` Tensor Cores and per-row F32 outer scale `s2`.
// Every kernel preloads only read-only weights/scales before `pdl_wait()`, supports `blockIdx.y`
// row tiling for `rows > 16` (`eval_sequence` & prefill), and preserves bit-exact K-order across
// `rows = 1`, `rows = 2..=8`, `rows = 9..=16`, and `rows > 16`.


template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_update_k_batch_verify_body(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const uint64_t* __restrict__ tail_ptrs, const uint64_t* __restrict__ k_comp_ptrs,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ base_positions,
    const int32_t* rope_deltas, __nv_bfloat16* __restrict__ idx_k_hist, int batch, int w, float eps,
    float rope_theta) {
    constexpr int kDim = 128;
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= batch || d >= kDim) return;
    pdl_wait();
    pdl_trigger();

    __shared__ float smem[4];
    __shared__ float rot_buf[64];
    __shared__ __nv_bfloat16 s_tail[4][kDim];
    const int slot = slot_ids[b];
    const int base_pos = base_positions[b];
    const int rope_delta = (rope_deltas != nullptr) ? rope_deltas[b] : 0;
    const __nv_bfloat16* idx_tail = reinterpret_cast<const __nv_bfloat16*>(tail_ptrs[slot]);
    void* k_comp_cache = reinterpret_cast<void*>(k_comp_ptrs[slot]);

#pragma unroll
    for (int t = 0; t < 4; ++t) {
        s_tail[t][d] = idx_tail[t * kDim + d];
    }
    const float kw = 1.0f + bf16_to_f32(k_ln_w[d]);
    const int warp = d >> 5;
    const int lane = d & 31;

    for (int j = 0; j < w; ++j) {
        const int r = b * w + j;
        const int pos = base_pos + j;
        const int tail_slot = pos & 3;
        const __nv_bfloat16 kv = idx_qk[static_cast<uint64_t>(r) * (5 * kDim) + 4 * kDim + d];
        idx_k_hist[static_cast<uint64_t>(r) * kDim + d] = kv;
        s_tail[tail_slot][d] = kv;
        if (tail_slot == 3) {
            const float mean_v =
                0.25f * (bf16_to_f32(s_tail[0][d]) + bf16_to_f32(s_tail[1][d]) +
                         bf16_to_f32(s_tail[2][d]) + bf16_to_f32(s_tail[3][d]));
            const float wsum = warp_sum(mean_v * mean_v);
            if (lane == 0) smem[warp] = wsum;
            __syncthreads();
            const float inv_rms = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
            const float kn = bf16_to_f32(f32_to_bf16(mean_v * inv_rms * kw));
            if (d < 64) rot_buf[d] = kn;
            __syncthreads();
            const int g = pos >> 2;
            apply_partial_rope_64(rot_buf, g * 4 + rope_delta, rope_theta);
            __syncthreads();
            store_k_comp_group<kFp8Idx>(k_comp_cache, g, d, d < 64 ? rot_buf[d] : kn, smem);
            __syncthreads();
        }
    }
}





// Single-launch post-verify commit of QSA `idx_tail` across all QSA layers and `B` streams.
// `layer_ptrs`: `num_qsa_layers * 2` u64s: `[tail_ptrs_arr, idx_k_hist]`.
// Grid: (batch, num_qsa_layers), Block: 128.


// Ragged batched QSA indexer key update (for variable-length per-stream MTP sync).
// Grid: batch, Block: 128.
template <bool kFp8Idx>
__device__ __forceinline__ void qsa_indexer_update_k_ragged_batch_body(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* __restrict__ k_ln_w,
    const uint64_t* __restrict__ tail_ptrs, const uint64_t* __restrict__ k_comp_ptrs,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ base_positions,
    const int32_t* rope_deltas, const int32_t* __restrict__ row_starts,
    const int32_t* __restrict__ row_counts, int batch, float eps, float rope_theta) {
    constexpr int kDim = 128;
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= batch || d >= kDim) return;
    pdl_wait();
    pdl_trigger();

    __shared__ float smem[4];
    __shared__ float rot_buf[64];
    const int slot = slot_ids[b];
    const int base_pos = base_positions[b];
    const int rope_delta = (rope_deltas != nullptr) ? rope_deltas[b] : 0;
    const int r0 = row_starts[b];
    const int cnt = row_counts[b];
    __nv_bfloat16* idx_tail = reinterpret_cast<__nv_bfloat16*>(tail_ptrs[slot]);
    void* k_comp_cache = reinterpret_cast<void*>(k_comp_ptrs[slot]);
    const float kw = 1.0f + bf16_to_f32(k_ln_w[d]);
    const int warp = d >> 5;
    const int lane = d & 31;

    for (int j = 0; j < cnt; ++j) {
        const int r = r0 + j;
        const int pos = base_pos + j;
        const int tail_slot = pos & 3;
        idx_tail[tail_slot * kDim + d] =
            idx_qk[static_cast<uint64_t>(r) * (5 * kDim) + 4 * kDim + d];
        if (tail_slot == 3) {
            const float mean_v = 0.25f * (bf16_to_f32(idx_tail[0 * kDim + d]) +
                                          bf16_to_f32(idx_tail[1 * kDim + d]) +
                                          bf16_to_f32(idx_tail[2 * kDim + d]) +
                                          bf16_to_f32(idx_tail[3 * kDim + d]));
            const float wsum = warp_sum(mean_v * mean_v);
            if (lane == 0) smem[warp] = wsum;
            __syncthreads();
            const float inv_rms = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / 128.0f + eps);
            const float kn = bf16_to_f32(f32_to_bf16(mean_v * inv_rms * kw));
            if (d < 64) rot_buf[d] = kn;
            __syncthreads();
            const int g = pos >> 2;
            apply_partial_rope_64(rot_buf, g * 4 + rope_delta, rope_theta);
            __syncthreads();
            store_k_comp_group<kFp8Idx>(k_comp_cache, g, d, d < 64 ? rot_buf[d] : kn, smem);
            __syncthreads();
        }
    }
}





// Gather `count` BF16 rows (`row_elems` multiple of 8) by row index: `dst[i] = src[src_rows[i]]`.
// Grid: (count, ceil((row_elems / 8) / 128)), Block: 128.

}  // namespace siphon_qwen4_qsa
