// Canonical Qwen 4 `gdn` device helpers for Laminar CUDA lowering.
// Lazily emitted once per translation unit when any kernel references `siphon_qwen4_gdn`.

namespace siphon_qwen4_gdn {

using namespace siphon_qwen4;

// Qwen 4 Gated DeltaNet (GDN) recurrence, conv1d, chunk-64 TC prefill, and gated RMSNorm CUDA kernels.



// Parallel prefill causal depthwise conv1d (`kernel_size=4, state_len=3`) + SiLU (read-only
// on `conv_state`). Vectorized `uint4` (8 channels/thread, 32 rows/CTA) when `channels % 8 == 0`
// for 16-byte coalesced DRAM loads/stores and 4x lower halo overhead (9.4% vs 37.5%).
// Follow with `qwen4_gdn_conv1d_update_state` to advance `conv_state[3, channels]`.
// Grid: (ceil(rows / 32), ceil((channels / 8) / 256)) when aligned, else (ceil(rows / 32), ceil(channels / 256)), Block: 256.


// Advances `conv_state[3, channels]` after `qwen4_gdn_conv1d_silu_parallel` for `rows` tokens.
// Grid: ceil(channels / 256), Block: 256.


// Register-resident exact F32 gated delta rule recurrence for decode (`rows == 1`) and
// small-batch (`rows < 32`). Each block owns 1 value head `h` and 16 `v`-columns (`v_tile in 0..8`):
// 4 warps = 128 threads (`8` k-groups x `16` v-cols), each thread holds `s_reg[16]`
// (`k_rows = kg*16..+16`). Launches 256 CTAs (100% SM utilization on RTX 5090, 1.50 waves) and
// matches `qwen4_gdn_recurrence_verify_record` and `qwen4_gdn_commit_replay` bit-for-bit.
// State layout: `S[num_v_heads, 128 (k), 128 (v)]` in F32.
// Grid: num_v_heads * 8 (= 256), Block: 128.


// Chunkwise parallel Tensor Core (`mma.sync.aligned.m16n8k16`) Gated DeltaNet prefill (`C = 32`).
// Keeps the F32 `[128, 32]` state tile resident in warp MMA accumulator registers across all
// 32-token chunks (`Grid = num_v_heads * 4 = 128` CTAs: 1.0 wave on both sm_89 and sm_120a,
// halving redundant Q/K/M/P/T work vs 256 CTAs), using 8 warps for 2x parallel GEMM/WY work,
// coalesced `uint2` Q/K/V loads, and precomputed per-chunk `s_exp_tail`.
// Grid: num_v_heads * 4 (= 128), Block: 256 (8 warps).


// ---------------------------------------------------------------------------
// 3-stage Chunk-64 Tensor Core Gated DeltaNet prefill (`rows >= 64`):
//   Stage 1 (`qwen4_gdn_chunk64_wy`):    100% parallel over `(chunk, v_head)` (1024 CTAs at 2K).
//                                        Normalizes Q/K, builds M, exact F32 64x64 WY inverse T,
//                                        and computes W = T*(beta*exp(g)*K), U0 = T*(beta*V).
//   Stage 2 (`qwen4_gdn_chunk64_state`): Sequential scan across chunks (32 chunks at 2K) with
//                                        only 3 Tensor Core GEMMs/chunk (`U = U0 - W*S`,
//                                        `QS = exp(g)*(Q*S)`, `S = decay*S + Khat^T*U`).
//   Stage 3 (`qwen4_gdn_chunk64_out`):   100% parallel over `(chunk, v_head)` (1024 CTAs at 2K).
//                                        Computes `P = tril(Q*K^T)*exp(g_i-g_j)` and
//                                        `O = QS + P*U` via Tensor Cores.
// Scratch tensors are head-major `[num_heads, rows, 128]` for contiguous 16 KiB chunk access.
// ---------------------------------------------------------------------------

// Stage 1: Grid: (ceil(rows / 64), num_v_heads), Block: 256 (8 warps), Dynamic SMEM: 50,176 B.


// Stage 2: Recurrent chunk-64 state scan across chunks with double-buffered `cp.async`
// pipelining of W / Q_norm / K_norm behind Tensor Core MMAs.
// Keeps F32 state S[128, 32] in warp MMA registers (`s_reg[4][4]`) across all 64-token chunks.
// Grid: num_v_heads * 4 (= 128), Block: 256 (8 warps). Static SMEM: 48,640 B (< 48 KiB, 0 spills).

// kStateFmt: 0 = F32, 1 = FP16, 2 = BF16.
template <int kStateFmt>
__device__ __forceinline__ void gdn_chunk64_state_impl(
    const __nv_bfloat16* __restrict__ q_norm_buf, const __nv_bfloat16* __restrict__ k_norm_buf,
    const __nv_bfloat16* __restrict__ w_buf, __nv_bfloat16* __restrict__ u_buf,
    __nv_bfloat16* __restrict__ qs_buf, const float* __restrict__ exp_g_buf,
    const float* __restrict__ exp_tail_buf, void* __restrict__ state_raw, int rows, int num_k_heads,
    int num_v_heads) {
    using siphon_ptx::cp_async16_ca_zfill;
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::ldmatrix_x2_trans;
    using siphon_ptx::ldmatrix_x4;
    using siphon_ptx::ldmatrix_x4_trans;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_ptx::smem_addr;

    constexpr int kHeadDim = 128;
    constexpr int kChunk = 64;
    constexpr int kVTile = 32;

    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int v_tile = static_cast<int>(blockIdx.x) & 3;
    if (h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int kh = h / (num_v_heads / num_k_heads);
    const int v_col_base = v_tile * kVTile;

    __shared__ __align__(16) __nv_bfloat16 s_a[2][kChunk][kHeadDim];  // Double-buffered (32,768 B)
    __shared__ __align__(16) __nv_bfloat16 s_sbf[kHeadDim][40];       // 10,240 B
    __shared__ __align__(16) __nv_bfloat16 s_u[kChunk][40];           // 5,120 B

    auto swiz = [](int row, int col) -> int { return col ^ ((row & 7) << 3); };
    auto pack_bf16x2_f = [](float lo, float hi) -> uint32_t {
        const uint16_t a = __bfloat16_as_ushort(f32_to_bf16(lo));
        const uint16_t b = __bfloat16_as_ushort(f32_to_bf16(hi));
        return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
    };

    float s_reg[4][4];
    const int s_kr0 = warp * 16 + g;
    const int s_kr1 = s_kr0 + 8;
    if constexpr (kStateFmt == 0) {
        const float* s_head =
            reinterpret_cast<const float*>(state_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc = v_col_base + n * 8 + 2 * t;
            s_reg[n][0] = s_head[s_kr0 * kHeadDim + vc];
            s_reg[n][1] = s_head[s_kr0 * kHeadDim + vc + 1];
            s_reg[n][2] = s_head[s_kr1 * kHeadDim + vc];
            s_reg[n][3] = s_head[s_kr1 * kHeadDim + vc + 1];
        }
    } else if constexpr (kStateFmt == 3) {
        const uint8_t* s_head =
            reinterpret_cast<const uint8_t*>(state_raw) + static_cast<uint64_t>(h) * kGdnFp8HeadBytes;
        const float* s_scales = reinterpret_cast<const float*>(s_head + kHeadDim * kHeadDim);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc = v_col_base + n * 8 + 2 * t;
            const float sc0 = s_scales[vc];
            const float sc1 = s_scales[vc + 1];
            const float2 r0 = unpack_e4m3x2_scaled(
                *reinterpret_cast<const uint16_t*>(s_head + s_kr0 * kHeadDim + vc), sc0, sc1);
            const float2 r1 = unpack_e4m3x2_scaled(
                *reinterpret_cast<const uint16_t*>(s_head + s_kr1 * kHeadDim + vc), sc0, sc1);
            s_reg[n][0] = r0.x;
            s_reg[n][1] = r0.y;
            s_reg[n][2] = r1.x;
            s_reg[n][3] = r1.y;
        }
    } else {
        const uint16_t* s_head = reinterpret_cast<const uint16_t*>(state_raw) +
                                 static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
        constexpr bool kBf16 = (kStateFmt == 2);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc = v_col_base + n * 8 + 2 * t;
            const float2 r0 = unpack_state2<kBf16>(
                *reinterpret_cast<const uint32_t*>(s_head + s_kr0 * kHeadDim + vc));
            const float2 r1 = unpack_state2<kBf16>(
                *reinterpret_cast<const uint32_t*>(s_head + s_kr1 * kHeadDim + vc));
            s_reg[n][0] = r0.x;
            s_reg[n][1] = r0.y;
            s_reg[n][2] = r1.x;
            s_reg[n][3] = r1.y;
        }
    }

    const int ldm_row = lane & 15;
    const int ldm_col = (lane >> 4) * 8;
    const int ldm_tr_tok = ((lane >> 4) * 8) + (lane & 7);
    const int ldm_tr_dim = ((lane >> 3) & 1) * 8;
    const int wm = warp >> 1;  // 0..3
    const int wn = warp & 1;   // 0..1
    const int r_tile = wm * 16;
    const int n_base = wn * 2;
    const int cp_d0 = (lane & 15) * 8;
    const int cp_r_off = warp * 8 + (lane >> 4);

    const uint64_t kh_row_base = static_cast<uint64_t>(kh) * rows;
    const uint64_t vh_row_base = static_cast<uint64_t>(h) * rows;

    auto issue_tile_cp_async = [&](int dst_buf, const __nv_bfloat16* src_base, uint64_t row_base_h,
                                   int r_base_c, int c_len_c) {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int r = cp_r_off + sub * 2;
            const int valid = (r < c_len_c) ? 16 : 0;
            const __nv_bfloat16* src =
                src_base + (row_base_h + r_base_c + (r < c_len_c ? r : 0)) * kHeadDim + cp_d0;
            cp_async16_ca_zfill(&s_a[dst_buf][r][swiz(r, cp_d0)], src, valid);
        }
        cp_async_commit();
    };

    // Prefetch chunk 0's W into s_a[0].
    int buf = 0;
    issue_tile_cp_async(0, w_buf, vh_row_base, 0, min(kChunk, rows));

    for (int r_base = 0; r_base < rows; r_base += kChunk) {
        const int c_len = min(kChunk, rows - r_base);
        const int nxt = buf ^ 1;

        // While W and Q arrive, preload U0, K and the per-token decay factors.
        issue_tile_cp_async(nxt, q_norm_buf, kh_row_base, r_base, c_len);
        uint32_t u0[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = r_tile + g + 8 * i;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int col = v_col_base + (n_base + n) * 8 + 2 * t;
                u0[i][n] = row < c_len ? *reinterpret_cast<const uint32_t*>(
                    u_buf + (vh_row_base + r_base + row) * kHeadDim + col) : 0u;
            }
        }

#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc = n * 8 + 2 * t;
            *reinterpret_cast<uint32_t*>(&s_sbf[s_kr0][vc]) =
                pack_bf16x2_f(s_reg[n][0], s_reg[n][1]);
            *reinterpret_cast<uint32_t*>(&s_sbf[s_kr1][vc]) =
                pack_bf16x2_f(s_reg[n][2], s_reg[n][3]);
        }
        uint4 k_raw[4];
        float tail[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = cp_r_off + 2 * i;
            k_raw[i] = r < c_len ? *reinterpret_cast<const uint4*>(
                k_norm_buf + (kh_row_base + r_base + r) * kHeadDim + cp_d0) : make_uint4(0, 0, 0, 0);
            tail[i] = r < c_len ? exp_tail_buf[vh_row_base + r_base + r] : 0.0f;
        }
        const float* eg = exp_g_buf + vh_row_base + r_base;
        const float decay_chunk = eg[c_len - 1];
        const float eg0 = r_tile + g < c_len ? eg[r_tile + g] : 0.0f;
        const float eg1 = r_tile + g + 8 < c_len ? eg[r_tile + g + 8] : 0.0f;

        cp_async_wait<0>();
        __syncthreads();

        // Reuse each BF16 state fragment for both W*S and Q*S in the same K order.
        {
            float acc[2][4] = {};
            float qs[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t a[4], q[4];
                const int ar = r_tile + ldm_row;
                ldmatrix_x4(q, smem_addr(&s_a[nxt][ar][swiz(ar, kk * 16 + ldm_col)]));
                ldmatrix_x4(a, smem_addr(&s_a[buf][ar][swiz(ar, kk * 16 + ldm_col)]));
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    uint32_t b[2];
                    ldmatrix_x2_trans(b, smem_addr(&s_sbf[kk * 16 + (lane & 15)][(n_base + n) * 8]));
                    mma_bf16_m16n8k16(qs[n], q[0], q[1], q[2], q[3], b[0], b[1]);
                    mma_bf16_m16n8k16(acc[n], a[0], a[1], a[2], a[3], b[0], b[1]);
                }
            }
            const int row0 = r_tile + g;
            const int row1 = row0 + 8;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int c_loc = (n_base + n) * 8 + 2 * t;
                const int c_glb = v_col_base + c_loc;
                if (row0 < c_len) {
                    uint32_t* u_ptr = reinterpret_cast<uint32_t*>(
                        u_buf + (vh_row_base + r_base + row0) * kHeadDim + c_glb);
                    const uint32_t u0_pk = u0[0][n];
                    const uint32_t u_pk =
                        pack_bf16x2_f(bf16_lo(u0_pk) - acc[n][0], bf16_hi(u0_pk) - acc[n][1]);
                    *u_ptr = u_pk;
                    *reinterpret_cast<uint32_t*>(&s_u[row0][c_loc]) = u_pk;
                } else {
                    *reinterpret_cast<uint32_t*>(&s_u[row0][c_loc]) = 0u;
                }
                if (row1 < c_len) {
                    uint32_t* u_ptr = reinterpret_cast<uint32_t*>(
                        u_buf + (vh_row_base + r_base + row1) * kHeadDim + c_glb);
                    const uint32_t u0_pk = u0[1][n];
                    const uint32_t u_pk =
                        pack_bf16x2_f(bf16_lo(u0_pk) - acc[n][2], bf16_hi(u0_pk) - acc[n][3]);
                    *u_ptr = u_pk;
                    *reinterpret_cast<uint32_t*>(&s_u[row1][c_loc]) = u_pk;
                } else {
                    *reinterpret_cast<uint32_t*>(&s_u[row1][c_loc]) = 0u;
                }
            }
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int c_glb = v_col_base + (n_base + n) * 8 + 2 * t;
                if (row0 < c_len) {
                    *reinterpret_cast<uint32_t*>(qs_buf + (vh_row_base + r_base + row0) * kHeadDim +
                                                 c_glb) =
                        pack_bf16x2_f(eg0 * qs[n][0], eg0 * qs[n][1]);
                }
                if (row1 < c_len) {
                    *reinterpret_cast<uint32_t*>(qs_buf + (vh_row_base + r_base + row1) * kHeadDim +
                                                 c_glb) =
                        pack_bf16x2_f(eg1 * qs[n][2], eg1 * qs[n][3]);
                }
            }
        }
        __syncthreads();

        // Q and W are consumed. Reuse their buffers for the next W and the current Khat.
        const bool has_next = (r_base + kChunk) < rows;
        if (has_next) {
            issue_tile_cp_async(nxt, w_buf, vh_row_base, r_base + kChunk,
                                min(kChunk, rows - (r_base + kChunk)));
        }
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int r = cp_r_off + sub * 2;
            const float sc = tail[sub];
            const uint4 kv = k_raw[sub];
            auto scale = [&](uint32_t x) {
                return pack_bf16x2_f(bf16_lo(x) * sc, bf16_hi(x) * sc);
            };
            *reinterpret_cast<uint4*>(&s_a[buf][r][swiz(r, cp_d0)]) =
                make_uint4(scale(kv.x), scale(kv.y), scale(kv.z), scale(kv.w));
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            s_reg[n][0] *= decay_chunk;
            s_reg[n][1] *= decay_chunk;
            s_reg[n][2] *= decay_chunk;
            s_reg[n][3] *= decay_chunk;
        }
        __syncthreads();

        // State update: S[128, 32] += Khat^T[128, 64] * U[64, 32] (overlapped with next W load).
        const int k_row_base = warp * 16;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int tok_base = kk * 16;
            uint32_t a[4];
            const int atok = tok_base + ldm_tr_tok;
            ldmatrix_x4_trans(a, smem_addr(&s_a[buf][atok][swiz(atok, k_row_base + ldm_tr_dim)]));
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b[2];
                ldmatrix_x2_trans(b, smem_addr(&s_u[tok_base + (lane & 15)][n * 8]));
                mma_bf16_m16n8k16(s_reg[n], a[0], a[1], a[2], a[3], b[0], b[1]);
            }
        }
        __syncthreads();
        buf = nxt;
    }

    if constexpr (kStateFmt == 0) {
        float* s_head =
            reinterpret_cast<float*>(state_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc = v_col_base + n * 8 + 2 * t;
            s_head[s_kr0 * kHeadDim + vc] = s_reg[n][0];
            s_head[s_kr0 * kHeadDim + vc + 1] = s_reg[n][1];
            s_head[s_kr1 * kHeadDim + vc] = s_reg[n][2];
            s_head[s_kr1 * kHeadDim + vc + 1] = s_reg[n][3];
        }
    } else if constexpr (kStateFmt == 3) {
        uint8_t* s_head =
            reinterpret_cast<uint8_t*>(state_raw) + static_cast<uint64_t>(h) * kGdnFp8HeadBytes;
        float* s_scales = reinterpret_cast<float*>(s_head + kHeadDim * kHeadDim);
        // Reuse dead `s_a[0]` SMEM for `[8 warps][32 v_cols]` per-column amax reduction.
        float* smem_amax = reinterpret_cast<float*>(&s_a[0][0][0]);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float m0 = fmaxf(fabsf(s_reg[n][0]), fabsf(s_reg[n][2]));
            float m1 = fmaxf(fabsf(s_reg[n][1]), fabsf(s_reg[n][3]));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
            if (g == 0) {
                const int cl = n * 8 + 2 * t;
                smem_amax[warp * 32 + cl] = m0;
                smem_amax[warp * 32 + cl + 1] = m1;
            }
        }
        __syncthreads();
        if (tid < 32) {
            float am = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                am = fmaxf(am, smem_amax[w * 32 + tid]);
            }
            const float sc = gdn_fp8_col_scale(am);
            s_scales[v_col_base + tid] = sc;
            smem_amax[tid] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int cl = n * 8 + 2 * t;
            const int vc = v_col_base + cl;
            const float inv0 = smem_amax[cl];
            const float inv1 = smem_amax[cl + 1];
            *reinterpret_cast<uint16_t*>(s_head + s_kr0 * kHeadDim + vc) =
                pack_e4m3x2_f32(s_reg[n][0] * inv0, s_reg[n][1] * inv1);
            *reinterpret_cast<uint16_t*>(s_head + s_kr1 * kHeadDim + vc) =
                pack_e4m3x2_f32(s_reg[n][2] * inv0, s_reg[n][3] * inv1);
        }
    } else {
        uint16_t* s_head = reinterpret_cast<uint16_t*>(state_raw) +
                           static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
        constexpr bool kBf16 = (kStateFmt == 2);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc = v_col_base + n * 8 + 2 * t;
            *reinterpret_cast<uint32_t*>(s_head + s_kr0 * kHeadDim + vc) =
                pack_state2<kBf16>(s_reg[n][0], s_reg[n][1]);
            *reinterpret_cast<uint32_t*>(s_head + s_kr1 * kHeadDim + vc) =
                pack_state2<kBf16>(s_reg[n][2], s_reg[n][3]);
        }
    }
}










// Stage 3: Intra-chunk output O = QS + tril(Q*K^T)*exp(g_i-g_j) * U via Tensor Cores.
// Grid: (ceil(rows / 64), num_v_heads), Block: 256 (8 warps). Static SMEM: 41,216 B (2 CTAs/SM).


// `Qwen4MoeTextRMSNormGated`: RMSNorm(x, eps) -> bf16 * weight (NO +1!) * act(gate_f32).
// Vectorized 1-warp-per-head (`uint2` = 4 BF16s/lane, 0 SMEM, 0 `__syncthreads()`, PDL).
// Supports 1 warp/CTA (`Block = 32`) for small `total_heads` and 4 warps/CTA (`Block = 128`)
// for larger batches (`total_heads >= 128`). `use_sigmoid != 0` uses sigmoid, else silu.
// Grid: ceil(total_heads / warps_per_cta), Block: 32 or 128.


// Vectorized prefill `Qwen4MoeTextRMSNormGated` (`uint2` = 4 BF16s/lane, 1 warp = 1 head of 128,
// ZERO `__syncthreads()`!) with optional fused MXFP8 quantization (`x_q != nullptr`, skipping
// the dead BF16 write to `out` when `out == nullptr`).
// Grid: ceil(total_heads / 4), Block: 128 (4 warps).


// ---------------------------------------------------------------------------
// 5. Qwen Sparse Attention (QSA) & Indexer
// ---------------------------------------------------------------------------

// Splits `q_proj_out [rows, num_q_heads, 512]` into Q (normed + partial RoPE 64) and gate,
// norms + partial RoPEs K and writes K & V into the layer's KV cache at `pos = *pos_ptr + r`.
// Grid: (rows, num_q_heads + num_kv_heads), Block: 256 (= head_dim).



// Read-only verify variant of GDN recurrence: reads `state_in` without mutating it, writes each
// post-token recurrent state to `state_hist[r, num_v_heads, 128, 128]`.
// Grid: num_v_heads * 4 (= 128), Block: 256 (8 warps, s_reg[16]).


// Zero-snapshot read-only verify variant of GDN recurrence: reads `state_in` ONCE, overlaps
// warp-parallel precomputation of all `rows <= 8` `(q_norm, k_norm, decay, beta)` with the
// `state_in` DRAM load, and uses double-buffered `smem_red` to cut barriers from 32 to 17.
// 100% bit-exact with `qwen4_gdn_recurrence`.
// Grid: num_v_heads * 4 (= 128), Block: 256 (8 warps, s_reg[16]).


// In-place post-verify GDN state commit: replays `keep` (`1..=8`) recorded `(k, v, decay, beta)`
// updates onto `state` in-place AND fuses the `conv` rollback copy (`3 * conv_dim` BF16) to
// eliminate 30 separate D2D memcpy launches.
// Grid: num_v_heads * 4 (= 128), Block: 256 (8 warps, s_reg[16]).


// Batched post-verify GDN state commit across ALL `num_layers` GDN layers in ONE kernel launch
// (eliminates 30 sequential graph-node launches and ~62 us/round of inter-launch GPU idle gaps).
// Each entry in `layer_ptrs` is 6 device addresses:
//   [0]=rec_k, [1]=rec_v, [2]=rec_db, [3]=state, [4]=conv_hist_base, [5]=conv_dst.
// Grid: (num_v_heads * 8, num_layers or 1), Block: 128 (4 warps = 8 k-groups x 16 v-cols).


// Read-only verify variant of QSA indexer key updater: reads `idx_tail_in` without mutating it
// and saves each post-token tail to `idx_tail_hist[r, 4, 128]`.
// Grid: 1, Block: 128.



// Batched Gated DeltaNet exact F32 recurrence (1 step per independent slot, PDL, bit-exact with B=1).
// Uses `float2` (`LDG.E.EF.64` / `STG.E.EF.64`) streaming (`.cs`) 128-byte cache-line coalesced
// state access across 32 v-cols/CTA (`Grid = (num_v_heads * 4, batch)`), avoiding 96 MiB L2
// thrashing across 30 GDN layers while preserving 5 CTAs/SM occupancy.
// Grid: (num_v_heads * 4, batch), Block: 128.
__device__ __forceinline__ float2 ld_global_cs_f2(const float* p) {
    float2 v;
    asm volatile("ld.global.cs.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_global_cs_f2(float* p, float2 v) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(v.x), "f"(v.y) : "memory");
}



// Batched QSA KV prep (BF16 KV cache): per-slot `positions[r]` and `k_ptrs`/`v_ptrs`.
// Grid: (batch, num_q_heads + num_kv_heads), Block: 256.


// Single-stream decode & short-chunk (`rows < 64`) GDN recurrence with FP16/BF16 state storage.
// Grid: num_v_heads * 4 (= 128), Block: 128 (8 k-groups x 16 uint32 pairs = 32 v-cols/CTA).
template <bool kBf16>
__device__ __forceinline__ void gdn_recurrence_u16_impl(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, uint16_t* state,
    __nv_bfloat16* __restrict__ core_out, int rows, int num_k_heads, int num_v_heads) {
    constexpr int kHeadDim = 128;
    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int v_tile = static_cast<int>(blockIdx.x) & 3;
    if (h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kg = tid >> 4;
    const int vc2 = tid & 15;
    const int v_col0 = v_tile * 32 + vc2 * 2;
    const int k_base = kg * 16;
    const int kh = h / (num_v_heads / num_k_heads);
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int qkv_stride = 2 * key_dim + value_dim;

    __shared__ float smem_q[kHeadDim];
    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][32];
    __shared__ float smem_red_out[8][32];
    __shared__ float smem_qnorm[4];
    __shared__ float smem_knorm[4];

    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    pdl_wait();
    pdl_trigger();

    uint16_t* s_head = state + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
    float2 s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_reg[j] = unpack_state2<kBf16>(ld_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0));
    }

    constexpr float kQScale = 0.08838834764831845f;

    for (int r = 0; r < rows; ++r) {
        const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;
        const float q_raw = bf16_to_f32(row_qkv[kh * kHeadDim + tid]);
        const float k_raw = bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);
        const float q_sq = warp_sum(q_raw * q_raw);
        const float k_sq = warp_sum(k_raw * k_raw);
        if (lane == 0) {
            smem_qnorm[warp] = q_sq;
            smem_knorm[warp] = k_sq;
        }
        __syncthreads();
        const float q_inv =
            rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;
        const float k_inv =
            rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);
        smem_q[tid] = q_raw * q_inv;
        smem_k[tid] = k_raw * k_inv;
        __syncthreads();

        const float beta =
            sigmoidf_fast(bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));
        const float a_val = bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);
        const float decay = expf(neg_a * softplusf(a_val + dt_b));
        const __nv_bfloat16* v_ptr = row_qkv + 2 * key_dim + h * kHeadDim + v_col0;
        const float v_val0 = bf16_to_f32(v_ptr[0]);
        const float v_val1 = bf16_to_f32(v_ptr[1]);

        float kv_part0 = 0.0f;
        float kv_part1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float kj = smem_k[k_base + j];
            s_reg[j].x *= decay;
            s_reg[j].y *= decay;
            kv_part0 = fmaf(s_reg[j].x, kj, kv_part0);
            kv_part1 = fmaf(s_reg[j].y, kj, kv_part1);
        }
        smem_red[kg][vc2 * 2] = kv_part0;
        smem_red[kg][vc2 * 2 + 1] = kv_part1;
        __syncthreads();
        const float kv_mem0 =
            ((smem_red[0][vc2 * 2] + smem_red[1][vc2 * 2]) +
             (smem_red[2][vc2 * 2] + smem_red[3][vc2 * 2])) +
            ((smem_red[4][vc2 * 2] + smem_red[5][vc2 * 2]) +
             (smem_red[6][vc2 * 2] + smem_red[7][vc2 * 2]));
        const float kv_mem1 =
            ((smem_red[0][vc2 * 2 + 1] + smem_red[1][vc2 * 2 + 1]) +
             (smem_red[2][vc2 * 2 + 1] + smem_red[3][vc2 * 2 + 1])) +
            ((smem_red[4][vc2 * 2 + 1] + smem_red[5][vc2 * 2 + 1]) +
             (smem_red[6][vc2 * 2 + 1] + smem_red[7][vc2 * 2 + 1]));
        const float delta0 = (v_val0 - kv_mem0) * beta;
        const float delta1 = (v_val1 - kv_mem1) * beta;

        float out_part0 = 0.0f;
        float out_part1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float kj = smem_k[k_base + j];
            const float qj = smem_q[k_base + j];
            s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
            s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
            out_part0 = fmaf(s_reg[j].x, qj, out_part0);
            out_part1 = fmaf(s_reg[j].y, qj, out_part1);
        }
        smem_red_out[kg][vc2 * 2] = out_part0;
        smem_red_out[kg][vc2 * 2 + 1] = out_part1;
        __syncthreads();
        if (kg == 0) {
            const float out_val0 =
                ((smem_red_out[0][vc2 * 2] + smem_red_out[1][vc2 * 2]) +
                 (smem_red_out[2][vc2 * 2] + smem_red_out[3][vc2 * 2])) +
                ((smem_red_out[4][vc2 * 2] + smem_red_out[5][vc2 * 2]) +
                 (smem_red_out[6][vc2 * 2] + smem_red_out[7][vc2 * 2]));
            const float out_val1 =
                ((smem_red_out[0][vc2 * 2 + 1] + smem_red_out[1][vc2 * 2 + 1]) +
                 (smem_red_out[2][vc2 * 2 + 1] + smem_red_out[3][vc2 * 2 + 1])) +
                ((smem_red_out[4][vc2 * 2 + 1] + smem_red_out[5][vc2 * 2 + 1]) +
                 (smem_red_out[6][vc2 * 2 + 1] + smem_red_out[7][vc2 * 2 + 1]));
            __nv_bfloat16* dst = core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col0;
            dst[0] = f32_to_bf16(out_val0);
            dst[1] = f32_to_bf16(out_val1);
        }
        if (r + 1 < rows) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                s_reg[j] = unpack_state2<kBf16>(pack_state2<kBf16>(s_reg[j].x, s_reg[j].y));
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        st_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0,
                         pack_state2<kBf16>(s_reg[j].x, s_reg[j].y));
    }
}

// Read-only verify variant for FP16/BF16 GDN recurrent state.
// Grid: num_v_heads * 4 (= 128), Block: 128 (8 k-groups x 16 uint32 pairs = 32 v-cols/CTA).
template <bool kBf16>
__device__ __forceinline__ void gdn_recurrence_verify_record_u16_impl(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in,
    const __nv_bfloat16* a_in, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, const uint16_t* state_in,
    float* __restrict__ rec_k, float* __restrict__ rec_v, float* __restrict__ rec_db,
    __nv_bfloat16* __restrict__ core_out, const int32_t* branch_parent_ptr, int rows,
    int num_k_heads, int num_v_heads) {
    constexpr int kHeadDim = 128;
    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int v_tile = static_cast<int>(blockIdx.x) & 3;
    if (h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kg = tid >> 4;
    const int vc2 = tid & 15;
    const int v_col0 = v_tile * 32 + vc2 * 2;
    const int k_base = kg * 16;
    const int kv_ratio = num_v_heads / num_k_heads;
    const int kh = h / kv_ratio;
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int qkv_stride = 2 * key_dim + value_dim;

    __shared__ float smem_q[8][kHeadDim];
    __shared__ float smem_k[8][kHeadDim];
    __shared__ float smem_v[8][32];
    __shared__ float smem_decay[8];
    __shared__ float smem_beta[8];
    __shared__ float smem_red_kv[8][32];
    __shared__ float smem_red_out[8][32];
    __shared__ uint32_t smem_s_bp[128][16];

    // Preload read-only per-head parameters, round-constant `branch_parent`, and read-only
    // `state_in` (1 MiB/layer) BEFORE `pdl_wait()` so state DRAM reads overlap `conv1d_silu_verify`.
    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    const int bp = (branch_parent_ptr != nullptr) ? branch_parent_ptr[0] : (rows - 2);
    const bool has_branch = (bp >= 0 && bp < rows - 2);
    const uint64_t head_elems = static_cast<uint64_t>(kHeadDim * kHeadDim);
    const uint16_t* s_in_head = state_in + static_cast<uint64_t>(h) * head_elems;
    float2 s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_reg[j] =
            unpack_state2<kBf16>(ld_global_cs_u32(s_in_head + (k_base + j) * kHeadDim + v_col0));
    }
    asm volatile(""
                 :
                 : "f"(s_reg[0].x), "f"(s_reg[4].x), "f"(s_reg[8].x), "f"(s_reg[12].x));
    pdl_wait();
    pdl_trigger();

    constexpr float kQScale = 0.08838834764831845f;
    const int v_col_lane = v_tile * 32 + lane;

    // Tile verify rows in 8-row chunks so SMEM stays at 19 KiB while supporting `rows <= 16`.
    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int chunk = min(8, rows - r0);
        for (int lr = warp; lr < chunk; lr += 4) {
            const int r = r0 + lr;
            const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;
            const __nv_bfloat16* q_ptr = row_qkv + kh * kHeadDim;
            const __nv_bfloat16* k_ptr = row_qkv + key_dim + kh * kHeadDim;
            const float q0 = bf16_to_f32(q_ptr[lane]);
            const float q1 = bf16_to_f32(q_ptr[lane + 32]);
            const float q2 = bf16_to_f32(q_ptr[lane + 64]);
            const float q3 = bf16_to_f32(q_ptr[lane + 96]);
            const float k0 = bf16_to_f32(k_ptr[lane]);
            const float k1 = bf16_to_f32(k_ptr[lane + 32]);
            const float k2 = bf16_to_f32(k_ptr[lane + 64]);
            const float k3 = bf16_to_f32(k_ptr[lane + 96]);

            const float qs0 = warp_sum(q0 * q0);
            const float qs1 = warp_sum(q1 * q1);
            const float qs2 = warp_sum(q2 * q2);
            const float qs3 = warp_sum(q3 * q3);
            const float ks0 = warp_sum(k0 * k0);
            const float ks1 = warp_sum(k1 * k1);
            const float ks2 = warp_sum(k2 * k2);
            const float ks3 = warp_sum(k3 * k3);

            const float q_inv = rsqrtf(qs0 + qs1 + qs2 + qs3 + 1e-6f) * kQScale;
            const float k_inv = rsqrtf(ks0 + ks1 + ks2 + ks3 + 1e-6f);
            smem_q[lr][lane] = q0 * q_inv;
            smem_q[lr][lane + 32] = q1 * q_inv;
            smem_q[lr][lane + 64] = q2 * q_inv;
            smem_q[lr][lane + 96] = q3 * q_inv;
            const float kn0 = k0 * k_inv;
            const float kn1 = k1 * k_inv;
            const float kn2 = k2 * k_inv;
            const float kn3 = k3 * k_inv;
            smem_k[lr][lane] = kn0;
            smem_k[lr][lane + 32] = kn1;
            smem_k[lr][lane + 64] = kn2;
            smem_k[lr][lane + 96] = kn3;
            if (v_tile == 0 && (h % kv_ratio) == 0) {
                float* rk = rec_k + (static_cast<uint64_t>(r) * num_k_heads + kh) * kHeadDim;
                rk[lane] = kn0;
                rk[lane + 32] = kn1;
                rk[lane + 64] = kn2;
                rk[lane + 96] = kn3;
            }
            const float v_val = bf16_to_f32(row_qkv[2 * key_dim + h * kHeadDim + v_col_lane]);
            smem_v[lr][lane] = v_val;
            rec_v[(static_cast<uint64_t>(r) * num_v_heads + h) * kHeadDim + v_col_lane] = v_val;
            if (lane == 0) {
                const float beta =
                    sigmoidf_fast(bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));
                const float a_val = bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);
                const float decay = expf(neg_a * softplusf(a_val + dt_b));
                smem_decay[lr] = decay;
                smem_beta[lr] = beta;
                if (v_tile == 0) {
                    const uint64_t db_off = (static_cast<uint64_t>(r) * num_v_heads + h) * 2;
                    rec_db[db_off] = decay;
                    rec_db[db_off + 1] = beta;
                }
            }
        }
        __syncthreads();

        for (int lr = 0; lr < chunk; ++lr) {
            const int r = r0 + lr;
            const float decay = smem_decay[lr];
            const float beta = smem_beta[lr];
            const float v_val0 = smem_v[lr][vc2 * 2];
            const float v_val1 = smem_v[lr][vc2 * 2 + 1];
            const float* sk = &smem_k[lr][k_base];
            const float* sq = &smem_q[lr][k_base];

            float kv_part0 = 0.0f;
            float kv_part1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float kj = sk[j];
                s_reg[j].x *= decay;
                s_reg[j].y *= decay;
                kv_part0 = fmaf(s_reg[j].x, kj, kv_part0);
                kv_part1 = fmaf(s_reg[j].y, kj, kv_part1);
            }
            smem_red_kv[kg][vc2 * 2] = kv_part0;
            smem_red_kv[kg][vc2 * 2 + 1] = kv_part1;
            __syncthreads();
            const float kv_mem0 =
                ((smem_red_kv[0][vc2 * 2] + smem_red_kv[1][vc2 * 2]) +
                 (smem_red_kv[2][vc2 * 2] + smem_red_kv[3][vc2 * 2])) +
                ((smem_red_kv[4][vc2 * 2] + smem_red_kv[5][vc2 * 2]) +
                 (smem_red_kv[6][vc2 * 2] + smem_red_kv[7][vc2 * 2]));
            const float kv_mem1 =
                ((smem_red_kv[0][vc2 * 2 + 1] + smem_red_kv[1][vc2 * 2 + 1]) +
                 (smem_red_kv[2][vc2 * 2 + 1] + smem_red_kv[3][vc2 * 2 + 1])) +
                ((smem_red_kv[4][vc2 * 2 + 1] + smem_red_kv[5][vc2 * 2 + 1]) +
                 (smem_red_kv[6][vc2 * 2 + 1] + smem_red_kv[7][vc2 * 2 + 1]));
            const float delta0 = (v_val0 - kv_mem0) * beta;
            const float delta1 = (v_val1 - kv_mem1) * beta;

            float out_part0 = 0.0f;
            float out_part1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float kj = sk[j];
                const float qj = sq[j];
                s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
                s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
                out_part0 = fmaf(s_reg[j].x, qj, out_part0);
                out_part1 = fmaf(s_reg[j].y, qj, out_part1);
            }
            smem_red_out[kg][vc2 * 2] = out_part0;
            smem_red_out[kg][vc2 * 2 + 1] = out_part1;
            __syncthreads();
            if (kg == 0) {
                const float out_val0 =
                    ((smem_red_out[0][vc2 * 2] + smem_red_out[1][vc2 * 2]) +
                     (smem_red_out[2][vc2 * 2] + smem_red_out[3][vc2 * 2])) +
                    ((smem_red_out[4][vc2 * 2] + smem_red_out[5][vc2 * 2]) +
                     (smem_red_out[6][vc2 * 2] + smem_red_out[7][vc2 * 2]));
                const float out_val1 =
                    ((smem_red_out[0][vc2 * 2 + 1] + smem_red_out[1][vc2 * 2 + 1]) +
                     (smem_red_out[2][vc2 * 2 + 1] + smem_red_out[3][vc2 * 2 + 1])) +
                    ((smem_red_out[4][vc2 * 2 + 1] + smem_red_out[5][vc2 * 2 + 1]) +
                     (smem_red_out[6][vc2 * 2 + 1] + smem_red_out[7][vc2 * 2 + 1]));
                __nv_bfloat16* dst =
                    core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col0;
                dst[0] = f32_to_bf16(out_val0);
                dst[1] = f32_to_bf16(out_val1);
            }
            if (r + 1 < rows) {
                const bool save_bp = has_branch && (r == bp);
                const bool load_bp = has_branch && (r + 1 == rows - 1);
                if (load_bp) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        s_reg[j] = unpack_state2<kBf16>(smem_s_bp[tid][j]);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const uint32_t packed = pack_state2<kBf16>(s_reg[j].x, s_reg[j].y);
                        if (save_bp) smem_s_bp[tid][j] = packed;
                        s_reg[j] = unpack_state2<kBf16>(packed);
                    }
                }
            }
        }
        if (r0 + 8 < rows) {
            __syncthreads();
        }
    }
}

// Batched post-verify GDN state commit across all GDN layers for FP16/BF16 state.
// Grid: (num_v_heads * 4, num_layers or 1), Block: 128.
template <bool kBf16>
__device__ __forceinline__ void gdn_commit_replay_batch_u16_impl(
    const uint64_t* __restrict__ layer_ptrs, int num_layers, int slot, int conv_elems, int keep,
    int leaf_row, int num_k_heads, int num_v_heads, const int32_t* __restrict__ slot_ptr) {
    pdl_trigger();
    if (slot_ptr != nullptr) {
        slot = slot_ptr[0];
        keep = slot + 1;
    }
    constexpr int kHeadDim = 128;
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int conv_slot = (leaf_row >= 0) ? leaf_row : slot;
    const int h = b >> 2;
    const int v_tile = b & 3;
    const int kg = tid >> 4;
    const int vc2 = tid & 15;
    const int v_col0 = v_tile * 32 + vc2 * 2;
    const int k_base = kg * 16;
    const int kh = h / (num_v_heads / num_k_heads);
    const uint64_t head_elems = static_cast<uint64_t>(kHeadDim * kHeadDim);

    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][32];

    for (int layer = static_cast<int>(blockIdx.y); layer < num_layers;
         layer += static_cast<int>(gridDim.y)) {
        const uint64_t* lp = layer_ptrs + static_cast<uint64_t>(layer) * 6;
        const float* __restrict__ rec_k = reinterpret_cast<const float*>(lp[0]);
        const float* __restrict__ rec_v = reinterpret_cast<const float*>(lp[1]);
        const float* __restrict__ rec_db = reinterpret_cast<const float*>(lp[2]);
        uint16_t* __restrict__ state = reinterpret_cast<uint16_t*>(lp[3]);
        const __nv_bfloat16* __restrict__ conv_hist = reinterpret_cast<const __nv_bfloat16*>(lp[4]);
        __nv_bfloat16* __restrict__ conv_dst = reinterpret_cast<__nv_bfloat16*>(lp[5]);

        if (conv_hist != nullptr && conv_dst != nullptr) {
            const __nv_bfloat16* conv_src =
                conv_hist + static_cast<uint64_t>(conv_slot) * conv_elems;
            const int vec8 = conv_elems >> 3;
            const int gtid = b * 128 + tid;
            const int stride = static_cast<int>(gridDim.x) * 128;
            const uint4* cs = reinterpret_cast<const uint4*>(conv_src);
            uint4* cd = reinterpret_cast<uint4*>(conv_dst);
            for (int i = gtid; i < vec8; i += stride) {
                cd[i] = cs[i];
            }
        }

        if (h >= num_v_heads) continue;

        uint16_t* s_head = state + static_cast<uint64_t>(h) * head_elems;
        float2 s_reg[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] =
                unpack_state2<kBf16>(ld_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0));
        }

        for (int r = 0; r < keep; ++r) {
            const int r_idx = (leaf_row >= 0 && r == keep - 1) ? leaf_row : r;
            smem_k[tid] = rec_k[(static_cast<uint64_t>(r_idx) * num_k_heads + kh) * kHeadDim + tid];
            const float* rv =
                rec_v + (static_cast<uint64_t>(r_idx) * num_v_heads + h) * kHeadDim + v_col0;
            const float v_val0 = rv[0];
            const float v_val1 = rv[1];
            const uint64_t db_off = (static_cast<uint64_t>(r_idx) * num_v_heads + h) * 2;
            const float decay = rec_db[db_off];
            const float beta = rec_db[db_off + 1];
            __syncthreads();

            float kv_part0 = 0.0f;
            float kv_part1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float kj = smem_k[k_base + j];
                s_reg[j].x *= decay;
                s_reg[j].y *= decay;
                kv_part0 = fmaf(s_reg[j].x, kj, kv_part0);
                kv_part1 = fmaf(s_reg[j].y, kj, kv_part1);
            }
            smem_red[kg][vc2 * 2] = kv_part0;
            smem_red[kg][vc2 * 2 + 1] = kv_part1;
            __syncthreads();
            const float kv_mem0 =
                ((smem_red[0][vc2 * 2] + smem_red[1][vc2 * 2]) +
                 (smem_red[2][vc2 * 2] + smem_red[3][vc2 * 2])) +
                ((smem_red[4][vc2 * 2] + smem_red[5][vc2 * 2]) +
                 (smem_red[6][vc2 * 2] + smem_red[7][vc2 * 2]));
            const float kv_mem1 =
                ((smem_red[0][vc2 * 2 + 1] + smem_red[1][vc2 * 2 + 1]) +
                 (smem_red[2][vc2 * 2 + 1] + smem_red[3][vc2 * 2 + 1])) +
                ((smem_red[4][vc2 * 2 + 1] + smem_red[5][vc2 * 2 + 1]) +
                 (smem_red[6][vc2 * 2 + 1] + smem_red[7][vc2 * 2 + 1]));
            const float delta0 = (v_val0 - kv_mem0) * beta;
            const float delta1 = (v_val1 - kv_mem1) * beta;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float kj = smem_k[k_base + j];
                s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
                s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
            }
            if (r + 1 < keep) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    s_reg[j] = unpack_state2<kBf16>(pack_state2<kBf16>(s_reg[j].x, s_reg[j].y));
                }
                __syncthreads();
            }
        }

#pragma unroll
        for (int j = 0; j < 16; ++j) {
            st_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0,
                             pack_state2<kBf16>(s_reg[j].x, s_reg[j].y));
        }
        if (layer + static_cast<int>(gridDim.y) < num_layers) {
            __syncthreads();
        }
    }
}

// Batched decode (`B = 2..16`) GDN recurrence with vectorized `uint2` `.cs` (128B coalesced per
// half-warp) FP16/BF16 state loads & stores.
// Grid: (num_v_heads * 2, batch), Block: 128 (8 k-groups x 16 uint2 quads = 64 v-cols/CTA).
template <bool kBf16>
__device__ __forceinline__ void gdn_recurrence_batch_u16_impl(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const uint64_t* __restrict__ state_ptrs, const int32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ core_out, int batch, int num_k_heads, int num_v_heads) {
    constexpr int kHeadDim = 128;
    const int h = static_cast<int>(blockIdx.x) >> 1;
    const int v_tile = static_cast<int>(blockIdx.x) & 1;
    const int r = static_cast<int>(blockIdx.y);
    if (r >= batch || h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kg = tid >> 4;
    const int vc4 = tid & 15;
    const int v_col0 = v_tile * 64 + vc4 * 4;
    const int k_base = kg * 16;
    const int kh = h / (num_v_heads / num_k_heads);
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int qkv_stride = 2 * key_dim + value_dim;

    __shared__ float smem_q[kHeadDim];
    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][64];
    __shared__ float smem_red_out[8][64];
    __shared__ float smem_qnorm[4];
    __shared__ float smem_knorm[4];

    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    pdl_wait();
    pdl_trigger();

    uint16_t* state = reinterpret_cast<uint16_t*>(state_ptrs[slot_ids[r]]);
    uint16_t* s_head = state + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
    float4 s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint2 raw = ld_global_cs_u2(s_head + (k_base + j) * kHeadDim + v_col0);
        const float2 p0 = unpack_state2<kBf16>(raw.x);
        const float2 p1 = unpack_state2<kBf16>(raw.y);
        s_reg[j] = make_float4(p0.x, p0.y, p1.x, p1.y);
    }

    constexpr float kQScale = 0.08838834764831845f;
    const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;
    const float q_raw = bf16_to_f32(row_qkv[kh * kHeadDim + tid]);
    const float k_raw = bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);
    const float q_sq = warp_sum(q_raw * q_raw);
    const float k_sq = warp_sum(k_raw * k_raw);
    if (lane == 0) {
        smem_qnorm[warp] = q_sq;
        smem_knorm[warp] = k_sq;
    }
    __syncthreads();
    const float q_inv =
        rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;
    const float k_inv =
        rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);
    smem_q[tid] = q_raw * q_inv;
    smem_k[tid] = k_raw * k_inv;
    __syncthreads();

    const float beta =
        sigmoidf_fast(bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));
    const float a_val = bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);
    const float decay = expf(neg_a * softplusf(a_val + dt_b));
    const uint2 v_raw =
        *reinterpret_cast<const uint2*>(row_qkv + 2 * key_dim + h * kHeadDim + v_col0);
    const float v0 = bf16_lo(v_raw.x);
    const float v1 = bf16_hi(v_raw.x);
    const float v2 = bf16_lo(v_raw.y);
    const float v3 = bf16_hi(v_raw.y);

    float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float kj = smem_k[k_base + j];
        s_reg[j].x *= decay;
        s_reg[j].y *= decay;
        s_reg[j].z *= decay;
        s_reg[j].w *= decay;
        kv0 = fmaf(s_reg[j].x, kj, kv0);
        kv1 = fmaf(s_reg[j].y, kj, kv1);
        kv2 = fmaf(s_reg[j].z, kj, kv2);
        kv3 = fmaf(s_reg[j].w, kj, kv3);
    }
    const int c0 = vc4 * 4;
    smem_red[kg][c0 + 0] = kv0;
    smem_red[kg][c0 + 1] = kv1;
    smem_red[kg][c0 + 2] = kv2;
    smem_red[kg][c0 + 3] = kv3;
    __syncthreads();

    auto red8 = [&](float (&arr)[8][64], int col) -> float {
        return ((arr[0][col] + arr[1][col]) + (arr[2][col] + arr[3][col])) +
               ((arr[4][col] + arr[5][col]) + (arr[6][col] + arr[7][col]));
    };
    const float delta0 = (v0 - red8(smem_red, c0 + 0)) * beta;
    const float delta1 = (v1 - red8(smem_red, c0 + 1)) * beta;
    const float delta2 = (v2 - red8(smem_red, c0 + 2)) * beta;
    const float delta3 = (v3 - red8(smem_red, c0 + 3)) * beta;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float kj = smem_k[k_base + j];
        const float qj = smem_q[k_base + j];
        s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
        s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
        s_reg[j].z = fmaf(kj, delta2, s_reg[j].z);
        s_reg[j].w = fmaf(kj, delta3, s_reg[j].w);
        o0 = fmaf(s_reg[j].x, qj, o0);
        o1 = fmaf(s_reg[j].y, qj, o1);
        o2 = fmaf(s_reg[j].z, qj, o2);
        o3 = fmaf(s_reg[j].w, qj, o3);
    }
    smem_red_out[kg][c0 + 0] = o0;
    smem_red_out[kg][c0 + 1] = o1;
    smem_red_out[kg][c0 + 2] = o2;
    smem_red_out[kg][c0 + 3] = o3;
    __syncthreads();

    if (kg == 0) {
        const uint2 packed_out = make_uint2(
            pack_bf16x2_f32(red8(smem_red_out, c0 + 0), red8(smem_red_out, c0 + 1)),
            pack_bf16x2_f32(red8(smem_red_out, c0 + 2), red8(smem_red_out, c0 + 3)));
        *reinterpret_cast<uint2*>(core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim +
                                  v_col0) = packed_out;
    }

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint2 packed = make_uint2(pack_state2<kBf16>(s_reg[j].x, s_reg[j].y),
                                        pack_state2<kBf16>(s_reg[j].z, s_reg[j].w));
        st_global_cs_u2(s_head + (k_base + j) * kHeadDim + v_col0, packed);
    }
}

// 3-in-1 single-token decode GDN step: fuses `gdn_conv1d_silu` + `gdn_recurrence_{fp16,bf16}` +
// `rms_norm_gated` into ONE PDL kernel (eliminating 60 kernel launches/step across 30 GDN layers,
// 100% 0-ULP bit-exact). Uses per-key-head `qk_done[kh]` (last-of-8 updates Q/K conv_state
// race-free; V slice is disjoint across CTAs) and per-value-head `head_done[h]` (last-of-4 runs
// exact 1-warp `rms_norm_gated` reading L2-coherent `core_out`).
// Grid: num_v_heads * 4 (= 128), Block: 128.
template <bool kBf16>
__device__ __forceinline__ void gdn_fused_step_u16_impl(
    const __nv_bfloat16* raw_qkv, const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* conv_state, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const __nv_bfloat16* x_mixed, const __nv_bfloat16* __restrict__ w_b,
    const __nv_bfloat16* __restrict__ w_a,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const __nv_bfloat16* z_in, const __nv_bfloat16* __restrict__ norm_w, uint16_t* state,
    __nv_bfloat16* core_out, __nv_bfloat16* __restrict__ normed_out, uint32_t* qk_done,
    uint32_t* head_done, int num_k_heads, int num_v_heads, float eps, int use_sigmoid) {
    constexpr int kHeadDim = 128;
    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int v_tile = static_cast<int>(blockIdx.x) & 3;
    if (h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kg = tid >> 4;
    const int vc2 = tid & 15;
    const int v_col0 = v_tile * 32 + vc2 * 2;
    const int k_base = kg * 16;
    const int kv_ratio = num_v_heads / num_k_heads;
    const int kh = h / kv_ratio;
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int conv_dim = 2 * key_dim + value_dim;

    __shared__ float smem_q[kHeadDim];
    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_v[32];
    __shared__ float smem_red[8][32];
    __shared__ float smem_red_out[8][32];
    __shared__ float smem_qnorm[4];
    __shared__ float smem_knorm[4];
    __shared__ float smem_ba[8];
    __shared__ int s_qk_last;
    __shared__ int s_head_last;

    // Preload read-only weights plus previous-step `state` (1 MiB/layer), `conv_state`,
    // and fused `in_proj_b`/`in_proj_a` dot products against `x_mixed` before `pdl_wait()`
    // so everything overlaps `in_proj_qkv`/`in_proj_z` with zero aux_stream fork/join.
    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    float fused_beta = 0.0f;
    float fused_decay = 0.0f;
    if (x_mixed != nullptr) {
        const uint4* xv = reinterpret_cast<const uint4*>(x_mixed);
        const uint4* bv = reinterpret_cast<const uint4*>(w_b + static_cast<uint64_t>(h) * 2048);
        const uint4* av = reinterpret_cast<const uint4*>(w_a + static_cast<uint64_t>(h) * 2048);
        const uint4 x0 = xv[tid];
        const uint4 x1 = xv[tid + 128];
        const uint4 b0 = __ldg(bv + tid);
        const uint4 b1 = __ldg(bv + tid + 128);
        const uint4 a0 = __ldg(av + tid);
        const uint4 a1 = __ldg(av + tid + 128);
        auto dot8 = [](uint4 w, uint4 v) -> float {
            float acc = fmaf(bf16_lo(w.x), bf16_lo(v.x), 0.0f);
            acc = fmaf(bf16_hi(w.x), bf16_hi(v.x), acc);
            acc = fmaf(bf16_lo(w.y), bf16_lo(v.y), acc);
            acc = fmaf(bf16_hi(w.y), bf16_hi(v.y), acc);
            acc = fmaf(bf16_lo(w.z), bf16_lo(v.z), acc);
            acc = fmaf(bf16_hi(w.z), bf16_hi(v.z), acc);
            acc = fmaf(bf16_lo(w.w), bf16_lo(v.w), acc);
            acc = fmaf(bf16_hi(w.w), bf16_hi(v.w), acc);
            return acc;
        };
        const float bs = warp_sum(dot8(b0, x0) + dot8(b1, x1));
        const float as = warp_sum(dot8(a0, x0) + dot8(a1, x1));
        if (lane == 0) {
            smem_ba[warp] = bs;
            smem_ba[4 + warp] = as;
        }
        __syncthreads();
        const float b_f = bf16_to_f32(
            f32_to_bf16((smem_ba[0] + smem_ba[1]) + (smem_ba[2] + smem_ba[3])));
        const float a_f = bf16_to_f32(
            f32_to_bf16((smem_ba[4] + smem_ba[5]) + (smem_ba[6] + smem_ba[7])));
        fused_beta = sigmoidf_fast(b_f);
        fused_decay = expf(neg_a * softplusf(a_f + dt_b));
    }
    const int c_q = kh * kHeadDim + tid;
    const int c_k = key_dim + kh * kHeadDim + tid;
    const int c_v = 2 * key_dim + h * kHeadDim + v_tile * 32 + tid;
    const uint2 cw_q = reinterpret_cast<const uint2*>(conv_w)[c_q];
    const uint2 cw_k = reinterpret_cast<const uint2*>(conv_w)[c_k];
    const uint2 cw_v =
        (tid < 32) ? reinterpret_cast<const uint2*>(conv_w)[c_v] : make_uint2(0u, 0u);
    const uint2 norm_wv =
        (warp == 0) ? reinterpret_cast<const uint2*>(norm_w)[lane] : make_uint2(0u, 0u);

    uint16_t* s_head = state + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
    float2 s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        s_reg[j] = unpack_state2<kBf16>(ld_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0));
    }
    const uint64_t cstride = static_cast<uint64_t>(conv_dim);
    const __nv_bfloat16 qs0 = conv_state[0 * cstride + c_q];
    const __nv_bfloat16 qs1 = conv_state[1 * cstride + c_q];
    const __nv_bfloat16 qs2 = conv_state[2 * cstride + c_q];
    const __nv_bfloat16 ks0 = conv_state[0 * cstride + c_k];
    const __nv_bfloat16 ks1 = conv_state[1 * cstride + c_k];
    const __nv_bfloat16 ks2 = conv_state[2 * cstride + c_k];
    const __nv_bfloat16 vs0 = (tid < 32) ? conv_state[0 * cstride + c_v] : f32_to_bf16(0.0f);
    const __nv_bfloat16 vs1 = (tid < 32) ? conv_state[1 * cstride + c_v] : f32_to_bf16(0.0f);
    const __nv_bfloat16 vs2 = (tid < 32) ? conv_state[2 * cstride + c_v] : f32_to_bf16(0.0f);
    asm volatile(""
                 :
                 : "f"(s_reg[0].x), "f"(s_reg[4].x), "f"(s_reg[8].x), "f"(s_reg[12].x),
                   "h"(__bfloat16_as_ushort(qs0)), "h"(__bfloat16_as_ushort(ks0)),
                   "f"(fused_beta), "f"(fused_decay));

    pdl_wait();

    const __nv_bfloat16 qx = raw_qkv[c_q];
    const float q_acc = fmaf(bf16_lo(cw_q.x), bf16_to_f32(qs0),
                             fmaf(bf16_hi(cw_q.x), bf16_to_f32(qs1),
                                  fmaf(bf16_lo(cw_q.y), bf16_to_f32(qs2),
                                       bf16_hi(cw_q.y) * bf16_to_f32(qx))));
    const float q_raw = bf16_to_f32(f32_to_bf16(siluf(q_acc)));

    const __nv_bfloat16 kx = raw_qkv[c_k];
    const float k_acc = fmaf(bf16_lo(cw_k.x), bf16_to_f32(ks0),
                             fmaf(bf16_hi(cw_k.x), bf16_to_f32(ks1),
                                  fmaf(bf16_lo(cw_k.y), bf16_to_f32(ks2),
                                       bf16_hi(cw_k.y) * bf16_to_f32(kx))));
    const float k_raw = bf16_to_f32(f32_to_bf16(siluf(k_acc)));

    if (tid < 32) {
        const __nv_bfloat16 vx = raw_qkv[c_v];
        const float v_acc = fmaf(bf16_lo(cw_v.x), bf16_to_f32(vs0),
                                 fmaf(bf16_hi(cw_v.x), bf16_to_f32(vs1),
                                      fmaf(bf16_lo(cw_v.y), bf16_to_f32(vs2),
                                           bf16_hi(cw_v.y) * bf16_to_f32(vx))));
        smem_v[tid] = bf16_to_f32(f32_to_bf16(siluf(v_acc)));
        // V slice is disjoint across all CTAs -> safe immediate in-place update.
        conv_state[0 * cstride + c_v] = vs1;
        conv_state[1 * cstride + c_v] = vs2;
        conv_state[2 * cstride + c_v] = vx;
    }

    constexpr float kQScale = 0.08838834764831845f;
    const float q_sq = warp_sum(q_raw * q_raw);
    const float k_sq = warp_sum(k_raw * k_raw);
    if (lane == 0) {
        smem_qnorm[warp] = q_sq;
        smem_knorm[warp] = k_sq;
    }
    __syncthreads();

    // All 128 threads of this CTA have read `conv_state[c_q/c_k]`; last CTA for `kh` updates it.
    if (tid == 0) {
        const uint32_t target = static_cast<uint32_t>(kv_ratio * 4);
        const uint32_t done = atomicAdd(qk_done + kh, 1u) + 1u;
        if (done == target) {
            atomicExch(qk_done + kh, 0u);
            s_qk_last = 1;
        } else {
            s_qk_last = 0;
        }
    }
    const float q_inv =
        rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;
    const float k_inv =
        rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);
    smem_q[tid] = q_raw * q_inv;
    smem_k[tid] = k_raw * k_inv;
    __syncthreads();

    if (s_qk_last) {
        conv_state[0 * cstride + c_q] = qs1;
        conv_state[1 * cstride + c_q] = qs2;
        conv_state[2 * cstride + c_q] = qx;
        conv_state[0 * cstride + c_k] = ks1;
        conv_state[1 * cstride + c_k] = ks2;
        conv_state[2 * cstride + c_k] = kx;
    }

    const float beta =
        (x_mixed != nullptr) ? fused_beta : sigmoidf_fast(bf16_to_f32(b_in[h]));
    const float decay = (x_mixed != nullptr)
                            ? fused_decay
                            : expf(neg_a * softplusf(bf16_to_f32(a_in[h]) + dt_b));
    const float v_val0 = smem_v[vc2 * 2];
    const float v_val1 = smem_v[vc2 * 2 + 1];

    float kv_part0 = 0.0f;
    float kv_part1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float kj = smem_k[k_base + j];
        s_reg[j].x *= decay;
        s_reg[j].y *= decay;
        kv_part0 = fmaf(s_reg[j].x, kj, kv_part0);
        kv_part1 = fmaf(s_reg[j].y, kj, kv_part1);
    }
    smem_red[kg][vc2 * 2] = kv_part0;
    smem_red[kg][vc2 * 2 + 1] = kv_part1;
    __syncthreads();
    const float kv_mem0 =
        ((smem_red[0][vc2 * 2] + smem_red[1][vc2 * 2]) +
         (smem_red[2][vc2 * 2] + smem_red[3][vc2 * 2])) +
        ((smem_red[4][vc2 * 2] + smem_red[5][vc2 * 2]) +
         (smem_red[6][vc2 * 2] + smem_red[7][vc2 * 2]));
    const float kv_mem1 =
        ((smem_red[0][vc2 * 2 + 1] + smem_red[1][vc2 * 2 + 1]) +
         (smem_red[2][vc2 * 2 + 1] + smem_red[3][vc2 * 2 + 1])) +
        ((smem_red[4][vc2 * 2 + 1] + smem_red[5][vc2 * 2 + 1]) +
         (smem_red[6][vc2 * 2 + 1] + smem_red[7][vc2 * 2 + 1]));
    const float delta0 = (v_val0 - kv_mem0) * beta;
    const float delta1 = (v_val1 - kv_mem1) * beta;

    float out_part0 = 0.0f;
    float out_part1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float kj = smem_k[k_base + j];
        const float qj = smem_q[k_base + j];
        s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
        s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
        out_part0 = fmaf(s_reg[j].x, qj, out_part0);
        out_part1 = fmaf(s_reg[j].y, qj, out_part1);
    }
    smem_red_out[kg][vc2 * 2] = out_part0;
    smem_red_out[kg][vc2 * 2 + 1] = out_part1;
    __syncthreads();
    if (kg == 0) {
        const float out_val0 =
            ((smem_red_out[0][vc2 * 2] + smem_red_out[1][vc2 * 2]) +
             (smem_red_out[2][vc2 * 2] + smem_red_out[3][vc2 * 2])) +
            ((smem_red_out[4][vc2 * 2] + smem_red_out[5][vc2 * 2]) +
             (smem_red_out[6][vc2 * 2] + smem_red_out[7][vc2 * 2]));
        const float out_val1 =
            ((smem_red_out[0][vc2 * 2 + 1] + smem_red_out[1][vc2 * 2 + 1]) +
             (smem_red_out[2][vc2 * 2 + 1] + smem_red_out[3][vc2 * 2 + 1])) +
            ((smem_red_out[4][vc2 * 2 + 1] + smem_red_out[5][vc2 * 2 + 1]) +
             (smem_red_out[6][vc2 * 2 + 1] + smem_red_out[7][vc2 * 2 + 1]));
        __nv_bfloat16* dst = core_out + h * kHeadDim + v_col0;
        dst[0] = f32_to_bf16(out_val0);
        dst[1] = f32_to_bf16(out_val1);
    }

    // Fence ONLY the 256 B `core_out` slice in L2 before `atomicAdd(head_done)` so the last CTA
    // starts `rms_norm_gated` immediately while the 1 MiB DRAM `s_head` writebacks stream out.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t done = atomicAdd(head_done + h, 1u) + 1u;
        if (done == 4u) {
            atomicExch(head_done + h, 0u);
            s_head_last = 1;
        } else {
            s_head_last = 0;
        }
    }
    __syncthreads();

    pdl_trigger();
    if (s_head_last && warp == 0) {
        const uint64_t head_base = static_cast<uint64_t>(h) * kHeadDim;
        const uint2* x_ptr = reinterpret_cast<const uint2*>(core_out + head_base) + lane;
        uint2 xv;
        asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                     : "=r"(xv.x), "=r"(xv.y)
                     : "l"(x_ptr));
        const uint2 gv = reinterpret_cast<const uint2*>(z_in + head_base)[lane];

        const float x0 = bf16_lo(xv.x), x1 = bf16_hi(xv.x);
        const float x2 = bf16_lo(xv.y), x3 = bf16_hi(xv.y);
        const float sum_sq = warp_sum(fmaf(x3, x3, fmaf(x2, x2, fmaf(x1, x1, x0 * x0))));
        const float inv_rms = rsqrtf(sum_sq / 128.0f + eps);

        auto norm_elem = [&](float xi, float wi, float gi) -> __nv_bfloat16 {
            const float n = bf16_to_f32(f32_to_bf16(xi * inv_rms));
            const float sc = bf16_to_f32(f32_to_bf16(wi * n));
            const float act = use_sigmoid ? sigmoidf_fast(gi) : siluf(gi);
            return f32_to_bf16(sc * act);
        };
        const __nv_bfloat16 o0 = norm_elem(x0, bf16_lo(norm_wv.x), bf16_lo(gv.x));
        const __nv_bfloat16 o1 = norm_elem(x1, bf16_hi(norm_wv.x), bf16_hi(gv.x));
        const __nv_bfloat16 o2 = norm_elem(x2, bf16_lo(norm_wv.y), bf16_lo(gv.y));
        const __nv_bfloat16 o3 = norm_elem(x3, bf16_hi(norm_wv.y), bf16_hi(gv.y));

        uint2 out_v;
        out_v.x = static_cast<uint32_t>(__bfloat16_as_ushort(o0)) |
                  (static_cast<uint32_t>(__bfloat16_as_ushort(o1)) << 16);
        out_v.y = static_cast<uint32_t>(__bfloat16_as_ushort(o2)) |
                  (static_cast<uint32_t>(__bfloat16_as_ushort(o3)) << 16);
        reinterpret_cast<uint2*>(normed_out + head_base)[lane] = out_v;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        st_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0,
                         pack_state2<kBf16>(s_reg[j].x, s_reg[j].y));
    }
}






















// ---------------------------------------------------------------------------
// Dynamic per-v-column E4M3 FP8 GDN state kernels (`16,896 B/head` = `15.47 MiB/stream`,
// ~2x lower DRAM traffic and VRAM than FP16 state; all 6 kernels use identical per-v-column
// dynamic scaling so prefill, B=1 fused step, verify/commit, and B=2..128 batch match bit-for-bit).
// ---------------------------------------------------------------------------





// Batched decode (`B = 2..128`) GDN recurrence with dynamic per-v-column E4M3 FP8 state
// (`uint32_t` `.cs` loads/stores = 2x less DRAM traffic than FP16 state).
// Grid: (num_v_heads * 2, batch), Block: 128 (8 k-groups x 16 uint32 quads = 64 v-cols/CTA).

// ---------------------------------------------------------------------------
// Batched speculative verification & multi-slot commit kernels (`B` streams x `w` rows).
// ---------------------------------------------------------------------------

// Read-only batched verify PLE gather (FP8): `B` streams x `w` sequential tokens per stream.
// Grid: (batch * w, ngram_heads), Block: 128 (= ple_head_dim).




// Read-only batched verify GDN recurrence for `B` streams x `w` sequential rows per stream.
// `kStateFmt`: 0 = F32, 1 = FP16, 2 = BF16, 3 = FP8.
// Grid: (num_v_heads * 2, batch), Block: 128 (8 k-groups x 16 threads = 64 v-cols/CTA, 4 v-cols/thread).
template <int kStateFmt>
__device__ __forceinline__ void gdn_recurrence_verify_record_batch_impl(
    const __nv_bfloat16* conv_qkv, const __nv_bfloat16* b_in, const __nv_bfloat16* a_in,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const uint64_t* __restrict__ state_ptrs, const int32_t* __restrict__ slot_ids,
    float* __restrict__ rec_k, float* __restrict__ rec_v, float* __restrict__ rec_db,
    __nv_bfloat16* __restrict__ core_out, int batch, int w, int num_k_heads, int num_v_heads) {
    constexpr int kHeadDim = 128;
    const int h = static_cast<int>(blockIdx.x) >> 1;
    const int v_tile = static_cast<int>(blockIdx.x) & 1;
    const int b = static_cast<int>(blockIdx.y);
    if (b >= batch || h >= num_v_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kg = tid >> 4;
    const int vc4 = tid & 15;
    const int v_col0 = v_tile * 64 + vc4 * 4;
    const int k_base = kg * 16;
    const int kv_ratio = num_v_heads / num_k_heads;
    const int kh = h / kv_ratio;
    const int key_dim = num_k_heads * kHeadDim;
    const int value_dim = num_v_heads * kHeadDim;
    const int qkv_stride = 2 * key_dim + value_dim;

    __shared__ float smem_q[kHeadDim];
    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][64];
    __shared__ float smem_red_out[8][64];
    __shared__ float smem_qnorm[4];
    __shared__ float smem_knorm[4];

    const float neg_a = -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    pdl_wait();
    pdl_trigger();

    const uint64_t s_ptr_raw = state_ptrs[slot_ids[b]];
    float4 s_reg[16];
    if constexpr (kStateFmt == 0) {
        const float* s_head =
            reinterpret_cast<const float*>(s_ptr_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float* sp = s_head + (k_base + j) * kHeadDim + v_col0;
            s_reg[j] = make_float4(sp[0], sp[1], sp[2], sp[3]);
        }
    } else if constexpr (kStateFmt == 3) {
        const uint8_t* s_head =
            reinterpret_cast<const uint8_t*>(s_ptr_raw) + static_cast<uint64_t>(h) * kGdnFp8HeadBytes;
        const float* s_scales = reinterpret_cast<const float*>(s_head + kHeadDim * kHeadDim);
        const float4 sc_in = *reinterpret_cast<const float4*>(s_scales + v_col0);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] = unpack_e4m3x4_scaled(
                ld_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0), sc_in);
        }
    } else {
        constexpr bool kBf16 = (kStateFmt == 2);
        const uint16_t* s_head = reinterpret_cast<const uint16_t*>(s_ptr_raw) +
                                 static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint2 raw = ld_global_cs_u2(s_head + (k_base + j) * kHeadDim + v_col0);
            const float2 p0 = unpack_state2<kBf16>(raw.x);
            const float2 p1 = unpack_state2<kBf16>(raw.y);
            s_reg[j] = make_float4(p0.x, p0.y, p1.x, p1.y);
        }
    }

    auto red8 = [&](float (&arr)[8][64], int col) -> float {
        return ((arr[0][col] + arr[1][col]) + (arr[2][col] + arr[3][col])) +
               ((arr[4][col] + arr[5][col]) + (arr[6][col] + arr[7][col]));
    };
    auto red8_max = [&](float (&arr)[8][64], int col) -> float {
        return fmaxf(fmaxf(fmaxf(arr[0][col], arr[1][col]), fmaxf(arr[2][col], arr[3][col])),
                     fmaxf(fmaxf(arr[4][col], arr[5][col]), fmaxf(arr[6][col], arr[7][col])));
    };

    constexpr float kQScale = 0.08838834764831845f;
    const int c0 = vc4 * 4;

    for (int step = 0; step < w; ++step) {
        const int r = b * w + step;
        const __nv_bfloat16* row_qkv = conv_qkv + static_cast<uint64_t>(r) * qkv_stride;
        const float q_raw = bf16_to_f32(row_qkv[kh * kHeadDim + tid]);
        const float k_raw = bf16_to_f32(row_qkv[key_dim + kh * kHeadDim + tid]);
        const float q_sq = warp_sum(q_raw * q_raw);
        const float k_sq = warp_sum(k_raw * k_raw);
        if (lane == 0) {
            smem_qnorm[warp] = q_sq;
            smem_knorm[warp] = k_sq;
        }
        __syncthreads();
        const float q_inv =
            rsqrtf(smem_qnorm[0] + smem_qnorm[1] + smem_qnorm[2] + smem_qnorm[3] + 1e-6f) * kQScale;
        const float k_inv =
            rsqrtf(smem_knorm[0] + smem_knorm[1] + smem_knorm[2] + smem_knorm[3] + 1e-6f);
        const float qn = q_raw * q_inv;
        const float kn = k_raw * k_inv;
        smem_q[tid] = qn;
        smem_k[tid] = kn;
        if (v_tile == 0 && (h % kv_ratio) == 0) {
            rec_k[(static_cast<uint64_t>(r) * num_k_heads + kh) * kHeadDim + tid] = kn;
        }
        __syncthreads();

        const float beta =
            sigmoidf_fast(bf16_to_f32(b_in[static_cast<uint64_t>(r) * num_v_heads + h]));
        const float a_val = bf16_to_f32(a_in[static_cast<uint64_t>(r) * num_v_heads + h]);
        const float decay = expf(neg_a * softplusf(a_val + dt_b));
        if (v_tile == 0 && tid == 0) {
            const uint64_t db_off = (static_cast<uint64_t>(r) * num_v_heads + h) * 2;
            rec_db[db_off] = decay;
            rec_db[db_off + 1] = beta;
        }
        const uint2 v_raw =
            *reinterpret_cast<const uint2*>(row_qkv + 2 * key_dim + h * kHeadDim + v_col0);
        const float v0 = bf16_lo(v_raw.x);
        const float v1 = bf16_hi(v_raw.x);
        const float v2 = bf16_lo(v_raw.y);
        const float v3 = bf16_hi(v_raw.y);
        if (kg == 0) {
            float* rv = rec_v + (static_cast<uint64_t>(r) * num_v_heads + h) * kHeadDim + v_col0;
            *reinterpret_cast<float4*>(rv) = make_float4(v0, v1, v2, v3);
        }

        float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float kj = smem_k[k_base + j];
            s_reg[j].x *= decay;
            s_reg[j].y *= decay;
            s_reg[j].z *= decay;
            s_reg[j].w *= decay;
            kv0 = fmaf(s_reg[j].x, kj, kv0);
            kv1 = fmaf(s_reg[j].y, kj, kv1);
            kv2 = fmaf(s_reg[j].z, kj, kv2);
            kv3 = fmaf(s_reg[j].w, kj, kv3);
        }
        smem_red[kg][c0 + 0] = kv0;
        smem_red[kg][c0 + 1] = kv1;
        smem_red[kg][c0 + 2] = kv2;
        smem_red[kg][c0 + 3] = kv3;
        __syncthreads();

        const float delta0 = (v0 - red8(smem_red, c0 + 0)) * beta;
        const float delta1 = (v1 - red8(smem_red, c0 + 1)) * beta;
        const float delta2 = (v2 - red8(smem_red, c0 + 2)) * beta;
        const float delta3 = (v3 - red8(smem_red, c0 + 3)) * beta;

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float kj = smem_k[k_base + j];
            const float qj = smem_q[k_base + j];
            s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
            s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
            s_reg[j].z = fmaf(kj, delta2, s_reg[j].z);
            s_reg[j].w = fmaf(kj, delta3, s_reg[j].w);
            o0 = fmaf(s_reg[j].x, qj, o0);
            o1 = fmaf(s_reg[j].y, qj, o1);
            o2 = fmaf(s_reg[j].z, qj, o2);
            o3 = fmaf(s_reg[j].w, qj, o3);
            if constexpr (kStateFmt == 3) {
                am0 = fmaxf(am0, fabsf(s_reg[j].x));
                am1 = fmaxf(am1, fabsf(s_reg[j].y));
                am2 = fmaxf(am2, fabsf(s_reg[j].z));
                am3 = fmaxf(am3, fabsf(s_reg[j].w));
            }
        }
        smem_red_out[kg][c0 + 0] = o0;
        smem_red_out[kg][c0 + 1] = o1;
        smem_red_out[kg][c0 + 2] = o2;
        smem_red_out[kg][c0 + 3] = o3;
        __syncthreads();
        if (kg == 0) {
            const float out0 = red8(smem_red_out, c0 + 0);
            const float out1 = red8(smem_red_out, c0 + 1);
            const float out2 = red8(smem_red_out, c0 + 2);
            const float out3 = red8(smem_red_out, c0 + 3);
            __nv_bfloat16* dst =
                core_out + static_cast<uint64_t>(r) * value_dim + h * kHeadDim + v_col0;
            *reinterpret_cast<uint2*>(dst) =
                make_uint2(pack_bf16x2_f32(out0, out1), pack_bf16x2_f32(out2, out3));
        }

        if (step + 1 < w) {
            if constexpr (kStateFmt == 1 || kStateFmt == 2) {
                constexpr bool kBf16 = (kStateFmt == 2);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float2 p0 = unpack_state2<kBf16>(pack_state2<kBf16>(s_reg[j].x, s_reg[j].y));
                    const float2 p1 = unpack_state2<kBf16>(pack_state2<kBf16>(s_reg[j].z, s_reg[j].w));
                    s_reg[j] = make_float4(p0.x, p0.y, p1.x, p1.y);
                }
                __syncthreads();
            } else if constexpr (kStateFmt == 3) {
                smem_red[kg][c0 + 0] = am0;
                smem_red[kg][c0 + 1] = am1;
                smem_red[kg][c0 + 2] = am2;
                smem_red[kg][c0 + 3] = am3;
                __syncthreads();
                const float m0 = red8_max(smem_red, c0 + 0);
                const float m1 = red8_max(smem_red, c0 + 1);
                const float m2 = red8_max(smem_red, c0 + 2);
                const float m3 = red8_max(smem_red, c0 + 3);
                const float4 sc =
                    make_float4(gdn_fp8_col_scale(m0), gdn_fp8_col_scale(m1),
                                gdn_fp8_col_scale(m2), gdn_fp8_col_scale(m3));
                const float inv0 = (sc.x > 0.0f) ? (1.0f / sc.x) : 0.0f;
                const float inv1 = (sc.y > 0.0f) ? (1.0f / sc.y) : 0.0f;
                const float inv2 = (sc.z > 0.0f) ? (1.0f / sc.z) : 0.0f;
                const float inv3 = (sc.w > 0.0f) ? (1.0f / sc.w) : 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t pk = pack_e4m3x4_f32(s_reg[j].x * inv0, s_reg[j].y * inv1,
                                                        s_reg[j].z * inv2, s_reg[j].w * inv3);
                    s_reg[j] = unpack_e4m3x4_scaled(pk, sc);
                }
                __syncthreads();
            } else {
                __syncthreads();
            }
        }
    }
}

// Single-launch post-verify GDN commit across all GDN layers and all `B` streams with
// heterogeneous `keep_per_stream[b]` (`1..=w`). Updates both `conv_state` (from `raw_qkv_hist`)
// and recurrent `state` (replaying `rec_k/rec_v/rec_db`).
// `layer_ptrs`: `num_gdn_layers * 6` u64s: `[rec_k, rec_v, rec_db, state_ptrs_arr, raw_qkv_hist, conv_ptrs_arr]`.
// Grid: (num_v_heads * 2, batch, num_gdn_layers), Block: 128.
template <int kStateFmt>
__device__ __forceinline__ void gdn_commit_replay_multi_slot_impl(
    const uint64_t* __restrict__ layer_ptrs, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ keep_per_stream, int batch, int w, int conv_dim, int num_k_heads,
    int num_v_heads) {
    constexpr int kHeadDim = 128;
    const int block_x = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int layer = static_cast<int>(blockIdx.z);
    if (b >= batch) return;

    const uint64_t* lp = layer_ptrs + static_cast<uint64_t>(layer) * 6;
    const float* __restrict__ rec_k = reinterpret_cast<const float*>(lp[0]);
    const float* __restrict__ rec_v = reinterpret_cast<const float*>(lp[1]);
    const float* __restrict__ rec_db = reinterpret_cast<const float*>(lp[2]);
    const uint64_t* __restrict__ state_ptrs = reinterpret_cast<const uint64_t*>(lp[3]);
    const __nv_bfloat16* __restrict__ raw_qkv_hist = reinterpret_cast<const __nv_bfloat16*>(lp[4]);
    const uint64_t* __restrict__ conv_ptrs = reinterpret_cast<const uint64_t*>(lp[5]);

    const int slot = slot_ids[b];
    const int keep = keep_per_stream[b];
    const int tid = static_cast<int>(threadIdx.x);

    // 1. Shift conv_state[slot] (`[3, conv_dim]` BF16) by `keep` rows using `raw_qkv_hist[b*w ..]`.
    if ((conv_dim & 7) == 0) {
        const int vec8_total = conv_dim >> 3;
        const int gtid = block_x * 128 + tid;
        const int stride = static_cast<int>(gridDim.x) * 128;
        uint4* conv_u4 = reinterpret_cast<uint4*>(conv_ptrs[slot]);
        const uint64_t row_u4 = static_cast<uint64_t>(vec8_total);
        for (int c8 = gtid; c8 < vec8_total; c8 += stride) {
            const uint4 o1 = conv_u4[1 * row_u4 + c8];
            const uint4 o2 = conv_u4[2 * row_u4 + c8];
            auto load_hist = [&](int j) -> uint4 {
                return reinterpret_cast<const uint4*>(
                    raw_qkv_hist + static_cast<uint64_t>(b * w + j) * conv_dim)[c8];
            };
            uint4 n0, n1, n2;
            if (keep == 1) {
                n0 = o1;
                n1 = o2;
                n2 = load_hist(0);
            } else if (keep == 2) {
                n0 = o2;
                n1 = load_hist(0);
                n2 = load_hist(1);
            } else {
                n0 = load_hist(keep - 3);
                n1 = load_hist(keep - 2);
                n2 = load_hist(keep - 1);
            }
            conv_u4[0 * row_u4 + c8] = n0;
            conv_u4[1 * row_u4 + c8] = n1;
            conv_u4[2 * row_u4 + c8] = n2;
        }
    }

    // 2. Replay `0..keep` onto recurrent state of `slot`.
    const int h = block_x >> 1;
    const int v_tile = block_x & 1;
    if (h >= num_v_heads) return;

    const int kg = tid >> 4;
    const int vc4 = tid & 15;
    const int v_col0 = v_tile * 64 + vc4 * 4;
    const int k_base = kg * 16;
    const int kh = h / (num_v_heads / num_k_heads);
    const int c0 = vc4 * 4;

    __shared__ float smem_k[kHeadDim];
    __shared__ float smem_red[8][64];

    const uint64_t s_ptr_raw = state_ptrs[slot];
    float4 s_reg[16];
    float4 sc_out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (kStateFmt == 0) {
        float* s_head =
            reinterpret_cast<float*>(s_ptr_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float* sp = s_head + (k_base + j) * kHeadDim + v_col0;
            s_reg[j] = make_float4(sp[0], sp[1], sp[2], sp[3]);
        }
    } else if constexpr (kStateFmt == 3) {
        uint8_t* s_head =
            reinterpret_cast<uint8_t*>(s_ptr_raw) + static_cast<uint64_t>(h) * kGdnFp8HeadBytes;
        float* s_scales = reinterpret_cast<float*>(s_head + kHeadDim * kHeadDim);
        sc_out = *reinterpret_cast<const float4*>(s_scales + v_col0);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_reg[j] = unpack_e4m3x4_scaled(
                ld_global_cs_u32(s_head + (k_base + j) * kHeadDim + v_col0), sc_out);
        }
    } else {
        constexpr bool kBf16 = (kStateFmt == 2);
        uint16_t* s_head =
            reinterpret_cast<uint16_t*>(s_ptr_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint2 raw = ld_global_cs_u2(s_head + (k_base + j) * kHeadDim + v_col0);
            const float2 p0 = unpack_state2<kBf16>(raw.x);
            const float2 p1 = unpack_state2<kBf16>(raw.y);
            s_reg[j] = make_float4(p0.x, p0.y, p1.x, p1.y);
        }
    }

    auto red8 = [&](float (&arr)[8][64], int col) -> float {
        return ((arr[0][col] + arr[1][col]) + (arr[2][col] + arr[3][col])) +
               ((arr[4][col] + arr[5][col]) + (arr[6][col] + arr[7][col]));
    };
    auto red8_max = [&](float (&arr)[8][64], int col) -> float {
        return fmaxf(fmaxf(fmaxf(arr[0][col], arr[1][col]), fmaxf(arr[2][col], arr[3][col])),
                     fmaxf(fmaxf(arr[4][col], arr[5][col]), fmaxf(arr[6][col], arr[7][col])));
    };

    for (int step = 0; step < keep; ++step) {
        const int r = b * w + step;
        smem_k[tid] = rec_k[(static_cast<uint64_t>(r) * num_k_heads + kh) * kHeadDim + tid];
        const float4 vv = *reinterpret_cast<const float4*>(
            rec_v + (static_cast<uint64_t>(r) * num_v_heads + h) * kHeadDim + v_col0);
        const uint64_t db_off = (static_cast<uint64_t>(r) * num_v_heads + h) * 2;
        const float decay = rec_db[db_off];
        const float beta = rec_db[db_off + 1];
        __syncthreads();

        float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float kj = smem_k[k_base + j];
            s_reg[j].x *= decay;
            s_reg[j].y *= decay;
            s_reg[j].z *= decay;
            s_reg[j].w *= decay;
            kv0 = fmaf(s_reg[j].x, kj, kv0);
            kv1 = fmaf(s_reg[j].y, kj, kv1);
            kv2 = fmaf(s_reg[j].z, kj, kv2);
            kv3 = fmaf(s_reg[j].w, kj, kv3);
        }
        smem_red[kg][c0 + 0] = kv0;
        smem_red[kg][c0 + 1] = kv1;
        smem_red[kg][c0 + 2] = kv2;
        smem_red[kg][c0 + 3] = kv3;
        __syncthreads();

        const float delta0 = (vv.x - red8(smem_red, c0 + 0)) * beta;
        const float delta1 = (vv.y - red8(smem_red, c0 + 1)) * beta;
        const float delta2 = (vv.z - red8(smem_red, c0 + 2)) * beta;
        const float delta3 = (vv.w - red8(smem_red, c0 + 3)) * beta;
        float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float kj = smem_k[k_base + j];
            s_reg[j].x = fmaf(kj, delta0, s_reg[j].x);
            s_reg[j].y = fmaf(kj, delta1, s_reg[j].y);
            s_reg[j].z = fmaf(kj, delta2, s_reg[j].z);
            s_reg[j].w = fmaf(kj, delta3, s_reg[j].w);
            if constexpr (kStateFmt == 3) {
                am0 = fmaxf(am0, fabsf(s_reg[j].x));
                am1 = fmaxf(am1, fabsf(s_reg[j].y));
                am2 = fmaxf(am2, fabsf(s_reg[j].z));
                am3 = fmaxf(am3, fabsf(s_reg[j].w));
            }
        }
        if constexpr (kStateFmt == 3) {
            __syncthreads();
            smem_red[kg][c0 + 0] = am0;
            smem_red[kg][c0 + 1] = am1;
            smem_red[kg][c0 + 2] = am2;
            smem_red[kg][c0 + 3] = am3;
            __syncthreads();
            const float m0 = red8_max(smem_red, c0 + 0);
            const float m1 = red8_max(smem_red, c0 + 1);
            const float m2 = red8_max(smem_red, c0 + 2);
            const float m3 = red8_max(smem_red, c0 + 3);
            sc_out = make_float4(gdn_fp8_col_scale(m0), gdn_fp8_col_scale(m1),
                                 gdn_fp8_col_scale(m2), gdn_fp8_col_scale(m3));
            if (step + 1 < keep) {
                const float inv0 = (sc_out.x > 0.0f) ? (1.0f / sc_out.x) : 0.0f;
                const float inv1 = (sc_out.y > 0.0f) ? (1.0f / sc_out.y) : 0.0f;
                const float inv2 = (sc_out.z > 0.0f) ? (1.0f / sc_out.z) : 0.0f;
                const float inv3 = (sc_out.w > 0.0f) ? (1.0f / sc_out.w) : 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t pk = pack_e4m3x4_f32(s_reg[j].x * inv0, s_reg[j].y * inv1,
                                                        s_reg[j].z * inv2, s_reg[j].w * inv3);
                    s_reg[j] = unpack_e4m3x4_scaled(pk, sc_out);
                }
                __syncthreads();
            }
        } else if (step + 1 < keep) {
            if constexpr (kStateFmt == 1 || kStateFmt == 2) {
                constexpr bool kBf16 = (kStateFmt == 2);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float2 p0 = unpack_state2<kBf16>(pack_state2<kBf16>(s_reg[j].x, s_reg[j].y));
                    const float2 p1 = unpack_state2<kBf16>(pack_state2<kBf16>(s_reg[j].z, s_reg[j].w));
                    s_reg[j] = make_float4(p0.x, p0.y, p1.x, p1.y);
                }
            }
            __syncthreads();
        }
    }

    if constexpr (kStateFmt == 0) {
        float* s_head =
            reinterpret_cast<float*>(s_ptr_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float* sp = s_head + (k_base + j) * kHeadDim + v_col0;
            sp[0] = s_reg[j].x;
            sp[1] = s_reg[j].y;
            sp[2] = s_reg[j].z;
            sp[3] = s_reg[j].w;
        }
    } else if constexpr (kStateFmt == 3) {
        uint8_t* s_head =
            reinterpret_cast<uint8_t*>(s_ptr_raw) + static_cast<uint64_t>(h) * kGdnFp8HeadBytes;
        float* s_scales = reinterpret_cast<float*>(s_head + kHeadDim * kHeadDim);
        const float inv0 = (sc_out.x > 0.0f) ? (1.0f / sc_out.x) : 0.0f;
        const float inv1 = (sc_out.y > 0.0f) ? (1.0f / sc_out.y) : 0.0f;
        const float inv2 = (sc_out.z > 0.0f) ? (1.0f / sc_out.z) : 0.0f;
        const float inv3 = (sc_out.w > 0.0f) ? (1.0f / sc_out.w) : 0.0f;
        if (kg == 0) {
            *reinterpret_cast<float4*>(s_scales + v_col0) = sc_out;
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            st_global_cs_u32(
                s_head + (k_base + j) * kHeadDim + v_col0,
                pack_e4m3x4_f32(s_reg[j].x * inv0, s_reg[j].y * inv1, s_reg[j].z * inv2,
                                s_reg[j].w * inv3));
        }
    } else {
        constexpr bool kBf16 = (kStateFmt == 2);
        uint16_t* s_head =
            reinterpret_cast<uint16_t*>(s_ptr_raw) + static_cast<uint64_t>(h) * (kHeadDim * kHeadDim);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            st_global_cs_u2(s_head + (k_base + j) * kHeadDim + v_col0,
                            make_uint2(pack_state2<kBf16>(s_reg[j].x, s_reg[j].y),
                                       pack_state2<kBf16>(s_reg[j].z, s_reg[j].w)));
        }
    }
}


















// Read-only batched verify QSA indexer key update (`B` streams x `w` sequential positions).
// Writes completed `k_comp` groups and saves `idx_k` into `idx_k_hist` without mutating `idx_tail`.
// Grid: batch, Block: 128.

}  // namespace siphon_qwen4_gdn
