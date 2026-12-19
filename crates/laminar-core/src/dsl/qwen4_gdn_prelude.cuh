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

}  // namespace siphon_qwen4_gdn
