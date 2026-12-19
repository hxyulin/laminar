// Canonical Qwen 4 `moe` device helpers for Laminar CUDA lowering.
// Lazily emitted once per translation unit when any kernel references `siphon_qwen4_moe`.

namespace siphon_qwen4_moe {

using namespace siphon_qwen4;

// Qwen 4 MoE routing, dense/linear FP8/NVFP4/INT8 projections, SwiGLU, and routed experts CUDA kernels.



// Fast single-warp (32-thread, 0-barrier, 0-SMEM) softmax + top-k router for `num_experts == 256`
// and `top_k <= 16`. Each lane owns 8 contiguous experts (`uint4` load).
// Grid: rows, Block: 32.


// 512-byte coalesced `cp.async` + `128-bit` `LDS.128`/`LDG.128` Tensor Core (`mma.sync.m16n8k16`,
// `A = W [kTileRows, 16]`, `B = x [1..16, 16]^T`) PDL BF16 projection for `K = 2048` (`GDN a+b`
// and `MoE router + shared_gate`), `rows = 1..=16`. Preloads 100% of weights into SMEM before
// `pdl_wait()` with `kTileRows = 4` (16 KiB SMEM, 65 CTAs for 257 / 16 CTAs for 64) for both
// `rows <= 8` (`kNT = 1`) and `rows = 9..=16` (`kNT = 2`), 0-ULP bit-exact across `rows = 1..=16`.
// Grid: ceil((n0 + n1) / 4), Block: 256 (8 warps K-split, 256 K/warp).

template <int kTileRows, int kNT, bool kEarlyTrigger = true>
__device__ __forceinline__ void small_bf16_k2048_rows_impl(
    const __nv_bfloat16* __restrict__ w0, const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* x, __nv_bfloat16* __restrict__ out0, __nv_bfloat16* __restrict__ out1,
    int rows, int n0, int n1) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;

    static_assert(kTileRows == 2 || kTileRows == 4 || kTileRows == 8,
                  "kTileRows must be 2, 4, or 8");
    constexpr int kCopies = kTileRows / 2;
    const int g_row0 = static_cast<int>(blockIdx.x) * kTileRows;
    const int row_base = static_cast<int>(blockIdx.y) * (kNT * 8);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        uint4 w[8][2][kTileRows][16];  // 16 KiB (kTileRows=4) or 32 KiB (kTileRows=8)
        float red[8][32][2 * kNT];
    } smem;

    const int total_n = n0 + n1;
    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_lane = lane & 15;
    const int r_parity = lane >> 4;
    const uint8_t* w_ptrs[kCopies];
#pragma unroll
    for (int q = 0; q < kCopies; ++q) {
        const int r = q * 2 + r_parity;
        const int clamped = min(g_row0 + r, total_n - 1);
        const __nv_bfloat16* wb = (clamped < n0) ? w0 : w1;
        const int lr = (clamped < n0) ? clamped : (clamped - n0);
        w_ptrs[q] = reinterpret_cast<const uint8_t*>(wb + static_cast<uint64_t>(lr) * 2048) +
                    c_lane * 16;
    }

    auto issue = [&](int si) {
        const int stage = warp + si * 8;
#pragma unroll
        for (int q = 0; q < kCopies; ++q) {
            const int r = q * 2 + r_parity;
            cp_async16_cg_w(&smem.w[warp][si][r][c_lane ^ (r & 3)], w_ptrs[q] + stage * 256, pol);
        }
        cp_async_commit();
    };
    issue(0);
    issue(1);

    if (rows > 0) {
        pdl_wait();
    }
    if constexpr (kEarlyTrigger) {
        pdl_trigger();
    }

    const uint4* xv4[kNT];
    bool live[kNT];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int r_idx = row_base + nt * 8 + g;
        live[nt] = r_idx < rows;
        xv4[nt] = live[nt] ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * 2048)
                           : nullptr;
    }
    float acc[kNT][4];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

#pragma unroll
    for (int si = 0; si < 2; ++si) {
        const int stage = warp + si * 8;
        uint4 xv[kNT][4];
        if constexpr (kNT > 1) {
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = 4 * j + t;
                    xv[nt][j] =
                        live[nt] ? xv4[nt][stage * 16 + c] : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        if (si == 0) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const uint4 a = (kTileRows == 8 || g < kTileRows)
                                ? smem.w[warp][si][g][c ^ (g & 3)]
                                : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                const uint4 x_cur =
                    (kNT > 1)
                        ? xv[nt][j]
                        : (live[nt] ? xv4[nt][stage * 16 + c] : make_uint4(0u, 0u, 0u, 0u));
                mma_bf16_m16n8k16(acc[nt], a.x, 0u, a.y, 0u, x_cur.x, x_cur.y);
                mma_bf16_m16n8k16(acc[nt], a.z, 0u, a.w, 0u, x_cur.z, x_cur.w);
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        smem.red[warp][lane][2 * nt] = acc[nt][0];
        smem.red[warp][lane][2 * nt + 1] = acc[nt][1];
    }
    __syncthreads();

    if (warp == 0 && (kTileRows == 8 || g < kTileRows)) {
        const int out_r = g_row0 + g;
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const float sum0 =
                ((smem.red[0][lane][2 * nt] + smem.red[1][lane][2 * nt]) +
                 (smem.red[2][lane][2 * nt] + smem.red[3][lane][2 * nt])) +
                ((smem.red[4][lane][2 * nt] + smem.red[5][lane][2 * nt]) +
                 (smem.red[6][lane][2 * nt] + smem.red[7][lane][2 * nt]));
            const float sum1 =
                ((smem.red[0][lane][2 * nt + 1] + smem.red[1][lane][2 * nt + 1]) +
                 (smem.red[2][lane][2 * nt + 1] + smem.red[3][lane][2 * nt + 1])) +
                ((smem.red[4][lane][2 * nt + 1] + smem.red[5][lane][2 * nt + 1]) +
                 (smem.red[6][lane][2 * nt + 1] + smem.red[7][lane][2 * nt + 1]));
            const int tok0 = row_base + nt * 8 + 2 * t;
            const int tok1 = tok0 + 1;
            if (out_r < n0) {
                if (tok0 < rows) out0[static_cast<uint64_t>(tok0) * n0 + out_r] = f32_to_bf16(sum0);
                if (tok1 < rows) out0[static_cast<uint64_t>(tok1) * n0 + out_r] = f32_to_bf16(sum1);
            } else if (out_r < n0 + n1) {
                const int lr = out_r - n0;
                if (tok0 < rows) out1[static_cast<uint64_t>(tok0) * n1 + lr] = f32_to_bf16(sum0);
                if (tok1 < rows) out1[static_cast<uint64_t>(tok1) * n1 + lr] = f32_to_bf16(sum1);
            }
        }
    }
}


// Fast 1-CTA-per-row BF16 dot product (`N = 1, K = 2048`) for batched `shared_expert_gate`
// (`rows > 8`): launches `rows` CTAs instead of `ceil(rows / 16)` (e.g. 128 CTAs vs 8 at B=128)
// and preloads the single 4 KiB weight row into registers before `pdl_wait()`.
// Grid: (rows, 1, 1), Block: 128 (4 warps x 512 K-elements).


// Fused MoE router BF16 GEMV (`[256, 2048]` + `[1, 2048]` shared_expert_gate) + softmax/top-K
// selection (`rows <= 8`, `num_experts == 256`, `top_k <= 16`). Uses `kTileRows = 8` (33 CTAs,
// fits alongside forked `shared_gate_up` without SM contention) + self-resetting L2 atomic
// counter so the last finishing CTA fires `pdl_trigger()` and runs exact warp-parallel
// softmax/top-K with zero extra kernel launch or memset (100% 0-ULP bit-exact).
// Grid: (33, 1, 1), Block: 256 (8 warps).



template <int K, int Warps, int kSlots, int kTileRows, int kNT>
__device__ __forceinline__ void linear_fp8_mma_rows_impl(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::e4m3x2_to_bf16x2;

    static_assert(kTileRows == 8 || kTileRows == 16, "kTileRows must be 8 or 16");
    constexpr int kStages = K / 256;
    constexpr int kStagesPerWarp = kStages / Warps;
    constexpr int kCopiesPerWarp = kTileRows / 2;
    constexpr int kAccRegs = (kTileRows == 16) ? 4 : 2;
    const int g_row0 = static_cast<int>(blockIdx.x) * kTileRows;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        uint4 w[Warps][kSlots][kTileRows][16];
        float red[Warps][32][kAccRegs * kNT];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int clamped = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = clamped;
        if (clamped >= n0) {
            wb = w1;
            lr = clamped - n0;
        }
        if (clamped >= n0 + n1) {
            wb = w2;
            lr = clamped - (n0 + n1);
        }
        if (clamped >= n0 + n1 + n2) {
            wb = w3;
            lr = clamped - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * K;
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_lane = lane & 15;
    const int r_parity = lane >> 4;
    const uint8_t* w_ptrs[kCopiesPerWarp];
#pragma unroll
    for (int q = 0; q < kCopiesPerWarp; ++q) {
        const int r = q * 2 + r_parity;
        w_ptrs[q] = select_w_row(g_row0 + r) + c_lane * 16;
    }

    auto issue = [&](int si) {
        const int stage = warp + si * Warps;
        const int sl = si % kSlots;
#pragma unroll
        for (int q = 0; q < kCopiesPerWarp; ++q) {
            const int r = q * 2 + r_parity;
            cp_async16_cg_w(&smem.w[warp][sl][r][c_lane ^ (r & 3)], w_ptrs[q] + stage * 256, pol);
        }
        cp_async_commit();
    };

    constexpr int kPrefetch = (kSlots > 1) ? (kSlots - 1) : 1;
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    auto load_scale = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };
    const int out_ra = g_row0 + g;
    const int out_rb = g_row0 + g + 8;
    const float sc_a = (warp == 0) ? load_scale(out_ra) : 0.0f;
    const float sc_b = (warp == 0 && kTileRows == 16) ? load_scale(out_rb) : 0.0f;

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const uint4* xv4[kNT];
    bool live[kNT];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int r_idx = nt * 8 + g;
        live[nt] = r_idx < rows;
        xv4[nt] = live[nt] ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K)
                           : nullptr;
    }
    float acc[kNT][4];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1) {
            if (si + kSlots - 1 < kStagesPerWarp) {
                issue(si + kSlots - 1);
            }
        }
        const int stage = warp + si * Warps;
        const int sl = si % kSlots;
        uint4 xa[kNT][4], xb[kNT][4];
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 4 * j + t;
                const int x_off = stage * 32 + 2 * c;
                xa[nt][j] = live[nt] ? xv4[nt][x_off] : make_uint4(0u, 0u, 0u, 0u);
                xb[nt][j] = live[nt] ? xv4[nt][x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const int pending = min(kStagesPerWarp - 1 - si, kSlots - 1);
        if (pending >= 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const uint4 a = smem.w[warp][sl][g][c ^ (g & 3)];
            const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
            if constexpr (kTileRows == 16) {
                const uint4 a8 = smem.w[warp][sl][g + 8][c ^ ((g + 8) & 3)];
                const uint32_t bw[4] = {a8.x, a8.y, a8.z, a8.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t a0 = e4m3x2_to_bf16x2(aw[q] & 0xffffu);
                    const uint32_t a1 = e4m3x2_to_bf16x2(bw[q] & 0xffffu);
                    const uint32_t a2 = e4m3x2_to_bf16x2(aw[q] >> 16);
                    const uint32_t a3 = e4m3x2_to_bf16x2(bw[q] >> 16);
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const uint32_t x0 = (q == 0) ? xa[nt][j].x
                                            : (q == 1) ? xa[nt][j].z
                                            : (q == 2) ? xb[nt][j].x
                                                       : xb[nt][j].z;
                        const uint32_t x1 = (q == 0) ? xa[nt][j].y
                                            : (q == 1) ? xa[nt][j].w
                                            : (q == 2) ? xb[nt][j].y
                                                       : xb[nt][j].w;
                        mma_bf16_m16n8k16(acc[nt], a0, a1, a2, a3, x0, x1);
                    }
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t a0 = e4m3x2_to_bf16x2(aw[q] & 0xffffu);
                    const uint32_t a2 = e4m3x2_to_bf16x2(aw[q] >> 16);
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const uint32_t x0 = (q == 0) ? xa[nt][j].x
                                            : (q == 1) ? xa[nt][j].z
                                            : (q == 2) ? xb[nt][j].x
                                                       : xb[nt][j].z;
                        const uint32_t x1 = (q == 0) ? xa[nt][j].y
                                            : (q == 1) ? xa[nt][j].w
                                            : (q == 2) ? xb[nt][j].y
                                                       : xb[nt][j].w;
                        mma_bf16_m16n8k16(acc[nt], a0, 0u, a2, 0u, x0, x1);
                    }
                }
            }
        }
        __syncwarp();
    }

    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        smem.red[warp][lane][nt * kAccRegs + 0] = acc[nt][0];
        smem.red[warp][lane][nt * kAccRegs + 1] = acc[nt][1];
        if constexpr (kTileRows == 16) {
            smem.red[warp][lane][nt * kAccRegs + 2] = acc[nt][2];
            smem.red[warp][lane][nt * kAccRegs + 3] = acc[nt][3];
        }
    }
    __syncthreads();

    if (warp == 0) {
        auto store_out = [&](int tok, int r, float val) {
            const __nv_bfloat16 bv = f32_to_bf16(val);
            if (r < n0) {
                o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
            } else if (r < n0 + n1) {
                o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
            } else if (r < n0 + n1 + n2) {
                o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
            } else if (r < n0 + n1 + n2 + n3) {
                o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
            }
        };
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            float sum0 = smem.red[0][lane][nt * kAccRegs + 0];
            float sum1 = smem.red[0][lane][nt * kAccRegs + 1];
            float sum2 = (kTileRows == 16) ? smem.red[0][lane][nt * kAccRegs + 2] : 0.0f;
            float sum3 = (kTileRows == 16) ? smem.red[0][lane][nt * kAccRegs + 3] : 0.0f;
#pragma unroll
            for (int w = 1; w < Warps; ++w) {
                sum0 += smem.red[w][lane][nt * kAccRegs + 0];
                sum1 += smem.red[w][lane][nt * kAccRegs + 1];
                if constexpr (kTileRows == 16) {
                    sum2 += smem.red[w][lane][nt * kAccRegs + 2];
                    sum3 += smem.red[w][lane][nt * kAccRegs + 3];
                }
            }
            const int tok0 = nt * 8 + 2 * t;
            const int tok1 = tok0 + 1;
            if (tok0 < rows) {
                store_out(tok0, out_ra, sum0 * sc_a);
                if constexpr (kTileRows == 16) {
                    store_out(tok0, out_rb, sum2 * sc_b);
                }
            }
            if (tok1 < rows) {
                store_out(tok1, out_ra, sum1 * sc_a);
                if constexpr (kTileRows == 16) {
                    store_out(tok1, out_rb, sum3 * sc_b);
                }
            }
        }
    }
}

template <int KWarps>
__device__ __forceinline__ void sync_pair_bar(int kw) {
    if constexpr (KWarps == 2) {
        if (kw == 0) {
            asm volatile("bar.sync 1, 64;" ::: "memory");
        } else {
            asm volatile("bar.sync 2, 64;" ::: "memory");
        }
    } else if constexpr (KWarps == 4) {
        // Nested 2-way branches prevent ptxas from emitting an indirect jump table (`BRX`).
        if ((kw & 2) == 0) {
            if ((kw & 1) == 0) {
                asm volatile("bar.sync 1, 64;" ::: "memory");
            } else {
                asm volatile("bar.sync 2, 64;" ::: "memory");
            }
        } else {
            if ((kw & 1) == 0) {
                asm volatile("bar.sync 3, 64;" ::: "memory");
            } else {
                asm volatile("bar.sync 4, 64;" ::: "memory");
            }
        }
    }
}

// Warp-pair `nt`-split FP8 Tensor Core kernel for `rows = 9..=16` (`kTileRows = 16`):
// `KWarps` pairs of warps (`2 * KWarps` warps total): warp `kw` computes tokens `0..7` (`nt=0`)
// and warp `kw + KWarps` computes tokens `8..15` (`nt=1`), sharing the same SMEM weight ring
// (`smem.w[kw][kSlots][16][16]`) via compile-time named barrier `bar.sync 1..KWarps, 64`. Doubles
// warp parallelism and halves per-thread register pressure with 0 extra SMEM and 100% bit-exact K-order.
template <int K, int KWarps, int kSlots>
__device__ __forceinline__ void linear_fp8_mma_rows16_split_impl(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::e4m3x2_to_bf16x2;

    constexpr int kStages = K / 256;
    constexpr int kStagesPerWarp = kStages / KWarps;
    const int g_row0 = static_cast<int>(blockIdx.x) * 16;
    const int row_base = static_cast<int>(blockIdx.y) * 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int nt = (warp >= KWarps) ? 1 : 0;
    const int kw = warp - nt * KWarps;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        uint4 w[KWarps][kSlots][16][16];
        float red[2][KWarps][32][4];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int clamped = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = clamped;
        if (clamped >= n0) {
            wb = w1;
            lr = clamped - n0;
        }
        if (clamped >= n0 + n1) {
            wb = w2;
            lr = clamped - (n0 + n1);
        }
        if (clamped >= n0 + n1 + n2) {
            wb = w3;
            lr = clamped - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * K;
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_lane = lane & 15;
    const int r_parity = lane >> 4;
    // nt=0 loads rows 0..7; nt=1 loads rows 8..15 into the shared ring `smem.w[kw]`.
    const int row_half_base = nt * 8;
    const uint8_t* w_ptrs[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int r = row_half_base + q * 2 + r_parity;
        w_ptrs[q] = select_w_row(g_row0 + r) + c_lane * 16;
    }

    auto issue = [&](int si) {
        const int stage = kw + si * KWarps;
        const int sl = si % kSlots;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = row_half_base + q * 2 + r_parity;
            cp_async16_cg_w(&smem.w[kw][sl][r][c_lane ^ (r & 3)], w_ptrs[q] + stage * 256, pol);
        }
        cp_async_commit();
    };

    constexpr int kPrefetch = (kSlots > 1) ? (kSlots - 1) : 1;
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    auto load_scale = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };
    const int out_ra = g_row0 + g;
    const int out_rb = g_row0 + g + 8;
    const float sc_a = (kw == 0) ? load_scale(out_ra) : 0.0f;
    const float sc_b = (kw == 0) ? load_scale(out_rb) : 0.0f;

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const int r_idx = row_base + nt * 8 + g;
    const bool live = r_idx < rows;
    const uint4* xv4 =
        live ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K) : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1) {
            if (si + kSlots - 1 < kStagesPerWarp) {
                issue(si + kSlots - 1);
            }
        }
        const int stage = kw + si * KWarps;
        const int sl = si % kSlots;
        uint4 xa[4], xb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const int x_off = stage * 32 + 2 * c;
            xa[j] = live ? xv4[x_off] : make_uint4(0u, 0u, 0u, 0u);
            xb[j] = live ? xv4[x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        const int pending = min(kStagesPerWarp - 1 - si, kSlots - 1);
        if (pending >= 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        sync_pair_bar<KWarps>(kw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const uint4 a = smem.w[kw][sl][g][c ^ (g & 3)];
            const uint4 a8 = smem.w[kw][sl][g + 8][c ^ ((g + 8) & 3)];
            const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
            const uint32_t bw[4] = {a8.x, a8.y, a8.z, a8.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t a0 = e4m3x2_to_bf16x2(aw[q] & 0xffffu);
                const uint32_t a1 = e4m3x2_to_bf16x2(bw[q] & 0xffffu);
                const uint32_t a2 = e4m3x2_to_bf16x2(aw[q] >> 16);
                const uint32_t a3 = e4m3x2_to_bf16x2(bw[q] >> 16);
                const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                mma_bf16_m16n8k16(acc, a0, a1, a2, a3, x0, x1);
            }
        }
        if constexpr (kStagesPerWarp > 1) {
            if (si + 1 < kStagesPerWarp) {
                sync_pair_bar<KWarps>(kw);
            }
        }
    }

    __syncthreads();
    smem.red[nt][kw][lane][0] = acc[0];
    smem.red[nt][kw][lane][1] = acc[1];
    smem.red[nt][kw][lane][2] = acc[2];
    smem.red[nt][kw][lane][3] = acc[3];
    __syncthreads();

    if (kw == 0) {
        auto store_out = [&](int tok, int r, float val) {
            const __nv_bfloat16 bv = f32_to_bf16(val);
            if (r < n0) {
                o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
            } else if (r < n0 + n1) {
                o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
            } else if (r < n0 + n1 + n2) {
                o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
            } else if (r < n0 + n1 + n2 + n3) {
                o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
            }
        };
        float sum0 = smem.red[nt][0][lane][0];
        float sum1 = smem.red[nt][0][lane][1];
        float sum2 = smem.red[nt][0][lane][2];
        float sum3 = smem.red[nt][0][lane][3];
#pragma unroll
        for (int w = 1; w < KWarps; ++w) {
            sum0 += smem.red[nt][w][lane][0];
            sum1 += smem.red[nt][w][lane][1];
            sum2 += smem.red[nt][w][lane][2];
            sum3 += smem.red[nt][w][lane][3];
        }
        const int tok0 = row_base + nt * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        if (tok0 < rows) {
            store_out(tok0, out_ra, sum0 * sc_a);
            store_out(tok0, out_rb, sum2 * sc_b);
        }
        if (tok1 < rows) {
            store_out(tok1, out_ra, sum1 * sc_a);
            store_out(tok1, out_rb, sum3 * sc_b);
        }
    }
}

// 32-row (`kT = 2`) FP8 Tensor Core projection for `K = 2048`, `rows = 2..=8` (`kNT = 1`,
// `Warps = 2`, `kSlots = 2`, 32 KiB SMEM): halves `x` L2 reads while keeping 308..384 CTAs
// across all 170 SMs. 100% bit-exact with `rows = 1`.
template <int K, int KWarps, int kSlots>
__device__ __forceinline__ void linear_fp8_mma_kt2_b8_impl(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::e4m3x2_to_bf16x2;

    constexpr int kStages = K / 256;
    constexpr int kStagesPerWarp = kStages / KWarps;
    const int g_row0 = static_cast<int>(blockIdx.x) * 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int kw = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        uint4 w[KWarps][kSlots][32][16];
        float red[KWarps][32][8];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int clamped = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = clamped;
        if (clamped >= n0) {
            wb = w1;
            lr = clamped - n0;
        }
        if (clamped >= n0 + n1) {
            wb = w2;
            lr = clamped - (n0 + n1);
        }
        if (clamped >= n0 + n1 + n2) {
            wb = w3;
            lr = clamped - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * K;
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_lane = lane & 15;
    const int r_parity = lane >> 4;
    const bool aligned32 = (((n0 | n1 | n2 | n3) & 31) == 0) && (g_row0 + 31 < total_n);
    const uint8_t* aligned_base = aligned32 ? (select_w_row(g_row0 + r_parity) + c_lane * 16) : nullptr;

    auto issue = [&](int si) {
        const int stage = kw + si * KWarps;
        const int sl = si % kSlots;
        if (aligned32) {
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int r = q * 2 + r_parity;
                cp_async16_cg_w(&smem.w[kw][sl][r][c_lane ^ (r & 3)],
                                aligned_base + static_cast<uint64_t>(q) * (2 * K) + stage * 256, pol);
            }
        } else {
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int r = q * 2 + r_parity;
                cp_async16_cg_w(&smem.w[kw][sl][r][c_lane ^ (r & 3)],
                                select_w_row(g_row0 + r) + stage * 256 + c_lane * 16, pol);
            }
        }
        cp_async_commit();
    };

    constexpr int kPrefetch = (kSlots > 1) ? (kSlots - 1) : 1;
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    auto load_scale = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };
    const float sc0a = load_scale(g_row0 + g);
    const float sc0b = load_scale(g_row0 + g + 8);
    const float sc1a = load_scale(g_row0 + g + 16);
    const float sc1b = load_scale(g_row0 + g + 24);

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const bool live = g < rows;
    const uint4* xv4 =
        live ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(g) * K) : nullptr;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1) {
            if (si + kSlots - 1 < kStagesPerWarp) {
                issue(si + kSlots - 1);
            }
        }
        const int stage = kw + si * KWarps;
        const int sl = si % kSlots;
        uint4 xa[4], xb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const int x_off = stage * 32 + 2 * c;
            xa[j] = live ? xv4[x_off] : make_uint4(0u, 0u, 0u, 0u);
            xb[j] = live ? xv4[x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        const int pending = min(kStagesPerWarp - 1 - si, kSlots - 1);
        if (pending >= 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const uint4 a0v = smem.w[kw][sl][g][c ^ (g & 3)];
            const uint4 b0v = smem.w[kw][sl][g + 8][c ^ ((g + 8) & 3)];
            const uint32_t aw0[4] = {a0v.x, a0v.y, a0v.z, a0v.w};
            const uint32_t bw0[4] = {b0v.x, b0v.y, b0v.z, b0v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t a0 = e4m3x2_to_bf16x2(aw0[q] & 0xffffu);
                const uint32_t a1 = e4m3x2_to_bf16x2(bw0[q] & 0xffffu);
                const uint32_t a2 = e4m3x2_to_bf16x2(aw0[q] >> 16);
                const uint32_t a3 = e4m3x2_to_bf16x2(bw0[q] >> 16);
                const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                mma_bf16_m16n8k16(acc0, a0, a1, a2, a3, x0, x1);
            }
            const uint4 a1v = smem.w[kw][sl][g + 16][c ^ ((g + 16) & 3)];
            const uint4 b1v = smem.w[kw][sl][g + 24][c ^ ((g + 24) & 3)];
            const uint32_t aw1[4] = {a1v.x, a1v.y, a1v.z, a1v.w};
            const uint32_t bw1[4] = {b1v.x, b1v.y, b1v.z, b1v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t a0 = e4m3x2_to_bf16x2(aw1[q] & 0xffffu);
                const uint32_t a1 = e4m3x2_to_bf16x2(bw1[q] & 0xffffu);
                const uint32_t a2 = e4m3x2_to_bf16x2(aw1[q] >> 16);
                const uint32_t a3 = e4m3x2_to_bf16x2(bw1[q] >> 16);
                const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                mma_bf16_m16n8k16(acc1, a0, a1, a2, a3, x0, x1);
            }
        }
        __syncwarp();
    }

    __syncthreads();
    smem.red[kw][lane][0] = acc0[0];
    smem.red[kw][lane][1] = acc0[1];
    smem.red[kw][lane][2] = acc0[2];
    smem.red[kw][lane][3] = acc0[3];
    smem.red[kw][lane][4] = acc1[0];
    smem.red[kw][lane][5] = acc1[1];
    smem.red[kw][lane][6] = acc1[2];
    smem.red[kw][lane][7] = acc1[3];
    __syncthreads();

    if (kw == 0) {
        auto store_out = [&](int tok, int r, float val) {
            const __nv_bfloat16 bv = f32_to_bf16(val);
            if (r < n0) {
                o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
            } else if (r < n0 + n1) {
                o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
            } else if (r < n0 + n1 + n2) {
                o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
            } else if (r < n0 + n1 + n2 + n3) {
                o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
            }
        };
        float s[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = smem.red[0][lane][i];
#pragma unroll
        for (int w = 1; w < KWarps; ++w) {
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] += smem.red[w][lane][i];
        }
        const int tok0 = 2 * t;
        const int tok1 = tok0 + 1;
        if (tok0 < rows) {
            store_out(tok0, g_row0 + g, s[0] * sc0a);
            store_out(tok0, g_row0 + g + 8, s[2] * sc0b);
            store_out(tok0, g_row0 + g + 16, s[4] * sc1a);
            store_out(tok0, g_row0 + g + 24, s[6] * sc1b);
        }
        if (tok1 < rows) {
            store_out(tok1, g_row0 + g, s[1] * sc0a);
            store_out(tok1, g_row0 + g + 8, s[3] * sc0b);
            store_out(tok1, g_row0 + g + 16, s[5] * sc1a);
            store_out(tok1, g_row0 + g + 24, s[7] * sc1b);
        }
    }
}

// 32-row (`kT = 2`) warp-pair `nt`-split FP8 Tensor Core projection for `K = 2048`,
// `rows = 9..=16`: halves `x` L2 reads (`49 MB -> 24.5 MB`) with 32 KiB SMEM, 3 barriers,
// 12 warps/SM, and 100% bit-exact K-order with `rows = 1`.
template <int K, int KWarps, int kSlots>
__device__ __forceinline__ void linear_fp8_mma_kt2_rows16_split_impl(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::e4m3x2_to_bf16x2;

    constexpr int kStages = K / 256;
    constexpr int kStagesPerWarp = kStages / KWarps;
    const int g_row0 = static_cast<int>(blockIdx.x) * 32;
    const int row_base = static_cast<int>(blockIdx.y) * 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int nt = (warp >= KWarps) ? 1 : 0;
    const int kw = warp - nt * KWarps;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        uint4 w[KWarps][kSlots][32][16];
        float red[2][KWarps][32][8];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int clamped = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = clamped;
        if (clamped >= n0) {
            wb = w1;
            lr = clamped - n0;
        }
        if (clamped >= n0 + n1) {
            wb = w2;
            lr = clamped - (n0 + n1);
        }
        if (clamped >= n0 + n1 + n2) {
            wb = w3;
            lr = clamped - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * K;
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_lane = lane & 15;
    const int r_parity = lane >> 4;
    const int row_half_base = nt * 16;
    const bool aligned32 = (((n0 | n1 | n2 | n3) & 31) == 0) && (g_row0 + 31 < total_n);
    const uint8_t* aligned_base =
        aligned32 ? (select_w_row(g_row0 + row_half_base + r_parity) + c_lane * 16) : nullptr;

    auto issue = [&](int si) {
        const int stage = kw + si * KWarps;
        const int sl = si % kSlots;
        if (aligned32) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int r = row_half_base + q * 2 + r_parity;
                cp_async16_cg_w(&smem.w[kw][sl][r][c_lane ^ (r & 3)],
                                aligned_base + static_cast<uint64_t>(q) * (2 * K) + stage * 256, pol);
            }
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int r = row_half_base + q * 2 + r_parity;
                cp_async16_cg_w(&smem.w[kw][sl][r][c_lane ^ (r & 3)],
                                select_w_row(g_row0 + r) + stage * 256 + c_lane * 16, pol);
            }
        }
        cp_async_commit();
    };

    constexpr int kPrefetch = (kSlots > 1) ? (kSlots - 1) : 1;
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    auto load_scale = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };
    const float sc0a = load_scale(g_row0 + g);
    const float sc0b = load_scale(g_row0 + g + 8);
    const float sc1a = load_scale(g_row0 + g + 16);
    const float sc1b = load_scale(g_row0 + g + 24);

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const int r_idx = row_base + nt * 8 + g;
    const bool live = r_idx < rows;
    const uint4* xv4 =
        live ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K) : nullptr;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1) {
            if (si + kSlots - 1 < kStagesPerWarp) {
                issue(si + kSlots - 1);
            }
        }
        const int stage = kw + si * KWarps;
        const int sl = si % kSlots;
        uint4 xa[4], xb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const int x_off = stage * 32 + 2 * c;
            xa[j] = live ? xv4[x_off] : make_uint4(0u, 0u, 0u, 0u);
            xb[j] = live ? xv4[x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        const int pending = min(kStagesPerWarp - 1 - si, kSlots - 1);
        if (pending >= 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        sync_pair_bar<KWarps>(kw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const uint4 a0v = smem.w[kw][sl][g][c ^ (g & 3)];
            const uint4 b0v = smem.w[kw][sl][g + 8][c ^ ((g + 8) & 3)];
            const uint32_t aw0[4] = {a0v.x, a0v.y, a0v.z, a0v.w};
            const uint32_t bw0[4] = {b0v.x, b0v.y, b0v.z, b0v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t a0 = e4m3x2_to_bf16x2(aw0[q] & 0xffffu);
                const uint32_t a1 = e4m3x2_to_bf16x2(bw0[q] & 0xffffu);
                const uint32_t a2 = e4m3x2_to_bf16x2(aw0[q] >> 16);
                const uint32_t a3 = e4m3x2_to_bf16x2(bw0[q] >> 16);
                const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                mma_bf16_m16n8k16(acc0, a0, a1, a2, a3, x0, x1);
            }
            const uint4 a1v = smem.w[kw][sl][g + 16][c ^ ((g + 16) & 3)];
            const uint4 b1v = smem.w[kw][sl][g + 24][c ^ ((g + 24) & 3)];
            const uint32_t aw1[4] = {a1v.x, a1v.y, a1v.z, a1v.w};
            const uint32_t bw1[4] = {b1v.x, b1v.y, b1v.z, b1v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t a0 = e4m3x2_to_bf16x2(aw1[q] & 0xffffu);
                const uint32_t a1 = e4m3x2_to_bf16x2(bw1[q] & 0xffffu);
                const uint32_t a2 = e4m3x2_to_bf16x2(aw1[q] >> 16);
                const uint32_t a3 = e4m3x2_to_bf16x2(bw1[q] >> 16);
                const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                mma_bf16_m16n8k16(acc1, a0, a1, a2, a3, x0, x1);
            }
        }
        if constexpr (kStagesPerWarp > 1) {
            if (si + 1 < kStagesPerWarp) {
                sync_pair_bar<KWarps>(kw);
            }
        }
    }

    __syncthreads();
    smem.red[nt][kw][lane][0] = acc0[0];
    smem.red[nt][kw][lane][1] = acc0[1];
    smem.red[nt][kw][lane][2] = acc0[2];
    smem.red[nt][kw][lane][3] = acc0[3];
    smem.red[nt][kw][lane][4] = acc1[0];
    smem.red[nt][kw][lane][5] = acc1[1];
    smem.red[nt][kw][lane][6] = acc1[2];
    smem.red[nt][kw][lane][7] = acc1[3];
    __syncthreads();

    if (kw == 0) {
        auto store_out = [&](int tok, int r, float val) {
            const __nv_bfloat16 bv = f32_to_bf16(val);
            if (r < n0) {
                o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
            } else if (r < n0 + n1) {
                o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
            } else if (r < n0 + n1 + n2) {
                o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
            } else if (r < n0 + n1 + n2 + n3) {
                o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
            }
        };
        float s[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = smem.red[nt][0][lane][i];
#pragma unroll
        for (int w = 1; w < KWarps; ++w) {
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] += smem.red[nt][w][lane][i];
        }
        const int tok0 = row_base + nt * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        if (tok0 < rows) {
            store_out(tok0, g_row0 + g, s[0] * sc0a);
            store_out(tok0, g_row0 + g + 8, s[2] * sc0b);
            store_out(tok0, g_row0 + g + 16, s[4] * sc1a);
            store_out(tok0, g_row0 + g + 24, s[6] * sc1b);
        }
        if (tok1 < rows) {
            store_out(tok1, g_row0 + g, s[1] * sc0a);
            store_out(tok1, g_row0 + g + 8, s[3] * sc0b);
            store_out(tok1, g_row0 + g + 16, s[5] * sc1a);
            store_out(tok1, g_row0 + g + 24, s[7] * sc1b);
        }
    }
}

#if SIPHON_SM89
// Fast bit-exact E4M3x2 -> BF16x2 conversion for Ada/Ampere (`sm_89`/`sm_86`):
// saves one `LOP3` per pair vs `((u & 0x7fff7fffu) >> 3) | (u & 0x80008000u)` because
// `((u >> 3) & 0x0fff0fffu) | (u & 0x80008000u)` fuses cleanly into `SHF + LOP3.LUT`.
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2_sm89_fast(uint32_t pair) {
    const uint32_t u = siphon_quant::e4m3x2_to_f16x2(pair);
    const uint32_t r = ((u >> 3) & 0x0fff0fffu) | (u & 0x80008000u);
    return siphon_quant::bf16x2_mul(r, 0x77807780u);
}

// 128-byte-per-stage (`1` exact L2 cache line per row, 4 rows per `cp.async`) low-SMEM
// Tensor Core (`mma.sync.m16n8k16`) FP8 projection for `sm_89` / `sm_86`.
// Halves/thirds SMEM vs the 256B `sm_120a` ring (`8 KiB` for K=2048, `16 KiB` for K=4096,
// `4 KiB` for K=512), cuts register usage from `76–102` to `40–46` (0 spills), and hits
// `975 GB/s` (96.7% of RTX 4090 peak DRAM BW) with 100% bit-exact K-order across `rows=1..=8`.
template <int K, int Warps, int kSlots, int kTileRows>
__device__ __forceinline__ void linear_fp8_mma_128b_rows_impl(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;

    static_assert(kTileRows == 8 || kTileRows == 16, "kTileRows must be 8 or 16");
    constexpr int kStages = K / 128;
    constexpr int kStagesPerWarp = kStages / Warps;
    constexpr int kCopiesPerWarp = kTileRows / 4;
    constexpr int kAccRegs = (kTileRows == 16) ? 4 : 2;
    const int g_row0 = static_cast<int>(blockIdx.x) * kTileRows;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        uint4 w[Warps][kSlots][kTileRows][8];
        float red[Warps][32][kAccRegs];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int clamped = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = clamped;
        if (clamped >= n0) {
            wb = w1;
            lr = clamped - n0;
        }
        if (clamped >= n0 + n1) {
            wb = w2;
            lr = clamped - (n0 + n1);
        }
        if (clamped >= n0 + n1 + n2) {
            wb = w3;
            lr = clamped - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * K;
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_lane = lane & 7;
    const int r_grp = lane >> 3;
    const bool aligned_tile =
        (((n0 | n1 | n2 | n3) & (kTileRows - 1)) == 0) && (g_row0 + kTileRows - 1 < total_n);
    const uint8_t* aligned_base =
        aligned_tile ? (select_w_row(g_row0 + r_grp) + c_lane * 16) : nullptr;

    auto issue = [&](int si) {
        const int stage = (warp + (si >> 1) * Warps) * 2 + (si & 1);
        const int sl = si % kSlots;
        if (aligned_tile) {
#pragma unroll
            for (int q = 0; q < kCopiesPerWarp; ++q) {
                const int r = q * 4 + r_grp;
                cp_async16_cg_w(&smem.w[warp][sl][r][c_lane ^ (r & 3)],
                                aligned_base + static_cast<uint64_t>(q) * (4 * K) + stage * 128, pol);
            }
        } else {
#pragma unroll
            for (int q = 0; q < kCopiesPerWarp; ++q) {
                const int r = q * 4 + r_grp;
                cp_async16_cg_w(&smem.w[warp][sl][r][c_lane ^ (r & 3)],
                                select_w_row(g_row0 + r) + stage * 128 + c_lane * 16, pol);
            }
        }
        cp_async_commit();
    };

    constexpr int kPrefetch = (kSlots > 1) ? (kSlots - 1) : 1;
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    auto load_scale = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };
    const int out_ra = g_row0 + g;
    const int out_rb = g_row0 + g + 8;
    const float sc_a = (warp == 0) ? load_scale(out_ra) : 0.0f;
    const float sc_b = (warp == 0 && kTileRows == 16) ? load_scale(out_rb) : 0.0f;

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const bool live = g < rows;
    const uint4* xv4 =
        live ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(g) * K) : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1) {
            if (si + kSlots - 1 < kStagesPerWarp) {
                issue(si + kSlots - 1);
            }
        }
        const int stage = (warp + (si >> 1) * Warps) * 2 + (si & 1);
        const int sl = si % kSlots;
        uint4 xa[2], xb[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = 4 * j + t;
            const int x_off = stage * 16 + 2 * c;
            xa[j] = live ? xv4[x_off] : make_uint4(0u, 0u, 0u, 0u);
            xb[j] = live ? xv4[x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        const int pending = min(kStagesPerWarp - 1 - si, kSlots - 1);
        if (pending >= 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = 4 * j + t;
            const uint4 a = smem.w[warp][sl][g][c ^ (g & 3)];
            const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
            if constexpr (kTileRows == 16) {
                const uint4 a8 = smem.w[warp][sl][g + 8][c ^ ((g + 8) & 3)];
                const uint32_t bw[4] = {a8.x, a8.y, a8.z, a8.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t a0 = e4m3x2_to_bf16x2_sm89_fast(aw[q] & 0xffffu);
                    const uint32_t a1 = e4m3x2_to_bf16x2_sm89_fast(bw[q] & 0xffffu);
                    const uint32_t a2 = e4m3x2_to_bf16x2_sm89_fast(aw[q] >> 16);
                    const uint32_t a3 = e4m3x2_to_bf16x2_sm89_fast(bw[q] >> 16);
                    const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                    const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                    mma_bf16_m16n8k16(acc, a0, a1, a2, a3, x0, x1);
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t a0 = e4m3x2_to_bf16x2_sm89_fast(aw[q] & 0xffffu);
                    const uint32_t a2 = e4m3x2_to_bf16x2_sm89_fast(aw[q] >> 16);
                    const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                    const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                    mma_bf16_m16n8k16(acc, a0, 0u, a2, 0u, x0, x1);
                }
            }
        }
        __syncwarp();
    }

    __syncthreads();
    smem.red[warp][lane][0] = acc[0];
    smem.red[warp][lane][1] = acc[1];
    if constexpr (kTileRows == 16) {
        smem.red[warp][lane][2] = acc[2];
        smem.red[warp][lane][3] = acc[3];
    }
    __syncthreads();

    if (warp == 0) {
        auto store_out = [&](int tok, int r, float val) {
            const __nv_bfloat16 bv = f32_to_bf16(val);
            if (r < n0) {
                o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
            } else if (r < n0 + n1) {
                o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
            } else if (r < n0 + n1 + n2) {
                o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
            } else if (r < n0 + n1 + n2 + n3) {
                o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
            }
        };
        float sum0 = smem.red[0][lane][0];
        float sum1 = smem.red[0][lane][1];
        float sum2 = (kTileRows == 16) ? smem.red[0][lane][2] : 0.0f;
        float sum3 = (kTileRows == 16) ? smem.red[0][lane][3] : 0.0f;
#pragma unroll
        for (int w = 1; w < Warps; ++w) {
            sum0 += smem.red[w][lane][0];
            sum1 += smem.red[w][lane][1];
            if constexpr (kTileRows == 16) {
                sum2 += smem.red[w][lane][2];
                sum3 += smem.red[w][lane][3];
            }
        }
        const int tok0 = 2 * t;
        const int tok1 = tok0 + 1;
        if (tok0 < rows) {
            store_out(tok0, out_ra, sum0 * sc_a);
            if constexpr (kTileRows == 16) {
                store_out(tok0, out_rb, sum2 * sc_b);
            }
        }
        if (tok1 < rows) {
            store_out(tok1, out_ra, sum1 * sc_a);
            if constexpr (kTileRows == 16) {
                store_out(tok1, out_rb, sum3 * sc_b);
            }
        }
    }
}

// Warp-pair `nt`-split 128B-stage FP8 Tensor Core projection for `rows = 9..=128` on `sm_89`/`sm_86`,
// matching `linear_fp8_mma_128b_rows_impl` bit-for-bit across every `(K, KWarps, kSlots, kTileRows)`.
template <int K, int KWarps, int kSlots, int kTileRows>
__device__ __forceinline__ void linear_fp8_mma_128b_rows16_split_impl(
    const uint8_t* __restrict__ w0, const float* __restrict__ s0, __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const float* __restrict__ s1, __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const float* __restrict__ s2, __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const float* __restrict__ s3, __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;

    static_assert(kTileRows == 8 || kTileRows == 16, "kTileRows must be 8 or 16");
    constexpr int kStages = K / 128;
    constexpr int kStagesPerWarp = kStages / KWarps;
    constexpr int kHalfRows = kTileRows / 2;
    constexpr int kCopiesHalf = kHalfRows / 4;
    constexpr int kAccRegs = (kTileRows == 16) ? 4 : 2;
    const int g_row0 = static_cast<int>(blockIdx.x) * kTileRows;
    const int row_base = static_cast<int>(blockIdx.y) * 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int nt = (warp >= KWarps) ? 1 : 0;
    const int kw = warp - nt * KWarps;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        uint4 w[KWarps][kSlots][kTileRows][8];
        float red[2][KWarps][32][kAccRegs];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int clamped = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = clamped;
        if (clamped >= n0) {
            wb = w1;
            lr = clamped - n0;
        }
        if (clamped >= n0 + n1) {
            wb = w2;
            lr = clamped - (n0 + n1);
        }
        if (clamped >= n0 + n1 + n2) {
            wb = w3;
            lr = clamped - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * K;
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_lane = lane & 7;
    const int r_grp = lane >> 3;
    const int row_half_base = nt * kHalfRows;
    const bool aligned_tile =
        (((n0 | n1 | n2 | n3) & (kTileRows - 1)) == 0) && (g_row0 + kTileRows - 1 < total_n);
    const uint8_t* aligned_base =
        aligned_tile ? (select_w_row(g_row0 + row_half_base + r_grp) + c_lane * 16) : nullptr;

    auto issue = [&](int si) {
        const int stage = (kw + (si >> 1) * KWarps) * 2 + (si & 1);
        const int sl = si % kSlots;
        if (aligned_tile) {
#pragma unroll
            for (int q = 0; q < kCopiesHalf; ++q) {
                const int r = row_half_base + q * 4 + r_grp;
                cp_async16_cg_w(&smem.w[kw][sl][r][c_lane ^ (r & 3)],
                                aligned_base + static_cast<uint64_t>(q) * (4 * K) + stage * 128, pol);
            }
        } else {
#pragma unroll
            for (int q = 0; q < kCopiesHalf; ++q) {
                const int r = row_half_base + q * 4 + r_grp;
                cp_async16_cg_w(&smem.w[kw][sl][r][c_lane ^ (r & 3)],
                                select_w_row(g_row0 + r) + stage * 128 + c_lane * 16, pol);
            }
        }
        cp_async_commit();
    };

    constexpr int kPrefetch = (kSlots > 1) ? (kSlots - 1) : 1;
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    auto load_scale = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };
    const int out_ra = g_row0 + g;
    const int out_rb = g_row0 + g + 8;
    const float sc_a = (kw == 0) ? load_scale(out_ra) : 0.0f;
    const float sc_b = (kw == 0 && kTileRows == 16) ? load_scale(out_rb) : 0.0f;

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const int r_idx = row_base + nt * 8 + g;
    const bool live = r_idx < rows;
    const uint4* xv4 =
        live ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K) : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1) {
            if (si + kSlots - 1 < kStagesPerWarp) {
                issue(si + kSlots - 1);
            }
        }
        const int stage = (kw + (si >> 1) * KWarps) * 2 + (si & 1);
        const int sl = si % kSlots;
        uint4 xa[2], xb[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = 4 * j + t;
            const int x_off = stage * 16 + 2 * c;
            xa[j] = live ? xv4[x_off] : make_uint4(0u, 0u, 0u, 0u);
            xb[j] = live ? xv4[x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        const int pending = min(kStagesPerWarp - 1 - si, kSlots - 1);
        if (pending >= 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        sync_pair_bar<KWarps>(kw);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = 4 * j + t;
            const uint4 a = smem.w[kw][sl][g][c ^ (g & 3)];
            const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
            if constexpr (kTileRows == 16) {
                const uint4 a8 = smem.w[kw][sl][g + 8][c ^ ((g + 8) & 3)];
                const uint32_t bw[4] = {a8.x, a8.y, a8.z, a8.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t a0 = e4m3x2_to_bf16x2_sm89_fast(aw[q] & 0xffffu);
                    const uint32_t a1 = e4m3x2_to_bf16x2_sm89_fast(bw[q] & 0xffffu);
                    const uint32_t a2 = e4m3x2_to_bf16x2_sm89_fast(aw[q] >> 16);
                    const uint32_t a3 = e4m3x2_to_bf16x2_sm89_fast(bw[q] >> 16);
                    const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                    const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                    mma_bf16_m16n8k16(acc, a0, a1, a2, a3, x0, x1);
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t a0 = e4m3x2_to_bf16x2_sm89_fast(aw[q] & 0xffffu);
                    const uint32_t a2 = e4m3x2_to_bf16x2_sm89_fast(aw[q] >> 16);
                    const uint32_t x0 = (q == 0) ? xa[j].x : (q == 1) ? xa[j].z : (q == 2) ? xb[j].x : xb[j].z;
                    const uint32_t x1 = (q == 0) ? xa[j].y : (q == 1) ? xa[j].w : (q == 2) ? xb[j].y : xb[j].w;
                    mma_bf16_m16n8k16(acc, a0, 0u, a2, 0u, x0, x1);
                }
            }
        }
        if constexpr (kStagesPerWarp > 1) {
            if (si + 1 < kStagesPerWarp) {
                sync_pair_bar<KWarps>(kw);
            }
        }
    }

    __syncthreads();
    smem.red[nt][kw][lane][0] = acc[0];
    smem.red[nt][kw][lane][1] = acc[1];
    if constexpr (kTileRows == 16) {
        smem.red[nt][kw][lane][2] = acc[2];
        smem.red[nt][kw][lane][3] = acc[3];
    }
    __syncthreads();

    if (kw == 0) {
        auto store_out = [&](int tok, int r, float val) {
            const __nv_bfloat16 bv = f32_to_bf16(val);
            if (r < n0) {
                o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
            } else if (r < n0 + n1) {
                o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
            } else if (r < n0 + n1 + n2) {
                o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
            } else if (r < n0 + n1 + n2 + n3) {
                o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
            }
        };
        float sum0 = smem.red[nt][0][lane][0];
        float sum1 = smem.red[nt][0][lane][1];
        float sum2 = (kTileRows == 16) ? smem.red[nt][0][lane][2] : 0.0f;
        float sum3 = (kTileRows == 16) ? smem.red[nt][0][lane][3] : 0.0f;
#pragma unroll
        for (int w = 1; w < KWarps; ++w) {
            sum0 += smem.red[nt][w][lane][0];
            sum1 += smem.red[nt][w][lane][1];
            if constexpr (kTileRows == 16) {
                sum2 += smem.red[nt][w][lane][2];
                sum3 += smem.red[nt][w][lane][3];
            }
        }
        const int tok0 = row_base + nt * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        if (tok0 < rows) {
            store_out(tok0, out_ra, sum0 * sc_a);
            if constexpr (kTileRows == 16) {
                store_out(tok0, out_rb, sum2 * sc_b);
            }
        }
        if (tok1 < rows) {
            store_out(tok1, out_ra, sum1 * sc_a);
            if constexpr (kTileRows == 16) {
                store_out(tok1, out_rb, sum3 * sc_b);
            }
        }
    }
}
#endif












// Fused multi-row (`rows = 2..64`, `num_experts = 256`, `top_k = 8`) softmax top-k router +
// deterministic ascending-ID expert deduplication across all `rows` tokens.
// Emits bit-exact `topk_ids`/`topk_weights`, plus compacted unique active experts (`12` u32s =
// `3` uint4s per unique expert `u < U`, `U <= min(rows * 8, 256)`):
//   `dedup_meta[12*u + 0] = (k_act << 16) | expert_id`
//   `dedup_meta[12*u + 1] = row_mask_lo` (rows 0..31)
//   `dedup_meta[12*u + 2] = row_mask_hi` (rows 32..63)
//   `dedup_meta[12*u + 3] = 0`
//   `dedup_meta[12*u + 4..11] = packed_slots[0..7]` (8 rows/word, 4 bits/row)
//   `dedup_count[0] = U`.
// Grid: 1, Block: clamp(rows, 8, 32) * 32 (1 warp/row up to 32 warps; loops for rows 33..64).

// Shared expert SwiGLU: `out[i] = bf16(silu(gate[i]) * up[i])`.
// Grid: ceil((total / 8) / 256) when aligned, else ceil(total / 256), Block: 256.


// Cacheable pinned host doorbell shared with `crates/siphon-cuda/src/ops/cpu_moe/cpu_moe_avx512.cpp`.
struct alignas(64) Qwen4CpuMoeDoorbell {
    alignas(64) uint32_t req_seq;
    uint32_t layer_idx;
    uint32_t start_slot;
    uint32_t num_slots;
    uint32_t inter;
    uint32_t hidden;
    alignas(64) uint32_t done_seq;
    alignas(64) int32_t topk_ids[16];
    alignas(64) float topk_weights[16];
    alignas(64) uint16_t x_bf16[4096];
    alignas(64) float out_f32[4096];
};

static_assert(offsetof(Qwen4CpuMoeDoorbell, req_seq) == 0, "req_seq offset");
static_assert(offsetof(Qwen4CpuMoeDoorbell, done_seq) == 64, "done_seq offset");
static_assert(offsetof(Qwen4CpuMoeDoorbell, topk_ids) == 128, "topk_ids offset");
static_assert(offsetof(Qwen4CpuMoeDoorbell, topk_weights) == 192, "topk_weights offset");
static_assert(offsetof(Qwen4CpuMoeDoorbell, x_bf16) == 256, "x_bf16 offset");
static_assert(offsetof(Qwen4CpuMoeDoorbell, out_f32) == 8448, "out_f32 offset");

// Copies B=1 `x[hidden]` + `topk_ids[start_slot..start_slot+num_slots]` + `topk_weights` into the
// pinned `HostMapped` doorbell and rings `req_seq` with system-scope release so the CPU AVX-512
// worker pool wakes in ~1.5 us while `aux_stream` runs `shared_expert` in parallel.
// Safe inside CUDA graphs: increments device-resident `seq_counter` on every graph replay.
// Grid: (1, 1, 1), Block: 128.


// Spins on `doorbell->done_seq == *seq_counter` (`ld.acquire.sys`), reads the FP32 CPU MoE output
// (`ld.relaxed.sys.global.v4.f32`), and combines it with `sigmoid(shared_gate) * shared_out`
// (when `accumulate_out == 0`) or adds it onto GPU's partial `out` (when `accumulate_out != 0`).
// Grid: (1, 1, 1), Block: 256.


// Deduplicated multi-row (`rows = 2..64`, `hidden = 2048`, `inter = 512`, `top_k = 8`) NVFP4
// routed expert gate + up + SwiGLU (SIMT path for `rows <= 8`, 100% bit-exact with `T=1` `decode`).
// Grid: (inter / 8 = 64, max_unique <= 256), Block: 256 (8 warps).

// Deterministic slot-order (`0..7`) reduction of `down_part[rows, 8, hidden]` + fused
// `+ sigmoid(shared_gate[r]) * shared_out[r, d]`. Vectorized `uint4` (8 dims/thread).
// Grid: (rows, hidden / 256), Block: 32.


// Multi-row (`rows = 2..8`) NVFP4 routed expert gate + up + SwiGLU.
// Grid: (rows * top_k, inter / 4), Block: 128.


// Multi-row (`rows = 2..8`) NVFP4 routed expert down projection + combine + shared expert fuse.
// Grid: (rows, hidden / 4), Block: 128.


// Packs `verify_tokens = [root_token, draft_tokens[0..k], optional leaf_token]` and writes
// `pos_dev[0] = start_pos` and `branch_parent_dev[0] = branch_parent` in ONE GPU kernel launch,
// replacing 4 pageable H2D copies + 1 D2D copy between MTP draft and target verify.
// When `last_draft_tok != nullptr && k > 0`, also reads `last_draft_tok[0]` into both
// `draft_tokens[k - 1]` and `verify_tokens[k]` (eliminating the trailing draft D2D copy).
// Grid: 1, Block: 32.



// ---------------------------------------------------------------------------
// 8. Bundled MTP drafter & speculative multi-token verify kernels
// ---------------------------------------------------------------------------


template <int kTileRows>
struct __align__(16) Nvfp4StageBuf {
    uint2 w[kTileRows][16];    // kTileRows x 128 B (256 E2M1 elements per row)
    uint8_t s[kTileRows][16];  // kTileRows x 16 B (16 E4M3 group-16 scales per row)
};

template <int K, int Warps, int kSlots, int kTileRows, int kNT>
__device__ __forceinline__ void linear_nvfp4_mma_rows_impl(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ s0, const float* __restrict__ s2_0,
    __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1, const float* __restrict__ s2_1,
    __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2, const float* __restrict__ s2_2,
    __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3, const float* __restrict__ s2_3,
    __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e2m1x2_to_scaled_bf16x2;
    using siphon_quant::e4m3x2_scale_pairs;

    static_assert(kTileRows == 8 || kTileRows == 16, "kTileRows must be 8 or 16");
    constexpr int kStages = K / 256;
    constexpr int kStagesPerWarp = kStages / Warps;
    constexpr int kWCopies = kTileRows / 4;
    constexpr int kAccRegs = (kTileRows == 16) ? 4 : 2;
    const int g_row0 = static_cast<int>(blockIdx.x) * kTileRows;
    const int row_base = static_cast<int>(blockIdx.y) * (8 * kNT);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        Nvfp4StageBuf<kTileRows> st[Warps][kSlots];
        float red[Warps][32][kAccRegs * kNT];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int cr = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = cr;
        if (cr >= n0) {
            wb = w1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            wb = w2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            wb = w3;
            lr = cr - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * (K / 2);
    };
    auto select_s_row = [&](int r) -> const uint8_t* {
        const int cr = min(r, total_n - 1);
        const uint8_t* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return sb + static_cast<uint64_t>(lr) * (K / 16);
    };
    auto load_s2 = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s2_0;
        int lr = cr;
        if (cr >= n0) {
            sb = s2_1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2_2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s2_3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_w = lane & 7;
    const int r_w = lane >> 3;
    const uint8_t* w_ptrs[kWCopies];
#pragma unroll
    for (int q = 0; q < kWCopies; ++q) {
        const int r = q * 4 + r_w;
        w_ptrs[q] = select_w_row(g_row0 + r) + c_w * 16;
    }
    const uint8_t* s_ptr = (lane < kTileRows) ? select_s_row(g_row0 + lane) : nullptr;

    auto issue = [&](int si) {
        const int stage = warp + si * Warps;
        const int sl = si % kSlots;
#pragma unroll
        for (int q = 0; q < kWCopies; ++q) {
            const int r = q * 4 + r_w;
            cp_async16_cg_w(&smem.st[warp][sl].w[r][2 * (c_w ^ (r & 7))], w_ptrs[q] + stage * 128,
                            pol);
        }
        if (lane < kTileRows) {
            cp_async16_cg_w(&smem.st[warp][sl].s[lane][0], s_ptr + stage * 16, pol);
        }
        cp_async_commit();
    };

    constexpr int kPrefetch =
        (kSlots >= kStagesPerWarp) ? kStagesPerWarp : ((kSlots > 1) ? (kSlots - 1) : 1);
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    const int out_ra = g_row0 + g;
    const int out_rb = g_row0 + g + 8;
    const float sc_a = (warp == 0) ? load_s2(out_ra) : 0.0f;
    const float sc_b = (warp == 0 && kTileRows == 16) ? load_s2(out_rb) : 0.0f;

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const uint4* xv4[kNT];
    bool live[kNT];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int r_idx = row_base + nt * 8 + g;
        live[nt] = r_idx < rows;
        xv4[nt] = live[nt] ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K)
                           : nullptr;
    }
    float acc[kNT][4];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1 && kPrefetch < kStagesPerWarp) {
            if (si + kPrefetch < kStagesPerWarp) {
                issue(si + kPrefetch);
            }
        }
        const int stage = warp + si * Warps;
        const int sl = si % kSlots;
        uint4 xa[kNT][4], xb[kNT][4];
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 4 * j + t;
                const int x_off = stage * 32 + 2 * c;
                xa[nt][j] = live[nt] ? xv4[nt][x_off] : make_uint4(0u, 0u, 0u, 0u);
                xb[nt][j] = live[nt] ? xv4[nt][x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const int pending = min(
            kStagesPerWarp - 1 - si,
            (kPrefetch >= kStagesPerWarp) ? (kStagesPerWarp - 1) : (kSlots - 1));
        if (pending >= 3) {
            cp_async_wait<3>();
        } else if (pending == 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const uint2 wa = smem.st[warp][sl].w[g][2 * ((c >> 1) ^ (g & 7)) + (c & 1)];
            const uint32_t sa = smem.st[warp][sl].s[g][c];
            if constexpr (kTileRows == 16) {
                const uint2 wb = smem.st[warp][sl].w[g + 8][2 * ((c >> 1) ^ ((g + 8) & 7)) + (c & 1)];
                const uint32_t sb = smem.st[warp][sl].s[g + 8][c];
                uint32_t sc_ap, sc_bp;
                e4m3x2_bf16_pairs(sa | (sb << 8), sc_ap, sc_bp);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint4 dwa = e2m1x8_to_bf16x8(half == 0 ? wa.x : wa.y);
                    const uint4 dwb = e2m1x8_to_bf16x8(half == 0 ? wb.x : wb.y);
                    const uint32_t a0_0 = bf16x2_mul(dwa.x, sc_ap);
                    const uint32_t a1_0 = bf16x2_mul(dwb.x, sc_bp);
                    const uint32_t a2_0 = bf16x2_mul(dwa.y, sc_ap);
                    const uint32_t a3_0 = bf16x2_mul(dwb.y, sc_bp);
                    const uint32_t a0_1 = bf16x2_mul(dwa.z, sc_ap);
                    const uint32_t a1_1 = bf16x2_mul(dwb.z, sc_bp);
                    const uint32_t a2_1 = bf16x2_mul(dwa.w, sc_ap);
                    const uint32_t a3_1 = bf16x2_mul(dwb.w, sc_bp);
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const uint4 xv = (half == 0) ? xa[nt][j] : xb[nt][j];
                        mma_bf16_m16n8k16(acc[nt], a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
                        mma_bf16_m16n8k16(acc[nt], a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
                    }
                }
            } else {
                uint32_t sc_ap, sc_unused;
                e4m3x2_bf16_pairs(sa, sc_ap, sc_unused);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint4 dwa = e2m1x8_to_bf16x8(half == 0 ? wa.x : wa.y);
                    const uint32_t a0_0 = bf16x2_mul(dwa.x, sc_ap);
                    const uint32_t a2_0 = bf16x2_mul(dwa.y, sc_ap);
                    const uint32_t a0_1 = bf16x2_mul(dwa.z, sc_ap);
                    const uint32_t a2_1 = bf16x2_mul(dwa.w, sc_ap);
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const uint4 xv = (half == 0) ? xa[nt][j] : xb[nt][j];
                        mma_bf16_m16n8k16(acc[nt], a0_0, 0u, a2_0, 0u, xv.x, xv.y);
                        mma_bf16_m16n8k16(acc[nt], a0_1, 0u, a2_1, 0u, xv.z, xv.w);
                    }
                }
            }
        }
        __syncwarp();
    }

    auto store_out = [&](int tok, int r, float val) {
        const __nv_bfloat16 bv = f32_to_bf16(val);
        if (r < n0) {
            o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
        } else if (r < n0 + n1) {
            o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
        } else if (r < n0 + n1 + n2) {
            o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
        } else if (r < n0 + n1 + n2 + n3) {
            o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
        }
    };

    if constexpr (Warps == 1) {
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const int tok0 = row_base + nt * 8 + 2 * t;
            const int tok1 = tok0 + 1;
            if (tok0 < rows) {
                store_out(tok0, out_ra, acc[nt][0] * sc_a);
                if constexpr (kTileRows == 16) {
                    store_out(tok0, out_rb, acc[nt][2] * sc_b);
                }
            }
            if (tok1 < rows) {
                store_out(tok1, out_ra, acc[nt][1] * sc_a);
                if constexpr (kTileRows == 16) {
                    store_out(tok1, out_rb, acc[nt][3] * sc_b);
                }
            }
        }
    } else {
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            smem.red[warp][lane][nt * kAccRegs + 0] = acc[nt][0];
            smem.red[warp][lane][nt * kAccRegs + 1] = acc[nt][1];
            if constexpr (kTileRows == 16) {
                smem.red[warp][lane][nt * kAccRegs + 2] = acc[nt][2];
                smem.red[warp][lane][nt * kAccRegs + 3] = acc[nt][3];
            }
        }
        __syncthreads();

        if (warp == 0) {
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                float sum0 = smem.red[0][lane][nt * kAccRegs + 0];
                float sum1 = smem.red[0][lane][nt * kAccRegs + 1];
                float sum2 = (kTileRows == 16) ? smem.red[0][lane][nt * kAccRegs + 2] : 0.0f;
                float sum3 = (kTileRows == 16) ? smem.red[0][lane][nt * kAccRegs + 3] : 0.0f;
#pragma unroll
                for (int w = 1; w < Warps; ++w) {
                    sum0 += smem.red[w][lane][nt * kAccRegs + 0];
                    sum1 += smem.red[w][lane][nt * kAccRegs + 1];
                    if constexpr (kTileRows == 16) {
                        sum2 += smem.red[w][lane][nt * kAccRegs + 2];
                        sum3 += smem.red[w][lane][nt * kAccRegs + 3];
                    }
                }
                const int tok0 = row_base + nt * 8 + 2 * t;
                const int tok1 = tok0 + 1;
                if (tok0 < rows) {
                    store_out(tok0, out_ra, sum0 * sc_a);
                    if constexpr (kTileRows == 16) {
                        store_out(tok0, out_rb, sum2 * sc_b);
                    }
                }
                if (tok1 < rows) {
                    store_out(tok1, out_ra, sum1 * sc_a);
                    if constexpr (kTileRows == 16) {
                        store_out(tok1, out_rb, sum3 * sc_b);
                    }
                }
            }
        }
    }
}

// Warp-pair `nt`-split NVFP4 Tensor Core kernel for `rows >= 9` (`kTileRows = 16`, 16 tokens/CTA,
// tiled over `blockIdx.y` for `eval_sequence` & prefill). 100% bit-exact with `rows = 1..=8`.
template <int K, int KWarps, int kSlots>
__device__ __forceinline__ void linear_nvfp4_mma_rows16_split_impl(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ s0, const float* __restrict__ s2_0,
    __nv_bfloat16* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1, const float* __restrict__ s2_1,
    __nv_bfloat16* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ s2, const float* __restrict__ s2_2,
    __nv_bfloat16* __restrict__ o2, int n2,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3, const float* __restrict__ s2_3,
    __nv_bfloat16* __restrict__ o3, int n3,
    const __nv_bfloat16* x, int rows) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e2m1x2_to_scaled_bf16x2;
    using siphon_quant::e4m3x2_scale_pairs;

    constexpr int kStages = K / 256;
    constexpr int kStagesPerWarp = kStages / KWarps;
    const int g_row0 = static_cast<int>(blockIdx.x) * 16;
    const int row_base = static_cast<int>(blockIdx.y) * 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int nt = (warp >= KWarps) ? 1 : 0;
    const int kw = warp - nt * KWarps;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        Nvfp4StageBuf<16> st[KWarps][kSlots];
        float red[2][KWarps][32][4];
    } smem;

    const int total_n = n0 + n1 + n2 + n3;
    auto select_w_row = [&](int r) -> const uint8_t* {
        const int cr = min(r, total_n - 1);
        const uint8_t* wb = w0;
        int lr = cr;
        if (cr >= n0) {
            wb = w1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            wb = w2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            wb = w3;
            lr = cr - (n0 + n1 + n2);
        }
        return wb + static_cast<uint64_t>(lr) * (K / 2);
    };
    auto select_s_row = [&](int r) -> const uint8_t* {
        const int cr = min(r, total_n - 1);
        const uint8_t* sb = s0;
        int lr = cr;
        if (cr >= n0) {
            sb = s1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s3;
            lr = cr - (n0 + n1 + n2);
        }
        return sb + static_cast<uint64_t>(lr) * (K / 16);
    };
    auto load_s2 = [&](int r) -> float {
        const int cr = min(r, total_n - 1);
        const float* sb = s2_0;
        int lr = cr;
        if (cr >= n0) {
            sb = s2_1;
            lr = cr - n0;
        }
        if (cr >= n0 + n1) {
            sb = s2_2;
            lr = cr - (n0 + n1);
        }
        if (cr >= n0 + n1 + n2) {
            sb = s2_3;
            lr = cr - (n0 + n1 + n2);
        }
        return __ldg(sb + lr);
    };

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_w = lane & 7;
    const int r_w = lane >> 3;
    const int row_half_base = nt * 8;
    const uint8_t* w_ptrs[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int r = row_half_base + q * 4 + r_w;
        w_ptrs[q] = select_w_row(g_row0 + r) + c_w * 16;
    }
    const uint8_t* s_ptr = (lane < 8) ? select_s_row(g_row0 + row_half_base + lane) : nullptr;

    auto issue = [&](int si) {
        const int stage = kw + si * KWarps;
        const int sl = si % kSlots;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int r = row_half_base + q * 4 + r_w;
            cp_async16_cg_w(&smem.st[kw][sl].w[r][2 * (c_w ^ (r & 7))], w_ptrs[q] + stage * 128,
                            pol);
        }
        if (lane < 8) {
            cp_async16_cg_w(&smem.st[kw][sl].s[row_half_base + lane][0], s_ptr + stage * 16, pol);
        }
        cp_async_commit();
    };

    constexpr int kPrefetch = (kSlots > 1) ? (kSlots - 1) : 1;
#pragma unroll
    for (int pi = 0; pi < kPrefetch && pi < kStagesPerWarp; ++pi) {
        issue(pi);
    }

    const int out_ra = g_row0 + g;
    const int out_rb = g_row0 + g + 8;
    const float sc_a = (kw == 0) ? load_s2(out_ra) : 0.0f;
    const float sc_b = (kw == 0) ? load_s2(out_rb) : 0.0f;

    if (rows > 0) {
        pdl_wait();
    }
    pdl_trigger();

    const int r_idx = row_base + nt * 8 + g;
    const bool live = r_idx < rows;
    const uint4* xv4 =
        live ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K) : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int si = 0; si < kStagesPerWarp; ++si) {
        if constexpr (kSlots > 1) {
            if (si + kSlots - 1 < kStagesPerWarp) {
                issue(si + kSlots - 1);
            }
        }
        const int stage = kw + si * KWarps;
        const int sl = si % kSlots;
        uint4 xa[4], xb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const int x_off = stage * 32 + 2 * c;
            xa[j] = live ? xv4[x_off] : make_uint4(0u, 0u, 0u, 0u);
            xb[j] = live ? xv4[x_off + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        const int pending = min(kStagesPerWarp - 1 - si, kSlots - 1);
        if (pending >= 2) {
            cp_async_wait<2>();
        } else if (pending == 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        sync_pair_bar<KWarps>(kw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 4 * j + t;
            const uint2 wa = smem.st[kw][sl].w[g][2 * ((c >> 1) ^ (g & 7)) + (c & 1)];
            const uint2 wb = smem.st[kw][sl].w[g + 8][2 * ((c >> 1) ^ ((g + 8) & 7)) + (c & 1)];
            const uint32_t sa = smem.st[kw][sl].s[g][c];
            const uint32_t sb = smem.st[kw][sl].s[g + 8][c];
            uint32_t sc_ap, sc_bp;
            e4m3x2_bf16_pairs(sa | (sb << 8), sc_ap, sc_bp);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint4 dwa = e2m1x8_to_bf16x8(half == 0 ? wa.x : wa.y);
                const uint4 dwb = e2m1x8_to_bf16x8(half == 0 ? wb.x : wb.y);
                const uint4 xv = (half == 0) ? xa[j] : xb[j];
                mma_bf16_m16n8k16(acc, bf16x2_mul(dwa.x, sc_ap), bf16x2_mul(dwb.x, sc_bp),
                                  bf16x2_mul(dwa.y, sc_ap), bf16x2_mul(dwb.y, sc_bp), xv.x, xv.y);
                mma_bf16_m16n8k16(acc, bf16x2_mul(dwa.z, sc_ap), bf16x2_mul(dwb.z, sc_bp),
                                  bf16x2_mul(dwa.w, sc_ap), bf16x2_mul(dwb.w, sc_bp), xv.z, xv.w);
            }
        }
        if constexpr (kStagesPerWarp > 1) {
            if (si + 1 < kStagesPerWarp) {
                sync_pair_bar<KWarps>(kw);
            }
        }
    }

    __syncthreads();
    smem.red[nt][kw][lane][0] = acc[0];
    smem.red[nt][kw][lane][1] = acc[1];
    smem.red[nt][kw][lane][2] = acc[2];
    smem.red[nt][kw][lane][3] = acc[3];
    __syncthreads();

    if (kw == 0) {
        auto store_out = [&](int tok, int r, float val) {
            const __nv_bfloat16 bv = f32_to_bf16(val);
            if (r < n0) {
                o0[static_cast<uint64_t>(tok) * n0 + r] = bv;
            } else if (r < n0 + n1) {
                o1[static_cast<uint64_t>(tok) * n1 + (r - n0)] = bv;
            } else if (r < n0 + n1 + n2) {
                o2[static_cast<uint64_t>(tok) * n2 + (r - n0 - n1)] = bv;
            } else if (r < n0 + n1 + n2 + n3) {
                o3[static_cast<uint64_t>(tok) * n3 + (r - n0 - n1 - n2)] = bv;
            }
        };
        float sum0 = smem.red[nt][0][lane][0];
        float sum1 = smem.red[nt][0][lane][1];
        float sum2 = smem.red[nt][0][lane][2];
        float sum3 = smem.red[nt][0][lane][3];
#pragma unroll
        for (int w = 1; w < KWarps; ++w) {
            sum0 += smem.red[nt][w][lane][0];
            sum1 += smem.red[nt][w][lane][1];
            sum2 += smem.red[nt][w][lane][2];
            sum3 += smem.red[nt][w][lane][3];
        }
        const int tok0 = row_base + nt * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        if (tok0 < rows) {
            store_out(tok0, out_ra, sum0 * sc_a);
            store_out(tok0, out_rb, sum2 * sc_b);
        }
        if (tok1 < rows) {
            store_out(tok1, out_ra, sum1 * sc_a);
            store_out(tok1, out_rb, sum3 * sc_b);
        }
    }
}

template <int kTileRows, int kNT>
__device__ __forceinline__ void hc_down_splitk_nvfp4_rows_impl(
    const uint8_t* __restrict__ down_w, const uint8_t* __restrict__ down_s,
    const __nv_bfloat16* __restrict__ inject_w, const __nv_bfloat16* hn,
    float* __restrict__ partials, int rows, int stride) {
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e2m1x2_to_scaled_bf16x2;
    using siphon_quant::e4m3x2_scale_pairs;

    static_assert(kTileRows == 8 || kTileRows == 16, "kTileRows must be 8 or 16");
    constexpr int kDownTiles = 256 / kTileRows;
    constexpr int kWCopies = kTileRows / 4;
    constexpr int kAccRegs = (kTileRows == 16) ? 4 : 2;
    const int tile = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const bool is_inj = tile >= kDownTiles;
    const int k_base = sp * 1024 + warp * 256;

    __shared__ union {
        Nvfp4StageBuf<kTileRows> nv[4];
        uint4 w_inj[4][4][32];
        float red[4][32][kAccRegs * kNT];
    } smem;

    const uint64_t pol = siphon_ptx::evict_first_policy();
    if (!is_inj) {
        const int base_row = tile * kTileRows;
        const int c_w = lane & 7;
        const int r_w = lane >> 3;
#pragma unroll
        for (int q = 0; q < kWCopies; ++q) {
            const int r = q * 4 + r_w;
            cp_async16_cg_w(&smem.nv[warp].w[r][2 * (c_w ^ (r & 7))],
                            down_w + static_cast<uint64_t>(base_row + r) * 4096 + (k_base >> 1) +
                                c_w * 16,
                            pol);
        }
        if (lane < kTileRows) {
            cp_async16_cg_w(&smem.nv[warp].s[lane][0],
                            down_s + static_cast<uint64_t>(base_row + lane) * 512 + (k_base >> 4),
                            pol);
        }
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = q * 32 + lane;
            const int r = idx >> 5;
            const int c = idx & 31;
            cp_async16_cg_w(&smem.w_inj[warp][r][c ^ (r & 3)],
                            inject_w + static_cast<uint64_t>(r) * 8192 + k_base + c * 8, pol);
        }
    }
    cp_async_commit();
    pdl_wait();
    pdl_trigger();

    const int row_base = static_cast<int>(blockIdx.z) * (kNT * 8);
    const uint4* hn_row[kNT];
    bool live[kNT];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int r_idx = row_base + nt * 8 + g;
        live[nt] = r_idx < rows;
        hn_row[nt] =
            live[nt] ? reinterpret_cast<const uint4*>(hn + static_cast<uint64_t>(r_idx) * 8192 + k_base)
                     : nullptr;
    }
    float acc[kNT][4];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    uint4 xa_pre[kNT][4], xb_pre[kNT][4];
    if constexpr (kTileRows == 16) {
        if (!is_inj) {
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = 4 * j + t;
                    xa_pre[nt][j] = live[nt] ? hn_row[nt][2 * c] : make_uint4(0u, 0u, 0u, 0u);
                    xb_pre[nt][j] = live[nt] ? hn_row[nt][2 * c + 1] : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }

    cp_async_wait<0>();
    __syncwarp();

    if (!is_inj) {
        if constexpr (kTileRows == 16) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 4 * j + t;
                const uint2 wa = smem.nv[warp].w[g][2 * ((c >> 1) ^ (g & 7)) + (c & 1)];
                const uint2 wb = smem.nv[warp].w[g + 8][2 * ((c >> 1) ^ ((g + 8) & 7)) + (c & 1)];
                const uint32_t sa = smem.nv[warp].s[g][c];
                const uint32_t sb = smem.nv[warp].s[g + 8][c];
                uint32_t sc_ap, sc_bp;
                e4m3x2_scale_pairs(sa | (sb << 8), sc_ap, sc_bp);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t waw = (q < 2) ? wa.x : wa.y;
                    const uint32_t wbw = (q < 2) ? wb.x : wb.y;
                    const int sh = (q & 1) * 16;
                    const uint32_t a0 =
                        bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> sh) & 0xffu), sc_ap);
                    const uint32_t a1 =
                        bf16x2_mul(e2m1x2_to_scaled_bf16x2((wbw >> sh) & 0xffu), sc_bp);
                    const uint32_t a2 =
                        bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> (sh + 8)) & 0xffu), sc_ap);
                    const uint32_t a3 =
                        bf16x2_mul(e2m1x2_to_scaled_bf16x2((wbw >> (sh + 8)) & 0xffu), sc_bp);
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const uint32_t x0 = (q == 0) ? xa_pre[nt][j].x
                                            : (q == 1) ? xa_pre[nt][j].z
                                            : (q == 2) ? xb_pre[nt][j].x
                                                       : xb_pre[nt][j].z;
                        const uint32_t x1 = (q == 0) ? xa_pre[nt][j].y
                                            : (q == 1) ? xa_pre[nt][j].w
                                            : (q == 2) ? xb_pre[nt][j].y
                                                       : xb_pre[nt][j].w;
                        mma_bf16_m16n8k16(acc[nt], a0, a1, a2, a3, x0, x1);
                    }
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 4 * j + t;
                const uint2 wa = smem.nv[warp].w[g][2 * ((c >> 1) ^ (g & 7)) + (c & 1)];
                const uint32_t sa = smem.nv[warp].s[g][c];
                uint32_t sc_ap, sc_unused;
                e4m3x2_scale_pairs(sa, sc_ap, sc_unused);
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    const uint4 xa = live[nt] ? hn_row[nt][2 * c] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 xb = live[nt] ? hn_row[nt][2 * c + 1] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t waw = (q < 2) ? wa.x : wa.y;
                        const int sh = (q & 1) * 16;
                        const uint32_t a0 =
                            bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> sh) & 0xffu), sc_ap);
                        const uint32_t a2 =
                            bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> (sh + 8)) & 0xffu), sc_ap);
                        const uint32_t x0 =
                            (q == 0) ? xa.x : (q == 1) ? xa.z : (q == 2) ? xb.x : xb.z;
                        const uint32_t x1 =
                            (q == 0) ? xa.y : (q == 1) ? xa.w : (q == 2) ? xb.y : xb.w;
                        mma_bf16_m16n8k16(acc[nt], a0, 0u, a2, 0u, x0, x1);
                    }
                }
            }
        }
    } else {
        const int row_a = (g < 4) ? g : 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = 4 * j + t;
            const uint4 a = smem.w_inj[warp][row_a][c ^ (row_a & 3)];
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                const uint4 xv = live[nt] ? hn_row[nt][c] : make_uint4(0u, 0u, 0u, 0u);
                mma_bf16_m16n8k16(acc[nt], a.x, a.x, a.y, a.y, xv.x, xv.y);
                mma_bf16_m16n8k16(acc[nt], a.z, a.z, a.w, a.w, xv.z, xv.w);
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        smem.red[warp][lane][nt * kAccRegs + 0] = acc[nt][0];
        smem.red[warp][lane][nt * kAccRegs + 1] = acc[nt][1];
        if constexpr (kTileRows == 16) {
            smem.red[warp][lane][nt * kAccRegs + 2] = acc[nt][2];
            smem.red[warp][lane][nt * kAccRegs + 3] = acc[nt][3];
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const float s0 = smem.red[0][lane][nt * kAccRegs + 0] + smem.red[1][lane][nt * kAccRegs + 0] +
                             smem.red[2][lane][nt * kAccRegs + 0] + smem.red[3][lane][nt * kAccRegs + 0];
            const float s1 = smem.red[0][lane][nt * kAccRegs + 1] + smem.red[1][lane][nt * kAccRegs + 1] +
                             smem.red[2][lane][nt * kAccRegs + 1] + smem.red[3][lane][nt * kAccRegs + 1];
            const int tok0 = row_base + nt * 8 + 2 * t;
            const int tok1 = tok0 + 1;
            if (!is_inj) {
                const int base_row = tile * kTileRows;
                if (tok0 < rows) {
                    partials[(static_cast<uint64_t>(tok0) * stride + base_row + g) * 8 + sp] = s0;
                }
                if (tok1 < rows) {
                    partials[(static_cast<uint64_t>(tok1) * stride + base_row + g) * 8 + sp] = s1;
                }
                if constexpr (kTileRows == 16) {
                    const float s2 =
                        smem.red[0][lane][nt * kAccRegs + 2] + smem.red[1][lane][nt * kAccRegs + 2] +
                        smem.red[2][lane][nt * kAccRegs + 2] + smem.red[3][lane][nt * kAccRegs + 2];
                    const float s3 =
                        smem.red[0][lane][nt * kAccRegs + 3] + smem.red[1][lane][nt * kAccRegs + 3] +
                        smem.red[2][lane][nt * kAccRegs + 3] + smem.red[3][lane][nt * kAccRegs + 3];
                    if (tok0 < rows) {
                        partials[(static_cast<uint64_t>(tok0) * stride + base_row + g + 8) * 8 + sp] = s2;
                    }
                    if (tok1 < rows) {
                        partials[(static_cast<uint64_t>(tok1) * stride + base_row + g + 8) * 8 + sp] = s3;
                    }
                }
            } else if (g < 4) {
                if (tok0 < rows) {
                    partials[(static_cast<uint64_t>(tok0) * stride + 256 + g) * 8 + sp] = s0;
                }
                if (tok1 < rows) {
                    partials[(static_cast<uint64_t>(tok1) * stride + 256 + g) * 8 + sp] = s1;
                }
            }
        }
    }
}

template <int kNT>
__device__ __forceinline__ void hc_up_mix_nvfp4_rows_impl(
    const uint8_t* __restrict__ up_w, const uint8_t* __restrict__ up_s,
    const float* __restrict__ up_s2, const float* __restrict__ down_s2, const float* down_partials,
    const __nv_bfloat16* pre_down, const __nv_bfloat16* hyper_normed,
    __nv_bfloat16* __restrict__ mixed, float* __restrict__ inj_w_out, int rows, int stride) {
    using siphon_ptx::cp_async16_cg;
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e2m1x2_to_scaled_bf16x2;
    using siphon_quant::e4m3x2_scale_pairs;

    constexpr int kMaxRows = kNT * 8;
    const int d0 = static_cast<int>(blockIdx.x) * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int s = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        Nvfp4StageBuf<8> up[4];      // 4,608 B
        float mix[4][kMaxRows][9];   // 1.15 KiB
    } smem;
    __shared__ __align__(16) __nv_bfloat16 s_down[kMaxRows][256];
    __shared__ __align__(16) __nv_bfloat16 s_hn[4][kMaxRows][8];

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_w = lane & 7;
    const int r_w = lane >> 3;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int r = q * 4 + r_w;
        cp_async16_cg_w(&smem.up[s].w[r][2 * (c_w ^ (r & 7))],
                        up_w + (static_cast<uint64_t>(s) * 2048 + d0 + r) * 128 + c_w * 16, pol);
    }
    if (lane < 8) {
        cp_async16_cg_w(&smem.up[s].s[lane][0],
                        up_s + (static_cast<uint64_t>(s) * 2048 + d0 + lane) * 16, pol);
    }
    cp_async_commit();
    const float ds0 = (pre_down == nullptr) ? __ldg(down_s2 + tid) : 0.0f;
    const float ds1 = (pre_down == nullptr) ? __ldg(down_s2 + tid + 128) : 0.0f;
    const float sc_a = __ldg(up_s2 + s * 2048 + d0 + g);

    pdl_wait();
    pdl_trigger();

    const uint64_t s_off = static_cast<uint64_t>(s) * 2048 + d0;
    if (lane < rows) {
        cp_async16_cg(&s_hn[s][lane][0],
                      hyper_normed + static_cast<uint64_t>(lane) * 8192 + s_off);
    }
    cp_async_commit();

    if (pre_down != nullptr) {
        const uint4* pd4 = reinterpret_cast<const uint4*>(pre_down);
        uint4* sd4 = reinterpret_cast<uint4*>(&s_down[0][0]);
        const int total_u4 = rows * 32;
        for (int i = tid; i < total_u4; i += 128) {
            sd4[i] = pd4[i];
        }
    } else {
        const float4* dp4 = reinterpret_cast<const float4*>(down_partials);
        for (int r = 0; r < rows; ++r) {
            const uint64_t row_base = static_cast<uint64_t>(r) * stride * 2;
            const float4 a0 = dp4[row_base + tid * 2];
            const float4 b0 = dp4[row_base + tid * 2 + 1];
            const float sum0 = (a0.x + a0.y) + (a0.z + a0.w) + (b0.x + b0.y) + (b0.z + b0.w);
            const float v0 = bf16_to_f32(f32_to_bf16(sum0 * ds0));
            s_down[r][tid] = f32_to_bf16(siluf(v0 * 0.25f));

            const float4 a1 = dp4[row_base + (tid + 128) * 2];
            const float4 b1 = dp4[row_base + (tid + 128) * 2 + 1];
            const float sum1 = (a1.x + a1.y) + (a1.z + a1.w) + (b1.x + b1.y) + (b1.z + b1.w);
            const float v1 = bf16_to_f32(f32_to_bf16(sum1 * ds1));
            s_down[r][tid + 128] = f32_to_bf16(siluf(v1 * 0.25f));
        }
        if (blockIdx.x == 0 && inj_w_out != nullptr && tid < rows * 4) {
            const int r = tid >> 2;
            const int st = tid & 3;
            const uint64_t off = (static_cast<uint64_t>(r) * stride + 256 + st) * 2;
            const float4 a = dp4[off];
            const float4 b = dp4[off + 1];
            const float sum = (a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w);
            const float v = bf16_to_f32(f32_to_bf16(sum));
            inj_w_out[r * 4 + st] = 2.0f * sigmoidf_fast(v * 0.25f);
        }
    }

    cp_async_wait<1>();
    __syncthreads();

    const uint4* sd_row[kNT];
    bool live[kNT];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int r_idx = nt * 8 + g;
        live[nt] = r_idx < rows;
        sd_row[nt] = live[nt] ? reinterpret_cast<const uint4*>(&s_down[r_idx][0]) : nullptr;
    }
    float acc[kNT][4];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = 4 * j + t;
        const uint2 wa = smem.up[s].w[g][2 * ((c >> 1) ^ (g & 7)) + (c & 1)];
        const uint32_t sa = smem.up[s].s[g][c];
        uint32_t sc_ap, sc_unused;
        e4m3x2_scale_pairs(sa, sc_ap, sc_unused);
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const uint4 xa = live[nt] ? sd_row[nt][2 * c] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xb = live[nt] ? sd_row[nt][2 * c + 1] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t waw = (q < 2) ? wa.x : wa.y;
                const int sh = (q & 1) * 16;
                const uint32_t a0 =
                    bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> sh) & 0xffu), sc_ap);
                const uint32_t a2 =
                    bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> (sh + 8)) & 0xffu), sc_ap);
                const uint32_t x0 = (q == 0) ? xa.x : (q == 1) ? xa.z : (q == 2) ? xb.x : xb.z;
                const uint32_t x1 = (q == 0) ? xa.y : (q == 1) ? xa.w : (q == 2) ? xb.y : xb.w;
                mma_bf16_m16n8k16(acc[nt], a0, 0u, a2, 0u, x0, x1);
            }
        }
    }

    cp_async_wait<0>();
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int tok0 = nt * 8 + 2 * t;
        const int tok1 = tok0 + 1;
        if (tok0 < rows) {
            const float u0 = bf16_to_f32(f32_to_bf16(acc[nt][0] * sc_a));
            smem.mix[s][tok0][g] = sigmoidf_fast(u0) * bf16_to_f32(s_hn[s][tok0][g]);
        }
        if (tok1 < rows) {
            const float u1 = bf16_to_f32(f32_to_bf16(acc[nt][1] * sc_a));
            smem.mix[s][tok1][g] = sigmoidf_fast(u1) * bf16_to_f32(s_hn[s][tok1][g]);
        }
    }
    __syncthreads();

    const int r = tid >> 3;
    const int ld = tid & 7;
    if (r < rows) {
        const float avg =
            (smem.mix[0][r][ld] + smem.mix[1][r][ld] + smem.mix[2][r][ld] + smem.mix[3][r][ld]) *
            0.25f;
        mixed[static_cast<uint64_t>(r) * 2048 + d0 + ld] = f32_to_bf16(avg);
    }
}

__device__ __forceinline__ void hc_up_mix_nvfp4_rows16_split_impl(
    const uint8_t* __restrict__ up_w, const uint8_t* __restrict__ up_s,
    const float* __restrict__ up_s2, const __nv_bfloat16* pre_down,
    const __nv_bfloat16* hyper_normed, __nv_bfloat16* __restrict__ mixed, int rows) {
    using siphon_ptx::cp_async16_cg;
    using siphon_ptx::cp_async_commit;
    using siphon_ptx::cp_async_wait;
    using siphon_ptx::mma_bf16_m16n8k16;
    using siphon_quant::bf16x2_mul;
    using siphon_quant::e2m1x2_to_scaled_bf16x2;
    using siphon_quant::e4m3x2_scale_pairs;

    const int d0 = static_cast<int>(blockIdx.x) * 16;
    const int row_base = static_cast<int>(blockIdx.y) * 16;
    const int tile_rows = min(16, rows - row_base);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int nt = warp >> 2;
    const int s = warp & 3;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ union {
        Nvfp4StageBuf<16> up[4];   // 9,216 B
        float mix[4][16][17];
    } smem;
    __shared__ __align__(16) __nv_bfloat16 s_down[16][256];
    __shared__ __align__(16) __nv_bfloat16 s_hn[4][16][16];

    const uint64_t pol = siphon_ptx::evict_first_policy();
    const int c_w = lane & 7;
    const int r_w = lane >> 3;
    const int row_half_base = nt * 8;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int r = row_half_base + q * 4 + r_w;
        cp_async16_cg_w(&smem.up[s].w[r][2 * (c_w ^ (r & 7))],
                        up_w + (static_cast<uint64_t>(s) * 2048 + d0 + r) * 128 + c_w * 16, pol);
    }
    if (lane < 8) {
        cp_async16_cg_w(&smem.up[s].s[row_half_base + lane][0],
                        up_s + (static_cast<uint64_t>(s) * 2048 + d0 + row_half_base + lane) * 16,
                        pol);
    }
    cp_async_commit();
    const float sc_a = __ldg(up_s2 + s * 2048 + d0 + g);
    const float sc_b = __ldg(up_s2 + s * 2048 + d0 + g + 8);

    pdl_wait();
    pdl_trigger();

    const uint64_t s_off = static_cast<uint64_t>(s) * 2048 + d0 + nt * 8;
    if (lane < tile_rows) {
        cp_async16_cg(&s_hn[s][lane][nt * 8],
                      hyper_normed + static_cast<uint64_t>(row_base + lane) * 8192 + s_off);
    }
    cp_async_commit();

    const uint4* pd4 = reinterpret_cast<const uint4*>(pre_down + static_cast<uint64_t>(row_base) * 256);
    uint4* sd4 = reinterpret_cast<uint4*>(&s_down[0][0]);
    const int total_u4 = tile_rows * 32;
    for (int i = tid; i < total_u4; i += 256) {
        sd4[i] = pd4[i];
    }

    cp_async_wait<1>();
    __syncthreads();

    const int r_idx = nt * 8 + g;
    const bool live = r_idx < tile_rows;
    const uint4* sd_row = live ? reinterpret_cast<const uint4*>(&s_down[r_idx][0]) : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = 4 * j + t;
        const uint2 wa = smem.up[s].w[g][2 * ((c >> 1) ^ (g & 7)) + (c & 1)];
        const uint2 wb = smem.up[s].w[g + 8][2 * ((c >> 1) ^ ((g + 8) & 7)) + (c & 1)];
        const uint32_t sa = smem.up[s].s[g][c];
        const uint32_t sb = smem.up[s].s[g + 8][c];
        uint32_t sc_ap, sc_bp;
        e4m3x2_scale_pairs(sa | (sb << 8), sc_ap, sc_bp);
        const uint4 xa = live ? sd_row[2 * c] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 xb = live ? sd_row[2 * c + 1] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t waw = (q < 2) ? wa.x : wa.y;
            const uint32_t wbw = (q < 2) ? wb.x : wb.y;
            const int sh = (q & 1) * 16;
            const uint32_t a0 = bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> sh) & 0xffu), sc_ap);
            const uint32_t a1 = bf16x2_mul(e2m1x2_to_scaled_bf16x2((wbw >> sh) & 0xffu), sc_bp);
            const uint32_t a2 =
                bf16x2_mul(e2m1x2_to_scaled_bf16x2((waw >> (sh + 8)) & 0xffu), sc_ap);
            const uint32_t a3 =
                bf16x2_mul(e2m1x2_to_scaled_bf16x2((wbw >> (sh + 8)) & 0xffu), sc_bp);
            const uint32_t x0 = (q == 0) ? xa.x : (q == 1) ? xa.z : (q == 2) ? xb.x : xb.z;
            const uint32_t x1 = (q == 0) ? xa.y : (q == 1) ? xa.w : (q == 2) ? xb.y : xb.w;
            mma_bf16_m16n8k16(acc, a0, a1, a2, a3, x0, x1);
        }
    }

    cp_async_wait<0>();
    __syncthreads();

    const int tok0 = nt * 8 + 2 * t;
    const int tok1 = tok0 + 1;
    if (tok0 < tile_rows) {
        const float u0a = bf16_to_f32(f32_to_bf16(acc[0] * sc_a));
        const float u0b = bf16_to_f32(f32_to_bf16(acc[2] * sc_b));
        smem.mix[s][tok0][g] = sigmoidf_fast(u0a) * bf16_to_f32(s_hn[s][tok0][g]);
        smem.mix[s][tok0][g + 8] = sigmoidf_fast(u0b) * bf16_to_f32(s_hn[s][tok0][g + 8]);
    }
    if (tok1 < tile_rows) {
        const float u1a = bf16_to_f32(f32_to_bf16(acc[1] * sc_a));
        const float u1b = bf16_to_f32(f32_to_bf16(acc[3] * sc_b));
        smem.mix[s][tok1][g] = sigmoidf_fast(u1a) * bf16_to_f32(s_hn[s][tok1][g]);
        smem.mix[s][tok1][g + 8] = sigmoidf_fast(u1b) * bf16_to_f32(s_hn[s][tok1][g + 8]);
    }
    __syncthreads();

    const int r = tid >> 4;
    const int ld = tid & 15;
    if (r < tile_rows) {
        const float avg =
            (smem.mix[0][r][ld] + smem.mix[1][r][ld] + smem.mix[2][r][ld] + smem.mix[3][r][ld]) *
            0.25f;
        mixed[static_cast<uint64_t>(row_base + r) * 2048 + d0 + ld] = f32_to_bf16(avg);
    }
}
















// ============================================================================
// FP16 / BF16 Gated DeltaNet Recurrent State Kernels
// ============================================================================
// Halves GDN recurrent state VRAM (60 -> 30 MiB/stream) and DRAM traffic (1.92 -> 0.96 GB/step at
// B=16) while performing the exact FP32 DeltaNet recurrence in registers. Multi-token loops round
// state through FP16/BF16 after each step so B=1, MTP verify, B=2..16 batch, and eval_sequence
// remain 100% bit-exact with one another.


}  // namespace siphon_qwen4_moe
