// Canonical Qwen 4 Hyper-Connection & PLE device helpers for Laminar CUDA lowering.
// Lazily emitted once per translation unit when any kernel references `siphon_qwen4_hc::`.

namespace siphon_qwen4_hc {

using namespace siphon_qwen4;

template <int R>
__device__ __forceinline__ void tiny_gemv_bf16_rows_impl(
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out, int n, int k) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= n) return;

    __shared__ float s_part[R][8];
    const int k_vec8 = k >> 3;
    const uint4* w_v4 = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row) * k);
    const uint4* x_v4 = reinterpret_cast<const uint4*>(x);

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int i = tid; i < k_vec8; i += blockDim.x) {
        const uint4 wq = w_v4[i];
        const float w0 = bf16_lo(wq.x), w1 = bf16_hi(wq.x);
        const float w2 = bf16_lo(wq.y), w3 = bf16_hi(wq.y);
        const float w4 = bf16_lo(wq.z), w5 = bf16_hi(wq.z);
        const float w6 = bf16_lo(wq.w), w7 = bf16_hi(wq.w);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 xq = __ldg(&x_v4[r * k_vec8 + i]);
            float a = acc[r];
            a = fmaf(bf16_lo(xq.x), w0, a);
            a = fmaf(bf16_hi(xq.x), w1, a);
            a = fmaf(bf16_lo(xq.y), w2, a);
            a = fmaf(bf16_hi(xq.y), w3, a);
            a = fmaf(bf16_lo(xq.z), w4, a);
            a = fmaf(bf16_hi(xq.z), w5, a);
            a = fmaf(bf16_lo(xq.w), w6, a);
            a = fmaf(bf16_hi(xq.w), w7, a);
            acc[r] = a;
        }
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float ws = warp_sum(acc[r]);
        if (lane == 0) s_part[r][warp] = ws;
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float tot = lane < 8 ? s_part[r][lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) {
                out[static_cast<uint64_t>(r) * n + row] = f32_to_bf16(tot);
            }
        }
    }
}
template <int kByte>
__device__ __forceinline__ void mma_mxfp8_m16n8k32_f32(float (&c)[4], const uint32_t (&a)[4],
                                                       uint32_t b0, uint32_t b1,
                                                       uint32_t scale_a) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3."
        "e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, "
        "{%13}, {%12,%12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(scale_a),
          "h"(uint16_t(kByte)), "h"(uint16_t(0)), "r"(0x7f7f7f7fu));
}
template <int R>
__device__ __forceinline__ void hc_down_fp8_rows_impl(
    const uint8_t* __restrict__ down_q, const float* __restrict__ down_s,
    const __nv_bfloat16* __restrict__ inject_w, const __nv_bfloat16* hn,
    __nv_bfloat16* __restrict__ down_out, float* __restrict__ inj_w_out, int lr, int hc_count,
    int hc_h, float (&s_red)[8][8]) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool is_inj = row >= lr;
    if (is_inj && (inject_w == nullptr || (row - lr) >= hc_count)) {
        pdl_wait();
        pdl_trigger();
        return;
    }

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    const int k_vec8 = hc_h >> 3;
    const uint4* hn_v4 = reinterpret_cast<const uint4*>(hn);

    if (is_inj) {
        const uint4* w_v4 =
            reinterpret_cast<const uint4*>(inject_w + static_cast<uint64_t>(row - lr) * hc_h);
        if (hc_h == 8192) {
            // Preload all 4 BF16 weight chunks (read-only) before `pdl_wait()`.
            const uint4 wv0 = load_weight_u4(w_v4 + tid);
            const uint4 wv1 = load_weight_u4(w_v4 + tid + 256);
            const uint4 wv2 = load_weight_u4(w_v4 + tid + 512);
            const uint4 wv3 = load_weight_u4(w_v4 + tid + 768);
            pdl_wait();
            pdl_trigger();
            const uint4 wvs[4] = {wv0, wv1, wv2, wv3};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = tid + j * 256;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint4 xv = hn_v4[static_cast<uint64_t>(r) * k_vec8 + v];
                    acc[r] = dot8_bf16_u4(xv, wvs[j], acc[r]);
                }
            }
        } else {
            pdl_wait();
            pdl_trigger();
            for (int v = tid; v < k_vec8; v += 256) {
                const uint4 wv = load_weight_u4(w_v4 + v);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint4 xv = hn_v4[static_cast<uint64_t>(r) * k_vec8 + v];
                    acc[r] = dot8_bf16_u4(xv, wv, acc[r]);
                }
            }
        }
    } else {
        const int k_vec16 = hc_h >> 4;
        const uint4* w_v4 =
            reinterpret_cast<const uint4*>(down_q + static_cast<uint64_t>(row) * hc_h);
        const float row_scale = __ldg(down_s + row);
        auto accum_chunk = [&](const uint4 wv, int v) {
            const float2 w00 = e4m3x2_to_float2(wv.x & 0xffffu);
            const float2 w01 = e4m3x2_to_float2(wv.x >> 16);
            const float2 w10 = e4m3x2_to_float2(wv.y & 0xffffu);
            const float2 w11 = e4m3x2_to_float2(wv.y >> 16);
            const float2 w20 = e4m3x2_to_float2(wv.z & 0xffffu);
            const float2 w21 = e4m3x2_to_float2(wv.z >> 16);
            const float2 w30 = e4m3x2_to_float2(wv.w & 0xffffu);
            const float2 w31 = e4m3x2_to_float2(wv.w >> 16);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint64_t xoff = static_cast<uint64_t>(r) * k_vec8 + static_cast<uint64_t>(v) * 2;
                const uint4 xa = hn_v4[xoff];
                const uint4 xb = hn_v4[xoff + 1];
                float a = acc[r];
                a = fmaf(bf16_lo(xa.x), w00.x, a);
                a = fmaf(bf16_hi(xa.x), w00.y, a);
                a = fmaf(bf16_lo(xa.y), w01.x, a);
                a = fmaf(bf16_hi(xa.y), w01.y, a);
                a = fmaf(bf16_lo(xa.z), w10.x, a);
                a = fmaf(bf16_hi(xa.z), w10.y, a);
                a = fmaf(bf16_lo(xa.w), w11.x, a);
                a = fmaf(bf16_hi(xa.w), w11.y, a);
                a = fmaf(bf16_lo(xb.x), w20.x, a);
                a = fmaf(bf16_hi(xb.x), w20.y, a);
                a = fmaf(bf16_lo(xb.y), w21.x, a);
                a = fmaf(bf16_hi(xb.y), w21.y, a);
                a = fmaf(bf16_lo(xb.z), w30.x, a);
                a = fmaf(bf16_hi(xb.z), w30.y, a);
                a = fmaf(bf16_lo(xb.w), w31.x, a);
                a = fmaf(bf16_hi(xb.w), w31.y, a);
                acc[r] = a;
            }
        };
        if (hc_h == 8192) {
            // Preload both FP8 weight chunks (read-only) before `pdl_wait()`.
            const uint4 wv0 = load_weight_u4(w_v4 + tid);
            const uint4 wv1 = load_weight_u4(w_v4 + tid + 256);
            pdl_wait();
            pdl_trigger();
            accum_chunk(wv0, tid);
            accum_chunk(wv1, tid + 256);
        } else {
            pdl_wait();
            pdl_trigger();
            for (int v = tid; v < k_vec16; v += 256) {
                accum_chunk(load_weight_u4(w_v4 + v), v);
            }
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float ws = warp_sum(acc[r]);
            if (lane == 0) s_red[r][warp] = ws;
        }
        __syncthreads();

        if (warp == 0 && lane < R) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[lane][w];
            const float inv_hc = 1.0f / static_cast<float>(hc_count);
            const float v = bf16_to_f32(f32_to_bf16(sum * row_scale));
            down_out[lane * lr + row] = f32_to_bf16(siluf(v * inv_hc));
        }
        return;
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float ws = warp_sum(acc[r]);
        if (lane == 0) s_red[r][warp] = ws;
    }
    __syncthreads();

    if (warp == 0 && lane < R) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_red[lane][w];
        const float inv_hc = 1.0f / static_cast<float>(hc_count);
        const float v = bf16_to_f32(f32_to_bf16(sum));
        inj_w_out[lane * hc_count + (row - lr)] = 2.0f * sigmoidf_fast(v * inv_hc);
    }
}


}  // namespace siphon_qwen4_hc
