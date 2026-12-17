// Canonical Qwen 4 vision encoder device helpers for Laminar CUDA lowering.
// Lazily emitted once per translation unit when any kernel references `siphon_qwen4_vision::`.

namespace siphon_qwen4_vision {


constexpr int kDim = 1152;
constexpr int kHeads = 16;
constexpr int kHeadDim = 72;
constexpr int kHeadDimPad = 80;
constexpr int kTableSide = 48;
constexpr int kRowThreads = 288;  // 9 warps, 4 cols/thread -> 288 * 4 = 1152 exact.
constexpr int kPerThread = kDim / kRowThreads;
static_assert(kPerThread == 4);
static_assert(kRowThreads == kHeads * 18);

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 rb(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ void load4(const __nv_bfloat16* p, float (&v)[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    v[0] = __low2float(a);
    v[1] = __high2float(a);
    v[2] = __low2float(b);
    v[3] = __high2float(b);
}

__device__ __forceinline__ void store4(__nv_bfloat16* p, const float (&v)[4]) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 b = __floats2bfloat162_rn(v[2], v[3]);
    uint2 raw;
    raw.x = *reinterpret_cast<uint32_t*>(&a);
    raw.y = *reinterpret_cast<uint32_t*>(&b);
    *reinterpret_cast<uint2*>(p) = raw;
}

// Row and column of patch `p` in a `grid_h x grid_w` grid stored in 2x2 spatial-merge order.
__device__ __forceinline__ void patch_cell(int p, int grid_h, int grid_w, int& row, int& col) {
    const int within = p % (grid_h * grid_w);
    const int blocks_w = grid_w / 2;
    const int block = within / 4;
    row = (block / blocks_w) * 2 + (within / 2) % 2;
    col = (block % blocks_w) * 2 + within % 2;
}

// Block-wide sum across kRowThreads (9 warps = 288 threads).
__device__ __forceinline__ float block_sum(float v, float* shared) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = v;
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < kRowThreads / 32; ++w) total += shared[w];
    return total;
}

__device__ __forceinline__ void layer_norm(float (&v)[4], const __nv_bfloat16* w,
                                           const __nv_bfloat16* b, int col, float eps,
                                           float* shared) {
    const float mean = block_sum(v[0] + v[1] + v[2] + v[3], shared) / float(kDim);
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float d = v[i] - mean;
        sq += d * d;
    }
    const float rstd = rsqrtf(block_sum(sq, shared) / float(kDim) + eps);
    float wv[4], bv[4];
    load4(w + col, wv);
    load4(b + col, bv);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = (v[i] - mean) * rstd * wv[i] + bv[i];
}


namespace q4attn {

constexpr int kQRows = 64;
constexpr int kKeys = 64;
constexpr int kThreads = 128;
constexpr int kKChunks = kHeadDimPad / 8;  // 10 chunks of 8 BF16s (16 bytes each).
constexpr int kSmemStride = 88;            // 176 bytes/row: 16B-aligned, minimizes bank conflicts.
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src),
                 "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t (&r)[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr));
}

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                    uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

// Copies a `64 x 80` tile (640 chunks of 16 bytes) for `head` into SMEM `dst` (stride 88).
// 128 threads * 5 chunks = 640 exact!
__device__ __forceinline__ void load_tile_single(const __nv_bfloat16* src_head, int tile_start,
                                                 int seq_len, __nv_bfloat16* dst) {
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int idx = i * kThreads + threadIdx.x;  // 0..639
        const int row = idx / kKChunks;              // 0..63
        const int chunk = idx % kKChunks;            // 0..9
        const int g_row = tile_start + row;
        const bool valid = g_row < seq_len;
        const __nv_bfloat16* g_ptr =
            src_head + size_t(valid ? g_row : 0) * kHeadDimPad + chunk * 8;
        cp_async16(smem_addr(dst + row * kSmemStride + chunk * 8), g_ptr, valid);
    }
}

}  // namespace q4attn

}  // namespace siphon_qwen4_vision
