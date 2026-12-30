#include <metal_stdlib>
using namespace metal;

// Inclusive tree scan. Each step has disjoint source and destination lanes.
// Zero padding keeps the last group converged and lane 255 holds its sum.
kernel void scan_groups(device Count *values [[buffer(0)]],
                        device Count *sums [[buffer(1)]],
                        constant uint &n [[buffer(2)]],
                        uint i [[thread_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
    threadgroup Count t[256];
    t[lane] = i < n ? values[i] : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 1; stride < 256; stride *= 2) {
        uint end = (2 * lane + 2) * stride - 1;
        if (end < 256) t[end] += t[end - stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint stride = 64; stride > 0; stride /= 2) {
        uint end = (2 * lane + 3) * stride - 1;
        if (end < 256) t[end] += t[end - stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 255) sums[i / 256] = t[lane];
    if (i < n) values[i] = t[lane];
}

kernel void add_carries(device Count *values [[buffer(0)]],
                        device const Count *sums [[buffer(1)]],
                        constant uint &n [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    if (i < n && i >= 256) values[i] += sums[i / 256 - 1];
}

// Binary flags imply a strictly increasing exclusive offset at each write.
kernel void scatter_selected(device const Element *src [[buffer(0)]],
                             device const Count *prefix [[buffer(1)]],
                             device Element *dst [[buffer(2)]],
                             constant uint2 &bounds [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= bounds.x) return;
    Count offset = i == 0 ? 0 : prefix[i - 1];
    if (prefix[i] > offset && offset < bounds.y) dst[offset] = src[i];
}
