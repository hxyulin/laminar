#!/usr/bin/env python3
"""Benchmark Laminar Metal kernels against Apple MPSMatrixMultiplication on Apple Silicon."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

LAM_METAL_SUITE = """
kernel lam_gemm_f16 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = f16, act = f16, out = f16);
    schedule {
        threads: 128, tile: (64, 64, 32),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cached_ca, stages: 1, preload: 0,
        reduce: warp, mma: metal_simdgroup_8x8,
    }
}

kernel lam_gemm_bf16 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = bf16, act = bf16, out = bf16);
    schedule {
        threads: 128, tile: (64, 64, 32),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cached_ca, stages: 1, preload: 0,
        reduce: warp, mma: metal_simdgroup_8x8,
    }
}

kernel lam_gemm_w4g32 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = int4_g32, act = f16, out = f16);
    schedule {
        threads: 128, tile: (64, 64, 32),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cached_ca, stages: 1, preload: 0,
        reduce: warp, mma: metal_simdgroup_8x8,
    }
}

kernel lam_gemm_nvfp4 {
    op tiled_gemm(m = 4096, n = 4096, k = 4096, weight = nvfp4, act = f16, out = f16);
    schedule {
        threads: 128, tile: (64, 64, 32),
        split_k: 1, vec_bytes: 16, unroll: 2,
        load: cached_ca, stages: 1, preload: 0,
        reduce: warp, mma: metal_simdgroup_8x8,
    }
}

kernel lam_gemv_f16 {
    op quant_gemv(m = 4096, k = 4096, weight = f16, act = f16, out = f16);
    schedule {
        threads: 128, rows_per_warp: 2, tile: (8, 1, 64),
        split_k: 1, vec_bytes: 16, unroll: 4,
        load: cached_ca, stages: 1, preload: 0,
        reduce: warp, mma: none,
    }
}

kernel lam_gemv_q4g32 {
    op quant_gemv(m = 4096, k = 4096, weight = int4_g32, act = f16, out = f16);
    schedule {
        threads: 128, rows_per_warp: 2, tile: (8, 1, 128),
        split_k: 1, vec_bytes: 16, unroll: 4,
        load: cached_ca, stages: 1, preload: 0,
        reduce: warp, mma: none,
    }
}

kernel lam_gemv_nvfp4 {
    op quant_gemv(m = 4096, k = 4096, weight = nvfp4, act = f16, out = f16);
    schedule {
        threads: 128, rows_per_warp: 2, tile: (8, 1, 128),
        split_k: 1, vec_bytes: 16, unroll: 4,
        load: cached_ca, stages: 1, preload: 0,
        reduce: warp, mma: none,
    }
}
"""

RUNNER_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

struct GemmParams { uint32_t M, N, K; };
struct GemvParams { uint32_t M, K; };

static id<MTLComputePipelineState> load_pso(id<MTLDevice> dev, NSString* path, NSString* fn) {
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
    if (!src) { fprintf(stderr, "Failed to read %s: %s\n", path.UTF8String, err.localizedDescription.UTF8String); exit(1); }
    MTLCompileOptions* opts = [MTLCompileOptions new];
#ifdef MTLLanguageVersion4_0
    if (@available(macOS 26.0, *)) {
        opts.languageVersion = MTLLanguageVersion4_0;
    }
#endif
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) { fprintf(stderr, "Metal compile failed (%s): %s\n", path.UTF8String, err.localizedDescription.UTF8String); exit(1); }
    id<MTLFunction> f = [lib newFunctionWithName:fn];
    if (!f) { fprintf(stderr, "Missing fn %s\n", fn.UTF8String); exit(1); }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&err];
    if (!pso) { fprintf(stderr, "PSO error %s: %s\n", fn.UTF8String, err.localizedDescription.UTF8String); exit(1); }
    return pso;
}

template <typename Fn>
static double bench_ms(id<MTLCommandQueue> q, Fn&& encode, int warmup = 4, int iters = 15) {
    for (int i = 0; i < warmup; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            encode(cb);
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    std::vector<double> times(iters);
    for (int i = 0; i < iters; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            encode(cb);
            [cb commit];
            [cb waitUntilCompleted];
            double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            times[i] = dt;
        }
    }
    std::sort(times.begin(), times.end());
    return times[iters / 2];
}

int main(int argc, char** argv) {
    @autoreleasepool {
        NSString* kdir = (argc > 1) ? [NSString stringWithUTF8String:argv[1]] : @"kernels";
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        printf("=== GPU: %s | UnifiedMem=%.1f GB | MaxWorkingSet=%.1f GB ===\n",
               dev.name.UTF8String,
               [NSProcessInfo processInfo].physicalMemory / (1024.0 * 1024.0 * 1024.0),
               dev.recommendedMaxWorkingSetSize / (1024.0 * 1024.0 * 1024.0));

        // Empirical unified-memory copy bandwidth (256 MB copy = 512 MB moved)
        NSString* copy_src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                             @"kernel void bw_copy(device const uint4* s [[buffer(0)]], device uint4* d [[buffer(1)]], uint i [[thread_position_in_grid]]) { d[i] = s[i]; }\n";
        NSError* err = nil;
        id<MTLLibrary> clib = [dev newLibraryWithSource:copy_src options:nil error:&err];
        id<MTLComputePipelineState> copy_pso = [dev newComputePipelineStateWithFunction:[clib newFunctionWithName:@"bw_copy"] error:&err];
        size_t bw_bytes = 256ull * 1024 * 1024;
        id<MTLBuffer> bw_src = [dev newBufferWithLength:bw_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw_dst = [dev newBufferWithLength:bw_bytes options:MTLResourceStorageModeShared];
        memset(bw_src.contents, 1, bw_bytes);
        size_t n_u4 = bw_bytes / 16;
        double copy_ms = bench_ms(q, [&](id<MTLCommandBuffer> cb) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:copy_pso];
            [enc setBuffer:bw_src offset:0 atIndex:0];
            [enc setBuffer:bw_dst offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(n_u4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }, 3, 12);
        double emp_bw = (2.0 * bw_bytes) / (copy_ms * 1e6);
        printf("Empirical Unified-Memory Copy BW: %.1f GB/s (%.3f ms for 512 MB)\n\n", emp_bw, copy_ms);

        auto pso_f16 = load_pso(dev, [kdir stringByAppendingPathComponent:@"lam_gemm_f16.metal"], @"lam_gemm_f16");
        auto pso_bf16 = load_pso(dev, [kdir stringByAppendingPathComponent:@"lam_gemm_bf16.metal"], @"lam_gemm_bf16");
        auto pso_w4 = load_pso(dev, [kdir stringByAppendingPathComponent:@"lam_gemm_w4g32.metal"], @"lam_gemm_w4g32");
        auto pso_nv = load_pso(dev, [kdir stringByAppendingPathComponent:@"lam_gemm_nvfp4.metal"], @"lam_gemm_nvfp4");
        auto pso_gv_f16 = load_pso(dev, [kdir stringByAppendingPathComponent:@"lam_gemv_f16.metal"], @"lam_gemv_f16");
        auto pso_gv_q4 = load_pso(dev, [kdir stringByAppendingPathComponent:@"lam_gemv_q4g32.metal"], @"lam_gemv_q4g32");
        auto pso_gv_nv = load_pso(dev, [kdir stringByAppendingPathComponent:@"lam_gemv_nvfp4.metal"], @"lam_gemv_nvfp4");

        const uint32_t maxM = 4096, maxN = 11008, maxK = 11008;
        id<MTLBuffer> bA = [dev newBufferWithLength:size_t(maxM) * maxK * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB = [dev newBufferWithLength:size_t(maxN) * maxK * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC_lam = [dev newBufferWithLength:size_t(maxM) * maxN * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC_mps = [dev newBufferWithLength:size_t(maxM) * maxN * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bRes = [dev newBufferWithLength:size_t(maxM) * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSc = [dev newBufferWithLength:size_t(maxN) * 1024 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [dev newBufferWithLength:size_t(maxN) * 4 options:MTLResourceStorageModeShared];

        __fp16* pa = (__fp16*)bA.contents;
        __fp16* pb = (__fp16*)bB.contents;
        for (size_t i = 0; i < size_t(maxM) * 4096; ++i) {
            int r = int((uint32_t(i) * 1315423911u) & 0x7fffffffu) % 17 - 8;
            pa[i] = (__fp16)(float(r) * 0.05f);
        }
        for (size_t i = 0; i < size_t(maxN) * 4096; ++i) {
            int r = int((uint32_t(i) * 2654435761u) & 0x7fffffffu) % 17 - 8;
            pb[i] = (__fp16)(float(r) * 0.05f);
        }
        memset(bSc.contents, 0x38, bSc.length);
        float* po = (float*)bOut.contents;
        for (uint32_t i = 0; i < maxN; ++i) po[i] = 1.0f;

        struct Shape { uint32_t M, N, K; const char* tag; };
        Shape shapes[] = {
            {4096, 4096, 4096, "4096x4096x4096"},
            {2048, 4096, 4096, "2048x4096x4096"},
            {2048, 11008, 4096, "2048x11008x4096"},
            {512, 4096, 4096, "512x4096x4096"},
            {128, 4096, 4096, "128x4096x4096"},
        };

        printf("%-18s %-16s %9s %9s %8s %9s\n",
               "Kernel", "Shape", "Lam TF/s", "MPS TF/s", "%MPS", "MaxErr");
        printf("---------------------------------------------------------------------------\n");

        for (auto s : shapes) {
            double flops = 2.0 * s.M * s.N * s.K;
            GemmParams gp{s.M, s.N, s.K};
            // Laminar F16 GEMM
            double lam_ms = bench_ms(q, [&](id<MTLCommandBuffer> cb) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_f16];
                [enc setBuffer:bA offset:0 atIndex:0];
                [enc setBuffer:bB offset:0 atIndex:1];
                [enc setBuffer:bC_lam offset:0 atIndex:2];
                [enc setBuffer:bRes offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((s.N + 63) / 64, (s.M + 63) / 64, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
            });
            // MPS F16 GEMM (C = A @ B^T)
            MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:s.M columns:s.K rowBytes:s.K * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:s.N columns:s.K rowBytes:s.K * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:s.M columns:s.N rowBytes:s.N * 2 dataType:MPSDataTypeFloat16];
            MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bA descriptor:dA];
            MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bB descriptor:dB];
            MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bC_mps descriptor:dC];
            MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev
                transposeLeft:NO transposeRight:YES resultRows:s.M resultColumns:s.N interiorColumns:s.K alpha:1.0 beta:0.0];
            double mps_ms = bench_ms(q, [&](id<MTLCommandBuffer> cb) {
                [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            });
            // Parity check
            __fp16* c1 = (__fp16*)bC_lam.contents;
            __fp16* c2 = (__fp16*)bC_mps.contents;
            float mx = 0.0f;
            for (size_t i = 0; i < size_t(s.M) * s.N; ++i) mx = fmaxf(mx, fabsf(float(c1[i]) - float(c2[i])));
            printf("%-18s %-16s %9.2f %9.2f %7.1f%% %9.2e\n",
                   "gemm_f16", s.tag, flops / (lam_ms * 1e9), flops / (mps_ms * 1e9), 100.0 * mps_ms / lam_ms, mx);

            // Laminar BF16 GEMM
            double bf_ms = bench_ms(q, [&](id<MTLCommandBuffer> cb) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_bf16];
                [enc setBuffer:bA offset:0 atIndex:0];
                [enc setBuffer:bB offset:0 atIndex:1];
                [enc setBuffer:bC_lam offset:0 atIndex:2];
                [enc setBuffer:bRes offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((s.N + 63) / 64, (s.M + 63) / 64, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
            });
            printf("%-18s %-16s %9.2f %9s %8s %9s\n",
                   "gemm_bf16", s.tag, flops / (bf_ms * 1e9), "-", "-", "-");

            // Laminar W4A16 (INT4 G32) GEMM
            double w4_ms = bench_ms(q, [&](id<MTLCommandBuffer> cb) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_w4];
                [enc setBuffer:bA offset:0 atIndex:0];
                [enc setBuffer:bB offset:0 atIndex:1];
                [enc setBuffer:bC_lam offset:0 atIndex:2];
                [enc setBuffer:bRes offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc setBuffer:bSc offset:0 atIndex:5];
                [enc setBuffer:bOut offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((s.N + 63) / 64, (s.M + 63) / 64, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
            });
            printf("%-18s %-16s %9.2f %9s %8s %9s\n",
                   "gemm_int4_g32", s.tag, flops / (w4_ms * 1e9), "-", "-", "-");

            // Laminar NVFP4 GEMM
            double nv_ms = bench_ms(q, [&](id<MTLCommandBuffer> cb) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_nv];
                [enc setBuffer:bA offset:0 atIndex:0];
                [enc setBuffer:bB offset:0 atIndex:1];
                [enc setBuffer:bC_lam offset:0 atIndex:2];
                [enc setBuffer:bRes offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc setBuffer:bSc offset:0 atIndex:5];
                [enc setBuffer:bOut offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((s.N + 63) / 64, (s.M + 63) / 64, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
            });
            printf("%-18s %-16s %9.2f %9s %8s %9s\n",
                   "gemm_nvfp4", s.tag, flops / (nv_ms * 1e9), "-", "-", "-");
        }

        printf("\n%-18s %-16s %9s %8s %9s %8s\n",
               "Decode GEMV (B=1)", "Shape (NxK)", "Lam GB/s", "BFU%", "MPS GB/s", "vs MPS");
        printf("---------------------------------------------------------------------------\n");
        struct GvShape { uint32_t N, K; const char* tag; };
        GvShape gvs[] = {
            {4096, 4096, "4096x4096"},
            {11008, 4096, "11008x4096"},
            {4096, 11008, "4096x11008"},
        };
        for (auto g : gvs) {
            GemvParams vp{g.N, g.K};
            double f16_bytes = double(g.N) * g.K * 2.0 + (g.K + g.N) * 2.0;
            double lam_ms = bench_ms(q, [&](id<MTLCommandBuffer> cb) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_gv_f16];
                [enc setBuffer:bB offset:0 atIndex:0];
                [enc setBuffer:bSc offset:0 atIndex:1];
                [enc setBuffer:bOut offset:0 atIndex:2];
                [enc setBuffer:bA offset:0 atIndex:3];
                [enc setBuffer:bC_lam offset:0 atIndex:4];
                [enc setBuffer:bRes offset:0 atIndex:5];
                [enc setBuffer:bOut offset:0 atIndex:6];
                [enc setBytes:&vp length:sizeof(vp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((g.N + 7) / 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
            }, 5, 25);
            MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:1 columns:g.K rowBytes:g.K * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:g.N columns:g.K rowBytes:g.K * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:1 columns:g.N rowBytes:g.N * 2 dataType:MPSDataTypeFloat16];
            MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bA descriptor:dA];
            MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bB descriptor:dB];
            MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bC_mps descriptor:dC];
            MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev
                transposeLeft:NO transposeRight:YES resultRows:1 resultColumns:g.N interiorColumns:g.K alpha:1.0 beta:0.0];
            double mps_ms = bench_ms(q, [&](id<MTLCommandBuffer> cb) {
                [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            }, 5, 25);
            double lbw = f16_bytes / (lam_ms * 1e6);
            double mbw = f16_bytes / (mps_ms * 1e6);
            printf("%-18s %-16s %9.1f %7.1f%% %9.1f %7.2fx\n",
                   "gemv_f16", g.tag, lbw, 100.0 * lbw / emp_bw, mbw, mps_ms / lam_ms);

            double q4_bytes = double(g.N) * g.K * 0.5625 + (g.K + g.N) * 2.0;
            double q4_ms = bench_ms(q, [&](id<MTLCommandBuffer> cb) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_gv_q4];
                [enc setBuffer:bB offset:0 atIndex:0];
                [enc setBuffer:bSc offset:0 atIndex:1];
                [enc setBuffer:bOut offset:0 atIndex:2];
                [enc setBuffer:bA offset:0 atIndex:3];
                [enc setBuffer:bC_lam offset:0 atIndex:4];
                [enc setBuffer:bRes offset:0 atIndex:5];
                [enc setBuffer:bOut offset:0 atIndex:6];
                [enc setBytes:&vp length:sizeof(vp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((g.N + 7) / 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
            }, 5, 25);
            double q4bw = q4_bytes / (q4_ms * 1e6);
            printf("%-18s %-16s %9.1f %7.1f%% %9s %8s\n",
                   "gemv_int4_g32", g.tag, q4bw, 100.0 * q4bw / emp_bw, "-", "-");

            double nv_ms = bench_ms(q, [&](id<MTLCommandBuffer> cb) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_gv_nv];
                [enc setBuffer:bB offset:0 atIndex:0];
                [enc setBuffer:bSc offset:0 atIndex:1];
                [enc setBuffer:bOut offset:0 atIndex:2];
                [enc setBuffer:bA offset:0 atIndex:3];
                [enc setBuffer:bC_lam offset:0 atIndex:4];
                [enc setBuffer:bRes offset:0 atIndex:5];
                [enc setBuffer:bOut offset:0 atIndex:6];
                [enc setBytes:&vp length:sizeof(vp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((g.N + 7) / 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
            }, 5, 25);
            double nvbw = q4_bytes / (nv_ms * 1e6);
            printf("%-18s %-16s %9.1f %7.1f%% %9s %8s\n",
                   "gemv_nvfp4", g.tag, nvbw, 100.0 * nvbw / emp_bw, "-", "-");
        }
    }
    return 0;
}
"""


def main() -> int:
    out_dir = Path("/tmp/laminar-metal-bench")
    out_dir.mkdir(parents=True, exist_ok=True)
    lam_path = out_dir / "suite.lam"
    lam_path.write_text(LAM_METAL_SUITE)
    laminar = REPO_ROOT / "target/release/laminar"
    kdir = out_dir / "kernels"
    subprocess.run(
        [str(laminar), "build", str(lam_path), "--arch", "metal", "--out-dir", str(kdir)],
        check=True,
    )
    mm_path = out_dir / "runner.mm"
    mm_path.write_text(RUNNER_MM)
    bin_path = out_dir / "bench_metal_runner"
    subprocess.run(
        [
            "clang++",
            "-O3",
            "-std=c++20",
            "-fobjc-arc",
            str(mm_path),
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-framework",
            "MetalPerformanceShaders",
            "-o",
            str(bin_path),
        ],
        check=True,
    )
    subprocess.run([str(bin_path), str(kdir)], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
