//! Apple Silicon M5 Max Metal 4.1 Neural Accelerator (`mpp::tensor_ops::matmul2d`) probe &
//! microbenchmark comparing `simdgroup_matrix` vs `F16`, `BF16`, `FP8 E4M3`, `FP4 E2M1`,
//! `INT8`, and threadgroup-dequantized `NVFP4` / `HINT4XL` GEMM tiles.

#![expect(
    clippy::needless_raw_string_hashes,
    clippy::too_many_arguments,
    reason = "Standalone Metal 4.1 M5 Max microbenchmark example with inline MSL shader strings."
)]

use laminar_core::dsl::{
    KReductionOrder, KernelBody, KernelProgram, L2Swizzle, LoadPolicy, MmaInst, OccupancyContract,
    PdlPolicy, QuantEncoding, ReduceScope, StagingMode, TargetArch, TileSchedule, WarpSpecialize,
};
use laminar_runtime::{KernelCache, MetalRuntime};

fn probe_feature(rt: &MetalRuntime, name: &str, msl: &str, entry: &str) -> bool {
    match rt.compile_msl(msl, entry) {
        Ok(pipe) => {
            println!("  [OK]   {name:<36} stats={:?}", pipe.stats());
            true
        }
        Err(e) => {
            let msg = e.to_string();
            let first = msg.lines().take(2).collect::<Vec<_>>().join(" | ");
            println!("  [FAIL] {name:<36} {first}");
            false
        }
    }
}

fn bench_kernel(
    rt: &MetalRuntime,
    label: &str,
    msl: &str,
    entry: &str,
    buf_sizes: &[usize],
    param_buf_slot: Option<(usize, &[u8])>,
    inline_params: &[u8],
    grid: [u32; 3],
    tg: [u32; 3],
    flops: f64,
    bytes: f64,
    iters: u32,
) {
    let pipe = match rt.compile_msl(msl, entry) {
        Ok(p) => p,
        Err(e) => {
            println!(
                "  [SKIP] {label:<44} compile error: {}",
                e.to_string().lines().next().unwrap_or("")
            );
            return;
        }
    };
    let mut bufs: Vec<_> = buf_sizes
        .iter()
        .map(|&sz| rt.alloc_buffer(sz).expect("alloc"))
        .collect();
    if let Some((slot, pbytes)) = param_buf_slot {
        bufs[slot].as_bytes_mut()[..pbytes.len()].copy_from_slice(pbytes);
    }
    let refs: Vec<_> = bufs.iter().collect();
    if let Err(e) = rt.dispatch_device_buffers(&pipe, &refs, inline_params, grid, tg, 3) {
        println!("  [ERR]  {label:<44} warmup error: {e}");
        return;
    }
    let mut best_secs = f64::INFINITY;
    for _ in 0..3 {
        let secs = rt
            .dispatch_device_buffers(&pipe, &refs, inline_params, grid, tg, iters)
            .expect("dispatch");
        best_secs = best_secs.min(secs / f64::from(iters));
    }
    let us = best_secs * 1e6;
    let tflops = flops / best_secs / 1e12;
    let gbps = bytes / best_secs / 1e9;
    println!("  {label:<44} {us:8.1} us | {tflops:6.2} TFLOPS | {gbps:6.1} GB/s");
}

#[expect(
    clippy::too_many_lines,
    reason = "Standalone Metal 4.1 M5 Max feature probe and GEMM microbenchmark."
)]
fn main() -> anyhow::Result<()> {
    let cache = KernelCache::default_dir()?;
    if !MetalRuntime::is_available(&cache) {
        eprintln!("No Metal device available");
        return Ok(());
    }
    let rt = MetalRuntime::new(&cache)?;
    println!(
        "=== Laminar Metal 4.1 Probe & Benchmark on {} (metal4_mpp={}) ===\n",
        rt.device_name(),
        rt.supports_metal4_mpp()
    );

    println!("--- 1. Hardware Type & Metal 4.1 MPP Feature Probes ---");
    probe_feature(
        &rt,
        "FP16 x FP16 -> F32 (coop)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct P { uint M; uint N; uint K; };
kernel void k(device const half* a [[buffer(0)]], device const half* b [[buffer(1)]],
              device float* c [[buffer(2)]], constant P& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device half*>(a), dextents<int32_t, 2>(p.K, p.M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(const_cast<device half*>(b), dextents<int32_t, 2>(p.K, p.N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, static_cast<int>(metal::dynamic_extent), false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int32_t(tgid.y * 64));
    auto mB = tB.slice(0, int32_t(tgid.x * 64));
    auto mC = tC.slice(int32_t(tgid.x * 64), int32_t(tgid.y * 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    cT.store(mC);
}
"#,
        "k",
    );

    probe_feature(
        &rt,
        "half x FP8_E4M3 -> half + scale",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_numeric>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct P { uint M; uint N; uint K; };
kernel void k(device const half* a [[buffer(0)]], device const metal::metal_fp8_e4m3_format* b [[buffer(1)]],
              device half* c [[buffer(2)]], device const float* s [[buffer(3)]], constant P& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device half*>(a), dextents<int32_t, 2>(p.K, p.M));
    tensor<device metal::metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline> tB(const_cast<device metal::metal_fp8_e4m3_format*>(b), dextents<int32_t, 2>(p.K, p.N));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, static_cast<int>(metal::dynamic_extent), false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int32_t(tgid.y * 64));
    auto mB = tB.slice(0, int32_t(tgid.x * 64));
    auto mC = tC.slice(int32_t(tgid.x * 64), int32_t(tgid.y * 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = tgid.x * 64 + uint(idx[0]);
            if (col < p.N) cT[i] = half(float(cT[i]) * s[col]);
        }
    }
    cT.store(mC);
}
"#,
        "k",
    );

    probe_feature(
        &rt,
        "FP8_E4M3 x FP8_E4M3 -> half",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_numeric>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct P { uint M; uint N; uint K; };
kernel void k(device const metal::metal_fp8_e4m3_format* a [[buffer(0)]], device const metal::metal_fp8_e4m3_format* b [[buffer(1)]],
              device half* c [[buffer(2)]], constant P& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    tensor<device metal::metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device metal::metal_fp8_e4m3_format*>(a), dextents<int32_t, 2>(p.K, p.M));
    tensor<device metal::metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline> tB(const_cast<device metal::metal_fp8_e4m3_format*>(b), dextents<int32_t, 2>(p.K, p.N));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, static_cast<int>(metal::dynamic_extent), false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int32_t(tgid.y * 64));
    auto mB = tB.slice(0, int32_t(tgid.x * 64));
    auto mC = tC.slice(int32_t(tgid.x * 64), int32_t(tgid.y * 64));
    op.run(mA, mB, mC);
}
"#,
        "k",
    );

    probe_feature(
        &rt,
        "half x FP4_E2M1 -> half",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_numeric>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct P { uint M; uint N; uint K; };
kernel void k(device const half* a [[buffer(0)]], device const metal::metal_fp4_e2m1_format* b [[buffer(1)]],
              device half* c [[buffer(2)]], constant P& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device half*>(a), dextents<int32_t, 2>(p.K, p.M));
    tensor<device metal::metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_inline> tB(const_cast<device metal::metal_fp4_e2m1_format*>(b), dextents<int32_t, 2>(p.K, p.N));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, static_cast<int>(metal::dynamic_extent), false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int32_t(tgid.y * 64));
    auto mB = tB.slice(0, int32_t(tgid.x * 64));
    auto mC = tC.slice(int32_t(tgid.x * 64), int32_t(tgid.y * 64));
    op.run(mA, mB, mC);
}
"#,
        "k",
    );

    probe_feature(
        &rt,
        "TG half x TG half K-loop (mac)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct P { uint M; uint N; uint K; };
kernel void k(device const half* a [[buffer(0)]], device const half* b [[buffer(1)]],
              device float* c [[buffer(2)]], constant P& p [[buffer(3)]],
              uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half a_tg[64 * 32];
    threadgroup half b_tg[64 * 32];
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(a_tg, dextents<int32_t, 2>(32, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(b_tg, dextents<int32_t, 2>(32, 64));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    uint m0 = tgid.y * 64;
    uint n0 = tgid.x * 64;
    for (uint k0 = 0; k0 < p.K; k0 += 32) {
        for (uint i = tid; i < 64 * 8; i += 128) {
            uint r = i >> 3;
            uint c4 = (i & 7) << 2;
            *((threadgroup half4*)(a_tg + r * 32 + c4)) = *((device const half4*)(a + size_t(m0 + r) * p.K + k0 + c4));
            *((threadgroup half4*)(b_tg + r * 32 + c4)) = *((device const half4*)(b + size_t(n0 + r) * p.K + k0 + c4));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    cT.store(mC);
}
"#,
        "k",
    );

    probe_feature(
        &rt,
        "TG int8 x TG int8 K-loop (mac)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct P { uint M; uint N; uint K; };
kernel void k(device const int8_t* a [[buffer(0)]], device const int8_t* b [[buffer(1)]],
              device int32_t* c [[buffer(2)]], constant P& p [[buffer(3)]],
              uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t a_tg[64 * 64];
    threadgroup int8_t b_tg[64 * 64];
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(a_tg, dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(b_tg, dextents<int32_t, 2>(64, 64));
    tensor<device int32_t, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    uint m0 = tgid.y * 64;
    uint n0 = tgid.x * 64;
    for (uint k0 = 0; k0 < p.K; k0 += 64) {
        for (uint i = tid; i < 64 * 16; i += 128) {
            uint r = i >> 4;
            uint c4 = (i & 15) << 2;
            *((threadgroup char4*)(a_tg + r * 64 + c4)) = *((device const char4*)(a + size_t(m0 + r) * p.K + k0 + c4));
            *((threadgroup char4*)(b_tg + r * 64 + c4)) = *((device const char4*)(b + size_t(n0 + r) * p.K + k0 + c4));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    cT.store(mC);
}
"#,
        "k",
    );

    println!("\n--- 2. Qwen 4 Prefill GEMM Benchmark (M=4096, N=4096, K=2048) ---");
    let (m, n, k) = (4096u32, 4096u32, 2048u32);
    let flops = 2.0 * f64::from(m) * f64::from(n) * f64::from(k);
    let params: Vec<u8> = [m, n, k].iter().flat_map(|v| v.to_le_bytes()).collect();
    let grid64 = [n / 64, m / 64, 1];
    let grid128 = [n / 128, m / 64, 1];

    let sched = TileSchedule {
        block_threads: 128,
        rows_per_warp: 1,
        tile_m: 64,
        tile_n: 64,
        tile_k: 32,
        split_k: 1,
        stages: 1,
        vec_bytes: 16,
        unroll: 4,
        load_policy: LoadPolicy::CachedCa,
        preload_stages: 0,
        reduce_scope: ReduceScope::Warp,
        mma: MmaInst::MetalSimdgroup8x8,
        staging: StagingMode::Smem,
        k_reduce: KReductionOrder::Default,
        l2_swizzle: L2Swizzle::None,
        warp_spec: WarpSpecialize::None,
        pdl: PdlPolicy::disabled(),
        occupancy: OccupancyContract::default(),
        transforms: Vec::new(),
    };
    let fp8_old = KernelProgram {
        name: "old_sg_fp8".to_owned(),
        entry_symbol: None,
        body: KernelBody::TiledGemmDesc(laminar_core::dsl::TiledGemmSpec {
            m: m as usize,
            n: n as usize,
            k: k as usize,
            bm: 64,
            bn: 64,
            bk: 32,
            weight_enc: QuantEncoding::Fp8E4m3,
            act_enc: QuantEncoding::F16,
            out_enc: QuantEncoding::F16,
            stages: 1,
            swizzle: laminar_core::dsl::TiledGemmSwizzle::None,
            output_fusion: laminar_core::dsl::OutputFusion::Single,
            trans_a: false,
            trans_b: true,
            accumulate: false,
            interleaved_scales: false,
            scalar_outer_scale: false,
            u32_dims: false,
            strided_io: false,
            extra_params: Vec::new(),
            epilogue: None,
        }),
        schedule: sched.clone(),
        epilogue: Vec::new(),
        tune_space: None,
        description: String::new(),
    };
    let fp8_old_src = fp8_old.emit(TargetArch::Metal)?;
    bench_kernel(
        &rt,
        "OLD simdgroup_matrix F16 x FP8 (64x64)",
        &fp8_old_src.source,
        &fp8_old_src.entry_symbol,
        &[
            (m * k * 2) as usize,
            (n * k) as usize,
            (m * n * 2) as usize,
            16,
            params.len(),
            16,
            (n * 4) as usize,
        ],
        Some((4, &params)),
        &[],
        grid64,
        [128, 1, 1],
        flops,
        f64::from(m * k * 2 + n * k + m * n * 2),
        10,
    );

    let nvfp4_old = KernelProgram {
        name: "old_sg_nvfp4".to_owned(),
        entry_symbol: None,
        body: KernelBody::TiledGemmDesc(laminar_core::dsl::TiledGemmSpec {
            m: m as usize,
            n: n as usize,
            k: k as usize,
            bm: 64,
            bn: 64,
            bk: 32,
            weight_enc: QuantEncoding::Nvfp4,
            act_enc: QuantEncoding::F16,
            out_enc: QuantEncoding::F16,
            stages: 1,
            swizzle: laminar_core::dsl::TiledGemmSwizzle::None,
            output_fusion: laminar_core::dsl::OutputFusion::Single,
            trans_a: false,
            trans_b: true,
            accumulate: false,
            interleaved_scales: false,
            scalar_outer_scale: false,
            u32_dims: false,
            strided_io: false,
            extra_params: Vec::new(),
            epilogue: None,
        }),
        schedule: sched,
        epilogue: Vec::new(),
        tune_space: None,
        description: String::new(),
    };
    let nvfp4_old_src = nvfp4_old.emit(TargetArch::Metal)?;
    bench_kernel(
        &rt,
        "OLD simdgroup_matrix F16 x NVFP4 (64x64)",
        &nvfp4_old_src.source,
        &nvfp4_old_src.entry_symbol,
        &[
            (m * k * 2) as usize,
            (n * k / 2) as usize,
            (m * n * 2) as usize,
            16,
            params.len(),
            (n * k / 16) as usize,
            (n * 4) as usize,
        ],
        Some((4, &params)),
        &[],
        grid64,
        [128, 1, 1],
        flops,
        f64::from(m * k * 2 + n * k / 2 + n * k / 16 + m * n * 2),
        10,
    );

    bench_kernel(
        &rt,
        "MPP F16 x F16 -> F16 (64x64, 4sg)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct P { uint M; uint N; uint K; };
kernel void k(device const half* a [[buffer(0)]], device const half* b [[buffer(1)]],
              device half* c [[buffer(2)]], constant P& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device half*>(a), dextents<int32_t, 2>(p.K, p.M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(const_cast<device half*>(b), dextents<int32_t, 2>(p.K, p.N));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, static_cast<int>(metal::dynamic_extent), false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int32_t(tgid.y * 64));
    auto mB = tB.slice(0, int32_t(tgid.x * 64));
    auto mC = tC.slice(int32_t(tgid.x * 64), int32_t(tgid.y * 64));
    op.run(mA, mB, mC);
}
"#,
        "k",
        &[
            (m * k * 2) as usize,
            (n * k * 2) as usize,
            (m * n * 2) as usize,
        ],
        None,
        &params,
        grid64,
        [128, 1, 1],
        flops,
        f64::from(m * k * 2 + n * k * 2 + m * n * 2),
        10,
    );

    bench_kernel(
        &rt,
        "MPP F16 x FP8_E4M3 -> F16 + scale (64x64)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_numeric>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct P { uint M; uint N; uint K; };
kernel void k(device const half* a [[buffer(0)]], device const metal::metal_fp8_e4m3_format* b [[buffer(1)]],
              device half* c [[buffer(2)]], device const float* s [[buffer(3)]], constant P& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device half*>(a), dextents<int32_t, 2>(p.K, p.M));
    tensor<device metal::metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline> tB(const_cast<device metal::metal_fp8_e4m3_format*>(b), dextents<int32_t, 2>(p.K, p.N));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, static_cast<int>(metal::dynamic_extent), false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int32_t(tgid.y * 64));
    auto mB = tB.slice(0, int32_t(tgid.x * 64));
    auto mC = tC.slice(int32_t(tgid.x * 64), int32_t(tgid.y * 64));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = tgid.x * 64 + uint(idx[0]);
            if (col < p.N) cT[i] = half(float(cT[i]) * s[col]);
        }
    }
    cT.store(mC);
}
"#,
        "k",
        &[
            (m * k * 2) as usize,
            (n * k) as usize,
            (m * n * 2) as usize,
            (n * 4) as usize,
        ],
        None,
        &params,
        grid64,
        [128, 1, 1],
        flops,
        f64::from(m * k * 2 + n * k + m * n * 2),
        10,
    );

    bench_kernel(
        &rt,
        "MPP FP8_E4M3 x FP8_E4M3 -> F16 (64x128)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_numeric>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct P { uint M; uint N; uint K; };
kernel void k(device const metal::metal_fp8_e4m3_format* a [[buffer(0)]], device const metal::metal_fp8_e4m3_format* b [[buffer(1)]],
              device half* c [[buffer(2)]], constant P& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    tensor<device metal::metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device metal::metal_fp8_e4m3_format*>(a), dextents<int32_t, 2>(p.K, p.M));
    tensor<device metal::metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline> tB(const_cast<device metal::metal_fp8_e4m3_format*>(b), dextents<int32_t, 2>(p.K, p.N));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 128, static_cast<int>(metal::dynamic_extent), false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int32_t(tgid.y * 64));
    auto mB = tB.slice(0, int32_t(tgid.x * 128));
    auto mC = tC.slice(int32_t(tgid.x * 128), int32_t(tgid.y * 64));
    op.run(mA, mB, mC);
}
"#,
        "k",
        &[(m * k) as usize, (n * k) as usize, (m * n * 2) as usize],
        None,
        &params,
        grid128,
        [128, 1, 1],
        flops,
        f64::from(m * k + n * k + m * n * 2),
        10,
    );

    bench_kernel(
        &rt,
        "MPP INT8 x INT8 -> INT32 (64x64)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct P { uint M; uint N; uint K; };
kernel void k(device const int8_t* a [[buffer(0)]], device const int8_t* b [[buffer(1)]],
              device int32_t* c [[buffer(2)]], constant P& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device int8_t*>(a), dextents<int32_t, 2>(p.K, p.M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(const_cast<device int8_t*>(b), dextents<int32_t, 2>(p.K, p.N));
    tensor<device int32_t, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, static_cast<int>(metal::dynamic_extent), false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int32_t(tgid.y * 64));
    auto mB = tB.slice(0, int32_t(tgid.x * 64));
    auto mC = tC.slice(int32_t(tgid.x * 64), int32_t(tgid.y * 64));
    op.run(mA, mB, mC);
}
"#,
        "k",
        &[(m * k) as usize, (n * k) as usize, (m * n * 4) as usize],
        None,
        &params,
        grid64,
        [128, 1, 1],
        flops,
        f64::from(m * k + n * k + m * n * 4),
        10,
    );

    bench_kernel(
        &rt,
        "MPP TG-dequant F16 x NVFP4 (64x64x32)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
constant half kE2m1Lut[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};
static inline half4 e2m1_nib4_h(uint4 nib) {
    uint4 idx = nib & 0xfu;
    return half4(kE2m1Lut[idx.x], kE2m1Lut[idx.y], kE2m1Lut[idx.z], kE2m1Lut[idx.w]);
}
static inline half e4m3_to_h(uchar bits) {
    uint b = uint(bits);
    uint sign = (b & 0x80u) << 24u;
    uint em = b & 0x7fu;
    float norm = as_type<float>(sign | ((em + 960u) << 20u));
    float sub = as_type<float>(sign | as_type<uint>(float(em) * 0.001953125f));
    return half(select(select(norm, sub, em < 8u), 0.0f, em == 127u));
}
struct P { uint M; uint N; uint K; };
kernel void k(device const half* a [[buffer(0)]], device const uchar* b [[buffer(1)]],
              device half* c [[buffer(2)]], device const uchar* s [[buffer(3)]],
              device const float* s2 [[buffer(4)]], constant P& p [[buffer(5)]],
              uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half a_tg[64 * 32];
    threadgroup half b_tg[64 * 32];
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(a_tg, dextents<int32_t, 2>(32, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(b_tg, dextents<int32_t, 2>(32, 64));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0h;
    }
    uint m0 = tgid.y * 64;
    uint n0 = tgid.x * 64;
    for (uint k0 = 0; k0 < p.K; k0 += 32) {
        for (uint i = tid; i < 64 * 8; i += 128) {
            uint r = i >> 3;
            uint c4 = (i & 7) << 2;
            *((threadgroup half4*)(a_tg + r * 32 + c4)) = *((device const half4*)(a + size_t(m0 + r) * p.K + k0 + c4));
        }
        for (uint i = tid; i < 64 * 4; i += 128) {
            uint r = i >> 2;
            uint c8 = (i & 3) << 3;
            uint pk = *((device const uint*)(b + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));
            half sc = e4m3_to_h(s[size_t(n0 + r) * (p.K >> 4) + ((k0 + c8) >> 4)]);
            *((threadgroup half4*)(b_tg + r * 32 + c8)) = e2m1_nib4_h(uint4(pk, pk >> 4u, pk >> 8u, pk >> 12u)) * sc;
            *((threadgroup half4*)(b_tg + r * 32 + c8 + 4)) = e2m1_nib4_h(uint4(pk >> 16u, pk >> 20u, pk >> 24u, pk >> 28u)) * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + uint(idx[0]);
            if (col < p.N) cT[i] = half(float(cT[i]) * s2[col]);
        }
    }
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    cT.store(mC);
}
"#,
        "k",
        &[
            (m * k * 2) as usize,
            (n * k / 2) as usize,
            (m * n * 2) as usize,
            (n * k / 16) as usize,
            (n * 4) as usize,
        ],
        None,
        &params,
        grid64,
        [128, 1, 1],
        flops,
        f64::from(m * k * 2 + n * k / 2 + n * k / 16 + m * n * 2),
        10,
    );

    bench_kernel(
        &rt,
        "MPP TG-dequant INT8 x INT8 (64x64x64)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct P { uint M; uint N; uint K; };
kernel void k(device const int8_t* a [[buffer(0)]], device const int8_t* b [[buffer(1)]],
              device int32_t* c [[buffer(2)]], constant P& p [[buffer(3)]],
              uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t a_tg[64 * 64];
    threadgroup int8_t b_tg[64 * 64];
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(a_tg, dextents<int32_t, 2>(64, 64));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(b_tg, dextents<int32_t, 2>(64, 64));
    tensor<device int32_t, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    uint m0 = tgid.y * 64;
    uint n0 = tgid.x * 64;
    for (uint k0 = 0; k0 < p.K; k0 += 64) {
        for (uint i = tid; i < 64 * 16; i += 128) {
            uint r = i >> 4;
            uint c4 = (i & 15) << 2;
            *((threadgroup char4*)(a_tg + r * 64 + c4)) = *((device const char4*)(a + size_t(m0 + r) * p.K + k0 + c4));
            *((threadgroup char4*)(b_tg + r * 64 + c4)) = *((device const char4*)(b + size_t(n0 + r) * p.K + k0 + c4));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    cT.store(mC);
}
"#,
        "k",
        &[(m * k) as usize, (n * k) as usize, (m * n * 4) as usize],
        None,
        &params,
        grid64,
        [128, 1, 1],
        flops,
        f64::from(m * k + n * k + m * n * 4),
        10,
    );

    bench_kernel(
        &rt,
        "MPP DEV-A x TG-B F16 x NVFP4 (64x64x64)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
constant half kE2m1Lut[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};
static inline half4 e2m1_nib4_h(uint4 nib) {
    uint4 idx = nib & 0xfu;
    return half4(kE2m1Lut[idx.x], kE2m1Lut[idx.y], kE2m1Lut[idx.z], kE2m1Lut[idx.w]);
}
static inline half e4m3_to_h(uchar bits) {
    uint b = uint(bits);
    uint sign = (b & 0x80u) << 24u;
    uint em = b & 0x7fu;
    float norm = as_type<float>(sign | ((em + 960u) << 20u));
    float sub = as_type<float>(sign | as_type<uint>(float(em) * 0.001953125f));
    return half(select(select(norm, sub, em < 8u), 0.0f, em == 127u));
}
struct P { uint M; uint N; uint K; };
kernel void k(device const half* a [[buffer(0)]], device const uchar* b [[buffer(1)]],
              device half* c [[buffer(2)]], device const uchar* s [[buffer(3)]],
              device const float* s2 [[buffer(4)]], constant P& p [[buffer(5)]],
              uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half b_tg[64 * 64];
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device half*>(a), dextents<int32_t, 2>(p.K, p.M));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(b_tg, dextents<int32_t, 2>(64, 64));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    uint m0 = tgid.y * 64;
    uint n0 = tgid.x * 64;
    auto mA0 = tA.slice(0, int32_t(m0));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    for (uint k0 = 0; k0 < p.K; k0 += 64) {
        for (uint i = tid; i < 64 * 8; i += 128) {
            uint r = i >> 3;
            uint c8 = (i & 7) << 3;
            uint pk = *((device const uint*)(b + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));
            half sc = e4m3_to_h(s[size_t(n0 + r) * (p.K >> 4) + ((k0 + c8) >> 4)]);
            *((threadgroup half4*)(b_tg + r * 64 + c8)) = e2m1_nib4_h(uint4(pk, pk >> 4u, pk >> 8u, pk >> 12u)) * sc;
            *((threadgroup half4*)(b_tg + r * 64 + c8 + 4)) = e2m1_nib4_h(uint4(pk >> 16u, pk >> 20u, pk >> 24u, pk >> 28u)) * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(int32_t(k0), int32_t(m0));
        op.run(mA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Store float cooperative tensor -> half output via threadgroup or direct float->half
    // Note: if cT is half, cT.store(mC) directly; here we test float accum -> store to float/half!
    threadgroup float c_tg[64 * 64];
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tCtg(c_tg, dextents<int32_t, 2>(64, 64));
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + uint(idx[0]);
            if (col < p.N) cT[i] *= s2[col];
        }
    }
    cT.store(tCtg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64 * 16; i += 128) {
        uint r = i >> 4;
        uint c4 = (i & 15) << 2;
        if (m0 + r < p.M && n0 + c4 < p.N) {
            *((device half4*)(c + size_t(m0 + r) * p.N + n0 + c4)) = half4(*((threadgroup float4*)(c_tg + r * 64 + c4)));
        }
    }
}
"#,
        "k",
        &[
            (m * k * 2) as usize,
            (n * k / 2) as usize,
            (m * n * 2) as usize,
            (n * k / 16) as usize,
            (n * 4) as usize,
        ],
        None,
        &params,
        grid64,
        [128, 1, 1],
        flops,
        f64::from(m * k * 2 + n * k / 2 + n * k / 16 + m * n * 2),
        10,
    );

    bench_kernel(
        &rt,
        "MPP DEV-A x TG-B F16 x FP8 (64x64x64)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
static inline half4 decode_e4m3x4_h4(uint w) {
    uint4 b = uint4(w & 0xffu, (w >> 8u) & 0xffu, (w >> 16u) & 0xffu, w >> 24u);
    uint4 sign = (b & 0x80u) << 24u;
    uint4 em = b & 0x7fu;
    float4 norm = as_type<float4>(sign | ((em + 960u) << 20u));
    float4 sub = as_type<float4>(sign | as_type<uint4>(float4(em) * 0.001953125f));
    return half4(select(select(norm, sub, em < 8u), float4(0.0f), em == 127u));
}
struct P { uint M; uint N; uint K; };
kernel void k(device const half* a [[buffer(0)]], device const uchar* b [[buffer(1)]],
              device half* c [[buffer(2)]], device const float* s2 [[buffer(3)]],
              constant P& p [[buffer(4)]],
              uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half b_tg[64 * 64];
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device half*>(a), dextents<int32_t, 2>(p.K, p.M));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(b_tg, dextents<int32_t, 2>(64, 64));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    uint m0 = tgid.y * 64;
    uint n0 = tgid.x * 64;
    auto mA0 = tA.slice(0, int32_t(m0));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    for (uint k0 = 0; k0 < p.K; k0 += 64) {
        for (uint i = tid; i < 64 * 16; i += 128) {
            uint r = i >> 4;
            uint c4 = (i & 15) << 2;
            uint pk = *((device const uint*)(b + size_t(n0 + r) * p.K + k0 + c4));
            *((threadgroup half4*)(b_tg + r * 64 + c4)) = decode_e4m3x4_h4(pk);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(int32_t(k0), int32_t(m0));
        op.run(mA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float c_tg[64 * 64];
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tCtg(c_tg, dextents<int32_t, 2>(64, 64));
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + uint(idx[0]);
            if (col < p.N) cT[i] *= s2[col];
        }
    }
    cT.store(tCtg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64 * 16; i += 128) {
        uint r = i >> 4;
        uint c4 = (i & 15) << 2;
        if (m0 + r < p.M && n0 + c4 < p.N) {
            *((device half4*)(c + size_t(m0 + r) * p.N + n0 + c4)) = half4(*((threadgroup float4*)(c_tg + r * 64 + c4)));
        }
    }
}
"#,
        "k",
        &[
            (m * k * 2) as usize,
            (n * k) as usize,
            (m * n * 2) as usize,
            (n * 4) as usize,
        ],
        None,
        &params,
        grid64,
        [128, 1, 1],
        flops,
        f64::from(m * k * 2 + n * k + m * n * 2),
        10,
    );

    bench_kernel(
        &rt,
        "MPP DEV-A x TG-B INT8 x INT8 (64x64x64)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct P { uint M; uint N; uint K; };
kernel void k(device const int8_t* a [[buffer(0)]], device const int8_t* b [[buffer(1)]],
              device int32_t* c [[buffer(2)]], constant P& p [[buffer(3)]],
              uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t b_tg[64 * 64];
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device int8_t*>(a), dextents<int32_t, 2>(p.K, p.M));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(b_tg, dextents<int32_t, 2>(64, 64));
    tensor<device int32_t, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    uint m0 = tgid.y * 64;
    uint n0 = tgid.x * 64;
    auto mA0 = tA.slice(0, int32_t(m0));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    for (uint k0 = 0; k0 < p.K; k0 += 64) {
        for (uint i = tid; i < 64 * 16; i += 128) {
            uint r = i >> 4;
            uint c4 = (i & 15) << 2;
            *((threadgroup char4*)(b_tg + r * 64 + c4)) = *((device const char4*)(b + size_t(n0 + r) * p.K + k0 + c4));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(int32_t(k0), int32_t(m0));
        op.run(mA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    cT.store(mC);
}
"#,
        "k",
        &[(m * k) as usize, (n * k) as usize, (m * n * 4) as usize],
        None,
        &params,
        grid64,
        [128, 1, 1],
        flops,
        f64::from(m * k + n * k + m * n * 4),
        10,
    );

    bench_kernel(
        &rt,
        "MPP DEV-A x TG-B HINT4XL INT8 (64x64x64)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct P { uint M; uint N; uint K; };
kernel void k(device const int8_t* a [[buffer(0)]], device const uchar* codes [[buffer(1)]],
              device const uchar* sels [[buffer(2)]], device const int8_t* lut [[buffer(3)]],
              device int32_t* c [[buffer(4)]], constant P& p [[buffer(5)]],
              uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t b_tg[64 * 64];
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device int8_t*>(a), dextents<int32_t, 2>(p.K, p.M));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(b_tg, dextents<int32_t, 2>(64, 64));
    tensor<device int32_t, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    uint m0 = tgid.y * 64;
    uint n0 = tgid.x * 64;
    auto mA0 = tA.slice(0, int32_t(m0));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    for (uint k0 = 0; k0 < p.K; k0 += 64) {
        // Each thread decodes 32 weights (4 x 8-elem uint32 code words = 2 group-16 blocks)
        for (uint i = tid; i < 64 * 8; i += 128) {
            uint r = i >> 3;
            uint c8 = (i & 7) << 3;
            uint pk = *((device const uint*)(codes + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));
            uint sel = uint(sels[size_t(n0 + r) * (p.K >> 4) + ((k0 + c8) >> 4)]) << 4;
            char4 v0(lut[sel | (pk & 0xfu)], lut[sel | ((pk >> 4u) & 0xfu)],
                     lut[sel | ((pk >> 8u) & 0xfu)], lut[sel | ((pk >> 12u) & 0xfu)]);
            char4 v1(lut[sel | ((pk >> 16u) & 0xfu)], lut[sel | ((pk >> 20u) & 0xfu)],
                     lut[sel | ((pk >> 24u) & 0xfu)], lut[sel | ((pk >> 28u) & 0xfu)]);
            *((threadgroup char4*)(b_tg + r * 64 + c8)) = v0;
            *((threadgroup char4*)(b_tg + r * 64 + c8 + 4)) = v1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(int32_t(k0), int32_t(m0));
        op.run(mA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    cT.store(mC);
}
"#,
        "k",
        &[
            (m * k) as usize,
            (n * k / 2) as usize,
            (n * k / 16) as usize,
            4096,
            (m * n * 4) as usize,
        ],
        None,
        &params,
        grid64,
        [128, 1, 1],
        flops,
        f64::from(m * k + n * k / 2 + n * k / 16 + m * n * 4),
        10,
    );

    bench_kernel(
        &rt,
        "MPP DEV-A x TG-B F16 x NVFP4 (64x64x32 half-cT)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
constant half kE2m1Lut[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};
static inline half4 e2m1_nib4_h(uint4 nib) {
    uint4 idx = nib & 0xfu;
    return half4(kE2m1Lut[idx.x], kE2m1Lut[idx.y], kE2m1Lut[idx.z], kE2m1Lut[idx.w]);
}
static inline half e4m3_to_h(uchar bits) {
    uint b = uint(bits);
    uint sign = (b & 0x80u) << 24u;
    uint em = b & 0x7fu;
    float norm = as_type<float>(sign | ((em + 960u) << 20u));
    float sub = as_type<float>(sign | as_type<uint>(float(em) * 0.001953125f));
    return half(select(select(norm, sub, em < 8u), 0.0f, em == 127u));
}
struct P { uint M; uint N; uint K; };
kernel void k(device const half* a [[buffer(0)]], device const uchar* b [[buffer(1)]],
              device half* c [[buffer(2)]], device const uchar* s [[buffer(3)]],
              device const float* s2 [[buffer(4)]], constant P& p [[buffer(5)]],
              uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half b_tg[64 * 32];
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device half*>(a), dextents<int32_t, 2>(p.K, p.M));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(b_tg, dextents<int32_t, 2>(32, 64));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    uint m0 = tgid.y * 64;
    uint n0 = tgid.x * 64;
    auto mA0 = tA.slice(0, int32_t(m0));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    for (uint k0 = 0; k0 < p.K; k0 += 32) {
        for (uint i = tid; i < 64 * 4; i += 128) {
            uint r = i >> 2;
            uint c8 = (i & 3) << 3;
            uint pk = *((device const uint*)(b + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));
            half sc = e4m3_to_h(s[size_t(n0 + r) * (p.K >> 4) + ((k0 + c8) >> 4)]);
            *((threadgroup half4*)(b_tg + r * 32 + c8)) = e2m1_nib4_h(uint4(pk, pk >> 4u, pk >> 8u, pk >> 12u)) * sc;
            *((threadgroup half4*)(b_tg + r * 32 + c8 + 4)) = e2m1_nib4_h(uint4(pk >> 16u, pk >> 20u, pk >> 24u, pk >> 28u)) * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(int32_t(k0), int32_t(m0));
        op.run(mA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto cOut = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + uint(idx[0]);
            cOut[i] = half((col < p.N) ? (cT[i] * s2[col]) : 0.0f);
        }
    }
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    cOut.store(mC);
}
"#,
        "k",
        &[
            (m * k * 2) as usize,
            (n * k / 2) as usize,
            (m * n * 2) as usize,
            (n * k / 16) as usize,
            (n * 4) as usize,
        ],
        None,
        &params,
        grid64,
        [128, 1, 1],
        flops,
        f64::from(m * k * 2 + n * k / 2 + n * k / 16 + m * n * 2),
        10,
    );

    bench_kernel(
        &rt,
        "MPP DEV-A x TG-B HINT4XL INT8 (128x64x64)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct P { uint M; uint N; uint K; };
kernel void k(device const int8_t* a [[buffer(0)]], device const uchar* codes [[buffer(1)]],
              device const uchar* sels [[buffer(2)]], constant int8_t* lut [[buffer(3)]],
              device int32_t* c [[buffer(4)]], constant P& p [[buffer(5)]],
              uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t b_tg[64 * 64];
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device int8_t*>(a), dextents<int32_t, 2>(p.K, p.M));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(b_tg, dextents<int32_t, 2>(64, 64));
    tensor<device int32_t, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(128, 64, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    uint m0 = tgid.y * 128;
    uint n0 = tgid.x * 64;
    auto mA0 = tA.slice(0, int32_t(m0));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    for (uint k0 = 0; k0 < p.K; k0 += 64) {
        for (uint i = tid; i < 64 * 8; i += 128) {
            uint r = i >> 3;
            uint c8 = (i & 7) << 3;
            uint pk = *((device const uint*)(codes + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));
            uint sel = uint(sels[size_t(n0 + r) * (p.K >> 4) + ((k0 + c8) >> 4)]) << 4;
            char4 v0(lut[sel | (pk & 0xfu)], lut[sel | ((pk >> 4u) & 0xfu)],
                     lut[sel | ((pk >> 8u) & 0xfu)], lut[sel | ((pk >> 12u) & 0xfu)]);
            char4 v1(lut[sel | ((pk >> 16u) & 0xfu)], lut[sel | ((pk >> 20u) & 0xfu)],
                     lut[sel | ((pk >> 24u) & 0xfu)], lut[sel | ((pk >> 28u) & 0xfu)]);
            *((threadgroup char4*)(b_tg + r * 64 + c8)) = v0;
            *((threadgroup char4*)(b_tg + r * 64 + c8 + 4)) = v1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(int32_t(k0), int32_t(m0));
        op.run(mA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    cT.store(mC);
}
"#,
        "k",
        &[
            (m * k) as usize,
            (n * k / 2) as usize,
            (n * k / 16) as usize,
            4096,
            (m * n * 4) as usize,
        ],
        None,
        &params,
        [n / 64, m / 128, 1],
        [128, 1, 1],
        flops,
        f64::from(m * k + n * k / 2 + n * k / 16 + m * n * 4),
        10,
    );

    bench_kernel(
        &rt,
        "MPP DEV-A x TG-B F16 x FP8 (128x64x32 half-cT)",
        r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
static inline half4 decode_e4m3x4_h4(uint w) {
    uint4 b = uint4(w & 0xffu, (w >> 8u) & 0xffu, (w >> 16u) & 0xffu, w >> 24u);
    uint4 sign = (b & 0x80u) << 24u;
    uint4 em = b & 0x7fu;
    float4 norm = as_type<float4>(sign | ((em + 960u) << 20u));
    float4 sub = as_type<float4>(sign | as_type<uint4>(float4(em) * 0.001953125f));
    return half4(select(select(norm, sub, em < 8u), float4(0.0f), em == 127u));
}
struct P { uint M; uint N; uint K; };
kernel void k(device const half* a [[buffer(0)]], device const uchar* b [[buffer(1)]],
              device half* c [[buffer(2)]], device const float* s2 [[buffer(3)]],
              constant P& p [[buffer(4)]],
              uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half b_tg[64 * 32];
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device half*>(a), dextents<int32_t, 2>(p.K, p.M));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(b_tg, dextents<int32_t, 2>(32, 64));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tC(c, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(128, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    uint m0 = tgid.y * 128;
    uint n0 = tgid.x * 64;
    auto mA0 = tA.slice(0, int32_t(m0));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    for (uint k0 = 0; k0 < p.K; k0 += 32) {
        for (uint i = tid; i < 64 * 8; i += 128) {
            uint r = i >> 3;
            uint c4 = (i & 7) << 2;
            uint pk = *((device const uint*)(b + size_t(n0 + r) * p.K + k0 + c4));
            *((threadgroup half4*)(b_tg + r * 32 + c4)) = decode_e4m3x4_h4(pk);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(int32_t(k0), int32_t(m0));
        op.run(mA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto cOut = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + uint(idx[0]);
            cOut[i] = half((col < p.N) ? (cT[i] * s2[col]) : 0.0f);
        }
    }
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    cOut.store(mC);
}
"#,
        "k",
        &[
            (m * k * 2) as usize,
            (n * k) as usize,
            (m * n * 2) as usize,
            (n * 4) as usize,
        ],
        None,
        &params,
        [n / 64, m / 128, 1],
        [128, 1, 1],
        flops,
        f64::from(m * k * 2 + n * k + m * n * 2),
        10,
    );

    Ok(())
}
