//! Compile standalone CPU kernels without relying on a host prelude or dispatch.
#![cfg(all(feature = "backend-cpu-cpp", unix))]

use std::{env, fs, path::PathBuf, process::Command};

use laminar_core::{
    dsl::{TargetArch, emit_cpu},
    lang::parse_lam_single,
};

const COORDINATES: &str = r"
kernel coordinates(out y: u32) {
    block {
        let lane: u32 = warp_id() * 32u + lane_id();
        let index: u32 = bid_z() * 64u + lane;
        lane_if (index < 128u) {
            y[index] = tid_x() + 10u * tid_y() + 100u * tid_z() + 1000u * bdim_x();
        }
    }
    schedule { threads: [8, 4, 2], grid: [1, 1, 2] }
}
";

const ARITHMETIC: &str = r"
kernel arithmetic(out y: u32, param n: u32, param d: u32) {
    grid (((n + 2) / d - 1) * 2, 1, 1);
    block {
        let i: u32 = bid_x() * bdim_x() + tid_x();
        lane_if (i < 32u) { y[i] = i; }
    }
    schedule { threads: 4, grid: 3 }
}
";

#[test]
fn invalid_static_grid_expressions_fail_during_emission() -> anyhow::Result<()> {
    for expr in [
        "1 / 0",
        "n / 0",
        "1 / 2",
        "0 - 1",
        "4294967296",
        "y",
        "missing",
    ] {
        let source = ARITHMETIC.replace("((n + 2) / d - 1) * 2", expr);
        let program = parse_lam_single(&source)?;
        assert!(emit_cpu(&program, TargetArch::CpuNeon).is_err(), "{expr}");
    }
    Ok(())
}

const BLOCK_MEMORY: &str = r"
kernel block_memory(act x: u32, out y: u32, out bins: u32) {
    block {
        shared tile: [u32; 128] align 16;
        let i: u32 = tid_x();
        async_copy(tile[4u * i], x[16u * i], 16, align=static(16));
        async_commit();
        async_wait(0);
        sync(cta, shared);
        let reverse = vec_load<u32x4>(tile, 4u * (31u - i));
        vec_store<u32x4>(y, 4u * i, reverse);
        atomic_add(global, bins[i & 3u], i + 1u);
        lane_if i < 16u {
            vec_store<u32x4>(y, 128u + 4u * i, vec_load<u32x4>(x, 4u * i));
            let pair = vec_load<u32x2>(x, 2u * i + 64u);
            vec_store<u32x2>(y, 192u + 2u * i, pair);
            y[224u + i] = vec_extract<u32>(pair, 1);
        }
    }
    schedule { threads: 32; }
}
";

const GEMM: &str = r"
kernel project_f16() {
    schedule { threads: 128, tile: (16,16,16), load: cached_ca, }
    tiled_gemm(m=16, n=32, k=32, weight=f16, tile=(16,16,16)) {
        epilogue { relu(round_to(f16, acc) + 32) }
    }
}
";

const DRIVER: &str = r#"
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>

extern "C" void block_relu(const float*, float*, uint32_t);
extern "C" void transpose(const float*, float*, uint32_t, uint32_t);
extern "C" void coordinates(uint32_t*);
extern "C" void arithmetic(uint32_t*, uint32_t, uint32_t);
extern "C" void block_memory(const uint32_t*, uint32_t*, uint32_t*);

extern "C" void project_f16(const uint16_t*, const uint16_t*, uint16_t*, int, int, int);

static void check_block_memory() {
    constexpr uint32_t guard = 0xdeadbeef;
    alignas(16) uint32_t x[512], storage[4 + 240 + 16];
    uint32_t bins[] = {guard, 0, 0, 0, 0, guard};
    auto* y = storage + 4;
    std::fill_n(storage, 4 + 240 + 16, guard);
    // Different low bits above the exact integer range of float expose lossy conversions.
    for (uint32_t i = 0; i < 512; ++i) x[i] = 0x80000001u + i;
    block_memory(x, y, bins + 1);

    // Each lane reads all sixteen bytes copied by the opposite lane.
    uint32_t sums[4] = {};
    for (uint32_t i = 0; i < 32; ++i) {
        for (uint32_t j = 0; j < 4; ++j)
            assert(y[4 * i + j] == x[16 * (31 - i) + j]);
        sums[i % 4] += i + 1;
    }
    for (uint32_t i = 0; i < 4; ++i) assert(bins[1 + i] == sums[i]);
    // The nested load and the named pair together copy x[0..96].
    for (uint32_t i = 0; i < 96; ++i) assert(y[128 + i] == x[i]);
    for (uint32_t i = 0; i < 16; ++i) assert(y[224 + i] == x[65 + 2 * i]);
    assert(bins[0] == guard && bins[5] == guard);
    for (uint32_t i = 0; i < 4; ++i) assert(storage[i] == guard);
    for (uint32_t i = 0; i < 16; ++i) assert(y[240 + i] == guard);
}

static void check_gemm() {
    constexpr int m = 16, n = 32, k = 32;
    uint16_t a[m * k], b[n * k], c[m * n + 2] = {};
    c[0] = c[m * n + 1] = 123;
    // Use exactly representable BF16 inputs and positive/negative FP16 unit weights.
    for (int i = 0; i < m * k; ++i)
        a[i] = std::bit_cast<uint32_t>(float(i / k % 5 - 2)) >> 16;
    for (int j = 0; j < n * k; ++j) b[j] = j / k % 2 ? 0xbc00 : 0x3c00;
    project_f16(a, b, c + 1, m, n, k);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double dot = double(k) * (i % 5 - 2) * (j % 2 ? -1 : 1);
            auto bits = uint32_t(c[1 + i * n + j]) << 16;
            assert(std::bit_cast<float>(bits) == std::max(0.0, dot + 32.0));
        }
    }
    assert(c[0] == 123 && c[m * n + 1] == 123);
}

int main() {
    check_block_memory();
    check_gemm();
    constexpr uint32_t rows = 17, cols = 33;
    float x[rows * cols], y[rows * cols + 1];
    for (uint32_t i = 0; i < rows * cols; ++i) x[i] = float(i) - 64.0f;

    for (uint32_t n : {0u, 127u, 128u, 129u, 257u}) {
        std::fill_n(y, n + 1, -1.0f);
        block_relu(x, y, n);
        for (uint32_t i = 0; i < n; ++i) assert(y[i] == std::max(double(x[i]), 0.0));
        assert(y[n] == -1.0f);
    }

    std::fill_n(y, rows * cols + 1, -1000.0f);
    transpose(x, y, rows, cols);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < cols; ++c)
            assert(y[c * rows + r] == x[r * cols + c]);
    assert(y[rows * cols] == -1000.0f);

    uint32_t ids[128];
    std::fill_n(ids, 128, 999u);
    arithmetic(ids, 4, 0);  // Zero divisor.
    arithmetic(ids, 3, 2);  // Inexact division.
    arithmetic(ids, UINT32_MAX, 1);  // Extent cannot fit in u32.
    for (uint32_t id : ids) assert(id == 999u);
    arithmetic(ids, 4, 2);  // Four blocks, four lanes per block.
    for (uint32_t i = 0; i < 32; ++i) assert(ids[i] == (i < 16 ? i : 999u));

    std::fill_n(ids, 128, 999u);
    coordinates(ids);
    for (uint32_t i = 0; i < 128; ++i) {
        const uint32_t x = i % 8, y = i / 8 % 4, z = i / 32 % 2;
        assert(ids[i] == 8000 + 100 * z + 10 * y + x);
    }
}
"#;

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn standalone_cpu_executes_block_grids_and_tiled_gemm() -> anyhow::Result<()> {
    let Some(compiler) = ["clang++", "g++"]
        .into_iter()
        .find(|cmd| Command::new(cmd).arg("--version").output().is_ok())
    else {
        eprintln!("Skipping standalone CPU execution because no C++ compiler was found");
        return Ok(());
    };
    let path = env::temp_dir().join(format!("laminar_block_cpu_{}", std::process::id()));
    fs::create_dir(&path)?;
    let dir = Scratch(path);
    let mut build = Command::new(compiler);
    build
        .current_dir(&dir.0)
        .args(["-std=c++20", "-O3", "-pthread"]);
    for src in [
        include_str!("../../../examples/host/block_relu.lam"),
        include_str!("../../../examples/host/transpose.lam"),
        COORDINATES,
        ARITHMETIC,
        BLOCK_MEMORY,
        GEMM,
    ] {
        let kernel = parse_lam_single(src.split("\nfn main(").next().unwrap())?;
        let generated = emit_cpu(&kernel, TargetArch::CpuNeon)?;
        let file = format!("{}.cc", kernel.name);
        fs::write(dir.0.join(&file), generated.source)?;
        build.arg(file);
    }
    fs::write(dir.0.join("main.cc"), DRIVER)?;
    let output = build.args(["main.cc", "-o", "check"]).output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result = Command::new(dir.0.join("check"))
        .current_dir(&dir.0)
        .output()?;
    assert!(
        result.status.success(),
        "{}\n{}",
        result.status,
        String::from_utf8_lossy(&result.stderr)
    );
    Ok(())
}
