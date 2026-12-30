//! A product tile spans two shared buffers and two workgroup barriers.
use laminar_core::lang::host::{HostProgram, MatrixRef};

const SOURCE: &str = include_str!("../../../examples/host/matmul.lam");

#[test]
fn product_has_a_checked_block_and_equivalent_scalar_kernel() -> anyhow::Result<()> {
    let program = HostProgram::parse(SOURCE, "main")?;
    assert_eq!(program.to_string(), SOURCE);
    let ir = program.ir();
    assert!(ir.is_matmul());
    assert!(!ir.is_transpose());
    assert_eq!(ir.shared_bytes(), 2 * 256 * 4);
    assert_eq!(ir.tile(), Some([16, 16]));
    ir.kernel().validate()?;
    let launch = ir.plan_matmul_for([17, 33, 19])?;
    assert_eq!(launch.block, [16, 16, 1]);
    assert_eq!(launch.grid, [3, 2, 1]);
    assert_eq!(launch.bytes_per_buffer, 17 * 33 * 4);
    Ok(())
}

#[test]
fn renamed_tiles_and_repeated_k_tails_match_reference() -> anyhow::Result<()> {
    for side in [1, 3, 16, 32] {
        let source = SOURCE
            .replace("256", &(side * side).to_string())
            .replace("16", &side.to_string())
            .replace("lhs", "left")
            .replace("rhs", "right")
            .replace("acc", "sum")
            .replace("inner", "depth")
            .replace("tx", "horizontal")
            .replace("ty", "vertical");
        let program = HostProgram::parse(&source, "main")?;
        assert_eq!(program.ir().shared_bytes(), 2 * side * side * 4);
        let exec = program.compile()?;
        for [m, n, k] in [[2, 5, 7], [5, 3, 35], [7, 2, 0], [0, 5, 1], [2, 0, 1]] {
            let a: Vec<_> = (0..i16::try_from(m * k)?)
                .map(|i| f32::from(i % 13 - 6))
                .collect();
            let b: Vec<_> = (0..i16::try_from(k * n)?)
                .map(|i| f32::from(i % 7 - 3))
                .collect();
            let inputs = [
                MatrixRef {
                    shape: [m, k],
                    data: &a,
                },
                MatrixRef {
                    shape: [k, n],
                    data: &b,
                },
            ];
            let result = exec.run_matrices(&inputs, &[], &[])?;
            assert_eq!(result.len(), m * n);
            for i in 0..m {
                for j in 0..n {
                    let expected = (0..k)
                        .map(|p| f64::from(a[i * k + p]) * f64::from(b[p * n + j]))
                        .fold(0.0_f64, |acc, term| acc + term);
                    assert_eq!(
                        f64::from(result[i * n + j]).to_bits(),
                        expected.to_bits(),
                        "tile {side}, axes {m}, {n}, {k}, element {i}, {j}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn reject_incomplete_shared_tile_or_output_proofs() {
    for (from, to) in [
        ("param inner: u32,", ""),
        ("act b: f32,", ""),
        ("act b", "state b"),
        ("shared lhs: [f32; 256];", ""),
        ("rhs: [f32; 256]", "rhs: [f32; 255]"),
        ("lhs: [f32; 256]", "lhs: [u32; 256]"),
        ("rhs", "lhs"),
        ("rhs: [f32; 256];", "rhs: [f32; 256] offset 0;"),
        ("let ty: u32 = tid_y()", "let ty: u32 = tid_x()"),
        ("let acc: f32 = 0.0", "let acc: f32 = 1.0"),
        ("inner / 16u", "inner / 15u"),
        ("inner % 16u != 0u", "inner % 16u == 0u"),
        ("for_uniform t", "lane_for t"),
        ("ka < inner", "ka <= inner"),
        ("kb < inner", "kb < cols"),
        ("t * 16u + ty", "t * 16u + tx"),
        ("row * inner + ka", "row * cols + ka"),
        ("kb * cols + col", "kb * inner + col"),
        ("lhs[ty * 16u + tx] = 0.0;", ""),
        ("rhs[ty * 16u + tx] = 0.0", "rhs[ty * 16u + tx] = 1.0"),
        ("lhs[ty * 16u + tx]", "lhs[tx * 16u + ty]"),
        ("sync(cta, shared);", "sync(warp, shared);"),
        ("sync(cta, shared);", ""),
        ("sync(cta, shared);\n        }", "}"),
        ("lane_for p in 0u..16u", "lane_for p in 0u..17u"),
        ("lhs[ty * 16u + p]", "lhs[ty * 16u + tx]"),
        ("rhs[p * 16u + tx]", "rhs[p * 16u + ty]"),
        ("acc = acc +", "acc ="),
        ("row < rows && col < cols", "row < rows"),
        ("row * cols + col", "row * inner + col"),
    ] {
        let bad = SOURCE.replacen(from, to, 1);
        assert_ne!(bad, SOURCE);
        assert!(HostProgram::parse(&bad, "main").is_err(), "accepted {bad}");
    }
    let rectangular = SOURCE
        .replace("rows, 16", "rows, 8")
        .replace("[16, 16", "[16, 8")
        .replace("256", "128");
    assert!(HostProgram::parse(&rectangular, "main").is_err());
}

#[test]
#[cfg(feature = "backend-metal")]
fn both_barriers_fence_threadgroup_memory() -> anyhow::Result<()> {
    let source = SOURCE.replace("Cpu::new()", "Gpu::new(0)");
    let (msl, _) = HostProgram::parse(&source, "main")?.ir().emit_metal()?;
    assert_eq!(msl.matches("threadgroup_barrier(").count(), 2, "{msl}");
    assert_eq!(
        msl.matches("mem_flags::mem_threadgroup").count(),
        2,
        "{msl}"
    );
    Ok(())
}
