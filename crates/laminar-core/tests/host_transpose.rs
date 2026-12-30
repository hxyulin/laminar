//! A tile can have different active lanes on either side of the barrier.
use laminar_core::lang::host::{HostProgram, MatrixRef, OutputShape};

const SOURCE: &str = include_str!("../../../examples/host/transpose.lam");

#[test]
fn transpose_swaps_axes_even_on_asymmetric_tails() -> anyhow::Result<()> {
    let program = HostProgram::parse(SOURCE, "main")?;
    assert_eq!(program.to_string(), SOURCE);
    let ir = program.ir();
    assert!(ir.is_transpose());
    assert_eq!(ir.shared_bytes(), 1024);
    assert_eq!(ir.outputs(), &[OutputShape::Transposed]);
    ir.kernel().validate()?;
    let plan = ir.plan_matrix_for([17, 33])?;
    assert_eq!(plan.block, [16, 16, 1]);
    assert_eq!(plan.grid, [3, 2, 1]);
    let exec = program.compile()?;
    for [rows, cols] in [
        [17, 33],
        [33, 17],
        [1, 19],
        [19, 1],
        [16, 16],
        [0, 17],
        [33, 0],
    ] {
        let input: Vec<_> = (0..u16::try_from(rows * cols)?).map(f32::from).collect();
        let mut expected = vec![0.; input.len()];
        for row in 0..rows {
            for col in 0..cols {
                expected[col * rows + row] = input[row * cols + col];
            }
        }
        let matrix = MatrixRef {
            shape: [rows, cols],
            data: &input,
        };
        assert_eq!(exec.run_matrices(&[matrix], &[], &[])?, expected);
    }
    Ok(())
}

#[test]
fn proof_uses_bindings_and_the_declared_tile_size() -> anyhow::Result<()> {
    for side in [1, 3, 32] {
        let source = SOURCE
            .replace("256", &(side * side).to_string())
            .replace("16", &side.to_string())
            .replace("tx", "horizontal")
            .replace("ty", "vertical")
            .replace("col", "column")
            .replace("tile", "scratch");
        let program = HostProgram::parse(&source, "main")?;
        assert_eq!(program.ir().shared_bytes(), side * side * 4);
        let matrix = MatrixRef {
            shape: [2, 3],
            data: &[1., 2., 3., 4., 5., 6.],
        };
        assert_eq!(
            program.compile()?.run_matrices(&[matrix], &[], &[])?,
            [1., 4., 2., 5., 3., 6.]
        );
    }
    Ok(())
}

#[test]
fn reject_unproved_shared_access_or_missing_synchronization() {
    for (from, to) in [
        ("sync(cta, shared);", ""),
        ("sync(cta, shared);", "sync(warp, shared);"),
        ("sync(cta, shared);", "sync(cta, global);"),
        (
            "sync(cta, shared);",
            "lane_if (tx < 8u) { sync(cta, shared); }",
        ),
        (
            "sync(cta, shared);",
            "sync(cta, shared); sync(cta, shared);",
        ),
        (
            "shared tile: [f32; 256];",
            "shared tile: [f32; 256]; shared spare: [f32; 1];",
        ),
        ("f32; 256", "u32; 256"),
        ("256", "255"),
        ("256", "257"),
        ("tile", "tx"),
        ("tid_y()", "tid_x()"),
        ("row < rows && ", ""),
        ("out_col < rows", "out_col < cols"),
        ("out_row < cols", "out_row <= cols"),
        ("bid_x() * 16u + ty", "bid_y() * 16u + ty"),
        ("ty * 16u + tx", "tx * 16u + ty"),
        ("tx * 16u + ty", "ty * 16u + tx"),
        ("tx * 16u + ty", "tx * 16u + ty + 1u"),
        ("row * cols + col", "row * rows + col"),
        ("out_row * rows + out_col", "out_row * cols + out_col"),
        ("x[row * cols + col]", "tile[tx]"),
        ("out y", "state y"),
        ("16", "33"),
    ] {
        let source = SOURCE.replace(from, to);
        assert_ne!(source, SOURCE);
        assert!(
            HostProgram::parse(&source, "main").is_err(),
            "accepted {source}"
        );
    }
    let rectangular = SOURCE
        .replace("rows, 16", "rows, 8")
        .replace("[16, 16", "[16, 8")
        .replace("256", "128");
    assert!(HostProgram::parse(&rectangular, "main").is_err());
}

#[test]
#[cfg(feature = "backend-metal")]
fn metal_retains_one_threadgroup_memory_barrier() -> anyhow::Result<()> {
    let source = SOURCE.replace("Cpu::new()", "Gpu::new(0)");
    let (msl, _) = HostProgram::parse(&source, "main")?.ir().emit_metal()?;
    assert_eq!(msl.matches("threadgroup_barrier(").count(), 1, "{msl}");
    assert!(msl.contains("mem_flags::mem_threadgroup"), "{msl}");
    Ok(())
}
