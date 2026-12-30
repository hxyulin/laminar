//! Check affine producer/consumer relationships independent of source layout.
use laminar_core::lang::host::{HostProgram, MatrixRef};

const MIX: &str = include_str!("../../../examples/host/tile_mix.lam");
const DIST: &str = include_str!("../../../examples/host/squared_distance.lam");
const TRANSPOSE: &str = include_str!("../../../examples/host/transpose.lam");

#[test]
fn phases_can_change_layout_and_reuse_a_published_array() -> anyhow::Result<()> {
    for iterations in [1, 2, 3] {
        let source = MIX.replace("0u..2u", &format!("0u..{iterations}u"));
        let barriers = 1 + iterations * 2;
        let program = HostProgram::parse(&source, "main")?;
        let canonical = program.to_string();
        assert_eq!(
            HostProgram::parse(&canonical, "main")?.to_string(),
            canonical
        );
        assert_eq!(program.ir().barriers_per_tile(), barriers);
        assert_eq!(program.ir().shared_bytes(), 544);
        assert!(!program.ir().is_transpose());
        program.ir().kernel().validate()?;
        let data: Vec<_> = (-75_i16..78).map(f32::from).collect();
        let matrix = MatrixRef {
            shape: [9, 17],
            data: &data,
        };
        let expected: Vec<_> = data
            .iter()
            .map(|v| (0..iterations).fold(*v, |acc, _| acc * acc + v))
            .collect();
        assert_eq!(
            program.compile()?.run_matrices(&[matrix], &[], &[])?,
            expected
        );
    }
    Ok(())
}

#[test]
fn transposed_coordinates_preserve_user_arithmetic() -> anyhow::Result<()> {
    let source = TRANSPOSE
        .replace("x[row * cols + col]", "x[col + cols * row] * 2.0")
        .replace("tile[tx * 16u + ty];", "tile[ty + 16u * tx] + 1.0;");
    let program = HostProgram::parse(&source, "main")?;
    let input = MatrixRef {
        shape: [2, 3],
        data: &[1., 2., 3., 4., 5., 6.],
    };
    assert_eq!(
        program.compile()?.run_matrices(&[input], &[], &[])?,
        [3., 9., 5., 11., 7., 13.]
    );
    Ok(())
}

#[test]
fn reject_unproved_slots_and_conflicting_phases() {
    for (from, to, reason) in [
        ("0u..2u", "0u..0u", "iterations"),
        ("0u..2u", "0u..9u", "iterations"),
        ("sync(cta, shared);\n        }", "}", "final sync"),
        ("tx + ty * 9u", "tx + ty * 7u", "multiple lanes"),
        ("tx + ty * 9u", "tx + ty * 10u", "exceeds"),
        ("tx + ty * 9u", "tx * ty", "affine"),
        ("tx + ty * 9u", "tx * 4294967295u * 2u", "affine"),
        ("tx + ty * 9u", "tx + ty * 9u + bid_y()", "affine"),
        ("tx * 9u + ty", "tx * 8u + ty", "producer"),
        ("sync(cta, shared);", "", "sync(cta, shared)"),
        ("sync(cta, shared);", "sync(warp, shared);", "unconditional"),
        (
            "stage[slot] = x[row * cols + col]",
            "stage[slot] = squares[slot]",
            "initialization",
        ),
        (
            "stage[slot] = x[row * cols + col]",
            "stage[slot] = x[row * rows + col]",
            "stride",
        ),
        ("squares[ty * 8u + tx] =", "stage[reverse] =", "overwritten"),
        ("other_row < cols", "other_row < rows", "bounds"),
        ("y[row * cols + col]", "y[col * rows + row]", "stride"),
    ] {
        let source = MIX.replacen(from, to, 1);
        assert_ne!(source, MIX);
        let err = HostProgram::parse(&source, "main").unwrap_err();
        assert!(err.message.contains(reason), "{from} -> {to}: {err}");
    }
}

#[test]
fn contraction_checks_the_tile_back_edge_and_zero_padding() -> anyhow::Result<()> {
    let program = HostProgram::parse(DIST, "main")?;
    program.ir().kernel().validate()?;
    assert_eq!(program.ir().barriers_per_tile(), 2);
    let a = MatrixRef {
        shape: [2, 3],
        data: &[1., 2., 3., 4., 5., 6.],
    };
    let b = MatrixRef {
        shape: [3, 2],
        data: &[1., 3., 2., 2., 3., 1.],
    };
    assert_eq!(
        program.compile()?.run_matrices(&[a, b], &[], &[])?,
        [0., 8., 27., 35.]
    );
    for (from, to) in [
        ("p * 17u + ty", "p * 17u + tx"),
        ("sync(cta, shared);\n        }", "}"),
        ("acc = acc +", "acc = acc + 1.0 +"),
        ("= acc;", "= acc + 1.0;"),
        ("0u..16u", "1u..16u"),
    ] {
        let bad = DIST.replace(from, to);
        assert_ne!(bad, DIST);
        assert!(HostProgram::parse(&bad, "main").is_err(), "accepted {bad}");
    }
    Ok(())
}
