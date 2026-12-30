//! Matrix axis order is checked before the runtime provides any extents.
use laminar_core::lang::host::{HostProgram, MatrixRef, OutputShape};

const TRANSPOSE: &str = include_str!("../../../examples/host/transpose.lam");

fn reject(source: &str, reason: &str) {
    let error = HostProgram::parse(source, "main").unwrap_err();
    assert!(error.message.contains(reason), "{error} in {source}");
}

#[test]
fn copies_callbacks_and_control_flow_preserve_axis_order() -> anyhow::Result<()> {
    let source = TRANSPOSE
        .replace("Result<f32[C, R]>", "Result<(f32[C, R], f32[R, C])>")
        .replace(
            "Ok(y)",
            "let mut z = y;
    for i in 0..2 {
        z = cpu.map(&z, |a| a + 1.0)?;
    }
    if R == 2 {
        let w = cpu.zip(&z, &y, |a, b| a + b)?;
        Ok((w, x))
    } else {
        Ok((z, x))
    }",
        );
    let program = HostProgram::parse(&source, "main")?;
    assert_eq!(program.to_string(), source);
    assert_eq!(
        program.outputs(),
        &[OutputShape::Transposed, OutputShape::Full]
    );
    assert_eq!(program.stages().len(), 3);
    for (index, stage) in program.stages().iter().enumerate() {
        assert_eq!(stage.outputs(), &[OutputShape::Transposed]);
        assert_eq!(stage.is_transpose(), index == 0);
    }
    let exec = program.compile()?;
    let data = [1., 2., 3., 4., 5., 6.];
    for (shape, expected) in [
        ([2, 3], vec![4., 10., 6., 12., 8., 14.]),
        ([3, 2], vec![3., 5., 7., 4., 6., 8.]),
    ] {
        let input = MatrixRef { shape, data: &data };
        assert_eq!(
            exec.run_matrix_outputs(&[input], &[], &[])?,
            [expected, data.to_vec()]
        );
    }
    reject(
        &source.replace("Ok((z, x))", "Ok((x, z))"),
        "return count or shape",
    );
    reject(&source.replace("map(&z", "map(&x"), "original shape");
    reject(
        &source.replace("zip(&z, &y", "zip(&z, &x"),
        "equal tensor shapes",
    );
    Ok(())
}

#[test]
fn axes_remain_distinct_even_on_a_square_path() -> anyhow::Result<()> {
    let source = TRANSPOSE
        .replace("C, R", "N, M")
        .replace("R, C", "M, N")
        .replace(
            "Ok(y)",
            "if M == 2 { if N == 2 { cpu.map(&y, |v| v) } else { Ok(y) } } else { Ok(y) }",
        );
    let program = HostProgram::parse(&source, "main")?;
    let printed = program.to_string();
    assert!(printed.contains("Result<f32[N, M]>"));
    assert_eq!(HostProgram::parse(&printed, "main")?.to_string(), printed);
    let input = MatrixRef {
        shape: [2, 2],
        data: &[1., 2., 3., 4.],
    };
    assert_eq!(
        program.compile()?.run_matrices(&[input], &[], &[])?,
        [1., 3., 2., 4.]
    );
    reject(&source.replace("map(&y", "map(&x"), "return count or shape");
    Ok(())
}

#[test]
fn buffers_require_the_declared_input_and_output_axis_order() {
    for (from, to, reason) in [
        ("(C, R)?", "(R, C)?", "reverse order"),
        ("(C, R)?", "(C, C)?", "each entry dimension"),
        ("(C, R)?", "(C)?", "each entry dimension"),
        ("&mut y, R, C", "&mut y, C, R", "extents in order"),
        (
            "Result<f32[C, R]>",
            "Result<f32[R, C]>",
            "return count or shape",
        ),
        (
            "Result<f32[C, R]>",
            "Result<f32[R]>",
            "return count or shape",
        ),
        (
            "cpu.run(transpose, &x",
            "let mut z = y; cpu.run(transpose, &z",
            "entry dimensions in order",
        ),
    ] {
        reject(&TRANSPOSE.replace(from, to), reason);
    }
}

#[test]
fn named_calls_cannot_erase_swapped_axes_or_promote_a_row_vector() {
    let source = format!(
        "{TRANSPOSE}
        fn first(dev: &Device, a: &f32[A, B], b: &f32[A, B]) -> Result<f32[A, B]> {{
            dev.map(a, |v| v)
        }}
        kernel twice(x: f32[N]) -> f32[N] {{
            map i in 0..N {{ x[i] + x[i] }}
        }}
        kernel row_sums(x: f32[R, C]) -> f32[R] {{
            reduce_rows r in 0..R, c in 0..C {{ sum(x[r, c]) }}
        }}"
    );
    let full = source.replace("Result<f32[C, R]>", "Result<f32[R, C]>");
    reject(
        &full.replace("Ok(y)", "first(&cpu, &x, &y)"),
        "helper arguments",
    );
    for name in ["twice", "row_sums"] {
        reject(
            &full.replace("Ok(y)", &format!("cpu.run({name}, &y)")),
            "transposed matrices",
        );
    }
    reject(
        &source.replace(
            "cpu.run(transpose, &x",
            "let z = cpu.run(row_sums, &x)?; cpu.run(transpose, &z",
        ),
        "entry dimensions in order",
    );
}
