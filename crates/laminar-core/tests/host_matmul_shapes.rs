//! Matrix products bind three distinct axes before values reach a device.
use laminar_core::lang::host::{HostProgram, MatrixRef, OutputShape};

const SOURCE: &str = include_str!("../../../examples/host/matmul.lam");
const RUN: &str = "cpu.run(matmul, &a, &b, &mut c, M, N, K)?;";
const INPUTS: [MatrixRef<'static>; 2] = [
    MatrixRef {
        shape: [2, 3],
        data: &[1., 2., 3., 4., 5., 6.],
    },
    MatrixRef {
        shape: [3, 4],
        data: &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
    },
];

fn reject(source: &str, reason: &str) {
    let error = HostProgram::parse(source, "main").unwrap_err();
    assert!(error.message.contains(reason), "{error} in {source}");
}

#[test]
fn maps_and_copies_preserve_their_own_operands_through_control_flow() -> anyhow::Result<()> {
    let source = SOURCE
        .replace(
            RUN,
            "let mut lhs = a;
    lhs = cpu.map(&lhs, |v| v + 1.0)?;
    let rhs = cpu.zip(&b, &b, |x, y| x + y)?;
    cpu.run(matmul, &lhs, &rhs, &mut c, M, N, K)?;",
        )
        .replace(
            "Ok(c)",
            "if K == 3 { cpu.map(&c, |x| x + 1.0) } else { Ok(c) }",
        )
        .replace('M', "R")
        .replace('N', "C")
        .replace('K', "D");
    let program = HostProgram::parse(&source, "main")?;
    let printed = program.to_string();
    assert!(printed.contains("f32[R, D], b: f32[D, C]) -> Result<f32[R, C]>"));
    assert_eq!(HostProgram::parse(&printed, "main")?.to_string(), printed);
    assert!(program.is_matmul());
    assert_eq!(program.stages()[0].outputs(), &[OutputShape::Left]);
    assert_eq!(program.stages()[1].outputs(), &[OutputShape::Right]);
    assert!(program.stages()[2].is_matmul());
    assert_eq!(program.outputs(), &[OutputShape::Full]);
    let exec = program.compile()?;
    assert_eq!(
        exec.run_matrices(&INPUTS, &[], &[])?,
        [107., 125., 143., 161., 197., 233., 269., 305.]
    );
    reject(&source.replace("map(&lhs", "map(&b"), "original shape");
    reject(
        &source.replace("zip(&b, &b", "zip(&a, &b"),
        "equal tensor shapes",
    );
    Ok(())
}

#[test]
fn operands_and_result_bind_all_three_extents() -> anyhow::Result<()> {
    let source = SOURCE
        .replace("b: f32[K, N]", "b: f32[K, N], m: u32, n: u32, k: u32")
        .replace("M, N, K)?", "m, n, u32::try_from(k)?)?");
    let exec = HostProgram::parse(&source, "main")?.compile()?;
    for counts in [[4, 2, 3], [2, 3, 4], [2, 4, 2]] {
        assert!(exec.run_matrices(&INPUTS, &[], &counts).is_err());
    }
    let mut bad = INPUTS;
    bad[1].shape = [4, 3];
    assert!(exec.run_matrices(&bad, &[], &[2, 3, 3]).is_err());
    assert_eq!(
        exec.run_matrices(&INPUTS, &[], &[2, 4, 3])?,
        [38., 44., 50., 56., 83., 98., 113., 128.]
    );
    Ok(())
}

#[test]
fn operand_order_and_axis_identity_are_checked_before_launch() {
    for (from, to, reason) in [
        ("b: f32[K, N]", "b: f32[L, N]", "shared dimension"),
        ("b: f32[K, N]", "b: f32[K, M]", "shared dimension"),
        (
            "b: f32[K, N]",
            "b: f32[K, N], z: f32[M, K]",
            "shared dimension",
        ),
        ("Result<f32[M, N]>", "Result<f32[M, K]>", "result dimension"),
        ("Result<f32[M, N]>", "Result<f32[K, N]>", "result dimension"),
        ("Ok(c)", "Ok(a)", "return count or shape"),
        ("&a, &b", "&b, &a", "left operand"),
        ("&a, &b", "&a, &a", "right operand"),
        ("&a, &b", "&c, &b", "left operand"),
        ("&a, &b, &mut c", "&mut a, &b, &c", "expected `&mut`"),
        ("(M, N)?", "(M, K)?", "each entry dimension"),
        ("(M, N)?", "(N, M)?", "entry dimensions in order"),
        ("M, N, K)?", "M, K, N)?", "extents in order"),
        ("M, N, K)?", "M, N, N)?", "extents in order"),
        ("M, N, K)?", "M, N)?", "three u32 extents"),
        (RUN, "", "matrix multiplication dispatch"),
    ] {
        let source = SOURCE.replace(from, to);
        assert_ne!(source, SOURCE);
        reject(&source, reason);
    }
}

#[test]
fn only_the_product_can_enter_a_helper_or_named_map() -> anyhow::Result<()> {
    let source = format!(
        "{SOURCE}
        fn twice(dev: &Device, x: &f32[R, C]) -> Result<f32[R, C]> {{
            dev.map(x, |v| v + v)
        }}
        kernel rows(x: f32[R, C]) -> f32[R] {{
            reduce_rows r in 0..R, c in 0..C {{ sum(x[r, c]) }}
        }}"
    );
    reject(
        &source.replace("Ok(c)", "twice(&cpu, &b)"),
        "helper arguments",
    );
    reject(
        &source.replace("Ok(c)", "cpu.run(rows, &a)"),
        "multiplication operands",
    );
    let valid = source
        .replace("Result<f32[M, N]>", "Result<(f32[M, N], f32[M])>")
        .replace(
            "Ok(c)",
            "let x = twice(&cpu, &c)?; let y = cpu.run(rows, &c)?; Ok((x, y))",
        );
    let program = HostProgram::parse(&valid, "main")?;
    assert_eq!(program.outputs(), &[OutputShape::Full, OutputShape::Rows]);
    let values = program.compile()?.run_matrix_outputs(&INPUTS, &[], &[])?;
    assert_eq!(values[0], [76., 88., 100., 112., 166., 196., 226., 256.]);
    assert_eq!(values[1], [188., 422.]);
    Ok(())
}
