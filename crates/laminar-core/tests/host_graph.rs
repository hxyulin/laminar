//! Typed graph calls share the host pipeline and structured control flow.
use laminar_core::lang::host::{HostProgram, MatrixRef};

const RESIDUAL: &str = include_str!("../../../examples/host/residual_graph.lam");
const VECTOR: &str = "
graph gate<N: dim>(x: Tensor<[N], f32>, gain: Tensor<[N], f32>) -> Tensor<[N], f32> {
    let gated = silu_mul(x, gain);
    let residual = add(x, gated);
    let result = mul(residual, residual);
    return result;
}";

#[test]
fn graph_keeps_shape_and_ssa_dependencies() -> anyhow::Result<()> {
    let program = HostProgram::parse(RESIDUAL, "main")?;
    let printed = program.to_string();
    assert_eq!(HostProgram::parse(&printed, "main")?.to_string(), printed);
    assert!(program.flow().is_none());
    let stages = program.stages();
    assert_eq!(stages.len(), 3);
    assert_eq!(stages[0].inputs, [0]);
    assert_eq!(stages[1].inputs, [2, 1]);
    assert_eq!(stages[2].inputs, [0, 3]);
    for stage in stages {
        assert_eq!(stage.dispatch.graph.as_deref(), Some("residual"));
    }
    let exec = program.compile()?;
    let x = MatrixRef {
        shape: [2, 3],
        data: &[-2., 1., 0., 2., -3., 4.],
    };
    let gain = MatrixRef {
        shape: [2, 3],
        data: &[0., 2., 4., -1., 1., 3.],
    };
    assert_eq!(
        exec.run_matrices(&[x, gain], &[], &[])?,
        [-2., 3., 0., 0., -3., 16.]
    );
    assert!(
        exec.run_matrices(
            &[
                x,
                MatrixRef {
                    shape: [3, 2],
                    ..gain
                }
            ],
            &[],
            &[]
        )
        .is_err()
    );
    let empty = MatrixRef {
        shape: [2, 0],
        data: &[],
    };
    assert_eq!(
        exec.run_matrices(&[empty, empty], &[], &[])?,
        Vec::<f32>::new()
    );
    Ok(())
}

#[test]
fn graphs_inline_through_helpers_and_reuse_local_names() -> anyhow::Result<()> {
    let source = format!(
        "
    fn main(x:f32[N], y:f32[N]) -> Result<f32[N]> {{
        let cpu = Cpu::new()?;
        let gated = apply(&cpu, &x, &y)?;
        cpu.run(gate, &gated, &x)
    }}
    fn apply(dev:&Device, a:&f32[B], b:&f32[B]) -> Result<f32[B]> {{
        dev.run(gate, a, b)
    }}
    {VECTOR}"
    );
    let program = HostProgram::parse(&source, "main")?;
    assert_eq!(program.stages().len(), 6);
    assert!(
        program.stages()[..3]
            .iter()
            .all(|s| s.dispatch.helper.is_some())
    );
    assert_eq!(program.stages()[3].inputs, [4, 0]);
    let gate = |x: f32, y: f32| (x + x / (1. + (-x).exp()) * y).powi(2);
    let output = program
        .compile()?
        .run_with(&[&[-2., 1.], &[0.5, 1.]], &[])?;
    for (actual, expected) in output
        .iter()
        .zip([gate(gate(-2., 0.5), -2.), gate(gate(1., 1.), 1.)])
    {
        assert!((actual - expected).abs() < 1e-4);
    }
    Ok(())
}

#[test]
fn loop_rebinds_only_after_the_last_node() -> anyhow::Result<()> {
    let source = format!(
        "{VECTOR}
    fn main(x:f32[N], gain:f32[N], steps:u32) -> Result<f32[N]> {{
        let cpu = Cpu::new()?;
        let mut y = x;
        for step in 0..steps {{
            y = cpu.run(gate, &y, &gain)?;
        }}
        Ok(y)
    }}"
    );
    let exec = HostProgram::parse(&source, "main")?.compile()?;
    for (n, expected) in [(0, 2.), (1, 4.), (2, 16.)] {
        assert_eq!(
            exec.run_with_counts(&[&[2.], &[0.]], &[], &[n])?,
            [expected]
        );
    }
    Ok(())
}

#[test]
fn unused_input_still_binds_the_graph_extent() -> anyhow::Result<()> {
    let source = format!(
        "{}
    fn main(x:f32[N], n:u32) -> Result<f32[_]> {{
        let cpu = Cpu::new()?;
        let slice = x.slice(0..n)?;
        cpu.run(gate, &slice, &x)
    }}",
        VECTOR.replace("silu_mul(x, gain)", "mul(x, x)")
    );
    let exec = HostProgram::parse(&source, "main")?.compile()?;
    assert!(exec.run_with_counts(&[&[1., 2.]], &[], &[1]).is_err());
    assert_eq!(exec.run_with_counts(&[&[1., 2.]], &[], &[2])?, [4., 36.]);
    Ok(())
}

#[test]
fn reject_missing_coverage_and_invalid_graph_contracts() {
    for (from, to, reason) in [
        ("relu(x)", "gelu(x)", "unsupported host graph operator"),
        ("relu(x)", "missing(x)", "unknown graph operator"),
        ("relu(x)", "relu(gone)", "undefined SSA"),
        ("relu(x)", "relu(x, x)", "expects 1"),
        ("relu(x)", "relu(x, eps = 1.0)", "attributes"),
        ("let result =", "let positive =", "duplicate SSA"),
        ("return result", "return scaled", "final graph binding"),
        (
            "gain: Matrix<R, C>",
            "gain: state Matrix<R, C>",
            "activation",
        ),
        ("gain: Matrix<R, C>", "gain: Matrix<C, R>", "ordered shape"),
        ("Tensor<[R, C], f32>", "Tensor<[R, C], bf16>", "f32 vector"),
        (
            "cpu.run(residual, &x, &gain)",
            "cpu.run(residual, &x)",
            "2 tensor",
        ),
        (
            "cpu.run(residual, &x, &gain)",
            "cpu.run(residual, &x, gain)",
            "&gain",
        ),
        (
            "cpu.run(residual, &x, &gain)",
            "residual(&x, &gain)",
            "device.run",
        ),
        (
            "kernel relu(x: f32[R, C])",
            "kernel relu(x: f32[R, C], factor: f32)",
            "without scalar",
        ),
    ] {
        let src = RESIDUAL.replacen(from, to, 1);
        assert_ne!(src, RESIDUAL);
        let err = HostProgram::parse(&src, "main").unwrap_err();
        assert!(err.message.contains(reason), "{from} => {to}: {err}");
    }
    let unused = RESIDUAL
        .replace("relu(x)", "all_reduce(x)")
        .replace("cpu.run(residual, &x, &gain)", "cpu.run(relu, &x)");
    assert!(
        HostProgram::parse(&unused, "main")
            .unwrap_err()
            .message
            .contains("all_reduce")
    );
}

#[test]
fn equal_defaults_do_not_permit_axis_swaps_or_wrong_rank() {
    let source = RESIDUAL.replace("R: dim, C: dim", "R: dim = 8, C: dim = 8");
    for bad in [
        source.replace("gain: Matrix<R, C>", "gain: Matrix<C, R>"),
        source.replace("let scaled =", "let scaled: Matrix<C, R> ="),
        source.replace("-> Matrix<R, C>", "-> Matrix<C, R>"),
    ] {
        assert!(
            HostProgram::parse(&bad, "main")
                .unwrap_err()
                .message
                .contains("ordered shape")
        );
    }
    let wrong_rank = RESIDUAL.replace("f32[R, C]", "f32[N]").replace(
        "map r in 0..R, c in 0..C { max(x[r, c], 0.0) }",
        "map i in 0..N { max(x[i], 0.0) }",
    );
    assert!(
        HostProgram::parse(&wrong_rank, "main")
            .unwrap_err()
            .message
            .contains("matching rank")
    );
    let mismatch = format!(
        "{VECTOR}
        fn main(x:f32[R,C]) -> Result<f32[R,C]> {{
            let cpu = Cpu::new()?;
            cpu.run(gate, &x, &x)
        }}"
    );
    assert!(
        HostProgram::parse(&mismatch, "main")
            .unwrap_err()
            .message
            .contains("tensor rank")
    );
}
