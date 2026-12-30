//! The host owns complete results and checks them before exposing any field.
use laminar_core::lang::host::{
    FlowBackend, FlowExecutable, HostIr, HostProgram, Launch, MatrixRef, OpenDevice, OutputShape,
};

const SPLIT: &str = include_str!("../../../examples/host/split_sign.lam");
const NORM: &str = include_str!("../../../examples/host/normalize.lam");
const SUM: &str = include_str!("../../../examples/host/row_sums.lam");
const BUFFER: &str = include_str!("../../../examples/host/rectify_into.lam");

#[test]
fn examples_round_trip_and_fields_follow_the_return_expression() -> anyhow::Result<()> {
    for src in [SPLIT, NORM, SUM, BUFFER] {
        assert_eq!(HostProgram::parse(src, "main")?.to_string(), src);
    }
    let src = SPLIT.replace("Ok((positive, negative))", "Ok((negative, positive))");
    let p = HostProgram::parse(&src, "main")?;
    assert_eq!(p.stages().len(), 1);
    let exec = p.compile()?;
    assert!(exec.run(&[-1., 2.]).is_err());
    assert_eq!(
        exec.run_outputs(&[&[-1., 2.]], &[], &[])?,
        [vec![1., 0.], vec![0., 2.]]
    );
    Ok(())
}

#[test]
fn a_row_result_can_feed_a_vector_kernel_and_a_callback() -> anyhow::Result<()> {
    let src = NORM.replace(
        "cpu.run(normalize, &x, eps)",
        "
        let (data, inv) = cpu.run(normalize, &x, eps)?;
        let scaled = cpu.run(scale, &inv, eps)?;
        let y = cpu.map(&scaled, |v| v + 1.0)?;
        Ok((data, y))",
    ) + "
        kernel scale(x: f32[N], gain: f32) -> f32[N] {
            map i in 0..N { x[i] * gain }
        }";
    let p = HostProgram::parse(&src, "main")?;
    assert_eq!(p.outputs(), &[OutputShape::Full, OutputShape::Rows]);
    let x = MatrixRef {
        shape: [2, 3],
        data: &[1.; 6],
    };
    assert_eq!(
        p.compile()?.run_matrix_outputs(&[x], &[3.], &[])?,
        [vec![0.5; 6], vec![2.5; 2]]
    );
    Ok(())
}

#[test]
fn reject_mismatched_fields_borrows_and_calls() {
    for bad in [
        SPLIT.replace("let (positive, negative)", "let positive"),
        SPLIT.replace("let (positive, negative)", "let (positive, positive)"),
        SPLIT.replace("Ok((positive, negative))", "Ok((positive, positive))"),
        SPLIT.replace("Ok((positive, negative))", "Ok(positive)"),
        NORM.replace("Result<(f32[R, C], f32[R])>", "Result<(f32[R], f32[R, C])>"),
        NORM.replace("v * inv, inv", "v * inv, v"),
        NORM.replace("&x, eps)", "&x, &eps)"),
        NORM.replace("&x, eps)", "&x)"),
        NORM.replace(
            "cpu.run(normalize, &x, eps)",
            "
            let (y, inv) = cpu.run(normalize, &x, eps)?;
            let z = cpu.zip(&y, &inv, |a, b| a + b)?;
            Ok((z, inv))",
        ),
        BUFFER.replace("&x, &mut y", "&y, &mut y"),
        BUFFER.replace("&mut y", "&mut x"),
        BUFFER.replace("&mut y", "&y"),
        BUFFER.replace("cpu.run", "let view = y.slice(0..N)?; cpu.run"),
        BUFFER.replace("zeros::<f32>(N)", "zeros::<f32>(x)"),
        BUFFER.replace("cpu.run", "let rectify_into = Cpu::new()?; cpu.run"),
    ] {
        assert!(HostProgram::parse(&bad, "main").is_err(), "accepted {bad}");
    }
}

#[test]
fn check_columns_and_epsilon_only_on_the_reached_path() -> anyhow::Result<()> {
    let exec = HostProgram::parse(NORM, "main")?.compile()?;
    for eps in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(
            exec.run_matrix_outputs(
                &[MatrixRef {
                    shape: [0, 1],
                    data: &[]
                }],
                &[eps],
                &[]
            )
            .is_err()
        );
    }
    let src = NORM
        .replace("Result<(f32[R, C], f32[R])>", "Result<f32[R, C]>")
        .replace(
            "cpu.run(normalize, &x, eps)",
            "
        if C == 0 { Ok(x) } else {
            let (y, inv) = cpu.run(normalize, &x, eps)?;
            Ok(y)
        }",
        );
    let exec = HostProgram::parse(&src, "main")?.compile()?;
    assert_eq!(
        exec.run_matrices(
            &[MatrixRef {
                shape: [3, 0],
                data: &[]
            }],
            &[-1.],
            &[]
        )?,
        Vec::<f32>::new()
    );
    Ok(())
}

struct Probe(Vec<Vec<f32>>);

impl FlowBackend for Probe {
    fn discover(&mut self) -> anyhow::Result<Vec<u64>> {
        unreachable!()
    }
    fn open(&mut self, _: OpenDevice, _: Option<u64>) -> anyhow::Result<()> {
        Ok(())
    }
    fn max_buffer_length(&self, _: OpenDevice) -> anyhow::Result<usize> {
        unreachable!()
    }
    fn dispatch(
        &mut self,
        _: usize,
        _: &HostIr,
        _: Launch,
        _: &[&[f32]],
        _: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        panic!("unexpected single dispatch")
    }
    fn dispatch_many(
        &mut self,
        _: usize,
        _: &HostIr,
        launch: Launch,
        _: &[&[f32]],
        _: &[f32],
        _: [u32; 2],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        assert_eq!(launch.grid, [2, 1, 1]);
        Ok(std::mem::take(&mut self.0))
    }
}

#[test]
fn reject_partial_results_and_bad_extents_before_publishing() -> anyhow::Result<()> {
    let p = HostProgram::parse(NORM, "main")?;
    let x = MatrixRef {
        shape: [2, 3],
        data: &[1.; 6],
    };
    for fields in [
        vec![vec![0.; 6]],
        vec![vec![0.; 6], vec![0.; 6]],
        vec![vec![0.; 2], vec![0.; 6]],
    ] {
        let exec = FlowExecutable::new(&p, Probe(fields));
        assert!(exec.run_matrix_outputs(&[x], &[1.], &[]).is_err());
    }
    let p = HostProgram::parse(&BUFFER.replace("u32::try_from(N)?", "1"), "main")?;
    let exec = FlowExecutable::new(&p, Probe(vec![]));
    assert!(exec.run_with_counts(&[&[1., 2.]], &[], &[]).is_err());
    Ok(())
}

#[test]
fn tuples_respect_view_lengths_and_buffers_require_full_coverage() -> anyhow::Result<()> {
    let window = "let w = x.slice(1..N)?; let cpu";
    let src = SPLIT
        .replace("let cpu", window)
        .replace("split_sign, &x", "split_sign, &w")
        .replace("Result<(f32[N], f32[N])>", "Result<(f32[_], f32[_])>");
    let exec = HostProgram::parse(&src, "main")?.compile()?;
    assert_eq!(
        exec.run_outputs(&[&[10., -2., 3.]], &[], &[])?,
        [vec![0., 3.], vec![2., 0.]]
    );
    let src = BUFFER
        .replace("let cpu", window)
        .replace("rectify_into, &x", "rectify_into, &w");
    let p = HostProgram::parse(&src, "main")?;
    let exec = FlowExecutable::new(&p, Probe(vec![]));
    assert!(exec.run_with_counts(&[&[10., -2., 3.]], &[], &[]).is_err());
    Ok(())
}

#[test]
fn replacing_a_dispatch_also_replaces_its_output_layout() -> anyhow::Result<()> {
    let stats = SUM
        .replace("f32[R]", "(f32[R], f32[R])")
        .replace("sum(x[r, c])", "(sum(x[r, c]), sum(x[r, c] * x[r, c]))");
    let mut stage = HostProgram::parse(&stats, "main")?.ir().clone();
    assert_eq!(stage.outputs(), &[OutputShape::Rows, OutputShape::Rows]);
    let norm = HostProgram::parse(NORM, "main")?;
    stage.dispatch = norm.ir().dispatch.clone();
    assert_eq!(stage.outputs(), &[OutputShape::Full, OutputShape::Rows]);
    assert_eq!(stage.epsilon(), Some(0));
    Ok(())
}
