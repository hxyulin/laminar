//! Keep logical axes through binding, then launch contiguous pointwise work.
use laminar_core::lang::host::{HostProgram, Launch, MatrixRef, Pipeline, Stage, plan_matrix};

const MATRIX: &str = include_str!("../../../examples/host/matrix.lam");
const ZIP: &str = include_str!("../../../examples/host/matrix_zip.lam");

#[test]
fn plans_check_each_axis_then_product_and_stride() -> anyhow::Result<()> {
    let program = HostProgram::parse(MATRIX, "main")?;
    assert_eq!(program.to_string(), MATRIX);
    let exec = program.compile()?;
    assert!(exec.plan(6).is_err());
    assert!(exec.run(&[0.; 6]).is_err());
    let launch = exec.plan_matrix([3, 86])?;
    assert_eq!(launch.len, 258);
    assert_eq!(launch.bytes_per_buffer, 1032);
    assert_eq!(launch.grid, [2, 1, 1]);
    for shape in [[0, 0], [0, 12], [12, 0], [u32::MAX as usize, 0]] {
        assert_eq!(exec.plan_matrix(shape)?.grid, [0, 1, 1]);
    }
    for shape in [[65536, 65536], [u32::MAX as usize, 1], [usize::MAX, 2]] {
        assert!(plan_matrix(shape).is_err(), "{shape:?}");
    }
    if usize::BITS > 32 {
        assert!(plan_matrix([0, usize::MAX]).is_err());
    }
    let vector =
        HostProgram::parse(include_str!("../../../examples/host/map.lam"), "main")?.compile()?;
    assert!(vector.plan_matrix([2, 3]).is_err());
    assert!(
        vector
            .run_matrices(
                &[MatrixRef {
                    shape: [2, 3],
                    data: &[1.; 6]
                }],
                &[],
                &[]
            )
            .is_err()
    );
    Ok(())
}

struct NeverDispatch;

impl Stage for NeverDispatch {
    fn execute(&self, _: Launch, _: &[&[f32]], _: &[f32]) -> anyhow::Result<Vec<f32>> {
        panic!("invalid or empty matrices must never reach a device")
    }
}

#[test]
fn zip_checks_both_axes_before_any_dispatch() -> anyhow::Result<()> {
    let p = HostProgram::parse(ZIP, "main")?;
    assert_eq!(p.to_string(), ZIP);
    let exec = Pipeline::compile_with(&p, |_| Ok(NeverDispatch))?;
    let input = |shape| MatrixRef {
        shape,
        data: &[1.; 6],
    };
    let empty = |shape| MatrixRef { shape, data: &[] };
    for matrices in [
        [input([2, 3]), input([3, 2])],
        [empty([0, 2]), empty([0, 3])],
        [empty([2, 0]), empty([0, 2])],
        [input([2, 3]), empty([2, 3])],
        [input([2, 2]), input([2, 2])],
    ] {
        assert!(exec.run_matrices(&matrices, &[2.], &[]).is_err());
    }
    assert_eq!(
        exec.run_matrices(&[empty([0, 2]); 2], &[2.], &[])?,
        Vec::<f32>::new()
    );
    assert!(exec.run_with(&[&[1.; 6][..]; 2], &[2.]).is_err());
    Ok(())
}

#[test]
fn kernel_and_helper_ranks_cannot_be_erased_by_inlining() -> anyhow::Result<()> {
    let source = MATRIX.replace("cpu.run(twice, &x)", "apply(&cpu, &x)")
        + "fn apply(dev: &Device, z: &f32[A, B]) -> Result<f32[A, B]> { dev.run(twice, z) }";
    let p = HostProgram::parse(&source, "main")?;
    let x = MatrixRef {
        shape: [2, 2],
        data: &[3., -2., 0., 1.],
    };
    assert_eq!(
        p.compile()?.run_matrices(&[x], &[], &[])?,
        [6., -4., 0., 2.]
    );
    for bad in [
        source.replace("A, B", "A"),
        MATRIX.replace(
            "fn main(x: f32[R, C]) -> Result<f32[R, C]>",
            "fn main(x: f32[N]) -> Result<f32[N]>",
        ),
        MATRIX.replace("let cpu", "let part = x.slice(0..1)?; let cpu"),
    ] {
        let err = HostProgram::parse(&bad, "main").unwrap_err();
        assert!(err.message.contains("rank"), "{err}");
    }
    Ok(())
}

#[test]
fn empty_shapes_still_bind_the_row_and_column_symbols() -> anyhow::Result<()> {
    let p = HostProgram::parse(
        "fn main(x: f32[R, C], y: f32[R, C]) -> Result<f32[R, C]> {
            if R == 0 {
                if C == 5 { Ok(x) } else { Ok(y) }
            } else {
                let gpu = Gpu::new(7)?;
                gpu.map(&x, |v| v)
            }
        }",
        "main",
    )?;
    let exec = p.compile()?;
    let empty = |shape| MatrixRef { shape, data: &[] };
    assert_eq!(
        exec.run_matrices(&[empty([0, 5]); 2], &[], &[])?,
        Vec::<f32>::new()
    );
    let err = exec
        .run_matrices(&[empty([5, 0]); 2], &[], &[])
        .unwrap_err();
    assert!(err.to_string().contains("Gpu::new(7)"));
    let err = exec
        .run_matrices(&[empty([5, 0]), empty([0, 5])], &[], &[])
        .unwrap_err();
    assert!(err.to_string().contains("shape"));
    Ok(())
}
