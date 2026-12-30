//! Exercise workgroup-shared transposition on Keel and Metal.
use laminar_core::lang::host::{Device, HostProgram, MatrixRef, OutputShape};
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

const TRANSPOSE: &str = include_str!("../../../examples/host/transpose.lam");

fn on_devices(
    source: &str,
    entry: &str,
    check: impl Fn(&HostProgram, &HostExecutable) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    for (constructor, device) in [("Cpu::new()", Device::Cpu), ("Gpu::new(0)", Device::Gpu(0))] {
        let program = HostProgram::parse(&source.replace("Cpu::new()", constructor), entry)?;
        assert_eq!(program.device(), device);
        if device == Device::Gpu(0)
            && std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1")
            && (!MetalRuntime::is_available(&KernelCache::default_dir()?)
                || program.ir().emit_metal().is_err_and(|err| {
                    err.root_cause().to_string()
                        == "Metal emission requires laminar-core/backend-metal"
                }))
        {
            continue;
        }
        check(&program, &HostExecutable::compile(&program)?)?;
    }
    Ok(())
}

fn check_transpose(input: MatrixRef<'_>, output: &[f32]) {
    let [rows, cols] = input.shape;
    assert_eq!(output.len(), rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            assert_eq!(
                output[col * rows + row].to_bits(),
                input.data[row * cols + col].to_bits(),
                "input [{row}, {col}] of {rows} x {cols}"
            );
        }
    }
}

#[test]
fn shared_tiles_transpose_rectangles_and_reuse_executables() -> anyhow::Result<()> {
    on_devices(TRANSPOSE, "main", |program, exec| {
        assert_eq!(program.outputs(), &[OutputShape::Transposed]);
        let mut data: Vec<_> = (-1000_i16..1000).map(f32::from).collect();
        data[1000] = -0.;
        for shape @ [rows, cols] in [
            [0, 0],
            [0, 17],
            [9, 0],
            [1, 1],
            [1, 33],
            [33, 1],
            [16, 16],
            [16, 48],
            [17, 32],
            [33, 49],
            [49, 33],
            [0, 17],
            [33, 49],
        ] {
            let launch = exec.plan_matrix(shape)?;
            assert_eq!(launch.block, [16, 16, 1]);
            assert_eq!(launch.len as usize, rows * cols);
            if launch.len == 0 {
                assert!(launch.grid.contains(&0));
            } else {
                assert_eq!(
                    launch.grid,
                    [
                        u32::try_from(cols)?.div_ceil(16),
                        u32::try_from(rows)?.div_ceil(16),
                        1
                    ]
                );
            }
            let input = MatrixRef {
                shape,
                data: &data[..rows * cols],
            };
            check_transpose(input, &exec.run_matrices(&[input], &[], &[])?);
            // A repeated shape must observe the current input.
            data.rotate_left(1);
        }
        Ok(())
    })
}

#[test]
fn non_power_of_two_tile_uses_the_scheduled_stride() -> anyhow::Result<()> {
    let source = TRANSPOSE.replace("256", "49").replace("16", "7");
    on_devices(&source, "main", |_, exec| {
        let data: Vec<_> = (-165_i16..165).map(f32::from).collect();
        let shape = [15, 22];
        let launch = exec.plan_matrix(shape)?;
        assert_eq!(launch.block, [7, 7, 1]);
        assert_eq!(launch.grid, [4, 3, 1]);
        let input = MatrixRef { shape, data: &data };
        check_transpose(input, &exec.run_matrices(&[input], &[], &[])?);
        Ok(())
    })
}

#[test]
fn map_then_transpose_checks_input_extents_before_dispatch() -> anyhow::Result<()> {
    let source = format!(
        "{TRANSPOSE}
        fn pipeline(x: f32[R, C], rows: u32, cols: u32) -> Result<f32[C, R]> {{
            let cpu = Cpu::new()?;
            let shifted = cpu.map(&x, |v| v + 1.0)?;
            let mut y = zeros::<f32>(C, R)?;
            cpu.run(transpose, &shifted, &mut y, rows, cols)?;
            Ok(y)
        }}"
    );
    on_devices(&source, "pipeline", |program, exec| {
        assert_eq!(program.outputs(), &[OutputShape::Transposed]);
        let data: Vec<_> = (-128_i16..169).map(f32::from).collect();
        let shape = [9, 33];
        assert_eq!(exec.plan_matrix(shape)?.grid, [2, 1, 1]);
        assert_eq!(program.stages()[1].plan_matrix_for(shape)?.grid, [3, 1, 1]);
        let input = MatrixRef { shape, data: &data };
        let run = |axes: &[u32]| exec.run_matrices(&[input], &[], axes);
        for wrong in [[33, 9], [9, 32], [10, 33]] {
            assert!(run(&wrong).is_err());
        }
        let shifted: Vec<_> = data.iter().map(|v| v + 1.).collect();
        check_transpose(
            MatrixRef {
                shape,
                data: &shifted,
            },
            &run(&[9, 33])?,
        );
        Ok(())
    })
}
