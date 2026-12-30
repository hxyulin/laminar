//! Exercise the flattened matrix ABI across CPU and live Metal dispatches.

use laminar_core::lang::host::{HostProgram, MatrixRef};
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

const SOURCE: &str = "
kernel double(x: f32[A, B]) -> f32[A, B] {
    map i in 0..A, j in 0..B { x[i, j] + x[i, j] }
}
fn main(x: f32[R, C], y: f32[R, C], gain: f32) -> Result<f32[R, C]> {
    let cpu = Cpu::new()?;
    let device = Gpu::new(0)?;
    let doubled = device.run(double, &x)?;
    let combined = device.zip(&doubled, &y, |a, b| a * gain + b)?;
    cpu.map(&combined, |v| v + 1.0)
}";

fn exercise(exec: &HostExecutable) -> anyhow::Result<()> {
    let x: Vec<_> = (-150_i16..150).map(f32::from).collect();
    let y: Vec<_> = (0_i16..300).map(|i| f32::from(i % 13)).collect();
    for shape in [
        [3, 85],
        [2, 128],
        [257, 1],
        [1, 257],
        [3, 0],
        [0, 3],
        [15, 20],
    ] {
        let n = shape[0] * shape[1];
        let inputs = [
            MatrixRef {
                shape,
                data: &x[..n],
            },
            MatrixRef {
                shape,
                data: &y[..n],
            },
        ];
        assert_eq!(exec.plan_matrix(shape)?.len as usize, n);
        let output = exec.run_matrices(&inputs, &[0.5], &[])?;
        let expected: Vec<_> = (0..n).map(|i| x[i] + y[i] + 1.).collect();
        assert_eq!(output, expected, "{shape:?}");
    }
    Ok(())
}

#[test]
fn same_compiled_maps_accept_different_rectangles() -> anyhow::Result<()> {
    let cpu = HostProgram::parse(&SOURCE.replace("Gpu::new(0)", "Cpu::new()"), "main")?;
    exercise(&HostExecutable::compile(&cpu)?)?;
    let program = HostProgram::parse(SOURCE, "main")?;
    let require_metal = std::env::var("LAMINAR_REQUIRE_METAL").as_deref() == Ok("1");
    if !require_metal && !MetalRuntime::is_available(&KernelCache::default_dir()?) {
        return Ok(());
    }
    match HostExecutable::compile(&program) {
        Ok(exec) => {
            assert!(exec.stage_device_name(0).is_some());
            exercise(&exec)?;
            // Same number of elements, different shapes. Branches must see
            // the logical axes even when a cached pipeline already exists.
            let dynamic = HostProgram::parse(
                "fn main(x: f32[R, C]) -> Result<f32[R, C]> {
                    if C == 3 {
                        let gpu = Gpu::new(0)?;
                        gpu.map(&x, |v| v + 1.0)
                    } else {
                        Ok(x)
                    }
                }",
                "main",
            )?;
            let exec = HostExecutable::compile(&dynamic)?;
            for (shape, expected) in [([2, 3], 3.), ([3, 2], 2.), ([2, 3], 3.)] {
                let x = MatrixRef {
                    shape,
                    data: &[2.; 6],
                };
                assert_eq!(exec.run_matrices(&[x], &[], &[])?, [expected; 6]);
            }
            Ok(())
        }
        Err(error)
            if !require_metal
                && error.root_cause().to_string()
                    == "Metal emission requires laminar-core/backend-metal" =>
        {
            Ok(())
        }
        Err(error) => Err(error),
    }
}
