//! Exercise two-axis grids and lane-private storage on Keel and Metal.
use laminar_core::lang::host::{Device, HostProgram, MatrixRef};
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

const TILE: &str = include_str!("../../../examples/host/tile_relu.lam");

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

#[test]
fn tile_edges_and_empty_axes_keep_row_major_order() -> anyhow::Result<()> {
    on_devices(TILE, "main", |program, exec| {
        let data: Vec<_> = (1_i16..=561)
            .map(|i| f32::from(if i % 5 == 0 { -i } else { i }))
            .collect();
        for [rows, cols] in [
            [0, 0],
            [0, 17],
            [9, 0],
            [1, 1],
            [7, 15],
            [8, 16],
            [8, 17],
            [9, 16],
            [9, 17],
            [17, 9],
            [17, 33],
            [0, 17],
        ] {
            let shape = [rows, cols];
            let launch = exec.plan_matrix(shape)?;
            assert_eq!(launch.block, [16, 8, 1]);
            assert_eq!(launch.len as usize, rows * cols);
            if launch.len == 0 {
                assert!(launch.grid.contains(&0));
            } else {
                assert_eq!(
                    launch.grid,
                    [
                        u32::try_from(cols)?.div_ceil(16),
                        u32::try_from(rows)?.div_ceil(8),
                        1
                    ]
                );
            }
            let input = MatrixRef {
                shape,
                data: &data[..rows * cols],
            };
            let expected: Vec<_> = input.data.iter().map(|v| v.max(0.)).collect();
            assert_eq!(
                exec.run_matrices(&[input], &[], &[])?,
                expected,
                "{:?} with shape {shape:?}",
                program.device()
            );
        }
        Ok(())
    })
}

#[test]
fn maps_and_tiles_check_each_axis_at_the_call() -> anyhow::Result<()> {
    let source = format!(
        "{TILE}
        fn pipeline(x: f32[R, C], rows: u32, cols: u32) -> Result<f32[R, C]> {{
            let cpu = Cpu::new()?;
            let shifted = cpu.map(&x, |v| v + 1.0)?;
            let mut y = zeros::<f32>(R, C)?;
            cpu.run(tile_relu, &shifted, &mut y, rows, cols)?;
            cpu.map(&y, |v| v * 2.0)
        }}"
    );
    on_devices(&source, "pipeline", |program, exec| {
        let data: Vec<_> = (-128_i16..169).map(f32::from).collect();
        let shape = [9, 33];
        assert_eq!(exec.plan_matrix(shape)?.grid, [2, 1, 1]);
        assert_eq!(program.stages()[1].plan_matrix_for(shape)?.grid, [3, 2, 1]);
        let input = MatrixRef { shape, data: &data };
        let run = |axes: &[u32]| exec.run_matrices(&[input], &[], axes);
        // The total length alone cannot certify coverage of either axis.
        for wrong in [[33, 9], [9, 32], [10, 33]] {
            assert!(run(&wrong).is_err());
        }
        let expected: Vec<_> = data.iter().map(|v| (v + 1.).max(0.) * 2.).collect();
        assert_eq!(run(&[9, 33])?, expected);
        Ok(())
    })
}

#[test]
fn rectangular_state_tiles_keep_scratch_private_across_updates() -> anyhow::Result<()> {
    let source = "
        kernel update(state dst: f32, act x: f32, param gain: f32, param m: u32, param n: u32) {
            grid (ceil_div(n, 7), ceil_div(m, 3), 1);
            block {
                local tmp: [f32; 2];
                let c: u32 = bid_x() * bdim_x() + tid_x();
                let r: u32 = bid_y() * 3u + tid_y();
                lane_if (r < m && c < n) {
                    let idx: u32 = r * n + c;
                    tmp[0u] = dst[idx];
                    tmp[1u] = x[idx] * gain;
                    tmp[0u] = tmp[0u] + tmp[1u];
                    dst[idx] = tmp[0u];
                }
            }
            schedule { threads: [7, 3, 1]; }
        }
        fn main(x: f32[R, C], initial: f32[R, C], gain: f32, steps: u32) -> Result<f32[R, C]> {
            let cpu = Cpu::new()?;
            let mut acc = initial;
            for step in 0..steps {
                cpu.run(update, &mut acc, &x, gain, R, C)?;
            }
            Ok(acc)
        }";
    on_devices(source, "main", |program, exec| {
        let x: Vec<_> = (-52_i16..53).map(f32::from).collect();
        let initial: Vec<_> = x.iter().map(|v| 10. + v * 0.5).collect();
        let shape = [7, 15];
        let inputs = [
            MatrixRef { shape, data: &x },
            MatrixRef {
                shape,
                data: &initial,
            },
        ];
        assert_eq!(exec.plan_matrix(shape)?.block, [7, 3, 1]);
        for steps in [0, 1, 3, 0] {
            let expected: Vec<_> = x
                .iter()
                .zip(&initial)
                .map(|(v, first)| (0..steps).fold(*first, |acc, _| acc + v * 0.25))
                .collect();
            assert_eq!(
                exec.run_matrices(&inputs, &[0.25], &[steps])?,
                expected,
                "{:?} after {steps} updates",
                program.device()
            );
        }
        Ok(())
    })
}
