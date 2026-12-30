//! Check each stage against an independent row-major product on real devices.
use laminar_core::lang::host::{HostProgram, MatrixRef};
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

const PRODUCT: &str = include_str!("../../../examples/host/matmul.lam");

fn metal_available() -> anyhow::Result<bool> {
    Ok(std::env::var("LAMINAR_REQUIRE_METAL").as_deref() == Ok("1")
        || (cfg!(target_os = "macos")
            && MetalRuntime::is_available(&KernelCache::default_dir()?)
            && !HostProgram::parse(&PRODUCT.replace("Cpu::new()", "Gpu::new(0)"), "main")?
                .ir()
                .emit_metal()
                .is_err_and(|error| {
                    error.root_cause().to_string()
                        == "Metal emission requires laminar-core/backend-metal"
                })))
}

fn check_product(source: &str) -> anyhow::Result<()> {
    let program = HostProgram::parse(source, "main")?;
    let exec = HostExecutable::compile(&program)?;
    assert!(exec.plan_matrix([2, 3]).is_err());
    let side = program.ir().tile().unwrap()[0];
    for (iteration, [m, n, k]) in [
        [0, 5, 7],
        [5, 0, 7],
        [3, 4, 0],
        [1, 1, 1],
        [16, 16, 16],
        [17, 33, 35],
        [33, 17, 2],
        [1, 3, 65],
        [17, 33, 35],
    ]
    .into_iter()
    .enumerate()
    {
        let plan = exec.plan_matmul([m, n, k])?;
        assert_eq!(plan.len as usize, m * n);
        if m * n * k == 0 {
            assert_eq!(plan.grid[0], 0);
        } else {
            assert_eq!(
                plan.grid,
                [
                    u32::try_from(n)?.div_ceil(side),
                    u32::try_from(m)?.div_ceil(side),
                    1
                ]
            );
        }
        let seed = i16::try_from(iteration)?;
        let left: Vec<_> = (0..i16::try_from(m * k)?)
            .map(|i| f32::from((i + seed) % 19 - 9) * 0.125)
            .collect();
        let right: Vec<_> = (0..i16::try_from(k * n)?)
            .map(|i| f32::from((3 * i + seed) % 13 - 6) * 0.25)
            .collect();
        let inputs = [
            MatrixRef {
                shape: [m, k],
                data: &left,
            },
            MatrixRef {
                shape: [k, n],
                data: &right,
            },
        ];
        let out = exec.run_matrices(&inputs, &[], &[])?;
        assert_eq!(out.len(), m * n);
        for row in 0..m {
            for col in 0..n {
                let dot = (0..k)
                    .map(|p| f64::from(left[row * k + p]) * f64::from(right[p * n + col]))
                    .sum::<f64>();
                assert_eq!(
                    f64::from(out[row * n + col]),
                    dot,
                    "tile {side}, shape {m}x{n}x{k} at {row},{col}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn native_cpu_reuses_partial_product_tiles() -> anyhow::Result<()> {
    check_product(PRODUCT)?;
    check_product(&PRODUCT.replace("256", "49").replace("16", "7"))
}

#[test]
fn metal_reuses_partial_product_tiles() -> anyhow::Result<()> {
    if metal_available()? {
        let source = PRODUCT.replace("Cpu::new()", "Gpu::new(0)");
        check_product(&source)?;
        check_product(&source.replace("256", "49").replace("16", "7"))?;
    }
    Ok(())
}

#[test]
fn operand_and_product_callbacks_cross_devices() -> anyhow::Result<()> {
    if !metal_available()? {
        return Ok(());
    }
    let source = PRODUCT
        .replace(
            "cpu.run(matmul, &a, &b",
            "let gpu = Gpu::new(0)?;
         let x = cpu.map(&a, |v| v + 1.0)?;
         let y = cpu.map(&b, |v| v * 2.0)?;
         gpu.run(matmul, &x, &y",
        )
        .replace("Ok(c)", "cpu.map(&c, |v| v + 1.0)");
    let program = HostProgram::parse(&source, "main")?;
    let exec = HostExecutable::compile(&program)?;
    let inputs = [
        MatrixRef {
            shape: [2, 3],
            data: &[0., 1., 2., 3., 4., 5.],
        },
        MatrixRef {
            shape: [3, 1],
            data: &[1., 2., 3.],
        },
    ];
    assert_eq!(exec.run_matrices(&inputs, &[], &[])?, [29., 65.]);
    Ok(())
}

#[test]
fn shared_phases_keep_arithmetic_on_tails_and_across_iterations() -> anyhow::Result<()> {
    let mix = include_str!("../../../examples/host/tile_mix.lam");
    let distance = include_str!("../../../examples/host/squared_distance.lam");
    for device in ["Cpu::new()", "Gpu::new(0)"] {
        if device == "Gpu::new(0)" && !metal_available()? {
            continue;
        }
        let compile = |src: &str| {
            HostExecutable::compile(&HostProgram::parse(
                &src.replace("Cpu::new()", device),
                "main",
            )?)
        };
        let left: Vec<_> = (-150_i16..173).map(|i| f32::from(i % 11)).collect();
        let right: Vec<_> = (-100_i16..71).map(|i| f32::from(i % 7)).collect();
        let a = MatrixRef {
            shape: [17, 19],
            data: &left,
        };
        let b = MatrixRef {
            shape: [19, 9],
            data: &right,
        };
        let expected: Vec<_> = left
            .iter()
            .map(|x| {
                let first = x * x + x;
                first * first + x
            })
            .collect();
        assert_eq!(compile(mix)?.run_matrices(&[a], &[], &[])?, expected);
        let exec = compile(distance)?;
        let out = exec.run_matrices(&[a, b], &[], &[])?;
        assert_eq!(out.len(), 17 * 9);
        for row in 0..17 {
            for col in 0..9 {
                let sum = (0..19)
                    .map(|p| {
                        let diff = f64::from(left[row * 19 + p]) - f64::from(right[p * 9 + col]);
                        diff * diff
                    })
                    .sum::<f64>();
                assert_eq!(
                    f64::from(out[row * 9 + col]),
                    sum,
                    "{device} at {row}, {col}"
                );
            }
        }
    }
    Ok(())
}
