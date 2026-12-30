//! Live checks for captured scalars and synchronous composition.

use laminar_core::lang::host::HostProgram;
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

const ENHANCE: &str = include_str!("../../../examples/host/enhance.lam");
const ZIP: &str = "fn main(x: f32[N], y: f32[N], gain: f32, bias: f32) -> Result<f32[N]> {
    let d = Cpu::new()?;
    d.zip(&x, &y, |a, b| (b * bias + a * gain) + b * bias)
}";

fn live(program: &HostProgram) -> anyhow::Result<Option<HostExecutable>> {
    match HostExecutable::compile(program) {
        Ok(executable) => {
            eprintln!(
                "running on {}",
                executable.device_name().expect("Metal tail")
            );
            Ok(Some(executable))
        }
        Err(error) => {
            let cause = error.root_cause().to_string();
            let unavailable = !cfg!(target_os = "macos")
                || cause == "Metal emission requires laminar-core/backend-metal"
                || (cause == "MTLCreateSystemDefaultDevice returned null"
                    && !MetalRuntime::is_available(&KernelCache::default_dir()?));
            if !unavailable || std::env::var("LAMINAR_REQUIRE_METAL").as_deref() == Ok("1") {
                return Err(error);
            }
            eprintln!("skipping live composition: {error:#}");
            Ok(None)
        }
    }
}

#[test]
fn zip_binds_repeated_captures_in_first_use_order() -> anyhow::Result<()> {
    let cpu = HostProgram::parse(ZIP, "main")?;
    let gpu = HostProgram::parse(&ZIP.replace("Cpu::new()", "Gpu::new(0)"), "main")?;
    assert_eq!(cpu.ir().captures, [1, 0]);
    assert_eq!(cpu.kernel(), gpu.kernel());
    let mut executables = vec![HostExecutable::compile(&cpu)?];
    executables.extend(live(&gpu)?);
    let x: Vec<_> = (-128_i16..=128).map(f32::from).collect();
    let y: Vec<_> = x.iter().map(|v| v + 1.).collect();
    for exec in executables {
        assert!(exec.run(&x).is_err());
        assert!(exec.run_with(&[&x, &y], &[1.]).is_err());
        assert!(exec.run_with(&[&x, &y[..256]], &[1., 2.]).is_err());
        assert!(exec.run_with(&[&[], &y], &[1., 2.]).is_err());
        assert_eq!(exec.run_with(&[&[], &[]], &[1., 2.])?, Vec::<f32>::new());
        for (gain, bias) in [(2., 0.5), (-3., 2.), (0., -1.)] {
            let expected: Vec<_> = x
                .iter()
                .zip(&y)
                .map(|(a, b)| (b * bias + a * gain) + b * bias)
                .collect();
            assert_eq!(exec.run_with(&[&x, &y], &[gain, bias])?, expected);
        }
        assert_eq!(exec.run_with(&[&x, &x], &[-1., 1.])?, x);
    }
    Ok(())
}

#[test]
fn cpu_clamp_then_metal_silu_reuses_the_same_executable() -> anyhow::Result<()> {
    let program = HostProgram::parse(ENHANCE, "main")?;
    assert!(program.compile().is_err());
    assert_eq!(program.stages().len(), 2);
    assert_eq!(program.stages()[1].inputs, [1]);
    let mut executables = Vec::new();
    if let Some(exec) = live(&program)? {
        assert!(exec.stage_device_name(0).is_none());
        assert!(exec.stage_device_name(1).is_some());
        executables.push(exec);
    }
    let cpu = HostProgram::parse(&ENHANCE.replace("Gpu::new(0)", "Cpu::new()"), "main")?;
    executables.push(HostExecutable::compile(&cpu)?);
    let input: Vec<_> = (-128_i16..=128).map(|v| f32::from(v) / 4.).collect();
    for exec in executables {
        assert!(exec.run(&input).is_err());
        assert_eq!(exec.run_with(&[&[]], &[2.])?, Vec::<f32>::new());
        for gain in [1_f32, 0., -0.5, 2.] {
            let output = exec.run_with(&[&input], &[gain])?;
            assert_eq!(output.len(), input.len());
            for (&x, actual) in input.iter().zip(output) {
                let v = x.clamp(-10., 10.) * gain;
                let expected = v / (1. + (-v).exp());
                assert!(
                    (actual - expected).abs() <= 2e-6 * expected.abs().max(1.),
                    "input {x}, gain {gain}, got {actual}, expected {expected}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn graph_nodes_run_on_the_selected_device_and_reuse_the_plan() -> anyhow::Result<()> {
    use laminar_core::lang::host::MatrixRef;
    let graph = include_str!("../../../examples/host/residual_graph.lam");
    let gpu = HostProgram::parse(&graph.replace("Cpu::new()", "Gpu::new(0)"), "main")?;
    let cpu = HostProgram::parse(graph, "main")?;
    let mut executables = vec![HostExecutable::compile(&cpu)?];
    if let Some(exec) = live(&gpu)? {
        for i in 0..3 {
            assert!(exec.stage_device_name(i).is_some());
        }
        executables.push(exec);
    }
    for exec in executables {
        for shape in [[1, 1], [17, 19], [2, 0], [9, 3]] {
            let n = shape[0] * shape[1];
            let x: Vec<_> = (0..n).map(|i| f32::from((i % 13) as u8) - 5.).collect();
            let gain: Vec<_> = (0..n).map(|i| f32::from((i % 7) as u8) - 3.).collect();
            let expected: Vec<_> = x
                .iter()
                .zip(&gain)
                .map(|(&v, &g)| v + v.max(0.) * g)
                .collect();
            let inputs = [
                MatrixRef { shape, data: &x },
                MatrixRef { shape, data: &gain },
            ];
            assert_eq!(exec.run_matrices(&inputs, &[], &[])?, expected);
        }
    }
    Ok(())
}
