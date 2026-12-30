//! Live checks for host-side control and adapter discovery.

use laminar_core::lang::host::HostProgram;
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

fn compile(source: &str) -> anyhow::Result<HostExecutable> {
    HostExecutable::compile(&HostProgram::parse(source, "main")?)
}

#[test]
fn selected_constructors_run_even_for_empty_inputs() -> anyhow::Result<()> {
    let exec = compile(
        "fn main(x: f32[N]) -> Result<f32[N]> {
            if x.len() > 0 {
                let cpu = Cpu::new()?;
                if cpu.threads() >= 1 {
                    cpu.map(&x, |v| v + v)
                } else {
                    Ok(x)
                }
            } else {
                let gpu = Gpu::new(9)?;
                gpu.map(&x, |v| v)
            }
        }",
    )?;
    assert!(exec.device_name().is_none());
    assert!(exec.stage_device_name(1).is_none());
    assert_eq!(exec.plan(0)?.len, 0);
    assert_eq!(exec.run(&[2.])?, [4.]);
    let error = exec.run(&[]).unwrap_err();
    assert!(format!("{error:#}").contains("Gpu::new(9)"), "{error:#}");
    assert_eq!(exec.run(&[-3.])?, [-6.]);
    Ok(())
}

#[test]
fn loop_reads_the_current_tensor_and_resets_bindings_on_each_run() -> anyhow::Result<()> {
    let exec = compile(
        "fn main(x: f32[N], gain: f32, steps: u32) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let mut y = x;
            for i in 0..steps {
                let a = read_one(&y)?;
                if a < 3.0 {
                    y = cpu.map(&y, |v| v + a)?;
                } else {
                    y = cpu.map(&y, |v| v * gain)?;
                }
            }
            Ok(y)
        }",
    )?;
    assert!(exec.run_with(&[&[1.]], &[3.]).is_err());
    assert_eq!(exec.run_with_counts(&[&[1., 2.]], &[3.], &[0])?, [1., 2.]);
    let error = exec.run_with_counts(&[&[1., 2.]], &[3.], &[1]).unwrap_err();
    assert!(format!("{error:#}").contains("read_one"), "{error:#}");
    assert_eq!(exec.run_with_counts(&[&[1.]], &[3.], &[3])?, [12.]);
    assert_eq!(exec.run_with_counts(&[&[2.]], &[5.], &[2])?, [20.]);
    Ok(())
}

#[test]
fn discovery_opens_the_default_adapter_and_queries_its_limit() -> anyhow::Result<()> {
    let exec = compile(
        "fn main(x: f32[N], gain: f32, steps: u32) -> Result<f32[N]> {
            let adapters = Gpu::list()?;
            if adapters.len() == 0 {
                let cpu = Cpu::new()?;
                cpu.map(&x, |v| v + 1.0)
            } else {
                let gpu = adapters[0].open()?;
                if gpu.info().max_buffer_length >= 4096 {
                    let mut y = x;
                    for i in 0..steps {
                        y = gpu.map(&y, |v| v * gain)?;
                    }
                    Ok(y)
                } else {
                    Ok(x)
                }
            }
        }",
    )?;
    let require_metal = std::env::var("LAMINAR_REQUIRE_METAL").as_deref() == Ok("1");
    let available =
        cfg!(target_os = "macos") && MetalRuntime::is_available(&KernelCache::default_dir()?);
    assert!(
        available || !require_metal,
        "Metal required but unavailable"
    );
    for (gain, steps, expected) in [
        (2., 3, [16., -24.]),
        (-1., 1, [-2., 3.]),
        (5., 0, [2., -3.]),
    ] {
        let result = exec.run_with_counts(&[&[2., -3.]], &[gain], &[steps]);
        if let Err(error) = &result
            && !require_metal
            && error.root_cause().to_string()
                == "Metal emission requires laminar-core/backend-metal"
        {
            return Ok(());
        }
        assert_eq!(result?, if available { expected } else { [3., -2.] });
    }
    Ok(())
}

#[test]
fn native_cpu_partitions_cover_large_uneven_maps() -> anyhow::Result<()> {
    let exec = compile(include_str!("../../../examples/host/partition.lam"))?;
    let data: Vec<_> = (0..32_771)
        .map(|i| f32::from((i % 53) as i16) - 25.)
        .collect();
    let expected: Vec<_> = data.iter().map(|v| v * v + v + v).collect();
    assert!(exec.run_with_counts(&[&data], &[], &[2, 2]).is_err());
    for counts in [[2, 1], [5, 3], [8, 7]] {
        assert_eq!(exec.run_with_counts(&[&data], &[], &counts)?, expected);
    }
    Ok(())
}

#[test]
fn cpu_jobs_join_and_recombine_across_invocations() -> anyhow::Result<()> {
    let exec = compile(include_str!("../../../examples/host/jobs.lam"))?;
    for n in [1, 32_771, 0, 4097] {
        let x = vec![3.; n];
        let y = vec![-4.; n];
        assert_eq!(exec.run_with_counts(&[&x, &y], &[], &[])?, vec![25.; n]);
    }
    Ok(())
}

#[test]
fn cpu_jobs_capture_scalars_and_recover_from_host_failure() -> anyhow::Result<()> {
    let exec = compile(
        "kernel scale(x:f32[N], a:f32) -> f32[N] { map i in 0..N { x[i] * a } }
        fn main(x:f32[N], a:f32) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let j = cpu.submit(scale, &x, a)?;
            let one = read_one(&x)?;
            j.join()
        }",
    )?;
    assert!(exec.run_with_counts(&[&[1., 2.]], &[2.], &[]).is_err());
    assert_eq!(exec.run_with_counts(&[&[3.]], &[4.], &[])?, [12.]);
    Ok(())
}

#[test]
fn repeated_jobs_rebind_data_launch_and_scalars() -> anyhow::Result<()> {
    let exec = compile(include_str!("../../../examples/host/repeat_jobs.lam"))?;
    for (n, gain, steps, workers, expected) in [
        (0, 2., 4, 2, 0.),
        (1, 2., 3, 1, 23.),
        (32771, -1., 5, 6, -1.),
        (4097, 3., 2, 2, 22.),
        (15, 0., 0, 3, 2.),
    ] {
        assert_eq!(
            exec.run_with_counts(&[&vec![2.; n]], &[gain], &[steps, workers])?,
            vec![expected; n]
        );
    }
    Ok(())
}
