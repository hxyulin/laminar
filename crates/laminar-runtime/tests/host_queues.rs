//! Live Metal command queues and mixed CPU/GPU submissions.
use laminar_core::lang::host::{HostProgram, MatrixRef};
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

const QUEUES: &str = include_str!("../../../examples/host/queues.lam");
const MIXED: &str = include_str!("../../../examples/host/mixed_jobs.lam");

fn available() -> anyhow::Result<bool> {
    let available = cfg!(all(target_os = "macos", feature = "standard"))
        && match MetalRuntime::new(&KernelCache::default_dir()?) {
            Ok(_) => true,
            Err(err) if err.to_string() == "MTLCreateSystemDefaultDevice returned null" => false,
            Err(err) => return Err(err),
        };
    anyhow::ensure!(
        available || std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1"),
        "Metal required but unavailable"
    );
    Ok(available)
}

fn compile(src: &str) -> anyhow::Result<HostExecutable> {
    HostExecutable::compile(&HostProgram::parse(src, "main")?)
}

#[test]
fn independent_queues_default_queue_and_reverse_join_order() -> anyhow::Result<()> {
    if !available()? {
        return Ok(());
    }
    let independent = compile(QUEUES)?;
    let same = compile(&QUEUES.replace("right.submit", "left.submit").replace(
        "let u = a.join()?;\n    let v = b.join()?;",
        "let v = b.join()?;\n    let u = a.join()?;",
    ))?;
    let mixed = compile(MIXED)?;
    for n in [0, 1, 257, 32_771, 2] {
        let x: Vec<_> = (0..n).map(|i| f32::from((i % 13) as u8) - 6.).collect();
        let y = vec![3.; n];
        let expected: Vec<_> = x.iter().map(|v| v * v + 9.).collect();
        for exec in [&independent, &same] {
            assert_eq!(exec.run_with(&[&x, &y], &[])?, expected);
        }
        for gain in [2., -0.5] {
            assert_eq!(
                mixed.run_with(&[&x], &[gain])?,
                x.iter().map(|v| v * gain * 2.).collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

#[test]
fn queues_work_through_discovery_helpers_and_control_flow() -> anyhow::Result<()> {
    if !available()? {
        return Ok(());
    }
    let src = include_str!("../../../examples/host/twice.lam").replace(
        "let dev = Cpu::new()?;",
        "let adapters = Gpu::list()?; let gpu = adapters[0].open()?; let dev = gpu.queue()?;",
    );
    assert_eq!(compile(&src)?.run(&[1., -4.])?, [2., -8.]);
    let repeat = include_str!("../../../examples/host/repeat_jobs.lam").replace(
        "let cpu = Cpu::with_threads(workers)?;",
        "let gpu=Gpu::new(0)?; let cpu=gpu.queue()?;",
    );
    assert_eq!(
        compile(&repeat)?.run_with_counts(&[&[2., -1.]], &[2.], &[3, 1])?,
        [23., -1.]
    );
    let matrix = include_str!("../../../examples/host/matrix.lam")
        .replace(
            "let cpu = Cpu::new()?;",
            "let g=Gpu::new(0)?; let q=g.queue()?;",
        )
        .replace("cpu.run(twice, &x)", "let j=q.submit(twice, &x)?; j.join()");
    let data = MatrixRef {
        shape: [2, 3],
        data: &[1., 2., 3., 4., 5., 6.],
    };
    assert_eq!(
        compile(&matrix)?.run_matrices(&[data], &[], &[])?,
        [2., 4., 6., 8., 10., 12.]
    );
    Ok(())
}

#[test]
fn failed_host_read_drains_committed_commands_before_reuse() -> anyhow::Result<()> {
    if !available()? {
        return Ok(());
    }
    let exec = compile(&QUEUES.replace("let u =", "let value=read_one(&x)?; let u ="))?;
    for _ in 0..3 {
        let err = exec.run_with(&[&[1.; 257], &[2.; 257]], &[]).unwrap_err();
        assert!(format!("{err:#}").contains("read_one"));
        assert_eq!(exec.run_with(&[&[3.], &[4.]], &[])?, [25.]);
    }
    Ok(())
}

const RESIDENT: &str = include_str!("../../../examples/host/resident.lam");

#[test]
fn resident_jobs_share_an_upload_and_chain_across_queues() -> anyhow::Result<()> {
    if !available()? {
        return Ok(());
    }
    let exec = compile(RESIDENT)?;
    let reversed = compile(
        &RESIDENT
            .replace("gpu.upload", "queue.upload")
            .replace(
                "let scaled = gpu.map",
                "let other = gpu.queue()?; let scaled = other.map",
            )
            .replace("gpu.download", "other.download"),
    )?;
    for n in [0_usize, 1, 257, 32_771, 2] {
        let x: Vec<_> = (0..n).map(|i| f32::from((i % 13) as u8) - 6.).collect();
        for gain in [2., -0.5] {
            let expected: Vec<_> = x.iter().map(|v| v * v + v * gain).collect();
            for program in [&exec, &reversed] {
                assert_eq!(program.run_with(&[&x], &[gain])?, expected);
            }
        }
    }
    Ok(())
}

#[test]
fn resident_views_matrices_and_host_consumers() -> anyhow::Result<()> {
    if !available()? {
        return Ok(());
    }
    let window = include_str!("../../../examples/host/window.lam").replace(
        "cpu.run(twice, &window)",
        "let gpu=Gpu::new(0)?; let a=gpu.upload(&window)?;
         let b=gpu.run(twice,&a)?; let c=gpu.download(&b)?; cpu.run(twice,&c)",
    );
    let exec = compile(&window)?;
    assert_eq!(
        exec.run_with_counts(&[&[0., 1., 2., 3.]], &[], &[1, 3])?,
        [4., 8.]
    );
    assert_eq!(
        exec.run_with_counts(&[&[0., 1.]], &[], &[1, 1])?,
        [] as [f32; 0]
    );

    let matrix = include_str!("../../../examples/host/matrix.lam")
        .replace(
            "let cpu = Cpu::new()?;",
            "let g=Gpu::new(0)?; let a=g.upload(&x)?;",
        )
        .replace(
            "cpu.run(twice, &x)",
            "let job=g.submit(twice,&a)?; let b=job.join()?;
                 let c=g.run(twice,&b)?; g.download(&c)",
        );
    let data = MatrixRef {
        shape: [2, 3],
        data: &[1., 2., 3., 4., 5., 6.],
    };
    assert_eq!(
        compile(&matrix)?.run_matrices(&[data], &[], &[])?,
        [4., 8., 12., 16., 20., 24.]
    );
    Ok(())
}

#[test]
fn resident_lifetimes_across_control_flow_and_failure() -> anyhow::Result<()> {
    if !available()? {
        return Ok(());
    }
    let program = compile(
        "fn main(x:f32[N]) -> Result<f32[N]> {
        let gpu=Gpu::new(0)?; let a=gpu.upload(&x)?;
        for i in 0..a.len() {
            let b=gpu.map(&a, |v| v+1.0)?;
            let y=gpu.download(&b)?;
        }
        if a.len() > 1 { gpu.download(&a) } else { Ok(x) }
    }",
    )?;
    assert_eq!(program.run(&[3., 5.])?, [3., 5.]);
    assert_eq!(program.run(&[9.])?, [9.]);

    let fail = compile(&RESIDENT.replace("let scaled =", "let v=read_one(&x)?; let scaled ="))?;
    let err = fail.run_with(&[&[1.; 257]], &[1.]).unwrap_err();
    assert!(format!("{err:#}").contains("read_one"));
    assert_eq!(fail.run_with(&[&[3.]], &[2.])?, [15.]);
    Ok(())
}
