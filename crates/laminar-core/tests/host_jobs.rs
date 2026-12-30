//! Scoped CPU jobs retain their borrows through explicit completion.
use laminar_core::lang::host::{
    CpuJobCompiler, CpuTask, FlowBackend, FlowExecutable, HostIr, HostProgram, Launch, MatrixRef,
    OpenDevice,
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};

const JOBS: &str = include_str!("../../../examples/host/jobs.lam");
const SQUARE: &str = "kernel square(x:f32[N]) -> f32[N] { map i in 0..N { x[i] * x[i] } }";

fn entry(body: &str) -> String {
    format!(
        "{SQUARE} fn main(x:f32[N]) -> Result<f32[N]> {{ let c = Cpu::with_threads(4)?; {body} }}"
    )
}

#[test]
fn two_jobs_round_trip_and_recombine() -> anyhow::Result<()> {
    let p = HostProgram::parse(JOBS, "main")?;
    assert_eq!(p.to_string(), JOBS);
    let exec = p.compile()?;
    for n in [0, 1, 9] {
        assert_eq!(
            exec.run_with_counts(&[&vec![3.; n], &vec![4.; n]], &[], &[])?,
            vec![25.; n]
        );
    }
    Ok(())
}

#[test]
fn jobs_preserve_matrix_and_view_shapes() -> anyhow::Result<()> {
    let src = include_str!("../../../examples/host/matrix.lam").replace(
        "cpu.run(twice, &x)",
        "let j=cpu.submit(twice, &x)?; j.join()",
    );
    let exec = HostProgram::parse(&src, "main")?.compile()?;
    let matrix = MatrixRef {
        shape: [2, 3],
        data: &[1., 2., 3., 4., 5., 6.],
    };
    assert_eq!(
        exec.run_matrices(&[matrix], &[], &[])?,
        [2., 4., 6., 8., 10., 12.]
    );

    let src = entry("let v=x.slice(1..3)?; let j=c.submit(square,&v)?; j.join()");
    let exec = HostProgram::parse(&src, "main")?.compile()?;
    assert!(exec.run(&[1., 2., 3.]).is_err());
    let dynamic = src.replace("Result<f32[N]>", "Result<f32[_]>");
    assert_eq!(
        HostProgram::parse(&dynamic, "main")?
            .compile()?
            .run(&[1., 2., 3.])?,
        [4., 9.]
    );
    Ok(())
}

#[test]
fn job_lifetimes_are_checked_on_every_path() {
    for (body, message) in [
        ("let j=c.submit(square,&x)?; Ok(x)", "must be joined"),
        (
            "let j=c.submit(square,&x)?; let v=j.join()?; j.join()",
            "already joined",
        ),
        (
            "if x.len()==1 { let j=c.submit(square,&x)?; } else {} Ok(x)",
            "must be joined",
        ),
        (
            "let j=c.submit(square,&x)?; if x.len()==1 { let v=j.join()?; } else {} Ok(x)",
            "both branches",
        ),
        (
            "let j=c.submit(square,&x)?; for i in 0..1 { let v=j.join()?; } Ok(x)",
            "outer job",
        ),
        (
            "for i in 0..1 { let j=c.submit(square,&x)?; } Ok(x)",
            "must be joined",
        ),
        (
            "let j=c.submit(square,&x)?; let (a,b)=c.split_at(1)?; j.join()",
            "borrowed by",
        ),
        (
            "let (a,b)=c.split_at(1)?; let j=b.submit(square,&x)?; let d=Cpu::combine(a,b)?; j.join()",
            "borrowed by",
        ),
        (
            "let mut y=x; let j=c.submit(square,&y)?; y=c.run(square,&y)?; j.join()",
            "borrowed by",
        ),
        (
            "let mut y=x; let v=y.slice(0..1)?; let j=c.submit(square,&v)?; y=c.run(square,&y)?; j.join()",
            "borrowed by the job",
        ),
        ("let j=c.submit(square,&x)?; Ok(j)", "tensor"),
        ("let j=c.submit(square,&x)?; c.run(square,&j)", "tensor"),
        ("let j=c.submit(square,x)?; j.join()", "expected"),
        (
            "let g=Gpu::new(0)?; let j=g.submit(square,&x)?; Ok(x)",
            "must be joined",
        ),
        ("c.submit(square,&x)", "let binding"),
        ("let (a,b)=c.submit(square,&x)?; a.join()", "one job"),
        ("x.join()", "requires a job"),
    ] {
        let err = HostProgram::parse(&entry(body), "main").unwrap_err();
        assert!(err.to_string().contains(message), "{err} in {body}");
    }
}

#[test]
fn state_writes_require_every_reader_to_join() -> anyhow::Result<()> {
    let source = include_str!("../../../examples/host/add_bias_inplace.lam");
    let source = format!("{SQUARE}\n{source}").replace(
        "for step",
        "let a=cpu.submit(square,&y)?; let b=cpu.submit(square,&y)?; let u=a.join()?; for step",
    );
    let conflict = source.replace("Ok(y)", "let v=b.join()?; Ok(y)");
    assert!(
        HostProgram::parse(&conflict, "main")
            .unwrap_err()
            .to_string()
            .contains("borrowed by")
    );
    let ok = source.replace("for step", "let v=b.join()?; for step");
    assert_eq!(
        HostProgram::parse(&ok, "main")?
            .compile()?
            .run_with_counts(&[&[2.]], &[3.], &[1])?,
        [5.]
    );
    Ok(())
}

#[test]
fn both_branches_can_join_and_loop_jobs_are_fresh() -> anyhow::Result<()> {
    let body = "let mut y=x;
        for i in 0..2 {
            let j=c.submit(square,&y)?;
            let v=j.join()?;
            y=c.map(&v, |a| a)?;
        }
        let j=c.submit(square,&y)?;
        if x.len()==1 { j.join() } else { let v=j.join()?; Ok(v) }";
    let exec = HostProgram::parse(&entry(body), "main")?.compile()?;
    assert_eq!(exec.run(&[2.])?, [256.]);
    assert_eq!(exec.run(&[2., 1.])?, [256., 1.]);
    Ok(())
}

struct Probe<F>(F, Option<CpuJobCompiler>);

impl<F: FnMut(usize, Vec<f32>) -> anyhow::Result<CpuTask>> FlowBackend for Probe<F> {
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
        unreachable!()
    }
    fn cpu_job_compiler(&self) -> Option<CpuJobCompiler> {
        self.1
    }
    fn prepare_cpu_job(
        &mut self,
        stage: usize,
        _: &HostIr,
        _: Launch,
        input: Vec<f32>,
        _: Vec<f32>,
    ) -> anyhow::Result<CpuTask> {
        (self.0)(stage, input)
    }
}

fn run(
    body: &str,
    task: impl FnMut(usize, Vec<f32>) -> anyhow::Result<CpuTask>,
) -> anyhow::Result<Vec<f32>> {
    let p = HostProgram::parse(&entry(body), "main")?;
    FlowExecutable::new(&p, Probe(task, None)).run_with_counts(&[&[1.]], &[], &[])
}

const TWO: &str = "let (l,r)=c.split_at(1)?; let a=l.submit(square,&x)?; let b=r.submit(square,&x)?; let u=a.join()?; b.join()";

#[test]
fn independent_partitions_must_both_start_before_either_finishes() -> anyhow::Result<()> {
    let (a, rx_a) = mpsc::channel();
    let (b, rx_b) = mpsc::channel();
    let mut endpoints = vec![(b, rx_a), (a, rx_b)];
    let result = run(TWO, |stage, input| {
        let (tx, rx) = endpoints.pop().unwrap();
        Ok(Box::new(move |cpu| {
            assert_eq!(cpu.threads(), [1, 3][stage]);
            tx.send(())?;
            rx.recv_timeout(Duration::from_secs(5))?;
            Ok(input)
        }))
    })?;
    assert_eq!(result, [1.]);
    Ok(())
}

#[test]
fn same_cpu_reclaims_the_budget_but_defers_failure_until_join() {
    let body = "let a=c.submit(square,&x)?; let b=c.submit(square,&x)?; let v=b.join()?; a.join()";
    let completed = Arc::new(AtomicUsize::new(0));
    let err = run(body, |stage, input| {
        let count = completed.clone();
        Ok(Box::new(move |cpu| {
            assert_eq!(cpu.threads(), 4);
            assert_eq!(count.fetch_add(1, Ordering::SeqCst), stage);
            anyhow::ensure!(stage != 0, "first job failed");
            Ok(input)
        }))
    })
    .unwrap_err();
    assert!(err.to_string().contains("first job failed"), "{err}");
    assert_eq!(completed.load(Ordering::SeqCst), 2);
}

#[test]
fn a_panicked_job_still_drains_its_sibling() {
    let err = run(TWO, |stage, _| {
        Ok(Box::new(move |_| {
            assert_ne!(stage, 0, "injected worker panic");
            Ok(Vec::new())
        }))
    })
    .unwrap_err();
    let message = format!("{err:#}");
    assert!(message.contains("CPU job panicked"), "{message}");
    assert!(message.contains("wrong tensor length"), "{message}");
}

#[test]
fn submission_and_join_failures_drain_siblings_and_keep_the_primary_error() {
    for fail_submit in [true, false] {
        let completed = Arc::new(AtomicUsize::new(0));
        let err = run(TWO, |stage, _| {
            anyhow::ensure!(!fail_submit || stage != 1, "second submit failed");
            let count = completed.clone();
            Ok(Box::new(move |_| {
                count.fetch_add(1, Ordering::SeqCst);
                anyhow::bail!("worker {stage} failed")
            }))
        })
        .unwrap_err();
        let message = format!("{err:#}");
        let (primary, secondary, n) = if fail_submit {
            ("second submit failed", "worker 0 failed", 1)
        } else {
            ("worker 0 failed", "worker 1 failed", 2)
        };
        let (before, after) = message
            .split_once("while draining")
            .expect("cleanup failure");
        assert!(
            before.contains(primary) && after.contains(secondary),
            "{message}"
        );
        assert_eq!(completed.load(Ordering::SeqCst), n);
    }
}

#[test]
fn job_workers_survive_panics_and_refresh_the_budget() -> anyhow::Result<()> {
    let p = HostProgram::parse(
        &format!(
            "{SQUARE} fn main(x:f32[N], n:u32)->Result<f32[N]> {{
            let c=Cpu::with_threads(n)?; let j=c.submit(square,&x)?; j.join()
        }}"
        ),
        "main",
    )?;
    let (tx, rx) = mpsc::channel();
    let backend = Probe(
        move |_, input: Vec<f32>| -> anyhow::Result<CpuTask> {
            let tx = tx.clone();
            Ok(Box::new(move |cpu| {
                tx.send((std::thread::current().id(), cpu.threads()))?;
                assert_ne!(cpu.threads(), 2, "injected failure");
                Ok(input)
            }))
        },
        None,
    );
    let exec = FlowExecutable::new(&p, backend);
    let mut ids = Vec::new();
    for budget in [1, 2, 4] {
        let output = exec.run_with_counts(&[&[1.]], &[], &[budget]);
        if budget == 2 {
            assert!(output.unwrap_err().to_string().contains("CPU job panicked"));
        } else {
            assert_eq!(output?, [1.]);
        }
        let (id, current) = rx.try_recv()?;
        assert_eq!(budget, current);
        ids.push(id);
    }
    assert!(ids.iter().all(|id| *id == ids[0]));
    Ok(())
}

fn compiled_probe(compile: CpuJobCompiler) -> impl FlowBackend {
    Probe(
        |_, _| -> anyhow::Result<CpuTask> {
            anyhow::bail!("compiled backend should bypass one-shot preparation")
        },
        Some(compile),
    )
}

#[test]
fn images_are_lazy_local_and_dropped_on_the_compiling_thread() -> anyhow::Result<()> {
    use std::{rc::Rc, thread};
    static COMPILED: AtomicUsize = AtomicUsize::new(0);
    static DROPPED: AtomicUsize = AtomicUsize::new(0);
    struct Image(thread::ThreadId);
    impl Drop for Image {
        fn drop(&mut self) {
            assert_eq!(self.0, thread::current().id());
            DROPPED.fetch_add(1, Ordering::SeqCst);
        }
    }

    let compile: CpuJobCompiler = |_| {
        COMPILED.fetch_add(1, Ordering::SeqCst);
        let image = Rc::new(Image(thread::current().id()));
        Ok(Box::new(move |_, launch, input, captures| {
            assert_eq!(image.0, thread::current().id());
            assert_eq!(launch.len as usize, input.len());
            Ok(input.iter().map(|v| v * captures[0]).collect())
        }))
    };
    let p = HostProgram::parse(
        "kernel scale(x:f32[N], gain:f32)->f32[N] {
            map i in 0..N { x[i]*gain }
        }
        fn main(x:f32[N], gain:f32) -> Result<f32[N]> {
            let cpu=Cpu::new()?;
            if x.len()==1 { Ok(x) } else {
                let a=cpu.submit(scale,&x,gain)?;
                let u=a.join()?;
                let b=cpu.submit(scale,&u,gain)?;
                b.join()
            }
        }",
        "main",
    )?;
    for count in [0, 2] {
        let exec = FlowExecutable::new(&p, compiled_probe(compile));
        exec.plan(1234)?;
        assert_eq!(exec.run_with_counts(&[&[]], &[1.], &[])?, Vec::<f32>::new());
        assert_eq!(exec.run_with_counts(&[&[2.]], &[3.], &[])?, [2.]);
        assert_eq!(COMPILED.load(Ordering::SeqCst), count);
        for (n, gain) in [(3, 2.), (7, 3.), (4097, 4.)] {
            let result = exec.run_with_counts(&[&vec![2.; n]], &[gain], &[])?;
            assert_eq!(result, vec![2. * gain * gain; n]);
            assert_eq!(COMPILED.load(Ordering::SeqCst), count + 2);
        }
        drop(exec);
        assert_eq!(DROPPED.load(Ordering::SeqCst), count + 2);
    }
    Ok(())
}

#[test]
fn failed_compilation_retries_and_panics_discard_the_cache() -> anyhow::Result<()> {
    static ATTEMPTS: AtomicUsize = AtomicUsize::new(0);
    let p = HostProgram::parse(&entry("let j=c.submit(square,&x)?; j.join()"), "main")?;
    let exec = FlowExecutable::new(
        &p,
        compiled_probe(|_| {
            let n = ATTEMPTS.fetch_add(1, Ordering::SeqCst);
            anyhow::ensure!(n != 0, "first compilation failed");
            Ok(Box::new(move |_, _, input, _| {
                assert_ne!(n, 1, "injected panic");
                Ok(input.to_vec())
            }))
        }),
    );
    let run = || exec.run_with_counts(&[&[3.]], &[], &[]);
    assert!(
        run()
            .unwrap_err()
            .to_string()
            .contains("first compilation failed")
    );
    assert!(run().unwrap_err().to_string().contains("CPU job panicked"));
    assert_eq!(run()?, [3.]);
    assert_eq!(run()?, [3.]);
    assert_eq!(ATTEMPTS.load(Ordering::SeqCst), 3);
    Ok(())
}
