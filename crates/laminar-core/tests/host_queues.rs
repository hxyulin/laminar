//! Exercise queue identity and completion order without requiring an adapter.
use laminar_core::lang::{
    Span,
    host::{
        CpuTask, Device, FlowBackend, FlowExecutable, GpuCompletion, HostIr, HostProgram, Launch,
        OpenDevice,
    },
};
use std::{
    cell::RefCell,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

const QUEUES: &str = include_str!("../../../examples/host/queues.lam");
const MIXED: &str = include_str!("../../../examples/host/mixed_jobs.lam");

#[derive(Debug, PartialEq)]
enum Event {
    Open(Span),
    Queue(Span, Span),
    Commit(usize, Span),
    Wait(usize),
    Run(Span),
}

#[derive(Clone, Copy, Default)]
enum Failure {
    #[default]
    None,
    Submit,
    Completion,
    Cpu,
}

#[derive(Clone, Default)]
struct Adapter {
    trace: Rc<RefCell<Vec<Event>>>,
    cpu_done: Arc<AtomicBool>,
    failure: Failure,
}

impl FlowBackend for Adapter {
    fn discover(&mut self) -> anyhow::Result<Vec<u64>> {
        Ok(vec![7])
    }
    fn open(&mut self, d: OpenDevice, id: Option<u64>) -> anyhow::Result<()> {
        if d.device == Device::Gpu(0) {
            if let Some(id) = id {
                assert_eq!(id, 7);
            }
            self.trace.borrow_mut().push(Event::Open(d.span));
        }
        Ok(())
    }
    fn open_queue(&mut self, parent: OpenDevice, queue: OpenDevice) -> anyhow::Result<()> {
        assert_eq!(parent.device, queue.device);
        self.trace
            .borrow_mut()
            .push(Event::Queue(parent.span, queue.span));
        Ok(())
    }
    fn max_buffer_length(&self, _: OpenDevice) -> anyhow::Result<usize> {
        Ok(1024)
    }

    fn submit_gpu(
        &mut self,
        stage: usize,
        ir: &HostIr,
        launch: Launch,
        input: &[f32],
        captures: &[f32],
    ) -> anyhow::Result<GpuCompletion> {
        assert_eq!(launch.len as usize, input.len());
        assert_ne!(input.len(), 0);
        let trace = Rc::clone(&self.trace);
        let failure = self.failure;
        trace.borrow_mut().push(Event::Commit(stage, ir.open.span));
        anyhow::ensure!(
            !matches!(failure, Failure::Submit) || stage == 0,
            "commit failed"
        );
        let result = input
            .iter()
            .map(|v| v * captures.first().unwrap_or(v))
            .collect();
        Ok(Box::new(move || {
            trace.borrow_mut().push(Event::Wait(stage));
            anyhow::ensure!(
                matches!(failure, Failure::None),
                "device completion {stage} failed"
            );
            Ok(result)
        }))
    }

    fn prepare_cpu_job(
        &mut self,
        _: usize,
        _: &HostIr,
        _: Launch,
        input: Vec<f32>,
        _: Vec<f32>,
    ) -> anyhow::Result<CpuTask> {
        let done = Arc::clone(&self.cpu_done);
        let fail = matches!(self.failure, Failure::Cpu);
        Ok(Box::new(move |_| {
            done.store(true, Ordering::SeqCst);
            anyhow::ensure!(!fail, "CPU execution failed");
            Ok(input)
        }))
    }

    fn dispatch(
        &mut self,
        _: usize,
        ir: &HostIr,
        _: Launch,
        inputs: &[&[f32]],
        _: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        self.trace.borrow_mut().push(Event::Run(ir.open.span));
        Ok(inputs[0]
            .iter()
            .zip(inputs[1])
            .map(|(a, b)| a + b)
            .collect())
    }
}

#[test]
fn commits_precede_waits_and_parent_retains_default_queue() -> anyhow::Result<()> {
    use Event::{Commit, Open, Queue, Run, Wait};
    let p = HostProgram::parse(QUEUES, "main")?;
    assert_eq!(p.to_string(), QUEUES);
    let flow = p.flow().unwrap();
    assert_eq!(
        (flow.queue_sites, flow.job_sites, flow.gpu_job_sites),
        (2, 2, 2)
    );
    let left = p.stages()[0].open.span;
    let right = p.stages()[1].open.span;
    let gpu = p.stages()[2].open.span;
    assert!(left != right && gpu != left && gpu != right);
    let adapter = Adapter::default();
    let exec = FlowExecutable::new(&p, adapter.clone());
    exec.plan(3)?;
    assert_eq!(*adapter.trace.borrow(), Vec::new());
    assert_eq!(exec.run_with_counts(&[&[3.], &[4.]], &[], &[])?, [25.]);
    assert_eq!(
        *adapter.trace.borrow(),
        [
            Open(gpu),
            Queue(gpu, left),
            Queue(gpu, right),
            Commit(0, left),
            Commit(1, right),
            Wait(0),
            Wait(1),
            Run(gpu)
        ]
    );
    adapter.trace.borrow_mut().clear();
    exec.run_with_counts(&[&[], &[]], &[], &[])?;
    assert_eq!(
        *adapter.trace.borrow(),
        [Open(gpu), Queue(gpu, left), Queue(gpu, right)]
    );
    Ok(())
}

#[test]
fn one_queue_commits_in_source_order_and_can_join_backwards() -> anyhow::Result<()> {
    let src = QUEUES.replace("right.submit", "left.submit").replace(
        "let u = a.join()?;\n    let v = b.join()?;",
        "let v=b.join()?; let u=a.join()?;",
    );
    let p = HostProgram::parse(&src, "main")?;
    let q = p.stages()[0].open.span;
    let adapter = Adapter::default();
    FlowExecutable::new(&p, adapter.clone()).run_with_counts(&[&[2.], &[3.]], &[], &[])?;
    assert_eq!(
        &adapter.trace.borrow()[3..7],
        &[
            Event::Commit(0, q),
            Event::Commit(1, q),
            Event::Wait(1),
            Event::Wait(0)
        ]
    );
    Ok(())
}

#[test]
fn queues_and_jobs_respect_lexical_scope_and_aliases() -> anyhow::Result<()> {
    for (src,msg) in [
        (QUEUES.replace("Gpu::new(0)", "Cpu::new()"), "owning GPU"),
        (QUEUES.replace("right = gpu.queue", "right = left.queue"), "owning GPU"),
        (QUEUES.replace("b.join()", "a.join()"), "already joined"),
        (QUEUES.replace("let left = gpu.queue()?;", "if x.len()==1 { let left=gpu.queue()?; } else {}"), "unknown binding"),
        (QUEUES.replace("let a = left.submit(square, &x)?;", "let mut data=x; let view=data.slice(0..1)?; let a=left.submit(square,&view)?; data=right.run(square,&data)?;"), "borrowed by the job"),
        (QUEUES.replace("let u = a.join()?;", "let u = gpu.run(square,&x)?;"), "must be joined"),
    ] {
        let err=HostProgram::parse(&src,"main").unwrap_err();
        assert!(err.to_string().contains(msg),"{err}");
    }
    let src = QUEUES
        .replace(
            "    let gpu",
            "    if x.len() == 0 { Ok(x) } else { let gpu",
        )
        .replace("p + q)", "p + q) }");
    let p = HostProgram::parse(&src, "main")?;
    assert!(p.emit_rust().is_err());
    let exec = p.compile()?;
    assert_eq!(exec.run_with(&[&[], &[]], &[])?, Vec::<f32>::new());
    assert!(exec.run_with(&[&[1.], &[1.]], &[]).is_err());
    Ok(())
}

#[test]
fn commit_and_completion_failures_drain_unobserved_jobs() -> anyhow::Result<()> {
    let p = HostProgram::parse(QUEUES, "main")?;
    for failure in [Failure::Submit, Failure::Completion] {
        let adapter = Adapter {
            failure,
            ..Adapter::default()
        };
        let err = FlowExecutable::new(&p, adapter.clone())
            .run_with_counts(&[&[1.], &[2.]], &[], &[])
            .unwrap_err();
        let message = format!("{err:#}");
        let (first, cleanup) = message
            .split_once("while draining")
            .expect("sibling failure");
        let trace = adapter.trace.borrow();
        if matches!(failure, Failure::Submit) {
            assert!(
                first.contains("commit failed") && cleanup.contains("completion 0 failed"),
                "{message}"
            );
            assert_eq!(trace.last(), Some(&Event::Wait(0)));
        } else {
            assert!(
                first.contains("completion 0 failed") && cleanup.contains("completion 1 failed"),
                "{message}"
            );
            assert!(trace.ends_with(&[Event::Wait(0), Event::Wait(1)]));
        }
    }
    Ok(())
}

#[test]
fn cpu_and_gpu_failures_drain_each_other() -> anyhow::Result<()> {
    let p = HostProgram::parse(MIXED, "main")?;
    assert_eq!(p.to_string(), MIXED);
    let adapter = Adapter {
        failure: Failure::Cpu,
        ..Adapter::default()
    };
    let err = FlowExecutable::new(&p, adapter.clone())
        .run_with_counts(&[&[1.]], &[2.], &[])
        .unwrap_err();
    let message = format!("{err:#}");
    assert!(
        message.contains("CPU execution failed") && message.contains("completion 0 failed"),
        "{message}"
    );
    assert!(adapter.cpu_done.load(Ordering::SeqCst));
    let reversed = MIXED
        .replace("a = gpu.submit", "a = cpu.submit")
        .replace("b = cpu.submit", "b = gpu.submit");
    let p = HostProgram::parse(&reversed, "main")?;
    let adapter = Adapter {
        failure: Failure::Submit,
        ..Adapter::default()
    };
    let err = FlowExecutable::new(&p, adapter.clone())
        .run_with_counts(&[&[1.]], &[2.], &[])
        .unwrap_err();
    assert!(format!("{err:#}").contains("commit failed"));
    assert!(adapter.cpu_done.load(Ordering::SeqCst));
    Ok(())
}
