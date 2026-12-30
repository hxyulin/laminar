//! Trace storage identity at the backend boundary, independently of Metal.
use std::{
    cell::RefCell,
    rc::{Rc, Weak},
};

use laminar_core::lang::host::{
    FlowBackend, FlowExecutable, GpuTensor, HostIr, HostProgram, Launch, OpenDevice,
    ResidentCompletion,
};

const SOURCE: &str = include_str!("../../../examples/host/resident.lam");

#[derive(Clone, Default)]
struct Trace {
    events: Rc<RefCell<Vec<String>>>,
    allocations: Rc<RefCell<Vec<Weak<dyn std::any::Any>>>>,
    fail: Option<usize>,
}

impl Trace {
    fn allocate(&self, data: Vec<f32>) -> GpuTensor {
        let tensor = GpuTensor::new(data.len(), Rc::new(data));
        self.allocations
            .borrow_mut()
            .push(Rc::downgrade(&tensor.storage));
        tensor
    }

    fn check_released(&self) {
        assert!(
            self.allocations
                .borrow()
                .iter()
                .all(|v| v.upgrade().is_none())
        );
    }
}

impl FlowBackend for Trace {
    fn open(&mut self, _: OpenDevice, _: Option<u64>) -> anyhow::Result<()> {
        Ok(())
    }
    fn open_queue(&mut self, _: OpenDevice, _: OpenDevice) -> anyhow::Result<()> {
        Ok(())
    }
    fn discover(&mut self) -> anyhow::Result<Vec<u64>> {
        unreachable!()
    }
    fn max_buffer_length(&self, _: OpenDevice) -> anyhow::Result<usize> {
        Ok(1024)
    }
    fn dispatch(
        &mut self,
        _: usize,
        _: &HostIr,
        _: Launch,
        _: &[&[f32]],
        _: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        panic!("unexpected staged dispatch")
    }

    fn upload(&mut self, _: OpenDevice, input: &[f32]) -> anyhow::Result<GpuTensor> {
        self.events.borrow_mut().push("upload".into());
        Ok(self.allocate(input.to_vec()))
    }

    fn submit_resident(
        &mut self,
        stage: usize,
        _: &HostIr,
        launch: Launch,
        inputs: &[&GpuTensor],
        captures: &[f32],
    ) -> anyhow::Result<ResidentCompletion> {
        self.events.borrow_mut().push(format!("commit {stage}"));
        let trace = self.clone();
        let buffers: Vec<_> = inputs
            .iter()
            .map(|i| Rc::clone(&i.storage).downcast::<Vec<f32>>().unwrap())
            .collect();
        let gain = captures.first().copied();
        if stage < 2 {
            assert!(self.allocations.borrow()[0].ptr_eq(&Rc::downgrade(&inputs[0].storage)));
        }
        Ok(Box::new(move || {
            trace.events.borrow_mut().push(format!("wait {stage}"));
            anyhow::ensure!(trace.fail != Some(stage), "device failure {stage}");
            let first = &buffers[0];
            assert_eq!(first.len(), launch.len as usize);
            let values = match stage {
                0 => first.iter().map(|x| x * x).collect(),
                1 => first.iter().map(|x| x * gain.unwrap()).collect(),
                2 => first
                    .iter()
                    .zip(buffers[1].iter())
                    .map(|(x, y)| x + y)
                    .collect(),
                _ => unreachable!(),
            };
            Ok(trace.allocate(values))
        }))
    }

    fn download(&mut self, _: OpenDevice, input: &GpuTensor) -> anyhow::Result<Vec<f32>> {
        self.events.borrow_mut().push("download".into());
        assert_eq!(
            self.allocations
                .borrow()
                .iter()
                .filter(|v| v.upgrade().is_some())
                .count(),
            1
        );
        Ok(input.storage.downcast_ref::<Vec<f32>>().unwrap().clone())
    }
}

#[test]
fn one_upload_and_one_download_across_three_commands() -> anyhow::Result<()> {
    let p = HostProgram::parse(SOURCE, "main")?;
    assert_eq!(p.to_string(), SOURCE);
    assert!(p.emit_rust().is_err());
    let flow = p.flow().unwrap();
    assert_eq!(
        (flow.upload_sites, flow.download_sites, flow.gpu_job_sites),
        (1, 1, 1)
    );
    let trace = Trace::default();
    let exec = FlowExecutable::new(&p, trace.clone());
    exec.plan(3)?;
    assert_eq!(exec.run_with_counts(&[&[]], &[2.], &[])?, [] as [f32; 0]);
    assert!(exec.run_with_counts(&[&[1.; 257]], &[2.], &[]).is_err());
    assert!(trace.events.borrow().is_empty());
    assert_eq!(
        exec.run_with_counts(&[&[3., -2., 0.]], &[2.], &[])?,
        [15., 0., 0.]
    );
    assert_eq!(
        *trace.events.borrow(),
        [
            "upload", "commit 0", "commit 1", "wait 1", "wait 0", "commit 2", "wait 2", "download"
        ]
    );
    trace.check_released();
    Ok(())
}

#[test]
fn failure_drains_pending_readers_without_downloading() -> anyhow::Result<()> {
    for fail in [0, 1] {
        let p = HostProgram::parse(SOURCE, "main")?;
        let trace = Trace {
            fail: Some(fail),
            ..Trace::default()
        };
        let exec = FlowExecutable::new(&p, trace.clone());
        let err = exec.run_with_counts(&[&[1.]], &[2.], &[]).unwrap_err();
        assert!(format!("{err:#}").contains(&format!("device failure {fail}")));
        assert_eq!(
            *trace.events.borrow(),
            ["upload", "commit 0", "commit 1", "wait 1", "wait 0"]
        );
        trace.check_released();
    }
    Ok(())
}

#[test]
fn placement_mistakes_are_rejected_before_dispatch() {
    for (old, new, message) in [
        (
            "gpu.upload(&x)",
            "gpu.download(&x)",
            "requires a GPU tensor",
        ),
        ("gpu.upload(&x)", "gpu.upload(x)", "expected"),
        ("gpu.download(&result)", "Ok(result)", "explicit download"),
        (
            "gpu.download(&result)",
            "gpu.run(square, &result)",
            "download",
        ),
        (
            "gpu.download(&result)",
            "let v = read_one(&result)?; Ok(x)",
            "explicit download",
        ),
        (
            "gpu.download(&result)",
            "let cpu=Cpu::new()?; cpu.run(square, &result)",
            "before CPU",
        ),
        (
            "gpu.download(&result)",
            "let other=Gpu::new(0)?; other.download(&result)",
            "another GPU",
        ),
        (
            "let scaled = gpu.map",
            "let other=Gpu::new(0)?; let scaled = other.map",
            "another GPU",
        ),
        (
            "let input = gpu.upload",
            "let cpu=Cpu::new()?; let input = cpu.upload",
            "requires a GPU",
        ),
        ("&squared, &scaled", "&squared, &x", "cannot mix"),
        (
            "let squared = job.join()?;",
            "let squared = job.join()?; let extra=job.join()?;",
            "already joined",
        ),
    ] {
        let err = HostProgram::parse(&SOURCE.replace(old, new), "main").unwrap_err();
        assert!(err.to_string().contains(message), "{new}: {err}");
    }
}

#[test]
fn view_lengths_are_checked_before_resident_zip() -> anyhow::Result<()> {
    let src = "fn main(x: f32[N]) -> Result<f32[N]> {
        let gpu=Gpu::new(0)?; let v=x.slice(0..1)?;
        let a=gpu.upload(&x)?; let b=gpu.upload(&v)?;
        let c=gpu.zip(&a,&b,|p,q| p+q)?; gpu.download(&c)
    }";
    let trace = Trace::default();
    let exec = FlowExecutable::new(&HostProgram::parse(src, "main")?, trace.clone());
    let err = exec.run_with_counts(&[&[1., 2.]], &[], &[]).unwrap_err();
    assert!(format!("{err:#}").contains("equal tensor lengths"));
    assert_eq!(*trace.events.borrow(), ["upload", "upload"]);
    trace.check_released();
    Ok(())
}
