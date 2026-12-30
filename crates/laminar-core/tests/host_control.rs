//! Branches are checked statically, but only the selected path touches devices.

use std::{cell::RefCell, rc::Rc};

use laminar_core::lang::host::{
    Device, FlowBackend, FlowExecutable, HostIr, HostProgram, Launch, OpenDevice,
};

const CHOOSE: &str = include_str!("../../../examples/host/choose.lam");
const REPEAT: &str = include_str!("../../../examples/host/repeat.lam");
const THRESHOLD: &str = include_str!("../../../examples/host/threshold.lam");

#[test]
fn zero_dispatch_and_conditional_reads() -> anyhow::Result<()> {
    let identity = HostProgram::parse("fn main(x: f32[N]) -> Result<f32[N]> { Ok(x) }", "main")?;
    assert!(identity.stages().is_empty());
    let exec = identity.compile()?;
    assert_eq!(exec.run(&[3.])?, [3.]);
    assert_eq!(exec.run(&[])?, Vec::<f32>::new());
    let guarded = HostProgram::parse(
        "fn main(x: f32[N]) -> Result<f32[N]> {
            if x.len() == 1 {
                let a = read_one(&x)?;
                let cpu = Cpu::new()?;
                cpu.map(&x, |v| v + a)
            } else {
                Ok(x)
            }
        }",
        "main",
    )?
    .compile()?;
    assert_eq!(guarded.run(&[2.])?, [4.]);
    assert_eq!(guarded.run(&[2., 5.])?, [2., 5.]);
    let read = HostProgram::parse(THRESHOLD, "main")?.compile()?;
    for x in [&[][..], &[1., 2.]] {
        assert!(read.run(x).unwrap_err().to_string().contains("exactly one"));
    }
    Ok(())
}

#[test]
fn nested_control_carries_only_mutable_bindings() -> anyhow::Result<()> {
    let source = "fn main(x: f32[N], steps: u32) -> Result<f32[N]> {
        let mut y = x;
        let cpu = Cpu::new()?;
        for i in 0..steps {
            if i == 0 {
                y = cpu.map(&y, |v| v + 1.0)?;
            } else {
                for j in 0..i {
                    let a = read_one(&y)?;
                    y = cpu.map(&y, |v| v + a)?;
                }
            }
        }
        cpu.zip(&x, &y, |a, b| a + b)
    }";
    let p = HostProgram::parse(source, "main")?;
    assert_eq!(p.counts(), ["steps"]);
    let exec = p.compile()?;
    assert!(exec.run(&[2.]).is_err());
    assert!(exec.run_with_counts(&[&[2.]], &[], &[1, 2]).is_err());
    let x = [2.];
    for (steps, result) in [(0, 4.), (1, 5.), (3, 26.), (0, 4.)] {
        assert_eq!(exec.run_with_counts(&[&x], &[], &[steps])?, [result]);
    }
    assert_eq!(x, [2.]);
    Ok(())
}

#[test]
fn both_arms_and_loop_scopes_are_checked() {
    for (source, message) in [
        (CHOOSE.replace("cpu.run", "gpu.run"), "unknown binding"),
        (CHOOSE.replace("gpu.run", "cpu.run"), "unknown binding"),
        (REPEAT.replace("0..steps", "0..gain"), "u32 loop bound"),
        (REPEAT.replace("y = cpu", "x = cpu"), "immutable"),
        (REPEAT.replace("for step ", "for x "), "shadows"),
        (REPEAT.replace("Ok(y)", "Ok(step)"), "unknown binding"),
        (THRESHOLD.replace("if value", "if x"), "read_one"),
        (
            THRESHOLD.replace("if value", "if x.len()"),
            "unsigned integer",
        ),
        (
            THRESHOLD.replace("if value", "if x.threads()"),
            "requires a CPU",
        ),
    ] {
        let err = HostProgram::parse(&source, "main").expect_err("invalid program");
        assert!(err.to_string().contains(message), "{err} in {source}");
    }
}

#[derive(Default)]
struct Probe {
    ids: Vec<u64>,
    events: Vec<String>,
    fail: bool,
}

struct Fake(Rc<RefCell<Probe>>);

impl FlowBackend for Fake {
    fn discover(&mut self) -> anyhow::Result<Vec<u64>> {
        let mut probe = self.0.borrow_mut();
        probe.events.push("discover".into());
        Ok(probe.ids.clone())
    }

    fn open(&mut self, device: OpenDevice, id: Option<u64>) -> anyhow::Result<()> {
        self.0
            .borrow_mut()
            .events
            .push(format!("open {:?} {id:?}", device.device));
        Ok(())
    }

    fn max_buffer_length(&self, _: OpenDevice) -> anyhow::Result<usize> {
        anyhow::bail!("unexpected capability query")
    }

    fn dispatch(
        &mut self,
        _: usize,
        ir: &HostIr,
        _: Launch,
        inputs: &[&[f32]],
        _: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        let mut probe = self.0.borrow_mut();
        probe.events.push(
            match ir.device() {
                Device::Cpu => "cpu",
                Device::Gpu(_) => "gpu",
            }
            .into(),
        );
        anyhow::ensure!(!probe.fail, "first dispatch failed");
        Ok(inputs[0].iter().map(|x| x + x).collect())
    }
}

#[test]
fn snapshots_are_per_invocation_and_failure_never_retries_on_cpu() -> anyhow::Result<()> {
    let p = HostProgram::parse(CHOOSE, "main")?;
    let probe = Rc::new(RefCell::new(Probe::default()));
    let exec = FlowExecutable::new(&p, Fake(probe.clone()));
    let run = || exec.run_with_counts(&[&[1.]], &[], &[]);
    assert!(exec.run_with_counts(&[], &[], &[]).is_err());
    assert_eq!(run()?, [2.]);
    assert_eq!(probe.borrow().events, ["discover", "open Cpu None", "cpu"]);
    *probe.borrow_mut() = Probe {
        ids: vec![42],
        fail: true,
        events: vec![],
    };
    let err = run().unwrap_err();
    assert_eq!(err.root_cause().to_string(), "first dispatch failed");
    assert_eq!(
        probe.borrow().events,
        ["discover", "open Gpu(0) Some(42)", "gpu"]
    );
    probe.borrow_mut().events.clear();
    let repeat = HostProgram::parse(REPEAT, "main")?;
    let exec = FlowExecutable::new(&repeat, Fake(probe.clone()));
    assert!(exec.run_with_counts(&[&[2.]], &[3.], &[4]).is_err());
    assert_eq!(probe.borrow().events, ["open Cpu None", "cpu"]);
    Ok(())
}

#[test]
fn late_constructor_waits_for_the_preceding_dispatch() -> anyhow::Result<()> {
    let p = HostProgram::parse(
        "fn main(x: f32[N]) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let y = cpu.map(&x, |v| v + v)?;
            let gpu = Gpu::new(8)?;
            gpu.map(&y, |v| v * v)
        }",
        "main",
    )?;
    assert!(p.flow().is_some());
    let probe = Rc::new(RefCell::new(Probe {
        fail: true,
        ..Probe::default()
    }));
    let exec = FlowExecutable::new(&p, Fake(probe.clone()));
    assert!(exec.run_with_counts(&[&[2.]], &[], &[]).is_err());
    assert_eq!(probe.borrow().events, ["open Cpu None", "cpu"]);
    let error = p.compile()?.run(&[2.]).unwrap_err();
    assert!(error.to_string().contains("Gpu::new(8)"), "{error:#}");
    Ok(())
}
