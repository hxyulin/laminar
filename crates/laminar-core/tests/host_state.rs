//! A checked state update is a whole-vector read followed by one atomic replacement.
use std::{cell::RefCell, rc::Rc};

use laminar_core::lang::host::{
    FlowBackend, FlowExecutable, HostIr, HostProgram, Launch, OpenDevice,
};

const ADD: &str = include_str!("../../../examples/host/add_bias_inplace.lam");

#[test]
fn state_round_trips_and_binds_the_current_version() -> anyhow::Result<()> {
    let p = HostProgram::parse(ADD, "main")?;
    assert_eq!(p.to_string(), ADD);
    assert_eq!(p.stages().len(), 1);
    let x = [4., -1.];
    let exec = p.compile()?;
    assert_eq!(exec.run_with_counts(&[&x], &[0.5], &[3])?, [5.5, 0.5]);
    assert_eq!(exec.run_with_counts(&[&x], &[0.5], &[0])?, x);
    let before = ADD
        .replace("Result<f32[N]>", "Result<(f32[N], f32[N])>")
        .replace("Ok(y)", "Ok((x, y))")
        .replace("u32::try_from(N)?", "y.len()");
    let exec = HostProgram::parse(&before, "main")?.compile()?;
    assert_eq!(
        exec.run_outputs(&[&x], &[1.], &[2])?,
        [x.to_vec(), vec![6., 1.]]
    );
    Ok(())
}

#[test]
fn state_rejects_borrow_conflicts_wrong_roles_and_scalar_mismatches() {
    for (from, to) in [
        ("&mut y", "&mut x"),
        ("&mut y", "&y"),
        ("&mut y", "&x, &mut y"),
        ("&mut y, bias,", "&mut y,"),
        ("&mut y, bias,", "&mut y, bias, bias,"),
        ("&mut y, bias,", "&mut y, &bias,"),
        ("&mut y, bias,", "&mut y, steps,"),
        ("&mut y, bias,", "&mut y, y,"),
        ("&mut y, bias,", "&mut y, N,"),
        ("u32::try_from(N)?", "bias"),
        ("cpu.run", "let v = y.slice(0..N)?; cpu.run"),
        ("cpu.run", "let add_bias_inplace = Cpu::new()?; cpu.run"),
        ("x[i] + bias", "x[i+1] + bias"),
        ("x[i] + bias", "bias"),
        ("x[i] =", "x[0] ="),
        ("0..n", "0..1"),
        ("state x", "out x"),
        ("?)?;", "?);"),
    ] {
        let src = ADD.replace(from, to);
        assert!(HostProgram::parse(&src, "main").is_err(), "accepted {src}");
    }
}

struct Fault(Rc<RefCell<Vec<Vec<f32>>>>);

impl FlowBackend for Fault {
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
        inputs: &[&[f32]],
        captures: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        let mut seen = self.0.borrow_mut();
        seen.push(inputs[0].to_vec());
        if seen.len() == 2 {
            anyhow::bail!("injected failure");
        }
        Ok(inputs[0].iter().map(|x| x + captures[0]).collect())
    }
}

#[test]
fn a_failed_iteration_stops_before_the_next_read_and_discards_local_state() -> anyhow::Result<()> {
    let p = HostProgram::parse(ADD, "main")?;
    let seen = Rc::new(RefCell::new(Vec::new()));
    let exec = FlowExecutable::new(&p, Fault(seen.clone()));
    let input = [2., 4.];
    let run = |steps| exec.run_with_counts(&[&input], &[1.], &[steps]);
    assert_eq!(
        run(4).unwrap_err().root_cause().to_string(),
        "injected failure"
    );
    assert_eq!(*seen.borrow(), [vec![2., 4.], vec![3., 5.]]);
    assert_eq!(run(1)?, [3., 5.]);
    assert_eq!(seen.borrow()[2], input);
    Ok(())
}

#[test]
fn keel_emission_checks_placement_and_feature() -> anyhow::Result<()> {
    let cpu = HostProgram::parse(ADD, "main")?;
    let gpu = HostProgram::parse(&ADD.replace("Cpu::new()", "Gpu::new(0)"), "main")?;
    assert!(gpu.ir().emit_keel().is_err());
    #[cfg(feature = "backend-keel")]
    {
        let (text, symbol) = cpu.ir().emit_keel()?;
        assert!(text.contains(&format!("@{symbol}_thunk")));
    }
    #[cfg(not(feature = "backend-keel"))]
    assert!(cpu.ir().emit_keel().is_err());
    Ok(())
}
