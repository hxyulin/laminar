//! Whole-vector state updates check every argument before dispatch.
use std::{cell::Cell, fmt::Write as _};

use laminar_core::{
    dsl::ArgRole,
    lang::host::{FlowBackend, FlowExecutable, HostIr, HostProgram, Launch, OpenDevice},
};

const ACCUMULATE: &str = include_str!("../../../examples/host/accumulate.lam");

#[test]
fn nested_shared_views_preserve_argument_order_and_owner_identity() -> anyhow::Result<()> {
    assert_eq!(
        HostProgram::parse(ACCUMULATE, "main")?.to_string(),
        ACCUMULATE
    );
    let src = ACCUMULATE
        .replace(
            "for step",
            "let full = x.slice(0..N)?; let part = full.slice(0..N)?; for step",
        )
        .replace("&x, &y", "&part, &x");
    let p = HostProgram::parse(&src, "main")?;
    let stage = p.ir();
    let accesses = stage.buffer_accesses();
    assert_eq!(accesses.len(), 3);
    assert_eq!(accesses[0].owner, accesses[1].owner);
    assert_ne!(accesses[0].slot, accesses[1].slot);
    assert_eq!(accesses[0].role, ArgRole::ActivationIn);
    assert_eq!(accesses[1].role, ArgRole::ActivationIn);
    assert_eq!(accesses[2].role, ArgRole::State);
    assert_eq!(accesses[2].owner, accesses[2].slot);
    assert_eq!(
        stage.inputs,
        accesses.iter().map(|a| a.slot).collect::<Vec<_>>()
    );
    let exec = p.compile()?;
    let got = exec.run_with_counts(&[&[2., 3.], &[50., 60.], &[1., -2.]], &[2.], &[2])?;
    assert_eq!(got, [13., 16.]);
    Ok(())
}

#[test]
fn conflicting_roles_wrong_arity_and_unrelated_live_borrows_are_rejected() {
    for (from, to, diagnostic) in [
        ("&x, &y, &mut acc", "&acc, &y, &mut acc", "aliases"),
        ("&x, &y, &mut acc", "&x, &acc, &mut acc", "aliases"),
        ("&x, &y, &mut acc", "&x, &mut acc, &y", "buffer 3"),
        (
            "&x, &y, &mut acc",
            "&x, &mut y, &mut acc",
            "only one mutable",
        ),
        ("&x, &y, &mut acc", "&x, &mut acc", "3 buffers"),
        ("&x, &y, &mut acc", "&x, &y, &y, &mut acc", "3 buffers"),
        ("&mut acc, gain,", "&mut acc,", "1 f32"),
        ("&mut acc, gain,", "&mut acc, steps,", "f32 scalar"),
        ("&mut acc, gain,", "&mut initial, gain,", "immutable"),
        (
            "cpu.run",
            "let held = acc.slice(0..N)?; cpu.run",
            "view borrows",
        ),
    ] {
        let src = ACCUMULATE.replace(from, to);
        let err = HostProgram::parse(&src, "main").unwrap_err();
        assert!(err.message.contains(diagnostic), "{err} in {src}");
    }

    let nested = ACCUMULATE.replace(
        "cpu.run",
        "let a = acc.slice(0..N)?; let b = a.slice(0..N)?; cpu.run",
    );
    for (from, to, diagnostic) in [
        ("&x, &y", "&x, &b", "aliases"),
        ("&mut acc", "&mut b", "borrowed view"),
    ] {
        let err = HostProgram::parse(&nested.replace(from, to), "main").unwrap_err();
        assert!(err.message.contains(diagnostic), "{err}");
    }
}

#[test]
fn a_shared_argument_beyond_the_mask_still_conflicts_with_state() -> anyhow::Result<()> {
    let mut params = String::new();
    for i in 0..32 {
        write!(params, "act a{i}: f32, ")?;
    }
    let args = "&x, ".repeat(32);
    let src = format!(
        "kernel wide(state dst: f32, {params}act last: f32, param n: u32) {{
            map i in 0..n {{ dst[i] = dst[i] + a0[i]; }}
        }}
        fn main(x: f32[N]) -> Result<f32[N]> {{
            let cpu = Cpu::new()?;
            let mut dst = x;
            cpu.run(wide, &mut dst, {args}&x, N)?;
            Ok(dst)
        }}"
    );
    let program = HostProgram::parse(&src, "main")?;
    assert_eq!(program.ir().buffer_accesses().len(), 34);
    let bad = src.replace("&x, N)?", "&dst, N)?");
    let error = HostProgram::parse(&bad, "main").unwrap_err();
    assert!(error.message.contains("aliases"), "{error}");
    Ok(())
}

struct Probe<'a>(&'a Cell<usize>);

impl FlowBackend for Probe<'_> {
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
        _: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        self.0.set(self.0.get() + 1);
        assert_eq!(inputs.len(), 3);
        assert_eq!(inputs[2], [7., 8.]);
        // A partial result must fail immediately, before a second iteration.
        Ok(vec![1.])
    }
}

#[test]
fn even_unused_views_must_cover_the_full_extent_before_dispatch() -> anyhow::Result<()> {
    let src = ACCUMULATE
        .replace(" + y[i]", "")
        .replace("steps: u32", "steps: u32, end: u32")
        .replace("cpu.run", "let v = y.slice(0..end)?; cpu.run")
        .replace("&x, &y", "&x, &v");
    let p = HostProgram::parse(&src, "main")?;
    let calls = Cell::new(0);
    let exec = FlowExecutable::new(&p, Probe(&calls));
    let run = |end| exec.run_with_counts(&[&[1., 2.], &[4., 5.], &[7., 8.]], &[2.], &[3, end]);
    for end in [0, 1] {
        assert!(run(end).is_err());
        assert_eq!(calls.get(), 0);
    }
    let error = run(2).unwrap_err();
    assert!(error.to_string().contains("wrong tensor length"), "{error}");
    assert_eq!(calls.get(), 1);
    Ok(())
}
