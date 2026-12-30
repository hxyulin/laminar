//! Checked ranges borrow their owners and bind a local map extent.

use std::cell::Cell;

use laminar_core::lang::host::{
    Device, FlowBackend, FlowExecutable, HostIr, HostProgram, Launch, OpenDevice,
};

const WINDOW: &str = include_str!("../../../examples/host/window.lam");

struct Inspect<'a> {
    expected: &'a [f32],
    calls: &'a Cell<usize>,
}

impl FlowBackend for Inspect<'_> {
    fn discover(&mut self) -> anyhow::Result<Vec<u64>> {
        anyhow::bail!("unexpected discovery")
    }

    fn open(&mut self, device: OpenDevice, _: Option<u64>) -> anyhow::Result<()> {
        assert_eq!(device.device, Device::Cpu);
        Ok(())
    }

    fn max_buffer_length(&self, _: OpenDevice) -> anyhow::Result<usize> {
        anyhow::bail!("unexpected GPU query")
    }

    fn dispatch(
        &mut self,
        _: usize,
        _: &HostIr,
        launch: Launch,
        inputs: &[&[f32]],
        _: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        self.calls.set(self.calls.get() + 1);
        assert_eq!(launch, HostIr::plan(self.expected.len())?);
        assert!(std::ptr::eq(inputs[0], self.expected));
        Ok(inputs[0].iter().map(|v| v + v).collect())
    }
}

#[test]
fn nested_views_borrow_the_original_allocation_and_launch_only_the_window() -> anyhow::Result<()> {
    let x: Vec<_> = (0..300_i16).map(f32::from).collect();
    let calls = Cell::new(0);
    let source = WINDOW
        .replace(
            "x.slice(start..end)?",
            "x.slice(5..N)?; let inner = window.slice(start..end)?",
        )
        .replace("&window", "&inner");
    let program = HostProgram::parse(&source, "main")?;
    let exec = FlowExecutable::new(
        &program,
        Inspect {
            expected: &x[7..264],
            calls: &calls,
        },
    );
    let run = |start, end| exec.run_with_counts(&[&x], &[], &[start, end]);
    for (lo, hi) in [(2, 296), (1, 0), (u32::MAX, u32::MAX), (0, u32::MAX)] {
        let error = run(lo, hi).unwrap_err().to_string();
        assert!(error.contains("tensor length 295"), "{error}");
    }
    assert_eq!(run(295, 295)?, Vec::<f32>::new());
    assert_eq!(calls.get(), 0);
    assert_eq!(
        run(2, 259)?,
        (7..264_i16).map(|v| f32::from(2 * v)).collect::<Vec<_>>()
    );
    assert_eq!(calls.get(), 1);
    Ok(())
}

#[test]
fn shape_obligations_precede_dispatch_even_after_helper_inlining() -> anyhow::Result<()> {
    let x = [0., 1., 2.];
    let calls = Cell::new(0);
    for source in [
        WINDOW.replace("f32[_]", "f32[N]"),
        WINDOW.replace(
            "cpu.run(twice, &window)",
            "cpu.zip(&window, &x, |a, b| a + b)",
        ),
        WINDOW.replace(
            "cpu.run(twice, &window)",
            "let mut y = x; y = cpu.map(&window, |v| v)?; Ok(y)",
        ),
        WINDOW.replace("cpu.run(twice, &window)", "apply(&cpu, &window, &x)")
            + "fn apply(c: &Device, a: &f32[M], b: &f32[M]) -> Result<f32[M]> { c.run(twice, a) }",
    ] {
        let p = HostProgram::parse(&source, "main")?;
        let exec = FlowExecutable::new(
            &p,
            Inspect {
                expected: &x,
                calls: &calls,
            },
        );
        for bounds in [[1, 1], [1, 3]] {
            let error = exec.run_with_counts(&[&x], &[], &bounds).unwrap_err();
            assert!(error.to_string().contains("length"), "{error:#}");
        }
    }
    assert_eq!(calls.get(), 0);
    Ok(())
}

#[test]
fn views_are_read_only_and_cannot_outlive_their_owners() {
    for (body, diagnostic) in [
        ("let w = x.slice(0..N)?; Ok(w)", "borrowed view"),
        (
            "let w = x.slice(0..N)?; let mut y = w; Ok(y)",
            "borrowed view",
        ),
        (
            "let w = x.slice(0..N)?; w = d.map(&x, |v| v)?; Ok(x)",
            "immutable",
        ),
        (
            "let mut y = x; let w = y.slice(0..N)?; if N > 0 { y = d.map(&x, |v| v)?; } else {} Ok(y)",
            "borrows",
        ),
        (
            "if N > 0 { let w = x.slice(0..1)?; } else {} d.map(&w, |v| v)",
            "unknown binding",
        ),
        ("let w = x.slice(gain..N)?; Ok(x)", "slice endpoint"),
        ("let w = d.slice(0..N)?; Ok(x)", "tensor binding"),
    ] {
        let source = format!(
            "fn main(x:f32[N], gain:f32) -> Result<f32[_]> {{ let d = Cpu::new()?; {body} }}"
        );
        let err = HostProgram::parse(&source, "main").expect_err("invalid view");
        assert!(err.message.contains(diagnostic), "{body}: {err}");
    }
}

#[test]
fn lexical_borrows_end_with_the_block_and_checks_follow_control_flow() -> anyhow::Result<()> {
    let p = HostProgram::parse(
        "fn main(x: f32[N]) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let mut y = x;
            for i in 0..N {
                if N > 0 {
                    let suffix = y.slice(i..N)?;
                    if suffix.len() == 1 {
                        let v = read_one(&suffix)?;
                        let seen = cpu.map(&suffix, |a| a + v)?;
                    } else {}
                } else {
                    let invalid = y.slice(2..1)?;
                }
                y = cpu.map(&y, |v| v + 1.0)?;
            }
            Ok(y)
        }",
        "main",
    )?;
    let exec = p.compile()?;
    assert_eq!(exec.run(&[])?, Vec::<f32>::new());
    assert_eq!(exec.run(&[0., 5., 10.])?, [3., 8., 13.]);
    Ok(())
}

#[test]
fn all_small_ranges_match_native_slices() -> anyhow::Result<()> {
    let p = HostProgram::parse(WINDOW, "main")?;
    assert_eq!(p.to_string(), WINDOW);
    let exec = p.compile()?;
    let x = [0., 1., 2., 3., 4.];
    for start in 0..=6 {
        for end in 0..=6 {
            let result = exec.run_with_counts(&[&x], &[], &[start, end]);
            if let Some(window) = x.get(start as usize..end as usize) {
                assert_eq!(result?, window.iter().map(|v| v + v).collect::<Vec<_>>());
            } else {
                assert!(result.is_err(), "{start}..{end}");
            }
        }
    }
    Ok(())
}
