//! CPU owners are linear even though execution is synchronous.
use laminar_core::lang::host::{Cpu, HostProgram};

const PROGRAM: &str = include_str!("../../../examples/host/partition.lam");

#[test]
fn budget_is_conserved_and_count_arithmetic_is_checked() -> Result<(), String> {
    let (left, rest) = Cpu::with_threads(8)?.split_at(3)?;
    let (middle, right) = rest.split_at(2)?;
    assert_eq!(
        (left.threads(), middle.threads(), right.threads()),
        (3, 2, 3)
    );
    let joined = Cpu::combine(middle, left)?;
    assert_eq!(joined.threads(), 5);
    assert_eq!(Cpu::combine(joined, right)?.threads(), 8);
    assert_eq!(
        Cpu::combine(Cpu::with_threads(1)?, Cpu::with_threads(3)?)?.threads(),
        4
    );
    assert!(Cpu::combine(Cpu::with_threads(u32::MAX)?, Cpu::with_threads(1)?).is_err());
    assert!(Cpu::with_threads(0).is_err());
    for cut in [0, 1, 2, u32::MAX] {
        assert!(Cpu::with_threads(1)?.split_at(cut).is_err());
    }
    Ok(())
}

#[test]
fn dynamic_splits_are_fallible_per_call_even_on_empty_inputs() -> anyhow::Result<()> {
    let p = HostProgram::parse(PROGRAM, "main")?;
    assert_eq!(p.to_string(), PROGRAM);
    let exec = p.compile()?;
    for counts in [[0, 0], [1, 1], [4, 0], [4, 4], [4, 5]] {
        assert!(exec.run_with_counts(&[&[]], &[], &counts).is_err());
    }
    for counts in [[2, 1], [5, 2], [8, 6]] {
        assert_eq!(
            exec.run_with_counts(&[&[-2., 0., 3.]], &[], &counts)?,
            [0., 0., 15.]
        );
    }
    Ok(())
}

fn entry(body: &str) -> String {
    format!("fn main(x:f32[N]) -> Result<f32[N]> {{ {body} }}")
}

#[test]
fn moving_an_owner_invalidates_every_later_use() {
    for (body, why) in [
        (
            "let c = Cpu::new()?; let (a,b) = c.split_at(1)?; c.map(&x, |v| v)",
            "moved",
        ),
        (
            "let c = Cpu::new()?; let d = Cpu::combine(c,c)?; Ok(x)",
            "moved",
        ),
        (
            "let c = Cpu::new()?; let (a,b) = c.split_at(1)?; let d = Cpu::combine(a,b)?; if b.threads() > 1 { Ok(x) } else { Ok(x) }",
            "moved",
        ),
        (
            "let c = Cpu::new()?; if N > 0 { let (a,b) = c.split_at(1)?; } else {} c.map(&x, |v| v)",
            "moved",
        ),
        (
            "let c = Cpu::new()?; for step in 0..N { let (a,b) = c.split_at(1)?; } Ok(x)",
            "outer CPU",
        ),
        (
            "let gpu = Gpu::new(0)?; let (a,b) = gpu.split_at(1)?; Ok(x)",
            "owned CPU",
        ),
        (
            "let c = Cpu::new()?; let (a,a) = c.split_at(1)?; Ok(x)",
            "shadows",
        ),
    ] {
        let err = HostProgram::parse(&entry(body), "main").unwrap_err();
        assert!(err.message.contains(why), "{body}: {err}");
    }
}

#[test]
fn nested_budgets_are_queryable_and_branch_local() -> anyhow::Result<()> {
    let source = entry(
        "let cpu = Cpu::with_threads(8)?;
        let (a,b) = cpu.split_at(3)?;
        let (c,d) = b.split_at(2)?;
        let e = Cpu::combine(a,c)?;
        if e.threads() == 5 {
            if d.threads() == 3 {
                let all = Cpu::combine(e,d)?;
                if all.threads() == 8 { all.map(&x, |v| v + v) } else { Ok(x) }
            } else { Ok(x) }
        } else { Ok(x) }",
    );
    let p = HostProgram::parse(&source, "main")?;
    assert_eq!(p.compile()?.run(&[2.])?, [4.]);
    let scoped =
        entry("for i in 0..N { let c = Cpu::with_threads(2)?; let (a,b) = c.split_at(1)?; } Ok(x)");
    assert_eq!(
        HostProgram::parse(&scoped, "main")?
            .compile()?
            .run(&[1., 2.])?,
        [1., 2.]
    );
    Ok(())
}

#[test]
fn class_queries_are_data_and_affinity_is_not_inferred() -> anyhow::Result<()> {
    let info = Cpu::info().map_err(anyhow::Error::msg)?;
    assert!(info.parallelism > 0);
    assert!(!info.supports_affinity);
    assert!(!info.has_core_topology);
    let source = entry(
        r#"let cpu = Cpu::with_threads(1)?;
        if Cpu::info()?.supports_affinity { Ok(x) } else {
            if Cpu::info()?.has_core_topology { Ok(x) } else {
                if Cpu::info()?.classes.class("Super").len() > 0 {
                    cpu.map(&x, |v| v + 1.0)
                } else { cpu.map(&x, |v| v + 2.0) }
            }
        }"#,
    );
    let p = HostProgram::parse(&source, "main")?;
    let p = HostProgram::parse(&p.to_string(), "main")?;
    let expected = if info.class("Super").count() > 0 {
        2.
    } else {
        3.
    };
    assert_eq!(p.compile()?.run(&[1.])?, [expected]);
    Ok(())
}

#[test]
fn map_ranges_use_distinct_workers_and_join_before_return() -> anyhow::Result<()> {
    use laminar_core::lang::host::{HostIr, StageLayout};
    use std::sync::Mutex;
    let prog = HostProgram::parse(include_str!("../../../examples/host/twice.lam"), "main")?;
    let layout = StageLayout::new(prog.ir())?;
    let input: Vec<_> = (0_u16..32_771).map(|i| f32::from(i % 101)).collect();
    let launch = HostIr::plan(input.len())?;
    for workers in [1, 2, 5] {
        let cpu = Cpu::with_threads(workers).map_err(anyhow::Error::msg)?;
        let ids = Mutex::new(std::collections::HashSet::new());
        let actual = layout.execute_on(&cpu, launch, &[&input], &[], |local, sources, out| {
            assert_eq!(local.len as usize, out.len());
            assert_eq!(sources[0].len(), out.len());
            ids.lock().unwrap().insert(std::thread::current().id());
            out.copy_from_slice(sources[0]);
            Ok(())
        })?;
        assert_eq!(input, actual);
        let expected = (workers as usize).min(std::thread::available_parallelism()?.get());
        assert_eq!(ids.into_inner().unwrap().len(), expected);
    }
    Ok(())
}
