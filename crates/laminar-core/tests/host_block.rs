//! Checked host blocks bind a one-dimensional grid to one guarded store.
use laminar_core::lang::host::{CpuMap, HostIr, HostProgram, Stage};

const BLOCK: &str = include_str!("../../../examples/host/block_relu.lam");

#[test]
fn block_round_trips_and_covers_each_tail() -> anyhow::Result<()> {
    let program = HostProgram::parse(BLOCK, "main")?;
    assert_eq!(program.to_string(), BLOCK);
    let ir = program.ir();
    assert_eq!(ir.block_threads(), Some(128));
    let exec = program.compile()?;
    let data: Vec<_> = (-130_i16..=130).map(f32::from).collect();
    for n in [0, 1, 127, 128, 129, 256, 257] {
        let launch = exec.plan(n)?;
        assert_eq!(launch, ir.plan_for(n)?);
        assert_eq!(launch.block, [128, 1, 1]);
        assert_eq!(launch.grid, [u32::try_from(n)?.div_ceil(128), 1, 1]);
        let input = &data[..n];
        let expected: Vec<_> = input.iter().map(|v| v.max(0.)).collect();
        assert_eq!(exec.run(input)?, expected);
    }
    // A syntactically valid map launch could miss the last element.
    let stage = CpuMap::compile(ir)?;
    let correct = ir.plan_for(257)?;
    let mut wrong = correct;
    wrong.grid[0] -= 1;
    for bad in [wrong, HostIr::plan(257)?] {
        assert!(stage.execute(bad, &[&data[..257]], &[]).is_err());
    }
    Ok(())
}

#[test]
#[cfg(target_pointer_width = "64")]
fn check_the_last_inactive_lane_without_allocating() -> anyhow::Result<()> {
    let limit = u32::MAX as usize;
    let program = HostProgram::parse(BLOCK, "main")?;
    let ir = program.ir();
    assert_eq!(ir.plan_for(limit)?.grid[0], 1 << 25);
    assert!(ir.plan_for(limit + 1).is_err());
    // 96 does not divide 2^32. Rounding up leaves lanes whose u32
    // indices would wrap back into the output, even under the bounds guard.
    let other = HostProgram::parse(&BLOCK.replace("128", "96"), "main")?;
    let error = other.ir().plan_for(limit).unwrap_err();
    assert!(error.to_string().contains("wrap"), "{error}");
    assert!(other.ir().plan_for(limit / 96 * 96).is_ok());
    Ok(())
}

#[test]
fn raw_block_rejects_incomplete_or_ambiguous_coverage() {
    for (from, to) in [
        ("grid (ceil_div(n, 128), 1, 1);", ""),
        ("ceil_div(n, 128)", "128"),
        ("ceil_div(n, 128)", "ceil_div(N, 128)"),
        ("128), 1, 1", "128), 2, 1"),
        ("128), 1, 1", "128), 1, 2"),
        ("128", "0"),
        ("128", "1025"),
        ("threads: 128", "threads: 64"),
        ("threads: 128;", "threads: 128; grid: [1, 1, 1];"),
        ("bid_x() * bdim_x() + ", ""),
        ("bdim_x()", "64u"),
        ("tid_x()", "tid_y()"),
        ("i < n", "i <= n"),
        ("i < n", "i < 10u"),
        ("y[i]", "y[0u]"),
        ("x[i]", "x[i + 1u]"),
        ("x[i]", "y[i]"),
        ("y[i] =", "y[i] = x[i]; y[i] ="),
        ("let i:", "let extra: f32 = x[0u]; let i:"),
        ("block {", "block { shared scratch: [f32; 32];"),
        ("&x, &mut y", "&y, &mut y"),
        ("&x, &mut y", "&mut y, &x"),
        ("cpu.run", "let held = y.slice(0..N)?; cpu.run"),
    ] {
        let source = BLOCK.replace(from, to);
        assert_ne!(source, BLOCK);
        assert!(
            HostProgram::parse(&source, "main").is_err(),
            "accepted {source}"
        );
    }
}

#[test]
fn state_and_full_length_views_follow_the_buffer_contract() -> anyhow::Result<()> {
    let src = "
        kernel update(act x: f32, state dst: f32, param k: f32, param size: u32) {
            grid (ceil_div(size, 64), 1, 1);
            block {
                let idx: u32 = bid_x() * bdim_x() + tid_x();
                lane_if (idx < size) { dst[idx] = dst[idx] + k * x[idx]; }
            }
            schedule { threads: 64; }
        }
        fn main(x: f32[N], init: f32[N], k: f32, end: u32) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let mut acc = init;
            let shared = x.slice(0..end)?;
            cpu.run(update, &shared, &mut acc, k, N)?;
            Ok(acc)
        }";
    let p = HostProgram::parse(src, "main")?;
    let formatted = p.to_string();
    assert_eq!(
        HostProgram::parse(&formatted, "main")?.to_string(),
        formatted
    );
    let exec = p.compile()?;
    let run = |end| exec.run_with_counts(&[&[1., 3.], &[7., 2.]], &[4.], &[end]);
    assert!(run(1).is_err());
    assert_eq!(run(2)?, [11., 14.]);
    for bad in [
        src.replace("x.slice", "acc.slice"),
        src.replace("dst[idx] + ", ""),
        src.replace("dst[idx] + ", "dst[0u] + "),
    ] {
        assert!(HostProgram::parse(&bad, "main").is_err());
    }
    Ok(())
}
