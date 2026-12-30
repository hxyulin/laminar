//! The input extent belongs to the entry. Each map uses its own view length.

use laminar_core::lang::host::HostProgram;
use laminar_runtime::host::HostExecutable;

fn compile(source: &str) -> anyhow::Result<HostExecutable> {
    HostExecutable::compile(&HostProgram::parse(source, "main")?)
}

const WINDOWS: &str =
    "fn main(x: f32[N], gain: f32, start: u32, lo: u32, hi: u32) -> Result<f32[_]> {
    let cpu = Cpu::new()?;
    let tail = x.slice(start..N)?;
    let doubled = cpu.map(&tail, |v| v + v)?;
    let left = doubled.slice(lo..hi)?;
    let right = tail.slice(lo..hi)?;
    let dev = Gpu::new(0)?;
    let merged = dev.zip(&left, &right, |a, b| a * gain + b)?;
    cpu.map(&merged, |v| v + 1.0)
}";

fn check_windows(exec: &HostExecutable) -> anyhow::Result<()> {
    let input: Vec<_> = (-150_i16..=150).map(f32::from).collect();
    // Reuse the same dispatch sites across block boundaries, empty calls and
    // equal-sized windows that start at different offsets in the same input.
    for (start, lo, hi, gain) in [
        (2_u32, 3_u32, 260_u32, 0.5),
        (7, 9, 266, -1.),
        (1, 1, 257, 2.),
        (3, 2, 257, 1.),
        (301, 0, 0, 1.),
        (1, 300, 300, 1.),
        (298, 2, 3, -3.),
    ] {
        let expected: Vec<_> = input[(start + lo) as usize..(start + hi) as usize]
            .iter()
            .map(|v| (v + v) * gain + v + 1.)
            .collect();
        let actual = exec.run_with_counts(&[&input], &[gain], &[start, lo, hi])?;
        assert_eq!(actual, expected, "start={start}, window={lo}..{hi}");
    }
    // The inner range fits the original input, but exceeds its two-element tail.
    let error = exec
        .run_with_counts(&[&input], &[1.], &[299, 0, 3])
        .unwrap_err();
    assert!(format!("{error:#}").contains("slice"), "{error:#}");
    assert_eq!(
        exec.run_with_counts(&[&input], &[1.], &[299, 0, 2])?,
        [448., 451.]
    );
    Ok(())
}

#[test]
fn nested_windows_on_inputs_and_intermediates_match_cpu_and_metal() -> anyhow::Result<()> {
    check_windows(&compile(&WINDOWS.replace("Gpu::new(0)", "Cpu::new()"))?)?;
    if let Err(error) = check_windows(&compile(WINDOWS)?) {
        let cause = error.root_cause().to_string();
        let optional = std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1");
        if optional
            && matches!(
                cause.as_str(),
                "no default Metal adapter is available"
                    | "Metal emission requires laminar-core/backend-metal"
            )
        {
            eprintln!("skipping live view comparison: {error:#}");
            return Ok(());
        }
        return Err(error);
    }
    Ok(())
}

#[test]
fn invalid_ranges_and_unequal_views_stop_before_later_constructors() -> anyhow::Result<()> {
    let exec = compile(
        "fn main(x: f32[N], start: u32, end: u32) -> Result<f32[_]> {
            let a = x.slice(start..end)?;
            let b = x.slice(0..2)?;
            let cpu = Cpu::new()?;
            let y = cpu.zip(&a, &b, |v, w| v + w)?;
            let gpu = Gpu::new(7)?;
            gpu.map(&y, |v| v)
        }",
    )?;
    for (bounds, message) in [
        ([2, 1], "slice"),
        ([0, u32::MAX], "slice"),
        ([2, 2], "length"),
        ([0, 3], "length"),
        ([1, 3], "Gpu::new(7)"),
    ] {
        let error = exec
            .run_with_counts(&[&[1., 2., 3.]], &[], &bounds)
            .unwrap_err();
        assert!(
            format!("{error:#}").contains(message),
            "{bounds:?}: {error:#}"
        );
    }
    Ok(())
}

#[test]
fn read_one_and_length_use_only_the_selected_subrange() -> anyhow::Result<()> {
    let exec = compile(
        "fn main(x: f32[N], start: u32, end: u32) -> Result<f32[N]> {
            let w = x.slice(start..end)?;
            if w.len() == 1 {
                let gain = read_one(&w)?;
                let cpu = Cpu::new()?;
                cpu.map(&x, |v| v * gain)
            } else {
                Ok(x)
            }
        }",
    )?;
    let input = [2., -3., 4.];
    let run = |bounds: [u32; 2]| exec.run_with_counts(&[&input], &[], &bounds);
    assert_eq!(run([0, 2])?, input);
    assert_eq!(run([3, 3])?, input);
    assert_eq!(run([1, 2])?, [-6., 9., -12.]);
    assert!(run([3, 4]).is_err());
    assert_eq!(run([2, 3])?, [8., -12., 16.]);
    Ok(())
}
