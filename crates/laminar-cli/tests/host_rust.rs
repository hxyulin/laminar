//! Compile the CLI's standalone Rust as an embedding would, then compare it
//! with the checked CPU interpreter on the same inputs and launch boundaries.

use std::{
    env,
    fmt::Write as _,
    fs,
    path::Path,
    process::{Command, Output},
};

use laminar_core::lang::host::{Executable, HostProgram};

const TWICE: &str = include_str!("../../../examples/host/twice.lam");
const SQUARES: &str = include_str!("../../../examples/host/squares.lam");

// Exercise source names that cannot be pasted into Rust, and an expression
// whose grouping and intermediate f32 rounding must survive optimization.
const GROUPED: &str = "
fn match(type: f32[K]) -> Result<f32[K]> {
    let ref = Cpu::new()?;
    ref.run(async, &type)
}
kernel async(move: f32[B]) -> f32[B] {
    map loop in 0..B {
        let v = move[loop];
        let grouped = (v * v + v) * (v + v);
        grouped + max(-v, 0.0) / 2.0
    }
}";

fn emit(path: &Path, entry: &str) -> std::io::Result<Output> {
    Command::new(env!("CARGO_BIN_EXE_laminar"))
        .arg("host")
        .arg(path)
        .args(["--entry", entry, "--emit-rust"])
        .output()
}

fn succeeded(output: &Output) {
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

fn emit_module(dir: &Path, module: &str, entry: &str) -> anyhow::Result<HostProgram> {
    let source = fs::read_to_string(dir.join("program.lam"))?;
    let program = HostProgram::parse(&source, entry)?;
    let result = emit(&dir.join("program.lam"), entry)?;
    succeeded(&result);
    let rust = String::from_utf8(result.stdout)?;
    let expected = program.emit_rust()?;
    assert_eq!(rust.trim_end(), expected.trim_end());
    assert_eq!(expected, HostProgram::parse(&source, entry)?.emit_rust()?);
    fs::write(dir.join(format!("{module}.rs")), rust)?;

    Ok(program)
}

fn check_plans(exe: &Executable, module: &str, checks: &mut String) -> anyhow::Result<()> {
    let max = u32::MAX as usize;
    for n in [
        0,
        1,
        127,
        128,
        129,
        256,
        257,
        max - 255,
        max - 254,
        max,
        usize::MAX,
    ] {
        let expected = exe
            .plan(n)
            .map(|p| (p.len, p.grid, p.block, p.bytes_per_buffer))
            .map_err(|err| err.to_string());
        writeln!(
            checks,
            "assert_eq!({module}::plan({n}).map(|p| (p.len, p.grid, p.block, p.bytes_per_buffer)), {expected:?});"
        )?;
    }
    Ok(())
}

fn check_entry(dir: &Path, module: &str, entry: &str, checks: &mut String) -> anyhow::Result<()> {
    let exe = emit_module(dir, module, entry)?.compile()?;
    check_plans(&exe, module, checks)?;
    let tail: Vec<_> = (-128_i16..=128).map(|i| f32::from(i) / 17.).collect();
    for input in [&[][..], &[-0.], &[-2., 0., 3.], &[0.1, -1.000_1], &tail] {
        let bits: Vec<_> = input.iter().map(|x| x.to_bits()).collect();
        let expected: Vec<_> = exe.run(input)?.into_iter().map(f32::to_bits).collect();
        writeln!(checks, "check({module}::run, &{bits:?}, &{expected:?});")?;
    }
    Ok(())
}

fn check_composition(dir: &Path, checks: &mut String) -> anyhow::Result<()> {
    let path = dir.join("program.lam");
    let zip = "fn main(x: f32[N], y: f32[N], gain: f32) -> Result<f32[N]> {
        let dev = Cpu::new()?;
        dev.zip(&x, &y, |a, b| a * gain + b)
    }";
    fs::write(&path, zip)?;
    let zipped = emit_module(dir, "zipped", "main")?.compile()?;
    let chained = "fn main(x: f32[N], gain: f32) -> Result<f32[N]> {
        let dev = Cpu::new()?;
        let clean = dev.map(&x, |v| clamp(v, -10.0, 10.0))?;
        dev.map(&clean, |v| silu(v * gain))
    }";
    fs::write(&path, chained)?;
    let chained = emit_module(dir, "chained", "main")?.compile()?;

    // Input order differs from declaration order, as does the first use
    // of each scalar. The result of the first stage dies after stage two.
    let reordered = "fn main(x: f32[N], y: f32[N], bias: f32, gain: f32) -> Result<f32[N]> {
        let dev = Cpu::new()?;
        let mixed = dev.zip(&y, &x, |u, v| u * gain + v + bias * gain)?;
        let scaled = dev.map(&mixed, |v| v * gain)?;
        dev.zip(&x, &scaled, |a, b| a + b)
    }";
    fs::write(&path, reordered)?;
    let reordered = emit_module(dir, "reordered", "main")?.compile()?;

    let x = [-11.0_f32, -1.000_1, -0.0, 0.5, 12.0];
    let y = [0.5_f32, -1.000_1, -0.0, -1.0, 3.0];
    writeln!(checks, "let x = {x:?}; let y = {y:?};")?;
    for gain in [-1.000_1_f32, 0.0, 2.0] {
        let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let zip_bits = bits(zipped.run_with(&[&x, &y], &[gain])?);
        let chain_bits = bits(chained.run_with(&[&x], &[gain])?);
        let reordered_bits = bits(reordered.run_with(&[&x, &y], &[0.25, gain])?);
        let expected: Vec<_> = x
            .into_iter()
            .zip(y)
            .map(|(a, b)| (a + (b * gain + a + 0.25 * gain) * gain).to_bits())
            .collect();
        assert_eq!(reordered_bits, expected);
        writeln!(
            checks,
            "assert_eq!(bits(zipped::run_with(&[&x, &y], &[{gain:?}]).unwrap()), {zip_bits:?});
             assert_eq!(bits(chained::run_with(&[&x], &[{gain:?}]).unwrap()), {chain_bits:?});
             assert_eq!(bits(reordered::run_with(&[&x, &y], &[0.25, {gain:?}]).unwrap()), {reordered_bits:?});"
        )?;
    }
    for (args, err) in [
        ("&[&x, &[]], &[1.0]", zipped.run_with(&[&x, &[]], &[1.0])),
        ("&[&x], &[1.0]", zipped.run_with(&[&x], &[1.0])),
        ("&[&[], &[]], &[]", zipped.run_with(&[&[], &[]], &[])),
    ] {
        writeln!(
            checks,
            "assert_eq!(zipped::run_with({args}).unwrap_err(), {:?});",
            err.unwrap_err().to_string()
        )?;
    }
    checks.push_str("assert!(zipped::run_with(&[&[], &[]], &[1.0]).unwrap().is_empty());");
    Ok(())
}

#[test]
fn square_helper_lowers_to_the_handwritten_multiply() -> anyhow::Result<()> {
    let inline = TWICE
        .replace("twice", "squares")
        .replace("x[i] + x[i]", "x[i] * x[i]");
    let helper = HostProgram::parse(SQUARES, "main")?;
    let handwritten = HostProgram::parse(&inline, "main")?;
    assert_eq!(helper.to_string(), SQUARES);
    assert_eq!(helper.kernel(), handwritten.kernel());
    assert_eq!(helper.emit_rust()?, handwritten.emit_rust()?);
    assert_eq!(helper.compile()?.run(&[-2., 0., 3.])?, [4., 0., 9.]);

    // The CLI includes the Metal emitter even on hosts without a Metal device.
    let metal = |source: &str| {
        HostProgram::parse(&source.replace("Cpu::new()", "Gpu::new(0)"), "main")?
            .ir()
            .emit_metal()
    };
    assert_eq!(metal(SQUARES)?, metal(&inline)?);
    Ok(())
}

#[test]
fn generated_rust_matches_dynamic_interpreter() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    fs::write(dir.join("program.lam"), format!("{TWICE}\n{GROUPED}"))?;
    let mut checks = String::new();
    check_entry(dir, "twice", "main", &mut checks)?;
    check_entry(dir, "grouped", "match", &mut checks)?;
    fs::write(dir.join("program.lam"), SQUARES)?;
    check_entry(dir, "squares", "main", &mut checks)?;
    let named = "fn square_value(x: f32) -> f32 { x * x }
        fn main(x: f32[N]) -> Result<f32[N]> {
            let dev = Cpu::new()?;
            dev.map(&x, square_value)
        }";
    fs::write(dir.join("program.lam"), named)?;
    check_entry(dir, "named", "main", &mut checks)?;
    assert_eq!(
        fs::read(dir.join("named.rs"))?,
        fs::read(dir.join("squares.rs"))?
    );
    check_composition(dir, &mut checks)?;
    let harness = "
        mod twice;
        mod grouped;
        mod squares;
        mod named;
        mod zipped;
        mod chained;
        mod reordered;
        fn bits(values: Vec<f32>) -> Vec<u32> {
            values.into_iter().map(f32::to_bits).collect()
        }
        fn check(run: fn(&[f32]) -> Result<Vec<f32>, String>, bits: &[u32], expected: &[u32]) {
            let input: Vec<_> = bits.iter().copied().map(f32::from_bits).collect();
            let output = run(&input).unwrap();
            if !input.is_empty() { assert_ne!(input.as_ptr(), output.as_ptr()); }
            assert_eq!(input.into_iter().map(f32::to_bits).collect::<Vec<_>>(), bits);
            assert_eq!(output.into_iter().map(f32::to_bits).collect::<Vec<_>>(), expected);
        }
    ";
    run_harness(dir, harness, &checks)
}

fn run_harness(dir: &Path, harness: &str, checks: &str) -> anyhow::Result<()> {
    fs::write(
        dir.join("main.rs"),
        format!("{harness} fn main() {{ {checks} }}"),
    )?;
    let binary = dir.join(format!("parity{}", env::consts::EXE_SUFFIX));
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    succeeded(
        &Command::new(rustc)
            .current_dir(dir)
            .args([
                "--edition=2024",
                "-O",
                "-Dwarnings",
                "-Funsafe-code",
                "main.rs",
                "-o",
            ])
            .arg(&binary)
            .output()?,
    );
    succeeded(&Command::new(binary).current_dir(dir).output()?);
    Ok(())
}

#[test]
fn unsupported_gpu_fails_before_emitting_any_source() -> anyhow::Result<()> {
    let source = TWICE.replace("Cpu::new()", "Gpu::new(7)");
    let program = HostProgram::parse(&source, "main")?;
    let Err(error) = program.compile() else {
        panic!("GPU unexpectedly available")
    };
    assert_eq!(
        program.emit_rust().unwrap_err().to_string(),
        error.to_string()
    );
    // Even an inactive discovery branch requires a runtime unavailable to standalone Rust.
    let guarded = "fn main(x: f32[N]) -> Result<f32[N]> {
        if x.len() == 0 {
            let devices = Gpu::list()?;
            Ok(x)
        } else {
            Ok(x)
        }
    }";
    let program = HostProgram::parse(guarded, "main")?;
    assert_eq!(program.compile()?.run(&[2.])?, [2.]);
    let discovery = program.emit_rust().unwrap_err().to_string();
    assert!(discovery.contains("GPU discovery"));
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("gpu.lam");
    for (source, expected) in [(source.as_str(), error.to_string()), (guarded, discovery)] {
        fs::write(&path, source)?;
        let output = emit(&path, "main")?;
        assert!(!output.status.success());
        assert_eq!(output.stdout, Vec::<u8>::new());
        assert!(String::from_utf8(output.stderr)?.contains(&expected));
    }
    Ok(())
}

#[test]
fn generated_control_flow_matches_the_interpreter() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let path = dir.join("program.lam");
    let source = "
        fn main(x: f32[N], gain: f32, steps: u32) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let mut y = x;
            for i in 0..steps {
                if i == 0 {
                    y = cpu.map(&y, |v| v * gain)?;
                } else {
                    let seed = read_one(&y)?;
                    y = cpu.map(&y, |v| v + seed)?;
                }
            }
            Ok(y)
        }";
    fs::write(&path, source)?;
    let repeated = emit_module(dir, "repeated", "main")?.compile()?;
    let mut checks = String::new();
    // A failing read in the second iteration must not affect zero or one iteration.
    for x in [&[][..], &[-1.000_1_f32], &[1., -0., 1.5]] {
        for steps in [0, 1, 2, 5] {
            let expected = repeated.run_with_counts(&[x], &[1.000_1], &[steps]);
            let run = format!("repeated::run_with_counts(&[&{x:?}], &[1.000_1], &[{steps}])");
            if steps >= 2 && x.len() != 1 {
                let error = expected.unwrap_err().to_string();
                assert!(error.contains("read_one requires exactly one element"));
                writeln!(checks, "assert_eq!({run}.unwrap_err(), {error:?});")?;
            } else {
                let bits: Vec<_> = expected?.into_iter().map(f32::to_bits).collect();
                writeln!(checks, "assert_eq!(bits({run}.unwrap()), {bits:?});")?;
            }
        }
    }
    let wrong_count = repeated.run_with_counts(&[&[1.]], &[1.], &[]).unwrap_err();
    writeln!(
        checks,
        "assert_eq!(repeated::run_with_counts(&[&[1.]], &[1.], &[]).unwrap_err(), {:?});",
        wrong_count.to_string()
    )?;
    let conditional = "
        fn main(x: f32[N]) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            if x.len() == 1 {
                let seed = read_one(&x)?;
                if seed < 0.0 {
                    cpu.map(&x, |v| v * seed)
                } else {
                    Ok(x)
                }
            } else {
                if cpu.threads() >= 1 {
                    cpu.map(&x, |v| v + v)
                } else {
                    Ok(x)
                }
            }
        }";
    fs::write(&path, conditional)?;
    let conditional = emit_module(dir, "conditional", "main")?.compile()?;
    for input in [&[][..], &[-1.000_1_f32], &[2.], &[-1., 0., 3.]] {
        let expected: Vec<_> = conditional
            .run(input)?
            .into_iter()
            .map(f32::to_bits)
            .collect();
        writeln!(
            checks,
            "assert_eq!(bits(conditional::run(&{input:?}).unwrap()), {expected:?});"
        )?;
    }
    check_nested_loops(dir, &mut checks)?;
    let harness = "
        mod repeated;
        mod conditional;
        mod nested;
        fn bits(values: Vec<f32>) -> Vec<u32> {
            values.into_iter().map(f32::to_bits).collect()
        }
    ";
    run_harness(dir, harness, &checks)
}

fn check_nested_loops(dir: &Path, checks: &mut String) -> anyhow::Result<()> {
    let source = "
        fn main(x: f32[N], gain: f32) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let mut y = x;
            if Cpu::info()?.parallelism > 0 {
                for i in 0..4 {
                    for j in 0..i {
                        if gain == 0.1 {
                            y = cpu.zip(&y, &x, |a, b| a + b)?;
                        } else {
                            y = cpu.map(&y, |v| v * gain)?;
                        }
                    }
                }
            } else {}
            Ok(y)
        }";
    fs::write(dir.join("program.lam"), source)?;
    let nested = emit_module(dir, "nested", "main")?.compile()?;
    let input = [1.0_f32, 2.0];
    // The inner loop runs six times. The literal compares in the f32 domain.
    for (gain, values) in [(0.1_f32, [7., 14.]), (2., [64., 128.])] {
        let expected = nested.run_with(&[&input], &[gain])?;
        assert_eq!(expected, values);
        writeln!(
            checks,
            "assert_eq!(nested::run_with(&[&{input:?}], &[{gain:?}]).unwrap(), {expected:?});"
        )?;
    }
    Ok(())
}

#[test]
fn generated_views_match_the_interpreter() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let source = "
        fn window(x: f32[N], start: u32, end: u32) -> Result<f32[_]> {
            let cpu = Cpu::new()?;
            let tail = x.slice(start..N)?;
            let part = tail.slice(0..end)?;
            let first = cpu.map(&part, |v| v + v)?;
            let mut y = first;
            for i in 0..part.len() {
                let suffix = first.slice(i..first.len())?;
                if suffix.len() == 1 {
                    let seed = read_one(&suffix)?;
                    y = cpu.map(&y, |v| v + seed)?;
                } else {}
            }
            Ok(y)
        }
        fn pair(x: f32[N], start: u32, end: u32) -> Result<f32[_]> {
            let cpu = Cpu::new()?;
            let left = x.slice(0..end)?;
            let right = x.slice(start..N)?;
            cpu.zip(&left, &right, |a, b| a + b)
        }
        fn pass(cpu: &Device, a: &f32[N], b: &f32[N]) -> Result<f32[N]> {
            cpu.map(a, |v| v * v)
        }
        fn helper(x: f32[N], start: u32, end: u32) -> Result<f32[_]> {
            let cpu = Cpu::new()?;
            let left = x.slice(0..end)?;
            let right = x.slice(start..N)?;
            pass(&cpu, &left, &right)
        }
        fn fixed(x: f32[N], start: u32, end: u32) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let part = x.slice(start..end)?;
            cpu.map(&part, |v| v + v)
        }
        fn stored(x: f32[N], start: u32, end: u32) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let part = x.slice(start..end)?;
            let y = cpu.map(&part, |v| v + v)?;
            Ok(y)
        }
        fn read(x: f32[N], start: u32, end: u32) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let part = x.slice(start..end)?;
            let seed = read_one(&part)?;
            cpu.map(&x, |v| v * seed)
        }
        fn assign(x: f32[N], start: u32, end: u32) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let part = x.slice(start..end)?;
            let mut y = x;
            y = cpu.map(&part, |v| v + v)?;
            Ok(y)
        }";
    fs::write(dir.join("program.lam"), source)?;
    let mut checks = String::new();
    let mut harness = String::new();
    let x = [1.0_f32, 2.0, 3.0, 4.0];
    for entry in [
        "window", "pair", "helper", "fixed", "stored", "read", "assign",
    ] {
        let exe = emit_module(dir, entry, entry)?.compile()?;
        writeln!(harness, "mod {entry};")?;
        for counts in [
            [0, 4],
            [2, 2],
            [4, 0],
            [3, 2],
            [2, 3],
            [0, 0],
            [4, 4],
            [0, u32::MAX],
        ] {
            let run = format!("{entry}::run_with_counts(&[&{x:?}], &[], &{counts:?})");
            match exe.run_with_counts(&[&x], &[], &counts) {
                Ok(result) => writeln!(checks, "assert_eq!({run}.unwrap(), &{result:?}[..]);")?,
                Err(error) => writeln!(
                    checks,
                    "assert_eq!({run}.unwrap_err(), {:?});",
                    error.to_string()
                )?,
            }
        }
    }
    checks.push_str(
        "
        assert_eq!(window::run_with_counts(&[&[1.,2.,3.,4.]], &[], &[2,2]).unwrap(), [14.,16.]);
        assert!(pair::run_with_counts(&[&[1.,2.,3.,4.]], &[], &[0,0]).is_err());
        assert!(helper::run_with_counts(&[&[1.,2.,3.,4.]], &[], &[0,0]).is_err());
        assert!(fixed::run_with_counts(&[&[1.,2.,3.,4.]], &[], &[2,2]).is_err());
        assert!(assign::run_with_counts(&[&[1.,2.,3.,4.]], &[], &[2,2]).is_err());
    ",
    );
    run_harness(dir, &harness, &checks)
}

#[test]
fn generated_matrix_maps_preserve_axes_and_reject_invalid_shapes() -> anyhow::Result<()> {
    use laminar_core::lang::host::MatrixRef;

    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let source = "
        kernel twice(x: f32[R, C]) -> f32[R, C] {
            map r in 0..R, c in 0..C { x[r, c] + x[r, c] }
        }
        fn pair(x: f32[R, C], y: f32[R, C], gain: f32) -> Result<f32[R, C]> {
            let cpu = Cpu::new()?;
            let first = cpu.run(twice, &x)?;
            cpu.zip(&first, &y, |a, b| a * gain + b)
        }
        fn axes(x: f32[R, C], steps: u32) -> Result<f32[R, C]> {
            let cpu = Cpu::new()?;
            let mut y = x;
            for i in 0..steps {
                if R == 2 {
                    for j in 0..C {
                        y = cpu.map(&y, |v| v + 1.0)?;
                    }
                } else {
                    y = cpu.map(&y, |v| v * 2.0)?;
                }
            }
            Ok(y)
        }";
    fs::write(dir.join("program.lam"), source)?;
    let pair = emit_module(dir, "pair", "pair")?.compile()?;
    let axes = emit_module(dir, "axes", "axes")?.compile()?;
    let mut checks = String::new();
    let x = [-1.000_1_f32, 0.0, 0.25, -2.5, 3.0, 6.0];
    let y = [1.0_f32, 2.0, -1.0, 0.0, -0.0, 12.0];
    for shape in [[2, 3], [3, 2], [0, 3], [3, 0], [0, 0]] {
        let len = shape[0] * shape[1];
        let left = MatrixRef {
            shape,
            data: &x[..len],
        };
        let right = MatrixRef {
            shape,
            data: &y[..len],
        };
        let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let axis_bits = bits(axes.run_matrices(&[left], &[], &[2])?);
        let pair_bits = bits(pair.run_matrices(&[left, right], &[1.000_1], &[])?);
        let expected: Vec<_> = left
            .data
            .iter()
            .zip(right.data)
            .map(|(v, w)| ((v + v) * 1.000_1 + w).to_bits())
            .collect();
        assert_eq!(pair_bits, expected);
        if len > 0 {
            let value = if shape[0] == 2 { 6_f32 } else { 0_f32 };
            assert_eq!(axis_bits[1], value.to_bits());
        }
        writeln!(
            checks,
            "let shape = {shape:?};
             let left = &{x:?}[..{len}]; let right = &{y:?}[..{len}];
             assert_eq!(bits(axes::run_matrices(&[axes::MatrixRef {{ shape, data: left }}], &[], &[2]).unwrap()), {axis_bits:?});
             assert_eq!(bits(pair::run_matrices(&[MatrixRef {{ shape, data: left }}, MatrixRef {{ shape, data: right }}], &[1.000_1], &[]).unwrap()), {pair_bits:?});"
        )?;
    }
    checks.push_str("
        let matrix = |shape| MatrixRef { shape, data: &[1.; 6] };
        let empty = |shape| MatrixRef { shape, data: &[] };
        for bad in [
            [matrix([2, 3]), matrix([3, 2])],
            [matrix([2, 2]), matrix([2, 2])],
            [empty([0, 3]), empty([0, 2])],
            [empty([0, 3]), empty([3, 0])],
            [empty([usize::MAX, 2]), empty([usize::MAX, 2])],
        ] {
            assert!(pair::run_matrices(&bad, &[1.], &[]).is_err());
        }
        assert!(pair::run_matrices(&[], &[1.], &[]).is_err());
        assert!(pair::run_matrices(&[matrix([2, 3]), matrix([2, 3])], &[], &[]).is_err());
        assert!(pair::run_matrices(&[matrix([2, 3]), matrix([2, 3])], &[], &[1]).unwrap_err().contains(\"scalar\"));
        assert!(pair::run_matrices(&[matrix([2, 3]), matrix([2, 3])], &[1.], &[1]).is_err());
        assert!(axes::run_matrices(&[axes::MatrixRef { shape: [2, 3], data: &[1.; 6] }], &[], &[]).is_err());
    ");
    run_harness(
        dir,
        "mod pair; mod axes; use pair::MatrixRef;
        fn bits(values: Vec<f32>) -> Vec<u32> { values.into_iter().map(f32::to_bits).collect() }",
        &checks,
    )
}

#[test]
fn generated_tuple_maps_and_destructuring_match_the_interpreter() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let source = include_str!("../../../examples/host/split_sign.lam").to_owned()
        + "
        fn composed(x: f32[N]) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let (p, n) = cpu.run(split_sign, &x)?;
            cpu.zip(&p, &n, |a, b| a + b)
        }";
    fs::write(dir.join("program.lam"), source)?;
    let split = emit_module(dir, "split", "main")?.compile()?;
    let composed = emit_module(dir, "composed", "composed")?.compile()?;
    let mut checks = String::new();
    for x in [&[][..], &[-3.5, -1., 0., 1., 2.], &[2.25]] {
        let expected = split.run_outputs(&[x], &[], &[])?;
        let positive = &expected[0];
        let negative = &expected[1];
        let absolute = composed.run(x)?;
        assert_eq!(absolute, x.iter().map(|v| v.abs()).collect::<Vec<_>>());
        writeln!(
            checks,
            "
            let (a, b) = split::run(&{x:?}).unwrap();
            assert_eq!(a, Vec::<f32>::from({positive:?}));
            assert_eq!(b, Vec::<f32>::from({negative:?}));
            if !a.is_empty() {{ assert_ne!(a.as_ptr(), b.as_ptr()); }}
            assert_eq!(composed::run(&{x:?}).unwrap(), Vec::<f32>::from({absolute:?}));
        "
        )?;
    }
    run_harness(dir, "mod split; mod composed;", &checks)
}

#[test]
fn generated_row_outputs_match_the_interpreter_across_block_boundaries() -> anyhow::Result<()> {
    use laminar_core::lang::host::MatrixRef;
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let path = dir.join("program.lam");
    fs::write(&path, include_str!("../../../examples/host/normalize.lam"))?;
    let normalized = emit_module(dir, "normalized", "main")?.compile()?;
    let rows = include_str!("../../../examples/host/row_sums.lam");
    fs::write(&path, rows)?;
    let summed = emit_module(dir, "summed", "main")?.compile()?;
    let split =
        include_str!("../../../examples/host/split_sign.lam").replace("fn main(", "fn split(");
    let chain = "
        fn chain(x: f32[R, C]) -> Result<(f32[R], f32[R])> {
            let cpu = Cpu::new()?;
            let totals = cpu.run(row_sums, &x)?;
            cpu.run(split_sign, &totals)
        }";
    fs::write(&path, format!("{rows}\n{split}\n{chain}"))?;
    let chain = emit_module(dir, "chain", "chain")?.compile()?;
    let mut checks = String::new();
    for shape in [[0, 3], [3, 1], [2, 3], [2, 257], [1, 519]] {
        let n = shape[0] * shape[1];
        let data: Vec<_> = (0..n).map(|i| (i as f32 - 100.25) / 7.).collect();
        let x = MatrixRef { shape, data: &data };
        let normalized = normalized.run_matrix_outputs(&[x], &[0.001], &[])?;
        let sums = summed.run_matrices(&[x], &[], &[])?;
        assert_eq!(normalized[0].len(), n);
        assert_eq!(normalized[1].len(), shape[0]);
        assert_eq!(sums.len(), shape[0]);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        writeln!(checks, "
            let shape = {shape:?};
            let data = &{data:?};
            let (y, inv) = normalized::run_matrices(&[normalized::MatrixRef {{shape, data}}], &[0.001], &[]).unwrap();
            let sums = summed::run_matrices(&[summed::MatrixRef {{shape, data}}], &[], &[]).unwrap();
            assert_eq!(bits(y), Vec::<u32>::from({:?}));
            assert_eq!(bits(inv), Vec::<u32>::from({:?}));
            assert_eq!(bits(sums), Vec::<u32>::from({:?}));
        ", bits(&normalized[0]), bits(&normalized[1]), bits(&sums))?;
    }
    let pairs = chain.run_matrix_outputs(
        &[MatrixRef {
            shape: [2, 3],
            data: &[1., 2., 3., -1., -2., -3.],
        }],
        &[],
        &[],
    )?;
    assert_eq!(pairs, [vec![6., 0.], vec![0., 6.]]);
    checks.push_str(
        "
        let input = chain::MatrixRef { shape: [2,3], data: &[1., 2., 3., -1., -2., -3.] };
        assert_eq!(chain::run_matrices(&[input], &[], &[]).unwrap(), (vec![6.,0.], vec![0.,6.]));
        let shape = [2, 0];
        assert!(summed::run_matrices(&[summed::MatrixRef {shape, data: &[]}], &[], &[]).is_err());
        for eps in [-1., 0., f32::NAN, f32::INFINITY] {
            let x = normalized::MatrixRef {shape:[1,1],data:&[2.]};
            assert!(normalized::run_matrices(&[x], &[eps], &[]).is_err());
        }
    ",
    );
    run_harness(
        dir,
        "
        mod normalized;
        mod summed;
        mod chain;
        fn bits(v: Vec<f32>) -> Vec<u32> {
            v.into_iter().map(f32::to_bits).collect()
        }
    ",
        &checks,
    )
}

#[test]
fn generated_buffer_calls_check_the_declared_extent() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let source = include_str!("../../../examples/host/rectify_into.lam");
    let path = dir.join("program.lam");
    fs::write(&path, source)?;
    let rectify = emit_module(dir, "rectify", "main")?.compile()?;
    let counted = "
        fn counted(x: f32[N], end: u32) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let mut y = zeros::<f32>(N)?;
            if end > 0 {
                cpu.run(rectify_into, &x, &mut y, end)?;
            } else {}
            Ok(y)
        }";
    fs::write(&path, format!("{source}\n{counted}"))?;
    let counted = emit_module(dir, "counted", "counted")?.compile()?;
    let mut checks = String::new();
    for input in [&[][..], &[-1., 0., 2., -3., 4.5]] {
        let n = u32::try_from(input.len())?;
        let expected = rectify.run(input)?;
        assert_eq!(
            expected,
            input.iter().map(|v| v.max(0.)).collect::<Vec<_>>()
        );
        assert_eq!(counted.run_with_counts(&[input], &[], &[n])?, expected);
        assert_eq!(
            counted.run_with_counts(&[input], &[], &[0])?,
            vec![0.; input.len()]
        );
        let err = counted
            .run_with_counts(&[input], &[], &[n + 1])
            .unwrap_err()
            .to_string();
        assert!(err.contains("length"), "{err}");
        writeln!(
            checks,
            "
            let input = &{input:?};
            let expected = Vec::<f32>::from({expected:?});
            assert_eq!(rectify::run(input).unwrap(), expected);
            assert_eq!(counted::run_with_counts(&[input], &[], &[{n}]).unwrap(), expected);
            assert_eq!(counted::run_with_counts(&[input], &[], &[0]).unwrap(), vec![0.; input.len()]);
            assert_eq!(counted::run_with_counts(&[input], &[], &[{n} + 1]).unwrap_err(), {err:?});
        "
        )?;
    }
    run_harness(dir, "mod rectify; mod counted;", &checks)
}

#[test]
fn generated_state_updates_match_each_iteration_and_check_reached_extents() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let path = dir.join("program.lam");
    let source = include_str!("../../../examples/host/add_bias_inplace.lam");
    fs::write(&path, source)?;
    let update = emit_module(dir, "update", "main")?.compile()?;
    let counted = source
        .replace("steps: u32", "steps: u32, extent: u32")
        .replace("u32::try_from(N)?", "extent");
    fs::write(&path, counted)?;
    let counted = emit_module(dir, "counted", "main")?.compile()?;
    let mut checks = String::new();
    for x in [&[][..], &[16_777_216., 0., -1.25, 1.125]] {
        let n = u32::try_from(x.len())?;
        writeln!(checks, "let x = {x:?}; let original = x;")?;
        for steps in [0, 1, 3] {
            let expected = update.run_with_counts(&[x], &[1.], &[steps])?;
            assert_eq!(counted.run_with_counts(&[x], &[1.], &[steps, n])?, expected);
            writeln!(checks, "
                let expected = Vec::<f32>::from({expected:?});
                assert_eq!(update::run_with_counts(&[&x], &[1.], &[{steps}]).unwrap(), expected);
                assert_eq!(counted::run_with_counts(&[&x], &[1.], &[{steps}, {n}]).unwrap(), expected);
                assert_eq!(x, original);
            ")?;
        }
        let error = counted
            .run_with_counts(&[x], &[1.], &[1, n + 1])
            .unwrap_err()
            .to_string();
        assert!(error.contains("length"), "{error}");
        writeln!(checks, "
            assert_eq!(counted::run_with_counts(&[&x], &[1.], &[0, {n} + 1]).unwrap(), original);
            assert_eq!(counted::run_with_counts(&[&x], &[1.], &[1, {n} + 1]).unwrap_err(), {error:?});
            assert_eq!(x, original);
        ")?;
    }
    run_harness(dir, "mod update; mod counted;", &checks)
}

#[test]
fn generated_multi_input_updates_follow_buffer_order_and_check_views() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let source = include_str!("../../../examples/host/accumulate.lam");
    let reordered = "
        kernel first(state dst: f32, act a: f32, act b: f32, param n: u32) {
            map i in 0..n { dst[i] = dst[i] + a[i] + b[i]; }
        }
        kernel middle(act a: f32, state dst: f32, act b: f32, param gain: f32, param n: u32) {
            map i in 0..n { dst[i] = dst[i] + a[i] * gain + b[i]; }
        }
        fn reordered(x: f32[N], y: f32[N], initial: f32[N], gain: f32, end: u32) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let mut acc = initial;
            let full = y.slice(0..N)?;
            let part = full.slice(0..end)?;
            cpu.run(first, &mut acc, &x, &x, N)?;
            cpu.run(middle, &x, &mut acc, &part, gain, N)?;
            Ok(acc)
        }";
    fs::write(dir.join("program.lam"), format!("{source}\n{reordered}"))?;
    let accumulate = emit_module(dir, "accumulate", "main")?.compile()?;
    let reordered = emit_module(dir, "reordered", "reordered")?.compile()?;
    let x = [1., -2., 0.5];
    let y = [7., 3., -4.];
    let initial = [-1., 10., 2.];
    let inputs: [&[f32]; 3] = [&x, &y, &initial];
    let mut checks = format!("let inputs: [&[f32]; 3] = [&{x:?}, &{y:?}, &{initial:?}];");
    for (steps, reference) in [(0, initial), (1, [8., 9., -1.]), (3, [26., 7., -7.])] {
        let expected = accumulate.run_with_counts(&inputs, &[2.], &[steps])?;
        assert_eq!(expected, reference);
        writeln!(checks, "
            assert_eq!(accumulate::run_with_counts(&inputs, &[2.], &[{steps}]).unwrap(), {expected:?});
        ")?;
    }
    let expected = reordered.run_with_counts(&inputs, &[2.], &[3])?;
    assert_eq!(expected, [10., 5., 0.]);
    let error = reordered
        .run_with_counts(&inputs, &[2.], &[2])
        .unwrap_err()
        .to_string();
    assert!(error.contains("length"), "{error}");
    writeln!(
        checks,
        "
        assert_eq!(reordered::run_with_counts(&inputs, &[2.], &[3]).unwrap(), {expected:?});
        assert_eq!(reordered::run_with_counts(&inputs, &[2.], &[2]).unwrap_err(), {error:?});
        assert_eq!(inputs[2], &{initial:?});
    "
    )?;
    run_harness(dir, "mod accumulate; mod reordered;", &checks)
}

#[test]
fn generated_block_launches_use_the_declared_width_at_each_site() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let source = include_str!("../../../examples/host/block_relu.lam");
    let mixed = "
        fn mixed(x: f32[N]) -> Result<f32[N]> {
            let cpu = Cpu::new()?;
            let shifted = cpu.map(&x, |v| v + 1.0)?;
            let mut y = zeros::<f32>(N)?;
            cpu.run(block_relu, &shifted, &mut y, N)?;
            Ok(y)
        }";
    fs::write(dir.join("program.lam"), format!("{source}\n{mixed}"))?;
    let relu = emit_module(dir, "relu", "main")?.compile()?;
    let mixed = emit_module(dir, "mixed", "mixed")?.compile()?;
    let mut checks = String::new();
    check_plans(&relu, "relu", &mut checks)?;
    check_plans(&mixed, "mixed", &mut checks)?;
    assert_eq!(relu.plan(257)?.grid, [3, 1, 1]);
    assert_eq!(mixed.plan(257)?.grid, [2, 1, 1]);
    let data: Vec<_> = (-128_i16..=128).map(f32::from).collect();
    for n in [0, 127, 128, 129, 257] {
        let x = &data[..n];
        let expected = relu.run(x)?;
        let combined = mixed.run(x)?;
        writeln!(
            checks,
            "let x = &{x:?};
             assert_eq!(relu::run(x).unwrap(), Vec::<f32>::from({expected:?}));
             assert_eq!(mixed::run(x).unwrap(), Vec::<f32>::from({combined:?}));"
        )?;
    }
    run_harness(dir, "mod relu; mod mixed;", &checks)
}

#[test]
fn generated_matrix_blocks_check_the_grid_and_both_extents() -> anyhow::Result<()> {
    use laminar_core::lang::host::MatrixRef;

    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let source = include_str!("../../../examples/host/tile_relu.lam");
    let mixed = "
        fn mixed(x: f32[R, C], height: u32, width: u32) -> Result<f32[R, C]> {
            let cpu = Cpu::new()?;
            let shifted = cpu.map(&x, |v| v + 0.5)?;
            let mut y = zeros::<f32>(R, C)?;
            cpu.run(tile_relu, &shifted, &mut y, height, width)?;
            Ok(y)
        }";
    fs::write(dir.join("program.lam"), format!("{source}\n{mixed}"))?;
    let tile = emit_module(dir, "tile", "main")?.compile()?;
    let mixed = emit_module(dir, "mixed", "mixed")?.compile()?;
    let mut checks = String::new();
    assert_eq!(tile.plan_matrix([9, 33])?.grid, [3, 2, 1]);
    assert_eq!(mixed.plan_matrix([9, 33])?.grid, [2, 1, 1]);
    for shape in [[0, 3], [3, 0], [8, 16], [9, 33], [33, 9]] {
        let launch = tile.plan_matrix(shape)?;
        let data: Vec<_> = (-150_i16..147)
            .take(shape[0] * shape[1])
            .map(f32::from)
            .collect();
        let input = MatrixRef { shape, data: &data };
        let rows = u32::try_from(shape[0])?;
        let cols = u32::try_from(shape[1])?;
        let expected = tile.run_matrices(&[input], &[], &[])?;
        let shifted = mixed.run_matrices(&[input], &[], &[rows, cols])?;
        let swapped = mixed
            .run_matrices(&[input], &[], &[cols, rows])
            .unwrap_err()
            .to_string();
        writeln!(
            checks,
            "let shape = {shape:?};
             let plan = tile::plan_matrix(shape).unwrap();
             assert_eq!((plan.grid, plan.block), ({:?}, {:?}));
             let data = &{data:?};
             let x = tile::MatrixRef {{shape, data}};
             assert_eq!(tile::run_matrices(&[x], &[], &[]).unwrap(), Vec::<f32>::from({expected:?}));
             let y = mixed::MatrixRef {{shape, data}};
             assert_eq!(mixed::run_matrices(&[y], &[], &[{rows}, {cols}]).unwrap(), Vec::<f32>::from({shifted:?}));
             assert_eq!(mixed::run_matrices(&[y], &[], &[{cols}, {rows}]).unwrap_err(), {swapped:?});
             assert!(mixed::run_matrices(&[y], &[], &[{rows}, {cols} + 1]).is_err());",
            launch.grid, launch.block
        )?;
    }
    checks.push_str(
        "assert_eq!(mixed::plan_matrix([9, 33]).unwrap().grid, [2, 1, 1]);
         assert!(tile::plan_matrix([usize::MAX, 2]).is_err());
         assert!(tile::plan_matrix([65536, 65536]).is_err());",
    );
    #[cfg(target_pointer_width = "64")]
    {
        // The tile needs no grid-stride increment after its last store.
        let wide = [1, u32::MAX as usize];
        let grid = tile.plan_matrix(wide)?.grid;
        assert!(mixed.plan_matrix(wide).is_err());
        writeln!(
            checks,
            "assert_eq!(tile::plan_matrix({wide:?}).unwrap().grid, {grid:?});
             assert!(mixed::plan_matrix({wide:?}).is_err());"
        )?;
    }
    run_harness(dir, "mod tile; mod mixed;", &checks)
}

#[test]
fn generated_transpose_preserves_row_major_order_and_checks_counts() -> anyhow::Result<()> {
    use laminar_core::lang::host::MatrixRef;

    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let source = include_str!("../../../examples/host/transpose.lam");
    let counted = "
        fn counted(x: f32[R, C], height: u32, width: u32) -> Result<f32[C, R]> {
            let cpu = Cpu::new()?;
            let shifted = cpu.map(&x, |v| v + 0.5)?;
            let mut y = zeros::<f32>(C, R)?;
            cpu.run(transpose, &shifted, &mut y, height, width)?;
            Ok(y)
        }";
    fs::write(dir.join("program.lam"), format!("{source}\n{counted}"))?;
    let direct = emit_module(dir, "direct", "main")?.compile()?;
    let counted = emit_module(dir, "counted", "counted")?.compile()?;
    let mut checks = String::new();
    assert_eq!(direct.plan_matrix([17, 33])?.grid, [3, 2, 1]);
    for shape @ [rows, cols] in [
        [2, 3],
        [17, 33],
        [33, 17],
        [0, u32::MAX as usize],
        [u32::MAX as usize, 0],
    ] {
        let launch = direct.plan_matrix(shape)?;
        let data: Vec<_> = (-280_i16..281).take(rows * cols).map(f32::from).collect();
        let input = MatrixRef { shape, data: &data };
        let expected: Vec<_> = (0..data.len())
            .map(|i| data[(i % rows) * cols + i / rows])
            .collect();
        assert_eq!(direct.run_matrices(&[input], &[], &[])?, expected);
        let rows = u32::try_from(rows)?;
        let cols = u32::try_from(cols)?;
        let shifted = counted.run_matrices(&[input], &[], &[rows, cols])?;
        let swapped = counted
            .run_matrices(&[input], &[], &[cols, rows])
            .unwrap_err()
            .to_string();
        writeln!(
            checks,
            "let shape = {shape:?};
             let plan = direct::plan_matrix(shape).unwrap();
             assert_eq!((plan.grid, plan.block), ({:?}, {:?}));
             let data = &{data:?};
             let x = direct::MatrixRef {{shape, data}};
             assert_eq!(direct::run_matrices(&[x], &[], &[]).unwrap(), Vec::<f32>::from({expected:?}));
             let y = counted::MatrixRef {{shape, data}};
             assert_eq!(counted::run_matrices(&[y], &[], &[{rows}, {cols}]).unwrap(), Vec::<f32>::from({shifted:?}));
             assert_eq!(counted::run_matrices(&[y], &[], &[{cols}, {rows}]).unwrap_err(), {swapped:?});
             assert!(counted::run_matrices(&[y], &[], &[{rows}, {cols} ^ 1]).is_err());",
            launch.grid, launch.block
        )?;
    }
    run_harness(dir, "mod direct; mod counted;", &checks)
}

#[test]
fn generated_product_binds_three_axes_and_keeps_operand_lengths_separate() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let source = include_str!("../../../examples/host/matmul.lam");
    let transpose = include_str!("../../../examples/host/transpose.lam")
        .split_once("fn main")
        .unwrap()
        .0;
    let sums = include_str!("../../../examples/host/row_sums.lam")
        .split_once("fn main")
        .unwrap()
        .0;
    let combined = "
        fn combined(a: f32[M, K], b: f32[K, N]) -> Result<(f32[N, M], f32[M])> {
            let cpu = Cpu::new()?;
            let mut c = zeros::<f32>(M, N)?;
            cpu.run(matmul, &a, &b, &mut c, M, N, K)?;
            let mut t = zeros::<f32>(N, M)?;
            cpu.run(transpose, &c, &mut t, M, N)?;
            let totals = cpu.run(row_sums, &c)?;
            Ok((t, totals))
        }";
    let counted = "
        fn counted(a: f32[M, K], b: f32[K, N], scale: f32, rows: u32, cols: u32, inner: u32) -> Result<f32[M, N]> {
            let cpu = Cpu::new()?;
            let left = cpu.map(&a, |v| v * scale)?;
            let right = cpu.map(&b, |v| v + 1.0)?;
            let mut c = zeros::<f32>(M, N)?;
            cpu.run(matmul, &left, &right, &mut c, rows, cols, inner)?;
            cpu.map(&c, |v| v + 2.0)
        }";
    fs::write(
        dir.join("program.lam"),
        format!("{source}\n{transpose}\n{sums}\n{combined}\n{counted}"),
    )?;
    emit_module(dir, "direct", "main")?;
    emit_module(dir, "counted", "counted")?;
    emit_module(dir, "combined", "combined")?;
    let checks = r"
        let max = u32::MAX as usize;
        for [m, n, k] in [
            [2, 4, 3], [17, 33, 35], [33, 17, 1], [16, 16, 16],
            [2, 4, 0], [0, 7, 2], [9, 0, 3], [0, 0, max], [max, 0, 0]
        ] {
            let generate = |n| (0..n).map(|i| (i % 13) as f32 - 6.).collect::<Vec<_>>();
            let a = generate(m * k);
            let b = generate(k * n);
            let plan = direct::plan_matmul([m, n, k]).unwrap();
            assert_eq!(plan.len as usize, m * n);
            assert_eq!(plan.inner, Some(k as u32));
            assert_eq!(plan.grid[0] == 0, m * n == 0 || k == 0);
            let product = |scale: f32, shift: f32, bias: f32| {
                (0..m * n).map(|i| {
                    let mut sum = 0.0_f32;
                    for p in 0..k {
                        sum += (a[i / n * k + p] * scale) * (b[p * n + i % n] + shift);
                    }
                    sum + bias
                }).collect::<Vec<_>>()
            };
            let left = direct::MatrixRef {shape: [m,k], data: &a};
            let right = direct::MatrixRef {shape: [k,n], data: &b};
            assert_eq!(direct::run_matrices(&[left, right], &[], &[]).unwrap(), product(1.,0.,0.));
            let pair = [counted::MatrixRef {shape: [m,k], data: &a}, counted::MatrixRef {shape: [k,n], data: &b}];
            let axes = [m as u32, n as u32, k as u32];
            let run = |counts: &[u32]| counted::run_matrices(&pair, &[0.5], counts);
            assert_eq!(run(&axes).unwrap(), product(0.5,1.,2.));
            for axis in 0..3 {
                let mut bad = axes;
                bad[axis] ^= 1;
                assert!(run(&bad).is_err());
            }
            assert!(run(&axes[..2]).is_err());
            assert!(counted::run_matrices(&pair, &[], &axes).is_err());
            let pair = [combined::MatrixRef {shape: [m,k], data: &a}, combined::MatrixRef {shape: [k,n], data: &b}];
            let result = combined::run_matrices(&pair, &[], &[]);
            if n == 0 {
                assert!(result.is_err());
            } else {
                let (transposed, totals) = result.unwrap();
                let c = product(1.,0.,0.);
                assert_eq!(totals, c.chunks_exact(n).map(|row| row.iter().sum::<f32>()).collect::<Vec<_>>());
                assert_eq!(transposed, (0..c.len()).map(|i| c[i % m * n + i / m]).collect::<Vec<_>>());
            }
        }
        let a = direct::MatrixRef {shape: [2,3], data: &[1.;6]};
        let run = |args: &[direct::MatrixRef<'_>]| direct::run_matrices(args, &[], &[]);
        assert!(run(&[a]).is_err());
        assert!(run(&[a,a]).is_err());
        assert!(run(&[a, direct::MatrixRef {shape: [3,3], ..a}]).is_err());
        assert!(direct::plan_matmul([65536, 65536, 0]).is_err());
        assert!(direct::plan_matmul([65536, 0, 65536]).is_err());
        assert!(direct::plan_matmul([0, 65536, 65536]).is_err());
    ";
    run_harness(dir, "mod direct; mod counted; mod combined;", checks)
}

#[test]
fn generated_shared_blocks_keep_the_checked_arithmetic() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let transpose = include_str!("../../../examples/host/transpose.lam")
        .replace("x[row * cols + col]", "x[row * cols + col] * 2.0")
        .replace("tile[tx * 16u + ty];", "tile[tx * 16u + ty] + 1.0;");
    for (module, source) in [
        (
            "distance",
            include_str!("../../../examples/host/squared_distance.lam"),
        ),
        ("mix", include_str!("../../../examples/host/tile_mix.lam")),
        ("swap", transpose.as_str()),
    ] {
        fs::write(dir.join("program.lam"), source)?;
        emit_module(dir, module, "main")?;
    }
    run_harness(
        dir,
        "mod distance; mod mix; mod swap;",
        r"
        let data=&[1.,2.,3.,4.,5.,6.];
        let a=distance::MatrixRef{shape:[2,3],data};
        let b=distance::MatrixRef{shape:[3,2],data:&[1.,3.,2.,2.,3.,1.]};
        assert_eq!(distance::run_matrices(&[a,b],&[],&[]).unwrap(),[0.,8.,27.,35.]);
        let x=mix::MatrixRef{shape:[2,3],data};
        assert_eq!(mix::run_matrices(&[x],&[],&[]).unwrap(),[5.,38.,147.,404.,905.,1770.]);
        let x=swap::MatrixRef{shape:[2,3],data};
        assert_eq!(swap::run_matrices(&[x],&[],&[]).unwrap(),[3.,9.,5.,11.,7.,13.]);
    ",
    )
}

#[test]
fn graph_plan_and_standalone_rust_preserve_edges() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let path = dir.join("program.lam");
    fs::write(
        &path,
        include_str!("../../../examples/host/residual_graph.lam"),
    )?;
    emit_module(dir, "residual", "main")?;
    let plan = Command::new(env!("CARGO_BIN_EXE_laminar"))
        .arg("host")
        .arg(&path)
        .args(["--plan", "2x3"])
        .output()?;
    succeeded(&plan);
    let report = String::from_utf8(plan.stdout)?;
    assert_eq!(report.matches("graph=residual ").count(), 3, "{report}");
    assert!(
        report.contains("inputs=[residual.positive,gain]"),
        "{report}"
    );
    assert!(report.contains("inputs=[x,residual.scaled]"), "{report}");
    run_harness(
        dir,
        "mod residual;",
        r"
        use residual::MatrixRef;
        let x=MatrixRef{shape:[2,3],data:&[-2.,1.,0.,2.,-3.,4.]};
        let gain=MatrixRef{shape:[2,3],data:&[0.,2.,4.,-1.,1.,3.]};
        assert_eq!(residual::run_matrices(&[x,gain],&[],&[]).unwrap(),[-2.,3.,0.,0.,-3.,16.]);
        assert!(residual::run_matrices(&[x,MatrixRef{shape:[3,2],..gain}],&[],&[]).is_err());
    ",
    )
}

#[test]
fn generated_partitions_reuse_worker_budgets() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("program.lam");
    fs::write(&path, include_str!("../../../examples/host/partition.lam"))?;
    emit_module(dir.path(), "partition", "main")?;
    fs::write(
        &path,
        r#"fn main(x:f32[N]) -> Result<f32[N]> {
        let cpu = Cpu::with_threads(4)?;
        let (a,b) = cpu.split_at(1)?;
        if Cpu::info()?.classes.class("unknown").len() == 0 {
            if b.threads() == 3 { b.map(&x, |v| v + v) } else { Ok(x) }
        } else { Ok(x) }
    }"#,
    )?;
    emit_module(dir.path(), "query", "main")?;
    run_harness(
        dir.path(),
        "mod partition; mod query;",
        r"
        assert_eq!(query::run(&[2.]).unwrap(), [4.]);
        let data:Vec<_>=(0..32771).map(|x| (x%17) as f32).collect();
        let expected:Vec<_>=data.iter().map(|v| v*v+v+v).collect();
        for counts in [[2,1],[5,3],[8,7]] {
            assert_eq!(partition::run_with_counts(&[&data],&[],&counts).unwrap(),expected);
        }
        assert!(partition::run_with_counts(&[&[]],&[],&[2,2]).is_err());
    ",
    )
}

#[test]
fn generated_jobs_own_their_arguments_and_drain_on_errors() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("program.lam");
    fs::write(&path, include_str!("../../../examples/host/jobs.lam"))?;
    emit_module(dir.path(), "jobs", "main")?;
    fs::write(
        &path,
        include_str!("../../../examples/host/repeat_jobs.lam"),
    )?;
    emit_module(dir.path(), "repeat_jobs", "main")?;
    fs::write(
        &path,
        "kernel scale(x:f32[N], a:f32) -> f32[N] { map i in 0..N { x[i] * a } }
        fn main(x:f32[N], a:f32) -> Result<f32[_]> {
            let cpu = Cpu::new()?;
            let view = x.slice(0..1)?;
            let v = read_one(&view)?;
            let first = cpu.submit(scale, &view, a)?;
            let second = cpu.submit(scale, &view, v)?;
            let check = read_one(&x)?;
            let b = second.join()?;
            let u = first.join()?;
            let sum = cpu.zip(&b, &u, |p, q| p + q)?;
            let last = cpu.submit(scale, &sum, check)?;
            last.join()
        }",
    )?;
    emit_module(dir.path(), "views", "main")?;
    run_harness(
        dir.path(),
        "mod jobs; mod views; mod repeat_jobs;",
        r"
        for n in [0, 1, 32771] {
            assert_eq!(repeat_jobs::run_with_counts(&[&vec![2.;n]], &[2.], &[3, 4]).unwrap(), vec![23.;n]);
            assert_eq!(jobs::run_with(&[&vec![3.;n], &vec![4.;n]], &[]).unwrap(), vec![25.;n]);
        }
        assert!(views::run_with(&[&[1., 2.]], &[4.]).is_err());
        assert_eq!(views::run_with(&[&[2.]], &[4.]).unwrap(), [24.]);
    ",
    )
}

#[test]
fn generated_integer_maps_keep_precision_and_report_overflow() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("program.lam");
    for (module, src) in [
        ("mark", include_str!("../../../examples/host/mark.lam")),
        ("chain", include_str!("../../../examples/host/integers.lam")),
        (
            "exact",
            "kernel k(x:u32[N])->u32[N]{map i in 0..N{x[i]+i}}
         fn main(x:u32[N])->Result<u32[N]>{let cpu=Cpu::new()?;cpu.run(k,&x)}",
        ),
        (
            "narrow",
            "kernel k(x:i32[N])->u8[N]{map i in 0..N{u8(x[i])}}
         fn main(x:i32[N])->Result<u8[N]>{let cpu=Cpu::new()?;cpu.run(k,&x)}",
        ),
    ] {
        fs::write(&path, src)?;
        emit_module(dir.path(), module, "main")?;
    }
    run_harness(
        dir.path(),
        "mod mark; mod chain; mod exact; mod narrow;",
        r#"
        assert_eq!(mark::run(&[32, 255]).unwrap(),[0,1]);
        assert_eq!(chain::run(&[-3,0,2],-2).unwrap(),[1,1,0]);
        assert_eq!(exact::run(&[16777217,4294967294]).unwrap(),[16777217,u32::MAX]);
        assert!(exact::run(&[0,u32::MAX]).unwrap_err().contains("element 1"));
        assert!(chain::run(&[i32::MIN],-1).is_err());
        assert!(narrow::run(&[-1]).is_err());
    "#,
    )
}

#[test]
fn generated_parallel_integer_primitives() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("program.lam");
    fs::write(&path, include_str!("../../../examples/host/compact.lam"))?;
    emit_module(dir.path(), "compact", "main")?;
    fs::write(&path, include_str!("../../../examples/host/scan.lam"))?;
    emit_module(dir.path(), "exclusive", "main")?;
    emit_module(dir.path(), "inclusive", "inclusive")?;
    fs::write(
        &path,
        "fn main(x:u32[N])->Result<u32[_]>{let cpu=Cpu::new()?;let y=cpu.compact(&x,&x)?;cpu.inclusive_scan(&y)}",
    )?;
    emit_module(dir.path(), "counts", "main")?;
    run_harness(
        dir.path(),
        "mod compact; mod exclusive; mod inclusive; mod counts;",
        r#"
        let x: Vec<u8>=(0..32771).map(|i|i as u8).collect();
        let expected: Vec<_>=x.iter().copied().filter(|&b|b!=32).collect();
        assert_eq!(compact::run(&x).unwrap(),expected);
        assert!(compact::run(&[]).unwrap().is_empty());
        assert_eq!(exclusive::run(&[1,0,3]).unwrap(),[0,1,1]);
        assert_eq!(inclusive::run(&vec![1;8193]).unwrap(),(1..=8193).collect::<Vec<_>>());
        assert!(exclusive::run(&[u32::MAX,1]).unwrap_err().contains("element 1"));
        assert_eq!(counts::run(&[0,1,1,0,1]).unwrap(),[1,2,3]);
        assert!(counts::run(&[1,2,0]).unwrap_err().contains("element 1"));
    "#,
    )
}

#[test]
fn generated_postfix_compiler_and_host_checks() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("program.lam");
    fs::write(&path, include_str!("../../../examples/host/postfix.lam"))?;
    emit_module(dir.path(), "compiler", "main")?;
    emit_module(dir.path(), "validate", "validate_stack")?;
    fs::write(
        &path,
        r#"fn main(words:u32[N])->Result<u32[N]> {
        let mut offset=0;
        let mut limit=4;
        for i in 0..words.len(){
            ensure(words[i]<limit,"bad {word}")?;
            offset=offset+words[i];
        }
        ensure(offset==4,"sum")?;
        Ok(words)
    }"#,
    )?;
    emit_module(dir.path(), "generic", "main")?;
    run_harness(
        dir.path(),
        "mod compiler; mod validate; mod generic;",
        r#"
        let words=compiler::run(b"2 3 + 4 *").unwrap();
        assert_eq!(words,[2,3,10,4,11]);
        assert_eq!(validate::run(&words).unwrap(),words);
        assert_eq!(compiler::run(b"2 +").unwrap_err(),"stack underflow at index 1 (byte 2)");
        assert_eq!(compiler::run(b"  ").unwrap_err(),"invalid final depth (got 0) at byte 2 (EOF)");
        assert_eq!(compiler::run(b"2 3").unwrap_err(),"invalid final depth (got 2) at byte 3 (EOF)");
        assert_eq!(compiler::run(&[255]).unwrap_err(),"invalid instruction at index 0 (byte 0)");
        assert_eq!(validate::run(&[12]).unwrap_err(),"invalid instruction at index 0");
        assert_eq!(compiler::run(b" 1   ?").unwrap_err(),"invalid instruction at index 1 (byte 5)");
        assert_eq!(generic::run(&[1,3]).unwrap(),[1,3]);
        assert_eq!(generic::run(&[4]).unwrap_err(),"bad {word} at index 0");
    "#,
    )
}

#[test]
fn generated_lane_loop() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("program.lam");
    fs::write(&path, include_str!("../../../examples/host/lane_loop.lam"))?;
    emit_module(dir.path(), "lane", "main")?;
    run_harness(
        dir.path(),
        "mod lane;",
        r#"
        assert_eq!(lane::run(&[0,1,2]).unwrap(),[6,7,8]);
        assert!(lane::run(&[0,u32::MAX]).unwrap_err().contains("element 1"));
    "#,
    )
}

#[test]
fn standalone_compiler_rebuilds_its_own_bytecode() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let compiler = include_str!("../../../examples/host/bootstrap.lam");
    let source = dir.path().join("program.lam");
    fs::write(&source, compiler)?;
    let p = emit_module(dir.path(), "compiler", "main")?;
    let reference = p.integer().unwrap().bytecode().unwrap().words();
    fs::write(dir.path().join("compiler.lam"), compiler)?;
    fs::write(
        &source,
        include_str!("../../../examples/host/token_spans.lam"),
    )?;
    emit_module(dir.path(), "tokens", "main")?;
    run_harness(
        dir.path(),
        "mod compiler; mod tokens;",
        &format!(
            r#"
        assert_eq!(compiler::run(include_bytes!("compiler.lam")).unwrap(),{reference:?});
        assert_eq!(tokens::run(b"12 +").unwrap(),[0,0,2,1,3,1]);
    "#
        ),
    )
}
