//! Set LAMINAR_REQUIRE_METAL=1 to fail instead of skipping the live comparison
//! when the Metal backend or default device is unavailable.

use std::{env, fmt::Write as _, fs, path::Path, process::Command};

use laminar_core::lang::host::HostProgram;
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

const TWICE: &str = include_str!("../../../examples/host/twice.lam");
const SQUARES: &str = include_str!("../../../examples/host/squares.lam");

#[test]
fn invalid_ordinal_cannot_fall_back_to_the_default_gpu_or_cpu() -> anyhow::Result<()> {
    let program = HostProgram::parse(&TWICE.replace("Cpu::new()", "Gpu::new(1)"), "main")?;
    let Err(error) = HostExecutable::compile(&program) else {
        panic!("Gpu::new(1) unexpectedly created an executable");
    };
    assert!(format!("{error:#}").contains("Gpu::new(1)"), "{error:#}");
    Ok(())
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn compare_map(dir: &Path, module: &str, source: &str, checks: &mut String) -> anyhow::Result<()> {
    let program = HostProgram::parse(source, "main")?;
    let cpu = program.compile()?;
    fs::write(dir.join(format!("{module}.rs")), program.emit_rust()?)?;

    let metal = HostProgram::parse(&source.replace("Cpu::new()", "Gpu::new(0)"), "main")?;
    assert_eq!(metal.kernel(), program.kernel());
    let gpu = HostExecutable::compile(&metal)?;
    let name = gpu
        .device_name()
        .expect("expected the requested Metal device");
    eprintln!("comparing {} on {name}", metal.kernel_name());
    assert!(gpu.plan(u32::MAX as usize).is_err());

    // A fused multiply-add would round this cancellation differently.
    let x = -1.000_1_f32;
    assert_ne!((x * x + x).to_bits(), x.mul_add(x, x).to_bits());
    let tail: Vec<_> = (-128_i16..=128).map(|i| f32::from(i) / 17.).collect();
    let mut previous = Vec::<f32>::new();
    for input in [
        &[][..],
        &[x],
        &[-2., 0., 3.],
        &tail[..255],
        &tail[..256],
        &tail,
        &[-0.],
    ] {
        let original = bits(input);
        let expected = bits(&cpu.run(input)?);
        assert_eq!(gpu.plan(input.len())?, cpu.plan(input.len())?);
        let actual = gpu.run(input)?;
        if !input.is_empty() {
            assert_ne!(actual.as_ptr(), input.as_ptr());
            assert_ne!(actual.as_ptr(), previous.as_ptr());
        }
        assert_eq!(bits(input), original);
        assert_eq!(bits(&actual), expected, "{module}, length {}", input.len());
        previous = actual;
        writeln!(
            checks,
            "check({module}::run, &{original:?}, &{expected:?});"
        )?;
    }
    Ok(())
}

#[test]
fn metal_matches_interpreter_and_compiled_rust() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let mut checks = String::new();
    if let Err(error) = compare_map(dir, "twice", TWICE, &mut checks) {
        // The availability probe alone can hide shim build or load errors.
        let cause = error.root_cause().to_string();
        let unavailable = !cfg!(target_os = "macos")
            || cause == "Metal emission requires laminar-core/backend-metal"
            || (cause == "MTLCreateSystemDefaultDevice returned null"
                && !MetalRuntime::is_available(&KernelCache::default_dir()?));
        if !unavailable || env::var("LAMINAR_REQUIRE_METAL").as_deref() == Ok("1") {
            return Err(error);
        }
        assert!(format!("{error:#}").contains("Gpu::new(0)"), "{error:#}");
        eprintln!("skipping live host comparison: {error:#}");
        return Ok(());
    }

    // `thread` is reserved in MSL. The adapter must supply its own entry name.
    let grouped = TWICE
        .replace("twice", "thread")
        .replace("x[i] + x[i]", "(x[i] * x[i] + x[i]) * (x[i] + x[i])");
    compare_map(dir, "grouped", &grouped, &mut checks)?;
    compare_map(dir, "squares", SQUARES, &mut checks)?;

    // Pass distinct arguments to a later declaration. The nested call must
    // retain the same f32 rounding as the handwritten cancellation above.
    let mut nested = SQUARES.replace("square_value(x[i])", "scaled(x[i], x[i] + x[i])");
    nested.push_str("fn scaled(v: f32, factor: f32) -> f32 { (square_value(v) + v) * factor }");
    assert_eq!(
        HostProgram::parse(&nested, "main")?.kernel(),
        HostProgram::parse(&grouped, "main")?.kernel()
    );
    compare_map(dir, "nested", &nested, &mut checks)?;

    // Run the emitted Rust modules with the exact same f32 bits and oracle.
    let harness = "
        mod twice;
        mod grouped;
        mod squares;
        mod nested;
        fn check(run: fn(&[f32]) -> Result<Vec<f32>, String>, input: &[u32], expected: &[u32]) {
            let values: Vec<_> = input.iter().copied().map(f32::from_bits).collect();
            let output = run(&values).unwrap();
            assert_eq!(output.into_iter().map(f32::to_bits).collect::<Vec<_>>(), expected);
        }
    ";
    fs::write(
        dir.join("main.rs"),
        format!("{harness} fn main() {{ {checks} }}"),
    )?;
    let binary = dir.join(format!("parity{}", env::consts::EXE_SUFFIX));
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let status = Command::new(rustc)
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
        .status()?;
    assert!(status.success());
    assert!(Command::new(binary).current_dir(dir).status()?.success());
    Ok(())
}
