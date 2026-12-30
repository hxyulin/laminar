//! Exercise the documented program through the public embedding interface.

use laminar_core::lang::{
    format_lam_module,
    host::{Device, HostProgram},
    parse_lam_module,
};

const TWICE: &str = include_str!("../../../examples/host/twice.lam");

#[test]
fn one_compiled_entry_accepts_dynamic_lengths() -> anyhow::Result<()> {
    let program = HostProgram::parse(TWICE, "main")?;
    assert_eq!(program.device(), Device::Cpu);
    assert_eq!(program.kernel_name(), "twice");
    assert_eq!(program.to_string(), TWICE);
    let reparsed = HostProgram::parse(&program.to_string(), "main")?;
    assert_eq!(program.kernel(), reparsed.kernel());

    let exe = program.compile()?;
    assert_eq!(exe.run(&[-2., 0., 3.])?, [-4., 0., 6.]);
    assert_eq!(exe.run(&[])?, Vec::<f32>::new());
    assert_eq!(exe.plan(0)?.grid[0], 0);
    let input: Vec<_> = (-128_i16..=128).map(f32::from).collect();
    let original = input.clone();
    let output = exe.run(&input)?;
    assert_eq!(output, original.iter().map(|x| x + x).collect::<Vec<_>>());
    assert_eq!(input, original);
    assert_ne!(input.as_ptr(), output.as_ptr());
    Ok(())
}

#[test]
fn selection_uses_the_requested_entry_and_preserves_f32_rounding() -> anyhow::Result<()> {
    let source = format!(
        "{TWICE}
        fn other(v: f32[K]) -> Result<f32[K]> {{
            let c = Cpu::new()?;
            c.run(poly, &v)
        }}
        kernel poly(t: f32[B]) -> f32[B] {{ map j in 0..B {{ t[j] * t[j] + t[j] }} }}"
    );
    let program = HostProgram::parse(&source, "other")?;
    assert_eq!(program.kernel_name(), "poly");
    let values = [0.1_f32, -1.000_1, -0., 3.25];
    let actual = program.compile()?.run(&values)?;
    let expected = values.map(|x| (x * x + x).to_bits());
    assert_eq!(
        actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        expected
    );
    assert!(HostProgram::parse(&source, "missing").is_err());
    Ok(())
}

#[test]
fn cpu_interpreter_rejects_gpu_placement() -> anyhow::Result<()> {
    let source = TWICE.replace("Cpu::new()", "Gpu::new(0)");
    let program = HostProgram::parse(&source, "main")?;
    assert_eq!(program.device(), Device::Gpu(0));
    let Err(err) = program.compile() else {
        panic!("the interpreter must reject a GPU entry")
    };
    assert!(err.to_string().contains("Gpu::new(0)"));
    Ok(())
}

#[test]
fn offline_metal_emission_preserves_the_map_abi() -> anyhow::Result<()> {
    let cpu = HostProgram::parse(TWICE, "main")?;
    assert!(cpu.ir().emit_metal().is_err());
    let source = TWICE
        .replace("Cpu::new()", "Gpu::new(0)")
        .replace("twice", "thread");
    let gpu = HostProgram::parse(&source, "main")?;
    let emitted = gpu.ir().emit_metal();
    #[cfg(feature = "backend-metal")]
    {
        let (msl, symbol) = emitted?;
        assert!(msl.contains(&format!("kernel void {symbol}(")));
        assert_eq!(msl.matches("kernel void ").count(), 1);
        assert!(msl.contains("device const float* input [[buffer(0)]]"));
        assert!(msl.contains("device float* output [[buffer(1)]]"));
        assert!(msl.contains(&format!("constant {symbol}_params& p [[buffer(2)]]")));
        assert!(msl.contains("uint n;"));
        assert!(!msl.contains("kernel void thread("));
    }
    #[cfg(not(feature = "backend-metal"))]
    assert!(emitted.unwrap_err().to_string().contains("backend-metal"));
    Ok(())
}

#[test]
fn names_are_unique_across_declaration_kinds() {
    for bad in [TWICE.replace("fn demo", "fn twice"), TWICE.repeat(2)] {
        let err = HostProgram::parse(&bad, "main").unwrap_err();
        assert!(err.message.contains("first declared at 1:8"), "{err}");
        assert!(err.span.line > 1);
    }
}

#[test]
fn legacy_main_stays_inline_and_host_modules_cannot_silently_lose_their_entry() -> anyhow::Result<()>
{
    let source = "fn main(v: f32) -> f32 { v + v }
        kernel old(act x: f32, out y: f32, param n: u32) {
            map i in 0..n { y[i] = main(x[i]); }
        }";
    let legacy = parse_lam_module(source)?;
    assert_eq!(legacy.kernels[0].name, "old");
    let formatted = format_lam_module(&legacy);
    assert_eq!(format_lam_module(&parse_lam_module(&formatted)?), formatted);
    assert!(HostProgram::parse(source, "main").is_err());
    assert!(parse_lam_module(TWICE).is_err());
    Ok(())
}
