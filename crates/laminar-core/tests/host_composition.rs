//! Public contracts for callbacks, captured arguments and intermediate tensors.
use laminar_core::lang::host::{Device, HostProgram};

const MAP: &str = include_str!("../../../examples/host/map.lam");
const ZIP: &str = include_str!("../../../examples/host/zip.lam");
const ENHANCE: &str = include_str!("../../../examples/host/enhance.lam");

#[test]
fn named_map_is_the_same_operation_as_the_handwritten_map() -> anyhow::Result<()> {
    let explicit = HostProgram::parse(include_str!("../../../examples/host/squares.lam"), "main")?;
    for callback in ["square_value", "|v| square_value(v)", "|v| { v * v }"] {
        let source = MAP.replace("&x, square_value", &format!("&x, {callback}"));
        let p = HostProgram::parse(&source, "main")?;
        assert_eq!(p.kernel(), explicit.kernel());
        assert_eq!(p.emit_rust()?, explicit.emit_rust()?);
        assert_eq!(p.stages().len(), 1);
        assert_eq!(p.ir().captures, Vec::<usize>::new());
    }
    Ok(())
}

#[test]
fn opening_example_preserves_devices_and_value_flow() -> anyhow::Result<()> {
    let p = HostProgram::parse(ENHANCE, "main")?;
    let [clean, tail] = p.stages() else {
        panic!("expected two stages")
    };
    assert_eq!(clean.device(), Device::Cpu);
    assert_eq!(clean.output.as_deref(), Some("clean"));
    assert_eq!(clean.captures, Vec::<usize>::new());
    assert_eq!(tail.device(), Device::Gpu(0));
    assert_eq!(tail.inputs, [1]);
    assert_eq!(tail.captures, [0]);
    assert_eq!(tail.dispatch.helper.as_ref().unwrap().name, "enhance");
    assert_eq!(p.to_string(), ENHANCE);
    assert!(p.emit_rust().is_err());
    let reversed = ENHANCE
        .replace("cpu.map", "gpu.map")
        .replace("enhance(&gpu", "enhance(&cpu");
    let p = HostProgram::parse(&reversed, "main")?;
    assert_eq!(p.device(), Device::Cpu);
    assert!(p.emit_rust().is_err());
    assert!(p.compile().is_err());
    Ok(())
}

#[test]
fn capture_order_precedes_inlining_and_deduplicates_forwarded_bindings() -> anyhow::Result<()> {
    let src = "fn main(x: f32[N], gain: f32, bias: f32) -> Result<f32[N]> {
    let cpu = Cpu::new()?;
    apply(&cpu, &x, bias, gain, bias)
}

fn apply(dev: &Device, data: &f32[M], a: f32, b: f32, c: f32) -> Result<f32[M]> {
    dev.map(data, |v| mix(a, b, v) + c)
}

fn mix(a: f32, b: f32, v: f32) -> f32 {
    v * b + a
}
";
    let p = HostProgram::parse(src, "main")?;
    assert_eq!(p.to_string(), src);
    assert_eq!(p.ir().captures, [1, 0]);
    assert_eq!(p.kernel().params.len(), 5);
    let exe = p.compile()?;
    assert_eq!(exe.run_with(&[&[3.]], &[5., 1.])?, [17.]);
    assert_eq!(exe.run_with(&[&[3.]], &[-1., 4.])?, [5.]);
    Ok(())
}

#[test]
fn zip_and_intermediate_aliases_preserve_argument_order() -> anyhow::Result<()> {
    let source = "fn product(a: f32,b:f32)->f32 { a * b }
        fn main(x:f32[N], y:f32[N])->Result<f32[N]> {
            let d=Cpu::new()?;
            let z=d.zip(&y,&x,product)?;
            d.zip(&z,&z,|u,v| u + v)
        }";
    let p = HostProgram::parse(source, "main")?;
    assert_eq!(p.stages()[0].inputs, [1, 0]);
    assert_eq!(p.stages()[1].inputs, [2, 2]);
    let exe = p.compile()?;
    assert_eq!(exe.run_with(&[&[2., -3.], &[3., 4.]], &[])?, [12., -24.]);
    assert!(exe.run_with(&[&[], &[1.]], &[]).is_err());
    assert_eq!(exe.run_with(&[&[], &[]], &[])?, Vec::<f32>::new());
    Ok(())
}

#[test]
fn callbacks_cannot_escape_or_capture_tensors_executors_or_dimensions() {
    for expr in [
        "|a| a",
        "|a, a| a",
        "|a, b, c| a",
        "|a, b| x",
        "|a, b| y[a]",
        "|a, b| dev",
        "|a, b| N",
        "|a, b| later",
        "|a, b| dev.run(a,b)",
        "|a, b| Cpu::new()",
        "|a, b| main(a,b)",
        "|a,b| gain(a)",
        "|a,b| |v| v",
        "main",
        "gain",
        "silu",
        "missing",
    ] {
        let source = ZIP.replace("|a, b| a * gain + b", expr);
        let error = HostProgram::parse(&source, "main").unwrap_err();
        assert_eq!(error.span.line, 3, "{expr}: {error}");
    }
}

#[test]
fn bad_shapes_borrows_and_stage_dependencies_are_rejected_offline() {
    for source in [
        ZIP.replace("y: f32[N]", "y: f32[M]"),
        ZIP.replace("&y,", "y,"),
        ZIP.replace("&x,", "&gain,"),
        ZIP.replace("gain: f32", "x: f32"),
        ENHANCE.replace("&clean", "&later"),
        ENHANCE.replace("cpu.map(&x", "cpu.map(&clean"),
        ENHANCE.replace("let clean", "let x"),
        ENHANCE.replace("10.0))?", "10.0))"),
        ENHANCE.replace("&clean, gain", "&clean, &gain"),
        ENHANCE.replace("&clean, gain", "&clean, x"),
        ENHANCE.replace("silu(v * gain)", "clamp(v, gain)"),
        MAP.replace("dev.map(&x, square_value)", "square_value"),
    ] {
        assert!(HostProgram::parse(&source, "main").is_err(), "{source}");
    }
}

#[test]
fn builtins_are_shadowable_and_float_literals_survive_formatting() -> anyhow::Result<()> {
    let source = "fn silu(x: f32) -> f32 { x * x }
        fn scale(v: f32) -> f32 { clamp(silu(v), -1.0e-8, 2.5) }
        fn main(x: f32[N]) -> Result<f32[N]> {
            let dev = Cpu::new()?;
            dev.map(&x, scale)
        }";
    let p = HostProgram::parse(source, "main")?;
    assert_eq!(p.compile()?.run(&[-1., 0., 3.])?, [1., 0., 2.5]);
    assert_eq!(
        HostProgram::parse(&p.to_string(), "main")?.kernel(),
        p.kernel()
    );
    assert!(HostProgram::parse(&source.replace("2.5", "1.0e60"), "main").is_err());
    Ok(())
}
