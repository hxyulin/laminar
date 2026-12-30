//! Compare the native Keel host adapter with the checked BlockIR interpreter.
use laminar_core::lang::host::{CpuMap, HostIr, HostProgram, Stage};
use laminar_keel::KeelMap;

const ZIP: &str = include_str!("../../../examples/host/zip.lam");
const SPLIT: &str = include_str!("../../../examples/host/split_sign.lam");
const NORMALIZE: &str = include_str!("../../../examples/host/normalize.lam");

#[test]
fn reusable_zip_checks_zero_lengths_partial_blocks_and_aliased_inputs() -> anyhow::Result<()> {
    let p = HostProgram::parse(ZIP, "main")?;
    let map = KeelMap::compile(p.ir())?;
    let x: Vec<_> = (-259_i16..259).map(f32::from).collect();
    for (n, gain) in [
        (0, 0.25),
        (1, 0.5),
        (255, 1.),
        (256, 2.),
        (257, -1.),
        (518, 3.),
    ] {
        let input = &x[..n];
        let output = map.execute(HostIr::plan(n)?, &[input, input], &[gain])?;
        let expected: Vec<_> = input.iter().map(|v| v * gain + v).collect();
        assert_eq!(output, expected);
    }
    let mut launch = HostIr::plan(x.len())?;
    assert!(map.execute(launch, &[&x], &[1.]).is_err());
    assert!(map.execute(launch, &[&x, &x], &[]).is_err());
    assert!(map.execute(launch, &[&x, &x[..1]], &[1.]).is_err());
    launch.grid[0] = u32::MAX;
    assert!(map.validate(launch).is_err());
    assert!(map.execute(launch, &[&x, &x], &[1.]).is_err());
    let gpu = HostProgram::parse(&ZIP.replace("Cpu::new()", "Gpu::new(0)"), "main")?;
    assert!(KeelMap::compile(gpu.ir()).is_err());
    Ok(())
}

#[test]
fn tuple_fields_are_separate_and_ordered() -> anyhow::Result<()> {
    let p = HostProgram::parse(SPLIT, "main")?;
    let map = KeelMap::compile(p.ir())?;
    let x: Vec<_> = (-259_i16..259).map(f32::from).collect();
    let launch = HostIr::plan(x.len())?;
    assert!(map.execute(launch, &[&x], &[]).is_err());
    let result = map.execute_many(launch, &[&x], &[], [0, 0])?;
    let expected = p.compile()?.run_outputs(&[&x], &[], &[])?;
    assert_eq!(result, expected);
    assert_ne!(result[0].as_ptr(), result[1].as_ptr());
    Ok(())
}

#[test]
fn normalization_handles_repeated_partial_and_multiblock_rows() -> anyhow::Result<()> {
    let program = HostProgram::parse(NORMALIZE, "main")?;
    let native = KeelMap::compile(program.ir())?;
    let reference = CpuMap::compile(program.ir())?;
    for width in [1, 31, 256, 257, 519] {
        let x: Vec<_> = (-7_i16..7)
            .cycle()
            .take(3 * width)
            .map(|i| f32::from(i) * 0.22)
            .collect();
        let axes = [3, width as u32];
        let mut launch = HostIr::plan(x.len())?;
        launch.grid = [3, 1, 1];
        for eps in [1e-4, 0.5] {
            let got = native.execute_many(launch, &[&x], &[eps], axes)?;
            let expected = reference.execute_many(launch, &[&x], &[eps], axes)?;
            assert_eq!(got.len(), 2);
            for (field, expected) in got.iter().zip(expected) {
                assert_eq!(field.len(), expected.len());
                for (&v, want) in field.iter().zip(expected) {
                    assert!(
                        (v - want).abs() <= 2e-5 * want.abs().max(1.),
                        "width={width}: {v} versus {want}"
                    );
                }
            }
        }
        assert!(native.execute_many(launch, &[&x], &[0.], axes).is_err());
        assert!(
            native
                .execute_many(launch, &[&x], &[1.], [4, axes[1]])
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn scalar_math_includes_external_expf() -> anyhow::Result<()> {
    let src = "fn main(x: f32[N], scale: f32) -> Result<f32[N]> {
        let dev = Cpu::new()?;
        dev.map(&x, |v| silu(clamp(v, -2.0, 2.0) * scale))
    }";
    let p = HostProgram::parse(src, "main")?;
    let map = KeelMap::compile(p.ir())?;
    let input = [-10., -0.1, 0., 1., 10.];
    let values = map.execute(HostIr::plan(input.len())?, &[&input], &[1.5])?;
    for (&v, y) in input.iter().zip(values) {
        let v = v.clamp(-2., 2.) * 1.5;
        let want = v / (1. + (-v).exp());
        assert!((y - want).abs() < 2e-6, "{y} versus {want}");
    }
    Ok(())
}

#[test]
fn state_updates_read_the_original_values_and_all_scalar_slots() -> anyhow::Result<()> {
    // The ninth f32 crosses the register-argument boundary on arm64 and x86-64.
    let source = "kernel update(state x: f32, param a: f32, param b: f32, param c: f32,
        param d: f32, param e: f32, param f: f32, param g: f32, param h: f32, param j: f32,
        param n: u32) {
        map i in 0..n { x[i] = x[i] * a + b + c + d + e + f + g + h + j * j; }
    }
    fn main(x: f32[N], a: f32, b: f32, c: f32, d: f32, e: f32, f: f32,
        g: f32, h: f32, j: f32) -> Result<f32[N]> {
        let cpu = Cpu::new()?;
        let mut y = x;
        cpu.run(update, &mut y, a, b, c, d, e, f, g, h, j, N)?;
        Ok(y)
    }";
    let p = HostProgram::parse(source, "main")?;
    let map = KeelMap::compile(p.ir())?;
    let x = vec![3.5; 257];
    let launch = HostIr::plan(x.len())?;
    for gains in [
        [1., 2., 3., 4., 5., 6., 7., 8., 9.],
        [-1., 0., 0.5, 2., 3., 1., 1., 1., -0.25],
    ] {
        let y = map.execute(launch, &[&x], &gains)?;
        assert_eq!(x, vec![3.5; 257]);
        assert_eq!(y, p.compile()?.run_with(&[&x], &gains)?);
    }
    Ok(())
}
