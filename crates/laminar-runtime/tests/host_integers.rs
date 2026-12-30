use IntTensor::{I32, U8, U32};
use laminar_core::lang::host::{HostProgram, IntTensor};
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

fn check(
    source: &str,
    gpu: bool,
    input: &IntTensor,
    args: &[i64],
    expected: &IntTensor,
) -> anyhow::Result<()> {
    let source = if gpu {
        source.replace("Cpu::new()", "Gpu::new(0)")
    } else {
        source.to_owned()
    };
    let p = HostProgram::parse(&source, "main")?;
    let exec = HostExecutable::compile(&p)?;
    assert_eq!(exec.run_integer(input, args)?, *expected, "{source}");
    assert!(exec.run(&[]).is_err());
    Ok(())
}
fn map(ty: &str, out: &str, expr: &str) -> String {
    format!(
        "kernel k(x:{ty}[N]) -> {out}[N] {{ map i in 0..N {{ {expr} }} }}
    fn main(x:{ty}[N]) -> Result<{out}[N]> {{ let cpu=Cpu::new()?; cpu.run(k,&x) }}"
    )
}

fn cases(gpu: bool) -> anyhow::Result<()> {
    let mark = include_str!("../../../examples/host/mark.lam");
    let data: Vec<_> = (0..=255).chain([32]).collect();
    let expected = data.iter().map(|&v| u32::from(v != 32)).collect();
    check(mark, gpu, &U8(data), &[], &U32(expected))?;
    let chain = include_str!("../../../examples/host/integers.lam");
    check(chain, gpu, &I32(vec![-3, 0, 2]), &[-2], &U8(vec![1, 1, 0]))?;
    let x = U32(vec![0, 16_777_217, 1 << 31, u32::MAX]);
    check(&map("u32", "u32", "x[i] * 1 + 0"), gpu, &x, &[], &x)?;
    check(
        &map("u32", "u8", "select(x[i] >= 2147483648, 255, 0)"),
        gpu,
        &x,
        &[],
        &U8(vec![0, 0, 255, 255]),
    )?;
    let y = I32(vec![i32::MIN, -1, 0, i32::MAX]);
    check(&map("i32", "i32", "x[i] - 0"), gpu, &y, &[], &y)?;
    check(
        &map("i32", "u32", "select(x[i] == -2147483648, 4294967295, i)"),
        gpu,
        &y,
        &[],
        &U32(vec![u32::MAX, 1, 2, 3]),
    )?;
    check(
        &map("u8", "u32", "u32(x[i]) * 1000 + 3"),
        gpu,
        &U8(vec![255]),
        &[],
        &U32(vec![255_003]),
    )?;
    check(
        "kernel k(x:u8[N],cut:u8,yes:u32,no:u32)->u32[N]{
        map i in 0..N {select(x[i] <= cut, yes, no)}}
        fn main(x:u8[N],a:u32,b:u32,c:u8)->Result<u32[N]>{
        let cpu=Cpu::new()?; cpu.run(k,&x,c,b,a)}",
        gpu,
        &U8(vec![0, 128, 255]),
        &[1, 4_294_967_295, 128],
        &U32(vec![u32::MAX, u32::MAX, 1]),
    )?;
    faults(gpu)
}

fn faults(gpu: bool) -> anyhow::Result<()> {
    for (ty, out, expr, bad, good, want) in [
        (
            "u8",
            "u8",
            "x[i] + 1 - 1",
            U8(vec![1, 255, 255]),
            U8(vec![5]),
            U8(vec![5]),
        ),
        (
            "u32",
            "u32",
            "x[i] * x[i]",
            U32(vec![1, u32::MAX]),
            U32(vec![3]),
            U32(vec![9]),
        ),
        (
            "i32",
            "i32",
            "x[i] * -1",
            I32(vec![1, i32::MIN]),
            I32(vec![-6]),
            I32(vec![6]),
        ),
        (
            "i32",
            "u8",
            "u8(x[i])",
            I32(vec![1, -1]),
            I32(vec![255]),
            U8(vec![255]),
        ),
        (
            "u32",
            "i32",
            "i32(x[i])",
            U32(vec![1, 1 << 31]),
            U32(vec![9]),
            I32(vec![9]),
        ),
        (
            "u32",
            "u32",
            "x[i] - 1",
            U32(vec![1, 0]),
            U32(vec![8]),
            U32(vec![7]),
        ),
    ] {
        let mut source = map(ty, out, expr);
        if gpu {
            source = source.replace("Cpu::new()", "Gpu::new(0)");
        }
        let exec = HostExecutable::compile(&HostProgram::parse(&source, "main")?)?;
        let err = exec.run_integer(&bad, &[]).unwrap_err();
        assert!(
            format!("{err:#}").contains("overflow at element 1"),
            "{expr}: {err:#}"
        );
        assert_eq!(exec.run_integer(&good, &[])?, want);
        let empty = IntTensor::from_bytes(bad.ty(), &[])?;
        assert!(exec.run_integer(&empty, &[])?.is_empty());
    }
    Ok(())
}
#[test]
fn cpu_integers() -> anyhow::Result<()> {
    cases(false)
}
#[test]
fn metal_integers() -> anyhow::Result<()> {
    if !cfg!(feature = "standard") || !MetalRuntime::is_available(&KernelCache::default_dir()?) {
        anyhow::ensure!(
            std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1"),
            "Metal required"
        );
        return Ok(());
    }
    let mixed = include_str!("../../../examples/host/integers.lam")
        .replace("let scaled =", "let gpu=Gpu::new(0)?; let scaled =")
        .replace("cpu.run(positive", "gpu.run(positive");
    check(
        &mixed,
        false,
        &I32(vec![3, 0, -3]),
        &[2],
        &U8(vec![1, 1, 0]),
    )?;
    cases(true)
}
