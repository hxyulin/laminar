use IntTensor::{I32, U8, U32};
use laminar_core::lang::host::{HostProgram, IntTensor};
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

const COMPACT: &str = include_str!("../../../examples/host/compact.lam");
const SCAN: &str = include_str!("../../../examples/host/scan.lam");

fn cases(gpu: bool) -> anyhow::Result<()> {
    let compile = |src: &str, entry: &str| {
        let ctor = if gpu { "Gpu::new(0)" } else { "Cpu::new()" };
        HostExecutable::compile(&HostProgram::parse(
            &src.replace("Cpu::new()", ctor),
            entry,
        )?)
    };
    let exclusive = compile(SCAN, "main")?;
    let inclusive = compile(SCAN, "inclusive")?;
    let compact = compile(COMPACT, "main")?;
    for n in [0, 1, 255, 256, 257, 4097, 65_535, 65_536, 65_537, 131_091] {
        let words: Vec<u32> = (0..n).map(|i| i % 13).collect();
        let mut sum = 0;
        let mut before = Vec::new();
        let mut after = Vec::new();
        for &v in &words {
            before.push(sum);
            sum += v;
            after.push(sum);
        }
        let x = U32(words);
        assert_eq!(exclusive.run_integer(&x, &[])?, U32(before));
        assert_eq!(inclusive.run_integer(&x, &[])?, U32(after));
        let bytes: Vec<_> = (0..n)
            .map(|i| if i % 2 == 0 { 32 } else { i as u8 })
            .collect();
        let want = bytes.iter().copied().filter(|&b| b != 32).collect();
        assert_eq!(compact.run_integer(&U8(bytes), &[])?, U8(want));
    }
    for byte in [32, 255] {
        let bytes = U8(vec![byte; 8193]);
        assert_eq!(
            compact.run_integer(&bytes, &[])?,
            if byte == 32 { U8(vec![]) } else { bytes }
        );
    }
    for exec in [&exclusive, &inclusive] {
        let mut bad = vec![1; 65537];
        bad[0] = u32::MAX - 65535;
        let e = exec.run_integer(&U32(bad), &[]).unwrap_err();
        assert!(
            format!("{e:#}").contains("overflow at element 65536"),
            "{e:#}"
        );
        let max = U32(vec![u32::MAX, 0]);
        assert!(exec.run_integer(&max, &[]).is_ok());
    }
    let flags = compile(
        "fn main(x:u32[N])->Result<u32[_]>{let cpu=Cpu::new()?;cpu.compact(&x,&x)}",
        "main",
    )?;
    let mut bad = vec![1; 32771];
    bad[30000] = 2;
    bad[4097] = u32::MAX;
    let err = flags.run_integer(&U32(bad), &[]).unwrap_err();
    assert!(
        format!("{err:#}").contains("0 or 1 at element 4097"),
        "{err:#}"
    );
    assert_eq!(
        flags.run_integer(&U32(vec![1, 0, 1]), &[])?,
        U32(vec![1, 1])
    );
    let signed=compile("kernel m(x:i32[N])->u32[N]{map i in 0..N{select(x[i]<0,1,0)}}
        fn main(x:i32[N])->Result<i32[_]>{let cpu=Cpu::new()?;let mask=cpu.run(m,&x)?;cpu.compact(&x,&mask)}","main")?;
    assert_eq!(
        signed.run_integer(&I32(vec![i32::MIN, 0, -1, i32::MAX]), &[])?,
        I32(vec![i32::MIN, -1])
    );
    Ok(())
}

#[test]
fn cpu_scan() -> anyhow::Result<()> {
    cases(false)
}

#[test]
fn metal_scan() -> anyhow::Result<()> {
    if !cfg!(feature = "standard") || !MetalRuntime::is_available(&KernelCache::default_dir()?) {
        anyhow::ensure!(
            std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1"),
            "Metal required"
        );
        return Ok(());
    }
    cases(true)?;
    let mixed = format!(
        "kernel widen(x:u8[N])->u32[N]{{map i in 0..N{{u32(x[i])}}}}\n{}",
        COMPACT
            .replace("Result<u8", "Result<u32")
            .replace("let mask", "let gpu=Gpu::new(0)?; let mask")
            .replace(
                "cpu.compact(&src, &mask)",
                "let t=gpu.compact(&src,&mask)?; let v=cpu.run(widen,&t)?;gpu.inclusive_scan(&v)"
            )
    );
    let exec = HostExecutable::compile(&HostProgram::parse(&mixed, "main")?)?;
    assert_eq!(
        exec.run_integer(&U8(vec![50, 32, 51, 32, 43]), &[])?,
        U32(vec![50, 101, 144])
    );
    assert_eq!(exec.run_integer(&U8(vec![32]), &[])?, U32(vec![]));
    Ok(())
}
