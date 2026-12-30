use laminar_core::lang::host::{
    HostProgram,
    IntTensor::{I32, U8, U32},
};
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};
const LANE: &str = include_str!("../../../examples/host/lane_loop.lam");

fn run(gpu: bool) -> anyhow::Result<()> {
    let name = if gpu { "Gpu::new(0)" } else { "Cpu::new()" };
    let compile = |src: &str| {
        HostExecutable::compile(&HostProgram::parse(
            &src.replace("Cpu::new()", name),
            "main",
        )?)
    };
    let exec = compile(LANE)?;
    let words = (0..257u32).collect();
    assert_eq!(
        exec.run_integer(&U32(words), &[])?,
        U32((6..263u32).collect())
    );
    assert_eq!(exec.run_integer(&U32(vec![]), &[])?, U32(vec![]));
    let early = compile(&LANE.replace("acc + j", "acc + 1"))?;
    let err = early.run_integer(&U32(vec![1, u32::MAX]), &[]).unwrap_err();
    assert!(
        format!("{err:#}").contains("overflow at element 1"),
        "{err:#}"
    );
    assert_eq!(early.run_integer(&U32(vec![1]), &[])?, U32(vec![5]));
    let limit = compile(
        &LANE
            .replace("0..4", "0..64")
            .replace("acc + j", "acc + x[i] + j"),
    )?;
    assert_eq!(
        limit.run_integer(&U32(vec![1, 2]), &[])?,
        U32(vec![2081, 2146])
    );
    let zero = compile(&LANE.replace("0..4", "0..0").replace("acc + j", "acc + 1"))?;
    assert_eq!(
        zero.run_integer(&U32(vec![u32::MAX]), &[])?,
        U32(vec![u32::MAX])
    );
    let signed = compile(
        &LANE
            .replace("u32", "i32")
            .replace("acc + j", "acc - i32(j)"),
    )?;
    assert_eq!(signed.run_integer(&I32(vec![1]), &[])?, I32(vec![-5]));
    let byte = compile(&LANE.replace("u32", "u8").replace("acc + j", "acc + u8(j)"))?;
    assert_eq!(byte.run_integer(&U8(vec![249]), &[])?, U8(vec![255]));
    assert!(byte.run_integer(&U8(vec![250]), &[]).is_err());
    Ok(())
}

#[test]
fn cpu_lane_loop() -> anyhow::Result<()> {
    run(false)
}

#[test]
fn metal_lane_loop() -> anyhow::Result<()> {
    if !cfg!(feature = "standard") || !MetalRuntime::is_available(&KernelCache::default_dir()?) {
        anyhow::ensure!(
            std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1"),
            "Metal required"
        );
        return Ok(());
    }
    run(true)
}
