use laminar_core::lang::host::{
    HostProgram,
    IntTensor::{U8, U32},
    IntegerDiagnostic,
};
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

const POSTFIX: &str = include_str!("../../../examples/host/postfix.lam");
const INDEXED: &str = r"kernel pick(x:u8[N],skip:u8)->u32[N]{
    map i in 0..N {select(x[i]==skip,0,1)}
}
kernel numbered(x:u8[N],offset:u32)->u32[N]{
    map i in 0..N {u32(x[i]+1)+i+offset}
}
fn main(src:u8[N],offset:u32,skip:u8)->Result<u32[_]>{
    let gpu=Gpu::new(0)?;
    let mask=gpu.run(pick,&src,skip)?;
    let short=gpu.compact(&src,&mask)?;
    gpu.run(numbered,&short,offset)
}";

fn metal() -> anyhow::Result<bool> {
    let available =
        cfg!(feature = "standard") && MetalRuntime::is_available(&KernelCache::default_dir()?);
    anyhow::ensure!(
        available || std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1"),
        "Metal required"
    );
    Ok(available)
}

#[test]
fn bounded_plan_requires_exact_topology_and_binary_flags() -> anyhow::Result<()> {
    let eligible = |src: &str| -> anyhow::Result<_> {
        Ok(HostProgram::parse(src, "main")?
            .integer()
            .unwrap()
            .bounded_metal_plan())
    };
    assert!(eligible(INDEXED)?);
    assert!(eligible(&POSTFIX.replace("Cpu::new()", "Gpu::new(0)"))?);
    for source in [
        INDEXED.replace("0,1)", "0,2)"),
        INDEXED.replace(
            "select(x[i]==skip,0,1)",
            "let mut a=1;for j in 0..2 {a=a+1;} a",
        ),
        INDEXED.replace(
            "u32(x[i]+1)+i+offset",
            "let mut a=0;for j in 0..2 {a=a+1;} a",
        ),
        INDEXED.replace("0,1)", "0,u32(x[i]))"),
        INDEXED
            .replace("&short", "&src")
            .replace("Result<u32[_]>", "Result<u32[N]>"),
        INDEXED
            .replace("let mask=", "let other=Gpu::new(0)?;let mask=")
            .replace("gpu.compact", "other.compact"),
        INDEXED.replace("Gpu::new(0)", "Cpu::new()"),
        INDEXED.replace("Gpu::new(0)", "Gpu::new(1)"),
    ] {
        assert!(!eligible(&source)?, "{source}");
    }
    Ok(())
}

fn plans(src: &str) -> anyhow::Result<(HostExecutable, HostExecutable)> {
    let p = HostProgram::parse(src, "main")?;
    assert!(p.integer().unwrap().bounded_metal_plan());
    let optimized = HostExecutable::compile(&p)?;
    let staged = HostExecutable::compile_staged_integer(&p)?;
    assert!(optimized.uses_bounded_metal_plan());
    assert!(!staged.uses_bounded_metal_plan());
    Ok((optimized, staged))
}

#[test]
fn metal_preserves_dense_indices_checked_arguments_and_fault_order() -> anyhow::Result<()> {
    if !metal()? {
        return Ok(());
    }
    let (optimized, staged) = plans(INDEXED)?;
    // Dropped bytes would overflow x[i]+1 if encoded. The index in the
    // consumer is the index in the dense result, not the source byte.
    for n in [0, 1, 255, 256, 257, 65_537, 131_091] {
        let src = U8((0..n).map(|i| if i % 2 == 0 { 255 } else { 4 }).collect());
        let expected = U32((0..n / 2).map(|i| i + 8).collect());
        for exec in [&optimized, &staged] {
            assert_eq!(exec.run_integer(&src, &[3, 255])?, expected);
        }
    }
    for (x, args, detail) in [
        (vec![2, 4, 255], [0, 4], "integer overflow at element 1"),
        (vec![], [0, 256], "outside u8"),
        (
            vec![1, 255, 2],
            [4_294_967_293, 255],
            "integer overflow at element 1",
        ),
    ] {
        let input = U8(x);
        let err = optimized.run_integer(&input, &args).unwrap_err();
        let reference = staged.run_integer(&input, &args).unwrap_err();
        assert!(format!("{err:#}").contains(detail), "{err:#}");
        assert_eq!(format!("{err:#}"), format!("{reference:#}"));
    }
    assert_eq!(
        optimized.run_integer(&U8(vec![255; 257]), &[0, 255])?,
        U32(vec![])
    );
    let both = INDEXED.replace("x[i]==skip", "x[i]+1==skip");
    let (optimized, staged) = plans(&both)?;
    for exec in [&optimized, &staged] {
        let err = exec
            .run_integer(&U8(vec![2, 255]), &[4_294_967_295, 0])
            .unwrap_err();
        assert!(
            format!("{err:#}")
                .contains("running integer stage pick: integer overflow at element 1"),
            "{err:#}"
        );
    }
    Ok(())
}

#[test]
fn metal_preserves_validation_and_source_locations() -> anyhow::Result<()> {
    if !metal()? {
        return Ok(());
    }
    let (optimized, staged) = plans(&POSTFIX.replace("Cpu::new()", "Gpu::new(0)"))?;
    for bytes in [
        "",
        "  ",
        " 2 3  ",
        " 2     +  ",
        " 2   x    + ",
        " 4 3 + *  ",
    ] {
        let input = U8(bytes.as_bytes().to_vec());
        let err = optimized.run_integer(&input, &[]).unwrap_err();
        let reference = staged.run_integer(&input, &[]).unwrap_err();
        assert_eq!(
            err.downcast_ref::<IntegerDiagnostic>().unwrap(),
            reference.downcast_ref::<IntegerDiagnostic>().unwrap()
        );
    }
    let x = U8(b"2 3 + 4 *".to_vec());
    assert_eq!(
        optimized.run_integer(&x, &[])?,
        staged.run_integer(&x, &[])?
    );
    Ok(())
}
