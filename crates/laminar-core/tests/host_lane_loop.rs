use laminar_core::lang::host::{
    HostProgram,
    IntTensor::{I32, U8, U32},
};

const LANE: &str = include_str!("../../../examples/host/lane_loop.lam");

#[test]
fn bounded_iteration_and_types() -> anyhow::Result<()> {
    let p = HostProgram::parse(LANE, "main")?;
    assert_eq!(p.to_string(), LANE);
    let exec = p.compile()?;
    assert_eq!(
        exec.run_integer(&U32(vec![0, 3, 7]), &[])?,
        U32(vec![6, 9, 13])
    );
    assert!(exec.run_integer(&U32(vec![u32::MAX]), &[]).is_err());
    for n in [0, 1, 64] {
        let src = LANE.replace("0..4", &format!("0..{n}"));
        let x = HostProgram::parse(&src, "main")?.compile()?;
        assert_eq!(
            x.run_integer(&U32(vec![17]), &[])?,
            U32(vec![17 + (0..n).sum::<u32>()])
        );
    }
    let signed = LANE
        .replace("u32", "i32")
        .replace("acc + j", "acc - i32(j)");
    let x = HostProgram::parse(&signed, "main")?.compile()?;
    assert_eq!(x.run_integer(&I32(vec![1]), &[])?, I32(vec![-5]));
    let bytes = LANE.replace("u32", "u8").replace("acc + j", "acc + u8(j)");
    let x = HostProgram::parse(&bytes, "main")?.compile()?;
    assert_eq!(x.run_integer(&U8(vec![249]), &[])?, U8(vec![255]));
    assert!(x.run_integer(&U8(vec![250]), &[]).is_err());
    Ok(())
}

#[test]
fn captures_and_repeated_operands() -> anyhow::Result<()> {
    let src = "kernel sum(x:u32[N], a:u32)->u32[N]{map i in 0..N{let mut acc=0;
        for k in 0..3 {acc=acc+acc+x[i]+x[i]+i+k+a;}acc}}
        fn main(x:u32[N], b:u32)->Result<u32[N]>{let cpu=Cpu::new()?;cpu.run(sum,&x,b)}";
    let p = HostProgram::parse(src, "main")?;
    let formatted = p.to_string();
    assert_eq!(
        HostProgram::parse(&formatted, "main")?.to_string(),
        formatted
    );
    let x = p.compile()?;
    assert_eq!(x.run_integer(&U32(vec![0, 1]), &[2])?, U32(vec![18, 39]));
    Ok(())
}

#[test]
fn rejects_dynamic_iteration_and_shadowing() {
    for (from, to) in [
        ("0..4", "0..65"),
        ("0..4", "0..N"),
        ("0..4", "1..4"),
        ("0..4", "0..i"),
        ("for j", "for i"),
        ("for j", "for acc"),
        ("mut acc", "mut x"),
        ("mut acc", "mut i"),
        ("mut acc", "mut N"),
        ("= x[i];", "= j;"),
        ("= x[i];", "= acc;"),
        ("acc = acc + j;", "j = acc + j;"),
        ("acc + j", "acc + i32(j)"),
        ("acc + j", "acc + x[j]"),
        ("        acc\n", "        j\n"),
    ] {
        let src = LANE.replace(from, to);
        assert!(HostProgram::parse(&src, "main").is_err(), "{src}");
    }
}
