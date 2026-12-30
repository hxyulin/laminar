use IntTensor::{I32, U8, U32};
use laminar_core::lang::host::{HostProgram, IntTensor, IntegerProgram};

const MARK: &str = include_str!("../../../examples/host/mark.lam");
const SCALE: &str = include_str!("../../../examples/host/integers.lam");

fn source(input: &str, output: &str, expr: &str) -> String {
    format!(
        "kernel test(x: {input}[N]) -> {output}[N] {{ map i in 0..N {{ {expr} }} }}
    fn main(x: {input}[N]) -> Result<{output}[N]> {{ let cpu=Cpu::new()?; cpu.run(test, &x) }}"
    )
}
fn run(src: &str, input: &IntTensor, params: &[i64]) -> anyhow::Result<IntTensor> {
    let p = HostProgram::parse(src, "main")?;
    let printed = p.to_string();
    assert_eq!(HostProgram::parse(&printed, "main")?.to_string(), printed);
    p.compile()?.run_integer(input, params)
}

#[test]
fn byte_mask_and_signed_chain() -> anyhow::Result<()> {
    for example in [MARK, SCALE] {
        assert_eq!(HostProgram::parse(example, "main")?.to_string(), example);
    }
    assert_eq!(
        run(MARK, &U8(vec![0, 32, 127, 128, 255]), &[])?,
        U32(vec![1, 0, 1, 1, 1])
    );
    assert_eq!(run(MARK, &U8(vec![]), &[])?, U32(vec![]));
    assert_eq!(run(SCALE, &I32(vec![-4, 0, 4]), &[-2])?, U8(vec![1, 1, 0]));
    Ok(())
}

#[test]
fn exact_unsigned_and_signed_boundaries() -> anyhow::Result<()> {
    let x = U32(vec![0, 16_777_217, 1 << 31, u32::MAX]);
    assert_eq!(run(&source("u32", "u32", "x[i] * 1 + 0"), &x, &[])?, x);
    assert_eq!(
        run(
            &source("u32", "u8", "select(x[i] > 2147483647, 255, 0)"),
            &x,
            &[]
        )?,
        U8(vec![0, 0, 255, 255])
    );
    let y = I32(vec![i32::MIN, -1, 0, i32::MAX]);
    assert_eq!(run(&source("i32", "i32", "x[i] - 0"), &y, &[])?, y);
    assert_eq!(
        run(
            &source("i32", "u32", "select(x[i] == -2147483648, 4294967295, i)"),
            &y,
            &[]
        )?,
        U32(vec![u32::MAX, 1, 2, 3])
    );
    assert_eq!(
        run(
            &source("u8", "u32", "u32(x[i]) * 1000 + 3"),
            &U8(vec![255]),
            &[]
        )?,
        U32(vec![255_003])
    );
    Ok(())
}

#[test]
fn fail_whole_map_at_first_bad_element() {
    for (ty, out, expr, input) in [
        ("u8", "u8", "x[i] + 1 - 1", U8(vec![1, 255, 255])),
        ("u32", "u32", "x[i] * x[i]", U32(vec![1, u32::MAX])),
        ("i32", "i32", "x[i] * -1", I32(vec![1, i32::MIN])),
        ("i32", "u8", "u8(x[i])", I32(vec![1, -1])),
        ("u32", "i32", "i32(x[i])", U32(vec![1, 1 << 31])),
        ("u32", "u32", "x[i] - 1", U32(vec![1, 0])),
    ] {
        let err = run(&source(ty, out, expr), &input, &[]).unwrap_err();
        assert!(
            format!("{err:#}").contains("overflow at element 1"),
            "{expr}: {err:#}"
        );
    }
}

#[test]
fn no_implicit_promotions_or_invalid_operands() {
    for expr in [
        "x[i]+256",
        "x[i]-1u32",
        "x[i] / 2",
        "x[0]",
        "x[i]+1.5",
        "x[i] == 0",
        "select(x[i],1,0)",
        "x[i] + i",
        "x[i] + -1",
    ] {
        assert!(
            HostProgram::parse(&source("u8", "u8", expr), "main").is_err(),
            "{expr}"
        );
    }
    assert!(run(MARK, &I32(vec![1]), &[]).is_err());
    assert!(run(SCALE, &I32(vec![]), &[i64::MAX]).is_err());
    assert!(run(SCALE, &I32(vec![]), &[]).is_err());
    assert!(IntegerProgram::plan(usize::MAX).is_err());
}
