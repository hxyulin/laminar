use laminar_core::lang::host::{
    HostProgram,
    IntTensor::{U8, U32},
    IntegerPrimitive,
};

const COMPACT: &str = include_str!("../../../examples/host/compact.lam");
const SCAN: &str = include_str!("../../../examples/host/scan.lam");

#[test]
fn both_scans_check_the_final_total() -> anyhow::Result<()> {
    for (entry, expected) in [("main", vec![0, 3, 3, 5]), ("inclusive", vec![3, 3, 5, 9])] {
        let p = HostProgram::parse(SCAN, entry)?;
        assert_eq!(p.to_string(), SCAN);
        let exec = p.compile()?;
        assert_eq!(
            exec.run_integer(&U32(vec![3, 0, 2, 4]), &[])?,
            U32(expected)
        );
        let bad = exec
            .run_integer(&U32(vec![u32::MAX, 0, 1]), &[])
            .unwrap_err();
        assert!(format!("{bad:#}").contains("overflow at element 2"));
        assert_eq!(exec.run_integer(&U32(vec![]), &[])?, U32(vec![]));
        assert!(exec.run_integer(&U8(vec![]), &[]).is_err());
    }
    Ok(())
}

#[test]
fn dynamic_lengths_and_named_borrows() -> anyhow::Result<()> {
    let p = HostProgram::parse(COMPACT, "main")?;
    assert_eq!(p.to_string(), COMPACT);
    assert_eq!(
        p.integer().unwrap().stages()[1].primitive(),
        Some(IntegerPrimitive::Compact)
    );
    let exec = p.compile()?;
    for (src, want) in [
        (vec![], vec![]),
        (vec![32], vec![]),
        (vec![50, 32, 51, 32, 43], vec![50, 51, 43]),
    ] {
        assert_eq!(exec.run_integer(&U8(src), &[])?, U8(want));
    }
    let source = COMPACT.replace(
        "cpu.compact(&src, &mask)",
        "
        let t=cpu.compact(&src,&mask)?;
        let keep=cpu.run(mark,&t)?;
        cpu.compact(&t,&keep)",
    );
    let p = HostProgram::parse(&source, "main")?;
    assert!(p.integer().unwrap().stages()[2].dynamic_input());
    assert_eq!(
        p.compile()?.run_integer(&U8(vec![32, 255, 9]), &[])?,
        U8(vec![255, 9])
    );
    let source = COMPACT.replace("mark", "compact");
    let p = HostProgram::parse(&source, "main")?;
    assert_eq!(p.to_string(), source);
    assert_eq!(
        p.compile()?.run_integer(&U8(vec![32, 7]), &[])?,
        U8(vec![7])
    );
    Ok(())
}

#[test]
fn reject_invalid_masks_and_result_shapes() {
    for src in [
        COMPACT.replace("[_]", "[N]"),
        COMPACT.replace("&src, &mask", "&src, &src"),
        COMPACT.replace("&src, &mask", "&src, mask"),
        COMPACT.replace("&src, &mask", "&src"),
        COMPACT.replace("&src, &mask", "&src, &mask, &src"),
        COMPACT.replace(
            "cpu.compact(&src, &mask)",
            "let a=cpu.compact(&src,&mask)?; cpu.compact(&a,&mask)",
        ),
        COMPACT.replace(
            "cpu.compact(&src, &mask)",
            "let a=cpu.compact(&src,&mask)?; let b=cpu.compact(&mask,&mask)?;cpu.compact(&a,&b)",
        ),
        SCAN.replace("u32", "i32"),
        SCAN.replace("u32", "u8"),
        SCAN.replace("u32", "f32"),
        SCAN.replace("Result<u32[N]>", "Result<u32[_]>"),
        SCAN.replace("scan(&x)", "scan(x)"),
        SCAN.replace("scan(&x)", "scan()"),
        SCAN.replace("scan(&x)", "scan(&x,&x)"),
    ] {
        assert!(HostProgram::parse(&src, "main").is_err(), "{src}");
    }
    for source in [SCAN, COMPACT] {
        let p = HostProgram::parse(&source.replace("Cpu::new()", "Gpu::new(0)"), "main").unwrap();
        assert!(p.compile().is_err());
        assert!(p.emit_rust().is_err());
    }
}
