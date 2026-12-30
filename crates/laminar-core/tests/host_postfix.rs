use laminar_core::lang::host::{
    HostProgram,
    IntTensor::{U8, U32},
    IntegerDiagnostic,
};

const POSTFIX: &str = include_str!("../../../examples/host/postfix.lam");

#[test]
fn compiles_postfix_and_checks_owned_words() -> anyhow::Result<()> {
    let p = HostProgram::parse(POSTFIX, "main")?;
    assert_eq!(p.to_string(), POSTFIX);
    let exec = p.compile()?;
    let src = U8(b"2 3 + 4 *".to_vec());
    let code = U32(vec![2, 3, 10, 4, 11]);
    assert_eq!(exec.run_integer(&src, &[])?, code);
    let standalone = HostProgram::parse(POSTFIX, "validate_stack")?;
    assert!(standalone.integer().unwrap().stages().is_empty());
    let check = standalone.compile()?;
    assert_eq!(check.run_integer(&code, &[])?, code);
    assert!(check.run_integer(&src, &[]).is_err());
    for bad in [vec![], vec![u32::MAX], vec![0, 1], vec![1, 10]] {
        assert!(check.run_integer(&U32(bad), &[]).is_err());
    }
    Ok(())
}

#[test]
fn every_byte_has_an_exact_encoding() -> anyhow::Result<()> {
    let src = POSTFIX.replace(
        "let code = cpu.run(encode, &tokens)?;\n    validate_stack(code)",
        "cpu.run(encode, &tokens)",
    );
    let p = HostProgram::parse(&src, "main")?;
    let x = U8((0..=255).collect());
    let expected = U32((0u8..=255)
        .filter_map(|v| match v {
            b' ' => None,
            b'0'..=b'9' => Some(u32::from(v - b'0')),
            b'+' => Some(10),
            b'*' => Some(11),
            _ => Some(12),
        })
        .collect());
    assert_eq!(p.compile()?.run_integer(&x, &[])?, expected);
    Ok(())
}

#[test]
fn generic_checks_keep_earlier_results_and_reset_state() -> anyhow::Result<()> {
    let src = r#"fn main(x:u32[N])->Result<u32[N]>{
        let cpu=Cpu::new()?;
        let y=cpu.inclusive_scan(&x)?;
        let unused=cpu.exclusive_scan(&y)?;
        check(y)
    }
    fn check(y:u32[N])->Result<u32[N]>{
        let mut prev=0;
        let mut total=0;
        for j in 0..y.len(){
            ensure(y[j]>prev,"bad {order}")?;
            prev=y[j];
            total=total + j;
        }
        ensure(total==3,"bad length")?;
        Ok(y)
    }"#;
    let p = HostProgram::parse(src, "main")?;
    let formatted = p.to_string();
    assert_eq!(
        HostProgram::parse(&formatted, "main")?.to_string(),
        formatted
    );
    let exec = p.compile()?;
    let err = exec.run_integer(&U32(vec![1, 0, 2]), &[]).unwrap_err();
    assert!(format!("{err:#}").contains("bad {order} at index 1"));
    assert_eq!(
        exec.run_integer(&U32(vec![1, 2, 3]), &[])?,
        U32(vec![1, 3, 6])
    );
    Ok(())
}

#[test]
fn checked_host_arithmetic_and_lazy_branches() -> anyhow::Result<()> {
    let src = "fn main(x:u32[N])->Result<u32[N]>{
        let mut sum=0;
        for i in 0..x.len(){
            if x[i] == 0 {sum=sum-1;} else {sum=sum+x[i];}
        }
        Ok(x)
    }";
    let exec = HostProgram::parse(src, "main")?.compile()?;
    for (x, index) in [(vec![0], 0), (vec![u32::MAX, 1], 1)] {
        let e = exec.run_integer(&U32(x), &[]).unwrap_err();
        assert!(format!("{e:#}").contains(&format!("integer overflow at index {index}")));
    }
    let x = U32(vec![1, 0]);
    assert_eq!(exec.run_integer(&x, &[])?, x);
    Ok(())
}

#[test]
fn rejects_invalid_validation_bodies_and_calls() {
    for (from, to) in [
        ("code[i]", "code[i + 1]"),
        ("depth == 1", "code[i] == 1"),
        ("depth == 1", "i == 1"),
        ("depth == 1", "depth + 1"),
        ("let mut depth", "let mut code"),
        ("depth + 1", "depth + 1i32"),
        ("depth = depth + 1", "i = depth + 1"),
        ("0..code.len()", "0..3"),
        ("Ok(code)", "Ok(depth)"),
        ("validate_stack(code)", "validate_stack(&code)"),
        ("validate_stack(code)", "validate_stack(tokens)"),
        (
            "validate_stack(code)",
            "let out = validate_stack(code)?;validate_stack(out)",
        ),
        ("validate_stack(code)", "unknown(code)"),
        ("Result<u32[_]>", "Result<u32[N]>"),
        (
            "fn validate_stack(code: u32[N]) -> Result<u32[N]>",
            "fn validate_stack(code: u32[N]) -> Result<u32[_]>",
        ),
    ] {
        let src = POSTFIX.replace(from, to);
        assert!(HostProgram::parse(&src, "main").is_err(), "{src}");
    }
}

#[test]
fn validation_diagnostics_distinguish_bytes_words_and_eof() -> anyhow::Result<()> {
    let exec = HostProgram::parse(POSTFIX, "main")?.compile()?;
    for (src, index, byte, value) in [
        (" 2   +", Some(1), 5, None),
        ("  1  é", Some(1), 5, None),
        ("   23  ", None, 7, Some(2)),
        ("  ", None, 2, Some(0)),
        ("", None, 0, Some(0)),
    ] {
        let error = exec
            .run_integer(&U8(src.as_bytes().to_vec()), &[])
            .unwrap_err();
        let diag = error.downcast_ref::<IntegerDiagnostic>().unwrap();
        assert_eq!(
            (diag.index, diag.source_byte, diag.value),
            (index, Some(byte), value),
            "{src:?}"
        );
    }
    let exec = HostProgram::parse(POSTFIX, "validate_stack")?.compile()?;
    let error = exec.run_integer(&U32(vec![1, 10]), &[]).unwrap_err();
    let diag = error.downcast_ref::<IntegerDiagnostic>().unwrap();
    assert_eq!(diag.message, "stack underflow");
    assert_eq!(
        (diag.index, diag.source_byte, diag.value),
        (Some(1), None, None)
    );
    Ok(())
}

#[test]
fn trace_only_ancestors_of_the_returned_vector() -> anyhow::Result<()> {
    let src = format!(
        "kernel non_tab(x:u8[N])->u32[N]{{map i in 0..N{{select(x[i]==9,0,1)}}}}\n{}",
        POSTFIX.replace(
            "let code = cpu.run(encode, &tokens)?;",
            "let keep = cpu.run(non_tab, &tokens)?;
        let trimmed = cpu.compact(&tokens, &keep)?;
        let code = cpu.run(encode, &trimmed)?;
        let unrelated = cpu.compact(&src, &mask)?;"
        )
    );
    let exec = HostProgram::parse(&src, "main")?.compile()?;
    let err = exec
        .run_integer(&U8(b" 2 \t  +".to_vec()), &[])
        .unwrap_err();
    let diag = err.downcast_ref::<IntegerDiagnostic>().unwrap();
    assert_eq!((diag.index, diag.source_byte), (Some(1), Some(6)));
    assert_eq!(exec.run_integer(&U8(b"\t 2 ".to_vec()), &[])?, U32(vec![2]));
    Ok(())
}

#[test]
fn checked_offsets_for_external_backends() -> anyhow::Result<()> {
    let p = HostProgram::parse(POSTFIX, "main")?;
    let words = U32(vec![2, 3, 10]);
    let program = p.integer().unwrap();
    program.validate_result(&words, 5, Some(&[0, 2, 4]))?;
    for offsets in [
        None,
        Some(&[0, 2][..]),
        Some(&[0, 2, 5]),
        Some(&[0, 2, 2]),
        Some(&[1, 0, 2]),
    ] {
        assert!(program.validate_result(&words, 5, offsets).is_err());
    }
    let bad = U32(vec![2, 12, 10]);
    let err = program
        .validate_result(&bad, 5, Some(&[0, 3, 4]))
        .unwrap_err();
    assert_eq!(
        err.downcast_ref::<IntegerDiagnostic>().unwrap().source_byte,
        Some(3)
    );
    Ok(())
}
