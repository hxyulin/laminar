//! The saved compiler must preserve CPU operands, ownership and source bytes.
use laminar_core::lang::host::{HostProgram, WordLimits, WordOp, WordProgram};

const COMPILER: &str = include_str!("../../../examples/host/bootstrap.lam");
const VOCABULARY: &str = include_str!("../../../examples/host/vocabulary.lam");
const ENTRY: &str = "fn main(src:u8[N])->Result<u32[_]>{let mut out=Vec::new();";

fn seed(source: &str) -> anyhow::Result<WordProgram> {
    let host = HostProgram::parse(source, "main")?;
    Ok(host.integer().unwrap().bytecode().unwrap().clone())
}

fn rebuild() -> anyhow::Result<WordProgram> {
    let first = seed(COMPILER)?;
    let rebuilt = first
        .compile_host(COMPILER.as_bytes())
        .map_err(anyhow::Error::msg)?;
    assert!(first == rebuilt, "compiler changed on rebuild");
    Ok(rebuilt)
}

fn compare(compiler: &WordProgram, source: &str) -> anyhow::Result<WordProgram> {
    let formatted = HostProgram::parse(source, "main")?.to_string();
    assert_eq!(
        HostProgram::parse(&formatted, "main")?.to_string(),
        formatted
    );
    let compile = |text: &str| -> anyhow::Result<WordProgram> {
        let program = compiler
            .compile_host(text.as_bytes())
            .map_err(anyhow::Error::msg)?;
        assert_eq!(program.words(), seed(text)?.words(), "{text}");
        Ok(program)
    };
    compile(&formatted)?;
    compile(source)
}

fn reject(compiler: &WordProgram, source: &str) {
    assert!(
        HostProgram::parse(source, "main").is_err(),
        "seed accepted {source}"
    );
    let error = compiler.run(source.as_bytes()).expect_err(source);
    assert!(error.contains("failed at source byte"), "{source}: {error}");
}

#[test]
fn push_str_emits_utf8_at_the_receiver_and_round_trips() -> anyhow::Result<()> {
    let source = r#"fn main(src:u8[N])->Result<u32[_]>{
        let mut out=Vec::new();
        let push_str=0;
        out.push_str("π\n\r\t\0\"\\// /* */")?;
        append(&mut out,push_str);
        Ok(out)
    }
    fn append(dst:&mut Vec<u32>,skip:u32)->u32{
        if skip {return 0;}
        dst.push_str("")?;
        dst.push_str("💡")?;
        return dst.len();
    }"#;
    let program = compare(&rebuild()?, source)?;
    let prefix = "π\n\r\t\0\"\\// /* */";
    let expected: Vec<u32> = format!("{prefix}💡").bytes().map(u32::from).collect();
    assert_eq!(program.run(&[]).unwrap(), expected);
    let formatted = HostProgram::parse(source, "main")?.to_string();
    assert_eq!(seed(&formatted)?.run(&[]).unwrap(), expected);
    let code = program.instructions();
    for (receiver, text, push, slot) in [
        ("out.push_str", prefix, WordOp::Push, 1),
        ("dst.push_str(\"💡", "💡", WordOp::RefPush, 0),
    ] {
        let byte = source.find(receiver).unwrap() as u32;
        let start = code.iter().position(|i| i.byte == byte).unwrap();
        for (i, value) in text.bytes().enumerate() {
            let constant = code[start + i * 2];
            let append = code[start + i * 2 + 1];
            assert_eq!(
                (constant.op, constant.arg, constant.byte),
                (WordOp::Constant, u32::from(value), byte)
            );
            assert_eq!((append.op, append.arg, append.byte), (push, slot, byte));
        }
        let words = if slot == 1 { 1 } else { prefix.len() as u32 };
        let err = program
            .run_with_limits(&[], WordLimits { words, steps: 1000 })
            .unwrap_err();
        assert!(err.ends_with(&format!("program byte {byte}")), "{err}");
    }
    let empty = source.find("dst.push_str(\"\"").unwrap() as u32;
    assert!(code.iter().all(|i| i.byte != empty));
    Ok(())
}

#[test]
fn push_str_requires_a_quoted_literal_and_mutable_words() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    for body in [
        r#"src.push_str("bad")?;"#,
        "out.push_str(1)?;",
        r#"out.push_str("bad");"#,
        r#"out.push_str("a","b")?;"#,
        r#"out.push_str("\b")?;"#,
        r#"out.push_str(r"bad")?;"#,
        r##"out.push_str(r#"bad"#)?;"##,
        r#"out.push_str("unterminated"#,
        r#"out.push_str("truncated\"#,
    ] {
        reject(&compiler, &format!("{ENTRY}{body}Ok(out)}}"));
    }
    reject(
        &compiler,
        &format!(
            r#"struct Row{{x:u32}}{ENTRY}let mut rows=Vec::<Row>::new();rows.push_str("")?;Ok(out)}}"#
        ),
    );
    for ty in ["&[u32]", "&[u8]"] {
        reject(
            &compiler,
            &format!(r#"{ENTRY}Ok(out)}}fn f(dst:{ty})->u32{{dst.push_str("x")?;return 0;}}"#),
        );
    }
    Ok(())
}

#[test]
fn explicit_cpu_calls_read_inputs_before_replacing_either_vector() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    let vocabulary = compare(&compiler, VOCABULARY)?;
    assert_eq!(vocabulary.run(b"banana").unwrap(), [97, 98, 110]);
    assert_eq!(vocabulary.run(b"").unwrap(), Vec::<u32>::new());

    let source = format!(
        "{ENTRY}
         let mut values=Vec::new();
         let mut i=0;
         let workers=Cpu::new()?;
         while i<src.len() {{
             values.push(i+1)?;
             out.push(src[i])?;
             i=i+1;
         }}
         out=workers.scatter(&values,&out)?;
         Ok(out)}}"
    );
    for (call, input, expected, bad) in [
        ("scatter(&values,&out)", [2, 0, 1], [2, 3, 1], [0, 0, 2]),
        (
            "segmented_inclusive_scan(&values,&out)",
            [0, 0, 1],
            [1, 3, 3],
            [0, 2, 0],
        ),
        (
            "segmented_exclusive_scan(&values,&out)",
            [0, 0, 1],
            [0, 1, 0],
            [0, 2, 0],
        ),
        ("histogram(&out,3)", [2, 0, 2], [1, 0, 2], [1, 3, 0]),
    ] {
        let text = source.replace("scatter(&values,&out)", call);
        let program = compare(&compiler, &text)?;
        let error = program.run(&bad).unwrap_err();
        assert_eq!(error, seed(&text)?.run(&bad).unwrap_err());
        assert!(
            error.ends_with(&format!("program byte {}", text.find(call).unwrap())),
            "{error}"
        );
        let limits = WordLimits {
            words: 6,
            steps: 1000,
        };
        assert_eq!(program.run_with_limits(&input, limits).unwrap(), expected);
    }
    Ok(())
}

#[test]
fn cpu_calls_require_the_declared_executor_and_typed_arguments() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    let cpu = "let worker=Cpu::new()?;";
    let call = "out=worker.unique(&out)?;";
    for body in [
        call,
        "let out=Cpu::new()?;",
        "let worker=Cpu::new();",
        "let worker=Cpu::new(0)?;",
        "let worker=Cpu::new()?;let other=Cpu::new()?;",
        "let worker=Cpu::new()?;let worker=0;",
        "let worker=Cpu::new()?;if 1{let worker=0;out=worker.unique(&out)?;}",
    ] {
        reject(&compiler, &format!("{ENTRY}{body}Ok(out)}}"));
    }
    for body in [
        "out=other.unique(&out)?;",
        "out=worker.unique(&src)?;",
        "out=worker.unique(out)?;",
        "out=worker.unique(&out,&out)?;",
        "out=worker.radix_sora(&out)?;",
        "out=worker.segmented_exclusive_scab(&out,&out)?;",
        "out=worker.histogram(&out,out.len())?;",
        "out=worker.scatter(&out,0)?;",
        "out=worker.scatter(&out)?;",
        "out=worker.unique(&out);",
        "if 1{let out=0;out=worker.unique(&out)?;}",
        "if 1{let other=0;out=worker.unique(&other)?;}",
    ] {
        reject(&compiler, &format!("{ENTRY}{cpu}{body}Ok(out)}}"));
    }
    let source = format!("{ENTRY}{cpu}{call}Ok(out)}}");
    for end in ENTRY.len()..source.len() {
        reject(&compiler, &source[..end]);
    }
    let records = format!("struct Item{{word:u32}}{ENTRY}let mut rows=Vec::<Item>::new();{cpu}");
    for body in ["out=worker.unique(&rows)?;", "rows=worker.unique(&out)?;"] {
        reject(&compiler, &format!("{records}{body}Ok(out)}}"));
    }
    Ok(())
}

#[test]
fn pop_and_truncate_release_live_words_through_mutable_parameters() -> anyhow::Result<()> {
    let source = format!(
        "{ENTRY}
         out.push(1)?;out.push(2)?;out.push(3)?;
         let answer=10+shrink(&mut out);
         out.push(answer)?;
         out.push(out.pop()?+1)?;
         out.truncate(out.len())?;
         out.push(8)?;
         Ok(out)}}
         fn shrink(dst:&mut Vec<u32>)->u32{{
             let last=dst.pop()?;
             dst.truncate(dst.len()-1)?;
             return last+dst.len();
         }}"
    );
    let program = compare(&rebuild()?, &source)?;
    let run = |words| program.run_with_limits(&[], WordLimits { words, steps: 1000 });
    assert!(run(2).unwrap_err().contains("need at least 3"));
    assert_eq!(run(3).unwrap(), [1, 15, 8]);
    Ok(())
}

#[test]
fn record_truncation_counts_elements_and_releases_whole_records() -> anyhow::Result<()> {
    let source = "struct Pair{a:u32,b:u32}
        fn main(src:u8[N])->Result<u32[_]>{
            let mut rows=Vec::<Pair>::new();
            rows.push(Pair{a:1,b:2})?;
            rows.push(Pair{a:3,b:4})?;
            rows.truncate(src[0])?;
            rows.push(Pair{a:rows.len(),b:5})?;
            Ok(rows.into_words())
        }";
    let compiler = rebuild()?;
    let program = compare(&compiler, source)?;
    let run = |n| {
        program.run_with_limits(
            &[n],
            WordLimits {
                words: 4,
                steps: 1000,
            },
        )
    };
    assert_eq!(run(0).unwrap(), [0, 5]);
    assert_eq!(run(1).unwrap(), [1, 2, 1, 5]);
    assert!(run(2).unwrap_err().contains("need at least 6"));
    assert_eq!(
        run(3).unwrap_err(),
        format!(
            "truncate length 3 exceeds vector length 2 at program byte {}",
            source.find("rows.truncate").unwrap()
        )
    );
    reject(&compiler, &source.replace("src[0]", "rows.pop()?"));
    Ok(())
}

#[test]
fn pop_and_truncate_fail_at_the_receiver_byte() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    for (operation, message) in [
        ("let n=out.pop()?;", "cannot pop from empty vector"),
        (
            "out.truncate(1)?;",
            "truncate length 1 exceeds vector length 0",
        ),
    ] {
        for source in [
            format!("{ENTRY}{operation}Ok(out)}}"),
            format!(
                "{ENTRY}f(&mut out);Ok(out)}}fn f(out:&mut Vec<u32>)->u32{{{operation}return 0;}}"
            ),
        ] {
            let program = compare(&compiler, &source)?;
            let byte = source.find("out.").unwrap();
            assert_eq!(
                program.run(&[]).unwrap_err(),
                format!("{message} at program byte {byte}")
            );
        }
    }
    Ok(())
}

#[test]
fn pop_requires_exclusive_access_even_in_nested_call_arguments() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    let helpers = "fn shared(a:&[u32],b:u32)->u32{return b;}
                   fn exclusive(a:&mut Vec<u32>,b:u32)->u32{return b;}";
    reject(&compiler, &format!("{ENTRY}let n=src.pop()?;Ok(out)}}"));
    for body in [
        "shared(&out,1+out.pop()?);",
        "exclusive(&mut out,out.pop()?);",
        "out.truncate(0);",
        "out.truncate()?;",
        "let x=out.pop();",
        "let x=out.pop(0)?;",
    ] {
        reject(&compiler, &format!("{ENTRY}{body}Ok(out)}}{helpers}"));
        reject(
            &compiler,
            &format!(
                "{ENTRY}f(&mut out);Ok(out)}}{helpers}fn f(out:&mut Vec<u32>)->u32{{{body}return 0;}}"
            ),
        );
    }
    for body in ["out.truncate(0)?;", "let x=out.pop()?;"] {
        reject(
            &compiler,
            &format!("{ENTRY}f(&out);Ok(out)}}fn f(out:&[u32])->u32{{{body}return 0;}}"),
        );
    }
    Ok(())
}
