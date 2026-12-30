//! Compare the Rust frontend with the saved and rebuilt Laminar compiler.
use laminar_core::lang::host::{HostProgram, WordLimits, WordProgram};

const COMPILER: &str = include_str!("../../../examples/host/bootstrap.lam");
const ENTRY: &str = "fn main(src:u8[N])->Result<u32[_]>{let mut out=Vec::new();";

fn seed(source: &str) -> anyhow::Result<WordProgram> {
    let host = HostProgram::parse(source, "main")?;
    Ok(host.integer().unwrap().bytecode().unwrap().clone())
}

fn rebuild() -> anyhow::Result<WordProgram> {
    let saved = WordProgram::decode(&seed(COMPILER)?.words()).map_err(anyhow::Error::msg)?;
    let rebuilt = saved
        .compile_host(COMPILER.as_bytes())
        .map_err(anyhow::Error::msg)?;
    assert_eq!(rebuilt, saved);
    Ok(rebuilt)
}

fn compare(source: &str) -> anyhow::Result<WordProgram> {
    let compiler = rebuild()?;
    let canonical = HostProgram::parse(source, "main")?.to_string();
    assert_eq!(
        HostProgram::parse(&canonical, "main")?.to_string(),
        canonical
    );
    let compile = |text: &str| -> anyhow::Result<WordProgram> {
        let code = compiler
            .compile_host(text.as_bytes())
            .map_err(anyhow::Error::msg)?;
        // Compare call targets, parameter metadata and source bytes too.
        assert_eq!(code, seed(text)?);
        Ok(code)
    };
    compile(&canonical)?;
    compile(source)
}

#[test]
fn recursive_forwarding_retains_pending_operands_and_writes_in_place() -> anyhow::Result<()> {
    let source = format!(
        "{ENTRY}
         let mut weights = Vec::new();
         weights.push(3)?;
         weights.push(10)?;
         let answer = 1000 + walk(&src, &weights, &mut out, 0);
         out.push(answer)?;
         Ok(out)
         }}
         fn walk(text:&[u8], values:&[u32], dst:&mut Vec<u32>, i:u32)->u32 {{
             if i == text.len() {{return dst.len();}}
             emit(&mut dst, text[i] * values[i % values.len()]);
             dst[i] = dst[i] + i;
             return 1 + walk(&text, &values, &mut dst, i + 1);
         }}
         fn emit(code:&mut Vec<u32>, word:u32)->u32 {{
             code.push(word)?;
             return 99;
         }}"
    );
    let program = compare(&source)?;
    assert_eq!(program.run(&[]).unwrap(), [1000]);
    assert_eq!(program.run(&[2, 4, 255]).unwrap(), [6, 41, 767, 1006]);
    Ok(())
}

#[test]
fn shared_aliases_and_short_reborrows_leave_the_owner_writable() -> anyhow::Result<()> {
    let source = format!(
        "{ENTRY}
         out.push(7)?;
         let n = extend(&mut out);
         out.push(n)?;
         Ok(out)
         }}
         fn extend(buffer:&mut Vec<u32>)->u32 {{
             let v = pair(&buffer, &buffer, first(&buffer));
             buffer.push(v)?;
             return first(&buffer) + buffer.len();
         }}
         fn pair(a:&[u32], b:&[u32], n:u32)->u32 {{return a[0] + b[0] + n;}}
         fn first(v:&[u32])->u32 {{return v[0];}}"
    );
    assert_eq!(compare(&source)?.run(&[]).unwrap(), [7, 21, 9]);
    Ok(())
}

#[test]
fn borrowed_memory_keeps_global_limits_and_original_failure_sites() -> anyhow::Result<()> {
    let source = format!(
        "{ENTRY}
         let mut other=Vec::new();
         other.push(5)?;
         fill(&src, &other, &mut out);
         Ok(out)
         }}
         fn fill(text:&[u8], keys:&[u32], dst:&mut Vec<u32>)->u32 {{
             dst.push(text[0])?;
             dst.push(keys[text[1]])?;
             dst[text[2]] = 20;
             return 0;
         }}"
    );
    let program = compare(&source)?;
    for (bytes, site) in [
        (&[][..], "text[0]"),
        (&[4, 1, 0], "keys[text"),
        (&[4, 0, 2], "dst[text"),
    ] {
        let err = program.run(bytes).unwrap_err();
        assert!(err.contains("out of bounds"), "{err}");
        assert!(
            err.ends_with(&format!("program byte {}", source.find(site).unwrap())),
            "{err}"
        );
    }
    let run = |words| program.run_with_limits(&[4, 0, 1], WordLimits { steps: 1000, words });
    let err = run(2).unwrap_err();
    assert!(err.contains("need at least 3"), "{err}");
    assert!(
        err.ends_with(&format!(
            "program byte {}",
            source.find("dst.push(keys").unwrap()
        )),
        "{err}"
    );
    assert_eq!(run(3).unwrap(), [4, 20]);
    Ok(())
}

fn reject(compiler: &WordProgram, source: &str) {
    assert!(
        HostProgram::parse(source, "main").is_err(),
        "seed accepted {source}"
    );
    let err = compiler.compile_host(source.as_bytes()).expect_err(source);
    assert!(
        err.contains("source byte") || err.contains("program byte"),
        "{source}: {err}"
    );
}

#[test]
fn exclusive_borrows_cannot_overlap_even_in_nested_arguments() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    let helpers = "
        fn read(words:&[u32])->u32{return words.len();}
        fn write(dst:&mut Vec<u32>, n:u32)->u32{return n;}
        fn shared(words:&[u32], n:u32)->u32{return n;}
        fn both(a:&mut Vec<u32>, b:&mut Vec<u32>)->u32{return 0;}
        fn copy(a:&[u32], b:&mut Vec<u32>)->u32{return 0;}";
    for body in [
        "both(&mut out, &mut out);",
        "copy(&out, &mut out);",
        "write(&mut out, out.len());",
        "write(&mut out, out[0]);",
        "write(&mut out, read(&out));",
        "write(&mut out, write(&mut out, 2));",
        "shared(&out, write(&mut out, 3));",
    ] {
        reject(&compiler, &format!("{ENTRY}{body}Ok(out)}}{helpers}"));
        let wrapper = format!("fn f(out:&mut Vec<u32>)->u32{{{body}return 0;}}");
        reject(
            &compiler,
            &format!("{ENTRY}f(&mut out);Ok(out)}}{helpers}{wrapper}"),
        );
    }
    Ok(())
}

#[test]
fn arguments_must_match_the_declared_storage_and_access() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    for (call, helper) in [
        ("f(&src);", "fn f(v:&[u32])->u32{return 0;}"),
        ("f(&out);", "fn f(v:&[u8])->u32{return 0;}"),
        ("f(&mut src);", "fn f(v:&mut Vec<u32>)->u32{return 0;}"),
        ("f(&out);", "fn f(v:&mut Vec<u32>)->u32{return 0;}"),
        ("f(&mut out);", "fn f(v:&[u32])->u32{return 0;}"),
        ("f(out);", "fn f(v:&[u32])->u32{return 0;}"),
        ("f(&out);", "fn f(n:u32)->u32{return n;}"),
        ("f(0);", "fn f(v:&[u32])->u32{return 0;}"),
        ("f(&out[0]);", "fn f(v:&[u32])->u32{return 0;}"),
        ("f(&out);", "fn f(v:&[u32])->u32{v[0]=1;return 0;}"),
        ("f(&out);", "fn f(v:&[u32])->u32{v.push(1)?;return 0;}"),
        ("f(&src);", "fn f(v:&[u8])->u32{v[0]=1;return 0;}"),
        ("f(&out);", "fn f(v:&[u32])->u32{return v;}"),
        (
            "f(&out);",
            "fn f(v:&[u32])->u32{return g(&mut v);} fn g(w:&mut Vec<u32>)->u32{return 0;}",
        ),
        ("f(&out);", "fn f(v:&[u32])->u32{return f(v);}"),
        ("f(&out);", "fn f(v:&[u32])->u32{let z=&v;return 0;}"),
        ("f(&out);", "fn f(v:&[u32])->u32{v=1;return 0;}"),
    ] {
        reject(&compiler, &format!("{ENTRY}{call}Ok(out)}}{helper}"));
    }
    Ok(())
}

#[test]
fn truncated_borrow_syntax_reports_the_source_position() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    let source = format!(
        "{ENTRY}f(&src,&mut out);Ok(out)}}fn f(v:&[u8], dst:&mut Vec<u32>)->u32{{dst.push(v[0])?;return 1;}}"
    );
    for end in ENTRY.len()..source.len() {
        let prefix = &source[..end];
        assert!(HostProgram::parse(prefix, "main").is_err(), "{prefix}");
        let err = compiler.run(prefix.as_bytes()).expect_err(prefix);
        assert!(err.contains("failed at source byte"), "{prefix}: {err}");
    }
    Ok(())
}

#[test]
fn late_borrow_errors_use_the_offending_token_instead_of_eof() {
    let source = format!(
        "{ENTRY}\n    append(&mut out, /* π */ out.len());\nOk(out)}}\n\
         fn append(dst:&mut Vec<u32>, x:u32)->u32{{dst.push(x)?;return 0;}}"
    );
    let error = HostProgram::parse(&source, "main").err().unwrap();
    let offset = source.find("out.len()").unwrap();
    let column = source[..offset]
        .rsplit_once('\n')
        .unwrap()
        .1
        .chars()
        .count()
        + 1;
    assert_eq!((error.span.line, error.span.col), (2, column));
    assert!(error.message.contains(&format!("program byte {offset}")));
}
