//! Compare complete streams and diagnostics with the independent Rust lexer.
use std::{fmt::Write as _, fs, path::Path};

use anyhow::Context as _;
use laminar_core::lang::{ParseError, Span, host::HostProgram, lexer};
use laminar_runtime::host::WordExecutable;

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

fn compile(source: &str) -> anyhow::Result<WordExecutable> {
    let program = HostProgram::parse(source, "main")?;
    WordExecutable::compile(program.integer().unwrap().bytecode().unwrap())
}

fn lexer() -> anyhow::Result<WordExecutable> {
    compile(include_str!("../../../host/compiler/lexer.lam"))
}

// Compare one token at a time to keep failures readable on large kernels.
fn compare_tree(runtime: &WordExecutable, dir: &Path) -> anyhow::Result<usize> {
    let mut count = 0;
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            count += compare_tree(runtime, &path)?;
        } else if path.extension().is_some_and(|ext| ext == "lam") {
            let source = fs::read_to_string(&path)?;
            let expected = lexer::tokenize(&source).with_context(|| path.display().to_string())?;
            let actual = runtime
                .tokenize(&source)
                .with_context(|| path.display().to_string())?;
            assert_eq!(actual.len(), expected.len(), "{}", path.display());
            for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(a, b, "{} token {i}", path.display());
            }
            count += 1;
        }
    }
    Ok(count)
}

#[test]
fn standard_library_and_compiler_match_rust() -> anyhow::Result<()> {
    let runtime = lexer()?;
    for dir in ["stdlib", "host/compiler", "host/stdlib", "examples/host"] {
        assert!(
            compare_tree(&runtime, &Path::new(ROOT).join(dir))? > 0,
            "{dir}"
        );
    }
    Ok(())
}

#[test]
fn literal_boundaries_comments_and_diagnostics_match_rust() -> anyhow::Result<()> {
    let runtime = lexer()?;
    for source in [
        "",
        "_ _0 i32 x9 R r raw r_12",
        "# [ ] ( ) { } , : ; = + - * / % . ! == != < <= > >= && || & | ^ -> => ?",
        "===!===><<==>>=&&&|||--->>>>..??",
        "a/**/b/* /* /* */ */*/c// / ✳\r\nd//end",
        "/*\n😃 /* */\r 界 */x",
        // All non-ASCII Unicode White_Space scalars, plus ASCII controls.
        "a\u{9}\u{a}\u{b}\u{c}\u{d} b\u{85}\u{a0}\u{1680}c\u{2000}\u{2001}\u{2002}\u{2003}\u{2004}\u{2005}\u{2006}\u{2007}\u{2008}\u{2009}\u{200a}d\u{2028}\u{2029}\u{202f}\u{205f}\u{3000}e",
        r#""" "\n\r\t\0\\\"" "α😃"next"#,
        r#####"r"" r"\n" r#""# r##"name"#\t"## r###"a"##b"####"#####,
        "\"a\n😃\"b r#\"α\r\n文\"#here",
        "0 1__2 4_294_967_295 4294967296 18446744073709551614 18_446_744_073_709_551_615_",
        "1. .2 3..4 5._6 7_.8__9e+__1 1E-00_02 0e__0 1__E_2 12abc 1.0E309 1e-400",
        "18446744073709551616.0 18446744073709551616e2 1.7976931348623157e308 5e-324",
        "00_18446744073709551616",
        "42 18_446_744_073_709_551_619_",
        "1234567890123456789012345678901234567890",
        "1e",
        "1.0E+",
        "1e-___",
        "1e__x",
        "/**",
        "a\n /* outer /* nested */",
        "r#",
        "r##x",
        "r##\"end\"#",
        "r\"",
        "\"",
        "\"\\",
        "\"bad\\q\"",
        "\"😃\\界\"",
        "\"x\\\n",
        "\n! @",
        "x\0",
        "\u{200b}",
        "a\u{feff}",
        "_é",
        "😀",
        "a\n\n\t界",
    ] {
        assert_eq!(
            runtime.tokenize(source),
            lexer::tokenize(source),
            "{source:?}"
        );
    }
    // Exercise premature EOF at every character boundary.
    let fixture = "/*😃/* a */ */\nlet _n=1_2.3e-42;r##\"a\"#文\"##\"\\n\\\"\"//x";
    for (offset, _) in fixture.char_indices() {
        let source = &fixture[..offset];
        assert_eq!(
            runtime.tokenize(source),
            lexer::tokenize(source),
            "{source:?}"
        );
    }
    // Probe punctuation boundaries and every possible ASCII escape after
    // a multibyte scalar and a newline.
    for ch in '\0'..='\x7f' {
        for source in [format!("a{ch}=>2"), format!("\"α\n文\\{ch}\"")] {
            assert_eq!(
                runtime.tokenize(&source),
                lexer::tokenize(&source),
                "{source:?}"
            );
        }
    }
    Ok(())
}

fn stub(reply: &[u32]) -> anyhow::Result<WordExecutable> {
    let mut source = String::from("fn main(src:u8[N])->Result<u32[_]>{let mut out=Vec::new();");
    for word in reply {
        write!(source, "out.push({word})?;")?;
    }
    source.push_str("Ok(out)}");
    compile(&source)
}

#[test]
fn lexer_errors_and_execution_failures_are_terminal() -> anyhow::Result<()> {
    // A valid program in the Rust lexer must still report the Laminar error.
    let runtime = stub(&[1, 2, 2, 195, 169])?;
    assert_eq!(
        runtime.tokenize("a\nb"),
        Err(ParseError::new(Span { line: 2, col: 2 }, "é"))
    );
    let runtime = compile(
        "fn main(src:u8[N])->Result<u32[_]>{let mut out=Vec::new(); ensure(src.len()==0,7)?; Ok(out)}",
    )?;
    assert!(
        runtime
            .tokenize("x")
            .unwrap_err()
            .message
            .contains("running Laminar lexer: check 7 failed")
    );
    Ok(())
}

#[test]
fn malformed_replies_never_reach_the_parser() -> anyhow::Result<()> {
    let invalid: &[(&str, &[u32])] = &[
        ("", &[]),
        ("", &[2]),
        ("", &[0]),
        ("", &[1, 1]),
        ("", &[1, 1, 1]),
        ("", &[1, 0, 1, 97]),
        ("", &[1, 1, 0, 97]),
        ("", &[1, 2, 1, 97]),
        ("é", &[1, 1, 3, 97]),
        ("", &[1, 1, 1, 256]),
        ("", &[1, 1, 1, 255]),
        ("", &[0, 0, 1, 1, 0, 0]),
        ("", &[0, 0, 1, 1, 0, 0, 1, 42]),
        ("", &[0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0]),
        ("x", &[0, 0, 1, 1, 0, 0, 0]),
        ("x", &[0, 1, 1, 1, 0, 1, 0]),
        ("x", &[0, 1, 1, 1, 0, 1, u32::MAX]),
        (
            "x",
            &[0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 2, 1, 1, 0],
        ),
    ];
    for &(source, reply) in invalid {
        let err = stub(reply)?.tokenize(source).unwrap_err();
        assert!(
            err.message.starts_with("invalid Laminar lexer reply"),
            "{reply:?}: {err}"
        );
    }
    Ok(())
}

#[test]
fn malformed_tokens_with_valid_eof_are_rejected() -> anyhow::Result<()> {
    let cases: &[(&str, &[u32])] = &[
        ("x", &[37, 1, 1, 0, 1, 0]),
        ("x", &[1, 1, 1, 0, 1, 1, 0]),
        ("x", &[1, 1, 1, 0, 0, 0]),
        ("x", &[1, 1, 2, 0, 1, 0]),
        ("x", &[1, 0, 1, 0, 1, 0]),
        ("x", &[1, 1, 1, 1, 0, 0]),
        ("x", &[1, 1, 1, 0, 2, 0]),
        ("é", &[1, 1, 1, 0, 1, 0]),
        ("1", &[1, 1, 1, 0, 1, 0]),
        ("#", &[6, 1, 1, 0, 1, 0]),
        ("#", &[5, 1, 1, 0, 1, 1, 0]),
        ("1", &[2, 1, 1, 0, 1, 1, 1]),
        ("1", &[2, 1, 1, 0, 1, 2, 0, 1]),
        ("1.0", &[3, 1, 1, 0, 3, 3, 78, 97, 78]),
        ("1e", &[3, 1, 1, 0, 2, 2, 49, 101]),
        ("1.", &[3, 1, 1, 0, 2, 2, 49, 46]),
        ("1.0", &[3, 1, 1, 0, 3, 3, 49, 46, 49]),
        ("\"x\"", &[4, 1, 1, 0, 3, 1, 255]),
        ("\"x\"", &[4, 1, 1, 0, 3, 1, 256]),
        ("\"x\"", &[4, 1, 1, 0, 3, 1, 121]),
        ("r\"\"\"", &[4, 1, 1, 0, 4, 1, 34]),
    ];
    for &(source, record) in cases {
        let len = u32::try_from(source.len())?;
        let col = u32::try_from(source.chars().count())? + 1;
        let reply = [&[0][..], record, &[0, 1, col, len, len, 0]].concat();
        let err = stub(&reply)?.tokenize(source).unwrap_err();
        assert!(
            err.message.starts_with("invalid Laminar lexer reply"),
            "{reply:?}: {err}"
        );
    }
    Ok(())
}
