//! Compare the saved concrete kernel parser with Rust for inline backend implementations.

use std::{cell::Cell, fmt::Write as _};

use laminar_core::lang::{
    lexer::{TokenKind, tokenize},
    parser::{
        Frontend, KernelRequest, parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(parser: &WordExecutable, members: &str, valid: bool) {
    let src = format!(
        "kernel sample() {{\n schedule {{ threads: 64, tile: (1, 1, 64), }}\n /* π */ intrinsic {members}\n}}"
    );
    let file = Some("intrinsics.lam");
    let expected = parse_module_unresolved(&src, file);
    assert_eq!(expected.is_ok(), valid, "{src}: {expected:?}");
    let seen = Cell::new(false);
    let actual = parse_module_unresolved_with_frontend(
        &src,
        file,
        Frontend {
            kernels: Some(&|tokens, request| {
                if matches!(&tokens[0].kind, TokenKind::Ident(s) if s == "intrinsic") {
                    assert_eq!(request, KernelRequest::Member);
                    seen.set(true);
                }
                parser.parse_kernel(tokens, request)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert!(seen.get(), "{src}");
    assert_eq!(actual, expected, "{src}");
    // SourceLoc deliberately ignores file names and line numbers in equality.
    if let (Ok(a), Ok(b)) = (actual, expected) {
        assert_eq!(
            serde_json::to_value(a.kernels).unwrap(),
            serde_json::to_value(b.kernels).unwrap(),
            "{src}"
        );
    }
}

#[test]
fn intrinsic_targets_keep_options_defaults_and_source_lines() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r##"
        cuda(arch="sm120", min_sm=120, pdl=manual, includes=["a","b",],) {
            helper
              r#"void f() {}"#;
            body "f();";
        }
        intrinsic metal() {
            body
              r#"// π
              return;"#;
            helper "void g() {}";
        }
        intrinsic vulkan(extensions=["GL_FOO"]) { helper ""; body "return;"; }
        intrinsic cpu(includes=[], target="avx2") { body "return;"; }
    "##,
        true,
    );
    for s in [
        r#"cuda { body ""; }"#,
        r#"cuda(pdl=off) { body ""; }"#,
        r#"cuda(pdl=true, min_sm=4294967295) { body ""; }"#,
        r#"cuda(pdl=false) { body ""; }"#,
        r#"cuda(pdl=auto) { body ""; }"#,
        r#"vulkan(ext=["a","b",], arch="custom") { body ""; }"#,
        r#"metal(arch="m5") { helper ""; body ""; }"#,
    ] {
        compare(&parser, s, true);
    }
    for n in [1, 5, 12, 29, 64] {
        let headers = r#""h","#.repeat(n);
        compare(
            &parser,
            &format!(r#"cpu(includes=[{headers}]) {{ body ""; }}"#),
            true,
        );
    }
    Ok(())
}

#[test]
fn intrinsic_diagnostics_preserve_value_and_duplicate_error_order() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for s in [
        "",
        "cuda (",
        "gpu {",
        "cpu (12",
        "cpu (min_sm",
        "cpu (min_sm = 1)",
        "cuda(arch=[])",
        "cuda(min_sm=false)",
        "cuda(pdl=1)",
        "cuda(pdl=bad)",
        "cuda(includes=1)",
        "cuda(includes=[]",
        "cuda(includes=[1])",
        r#"cpu(includes=["ok" ?])"#,
        r#"vulkan(ext=["ok", 1])"#,
        "cpu(target=2)",
        "metal(arch = \"a\" ?",
        "metal() ?",
        "metal { ?",
        "cuda { bad",
        "cuda { helper 1",
        "cuda { body 1",
        r#"cpu { body "x" }"#,
        r#"cuda { helper "x"; }"#,
        r#"cuda { body "x"; body "y" }"#,
        r#"cuda { body "x"; body "y"; ?"#,
        r#"cuda { helper "x"; helper "y"; }"#,
        "cuda(min_sm=4294967296, ?)",
        "cuda(min_sm=1,min_sm=4294967296, ?)",
        "cuda(min_sm=1,min_sm=2,pdl=bad)",
        "cuda(pdl=off,pdl=bad)",
        "cuda(pdl=off,pdl=manual, ?)",
        "vulkan(ext=[],extensions=[1])",
        "vulkan(ext=[],extensions=[], ?)",
        "cuda(includes=[],includes=[]){ }",
        r#"cpu(target="x",target="y") ?"#,
        r#"metal(arch="a", arch="b",?"#,
        r#"cpu {body "";} intrinsic metal(arch="cpu"){body "";}"#,
    ] {
        compare(&parser, s, false);
    }
    Ok(())
}

#[test]
fn malformed_intrinsic_events_are_rejected() -> anyhow::Result<()> {
    let cpu = r#"intrinsic cpu {body "x";}"#;
    let cases: &[(&str, &[u32])] = &[
        (cpu, &[11, 7, 0, 0, 155, 0, 157, 1, 84, 2, 165, 3]), // missing close
        (cpu, &[11, 7, 0, 0, 155, 0, 157, 1, 84, 2, 165, 4, 85, 6]),
        (cpu, &[11, 7, 0, 0, 155, 0, 157, 1, 84, 2, 164, 3, 85, 6]), // helper for body
        (cpu, &[11, 7, 0, 0, 155, 0, 157, 1, 84, 2, 85, 6]),
        (
            cpu,
            &[11, 7, 0, 0, 155, 0, 157, 1, 84, 2, 165, 3, 85, 6, 85, 6],
        ),
        (
            cpu,
            &[11, 7, 0, 0, 155, 0, 157, 1, 84, 2, 165, 3, 85, u32::MAX],
        ),
        (cpu, &[11, 7, 111, 1, 155, 0, 157, 1, 84, 2, 165, 3, 85, 6]), // contradictory missing body
        (cpu, &[11, 1, 97, 1, 155, 0]),                                // known backend
        (
            "intrinsic cpu {}",
            &[11, 4, 111, 2, 155, 0, 157, 1, 84, 2, 85, 3],
        ), // incorrect backend offset
        ("intrinsic cpu(foo=?", &[11, 5, 99, 4, 155, 0, 157, 1]),      // incorrect option offset
        ("intrinsic cpu(arch=?", &[11, 5, 99, 3, 155, 0, 157, 1]),     // known option
        (
            "intrinsic cpu(pdl=auto)",
            &[11, 7, 69, 7, 155, 0, 157, 1, 160, 3],
        ), // wrong backend
        (
            "intrinsic cpu(includes=[])",
            &[11, 8, 69, 8, 155, 0, 157, 1, 161, 3, 138, 6],
        ), // bad list end
    ];
    for &(input, reply) in cases {
        let mut source = String::from("fn main(src:u8[N])->Result<u32[_]>{let mut out=Vec::new();");
        for word in reply {
            write!(source, "out.push({word})?;")?;
        }
        source.push_str("Ok(out)}");
        let error = compile(&source)?
            .parse_kernel(&tokenize(input)?, KernelRequest::Member)
            .unwrap_err();
        assert!(
            error.message.starts_with("invalid Laminar parser reply"),
            "{input} {reply:?} {error}"
        );
    }
    Ok(())
}
