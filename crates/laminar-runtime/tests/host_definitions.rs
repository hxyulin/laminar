//! Compare the version 7 grammar to the independent Rust definition parser.
use laminar_core::lang::{
    lexer::tokenize,
    parser::{Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend},
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(parser: &WordExecutable, source: &str, valid: bool) {
    let reference = parse_module_unresolved(source, None);
    assert_eq!(reference.is_ok(), valid, "{source}: {reference:?}");
    let actual = parse_module_unresolved_with_frontend(
        source,
        None,
        Frontend {
            definitions: Some(&|input, request| parser.parse_definition(input, request)),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, reference, "{source}");
}

#[test]
fn function_types_and_body_spans_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for source in [
        r#"/* λ */ #[doc("first")] fn first(x: f32) -> f32 {
            if true { /* } */ "}" } else { x }
        } fn second() {}"#,
        r#"#[doc("")] #[doc("🚀")] comptime fn id(x: ident) -> ident { x }"#,
        "fn f(x: &f32, y: &mut u32, a: bool, b: dtype, c: str,) {}",
        "uniform fn f(x: global<f32>, y: &mut shared<u32>, z: local<u8>, c: constant<f32>) { sync(); }",
        "uniform fn fill(a: &mut Frag<f32, (2usize + 2) * 2, 32u / 4>, b: frag<f16, 16, 8>) {}",
        "comptime fn f(x: u32) -> u32 { x * 2 } codec C { storage: u32, group_size: f(4) }",
    ] {
        compare(&parser, source, true);
    }
    Ok(())
}

#[test]
fn codec_methods_and_constant_boundaries_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for source in [
        "codec Empty {storage: u32}",
        r#"#[doc("测试")] codec C { storage: u8; companions: (meta scale: f32, weight bias: f16,)
           #[doc("method")] fn id(x: f32) -> f32 { x }
           uniform fn wait() { sync(); }
           comptime fn factor() -> u32 { 3 }
        }
        codec D { group_size: C::factor() * 4 elems_per_word: C::group_size storage: i32 }"#,
        "codec C { group_size: 0x10, storage: u32, elems_per_word: (1u32 << 4) / 2i32 }",
        "codec C { group_size: if true { 4 } else { 8 }, storage: u32 }",
        "codec C { storage: u32 companions: () group_size: 16 fn nested() { { } } }",
        "codec C { group_size: 1u64 + 7 storage: f16 elems_per_word: 2 }",
        "codec C { storage: u32, elems_per_word: 2, #[doc(\"x\")] uniform fn wait() {sync();} }",
    ] {
        compare(&parser, source, true);
    }
    Ok(())
}

#[test]
fn definition_errors_preserve_priority_and_source_spans() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for source in [
        "#[entry(\"x\")] fn f() {}",
        "#[doc(\"a\")] #[doc(\"b\")] codec C {}",
        "fn f(x: u32, x ?",
        "fn f(x: mut u32",
        "fn f(x: &mut nonsense)",
        "fn f(x: shared<bad",
        "fn f(x: frag<bad",
        "fn f(x: frag<f32, 256, ?",
        "fn f(a: Frag<u32, 1, 4 / 0>",
        "fn f(a: Frag<u32, 1i32, 2>) {}",
        "fn f(a: Frag<u32, 1, 0x2>) {}",
        "fn f(a: Frag<u32, 1, ",
        "fn f() -> bogus {",
        "fn f() { sync(); }",
        "fn f() { sync();",
        "comptime fn f()",
        "comptime fn f() -> {",
        "comptime fn f(x: &mut u32, ?",
        "comptime fn f(x: global<u8>)",
        "codec C {}",
        "codec C { storage: u32, storage: ?",
        "codec C { storage: bad, ?",
        "codec C { group_size: 0, ?",
        "codec C { elems_per_word: 4294967296, ?",
        "codec C { group_size: 1usize, storage: u32 }",
        "codec C { group_size: missing(1) storage: u32 }",
        "codec C { group_size: ",
        "codec C { bogus: ?",
        "codec C { companions: (unknown x: u32) }",
        "codec C { companions: (meta s: f32, meta s ?",
        "codec C { companions: (meta s: unknown, ?",
        "codec C { storage: f32, fn f() {} fn f() {}",
        "codec C { storage: f32, fn f() { sync(); } ?",
        "codec C { storage: f32, #[doc(\"a\")]",
        "codec C { storage: f32, #[entry(\"x\")] fn foo() {} }",
        "codec C { storage: f32, fn f() {",
        "codec C { storage: f32, fn f() {}",
    ] {
        compare(&parser, &format!("/* λ */\n{source}"), false);
    }
    Ok(())
}
