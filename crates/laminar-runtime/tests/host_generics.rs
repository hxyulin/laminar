//! Saved generic declarations and compile-time expansion fragments versus Rust.
use std::cell::Cell;

use laminar_core::lang::{
    lexer::tokenize,
    parser::{
        Frontend, GenericRequest, parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(parser: &WordExecutable, source: &str, valid: bool) -> [bool; 4] {
    let reference = parse_module_unresolved(source, Some("case.lam"));
    assert_eq!(reference.is_ok(), valid, "{source}: {reference:?}");
    let seen = [const { Cell::new(false) }; 4];
    let actual = parse_module_unresolved_with_frontend(
        source,
        Some("case.lam"),
        Frontend {
            generics: Some(&|input, request| {
                seen[match request {
                    GenericRequest::Template => 0,
                    GenericRequest::Export => 1,
                    GenericRequest::Expression => 2,
                    GenericRequest::Loop => 3,
                }]
                .set(true);
                parser.parse_generic(input, request)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, reference, "{source}");
    // AST equality deliberately ignores some line and column metadata.
    if let (Ok(a), Ok(b)) = (actual, reference) {
        assert_eq!(
            serde_json::to_value((&a.kernel_templates, &a.exports, &a.symbol_provenance)).unwrap(),
            serde_json::to_value((&b.kernel_templates, &b.exports, &b.symbol_provenance)).unwrap(),
            "{source}"
        );
    }
    let used = seen.map(Cell::into_inner);
    assert!(used[0] || used[1], "generic grammar bypassed: {source}");
    used
}

#[test]
fn template_kinds_and_postfix_expressions_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for source in [
        r#"/* π */ #[doc("outer {K}")] #[occupancy(min_blocks = 2)]
            kernel k<T: dtype, W: Codec, N: dim = 4, comptime K: u32 = 2u + 3i64 * 4,
                comptime P: bool = true || false && !false, comptime S: str = "α",
                comptime F: ident = ident("my_{K}"), comptime A: i64 = --2i32,>
                (comptime if P { act x: T, } out y: T) { { "}" } }"#,
        "kernel k<comptime F: fn(f32, &mut u32,) -> bool = f, comptime G: uniform fn(&mut shared<u32>, frag<f16, 2usize * 4, 8>)> {}",
        "kernel k<comptime K: u32 = if x > 2 { X::call(f(1, 2,), 0) } else if !P { 3 } else { Y::count }> {}",
        "kernel k<comptime K: i64 = -(-1) % 2 / 3 - value> {}",
        "kernel k<comptime K: bool = (K > 1) && K <= 3 || K >= 4 && K != 5 || K == 6 && K < 8> {}",
        r#"kernel k<comptime X: ident = ident(comptime(("name"))), comptime Y: u32 = C::f((g()), -(h(1 + 2)), z::value)> {}"#,
        "comptime if false { export k<if ok { 1 } else { 2 }, true,> as ident(\"name\"); } else if false { export empty<>; } else {}",
        "for comptime n in [] { export never; } for comptime (a, b,) in [(1, true), (2, false),] {}",
        "for comptime i in 1..=2 { for comptime j in i..4 {} }",
    ] {
        compare(&parser, source, true);
    }
    Ok(())
}

#[test]
fn expansion_preserves_source_locations_and_retries_a_split_qualified_name() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    // In the interpolation, the first colon is the final token of the
    // initial 16-token window. Both colons are part of C::group_size.
    let src = r#"
codec C { storage: u32, group_size: 2 }
#[doc("value {1+1+1+1+1+1+1+C::group_size}")]
kernel add<T: dtype, comptime Steps: u32>(act x: T, out y: T, param n: u32) {
    map i in 0..n {
        let mut v = x[i];
        comptime for step in 0..Steps { v = v + f32(step); }
        comptime if Steps > 1 { y[i] = v; } else { y[i] = x[i]; }
    }
}
for comptime (T, Count) in [(bf16, 2), (f32, 3)] {
    comptime if Count > 1 { export add<T, Count> as "sum_{T}_{Count}"; }
}
"#;
    assert_eq!(compare(&parser, src, true), [true; 4]);
    let expected = parse_module_unresolved(src, None)?;
    assert_eq!(expected.kernels.len(), 2);
    assert_eq!(expected.kernels[0].description, "value 9");
    Ok(())
}

#[test]
fn generic_errors_match_the_first_rust_diagnostic() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for source in [
        "kernel k<T: dtype, T ?",
        "kernel k<T: dtype,",
        "kernel k<T: dtype, n: dim = nope",
        "kernel k<T: dtype, W: not_a_kind",
        "kernel k<comptime x: Codec>",
        "kernel k<comptime x: dtype>",
        "kernel k<comptime x: float>",
        "kernel k<comptime f: uniform fn(&mut frag<f32, 256, ?>",
        "kernel k<comptime f: fn(u32) -> unknown",
        "kernel k<comptime f: fn(u32) -> >",
        "kernel k<T: dtype> (x: (",
        "kernel k<T: dtype> { { }",
        "kernel k<T: dtype> ?",
        "kernel k<comptime x: i64 = (9223372036854775808 + ?",
        "kernel k<comptime x: u32 = -",
        "kernel k<comptime x: u32 = C:: >",
        "kernel k<comptime x: u32 = f(1, 2",
        "kernel k<comptime x: u32 = if true { 1 } >",
        "kernel k<comptime x: u32 = if false { 1 + 2 else {3}>",
        "kernel k<comptime x: u32 = 0x10> {}",
        "export",
        "export K<1 2>;",
        "export K<1> as ident();",
        "export K<u32> as foo",
        "for comptime () in [] {}",
        "for comptime (x, ?) in [] {}",
        "for comptime i in 1.3 {}",
        "for comptime i in 1. {}",
        "for comptime i in 1.. {}",
        "for comptime i in [1,2 {}",
        "for comptime i in [(1),2] {}",
        "for comptime i in [] { for foo",
        "comptime if true { comptime bad }",
        "comptime if true {",
        "comptime if true {} else if false { export k as ; }",
        "#[entry(\"bad\")] export missing;",
        "#[doc(\"\")] #[doc(\"bad\")] export missing;",
        "#[doc(\"bad\")] for comptime",
        "#[doc(\"bad\")] comptime if",
        "comptime if false { #[doc(\"x\")] kernel bad }",
    ] {
        compare(&parser, &format!("/* λ */\n{source}"), false);
    }
    Ok(())
}

#[test]
fn routing_preserves_mixed_modules_and_first_diagnostics() -> anyhow::Result<()> {
    use laminar_core::lang::parser::ItemKind;

    let parser = compile(PARSER)?;
    let source = r#"
        mod child;
        import "extra.lam";
        prelude cpu shared { "kernel nested<T: dtype>"; }
        type T = Tensor<[1], f32>;
        #[doc("λ")] uniform fn wait() { sync(); }
        comptime fn one() -> u32 { 1 }
        codec C { storage: u32, group_size: one() }
        graph id(x: T) -> T { return x; }
        rewrite r() { x => x; }
        kernel copy<N: dim = 4>(act x: f32, out y: f32, param n: u32) {
            map i in 0..n { y[i] = x[i]; }
        }
        #[doc("generic")] kernel copy_t<V: dtype>(act x: V, out y: V, param n: u32) {
            map i in 0..n { y[i] = x[i]; }
        }
        comptime if true { export copy_t<f32> as copy_f32; }
    "#;
    let expected = parse_module_unresolved(source, Some("mixed.lam"))?;
    let routes = std::cell::RefCell::new(Vec::new());
    let frontend = Frontend {
        route: Some(&|tokens| {
            let (kind, offset) = parser.route_item(tokens)?;
            routes.borrow_mut().push(kind);
            Ok((kind, offset))
        }),
        ..Frontend::new(&tokenize)
    };
    let actual = parse_module_unresolved_with_frontend(source, Some("mixed.lam"), frontend)?;
    assert_eq!(actual, expected);
    // Equality for SymbolProvenance skips file names and coordinates.
    assert_eq!(
        serde_json::to_value(&actual.symbol_provenance)?,
        serde_json::to_value(&expected.symbol_provenance)?
    );
    assert_eq!(
        routes.take(),
        [
            ItemKind::Mod,
            ItemKind::Import,
            ItemKind::Prelude,
            ItemKind::Alias,
            ItemKind::Function,
            ItemKind::Function,
            ItemKind::Codec,
            ItemKind::Graph,
            ItemKind::Rewrite,
            ItemKind::Kernel,
            ItemKind::Template,
            ItemKind::Export,
        ]
    );

    // Attribute and duplicate declaration errors must still win over a later
    // malformed body, even when the second declaration has a qualifier.
    for tail in [
        r#"#[doc("dup")] comptime fn one() -> u32 { 2 }"#,
        r#"#[doc("dup")] kernel copy_t<U: dtype> {}"#,
        "codec C { storage: u32 }",
        "#[doc([nested])] kernel next<T: dtype>",
        "#[doc([unclosed] kernel next<T: dtype>",
        "#[pdl] comptime if true {}",
        "kernel k<A: dim = (dtype), B: dim = 2>()",
        "kernel k<N: dim = 1, M: dim = 2, K: dim = 3, T: Codec>",
        "uniform",
        "for fn",
        "comptime uniform fn",
    ] {
        let bad = format!("{source}\n/* π */ {tail} ?");
        let expected = parse_module_unresolved(&bad, None).unwrap_err();
        let actual = parse_module_unresolved_with_frontend(&bad, None, frontend).unwrap_err();
        assert_eq!(actual, expected, "{tail}");
    }
    Ok(())
}
