//! Whole graph requests use the original type, binding and expression events.
use std::{cell::Cell, collections::BTreeMap};

use laminar_core::lang::{
    lexer::tokenize,
    parser::{Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend},
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(parser: &WordExecutable, src: &str, valid: bool) {
    let expected = parse_module_unresolved(src, None);
    assert_eq!(expected.is_ok(), valid, "{src}: {expected:?}");
    let calls = Cell::new(0);
    let actual = parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            graph: Some(&|_, _, _| panic!("unexpected graph fragment request")),
            expressions: Some(&|_, _| panic!("unexpected expression request")),
            graph_definitions: Some(&|tokens, scope| {
                calls.set(calls.get() + 1);
                parser.parse_graph_definition(tokens, scope)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, expected, "{src}");
    if let Ok(module) = actual {
        assert_eq!(calls.get(), module.graphs.len());
    }
    assert!(calls.get() > 0, "{src}");
}

#[test]
fn graph_scopes_and_attribute_names_are_local() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for src in [
        "graph empty() -> () { return (); }",
        r#"type Row<N> = Tensor<[N], bf16>;
            type W<N> = weight Tensor<[N], BlockQuant<NVFP4,16>>;
            #[doc("π graph")]
            graph mix<N: dim = 8, M: dim,>(x: act Row<N>, w: W<M>,)
                -> (Row<N>, Tensor<[N],f32>,) {
                type Local<Q> = Row<Q>;
                type Inner = Local<N>;
                let (a: Inner, b, c: Tensor<[N], f32>,) = split(x, w, axis = 1);
                let d = reshape(a, axis = 0, shape = ceil_div(N + 3, 2));
                let e: Row<N> = d * a;
                let y = e + b;
                return (y, c,);
            }
            graph another(x: Row<2>) -> Row<2> {
                type Local = Row<2>;
                let y: Local = copy(x);
                return y;
            }"#,
        "type T = Tensor<[2],f32>; graph first(x: T) -> T {
            type T = Tensor<[4],bf16>; let a: T = convert(x); return x;
        } graph second(x: T) -> T { return x; }",
        r#"graph graph<dim: dim = 2>(let: Tensor<[dim], f32>) -> () {
            type return = Tensor<[dim], u32>;
            let type: return = f(let, graph = true, return = -1.25, let = "λ", type = f32);
            let next = g(type, graph = false, return = BlockQuant<NVFP4,16>);
            return ();
        }"#,
    ] {
        compare(&parser, src, true);
    }
    Ok(())
}

#[test]
fn graph_errors_keep_original_order_and_spans() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for tail in [
        "",
        "g",
        "g<",
        "g<N:",
        "g<N: dim = bad>",
        "g<N: dim = 2",
        "g(x: Missing, y: ?",
        "g(x: Tensor<[], bad>, ?",
        "g(x: act W, y: ?",
        "g(x: T<3>, ?",
        "g() -> (T, W, ?",
        "g() -> T",
        "g() -> T {",
        "g() -> T {}",
        "g() -> T { let x = f(); }",
        "g() -> T { unexpected }",
        "g() -> T { type Tensor = T;",
        "g() -> T { type A<K,K> = T;",
        "g() -> T { type A = Missing; ?",
        "g() -> T { type A = A; ?",
        "g() -> T { type A = T; type A = Missing; ?",
        "g() -> T { type A = T; type A = T; ?",
        "g() -> T { type A = Missing }",
        "g() -> T { type A = Tensor<[N], BlockQuant<NVFP4,4294967296",
        "g() -> T { let (x: T, y: W, ?",
        "g() -> T { let x: Missing = ?",
        "g() -> T { let x: Local = f(); type Local = T; return x; }",
        "g() -> T { let x = f(a, k = 0); let y = f(x, k = 1, k = 2); ?",
        "g() -> T { let x = f(k = 1, k = -bad); ?",
        "g() -> T { let x = f(k = BlockQuant<bad>, k = 0); ?",
        "g() -> T { let x = f(k = BlockQuant<NVFP4,4294967296>, ",
        "g() -> T { let x = a + ;",
        "g() -> T { let x = a * b }",
        "g() -> T { return (x, 1); }",
        "g() -> T { return x;",
        "g() -> T { return x; let ?",
        "g() -> T { return x; type ?",
        "g() -> T { return x; return ?",
        "g() -> T { return x; ?",
        "g() -> T { type A = T; return x; } graph bad(x: A) -> T { return x; }",
    ] {
        compare(
            &parser,
            &format!("type T = Tensor<[2],f32>; type W = weight T;\n/* λ */ graph {tail}"),
            false,
        );
    }
    Ok(())
}

#[test]
fn graph_window_growth_stops_at_the_matching_brace() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    // Move the end and the internal segment boundaries across 16, 32 and 64 tokens.
    for n in 0..10 {
        let mut graph = String::from("graph g() -> () {");
        for _ in 0..n {
            graph.push_str(" let a = op(k = 0);");
        }
        graph.push_str(" return (); }");
        let expected = parse_module_unresolved(&graph, None)?;
        let following = " graph next() -> () { return (); }".repeat(4);
        let tokens = tokenize(&(graph.clone() + &following))?;
        let (actual, end) = parser.parse_graph_definition(&tokens, &BTreeMap::new())?;
        assert_eq!(end, tokenize(&graph)?.len() - 1);
        assert_eq!(&actual, &expected.graphs[0]);
    }
    Ok(())
}
