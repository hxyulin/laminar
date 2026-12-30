//! Generic callbacks control declarations as well as expressions expanded later.
use std::{cell::RefCell, fs};

use laminar_core::lang::{
    ComptimeBinding, ComptimeExpr as Expr, ComptimeIterable, ExportItem, KernelExportSpec,
    ParseError,
    lexer::{TokenKind as K, tokenize},
    parser::{
        Frontend, GenericParser, GenericRequest as Request, ParsedGeneric as Item,
        parse_module_unresolved, parse_module_unresolved_with_frontend,
        parse_module_with_imports_unresolved_with_frontend,
    },
};

fn frontend<'a>(parse: &'a GenericParser<'a>) -> Frontend<'a> {
    Frontend {
        generics: Some(parse),
        ..Frontend::new(&tokenize)
    }
}

fn template(src: &str) -> Item {
    Item::Template(
        parse_module_unresolved(src, None)
            .unwrap()
            .kernel_templates
            .remove(0),
    )
}

fn export(alias: Expr) -> Item {
    Item::Export(ExportItem::Export(KernelExportSpec {
        doc: None,
        template: "copy".into(),
        args: vec![Expr::Ident("f32".into())],
        alias: Some(alias),
        line: 1,
        col: 1,
    }))
}

const COPY: &str = "kernel copy<T: dtype>(act x: T, out y: T, param n: u32) {
    map i in 0..n { y[i] = x[i]; }
}";

#[test]
fn callbacks_own_declarations_in_nested_imports() {
    let dir = std::env::temp_dir().join(format!("laminar_generic_parser_{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("root.lam");
    fs::write(&path, "mod child;").unwrap();
    fs::write(dir.join("child.lam"), "import \"leaf.lam\";").unwrap();
    let first = r#"#[doc("λ")] kernel copy<T: dtype, ?> { { } }"#;
    let second = r#"#[doc("override")] export ?;"#;
    let src = format!("{first}\n{second}");
    fs::write(dir.join("leaf.lam"), &src).unwrap();
    let parsed = parse_module_with_imports_unresolved_with_frontend(
        &path,
        frontend(&|input, request| {
            assert_eq!(input.source, src);
            assert_eq!(input.tokens[0].kind, K::Hash);
            assert_eq!(input.tokens.last().unwrap().kind, K::Eof);
            Ok(match request {
                Request::Template => {
                    let end = tokenize(first)?.len() - 1;
                    assert_eq!(input.source_range(0, end - 1)?, first);
                    (template(COPY), end)
                }
                Request::Export => (
                    export(Expr::Ident("custom".into())),
                    tokenize(second)?.len() - 1,
                ),
                _ => panic!("unexpected expansion"),
            })
        }),
    );
    fs::remove_dir_all(dir).unwrap();
    let module = parsed.unwrap();
    assert_eq!(module.kernel_templates[0].source, COPY);
    assert_eq!(module.kernels[0].name, "custom");
}

#[test]
fn interpolation_loop_and_nested_expansions_use_selected_parser() {
    let body = "kernel copy<T: dtype>(act x: T, out y: T, param n: u32) {
        map i in 0..n {
            let mut v = x[i];
            comptime for ? { v = v + f32(comptime(?)); }
            comptime if ? { ident(!)[i] = v; }
        }
    }";
    let src = format!("{body}\nexport ?;");
    let calls = RefCell::new(Vec::new());
    let parsed = parse_module_unresolved_with_frontend(
        &src,
        None,
        frontend(&|input, request| {
            assert_eq!(input.tokens.last().unwrap().kind, K::Eof);
            Ok(match request {
                Request::Template => (template(body), tokenize(body)?.len() - 1),
                Request::Export => (export(Expr::Str("out_{?}".into())), 3),
                Request::Expression => {
                    assert_eq!(input.source, "");
                    let (site, expr) = match (&input.tokens[0].kind, &input.tokens[1].kind) {
                        (K::Question, K::Eof) => ("interpolation", Expr::Int(7)),
                        (K::Question, K::LBrace) => ("condition", Expr::Bool(true)),
                        (K::Question, K::RParen) => ("comptime", Expr::Int(3)),
                        (K::Bang, K::RParen) => ("ident", Expr::Str("y".into())),
                        _ => panic!("unexpected expression"),
                    };
                    calls.borrow_mut().push(site);
                    (Item::Expression(expr), 1)
                }
                Request::Loop => {
                    assert_eq!(input.source, "");
                    assert_eq!(input.tokens[0].kind, K::Question);
                    assert_eq!(input.tokens[1].kind, K::LBrace);
                    calls.borrow_mut().push("loop");
                    (
                        Item::Loop(
                            ComptimeBinding::Single("step".into()),
                            ComptimeIterable::List(vec![Expr::Int(2)]),
                        ),
                        1,
                    )
                }
            })
        }),
    )
    .unwrap();
    assert_eq!(
        calls.into_inner(),
        ["interpolation", "loop", "comptime", "condition", "ident"]
    );
    assert_eq!(parsed.kernels[0].name, "out_7");
}

#[test]
fn invalid_counts_wrong_variants_and_errors_are_terminal() {
    let body = template(COPY);
    let two = format!("{COPY} {COPY}");
    let end = tokenize(COPY).unwrap().len() - 1;
    for n in [0, end - 1, end + 1, end * 2, end * 2 + 1, usize::MAX] {
        let error = parse_module_unresolved_with_frontend(
            &two,
            None,
            frontend(&|_, _| Ok((body.clone(), n))),
        )
        .unwrap_err();
        assert_eq!(error.message, "invalid generic parser token count");
    }
    for (src, n) in [
        ("export ?; export ?;", 6),
        ("export ?;", 2),
        ("for comptime ? { export ?; }", 7),
        ("comptime if ? {} else {}", 5),
    ] {
        let error = parse_module_unresolved_with_frontend(
            src,
            None,
            frontend(&|_, _| Ok((export(Expr::Ident("x".into())), n))),
        )
        .unwrap_err();
        assert_eq!(error.message, "invalid generic parser token count");
    }
    let error = parse_module_unresolved_with_frontend(
        COPY,
        None,
        frontend(&|_, _| Ok((Item::Expression(Expr::Int(3)), end))),
    )
    .unwrap_err();
    assert_eq!(error.message, "unexpected generic parser result");
    let error = parse_module_unresolved_with_frontend(
        COPY,
        None,
        frontend(&|input, _| Err(ParseError::new(input.tokens[1].span, "rejected template"))),
    )
    .unwrap_err();
    assert_eq!(error.message, "rejected template");
    assert_eq!(error.span, tokenize(COPY).unwrap()[1].span);
}

#[test]
fn template_inner_blocks_and_multi_branch_exports_consume_one_item() {
    let body = "kernel k<T: dtype, comptime N: u32 = if true { 1 } else { 2 }>(
        comptime if true { act x: T, } out y: T
    ) { { } }";
    let branches = "comptime if false { export other; } else if false {} else {}";
    let src = format!("{body} {branches} type A = Tensor<[], u32>;");
    let expected = parse_module_unresolved(&src, None).unwrap();
    let actual = parse_module_unresolved_with_frontend(
        &src,
        None,
        frontend(&|_, request| {
            Ok(match request {
                Request::Template => (template(body), tokenize(body)?.len() - 1),
                Request::Export => (
                    Item::Export(expected.exports[0].clone()),
                    tokenize(branches)?.len() - 1,
                ),
                _ => panic!("unexpected expansion"),
            })
        }),
    )
    .unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn expression_errors_cannot_fall_back_during_expansion() {
    let body = "kernel copy<T: dtype> { comptime if true { } }";
    let src = format!("{body} export copy<f32> as custom;");
    let err = parse_module_unresolved_with_frontend(
        &src,
        None,
        frontend(&|input, request| {
            Ok(match request {
                Request::Template => (template(body), tokenize(body)?.len() - 1),
                Request::Export => (export(Expr::Ident("custom".into())), input.tokens.len() - 1),
                Request::Expression => {
                    return Err(ParseError::new(input.tokens[0].span, "rejected condition"));
                }
                Request::Loop => panic!("unexpected loop"),
            })
        }),
    )
    .unwrap_err();
    assert_eq!(err.message, "rejected condition");
}
