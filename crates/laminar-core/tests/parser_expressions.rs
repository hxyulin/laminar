//! Expression callbacks own graph right-hand sides and rewrite attributes.
use std::{collections::BTreeMap, fs};

use laminar_core::lang::{
    DimExpr, GraphAttrValue, GraphBinSugar, ParseError,
    lexer::{Token, TokenKind, tokenize},
    parser::{
        ExpressionParser, ExpressionRequest, Frontend, GraphExpression, ParsedExpression,
        parse_module_unresolved, parse_module_unresolved_with_frontend,
        parse_module_with_imports_unresolved_with_frontend,
    },
};

fn frontend<'a>(expressions: &'a ExpressionParser<'a>) -> Frontend<'a> {
    Frontend {
        expressions: Some(expressions),
        ..Frontend::new(&tokenize)
    }
}

fn product() -> ParsedExpression {
    ParsedExpression::Statement(GraphExpression {
        op: "mul".into(),
        args: vec!["x".into(), "y".into()],
        attrs: BTreeMap::new(),
        bin_sugar: Some(GraphBinSugar::Mul),
    })
}

#[test]
fn graph_statements_preserve_the_operator_attributes_and_surface_syntax() {
    let src = "type T = Tensor<[2], f32>;
        graph pair(x: T, y: T) -> T {
            let z: T = ?;
            let out = !;
            return out;
        }";
    let reference = src
        .replace('?', "x * y")
        .replace('!', "scale(z, n = 3, flag = true)");
    let actual = parse_module_unresolved_with_frontend(
        src,
        None,
        frontend(&|tokens, request| {
            assert_eq!(request, ExpressionRequest::Statement);
            assert_eq!(tokens.last().unwrap().kind, TokenKind::Eof);
            assert_eq!(tokens[1].kind, TokenKind::Semi);
            let expression = match tokens[0].kind {
                TokenKind::Question => product(),
                TokenKind::Bang => ParsedExpression::Statement(GraphExpression {
                    op: "scale".into(),
                    args: vec!["z".into()],
                    attrs: BTreeMap::from([
                        ("n".into(), GraphAttrValue::Dim(DimExpr::Const(3))),
                        ("flag".into(), GraphAttrValue::Bool(true)),
                    ]),
                    bin_sugar: None,
                }),
                _ => panic!("unexpected graph statement"),
            };
            Ok((expression, 2))
        }),
    )
    .unwrap();
    assert_eq!(actual, parse_module_unresolved(&reference, None).unwrap());
}

#[test]
fn imported_graphs_and_nested_rewrite_calls_share_expression_parser() {
    let src = "graph g() -> () { let z = ?; return (); }
        rewrite rule() { f(g(x, enabled = ?), n = ?) => h(x, enabled = ?); }";
    let reference = src.replace("?;", "x * y;").replace('?', "true");
    let root = std::env::temp_dir().join(format!("laminar_expr_parser_{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let path = root.join("root.lam");
    fs::write(&path, "mod child;").unwrap();
    fs::write(root.join("child.lam"), "import \"leaf.lam\";").unwrap();
    fs::write(root.join("leaf.lam"), src).unwrap();
    let result = parse_module_with_imports_unresolved_with_frontend(
        &path,
        frontend(&|tokens, request| {
            assert_eq!(tokens[0].kind, TokenKind::Question);
            Ok(match request {
                ExpressionRequest::Statement => (product(), 2),
                ExpressionRequest::Attribute => {
                    assert_eq!(tokens[1].kind, TokenKind::RParen);
                    (ParsedExpression::Attribute(GraphAttrValue::Bool(true)), 1)
                }
            })
        }),
    );
    fs::remove_dir_all(root).unwrap();
    let parsed = result.unwrap();
    let expected = parse_module_unresolved(&reference, None).unwrap();
    assert_eq!(parsed.graphs, expected.graphs);
    assert_eq!(parsed.rewrites, expected.rewrites);
}

#[test]
fn earlier_binding_and_control_flow_errors_take_precedence() {
    for src in [
        "graph g() -> () { let x: Missing = ?; }",
        "graph g() -> () { return (); let z = ?; }",
        "graph g() -> () { let x ?; }",
    ] {
        let expected = parse_module_unresolved(src, None).unwrap_err();
        let actual = parse_module_unresolved_with_frontend(
            src,
            None,
            frontend(&|_, _| panic!("expression parser should not run")),
        );
        assert_eq!(actual.unwrap_err(), expected);
    }
}

#[test]
fn malformed_results_and_callback_errors_are_terminal() {
    for (src, request) in [
        (
            "graph g() -> () { let z = x * y; return (); }",
            ExpressionRequest::Statement,
        ),
        (
            "rewrite r() { f(a = true) => x; }",
            ExpressionRequest::Attribute,
        ),
    ] {
        parse_module_unresolved(src, None).unwrap();
        let first = tokenize(src)
            .unwrap()
            .into_iter()
            .skip_while(|t| t.kind != TokenKind::Eq)
            .nth(1)
            .unwrap();
        for (count, expected) in [
            (Some(0), "invalid expression parser token count"),
            (Some(usize::MAX), "invalid expression parser token count"),
            (Some(1), "unexpected expression parser result"),
            (None, "expression callback error"),
        ] {
            let actual = parse_module_unresolved_with_frontend(
                src,
                None,
                frontend(&|tokens: &[Token], kind| {
                    assert_eq!(kind, request);
                    assert_eq!(tokens[0].span, first.span);
                    let Some(count) = count else {
                        return Err(ParseError::new(first.span, expected));
                    };
                    let wrong = match request {
                        ExpressionRequest::Statement => {
                            ParsedExpression::Attribute(GraphAttrValue::Bool(true))
                        }
                        ExpressionRequest::Attribute => product(),
                    };
                    Ok((wrong, count))
                }),
            );
            assert_eq!(actual.unwrap_err(), ParseError::new(first.span, expected));
        }
    }
}
