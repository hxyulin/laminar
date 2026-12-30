//! Exercise saved helper fragments independently of the bootstrap runtime.
use std::cell::RefCell;

use laminar_core::lang::{
    LamModule, ParseError,
    lexer::{TokenKind as K, tokenize},
    parser::{
        BlockExprEvent as X, BlockExprSyntax, BlockHelperEvent as E, BlockHelperParser,
        BlockHelperRequest as R, BlockHelperSyntax, Frontend, parse_module_unresolved,
        parse_module_unresolved_with_frontend,
    },
};

fn kernel(defs: &str, body: &str) -> String {
    format!("{defs} kernel k(out y: u32) {{ block {{ {body} }} schedule {{ threads: 32; }} }}")
}

fn parse(src: &str, helpers: &BlockHelperParser<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            block_helpers: Some(helpers),
            ..Frontend::new(&tokenize)
        },
    )
}

fn reply(consumed: usize, events: &[(E, usize)]) -> BlockHelperSyntax {
    BlockHelperSyntax {
        consumed,
        events: events.to_vec(),
        error: None,
    }
}

fn number() -> E {
    E::Expr(BlockExprSyntax {
        consumed: 1,
        events: vec![(X::Begin, 0), (X::Number, 0), (X::End, 1)],
        error: None,
    })
}

fn call() -> BlockExprSyntax {
    BlockExprSyntax {
        consumed: 3,
        events: vec![(X::Begin, 0), (X::Call, 0), (X::CloseCall, 2), (X::End, 3)],
        error: None,
    }
}

#[test]
fn statement_calls_resolve_embedded_operands_and_delegate_without_consuming() {
    let src = kernel(
        r#"fn visit(x: u32, y: u32) { comment("lane"); return; }
           codec Pack { storage: u8, fn read() { visit(1, 2,); } }"#,
        "Pack::read();",
    );
    let calls = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        &src,
        None,
        Frontend {
            block_helpers: Some(&|tokens, request| {
                assert_eq!(tokens.last().unwrap().kind, K::Eof);
                let K::Ident(head) = &tokens[0].kind else {
                    panic!()
                };
                calls.borrow_mut().push((request, head.clone()));
                Ok(match (request, head.as_str()) {
                    (R::Call, "Pack") => reply(
                        7,
                        &[
                            (E::Call, 0),
                            (E::Member, 3),
                            (E::Open, 4),
                            (E::Close, 5),
                            (E::Semi, 6),
                        ],
                    ),
                    (R::Call, "visit") => reply(
                        8,
                        &[
                            (E::Call, 0),
                            (E::Open, 1),
                            (number(), 2),
                            (number(), 4),
                            (E::Close, 6),
                            (E::Semi, 7),
                        ],
                    ),
                    (R::Void, "return") => reply(2, &[(E::Return, 0), (E::Semi, 1)]),
                    (R::Void, _) => reply(3, &[(E::Statement, 0)]),
                    _ => panic!("unexpected {request:?} for {head}"),
                })
            }),
            block_exprs: Some(&|_| panic!("helper operands already supplied")),
            ..Frontend::new(&tokenize)
        },
    )
    .unwrap();
    assert_eq!(actual, parse_module_unresolved(&src, None).unwrap());
    assert_eq!(
        calls.into_inner(),
        [
            (R::Call, "Pack".into()),
            (R::Void, "visit".into()),
            (R::Call, "visit".into()),
            (R::Void, "comment".into()),
            (R::Void, "return".into()),
        ]
    );
}

#[test]
fn nested_tail_calls_flush_inlined_statements_before_returning() {
    for kind in ["fn", "uniform fn"] {
        let src = kernel(
            &format!(
                r#"{kind} nested() -> u32 {{ comment("inner"); return 1; }}
                        {kind} answer() -> u32 {{ comment("outer"); nested() }}"#
            ),
            "let v = answer();",
        );
        let actual = parse_module_unresolved_with_frontend(
            &src,
            None,
            Frontend {
                block_helpers: Some(&|tokens, request| {
                    assert_eq!(request, R::Value);
                    let K::Ident(head) = &tokens[0].kind else {
                        panic!()
                    };
                    Ok(match head.as_str() {
                        "comment" => reply(1, &[(E::Statement, 0)]),
                        "nested" => reply(4, &[(E::Expr(call()), 0), (E::End, 3)]),
                        "return" => reply(3, &[(E::Return, 0), (number(), 1), (E::Semi, 2)]),
                        _ => panic!("unexpected {head}"),
                    })
                }),
                block_exprs: Some(&|tokens| {
                    assert_eq!(tokens[0].kind, K::Ident("answer".into()));
                    Ok(call())
                }),
                ..Frontend::new(&tokenize)
            },
        )
        .unwrap();
        assert_eq!(actual, parse_module_unresolved(&src, None).unwrap());
    }
}

#[test]
fn lookup_and_uniformity_precede_call_grammar() {
    for src in [
        kernel("", "missing();"),
        kernel("uniform fn stage() {}", "lane_if (true) { stage(); }"),
    ] {
        let actual = parse(&src, &|_, _| panic!("unavailable helper")).unwrap_err();
        assert_eq!(actual, parse_module_unresolved(&src, None).unwrap_err());
    }
}

#[test]
fn a_call_without_a_semicolon_rolls_back_after_resolving_arguments() {
    for arg in ["1", "abs()"] {
        let src = kernel("fn f(x: u32) {}", &format!("f({arg})"));
        let actual = parse(&src, &|_, request| {
            assert_eq!(request, R::Call);
            let (expr, close) = if arg == "1" {
                (number(), 3)
            } else {
                (E::Expr(call()), 5)
            };
            Ok(reply(
                close + 1,
                &[(E::Call, 0), (E::Open, 1), (expr, 2), (E::Close, close)],
            ))
        })
        .unwrap_err();
        assert_eq!(actual, parse_module_unresolved(&src, None).unwrap_err());
    }
}

#[test]
fn tail_error_uses_the_function_kind_after_resolving_the_expression() {
    for kind in ["fn", "uniform fn"] {
        let src = kernel(&format!("{kind} bad() -> u32 {{ 1 2 }}"), "let x = bad();");
        let actual = parse(&src, &|tokens, request| {
            assert_eq!(request, R::Value);
            let mut syntax = reply(1, &[(number(), 0)]);
            syntax.error = Some(ParseError::new(tokens[1].span, "missing brace"));
            Ok(syntax)
        })
        .unwrap_err();
        assert_eq!(
            actual.message,
            format!("expected `}}` after tail return expression in `{kind}` body")
        );
        assert_eq!(actual, parse_module_unresolved(&src, None).unwrap_err());
    }
}

#[test]
fn malformed_replies_cannot_skip_tokens_or_extend_past_the_terminator() {
    for (src, valid) in [
        (
            kernel("fn f(x: u32) {}", "f(1);"),
            reply(
                5,
                &[
                    (E::Call, 0),
                    (E::Open, 1),
                    (number(), 2),
                    (E::Close, 3),
                    (E::Semi, 4),
                ],
            ),
        ),
        (
            kernel("fn f() -> u32 { return 1; }", "let x = f();"),
            reply(3, &[(E::Return, 0), (number(), 1), (E::Semi, 2)]),
        ),
        (
            kernel("fn f() -> u32 { 1 }", "let x = f();"),
            reply(2, &[(number(), 0), (E::End, 1)]),
        ),
    ] {
        assert!(parse(&src, &|_, _| Ok(valid.clone())).is_ok());
        for i in 0..valid.events.len() {
            let mut bad = valid.clone();
            bad.events[i].1 += 1;
            assert!(parse(&src, &|_, _| Ok(bad.clone())).is_err());
            bad.events.remove(i);
            assert!(parse(&src, &|_, _| Ok(bad.clone())).is_err());
        }
        let mut bad = valid;
        bad.consumed += 1;
        assert!(parse(&src, &|_, _| Ok(bad.clone())).is_err());
    }
    let src = kernel("fn f() -> u32 { let x = 1; x }", "let y = f();");
    for bad in [
        reply(0, &[(E::Statement, 0)]),
        reply(1, &[(E::Statement, 1)]),
        reply(1, &[(E::Statement, 0), (E::Semi, 1)]),
    ] {
        let actual = parse(&src, &|tokens, _| {
            if tokens[0].kind == K::Ident("let".into()) {
                Ok(bad.clone())
            } else {
                panic!("invalid lookahead accepted")
            }
        })
        .unwrap_err();
        assert_eq!(actual.message, "invalid block helper parser events");
    }
}

#[test]
fn semantic_errors_in_arguments_precede_later_call_diagnostics() {
    let src = kernel("fn f(x: u32) {}", "f(abs() 1);");
    let actual = parse(&src, &|tokens, request| {
        assert_eq!(request, R::Call);
        let mut syntax = reply(5, &[(E::Call, 0), (E::Open, 1), (E::Expr(call()), 2)]);
        syntax.error = Some(ParseError::new(tokens[5].span, "later delimiter error"));
        Ok(syntax)
    })
    .unwrap_err();
    assert!(actual.message.contains("abs"));
    assert_eq!(actual, parse_module_unresolved(&src, None).unwrap_err());
}

#[test]
fn inferred_bindings_keep_the_types_of_inlined_locals() -> Result<(), ParseError> {
    use laminar_core::dsl::{
        KernelBody,
        block_ir::{BlockStmt, BlockType, LaneStmt, ScalarType},
    };

    let source = kernel(
        "uniform fn pass(x: f32) -> f32 { let tmp = x; tmp }
         fn adjust(x: f32) -> f32 { let tmp = x; return tmp + 1.0; }",
        "let a = pass(-2.5); lane_if (tid_x() < 32u) { let b = adjust(a); }",
    );
    let module = parse_module_unresolved(&source, None)?;
    let KernelBody::BlockKernel(block) = &module.kernels[0].body else {
        panic!("expected a block kernel")
    };
    let [
        ..,
        BlockStmt::Let { name, ty, .. },
        BlockStmt::LanePredicated { body, .. },
    ] = block.body.as_slice()
    else {
        panic!("missing uniform binding in {:?}", block.body)
    };
    assert_eq!(name, "a");
    assert_eq!(*ty, BlockType::Scalar(ScalarType::F32));
    let Some(LaneStmt::Let { name, ty, .. }) = body.last() else {
        panic!("missing lane binding")
    };
    assert_eq!(name, "b");
    assert_eq!(*ty, BlockType::Scalar(ScalarType::F32));
    Ok(())
}
