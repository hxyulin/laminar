//! Exercise the block control-flow event reader without a runtime or saved compiler.
use std::cell::RefCell;

use laminar_core::lang::{
    LamModule, ParseError,
    lexer::{TokenKind as K, tokenize},
    parser::{
        BlockExprEvent as X, BlockExprSyntax, BlockFlowEvent as E, BlockFlowParser,
        BlockFlowRequest as R, BlockFlowSyntax, Frontend, parse_module_unresolved,
        parse_module_unresolved_with_frontend,
    },
};

fn kernel(body: &str) -> String {
    format!("kernel k() {{ block {{ {body} }} schedule {{ threads: 32; }} }}")
}

fn parse(src: &str, flow: &BlockFlowParser<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            block_flow: Some(flow),
            block_exprs: Some(&|_| panic!("control flow already supplies the expression")),
            ..Frontend::new(&tokenize)
        },
    )
}

fn reply(consumed: usize, events: &[(E, usize)]) -> BlockFlowSyntax {
    BlockFlowSyntax {
        consumed,
        events: events.to_vec(),
        error: None,
    }
}

fn atom(event: X) -> E {
    E::Expr(BlockExprSyntax {
        consumed: 1,
        events: vec![(X::Begin, 0), (event, 0), (X::End, 1)],
        error: None,
    })
}

#[test]
fn nested_headers_and_continuations_keep_their_own_grammar() {
    let src = kernel(
        "
        if_uniform true {} else if_uniform false { return; }
        lane_if true { for i in 0..1 {} } else if false {} else {}
        comptime if true { comptime_for j in 0..2 {} } else comptime if false {}
    ",
    );
    let calls = RefCell::new(Vec::new());
    let actual = parse(&src, &|tokens, req| {
        assert_eq!(tokens.last().unwrap().kind, K::Eof);
        calls.borrow_mut().push(req);
        Ok(match req {
            R::For | R::ComptimeFor => reply(
                7,
                &[
                    (E::Var, 0),
                    (atom(X::Number), 2),
                    (atom(X::Number), 5),
                    (E::Body, 6),
                ],
            ),
            R::UniformIf if tokens[2].kind == K::Ident("return".into()) => {
                reply(5, &[(atom(X::Bool), 0), (E::Return, 2)])
            }
            R::UniformIf | R::LaneIf | R::ComptimeIf => {
                reply(2, &[(atom(X::Bool), 0), (E::Body, 1)])
            }
            R::LaneElse if tokens[1].kind == K::LBrace => reply(2, &[(E::Else, 0), (E::Body, 1)]),
            R::LaneElse | R::UniformElse => reply(2, &[(E::Else, 0), (E::ElseIf, 1)]),
            R::ComptimeElse => reply(3, &[(E::Else, 0), (E::ElseIf, 1)]),
        })
    })
    .unwrap();
    assert_eq!(actual, parse_module_unresolved(&src, None).unwrap());
    assert_eq!(
        calls.into_inner(),
        [
            R::UniformIf,
            R::UniformElse,
            R::UniformIf,
            R::LaneIf,
            R::For,
            R::LaneElse,
            R::LaneIf,
            R::LaneElse,
            R::ComptimeIf,
            R::ComptimeFor,
            R::ComptimeElse,
            R::ComptimeIf,
        ]
    );
}

#[test]
fn loop_bound_uses_embedded_postfix_order() {
    let src = kernel("for_uniform i: i32 in 0..1 + 2 * 3 step 1 unroll 2 {}");
    let actual = parse(&src, &|_, req| {
        assert_eq!(req, R::For);
        let bound = E::Expr(BlockExprSyntax {
            consumed: 5,
            events: vec![
                (X::Begin, 0),
                (X::Number, 0),
                (X::Number, 2),
                (X::Binary, 1),
                (X::Number, 4),
                (X::Binary, 3),
                (X::End, 5),
            ],
            error: None,
        });
        Ok(reply(
            17,
            &[
                (E::Var, 0),
                (E::Type, 2),
                (atom(X::Number), 4),
                (bound, 7),
                (E::Step, 12),
                (atom(X::Number), 13),
                (E::Unroll, 14),
                (E::Factor, 15),
                (E::Body, 16),
            ],
        ))
    })
    .unwrap();
    let expected = src.replace("1 + 2", "(1 + 2)");
    assert_eq!(actual, parse_module_unresolved(&expected, None).unwrap());
    assert_ne!(actual, parse_module_unresolved(&src, None).unwrap());
}

#[test]
fn typed_errors_win_over_later_header_diagnostics() {
    for (body, mut syntax) in [
        (
            "for_uniform i: bogus {}",
            reply(3, &[(E::Var, 0), (E::Type, 2)]),
        ),
        (
            "lane_for i in 8..1 shr 2/0 missing",
            reply(
                10,
                &[
                    (E::Var, 0),
                    (atom(X::Number), 2),
                    (atom(X::Number), 5),
                    (E::Shr, 6),
                ],
            ),
        ),
        (
            "lane_for i in 8..1 shr 1i32 unroll 2 {}",
            reply(
                12,
                &[
                    (E::Var, 0),
                    (atom(X::Number), 2),
                    (atom(X::Number), 5),
                    (E::Shr, 6),
                    (E::Unroll, 9),
                    (E::Factor, 10),
                    (E::Body, 11),
                ],
            ),
        ),
    ] {
        let src = kernel(body);
        syntax.error = Some(ParseError::new(
            tokenize(&src).unwrap()[0].span,
            "later syntax error",
        ));
        let expected = parse_module_unresolved(&src, None).unwrap_err();
        let actual = parse(&src, &|_, _| Ok(syntax.clone())).unwrap_err();
        assert_eq!(actual, expected, "{body}");
    }
    let err = parse(&kernel("lane_if true {}"), &|tokens, _| {
        let mut syntax = reply(1, &[(atom(X::Bool), 0)]);
        syntax.error = Some(ParseError::new(tokens[1].span, "deferred error"));
        Ok(syntax)
    })
    .unwrap_err();
    assert_eq!(err.message, "deferred error");
}

#[test]
fn invalid_events_cannot_change_branch_kinds_or_skip_tokens() {
    let src = kernel("lane_if true {}");
    for syntax in [
        reply(usize::MAX, &[]),
        reply(2, &[(atom(X::Bool), 0), (E::Body, usize::MAX)]),
        reply(2, &[(atom(X::Bool), 1), (E::Body, 1)]),
        reply(3, &[(atom(X::Bool), 0), (E::Body, 2)]),
        reply(2, &[(atom(X::Bool), 0), (E::Body, 1), (E::Body, 1)]),
        reply(2, &[(atom(X::Bool), 0), (E::Return, 1)]),
        reply(2, &[(atom(X::Bool), 0)]),
        reply(1, &[(atom(X::Bool), 0), (E::Body, 1)]),
    ] {
        assert!(
            parse(&src, &|_, _| Ok(syntax.clone())).is_err(),
            "{syntax:?}"
        );
    }
    let src = kernel("if_uniform true {} else if true {}");
    let err = parse(&src, &|_, req| {
        Ok(match req {
            R::UniformIf => reply(2, &[(atom(X::Bool), 0), (E::Body, 1)]),
            R::UniformElse => reply(2, &[(E::Else, 0), (E::ElseIf, 1)]),
            _ => panic!("unexpected request"),
        })
    })
    .unwrap_err();
    assert!(err.message.contains("invalid block control flow"));
}
