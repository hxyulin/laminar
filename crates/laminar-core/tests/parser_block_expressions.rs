//! Exercise saved expression replies without linking the runtime.
use std::cell::Cell;

use laminar_core::lang::{
    LamModule, ParseError,
    lexer::{TokenKind as K, tokenize},
    parser::{
        BlockExprEvent as E, BlockExprParser, BlockExprSyntax, Frontend, parse_module_unresolved,
        parse_module_unresolved_with_frontend,
    },
};

fn kernel(expr: &str) -> String {
    format!("kernel k(act x: f32) {{ block {{ let v = {expr}; }} schedule {{ threads: 32; }} }}")
}

fn parse(source: &str, exprs: &BlockExprParser<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(
        source,
        None,
        Frontend {
            block_exprs: Some(exprs),
            ..Frontend::new(&tokenize)
        },
    )
}

fn reply(consumed: usize, events: &[(E, usize)]) -> BlockExprSyntax {
    BlockExprSyntax {
        consumed,
        events: events.to_vec(),
        error: None,
    }
}

#[test]
fn postfix_order_drives_the_tree() {
    let src = kernel("1 + 2 * 3");
    let expected = parse_module_unresolved(&kernel("(1 + 2) * 3"), None).unwrap();
    let actual = parse(&src, &|tokens| {
        assert_eq!(tokens.last().unwrap().kind, K::Eof);
        Ok(reply(
            5,
            &[
                (E::Begin, 0),
                (E::Number, 0),
                (E::Number, 2),
                (E::Binary, 1),
                (E::Number, 4),
                (E::Binary, 3),
                (E::End, 5),
            ],
        ))
    })
    .unwrap();
    assert_eq!(actual, expected);
    assert_ne!(actual, parse_module_unresolved(&src, None).unwrap());
}

#[test]
fn generic_calls_use_nested_events_from_the_same_request() {
    let src = kernel("vec_load<f32x4>(x, tid_x() + 1u).x as f32");
    let calls = Cell::new(0);
    let actual = parse(&src, &|tokens| {
        calls.set(calls.get() + 1);
        assert_eq!(tokens[18].kind, K::Semi);
        Ok(reply(
            18,
            &[
                (E::Begin, 0),
                (E::Generic, 0),
                (E::Begin, 7),
                (E::Call, 7),
                (E::CloseCall, 9),
                (E::Number, 11),
                (E::Binary, 10),
                (E::End, 13),
                (E::CloseGeneric, 13),
                (E::Lane, 14),
                (E::Cast, 16),
                (E::End, 18),
            ],
        ))
    })
    .unwrap();
    assert_eq!(calls.get(), 1);
    assert_eq!(actual, parse_module_unresolved(&src, None).unwrap());
}

#[test]
fn earlier_semantic_errors_precede_incomplete_syntax() {
    for (expr, events, consumed) in [
        ("unknown[", vec![(E::Begin, 0), (E::Index, 0)], 2),
        (
            "abs() +",
            vec![(E::Begin, 0), (E::Call, 0), (E::CloseCall, 2)],
            4,
        ),
        ("-1u +", vec![(E::Begin, 0), (E::Negative, 0)], 4),
    ] {
        let src = kernel(expr);
        let expected = parse_module_unresolved(&src, None).unwrap_err();
        let actual = parse(&src, &|tokens| {
            let mut syntax = reply(consumed, &events);
            syntax.error = Some(ParseError::new(tokens[consumed].span, "late syntax error"));
            Ok(syntax)
        })
        .unwrap_err();
        assert_eq!(actual, expected, "{expr}");
    }
    let err = parse(&kernel("1"), &|tokens| {
        Err(ParseError::new(tokens[0].span, "parser failed"))
    })
    .unwrap_err();
    assert_eq!(err.message, "parser failed");
}

#[test]
fn invalid_replies_cannot_skip_operands_or_consume_the_delimiter() {
    let src = kernel("1 + 2 * 3");
    for events in [
        vec![],
        vec![(E::Begin, 0), (E::Number, 0), (E::End, 5)],
        vec![(E::Begin, 0), (E::Number, 4), (E::End, 5)],
        vec![
            (E::Begin, 0),
            (E::Number, 0),
            (E::Number, 4),
            (E::Binary, 1),
            (E::End, 5),
        ],
        vec![(E::Begin, 0), (E::Number, 0), (E::Binary, 1), (E::End, 5)],
        vec![(E::Begin, 0), (E::Number, 2), (E::Number, 0), (E::End, 5)],
        vec![(E::Begin, 0), (E::Number, usize::MAX), (E::End, 5)],
    ] {
        assert!(parse(&src, &|_| Ok(reply(5, &events))).is_err());
    }
    let src = kernel("1");
    let events = [(E::Begin, 0), (E::Number, 0), (E::End, 1)];
    for width in [0, 2, usize::MAX] {
        assert!(parse(&src, &|_| Ok(reply(width, &events))).is_err());
    }
    let extra = [events.as_slice(), &[(E::Number, 0)]].concat();
    assert!(parse(&src, &|_| Ok(reply(1, &extra))).is_err());
}
