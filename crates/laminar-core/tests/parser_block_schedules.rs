//! Check the boundary between schedule events and the launch expression evaluators.

use laminar_core::lang::{
    LamModule, ParseError,
    lexer::{TokenKind, tokenize},
    parser::{
        Frontend, ScheduleEvent as E, ScheduleRequest, ScheduleSyntax, parse_module_unresolved,
        parse_module_unresolved_with_frontend,
    },
};

fn parse(
    source: &str,
    consumed: usize,
    events: &[(E, usize)],
    partial: bool,
) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(
        source,
        None,
        Frontend {
            schedules: Some(&|tokens, request| {
                assert_eq!(request, ScheduleRequest::Block);
                assert_eq!(tokens.last().unwrap().kind, TokenKind::Eof);
                Ok(ScheduleSyntax {
                    consumed,
                    events: events.to_vec(),
                    error: partial.then(|| ParseError::new(tokens[consumed].span, "later issue")),
                })
            }),
            ..Frontend::new(&tokenize)
        },
    )
}

#[test]
fn expression_boundaries_and_following_fields_must_match() {
    let source = "kernel k() { block {} schedule { threads: 8 + 8; pdl_trigger: early_stage(1) } }";
    let events = [
        (E::Open, 0),
        (E::Field, 1),
        (E::Expr, 3),
        (E::EndExpr, 6),
        (E::Field, 7),
        (E::Value, 9),
        (E::Expr, 11),
        (E::EndExpr, 12),
        (E::EndValue, 12),
        (E::Close, 13),
    ];
    let reference = parse_module_unresolved(source, None).unwrap();
    assert_eq!(parse(source, 14, &events, false).unwrap(), reference);
    for index in 0..events.len() {
        let mut altered = events;
        altered[index].1 += 1;
        assert!(parse(source, 14, &altered, false).is_err(), "{index}");
        let mut missing = events.to_vec();
        missing.remove(index);
        assert!(parse(source, 14, &missing, false).is_err(), "{index}");
    }
    for size in [0, 13, 15, usize::MAX] {
        assert!(parse(source, size, &events, false).is_err());
    }
}

#[test]
fn earlier_expression_errors_precede_a_later_syntax_error() {
    for (body, end) in [
        ("threads: 1 2; ?", 5),
        ("min_blocks: 1 / 0, ?", 6),
        ("cluster: missing(1), ?", 7),
    ] {
        let source = format!("kernel k() {{ block {{}} schedule {{ {body} }} }}");
        let events = [(E::Open, 0), (E::Field, 1), (E::Expr, 3), (E::EndExpr, end)];
        let expected = parse_module_unresolved(&source, None).unwrap_err();
        assert_eq!(
            parse(&source, end + 1, &events, true).unwrap_err(),
            expected
        );
    }
}
