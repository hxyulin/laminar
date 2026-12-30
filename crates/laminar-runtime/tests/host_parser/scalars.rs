//! Scalar syntax protocol checks independent of AST assembly.
use laminar_core::lang::{
    V2Registry,
    parser::{
        ScalarEvent as E,
        ScalarRequest::{Map, ReduceRows, ValueBody, VoidBody},
    },
};

use super::{PARSER, compile, parse_module_unresolved, stub, tokenize};

#[test]
fn malformed_scalar_fragments_are_terminal() -> anyhow::Result<()> {
    let registry = V2Registry::default();
    let cases: &[(&str, &[u32])] = &[
        ("{}", &[11, 2, 0, 0, 3, 0, 4, 1]),
        ("{}", &[12, 2, 0]),
        ("{}", &[12, 2, 0, 1, 3, 0, 4, 1]),
        ("{}", &[12, 0, 0, 0]),
        ("{}", &[12, 3, 0, 0, 3, 0, 4, 1]),
        ("{}", &[12, 2, 0, 0, 3, 0, 4]),
        ("{}", &[12, 2, 0, 0, 3, 0]),
        ("{}", &[12, 2, 0, 0, 4, 1]),
        ("{}", &[12, 2, 0, 0, 36, 0, 4, 1]),
        ("{}", &[12, 2, 0, 0, 3, 1, 4, 1]),
        ("{}", &[12, 2, 0, 0, 3, u32::MAX, 4, 1]),
        ("{}", &[12, 2, 0, 0, 3, 0, 4, 2]),
        ("{}", &[12, 1, 29, 1]),
        ("{}", &[12, 1, 10, 1]),
        ("{}", &[12, 1, 14, 0]),
        ("{}", &[12, 1, 14, 2]),
        ("{}", &[12, 1, 14, 1, 4, 1]),
        ("{}", &[12, 1, 22, 0]),
        ("{ a = }", &[12, 2, 22, 1]),
        ("{ a b }", &[12, 3, 22, 1]),
        ("{ a }", &[12, 2, 22, 1, 20, 1]),
        ("{ 1 }", &[12, 3, 0, 0, 3, 0, 21, 1, 4, 2]),
        ("{ - 1 }", &[12, 4, 0, 0, 3, 0, 22, 1, 4, 3]),
        ("{ - 1.0 }", &[12, 2, 14, 2, 3, 0, 22, 1]),
        ("{ fake() }", &[12, 5, 0, 0, 3, 0, 15, 1, 4, 4]),
        ("{ a }", &[12, 3, 0, 0, 3, 0, 32, 1, 4, 2]),
        ("{ a }", &[12, 3, 0, 0, 3, 0, 34, 1, 4, 2]),
        ("{ a }", &[12, 3, 0, 0, 3, 0, 35, 1, 4, 2]),
        ("{ bf16 }", &[12, 3, 0, 0, 3, 0, 35, 1, 4, 2]),
        ("{ 1 < < 2 }", &[12, 6, 0, 0, 3, 0, 30, 2, 4, 5]),
        ("{ 1 >> 2 }", &[12, 6, 0, 0, 3, 0, 29, 2, 4, 5]),
        ("{ f16 }", &[12, 1, 26, 1]),
    ];
    for &(source, reply) in cases {
        let err = stub(reply)?
            .parse_scalar(&tokenize(source)?, ValueBody, &registry)
            .unwrap_err();
        assert!(
            err.message.starts_with("invalid Laminar parser reply"),
            "{source} {reply:?}: {err}"
        );
    }
    Ok(())
}

#[test]
fn qualified_statement_call_crosses_first_window() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let tokens = tokenize("i in 0..n { let a = 0; A::write(a); } next")?;
    let mut registry = V2Registry::default();
    let unknown = parser.parse_scalar(&tokens, Map, &registry)?;
    assert_eq!(unknown.error.unwrap().span, tokens[12].span);
    assert_eq!(unknown.consumed, 13);

    // The initial 16 tokens end just before the opening parenthesis.
    let mut module = parse_module_unresolved("fn write(x: f32) -> f32 { x }", None)?;
    registry
        .codec_methods
        .insert("A::write".to_owned(), module.functions.remove(0));
    let syntax = parser.parse_scalar(&tokens, Map, &registry)?;
    assert_eq!(syntax.error, None);
    assert_eq!(syntax.consumed, tokens.len() - 2);
    assert!(syntax.events.contains(&(E::StatementCall, 12)));
    assert!(syntax.events.contains(&(E::EndStatementCall, 18)));

    let missing_semi = tokenize("{ A::write(a) }")?;
    let syntax = parser.parse_scalar(&missing_semi, VoidBody, &registry)?;
    assert_eq!(syntax.error.unwrap().span, missing_semi[1].span);
    assert_eq!(syntax.consumed, missing_semi.len() - 2);
    Ok(())
}

#[test]
fn expression_tags_and_helper_tail_scan() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let registry = V2Registry::default();
    let tokens = tokenize("{ a + (1u16 << x) - (2 i8 >> y) + round_to(bf16, -0.5) }")?;
    let syntax = parser.parse_scalar(&tokens, ValueBody, &registry)?;
    assert_eq!(syntax.error, None);
    assert_eq!(syntax.consumed, tokens.len() - 1);
    for event in [
        (E::Tail, 1),
        (E::Shift, 6),
        (E::Shift, 14),
        (E::Round, 21),
        (E::NegativeFloat, 23),
    ] {
        assert!(
            syntax.events.contains(&event),
            "{event:?} missing in {:?}",
            syntax.events
        );
    }

    let tokens = tokenize("r in 0..rows, c in 0..cols { let x = 1\nu16; }")?;
    let syntax = parser.parse_scalar(&tokens, ReduceRows, &registry)?;
    let error = syntax.error.unwrap();
    assert_eq!(error.span.line, 2);
    assert_eq!(error.message, "expected `;`, found identifier `u16`");
    assert!(syntax.events.contains(&(E::Axis, 7)));
    assert!(syntax.events.contains(&(E::Int, 17)));
    Ok(())
}
