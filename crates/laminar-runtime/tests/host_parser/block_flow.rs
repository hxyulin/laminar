//! Check offsets and validation independently of the typed reader.
use laminar_core::lang::parser::{BlockExprEvent, BlockFlowEvent as E, BlockFlowRequest as R};

use super::{PARSER, compile, stub, tokenize};

#[test]
fn loop_subexpressions_have_local_offsets() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = "i: u32 in (0)..x[n] step (n << 1u) unroll 2 * 3 {";
    let tokens = tokenize(source)?;
    let reply = parser.parse_block_flow(&tokens, R::For)?;
    assert_eq!(reply.error, None);
    assert_eq!(reply.consumed, tokens.len() - 1);
    let [
        (E::Var, 0),
        (E::Type, 2),
        (E::Expr(start), 4),
        (E::Expr(end), 9),
        (E::Step, 13),
        (E::Expr(step), 14),
        (E::Unroll, _),
        (E::Factor, _),
        (E::Body, _),
    ] = reply.events.as_slice()
    else {
        panic!("{reply:?}");
    };
    for (expr, src) in [(start, "(0)"), (end, "x[n]"), (step, "(n << 1u)")] {
        assert_eq!(*expr, parser.parse_block_expr(&tokenize(src)?)?);
    }
    for tail in [" }", " let k = x[i]; } else {}"] {
        assert_eq!(
            reply,
            parser.parse_block_flow(&tokenize(&format!("{source}{tail}"))?, R::For)?
        );
    }
    Ok(())
}

#[test]
fn early_return_and_expression_diagnostics_keep_original_sites() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let tokens = tokenize("n == 0 { return; } else {}")?;
    let reply = parser.parse_block_flow(&tokens, R::UniformIf)?;
    assert_eq!(reply.consumed, 7);
    assert_eq!(reply.error.unwrap().span, tokens[4].span);
    assert_eq!(reply.events.last(), Some(&(E::Return, 4)));
    let tokens = tokenize("i in 0..n step (x + ) {")?;
    let reply = parser.parse_block_flow(&tokens, R::For)?;
    let Some((E::Expr(step), 7)) = reply.events.last() else {
        panic!("{reply:?}");
    };
    assert_eq!(step.events.first(), Some(&(BlockExprEvent::Begin, 0)));
    assert_eq!(step.error, reply.error);
    assert_eq!(step.error.as_ref().unwrap().span, tokens[10].span);
    Ok(())
}

#[test]
fn corrupt_flow_replies_are_terminal() -> anyhow::Result<()> {
    let cases: &[&[u32]] = &[
        &[17, 2, 0, 0, 1, 0, 6, 0, 2, 1, 37, 1],
        &[18, 2, 0, 0],
        &[18, 2, 0, 0, 1, 0, 6, 0, 2, 1],
        &[18, 2, 0, 0, 1, 0, 6, 0, 37, 1],
        &[18, 2, 0, 0, 1, 0, 6, 0, 2, 1, 37, 0],
        &[18, 2, 0, 0, 1, 0, 6, 0, 2, 1, 37, u32::MAX],
        &[18, 2, 0, 0, 1, 0, 6, 0, 2, u32::MAX, 37, 1],
        &[18, 2, 0, 0, 1, 0, 6, 0, 2, 1, 38, 1],
        &[18, 1, 1, 1, 1, 0, 6, 0, 2, 1],
        &[18, 1, 29, 0],
        &[18, 1, 33, 1],
    ];
    for &words in cases {
        let error = stub(words)?
            .parse_block_flow(&tokenize("n {")?, R::UniformIf)
            .unwrap_err();
        assert!(
            error.message.contains("invalid Laminar parser reply"),
            "{words:?}: {error:?}"
        );
    }
    Ok(())
}
