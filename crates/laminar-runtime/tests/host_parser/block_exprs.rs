//! Check the saved expression protocol separately from BlockIR construction.
use laminar_core::lang::parser::BlockExprEvent as E;

use super::{PARSER, compile, stub, tokenize};

#[test]
fn operators_are_postfix_and_stop_before_the_following_statement() -> anyhow::Result<()> {
    let p = compile(PARSER)?;
    let expr = "x[i] + 2 * 3";
    let tokens = tokenize(expr)?;
    let reply = p.parse_block_expr(&tokens)?;
    assert!(reply.error.is_none());
    assert_eq!(reply.consumed, tokens.len() - 1);
    assert_eq!(
        reply.events,
        [
            (E::Begin, 0),
            (E::Index, 0),
            (E::Begin, 2),
            (E::Name, 2),
            (E::End, 3),
            (E::CloseIndex, 3),
            (E::Number, 5),
            (E::Number, 7),
            (E::Binary, 6),
            (E::Binary, 4),
            (E::End, 8)
        ]
    );
    for suffix in ["; let x = 2;", "..n", ", f(x)", ")", "]", " {"] {
        let more = tokenize(&format!("{expr}{suffix}"))?;
        assert_eq!(p.parse_block_expr(&more)?, reply, "{suffix}");
    }
    Ok(())
}

#[test]
fn suffixes_and_shift_pairs_preserve_source_locations() -> anyhow::Result<()> {
    let p = compile(PARSER)?;
    for (src, count) in [
        ("1 f32", 2),
        ("1\nf32", 1),
        ("0xFi32", 2),
        ("0 xFi32", 1),
        ("0.25 bf16", 2),
        ("0.25\nbf16", 1),
        ("n>>2u", 5),
        ("n<<2", 4),
    ] {
        let parsed = p.parse_block_expr(&tokenize(src)?)?;
        assert_eq!(parsed.error, None, "{src}");
        assert_eq!(parsed.consumed, count, "{src}");
    }
    for src in ["n < < 2", "n >\n> 2"] {
        let parsed = p.parse_block_expr(&tokenize(src)?)?;
        assert!(parsed.error.is_some(), "{src}");
        assert_eq!(parsed.consumed, 2, "{src}");
    }
    Ok(())
}

#[test]
fn broken_expression_replies_are_terminal() -> anyhow::Result<()> {
    let cases: &[&[u32]] = &[
        &[16, 3, 0, 0, 1, 0, 3, 0, 3, 2, 10, 1, 2, 3],
        &[17, 3, 0, 0, 1, 0, 3, 0, 3, 2, 10, 1, 2],
        &[17, 3, 0, 0, 1, 0, 3, 0, 3, 2, 10, 1, 2, 2],
        &[17, 3, 0, 0, 1, 0, 3, 0, 3, 2, 2, 3],
        &[17, 3, 0, 0, 1, 0, 3, 0, 10, 1, 2, 3],
        &[17, 3, 0, 0, 1, 0, 3, 0, 3, u32::MAX, 10, 1, 2, 3],
        &[17, 3, 0, 0, 1, 0, 3, 0, 3, 2, 10, 2, 2, 3],
        &[17, 3, 0, 0, 1, 0, 3, 0, 3, 2, 10, 1],
        &[17, 3, 0, 0, 1, 0, 6, 0, 2, 3],
        &[17, 3, 0, 0, 1, 0, 1, 1, 3, 2, 2, 3],
        &[17, 3, 0, 0, 3, 0, 2, 3],
        &[17, 3, 0, 1, 1, 0, 3, 0, 2, 3],
        &[17, 0, 99, 0, 1, 0],
    ];
    for &words in cases {
        let error = stub(words)?
            .parse_block_expr(&tokenize("1+2")?)
            .unwrap_err();
        assert!(
            error.message.contains("invalid Laminar parser reply"),
            "{words:?}: {error:?}"
        );
    }
    Ok(())
}
