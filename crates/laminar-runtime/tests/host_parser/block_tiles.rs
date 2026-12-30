//! Exercise the wire protocol independently of typed resolution.
use laminar_core::lang::parser::{BlockTileEvent as E, BlockTileRequest as R};

use super::{PARSER, compile, stub, tokenize};

#[test]
fn fragment_dimensions_and_matrix_body_boundaries() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let decl = tokenize("frag_zero a: frag<f32, 2 * 4, 8>; another")?;
    let reply = parser.parse_block_tiles(&decl, R::FragZero)?;
    assert_eq!(reply.consumed, 14);
    assert_eq!(reply.error, None);
    assert_eq!(
        reply.events,
        [
            (E::Head, 0),
            (E::Ident, 1),
            (E::Ident, 5),
            (E::Constant, 7),
            (E::Constant, 11),
            (E::Semi, 13)
        ]
    );
    let tail = tokenize("guard x else { nested(); } label \"tail\";")?;
    let reply = parser.parse_block_tiles(&tail, R::MmaClause)?;
    assert_eq!(reply.error, None);
    assert_eq!(reply.consumed, 4);
    assert_eq!(
        reply.events,
        [
            (E::Guard, 0),
            (E::Expr(parser.parse_block_expr(&tokenize("x")?)?), 1),
            (E::Open, 3)
        ]
    );
    Ok(())
}

#[test]
fn missing_dimension_retains_its_marker() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let decl = tokenize("frag_zero a: frag<f32, 8,")?;
    let reply = parser.parse_block_tiles(&decl, R::FragZero)?;
    assert_eq!(reply.consumed, 9);
    assert_eq!(reply.error.unwrap().span, decl[9].span);
    assert_eq!(reply.events.last(), Some(&(E::Constant, 9)));
    Ok(())
}

#[test]
fn malformed_tile_events_are_rejected() -> anyhow::Result<()> {
    let tokens = tokenize("mma_tile<8,8,8>(a,b) fast { }")?;
    let cases: &[&[u32]] = &[
        &[19, 14, 0, 0, 31, 0, 39, 12, 41, 13],
        &[20, 14, 0, 0, 39, 12, 41, 13],
        &[20, 14, 0, 0, 31, 0, 39, 12],
        &[20, 14, 0, 0, 31, 0, 37, 12, 41, 13],
        &[20, 14, 0, 0, 31, 0, 39, 12, 42, 13],
        &[20, 14, 0, 0, 31, 0, 39, 12, 41, u32::MAX],
        &[20, 14, 0, 0, 31, 0, 33, 4, 33, 2, 41, 13],
        &[20, 14, 0, 0, 31, 0, 33, 4, 33, 4, 41, 13],
        &[20, 14, 0, 0, 31, 0, 41, 13, 32],
        &[20, 14, 31, 14, 31, 0, 39, 12, 41, 13],
        &[20, 9, 34, 8, 31, 0],
        &[20, 9, 39, 9, 31, 0],
    ];
    for &words in cases {
        let err = stub(words)?
            .parse_block_tiles(&tokens, R::MmaTile)
            .unwrap_err();
        assert!(
            err.message.contains("invalid Laminar parser reply"),
            "{words:?}: {err:?}"
        );
    }
    Ok(())
}
