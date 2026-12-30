//! Shorthand events and boundaries, independently of typed resolution.
use laminar_core::lang::parser::{BlockViewEvent as E, BlockViewRequest as R};

use super::{PARSER, compile, stub, tokenize};

#[test]
fn view_arguments_and_subtile_offsets_are_embedded_trees() -> anyhow::Result<()> {
    let p = compile(PARSER)?;
    let expr = |s: &str| -> anyhow::Result<_> { Ok(E::Expr(p.parse_block_expr(&tokenize(s)?)?)) };
    let src = "TileView::from_global(x, n, cols=m + 2); next";
    let view = p.parse_block_views(&tokenize(src)?, R::TileView)?;
    assert_eq!(view.consumed, 16);
    assert_eq!(view.error, None);
    assert_eq!(
        view.events,
        [
            (E::Head, 0),
            (E::Ident, 3),
            (E::Ident, 5),
            (expr("n")?, 7),
            (E::Option, 9),
            (expr("m + 2")?, 11),
            (E::Semi, 15)
        ]
    );
    let src = "copy_tile(v.subtile(i, j, 2, 4), a, stages=2); next";
    let copy = p.parse_block_views(&tokenize(src)?, R::CopyTile)?;
    assert_eq!(copy.consumed, 22);
    assert_eq!(copy.error, None);
    assert_eq!(
        copy.events,
        [
            (E::Head, 0),
            (E::Subtile, 2),
            (expr("i")?, 6),
            (expr("j")?, 8),
            (E::Constant, 10),
            (E::Constant, 12),
            (E::Ident, 15),
            (E::Option, 17),
            (E::Constant, 19),
            (E::Semi, 21)
        ]
    );
    Ok(())
}

#[test]
fn shared_layout_and_incomplete_operands_keep_their_positions() -> anyhow::Result<()> {
    let p = compile(PARSER)?;
    let shared = p.parse_block_views(
        &tokenize("SharedTile<f32, 2, 4> align 16 offset 64;")?,
        R::SharedTile,
    )?;
    assert_eq!(shared.error, None);
    assert_eq!(
        shared.events,
        [
            (E::Head, 0),
            (E::Ident, 2),
            (E::Constant, 4),
            (E::Constant, 6),
            (E::Align, 8),
            (E::Constant, 9),
            (E::Offset, 10),
            (E::Constant, 11),
            (E::Semi, 12)
        ]
    );
    for (source, request, marker) in [
        ("SharedTile<f32, +", R::SharedTile, E::Constant),
        ("SharedTile<f32, 8, 1.2>;", R::SharedTile, E::Constant),
        (
            "copy_tile(a, v.subtile(0, 0), stages=",
            R::CopyTile,
            E::Constant,
        ),
        ("copy_tile(a,", R::CopyTile, E::Subtile),
        ("frag_store(f, v.subtile(0,0),", R::FragStore, E::Option),
        ("mma_accum(f, a,", R::MmaAccum, E::Ident),
    ] {
        let tokens = tokenize(source)?;
        let reply = p.parse_block_views(&tokens, request)?;
        assert_eq!(reply.error.unwrap().span, tokens[reply.consumed].span);
        assert_eq!(
            reply.events.last(),
            Some(&(marker, reply.consumed)),
            "{source}"
        );
    }
    Ok(())
}

#[test]
fn invalid_view_replies_are_terminal() -> anyhow::Result<()> {
    let tokens = tokenize("frag_zero();")?;
    let cases: &[&[u32]] = &[
        &[20, 4, 0, 0, 31, 0, 38, 3],
        &[21, 4, 0, 0, 38, 3],
        &[21, 4, 0, 0, 31, 0],
        &[21, 4, 0, 0, 31, 0, 38, 2],
        &[21, 4, 0, 0, 31, 0, 38, u32::MAX],
        &[21, 4, 0, 0, 31, 0, 33, 1, 38, 3],
        &[21, 4, 0, 0, 31, 0, 31, 0, 38, 3],
        &[21, 4, 0, 0, 31, 0, 38, 3, 38],
        &[21, 4, 21, 4, 31, 0],
        &[21, 3, 33, 3, 31, 0, 33, 3],
        &[21, 3, 31, 0, 31, 0],
        &[21, 3, 37, 3, 31, 0],
    ];
    for &words in cases {
        let err = stub(words)?
            .parse_block_views(&tokens, R::FragZero)
            .unwrap_err();
        assert!(
            err.message.contains("invalid Laminar parser reply"),
            "{words:?}: {err:?}"
        );
    }
    Ok(())
}
