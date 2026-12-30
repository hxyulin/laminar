//! Version 16 block dispatch and complete leaf statements.
use laminar_core::lang::parser::{
    BlockContext::{Block, Lane, Top},
    BlockHead,
};

use super::{PARSER, compile, stub, tokenize};

#[test]
fn complete_calls_stop_before_the_next_statement() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for src in [
        "sync(cta, shared);",
        "sync(warp, none,);",
        "sync(cluster, global, mem_only);",
        "pdl_wait();",
        "pdl_trigger();",
        "async_commit();",
        "async_wait(1 + (2 * 3));",
        r#"comment("}λ");"#,
    ] {
        let tokens = tokenize(src)?;
        let full = tokenize(&format!("{src} let x = tid_x(); }}"))?;
        let reply = parser.parse_block(&tokens, Top)?;
        assert_eq!(reply.consumed, tokens.len() - 1);
        assert_eq!(parser.parse_block(&full, Block)?, reply);
    }
    for (src, head) in [
        ("let view = TileView::from_global", BlockHead::TileView),
        ("let mut view = other;", BlockHead::Let),
        ("copy_tile(", BlockHead::CopyTileSugar),
        ("copy_tile<", BlockHead::CopyTile),
        ("mma_accum(", BlockHead::MmaAccumSugar),
        ("mma_accum<", BlockHead::MmaAccum),
        ("frag_store(", BlockHead::FragStoreSugar),
        ("frag_store<", BlockHead::FragStore),
        ("comment[0u] = x;", BlockHead::IndexedStore),
        ("comptime = x;", BlockHead::Assign),
    ] {
        let reply = parser.parse_block(&tokenize(src)?, Top)?;
        assert_eq!(reply.head, head);
        assert_eq!(reply.consumed, 0);
    }
    Ok(())
}

#[test]
fn malformed_replies_cannot_change_context_or_skip_statements() -> anyhow::Result<()> {
    let cases: &[(&str, &[u32])] = &[
        ("let x = 0;", &[15, 1, 0, 0, 3, 0]),
        ("let x = 0;", &[16, 1, 0, 0, 3]),
        ("let x = 0;", &[16, 2, 0, 0, 3, 0]),
        ("let x = 0;", &[16, 1, 0, 0, 3, 1]),
        ("let x = 0;", &[16, 1, 0, 0, 2, 0]),
        ("copy_tile(", &[16, 1, 0, 0, 15, 0]),
        ("pdl_wait(); x = 1;", &[16, 8, 0, 0, 9, 0]),
        ("pdl_wait();", &[16, 4, 0, 0, 10, 0]),
        ("sync(cta, shared);", &[16, 7, 0, 0, 8, 0, 32, 4, 31, 2]),
        (
            "sync(cta, shared);",
            &[16, 7, 0, 0, 8, 0, 31, 2, 32, 4, 33, 6],
        ),
        ("sync(", &[16, 2, 0, 0, 8, 0, 31, 2, 32, 4]),
        ("async_wait(1);", &[16, 5, 0, 0, 13, 0, 34, u32::MAX]),
        ("comment(1);", &[16, 5, 0, 0, 28, 0, 35, 2]),
        ("x[0] = 1;", &[16, 1, 0, 0, 29, 0]),
    ];
    for &(src, reply) in cases {
        let err = stub(reply)?.parse_block(&tokenize(src)?, Top).unwrap_err();
        assert!(
            err.message.contains("invalid Laminar parser reply"),
            "{src} {err:?}"
        );
    }
    let err = stub(&[16, 4, 0, 0, 9, 0])?
        .parse_block(&tokenize("pdl_wait();")?, Lane)
        .unwrap_err();
    assert!(err.message.contains("invalid Laminar parser reply"));
    Ok(())
}
