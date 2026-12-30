//! The schedule decoder checks the envelope before semantic resolution.
use laminar_core::lang::parser::{
    ScheduleEvent as E,
    ScheduleRequest::{self, Block, Tile},
};

use super::{PARSER, compile, stub, tokenize};

#[test]
fn schedule_events_end_at_the_matching_brace() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (request, source) in [
        (
            Tile,
            "{ threads: 32, tile: Tile<1, 2, 3>, bind(i, dim = thread_x); }",
        ),
        (
            Block,
            "{ threads: if true { 32 } else { 64 }, grid: [2, 1, 1] }",
        ),
    ] {
        let tokens = tokenize(source)?;
        let end = tokens.len() - 1;
        let schedule = parser.parse_schedule(&tokens, request)?;
        assert_eq!(schedule.error, None);
        assert_eq!(schedule.consumed, end);
        assert_eq!(schedule.events.first(), Some(&(E::Open, 0)));
        assert_eq!(schedule.events.last(), Some(&(E::Close, end - 1)));
        let extended = tokenize(&format!("{source} tune {{}} }}"))?;
        assert_eq!(parser.parse_schedule(&extended, request)?, schedule);
    }
    Ok(())
}

#[test]
fn malformed_schedule_replies_are_terminal() -> anyhow::Result<()> {
    let cases: &[(ScheduleRequest, &str, &[u32])] = &[
        (Tile, "{}", &[13, 2, 0, 0, 1, 0, 2, 1]),
        (Tile, "{}", &[14, 2, 0, 1, 1, 0, 2, 1]),
        (Block, "{}", &[14, 2, 0, 0, 1, 0, 2]),
        (Tile, "{}", &[14, 2, 0, 0, 1, 0, 2, 1, 2, 1]),
        (Block, "{}", &[14, 2, 0, 0, 1, 0, 3, u32::MAX, 2, 1]),
        (Block, "{}", &[14, 3, 0, 0, 1, 0, 2, 2]),
        (Tile, "{}", &[14, 2, 0, 0, 1, 0, 11, 1, 2, 1]),
        (Tile, "{}", &[14, 1, 2, 1, 1, 0]),
        (Block, "{ bind(x); }", &[14, 7, 0, 0, 1, 0, 4, 1, 2, 6]),
        (Tile, "{ x: 1 }", &[14, 5, 0, 0, 1, 0, 7, 3, 3, 1, 2, 4]),
        (Tile, "{ x: 1 }", &[14, 5, 0, 0, 1, 0, 3, 1, 7, 2, 2, 4]),
    ];
    for &(request, source, words) in cases {
        let err = stub(words)?
            .parse_schedule(&tokenize(source)?, request)
            .unwrap_err();
        assert!(
            err.message.contains("invalid"),
            "{source} {words:?} {err:?}"
        );
    }
    Ok(())
}
