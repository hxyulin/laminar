//! Check the memory event protocol independently of typed BlockIR construction.
use laminar_core::lang::parser::{BlockMemoryEvent as E, BlockMemoryRequest as R};

use super::{PARSER, compile, stub, tokenize};

#[test]
fn copy_operands_and_options_end_at_the_first_semicolon() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let src = r#"async_copy(s[i], x[f(j) + 2], 2 * 4, align=static(8), label="copy",);"#;
    let tokens = tokenize(src)?;
    let reply = parser.parse_block_memory(&tokens, R::AsyncCopy)?;
    assert_eq!(reply.error, None);
    assert_eq!(reply.consumed, tokens.len() - 1);
    let [
        (E::Head, 0),
        (E::Buffer, 2),
        (E::Expr(dst), 4),
        (E::Buffer, 7),
        (E::Expr(src_index), 9),
        (E::Bytes, 17),
        (E::Option, 21),
        (E::Option, 28),
        (E::Semi, 33),
    ] = reply.events.as_slice()
    else {
        panic!("{reply:?}");
    };
    assert_eq!(*dst, parser.parse_block_expr(&tokenize("i")?)?);
    assert_eq!(*src_index, parser.parse_block_expr(&tokenize("f(j) + 2")?)?);
    for tail in [" async_commit();", " x[0] = 3;", " }"] {
        assert_eq!(
            reply,
            parser.parse_block_memory(&tokenize(&format!("{src}{tail}"))?, R::AsyncCopy)?
        );
    }
    Ok(())
}

#[test]
fn failed_arguments_keep_the_typed_prefix_and_error_location() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (src, req, at) in [
        ("async_copy(s[0], x[i],", R::AsyncCopy, 12),
        ("atomic_add(global, y[i], 1) -> ;", R::AtomicAdd, 12),
        ("store<f32>(global, y, i, 1, align=static());", R::Store, 17),
        ("y[i] = x[n + ];", R::IndexedStore, 9),
    ] {
        let tokens = tokenize(src)?;
        let reply = parser.parse_block_memory(&tokens, req)?;
        assert_eq!(reply.consumed, at, "{src} {reply:?}");
        assert_eq!(reply.error.as_ref().unwrap().span, tokens[at].span);
        match req {
            R::AsyncCopy => assert_eq!(reply.events.last(), Some(&(E::Bytes, at))),
            R::Store => assert_eq!(reply.events.last(), Some(&(E::Option, 13))),
            R::IndexedStore => {
                let Some((E::Expr(value), 5)) = reply.events.last() else {
                    panic!("{reply:?}")
                };
                assert_eq!(value.error, reply.error);
            }
            _ => assert!(matches!(reply.events.last(), Some((E::Expr(_), 9)))),
        }
    }
    Ok(())
}

#[test]
fn invalid_memory_events_do_not_fall_back() -> anyhow::Result<()> {
    let cases: &[&[u32]] = &[
        &[18, 4, 0, 0, 31, 0, 1, 2, 3, 2, 2, 3, 38, 3],
        &[19, 4, 0, 0, 1, 2, 3, 2, 2, 3, 38, 3],
        &[19, 4, 0, 0, 31, 0, 1, 2, 3, 2, 2, 3],
        &[19, 4, 0, 0, 31, 0, 1, 2, 3, 2, 2, 3, 38, 2],
        &[19, 4, 0, 0, 31, 0, 1, 2, 3, 2, 2, 3, 38, u32::MAX],
        &[19, 4, 0, 0, 31, 0, 1, 2, 3, 2, 2, 3, 37, 3],
        &[19, 4, 0, 0, 31, 0, 35, 2, 38, 3],
        &[19, 4, 0, 0, 31, 0, 1, 2, 3, 2, 38, 3],
        &[19, 4, 0, 0, 31, 0, 1, 2, 3, 2, 2, 3, 38],
        &[19, 4, 0, 3, 31, 0, 1, 2, 3, 2, 2, 3, 38, 3],
        &[19, 4, 42, 4, 31, 0],
    ];
    for &words in cases {
        let err = stub(words)?
            .parse_block_memory(&tokenize("x = 1;")?, R::Assign)
            .unwrap_err();
        assert!(
            err.message.contains("invalid Laminar parser reply"),
            "{words:?}: {err:?}"
        );
    }
    Ok(())
}
