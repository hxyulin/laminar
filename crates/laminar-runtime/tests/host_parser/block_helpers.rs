//! Check wire boundaries independently of name resolution and inlining.
use laminar_core::lang::parser::{BlockHelperEvent as E, BlockHelperRequest as R};

use super::{PARSER, compile, stub, tokenize};

#[test]
fn qualified_call_and_return_boundaries() -> anyhow::Result<()> {
    let p = compile(PARSER)?;
    let expr = |s: &str| -> anyhow::Result<_> { Ok(E::Expr(p.parse_block_expr(&tokenize(s)?)?)) };
    let call = p.parse_block_helpers(&tokenize("a::f(x, y + 1,); next")?, R::Call)?;
    assert_eq!(call.consumed, 13);
    assert_eq!(call.error, None);
    assert_eq!(
        call.events,
        [
            (E::Call, 0),
            (E::Member, 3),
            (E::Open, 4),
            (expr("x")?, 5),
            (expr("y + 1")?, 7),
            (E::Close, 11),
            (E::Semi, 12)
        ]
    );
    let rollback = p.parse_block_helpers(&tokenize("f() + 1")?, R::Call)?;
    assert_eq!(rollback.consumed, 3);
    assert_eq!(rollback.events, [(E::Call, 0), (E::Open, 1), (E::Close, 2)]);
    for mode in [R::Value, R::Void] {
        let ret = p.parse_block_helpers(&tokenize("return f(x); }")?, mode)?;
        assert_eq!(
            ret.events,
            [(E::Return, 0), (expr("f(x)")?, 1), (E::Semi, 5)]
        );
        let skip = p.parse_block_helpers(&tokenize("a[b[i]] = x; }")?, mode)?;
        assert_eq!(skip.events, [(E::Statement, 0)]);
    }
    let tail = p.parse_block_helpers(&tokenize("f(x) }")?, R::Value)?;
    assert_eq!(tail.events, [(expr("f(x)")?, 0), (E::End, 4)]);
    let missing = p.parse_block_helpers(&tokenize("return x }")?, R::Void)?;
    assert_eq!(missing.events, [(E::Return, 0), (expr("x")?, 1)]);
    assert!(missing.error.is_some());
    Ok(())
}

#[test]
fn reject_invalid_helper_events() -> anyhow::Result<()> {
    for (s, mode, words) in [
        (
            "f();",
            R::Call,
            &[21, 4, 0, 0, 31, 0, 33, 1, 34, 2, 35, 3][..],
        ),
        ("f();", R::Call, &[22, 4, 0, 0, 31, 0, 34, 2, 35, 3]),
        ("f(x);", R::Call, &[22, 5, 0, 0, 31, 0, 33, 1, 34, 3, 35, 4]),
        ("f();", R::Call, &[22, 4, 0, 0, 31, 0, 33, 1, 34, 2]),
        ("f();", R::Call, &[22, 4, 0, 0, 38, 0]),
        ("return;", R::Value, &[22, 2, 0, 0, 36, 0]),
        ("x;", R::Void, &[22, 2, 0, 0, 36, 0, 35, 1]),
        ("x }", R::Void, &[22, 2, 0, 0, 1, 0, 6, 0, 2, 1, 37, 1]),
        ("x }", R::Value, &[22, 2, 0, 0, 1, 0, 6, 0, 2, 1, 37, 2]),
        ("x }", R::Value, &[22, 1, 25, 1, 1, 0, 6, 0, 2, 1]),
        ("x }", R::Value, &[22, 1, 0, 0, 38, u32::MAX]),
    ] {
        assert!(
            stub(words)?
                .parse_block_helpers(&tokenize(s)?, mode)
                .is_err(),
            "{words:?}"
        );
    }
    Ok(())
}
