//! Validate the wire format independently of end-to-end template expansion.

use super::{PARSER, compile, stub};
use laminar_core::lang::{
    ComptimeValue as V,
    lexer::tokenize,
    parser::{BranchTest, ExpansionDecision as D, ExpansionRequest as R, ExpansionStep as S},
};

#[test]
fn binding_table_keeps_distinct_slots_on_collisions() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    // With three bindings these one-byte names all hash to 5 modulo 6.
    let mut tokens = tokenize("M A G S")?;
    tokens.pop();
    let names = ["A", "G", "M"];
    assert_eq!(
        parser.plan_expansion(R::Scan(&tokens, &names))?,
        D::Steps(vec![S::Bound(2), S::Bound(0), S::Bound(1), S::Copy])
    );
    assert_eq!(parser.plan_expansion(R::Scan(&[], &[]))?, D::Steps(vec![]));
    for bad in [&["B", "A"][..], &["A", "A"], &["1"], &["bad\0name"]] {
        assert!(parser.plan_expansion(R::Scan(&tokens, bad)).is_err());
    }
    Ok(())
}

#[test]
fn branch_selection_keeps_target_arms_until_lowering() -> anyhow::Result<()> {
    use laminar_core::lang::parser::BranchAction::{Defer, Else, ElseDefer, Inline, Skip};
    let parser = compile(PARSER)?;
    for taken in [false, true] {
        for (test, plain, deferred_action) in [
            (BranchTest::False, Skip, Skip),
            (BranchTest::True, Inline, Else),
            (BranchTest::Target, Defer, ElseDefer),
            (BranchTest::Else, Inline, Else),
        ] {
            for (deferred, expected) in [(false, plain), (true, deferred_action)] {
                let decision = parser.plan_expansion(R::Branch {
                    taken,
                    deferred,
                    test,
                })?;
                assert_eq!(decision, D::Branch(if taken { Skip } else { expected }));
            }
        }
    }
    Ok(())
}

#[test]
fn malformed_requests_cannot_plan_a_partial_expansion() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for bad in [
        &[255, 82][..],
        &[255, 82, 3],
        &[255, 82, 0, 0, 0, 0, 0],
        &[255, 82, 0, 1, 0, 0, 0, 0],
        &[255, 82, 0, 1, 0, 0, 0, 2, 0],
        &[255, 82, 0, 2, 0, 0, 0, 1, 65, 0, 1, 65, 0, 0],
        &[255, 82, 0, 2, 0, 0, 0, 1, 66, 0, 1, 65, 0, 0],
        &[255, 82, 1, 2, 1, 0, 0, 0, 1, 1],
        &[255, 82, 2, 0, 0],
        &[255, 82, 2, 2, 0, 0],
        &[255, 82, 2, 0, 2, 0],
        &[255, 82, 2, 0, 0, 4],
    ] {
        assert!(parser.run(bad).unwrap_err().contains("414"), "{bad:?}");
    }
    Ok(())
}

#[test]
fn malformed_replies_cannot_change_token_counts_or_integer_signs() -> anyhow::Result<()> {
    let tokens = tokenize("N")?;
    let scan = R::Scan(&tokens[..1], &["M", "N"]);
    let branch = R::Branch {
        taken: false,
        deferred: false,
        test: BranchTest::True,
    };
    for (request, reply) in [
        (scan, &[28, 0, 1, 2][..]),
        (scan, &[29, 0]),
        (scan, &[29, 0, 1]),
        (scan, &[29, 0, 0, 0, 0, 0]),
        (scan, &[29, 0, 1, 0]),
        (scan, &[29, 0, 1, 1]),
        (scan, &[29, 0, 7, 3]),
        (scan, &[29, 0, 0, 2]),
        (scan, &[29, 0, 8, 0]),
        (R::Emit(&V::Int(1)), &[29, 1, 17, 1, 0, 0, 0, 0, 0, 0, 0]),
        (R::Emit(&V::Int(-2)), &[29, 1, 17, 1, 0, 0, 0, 0, 0, 0, 0]),
        (R::Emit(&V::Int(0)), &[29, 1, 2, 0, 0, 0, 0, 0, 0, 0]),
        (R::Emit(&V::Str("s".into())), &[29, 1, 1, 115]),
        (R::Emit(&V::Str("s".into())), &[29, 1, 4, 255]),
        (R::Emit(&V::Ident("n".into())), &[29, 1, 1, 78]),
        (R::Emit(&V::Bool(false)), &[29, 1, 1, 116, 114, 117, 101]),
        (branch, &[29, 2, 5]),
        (branch, &[29, 2, 1, 0]),
    ] {
        assert!(stub(reply)?.plan_expansion(request).is_err(), "{reply:?}");
    }
    Ok(())
}
