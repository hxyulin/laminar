//! Request and reply checks independent of expression parsing.
use super::{PARSER, compile, stub};
use laminar_core::lang::{
    FnKind, FnParam, FnParamType,
    parser::{
        InlineBinding::{Alias, Temporary},
        InlineDecision as D, InlineRegion as R, InlineRequest, InlineUse as U,
    },
};

fn request(params: &[FnParam]) -> InlineRequest<'_> {
    InlineRequest {
        caller: R::Block,
        kind: FnKind::Inline,
        usage: U::Value,
        returns_value: true,
        depth: 0,
        params,
        variables: &[],
    }
}

fn formals() -> [FnParam; 4] {
    [
        FnParamType::Scalar("f32".into()),
        FnParamType::MutScalar("f32".into()),
        FnParamType::BufRef {
            space: "global".into(),
            elem: "f32".into(),
            mutable: false,
        },
        FnParamType::FragRef {
            elem: "f32".into(),
            rows: 8,
            cols: 8,
            mutable: true,
        },
    ]
    .map(|ty| FnParam {
        name: String::new(),
        ty,
    })
}

#[test]
fn planner_checks_arguments_in_declaration_order() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let params = formals();
    let mut r = request(&params);
    assert_eq!(parser.plan_inline(r)?, D::Arity);
    for i in 1..4 {
        let mut variables = [true; 4];
        variables[i..].fill(false);
        assert_eq!(
            parser.plan_inline(InlineRequest {
                variables: &variables,
                ..r
            })?,
            D::Reference(i)
        );
    }
    r.variables = &[true, true, true, true];
    for (kind, caller, region) in [
        (FnKind::Inline, R::Block, R::Lane),
        (FnKind::Inline, R::Lane, R::Lane),
        (FnKind::Comptime, R::Scalar, R::Scalar),
        (FnKind::Comptime, R::Block, R::Lane),
        (FnKind::Uniform, R::Block, R::Block),
    ] {
        assert_eq!(
            parser.plan_inline(InlineRequest { kind, caller, ..r })?,
            D::Expand {
                region,
                bindings: vec![Temporary, Alias, Alias, Alias]
            }
        );
    }
    Ok(())
}

#[test]
fn heads_precede_values_depth_and_arity() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let params = formals();
    let mut r = InlineRequest {
        caller: R::Lane,
        kind: FnKind::Uniform,
        usage: U::StatementHead,
        returns_value: false,
        depth: usize::MAX,
        ..request(&params)
    };
    assert_eq!(parser.plan_inline(r)?, D::Uniform);
    r.caller = R::Block;
    assert_eq!(parser.plan_inline(r)?, D::Head);
    r.usage = U::Value;
    assert_eq!(parser.plan_inline(r)?, D::Void);
    r.usage = U::Statement;
    assert_eq!(parser.plan_inline(r)?, D::Depth);
    r.depth = 16;
    assert_eq!(parser.plan_inline(r)?, D::Depth);
    r.depth = 15;
    assert_eq!(parser.plan_inline(r)?, D::Arity);
    Ok(())
}

#[test]
fn malformed_argument_streams_do_not_produce_decisions() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for bytes in [
        &[255, 76][..],
        &[255, 76, 1, 2, 0, 0, 0, 0, 1, 0],
        &[255, 76, 1, 2, 2, 0, 0, 5, 0, 1, 0],
        &[255, 76, 3, 2, 1, 0, 0, 1, 0, 3, 0],
        &[255, 76, 0, 1, 1, 1, 0, 0, 0],
        &[255, 76, 3, 1, 1, 0, 0, 1, 0, 1],
        &[255, 76, 3, 1, 1, 0, 0, 1, 0, 1, 0, 0],
    ] {
        assert!(
            parser.run(bytes).unwrap_err().contains("check 408 failed"),
            "{bytes:?}"
        );
    }
    Ok(())
}

#[test]
fn malformed_plans_are_terminal() -> anyhow::Result<()> {
    let params = formals();
    let r = InlineRequest {
        variables: &[false],
        ..request(&params[..1])
    };
    for words in [
        &[23, 0, 0, 3, 1][..],
        &[24, 0, 0, 0],
        &[24, 0, 0, 3],
        &[24, 0, 0, 3, 1, 1],
        &[24, 0, 0, 4, 1],
        &[24, 0, 1, 3, 1],
        &[24, 0, 0, 3, 8],
        &[24, 3, 0, 0, 1],
        &[24, 5, 0, 0],
        &[24, 5, u32::MAX, 0],
        &[24, 6, 0, 0],
        &[24, 4, 0, 0],
    ] {
        assert!(stub(words)?.plan_inline(r).is_err(), "{words:?}");
    }
    Ok(())
}
