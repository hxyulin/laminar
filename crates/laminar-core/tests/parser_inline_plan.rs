//! The typed readers must reject invalid plans before producing any inline IR.
use std::cell::RefCell;

use laminar_core::lang::{
    LamModule, ParseError, Span,
    lexer::tokenize,
    parser::{
        Frontend,
        InlineBinding::{Alias, Temporary},
        InlineDecision as D, InlinePlanner, InlineRegion as R, InlineUse as U,
        parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};

fn parse(src: &str, planner: &InlinePlanner<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            inline_planner: Some(planner),
            ..Frontend::new(&tokenize)
        },
    )
}

fn expand(region: R, bindings: &[laminar_core::lang::parser::InlineBinding]) -> D {
    D::Expand {
        region,
        bindings: bindings.to_vec(),
    }
}

#[test]
fn statement_checks_surround_nested_values_and_aliases() {
    let src = "
        fn square(v: f32) -> f32 { v * v }
        fn bump(dst: &mut f32, x: f32) { dst = dst + x; }
        kernel k(act x: f32, out y: f32, param n: u32) {
            map i in 0..n { let mut s = x[i]; bump(s, square(s)); y[i] = s; }
        }";
    let requests = RefCell::new(Vec::new());
    let actual = parse(src, &|req| {
        assert_eq!(req.caller, R::Scalar);
        assert_eq!(req.depth, 0);
        requests
            .borrow_mut()
            .push((req.usage, req.variables.to_vec()));
        Ok(match req.usage {
            U::StatementHead => D::Head,
            U::Value => expand(R::Scalar, &[Temporary]),
            U::Statement => expand(R::Scalar, &[Alias, Temporary]),
        })
    })
    .unwrap();
    assert_eq!(actual, parse_module_unresolved(src, None).unwrap());
    assert_eq!(
        requests.into_inner(),
        [
            (U::StatementHead, vec![]),
            (U::Value, vec![true]),
            (U::Statement, vec![true, false]),
        ]
    );
}

#[test]
fn plain_helpers_enter_lane_regions_inside_uniform_bodies() {
    let src = "
        fn next(v: u32) -> u32 { v + 1u }
        fn inner(v: u32) -> u32 { next(v) }
        uniform fn wrapper() -> u32 { inner(1u) }
        kernel k() { block { let v = wrapper(); } }";
    let calls = RefCell::new(Vec::new());
    let actual = parse(src, &|req| {
        assert_eq!(req.usage, U::Value);
        assert!(req.returns_value);
        calls.borrow_mut().push((req.caller, req.depth));
        Ok(if req.depth == 0 {
            expand(R::Block, &[])
        } else {
            expand(R::Lane, &[Temporary])
        })
    })
    .unwrap();
    assert_eq!(actual, parse_module_unresolved(src, None).unwrap());
    assert_eq!(
        calls.into_inner(),
        [(R::Block, 0), (R::Block, 1), (R::Lane, 2)]
    );
}

#[test]
fn rejected_head_precedes_operand_parsing_and_preserves_span() {
    let src = "uniform fn f() {} kernel k() { block { lane_if true { f(?); } } }";
    let expected = parse_module_unresolved(src, None).unwrap_err();
    let actual = parse(src, &|req| {
        assert_eq!(req.usage, U::StatementHead);
        assert_eq!(req.caller, R::Lane);
        Ok(D::Uniform)
    })
    .unwrap_err();
    assert_eq!(actual, expected);
    assert!(actual.message.contains("lane-divergent"));
    let error = ParseError::new(Span { line: 8, col: 2 }, "planner failed");
    assert_eq!(parse(src, &|_| Err(error.clone())).unwrap_err(), error);
}

#[test]
fn invalid_plans_cannot_change_the_region_or_argument_passing() {
    let src = "fn f(x: u32) -> u32 { x } kernel k() { block { let v = f(1u); } }";
    for invalid in [
        D::Head,
        D::Reference(0),
        D::Reference(usize::MAX),
        expand(R::Scalar, &[Temporary]),
        expand(R::Block, &[Temporary]),
        expand(R::Lane, &[]),
        expand(R::Lane, &[Temporary, Temporary]),
        expand(R::Lane, &[Alias]),
    ] {
        let err = parse(src, &|_| Ok(invalid.clone())).unwrap_err();
        assert_eq!(err.message, "invalid inline expansion plan");
    }
    let src = "fn f(x: &mut u32) {} kernel k() { block { f(1u); } }";
    for invalid in [expand(R::Lane, &[Temporary]), expand(R::Lane, &[Alias])] {
        let err = parse(src, &|req| {
            Ok(if req.usage == U::StatementHead {
                D::Head
            } else {
                invalid.clone()
            })
        })
        .unwrap_err();
        assert_eq!(err.message, "invalid inline expansion plan");
    }
}

#[test]
fn a_saved_expansion_cannot_bypass_the_recursion_limit() {
    let src = "fn again() -> u32 { again() } kernel k() { block { let v = again(); } }";
    let err = parse(src, &|req| {
        assert!(req.depth <= 16);
        Ok(expand(R::Lane, &[]))
    })
    .unwrap_err();
    assert_eq!(err.message, "invalid inline expansion plan");
    let err = parse(src, &|req| {
        Ok(if req.depth == 16 {
            D::Depth
        } else {
            expand(R::Lane, &[])
        })
    })
    .unwrap_err();
    assert_eq!(err, parse_module_unresolved(src, None).unwrap_err());
    assert!(err.message.contains("check for recursive"));
}
