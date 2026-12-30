//! Template token planning must respect scope, source boundaries and selection order.
use std::cell::RefCell;

use laminar_core::{
    dsl::KernelBody,
    lang::{
        ComptimeValue::Int,
        LamModule, ParseError, Span,
        lexer::{Token, TokenKind as K, tokenize},
        parser::{
            BranchAction as A, BranchTest as T, ExpansionDecision as D, ExpansionPlanner,
            ExpansionRequest as R, ExpansionStep as S, Frontend, parse_module_unresolved,
            parse_module_unresolved_with_frontend,
        },
    },
};

fn parse(src: &str, planner: &ExpansionPlanner<'_>) -> Result<LamModule, ParseError> {
    let frontend = Frontend {
        expansion_planner: Some(planner),
        ..Frontend::new(&tokenize)
    };
    parse_module_unresolved_with_frontend(src, None, frontend)
}

fn conditional_steps(tokens: &[Token]) -> D {
    assert!(tokens.iter().all(|t| t.kind != K::Eof));
    D::Steps(
        tokens
            .iter()
            .map(|t| match &t.kind {
                K::Ident(s) if s == "comptime" => S::Condition,
                K::Ident(s) if s == "N" => S::Bound(0),
                _ => S::Copy,
            })
            .collect(),
    )
}

const WIDTH: &str = r"
    kernel k<comptime N: u32>() {
        block { let x = 1u; }
        schedule { threads: N; }
    }
    export k<16> as example;";

#[test]
fn selected_planner_emits_the_bound_value() {
    let module = parse(WIDTH, &|request| {
        Ok(match request {
            R::Scan(tokens, ["N"]) => conditional_steps(tokens),
            R::Emit(Int(16)) => D::Tokens(vec![K::Int(32)]),
            _ => panic!("unexpected request {request:?}"),
        })
    })
    .unwrap();
    let KernelBody::BlockKernel(kernel) = &module.kernels[0].body else {
        panic!("expected block kernel");
    };
    assert_eq!(kernel.launch.block_dim, [32, 1, 1]);
}

#[test]
fn selected_arm_skips_later_conditions_and_substitutions() {
    let src = r"
        kernel test<comptime N: u32>() {
            block {
                comptime if true { let x = N; }
                else if 1 / 0 == 2 { let y = N; }
                else { let z = N; }
            }
        }
        export test<7>;";
    let seen = RefCell::new(Vec::new());
    let actual = parse(src, &|request| {
        Ok(match request {
            R::Scan(tokens, ["N"]) => conditional_steps(tokens),
            R::Branch {
                taken,
                deferred: false,
                test,
            } => {
                seen.borrow_mut().push((taken, test));
                D::Branch(if taken { A::Skip } else { A::Inline })
            }
            R::Emit(Int(7)) => {
                assert_eq!(seen.borrow().len(), 1);
                D::Tokens(vec![K::Int(7)])
            }
            _ => panic!("unexpected request {request:?}"),
        })
    })
    .unwrap();
    assert_eq!(
        *seen.borrow(),
        [(false, T::True), (true, T::False), (true, T::Else)]
    );
    assert_eq!(actual, parse_module_unresolved(src, None).unwrap());
}

#[test]
fn malformed_plans_and_callback_errors_are_terminal() {
    let expected = ParseError::new(Span { line: 4, col: 5 }, "planner rejected input");
    assert_eq!(
        parse(WIDTH, &|_| Err(expected.clone())).unwrap_err(),
        expected
    );
    for step in [
        S::Bound(usize::MAX),
        S::Condition,
        S::Loop,
        S::Value,
        S::Ident,
        S::Interpolate,
        S::Codec(None),
    ] {
        let error = parse(WIDTH, &|request| {
            let R::Scan(tokens, _) = request else {
                panic!("unexpected {request:?}")
            };
            Ok(D::Steps(vec![step; tokens.len()]))
        })
        .unwrap_err();
        assert_eq!(error.message, "invalid template expansion decision");
    }
    for invalid in [
        D::Steps(Vec::new()),
        D::Tokens(Vec::new()),
        D::Branch(A::Inline),
    ] {
        let error = parse(WIDTH, &|_| Ok(invalid.clone())).unwrap_err();
        assert_eq!(error.message, "invalid template expansion decision");
    }
}

#[test]
fn bad_replies_cannot_change_the_grammar_or_execute_a_dead_arm() {
    for kinds in [
        vec![],
        vec![K::Minus, K::Int(16)],
        vec![K::Eof],
        vec![K::RBrace],
    ] {
        let err = parse(WIDTH, &|request| {
            Ok(match request {
                R::Scan(tokens, _) => conditional_steps(tokens),
                R::Emit(_) => D::Tokens(kinds.clone()),
                R::Branch { .. } => panic!("unexpected {request:?}"),
            })
        })
        .unwrap_err();
        assert_eq!(err.message, "invalid template expansion decision");
    }
    let src = WIDTH.replace("let x = 1u;", "comptime if false { let x = N; }");
    for action in [A::Inline, A::Else, A::Defer, A::ElseDefer] {
        let err = parse(&src, &|request| {
            Ok(match request {
                R::Scan(tokens, _) => conditional_steps(tokens),
                R::Branch { test: T::False, .. } => D::Branch(action),
                _ => panic!("unexpected {request:?}"),
            })
        })
        .unwrap_err();
        assert_eq!(err.message, "invalid template expansion decision");
    }
}

#[test]
fn codec_arguments_consume_the_final_parenthesis() {
    let src = r#"
        codec Packed {
            storage: f32,
            group_size: 4,
            fn read(w: &global<f32>, i: u32) -> f32 { w[i] }
        }
        kernel unpack<W: Codec, comptime N: u32>(weight w: W, out y: f32) {
            block {
                let i = tid_x();
                lane_if i < N { y[i] = W::read(ident("w"), i + comptime(N - 32)); }
            }
            schedule { threads: N; }
        }
        export unpack<Packed, 32> as unpack32;"#;
    let module = parse_module_unresolved(src, None).unwrap();
    assert_eq!(module.kernels[0].name, "unpack32");
}

#[test]
fn truncated_nested_directives_stop_at_the_slice_boundary() {
    for fragment in [
        "comptime if",
        "comptime if N +",
        "comptime for",
        "comptime for k in 0..N +",
        "comptime if d &&",
    ] {
        let src = format!(
            "kernel k<comptime N: u32>() {{ block {{ comptime if true {{ {fragment} }} }} }} export k<32>;"
        );
        let err = parse_module_unresolved(&src, None).unwrap_err();
        assert!(err.message.contains("expected"), "{fragment} {err}");
    }
}
