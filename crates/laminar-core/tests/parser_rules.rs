//! Rule checking must reject every decision that does not fit its definition.
use std::cell::RefCell;

use laminar_core::{
    dsl::{QuantEncoding, TuneIssue as T},
    lang::{
        Checkers, DimExpr, LamModule, ParseError, Span, TensorType,
        parser::{
            OperatorRule as Rule, RewriteIssue as I, RewriteTypes, RuleChecker, RuleDecision as D,
            RuleRequest as R, TypeMismatch, parse_module_unresolved,
        },
        typecheck_module_with,
    },
};

const SOURCE: &str = "kernel k(act x: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = x[i]; }
    tune { threads in [32, 64] default 64; where threads >= target.subgroup_size; }
}
rewrite r(x: Tensor<[N], f32>, y: Tensor<[N], f32>) { add(x, neg(y)) => sub(x, y); }";

fn module() -> LamModule {
    parse_module_unresolved(SOURCE, None).expect("the test module is valid")
}

fn check_with(module: &LamModule, checker: &RuleChecker<'_>) -> Option<String> {
    let checkers = Checkers {
        types: None,
        rules: Some(checker),
        specs: None,
    };
    let result = typecheck_module_with(module, checkers);
    result.err().map(|err| err.to_string())
}

fn types(count: usize) -> Vec<TensorType> {
    let ty = TensorType::new(vec![DimExpr::sym("N")], QuantEncoding::F32);
    vec![ty; count]
}

/// Check the module with fixed decisions, and return the message on failure.
fn check(tune: Result<(), T>, values: &[TensorType], issue: Option<&I>) -> Option<String> {
    check_with(&module(), &|request| {
        Ok(match request {
            R::Tune(_) => D::Tune(tune),
            R::Rewrite(_) => D::Rewrite(RewriteTypes {
                values: values.to_vec(),
                issue: issue.cloned(),
            }),
        })
    })
}

#[test]
fn checker_receives_tuning_spaces_and_rewrites() {
    let requests = RefCell::new(Vec::new());
    let result = check_with(&module(), &|request| {
        Ok(match request {
            R::Tune(tune) => {
                requests.borrow_mut().push(tune.params[0].name.clone());
                D::Tune(Ok(()))
            }
            R::Rewrite(rewrite) => {
                requests.borrow_mut().push(rewrite.name.clone());
                D::Rewrite(RewriteTypes {
                    values: types(3),
                    issue: None,
                })
            }
        })
    });
    assert_eq!(result, None);
    assert_eq!(*requests.borrow(), ["threads", "r"]);
}

#[test]
fn issues_use_the_rust_diagnostics() {
    let tune = |issue| check(Err(issue), &[], None).expect("the check fails");
    assert_eq!(
        tune(T::DefaultOutsideValues(0)),
        "kernel `k`: tune parameter `threads` default `64` is not in its value list"
    );
    assert_eq!(
        tune(T::UnknownIdentifier {
            constraint: 0,
            name: 0
        }),
        "kernel `k`: unknown identifier `threads` in tune `where` constraint #0 (`threads >= target.subgroup_size`)"
    );
    // Steps: x, y, neg, add, then x, y, sub.
    let rewrite = |count, issue: I| check(Ok(()), &types(count), Some(&issue));
    for (count, issue, message) in [
        (
            1,
            I::Rule(3, Rule::Args),
            "rewrite `r` (lhs) op `add`: expects 2 tensor args",
        ),
        (
            2,
            I::Operands {
                step: 6,
                actual: 0,
                expected: 1,
                mismatch: TypeMismatch::Dim(0),
            },
            "rewrite `r` (rhs) op `sub`: dimension 0 mismatch: expected `N` in `Tensor<[N], f32>`, found `N` in `Tensor<[N], f32>`",
        ),
        (
            3,
            I::Result(TypeMismatch::Rank),
            "rewrite `r` lhs vs rhs type mismatch: rank mismatch: expected `Tensor<[N], f32>` (rank 1), found `Tensor<[N], f32>` (rank 1)",
        ),
    ] {
        assert_eq!(rewrite(count, issue).as_deref(), Some(message));
    }
}

#[test]
fn decisions_must_fit_the_definition() {
    const INVALID: Option<&str> = Some("invalid rewrite checking decision");
    assert_eq!(check(Ok(()), &types(3), None), None);
    for count in [0, 2, 4] {
        assert_eq!(check(Ok(()), &types(count), None).as_deref(), INVALID);
    }
    for issue in [
        I::DuplicateParam(2),
        I::EmptyShape(2),
        // Step 2 is a call and step 0 is a variable.
        I::UnboundTensor(2),
        I::Rule(0, Rule::Args),
        I::Rule(7, Rule::Args),
        I::Rule(3, Rule::Rank),
        I::Rule(3, Rule::Unknown),
        I::UnboundSymbol {
            step: 2,
            attribute: 0,
            name: "N".to_owned(),
        },
        I::Operands {
            step: 3,
            actual: 1,
            expected: 0,
            mismatch: TypeMismatch::Dtype,
        },
        I::Operands {
            step: 3,
            actual: 0,
            expected: 1,
            mismatch: TypeMismatch::Dim(1),
        },
        I::GuardUnbound(0),
    ] {
        let message = check(Ok(()), &types(3), Some(&issue));
        assert_eq!(message.as_deref(), INVALID, "{issue:?}");
    }
    // The operand types of a late call depend on the earlier results.
    let late = I::Result(TypeMismatch::Dtype);
    assert_eq!(check(Ok(()), &types(1), Some(&late)).as_deref(), INVALID);
    for issue in [
        T::EmptyName(1),
        T::DuplicateParam(1),
        T::NoValues(1),
        T::DefaultOutsideValues(1),
        T::UnknownIdentifier {
            constraint: 0,
            name: 1,
        },
        T::UnknownTarget {
            constraint: 1,
            property: 0,
        },
    ] {
        assert_eq!(
            check(Err(issue), &[], None).as_deref(),
            Some("invalid tuning space decision"),
            "{issue:?}"
        );
    }
}

#[test]
fn checker_failures_and_swapped_replies_stop_the_check() {
    let error = check_with(&module(), &|_| {
        Err(ParseError::new(Span { line: 1, col: 1 }, "stopped"))
    });
    assert!(error.is_some_and(|error| error.contains("stopped")));
    let swapped: &RuleChecker<'_> = &|request| {
        Ok(match request {
            R::Rewrite(_) => D::Tune(Ok(())),
            R::Tune(_) => D::Rewrite(RewriteTypes {
                values: Vec::new(),
                issue: None,
            }),
        })
    };
    let mut module = module();
    let error = check_with(&module, swapped);
    assert_eq!(error.as_deref(), Some("invalid tuning space decision"));
    module.kernels.clear();
    let error = check_with(&module, swapped);
    assert_eq!(error.as_deref(), Some("invalid rewrite checking decision"));
}
