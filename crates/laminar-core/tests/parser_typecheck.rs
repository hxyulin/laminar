//! Type checking must reject every decision that does not fit its definition.
use std::cell::RefCell;

use laminar_core::lang::{
    CheckedGraph, Checkers, DimExpr, LamModule, ParseError, Span, TensorType,
    parser::{
        CheckDecision as D, CheckRequest as R, GraphIssue as I, GraphTypes, KernelIssue as K,
        MatchSite, OperatorRule as Rule, TypeChecker, TypeMismatch, TypeSite,
        parse_module_unresolved,
    },
    typecheck_module, typecheck_module_with,
};

const SOURCE: &str = r##"
kernel twice<N: dim = 4>(act x: f32[N], out y: f32[N], param n: u32) {
    schedule { threads: 32 }
    grid (n, 1, 1);
    intrinsic cpu { body r#";"#; }
}
graph g<N: dim = 4>(x: Tensor<[N], f32>) -> Tensor<[N], f32> {
    let y = twice(x);
    let z = add(x, y);
    return z;
}"##;

fn check_with(module: &LamModule, checker: &TypeChecker<'_>) -> anyhow::Result<Vec<CheckedGraph>> {
    let checkers = Checkers {
        types: Some(checker),
        rules: None,
        specs: None,
    };
    typecheck_module_with(module, checkers)
}

fn module() -> LamModule {
    parse_module_unresolved(SOURCE, None).expect("the test module is valid")
}

fn types(module: &LamModule) -> Vec<Vec<TensorType>> {
    vec![vec![module.graphs[0].outputs[0].clone()]; 2]
}

/// Check the module with fixed decisions, and return the message on failure.
fn check(kernel: &Result<(), K>, values: &[Vec<TensorType>], issue: Option<&I>) -> Option<String> {
    let checker = |request: R<'_>| {
        Ok(match request {
            R::Kernel(_) => D::Kernel(kernel.clone()),
            R::Graph(..) => D::Graph(GraphTypes {
                values: values.to_vec(),
                issue: issue.cloned(),
            }),
        })
    };
    let result = check_with(&module(), &checker);
    result.err().map(|err| err.to_string())
}

#[test]
fn checker_receives_kernels_and_resolved_interfaces() -> anyhow::Result<()> {
    let module = module();
    let requests = RefCell::new(Vec::new());
    let types = types(&module);
    let checker = |request: R<'_>| {
        Ok(match request {
            R::Kernel(kernel) => {
                requests.borrow_mut().push(kernel.op_name.clone());
                D::Kernel(Ok(()))
            }
            R::Graph(graph, abis) => {
                assert_eq!(abis, [module.kernels[0].kernel_abi(), None]);
                requests.borrow_mut().push(graph.name.clone());
                D::Graph(GraphTypes {
                    values: types.clone(),
                    issue: None,
                })
            }
        })
    };
    let actual = check_with(&module, &checker)?;
    let expected = typecheck_module(&module)?;
    assert_eq!(actual[0].env, expected[0].env);
    assert_eq!(actual[0].defaults, expected[0].defaults);
    assert_eq!(*requests.borrow(), ["twice", "g"]);
    Ok(())
}

#[test]
fn issues_use_the_rust_diagnostics() {
    let values = types(&module());
    let graph = |issue: &I| check(&Ok(()), &values, Some(issue)).expect("the check fails");
    for (issue, message) in [
        (
            I::Undeclared(TypeSite::Input(0), "M".to_owned()),
            "graph `g` input `x`: undeclared symbolic dimension `M` in `Tensor<[N], f32>`",
        ),
        (
            I::Rule(1, Rule::Args),
            "graph `g` stmt #1 (`add`): `add` expects 2 args",
        ),
        (
            I::Rule(0, Rule::KernelArgs),
            "graph `g` stmt #0 (`twice`): kernel `twice` expects 1 non-output tensor arg(s), found 1",
        ),
        (
            I::Mismatch(MatchSite::Return(0), TypeMismatch::Dim(0)),
            "graph `g` return value #0 (`z`): dimension 0 mismatch: expected `N` in `Tensor<[N], f32>`, found `N` in `Tensor<[N], f32>`",
        ),
    ] {
        assert_eq!(graph(&issue), message);
    }
    assert_eq!(
        check(&Err(K::ZeroDim(1, 0)), &values, None).as_deref(),
        Some("kernel `twice`: argument `y` dim 0 (`N`) evaluates to 0")
    );
}

#[test]
fn decisions_must_fit_the_definition() {
    const INVALID: Option<&str> = Some("invalid type checking decision");
    let good = types(&module());
    assert_eq!(check(&Ok(()), &good, None), None);
    let mut long = good.clone();
    long.push(Vec::new());
    let mut wide = good.clone();
    wide[0].push(TensorType::new(vec![DimExpr::Const(1)], good[0][0].dtype));
    for values in [good[..1].to_vec(), long, wide] {
        assert_eq!(check(&Ok(()), &values, None).as_deref(), INVALID);
    }
    for issue in [
        I::DuplicateDim(1),
        I::DuplicateInput(1),
        I::EmptyShape(TypeSite::Output(1)),
        // This binding has no annotation.
        I::EmptyShape(TypeSite::Binding(0, 0)),
        I::UndefinedValue { stmt: 0, arg: 1 },
        I::Rule(2, Rule::Args),
        I::Rule(0, Rule::Args),
        I::Rule(0, Rule::KernelDtype(1)),
        I::Rule(1, Rule::Rank),
        I::Rule(1, Rule::Unknown),
        I::BindingCount(2),
        I::Mismatch(MatchSite::Operands(1), TypeMismatch::Dim(1)),
        I::Mismatch(MatchSite::Binding(0, 0), TypeMismatch::Rank),
        I::DuplicateBinding {
            stmt: 1,
            binding: 1,
        },
        I::UndefinedReturn(1),
    ] {
        let message = check(&Ok(()), &good, Some(&issue));
        assert_eq!(message.as_deref(), INVALID, "{issue:?}");
    }
    for issue in [
        K::DuplicateArg(2),
        K::EmptyShape(2),
        K::ZeroDim(0, 1),
        K::Indivisible(0),
        K::DuplicateScalar(1),
        K::ZeroGrid(3),
    ] {
        let message = check(&Err(issue.clone()), &good, None);
        assert_eq!(message.as_deref(), INVALID, "{issue:?}");
    }
}

#[test]
fn checker_failures_and_swapped_replies_stop_the_check() {
    let failing = |_: R<'_>| Err(ParseError::new(Span { line: 1, col: 1 }, "stopped"));
    let error = check_with(&module(), &failing).unwrap_err();
    assert!(error.to_string().contains("stopped"), "{error}");
    let swapped = |request: R<'_>| {
        Ok(match request {
            R::Graph(..) => D::Kernel(Ok(())),
            R::Kernel(_) => D::Graph(GraphTypes {
                values: Vec::new(),
                issue: None,
            }),
        })
    };
    let mut module = module();
    for _ in 0..2 {
        let error = check_with(&module, &swapped).unwrap_err();
        assert_eq!(error.to_string(), "invalid type checking decision");
        // Reach the graph on the second pass.
        module.kernels.clear();
    }
}
