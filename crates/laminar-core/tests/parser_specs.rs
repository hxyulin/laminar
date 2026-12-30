//! The descriptor checker runs before the Rust rules and cannot accept an invalid body.
use std::cell::{Cell, RefCell};

use laminar_core::{
    dsl::{ContractIssue, ScanIssue},
    lang::{
        Checkers, LamModule, ParseError, Span,
        parser::{SpecChecker, SpecIssue, SpecRequest, parse_module_unresolved},
        typecheck_module_with,
    },
};

const SOURCE: &str = "
kernel s(act x: f32, act decay: f32, state h: f32, out y: f32, param n: i32, param c: i32) {
    scan linear_recurrence(channels = c, rows = n, input = x, decay = decay, state = h, output = y);
}
kernel plain(act x: f32, out y: f32, param n: u32) { map i in 0..n { y[i] = x[i]; } }
kernel c(act bias: f32) {
    contract dense_gemv(m = 4, k = 8, weight = f32, act = f32, out = f32)
    { epilogue { acc + load_scalar(bias, row) } }
}";

fn module(source: &str) -> LamModule {
    parse_module_unresolved(source, None).expect("the test module is valid")
}

fn check(module: &LamModule, specs: Option<&SpecChecker<'_>>) -> Option<String> {
    let checkers = Checkers {
        types: None,
        rules: None,
        specs,
    };
    let result = typecheck_module_with(module, checkers);
    result.err().map(|err| err.to_string())
}

#[test]
fn checker_receives_every_descriptor() {
    let requests = RefCell::new(Vec::new());
    let result = check(
        &module(SOURCE),
        Some(&|request| {
            requests.borrow_mut().push(match request {
                SpecRequest::Scan(spec) => spec.input_buf.clone(),
                SpecRequest::Contract(spec) => spec.geometry.keyword().to_owned(),
            });
            Ok(Ok(()))
        }),
    );
    assert_eq!(result, None);
    assert_eq!(*requests.borrow(), ["x", "dense_gemv"]);
}

#[test]
fn issues_and_checker_failures_are_terminal() {
    let calls = Cell::new(0);
    let fail = |issue: SpecIssue| {
        calls.set(0);
        let checker = |_: SpecRequest<'_>| {
            calls.set(calls.get() + 1);
            Ok(Err(issue.clone()))
        };
        let message = check(&module(SOURCE), Some(&checker));
        assert_eq!(calls.get(), 1);
        message
    };
    assert_eq!(
        fail(SpecIssue::Scan(ScanIssue::EmptyBlock)).as_deref(),
        Some("scan parallel `rows_per_block` must be >= 1")
    );
    assert_eq!(
        fail(SpecIssue::Contract(ContractIssue::EmptyName)).as_deref(),
        Some("Contract parameter name cannot be empty")
    );
    let error = ParseError::new(Span { line: 7, col: 3 }, "stopped");
    let expected = error.to_string();
    let message = check(&module(SOURCE), Some(&|_| Err(error.clone())));
    assert_eq!(message, Some(expected));
}

#[test]
fn rust_rejects_a_body_that_the_checker_accepts() {
    for (from, to, message) in [
        ("input = x", "input = z", "undeclared buffer `z`"),
        ("m = 4", "m = 0", "DenseGemv requires m > 0"),
    ] {
        let module = module(&SOURCE.replace(from, to));
        let expected = check(&module, None).expect("Rust rejects the module");
        assert!(expected.contains(message), "{expected}");
        assert_eq!(check(&module, Some(&|_| Ok(Ok(())))), Some(expected));
    }
}
