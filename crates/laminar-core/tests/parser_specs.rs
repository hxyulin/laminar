//! The descriptor checker runs before the Rust rules and cannot accept an invalid body.
use std::cell::{Cell, RefCell};

use laminar_core::{
    dsl::{ContractIssue, IntrinsicIssue, ScanIssue},
    lang::{
        Checkers, LamModule, ParseError, Span, check_intrinsic,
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
}
kernel g { tiled_gemm(m = 16, n = 16, k = 16, tile = (16, 16, 16), weight = f32, act = f32, out = f32); }
kernel u { utility_desc(op = argmax, in_enc = f32, out_enc = u32); }
kernel i(act x: f32, param n: u32) {
    schedule { threads: 32 }
    grid (4, 1, 1);
    intrinsic cpu { body r#\";\"#; }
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
                SpecRequest::TiledGemm(spec) => spec.m.to_string(),
                SpecRequest::Utility(spec) => spec.op.keyword().to_owned(),
                SpecRequest::Intrinsic(kernel) => kernel.op_name.clone(),
            });
            Ok(Ok(()))
        }),
    );
    assert_eq!(result, None);
    assert_eq!(*requests.borrow(), ["x", "dense_gemv", "16", "argmax"]);
}

#[test]
fn intrinsic_kernels_are_checked_on_request() {
    let module = module(SOURCE);
    let calls = Cell::new(0);
    let checker: &SpecChecker<'_> = &|request| {
        calls.set(calls.get() + 1);
        match request {
            SpecRequest::Intrinsic(kernel) => {
                let issue = IntrinsicIssue::NoTargets(kernel.op_name.clone());
                Ok(Err(SpecIssue::Intrinsic(issue)))
            }
            other => panic!("unexpected request {other:?}"),
        }
    };
    let checkers = Checkers {
        specs: Some(checker),
        ..Checkers::default()
    };
    let (intrinsic, others) = module.kernels.split_last().expect("the module has kernels");
    for kernel in others {
        check_intrinsic(kernel, checkers).expect("only intrinsic kernels are checked");
    }
    let error = check_intrinsic(intrinsic, checkers).unwrap_err();
    assert_eq!(
        error.to_string(),
        "CustomKernelOp i must define at least one InlineTarget"
    );
    assert_eq!(calls.get(), 1);
    check_intrinsic(intrinsic, Checkers::default()).expect("Rust checks it later");
}

#[test]
fn undeclared_names_in_scans_and_indices_are_rejected() {
    let scan = |args: &str, value: &str| {
        let tail = format!("state = h, output = y{args}) {{ epilogue {{ {value} }} }}\n}}");
        SOURCE.replace("state = h, output = y);\n}", &tail)
    };
    let contract = |index: &str| SOURCE.replace("(bias, row)", &format!("(bias, {index})"));
    for (source, message) in [
        (
            scan(", input_stride = z", "acc"),
            "`input_stride` references undeclared scalar `z`",
        ),
        (
            scan(", save_snapshots = z", "acc"),
            "`save_snapshots` references undeclared scalar `z`",
        ),
        (
            scan("", "load_scalar(x, z)"),
            "index references undeclared scalar `z`",
        ),
        (
            scan("", "load_scalar(x, select_idx(z < 3, row, 0))"),
            "undeclared scalar `z`",
        ),
        (
            scan("", "load_scalar(x, load_idx(z, row))"),
            "undeclared buffer `z`",
        ),
        (
            contract("select_idx(z < 3, row, 0)"),
            "index references unknown scalar `z`",
        ),
        (
            contract("select_idx(non_null(z), row, 0)"),
            "`non_null` references unknown buffer `z`",
        ),
    ] {
        let error = check(&module(&source), None).expect("the name is not declared");
        assert!(error.contains(message), "{error}");
    }
    for source in [
        scan(
            ", input_stride = c, save_snapshots = n",
            "load_scalar(x, row * c + elem)",
        ),
        contract("select_idx(non_null(bias) && M < 3, row, 0)"),
    ] {
        assert_eq!(check(&module(&source), None), None);
    }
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
