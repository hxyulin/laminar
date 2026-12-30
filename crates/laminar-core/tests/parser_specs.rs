//! The checker of bodies and schedules runs before the Rust rules and cannot accept an
//! invalid kernel.
use std::cell::{Cell, RefCell};

use laminar_core::{
    dsl::{
        BarrierIssue, ContractIssue, IntrinsicIssue, ScanIssue, TargetArch, Uniformity,
        UniformityIssue,
    },
    lang::{
        Checkers, LamModule, ParseError, Span, check_program,
        parser::{
            BarrierSynthesizer, SpecChecker, SpecIssue, SpecRequest, parse_module_unresolved,
        },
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
kernel a { attention_desc(op = gqa_splitk, kv_enc = f16, num_q_heads = 16, num_kv_heads = 4); }
kernel m { moe_desc(op = expert_w1_act, weight = nvfp4); }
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
        specs,
        ..Checkers::default()
    };
    let result = typecheck_module_with(module, checkers);
    result.err().map(|err| err.to_string())
}

#[test]
fn checker_receives_every_descriptor_and_schedule() {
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
                SpecRequest::Attention(spec) => spec.num_q_heads.to_string(),
                SpecRequest::Moe(spec) => format!("{:?}", spec.op),
                SpecRequest::Schedule { body, arch, .. } => {
                    assert_eq!(arch, None);
                    body.kind_name().to_owned()
                }
                SpecRequest::Block(kernel) => kernel.name.clone(),
            });
            Ok(Ok(()))
        }),
    );
    assert_eq!(result, None);
    let expected = "x scan block_kernel plain dense_gemv contract 16 tiled_gemm_desc argmax utility_desc \
         16 attention_desc ExpertW1Act moe_desc";
    assert_eq!(requests.borrow().join(" "), expected);
}

#[test]
fn barriers_follow_the_block_check() {
    let module = module(SOURCE);
    let calls = RefCell::new(Vec::new());
    let issue = || SpecIssue::Block(UniformityIssue::EarlyReturn(Uniformity::LaneVarying).into());
    let accept: &SpecChecker<'_> = &|_| Ok(Ok(()));
    let reject: &SpecChecker<'_> = &|request| match request {
        SpecRequest::Block(_) => Ok(Err(issue())),
        _ => Ok(Ok(())),
    };
    let synthesize: &BarrierSynthesizer<'_> = &|kernel| {
        calls.borrow_mut().push(kernel.name.clone());
        let kernel = kernel.name.clone();
        Ok(Err(BarrierIssue::UnfinishedCopy { kernel }))
    };
    let run = |specs| {
        let checkers = Checkers {
            specs,
            barriers: Some(synthesize),
            ..Checkers::default()
        };
        let result = typecheck_module_with(&module, checkers);
        result.map(|_| ()).map_err(|error| error.to_string())
    };
    assert_eq!(run(Some(reject)), Err(issue().to_string()));
    assert_eq!(run(None), Ok(()));
    assert!(calls.borrow().is_empty());
    let error = run(Some(accept)).expect_err("the kernel has an issue");
    assert!(error.contains("kernel exits with uncommitted"), "{error}");
    assert_eq!(*calls.borrow(), ["plain"]);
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
        check_program(kernel, None, checkers).expect("type checking covers this kernel");
    }
    let error = check_program(intrinsic, None, checkers).unwrap_err();
    assert_eq!(
        error.to_string(),
        "CustomKernelOp i must define at least one InlineTarget"
    );
    assert_eq!(calls.get(), 1);
    check_program(intrinsic, None, Checkers::default()).expect("Rust checks it later");
}

#[test]
fn schedules_are_checked_for_the_requested_target() {
    let module = module(SOURCE);
    let arch = TargetArch::CpuNeon;
    let requests = RefCell::new(Vec::new());
    let checker: &SpecChecker<'_> = &|request| {
        requests.borrow_mut().push(match request {
            SpecRequest::Schedule { arch, .. } => arch,
            _ => None,
        });
        Ok(Ok(()))
    };
    let checkers = Checkers {
        specs: Some(checker),
        ..Checkers::default()
    };
    for kernel in &module.kernels {
        check_program(kernel, Some(arch), checkers).expect("the checker accepts every kernel");
    }
    // The intrinsic kernel also has its structure checked.
    let mut expected = vec![Some(arch); module.kernels.len() - 1];
    expected.extend([None, Some(arch)]);
    assert_eq!(*requests.borrow(), expected);
}

#[test]
fn issues_in_a_body_come_before_the_schedule() {
    let source = SOURCE
        .replace("input = x", "input = z")
        .replace("{ threads: 32 }", "{ threads: 33 }");
    let mut kernels = module(&source).kernels;
    kernels[0].schedule.block_threads = 33;
    let accept: &SpecChecker<'_> = &|request| match request {
        SpecRequest::Schedule { .. } => panic!("the body is invalid"),
        _ => Ok(Ok(())),
    };
    let checkers = Checkers {
        specs: Some(accept),
        ..Checkers::default()
    };
    let error = check_program(&kernels[0], Some(TargetArch::Metal), checkers).unwrap_err();
    assert!(
        error.to_string().contains("undeclared buffer `z`"),
        "{error}"
    );
    let error = kernels[0].validate_structural().unwrap_err();
    assert!(
        error.to_string().contains("undeclared buffer `z`"),
        "{error}"
    );
}

#[test]
fn constant_empty_grids_are_rejected() {
    for (grid, message) in [
        ("0, 4, 1", "grid_expr [0, 4, 1] dimensions must all be > 0"),
        ("4, 1, 0", "grid_expr [4, 1, 0] dimensions must all be > 0"),
    ] {
        let module = module(&SOURCE.replace("grid (4, 1, 1)", &format!("grid ({grid})")));
        let kernel = module.kernels.last().expect("the module has kernels");
        let error = kernel.validate_structural().unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
        assert!(kernel.to_lam().contains(&format!("grid ({grid})")));
    }
    // Without a value for `N`, the first dimension is unknown and counts as 1.
    let source = SOURCE
        .replace("kernel i(", "kernel i<N: dim>(")
        .replace("grid (4, 1, 1)", "grid (N / 4, 1, 1)");
    let module = module(&source);
    assert_eq!(check(&module, None), None);
    let kernel = module.kernels.last().expect("the module has kernels");
    kernel.validate_structural().expect("the grid is symbolic");
}

#[test]
fn undeclared_names_in_scans_and_indices_are_rejected() {
    let scan = |args: &str, value: &str| {
        let tail = format!("state = h, output = y{args}) {{ epilogue {{ {value} }} }}\n}}");
        SOURCE.replace("state = h, output = y);\n}", &tail)
    };
    let contract = |index: &str| SOURCE.replace("(bias, row)", &format!("(bias, {index})"));
    let gemm = |value: &str| {
        let from = "kernel g { tiled_gemm(m = 16, n = 16, k = 16, tile = (16, 16, 16), weight = f32, act = f32, out = f32); }";
        assert!(SOURCE.contains(from));
        let to = from
            .replace("kernel g", "kernel g(act bias: f32, param s: i32)")
            .replace("); }", &format!(") {{ epilogue {{ acc + {value} }} }} }}"));
        SOURCE.replace(from, &to)
    };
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
        (
            contract("row) + float_idx(z"),
            "index references unknown scalar `z`",
        ),
        (
            gemm("load_scalar(bias, z)"),
            "index references undeclared scalar `z`",
        ),
        (
            gemm("float_idx(row * z)"),
            "index references undeclared scalar `z`",
        ),
        (
            gemm("load_scalar(bias, load_idx(z, row))"),
            "references undeclared buffer `z`",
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
        contract("row) + float_idx(M"),
        gemm("load_scalar(bias, row * s + elem) + float_idx(M)"),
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
