//! Decision order for generic expansion and fuel-bounded function loops.
use std::cell::RefCell;

use laminar_core::{
    dsl::KernelBody,
    lang::{
        ComptimeValue::Int,
        KernelGenericParamKind::ComptimeU32,
        LamModule, ParseError,
        lexer::tokenize,
        parser::{
            Frontend, GenericDecision as D, GenericPlanRequest as R, GenericPlanner,
            GenericSource::{Default, Missing, Supplied},
            parse_module_unresolved, parse_module_unresolved_with_frontend,
        },
    },
};

fn parse(src: &str, plan: &GenericPlanner<'_>) -> Result<LamModule, ParseError> {
    let frontend = Frontend {
        generic_planner: Some(plan),
        ..Frontend::new(&tokenize)
    };
    parse_module_unresolved_with_frontend(src, None, frontend)
}

fn check_width(module: &LamModule, width: u32) {
    let KernelBody::BlockKernel(block) = &module.kernels[0].body else {
        panic!("expected a block kernel")
    };
    assert_eq!(block.launch.block_dim, [width, 1, 1]);
}

#[test]
fn defaults_use_the_result_of_the_previous_conversion() {
    let source = "
        kernel k<comptime A: u32, comptime B: u32 = A * 2>() {
            block { let x = 1u; }
            schedule { threads: B; }
        }
        export k<16> as result;";
    check_width(&parse_module_unresolved(source, None).unwrap(), 32);
    let module = parse(source, &|request| {
        Ok(match request {
            R::Arguments(_, 1) => D::Arguments(vec![Supplied, Default]),
            R::Coerce(ComptimeU32, Int(16)) => D::Value(Int(32)),
            R::Coerce(ComptimeU32, Int(64)) => D::Value(Int(64)),
            other => panic!("unexpected request {other:?}"),
        })
    })
    .unwrap();
    check_width(&module, 64);
}

#[test]
fn late_shape_errors_follow_earlier_expressions() {
    for (source, plan) in [
        (
            "kernel k<comptime A: u32, comptime B: u32>() {}
             export k<1 / 0> as result;",
            D::Arguments(vec![Supplied, Missing]),
        ),
        ("for comptime (a,b) in [(1/0, 2), (3)] {}", D::Rows(1)),
    ] {
        let error = parse_module_unresolved(source, None).unwrap_err();
        assert!(error.message.contains("division by zero"), "{error}");
        assert_eq!(parse(source, &|_| Ok(plan.clone())).unwrap_err(), error);
    }

    let source = "for comptime (a,b) in (1 / 0)..2 {}";
    let error = parse_module_unresolved(source, None).unwrap_err();
    assert!(
        error.message.contains("requires a list of tuples"),
        "{error}"
    );
    assert_eq!(
        parse(source, &|_| Ok(D::BindingMismatch)).unwrap_err(),
        error
    );
}

#[test]
fn malformed_plans_cannot_index_missing_values_or_escape_loop_limits() {
    for (source, decision) in [
        (
            "kernel k<comptime W: u32>() {} export k<1>;",
            D::Arguments(vec![]),
        ),
        (
            "kernel k<comptime W: u32>() {} export k<1>;",
            D::Arguments(vec![Default]),
        ),
        ("for comptime a in [1] {}", D::Rows(usize::MAX)),
        ("for comptime (a,b) in [(1,2)] {}", D::Rows(usize::MAX)),
        ("for comptime (a,b) in [(1)] {}", D::Rows(1)),
        ("for comptime (a,b) in [(1,2)] {}", D::Bounds),
    ] {
        let error = parse(source, &|_| Ok(decision.clone())).unwrap_err();
        assert_eq!(
            error.message, "invalid generic expansion decision",
            "{source}"
        );
    }
    let error = parse("for comptime x in 0..1 {}", &|request| {
        Ok(match request {
            R::Iterable(..) => D::Bounds,
            R::Range {
                function: false, ..
            } => D::Integers(vec![1; 4097]),
            other => panic!("unexpected request {other:?}"),
        })
    })
    .unwrap_err();
    assert_eq!(error.message, "invalid generic expansion decision");
}

const FUNCTION: &str = "
    comptime fn width() -> u32 {
        let i = 31;
        let mut n = 0;
        for i in 9223372036854775807..=9223372036854775807 { n = n + 1; }
        for i in 0..0 { n = 10; }
        for i in 0..=9223372036854775807 {
            if i == 64 { return n + 31; }
        }
        0
    }
    kernel k() {
        block { let x = 1u; }
        schedule { threads: width(); }
    }";

#[test]
fn inclusive_maximum_and_return_in_second_batch() {
    let reference = parse_module_unresolved(FUNCTION, None).unwrap();
    check_width(&reference, 32);
    let requests = RefCell::new(Vec::new());
    let module = parse(FUNCTION, &|request| {
        let R::Range {
            start,
            end,
            inclusive,
            function: true,
        } = request
        else {
            panic!("unexpected request {request:?}")
        };
        requests.borrow_mut().push((start, end, inclusive));
        Ok(D::Integers(if inclusive {
            (start..=end).take(64).collect()
        } else {
            (start..end).take(64).collect()
        }))
    })
    .unwrap();
    assert_eq!(module, reference);
    assert_eq!(
        requests.into_inner(),
        [
            (i64::MAX, i64::MAX, true),
            (0, 0, false),
            (0, i64::MAX, true),
            (64, i64::MAX, true)
        ]
    );
}

#[test]
fn function_batches_preserve_shadowed_variables_and_fuel() {
    let source = FUNCTION
        .replace("if i == 64 { return n + 31; }", "")
        .replace("0..=9223372036854775807", "0..128")
        .replace("        0\n", "        i + n\n");
    check_width(&parse_module_unresolved(&source, None).unwrap(), 32);
    let infinite = source.replace("0..128", "0..=9223372036854775807");
    let error = parse_module_unresolved(&infinite, None).unwrap_err();
    assert!(error.message.contains("exceeded fuel limit"), "{error}");
}
