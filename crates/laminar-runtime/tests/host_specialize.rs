//! Generic binding and iteration through the saved planner and Rust reference.
use std::cell::RefCell;

use laminar_core::lang::{
    ComptimeValue::{Bool, Codec, Dtype, FnRef, Ident, Int, Str},
    KernelGenericParamKind as Kind, LamModule, ParseError,
    lexer::tokenize,
    parser::{
        Frontend, GenericDecision as D, GenericPlanRequest as R,
        GenericSource::{Default, Missing, Supplied},
        parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

#[cfg(feature = "keel")]
#[path = "parser_support/native.rs"]
mod native;
mod parser_support;
use parser_support::{PARSER, compile};

fn compare(parser: &WordExecutable, source: &str) -> (Result<LamModule, ParseError>, Vec<D>) {
    let file = Some("specialize.lam");
    let reference = parse_module_unresolved(source, file);
    let trace = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        source,
        file,
        Frontend {
            generic_planner: Some(&|request| {
                let decision = parser.plan_generic(request)?;
                trace.borrow_mut().push(decision.clone());
                Ok(decision)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, reference, "{source}");
    assert!(
        !trace.borrow().is_empty(),
        "no saved decisions for {source}"
    );
    (actual, trace.into_inner())
}

#[test]
fn supplied_arguments_use_outer_names_and_defaults_use_prior_parameters() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let (module, decisions) = compare(
        &parser,
        r#"
kernel scope<comptime N: u32, comptime X: u32, comptime M: u32 = N + X>(act x: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = x[i]; }
}
for comptime N in [2, 5] {
    export scope<7, N> as "copy_{M}";
}
"#,
    );
    let module = module?;
    assert_eq!(
        decisions,
        [
            D::Rows(2),
            D::Arguments(vec![Supplied, Supplied, Default]),
            D::Value(Int(7)),
            D::Value(Int(2)),
            D::Value(Int(9)),
            D::Arguments(vec![Supplied, Supplied, Default]),
            D::Value(Int(7)),
            D::Value(Int(5)),
            D::Value(Int(12)),
        ]
    );
    for (name, x, m) in [("copy_9", "2", "9"), ("copy_12", "5", "12")] {
        let origin = &module.symbol_provenance[name];
        assert_eq!(
            origin.bound_args,
            [
                ("N".to_owned(), "7".to_owned()),
                ("X".to_owned(), x.to_owned()),
                ("M".to_owned(), m.to_owned()),
            ]
        );
    }
    Ok(())
}

const TEMPLATE: &str = r"
codec Packed { storage: u32, group_size: 2 }
fn activate(x: f32) -> f32 { x }
kernel template<T: dtype, W: Codec, comptime N: u32, comptime M: i64, comptime Flag: bool, comptime S: str, comptime Op: ident, comptime Ep: fn(f32) -> f32>(act x: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = Ep(x[i]); }
}
";

#[test]
fn all_parameter_kinds_preserve_or_convert_the_expected_tags() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = format!(
        r#"{TEMPLATE}
export template<f32, Packed, 32, -4, true, "text", Packed, activate> as instance;"#
    );
    let (module, decisions) = compare(&parser, &source);
    module?;
    assert_eq!(
        decisions,
        [
            D::Arguments(vec![Supplied; 8]),
            D::Value(Dtype("f32".into())),
            D::Value(Codec("Packed".into())),
            D::Value(Int(32)),
            D::Value(Int(-4)),
            D::Value(Bool(true)),
            D::Value(Str("text".into())),
            D::Value(Ident("Packed".into())),
            D::Value(FnRef("activate".into())),
        ]
    );
    for (ty, input, expected) in [
        (
            Kind::ComptimeU32,
            Int(i64::from(u32::MAX)),
            D::Value(Int(i64::from(u32::MAX))),
        ),
        (Kind::ComptimeI64, Int(i64::MIN), D::Value(Int(i64::MIN))),
        (
            Kind::ComptimeStr,
            Str("π\0".into()),
            D::Value(Str("π\0".into())),
        ),
        (
            Kind::ComptimeIdent,
            FnRef("relu".into()),
            D::Value(Ident("relu".into())),
        ),
        (
            Kind::ComptimeIdent,
            Dtype("f16".into()),
            D::Value(Ident("f16".into())),
        ),
        (Kind::ComptimeIdent, Str("x".into()), D::Incompatible),
        (
            Kind::Dtype,
            Ident("f16".into()),
            D::Value(Dtype("f16".into())),
        ),
        (Kind::Dtype, Ident("f16\0x".into()), D::Incompatible),
    ] {
        assert_eq!(parser.plan_generic(R::Coerce(&ty, &input))?, expected);
    }
    Ok(())
}

#[test]
fn arity_checks_preserve_evaluation_and_lookup_order() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (args, diagnostic, last) in [
        ("1/0,1,2,3,4,5,6,7,8", "takes at most 8", D::TooMany),
        (
            "1/0",
            "division by zero",
            D::Arguments(vec![
                Supplied, Missing, Missing, Missing, Missing, Missing, Missing, Missing,
            ]),
        ),
        (
            "f32",
            "missing required generic argument",
            D::Value(Dtype("f32".into())),
        ),
        ("q32", "generic dtype parameter", D::Incompatible),
        (
            "f32,Absent",
            "references unknown codec",
            D::Value(Codec("Absent".into())),
        ),
        ("f32,1", "expects a declared", D::Incompatible),
        ("f32,Packed,-1", "out of range", D::OutOfRange),
        ("f32,Packed,4294967296", "out of range", D::OutOfRange),
        ("f32,Packed,true", "incompatible value", D::Incompatible),
        (
            r#"f32,Packed,32,-4,true,"x",Packed,max"#,
            "unknown function",
            D::Value(FnRef("max".into())),
        ),
        (
            r#"f32,Packed,32,-4,true,"x",Packed,1"#,
            "incompatible value",
            D::Incompatible,
        ),
    ] {
        let source = format!("{TEMPLATE}\nexport template<{args}> as sample;");
        let (result, decisions) = compare(&parser, &source);
        let error = result.unwrap_err();
        assert!(error.message.contains(diagnostic), "{args} {error}");
        assert_eq!(decisions.last(), Some(&last), "{args}");
    }
    Ok(())
}

#[test]
fn export_rows_drive_distinct_kernel_loop_bounds() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let (module, decisions) = compare(
        &parser,
        r#"
kernel combine<comptime N: u32>(act x: f32, out y: f32, param n: u32) {
    map i in 0..n {
        let mut v = x[i];
        comptime for step in 0..N { v = v + f32(step); }
        y[i] = v;
    }
}
for comptime (N, label) in [(2, "first"), (3, "second")] {
    export combine<N> as label;
}
"#,
    );
    assert_eq!(module?.kernels.len(), 2);
    assert_eq!(
        decisions,
        [
            D::Rows(2),
            D::Arguments(vec![Supplied]),
            D::Value(Int(2)),
            D::Bounds,
            D::Integers(vec![0, 1]),
            D::Arguments(vec![Supplied]),
            D::Value(Int(3)),
            D::Bounds,
            D::Integers(vec![0, 1, 2]),
        ]
    );
    Ok(())
}

#[test]
fn invalid_rows_do_not_hide_earlier_operand_errors() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (iter, decision, diagnostic) in [
        (
            "(x,y) in 1/0..2",
            D::BindingMismatch,
            "requires a list of tuples",
        ),
        (
            "x in [(1,2)]",
            D::BindingMismatch,
            "cannot iterate over a list of tuples",
        ),
        ("(x,y) in [(1/0,2),(3)]", D::Rows(1), "division by zero"),
        (
            "(x,y) in [(1,2),(3,4,1/0)]",
            D::Rows(1),
            "expected 2 elements, found 3",
        ),
        (
            "(x,y) in [(1),(2,3)]",
            D::Rows(0),
            "expected 2 elements, found 1",
        ),
        ("i in -1..4096", D::Limit, "exceeds limit of 4096"),
    ] {
        let (result, decisions) = compare(&parser, &format!("for comptime {iter} {{}}"));
        let error = result.unwrap_err();
        assert!(error.message.contains(diagnostic), "{iter} {error}");
        assert_eq!(decisions.last(), Some(&decision), "{iter}");
    }
    Ok(())
}

#[test]
fn signed_ranges_stop_on_the_exact_boundary() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let range = |start, end, inclusive| {
        parser.plan_generic(R::Range {
            start,
            end,
            inclusive,
            function: false,
        })
    };
    for (start, end, inclusive) in [
        (i64::MIN, i64::MIN + 2, true),
        (i64::MAX - 1, i64::MAX, true),
        (i64::MAX, i64::MAX, false),
        (i64::MAX, i64::MIN, true),
        (-257, 257, false),
        (-2048, 2047, true),
        (-2048, 2048, false),
    ] {
        let values = if inclusive {
            (start..=end).collect()
        } else {
            (start..end).collect()
        };
        assert_eq!(range(start, end, inclusive)?, D::Integers(values));
    }
    assert_eq!(range(-2048, 2048, true)?, D::Limit);
    assert_eq!(range(i64::MIN, i64::MAX, false)?, D::Limit);
    Ok(())
}

#[test]
fn function_batches_preserve_early_returns_and_inclusive_maximum() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let (module, decisions) = compare(
        &parser,
        r"
comptime fn count(n: i64) -> i64 {
    let mut result: i64 = 0;
    for i in 1..=n { result = result + 1; }
    result
}
comptime fn first(n: i64) -> i64 {
    for i in n..=9223372036854775807 { return i; }
    0
}
kernel sample<comptime N: i64>(act x: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = x[i]; }
}
export sample<count(130)> as many;
export sample<first(7)> as early;
export sample<first(9223372036854775807)> as last;
",
    );
    let module = module?;
    for (name, value) in [("many", 130), ("early", 7), ("last", i64::MAX)] {
        assert_eq!(
            module.symbol_provenance[name].bound_args[0].1,
            value.to_string()
        );
    }
    let batches: Vec<_> = decisions
        .into_iter()
        .filter_map(|d| match d {
            D::Integers(v) => Some(v),
            _ => None,
        })
        .collect();
    assert_eq!(
        batches,
        [
            (1..=64).collect::<Vec<_>>(),
            (65..=128).collect(),
            vec![129, 130],
            (7..=70).collect(),
            vec![i64::MAX],
        ]
    );
    Ok(())
}

#[test]
fn exact_batches_restore_shadowed_parameters_and_consume_fuel() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = r"
comptime fn shadow(i: i64, n: i64) -> i64 {
    for i in 0..n {}
    i
}
kernel probe<comptime N: i64>(act x: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = x[i]; }
}
export probe<shadow(42,64)> as full;
export probe<shadow(42,0)> as empty;
";
    let (module, _) = compare(&parser, source);
    let module = module?;
    for name in ["full", "empty"] {
        assert_eq!(module.symbol_provenance[name].bound_args[0].1, "42");
    }

    let exhausted = format!("{source}export probe<shadow(42,9223372036854775807)> as long;");
    let (result, decisions) = compare(&parser, &exhausted);
    assert!(result.unwrap_err().message.contains("exceeded fuel limit"));
    assert!(matches!(decisions.last(), Some(D::Integers(_))));
    Ok(())
}

#[cfg(feature = "keel")]
#[test]
fn inclusive_endpoint_changes_the_executed_kernel() -> anyhow::Result<()> {
    let source = r#"
comptime fn tail(first: i64) -> u32 {
    let mut count: u32 = 0u;
    for i in first..=9223372036854775807 { count = count + 1u; }
    count
}
kernel offset<comptime K: u32, comptime Stop: u32 = K + 1>(
    act x: f32, out y: f32
) {
    block {
        let i = tid_x();
        lane_if i < 32u {
            let mut v = x[i];
            comptime for j in 1..Stop { v = v + f32(j); }
            y[i] = v;
        }
    }
    schedule { threads: 32; }
}
for comptime (first, label) in [(9223372036854775807, "plus1"), (9223372036854775805, "plus6")] {
    export offset<tail(first)> as label;
}
"#;
    // One or three inclusive iterations give the sums 1 and 1 + 2 + 3.
    native::check_exports(source, &[("plus1", |x| x + 1.0), ("plus6", |x| x + 6.0)])
}
