//! Concrete scalar functions in single-dispatch host modules.

use std::fmt::Write as _;

use laminar_core::lang::{ParseError, host::HostProgram};

const TWICE: &str = include_str!("../../../examples/host/twice.lam");
const SQUARE: &str = "fn square_value(x: f32) -> f32 { x * x }";

fn module(body: &str, helpers: &str) -> String {
    format!("{}\n{helpers}\n", TWICE.replace("x[i] + x[i]", body))
}

fn reject(body: &str, helpers: &str) -> ParseError {
    HostProgram::parse(&module(body, helpers), "main").unwrap_err()
}

#[test]
fn forward_calls_preserve_binding_order_and_grouping() -> anyhow::Result<()> {
    // The scalar `run` has the same spelling as the dispatch method. Its
    // parameters shadow the map's index and tensor in a different scope.
    let source = module(
        "run(x[i]+x[i],square_value(x[i]),)",
        &format!("fn run(i:f32,x:f32,)->f32{{x*(i*x)+square_value(i)}}\n{SQUARE}"),
    );
    let program = HostProgram::parse(&source, "main")?;
    let expected = HostProgram::parse(
        &module(
            "x[i] * x[i] * ((x[i] + x[i]) * (x[i] * x[i])) + (x[i] + x[i]) * (x[i] + x[i])",
            "",
        ),
        "main",
    )?;
    assert_eq!(program.kernel(), expected.kernel());
    let printed = program.to_string();
    assert!(printed.contains("run(x[i] + x[i], square_value(x[i]))"));
    assert!(printed.contains("x * (i * x) + square_value(i)"));
    assert!(printed.find("fn run(").unwrap() < printed.find("fn square_value(").unwrap());
    let reparsed = HostProgram::parse(&printed, "main")?;
    assert_eq!(reparsed.kernel(), expected.kernel());
    assert_eq!(reparsed.to_string(), printed);
    Ok(())
}

#[test]
fn calls_require_the_declared_number_of_scalar_arguments() {
    let declaration = format!("{}:4", TWICE.lines().count() + 2);
    for call in ["square_value()", "square_value(x[i], x[i])"] {
        let error = reject(call, SQUARE);
        assert_eq!(error.span.line, 2, "{error}");
        assert!(error.message.contains("square_value"), "{error}");
        assert!(error.message.contains(&declaration), "{error}");
    }
    for argument in ["x", "&x", "i", "N", "x[i+1]", "other[i]"] {
        let error = reject(&format!("square_value({argument})"), SQUARE);
        assert_eq!(error.span.line, 2, "{error}");
    }
}

#[test]
fn scalar_helpers_cannot_be_entries_or_dispatch_targets() {
    let source = module("square_value(x[i])", SQUARE);
    assert!(HostProgram::parse(&source, "square_value").is_err());
    for bad in [
        source.replace("dev.run(twice, x)", "dev.run(square_value, x)"),
        source.replace("demo(&dev, &x)", "square_value(&dev, &x)"),
    ] {
        let error = HostProgram::parse(&bad, "main").unwrap_err();
        assert!(error.message.contains("square_value"), "{error}");
    }
}

#[test]
fn scalar_calls_require_a_pure_scalar_callee() {
    for target in ["main", "demo", "twice", "undefined"] {
        let error = reject(&format!("{target}(x[i])"), "");
        assert_eq!(error.span.line, 2, "{error}");
        assert!(error.message.contains(target), "{error}");
        let helper = format!("fn unused(z: f32) -> f32 {{ {target}(z) }}");
        let error = reject("x[i]", &helper);
        assert!(error.message.contains(target), "{error}");
    }
    let first = "fn first(a: f32, b: f32) -> f32 { a }";
    let error = reject("first(x[i], missing(x[i]))", first);
    assert!(error.message.contains("missing"), "{error}");
}

#[test]
fn unused_definitions_still_check_types_bindings_and_effects() {
    for helper in [
        "fn bad(a: f16) -> f32 { a }",
        "fn bad(a: f32, b: u32) -> f32 { a * b }",
        "fn bad(a: f32) -> u32 { a }",
        "fn bad(a: f32) -> f32 { a + x }",
        "fn bad(a: f32) -> f32 { a[i] }",
        "fn bad(a: f32) -> f32 { Cpu::new() }",
        "fn bad(a: f32) -> f32 { dev.run(twice, a) }",
        "fn bad(a: f32, a: f32) -> f32 { a }",
        "fn twice(a: f32) -> f32 { a }",
        "fn demo(a: f32) -> f32 { a }",
        "fn bad(a: f32) -> f32 { a } fn bad(b: f32) -> f32 { b }",
        "kernel bad(y: f32[K]) -> f32[K] { map j in 0..K { missing(y[j]) } }",
    ] {
        let error = reject("x[i]", helper);
        assert!(error.span.line > TWICE.lines().count(), "{helper}: {error}");
    }
}

#[test]
fn locals_hide_callable_names() {
    for binding in ["x", "i", "N"] {
        let helper = format!("fn {binding}(v: f32) -> f32 {{ v }}");
        let error = reject(&format!("{binding}(x[i])"), &helper);
        assert_eq!(error.span.line, 2, "{error}");
    }
    reject(
        "x[i]",
        &format!("{SQUARE}\nfn bad(square_value: f32) -> f32 {{ square_value(square_value) }}"),
    );
}

#[test]
fn recursion_is_rejected_even_in_discarded_arguments() {
    for helpers in [
        "fn looped(v: f32) -> f32 { looped(v) }",
        "fn looped(v: f32) -> f32 { other(v) }
         fn other(v: f32) -> f32 { looped(v) }",
        "fn first(a: f32, b: f32) -> f32 { a }
         fn looped(v: f32) -> f32 { first(v, looped(v)) }",
    ] {
        let error = reject("x[i]", helpers);
        assert!(
            error.message.contains("recurs") || error.message.contains("cycle"),
            "{error}"
        );
    }
}

#[test]
fn expansion_limit_counts_duplicated_operations() -> anyhow::Result<()> {
    let mut expr = "x[i]".to_owned();
    for _ in 0..6 {
        expr = format!("square_value({expr})");
    }
    // Six squares expand into 63 multiplies. One more addition fits.
    HostProgram::parse(&module(&format!("{expr} + x[i]"), SQUARE), "main")?;
    reject(&format!("{expr} + x[i] + x[i]"), SQUARE);
    reject(&format!("square_value({expr})"), SQUARE);
    Ok(())
}

#[test]
fn identity_chains_are_bounded_even_without_arithmetic() -> anyhow::Result<()> {
    // Replaying each call recursively would visit 2^63 identity calls.
    let mut helpers = String::from("fn f0(v: f32) -> f32 { v }\n");
    for i in 1..64 {
        let prev = i - 1;
        writeln!(helpers, "fn f{i}(v: f32) -> f32 {{ f{prev}(f{prev}(v)) }}")?;
    }
    let chain = HostProgram::parse(&module("f63(x[i])", &helpers), "main")?;
    let identity = HostProgram::parse(&module("x[i]", ""), "main")?;
    assert_eq!(chain.kernel(), identity.kernel());
    helpers.push_str("fn f64(v: f32) -> f32 { f63(v) }");
    let error = reject("f64(x[i])", &helpers);
    assert!(error.message.contains("64"), "{error}");
    Ok(())
}

#[test]
fn nested_calls_at_the_parser_limit_round_trip() -> anyhow::Result<()> {
    let body = format!("{}x[i]{}", "id(".repeat(64), ")".repeat(64));
    let helpers = "fn id(v: f32) -> f32 { v }";
    let program = HostProgram::parse(&module(&body, helpers), "main")?;
    assert_eq!(program.compile()?.run(&[-1., 2.])?, [-1., 2.]);
    assert_eq!(
        HostProgram::parse(&program.to_string(), "main")?.kernel(),
        program.kernel()
    );
    reject(&format!("id({body})"), helpers);
    Ok(())
}

#[test]
fn generic_signatures_point_to_the_concrete_subset() {
    let error = reject(
        "x[i]",
        "fn square<T: Copy + Mul<Output = T>>(x: T) -> T { x * x }",
    );
    assert!(error.message.contains("concrete f32"), "{error}");
}
