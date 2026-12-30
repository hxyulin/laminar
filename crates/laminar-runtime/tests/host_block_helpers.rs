//! Compare expanded helper bodies and first diagnostics before specialization.

use std::cell::RefCell;

use laminar_core::lang::{
    LamModule, ParseError,
    lexer::tokenize,
    parser::{
        BlockHelperRequest,
        BlockHelperRequest::{Call, Value, Void},
        Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(
    parser: &WordExecutable,
    source: &str,
    expected_requests: &[BlockHelperRequest],
) -> Result<LamModule, ParseError> {
    let file = Some("block_helpers.lam");
    let expected = parse_module_unresolved(source, file);
    let requests = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        source,
        file,
        Frontend {
            blocks: Some(&|tokens, context| parser.parse_block(tokens, context)),
            block_bindings: Some(&|tokens, request| parser.parse_block_binding(tokens, request)),
            block_exprs: Some(&|tokens| parser.parse_block_expr(tokens)),
            block_flow: Some(&|tokens, request| parser.parse_block_flow(tokens, request)),
            block_memory: Some(&|tokens, request| parser.parse_block_memory(tokens, request)),
            block_helpers: Some(&|tokens, request| {
                requests.borrow_mut().push(request);
                parser.parse_block_helpers(tokens, request)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, expected, "{source}");
    assert_eq!(requests.into_inner(), expected_requests, "{source}");
    actual
}

fn nested_calls(parser: &WordExecutable) -> Result<LamModule, ParseError> {
    let source = r"
        fn lift(x: f32) -> f32 { let t = x * 2.0; return t + 1.0; }
        codec Scale {
            storage: u32, group_size: 4, elems_per_word: 2,
            fn write(dst: &mut global<f32>, i: u32, x: f32) {
                let t = lift(x);
                dst[i] = t;
                return;
            }
        }
        fn apply(dst: &mut global<f32>, i: u32, x: f32) {
            Scale::write(dst, i, lift(x),);
        }
        kernel project(act x: f32, out y: f32) {
            block {
                let i = tid_x();
                lane_if (i < 32u) { apply(y, i, x[i]); }
            }
            schedule { threads: 32; }
        }
    ";
    compare(
        parser,
        source,
        &[
            Call, Void, Call, Value, Value, Void, Value, Value, Void, Void,
        ],
    )
}

#[test]
fn nested_argument_statements_precede_the_qualified_call_body() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    nested_calls(&parser)?;
    Ok(())
}

#[test]
fn repeated_expansions_keep_scopes_assignments_and_conditional_tails() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = r"
        fn adjust(x: f32) -> f32 {
            let mut t = x + 1.0;
            lane_if x > 0.0 { let t = x * x; }
            t = t + 1.0;
            if x > 0.0 { t } else { -t }
        }
        kernel k() {
            block {
                let t = 0.0;
                let first = adjust(t);
                let second = adjust(first + t);
            }
        }
    ";
    compare(&parser, source, &[Value; 8])?;
    Ok(())
}

#[test]
fn uniform_calls_flush_pending_statements_at_returns_and_tails() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = r"
        uniform fn start() { sync(cta, shared); return; }
        uniform fn next(x: u32) -> u32 { let t = x + 1u; t }
        uniform fn pick(x: u32) -> u32 { start(); return next(x); }
        uniform fn twice(x: u32) -> u32 { next(pick(x)) }
        kernel k() { block { let b = twice(bid_x()); } }
    ";
    compare(
        &parser,
        source,
        &[
            Value, Value, Call, Void, Void, Value, Value, Value, Value, Value,
        ],
    )?;
    Ok(())
}

#[test]
fn registration_and_context_decide_whether_to_parse_a_call() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = r"
        fn sync() { return; }
        fn shared() {}
        kernel k() { block { sync(); lane_if (true) { shared(); sync(); } } }
    ";
    compare(&parser, source, &[Call, Void, Call, Call, Void])?;
    // A statement call discards the explicit return value and uses the void grammar.
    compare(
        &parser,
        "fn f(x: f32) -> f32 { return x; } kernel k() { block { f(1.0); } }",
        &[Call, Void],
    )?;
    for source in [
        "fn shared() {} kernel k() { block { shared(); } }",
        "fn f() {} kernel k() { block { Missing::f(); } }",
        "uniform fn f() {} kernel k() { block { lane_if true { f(?); } } }",
    ] {
        assert!(compare(&parser, source, &[]).is_err());
    }
    Ok(())
}

#[test]
fn invalid_calls_and_returns_keep_the_first_diagnostic() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for call in [
        "f();",
        "f(?,);",
        "f(1.0 2.0);",
        "f(1.0)",
        "f(missing(2.0), ?);",
    ] {
        let source = format!("fn f(x: f32) {{}} kernel k() {{ block {{ {call} }} }}");
        assert!(compare(&parser, &source, &[Call]).is_err());
    }
    for prefix in ["", "uniform "] {
        for body in ["return;", "return 1.0", "return ?;", "1.0 unexpected"] {
            let source = format!(
                "{prefix}fn f() -> f32 {{ {body} }} kernel k() {{ block {{ let v = f(); }} }}"
            );
            assert!(compare(&parser, &source, &[Value]).is_err());
        }
        let source =
            format!("{prefix}fn f() {{ return; let v = ?; }} kernel k() {{ block {{ f(); }} }}");
        assert!(compare(&parser, &source, &[Call, Void]).is_err());
    }
    Ok(())
}

#[test]
fn token_windows_distinguish_indexed_stores_loads_and_conditional_tails() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for width in [16, 32, 64, 128] {
        let sum = " + 1u".repeat(width / 2 - 3);
        let call = format!(
            "fn consume(x: u32) {{ return; }}
            kernel k() {{ block {{ consume(tid_x(){sum},); }} }}"
        );
        compare(&parser, &call, &[Call, Void])?;
        assert!(compare(&parser, &call.replace(",);", ", ?);"), &[Call]).is_err());
        let element = format!("dst[ids[i{sum}]]");
        let source = format!(
            "fn bump(dst: &mut global<f32>, ids: &global<u32>, i: u32) -> f32 {{
                {element} = 2.0;
                {element}
            }}
            kernel k(act input: u32, out y: f32) {{ block {{ let v = bump(y, input, tid_x()); }} }}"
        );
        compare(&parser, &source, &[Value, Value])?;
        let source = format!(
            "fn pick(i: u32) -> u32 {{ if i > 0u {{ i{sum} }} else {{ 1u }} }}
            kernel k() {{ block {{ let v = pick(tid_x()); }} }}"
        );
        compare(&parser, &source, &[Value])?;
        let invalid = source.replace("else { 1u }", "else { ? }");
        assert!(compare(&parser, &invalid, &[Value]).is_err());
    }
    Ok(())
}

#[cfg(feature = "keel")]
#[test]
fn nested_helpers_double_and_increment_each_lane_twice_on_keel() -> anyhow::Result<()> {
    use laminar_keel::KeelJitRuntime;

    let parser = compile(PARSER)?;
    let module = nested_calls(&parser)?;
    let input: Vec<_> = (-16i16..16)
        .flat_map(|i| f32::from(i).to_ne_bytes())
        .collect();
    let mut expected = vec![0x55; 16];
    expected.extend((-16i16..16).flat_map(|i| (4.0 * f32::from(i) + 3.0).to_ne_bytes()));
    expected.extend([0x55; 16]);
    for optimize in [false, true] {
        let mut runtime = KeelJitRuntime::with_optimize(optimize)?;
        runtime.compile_and_load(&module.kernels[0])?;
        let mut x = input.clone();
        let mut output = vec![0x55; expected.len()];
        runtime.launch("project", &mut [&mut x, &mut output[16..]], &[], [1; 3])?;
        assert_eq!(output, expected, "optimize={optimize}");
        assert_eq!(x, input);
    }
    Ok(())
}
