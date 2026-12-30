//! Compare typed control flow and first diagnostics before specialization.

use std::cell::RefCell;

use laminar_core::lang::{
    lexer::tokenize,
    parser::{
        BlockFlowRequest,
        BlockFlowRequest::{
            ComptimeElse, ComptimeFor, ComptimeIf, For, LaneElse, LaneIf, UniformElse, UniformIf,
        },
        Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(parser: &WordExecutable, body: &str, valid: bool) -> Vec<BlockFlowRequest> {
    let src = format!("kernel k(act x: u32, out y: u32, param n: u32) {{ block {{ {body} }} }}");
    let file = Some("block_flow.lam");
    let expected = parse_module_unresolved(&src, file);
    assert_eq!(expected.is_ok(), valid, "{body}: {expected:?}");
    let requests = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        &src,
        file,
        Frontend {
            blocks: Some(&|tokens, context| parser.parse_block(tokens, context)),
            block_bindings: Some(&|tokens, request| parser.parse_block_binding(tokens, request)),
            block_exprs: Some(&|tokens| parser.parse_block_expr(tokens)),
            block_flow: Some(&|tokens, request| {
                requests.borrow_mut().push(request);
                parser.parse_block_flow(tokens, request)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, expected, "{body}");
    let requests = requests.into_inner();
    assert!(!requests.is_empty(), "{body}");
    requests
}

#[test]
fn branch_chains_keep_their_context_and_scopes() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let body = r"
        let i = tid_x();
        if_uniform n == 0u { return; }
        if_uniform (n < 4u) {
            local tmp: [u32; 4];
            lane_if i < n { tmp[i] = x[i]; }
        } else if_uniform n == 4u { sync(cta, shared); }
        else {
            lane_if (i == 0u) { y[0] = n; }
            else if i < n { if x[i] > 0u { y[i] = x[i]; } else { y[i] = 1u; } }
            else lane_if i == n { y[i] = 0u; } else {}
        }
    ";
    assert_eq!(
        compare(&parser, body, true),
        [
            UniformIf,
            UniformIf,
            LaneIf,
            UniformElse,
            UniformIf,
            UniformElse,
            LaneIf,
            LaneElse,
            LaneIf,
            LaneIf,
            LaneElse,
            LaneElse,
            LaneIf,
            LaneElse,
        ]
    );
    for body in [
        "if_uniform true {} else if_uniform false { return; }",
        "lane_if x[n] != 0u { lane_if true {} else if false {} }",
        "lane_if tid_x() == 0u { y[0] = n; } lane_if true { y[0] = n; }",
        "if_uniform (if true { n } else { 0u }) > 0u { sync(cta, shared); }",
    ] {
        compare(&parser, body, true);
    }
    Ok(())
}

#[test]
fn typed_and_inferred_loops_keep_bounds_steps_and_unroll_factors() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let body = r"
        let i: u64 = 0u64;
        for_uniform i: u32 in 0u..n step 2u unroll 4 {
            lane_for j in tid_x()..n - i step bdim_x() {
                for k in i..j { y[k] = x[k]; }
            }
        }
        for_uniform j in i..8u64 {}
    ";
    assert_eq!(compare(&parser, body, true), [For; 4]);
    for body in [
        "for_uniform i: i32 in -4i32..4i32 step 1i32 unroll {}",
        "for_uniform i in 0. .n {}",
        "for_uniform i in 16u..0u shr 1 {}",
        "for_uniform i in n >> 1..0u shr (3u + 5 u32) * 2usize / 4u64 % 3 unroll 2 + 2 {}",
        "lane_for j in 0u..n unroll 1 * (2 + 1) - 1 {}",
        "lane_for j in x[n]..max(n, 4u) step (n << 2) + 1u {}",
        "lane_for j in tid_x()..n { for i: u64 in 16u64..0u64 shr 1u unroll {} }",
        "lane_for j in 1u..if n > 1u { n } else { 2u } step 2u {}",
        "let step = 1u; let unroll = 8u; let shr = 2u; for_uniform shr in step..unroll step shr + 1u unroll {}",
        "for_uniform i in vec_extract<u32>(vec_load<u32x4>(x, n), 2)..n {}",
    ] {
        compare(&parser, body, true);
    }
    Ok(())
}

#[test]
fn comptime_aliases_work_in_uniform_and_lane_bodies() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let body = r#"
        comptime if arch == "cuda_sm120a" { comptime_for i in 0u..2u { y[i] = n; } }
        else comptime_if backend == "metal" {}
        else comptime if f32 != u32 {}
        else if false {} else {}
        lane_if true {
            comptime for j in 2u..4u + 1u {
                comptime_if j == 2u { y[j] = j; } else if true { y[j] = x[j]; }
            }
        }
    "#;
    assert_eq!(
        compare(&parser, body, true),
        [
            ComptimeIf,
            ComptimeFor,
            ComptimeElse,
            ComptimeIf,
            ComptimeElse,
            ComptimeIf,
            ComptimeElse,
            ComptimeIf,
            ComptimeElse,
            LaneIf,
            ComptimeFor,
            ComptimeIf,
            ComptimeElse,
            ComptimeIf,
        ]
    );
    Ok(())
}

#[test]
fn malformed_headers_preserve_the_first_error_and_span() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for body in [
        "if_uniform ? {}",
        "if_uniform true return;",
        "if_uniform n == 0u { return }",
        "if_uniform true { return 0; }",
        "if_uniform true { return; sync(cta, shared); }",
        "if_uniform true { return; } else {}",
        "if_uniform true {} else if_uniform false { return; } else if_uniform true {}",
        "if_uniform true {} else if true {}",
        "lane_if true {} else if_uniform true {}",
        "lane_if true {} else if ? {}",
        "lane_if true { return; }",
        "lane_if true { sync(cta, shared); }",
        "lane_if true { local tmp: [u32; 1]; } else { y[0] = tmp[0]; }",
        "if_uniform true { local tmp: [u32; 1]; } lane_if true { y[0] = tmp[0]; }",
        "comptime_if true {} else comptime for i in 0..4 {}",
        "comptime if arch == bad {}",
        "comptime_for ? in 0..2 {}",
        "comptime for i: u32 in 0..2 {}",
        "comptime_for j in 0..=4 {}",
        "comptime for i in 0..2 step 2 {}",
        "for_uniform ? in 0..n {}",
        "for_uniform i: ? in 0..n {}",
        "for_uniform i: unknown ?",
        "for_uniform i 0..n {}",
        "for_uniform i in 1 {}",
        "for_uniform i in 0 . ? {}",
        "for_uniform i in 0.. {}",
        "for_uniform i in missing[n]..n step ?",
        "for_uniform i in 0..bad() + ?",
        "for_uniform i in 0..n step ? {}",
        "lane_for i in 0..n step n as bad ?",
        "lane_for i in 0..n step 2u shr 1 {}",
        "lane_for i in 0..n shr ? {}",
        "lane_for i in 0..n shr (2 + ) unroll {}",
        "lane_for i in 0..n shr 1\nu32 {}",
        "lane_for i in 0..n shr 2 / 0 unroll ?",
        "lane_for i in 0..n shr 1 - 2 ?",
        "lane_for i in 0..n unroll 4294967296 ?",
        "lane_for i in 0..n unroll (2 + 3) {}",
        "lane_for i in 0..n unroll 1 % 0 {}",
        "lane_for i in 0..n unroll 1u8 {}",
        "lane_for i in 0..n unroll 2 unroll 3 {}",
    ] {
        compare(&parser, body, false);
    }
    Ok(())
}

#[test]
fn lookahead_survives_window_growth() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for width in [16, 32, 64, 128] {
        // End the window exactly at the opening brace, then at the closing brace.
        let sum = "1 + ".repeat(width / 2 - 2);
        let early = format!("if_uniform n == {sum}0 {{ return; }}");
        compare(&parser, &early, true);
        let sum = "1 + ".repeat(width / 2 - 4);
        let early = format!("if_uniform n == {sum}0u {{ return; }}");
        compare(&parser, &format!("{early} else {{}}"), false);
        // The first dot, first angle bracket or last integer is at the boundary.
        let sum = "1 + ".repeat(width / 2 - 2);
        compare(
            &parser,
            &format!("for_uniform i in {sum}n..128u {{}}"),
            true,
        );
        compare(&parser, &format!("lane_if (({sum}n << 2)) == n {{}}"), true);
        let factor = "1 + ".repeat(width / 2 - 4);
        let header = format!("lane_for i in 0..n shr {factor}1");
        compare(&parser, &format!("{header} + 2 unroll 4 {{}}"), true);
        compare(&parser, &format!("{header} / 0 {{}}"), false);
    }
    Ok(())
}
