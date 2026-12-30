//! Compare saved schedule parsing with Rust, including expansion and error spans.

use std::cell::RefCell;

use laminar_core::lang::{
    lexer::tokenize,
    parser::{
        Frontend, ScheduleRequest,
        ScheduleRequest::{Block, Tile},
        parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(parser: &WordExecutable, src: &str, valid: bool, requests: &[ScheduleRequest]) {
    let file = Some("schedules.lam");
    let expected = parse_module_unresolved(src, file);
    assert_eq!(expected.is_ok(), valid, "{src}: {expected:?}");
    let seen = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        src,
        file,
        Frontend {
            schedules: Some(&|tokens, request| {
                seen.borrow_mut().push(request);
                parser.parse_schedule(tokens, request)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, expected, "{src}");
    assert_eq!(seen.into_inner(), requests, "{src}");
}

#[test]
fn tile_fields_and_transforms_preserve_values_defaults_and_order() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r"
        #[pdl(enabled = true, wait_after_preload = true, trigger = early_stage(0))]
        #[occupancy(min_blocks = 2, max_spills = 0)]
        kernel tiled() {
            schedule {
                threads: 128, rows_per_warp: 2, tile: Tile<16, 32, 8,>,
                split_k: 3, vec_bytes: 8, unroll: 4, load: cp_async,
                stages: 3, preload: 2, reduce: cluster(2), mma: cuda_m16n8k8_f16,
                staging: register_direct, k_reduce: row_invariant_tree,
                l2_swizzle: row_group(4), warp_spec: producer_consumer(1, 3),
                tile(16, k=8, 32,);
                stage_to(Shared, x, copy=cp_async, stages=3, swizzle=xor_128b);
                stage_to(local, y);
                vectorize(x, 4, proof=runtime_guarded(16, aligned));
                vectorize(y, 2, static_multiple(8));
                vectorize(z, 1);
                vectorize(runtime_guarded, 4, unaligned);
                guard_tail(cond_var=active, mma_label=compute);
                unroll(loop_var=k, factor=4);
                bind(i, thread_x);
            }
            map i in 0..4 {}
        }
        kernel tuple() {
            map i in 0..4 {}
            schedule { tile: (1, 2, 3,), l2_swizzle: col_group(8), threads: 32 }
        }
        ",
        true,
        &[Tile, Tile],
    );
    Ok(())
}

#[test]
fn launch_fields_evaluate_expressions_and_keep_attribute_defaults() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r"
        comptime fn product(a: u32, b: u32) -> u32 { a * b }
        #[occupancy(min_blocks = 3)]
        kernel launch() {
            block {}
            schedule {
                threads: [8 * (2 + 2), 2u32, 1,];
                grid: product(3, product(2, 4)),
                cluster: if true { let n: u32 = 1u; n + 1u } else { 4u };
                pdl: true, pdl_wait_after_preload: false,
                pdl_trigger: early_stage((1 + 2) * 2u);
            }
        }
        #[pdl(enabled = true, wait_after_preload = true, trigger = after_store)]
        kernel repeated() {
            block {}
            schedule {
                threads: 32; threads: 1 << 6; grid: [3, 2, 1], min_blocks: 1 + 1
            }
        }
        kernel skipped() {
            block {}
            schedule { threads: if true { 32 } else { x( }, grid: 4 }
        }
        kernel empty() { block {} schedule {} }
        kernel before() { schedule { threads: 32, reduce: cluster(2) } block {} }
        ",
        true,
        &[Block, Block, Block, Block, Tile],
    );
    Ok(())
}

#[test]
fn exports_parse_substituted_schedules() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r"
        kernel threads<comptime N: u32>() {
            map i in 0..4 {}
            schedule { threads: N, tile: (1, 1, N) }
        }
        kernel launch<comptime N: u32>() {
            block {}
            schedule { threads: N * 2; grid: [N, 1, 1] }
        }
        export threads<32> as tile32;
        export threads<64> as tile64;
        export launch<32> as launch32;
        export launch<64> as launch64;
        ",
        true,
        &[Tile, Tile, Block, Block],
    );
    compare(
        &parser,
        r"
        kernel launch<comptime N: u32>() {
            block {}
            schedule { threads: N, pdl_trigger: early_stage(N) }
        }
        export launch<32> as small;
        export launch<256> as large;
        ",
        false,
        &[Block, Block],
    );
    Ok(())
}

#[test]
fn named_argument_lookahead_crosses_token_windows() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    // Each tile call adds 16 tokens. The first window ends on the key "axis".
    for window in [16, 32, 256] {
        let calls = "tile(m=1,n=2,k=3,);".repeat(window / 16 - 1);
        let src = format!(
            "kernel k() {{ map i in 0..4 {{}}
                schedule {{ threads: 64, stages: 2, preload: 1, {calls} bind(axis=i, dim=lane); }}
            }}"
        );
        compare(&parser, &src, true, &[Tile]);
        compare(&parser, &src.replace("axis=i", "axis="), false, &[Tile]);
    }
    Ok(())
}

#[test]
fn tile_errors_keep_the_first_diagnostic_and_span() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for body in [
        "",
        "1",
        "threads 32",
        "threads: 32;",
        "threads: 32, threads: 64, ?",
        "threads: 4294967296, ?",
        "tile: Tile<1, 2, 3)",
        "tile: (1, 4294967296, ,",
        "tile: (1, 2 3)",
        "reduce: cluster(256,",
        "load: unknown, ?",
        "warp_spec: producer_consumer(2, )",
        "l2_swizzle: row_group",
        "unknown: ,",
        "unknown(,",
        "tile(1, 2, 3)",
        "tile(1, 2, 3, 4);",
        "tile(1, m=2, ?",
        "tile(1, 2;",
        "bind(axis=i, dim=bad, ?",
        "guard_tail(bad=1);",
        "stage_to(shared, x, swizzle=bad, ?",
        "stage_to(bad, x);",
        "vectorize(x, 256, ?",
        "vectorize(x, 4, runtime_guarded(16, 1));",
        "vectorize(x, 4, static_multiple(16);",
        "unroll(k, factor=);",
    ] {
        let prefix = if body.is_empty() || body.starts_with("threads") {
            ""
        } else {
            "threads: 32, "
        };
        let src = format!(
            "kernel k() {{ map i in 0..4 {{}} schedule {{\n /* π */ {prefix}{body}\n }} }}"
        );
        compare(&parser, &src, false, &[Tile]);
    }
    Ok(())
}

#[test]
fn launch_errors_keep_the_first_diagnostic_and_span() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for body in [
        "threads 32",
        "unknown: ,",
        "threads: 32 grid: 1",
        "threads: [32, 1]",
        "grid: [1, 2, 3, 4]",
        "grid: [1, 4294967296, ,",
        "threads: [1 / 0, ,",
        "grid: [4 - 5, 1, 1]",
        "threads: 4294967296; ?",
        "threads: missing(1, 2), ?",
        "cluster: (1 + 2;",
        "min_blocks: -1;",
        "pdl: 1",
        "pdl_wait_after_preload: yes, ?",
        "pdl_trigger: broken, ?",
        "pdl_trigger: early_stage(256;",
        "pdl_trigger: early_stage(1 / 0,",
    ] {
        let src = format!("kernel k() {{ block {{}} schedule {{\n /* π */ {body}\n }} }}");
        compare(&parser, &src, false, &[Block]);
    }
    Ok(())
}

#[test]
fn truncated_and_duplicate_schedules_preserve_dispatch() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (prefix, request) in [("map i in 0..4 {}", Tile), ("block {}", Block)] {
        for suffix in [
            "",
            "1",
            "{",
            "{ threads:",
            "{ threads: 32",
            "{ threads: 32 } schedule ? }",
        ] {
            let src = format!("kernel k() {{ {prefix} schedule {suffix}");
            compare(&parser, &src, false, &[request]);
        }
    }
    Ok(())
}
