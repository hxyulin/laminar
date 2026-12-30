//! Check the saved block parser against Rust before running any lowering passes.

use std::cell::RefCell;

use laminar_core::lang::{
    lexer::tokenize,
    parser::{
        BlockBindingRequest,
        BlockBindingRequest::{Let, Local, Shared},
        BlockContext,
        BlockContext::{Block, Lane, Top},
        Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(
    parser: &WordExecutable,
    src: &str,
    valid: bool,
    contexts: &[BlockContext],
    bindings: &[BlockBindingRequest],
) {
    let file = Some("blocks.lam");
    let expected = parse_module_unresolved(src, file);
    assert_eq!(expected.is_ok(), valid, "{src}: {expected:?}");
    let statements = RefCell::new(Vec::new());
    let declarations = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        src,
        file,
        Frontend {
            blocks: Some(&|tokens, context| {
                statements.borrow_mut().push(context);
                parser.parse_block(tokens, context)
            }),
            block_bindings: Some(&|tokens, request| {
                declarations.borrow_mut().push(request);
                parser.parse_block_binding(tokens, request)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, expected, "{src}");
    assert_eq!(statements.into_inner(), contexts, "{src}");
    assert_eq!(declarations.into_inner(), bindings, "{src}");
}

#[test]
fn barriers_comments_and_async_copies_stop_at_their_terminators() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r#"
        kernel stage(act x: f32) {
            block {
                shared s: [f32; 64];
                pdl_wait();
                comment("load λ; }");
                async_copy(s[tid_x()], x[tid_x()], 4, align=static(4), label="copy");
                async_commit();
                async_wait((3u32 + 5 usize) * 4u64 / 8 % 3 - 1);
                sync(cta, shared);
                sync(warp, none,);
                sync(cluster, global, exec_only);
                sync(device, constant, mem_only);
                sync(cta, register, exec_and_mem);
                let sum = block_reduce_sum(1.0, s, 64, true);
                pdl_trigger();
            }
            schedule { threads: 64; pdl: true }
        }
        "#,
        true,
        &[Top; 13],
        &[Shared, Let],
    );
    // Force more than one request window before the end of the expression.
    let sum = "1u + ".repeat(100);
    let src = format!("kernel k() {{ block {{ async_wait({sum}1); sync(cta, shared); }} }}");
    compare(&parser, &src, true, &[Top, Top], &[]);
    Ok(())
}

#[test]
fn nested_loops_and_branches_keep_lane_context_and_bindings() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r#"
        kernel branch(out y: u32, param n: u32) {
            block {
                shared data: [u32; 2 * 4] align 4 * 2 offset 16 = [1, 2, 3, 4,];
                local tmp: [u32; 4];
                let mut x: u32 = tid_x();
                if_uniform (n == 0u) { return; }
                for_uniform i: u32 in 0u..n step 4u unroll 2 {
                    if_uniform (i < n) { sync(cta, shared); }
                    else { comment("skip"); }
                    lane_if (x < n) {
                        local scratch: [u32; 4];
                        let j = x + i;
                        for k in 0u..4u {
                            if (j < n) { scratch[k] = data[k]; }
                            else { scratch[k] = 0u; }
                        }
                        x = j + scratch[0u];
                        atomic_add(shared, data[0u], 1u);
                        store<u32>(global, y, j, x, scope=disjoint, align=static(4));
                    }
                }
                lane_for t in x..n step 32u { y[t] = x; }
            }
        }
        "#,
        true,
        &[
            Top, Top, Top, Top, Top, Block, Block, Block, Block, Lane, Lane, Lane, Lane, Lane,
            Lane, Lane, Lane, Lane, Top, Lane,
        ],
        &[Shared, Local, Let, Local, Let],
    );
    compare(
        &parser,
        r#"
        kernel keywords(out comment: f32, out store: f32, act x: f32) {
            block {
                let v: f32x4 = vec_load<f32x4>(x, 0u);
                vec_store<f32x4>(store, 0u, v, label="all");
                comment[0u] = x[0u];
                store[1u] = x[1u];
                let mut comptime: u32 = 0u;
                comptime = 1u;
                comptime_if true { comptime_for i in 0u..2u { comment("a"); } }
                comptime for j in 0u..2u { comptime if true { store[j] = x[j]; } }
            }
        }
        "#,
        true,
        &[
            Top, Top, Top, Top, Top, Top, Top, Block, Block, Top, Block, Block,
        ],
        &[Let, Let],
    );
    Ok(())
}

#[test]
fn expanded_tiles_and_explicit_fragments_produce_the_same_ir_as_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r"
        kernel project<comptime N: u32>(act a: bf16, weight b: bf16, out c: f32) {
            block {
                shared s: SharedTile<bf16, N, N>;
                shared t: SharedTile<bf16, N, N, swizzle=xor(3,0,3)>;
                let mut acc: Frag<f32, N, N> = frag_zero();
                let va = TileView::from_global(a, rows=N, cols=N, stride=N);
                let vb = TileView::from_global(b, rows=N, cols=N, stride=N);
                let vc = TileView::from_global(c, rows=N, cols=N, stride=N);
                copy_tile(s, va.subtile(0u, 0u, N, N), stages=2);
                copy_tile(t, vb.subtile(0u, 0u, N, N));
                sync(cta, shared);
                mma_accum(acc, s, t);
                frag_store(acc, vc.subtile(0u, 0u, N, N));
            }
            schedule { threads: 32 }
        }
        export project<16> as project16;
        export project<8> as project8;
        ",
        true,
        &[Top; 22],
        &[Shared, Shared, Let, Shared, Shared, Let],
    );
    compare(
        &parser,
        r"
        kernel explicit(act a: f32, weight b: f32, out c: f32) {
            block {
                shared s: [f32; 256];
                shared t: [f32; 256];
                shared u: [f32; 256];
                copy_tile<f32, 16, 16>(global, a, 0u, 16u, shared, s, 0u, 16u);
                copy_tile<f32, 16, 16>(global, b, 0u, 16u, shared, t, 0u, 16u);
                frag_zero f: frag<f32, 16, 16>;
                mma_accum<16,16,16>(f, s, 0u, 16u, t, 0u, 16u, false);
                frag_store<f32,16,16>(f, global, c, 0u, 16u);
                mma_tile<16,16,16>(s, 0u, 16u, t, 0u, 16u, u, 16u, 16u, false, false);
            }
        }
        ",
        true,
        &[Top; 9],
        &[Shared; 3],
    );
    Ok(())
}

#[test]
fn inlined_helpers_and_generic_exports_parse_each_substituted_body() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    // A registered function takes precedence over the built-in with the same name.
    compare(
        &parser,
        r#"fn sync() { comment("ok"); } kernel k() { block { sync(); lane_if (true) { sync(); } } }"#,
        true,
        &[Lane, Top, Lane],
        &[],
    );
    let src = r"
        fn next(x: u32) -> u32 { let y = x + 1u; y }
        uniform fn barrier() { sync(cta, shared); }
        kernel generic<comptime N: u32>(out y: u32) {
            block {
                shared s: [u32; N];
                barrier();
                lane_if (tid_x() < N) { y[tid_x()] = next(tid_x()); }
                async_wait(N - 1);
            }
        }
        export generic<16> as first;
        export generic<32> as second;
    ";
    for (source, valid) in [(src.to_owned(), true), (src.replace("<32>", "<0>"), false)] {
        compare(
            &parser,
            &source,
            valid,
            &[
                Top, Block, Top, Lane, Lane, Top, Top, Block, Top, Lane, Lane, Top,
            ],
            &[Shared, Let, Shared, Let],
        );
    }
    Ok(())
}

#[test]
fn binding_options_and_first_errors_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r"
        comptime fn lanes(n: u32) -> u32 { n * 2u }
        kernel arrays() {
            block {
                shared a: [f32; lanes(2)] offset (2 + 2) align 4 = [-1, 0, -2.5, 3.25,] align 8;
                shared b: [i32; 2] = [] offset 32 align 2u * 2;
                local scratch: [f16; lanes(lanes(1)) + 4];
                let arr: [u32; (2 + 2) * 4u] = 0u;
                let f: frag<f32, lanes(8), if 3 > 2 { 16 } else { 8 }> = frag_zero();
            }
        }
        ",
        true,
        &[Top; 5],
        &[Shared, Shared, Local, Let, Let],
    );
    for (body, binding) in [
        ("let mut = 1u;", Let),
        ("let x: bad 1u;", Let),
        ("let a: [f16; 8 % 0] 1;", Let),
        ("let x: Frag<f32, 1 / 0, ?> = frag_zero();", Let),
        ("let x: frag<f32, 256, ?> = frag_zero();", Let),
        ("let x: Frag<f32, 16, 256> 0u;", Let),
        ("let x: [i32; 1\nu32] = 0u;", Let),
        ("local 2: [f32; 32];", Local),
        ("local l: [broken, 4];", Local),
        ("local l: [f16; 1 / 0] bad;", Local),
        ("shared s: [f32; 2] = [1, -bad];", Shared),
        ("shared s: [f32; 2] offset 1 - 2 align ;", Shared),
        ("shared s: [f32; 2] align 1 / 0 = [oops];", Shared),
        ("shared s: [f32; 2] align 16 offset;", Shared),
    ] {
        let src = format!("kernel bad() {{ block {{ {body} }} }}");
        compare(&parser, &src, false, &[Top], &[binding]);
    }
    compare(
        &parser,
        "kernel bad() { block { shared s: [u32; 2]; shared s ? } }",
        false,
        &[Top, Top],
        &[Shared, Shared],
    );
    for (partial, request) in [
        ("let x: [", Let),
        ("local x: [f16;", Local),
        ("shared s: [f16; 32] offset", Shared),
    ] {
        let src = format!("kernel bad() {{ block {{ {partial}");
        compare(&parser, &src, false, &[Top], &[request]);
    }
    Ok(())
}

#[test]
fn lane_collectives_are_rejected_before_reading_their_arguments() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for keyword in [
        "sync",
        "pdl_wait",
        "pdl_trigger",
        "mma_tile",
        "copy_tile",
        "frag_zero",
        "mma_accum",
        "frag_store",
        "async_copy",
        "async_commit",
        "async_wait",
        "if_uniform",
        "for_uniform",
        "return",
        "shared",
    ] {
        let src = format!("kernel bad() {{ block {{ lane_if (true) {{ {keyword} ? }} }} }}");
        compare(&parser, &src, false, &[Top, Lane], &[]);
    }
    compare(
        &parser,
        "kernel bad() { block { lane_if (true) { let x = block_reduce_sum(1.0, s, 2); } } }",
        false,
        &[Top, Lane],
        &[Let],
    );
    compare(
        &parser,
        "kernel bad() { block { if_uniform (true) { shared s: [i32; 2]; } } }",
        false,
        &[Top, Block],
        &[],
    );
    Ok(())
}

#[test]
fn invalid_calls_keep_reference_diagnostics_and_spans() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for body in [
        "sync();",
        "sync(bad, ?);",
        "sync(cta, ?);",
        "sync(cta, shared, ?);",
        "sync(cta shared);",
        "sync(cta, broken, ?);",
        "sync(cta, shared, wrong",
        "sync(cta, shared, exec_only,);",
        "sync(cta, shared) async_commit();",
        "pdl_wait(1);",
        "pdl_trigger()",
        "async_commit ?;",
        "async_wait();",
        "async_wait(4294967296;",
        "async_wait(4u32 % 0 + );",
        "async_wait(1 - 2",
        "async_wait(1 / 0 ?);",
        "async_wait(2\nusize);",
        "async_wait(1 + (3 * 2);",
        "async_wait(1u32 >> 1);",
        "comment(123);",
        "comment(\"first\", \"second\");",
        "comment;",
        "store ?;",
        "copy_tile?;",
        "frag_store(?);",
        "mma_accum?;",
        "unexpected();",
        "?",
    ] {
        let src = format!("kernel bad() {{ block {{ {body} }} }}");
        compare(&parser, &src, false, &[Top], &[]);
    }
    for partial in ["async_wait(", "sync(cta,", "sync(cta, shared,", "comment("] {
        let src = format!("kernel bad() {{ block {{ {partial}");
        compare(&parser, &src, false, &[Top], &[]);
    }
    Ok(())
}
