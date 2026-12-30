//! Compare tile views and shorthand operations with Rust before specialization.

use std::cell::RefCell;

use laminar_core::lang::{
    LamModule, ParseError,
    lexer::tokenize,
    parser::{
        BlockViewRequest,
        BlockViewRequest::{CopyTile, FragStore, FragZero, MmaAccum, SharedTile, TileView},
        Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(
    parser: &WordExecutable,
    source: &str,
    expected_requests: &[BlockViewRequest],
) -> Result<LamModule, ParseError> {
    let file = Some("block_views.lam");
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
            block_tiles: Some(&|tokens, request| parser.parse_block_tiles(tokens, request)),
            block_views: Some(&|tokens, request| {
                requests.borrow_mut().push(request);
                parser.parse_block_views(tokens, request)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, expected, "{source}");
    assert_eq!(requests.into_inner(), expected_requests, "{source}");
    actual
}

fn kernel(body: &str) -> String {
    format!("kernel k(act x: f32, out y: f32, param n: u32) {{ block {{ {body} }} }}")
}

#[test]
fn mixed_operations_keep_comptime_dimensions_and_view_offsets() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = r#"
        comptime fn twice(v: u32) -> u32 { v * 2u }
        kernel k(act x: f32, weight w: f32, out y: f32, param n: u32) {
            block {
                shared a: SharedTile<f32, twice(4), 8, swizzle=xor(1, 0, 3),> align twice(8) offset 0;
                shared b: SharedTile<f32, 8, twice(2 + 2), swizzle=none> offset 256 align 16;
                let src = TileView::from_global(x, rows=n, cols=n, stride=n + 2u, offset=bid_x() * n,);
                let dst = TileView::from_global(y, n, n, n, 3u);
                let alias = TileView::from_shared(b, 8u, 8u, offset=1u);
                copy_tile(a, src.subtile(0u, n >> 1u, twice(4), 8,), stages=twice(1),
                    align=runtime(16, "ready"), label="load",);
                copy_tile<f32, 8, 8>(global, w, 0, n, shared, b, 0, 8);
                sync(cta, shared);
                let mut acc: Frag<f32, 8, 8> = frag_zero();
                mma_accum(acc, a, b, b_transposed=false, label="dot",);
                frag_store(acc, dst.subtile(min(n, 8u), 0u), label="save");
                frag_zero tmp: frag<f32, 8, 8>;
                mma_accum(tmp, b, a);
                frag_store(tmp, alias.subtile(0u, 0u, 8, 8));
            }
        }
    "#;
    compare(
        &parser,
        source,
        &[
            SharedTile, SharedTile, TileView, TileView, TileView, CopyTile, FragZero, MmaAccum,
            FragStore, MmaAccum, FragStore,
        ],
    )?;
    Ok(())
}

#[test]
fn view_shadowing_ends_at_the_closing_brace() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let body = r"
        shared a: SharedTile<f32, 8, 8>;
        let v = TileView::from_global(x, n, n);
        if_uniform n > 0u {
            let v = TileView::from_global(y, n, n, stride=n, stride=n+1u, offset=2u);
            copy_tile(v.subtile(0, 0, 8, 8), a, align=static(4));
        }
        copy_tile(a, v.subtile(1u, 2u));
    ";
    compare(
        &parser,
        &kernel(body),
        &[SharedTile, TileView, TileView, CopyTile, CopyTile],
    )?;
    Ok(())
}

#[test]
fn invalid_declarations_and_initializers_keep_the_first_error_and_span() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (request, body) in [
        (SharedTile, "shared a: SharedTile<bad, 1 / 0, ?>;"),
        (
            SharedTile,
            "shared a: SharedTile<f32, 8, 8, swizzle=xor(1,2)>;",
        ),
        (SharedTile, "shared a: SharedTile<f32, 8, 8, stages=2, ?>;"),
        (
            SharedTile,
            "shared a: SharedTile<f32, 8, 8> align 1 / 0 offset ;",
        ),
        (SharedTile, "shared a: SharedTile<f32, 8, 8> offset ;"),
        (TileView, "let v = TileView:from_global(x, n, n);"),
        (TileView, "let v = TileView::other(missing, ?);"),
        (TileView, "let v = TileView::from_shared(x, n, ?);"),
        (TileView, "let v = TileView::from_global(missing, ?);"),
        (TileView, "let v = TileView::from_global(x, cols=n);"),
        (TileView, "let v = TileView::from_global(x, n);"),
        (TileView, "let v = TileView::from_global(x, n, n, n, 0, 0);"),
        (
            TileView,
            "let v = TileView::from_global(x, rows=n, bad=1, cols=?);",
        ),
        (
            TileView,
            "let v = TileView::from_global(x, n, n, offset=n + );",
        ),
        (FragZero, "let acc = frag_zero();"),
        (FragZero, "let acc: f32 = frag_zero();"),
        (FragZero, "let acc: Frag<f32, 8, 8> = frag_zero(1);"),
        (FragZero, "let acc: Frag<f32, 8, 8> = frag_zero()"),
    ] {
        assert!(
            compare(&parser, &kernel(body), &[request]).is_err(),
            "{body}"
        );
    }
    Ok(())
}

#[test]
fn invalid_subtiles_and_options_keep_the_first_error_and_span() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let setup = r"
        shared a: SharedTile<f32, 8, 8>;
        let v = TileView::from_global(x, n, n);
        frag_zero acc: frag<f32, 8, 8>;
    ";
    for (request, stmt) in [
        (CopyTile, "copy_tile(a, unknown.subtile(?, 0));"),
        (CopyTile, "copy_tile(missing, v.subtile(?, 0));"),
        (CopyTile, "copy_tile(v.subtile(0, 0), a);"),
        (CopyTile, "copy_tile(v.subtile(0, 0, 4, 8), a, ?);"),
        (CopyTile, "copy_tile(a, v.subtile(0, 0, 8));"),
        (CopyTile, "copy_tile(a, v.subtile(0, 0), stages=0, ?);"),
        (CopyTile, "copy_tile(a, v.subtile(0, 0), align=static());"),
        (CopyTile, "copy_tile(a, v.subtile(0, 0), bogus=1);"),
        (MmaAccum, "mma_accum(missing, ?, ?);"),
        (MmaAccum, "mma_accum(acc, a, x, ?);"),
        (MmaAccum, "mma_accum(acc, a, a, b_transposed=maybe);"),
        (MmaAccum, "mma_accum(acc, a, a, transposed=false);"),
        (FragStore, "frag_store(missing, ?);"),
        (FragStore, "frag_store(acc, v.slice(0, 0));"),
        (FragStore, "frag_store(acc, v.subtile(0, 0), label=1);"),
        (FragStore, "frag_store(acc, v.subtile(0, 0), stride=n);"),
    ] {
        let source = kernel(&format!("{setup}{stmt}"));
        assert!(
            compare(&parser, &source, &[SharedTile, TileView, request]).is_err(),
            "{stmt}"
        );
    }
    Ok(())
}

#[test]
fn view_expressions_and_dimension_suffixes_cross_token_windows() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for width in [16, 32, 64, 128] {
        let sum = "1 + ".repeat(width / 2 - 3);
        let tile = format!("shared a: SharedTile<f32, 8, {sum}4");
        compare(
            &parser,
            &kernel(&format!("{tile}u32> align 16;")),
            &[SharedTile],
        )?;
        for tail in ["usize>;", " / 0, swizzle=?>;"] {
            let bad = kernel(&format!("{tile}{tail}"));
            assert!(compare(&parser, &bad, &[SharedTile]).is_err());
        }
        let view = format!("let v = TileView::from_global(x, {sum}n, n, offset=n >> 1u);");
        compare(&parser, &kernel(&view), &[TileView])?;
    }
    Ok(())
}

#[cfg(feature = "keel")]
#[test]
fn strided_subtile_copies_clip_and_zero_fill_on_keel() -> anyhow::Result<()> {
    use laminar_keel::KeelJitRuntime;

    let parser = compile(PARSER)?;
    let source = r"
        kernel transfer(act x: f32, out y: f32) {
            block {
                shared a: SharedTile<f32, 4, 4>;
                let src = TileView::from_global(x, 4u, 5u, 7u, 2u);
                let dst = TileView::from_global(y, rows=5u, cols=4u, stride=6u, offset=1u);
                copy_tile(a, src.subtile(1u, 2u));
                sync(cta, shared);
                copy_tile(dst.subtile(1u, 1u, 4, 4), a);
            }
            schedule { threads: 32; }
        }
    ";
    let module = compare(
        &parser,
        source,
        &[SharedTile, TileView, TileView, CopyTile, CopyTile],
    )?;
    let input: Vec<_> = (1i16..=40)
        .flat_map(|i| f32::from(i).to_ne_bytes())
        .collect();
    let mut expected = vec![0x55; 16 + 32 * 4 + 16];
    // Only three columns fit the destination. Row four falls outside the source.
    for row in 0..4 {
        for col in 0..3 {
            let src = 4 * (2 + (row + 1) * 7 + col + 2);
            let dst = 16 + 4 * (1 + (row + 1) * 6 + col + 1);
            if row == 3 {
                expected[dst..dst + 4].fill(0);
            } else {
                expected[dst..dst + 4].copy_from_slice(&input[src..src + 4]);
            }
        }
    }
    for optimize in [false, true] {
        let mut runtime = KeelJitRuntime::with_optimize(optimize)?;
        runtime.compile_and_load(&module.kernels[0])?;
        let mut x = input.clone();
        let mut output = vec![0x55; expected.len()];
        runtime.launch("transfer", &mut [&mut x, &mut output[16..]], &[], [1; 3])?;
        assert_eq!(output, expected, "optimize={optimize}");
        assert_eq!(x, input);
    }
    Ok(())
}
