//! Compare explicit tile and matrix operations before specialization.

use std::cell::RefCell;

use laminar_core::lang::{
    lexer::tokenize,
    parser::{
        BlockTileRequest,
        BlockTileRequest::{CopyTile, FragStore, FragZero, MmaAccum, MmaClause, MmaTile},
        Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(parser: &WordExecutable, body: &str, valid: bool) -> Vec<BlockTileRequest> {
    let src = format!(
        "kernel k(act x: f16, weight w: bf16, out y: f32, param n: u32) {{
            block {{
                shared a: [f16; 256];
                shared b: [bf16; 256];
                shared c: [f32; 256];
                {body}
            }}
        }}"
    );
    let file = Some("block_tiles.lam");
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
            block_flow: Some(&|tokens, request| parser.parse_block_flow(tokens, request)),
            block_memory: Some(&|tokens, request| parser.parse_block_memory(tokens, request)),
            block_tiles: Some(&|tokens, request| {
                requests.borrow_mut().push(request);
                parser.parse_block_tiles(tokens, request)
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
fn copy_and_fragment_operands_keep_types_limits_and_overrides() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let body = r#"
        let row_limit = n >> 1u;
        copy_tile<f16, 2 * 8, (12u + 4usize)>(Global, x, bid_x() * 16u, n, Shared, a, 0u, 16u,
            swizzle=xor(1 + 2, 0, 3), align=runtime(16, "ready"), label="load",
            row_limit=row_limit, col_limit=min(n, 16u), row_limit=n,);
        copy_tile<bf16, 16, 16>(global, w, 0, n, shared, b, 0, 16, swizzle=none, align=static(4 * 4));
        frag_zero acc: frag<f32, 16, 16>;
        mma_accum<16, 16, 16>(acc, a, 0, 16, b, 0, 16, true);
        mma_accum<16, 16, 16>(acc, a, n << 2u, n, b, 0, n, false, a_ty=f16, b_ty=bf16,
            a_swizzle=xor(3, 0, 3), b_swizzle=none, label="first", label="last",);
        frag_store<f32, 16, 16>(acc, global, y, 0, n, col_limit=n, row_limit=n, label="write")
            guard (n >= 16u) else { lane_if tid_x() < n { y[tid_x()] = 0.0; } };
        frag_store<f32, 16, 16>(acc, shared, c, 0, 16,);
    "#;
    assert_eq!(
        compare(&parser, body, true),
        [
            CopyTile, CopyTile, FragZero, MmaAccum, MmaAccum, FragStore, FragStore
        ]
    );
    Ok(())
}

#[test]
fn matrix_clauses_resume_after_scoped_bodies() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let body = r#"
        mma_tile<16, 16, 16>(a, b);
        mma_tile<16, 16, 16>(a, 0, 16, b, 0, 16, c, min(16u, n), n, false, true,)
            dynamic label "main"
            fast {
                frag_zero tmp: frag<f32, 16, 16>;
                frag_store<f32, 16, 16>(tmp, shared, c, 0, 16) guard true else {}
            }
            direct_dst(y, n * bid_x(), n, false)
            guard n >= 16u else { mma_tile<8, 8, 8>(a, b) fast {} }
            label "after";
        mma_tile<8, 8, 8>(a, b) guard true else {} fast {};
        mma_tile<8, 8, 8>(a, b) fast {}
        frag_zero other: frag<f32, 8, 8>;
    "#;
    assert_eq!(
        compare(&parser, body, true),
        [
            MmaTile, MmaTile, FragZero, FragStore, MmaClause, MmaTile, MmaClause, MmaTile,
            MmaClause, MmaTile, FragZero
        ]
    );
    Ok(())
}

#[test]
fn malformed_operands_options_and_clauses_keep_the_first_error_and_span() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for body in [
        "copy_tile<f16, 16, 16>(global, x, 0, n, shared, a, 0, 16, 1);",
        "copy_tile<f16, 16, 16>(global, x, 0, n, shared, a, 0, 16, swizzle=xor(1, 2));",
        "copy_tile<f16, 16, 16>(global, x, 0, n, shared, a, 0, 16, swizzle=bad, ?);",
        "copy_tile<f16, 16, 16>(global, x, 0, n, shared, a, 0, 16, align=runtime(8));",
        "copy_tile<f16, 16, 16>(global, x, 0, n, shared, a, 0, 16, row_limit=n + );",
        "copy_tile<f16, 16, 16>(global, x, 0, n, shared, a, 0, 16, stages=2);",
        "copy_tile<f16, 16, 16>(bad, 0, ?);",
        "copy_tile<bad, 1 / 0, ?",
        "frag_zero : frag<f32, 8, 8>;",
        "frag_zero acc frag<f32, 8, 8>;",
        "frag_zero acc: Frag<f32, 8, 8>;",
        "frag_zero acc: frag<f32, 8, 8>>;",
        "frag_zero acc: frag<f32, 256, ?>;",
        "frag_zero acc: frag<f32, 1\nu32, 8>;",
        "frag_zero acc: frag<f32, 8, 8>",
        "mma_accum<8, 8, 8>(acc, a, 0, 8, b, 0, 8, yes, ?);",
        "mma_accum<8, 8, 8>(acc, a, 0, 8, b, 0, 8, false, a_ty=bad, ?);",
        "mma_accum<8, 8, 8>(acc, a, 0, 8, b, 0, 8, false, b_swizzle=xor(3, 0, 256));",
        "mma_accum<8, 8, 8>(acc, a, 0, 8, b, 0, 8, false, label=1);",
        "frag_store<f32, 8, 8>(acc, global, y, 0, n, col_limit n);",
        "frag_store<f32, 8, 8>(acc, global, y, 0, n) guard n > 0u {}",
        "frag_store<f32, 8, 8>(acc, global, y, 0, n) guard true else ;",
        "mma_tile<8, 8, 8>(missing, ?);",
        "mma_tile<8, 8, 8>(a, b,);",
        "mma_tile<8, 8, 8>(a, 0, 8, missing, ?, 8, c, n, n, false, true);",
        "mma_tile<8, 8, 8>(a, 0, 8, b, 0, 8, c, n, n, false, 0);",
        "mma_tile<8, 8, 8>(a, b) label 1;",
        "mma_tile<8, 8, 8>(a, b) fast ;",
        "mma_tile<8, 8, 8>(a, b) fast {} dynamic",
        "mma_tile<8, 8, 8>(a, b) fast {} direct_dst(missing, ?, n, true);",
        "mma_tile<8, 8, 8>(a, b) fast {} guard n + ? else {}",
        "mma_tile<8, 8, 8>(a, b) fast { y[n] = ; } guard ?",
    ] {
        compare(&parser, body, false);
    }
    Ok(())
}

#[test]
fn dimensions_and_short_matrix_lookahead_cross_token_windows() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for width in [16, 32, 64, 128] {
        let sum = "1 + ".repeat(width / 2 - 4);
        let frag = format!("frag_zero acc: frag<f32, {sum}4");
        compare(&parser, &format!("{frag}usize, 8>;"), true);
        compare(&parser, &format!("{frag} / 0, ?>;"), false);
        // The next token selects the two-buffer form or the compute form.
        let sum = "1 + ".repeat(width / 2 - 6);
        let mma = format!("mma_tile<{sum}8, 8, 8>(a, b");
        assert_eq!(compare(&parser, &format!("{mma});"), true), [MmaTile]);
        compare(&parser, &format!("{mma},);"), false);
    }
    Ok(())
}

#[cfg(feature = "keel")]
#[test]
fn saved_tile_product_matches_double_precision_on_keel() -> anyhow::Result<()> {
    use laminar_keel::KeelJitRuntime;

    let parser = compile(PARSER)?;
    let source = r"
        kernel product(act x: f32, weight w: f32, out y: f32) {
            block {
                shared a: [f32; 64];
                shared b: [f32; 64];
                copy_tile<f32, 8, 8>(global, x, 0, 8, shared, a, 0, 8);
                copy_tile<f32, 8, 8>(global, w, 0, 8, shared, b, 0, 8);
                sync(cta, shared);
                frag_zero acc: frag<f32, 8, 8>;
                mma_accum<8, 8, 8>(acc, a, 0, 8, b, 0, 8, false);
                frag_store<f32, 8, 8>(acc, global, y, 0, 8);
            }
            schedule { threads: 32; }
        }
    ";
    let module = parse_module_unresolved_with_frontend(
        source,
        None,
        Frontend {
            blocks: Some(&|tokens, context| parser.parse_block(tokens, context)),
            block_tiles: Some(&|tokens, request| parser.parse_block_tiles(tokens, request)),
            ..Frontend::new(&tokenize)
        },
    )?;
    let program = &module.kernels[0];
    assert_eq!(*program, laminar_core::lang::parse_lam_single(source)?);

    // Dyadic inputs keep the product exact while exposing transposition errors.
    let a: Vec<_> = (0i16..64).map(|i| f32::from(i % 17 - 8) / 8.0).collect();
    let b: Vec<_> = (0i16..64)
        .map(|i| f32::from(i * 5 % 13 - 6) / 4.0)
        .collect();
    let mut expected = vec![0x55; 16];
    for row in 0..8 {
        for col in 0..8 {
            let dot: f64 = (0..8)
                .map(|k| f64::from(a[8 * row + k]) * f64::from(b[8 * k + col]))
                .sum();
            expected.extend_from_slice(&(dot as f32).to_ne_bytes());
        }
    }
    expected.extend_from_slice(&[0x55; 16]);
    for optimize in [false, true] {
        let mut runtime = KeelJitRuntime::with_optimize(optimize)?;
        runtime.compile_and_load(program)?;
        let mut input: Vec<_> = a.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let mut weights: Vec<_> = b.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let mut output = vec![0x55; expected.len()];
        runtime.launch(
            "product",
            &mut [&mut input, &mut weights, &mut output[16..]],
            &[],
            [1; 3],
        )?;
        assert_eq!(output, expected, "optimize={optimize}");
    }
    Ok(())
}
