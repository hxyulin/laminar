//! Compare typed BlockIR and the first diagnostic from the two expression parsers.

use std::cell::Cell;

use laminar_core::lang::{
    lexer::tokenize,
    parser::{Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend},
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(parser: &WordExecutable, src: &str, valid: bool, expressions: usize) {
    let file = Some("block_exprs.lam");
    let expected = parse_module_unresolved(src, file);
    assert_eq!(expected.is_ok(), valid, "{src}: {expected:?}");
    let calls = Cell::new(0);
    let actual = parse_module_unresolved_with_frontend(
        src,
        file,
        Frontend {
            block_exprs: Some(&|tokens| {
                calls.set(calls.get() + 1);
                parser.parse_block_expr(tokens)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, expected, "{src}");
    assert_eq!(calls.get(), expressions, "{src}");
}

/// Parameters that the expressions read, some with the name of a builtin or type.
const NAMES: &str = "a b c d e f g h i j v load vec_extract vec_load quant_read u32 f32";

// Nested expressions, including generic arguments, belong to a single request.
fn expression(parser: &WordExecutable, expr: &str, valid: bool) {
    let params = NAMES.replace(' ', ": u32, param ");
    let src = format!(
        "kernel k(act x: f32, act scales: f32, param n: u32, param {params}: u32) {{ block {{ let v = {expr}; }} }}"
    );
    compare(parser, &src, valid, 1);
}

#[test]
fn operators_literals_and_postfix_expressions_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for expr in [
        "a || b && c == d | e ^ f & g >> h + i * j",
        "n << 2 + 1 >> 1 & 0xFFu32 ^ 2 | 1",
        "n - 3 - 1 + 8 / 2 % 3 * 7",
        "a < b || c >= d && e <= f && g > h && i != j",
        "load <= n && vec_extract != vec_load && quant_read > n",
        "!(n == 3u) && !!true || !false",
        "((x[n - 1] + x[tid_x()]) as bf16) as f32",
        "(-vec_load<f32x4>(x, n).y as f32 + v.7) as f16",
        "-(-1.5f64) * -2f16 + --3i8 - -4 bf16",
        "1u8 + 2 u16 + 3 u32 + 4u64 + 5u",
        "1i8 - 2 i16 + 3 i32 + 4i64 - 5i",
        "-9223372036854775808i64 + 9223372036854775807i64",
        "0xFF_00u16 + 0XABCDu32 - -0x10i64",
        "1.5 f + 2.0f32 * 3.5 bf16 - 42f64",
        "min(max(x[tid_x()], -1.0), 1.0,)",
        "clamp(fma(1.0, warp_reduce_sum(x[n]), -2.0), -3.0, 5.0)",
        "dot4_i8(n, 0xA5u, 3i) + warp_shuffle_xor(warp_id(), lane_id())",
        "bf16_to_f32(f32_to_bf16(x[tid_x()])) + f16_to_f32(f32_to_f16(x[n]))",
        "if n == 0u { 0.0 } else if n == 1u { x[0] } else { x[n-1] } + 2.0",
        "select(n > 0u, if true { x[0] } else { 1.0 }, 0.0)",
        r#"arch == "cuda_sm120a" && backend != "cpu" || bf16 == f32"#,
        "e4m3 == fp8_e4m3 && u16 != i16",
        "f32 == f32(n) || i32(n) == i32(1)",
    ] {
        expression(&parser, expr, true);
    }
    compare(
        &parser,
        r"
        kernel ranges(act x: f32, out y: f32, param n: u32) {
            block {
                for_uniform row in 0u..n step 2u {
                    lane_for i in tid_x()..row + 1u step bdim_x() {
                        y[i] = x[i] * x[row];
                    }
                }
            }
        }
        ",
        true,
        8,
    );
    Ok(())
}

#[test]
fn generic_reads_keep_argument_order_and_nested_options() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for expr in [
        "load<f32>(global, x, n + 1)",
        "load<f32>(global, x, tid_x(), scope=disjoint, align=static((8 + 8) * 2u),)",
        r#"vec_load<f32x4>(x, n * 4u, align=runtime(16, "aligned"), label="wide",).w"#,
        "vec_extract<f32>(vec_load<f32x4>(x, n, align=unaligned), (1 + 2) % 4)",
        "load<f32>(global, x, load<u32>(global, x, n, scope=single), scope=cross_warp)",
        "quant_read<nvfp4>(x, scales, n, 0u, n / 16, 8u, n % 16)",
        r#"quant_read<BlockQuant<NVFP4,16,>>(x, scales, 0u, 1u, n / 16, 8u, n % 16,
            label="weights", decode=bit_f16, predicated=false,
            outer_scale=max(load<f32>(global, scales, n), 1.0),)"#,
        "quant_read<BlockQuant<MXFP8>>(x, scales, 0, 1, 2, 3, 4, decode=hw_ptx,
            outer_scale=if n > 1 { 1.0 } else { 0.5 }, predicated=true)",
    ] {
        expression(&parser, expr, true);
    }
    Ok(())
}

#[test]
fn exported_and_inlined_bodies_use_the_saved_grammar() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let src = r"
        codec Scale {
            storage: u32, group_size: 4, elems_per_word: 2,
            fn apply(x: f32) -> f32 { x * f32(Scale::group_size) }
        }
        fn lift(x: f32) -> f32 { let v = Scale::apply(x); v + 1.0 }
        kernel project<T: dtype, comptime N: u32>(act x: T, out y: T) {
            block {
                let i = tid_x();
                lane_if (i < N) { y[i] = lift(x[i]) + f32(Scale::elems_per_word); }
            }
        }
        export project<f32,16> as a;
        export project<f32,32> as b;
    ";
    // Each export has four kernel expressions, two in lift and one in apply.
    compare(&parser, src, true, 14);
    compare(&parser, &src.replace("v + 1.0", "v + ?"), false, 7);
    compare(
        &parser,
        r"
        uniform fn current() -> u32 { return bid_x(); }
        kernel bad() { block { lane_if (true) { let i = current() + ?; } } }
        ",
        false,
        2,
    );
    Ok(())
}

#[test]
fn window_boundaries_keep_lookahead_and_stop_before_range_dots() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    // Exercise both sides of the first window, then repeat after each growth.
    for width in [16, 32, 64, 128] {
        let prefix = "1 + ".repeat(width / 2 - 1);
        for tail in [
            "n << 2",
            "n >> 1",
            "x[n + 1].x",
            "n as f32",
            "vec_load<f32x4>(x, n).z",
            "if n > 0 { 1 } else { 2 }",
        ] {
            expression(&parser, &format!("{prefix}{tail}"), true);
        }
        let src = format!(
            "kernel k(param n: u32) {{ block {{ for_uniform i in {prefix}n..128u {{ comment(\"loop\"); }} }} }}"
        );
        compare(&parser, &src, true, 2);
        // The last token visible is i32. Its next token determines whether
        // this is a type comparison or a comparison to a cast expression.
        let predicate = "true || ".repeat(width / 2 - 2);
        expression(&parser, &format!("{predicate}(u32 == i32)"), true);
        expression(&parser, &format!("{predicate}(u32 == i32(1))"), true);
        // The first window ends with the first colon of the qualifier.
        let qualified = format!(
            "codec C {{ storage: u32, group_size: 8 }}
             kernel k() {{ block {{ let a = {prefix}C::group_size; }} }}"
        );
        compare(&parser, &qualified, true, 1);
    }
    Ok(())
}

#[test]
fn malformed_expressions_keep_the_first_error_and_span() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for expr in [
        "",
        "1 +",
        "!(n > 0",
        "n < < 2",
        "n >\n> 2",
        "n </* gap */< 1",
        "1\nu32",
        "1.0\nf16",
        "0 xFF",
        "0xG0 + ?",
        "-2u8 + ?",
        "9223372036854775808i64 + ?",
        "-9223372036854775809 + ?",
        "v.",
        "v.8 + ?",
        "v.bad + ?",
        "x[n] as ?",
        "x[0] as unknown + ?",
        "x[n + ]",
        "x[n",
        "missing[n + ?",
        "unknown() + ?",
        "unknown::value + ?",
        "unknown::method() + ?",
        "Scale::",
        "max(1) + ?",
        "min(unknown(), ?)",
        "fma(1.0, 2.0",
        "select(true, 1, ,)",
        "if n { 1 }",
        "if true 1 else 2",
        "if true { 1 } else ?",
        "if true { 1 } else if false { ? } else { 2 }",
        "arch == bad",
        r#"arch == "bad" || ?"#,
        r#"backend != "bad" && ?"#,
        "vec_load<bad>(x, ?)",
        "vec_load << 3",
        "vec_load<f32x4>(missing, ?)",
        "vec_load<f32x4>(x, 1, label=3)",
        "vec_load<f32x4>(x, 1, align=runtime(4, ?))",
        "vec_extract<f32>(x, 256) + ?",
        "vec_extract<f32>(x, 1 / 0 + ?)",
        "load<bad>(?",
        "load<f32>(bad, x, ?)",
        "load<f32>(global, x, n, scope=unknown, ?)",
        "load<f32>(global, x, n, align=static(4 / 0), ?)",
        "load<f32>(global, x, n, wat=1, ?)",
        "quant_read<BlockQuant<bad>>(x, ?)",
        "quant_read<nvfp4>(x, scales, 1, 2, 3, 4, 5, decode=bad, ?)",
        "quant_read<nvfp4>(x, scales, 1, 2, 3, 4, 5, predicated=1)",
        "quant_read<nvfp4>(x, scales, 1, 2, 3, 4, 5, outer_scale=min(?, 1))",
    ] {
        expression(&parser, expr, false);
    }
    for partial in [
        "-",
        "v.",
        "v as",
        "min(1,",
        "x[",
        "load<f32>(",
        "if true { 1 } else {",
    ] {
        let src = format!("kernel k(act x: f32) {{ block {{ let value = {partial}");
        compare(&parser, &src, false, 1);
    }
    Ok(())
}
