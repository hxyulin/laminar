//! Compare saved scalar grammar results with the Rust parser after inlining and lowering.

use std::cell::RefCell;

use laminar_core::lang::{
    lexer::tokenize,
    parser::{
        Frontend, ScalarRequest,
        ScalarRequest::{Map, ReduceRows, ValueBody, VoidBody},
        parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(parser: &WordExecutable, src: &str, valid: bool, requests: &[ScalarRequest]) {
    let file = Some("scalars.lam");
    let expected = parse_module_unresolved(src, file);
    assert_eq!(expected.is_ok(), valid, "{src}: {expected:?}");
    let seen = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        src,
        file,
        Frontend {
            scalars: Some(&|tokens, request, registry| {
                seen.borrow_mut().push(request);
                parser.parse_scalar(tokens, request, registry)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, expected, "{src}");
    assert_eq!(seen.into_inner(), requests, "{src}");
    // SourceLoc equality ignores file names and line numbers.
    if let (Ok(a), Ok(b)) = (actual, expected) {
        assert_eq!(
            serde_json::to_value(a.kernels).unwrap(),
            serde_json::to_value(b.kernels).unwrap(),
            "{src}"
        );
    }
}

#[test]
fn map_preserves_precedence_suffixes_and_nested_statements() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r"
        kernel transform(act x: f32, out y: f32, param n: u32) {
            map i in 0..n {
                let j: u32 = i | 2u8 ^ 3u16 & i << 1u + 2u32 * 3u64 >> 1;
                let k = 12i / 2i8 % 3i16 - 4i32 + 5 i64;
                let pred = !false && i < n || j >= k && i != 0;
                let mut v: f32 = -x[i] + -1.25e-2 - f32(-2);
                for t in 0..3 {
                    if pred {
                        v = fma(v, x[(i + t) % n], 0.5,);
                    } else if j == i {
                        v = round_to(f16, -0.0,);
                    } else {
                        v = round_to(bf16, abs(v));
                    }
                }
                y[i] = if v <= 0.0 { -v } else if true { v } else { 0.0 };
            }
        }
        kernel scatter(act x: f32, out y: f32, param n: u32) {
            map i in 0..n * 2 {
                atomic_add(y[i % n], pow(silu(x[i]), 2.0));
            }
        }
        ",
        true,
        &[Map, Map],
    );
    Ok(())
}

#[test]
fn row_reductions_support_two_and_three_axes() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r"
        fn center(v: f32, avg: f32) -> f32 { v - avg }
        kernel normalize(act x: f32, out y: f32, param rows: u32, param cols: u32) {
            reduce_rows r in 0..rows, c in 0..cols {
                let v = x[r, c];
                let lo = min(v);
                let hi = max(v);
                let avg = mean(v);
                let s = sum(v);
                y[r, c] = select(s > 0.0, clamp(center(v, avg), lo, hi), min(v, max(lo, 0.0)));
            }
        }
        kernel grouped(act x: f32, out y: f32, out scales: f32, param cols: u32) {
            reduce_rows g in 0..grid_groups, r in 0..grid_rows, c in 0..cols {
                let base = g * 32 + r;
                let v = x[base, c];
                let peak = max(abs(v));
                once { scales[base] = peak; }
                y[base, c] = v / peak;
            }
        }
        ",
        true,
        &[ReduceRows, ValueBody, ReduceRows],
    );
    Ok(())
}

#[test]
fn helper_bodies_are_parsed_after_renaming_including_codec_methods() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r"
        fn adjust(v: &mut f32) { v = v + 1.0; return; }
        fn lift(x: f32) -> f32 {
            let mut v = x;
            adjust(v);
            return square(v);
        }
        fn square(v: f32) -> f32 { if v > 0.0 { v * v } else { 0.0 } }
        codec Scale {
            storage: u32, group_size: 4, elems_per_word: 1, companions: (),
            fn scale(v: f32) -> f32 { v * f32(Scale::group_size) }
            fn reset(v: &mut f32) { v = 0.0; }
        }
        kernel transform(act x: f32, out y: f32, param n: u32) {
            map i in 0..n {
                let mut v = lift(x[i]);
                Scale::reset(v);
                y[i] = Scale::scale(v,) + square(x[i]);
            }
        }
        ",
        true,
        &[
            Map, ValueBody, VoidBody, ValueBody, VoidBody, ValueBody, ValueBody,
        ],
    );
    Ok(())
}

#[test]
fn expanded_kernel_retries_qualified_statement_across_token_window() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    // The initial 16 tokens end at the second colon of Ops::add.
    compare(
        &parser,
        r"
        codec Ops {
            storage: u32, group_size: 1,
            fn add(v: &mut f32, x: f32) { v = v + x; }
        }
        kernel bias<T: dtype>(act x: T, out y: T, param n: u32) {
            map i in 0..n {
                let mut v = 1.0;
                Ops::add(v, x[i],);
                y[i] = v;
            }
        }
        export bias<f32> as bias_f32;
        ",
        true,
        &[Map, VoidBody],
    );
    Ok(())
}

#[test]
fn scalar_syntax_errors_preserve_first_error_and_span() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for domain in [
        "map",
        "map 1",
        "map i 0..n",
        "map i in 1..n {}",
        "map i in 0.n {}",
        "map i in 0..4294967296 {}",
        "map i in 0..n",
    ] {
        compare(
            &parser,
            &format!("kernel k() {{ {domain} }}"),
            false,
            &[Map],
        );
    }
    for axes in [
        "1",
        "r in 0..n",
        "r in 0..n,",
        "r in 0..n, c in 1..n",
        "g in 0..2, r in 0..n,",
        "g in 0..2, r in 0..n, c in 0..",
    ] {
        compare(
            &parser,
            &format!("kernel k() {{ reduce_rows {axes} {{}} }}"),
            false,
            &[ReduceRows],
        );
    }
    for stmt in [
        "1;",
        "let mut = 0;",
        "let x: = 1;",
        "let x 1;",
        "let x = 1\nu32;",
        "let x = 1usize;",
        "let x = i < < 1;",
        "let x = i >\n> 1;",
        "let x = i </* π */< 1;",
        "let x = (1 + );",
        "let x = (1;",
        "let x = if true { 1 };",
        "let x = if true { 1; } else { 2 };",
        "let x = a[i,];",
        "a[i, j, k] = 0;",
        "a[i] = 1",
        "a + 1;",
        "atomic_add a[i];",
        "atomic_add(1, 2);",
        "atomic_add(a, 1);",
        "for 1 in 0..n {}",
        "for j in 1..n {}",
        "if true {} else once {}",
        "let x = round_to(0, 1.0);",
        "let x = round_to(f32, 1.0);",
        "let x = round_to(bf16 1.0);",
        "let x = min(1, 2, 3);",
        "let x = select(true, 1);",
        "let x = sin(1,); let = ;",
        "let x = sin() + ;",
        "let x = unknown(1) + ;",
        "let x = Missing::();",
        "let x = Missing::group_size + ;",
        "unknown(1);",
        "Missing::method(1);",
    ] {
        compare(
            &parser,
            &format!("kernel k() {{ map i in 0..8 {{\n {stmt}\n }} }}"),
            false,
            &[Map],
        );
    }
    Ok(())
}

#[test]
fn inline_diagnostics_precede_later_syntax_errors() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (definition, statement, requests) in [
        ("uniform fn f() {}", "f();", &[Map][..]),
        ("uniform fn f() {}", "f(", &[Map]),
        ("fn f() {}", "f()", &[Map]),
        ("fn f() {}", "f(sin())", &[Map]),
        ("fn f() {}", "let x = f();", &[Map]),
        ("fn f(v: &mut f32) {}", "f(2);", &[Map]),
        ("fn f(x: f32) -> f32 { x }", "let v = f();", &[Map]),
        (
            "fn f() -> f32 { return; }",
            "let x = f();",
            &[Map, ValueBody],
        ),
        (
            "fn f() -> f32 { return 2 }",
            "let x = f();",
            &[Map, ValueBody],
        ),
        ("fn f() -> f32 { 1 + }", "let x = f();", &[Map, ValueBody]),
        ("fn f() -> f32 { 1 2 }", "let x = f();", &[Map, ValueBody]),
        ("fn f() { let x = sin(); }", "f();", &[Map, VoidBody]),
    ] {
        let src = format!("{definition}\nkernel k() {{ map i in 0..8 {{ {statement} let = ; }} }}");
        compare(&parser, &src, false, requests);
    }
    Ok(())
}

#[test]
fn helper_names_can_also_be_statement_keywords() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (name, statement, valid, requests) in [
        ("if", "if(true) { y[i] = 0.0; }", true, &[Map][..]),
        ("if", "if(true);", true, &[Map, VoidBody]),
        ("if", "if(unknown()) {}", false, &[Map]),
        ("for", "for(true)", false, &[Map]),
        ("once", "once(true)", false, &[Map]),
        ("let", "let(true)", false, &[Map]),
        ("atomic_add", "atomic_add(y[i], 1.0)", false, &[Map]),
        ("atomic_add", "atomic_add(y[i], unknown())", false, &[Map]),
    ] {
        let src = format!(
            "fn {name}(v: f32) {{}} kernel k(out y: f32) {{ map i in 0..8 {{ {statement} }} }}"
        );
        compare(&parser, &src, valid, requests);
    }
    Ok(())
}

#[test]
fn nested_grouping_resumes_operators_at_each_level() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    // The Rust reference uses its own stack. Use a small example for parity
    // and exercise deep parentheses directly on the saved grammar.
    compare(
        &parser,
        "kernel k() { map i in 0..8 { let x = (((1 + 2) * 3 + 4) * 5) + 6; } }",
        true,
        &[Map],
    );
    let source = format!(
        "i in 0..8 {{ let x = {}1{}; }}",
        "(".repeat(500),
        ")".repeat(500)
    );
    let tokens = tokenize(&source)?;
    let syntax = parser.parse_scalar(&tokens, Map, &laminar_core::lang::V2Registry::default())?;
    assert_eq!(syntax.error, None);
    assert_eq!(syntax.consumed, tokens.len() - 1);
    Ok(())
}
