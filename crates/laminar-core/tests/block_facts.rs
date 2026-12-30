//! The block passes must not rely on facts that a later write made stale.

use laminar_core::lang::{parser::parse_module_unresolved, typecheck_module};

fn check(body: &str) -> Result<(), String> {
    let source = format!(
        "kernel k(act x: f32, act w: u32, act s: u32, out y: f32, out z: u32, param n: u32) {{
            schedule {{ threads: 32 }}
            block {{ {body} }}
        }}"
    );
    let module = parse_module_unresolved(&source, None).map_err(|err| err.to_string())?;
    let result = typecheck_module(&module);
    result.map(|_| ()).map_err(|err| err.to_string())
}

/// Compare each body with the text that its error contains. An empty text means that the
/// body is valid.
fn compare(cases: &[(&str, &str)]) {
    for (body, expected) in cases {
        let body = body
            .replace(
                "STORE",
                "vec_store<f32x4>(y, i, vec_load<f32x4>(x, 0u, align = static(16)), align = static(16));",
            )
            .replace(
                "READ",
                "y[0u] = quant_read<nvfp4>(w, s, 0u, 0u, b, n, 0u, predicated = false);",
            );
        match check(&body) {
            Ok(()) => assert!(expected.is_empty(), "{body} is accepted"),
            Err(err) => assert!(
                !expected.is_empty() && err.contains(expected),
                "{body}: {err}"
            ),
        }
    }
}

#[test]
fn alignment_must_hold_on_every_path() {
    let error = "align";
    compare(&[
        ("let mut i = 0u; STORE", ""),
        ("let mut i = 0u; i = 1u; STORE", error),
        ("let mut i = 0u; if_uniform n > 1u { i = 4u; } STORE", ""),
        ("let mut i = 0u; if_uniform n > 1u { i = 1u; } STORE", error),
        (
            "let mut i = 0u; if_uniform n > 1u {} else { i = 1u; } STORE",
            error,
        ),
        (
            "let mut i = 0u; if_uniform n > 1u { i = 1u; } else { STORE }",
            "",
        ),
        (
            "let mut i = 0u; lane_if tid_x() > 1u { i = 1u; } lane_if true { STORE }",
            error,
        ),
        (
            "let mut i = 0u; for_uniform k in 0u..n { STORE i = i + 4u; }",
            "",
        ),
        (
            "let mut i = 0u; for_uniform k in 0u..n { STORE i = i + 1u; }",
            error,
        ),
        (
            "let mut i = 0u; for_uniform k in 0u..n { i = i + 1u; } STORE",
            error,
        ),
        (
            "lane_for l in 0u..1u { let mut i = 0u; for k in 0u..n { i = i + 1u; } STORE }",
            error,
        ),
        // The misaligned value reaches the index after three iterations.
        (
            "let mut i = 0u; let mut a = 0u; let mut b = 0u;
             for_uniform k in 0u..n { STORE i = a; a = b; b = 1u; }",
            error,
        ),
        // The loop changes its own index or step.
        ("for_uniform i in 0u..n step 4u { STORE }", ""),
        (
            "for_uniform i in 0u..n step 4u { STORE i = i + 1u; }",
            error,
        ),
        (
            "let mut a = 4u; for_uniform i in 0u..n step a { STORE a = 1u; }",
            error,
        ),
        (
            "let mut i = 0u; lane_if true { atomic_add(global, z[0u], 1u) -> i; STORE }",
            error,
        ),
    ]);
}

#[test]
fn bounds_end_when_a_variable_changes() {
    let error = "predicated";
    compare(&[
        ("let mut b = bid_x(); if_uniform b < n { READ }", ""),
        ("let mut b = bid_x(); READ", error),
        (
            "let mut b = bid_x(); if_uniform b < n { b = b + 1u; READ }",
            error,
        ),
        (
            "let mut b = bid_x(); if_uniform b < n { if_uniform n > 1u { b = n; } READ }",
            error,
        ),
        (
            "let mut b = bid_x(); if_uniform b < n { if_uniform n > 1u { b = n; } else { READ } }",
            "",
        ),
        // The second iteration reads the new value.
        (
            "let mut b = bid_x(); if_uniform b < n { for_uniform k in 0u..n { READ b = b + 1u; } }",
            error,
        ),
        ("for_uniform b in 0u..n { READ }", ""),
        ("for_uniform b in 0u..n { b = b + 1u; READ }", error),
    ]);
}

#[test]
fn names_must_be_declared() {
    compare(&[
        ("y[0u] = missing;", "undeclared variable `missing`"),
        ("y[missing] = 1.0;", "undeclared variable `missing`"),
        ("missing = 1u;", "undeclared variable `missing`"),
        (
            "if_uniform n > 1u { let a = 1.0; } y[0u] = a;",
            "undeclared variable `a`",
        ),
        (
            "for_uniform i in 0u..n {} y[i] = 1.0;",
            "undeclared variable `i`",
        ),
        (
            "lane_if true { atomic_add(global, z[0u], 1u) -> old; }",
            "undeclared variable `old`",
        ),
        ("if_uniform arch { return; }", "undeclared variable `arch`"),
        ("lane_if tid_x() < warp_size { y[tid_x()] = 1.0; }", ""),
        (
            "let a = 1.0; if_uniform n > 1u { let b = a; y[0u] = b; }",
            "",
        ),
    ]);
}

#[test]
fn local_arrays_and_block_counts_can_vary() {
    let error = "uniform";
    compare(&[
        (
            "local t: [f32; 4]; if_uniform vec_load<f32x4>(t, 0u).x > 0.0 { return; }",
            error,
        ),
        ("if_uniform vec_load<f32x4>(x, 0u).x > 0.0 { return; }", ""),
        (
            "if_uniform quant_read<nvfp4>(w, s, 0u, 0u, 0u, tid_x(), 0u) > 0.0 { return; }",
            error,
        ),
        (
            "if_uniform quant_read<nvfp4>(w, s, 0u, 0u, 0u, n, 0u) > 0.0 { return; }",
            "",
        ),
    ]);
}
