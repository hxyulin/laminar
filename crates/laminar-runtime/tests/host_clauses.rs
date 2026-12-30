//! Compare saved epilogue and tuning grammars with Rust, including template expansion.

use std::cell::RefCell;

use laminar_core::{
    dsl::EpilogueOp,
    lang::{
        lexer::tokenize,
        parser::{
            ClauseRequest,
            ClauseRequest::{Epilogue, Tune},
            Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend,
        },
    },
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(parser: &WordExecutable, src: &str, valid: bool, requests: &[ClauseRequest]) {
    let file = Some("clauses.lam");
    let expected = parse_module_unresolved(src, file);
    assert_eq!(expected.is_ok(), valid, "{src}: {expected:?}");
    let seen = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        src,
        file,
        Frontend {
            clauses: Some(&|tokens, request| {
                seen.borrow_mut().push(request);
                parser.parse_clause(tokens, request)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, expected, "{src}");
    assert_eq!(seen.into_inner(), requests, "{src}");
    if let (Ok(a), Ok(b)) = (actual, expected) {
        // Structural equality treats both signs of zero as equal.
        let bounds = |op: &EpilogueOp| match op {
            EpilogueOp::Clamp { min, max } => Some((min.to_bits(), max.to_bits())),
            _ => None,
        };
        for (left, right) in a.kernels.iter().zip(&b.kernels) {
            assert!(
                left.epilogue
                    .iter()
                    .filter_map(bounds)
                    .eq(right.epilogue.iter().filter_map(bounds)),
                "{src}"
            );
        }
    }
}

#[test]
fn epilogue_preserves_order_clamp_bounds_and_quantization() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r"
        kernel transform() {
            epilogue {
                scale_outer(); add_residual(); bias_add(); silu(); silu_mul_gate();
                gelu(); relu2(); weighted_scatter_add(); split_k_atomic_add();
                clamp(max = 1.25e-2, min = -0.0,);
                clamp(min = -42, max = 8);
                quantize_out(f16);
                quantize_out(BlockQuant<NVFP4>);
                quantize_out(BlockQuant<MXFP8, 32,>);
            }
            map i in 0..8 {}
            tune {}
        }
        kernel empty() { map j in 0..4 {} epilogue {} }
        ",
        true,
        &[Epilogue, Tune, Epilogue],
    );
    Ok(())
}

#[test]
fn tune_preserves_domains_defaults_and_constraint_precedence() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r"
        kernel knobs() {
            tune {
                in in [true, false, default, where, target] default true;
                x in [-9223372036854775807, 0, 9223372036854775807,] default -5;
                target in [warp, block] default warp;
                where !(x == 0 || x > target.max_smem) && x != 2;
                default in [];
                where x + 3 * 2 / 5 % 4 - -x <= 100 && x >= 0 || target < 5;
                where true || false && !false;
                where x - 4 - 2 == x - (4 - 2);
                where target.where > target.default;
            }
            map j in 0..4 {}
        }
        ",
        true,
        &[Tune],
    );
    Ok(())
}

#[test]
fn both_clauses_run_for_each_export() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r"
        kernel copy<T: dtype>(act x: T, out y: T) {
            tune { threads in [32, 64] default 64; where threads <= target.max_threads; }
            epilogue { quantize_out(T); }
            map i in 0..4 { y[i] = x[i]; }
        }
        export copy<bf16> as copy_bf16;
        export copy<f32> as copy_f32;
        ",
        true,
        &[Tune, Epilogue, Tune, Epilogue],
    );
    compare(
        &parser,
        r"
        kernel transform<T: dtype>() {
            map i in 0..8 {}
            epilogue { quantize_out(T); }
            tune { where target.; }
        }
        export transform<f32> as bad;
        ",
        false,
        &[Epilogue, Tune],
    );
    Ok(())
}

#[test]
fn clause_lookahead_crosses_token_windows() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    // Each prefix ends exactly at a window boundary. The next token turns
    // BlockQuant into a structured encoding and target into a property access.
    for window in [16, 32, 256] {
        let ops = "silu();".repeat(window / 4 - 1);
        let values = "1,".repeat((window - 8) / 2);
        let src = format!(
            "kernel k() {{
                epilogue {{ {ops} quantize_out(BlockQuant<NVFP4, 16>); }}
                tune {{ x in [{values}]; where target.max_smem > x; }}
                map i in 0..8 {{}}
            }}"
        );
        compare(&parser, &src, true, &[Epilogue, Tune]);
        compare(
            &parser,
            &src.replace("target.max_smem", "target."),
            false,
            &[Epilogue, Tune],
        );
        compare(
            &parser,
            &src.replace("NVFP4, 16>", "NVFP4, 32"),
            false,
            &[Epilogue],
        );
    }
    Ok(())
}

#[test]
fn epilogue_reports_the_first_error_and_span() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for body in [
        "1;",
        "unknown;",
        "unknown(,);",
        "silu(1);",
        "silu()",
        "clamp();",
        "clamp(min=1);",
        "clamp(max=0);",
        "clamp(min=0 max=1);",
        "clamp(3, 4);",
        "clamp(other=,);",
        "clamp(other 1);",
        "clamp(min=-true, max=1);",
        "clamp(min=0, max=+1);",
        "clamp(min=0, min=1, max=);",
        "clamp(max=0, max=-);",
        "clamp(max=0, max=-1); broken",
        "quantize_out();",
        "quantize_out(bad; broken",
        "quantize_out(BlockQuant);",
        "quantize_out(BlockQuant<1>);",
        "quantize_out(BlockQuant<bad, ,>);",
        "quantize_out(BlockQuant<NVFP4,>);",
        "quantize_out(BlockQuant<NVFP4,16);",
        "quantize_out(BlockQuant<NVFP4,0>);",
        "quantize_out(BlockQuant<NVFP4,32,);",
        "quantize_out(BlockQuant<NVFP4,4294967296);",
    ] {
        let src = format!("kernel k() {{ map i in 0..4 {{}} epilogue {{\n /* π */ {body}\n }} }}");
        compare(&parser, &src, false, &[Epilogue]);
    }
    Ok(())
}

#[test]
fn tune_reports_the_first_error_and_span() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for body in [
        "1;",
        "x = [2];",
        "x in 2;",
        "x in [1 2];",
        "x in [,];",
        "x in [-name];",
        "x in [0.5];",
        "x in [1] default ;",
        "x in [1] default 1",
        "x in [9223372036854775808, ,];",
        "x in [-9223372036854775808, ,];",
        "x in [1] default -18446744073709551615 where;",
        "where 9223372036854775808 + ;",
        "where -9223372036854775808 + ;",
        "where target.;",
        "where target.1;",
        "where target.foo.bar;",
        "where x && ;",
        "where (x > 1;",
        "where !;",
        "where 1.0;",
        "where x << 1;",
        "where x != 0",
    ] {
        let src = format!("kernel k() {{ map i in 0..4 {{}} tune {{\n /* π */ {body}\n }} }}");
        compare(&parser, &src, false, &[Tune]);
    }
    Ok(())
}

#[test]
fn block_boundaries_and_duplicate_members_keep_error_order() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (name, request, inner) in [
        ("epilogue", Epilogue, "silu()"),
        ("tune", Tune, "where true"),
    ] {
        for suffix in ["", "1", "{", &format!("{{ {inner};")] {
            let src = format!("kernel k() {{ map i in 0..4 {{}} {name} {suffix}");
            compare(&parser, &src, false, &[request]);
        }
        for suffix in ["{}", &format!("{{ {inner} }}")] {
            let src = format!("kernel k() {{ map i in 0..4 {{}} {name} {{}} {name} {suffix} }}");
            compare(&parser, &src, false, &[request, request]);
        }
    }
    Ok(())
}
