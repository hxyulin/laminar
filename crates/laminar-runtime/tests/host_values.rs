//! Saved compile-time value decisions, including the order of evaluation.
use std::cell::RefCell;

use laminar_core::lang::{
    ComptimeBinOp as Op, ComptimeUnaryOp,
    ComptimeValue::{Bool, Codec, Dtype, FnRef, Ident, Int, Str},
    is_valid_lam_dtype,
    lexer::tokenize,
    parser::{
        Frontend,
        ValueDecision::{self as D, Value},
        ValueRequest as R, parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

#[cfg(feature = "keel")]
#[path = "parser_support/native.rs"]
mod native;
mod parser_support;
use parser_support::{PARSER, compile};

// Exact traces catch both skipped callbacks and evaluation of a discarded branch.
fn compare(parser: &WordExecutable, source: &str, valid: bool, expected: &[D]) {
    let file = Some("values.lam");
    let reference = parse_module_unresolved(source, file);
    assert_eq!(reference.is_ok(), valid, "{source}\n{reference:?}");
    let trace = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        source,
        file,
        Frontend {
            value_evaluator: Some(&|request| {
                let result = parser.evaluate_value(request)?;
                trace.borrow_mut().push(result.clone());
                Ok(result)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(trace.into_inner(), expected, "{source}");
    assert_eq!(actual, reference, "{source}");
}

#[test]
fn function_calls_distinguish_builtins_from_user_functions() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let n = Value(Int(2));
    for (expr, valid, trace) in [
        (
            "u32(!false)",
            true,
            vec![Value(Bool(true)), Value(Int(1)), Value(Int(1))],
        ),
        (
            "min(n, max(-7, -4))",
            true,
            vec![
                Value(Int(-7)),
                Value(Int(-4)),
                Value(Int(-4)),
                Value(Int(-4)),
                Value(Int(-4)),
            ],
        ),
        (
            "inc(n)",
            true,
            vec![D::UnknownBuiltin, n.clone(), Value(Int(3)), Value(Int(3))],
        ),
        ("unknown(n)", false, vec![D::UnknownBuiltin]),
        ("i32()", false, vec![D::CastArity]),
        ("i64(1, 2)", false, vec![D::CastArity]),
        ("u64(\"x\")", false, vec![D::InvalidCast]),
        ("min(n)", false, vec![D::MinMaxArity]),
        ("max(n, 1, 2)", false, vec![D::MinMaxArity]),
        ("min(true, n)", false, vec![D::InvalidMinMax]),
        ("!n", false, vec![D::Incompatible]),
        ("-true", false, vec![D::Incompatible]),
        ("2147483648", false, vec![D::Range]),
        ("false", false, vec![D::Incompatible]),
    ] {
        let source = format!(
            "comptime fn inc(n: i32) -> i32 {{ n + 1 }}
comptime fn f(n: i32) -> i32 {{ {expr} }}
kernel sample<comptime N: i64>(act x: f32, out y: f32, param n: u32) {{
    map i in 0..n {{ y[i] = x[i]; }}
}}
export sample<f(2)> as instance;"
        );
        let mut expected = vec![n.clone()]; // Coercion of the outer parameter.
        expected.extend(trace);
        compare(&parser, &source, valid, &expected);
    }
    Ok(())
}

#[test]
fn coercions_preserve_numeric_limits_and_value_tags() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (ty, n, valid) in [
        ("i32", -2_147_483_649, false),
        ("i32", -2_147_483_648, true),
        ("i32", 2_147_483_647, true),
        ("i32", 2_147_483_648, false),
        ("u32", -1, false),
        ("u32", 0, true),
        ("u32", 4_294_967_295, true),
        ("u32", 4_294_967_296, false),
        ("i64", i64::MIN, true),
        ("u64", i64::MAX, true),
        // Narrow annotations currently preserve the integer payload.
        ("i16", i64::MIN, true),
        ("u16", -1, true),
        ("i8", 256, true),
        ("u8", 256, true),
    ] {
        assert_eq!(
            parser.evaluate_value(R::Coerce(ty, &Int(n)))?,
            if valid { Value(Int(n)) } else { D::Range },
            "{ty} {n}"
        );
    }
    for name in [
        "f64", "f32", "bf16", "f16", "fp8_e4m3", "int8", "i8", "i16", "mxfp8", "nvfp4", "int4_g32",
        "int4_g64", "u8", "u16", "i32", "u32", "i64", "u64", "float", "f32x", "F32", "f32\0x",
    ] {
        let decision = parser.evaluate_value(R::Coerce("dtype", &Ident(name.into())))?;
        assert_eq!(
            decision,
            if is_valid_lam_dtype(name) {
                Value(Dtype(name.into()))
            } else {
                D::Incompatible
            },
            "{name:?}"
        );
    }
    for (ty, input, expected) in [
        ("ident", Dtype("f32".into()), Value(Ident("f32".into()))),
        ("ident", Str("name".into()), D::Incompatible),
        ("str", Str("π\0λ".into()), Value(Str("π\0λ".into()))),
        ("bool", Bool(false), Value(Bool(false))),
        ("bool", Int(1), D::Incompatible),
        ("f32", Int(1), D::Incompatible),
    ] {
        assert_eq!(parser.evaluate_value(R::Coerce(ty, &input))?, expected);
    }
    assert_eq!(
        parser.evaluate_value(R::Unary(ComptimeUnaryOp::Neg, &Int(i64::MIN)))?,
        Value(Int(i64::MIN))
    );
    for cast in ["u32", "i32", "u64", "i64"] {
        for (input, n) in [(Bool(false), 0), (Bool(true), 1), (Int(-1), -1)] {
            assert_eq!(
                parser.evaluate_value(R::Builtin(cast, &[input]))?,
                Value(Int(n))
            );
        }
    }
    for (ty, arg, trace) in [
        ("i32", "-2147483649", vec![D::Range]),
        ("u32", "4294967296", vec![D::Range]),
        ("bool", "1", vec![D::Incompatible]),
        (
            "dtype",
            "ident(\"bad\")",
            vec![Value(Ident("bad".into())), D::Incompatible],
        ),
    ] {
        let source =
            format!("comptime fn f(n: {ty}) -> {ty} {{ n }}\ncomptime if f({arg}) == 1 {{}}");
        compare(&parser, &source, false, &trace);
    }
    Ok(())
}

#[test]
fn template_values_and_short_circuits_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (expr, valid, trace) in [
        ("false && (1 / 0 == 1)", true, vec![Value(Bool(false))]),
        ("true || (1 % 0 == 1)", true, vec![Value(Bool(true))]),
        (
            "true && (1 / 0 == 1)",
            false,
            vec![D::NeedRhs, D::DivisionByZero],
        ),
        (
            "false || (1 % 0 == 1)",
            false,
            vec![D::NeedRhs, D::RemainderByZero],
        ),
        ("true && 1", false, vec![D::NeedRhs]),
        ("false || !true", true, vec![D::NeedRhs, Value(Bool(false))]),
        (
            "7 - 2 + 3 * 4 == 17",
            true,
            vec![
                Value(Int(5)),
                Value(Int(12)),
                Value(Int(17)),
                Value(Bool(true)),
            ],
        ),
        // The grammar folds a sign on a literal before evaluation.
        (
            "-(6 + 1) / 3 == -2",
            true,
            vec![
                Value(Int(7)),
                Value(Int(-7)),
                Value(Int(-2)),
                Value(Bool(true)),
            ],
        ),
        (
            "-7 % 3 == -1",
            true,
            vec![Value(Int(-1)), Value(Bool(true))],
        ),
        ("1 + true", false, vec![D::Incompatible]),
        ("1 < 2", true, vec![Value(Bool(true))]),
        ("1 > 2", true, vec![Value(Bool(false))]),
        ("2 <= 2", true, vec![Value(Bool(true))]),
        ("2 >= 2", true, vec![Value(Bool(true))]),
        (
            "ident(\"a\" + \"bc\") == abc",
            true,
            vec![
                Value(Str("abc".into())),
                Value(Ident("abc".into())),
                Value(Bool(true)),
            ],
        ),
        (
            "ident(\"f32\") != f32",
            true,
            vec![Value(Ident("f32".into())), Value(Bool(false))],
        ),
        ("ident(\"bad name\") == f32", false, vec![D::InvalidIdent]),
        ("ident(3) == f32", false, vec![D::Incompatible]),
    ] {
        let source = format!(
            "kernel sample<comptime Flag: bool>(act x: f32, out y: f32, param n: u32) {{
    map i in 0..n {{ y[i] = x[i]; }}
}}
export sample<({expr})> as instance;"
        );
        compare(&parser, &source, valid, &trace);
    }
    Ok(())
}

#[test]
fn template_equality_groups_symbol_tags_and_excludes_strings() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let symbols = [
        Dtype("f32".into()),
        Codec("f32".into()),
        FnRef("f32".into()),
        Ident("f32".into()),
    ];
    for a in &symbols {
        for b in &symbols {
            assert_eq!(
                parser.evaluate_value(R::Binary(Op::Eq, a, b))?,
                Value(Bool(true))
            );
            assert_eq!(
                parser.evaluate_value(R::Binary(Op::Ne, a, b))?,
                Value(Bool(false))
            );
        }
        for b in [
            Str("f32".into()),
            Ident("f16".into()),
            Ident("f32\0x".into()),
        ] {
            assert_eq!(
                parser.evaluate_value(R::Binary(Op::Eq, a, &b))?,
                Value(Bool(false))
            );
        }
    }
    for name in ["", "0abc", "bad-name", "π", "a\0b"] {
        assert_eq!(
            parser.evaluate_value(R::Ident(&Str(name.into())))?,
            D::InvalidIdent
        );
    }
    assert_eq!(
        parser.evaluate_value(R::Ident(&Str("_x9".into())))?,
        Value(Ident("_x9".into()))
    );
    Ok(())
}

#[cfg(feature = "keel")]
#[test]
fn lazy_template_exports_specialize_native_kernels() -> anyhow::Result<()> {
    let source = r#"
comptime fn gain(x: i32) -> u32 { u32(max(-x, i32(!false))) }
kernel scale<comptime Factor: u32>(act x: f32, out y: f32) {
    block {
        let i = tid_x();
        lane_if i < 32u { y[i] = x[i] * f32(Factor); }
    }
    schedule { threads: 32; }
}
comptime if ident("f" + "32") == f32 || 1 / 0 == 0 {
    export scale<gain(-7)> as scale7;
    export scale<gain(3)> as scale1;
}
"#;
    native::check_exports(source, &[("scale7", |x| x * 7.0), ("scale1", |x| x)])
}
