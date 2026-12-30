//! Exercise the saved binary evaluator directly and through compile-time functions.
use std::cell::Cell;

use laminar_core::lang::{
    ComptimeValue::{self as V, Bool, Int, Str},
    lexer::tokenize,
    parser::{
        ConstantDecision::{self as D, Value},
        ConstantOp as Op, Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
mod parser_support;
use parser_support::{PARSER, compile};

#[test]
fn signed_words_and_tagged_values() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (a, b) in [
        (i64::MIN, -1),
        (i64::MAX, 1),
        (-1, i64::MIN),
        (0, 0),
        (-513, 257),
        (513, -257),
        (-513, -257),
        (i64::MIN, i64::MIN),
        (0x1234_5678_9abc_def0, 0x7abc_def0_8765_4321),
    ] {
        let eval = |op| parser.evaluate_constant(op, &Int(a), &Int(b));
        for (op, expected) in [
            (Op::Add, Int(a.wrapping_add(b))),
            (Op::Sub, Int(a.wrapping_sub(b))),
            (Op::Mul, Int(a.wrapping_mul(b))),
            (Op::BitAnd, Int(a & b)),
            (Op::BitOr, Int(a | b)),
            (Op::BitXor, Int(a ^ b)),
            (Op::Eq, Bool(a == b)),
            (Op::Ne, Bool(a != b)),
            (Op::Lt, Bool(a < b)),
            (Op::Gt, Bool(a > b)),
            (Op::Le, Bool(a <= b)),
            (Op::Ge, Bool(a >= b)),
        ] {
            assert_eq!(eval(op)?, Value(expected), "{a} {op:?} {b}");
        }
        if b == 0 {
            assert_eq!(eval(Op::Div)?, D::DivisionByZero);
            assert_eq!(eval(Op::Rem)?, D::RemainderByZero);
        } else {
            assert_eq!(eval(Op::Div)?, Value(Int(a.wrapping_div(b))));
            assert_eq!(eval(Op::Rem)?, Value(Int(a.wrapping_rem(b))));
        }
    }
    let n = -0x1234_5678_8765_4321_i64;
    for count in [0, 1, 7, 8, 31, 32, 63, 64, 65, u32::MAX] {
        let shift = |op| parser.evaluate_constant(op, &Int(n), &Int(count.into()));
        assert_eq!(shift(Op::Shl)?, Value(Int(n.wrapping_shl(count))));
        assert_eq!(shift(Op::Shr)?, Value(Int(n.wrapping_shr(count))));
    }
    for count in [-1, i64::from(u32::MAX) + 1] {
        assert_eq!(
            parser.evaluate_constant(Op::Shr, &Int(n), &Int(count))?,
            D::InvalidShift
        );
    }
    let f = "f32".to_owned();
    let tags = [
        V::Codec(f.clone()),
        V::FnRef(f.clone()),
        V::Ident(f.clone()),
        V::Dtype(f.clone()),
        Str(f),
    ];
    for a in &tags {
        for b in &tags {
            assert_eq!(parser.evaluate_constant(Op::Eq, a, b)?, Value(Bool(a == b)));
        }
    }
    for (op, a, b, expected) in [
        (
            Op::Add,
            Str("π\0".into()),
            Str("λ".into()),
            Value(Str("π\0λ".into())),
        ),
        (
            Op::Ne,
            Str(String::new()),
            Str("\0".into()),
            Value(Bool(true)),
        ),
        (Op::And, Bool(true), Bool(false), Value(Bool(false))),
        (Op::Or, Bool(false), Bool(true), Value(Bool(true))),
        (Op::Add, Bool(true), Int(1), D::Incompatible),
        (Op::And, Int(1), Int(1), D::Incompatible),
    ] {
        assert_eq!(parser.evaluate_constant(op, &a, &b)?, expected);
    }
    Ok(())
}

#[test]
fn functions_preserve_values_and_diagnostic_sites() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (expr, valid) in [
        ("(n + 7u) / 8u * 8u", true),
        ("if (n > 3u && n != 9u) { n - 2u } else { n }", true),
        ("(n << 2u) >> 1u", true),
        ("n / (n - n)", false),
        ("n % 0u", false),
        ("n << -1", false),
        ("n + true", false),
    ] {
        let source = format!(
            "comptime fn width(n: u32) -> u32 {{ {expr} }}
kernel probe<comptime N: u32>(act x: f32, out y: f32) {{
    block {{ local tmp: [f32; width(N)]; let i = tid_x(); y[i] = x[i]; }}
    schedule {{ threads: N; }}
}}
export probe<32> as probe32;"
        );
        let file = Some("probe.lam");
        let expected = parse_module_unresolved(&source, file);
        assert_eq!(expected.is_ok(), valid, "{expr} {expected:?}");
        let ran = Cell::new(false);
        let actual = parse_module_unresolved_with_frontend(
            &source,
            file,
            Frontend {
                constant_evaluator: Some(&|op, a, b| {
                    ran.set(true);
                    parser.evaluate_constant(op, a, b)
                }),
                ..Frontend::new(&tokenize)
            },
        );
        assert!(ran.get(), "{expr}");
        assert_eq!(actual, expected, "{expr}");
    }
    Ok(())
}

#[test]
fn malformed_constant_requests_fail_closed() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for input in [
        &[255, 78][..],
        &[255, 78, 18, 3, 3, 0, 0, 0, 0],
        &[255, 78, 0, 1, 1, 255, 255, 255, 255],
        &[255, 78, 0, 1, 1, 0, 0, 0, 0],
        &[255, 78, 0, 2, 2, 1, 0, 0, 0, 1, 2],
        &[255, 78, 0, 8, 3, 0, 0, 0, 0],
    ] {
        assert!(parser.run(input).unwrap_err().contains("410"), "{input:?}");
    }
    Ok(())
}
