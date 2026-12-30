//! Version 28 string interpolation, value spelling and kernel export names.
use std::cell::RefCell;

use laminar_core::lang::{
    ComptimeValue::{Bool, Codec, Dtype, FnRef, Ident, Int, Str},
    LamModule, ParseError,
    lexer::tokenize,
    parser::{
        Frontend,
        TextDecision::{self as D, Incompatible, InvalidName, Parts, Text},
        TextPart::{Escape, Expression, Literal, Unmatched, Unterminated},
        TextRequest::{Alias, Name, Render, Scan},
        parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

#[cfg(feature = "keel")]
#[path = "parser_support/native.rs"]
mod native;
mod parser_support;
use parser_support::{PARSER, compile};

fn compare(parser: &WordExecutable, source: &str) -> (Result<LamModule, ParseError>, Vec<D>) {
    let file = Some("exports.lam");
    let reference = parse_module_unresolved(source, file);
    let trace = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        source,
        file,
        Frontend {
            text_planner: Some(&|request| {
                let result = parser.plan_text(request)?;
                trace.borrow_mut().push(result.clone());
                Ok(result)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, reference, "{source}");
    assert!(
        !trace.borrow().is_empty(),
        "no saved decisions for {source}"
    );
    (actual, trace.into_inner())
}

#[test]
fn scanner_uses_utf8_bytes_and_retains_parts_before_errors() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (source, parts) in [
        ("", vec![]),
        (
            "π{{{N}}}🦀{a{b}c}{}",
            vec![
                Literal(0..2),
                Escape(2),
                Expression(5..6),
                Escape(7),
                Literal(9..13),
                Expression(14..19),
                Expression(21..21),
            ],
        ),
        (
            "{N}𐍈{bad",
            vec![Expression(1..2), Literal(3..7), Unterminated],
        ),
        ("{{}}}ignored", vec![Escape(0), Escape(2), Unmatched]),
    ] {
        assert_eq!(parser.plan_text(Scan(source))?, Parts(parts), "{source}");
    }
    Ok(())
}

#[test]
fn decimal_spelling_covers_every_power_of_ten_and_signed_limit() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let render = |n| -> anyhow::Result<()> {
        assert_eq!(
            parser.plan_text(Render(&Int(n)))?,
            Text(n.to_string()),
            "{n}"
        );
        Ok(())
    };
    for n in [i64::MIN, i64::MIN + 1, i64::MAX, i64::MAX - 1] {
        render(n)?;
    }
    for exp in 0..=18 {
        let p = 10_i64.pow(exp);
        for n in [p - 1, p, p + 1] {
            render(n)?;
            render(-n)?;
        }
    }
    Ok(())
}

#[test]
fn alias_types_and_identifier_rules_differ_from_default_names() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let args = [
        Dtype("bf16".into()),
        Codec("Packed".into()),
        FnRef("relu".into()),
        Ident("_a9".into()),
        Str("x".into()),
        Bool(true),
        Bool(false),
        Int(7),
    ];
    for value in &args {
        let spelling = value.display_text();
        assert_eq!(parser.plan_text(Render(value))?, Text(spelling.clone()));
        let expected = if matches!(value, Bool(_) | Int(_)) {
            Incompatible
        } else {
            Text(spelling)
        };
        assert_eq!(parser.plan_text(Alias(value))?, expected);
    }
    assert_eq!(
        parser.plan_text(Name("k", &args))?,
        Text("k_bf16_Packed_relu__a9_x_true_false_7".into())
    );
    for invalid in ["", "0first", "a-b", "🦀", "x\0y"] {
        let value = Str(invalid.into());
        assert_eq!(parser.plan_text(Render(&value))?, Text(invalid.into()));
        assert_eq!(
            parser.plan_text(Alias(&value))?,
            InvalidName(invalid.into())
        );
    }
    assert_eq!(
        parser.plan_text(Name("k", &[Int(i64::MIN)]))?,
        InvalidName("k_-9223372036854775808".into())
    );
    Ok(())
}

#[test]
fn overrides_see_outer_labels_and_shadowed_parameters() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = r#"#[doc("π {{value}} {{{N}}} {Flag} {M} {T} ✓")]
kernel offset<T: dtype, comptime N: u32, comptime Flag: bool = true, comptime M: i64 = N + 1>(act x: T, out y: T, param n: u32) {
    map i in 0..n { y[i] = x[i]; }
}
export offset<f32, 3>;
for comptime (N, label) in [(4, "plus"), (6, "add")] {
    #[doc("⭐ {label} {N + M} {{ok}} {Flag}")]
    export offset<f32, N + 1, false> as ident("{label}_{N}_{M}");
}
"#;
    let (result, trace) = compare(&parser, source);
    let module = result?;
    assert_eq!(module.kernels.len(), 3);
    for (i, (name, doc, n, line, col)) in [
        (
            "offset_f32_3_true_4",
            "π {value} {3} true 4 f32 ✓",
            "3",
            5,
            1,
        ),
        ("plus_5_6", "⭐ plus 11 {ok} false", "5", 8, 5),
        ("add_7_8", "⭐ add 15 {ok} false", "7", 8, 5),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(module.kernels[i].name, name);
        assert_eq!(module.kernels[i].description, doc);
        let origin = &module.symbol_provenance[name];
        assert_eq!(origin.file.as_deref(), Some("exports.lam"));
        assert_eq!(origin.template.as_deref(), Some("offset"));
        assert_eq!(origin.template_line, Some(1));
        assert_eq!((origin.line, origin.col), (line, col));
        assert_eq!(origin.bound_args[1], ("N".to_owned(), n.to_owned()));
        assert!(trace.contains(&Text(name.into())));
    }
    assert!(trace.contains(&Text("11".into())));
    assert!(trace.contains(&Text("15".into())));
    Ok(())
}

#[test]
fn entry_symbol_and_provenance_each_render_the_bound_value() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = r#"#[entry("prefix_{N}_{Flag}")]
kernel tagged<comptime N: i64, comptime Flag: bool>(act x: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = x[i]; }
}
export tagged<9223372036854775807, true> as synthetic;
"#;
    let (result, trace) = compare(&parser, source);
    let module = result?;
    let origin = &module.symbol_provenance["synthetic"];
    assert_eq!(
        origin.entry_symbol.as_deref(),
        Some("prefix_9223372036854775807_true")
    );
    for (parameter, spelling) in [("N", "9223372036854775807"), ("Flag", "true")] {
        assert!(
            origin
                .bound_args
                .contains(&(parameter.into(), spelling.into()))
        );
        let rendered = Text(spelling.into());
        assert_eq!(trace.iter().filter(|d| **d == rendered).count(), 2);
    }
    Ok(())
}

#[test]
fn diagnostics_preserve_expression_and_export_order() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let template = r"kernel k<comptime N: i64>(act x: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = x[i]; }
}";
    for (directive, diagnostic) in [
        (r#"export k<3> as "x_{1/0}{";"#, "division by zero"),
        (
            r#"export k<3> as "x_{N+}}";"#,
            "expected comptime expression",
        ),
        (
            r#"export k<3> as "x_{N N}{";"#,
            "unexpected trailing tokens",
        ),
        (r#"export k<3> as "x_{@}{";"#, "unexpected character"),
        (r#"export k<3> as "x_} {1 / 0}";"#, "unmatched"),
        (r#"export k<3> as "x_{N";"#, "unterminated"),
        (r#"export k<3> as "☃_{N}";"#, "☃_3"),
        ("export k<3> as false;", "expects an identifier or string"),
        ("export k<-3>;", "k_-3"),
        (r#"#[doc("bad {1/0}")] export k<3> as "3bad";"#, "3bad"),
        (
            r#"export k<3> as "x_{N}"; export k<4> as "x_{N-1}";"#,
            "duplicate exported kernel name",
        ),
    ] {
        let (result, _) = compare(&parser, &format!("{template}\n{directive}"));
        let error = result.unwrap_err();
        assert!(error.message.contains(diagnostic), "{directive} {error}");
    }
    Ok(())
}

#[cfg(feature = "keel")]
#[test]
fn generated_symbols_select_the_correct_specialization() -> anyhow::Result<()> {
    let source = r#"kernel delta<comptime N: u32>(act x: f32, out y: f32) {
    block {
        let i = tid_x();
        lane_if i < 32u { y[i] = x[i] + f32(N); }
    }
    schedule { threads: 32; }
}
export delta<3>;
for comptime N in [7, 11] {
    export delta<N + 1> as "apply_{N * 2}";
}"#;
    native::check_exports(
        source,
        &[
            ("delta_3", |x| x + 3.0),
            ("apply_16", |x| x + 8.0),
            ("apply_24", |x| x + 12.0),
        ],
    )
}
