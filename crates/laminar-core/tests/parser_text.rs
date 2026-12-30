//! The selected frontend controls template text even in nested expressions.
use laminar_core::lang::{
    ComptimeValue::{Int, Str},
    LamModule, ParseError, Span,
    lexer::tokenize,
    parser::{
        Frontend, TextDecision as D,
        TextPart::{Escape, Expression, Literal, Unmatched, Unterminated},
        TextPlanner, TextRequest as R, parse_module_unresolved,
        parse_module_unresolved_with_frontend,
    },
};

const TEMPLATE: &str = r"kernel copy<comptime N: u32>(act x: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = x[i]; }
}";

fn parse(source: &str, plan: &TextPlanner<'_>) -> Result<LamModule, ParseError> {
    let frontend = Frontend {
        text_planner: Some(plan),
        ..Frontend::new(&tokenize)
    };
    parse_module_unresolved_with_frontend(source, None, frontend)
}

#[test]
fn selected_text_controls_names_documentation_and_provenance() {
    let source = [
        TEMPLATE,
        r#"
        for comptime N in [9] {
            #[doc("π{{{N}}}")]
            export copy<1> as "copy_{N}";
        }
        export copy<2>;"#,
    ]
    .concat();
    let module = parse(&source, &|request| {
        Ok(match request {
            R::Scan("copy_{N}") => D::Parts(vec![Literal(0..5), Expression(6..7)]),
            R::Scan("π{{{N}}}") => {
                D::Parts(vec![Literal(0..2), Escape(2), Expression(5..6), Escape(7)])
            }
            R::Render(Int(1)) => D::Text("one".to_owned()),
            R::Render(Int(2)) => D::Text("two".to_owned()),
            R::Alias(Str(alias)) if alias == "copy_one" => D::Text("custom".to_owned()),
            R::Name("copy", [Int(2)]) => D::Text("second".to_owned()),
            _ => panic!("unexpected request {request:?}"),
        })
    })
    .unwrap();
    assert_eq!(module.kernels[0].name, "custom");
    assert_eq!(module.kernels[0].description, "π{one}");
    assert_eq!(module.kernels[1].name, "second");
    for (name, value) in [("custom", "one"), ("second", "two")] {
        let symbol = &module.symbol_provenance[name];
        assert_eq!(symbol.bound_args, [("N".to_owned(), value.to_owned())]);
    }
}

#[test]
fn reference_preserves_nested_braces_and_earlier_expression_errors() {
    let source = [
        TEMPLATE,
        r#"
        #[doc("π {{ok}} {if N == 1 { N + 1 } else { 0 }}")]
        export copy<1>;
    "#,
    ]
    .concat();
    let module = parse_module_unresolved(&source, None).unwrap();
    assert_eq!(module.kernels[0].name, "copy_1");
    assert_eq!(module.kernels[0].description, "π {ok} 2");

    for (brace, issue) in [("}", Unmatched), ("{", Unterminated)] {
        let source = format!(r#"{TEMPLATE} export copy<1> as "{{1/0}}{brace}";"#);
        let error = parse_module_unresolved(&source, None).unwrap_err();
        assert!(error.message.contains("division by zero"), "{error}");
        let actual = parse(&source, &|request| {
            assert!(matches!(request, R::Scan(_)));
            Ok(D::Parts(vec![Expression(1..4), issue.clone()]))
        });
        assert_eq!(actual.unwrap_err(), error);
    }
}

#[test]
fn invalid_or_incomplete_plans_cannot_skip_input_or_inject_symbols() {
    let source = [TEMPLATE, r#" export copy<1> as "π{N}";"#].concat();
    for parts in [
        vec![Literal(0..1)],
        vec![Literal(0..2)],
        vec![Literal(0..5)],
        vec![Literal(0..2), Expression(3..usize::MAX)],
        vec![Literal(0..2), Escape(usize::MAX)],
        vec![Literal(0..2), Escape(2)],
        vec![Literal(0..2), Unterminated, Literal(4..5)],
        vec![Expression(3..4)],
    ] {
        let error = parse(&source, &|_| Ok(D::Parts(parts.clone()))).unwrap_err();
        assert_eq!(error.message, "invalid template text decision", "{parts:?}");
    }
    for (escaped, part) in [
        ("{{", Unterminated),
        ("}}", Unmatched),
        ("{{}}", Expression(1..3)),
    ] {
        let source = format!(r#"{TEMPLATE} export copy<1> as "{escaped}";"#);
        let error = parse(&source, &|_| Ok(D::Parts(vec![part.clone()]))).unwrap_err();
        assert_eq!(error.message, "invalid template text decision", "{escaped}");
    }
    for alias in ["", " as 1", " as plain"] {
        let source = format!("{TEMPLATE} export copy<1>{alias};");
        let error = parse(&source, &|_| Ok(D::Text("bad-name".to_owned()))).unwrap_err();
        assert_eq!(error.message, "invalid template text decision");
    }
}

#[test]
fn text_errors_propagate_without_retrying_or_scanning_plain_text() {
    let source = [TEMPLATE, r#" export copy<1> as "plain";"#].concat();
    let expected = ParseError::new(Span { line: 7, col: 9 }, "rejected alias");
    let actual = parse(&source, &|request| {
        assert!(matches!(request, R::Alias(Str(s)) if s == "plain"));
        Err(expected.clone())
    });
    assert_eq!(actual.unwrap_err(), expected);
}
