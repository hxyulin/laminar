//! The selected router controls which grammar receives each complete item.
use laminar_core::lang::{
    LamModule, ParseError,
    lexer::{TokenKind, tokenize},
    parser::{
        Frontend, GenericRequest, ItemKind as Kind, ItemRouter, KernelAttrs, ParsedDeclaration,
        parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};

fn parse(src: &str, route: &ItemRouter<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            route: Some(route),
            ..Frontend::new(&tokenize)
        },
    )
}

#[test]
fn router_controls_kernel_disambiguation_before_attributes() {
    let src = r#"#[doc("λ")] kernel k<N: dim = 8>() {}"#;
    let error = parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            route: Some(&|tokens| {
                assert_eq!(tokens, tokenize(src)?);
                Ok((Kind::Template, 7))
            }),
            declarations: Some(&|_, _| panic!("the template owns its attributes")),
            generics: Some(&|input, request| {
                assert_eq!(request, GenericRequest::Template);
                assert_eq!(input.tokens[0].kind, TokenKind::Hash);
                Err(ParseError::new(input.tokens[7].span, "selected template"))
            }),
            ..Frontend::new(&tokenize)
        },
    )
    .unwrap_err();
    assert_eq!(error.message, "selected template");

    let src = "kernel k<T: dtype>() {}";
    let error = parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            route: Some(&|_| Ok((Kind::Kernel, 0))),
            generics: Some(&|_, _| panic!("expected concrete kernel")),
            declarations: Some(&|tokens, _| {
                Err(ParseError::new(tokens[0].span, "selected kernel"))
            }),
            ..Frontend::new(&tokenize)
        },
    )
    .unwrap_err();
    assert_eq!(error.message, "selected kernel");
}

#[test]
fn router_errors_and_unknown_items_are_terminal() {
    let src = "mod child;";
    let error = parse(src, &|tokens| {
        Err(ParseError::new(tokens[0].span, "route failed"))
    })
    .unwrap_err();
    assert_eq!(error.message, "route failed");
    let error = parse(src, &|_| Ok((Kind::Unknown, 0))).unwrap_err();
    assert!(error.message.starts_with("expected `mod`"));

    for (src, kind, offset) in [
        ("#[invalid] ?", Kind::Unknown, 4),
        (r#"#[doc("empty")]"#, Kind::Unknown, 7),
        ("#[doc(", Kind::Unknown, 4),
        ("#[doc(\"bad\")] type T = Tensor<[], f32>;", Kind::Alias, 7),
        (
            "#[doc(\"first\")] fn f() -> f32 { 0.0 }\n#[doc(\"x\")] fn f() -> f32 { 1.0 }",
            Kind::Function,
            7,
        ),
    ] {
        assert_eq!(
            parse(src, &|_| Ok((kind, offset))).unwrap_err(),
            parse_module_unresolved(src, None).unwrap_err(),
            "{src}"
        );
    }
}

#[test]
fn invalid_routes_cannot_jump_to_another_item_or_past_eof() {
    for (src, kind, offset) in [
        ("mod m;", Kind::Unknown, usize::MAX),
        ("mod m;", Kind::Mod, 3),
        ("mod m;", Kind::Import, 0),
        ("mod m; mod n;", Kind::Mod, 3),
        ("mod m; fn f() {}", Kind::Function, 3),
        ("mod m; kernel k<T: dtype>() {}", Kind::Template, 3),
        ("mod m;", Kind::Unknown, 3),
    ] {
        let error = parse(src, &|_| Ok((kind, offset))).unwrap_err();
        assert!(error.message.starts_with("invalid item router"), "{error}");
    }
}

#[test]
fn attribute_parser_must_reach_the_routed_keyword() {
    let src = r#"#[doc("x")] graph g() -> () { return (); }"#;
    let error = parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            route: Some(&|_| Ok((Kind::Graph, 7))),
            declarations: Some(&|_, _| {
                Ok((ParsedDeclaration::Attributes(KernelAttrs::default()), 6))
            }),
            graph_definitions: Some(&|_, _| panic!("misaligned graph")),
            ..Frontend::new(&tokenize)
        },
    )
    .unwrap_err();
    assert_eq!(error.message, "invalid item router attribute boundary");
}
