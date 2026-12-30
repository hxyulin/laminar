//! Rewrite callbacks own one complete rule, including its closing brace.
use std::fs;

use laminar_core::lang::{
    ParseError, RewriteDef,
    lexer::{TokenKind, tokenize},
    parser::{
        Frontend, RewriteParser, parse_module_unresolved, parse_module_unresolved_with_frontend,
        parse_module_with_imports_unresolved_with_frontend,
    },
};

fn frontend<'a>(rewrites: &'a RewriteParser<'a>) -> Frontend<'a> {
    Frontend {
        rewrites: Some(rewrites),
        ..Frontend::new(&tokenize)
    }
}

fn rule() -> RewriteDef {
    parse_module_unresolved(
        r#"#[doc("callback")] rewrite fold(x: Tensor<[2], f32>) {
            f(g(x), flag = true) => h(x) where rank(x) == 1 && max_abs_err <= 0.25;
        }"#,
        None,
    )
    .unwrap()
    .rewrites
    .remove(0)
}

#[test]
fn callback_owns_rule_and_dispatcher_supplies_doc() {
    let src = r#"#[doc("source")] rewrite ? {} rewrite ! {} type T = Tensor<[2], f32>;"#;
    let actual = parse_module_unresolved_with_frontend(
        src,
        None,
        frontend(&|tokens| {
            assert_eq!(tokens[0].kind, TokenKind::Ident("rewrite".into()));
            assert_eq!(tokens[3].kind, TokenKind::RBrace);
            assert_eq!(tokens.last().unwrap().kind, TokenKind::Eof);
            let mut result = rule();
            if tokens[1].kind == TokenKind::Bang {
                result.name = "second".into();
            }
            Ok((result, 4))
        }),
    )
    .unwrap();
    let mut first = rule();
    first.doc = "source".into();
    let mut second = rule();
    second.doc.clear();
    second.name = "second".into();
    assert_eq!(actual.rewrites, [first, second]);
    assert_eq!(actual.type_aliases.len(), 1);
}

#[test]
fn nested_imports_use_the_same_rewrite_parser() {
    let root = std::env::temp_dir().join(format!("laminar_rewrite_parser_{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let path = root.join("root.lam");
    fs::write(&path, "mod child;").unwrap();
    fs::write(root.join("child.lam"), "import \"leaf.lam\";").unwrap();
    fs::write(root.join("leaf.lam"), r#"#[doc("leaf")] rewrite ? {}"#).unwrap();
    let result = parse_module_with_imports_unresolved_with_frontend(
        &path,
        frontend(&|tokens| {
            assert_eq!(tokens[1].kind, TokenKind::Question);
            Ok((rule(), 4))
        }),
    );
    fs::remove_dir_all(root).unwrap();
    let mut expected = rule();
    expected.doc = "leaf".into();
    assert_eq!(result.unwrap().rewrites, [expected]);
}

#[test]
fn invalid_attributes_take_precedence_over_callback() {
    for attr in [
        r#"#[entry("x")]"#,
        r#"#[op_doc("x")]"#,
        "#[pdl]",
        "#[occupancy(min_blocks = 1)]",
    ] {
        let src = format!("{attr} rewrite r() {{ x => x; }}");
        let expected = parse_module_unresolved(&src, None).unwrap_err();
        let actual = parse_module_unresolved_with_frontend(
            &src,
            None,
            frontend(&|_| panic!("rewrite parser should not run")),
        );
        assert_eq!(actual.unwrap_err(), expected);
    }
}

#[test]
fn callback_errors_and_invalid_extents_are_terminal() {
    let src = "rewrite r() { x => x; } rewrite s() { y => y; }";
    let tokens = tokenize(src).unwrap();
    let expected = ParseError::new(tokens[1].span, "rewrite callback error");
    let actual =
        parse_module_unresolved_with_frontend(src, None, frontend(&|_| Err(expected.clone())));
    assert_eq!(actual.unwrap_err(), expected);

    // A count can be invalid even when it stops before EOF.
    let end = tokens
        .iter()
        .position(|t| t.kind == TokenKind::RBrace)
        .unwrap()
        + 1;
    for count in [
        0,
        end - 1,
        end + 1,
        tokens.len() - 1,
        tokens.len(),
        usize::MAX,
    ] {
        let actual =
            parse_module_unresolved_with_frontend(src, None, frontend(&|_| Ok((rule(), count))));
        assert_eq!(
            actual.unwrap_err(),
            ParseError::new(tokens[0].span, "invalid rewrite parser token count")
        );
    }
}
