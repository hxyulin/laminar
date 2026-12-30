//! Complete graph callbacks receive the module aliases in scope at the graph.
use std::fs;

use laminar_core::lang::{
    GraphDef, ParseError,
    lexer::{TokenKind as K, tokenize},
    parser::{
        Frontend, GraphDefinitionParser, parse_module_unresolved,
        parse_module_unresolved_with_frontend, parse_module_with_imports_unresolved_with_frontend,
    },
};

fn frontend<'a>(parse: &'a GraphDefinitionParser<'a>) -> Frontend<'a> {
    Frontend {
        graph: Some(&|_, _, _| panic!("unexpected graph fragment")),
        expressions: Some(&|_, _| panic!("unexpected graph expression")),
        graph_definitions: Some(parse),
        ..Frontend::new(&tokenize)
    }
}

fn graph() -> GraphDef {
    parse_module_unresolved(
        r#"#[doc("callback")] graph inject(x: Tensor<[2], f32>) -> Tensor<[2], f32> {
            type Local = Tensor<[2], f32>;
            let y: Local = x + x;
            return y;
        }"#,
        None,
    )
    .unwrap()
    .graphs
    .remove(0)
}

#[test]
fn callback_owns_graph_and_receives_the_current_aliases() {
    let source = r#"
        type Rows = Tensor<[2], f32>;
        #[doc("source")] graph ? {}
        type Later = Rows;
        graph ! {}
    "#;
    let module = parse_module_unresolved_with_frontend(
        source,
        None,
        frontend(&|tokens, aliases| {
            assert_eq!(tokens[0].kind, K::Ident("graph".into()));
            assert_eq!(tokens[3].kind, K::RBrace);
            assert_eq!(tokens.last().unwrap().kind, K::Eof);
            let second = tokens[1].kind == K::Bang;
            assert!(aliases.contains_key("Rows"));
            assert_eq!(aliases.contains_key("Later"), second);
            assert!(!aliases.contains_key("Local"));
            let mut result = graph();
            if second {
                result.name = "second".into();
            }
            Ok((result, 4))
        }),
    )
    .unwrap();
    let mut first = graph();
    first.doc = "source".into();
    let mut second = graph();
    second.name = "second".into();
    second.doc.clear();
    assert_eq!(module.graphs, [first, second]);
}

#[test]
fn nested_imports_share_the_callback() {
    let root = std::env::temp_dir().join(format!("laminar_graph_def_{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let path = root.join("root.lam");
    fs::write(&path, "mod child;").unwrap();
    fs::write(root.join("child.lam"), "import \"leaf.lam\";").unwrap();
    fs::write(
        root.join("leaf.lam"),
        r#"type A = Tensor<[2], f32>; #[doc("leaf")] graph ? {}"#,
    )
    .unwrap();
    let result = parse_module_with_imports_unresolved_with_frontend(
        &path,
        frontend(&|tokens, aliases| {
            assert_eq!(tokens[1].kind, K::Question);
            assert!(aliases.contains_key("A"));
            Ok((graph(), 4))
        }),
    );
    fs::remove_dir_all(root).unwrap();
    let mut expected = graph();
    expected.doc = "leaf".into();
    assert_eq!(result.unwrap().graphs, [expected]);
}

#[test]
fn invalid_attributes_are_reported_before_dispatch() {
    for attr in [
        r#"#[entry("x")]"#,
        r#"#[op_doc("x")]"#,
        "#[pdl]",
        "#[occupancy(min_blocks = 1)]",
    ] {
        let src = format!("{attr} graph ? {{}}");
        let expected = parse_module_unresolved(&src, None).unwrap_err();
        let actual = parse_module_unresolved_with_frontend(
            &src,
            None,
            frontend(&|_, _| panic!("invalid graph attributes reached callback")),
        );
        assert_eq!(actual.unwrap_err(), expected);
    }
}

#[test]
fn callback_errors_and_invalid_extents_are_terminal() {
    let src = "graph f() -> () { return (); } graph g() -> () { return (); }";
    let tokens = tokenize(src).unwrap();
    let expected = ParseError::new(tokens[1].span, "graph callback error");
    let actual =
        parse_module_unresolved_with_frontend(src, None, frontend(&|_, _| Err(expected.clone())));
    assert_eq!(actual.unwrap_err(), expected);

    let end = tokens.iter().position(|t| t.kind == K::RBrace).unwrap() + 1;
    for count in [
        0,
        end - 1,
        end + 1,
        tokens.len() - 1,
        tokens.len(),
        usize::MAX,
    ] {
        let result = parse_module_unresolved_with_frontend(
            src,
            None,
            frontend(&|_, _| Ok((graph(), count))),
        );
        assert_eq!(
            result.unwrap_err(),
            ParseError::new(tokens[0].span, "invalid graph parser token count")
        );
    }
}
