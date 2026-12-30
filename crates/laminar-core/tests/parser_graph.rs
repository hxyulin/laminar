//! Graph callbacks receive the current alias scope and own each selected fragment.
use std::{collections::BTreeMap, fs};

use laminar_core::{
    dsl::{ArgRole, QuantEncoding},
    lang::{
        DimExpr, GraphTypeRef, LamModule, ParseError, Span, TensorType, TypeAliasDef,
        lexer::{Token, TokenKind, tokenize},
        parser::{
            Frontend, GraphBindings, GraphParser, GraphRequest, GraphSignature, ParsedGraph,
            parse_module_unresolved, parse_module_unresolved_with_frontend,
            parse_module_with_imports_unresolved_with_frontend,
        },
    },
};

fn frontend<'a>(graph: &'a GraphParser<'a>) -> Frontend<'a> {
    Frontend {
        graph: Some(graph),
        ..Frontend::new(&tokenize)
    }
}

fn parse(src: &str, graph: &GraphParser<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(src, None, frontend(graph))
}

fn alias(name: &str) -> GraphTypeRef {
    GraphTypeRef::Alias {
        name: name.into(),
        args: vec![],
    }
}

fn tensor() -> GraphTypeRef {
    GraphTypeRef::Tensor(TensorType::new(vec![DimExpr::Const(7)], QuantEncoding::F32))
}

fn inject(
    tokens: &[Token],
    request: GraphRequest,
    aliases: &BTreeMap<String, TypeAliasDef>,
) -> Result<(ParsedGraph, usize), ParseError> {
    assert_eq!(tokens.last().unwrap().kind, TokenKind::Eof);
    let span = tokens[0].span;
    Ok(match request {
        GraphRequest::Signature => {
            assert_eq!(tokens[0].kind, TokenKind::LParen);
            assert_eq!(tokens[3].kind, TokenKind::LBrace);
            assert!(!aliases.contains_key("Local"));
            let mut sig = GraphSignature::default();
            sig.push_input("x".into(), None, alias("W"), span, aliases)?;
            sig.push_input(
                "y".into(),
                Some(ArgRole::ActivationIn),
                tensor(),
                span,
                aliases,
            )?;
            sig.push_output(tensor(), span, aliases)?;
            sig.push_output(alias("Rows"), span, aliases)?;
            (ParsedGraph::Signature(sig), 3)
        }
        GraphRequest::Bindings => {
            assert_eq!(tokens[1].kind, TokenKind::Eq);
            let mut bindings = GraphBindings::default();
            bindings.push("a".into(), None, aliases)?;
            bindings.push("b".into(), Some((alias("Local"), span)), aliases)?;
            (ParsedGraph::Bindings(bindings), 2)
        }
        GraphRequest::Return => {
            assert_eq!(tokens[1].kind, TokenKind::Semi);
            assert!(aliases.contains_key("Local"));
            (ParsedGraph::Return(vec!["a".into(), "b".into()]), 2)
        }
    })
}

#[test]
fn imported_graph_resolves_roles_and_local_aliases_in_source_order() {
    let src = "type Rows = Tensor<[7], f32>;
        type W = weight Rows;
        graph g(?) {
            type Local = Rows;
            let ? = pair(x, y);
            return ?;
        }";
    let reference = src
        .replace(
            "(?)",
            "(x: W, y: act Tensor<[7], f32>) -> (Tensor<[7], f32>, Rows)",
        )
        .replace("let ?", "let (a, b: Local)")
        .replace("return ?", "return (a, b)");
    let root = std::env::temp_dir().join(format!("laminar_graph_parser_{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let path = root.join("root.lam");
    fs::write(&path, "mod child;").unwrap();
    fs::write(root.join("child.lam"), "import \"inner.lam\";").unwrap();
    fs::write(root.join("inner.lam"), src).unwrap();
    let result = parse_module_with_imports_unresolved_with_frontend(&path, frontend(&inject));
    fs::remove_dir_all(root).unwrap();
    let graphs = result.unwrap().graphs;
    assert_eq!(
        graphs,
        parse_module_unresolved(&reference, None).unwrap().graphs
    );
    let graph = &graphs[0];
    assert!(graph.inputs[0].role_from_alias);
    assert_eq!(graph.output_type_refs, vec![None, Some(alias("Rows"))]);
    assert_eq!(
        graph.stmts[0].binding_type_refs,
        vec![None, Some(alias("Local"))]
    );
}

#[test]
fn concrete_outputs_and_unannotated_bindings_omit_alias_lists() {
    let src = "graph demo() -> Tensor<[7], f32> { let z = value(); return z; }";
    let parsed = parse(src, &|tokens, request, aliases| {
        Ok(match request {
            GraphRequest::Signature => {
                let mut sig = GraphSignature::default();
                sig.push_output(tensor(), tokens[3].span, aliases)?;
                (ParsedGraph::Signature(sig), 11)
            }
            GraphRequest::Bindings => {
                let mut bindings = GraphBindings::default();
                bindings.push("z".into(), None, aliases)?;
                (ParsedGraph::Bindings(bindings), 2)
            }
            GraphRequest::Return => (ParsedGraph::Return(vec!["z".into()]), 2),
        })
    })
    .unwrap();
    assert_eq!(parsed, parse_module_unresolved(src, None).unwrap());
    assert_eq!(parsed.graphs[0].output_type_refs, []);
    assert_eq!(parsed.graphs[0].stmts[0].binding_type_refs, []);
}

#[test]
fn role_conflicts_report_the_type_site() {
    let src = "type W = weight Tensor<[7], f32>;";
    let defs = parse_module_unresolved(src, None).unwrap().type_aliases;
    let aliases = BTreeMap::from([("W".into(), defs[0].clone())]);
    let span = Span { line: 2, col: 1 };
    let mut sig = GraphSignature::default();
    for (prefix, result) in [
        (
            "graph g(x: act",
            sig.push_input(
                "x".into(),
                Some(ArgRole::ActivationIn),
                alias("W"),
                span,
                &aliases,
            ),
        ),
        ("graph g() ->", sig.push_output(alias("W"), span, &aliases)),
        (
            "graph g() -> () { let x:",
            GraphBindings::default().push("x".into(), Some((alias("W"), span)), &aliases),
        ),
    ] {
        let expected = parse_module_unresolved(&format!("{src} {prefix}\nW"), None).unwrap_err();
        assert_eq!(expected.span, span);
        assert!(expected.message.contains("role"), "{expected}");
        assert_eq!(result.unwrap_err(), expected);
    }
}

#[test]
fn invalid_results_and_callback_errors_are_terminal() {
    let src = "graph g(?) { let ? = value(); return ?; }";
    for (which, col) in [
        (GraphRequest::Signature, 8),
        (GraphRequest::Bindings, 18),
        (GraphRequest::Return, 38),
    ] {
        for (consumed, message) in [
            (Some(0), "invalid graph parser token count"),
            (Some(usize::MAX), "invalid graph parser token count"),
            (Some(1), "unexpected graph parser result"),
            (None, "graph callback error"),
        ] {
            let err = parse(src, &|tokens, request, _| {
                if request != which {
                    return Ok(match request {
                        GraphRequest::Signature => {
                            (ParsedGraph::Signature(GraphSignature::default()), 3)
                        }
                        GraphRequest::Bindings => {
                            (ParsedGraph::Bindings(GraphBindings::default()), 2)
                        }
                        GraphRequest::Return => unreachable!(),
                    });
                }
                let Some(n) = consumed else {
                    return Err(ParseError::new(tokens[0].span, "graph callback error"));
                };
                let wrong = if request == GraphRequest::Return {
                    ParsedGraph::Signature(GraphSignature::default())
                } else {
                    ParsedGraph::Return(Vec::new())
                };
                Ok((wrong, n))
            })
            .unwrap_err();
            assert_eq!(err, ParseError::new(Span { line: 1, col }, message));
        }
    }
}
