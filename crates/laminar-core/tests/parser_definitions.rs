//! Complete function and codec definitions supplied by a frontend callback.

use std::fs;

use laminar_core::lang::{
    ParseError,
    lexer::{TokenKind as K, tokenize},
    parser::{
        DefinitionConstant as Constant, DefinitionParser, DefinitionRequest as Request, Frontend,
        ParsedDefinition as Definition, parse_module_unresolved,
        parse_module_unresolved_with_frontend, parse_module_with_imports_unresolved_with_frontend,
    },
};

fn frontend<'a>(parse: &'a DefinitionParser<'a>) -> Frontend<'a> {
    Frontend {
        definitions: Some(parse),
        ..Frontend::new(&tokenize)
    }
}

fn function() -> Definition {
    let src = "comptime fn twice(n: u32) -> u32 { n * 2u }";
    Definition::Function(
        parse_module_unresolved(src, None)
            .unwrap()
            .functions
            .remove(0),
    )
}

fn codec() -> Definition {
    let src = "codec Pack { storage: u8, group_size: 16, fn read() {} }";
    Definition::Codec(parse_module_unresolved(src, None).unwrap().codecs.remove(0))
}

#[test]
fn callback_controls_docs_methods_and_nested_scopes() {
    let first = r#"#[doc("λ")] uniform fn ? { { } }"#;
    let second = r#"#[doc("π")] codec ! { fn ? { } }"#;
    let src = format!("/* λ */ {first}\n{second}\ntype T = Tensor<[2], u8>;");
    let actual = parse_module_unresolved_with_frontend(
        &src,
        None,
        frontend(&|input, request| {
            assert_eq!(input.source, src);
            assert_eq!(input.tokens[0].kind, K::Hash);
            assert_eq!(input.tokens.last().unwrap().kind, K::Eof);
            let (source, def) = match request {
                Request::Function => (first, function()),
                Request::Codec => (second, codec()),
            };
            let end = tokenize(source)?.len() - 1;
            assert_eq!(input.source_range(0, end - 1)?, source);
            let mut invalid = input;
            invalid.source = "λ";
            assert!(invalid.source_range(0, end - 1).is_err());
            for (start, close) in [
                (0, 0),
                (2, 1),
                (0, 1),
                (usize::MAX, end - 1),
                (0, usize::MAX),
            ] {
                assert!(input.source_range(start, close).is_err());
            }
            Ok((def, end))
        }),
    )
    .unwrap();
    assert_eq!(
        Definition::Function(actual.functions[0].clone()),
        function()
    );
    assert_eq!(Definition::Codec(actual.codecs[0].clone()), codec());
    assert_eq!(actual.type_aliases.len(), 1);
}

#[test]
fn constants_see_preceding_callback_definitions_and_preserve_widths() {
    let src =
        "comptime fn ? {} codec ? {} codec ! { twice(3), Pack::group_size, (4u+2)*3, 7, 256 }";
    parse_module_unresolved_with_frontend(
        src,
        None,
        frontend(&|input, request| {
            if request == Request::Function {
                return Ok((function(), 5));
            }
            if input.tokens[1].kind == K::Question {
                return Ok((codec(), 4));
            }
            let (value, end) = input.constant(3, Constant::GroupSize)?;
            assert_eq!((value, end), (6, 7));
            let (value, end) = input.constant(end + 1, Constant::ElemsPerWord)?;
            assert_eq!((value, end), (16, 12));
            let (rows, end) = input.constant(end + 1, Constant::Rows)?;
            let (cols, end) = input.constant(end + 1, Constant::Cols)?;
            assert_eq!((rows, cols), (18, 7));
            let error = input.constant(end + 1, Constant::Cols).unwrap_err();
            assert_eq!(
                error,
                ParseError::new(
                    input.tokens[end + 1].span,
                    "fragment cols `256` exceeds u8::MAX"
                )
            );
            assert!(input.constant(usize::MAX, Constant::Rows).is_err());
            let Definition::Codec(mut def) = codec() else {
                unreachable!();
            };
            def.name = "Next".into();
            Ok((Definition::Codec(def), input.tokens.len() - 1))
        }),
    )
    .unwrap();
}

#[test]
fn nested_imports_use_definition_parser() {
    let dir = std::env::temp_dir().join(format!("laminar_def_parser_{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("root.lam");
    fs::write(&path, "mod child;").unwrap();
    fs::write(dir.join("child.lam"), "import \"leaf.lam\"; codec ? {}").unwrap();
    fs::write(dir.join("leaf.lam"), "fn ? {}").unwrap();
    let result = parse_module_with_imports_unresolved_with_frontend(
        &path,
        frontend(&|input, request| {
            assert_eq!(input.tokens[1].kind, K::Question);
            Ok((
                match request {
                    Request::Function => function(),
                    Request::Codec => codec(),
                },
                4,
            ))
        }),
    );
    fs::remove_dir_all(dir).unwrap();
    let actual = result.unwrap();
    assert_eq!(actual.functions[0].name, "twice");
    assert_eq!(actual.codecs[0].name, "Pack");
}

#[test]
fn duplicate_checks_use_callback_names() {
    for (src, def, message) in [
        (
            "fn ? {} fn ! {}",
            function(),
            "duplicate top-level function `twice`",
        ),
        (
            "codec ? {} codec ! {}",
            codec(),
            "duplicate top-level `codec` `Pack`",
        ),
    ] {
        let error = parse_module_unresolved_with_frontend(
            src,
            None,
            frontend(&|_, _| Ok((def.clone(), 4))),
        )
        .unwrap_err();
        assert_eq!(
            error,
            ParseError::new(tokenize(src).unwrap()[4].span, message)
        );
    }
}

#[test]
fn errors_wrong_variants_and_invalid_extents_are_terminal() {
    for (src, def, other) in [
        ("fn f() { {} }", function(), codec()),
        ("codec C { storage: u8, fn f() {} }", codec(), function()),
    ] {
        let end = tokenize(src).unwrap().len() - 1;
        let src = format!("{src} fn next() {{}}");
        let tokens = tokenize(&src).unwrap();
        let error = ParseError::new(tokens[1].span, "failed callback");
        assert_eq!(
            parse_module_unresolved_with_frontend(&src, None, frontend(&|_, _| Err(error.clone())))
                .unwrap_err(),
            error
        );
        let actual = parse_module_unresolved_with_frontend(
            &src,
            None,
            frontend(&|_, _| Ok((other.clone(), end))),
        )
        .unwrap_err();
        assert_eq!(
            actual,
            ParseError::new(tokens[0].span, "unexpected definition parser result")
        );
        for count in [
            0,
            end - 1,
            end + 1,
            tokens.len() - 1,
            tokens.len(),
            usize::MAX,
        ] {
            let actual = parse_module_unresolved_with_frontend(
                &src,
                None,
                frontend(&|_, _| Ok((def.clone(), count))),
            )
            .unwrap_err();
            assert_eq!(
                actual,
                ParseError::new(tokens[0].span, "invalid definition parser token count")
            );
        }
    }
}
