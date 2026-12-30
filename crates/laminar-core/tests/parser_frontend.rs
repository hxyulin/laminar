//! Module item results drive both dependency discovery and parsing.
use std::{cell::RefCell, fs};

use laminar_core::lang::{
    LamModule, ParseError, PreludeDef, Span,
    lexer::{Token, tokenize},
    parser::{
        Frontend, ItemKind, ModuleItem, ModuleItems, parse_module_unresolved,
        parse_module_unresolved_with_frontend, parse_module_with_imports_unresolved_with_frontend,
    },
};

fn prelude(code: &str) -> ModuleItem {
    ModuleItem::Prelude(PreludeDef {
        backend: "cpu".into(),
        name: "helper".into(),
        code: code.into(),
    })
}

fn parse(src: &str, items: &ModuleItems) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            items: Some(&|_| Ok(items.clone())),
            ..Frontend::new(&tokenize)
        },
    )
}

#[test]
fn discovery_and_parsing_share_one_pass_per_file() {
    let dir = std::env::temp_dir().join(format!("laminar_frontend_{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("root.lam");
    let root = "import \"unused.lam\"; mod unused;";
    let child = "prelude cpu helper { \"unused\"; }";
    let leaf = "fn f() -> f32 { 1.0 }";
    fs::write(&path, root).unwrap();
    fs::write(dir.join("child.lam"), child).unwrap();
    fs::write(dir.join("leaf.lam"), leaf).unwrap();

    let seen = RefCell::new(Vec::new());
    let items = |tokens: &[Token]| {
        seen.borrow_mut().push(tokens.to_vec());
        if tokens == tokenize(root)? {
            return Ok(ModuleItems::from([
                (0, Ok(ModuleItem::Import("leaf.lam".into()))),
                (3, Ok(ModuleItem::Mod("child".into()))),
            ]));
        }
        if tokens == tokenize(child)? {
            return Ok(ModuleItems::from([(0, Ok(prelude("injected")))]));
        }
        Ok(ModuleItems::new())
    };
    let routed = RefCell::new(Vec::new());
    let result = parse_module_with_imports_unresolved_with_frontend(
        &path,
        Frontend {
            items: Some(&items),
            route: Some(&|tokens| {
                routed.borrow_mut().push(tokens.to_vec());
                let kind = match routed.borrow().len() {
                    1 => ItemKind::Prelude,
                    2 => ItemKind::Function,
                    3 => ItemKind::Import,
                    4 => ItemKind::Mod,
                    _ => panic!("unexpected route"),
                };
                Ok((kind, 0))
            }),
            ..Frontend::new(&tokenize)
        },
    );
    fs::remove_dir_all(&dir).unwrap();
    let module = result.unwrap();
    assert_eq!(module.mods, ["child"]);
    assert_eq!(module.imports, ["leaf.lam"]);
    assert_eq!(module.preludes[0].code, "injected");
    assert_eq!(module.functions[0].name, "f");
    // Resolve modules before imports even when source order is reversed.
    assert_eq!(
        *seen.borrow(),
        [root, child, leaf].map(|s| tokenize(s).unwrap())
    );

    assert_eq!(
        *routed.borrow(),
        [
            tokenize(child).unwrap(),
            tokenize(leaf).unwrap(),
            tokenize(root).unwrap(),
            tokenize(root).unwrap()[3..].to_vec()
        ]
    );

    let single = parse(root, &items(&tokenize(root).unwrap()).unwrap()).unwrap();
    assert_eq!(single.mods, module.mods);
    assert_eq!(single.imports, module.imports);
}

#[test]
fn syntax_errors_wait_for_the_corresponding_keyword() {
    let err = ParseError::new(Span { line: 1, col: 5 }, "injected syntax error");
    let result = parse("mod child;", &ModuleItems::from([(0, Err(err.clone()))]));
    assert_eq!(result.unwrap_err(), err);
    for (source, index) in [
        ("#[doc(\"x\")] mod child;", 7),
        ("wrong; mod child;", 2),
        (
            "prelude cpu helper { \"x\"; } prelude cpu helper { \"y\"; } mod child;",
            14,
        ),
    ] {
        let mut items = ModuleItems::from([(index, Err(err.clone()))]);
        if source.starts_with("prelude") {
            items.insert(0, Ok(prelude("x")));
            items.insert(7, Ok(prelude("y")));
        }
        assert_eq!(
            parse(source, &items).unwrap_err(),
            parse_module_unresolved(source, None).unwrap_err()
        );
    }
}

#[test]
fn discovery_takes_priority_over_deferred_errors_and_preserves_child_labels() {
    let dir = std::env::temp_dir().join(format!("laminar_frontend_err_{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("root.lam");
    let child = dir.join("child.lam");
    fs::write(&path, "mod ; mod child;").unwrap();
    fs::write(&child, "import ;").unwrap();
    for failed_pass in [false, true] {
        let result = parse_module_with_imports_unresolved_with_frontend(
            &path,
            Frontend {
                items: Some(&|tokens| {
                    if tokens == tokenize("mod ; mod child;")? {
                        return Ok(ModuleItems::from([
                            (0, Err(ParseError::new(tokens[1].span, "root error"))),
                            (2, Ok(ModuleItem::Mod("child".into()))),
                        ]));
                    }
                    let error = ParseError::new(tokens[1].span, "child error");
                    if failed_pass {
                        return Err(error);
                    }
                    Ok(ModuleItems::from([(0, Err(error))]))
                }),
                ..Frontend::new(&tokenize)
            },
        );
        let err = result.unwrap_err();
        assert_eq!(err.span, Span { line: 1, col: 8 });
        assert_eq!(err.message, format!("{}: child error", child.display()));
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn omitted_or_invalid_items_cannot_fall_back_or_overrun_eof() {
    for src in [
        "mod m;",
        "import \"f\";",
        "prelude cpu helper { \"test\"; }",
    ] {
        let err = parse(src, &ModuleItems::new()).unwrap_err();
        assert!(err.message.contains("missing parsed"), "{err}");
    }
    for (src, index) in [
        ("import \"f\";", 0),
        ("mod x;", usize::MAX),
        ("mod x;", 3),
        ("mod x", 0),
    ] {
        let items = ModuleItems::from([(index, Ok(ModuleItem::Mod("m".into())))]);
        let err = parse(src, &items).unwrap_err();
        assert!(err.message.contains("invalid module item"), "{err}");
    }
}
