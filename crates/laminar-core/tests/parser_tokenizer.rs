//! Caller-provided token streams must reach every source parsed in the same invocation.
use std::{cell::RefCell, fs};

use laminar_core::lang::{
    ParseError, Span,
    lexer::{TokenKind, tokenize},
    parser::{
        parse_module_unresolved, parse_module_unresolved_using,
        parse_module_with_imports_unresolved_using,
    },
};

#[test]
fn prescan_and_parser_share_tokens_across_recursive_imports() {
    let dir = std::env::temp_dir().join(format!("laminar_parser_{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("root.lam");
    let root = "dep child; import \"leaf.lam\";";
    let child = "import \"leaf.lam\";";
    let leaf = "fn helper() -> f32 { 1.0 }";
    fs::write(&path, root).unwrap();
    fs::write(dir.join("child.lam"), child).unwrap();
    fs::write(dir.join("leaf.lam"), leaf).unwrap();

    let seen = RefCell::new(Vec::new());
    let module = parse_module_with_imports_unresolved_using(&path, &|src| {
        seen.borrow_mut().push(src.to_owned());
        // Only the injected tokens describe a valid `mod` directive.
        tokenize(&src.replace("dep ", "mod "))
    });
    let failure = parse_module_with_imports_unresolved_using(&path, &|src| {
        if src == leaf {
            return Err(ParseError::new(Span { line: 1, col: 4 }, "injected error"));
        }
        tokenize(&src.replace("dep ", "mod "))
    });
    fs::remove_dir_all(&dir).unwrap();

    let module = module.unwrap();
    assert_eq!(module.mods, ["child"]);
    assert_eq!(module.functions[0].name, "helper");
    assert_eq!(seen.into_inner(), [root, child, leaf]);
    let err = failure.unwrap_err();
    assert!(err.message.ends_with("leaf.lam: injected error"), "{err}");
    assert_eq!(err.span, Span { line: 1, col: 4 });
}

#[test]
fn nested_expansions_use_the_same_lexer_and_propagate_errors() {
    let src = r#"
comptime fn twice(n: u32) -> u32 { n * 2u }
fn ep(x: f32) -> f32 { x + 1.0 }
kernel generic<comptime N: u32>(act x: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = ep(x[i]); }
}
export generic<twice(4)> as "demo_{N}";
kernel direct(act x: f32, out y: f32) {
    block { y[0u] = ep(x[0u]); }
    schedule { threads: 32; }
}
"#;
    let seen = RefCell::new(Vec::new());
    let module = parse_module_unresolved_using(src, None, &|fragment| {
        seen.borrow_mut().push(fragment.to_owned());
        tokenize(fragment)
    })
    .unwrap();
    assert_eq!(module, parse_module_unresolved(src, None).unwrap());
    let seen = seen.into_inner();
    assert!(seen.iter().any(|s| s.starts_with("kernel generic")));
    assert!(seen.iter().any(|s| s == "N"));
    assert!(seen.iter().any(|s| s == "{ n * 2u }"));
    assert_eq!(seen.iter().filter(|s| *s == "{ x + 1.0 }").count(), 2);
    for prefix in ["kernel generic", "N", "{ n *", "{ x +"] {
        let error = parse_module_unresolved_using(src, None, &|fragment| {
            if fragment.starts_with(prefix) {
                return Err(ParseError::new(Span { line: 1, col: 1 }, "injected error"));
            }
            tokenize(fragment)
        })
        .unwrap_err();
        assert!(error.message.contains("injected error"), "{error}");
    }
}

#[test]
fn rejects_malformed_streams_before_parsing_or_slicing() {
    let src = "fn f() { /*界*/ }";
    let valid = tokenize(src).unwrap();
    let mut missing = valid.clone();
    missing.pop();
    let mut early = valid.clone();
    early[0].kind = TokenKind::Eof;
    let mut bad_end = valid.clone();
    bad_end.last_mut().unwrap().span.col -= 1;
    let mut reversed = valid.clone();
    reversed.swap(0, 1);
    let mut invalid = valid.clone();
    invalid[0].span.line = usize::MAX;
    let mut bad_brace = valid;
    bad_brace
        .iter_mut()
        .find(|t| t.kind == TokenKind::RBrace)
        .unwrap()
        .span
        .col = 12;
    for stream in [
        vec![],
        missing,
        early,
        bad_end,
        reversed,
        invalid,
        bad_brace,
    ] {
        let err = parse_module_unresolved_using(src, None, &|_| Ok(stream.clone())).unwrap_err();
        assert!(
            err.message.contains("EOF") || err.message.contains("span"),
            "{err}"
        );
    }
    parse_module_unresolved_using(src, None, &tokenize).unwrap();
}
