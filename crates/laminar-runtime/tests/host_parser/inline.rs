//! Whole-body substitution, independent of the typed readers.
use laminar_core::lang::parser::{
    InlineRename,
    InlineSource::{Local, Parameter},
};
use std::fmt::Write as _;

use super::{PARSER, compile, stub, tokenize};

#[test]
fn bindings_use_original_offsets_and_keep_parameter_precedence() -> anyhow::Result<()> {
    let p = compile(PARSER)?;
    let tokens = tokenize("{ y; let mut y = x; let x = y; y }")?;
    let edits = p.inline_renames(&tokens, &["unused", "x"])?;
    let actual: Vec<_> = edits.iter().map(|e| (e.at, e.source)).collect();
    assert_eq!(
        actual,
        [
            (1, Local(5)),
            (5, Local(5)),
            (7, Parameter(1)),
            (10, Parameter(1)),
            (12, Local(5)),
            (14, Local(5)),
        ]
    );
    let tokens = tokenize("{ x.x(x=x); x::x(x); 0..x }")?;
    let actual: Vec<_> = p
        .inline_renames(&tokens, &["x"])?
        .into_iter()
        .map(|e| e.at)
        .collect();
    assert_eq!(actual, [1, 7, 10, 15, 21]);
    assert_eq!(p.inline_renames(&tokenize("{}")?, &[])?, []);
    Ok(())
}

#[test]
fn every_declaration_form_binds_its_uses() -> anyhow::Result<()> {
    let p = compile(PARSER)?;
    for head in [
        "let",
        "let mut",
        "for",
        "local",
        "for_uniform",
        "lane_for",
        "comptime_for",
        "comptime for",
        "frag_zero",
    ] {
        let body = tokenize(&format!("{{ {head} item ; item }}"))?;
        let decl = 1 + head.split_whitespace().count();
        let source = Local(decl);
        assert_eq!(
            p.inline_renames(&body, &[])?,
            [
                InlineRename { at: decl, source },
                InlineRename {
                    at: decl + 2,
                    source
                },
            ],
            "{head}"
        );
    }
    Ok(())
}

#[test]
fn distinct_bindings_survive_table_collisions() -> anyhow::Result<()> {
    let p = compile(PARSER)?;
    let mut body = String::from("{");
    let mut expected = Vec::new();
    for n in 0..128 {
        write!(body, " let name{n} = p;")?;
        let decl = 2 + n * 5;
        expected.push(InlineRename {
            at: decl,
            source: Local(decl),
        });
        expected.push(InlineRename {
            at: decl + 2,
            source: Parameter(0),
        });
    }
    for n in (0..128).rev() {
        write!(body, " name{n};")?;
        expected.push(InlineRename {
            at: 1 + 128 * 5 + (127 - n) * 2,
            source: Local(2 + n * 5),
        });
    }
    body.push('}');
    assert_eq!(p.inline_renames(&tokenize(&body)?, &["p"])?, expected);
    Ok(())
}

#[test]
fn malformed_inline_replies_fail_before_substitution() -> anyhow::Result<()> {
    let body = tokenize("{ let y = x; y }")?;
    for words in [
        &[22, 1, 8][..],
        &[23, 0, 8],
        &[23, 1, 9],
        &[23, 1, 8, 3],
        &[23, 1, 8, 0, 0],
        &[23, 1, 8, 3, 0],
        &[23, 1, 8, 3, 5],
        &[23, 1, 8, 5, 5],
        &[23, 1, 8, 3, 3, 3, 3],
        &[23, 1, 8, 5, 0, 3, 3],
        &[23, 1, 8, 4, 4],
        &[23, 1, 8, 3, u32::MAX],
        &[23, 1, 8, u32::MAX, 3],
    ] {
        assert!(
            stub(words)?.inline_renames(&body, &["x"]).is_err(),
            "{words:?}"
        );
    }
    let p = stub(&[23, 1, 8])?;
    assert!(p.inline_renames(&body, &["x\0y"]).is_err());
    assert!(p.inline_renames(&body[1..], &["x"]).is_err());
    assert!(p.inline_renames(&body[..8], &["x"]).is_err());
    Ok(())
}
