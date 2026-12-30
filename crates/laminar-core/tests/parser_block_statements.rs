//! Check block grammar selection and typed statement replies independently of the runtime.

use std::cell::RefCell;

use laminar_core::{
    dsl::block_ir::{MemSpace, SyncKind, SyncScope},
    lang::{
        LamModule, ParseError,
        lexer::{TokenKind as K, tokenize},
        parser::{
            BlockContext::{self, Block, Lane, Top},
            BlockHead as H, BlockParserFn, BlockSyntax, Frontend, parse_module_unresolved,
            parse_module_unresolved_with_frontend, resolve_async_wait, resolve_block_sync,
        },
    },
};

fn parse(src: &str, blocks: &BlockParserFn<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            blocks: Some(blocks),
            ..Frontend::new(&tokenize)
        },
    )
}

fn reply(head: H, consumed: usize) -> BlockSyntax {
    BlockSyntax { head, consumed }
}

#[test]
fn bodies_and_expanded_helpers_keep_their_own_statement_context() {
    let src = r#"
        uniform fn stage() { sync(cta, shared); }
        fn visit() { comment("helper"); }
        kernel k(out y: u32) {
            block {
                shared tmp: [u32; 32];
                let tid: u32 = tid_x();
                if_uniform (bid_x() == 0u) { stage(); }
                lane_if (tid < 32u) {
                    visit();
                    if (tid == 0u) { y[tid] = tid; }
                }
                async_wait((2 + 4) / 3);
                comment("done");
            }
            schedule { threads: 32; }
        }
    "#;
    let calls = RefCell::new(Vec::<(String, BlockContext)>::new());
    let actual = parse(src, &|tokens, context| {
        assert_eq!(tokens.last().unwrap().kind, K::Eof);
        let K::Ident(name) = &tokens[0].kind else {
            panic!("unexpected statement")
        };
        calls.borrow_mut().push((name.clone(), context));
        Ok(match name.as_str() {
            "shared" => reply(H::Shared, 0),
            "let" => reply(H::Let, 0),
            "if_uniform" => reply(H::UniformIf, 0),
            "sync" => reply(
                H::Sync(resolve_block_sync(&tokens[2], &tokens[4], None)?),
                7,
            ),
            "lane_if" | "if" => reply(H::LaneIf, 0),
            "y" => reply(H::IndexedStore, 0),
            "async_wait" => {
                let (pending, width) = resolve_async_wait(&tokens[2..])?;
                assert_eq!(pending, 2);
                reply(H::AsyncWait(pending), width + 4)
            }
            "comment" => reply(
                H::Comment(if context == Lane { "helper" } else { "done" }.into()),
                5,
            ),
            _ => panic!("unexpected statement {name}"),
        })
    });
    let expected = parse_module_unresolved(src, None).unwrap();
    assert_eq!(actual.unwrap(), expected);
    assert_eq!(
        calls.into_inner(),
        [
            ("shared", Top),
            ("let", Top),
            ("if_uniform", Top),
            ("sync", Block),
            ("lane_if", Top),
            ("comment", Lane),
            ("if", Lane),
            ("y", Lane),
            ("async_wait", Top),
            ("comment", Top),
        ]
        .map(|(name, context)| (name.to_string(), context))
    );
}

#[test]
fn parsed_leaf_payloads_drive_ir_and_parser_errors_are_terminal() {
    let src = r#"kernel k() { block { comment("original"); } schedule { threads: 32; } }"#;
    let replaced = parse(src, &|_, _| Ok(reply(H::Comment("selected".into()), 5))).unwrap();
    assert_eq!(
        replaced,
        parse_module_unresolved(&src.replace("original", "selected"), None).unwrap()
    );
    assert_ne!(replaced, parse_module_unresolved(src, None).unwrap());
    let err = parse(src, &|tokens, _| {
        Err(ParseError::new(tokens[0].span, "statement rejected"))
    })
    .unwrap_err();
    assert_eq!(err.message, "statement rejected");
}

#[test]
fn invalid_leaf_extents_and_illegal_regions_cannot_be_accepted() {
    let src = "kernel k() { block { async_wait(0); async_wait(0); } schedule { threads: 32; } }";
    for width in [0, 1, 4, 6, 10, usize::MAX] {
        let error = parse(src, &|_, _| Ok(reply(H::AsyncWait(0), width))).unwrap_err();
        assert!(error.message.contains("extent"), "{error}");
    }
    for wrong in [
        reply(H::AsyncCommit, 4),
        reply(H::Let, 1),
        reply(H::Comment(String::new()), 5),
    ] {
        assert!(parse(src, &|_, _| Ok(wrong.clone())).is_err());
    }
    for (outer, body, wrong) in [
        (H::LaneIf, "pdl_wait();", reply(H::PdlWait, 4)),
        (H::UniformIf, "shared s: [u32; 1];", reply(H::Shared, 0)),
        (
            H::LaneIf,
            "for_uniform i in 0..2 {}",
            reply(H::UniformFor, 0),
        ),
    ] {
        let keyword = if outer == H::LaneIf {
            "lane_if"
        } else {
            "if_uniform"
        };
        let src = format!(
            "kernel k() {{ block {{ {keyword} (true) {{ {body} }} }} schedule {{ threads: 32; }} }}"
        );
        assert!(
            parse(&src, &|_, context| Ok(if context == Top {
                reply(outer.clone(), 0)
            } else {
                wrong.clone()
            }))
            .is_err()
        );
    }
}

#[test]
fn synchronization_arguments_resolve_in_source_order() {
    let tokens = tokenize("cluster register mem_only").unwrap();
    let default = resolve_block_sync(&tokens[0], &tokens[1], None).unwrap();
    assert_eq!(default.scope, SyncScope::Cluster);
    assert_eq!(default.mem_space, MemSpace::Register);
    assert_eq!(default.kind, SyncKind::ExecOnly);
    let custom = resolve_block_sync(&tokens[0], &tokens[1], Some(&tokens[2])).unwrap();
    assert_eq!(custom.kind, SyncKind::MemOnly);
    let invalid = tokenize("oops 42").unwrap();
    let err = resolve_block_sync(&invalid[0], &invalid[1], None).unwrap_err();
    assert_eq!(err.span, invalid[0].span);
    assert!(err.message.contains("unknown sync scope"));
    assert!(resolve_async_wait(&[]).is_err());
    for expr in ["1 / 0", "4 % 0", "0 - 1", "4294967296", "(5"] {
        let err = resolve_async_wait(&tokenize(expr).unwrap()).unwrap_err();
        let src = format!("kernel k() {{ block {{ async_wait({expr}");
        let expected = parse_module_unresolved(&src, None).unwrap_err();
        assert_eq!(err.message, expected.message);
    }
}
