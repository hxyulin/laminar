//! Validate the wire format independently of end-to-end template expansion.

use super::{PARSER, compile, stub};
use laminar_core::lang::{
    lexer::{Token, tokenize},
    parser::{
        AssemblyDecision as D, AssemblyRequest as R, AttributeAction, CodecBuffer, CodecMember,
        CodecMethod, CodecParam, CodecPath, CodecPathForm as Form, CodecScope, DocSource,
        TemplateAttribute, TemplateParams, TemplatePlan,
    },
};

const SCOPE: CodecScope<'_> = CodecScope {
    codecs: &["A", "B"],
    // `T` names an unknown codec and `B` is hidden by a binding to `A`.
    aliases: &[("B", "A"), ("T", "Missing"), ("W", "B")],
};
const METHODS: [CodecMethod<'_>; 2] = [
    CodecMethod {
        codec: "A",
        name: "read",
        params: 2,
    },
    CodecMethod {
        codec: "B",
        name: "read",
        params: 3,
    },
];
const BUFFERS: [CodecBuffer<'_>; 2] = [
    CodecBuffer {
        name: "a",
        codec: "A",
        companions: 0,
    },
    CodecBuffer {
        name: "w",
        codec: "B",
        companions: 1,
    },
];

fn lex(source: &str) -> Vec<Token> {
    let mut tokens = tokenize(source).unwrap();
    tokens.pop();
    tokens
}

fn paths(tokens: &[Token]) -> R<'_> {
    R::Paths {
        tokens,
        scope: SCOPE,
        methods: &METHODS,
        buffers: &BUFFERS,
    }
}

#[test]
fn template_parts_cover_attributes_header_and_parameters() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let plan = |source: &str, doc| parser.plan_assembly(R::Template(&lex(source), doc));
    let attribute = |end, action| TemplateAttribute { end, action };
    let source = r#"#[doc("d")] #[x([1])] kernel k<T: dtype>(act x: f(T)) { }"#;
    for (doc, first) in [
        (DocSource::Template, AttributeAction::Keep),
        (DocSource::Export, AttributeAction::Drop),
    ] {
        assert_eq!(
            plan(source, doc)?,
            D::Template(TemplatePlan {
                attributes: vec![attribute(7, first), attribute(16, AttributeAction::Keep)],
                keyword: 16,
                params: TemplateParams::List {
                    open: 23,
                    close: 31
                },
            })
        );
    }
    for (source, params) in [
        ("kernel k<W: Codec> {}", TemplateParams::Absent(7)),
        ("kernel k<comptime N", TemplateParams::Absent(5)),
        (
            "kernel k<T: dtype>(act (x)",
            TemplateParams::Unterminated(7),
        ),
    ] {
        let D::Template(plan) = plan(source, DocSource::Template)? else {
            panic!("expected a template in {source}");
        };
        assert_eq!(plan.params, params, "{source}");
    }
    for (source, at) in [
        ("", 0),
        ("#", 0),
        ("#[doc", 3),
        ("fn k<T: dtype>", 0),
        ("kernel", 0),
        ("kernel k", 0),
        ("kernel k<N: dim>() {}", 0),
        ("#[a] kernel k<N: dim = (dtype)>() {}", 4),
    ] {
        let decision = plan(source, DocSource::Template)?;
        assert_eq!(decision, D::NotTemplate(at), "{source}");
    }
    Ok(())
}

#[test]
fn bindings_take_precedence_over_codec_names() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let tokens = lex(", weight a: A, w: W[2, f(3)], b: B,, t: T, act x: f32 : A, : A, 1: A, q:");
    let param = |start, end, codec| CodecParam {
        tokens: start..end,
        codec,
    };
    assert_eq!(
        parser.plan_assembly(R::Params(&tokens, SCOPE))?,
        D::Params(vec![
            param(1, 5, Some((3, 0))),
            param(6, 17, Some((7, 1))),
            param(18, 21, Some((19, 0))),
            param(23, 26, None),
            param(27, 33, None),
            param(34, 36, None),
            param(37, 40, None),
            param(41, 43, None),
        ])
    );
    let empty = R::Params(&[], CodecScope::default());
    assert_eq!(parser.plan_assembly(empty)?, D::Params(vec![]));
    Ok(())
}

#[test]
fn paths_split_arguments_and_find_companions() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let one = |source: &str| -> anyhow::Result<Option<CodecPath>> {
        let tokens = lex(source);
        let D::Paths(mut found) = parser.plan_assembly(paths(&tokens))? else {
            panic!("expected paths");
        };
        assert!(found.len() <= 1, "{source}");
        Ok(found.pop())
    };
    let call = |close, args: &[(usize, usize)], companions| Form::Call {
        close,
        args: args.iter().map(|&(start, end)| start..end).collect(),
        companions,
    };
    for (source, codec, form) in [
        ("A::size", 0, Form::Constant),
        ("W::read(w, i)", 1, call(8, &[(5, 6), (7, 8)], true)),
        (
            "W::read(w, 1, 2)",
            1,
            call(10, &[(5, 6), (7, 8), (9, 10)], false),
        ),
        ("A::read(w, i)", 0, call(8, &[(5, 6), (7, 8)], false)),
        ("A::read(a)", 0, call(6, &[(5, 6)], false)),
        ("W::read(w[1], i)", 1, call(11, &[(5, 9), (10, 11)], false)),
        ("A::read()", 0, call(5, &[], false)),
        ("A::read(,)", 0, call(6, &[(5, 5)], false)),
        (
            "A::read(f(1, 2), {3, 4})",
            0,
            call(17, &[(5, 11), (12, 17)], false),
        ),
        ("B::write(1)", 0, Form::MissingMethod),
        ("B::write(1", 0, Form::MissingMethod),
        ("B::read((1)", 0, Form::Unterminated),
    ] {
        let path = CodecPath { at: 0, codec, form };
        assert_eq!(one(source)?, Some(path), "{source}");
    }
    for source in ["T::read(w)", "x::y", "A:", "A::", "A::(w)", "A:x:read", "A"] {
        assert_eq!(one(source)?, None, "{source}");
    }
    for (name, member) in [
        ("storage", Some(CodecMember::Storage)),
        ("group_size", Some(CodecMember::GroupSize)),
        ("elems_per_word", Some(CodecMember::ElemsPerWord)),
        ("num_companions", Some(CodecMember::NumCompanions)),
        ("companions", None),
    ] {
        assert_eq!(parser.plan_assembly(R::Member(name))?, D::Member(member));
    }
    Ok(())
}

#[test]
fn malformed_requests_cannot_plan_a_partial_template() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let counts = |counts: [u8; 4], rest: &[u8]| {
        let op = if counts[2] + counts[3] == 0 { 2 } else { 1 };
        let mut input = vec![255, 83, op];
        input.extend(counts.iter().flat_map(|&n| u32::from(n).to_le_bytes()));
        input.extend(rest);
        input
    };
    let mut wrapped = counts([0; 4], &[0]);
    wrapped[14] = 64;
    for bad in [
        vec![255, 83],
        vec![255, 83, 4, 0],
        vec![255, 83, 0, 2, 0],
        vec![255, 83, 0, 0],
        vec![255, 83, 3, 0],
        vec![255, 83, 3, 2, 0],
        vec![255, 83, 3, 1, 65, 0, 1, 66, 0, 0],
        counts([0; 4], &[]),
        counts([1, 0, 0, 0], &[0]),
        counts([0, 1, 0, 0], &[1, 65, 0, 0]),
        counts([1, 0, 0, 0], &[2, 0]),
        // Only paths can send methods and buffers.
        counts([0, 0, 1, 0], &[0, 0, 0, 0, 1, 65, 0, 1, 66, 0, 0]),
        counts([0, 0, 0, 1], &[0, 0, 0, 0, 1, 65, 0, 1, 66, 0, 0]),
        wrapped,
    ] {
        assert!(parser.run(&bad).unwrap_err().contains("415"), "{bad:?}");
    }
    let tokens = lex("x");
    let scope = CodecScope {
        codecs: &["bad\0name"],
        aliases: &[],
    };
    assert!(parser.plan_assembly(R::Params(&tokens, scope)).is_err());
    assert!(parser.plan_assembly(R::Member("")).is_err());
    Ok(())
}

#[test]
fn malformed_replies_cannot_drop_or_invent_tokens() -> anyhow::Result<()> {
    let template = lex(r#"#[doc("d")] kernel k<T: dtype>(act x: T) {}"#);
    let keep = R::Template(&template, DocSource::Template);
    let export = R::Template(&template, DocSource::Export);
    let list = lex("w: W, x: f32");
    let params = R::Params(&list, SCOPE);
    let call = lex("W::read(w, i) + 1");
    let calls = paths(&call);
    let member = R::Member("storage");
    // Each request accepts its first reply.
    let cases: [(R<'_>, &[&[u32]]); 5] = [
        (
            keep,
            &[
                &[30, 0, 2, 7, 14, 19, 7, 0],
                &[29, 0, 2, 7, 14, 19, 7, 0],
                &[30, 0, 2, 7, 14, 19, 7, 1],
                &[30, 0, 2, 7, 14, 19, 7, 2],
                &[30, 0, 2, 7, 14, 19, 7],
                &[30, 0, 2, 7, 14, 19],
                &[30, 0, 2, 7, 14, 18, 7, 0],
                &[30, 0, 2, 7, 19, 14, 7, 0],
                &[30, 0, 2, 8, 14, 19, 8, 0],
                &[30, 0, 1, 7, 14, 19, 7, 0],
                &[30, 0, 1, 7, 99, 0, 7, 0],
                &[30, 0, 3, 7, 13, 0, 7, 0],
                &[30, 0, 4, 7, 14, 0, 7, 0],
                &[30, 0, 0, 99],
                &[30, 0],
            ],
        ),
        (
            export,
            &[&[30, 0, 2, 7, 14, 19, 7, 1], &[30, 0, 2, 7, 14, 19, 7, 0]],
        ),
        (
            params,
            &[
                &[30, 1, 0, 3, 1, 2, 4, 7, 0, 0],
                &[30, 1],
                &[30, 1, 0, 3, 1, 2],
                &[30, 1, 0, 3, 1, 2, 5, 7, 0, 0],
                &[30, 1, 0, 3, 1, 3, 4, 7, 0, 0],
                &[30, 1, 0, 3, 1, 0, 4, 7, 0, 0],
                &[30, 1, 0, 3, 0, 2, 4, 7, 0, 0],
                &[30, 1, 0, 3, 2, 2, 4, 7, 0, 0],
                &[30, 1, 0, 3, 5, 2, 4, 7, 0, 0],
                &[30, 1, 0, 3, 1, 2, 3, 7, 0, 0],
                &[30, 1, 0, 3, 1, 2, 4, 99, 0, 0],
                &[30, 1, 4, 7, 0, 0, 0, 3, 1, 2],
                &[30, 1, 0, 3, 1, 2, 4, 7, 0],
            ],
        ),
        (
            calls,
            &[
                &[30, 2, 0, 2, 1, 8, 1, 2, 5, 6, 7, 8],
                &[30, 2, 0, 0, 1, 8, 1, 2, 5, 6, 7, 8],
                &[30, 2, 0, 3, 1, 8, 1, 2, 5, 6, 7, 8],
                &[30, 2, 1, 2, 1, 8, 1, 2, 5, 6, 7, 8],
                &[30, 2, 0, 2, 1, 8, 2, 2, 5, 6, 7, 8],
                &[30, 2, 0, 2, 1, 8, 1, 1, 5, 6],
                &[30, 2, 0, 2, 1, 8, 1, 1, 5, 8],
                &[30, 2, 0, 2, 1, 8, 1, 0],
                &[30, 2, 0, 2, 1, 7, 1, 1, 5, 6],
                &[30, 2, 0, 2, 1, 9, 0, 2, 5, 6, 7, 9],
                &[30, 2, 0, 2, 1, 8, 1, 2, 5, 6, 8, 7],
                &[30, 2, 0, 2, 1, 8, 1, 2, 5, 6, 7],
                &[30, 2, 0, 2, 1, 8, 1, u32::MAX, 5, 6, 7, 8],
                &[30, 2, 0, 2, 0, 0, 0, 0],
                &[30, 2, 0, 2, 2, 8, 0, 0],
                &[30, 2, 0, 2, 4, 0, 0, 0],
                &[30, 2, 99, 2, 2, 0, 0, 0],
                &[30, 2, 0, 2, 2, 0, 0, 0, 0, 2, 2, 0, 0, 0],
                &[30, 1],
            ],
        ),
        (
            member,
            &[&[30, 3, 1], &[30, 3, 5], &[30, 3], &[30, 3, 1, 0]],
        ),
    ];
    for (request, replies) in cases {
        for (index, reply) in replies.iter().enumerate() {
            let decision = stub(reply)?.plan_assembly(request);
            assert_eq!(decision.is_ok(), index == 0, "{reply:?} {decision:?}");
        }
    }
    Ok(())
}
