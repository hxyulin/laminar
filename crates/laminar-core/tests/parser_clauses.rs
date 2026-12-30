//! Kernel clauses supplied by an external grammar, including template expansion.
use std::{cell::RefCell, fs};

use laminar_core::{
    dsl::{EpilogueOp, TuneConstraint, TuneExpr, TuneParam, TuneSpace, TuneValue},
    lang::{
        LamModule, ParseError,
        lexer::{Token, TokenKind as K, tokenize},
        parser::{
            ClauseParser, ClauseRequest as Request, Frontend, ParsedClause as Clause,
            parse_module_unresolved, parse_module_unresolved_with_frontend,
            parse_module_with_imports_unresolved_with_frontend,
        },
    },
};

fn frontend<'a>(clauses: &'a ClauseParser<'a>) -> Frontend<'a> {
    Frontend {
        clauses: Some(clauses),
        ..Frontend::new(&tokenize)
    }
}

fn parse(src: &str, clauses: &ClauseParser<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(src, None, frontend(clauses))
}

fn injected(tokens: &[Token], request: Request) -> (Clause, usize) {
    assert_eq!(tokens.last().unwrap().kind, K::Eof);
    assert_eq!(tokens[0].kind, K::LBrace);
    assert_eq!(tokens[1].kind, K::Question);
    assert_eq!(tokens[2].kind, K::RBrace);
    let clause = match request {
        Request::Epilogue => Clause::Epilogue(vec![EpilogueOp::BiasAdd, EpilogueOp::Gelu]),
        Request::Tune => Clause::Tune(TuneSpace {
            params: vec![TuneParam {
                name: "stages".into(),
                values: vec![TuneValue::Int(1), TuneValue::Int(2)],
                default: Some(TuneValue::Int(2)),
            }],
            constraints: vec![TuneConstraint::new(TuneExpr::target_prop("tma"))],
        }),
    };
    (clause, 3)
}

#[test]
fn clause_values_survive_imports_and_template_expansion() {
    let src = "kernel first() { map i in 0..8 {} tune { ? } epilogue { ? } }
        kernel k<T: dtype>(out y: T) {
            epilogue { ? } tune { ? } map i in 0..8 { y[i] = 1.0; }
        }
        export k<f32> as second;";
    assert!(parse_module_unresolved(src, None).is_err());
    let dir = std::env::temp_dir().join(format!("laminar_clauses_{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let root = dir.join("root.lam");
    fs::write(&root, "mod child;").unwrap();
    fs::write(dir.join("child.lam"), src).unwrap();
    let requests = RefCell::new(Vec::new());
    let result = parse_module_with_imports_unresolved_with_frontend(
        &root,
        frontend(&|tokens, request| {
            requests.borrow_mut().push(request);
            Ok(injected(tokens, request))
        }),
    );
    fs::remove_dir_all(dir).unwrap();

    let expected = src
        .replace("epilogue { ? }", "epilogue { bias_add(); gelu(); }")
        .replace(
            "tune { ? }",
            "tune { stages in [1, 2] default 2; where target.tma; }",
        );
    let reference = parse_module_unresolved(&expected, None).unwrap();
    assert_eq!(result.unwrap().kernels, reference.kernels);
    assert_eq!(
        requests.into_inner(),
        [
            Request::Tune,
            Request::Epilogue,
            Request::Epilogue,
            Request::Tune
        ]
    );
}

#[test]
fn invalid_clause_replies_cannot_skip_members_or_consume_eof() {
    let ep = Clause::Epilogue(vec![]);
    let tune = Clause::Tune(TuneSpace::default());
    for (member, value, width) in [
        ("epilogue {}", ep.clone(), 0),
        ("epilogue {}", ep.clone(), 1),
        ("epilogue {}", tune.clone(), 2),
        ("tune {}", ep, 2),
        ("tune {}", tune.clone(), 4),
        ("tune {}", tune.clone(), usize::MAX),
        ("tune ? {}", tune.clone(), 3),
        ("tune { {} }", tune.clone(), 4),
        ("tune {} epilogue {}", tune, 5),
    ] {
        let source = format!("kernel k {{ {member} }}");
        let err = parse(&source, &|_, _| Ok((value.clone(), width))).unwrap_err();
        assert!(err.message.contains("kernel clause"), "{source}: {err}");
    }
}

#[test]
fn duplicate_and_callback_errors_follow_source_order() {
    for keyword in ["epilogue", "tune"] {
        let source = format!("kernel k {{ {keyword} {{ ? }}\n {keyword} {{ ? }} broken }}");
        let reference = source.replace('?', "");
        assert_eq!(
            parse(&source, &|tokens, request| Ok(injected(tokens, request))).unwrap_err(),
            parse_module_unresolved(&reference, None).unwrap_err()
        );
        // The second body is parsed before checking for a duplicate clause.
        let source = format!("kernel k {{ {keyword} {{}}\n {keyword} {{}} }}");
        let err = parse(&source, &|tokens, request| {
            if tokens[0].span.line == 2 {
                return Err(ParseError::new(tokens[0].span, "second clause rejected"));
            }
            Ok((
                match request {
                    Request::Epilogue => Clause::Epilogue(vec![]),
                    Request::Tune => Clause::Tune(TuneSpace::default()),
                },
                2,
            ))
        })
        .unwrap_err();
        assert_eq!(err.message, "second clause rejected");
        assert_eq!(err.span.line, 2);
    }
}
