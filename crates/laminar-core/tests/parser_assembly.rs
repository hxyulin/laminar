//! Template assembly must check every plan before it changes a kernel.
use std::cell::RefCell;

use laminar_core::lang::{
    LamModule, ParseError, Span,
    lexer::tokenize,
    parser::{
        AssemblyDecision as D, AssemblyPlanner, AssemblyRequest as R, CodecMember, CodecParam,
        CodecPath, CodecPathForm, Frontend, TemplateParams, TemplatePlan, parse_module_unresolved,
        parse_module_unresolved_with_frontend,
    },
};

const SOURCE: &str = r"codec Packed {
    storage: f32,
    group_size: 4,
    elems_per_word: 2,
    companions: (weight scale: f32,),
    fn read(w: &global<f32>, scale: &global<f32>, i: u32) -> f32 { w[i] * scale[i] }
}
kernel unpack<W: Codec>(weight w: W, out y: f32) {
    block {
        let i = tid_x();
        lane_if i < 32u { y[i] = W::read(w, i) + f32(W::group_size); }
    }
    schedule { threads: 32; }
}
export unpack<Packed> as unpack_packed;";

fn parse(planner: &AssemblyPlanner<'_>) -> Result<LamModule, ParseError> {
    let frontend = Frontend {
        assembly_planner: Some(planner),
        ..Frontend::new(&tokenize)
    };
    parse_module_unresolved_with_frontend(SOURCE, None, frontend)
}

// Positions follow the source above. The body slice starts at its brace.
fn plan(request: &R<'_>) -> D {
    match request {
        R::Template(..) => D::Template(TemplatePlan {
            attributes: Vec::new(),
            keyword: 0,
            params: TemplateParams::List { open: 7, close: 17 },
        }),
        R::Params(tokens, _) => D::Params(vec![
            CodecParam {
                tokens: 0..4,
                codec: Some((2, 0)),
            },
            CodecParam {
                tokens: 5..tokens.len(),
                codec: None,
            },
        ]),
        R::Paths { tokens, .. } => {
            let mut found: Vec<_> = (0..tokens.len().saturating_sub(3))
                .filter(|&at| {
                    let name = |i: usize| format!("{:?}", tokens[i].kind);
                    name(at).contains("\"W\"") && name(at + 1) == "Colon"
                })
                .collect();
            let constant = found.pop().unwrap();
            let call = found.pop().unwrap();
            D::Paths(vec![
                CodecPath {
                    at: call,
                    codec: 0,
                    form: CodecPathForm::Call {
                        close: call + 8,
                        args: vec![call + 5..call + 6, call + 7..call + 8],
                        companions: true,
                    },
                },
                CodecPath {
                    at: constant,
                    codec: 0,
                    form: CodecPathForm::Constant,
                },
            ])
        }
        R::Member("group_size") => D::Member(Some(CodecMember::GroupSize)),
        R::Member(name) => panic!("unexpected member {name}"),
    }
}

#[test]
fn a_selected_planner_controls_companions_and_constants() {
    let expected = parse_module_unresolved(SOURCE, None).unwrap();
    assert_eq!(parse(&|request| Ok(plan(&request))).unwrap(), expected);
    let swapped = parse(&|request| {
        Ok(match request {
            R::Member("group_size") => D::Member(Some(CodecMember::ElemsPerWord)),
            _ => plan(&request),
        })
    })
    .unwrap();
    assert!(expected.kernels[0].to_lam().contains("f32(4u)"));
    assert!(swapped.kernels[0].to_lam().contains("f32(2u)"));
}

#[test]
fn slices_without_codec_paths_send_no_path_request() {
    let count = RefCell::new(0);
    parse(&|request| {
        if matches!(request, R::Paths { .. }) {
            *count.borrow_mut() += 1;
        }
        Ok(plan(&request))
    })
    .unwrap();
    // Only the kernel body contains paths. Its call arguments do not.
    assert_eq!(count.into_inner(), 1);
}

#[test]
fn malformed_plans_and_callback_errors_are_terminal() {
    let expected = ParseError::new(Span { line: 9, col: 5 }, "planner rejected input");
    assert_eq!(parse(&|_| Err(expected.clone())).unwrap_err(), expected);
    let requests: [fn(&R<'_>) -> bool; 4] = [
        |r| matches!(r, R::Template(..)),
        |r| matches!(r, R::Params(..)),
        |r| matches!(r, R::Paths { .. }),
        |r| matches!(r, R::Member(_)),
    ];
    let at = |at| {
        D::Paths(vec![CodecPath {
            at,
            codec: 0,
            form: CodecPathForm::Constant,
        }])
    };
    let whole = |codec| {
        D::Params(vec![CodecParam {
            tokens: 0..8,
            codec,
        }])
    };
    let bad: [&[D]; 4] = [
        &[D::NotTemplate(usize::MAX), D::Member(None)],
        &[D::Params(vec![]), whole(Some((2, 1))), whole(Some((0, 0)))],
        &[at(0), at(usize::MAX - 4), D::Params(vec![])],
        &[D::NotTemplate(0)],
    ];
    for (selected, decisions) in requests.iter().zip(bad) {
        for decision in decisions {
            let error = parse(&|request| {
                Ok(if selected(&request) {
                    decision.clone()
                } else {
                    plan(&request)
                })
            })
            .unwrap_err();
            assert!(
                error.message.contains("invalid template assembly decision"),
                "{decision:?} {error}"
            );
        }
    }
}
