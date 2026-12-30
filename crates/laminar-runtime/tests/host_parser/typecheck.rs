//! Validate the wire format independently of end-to-end type checking.

use super::{PARSER, compile, stub};
use laminar_core::{
    dsl::{KernelBody, KernelProgram, QuantEncoding},
    lang::{
        GraphDef, TensorType,
        parser::{
            CheckDecision as D, CheckRequest as R, GraphIssue, GraphTypes, KernelIssue, MatchSite,
            OperatorRule, TypeMismatch, TypeSite, parse_module_unresolved,
        },
        typecheck_graph,
    },
};

const SOURCE: &str = r"
kernel twice<N: dim = 4>(act x: f32[N], out y: f32[N], param n: u32) {
    schedule { threads: 32 }
    grid (n, 1, 1);
    intrinsic cpu { body r#; #; }
}
graph g<N: dim = 4>(x: Tensor<[N], f32>) -> Tensor<[N], f32> {
    let y = twice(x);
    return y;
}";

fn definitions() -> anyhow::Result<(KernelProgram, GraphDef)> {
    let source = SOURCE.replace("r#; #", "r#\";\"#");
    let mut module = parse_module_unresolved(&source, None)?;
    Ok((module.kernels.remove(0), module.graphs.remove(0)))
}

fn failed(values: Vec<Vec<TensorType>>, issue: GraphIssue) -> D {
    let issue = Some(issue);
    D::Graph(GraphTypes { values, issue })
}

#[test]
fn kernel_results_without_dimensions_are_empty_operands() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let (mut kernel, graph) = definitions()?;
    let KernelBody::Custom(op) = &mut kernel.body else {
        panic!("expected an intrinsic kernel, found {:?}", kernel.body);
    };
    // The module checks reject this kernel before any graph can call it.
    op.args[1].shape = Some(Vec::new());
    for op in ["rms_norm", "gdn_recurrent"] {
        let mut graph = graph.clone();
        let mut stmt = graph.stmts[0].clone();
        op.clone_into(&mut stmt.op);
        stmt.args = vec!["y".to_owned(), "x".to_owned()];
        "z".clone_into(&mut stmt.bindings[0].0);
        graph.stmts.push(stmt);
        let empty = TensorType::new(Vec::new(), QuantEncoding::F32);
        assert_eq!(
            parser.check_types(R::Graph(&graph, &[kernel.kernel_abi(), None]))?,
            failed(vec![vec![empty]], GraphIssue::Rule(1, OperatorRule::Empty))
        );
        let error = typecheck_graph(&graph, std::slice::from_ref(&kernel)).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("graph `g` stmt #1 (`{op}`): empty x shape")
        );
        assert!(parser.check_types(R::Graph(&graph, &[None])).is_err());
    }
    Ok(())
}

#[test]
fn malformed_requests_fail_in_the_parser() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let run = |op: u8, words: &[u32]| {
        let mut input = vec![255, 84, op];
        input.extend(words.iter().flat_map(|word| word.to_le_bytes()));
        parser.run(&input).map_err(anyhow::Error::msg)
    };
    // One constant dimension, no inputs, outputs, statements or results.
    let graph = [0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0];
    // No dimensions, buffers, scalars or grid.
    let kernel = [0, 0, 0, 0, 0, 0];
    assert_eq!(run(0, &graph)?, [31, 0, 0, 0, 0, 0, 0]);
    assert_eq!(run(1, &kernel)?, [31, 1, 0, 0, 0, 0, 0]);
    assert!(run(2, &kernel).is_err());
    for (op, words) in [(0, &graph[..]), (1, &kernel)] {
        for len in 0..words.len() {
            assert!(run(op, &words[..len]).is_err(), "{op} {len}");
        }
        assert!(run(op, &[words, &[0]].concat()).is_err());
    }
    for (at, word) in [(0, u32::MAX), (3, 0), (4, 2), (4, 7), (9, 1)] {
        let mut words = graph;
        words[at] = word;
        assert!(run(0, &words).is_err(), "{at} {word}");
    }
    assert!(parser.run(&[255, 84, 1, 0]).is_err());
    Ok(())
}

#[test]
fn malformed_replies_are_rejected() -> anyhow::Result<()> {
    let (kernel, graph) = definitions()?;
    let KernelBody::Custom(op) = &kernel.body else {
        panic!("expected an intrinsic kernel, found {:?}", kernel.body);
    };
    let abis = [kernel.kernel_abi()];
    let graph = R::Graph(&graph, &abis);
    let types = |shape: usize| {
        let dims = (0..shape).map(|_| laminar_core::lang::DimExpr::sym("N"));
        vec![vec![TensorType::new(dims.collect(), QuantEncoding::F32)]]
    };
    let checked = |shape| {
        D::Graph(GraphTypes {
            values: types(shape),
            issue: None,
        })
    };
    let none = Vec::new;
    let accepted = [
        (graph, vec![31, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1], checked(1)),
        (graph, vec![31, 0, 0, 0, 0, 0, 0, 1, 1, 0], checked(0)),
        (
            graph,
            vec![31, 0, 5, 2, 0, 3, 0],
            failed(
                none(),
                GraphIssue::Undeclared(TypeSite::Binding(0, 3), "x".into()),
            ),
        ),
        (
            graph,
            vec![31, 0, 9, 4, 0, 0, 3, 1, 1, 1, 1],
            failed(
                types(1),
                GraphIssue::Mismatch(MatchSite::Return(0), TypeMismatch::Dim(0)),
            ),
        ),
        (
            graph,
            vec![31, 0, 7, 8, 0, 0, 2],
            failed(none(), GraphIssue::Rule(0, OperatorRule::KernelDtype(2))),
        ),
        (R::Kernel(op), vec![31, 1, 0, 0, 0, 0, 0], D::Kernel(Ok(()))),
        (
            R::Kernel(op),
            vec![31, 1, 13, 0, 1, 2, 0],
            D::Kernel(Err(KernelIssue::ZeroDim(1, 2))),
        ),
    ];
    for (request, reply, decision) in accepted {
        assert_eq!(stub(&reply)?.check_types(request)?, decision, "{reply:?}");
    }
    let rejected: [(R<'_>, &[&[u32]]); 2] = [
        (
            graph,
            &[
                &[31, 0, 0, 0, 0, 0],
                &[30, 0, 0, 0, 0, 0, 0],
                &[31, 1, 0, 0, 0, 0, 0],
                &[31, 0, 0, 0, 0, 0, 1],
                &[31, 0, 1, 1, 0, 0, 0],
                &[31, 0, 4, 1, 0, 1, 0],
                &[31, 0, 4, 3, 0, 0, 0],
                &[31, 0, 5, 0, 0, 0, 99],
                &[31, 0, 7, 0, 0, 0, 1],
                &[31, 0, 7, 9, 0, 0, 0],
                &[31, 0, 9, 1, 0, 0, 1],
                &[31, 0, 9, 3, 0, 0, 0],
                &[31, 0, 9, 3, 0, 1, 1],
                &[31, 0, 13, 0, 0, 0, 0],
                &[31, 0, 18, 0, 0, 0, 0],
                &[31, 0, 0, 0, 0, 0, 0, 1],
                &[31, 0, 0, 0, 0, 0, 0, 1, 1],
                &[31, 0, 0, 0, 0, 0, 0, 1, 1, 1],
                &[31, 0, 0, 0, 0, 0, 0, 1, 16, 0],
                &[31, 0, 0, 0, 0, 0, 0, 1, 1, 1, 99],
                &[31, 0, 0, 0, 0, 0, 0, u32::MAX],
            ],
        ),
        (
            R::Kernel(op),
            &[
                &[31, 0, 0, 0, 0, 0, 0],
                &[31, 1, 0, 0, 0, 0, 0, 0],
                &[31, 1, 3, 0, 0, 1, 0],
                &[31, 1, 5, 0, 0, 0, 99],
                &[31, 1, 6, 0, 0, 0, 0],
                &[31, 1, 16, 0, 0, 1, 0],
                &[31, 1, 18, 0, 0, 0, 0],
            ],
        ),
    ];
    for (request, replies) in rejected {
        for reply in replies {
            let decision = stub(reply)?.check_types(request);
            assert!(decision.is_err(), "{reply:?} {decision:?}");
        }
    }
    Ok(())
}
