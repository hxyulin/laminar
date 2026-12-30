//! Test descriptor syntax events independently of the saved parser.
use laminar_core::lang::{
    LamModule, ParseError,
    lexer::{TokenKind as K, tokenize},
    parser::{
        DescriptorEvent::{
            self as E, Argument, Close, EndValue, Key, Kind, Open, Semi, Triple, Value,
        },
        DescriptorRequest::{self as Request, Attention, Contract, Moe, Scan, TiledGemm, Utility},
        DescriptorSyntax, Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};

fn parse(
    source: &str,
    expected: Request,
    events: &[(E, usize)],
    consumed: usize,
    partial: bool,
) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(
        source,
        None,
        Frontend {
            descriptors: Some(&|tokens, request| {
                assert_eq!(request, expected);
                assert_eq!(tokens.last().unwrap().kind, K::Eof);
                Ok(DescriptorSyntax {
                    consumed,
                    events: events.to_vec(),
                    error: partial.then(|| ParseError::new(tokens[consumed].span, "later error")),
                })
            }),
            ..Frontend::new(&tokenize)
        },
    )
}

// Every event is mandatory at exactly the indicated token. Omitting a value
// or claiming a following member must fail even when the Rust grammar accepts it.
fn check(source: &str, request: Request, events: &[(E, usize)]) {
    let end = events.last().unwrap().1 + 1;
    let reference = parse_module_unresolved(source, None).unwrap();
    let read = |events: &[(E, usize)], consumed| parse(source, request, events, consumed, false);
    assert_eq!(read(events, end).unwrap(), reference);
    for i in 0..events.len() {
        let mut changed = events.to_vec();
        changed[i].1 += 1;
        assert!(read(&changed, end).is_err(), "{request:?} shifted {i}");
        changed.remove(i);
        assert!(read(&changed, end).is_err(), "{request:?} missing {i}");
    }
    for count in [0, end - 1, end + 1, usize::MAX] {
        assert!(read(events, count).is_err(), "{request:?} consumed {count}");
    }
}

#[test]
fn terminated_descriptors_stop_after_the_semicolon() {
    for (request, member) in [
        (Attention, "attention_desc(op=gqa_attn)"),
        (Utility, "utility_desc(op=argmax)"),
        (Moe, "moe_desc(op=router_topk)"),
    ] {
        check(
            &format!("kernel k() {{ {member}; schedule {{ threads: 64 }} }}"),
            request,
            &[(Open, 0), (Key, 1), (Value, 3), (Close, 4), (Semi, 5)],
        );
    }
}

#[test]
fn expanded_contracts_leave_the_epilogue_for_its_own_grammar() {
    check(
        "kernel k<T: dtype>() {
            contract dense_gemv(m=8, k=4, weight=T) { epilogue { relu(acc) } }
        }
        export k<f32> as concrete;",
        Contract,
        &[
            (Kind, 0),
            (Open, 1),
            (Key, 2),
            (Value, 4),
            (Key, 6),
            (Value, 8),
            (Key, 10),
            (Value, 12),
            (Close, 13),
        ],
    );
}

#[test]
fn nested_values_preserve_encoding_and_shape_boundaries() {
    check(
        "kernel k() {
            tiled_gemm(m=8, n=16, k=32, tile=(8,16,32,), weight=BlockQuant<NVFP4,16,>,);
        }",
        TiledGemm,
        &[
            (Open, 0),
            (Key, 1),
            (Value, 3),
            (Key, 5),
            (Value, 7),
            (Key, 9),
            (Value, 11),
            (Key, 13),
            (Triple, 15),
            (Value, 16),
            (Value, 18),
            (Value, 20),
            (EndValue, 22),
            (Key, 24),
            (Value, 26),
            (EndValue, 32),
            (Close, 34),
        ],
    );
    check(
        "kernel k() { scan causal_conv1d(input=x,channels=n,mode=parallel(4)); }",
        Scan,
        &[
            (Kind, 0),
            (Open, 1),
            (Key, 2),
            (Value, 4),
            (Key, 6),
            (Value, 8),
            (Key, 10),
            (Value, 12),
            (Argument, 13),
            (Value, 14),
            (EndValue, 15),
            (Close, 16),
        ],
    );
}

#[test]
fn typed_errors_precede_a_missing_terminator() {
    for source in [
        "kernel k() { utility_desc(op=mystery) }",
        "kernel k() { utility_desc(out_enc=invalid) }",
        "kernel k() { utility_desc(unknown=1) }",
    ] {
        let events = [(Open, 0), (Key, 1), (Value, 3), (Close, 4)];
        let reference = parse_module_unresolved(source, None).unwrap_err();
        assert_eq!(
            parse(source, Utility, &events, 5, true).unwrap_err(),
            reference
        );
    }
}
