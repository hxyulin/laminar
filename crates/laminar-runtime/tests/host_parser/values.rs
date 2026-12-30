//! Saved value requests have no token or source-span payload.
use super::{PARSER, compile, stub};
use laminar_core::lang::{
    ComptimeBinOp as B, ComptimeUnaryOp as U, ComptimeValue as V, parser::ValueRequest as R,
};

#[test]
fn value_requests_reject_truncation_bad_shapes_and_trailing_data() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let eq = [
        255, 79, 5, 2, 0, 4, 3, 0, 0, 0, 102, 51, 50, 7, 3, 0, 0, 0, 102, 51, 50,
    ];
    assert_eq!(parser.run(&eq).unwrap(), [26, 0, 2, 1]);
    for end in 2..eq.len() {
        assert!(parser.run(&eq[..end]).unwrap_err().contains("411"), "{end}");
    }
    for input in [
        &[255, 79, 9, 1, 0][..],
        &[255, 79, 2, 1, 0, 2, 1, 0, 0, 0, 1],
        &[255, 79, 3, 4, 97, 0],
        &[255, 79, 3, 3, 97, 0, 2, 1, 0, 0, 0, 1],
        &[255, 79, 4, 1, 0, 3, 255, 255, 255, 255],
        &[255, 79, 4, 1, 0, 8, 0, 0, 0, 0],
        &[255, 79, 7, 1, 0, 2, 1, 0, 0, 0, 2],
        &[255, 79, 7, 1, 0, 3, 1, 0, 0, 0, 1],
        &[255, 79, 7, 1, 0, 2, 1, 0, 0, 0, 1, 0],
    ] {
        assert!(parser.run(input).unwrap_err().contains("411"), "{input:?}");
    }
    Ok(())
}

#[test]
fn invalid_value_replies_do_not_trigger_another_evaluator() -> anyhow::Result<()> {
    let name = V::Ident("f32".into());
    let neg = R::Unary(U::Neg, &V::Int(3));
    for (request, reply) in [
        (neg, &[25, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0][..]),
        (neg, &[26, 0, 1, 0]),
        (neg, &[26, 0, 1, 0, 0, 0, 0, 0, 0, 0, 256]),
        (neg, &[26, 0, 2, 1]),
        (neg, &[26, 9, 0]),
        (R::Coerce("dtype", &name), &[26, 0, 7, 102, 51, 50]),
        (R::Coerce("dtype", &name), &[26, 0, 4, 102, 49, 54]),
        (
            R::Coerce("u32", &V::Int(1)),
            &[26, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0],
        ),
        (R::Builtin("min", &[]), &[26, 6, 0]),
        (R::Builtin("max", &[]), &[26, 5, 0, 0]),
        (R::Ident(&name), &[26, 0, 7, 255]),
        (R::ShortCircuit(B::And, false), &[26, 0, 2, 2]),
        (R::Binary(B::Ne, &name, &name), &[26, 3, 0]),
    ] {
        assert!(
            stub(reply)?.evaluate_value(request).is_err(),
            "{request:?} {reply:?}"
        );
    }
    Ok(())
}
