//! Corrupt specialization requests and replies must not reach expansion.
use super::{PARSER, compile, stub};
use laminar_core::lang::{
    ComptimeBinding as Binding, ComptimeExpr as Expr, ComptimeIterable as Iter, ComptimeValue as V,
    KernelGenericParam as Param, KernelGenericParamKind as K, parser::GenericPlanRequest as R,
};

#[test]
fn specialization_validates_each_request_before_planning() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let mut range = vec![255, 80, 3, 0, 1];
    range.extend(i64::MAX.to_le_bytes());
    range.extend(i64::MAX.to_le_bytes());
    for end in 2..range.len() {
        assert!(
            parser.run(&range[..end]).unwrap_err().contains("412"),
            "{end}"
        );
    }
    assert_eq!(
        parser.run(&range).unwrap(),
        [27, 8, 255, 255, 255, 255, 255, 255, 255, 127]
    );
    range.push(0);
    for input in [
        &range[..],
        &[255, 80, 4],
        &[255, 80, 0, 0, 0, 0, 0, 2],
        &[255, 80, 1, 0, 3],
        &[255, 80, 1, 3, 1, 1, 0, 0, 0],
        &[255, 80, 1, 5, 2, 2],
        &[255, 80, 1, 6, 8],
        &[255, 80, 2, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0],
        &[255, 80, 2, 1, 2, 2, 0, 0, 0, 255, 255, 255, 255],
        &[255, 80, 2, 1, 2, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0],
        &[255, 80, 2, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    ] {
        assert!(parser.run(input).unwrap_err().contains("412"), "{input:?}");
    }
    Ok(())
}

#[test]
fn invalid_decisions_do_not_bind_or_iterate() -> anyhow::Result<()> {
    let params = [Param {
        name: "n".into(),
        kind: K::ComptimeU32,
        default: None,
    }];
    let tuple = Binding::Tuple(vec!["x".into(), "y".into()]);
    let rows = Iter::TupleList(vec![vec![Expr::Int(0), Expr::Int(1)], vec![Expr::Int(2)]]);
    let args = R::Arguments(&params, 1);
    let iter = R::Iterable(&tuple, &rows);
    let range = R::Range {
        start: -1,
        end: 0,
        inclusive: true,
        function: false,
    };
    for (request, reply) in [
        (args, &[26, 0, 1][..]),
        (args, &[27, 0]),
        (args, &[27, 0, 2]),
        (args, &[27, 0, 3]),
        (args, &[27, 1]),
        (R::Arguments(&params, 0), &[27, 0, 1]),
        (R::Coerce(&K::Dtype, &V::Bool(false)), &[27, 2, 4]),
        (R::Coerce(&K::ComptimeStr, &V::Str(String::new())), &[27, 4]),
        (iter, &[27, 7, 0]),
        (iter, &[27, 7, 2]),
        (iter, &[27, 7, u32::MAX]),
        (iter, &[27, 6]),
        (range, &[27, 9]),
        (range, &[27, 8]),
        (
            range,
            &[
                27, 8, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 256,
            ],
        ),
        (
            range,
            &[
                27, 8, 255, 255, 255, 255, 255, 255, 255, 255, 1, 0, 0, 0, 0, 0, 0, 0,
            ],
        ),
        (
            range,
            &[
                27, 8, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255,
            ],
        ),
    ] {
        assert!(
            stub(reply)?.plan_generic(request).is_err(),
            "{request:?} {reply:?}"
        );
    }
    Ok(())
}
