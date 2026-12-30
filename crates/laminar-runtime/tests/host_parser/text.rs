//! The text protocol uses untrusted byte ranges and length-prefixed values.
use super::{PARSER, compile, stub};
use laminar_core::lang::{ComptimeValue as V, parser::TextRequest as R};

#[test]
fn text_requests_reject_invalid_shapes() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let mut input = vec![255, 81, 1, 1, 8, 0, 0, 0];
    input.extend(i64::MIN.to_le_bytes());
    for end in 2..input.len() {
        assert!(
            parser.run(&input[..end]).unwrap_err().contains("413"),
            "{end}"
        );
    }
    input.push(0);
    for bad in [
        &input[..],
        &[255, 81, 4],
        &[255, 81, 1, 8, 0, 0, 0, 0],
        &[255, 81, 1, 1, 1, 0, 0, 0, 4],
        &[255, 81, 1, 2, 1, 0, 0, 0, 2],
        &[255, 81, 1, 3, 255, 255, 255, 255],
        &[255, 81, 2],
        &[255, 81, 2, 2, 1, 0, 0, 0, 0],
        &[255, 81, 2, 3, 1, 0, 0, 0, 120, 3],
        &[255, 81, 3, 3, 1, 0, 0, 0, 120, 0],
    ] {
        assert!(parser.run(bad).unwrap_err().contains("413"), "{bad:?}");
    }
    Ok(())
}

#[test]
fn text_replies_reject_invalid_records_and_value_kinds() -> anyhow::Result<()> {
    let scan = R::Scan("π{x}}");
    for (request, reply) in [
        (scan, &[27, 0][..]),
        (scan, &[28, 0, 2, 3]),
        (scan, &[28, 0, 5, 0, 2]),
        (scan, &[28, 0, 0, 0, 1]),
        (scan, &[28, 0, 2, 3, 7]),
        (scan, &[28, 0, 2, 4, 3]),
        (scan, &[28, 0, 0, 0, 0]),
        (scan, &[28, 0, 1, 2, 4]),
        (scan, &[28, 0, 3, 2, 3]),
        (scan, &[28, 0, 4, 2, 4]),
        (scan, &[28, 0, 3, 4, 5]),
        (scan, &[28, 0, 4, 2, 6]),
        (R::Alias(&V::Bool(false)), &[28, 1, 97]),
        (R::Alias(&V::Int(5)), &[28, 2, 53]),
        (R::Alias(&V::Str("demo".into())), &[28, 3]),
        (R::Name("demo", &[]), &[28, 3]),
        (R::Name("demo", &[]), &[28, 1, 256]),
        (R::Render(&V::Int(0)), &[28, 1, 255]),
        (R::Render(&V::Int(0)), &[28, 2, 48]),
    ] {
        assert!(stub(reply)?.plan_text(request).is_err(), "{reply:?}");
    }
    Ok(())
}
