//! The host can supply storage for a map or block only after proving
//! every access is in bounds and each output has exactly one writer.

use std::collections::BTreeSet;

use crate::{
    dsl::{
        KernelBody, ScalarBinaryOp as B, ScalarBound, ScalarDomain, ScalarExpr as E, ScalarIndex,
        ScalarKernelSpec, ScalarStmt, ScalarUnaryOp as U,
    },
    lang::{
        ParseError, Span, cursor::TokenCursor, format_lam, lexer::TokenKind as K, parse_lam_single,
        v2::slice_source_inclusive_brace,
    },
};

use super::{scalar::MAX_COMPLEXITY, value};

#[path = "guarded_block.rs"]
mod guarded_block;

/// The proof used to validate the kernel also determines its launch ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BlockKind {
    Flat,
    Matrix,
    Transpose,
    Matmul,
}

#[derive(Debug)]
pub(super) struct BufferMap {
    pub name: String,
    pub span: Span,
    /// Number of by-value f32 arguments before the final u32 extent.
    pub scalar_count: usize,
    /// Position of the exclusive state argument among the declared buffers.
    pub state_index: Option<usize>,
    /// Includes the writable buffer, but excludes the additional staged result.
    pub buffer_count: usize,
    pub spec: ScalarKernelSpec,
    pub block: Option<Box<crate::dsl::BlockKernel>>,
    pub kind: BlockKind,
    pub canonical: String,
}

struct Signature {
    // Preserve declaration order, including the old value of a state buffer.
    inputs: Vec<String>,
    state_index: Option<usize>,
    output: String,
    scalars: Vec<String>,
    length: String,
    columns: Option<String>,
    inner: Option<String>,
}

fn parameter(
    cur: &mut TokenCursor<'_>,
    role: &str,
    previous: &mut BTreeSet<String>,
) -> Result<String, ParseError> {
    cur.expect_keyword(role)?;
    let (name, site) = cur.expect_ident("buffer map parameter")?;
    if !previous.insert(name.clone()) {
        return Err(ParseError::new(
            site,
            format!("duplicate buffer map parameter `{name}`"),
        ));
    }
    cur.expect(&K::Colon)?;
    Ok(name)
}

fn signature(cur: &mut TokenCursor<'_>) -> Result<Signature, ParseError> {
    let mut names = BTreeSet::new();
    cur.expect(&K::LParen)?;
    let mut inputs = Vec::new();
    let mut state_index = None;
    while cur.at_ident("act") || cur.at_ident("state") {
        let role = if cur.at_ident("state") {
            if state_index.is_some() {
                return Err(ParseError::new(
                    cur.peek().span,
                    "a buffer map may update only one state tensor",
                ));
            }
            state_index = Some(inputs.len());
            "state"
        } else {
            "act"
        };
        inputs.push(parameter(cur, role, &mut names)?);
        cur.expect_keyword("f32")?;
        cur.expect(&K::Comma)?;
    }
    let output = if let Some(slot) = state_index {
        inputs[slot].clone()
    } else {
        if !(1..=2).contains(&inputs.len()) {
            return Err(ParseError::new(
                cur.peek().span,
                "a write-only buffer kernel requires one act input or two for matmul",
            ));
        }
        let name = parameter(cur, "out", &mut names)?;
        cur.expect_keyword("f32")?;
        cur.expect(&K::Comma)?;
        name
    };
    let mut scalars = Vec::new();
    let length = loop {
        let name = parameter(cur, "param", &mut names)?;
        if state_index.is_none() || !cur.at_ident("f32") {
            cur.expect_keyword("u32")?;
            break name;
        }
        cur.bump();
        cur.expect(&K::Comma)?;
        scalars.push(name);
    };
    let mut extra_extent = || -> Result<Option<String>, ParseError> {
        if cur.at(&K::Comma) && matches!(&cur.peek_next().kind, K::Ident(name) if name == "param") {
            cur.bump();
            let column = parameter(cur, "param", &mut names)?;
            cur.expect_keyword("u32")?;
            Ok(Some(column))
        } else {
            Ok(None)
        }
    };
    let columns = extra_extent()?;
    let inner = extra_extent()?;
    if inner.is_some() != (state_index.is_none() && inputs.len() == 2) {
        return Err(ParseError::new(
            cur.peek().span,
            "matmul requires two act inputs, one output and three u32 extents",
        ));
    }
    if cur.at(&K::Comma) {
        cur.bump();
    }
    cur.expect(&K::RParen)?;
    Ok(Signature {
        inputs,
        state_index,
        output,
        scalars,
        length,
        columns,
        inner,
    })
}

fn store_end(cur: &mut TokenCursor<'_>) -> Result<Span, ParseError> {
    let first = *cur.pos;
    while !cur.at(&K::Semi) {
        if matches!(cur.peek().kind, K::LBrace | K::RBrace | K::Eof) {
            return Err(ParseError::new(
                cur.peek().span,
                "expected one buffer store ending in `;`",
            ));
        }
        if *cur.pos - first >= MAX_COMPLEXITY {
            return Err(ParseError::new(
                cur.peek().span,
                "buffer map store is too complex",
            ));
        }
        cur.bump();
    }
    cur.bump();
    if !cur.at(&K::RBrace) {
        return Err(ParseError::new(
            cur.peek().span,
            "a buffer map requires exactly one store",
        ));
    }
    cur.bump();
    if !cur.at(&K::RBrace) {
        return Err(ParseError::new(
            cur.peek().span,
            "a host buffer map cannot have schedules, metadata or additional statements",
        ));
    }
    Ok(cur.bump().span)
}

// Both adapters parse a slice of the enclosing host program.
fn in_source(mut err: ParseError, start: Span) -> ParseError {
    if err.span.line == 1 {
        err.span.col += start.col - 1;
    }
    err.span.line += start.line - 1;
    err
}

pub(super) fn parse(cur: &mut TokenCursor<'_>, source: &str) -> Result<BufferMap, ParseError> {
    let start = cur.expect_keyword("kernel")?;
    let (name, span) = cur.expect_ident("kernel name")?;

    // Check the surface form too. Default-valued modifiers and empty schedule
    // or metadata blocks may be erased by the legacy parser.
    let sig = signature(cur)?;
    let output = &sig.output;
    cur.expect(&K::LBrace)?;
    if cur.at_ident("grid") {
        return guarded_block::parse(cur, source, start, name, span, &sig);
    }
    if sig.columns.is_some() {
        return Err(ParseError::new(
            cur.peek().span,
            "matrix extents require a two-dimensional block grid",
        ));
    }
    if cur.at_ident("block") {
        return Err(ParseError::new(
            cur.peek().span,
            "a host block requires an explicit grid before the block",
        ));
    }
    cur.expect_keyword("map")?;
    let (index, site) = cur.expect_ident("map index")?;
    if sig.inputs.contains(&index)
        || &index == output
        || index == sig.length
        || sig.scalars.contains(&index)
    {
        return Err(ParseError::new(
            site,
            "buffer map parameters and index must have distinct names",
        ));
    }
    cur.expect_keyword("in")?;
    cur.expect(&K::Int(0))?;
    cur.expect(&K::Dot)?;
    cur.expect(&K::Dot)?;
    cur.expect_keyword(&sig.length)?;
    cur.expect(&K::LBrace)?;
    let store = cur.peek().span;
    let end = store_end(cur)?;
    let src = slice_source_inclusive_brace(source, start, end)?;
    let program = parse_lam_single(&src).map_err(|err| in_source(err, start))?;
    let unsupported = || ParseError::new(site, "expected a one-dimensional scalar buffer map");
    let KernelBody::BlockKernel(block) = &program.body else {
        return Err(unsupported());
    };
    let spec = block.scalar_source().ok_or_else(unsupported)?;
    if !matches!(&spec.domain, ScalarDomain::Map { var, bound: ScalarBound::Param(n) } if var == &index && n == &sig.length)
    {
        return Err(unsupported());
    }
    let [
        ScalarStmt::Store {
            buf,
            index: dst,
            value,
        },
    ] = spec.stmts.as_slice()
    else {
        return Err(ParseError::new(
            store,
            "a buffer map requires exactly one store",
        ));
    };
    if buf != output || !current(dst, &index) {
        return Err(ParseError::new(
            store,
            format!("expected a store to `{output}[{index}]`"),
        ));
    }
    let mut result = value.clone();
    let reads_state = normalize(&mut result, &sig, &index, store)?;
    if sig.state_index.is_some() && !reads_state {
        return Err(ParseError::new(
            store,
            format!("state update must read `{output}[{index}]`"),
        ));
    }
    // The legacy printer always writes the default occupancy attribute.
    // Host declarations have no attributes, even after a round trip.
    let formatted = format_lam(&program);
    let canonical = match formatted.split_once('\n') {
        Some((attr, body)) if attr.starts_with("#[occupancy(") => body,
        _ => &formatted,
    };
    Ok(BufferMap {
        name,
        span,
        scalar_count: sig.scalars.len(),
        state_index: sig.state_index,
        buffer_count: sig.inputs.len() + usize::from(sig.state_index.is_none()),
        spec: value::lower(result, sig.inputs.len(), sig.scalars.len()),
        block: None,
        kind: BlockKind::Flat,
        canonical: canonical.trim_end().to_owned(),
    })
}

fn current(access: &ScalarIndex, index: &str) -> bool {
    matches!(access, ScalarIndex::Idx1(i) if matches!(i.as_ref(), E::Var(v) if v == index))
}

// Rewrite to the host ABI and report whether this subtree reads the old value.
// Visit every operand even after seeing a load so no access escapes validation.
fn normalize(expr: &mut E, sig: &Signature, var: &str, site: Span) -> Result<bool, ParseError> {
    let check = |e: &mut E| normalize(e, sig, var, site);
    match expr {
        E::Float(v) if v.abs() <= f64::from(f32::MAX) => Ok(false),
        E::Var(name) => {
            let Some(i) = sig.scalars.iter().position(|param| param == name) else {
                return Err(ParseError::new(
                    site,
                    format!("expected an f32 parameter, found `{name}`"),
                ));
            };
            *name = format!("capture{i}");
            Ok(false)
        }
        E::Load { buf, index } => {
            let Some(slot) = sig.inputs.iter().position(|input| input == buf) else {
                return Err(ParseError::new(
                    site,
                    format!("expected an act or state input, found `{buf}`"),
                ));
            };
            if !current(index, var) {
                return Err(ParseError::new(
                    site,
                    format!("buffer maps may only read `{buf}[{var}]` from `{buf}`"),
                ));
            }
            *buf = value::input_name(slot);
            *index = value::current_index();
            Ok(sig.state_index == Some(slot))
        }
        E::Unary {
            op: U::Neg | U::Silu | U::Rsqrt,
            expr,
        } => check(expr),
        E::Binary {
            op: op @ (B::Add | B::Mul | B::Div | B::Max),
            lhs,
            rhs,
        } => {
            // The legacy formatter omits parentheses on equal-precedence
            // right operands of + and *. Do not silently reassociate floats.
            if matches!(op, B::Add | B::Mul)
                && matches!(rhs.as_ref(), E::Binary { op: child, .. } if child.precedence() == op.precedence())
            {
                return Err(ParseError::new(
                    site,
                    "cannot preserve this right-hand grouping when formatting a buffer map",
                ));
            }
            Ok(check(lhs)? | check(rhs)?)
        }
        E::Clamp { x, lo, hi } => Ok(check(x)? | check(lo)? | check(hi)?),
        _ => Err(ParseError::new(
            site,
            "expected a same-index input load, finite f32 literal, +, *, /, unary minus, max, silu, rsqrt or clamp in a buffer map",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::lexer::tokenize;

    const RECTIFY: &str = "kernel rectify_into(act x: f32, out y: f32, param n: u32) {
    map i in 0..n {
        y[i] = max(x[i], 0.0);
    }
}";

    const UPDATE: &str = "kernel add_bias_inplace(state x: f32, param bias: f32, param n: u32) {
    map i in 0..n {
        x[i] = x[i] + bias;
    }
}";

    fn buffer(source: &str) -> Result<BufferMap, ParseError> {
        let tokens = tokenize(source)?;
        let mut pos = 0;
        let mut cur = TokenCursor::new(&tokens, &mut pos);
        let map = parse(&mut cur, source)?;
        cur.expect(&K::Eof)?;
        Ok(map)
    }

    #[test]
    fn canonical_buffer_map_uses_host_abi() {
        let map = buffer(RECTIFY).unwrap();
        assert_eq!(map.name, "rectify_into");
        assert_eq!(map.buffer_count, 2);
        assert_eq!(map.state_index, None);
        assert_eq!(map.scalar_count, 0);
        let roundtrip = buffer(&map.canonical).unwrap();
        assert_eq!(map.canonical, roundtrip.canonical);
        let renamed = buffer(
            "kernel renamed(act src: f32, out dst: f32, param len: u32) {
            map j in 0..len { dst[j] = max(src[j], 0.0); }
        }",
        )
        .unwrap();
        let expected = value::lower(
            E::Binary {
                op: B::Max,
                lhs: Box::new(E::Load {
                    buf: "input".into(),
                    index: value::current_index(),
                }),
                rhs: Box::new(E::Float(0.0)),
            },
            1,
            0,
        );
        assert_eq!(map.spec, expected);
        assert_eq!(roundtrip.spec, expected);
        assert_eq!(renamed.spec, expected);
    }

    #[test]
    fn state_uses_old_input_and_staged_output() -> Result<(), ParseError> {
        let map = buffer(UPDATE)?;
        assert_eq!(map.buffer_count, 1);
        assert_eq!(map.state_index, Some(0));
        assert_eq!(map.scalar_count, 1);
        let expected = value::lower(
            E::Binary {
                op: B::Add,
                lhs: Box::new(E::Load {
                    buf: "input".into(),
                    index: value::current_index(),
                }),
                rhs: Box::new(E::Var("capture0".into())),
            },
            1,
            1,
        );
        assert_eq!(map.spec, expected);
        let roundtrip = buffer(&map.canonical)?;
        assert_eq!(map.canonical, roundtrip.canonical);
        assert_eq!(roundtrip.scalar_count, 1);
        assert_eq!(roundtrip.spec, expected);
        let doubled = buffer(
            "kernel twice(state z: f32, param size: u32) {
            map j in 0..size { z[j] = z[j] + z[j]; }
        }",
        )?;
        assert_eq!(doubled.scalar_count, 0);
        let affine = buffer(
            "kernel affine(state z: f32, param a: f32, param b: f32, param size: u32) {
            map j in 0..size { z[j] = b + a * z[j]; }
        }",
        )?;
        assert_eq!(affine.scalar_count, 2);
        let [
            ScalarStmt::Store {
                value: E::Binary { lhs, rhs, .. },
                ..
            },
        ] = affine.spec.stmts.as_slice()
        else {
            panic!("expected a single affine update");
        };
        assert_eq!(lhs.as_ref(), &E::Var("capture1".into()));
        assert!(
            matches!(rhs.as_ref(), E::Binary { lhs, .. } if lhs.as_ref() == &E::Var("capture0".into()))
        );
        Ok(())
    }

    #[test]
    fn state_can_occupy_any_slot_before_scalar_parameters() -> Result<(), ParseError> {
        use crate::dsl::TileParam;
        let load = |name: &str| {
            Box::new(E::Load {
                buf: name.to_owned(),
                index: value::current_index(),
            })
        };
        for (slot, params, expected) in [
            (
                0,
                "state s: f32, act a: f32, act b: f32",
                ["input2", "input", "second"],
            ),
            (
                1,
                "act a: f32, state s: f32, act b: f32",
                ["input2", "second", "input"],
            ),
            (
                2,
                "act a: f32, act b: f32, state s: f32",
                ["second", "input2", "input"],
            ),
        ] {
            let src = format!(
                "kernel update({params}, param n: u32) {{
                map i in 0..n {{ s[i] = clamp(b[i], s[i], a[i]); }}
            }}"
            );
            let map = buffer(&src)?;
            assert_eq!(map.state_index, Some(slot));
            assert_eq!(map.scalar_count, 0);
            assert_eq!(map.buffer_count, 3);
            let names: Vec<_> = map.spec.params.iter().map(TileParam::name).collect();
            assert_eq!(names, ["input", "second", "input2", "output", "n"]);
            assert_eq!(
                map.spec,
                value::lower(
                    E::Clamp {
                        x: load(expected[0]),
                        lo: load(expected[1]),
                        hi: load(expected[2]),
                    },
                    3,
                    0
                )
            );
            let roundtrip = buffer(&map.canonical)?;
            assert_eq!(roundtrip.spec, map.spec);
            assert_eq!(roundtrip.state_index, Some(slot));
        }
        Ok(())
    }

    #[test]
    fn state_beyond_the_first_32_buffers_keeps_its_identity() -> Result<(), ParseError> {
        let inputs = (0..32)
            .map(|i| format!("act x{i}: f32"))
            .collect::<Vec<_>>()
            .join(", ");
        let src = format!(
            "kernel wide({inputs}, state z: f32, param n: u32) {{
            map i in 0..n {{ z[i] = x31[i] + z[i]; }}
        }}"
        );
        let map = buffer(&src)?;
        assert_eq!(map.buffer_count, 33);
        assert_eq!(map.state_index, Some(32));
        assert_eq!(map.spec.params[32].name(), "input32");
        assert_eq!(map.spec.params[33].name(), "output");
        assert!(buffer(&src.replace("+ z[i]", "+ x0[i]")).is_err());
        Ok(())
    }

    #[test]
    fn every_access_must_match_its_role_and_index() {
        let valid =
            "kernel update(act a: f32, state dst: f32, act b: f32, param bias: f32, param n: u32) {
            map i in 0..n { dst[i] = dst[i] + max(a[i], b[i] + bias); }
        }";
        buffer(valid).unwrap();
        for (from, to) in [
            ("state dst", "act dst"),
            ("act b", "state b"),
            ("act a", "weight a"),
            ("act b", "out b"),
            ("act b", "act dst"),
            ("act b", "act i"),
            ("act b", "act bias"),
            ("act b: f32, param bias", "param bias: f32, act b"),
            ("dst[i] =", "a[i] ="),
            ("dst[i] +", "a[i] +"),
            ("a[i]", "a[i+1]"),
            ("b[i]", "b[0]"),
            ("b[i]", "bias[i]"),
            ("b[i]", "unknown[i]"),
            ("b[i]", "dst[0]"),
        ] {
            let src = valid.replace(from, to);
            assert!(buffer(&src).is_err(), "unexpectedly accepted {src}");
        }
    }

    #[test]
    fn rejects_state_without_a_proven_same_element_update() {
        for (from, to) in [
            ("state x", "out x"),
            ("state x", "state mut x"),
            ("state x", "state src: f32, state x"),
            ("param bias", "state bias"),
            ("param bias", "param x"),
            ("param bias", "param i"),
            ("param n", "param bias"),
            ("bias: f32", "bias: u32"),
            ("n: u32", "n: f32"),
            ("x[i] =", "x[0] ="),
            ("x[i] + bias", "bias"),
            ("x[i] + bias", "x[i + 1]"),
            ("x[i] + bias", "x[i] + x[i + 1]"),
            ("x[i] + bias", "clamp(x[i], 0.0, x[0])"),
            ("x[i] + bias", "x[i] + n"),
            ("x[i] + bias", "x[i] + i"),
            ("x[i] + bias", "x[i] + bias[i]"),
            ("x[i] + bias", "x[i] + y[i]"),
            (";", "; x[i] = x[i];"),
        ] {
            let source = UPDATE.replace(from, to);
            assert!(buffer(&source).is_err(), "unexpectedly accepted {source}");
        }
    }

    #[test]
    fn rejects_unproven_layouts_domains_and_accesses() {
        for (from, to) in [
            ("act x", "weight x"),
            ("act x", "act mut x"),
            ("out y", "out x"),
            ("x: f32", "x: bf16"),
            ("y: f32", "y: f32[n]"),
            ("n: u32", "n: i32"),
            ("n: u32", "n: u32, param extra: u32"),
            ("map i", "map x"),
            ("0..n", "0..32"),
            ("0..n", "1..n"),
            ("y[i]", "y[0]"),
            ("x[i]", "x[i+1]"),
            ("x[i]", "y[i]"),
            ("x[i]", "n"),
            ("x[i]", "exp(x[i])"),
            ("x[i]", "x[i] * (x[i] / 2.0)"),
            (";", "; y[i] = 0.0;"),
            ("\n}", "\n    schedule {}\n}"),
            ("map i", "epilogue {} map i"),
        ] {
            let source = RECTIFY.replace(from, to);
            assert!(buffer(&source).is_err(), "unexpectedly accepted {source}");
        }
    }

    #[test]
    fn preserves_module_offsets_and_leaves_the_next_declaration() {
        let source = format!("\n  {RECTIFY}\nfn main()");
        let tokens = tokenize(&source).unwrap();
        let mut pos = 0;
        let mut cur = TokenCursor::new(&tokens, &mut pos);
        let map = parse(&mut cur, &source).unwrap();
        assert_eq!(map.span, Span { line: 2, col: 10 });
        assert!(cur.at_ident("fn"));
        let error = buffer(&format!("\n\n  {}", RECTIFY.replace("0.0", "+"))).unwrap_err();
        assert_eq!(error.span.line, 5);
    }
}
