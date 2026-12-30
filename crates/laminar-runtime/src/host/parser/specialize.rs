//! Version 27 plans generic bindings and enumerates compile-time loops.
//! Values keep their original payloads. Expressions stay in the caller so
//! diagnostics and default arguments can use the correct source scope.

use laminar_core::lang::{
    ComptimeBinding as Binding, ComptimeIterable as Iter, ComptimeValue as V,
    KernelGenericParamKind as K,
    parser::{
        COMPTIME_FUNCTION_BATCH, GenericDecision as D, GenericPlanRequest as R,
        GenericSource as Source, MAX_COMPTIME_ITERS,
    },
};

use super::{ParseError, WordExecutable, invalid, values};

impl WordExecutable {
    /// Select argument sources, bind a parameter, or plan a compile-time loop.
    pub fn plan_generic(&self, request: R<'_>) -> Result<D, ParseError> {
        let mut input = vec![255, 80];
        match request {
            R::Arguments(params, supplied) => {
                input.push(0);
                count(&mut input, supplied)?;
                input.extend(params.iter().map(|p| u8::from(p.default.is_some())));
            }
            R::Coerce(kind, value) => {
                input.extend([1, parameter(kind), 0]);
                input[4] = values::operand(&mut input, value);
            }
            R::Iterable(binding, iter) => {
                let (tuple, width) = match binding {
                    Binding::Single(_) => (0, 1),
                    Binding::Tuple(names) => (1, names.len()),
                };
                let (domain, rows) = match iter {
                    Iter::Exclusive { .. } | Iter::Inclusive { .. } => (0, 0),
                    Iter::List(items) => (1, items.len()),
                    Iter::TupleList(rows) => (2, rows.len()),
                };
                input.extend([2, tuple, domain]);
                count(&mut input, width)?;
                count(&mut input, rows)?;
                if let Iter::TupleList(rows) = iter {
                    for row in rows {
                        count(&mut input, row.len())?;
                    }
                }
            }
            R::Range {
                start,
                end,
                inclusive,
                function,
            } => {
                input.extend([3, u8::from(function), u8::from(inclusive)]);
                input.extend(start.to_le_bytes());
                input.extend(end.to_le_bytes());
            }
        }
        decode(request, &self.run_parser(&input)?)
    }
}

fn count(input: &mut Vec<u8>, n: usize) -> Result<(), ParseError> {
    let n = u32::try_from(n).map_err(|_| invalid("generic count exceeds u32"))?;
    input.extend(n.to_le_bytes());
    Ok(())
}

fn parameter(kind: &K) -> u8 {
    match kind {
        K::Dtype => 1,
        K::Codec => 2,
        K::ComptimeU32 => 3,
        K::ComptimeI64 => 4,
        K::ComptimeBool => 5,
        K::ComptimeStr => 6,
        K::ComptimeIdent => 7,
        K::ComptimeFn(_) => 8,
    }
}

fn decode(request: R<'_>, reply: &[u32]) -> Result<D, ParseError> {
    match (request, reply) {
        (R::Arguments(params, n), [27, 0, tags @ ..])
            if n <= params.len() && tags.len() == params.len() =>
        {
            let sources = tags
                .iter()
                .enumerate()
                .map(|(i, tag)| match tag {
                    1 if i < n => Ok(Source::Supplied),
                    2 if i >= n && params[i].default.is_some() => Ok(Source::Default),
                    3 if i >= n && params[i].default.is_none() => Ok(Source::Missing),
                    _ => Err(invalid("invalid generic argument source")),
                })
                .collect::<Result<_, _>>()?;
            Ok(D::Arguments(sources))
        }
        (R::Arguments(params, n), [27, 1]) if n > params.len() => Ok(D::TooMany),
        (R::Coerce(kind, v), [27, 2, tag]) => retag(kind, v, *tag).map(D::Value),
        (R::Coerce(..), [27, 3]) => Ok(D::Incompatible),
        (R::Coerce(K::ComptimeU32, V::Int(_)), [27, 4]) => Ok(D::OutOfRange),
        (R::Iterable(binding, domain), [27, 5])
            if matches!(binding, Binding::Tuple(_)) != matches!(domain, Iter::TupleList(_)) =>
        {
            Ok(D::BindingMismatch)
        }
        (
            R::Iterable(Binding::Single(_), Iter::Exclusive { .. } | Iter::Inclusive { .. }),
            [27, 6],
        ) => Ok(D::Bounds),
        (R::Iterable(Binding::Single(_), Iter::List(rows)), [27, 7, n])
            if *n as usize == rows.len() =>
        {
            Ok(D::Rows(rows.len()))
        }
        (R::Iterable(Binding::Tuple(names), Iter::TupleList(rows)), [27, 7, n]) => {
            let n = *n as usize;
            if n > rows.len()
                || rows[..n].iter().any(|row| row.len() != names.len())
                || rows.get(n).is_some_and(|row| row.len() == names.len())
            {
                return Err(invalid("invalid tuple row boundary"));
            }
            Ok(D::Rows(n))
        }
        (
            R::Range {
                start,
                end,
                inclusive,
                function,
            },
            reply,
        ) => integers(start, end, inclusive, function, reply),
        _ => Err(invalid("invalid generic plan")),
    }
}

fn retag(kind: &K, v: &V, tag: u32) -> Result<V, ParseError> {
    Ok(match (kind, v, tag) {
        (K::ComptimeU32 | K::ComptimeI64, V::Int(_), 1)
        | (K::ComptimeBool, V::Bool(_), 2)
        | (K::ComptimeStr, V::Str(_), 3) => v.clone(),
        (K::Dtype, V::Dtype(name) | V::Ident(name), 4) => V::Dtype(name.clone()),
        (K::Codec, V::Codec(name) | V::Ident(name), 5) => V::Codec(name.clone()),
        (K::ComptimeFn(_), V::FnRef(name) | V::Ident(name), 6) => V::FnRef(name.clone()),
        (
            K::ComptimeIdent,
            V::Ident(name) | V::Dtype(name) | V::Codec(name) | V::FnRef(name),
            7,
        ) => V::Ident(name.clone()),
        _ => return Err(invalid("invalid generic parameter tag")),
    })
}

fn integers(
    start: i64,
    end: i64,
    inclusive: bool,
    function: bool,
    reply: &[u32],
) -> Result<D, ParseError> {
    // Widen before subtracting. An inclusive range can contain 2^64 integers.
    let length = (i128::from(end) - i128::from(start) + i128::from(inclusive)).max(0);
    let length = usize::try_from(length).unwrap_or(usize::MAX);
    if !function && length > MAX_COMPTIME_ITERS {
        return if reply == [27, 9] {
            Ok(D::Limit)
        } else {
            Err(invalid("expected expansion limit"))
        };
    }
    let expected = if function {
        length.min(COMPTIME_FUNCTION_BATCH)
    } else {
        length
    };
    let [27, 8, payload @ ..] = reply else {
        return Err(invalid("invalid range header"));
    };
    let (records, tail) = payload.as_chunks::<8>();
    if records.len() != expected || !tail.is_empty() {
        return Err(invalid("invalid range payload length"));
    }
    let mut next = Some(start);
    let mut result = Vec::with_capacity(expected);
    for bytes in records {
        let value = values::signed(bytes)?;
        if Some(value) != next {
            return Err(invalid("out-of-order range element"));
        }
        result.push(value);
        next = value.checked_add(1);
    }
    Ok(D::Integers(result))
}
