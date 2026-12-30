//! The saved frontend passes canonical type labels and tagged values to Laminar.
//! These requests bypass token decoding. Strings can contain embedded NULs.

use laminar_core::lang::{
    ComptimeBinOp as B, ComptimeUnaryOp as U, ComptimeValue as V, FnDef, FnKind, FnTypeSig,
    parser::{
        ConstantDecision as D, ConstantOp as Op, SignatureDecision as S,
        ValueDecision as ResultValue, ValueRequest as Request,
    },
};

use super::{ParseError, WordExecutable, invalid};

impl WordExecutable {
    /// Check a function supplied as a higher-order argument, including scalar builtins.
    pub fn check_signature(
        &self,
        name: &str,
        sig: &FnTypeSig,
        definition: Option<&FnDef>,
    ) -> Result<S, ParseError> {
        let kind = match definition.map(|f| f.kind) {
            None => 0,
            Some(FnKind::Inline) => 1,
            Some(FnKind::Uniform) => 2,
            Some(FnKind::Comptime) => 3,
        };
        let mut input = vec![255, 77, kind, u8::from(sig.is_uniform)];
        label(&mut input, Some(name))?;
        label(&mut input, sig.ret.as_deref())?;
        for p in &sig.params {
            label(&mut input, Some(p))?;
        }
        input.push(0);
        label(&mut input, definition.and_then(|f| f.ret_type.as_deref()))?;
        if let Some(def) = definition {
            for p in &def.params {
                label(&mut input, Some(&p.ty.canonical_label()))?;
            }
        }
        input.push(0);
        match &*self.run_parser(&input)? {
            [25, 0, 0] => Ok(S::Match),
            [25, 1, 0] if kind == 2 => Ok(S::Uniform),
            [25, 2, 0] if definition.is_some() => Ok(S::Arity),
            [25, 3, i]
                if (*i as usize) < sig.params.len()
                    && definition.is_some_and(|f| (*i as usize) < f.params.len()) =>
            {
                Ok(S::Parameter(*i as usize))
            }
            [25, 4, 0] if definition.is_some() => Ok(S::Return),
            [25, 5, 0] if definition.is_none() => Ok(S::Unknown),
            _ => Err(invalid("invalid signature decision")),
        }
    }

    /// Evaluate a binary expression in a compile-time function.
    pub fn evaluate_constant(&self, op: Op, lhs: &V, rhs: &V) -> Result<D, ParseError> {
        let mut input = vec![255, 78, opcode(op), 0, 0, 0, 0, 0, 0];
        input[3] = operand(&mut input, lhs);
        let len = u32::try_from(input.len() - 9).map_err(|_| invalid("operand too large"))?;
        input[5..9].copy_from_slice(&len.to_le_bytes());
        input[4] = operand(&mut input, rhs);
        let reply = self.run_parser(&input)?;
        let ints = matches!((lhs, rhs), (V::Int(_), V::Int(_)));
        let comparison = matches!(op, Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge);
        let logic = matches!(op, Op::And | Op::Or);
        match &*reply {
            [25, 0, 1, bytes @ ..] if ints && !comparison && !logic && bytes.len() == 8 => {
                Ok(D::Value(integer(bytes)?))
            }
            [25, 0, 2, b @ 0..=1]
                if matches!(op, Op::Eq | Op::Ne)
                    || (comparison && ints)
                    || (logic && matches!((lhs, rhs), (V::Bool(_), V::Bool(_)))) =>
            {
                Ok(D::Value(V::Bool(*b == 1)))
            }
            [25, 0, 3, bytes @ ..] if matches!((op, lhs, rhs), (Op::Add, V::Str(_), V::Str(_))) => {
                Ok(D::Value(V::Str(text(bytes)?)))
            }
            [25, 1, 0] if ints && matches!(op, Op::Div) => Ok(D::DivisionByZero),
            [25, 2, 0] if ints && matches!(op, Op::Rem) => Ok(D::RemainderByZero),
            [25, 3, 0] if ints && matches!(op, Op::Shl | Op::Shr) => Ok(D::InvalidShift),
            [25, 4, 0] => Ok(D::Incompatible),
            _ => Err(invalid("invalid constant decision")),
        }
    }

    /// Evaluate unary operations, template expressions, builtins and argument conversions.
    pub fn evaluate_value(&self, request: Request<'_>) -> Result<ResultValue, ParseError> {
        let mut input = vec![255, 79];
        match request {
            Request::Unary(op, value) => {
                input.extend([u8::from(op == U::Not), 1, 0]);
                tagged(&mut input, value)?;
            }
            Request::Coerce(name, value) => {
                input.extend([2, 1]);
                label(&mut input, Some(name))?;
                tagged(&mut input, value)?;
            }
            Request::Builtin(name, args) => {
                // Three encodes any unsupported count above two. No builtin can
                // consume the payload in that case, even if the name is unknown.
                let count = u8::try_from(args.len()).unwrap_or(3).min(3);
                input.extend([3, count]);
                label(&mut input, Some(name))?;
                if count <= 2 {
                    for arg in args {
                        tagged(&mut input, arg)?;
                    }
                }
            }
            Request::Ident(value) => {
                input.extend([4, 1, 0]);
                tagged(&mut input, value)?;
            }
            Request::Binary(op @ (B::Eq | B::Ne), lhs, rhs) => {
                input.extend([if op == B::Eq { 5 } else { 6 }, 2, 0]);
                tagged(&mut input, lhs)?;
                tagged(&mut input, rhs)?;
            }
            Request::Binary(op, lhs, rhs) => return self.template_binary(op, lhs, rhs),
            Request::ShortCircuit(op @ (B::And | B::Or), lhs) => {
                input.extend([if op == B::And { 7 } else { 8 }, 1, 0]);
                tagged(&mut input, &V::Bool(lhs))?;
            }
            Request::ShortCircuit(..) => return Err(invalid("expected a logical operator")),
        }
        decode_value(request, &self.run_parser(&input)?)
    }

    // These template operators use the same value rules as compile-time functions.
    // The template reader retains its own diagnostics and expression spans.
    fn template_binary(&self, op: B, lhs: &V, rhs: &V) -> Result<ResultValue, ParseError> {
        let op = match op {
            B::Add => Op::Add,
            B::Sub => Op::Sub,
            B::Mul => Op::Mul,
            B::Div => Op::Div,
            B::Rem => Op::Rem,
            B::Lt => Op::Lt,
            B::Le => Op::Le,
            B::Gt => Op::Gt,
            B::Ge => Op::Ge,
            B::Eq | B::Ne | B::And | B::Or => return Err(invalid("unexpected template operator")),
        };
        Ok(match self.evaluate_constant(op, lhs, rhs)? {
            D::Value(v) => ResultValue::Value(v),
            D::DivisionByZero => ResultValue::DivisionByZero,
            D::RemainderByZero => ResultValue::RemainderByZero,
            D::Incompatible => ResultValue::Incompatible,
            D::InvalidShift => return Err(invalid("unexpected template shift")),
        })
    }
}

pub(super) fn tagged(input: &mut Vec<u8>, value: &V) -> Result<(), ParseError> {
    let start = input.len();
    input.extend([0; 5]);
    input[start] = operand(input, value);
    let len = u32::try_from(input.len() - start - 5).map_err(|_| invalid("operand too large"))?;
    input[start + 1..start + 5].copy_from_slice(&len.to_le_bytes());
    Ok(())
}

fn decode_value(request: Request<'_>, reply: &[u32]) -> Result<ResultValue, ParseError> {
    use Request::{Binary, Builtin, Coerce, Ident, ShortCircuit, Unary};
    use ResultValue as R;

    match (request, reply) {
        (Unary(U::Neg, V::Int(_)) | Builtin(_, [_] | [_, _]), [26, 0, 1, bytes @ ..]) => {
            Ok(R::Value(integer(bytes)?))
        }
        (Unary(U::Not, V::Bool(_)) | Binary(..) | ShortCircuit(..), [26, 0, 2, b @ 0..=1]) => {
            Ok(R::Value(V::Bool(*b != 0)))
        }
        // A conversion may change the tag, never the payload.
        (Coerce(name, value), [26, 0, kind, bytes @ ..]) => {
            let result = match (name, value, kind) {
                (_, V::Int(n), 1) if integer(bytes)? == V::Int(*n) => V::Int(*n),
                ("bool", V::Bool(b), 2) if bytes == [u32::from(*b)] => V::Bool(*b),
                ("str", V::Str(s), 3) => V::Str(unchanged(s, bytes)?),
                ("dtype", V::Dtype(s) | V::Ident(s), 4) => V::Dtype(unchanged(s, bytes)?),
                ("ident", V::Dtype(s) | V::Ident(s), 7) => V::Ident(unchanged(s, bytes)?),
                _ => return Err(invalid("invalid conversion result")),
            };
            Ok(R::Value(result))
        }
        (
            Ident(V::Ident(s) | V::Dtype(s) | V::Str(s) | V::Codec(s) | V::FnRef(s)),
            [26, 0, 7, bytes @ ..],
        ) if !bytes.is_empty() => Ok(R::Value(V::Ident(unchanged(s, bytes)?))),
        (Unary(..) | Coerce(..) | Ident(_), [26, 1, 0]) => Ok(R::Incompatible),
        (Coerce("u32" | "i32", V::Int(_)), [26, 2, 0]) => Ok(R::Range),
        (Builtin(..), [26, 3, 0]) => Ok(R::UnknownBuiltin),
        (Builtin(_, args), [26, 4, 0]) if args.len() != 1 => Ok(R::CastArity),
        (Builtin(_, args), [26, 5, 0]) if args.len() != 2 => Ok(R::MinMaxArity),
        (Builtin(_, [_]), [26, 6, 0]) => Ok(R::InvalidCast),
        (Builtin(_, [_, _]), [26, 7, 0]) => Ok(R::InvalidMinMax),
        (Ident(_), [26, 8, 0]) => Ok(R::InvalidIdent),
        (ShortCircuit(..), [26, 9, 0]) => Ok(R::NeedRhs),
        _ => Err(invalid("invalid compile-time value decision")),
    }
}

pub(super) fn unchanged(expected: &str, bytes: &[u32]) -> Result<String, ParseError> {
    if !expected.bytes().map(u32::from).eq(bytes.iter().copied()) {
        return Err(invalid("changed conversion payload"));
    }
    Ok(expected.to_owned())
}

fn integer(bytes: &[u32]) -> Result<V, ParseError> {
    signed(bytes).map(V::Int)
}

pub(super) fn signed(bytes: &[u32]) -> Result<i64, ParseError> {
    if bytes.len() != 8 {
        return Err(invalid("invalid integer width"));
    }
    let mut value = [0; 8];
    for (slot, &word) in value.iter_mut().zip(bytes) {
        *slot = byte(word)?;
    }
    Ok(i64::from_le_bytes(value))
}

pub(super) fn text(bytes: &[u32]) -> Result<String, ParseError> {
    let bytes = bytes.iter().copied().map(byte).collect::<Result<_, _>>()?;
    String::from_utf8(bytes).map_err(|_| invalid("invalid UTF-8 constant"))
}

fn byte(word: u32) -> Result<u8, ParseError> {
    u8::try_from(word).map_err(|_| invalid("invalid constant byte"))
}

fn label(input: &mut Vec<u8>, text: Option<&str>) -> Result<(), ParseError> {
    if let Some(s) = text {
        if s.is_empty() || s.as_bytes().contains(&0) {
            return Err(invalid("invalid signature label"));
        }
        input.extend_from_slice(s.as_bytes());
    }
    input.push(0);
    Ok(())
}

pub(super) fn operand(input: &mut Vec<u8>, value: &V) -> u8 {
    let (kind, text) = match value {
        V::Int(n) => {
            input.extend(n.to_le_bytes());
            return 1;
        }
        V::Bool(b) => {
            input.push(u8::from(*b));
            return 2;
        }
        V::Str(s) => (3, s),
        V::Dtype(s) => (4, s),
        V::Codec(s) => (5, s),
        V::FnRef(s) => (6, s),
        V::Ident(s) => (7, s),
    };
    input.extend_from_slice(text.as_bytes());
    kind
}

fn opcode(op: Op) -> u8 {
    match op {
        Op::Add => 0,
        Op::Sub => 1,
        Op::Mul => 2,
        Op::Div => 3,
        Op::Rem => 4,
        Op::BitAnd => 5,
        Op::BitOr => 6,
        Op::BitXor => 7,
        Op::Shl => 8,
        Op::Shr => 9,
        Op::Eq => 10,
        Op::Ne => 11,
        Op::Lt => 12,
        Op::Le => 13,
        Op::Gt => 14,
        Op::Ge => 15,
        Op::And => 16,
        Op::Or => 17,
    }
}
