//! Version 29 plans token substitutions in a single pass over each scope.
//! Token and environment indices refer to the caller's original slices.

use laminar_core::lang::{
    ComptimeValue as V,
    parser::{
        BranchAction as Action, BranchTest, ExpansionDecision as D, ExpansionRequest as R,
        ExpansionStep as Step,
    },
};

use super::{
    K, ParseError, START, Token, WordExecutable, encode, invalid, validate_identifier, values,
};

impl WordExecutable {
    /// Classify a template slice, emit a resolved value or select a conditional arm.
    pub fn plan_expansion(&self, request: R<'_>) -> Result<D, ParseError> {
        match request {
            R::Scan(tokens, names) => {
                if !names.windows(2).all(|pair| pair[0] < pair[1]) {
                    return Err(invalid("expected sorted, distinct template bindings"));
                }
                let count = u32::try_from(names.len()).map_err(|_| invalid("too many bindings"))?;
                let mut prefix = vec![255, 82, 0];
                prefix.extend(count.to_le_bytes());
                for name in names {
                    validate_identifier(name, START)?;
                    prefix.push(1);
                    prefix.extend_from_slice(name.as_bytes());
                    prefix.push(0);
                }
                let reply = self.run_parser(&encode(&prefix, tokens)?)?;
                steps(&reply, tokens, names)
            }
            R::Emit(value) => {
                let mut input = vec![255, 82, 1];
                values::tagged(&mut input, value)?;
                emission(&self.run_parser(&input)?, value)
            }
            R::Branch {
                taken,
                deferred,
                test,
            } => {
                let tag = match test {
                    BranchTest::False => 0,
                    BranchTest::True => 1,
                    BranchTest::Target => 2,
                    BranchTest::Else => 3,
                };
                let input = [255, 82, 2, u8::from(taken), u8::from(deferred), tag];
                Ok(D::Branch(match self.run_parser(&input)?.as_slice() {
                    [29, 2, 0] => Action::Skip,
                    [29, 2, 1] => Action::Inline,
                    [29, 2, 2] => Action::Else,
                    [29, 2, 3] => Action::Defer,
                    [29, 2, 4] => Action::ElseDefer,
                    _ => return Err(invalid("invalid template branch action")),
                }))
            }
        }
    }
}

fn steps(reply: &[u32], tokens: &[Token], names: &[&str]) -> Result<D, ParseError> {
    let [29, 0, payload @ ..] = reply else {
        return Err(invalid("invalid template scan header"));
    };
    let (pairs, tail) = payload.as_chunks::<2>();
    if !tail.is_empty() || pairs.len() != tokens.len() {
        return Err(invalid("invalid template step count"));
    }
    let mut plan = Vec::with_capacity(tokens.len());
    for (&[kind, slot], token) in pairs.iter().zip(tokens) {
        let binding = slot.checked_sub(1).map(|n| n as usize);
        if let Some(index) = binding
            && !matches!(&token.kind, K::Ident(name) if names.get(index) == Some(&name.as_str()))
        {
            return Err(invalid("invalid template binding index"));
        }
        plan.push(match (kind, binding) {
            (0, None) => Step::Copy,
            (1, Some(index)) => Step::Bound(index),
            (2, None) => Step::Interpolate,
            (3, None) => Step::Condition,
            (4, None) => Step::Loop,
            (5, None) => Step::Value,
            (6, None) => Step::Ident,
            (7, index) => Step::Codec(index),
            _ => return Err(invalid("invalid template step")),
        });
    }
    Ok(D::Steps(plan))
}

fn emission(reply: &[u32], value: &V) -> Result<D, ParseError> {
    let [29, 1, tag, bytes @ ..] = reply else {
        return Err(invalid("invalid substitution header"));
    };
    let kinds = match (tag, value) {
        (1, V::Ident(s) | V::Dtype(s) | V::Codec(s) | V::FnRef(s)) => {
            vec![K::Ident(values::unchanged(s, bytes)?)]
        }
        (1, V::Bool(b)) => {
            vec![K::Ident(values::unchanged(
                if *b { "true" } else { "false" },
                bytes,
            )?)]
        }
        (4, V::Str(s)) => vec![K::String(values::unchanged(s, bytes)?)],
        (2 | 17, V::Int(n)) => {
            let magnitude = values::signed(bytes)?.cast_unsigned();
            if (*tag == 17) != n.is_negative() || magnitude != n.unsigned_abs() {
                return Err(invalid("invalid template integer magnitude or sign"));
            }
            if *tag == 17 {
                vec![K::Minus, K::Int(magnitude)]
            } else {
                vec![K::Int(magnitude)]
            }
        }
        _ => return Err(invalid("invalid substitution kind")),
    };
    Ok(D::Tokens(kinds))
}
