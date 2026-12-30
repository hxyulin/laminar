//! Version 23 binds names across a whole helper, including forward references.
//! A reply selects original token positions. No strings or spans are synthesized
//! by the saved compiler.

use laminar_core::lang::parser::{InlineRename, InlineSource};

use super::{
    K, ParseError, Token, WordExecutable, before_eof, encode, invalid, validate_identifier,
};

impl WordExecutable {
    /// Resolve parameter and local names for one scalar or block helper.
    /// Body offsets include both braces. Parameter indices follow the supplied order.
    pub fn inline_renames(
        &self,
        tokens: &[Token],
        params: &[&str],
    ) -> Result<Vec<InlineRename>, ParseError> {
        let body = before_eof(tokens)?;
        if body.first().is_none_or(|t| t.kind != K::LBrace)
            || body.last().is_none_or(|t| t.kind != K::RBrace)
        {
            return Err(invalid("expected a braced inline body"));
        }
        if !params.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(invalid("expected sorted, distinct parameter names"));
        }
        let mut prefix = vec![255, 75];
        for name in params {
            validate_identifier(name, body[0].span)?;
            prefix.push(1);
            prefix.extend_from_slice(name.as_bytes());
            prefix.push(0);
        }
        let reply = self.run_parser(&encode(&prefix, body)?)?;
        let [23, count, len, payload @ ..] = reply.as_slice() else {
            return Err(invalid("invalid inline header"));
        };
        let (pairs, tail) = payload.as_chunks::<2>();
        if *count as usize != params.len()
            || *len as usize != body.len()
            || !tail.is_empty()
            || pairs.len() > body.len()
        {
            return Err(invalid("invalid inline body or edit count"));
        }
        let mut edits = Vec::with_capacity(pairs.len());
        let mut next = params.len();
        for &[at, source] in pairs {
            let at = at as usize;
            if at < next {
                return Err(invalid("unordered inline edits"));
            }
            next = at + 1;
            let at = at - params.len();
            let Some(Token {
                kind: K::Ident(name),
                ..
            }) = body.get(at)
            else {
                return Err(invalid("invalid inline target"));
            };
            let source = source as usize;
            let binding = if let Some(param) = params.get(source) {
                if *param != name {
                    return Err(invalid("invalid inline parameter"));
                }
                InlineSource::Parameter(source)
            } else {
                let local = source - params.len();
                if body.get(local).is_none_or(|t| t.kind != body[at].kind)
                    || params.binary_search(&name.as_str()).is_ok()
                {
                    return Err(invalid("invalid inline local"));
                }
                InlineSource::Local(local)
            };
            edits.push(InlineRename {
                at,
                source: binding,
            });
        }
        Ok(edits)
    }
}
