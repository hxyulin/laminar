//! Version 15 descriptor argument lists. Preserve the event prefix so typed
//! field resolution can report an error before a later missing delimiter.

use laminar_core::lang::parser::{DescriptorEvent as E, DescriptorRequest as R, DescriptorSyntax};

use super::{K, ParseError, Token, WordExecutable, invalid, types};

impl WordExecutable {
    /// Read the parameters after a descriptor keyword. For descriptors with
    /// tile epilogues, the caller requests the suffix separately.
    pub fn parse_descriptor(
        &self,
        tokens: &[Token],
        request: R,
    ) -> Result<DescriptorSyntax, ParseError> {
        let (mode, name) = match request {
            R::Contract => (32, "contract"),
            R::TiledGemm => (33, "tiled_gemm"),
            R::Scan => (34, "scan"),
            R::Attention => (35, "attention_desc"),
            R::Utility => (36, "utility_desc"),
            R::Moe => (37, "moe_desc"),
        };
        self.parse_fragment(tokens, mode, |body, pairs, issue, site| {
            let consumed = body.len();
            let error = diagnostic(issue, site, body, request, name)?;
            let named = matches!(request, R::Contract | R::Scan);
            let semi = matches!(request, R::Attention | R::Utility | R::Moe);
            let mut events = Vec::with_capacity(pairs.len());
            for &[tag, offset] in pairs {
                let at = offset as usize;
                let token = match body.get(at) {
                    Some(t) => &t.kind,
                    None if issue == 6 && at == consumed => &site.kind,
                    None => return Err(invalid("descriptor event outside consumed tokens")),
                };
                if events.last().is_some_and(|&(_, index)| index >= at) {
                    return Err(invalid("misordered descriptor events"));
                }
                let event = match (tag, token) {
                    (1, K::Ident(_)) if named && at == 0 => E::Kind,
                    (2, K::LParen) if at == usize::from(named) => E::Open,
                    (3, K::Ident(_)) if body.get(at + 1).is_some_and(|t| t.kind == K::Eq) => E::Key,
                    (4, K::Ident(_) | K::Int(_)) => E::Value,
                    (4, _) if issue == 6 && at == consumed => E::Value,
                    (5, K::LParen) if request == R::TiledGemm => E::Triple,
                    (6, K::LParen) if request == R::Scan => E::Argument,
                    (7, K::Gt) => E::EndValue,
                    (7, K::RParen) if matches!(request, R::Scan | R::TiledGemm) => E::EndValue,
                    (8, K::RParen) if at + 1 + usize::from(semi && issue == 0) == consumed => {
                        E::Close
                    }
                    (9, K::Semi) if semi && at + 1 == consumed => E::Semi,
                    _ => return Err(invalid("invalid descriptor event")),
                };
                events.push((event, at));
            }
            if issue == 0 {
                let first = if named { E::Kind } else { E::Open };
                let last = if semi { E::Semi } else { E::Close };
                if events.first() != Some(&(first, 0))
                    || events.last() != Some(&(last, consumed - 1))
                {
                    return Err(invalid("invalid descriptor fragment boundaries"));
                }
            }
            Ok(DescriptorSyntax {
                consumed,
                events,
                error,
            })
        })
        .map(|(syntax, _)| syntax)
    }
}

fn diagnostic(
    issue: u32,
    site: &Token,
    tokens: &[Token],
    request: R,
    name: &str,
) -> Result<Option<ParseError>, ParseError> {
    let found = &site.kind;
    let ident = matches!(found, K::Ident(_));
    let expected = match issue {
        0 => return Ok(None),
        1 if !ident && tokens.is_empty() => match request {
            R::Contract => "contract geometry (`dense_gemv`, `grouped_moe_gate_up`, `grouped_moe_down_combine`, `tiled_gemm`, or `conv2d`)".to_owned(),
            R::Scan => "scan kind (`causal_conv1d`, `linear_recurrence`, or `delta_rule`)".to_owned(),
            _ => return Err(invalid("unexpected descriptor kind")),
        },
        2 if *found != K::LParen => K::LParen.describe(),
        3 if *found != K::RParen => K::RParen.describe(),
        4 if !ident && *found != K::RParen => format!("{name} parameter name"),
        5 if *found != K::Eq => K::Eq.describe(),
        6 if !ident && !matches!(found, K::Int(_)) => "descriptor value".to_owned(),
        7..=10 => return types::diagnostic(issue, site, tokens).map(Some),
        11 if *found != K::Comma && request == R::TiledGemm => K::Comma.describe(),
        12 if *found != K::Semi && matches!(request, R::Attention | R::Utility | R::Moe) => K::Semi.describe(),
        _ => return Err(invalid("invalid descriptor diagnostic")),
    };
    Ok(Some(ParseError::new(
        site.span,
        format!("expected {expected}, found {}", found.describe()),
    )))
}
