//! Schedule grammar shared by tile kernels and structured block kernels.

use super::{ParseError, Span, Token, TokenKind as K};

/// A schedule's meaning depends on the preceding kernel body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleRequest {
    /// Tile fields and ordered transforms.
    Tile,
    /// Launch geometry and programmatic dependent launch policy.
    Block,
}

/// Syntax events in source order, paired with token offsets in [`ScheduleSyntax`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleEvent {
    /// Schedule opening brace.
    Open = 1,
    /// Schedule closing brace.
    Close,
    /// Name before a colon.
    Field,
    /// Transform name before the argument list.
    Transform,
    /// Named argument before an equals sign.
    Key,
    /// First token of a positional argument.
    Positional,
    /// Literal, identifier, or the start of an invalid value for typed diagnostics.
    Value,
    /// First token after the final argument and optional trailing comma.
    EndArgs,
    /// Closing delimiter of a triple or a compound value.
    EndValue,
    /// Opening delimiter of a tile or launch triple.
    Triple,
    /// First token of a constant expression.
    Expr,
    /// Exclusive end of a constant expression.
    EndExpr,
}

/// A parsed schedule or the prefix preceding the first syntax error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduleSyntax {
    /// Number of tokens through the closing brace on success, excluding EOF.
    pub consumed: usize,
    /// Token offsets are zero-based, starting at the opening brace.
    pub events: Vec<(ScheduleEvent, usize)>,
    /// Report this only after resolving preceding values and argument names.
    pub error: Option<ParseError>,
}

/// Parse the prefix after `schedule`. Input includes following members and EOF.
pub type ScheduleParser<'a> =
    dyn Fn(&[Token], ScheduleRequest) -> Result<ScheduleSyntax, ParseError> + 'a;

/// Keep token and event positions in sync. No successful callback can claim a
/// following kernel member, skip a field or advance past the final EOF.
pub(in crate::lang) struct ScheduleEvents {
    rest: std::vec::IntoIter<(ScheduleEvent, usize)>,
    consumed: usize,
    span: Span,
    error: Option<ParseError>,
}

impl ScheduleEvents {
    pub(in crate::lang) fn new(
        tokens: &[Token],
        syntax: ScheduleSyntax,
    ) -> Result<Self, ParseError> {
        let ScheduleSyntax {
            consumed,
            events,
            error,
        } = syntax;
        let span = tokens[0].span;
        if consumed >= tokens.len()
            || (error.is_none()
                && (consumed < 2
                    || events.first() != Some(&(ScheduleEvent::Open, 0))
                    || events.last() != Some(&(ScheduleEvent::Close, consumed - 1))
                    || tokens[0].kind != K::LBrace
                    || tokens[consumed - 1].kind != K::RBrace))
        {
            return Err(ParseError::new(span, "invalid schedule parser token count"));
        }
        Ok(Self {
            rest: events.into_iter(),
            consumed,
            span,
            error,
        })
    }

    pub(in crate::lang) fn invalid(&self) -> ParseError {
        if self.rest.len() == 0
            && let Some(error) = &self.error
        {
            return error.clone();
        }
        ParseError::new(self.span, "invalid schedule parser events")
    }

    pub(in crate::lang) fn peek(&self) -> Result<ScheduleEvent, ParseError> {
        self.rest
            .as_slice()
            .first()
            .map(|&(kind, _)| kind)
            .ok_or_else(|| self.invalid())
    }

    pub(in crate::lang) fn take(
        &mut self,
        kind: ScheduleEvent,
        pos: usize,
    ) -> Result<(), ParseError> {
        if pos > self.consumed || self.rest.as_slice().first() != Some(&(kind, pos)) {
            return Err(self.invalid());
        }
        self.rest.next();
        Ok(())
    }

    pub(in crate::lang) fn finish(&self, pos: usize) -> Result<(), ParseError> {
        if self.error.is_some() || self.rest.len() != 0 || pos != self.consumed {
            return Err(self.invalid());
        }
        Ok(())
    }
}
