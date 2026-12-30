//! Read statement events in source order and resolve embedded expressions in
//! the surrounding scope. A failed reply still has a typed prefix, whose
//! errors take priority over a later grammar diagnostic.

use super::{
    BlockExpr, BlockExprSyntax, BlockParser, ParseError, Span, TokenCursor, TokenKind as K,
};

pub(super) trait StatementEvent: Eq {
    const NAME: &'static str;
    fn into_expr(self) -> Option<BlockExprSyntax>;
}

pub(super) enum Events<E> {
    Rust,
    Saved {
        start: usize,
        consumed: usize,
        events: std::vec::IntoIter<(E, usize)>,
        error: Option<ParseError>,
    },
}

impl<E: StatementEvent> Events<E> {
    pub(super) fn saved(
        cur: &TokenCursor<'_>,
        consumed: usize,
        events: Vec<(E, usize)>,
        error: Option<ParseError>,
    ) -> Result<Self, ParseError> {
        let start = *cur.pos;
        if consumed >= cur.tokens.len() - start
            || events.iter().any(|(_, offset)| *offset > consumed)
        {
            return Err(ParseError::new(
                cur.peek().span,
                format!("invalid block {} token count", E::NAME),
            ));
        }
        Ok(Self::Saved {
            start,
            consumed,
            events: events.into_iter(),
            error,
        })
    }

    pub(super) fn invalid(&self, cur: &TokenCursor<'_>) -> ParseError {
        if let Self::Saved {
            events,
            error: Some(error),
            ..
        } = self
            && events.len() == 0
        {
            return error.clone();
        }
        ParseError::new(
            cur.peek().span,
            format!("invalid block {} parser events", E::NAME),
        )
    }

    pub(super) fn at(
        &self,
        cur: &TokenCursor<'_>,
        event: &E,
        reference: impl FnOnce() -> bool,
    ) -> Result<bool, ParseError> {
        match self {
            Self::Rust => Ok(reference()),
            Self::Saved { events, .. } => events
                .as_slice()
                .first()
                .map(|(e, _)| e == event)
                .ok_or_else(|| self.invalid(cur)),
        }
    }

    pub(super) fn take(&mut self, cur: &TokenCursor<'_>, event: E) -> Result<(), ParseError> {
        if let Self::Saved { start, events, .. } = self {
            if events.as_slice().first() != Some(&(event, *cur.pos - *start)) {
                return Err(self.invalid(cur));
            }
            events.next();
        }
        Ok(())
    }

    pub(super) fn expr(&mut self, p: &mut BlockParser<'_>) -> Result<BlockExpr, ParseError> {
        let Self::Saved {
            start,
            consumed,
            events,
            ..
        } = self
        else {
            return p.parse_expr();
        };
        let Some((event, offset)) = events.next() else {
            return Err(self.invalid(&p.cur));
        };
        let Some(expr) = event.into_expr() else {
            return Err(self.invalid(&p.cur));
        };
        if *start + offset != *p.cur.pos || expr.consumed > *consumed - offset {
            return Err(self.invalid(&p.cur));
        }
        p.resolve_expression(expr)
    }

    pub(super) fn next_option(
        &mut self,
        p: &mut BlockParser<'_>,
        event: E,
        what: &str,
    ) -> Result<Option<(String, Span)>, ParseError> {
        if !p.cur.at(&K::Comma) {
            return Ok(None);
        }
        p.cur.bump();
        if p.cur.at(&K::RParen) {
            return Ok(None);
        }
        self.take(&p.cur, event)?;
        let option = p.cur.expect_ident(what)?;
        p.cur.expect(&K::Eq)?;
        Ok(Some(option))
    }

    pub(super) fn semi(mut self, p: &mut BlockParser<'_>, event: E) -> Result<(), ParseError> {
        self.take(&p.cur, event)?;
        p.cur.expect(&K::Semi)?;
        self.finish(&p.cur, *p.cur.pos)
    }

    pub(super) fn finish(&self, cur: &TokenCursor<'_>, end: usize) -> Result<(), ParseError> {
        if let Self::Saved {
            start,
            consumed,
            events,
            error,
        } = self
            && (events.len() != 0 || error.is_some() || *start + *consumed != end)
        {
            return Err(self.invalid(cur));
        }
        Ok(())
    }
}
