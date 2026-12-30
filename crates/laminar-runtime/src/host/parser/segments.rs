//! Token and event validation shared by graphs and concrete kernels.

use super::{K, ParseError, Token, declarations, invalid};
use laminar_core::lang::{
    DimParam,
    parser::{DeclarationRequest, ParsedDeclaration},
};

const DIMENSIONS: u32 = 130;
pub(super) const END: u32 = 138;

pub(super) struct Cursor<'a> {
    pub(super) tokens: &'a [Token],
    pub(super) events: &'a [[u32; 2]],
    pub(super) pos: usize,
    pub(super) error: Option<ParseError>,
}

impl<'a> Cursor<'a> {
    pub(super) fn consume(&mut self, kind: &K) -> bool {
        if self.tokens.get(self.pos).is_some_and(|t| &t.kind == kind) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    pub(super) fn expect(&mut self, kind: &K) -> Result<(), ParseError> {
        if self.consume(kind) {
            Ok(())
        } else {
            Err(self.missing())
        }
    }

    pub(super) fn missing(&mut self) -> ParseError {
        if self.pos == self.tokens.len()
            && self.events.is_empty()
            && let Some(err) = self.error.take()
        {
            return err;
        }
        invalid("incomplete fragment")
    }

    pub(super) fn event(&mut self, tag: u32) -> Result<(), ParseError> {
        let Some((&[kind, index], rest)) = self.events.split_first() else {
            return Err(self.missing());
        };
        if kind != tag || index as usize != self.pos || self.pos >= self.tokens.len() {
            return Err(invalid("misplaced event"));
        }
        self.events = rest;
        Ok(())
    }

    pub(super) fn name(&mut self, tag: u32) -> Result<&'a str, ParseError> {
        self.event(tag)?;
        let K::Ident(name) = &self.tokens[self.pos].kind else {
            return Err(invalid("expected identifier"));
        };
        self.pos += 1;
        Ok(name)
    }
}

pub(super) struct Reader<'a> {
    pub(super) cursor: Cursor<'a>,
    pub(super) issue: u32,
    pub(super) site: &'a Token,
    scratch: Vec<[u32; 2]>,
}

pub(super) struct Segment<'a> {
    pub(super) tokens: &'a [Token],
    pub(super) events: &'a [[u32; 2]],
    pub(super) issue: u32,
    pub(super) site: &'a Token,
}

impl<'a> Reader<'a> {
    pub(super) fn new(
        tokens: &'a [Token],
        events: &'a [[u32; 2]],
        issue: u32,
        site: &'a Token,
        error: Option<ParseError>,
    ) -> Self {
        Self {
            cursor: Cursor {
                tokens,
                events,
                pos: 0,
                error,
            },
            issue,
            site,
            scratch: Vec::new(),
        }
    }

    pub(super) fn finish(self) -> Result<(), ParseError> {
        if self.issue != 0
            || !self.cursor.events.is_empty()
            || self.cursor.pos != self.cursor.tokens.len()
        {
            return Err(invalid("trailing fragment data"));
        }
        Ok(())
    }

    pub(super) fn peek(&self) -> Option<u32> {
        self.cursor.events.first().map(|event| event[0])
    }

    // A missing END is legal only for the final incomplete fragment. Decode
    // that fragment too, since an earlier bad type can precede its syntax error.
    pub(super) fn segment(&mut self, tag: u32) -> Result<Segment<'_>, ParseError> {
        let cursor = &mut self.cursor;
        let start = cursor.pos;
        let Some((&[kind, index], rest)) = cursor.events.split_first() else {
            return Err(cursor.missing());
        };
        if kind != tag || index as usize != start {
            return Err(invalid("misplaced segment"));
        }
        let (events, end, issue) = if let Some(n) = rest.iter().position(|e| e[0] == END) {
            let (events, tail) = rest.split_at(n);
            cursor.events = &tail[1..];
            (events, tail[0][1] as usize, 0)
        } else if self.issue != 0 && cursor.error.is_none() {
            cursor.events = &[];
            (rest, cursor.tokens.len(), self.issue)
        } else {
            return Err(invalid("missing segment boundary"));
        };
        let tokens = cursor
            .tokens
            .get(start..end)
            .filter(|body| issue != 0 || !body.is_empty())
            .ok_or_else(|| invalid("invalid segment extent"))?;
        // Reuse the original token slice (including its source locations) and
        // convert absolute event indices to the nested decoder's coordinates.
        self.scratch.clear();
        for &[event, offset] in events {
            if offset < index || offset as usize > end {
                return Err(invalid("event outside segment"));
            }
            self.scratch.push([event, offset - index]);
        }
        cursor.pos = end;
        Ok(Segment {
            tokens,
            events: &self.scratch,
            issue,
            site: self.site,
        })
    }

    pub(super) fn dimensions(&mut self) -> Result<Vec<DimParam>, ParseError> {
        if self.peek() == Some(DIMENSIONS) {
            let seg = self.segment(DIMENSIONS)?;
            let ParsedDeclaration::Dimensions(dims) = declarations::decode(
                DeclarationRequest::Dimensions,
                seg.tokens,
                seg.events,
                seg.issue,
                seg.site,
            )?
            else {
                return Err(invalid("expected dimensions"));
            };
            Ok(dims)
        } else {
            Ok(Vec::new())
        }
    }
}
