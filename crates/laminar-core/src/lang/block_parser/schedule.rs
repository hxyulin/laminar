//! Resolve block launch fields using module comptime functions and attribute defaults.
//! The selected grammar supplies fields, value shapes and expression boundaries.
//! The Rust reference path uses source lookahead when no grammar is selected.

use super::{
    ExpansionRegistry, LaunchGeometry, ParseError, PdlPolicy, Token, TokenCursor, TokenKind as K,
    eval_const_u32_tokens,
};
use crate::{
    dsl::PdlTrigger,
    lang::parser::{ScheduleEvent as E, ScheduleEvents, ScheduleRequest},
};

pub(super) fn parse(
    tokens: &[Token],
    registry: &ExpansionRegistry<'_>,
    launch: &mut LaunchGeometry,
    pdl: &mut PdlPolicy,
) -> Result<usize, ParseError> {
    let events = registry
        .schedules
        .map(|parse| ScheduleEvents::new(tokens, parse(tokens, ScheduleRequest::Block)?))
        .transpose()?;
    let mut pos = 0;
    let mut reader = BlockReader {
        cur: TokenCursor::new(tokens, &mut pos),
        events,
        registry,
    };
    reader.schedule(launch, pdl)?;
    Ok(pos)
}

struct BlockReader<'a> {
    cur: TokenCursor<'a>,
    events: Option<ScheduleEvents>,
    registry: &'a ExpansionRegistry<'a>,
}

impl BlockReader<'_> {
    fn take(&mut self, kind: E) -> Result<(), ParseError> {
        if let Some(events) = &mut self.events {
            events.take(kind, *self.cur.pos)?;
        }
        Ok(())
    }

    fn has_field(&self) -> Result<bool, ParseError> {
        match &self.events {
            Some(events) => Ok(events.peek()? == E::Field),
            None => Ok(!self.cur.at(&K::RBrace)),
        }
    }

    fn schedule(
        &mut self,
        launch: &mut LaunchGeometry,
        pdl: &mut PdlPolicy,
    ) -> Result<(), ParseError> {
        self.take(E::Open)?;
        self.cur.expect(&K::LBrace)?;
        while self.has_field()? {
            self.take(E::Field)?;
            let (name, span) = self.cur.expect_ident("schedule field")?;
            self.cur.expect(&K::Colon)?;
            let field = name.as_str();
            match field {
                "threads" => launch.block_dim = self.dimensions(field)?,
                "grid" => launch.default_grid = self.dimensions(field)?,
                "min_blocks" => launch.min_blocks_per_sm = self.scalar(field)?,
                "cluster" => launch.cluster_size = self.scalar(field)?,
                "pdl" => pdl.enabled = self.flag(field)?,
                "pdl_wait_after_preload" => pdl.wait_after_preload = self.flag(field)?,
                "pdl_trigger" => pdl.trigger = self.trigger()?,
                _ => {
                    return Err(ParseError::new(
                        span,
                        format!("unknown schedule field `{field}`"),
                    ));
                }
            }
            if matches!(self.cur.peek().kind, K::Comma | K::Semi) {
                self.cur.bump();
            } else {
                break;
            }
        }
        self.take(E::Close)?;
        self.cur.expect(&K::RBrace)?;
        if let Some(events) = &self.events {
            events.finish(*self.cur.pos)?;
        }
        Ok(())
    }

    fn flag(&mut self, field: &str) -> Result<bool, ParseError> {
        self.take(E::Value)?;
        self.cur.expect_bool(field)
    }

    fn trigger(&mut self) -> Result<PdlTrigger, ParseError> {
        self.take(E::Value)?;
        let (name, span) = self.cur.expect_ident("pdl_trigger")?;
        match name.as_str() {
            "none" => Ok(PdlTrigger::None),
            "before_epilogue" => Ok(PdlTrigger::BeforeEpilogue),
            "after_store" => Ok(PdlTrigger::AfterStore),
            "early_stage" => {
                self.cur.expect(&K::LParen)?;
                self.take(E::Expr)?;
                let stage = self.cur.expect_const_u8("early_stage")?;
                self.end_expr(&K::RParen)?;
                self.take(E::EndValue)?;
                self.cur.expect(&K::RParen)?;
                Ok(PdlTrigger::EarlyStage(stage))
            }
            _ => Err(ParseError::new(
                span,
                format!(
                    "unknown pdl_trigger `{name}`; expected `none`, `early_stage(N)`, `before_epilogue`, or `after_store`"
                ),
            )),
        }
    }

    fn scalar(&mut self, field: &str) -> Result<u32, ParseError> {
        self.take(E::Expr)?;
        let value = eval_const_u32_tokens(&mut self.cur, self.registry, field)?;
        self.end_expr(&K::RBrace)?;
        Ok(value)
    }

    // Triples and PDL stages use the unsigned constant evaluator. Only scalar
    // launch fields permit comptime functions, codec members and conditionals.
    fn dimensions(&mut self, field: &str) -> Result<[u32; 3], ParseError> {
        if let Some(events) = &self.events {
            if events.peek()? == E::Triple {
                return self.triple(field);
            }
        } else if self.cur.at(&K::LBracket) {
            return self.cur.parse_u32_triple(field);
        }
        Ok([self.scalar(field)?, 1, 1])
    }

    fn triple(&mut self, field: &str) -> Result<[u32; 3], ParseError> {
        self.take(E::Triple)?;
        self.cur.expect(&K::LBracket)?;
        let mut dims = [0; 3];
        for (index, dim) in dims.iter_mut().enumerate() {
            self.take(E::Expr)?;
            *dim = self.cur.expect_const_u32(field)?;
            if index < 2 {
                self.end_expr(&K::Comma)?;
                self.cur.expect(&K::Comma)?;
            } else {
                self.end_expr(&K::RBracket)?;
                if self.cur.at(&K::Comma) {
                    self.cur.bump();
                }
            }
        }
        self.take(E::EndValue)?;
        self.cur.expect(&K::RBracket)?;
        Ok(dims)
    }

    // If evaluation ended inside the balanced token range, diagnose the first
    // extra token before any later syntax error.
    fn end_expr(&mut self, delimiter: &K) -> Result<(), ParseError> {
        if let Err(err) = self.take(E::EndExpr) {
            self.cur.expect(delimiter)?;
            return Err(err);
        }
        Ok(())
    }
}
