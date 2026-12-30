//! Decode version 16 block statements. Dispatch-only replies leave the
//! statement in the cursor for its typed reader. Complete calls advance it.

use laminar_core::lang::parser::{
    BlockContext as C, BlockHead as H, BlockSyntax, resolve_async_wait, resolve_block_sync,
    resolve_sync_scope,
};

use super::{K, ParseError, Token, WordExecutable, invalid};

impl WordExecutable {
    /// Select one statement in its enclosing block or lane scope.
    pub fn parse_block(&self, tokens: &[Token], context: C) -> Result<BlockSyntax, ParseError> {
        let mode = match context {
            C::Top => 39,
            C::Block => 40,
            C::Lane => 41,
        };
        self.parse_fragment(tokens, mode, |body, pairs, issue, site| {
            let Some((&[tag, 0], args)) = pairs.split_first() else {
                if pairs.is_empty() && body.is_empty() {
                    return Err(head_error(context, issue, site));
                }
                return Err(invalid("missing block statement head"));
            };
            let Some(Token {
                kind: K::Ident(name),
                ..
            }) = body.first()
            else {
                return Err(invalid("missing block keyword"));
            };
            if matches!(tag, 8..=10 | 12 | 13 | 28) {
                let head = call(tokens, context, tag, name, body.len(), args, issue)?;
                return Ok(BlockSyntax {
                    head,
                    consumed: body.len(),
                });
            }
            if issue != 0 || body.len() != 1 || !args.is_empty() {
                return Err(invalid("invalid block dispatch extent"));
            }
            let head = dispatch(tokens, context, tag, name)?;
            Ok(BlockSyntax { head, consumed: 0 })
        })
        .map(|(syntax, _)| syntax)
    }
}

fn head_error(context: C, issue: u32, site: &Token) -> ParseError {
    let label = if context == C::Lane {
        "lane statement"
    } else {
        "block statement"
    };
    let message = match (issue, &site.kind) {
        (1, kind) if !matches!(kind, K::Ident(_)) => {
            format!("expected {label}, found {}", kind.describe())
        }
        (2, K::Ident(name)) => format!("unexpected {label} starting with `{name}`"),
        (3, K::Ident(name)) if context == C::Lane => format!(
            "CTA-collective statement `{name}` is illegal inside a lane-divergent (`lane_if` / `lane_for`) region"
        ),
        _ => return invalid("invalid block statement error"),
    };
    ParseError::new(site.span, message)
}

fn dispatch(tokens: &[Token], context: C, tag: u32, name: &str) -> Result<H, ParseError> {
    let lane = context == C::Lane;
    let next = &tokens[1].kind;
    let sugar = *next == K::LParen;
    let tile_view = !lane
        && matches!(next, K::Ident(_))
        && tokens.get(2).is_some_and(|t| t.kind == K::Eq)
        && tokens
            .get(3)
            .is_some_and(|t| matches!(&t.kind, K::Ident(s) if s == "TileView"));
    Ok(match (tag, name) {
        (1, "shared") if context == C::Top => H::Shared,
        (2, "let") if tile_view => H::TileView,
        (3, "let") if !tile_view => H::Let,
        (4, "if_uniform") if !lane => H::UniformIf,
        (5, "for_uniform") if !lane => H::UniformFor,
        (6, "lane_if") => H::LaneIf,
        (6, "if") if lane => H::LaneIf,
        (7, "lane_for") => H::LaneFor,
        (7, "for") if lane => H::LaneFor,
        (11, "async_copy") if !lane => H::AsyncCopy,
        (14, "mma_tile") if !lane => H::MmaTile,
        (15, "copy_tile") if !lane && !sugar => H::CopyTile,
        (16, "copy_tile") if !lane && sugar => H::CopyTileSugar,
        (17, "frag_zero") if !lane => H::FragZero,
        (18, "mma_accum") if !lane && !sugar => H::MmaAccum,
        (19, "mma_accum") if !lane && sugar => H::MmaAccumSugar,
        (20, "frag_store") if !lane && !sugar => H::FragStore,
        (21, "frag_store") if !lane && sugar => H::FragStoreSugar,
        (22, "local") => H::Local,
        (23, "comptime_if") => H::ComptimeIf,
        (23, "comptime") if matches!(next, K::Ident(s) if s == "if") => H::ComptimeIf,
        (24, "comptime_for") => H::ComptimeFor,
        (24, "comptime") if matches!(next, K::Ident(s) if s == "for") => H::ComptimeFor,
        (25, "atomic_add") => H::AtomicAdd,
        (26, "vec_store") => H::VecStore,
        (27, "store") if *next == K::Lt => H::Store,
        (29, _) if *next == K::Eq => H::Assign,
        (30, _) if *next == K::LBracket => H::IndexedStore,
        _ => return Err(invalid("invalid block statement dispatch")),
    })
}

fn expected(site: &Token, what: &str) -> ParseError {
    ParseError::new(
        site.span,
        format!("expected {what}, found {}", site.kind.describe()),
    )
}

fn call(
    tokens: &[Token],
    context: C,
    tag: u32,
    name: &str,
    end: usize,
    args: &[[u32; 2]],
    issue: u32,
) -> Result<H, ParseError> {
    if context == C::Lane && tag != 28 {
        return Err(invalid("collective block reply in a lane"));
    }
    if tokens[1].kind != K::LParen {
        if issue == 4 && end == 1 && args.is_empty() {
            return Err(expected(&tokens[1], &K::LParen.describe()));
        }
        return Err(invalid("expected block call"));
    }
    let (head, close) = match (tag, name, args) {
        (9, "pdl_wait", []) => (H::PdlWait, 2),
        (10, "pdl_trigger", []) => (H::PdlTrigger, 2),
        (12, "async_commit", []) => (H::AsyncCommit, 2),
        (13, "async_wait", [[34, 2]]) => {
            let (pending, width) = resolve_async_wait(&tokens[2..])?;
            (H::AsyncWait(pending), 2 + width)
        }
        (28, "comment", [[35, 2]]) => {
            let K::String(text) = &tokens[2].kind else {
                return Err(invalid("invalid block comment text"));
            };
            (H::Comment(text.clone()), 3)
        }
        (28, "comment", []) if issue == 8 && end == 2 => {
            return Err(expected(&tokens[2], "comment text"));
        }
        (8, "sync", args) => sync(tokens, args, issue, end)?,
        _ => return Err(invalid("invalid block call arguments")),
    };
    if tokens[close].kind != K::RParen {
        // The constant evaluator may have stopped before the scanned range.
        if (tag == 13 && close < end) || (issue == 5 && close == end) {
            return Err(expected(&tokens[close], &K::RParen.describe()));
        }
        return Err(invalid("invalid block call end"));
    }
    if tokens[close + 1].kind != K::Semi && issue == 6 && end == close + 1 {
        return Err(expected(&tokens[end], &K::Semi.describe()));
    }
    if issue != 0 || end != close + 2 || tokens[close + 1].kind != K::Semi {
        return Err(invalid("invalid block call terminator"));
    }
    Ok(head)
}

fn sync(
    tokens: &[Token],
    args: &[[u32; 2]],
    issue: u32,
    end: usize,
) -> Result<(H, usize), ParseError> {
    // Resolve recognized arguments before reporting a later punctuation error.
    if (issue == 9 && args.is_empty() && end == 2) || (issue == 7 && args == [[31, 2]] && end == 3)
    {
        resolve_sync_scope(&tokens[2])?;
        return Err(expected(&tokens[end], &K::Comma.describe()));
    }
    if tokens.get(3).is_none_or(|t| t.kind != K::Comma) {
        return Err(invalid("missing barrier argument separator"));
    }
    let (kind, close) = match args {
        [[31, 2]] if issue == 10 && end == 4 => (None, 5),
        [[31, 2], [32, 4]] if tokens.get(5).is_some_and(|t| t.kind == K::Comma) => {
            if issue == 11 && end == 6 {
                (Some(&tokens[6]), 7)
            } else {
                (None, 6)
            }
        }
        [[31, 2], [32, 4]] => (None, 5),
        [[31, 2], [32, 4], [33, 6]] if tokens.len() > 6 && tokens[5].kind == K::Comma => {
            (Some(&tokens[6]), 7)
        }
        _ => return Err(invalid("invalid barrier arguments")),
    };
    let op = resolve_block_sync(&tokens[2], &tokens[4], kind)?;
    if close >= tokens.len() || matches!(issue, 10 | 11) {
        return Err(invalid("invalid barrier extent"));
    }
    Ok((H::Sync(op), close))
}
