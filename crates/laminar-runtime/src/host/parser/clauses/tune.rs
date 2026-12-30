//! Decode tuning parameters and postfix constraints from the version 13 grammar.

use laminar_core::dsl::{
    TuneBinOp, TuneConstraint, TuneExpr, TuneParam, TuneSpace, TuneUnaryOp, TuneValue,
};

use super::super::{K, ParseError, Token, invalid, segments::Cursor};

const OPEN: u32 = 1;
const CLOSE: u32 = 2;
const PARAM: u32 = 3;
const VALUE: u32 = 4;
const NEGATIVE: u32 = 5;
const DEFAULT: u32 = 6;
const WHERE: u32 = 7;
const LITERAL: u32 = 8;
const REFERENCE: u32 = 9;
const TARGET: u32 = 10;
const UNARY: u32 = 11;
const BINARY: u32 = 12;
const SEMI: u32 = 13;

pub(super) fn decode(
    tokens: &[Token],
    events: &[[u32; 2]],
    issue: u32,
    site: &Token,
) -> Result<TuneSpace, ParseError> {
    let mut cursor = Cursor {
        tokens,
        events,
        pos: 0,
        error: diagnostic(issue, site, tokens)?,
    };
    cursor.event(OPEN)?;
    cursor.expect(&K::LBrace)?;
    let mut space = TuneSpace::default();
    loop {
        match cursor.events.first().map(|e| e[0]) {
            Some(CLOSE) => break,
            Some(PARAM) => space.params.push(parameter(&mut cursor)?),
            Some(WHERE) => {
                if cursor.name(WHERE)? != "where" {
                    return Err(invalid("expected tune constraint keyword"));
                }
                let expr = constraint(&mut cursor, issue)?;
                space.constraints.push(TuneConstraint::new(expr));
            }
            _ => return Err(cursor.missing()),
        }
        cursor.event(SEMI)?;
        cursor.expect(&K::Semi)?;
    }
    cursor.event(CLOSE)?;
    cursor.expect(&K::RBrace)?;
    if issue != 0 || cursor.pos != tokens.len() || !cursor.events.is_empty() {
        return Err(invalid("trailing tune data"));
    }
    Ok(space)
}

fn parameter(cursor: &mut Cursor<'_>) -> Result<TuneParam, ParseError> {
    let name = cursor.name(PARAM)?;
    if name == "where" {
        return Err(invalid("unexpected tune parameter name"));
    }
    cursor.expect(&K::Ident("in".into()))?;
    cursor.expect(&K::LBracket)?;
    let mut values = Vec::new();
    while !cursor.consume(&K::RBracket) {
        values.push(value(cursor)?);
        if !cursor.consume(&K::Comma) {
            cursor.expect(&K::RBracket)?;
            break;
        }
    }
    let default = if matches!(cursor.events.first(), Some([DEFAULT, _])) {
        if cursor.name(DEFAULT)? != "default" {
            return Err(invalid("expected tune default keyword"));
        }
        Some(value(cursor)?)
    } else {
        None
    };
    Ok(TuneParam {
        name: name.to_owned(),
        values,
        default,
    })
}

fn value(cursor: &mut Cursor<'_>) -> Result<TuneValue, ParseError> {
    let negative = matches!(cursor.events.first(), Some([NEGATIVE, _]));
    if negative {
        cursor.event(NEGATIVE)?;
        cursor.expect(&K::Minus)?;
    } else {
        // A failed negative value consumes its sign before reporting the
        // missing integer. Only complete values produce events.
        if cursor.events.is_empty() && cursor.consume(&K::Minus) {
            return Err(cursor.missing());
        }
        cursor.event(VALUE)?;
    }
    let Some(token) = cursor.tokens.get(cursor.pos) else {
        return Err(invalid("incomplete tune value"));
    };
    cursor.pos += 1;
    literal(token, negative)
}

fn literal(token: &Token, negative: bool) -> Result<TuneValue, ParseError> {
    match &token.kind {
        K::Int(n) => {
            let value = i64::try_from(*n).map_err(|_| {
                let sign = if negative { "-" } else { "" };
                ParseError::new(
                    token.span,
                    format!("tune integer literal `{sign}{n}` overflows i64"),
                )
            })?;
            Ok(TuneValue::Int(if negative { -value } else { value }))
        }
        K::Ident(s) if !negative => Ok(match s.as_str() {
            "true" => TuneValue::Bool(true),
            "false" => TuneValue::Bool(false),
            _ => TuneValue::Ident(s.clone()),
        }),
        _ => Err(invalid("invalid tune literal")),
    }
}

// Each operand owns a contiguous source range. Folding an operator joins
// adjacent ranges, so the final span checks coverage without deciding precedence.
struct Operand {
    start: usize,
    end: usize,
    expr: TuneExpr,
}

fn constraint(cursor: &mut Cursor<'_>, issue: u32) -> Result<TuneExpr, ParseError> {
    let mut stack = Vec::new();
    while let Some((&[tag @ LITERAL..=BINARY, index], rest)) = cursor.events.split_first() {
        cursor.events = rest;
        let mut operand = fold(cursor.tokens, tag, index as usize, &mut stack)?;
        if operand.start < cursor.pos {
            return Err(invalid("tune event before constraint"));
        }
        while operand.start > cursor.pos
            && cursor.tokens[operand.start - 1].kind == K::LParen
            && cursor
                .tokens
                .get(operand.end)
                .is_some_and(|t| t.kind == K::RParen)
        {
            operand.start -= 1;
            operand.end += 1;
        }
        stack.push(operand);
    }
    // A syntax error can leave a partial stack. Literal conversions above
    // must still run first, since their overflow errors precede this failure.
    if cursor.events.is_empty() && matches!(issue, 8..=10) {
        return Err(cursor
            .error
            .take()
            .unwrap_or_else(|| invalid("missing tune diagnostic")));
    }
    let Some(value) = stack.pop() else {
        return Err(invalid("missing tune constraint"));
    };
    if !stack.is_empty() || value.start != cursor.pos {
        return Err(invalid("incomplete tune constraint"));
    }
    cursor.pos = value.end;
    Ok(value.expr)
}

fn fold(
    tokens: &[Token],
    tag: u32,
    pos: usize,
    stack: &mut Vec<Operand>,
) -> Result<Operand, ParseError> {
    let token = tokens
        .get(pos)
        .ok_or_else(|| invalid("tune event out of range"))?;
    let mut start = pos;
    let mut end = pos + 1;
    let expr = match (tag, &token.kind) {
        (LITERAL, K::Int(_)) => TuneExpr::lit(literal(token, false)?),
        (LITERAL, K::Ident(s)) if matches!(s.as_str(), "true" | "false") => {
            TuneExpr::lit(literal(token, false)?)
        }
        (REFERENCE, K::Ident(s)) if !matches!(s.as_str(), "true" | "false") => TuneExpr::param(s),
        (TARGET, K::Ident(s)) if s == "target" => {
            let [
                Token { kind: K::Dot, .. },
                Token {
                    kind: K::Ident(prop),
                    ..
                },
                ..,
            ] = &tokens[end..]
            else {
                return Err(invalid("invalid target property"));
            };
            end += 2;
            TuneExpr::target_prop(prop)
        }
        (UNARY | BINARY, kind) => {
            let rhs = stack
                .pop()
                .filter(|arg| arg.start == end)
                .ok_or_else(|| invalid("missing tune right operand"))?;
            end = rhs.end;
            if tag == UNARY {
                let op = match kind {
                    K::Bang => TuneUnaryOp::Not,
                    K::Minus => TuneUnaryOp::Neg,
                    _ => return Err(invalid("invalid unary tune operator")),
                };
                TuneExpr::unary(op, rhs.expr)
            } else {
                let lhs = stack
                    .pop()
                    .filter(|arg| arg.end == pos)
                    .ok_or_else(|| invalid("missing tune left operand"))?;
                start = lhs.start;
                TuneExpr::binary(binary(kind)?, lhs.expr, rhs.expr)
            }
        }
        _ => return Err(invalid("invalid tune constraint event")),
    };
    Ok(Operand { start, end, expr })
}

fn binary(kind: &K) -> Result<TuneBinOp, ParseError> {
    Ok(match kind {
        K::OrOr => TuneBinOp::Or,
        K::AndAnd => TuneBinOp::And,
        K::EqEq => TuneBinOp::Eq,
        K::BangEq => TuneBinOp::Ne,
        K::Lt => TuneBinOp::Lt,
        K::Le => TuneBinOp::Le,
        K::Gt => TuneBinOp::Gt,
        K::Ge => TuneBinOp::Ge,
        K::Plus => TuneBinOp::Add,
        K::Minus => TuneBinOp::Sub,
        K::Star => TuneBinOp::Mul,
        K::Slash => TuneBinOp::Div,
        K::Percent => TuneBinOp::Mod,
        _ => return Err(invalid("invalid binary tune operator")),
    })
}

fn diagnostic(
    issue: u32,
    site: &Token,
    tokens: &[Token],
) -> Result<Option<ParseError>, ParseError> {
    let found = &site.kind;
    let ident = matches!(found, K::Ident(_));
    let previous = tokens.last().map(|t| &t.kind);
    if issue > 1 && !matches!(tokens.first().map(|t| &t.kind), Some(K::LBrace)) {
        return Err(invalid("tune diagnostic outside block"));
    }
    let what = match issue {
        0 => return Ok(None),
        1 if tokens.is_empty() && *found != K::LBrace => "`{`",
        2 if matches!(previous, Some(K::LBrace | K::Semi)) && !ident && *found != K::RBrace => {
            "tune parameter name or `where`"
        }
        3 if matches!(previous, Some(K::Ident(s)) if s != "where")
            && !matches!(found, K::Ident(s) if s == "in") =>
        {
            "`in`"
        }
        4 if matches!(previous, Some(K::Ident(s)) if s == "in") && *found != K::LBracket => "`[`",
        5 if matches!(previous, Some(K::Int(_) | K::Ident(_))) && *found != K::RBracket => "`]`",
        6 if !matches!(found, K::Int(_) | K::Ident(_) | K::Minus) => {
            "tune value (integer, bool, or identifier)"
        }
        7 if previous == Some(&K::Minus) && !matches!(found, K::Int(_)) => {
            "negative integer tune value"
        }
        8 if !matches!(
            found,
            K::Ident(_) | K::Int(_) | K::LParen | K::Minus | K::Bang
        ) =>
        {
            "tune constraint expression"
        }
        9 if previous == Some(&K::Dot)
            && !ident
            && matches!(tokens, [.., Token {kind: K::Ident(s), ..}, _] if s == "target") =>
        {
            "target hardware property"
        }
        10 if *found != K::RParen => "`)`",
        11 if *found != K::Semi => "`;`",
        _ => return Err(invalid("inconsistent tune diagnostic")),
    };
    Ok(Some(ParseError::new(
        site.span,
        format!("expected {what}, found {}", found.describe()),
    )))
}
