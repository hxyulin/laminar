//! Version 13 parses the braced bodies of epilogue and tuning clauses.

mod tune;

use laminar_core::{
    dsl::{EpilogueOp, QuantEncoding},
    lang::parser::{ClauseRequest, ParsedClause, ParsedType, TypeRequest},
};

use super::{
    K, ParseError, Token, WordExecutable, invalid,
    segments::{Cursor, Reader},
    types,
};

impl WordExecutable {
    /// Read one clause after its keyword, through the matching closing brace.
    pub fn parse_clause(
        &self,
        tokens: &[Token],
        request: ClauseRequest,
    ) -> Result<(ParsedClause, usize), ParseError> {
        match request {
            ClauseRequest::Epilogue => self
                .parse_fragment(tokens, 28, epilogue)
                .map(|(ops, n)| (ParsedClause::Epilogue(ops), n)),
            ClauseRequest::Tune => self
                .parse_fragment(tokens, 29, tune::decode)
                .map(|(space, n)| (ParsedClause::Tune(space), n)),
        }
    }
}

const OPEN: u32 = 1;
const CLOSE: u32 = 2;
const OP: u32 = 3;
const BOUND: u32 = 4;
const NUMBER: u32 = 5;
const ENCODING: u32 = 6;
const SEMI: u32 = 7;

fn epilogue(
    tokens: &[Token],
    events: &[[u32; 2]],
    issue: u32,
    site: &Token,
) -> Result<Vec<EpilogueOp>, ParseError> {
    let mut reader = Reader::new(
        tokens,
        events,
        issue,
        site,
        diagnostic(issue, site, tokens)?,
    );
    reader.cursor.event(OPEN)?;
    reader.cursor.expect(&K::LBrace)?;
    let mut ops = Vec::new();
    while reader.peek() == Some(OP) {
        let name = reader.cursor.name(OP)?;
        reader.cursor.expect(&K::LParen)?;
        let op = match name {
            "scale_outer" => EpilogueOp::ScaleOuter,
            "add_residual" => EpilogueOp::AddResidual,
            "bias_add" => EpilogueOp::BiasAdd,
            "silu" => EpilogueOp::Silu,
            "silu_mul_gate" => EpilogueOp::SiluMulGate,
            "gelu" => EpilogueOp::Gelu,
            "relu2" => EpilogueOp::Relu2,
            "weighted_scatter_add" => EpilogueOp::WeightedScatterAdd,
            "split_k_atomic_add" => EpilogueOp::SplitKAtomicAdd,
            "quantize_out" => EpilogueOp::QuantizeOut(encoding(&mut reader)?),
            "clamp" => clamp(&mut reader.cursor)?,
            _ => return Err(reader.cursor.missing()),
        };
        reader.cursor.expect(&K::RParen)?;
        reader.cursor.event(SEMI)?;
        reader.cursor.expect(&K::Semi)?;
        ops.push(op);
    }
    reader.cursor.event(CLOSE)?;
    reader.cursor.expect(&K::RBrace)?;
    reader.finish()?;
    Ok(ops)
}

// Reuse the type decoder even for an incomplete argument. Its format or
// group size can already be invalid when a later delimiter is missing.
fn encoding(reader: &mut Reader<'_>) -> Result<QuantEncoding, ParseError> {
    let seg = reader.segment(ENCODING)?;
    let error = (seg.issue != 0)
        .then(|| types::diagnostic(seg.issue, seg.site, seg.tokens))
        .transpose()?;
    match types::decode(TypeRequest::Buffer, seg.tokens, 0, seg.events, error)? {
        ParsedType::Buffer(dtype, None) => Ok(dtype),
        _ => Err(invalid("expected an epilogue encoding")),
    }
}

fn clamp(cursor: &mut Cursor<'_>) -> Result<EpilogueOp, ParseError> {
    let (mut min, mut max) = (None, None);
    while matches!(cursor.events.first(), Some([BOUND, _])) {
        let key = cursor.name(BOUND)?;
        cursor.expect(&K::Eq)?;
        let field = match key {
            "min" => &mut min,
            "max" => &mut max,
            _ => return Err(cursor.missing()),
        };
        let negative = cursor.consume(&K::Minus);
        cursor.event(NUMBER)?;
        let number = match cursor.tokens[cursor.pos].kind {
            K::Int(n) => n as f64,
            K::Float(n) => n,
            _ => return Err(invalid("invalid clamp bound")),
        };
        cursor.pos += 1;
        let value = if negative { -number } else { number };
        if field.replace(value as f32).is_some() {
            return Err(cursor.missing());
        }
        if !cursor.consume(&K::Comma) {
            break;
        }
    }
    let (Some(min), Some(max)) = (min, max) else {
        return Err(cursor.missing());
    };
    Ok(EpilogueOp::Clamp { min, max })
}

fn diagnostic(
    issue: u32,
    site: &Token,
    tokens: &[Token],
) -> Result<Option<ParseError>, ParseError> {
    let found = &site.kind;
    let expected = |what: &str| format!("expected {what}, found {}", found.describe());
    let ident = matches!(found, K::Ident(_));
    let name = || match found {
        K::Ident(s) => Ok(s.as_str()),
        _ => Err(invalid("expected epilogue diagnostic identifier")),
    };
    let message = match issue {
        // The nested encoding decoder owns issues 7 through 10.
        0 | 7..=10 => return Ok(None),
        1 if tokens.is_empty() && *found != K::LBrace => expected("`{`"),
        2 if !ident && *found != K::RBrace => expected("epilogue op"),
        3 if *found != K::LParen => expected("`(`"),
        4 if *found != K::RParen => expected("`)`"),
        5 if *found != K::Semi => expected("`;`"),
        6 => format!("unknown epilogue op `{}`", name()?),
        11 if !ident && *found != K::RParen => expected("clamp bound (`min` or `max`)"),
        12 if *found != K::Eq => expected("`=`"),
        13 if !matches!(name()?, "min" | "max") => {
            format!(
                "unknown `clamp` argument `{}`; expected `min` or `max`",
                name()?
            )
        }
        14 | 15 if !matches!(found, K::Float(_) | K::Int(_)) => {
            expected(if issue == 14 { "min" } else { "max" })
        }
        16 | 17 if name()? == if issue == 16 { "min" } else { "max" } => {
            format!("duplicate field `{}`", name()?)
        }
        18 | 19 if name()? == "clamp" => {
            let field = if issue == 18 { "min" } else { "max" };
            format!("missing required field `{field}` in `clamp`")
        }
        _ => return Err(invalid("unknown or inconsistent epilogue diagnostic")),
    };
    Ok(Some(ParseError::new(site.span, message)))
}
