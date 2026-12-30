//! Adapt the checked token stream to the module parser in `host/compiler/parser.lam`.

mod assemble;
mod barriers;
mod bindings;
mod block_exprs;
mod block_flow;
mod block_helpers;
mod block_memory;
mod block_tiles;
mod block_views;
mod blocks;
mod bodies;
mod clauses;
mod declarations;
mod definitions;
mod descriptors;
mod expand;
mod graph;
mod inline;
mod inline_plan;
mod kernels;
mod limits;
mod rules;
mod scalars;
mod schedules;
mod segments;
mod specialize;
mod specs;
mod text;
mod tiles;
mod typecheck;
mod types;
mod uniform;
mod values;

use laminar_core::lang::{
    ParseError, PreludeDef, Span, V2Registry,
    host::WordLimits,
    lexer::{Token, TokenKind as K},
    parser::{ItemKind, ModuleItem, ModuleItems},
};

use super::WordExecutable;

const PARSER_VERSION: u32 = 38;
const START: Span = Span { line: 1, col: 1 };
const INITIAL_WINDOW: usize = 16;
const PARSER_LIMITS: WordLimits = WordLimits {
    steps: 1_000_000_000,
    words: 16 * 1024 * 1024,
};

impl WordExecutable {
    /// Parse module directives and preludes with a saved Laminar parser.
    /// Syntax errors stay indexed by keyword until the dispatcher reaches them.
    /// Execution failures and invalid replies stop import discovery immediately.
    pub fn parse_module_items(&self, tokens: &[Token]) -> Result<ModuleItems, ParseError> {
        let input = encode(&[], before_eof(tokens)?)?;
        let reply = self.run_parser(&input)?;
        decode(tokens, &reply)
    }

    /// Probe a saved parser with an empty module before selecting its grammar.
    pub fn parser_version(&self) -> Result<u32, ParseError> {
        match self.run_parser(&[0])?.as_slice() {
            [version @ 1..=PARSER_VERSION] => Ok(*version),
            _ => Err(invalid("expected an empty module and a known version")),
        }
    }

    /// Versions two and later support type and dimension requests.
    pub fn supports_type_parsing(&self) -> Result<bool, ParseError> {
        Ok(self.parser_version()? >= 2)
    }

    /// Ask the version 10 parser which grammar handles the next declaration.
    /// The offset points past leading attributes, relative to this token slice.
    pub fn route_item(&self, tokens: &[Token]) -> Result<(ItemKind, usize), ParseError> {
        let body = before_eof(tokens)?;
        let mut limit = body.len().min(INITIAL_WINDOW);
        loop {
            let input = encode(&[255, 21], &body[..limit])?;
            let reply = self.run_parser(&input)?;
            let &[10, tag, keyword, last] = reply.as_slice() else {
                return Err(invalid("invalid item route header"));
            };
            let kind = *ROUTES
                .get(tag as usize)
                .ok_or_else(|| invalid("unknown item route"))?;
            let (keyword, last) = (keyword as usize, last as usize);
            if keyword > last || last > limit {
                return Err(invalid("invalid item route offsets"));
            }
            // A qualifier or generic parameter list can run past the window
            // even when the opening keyword fits entirely inside it.
            if last == limit && limit < body.len() {
                limit = body.len().min(limit.saturating_mul(2));
                continue;
            }
            if !valid_route(kind, &tokens[..keyword], &tokens[keyword..=last]) {
                return Err(invalid("inconsistent item route"));
            }
            return Ok((kind, keyword));
        }
    }

    // A synthetic EOF avoids copying an entire file for each fragment. Any
    // result that reaches it may change with more lookahead, even a success.
    fn parse_fragment<T>(
        &self,
        tokens: &[Token],
        mode: u8,
        decode: impl FnOnce(&[Token], &[[u32; 2]], u32, &Token) -> Result<T, ParseError>,
    ) -> Result<(T, usize), ParseError> {
        let body = before_eof(tokens)?;
        let mut limit = body.len().min(INITIAL_WINDOW);
        loop {
            let input = encode(&[255, mode], &body[..limit])?;
            let reply = self.run_parser(&input)?;
            let (position, issue, site, payload) = fragment_header(mode, &reply)?;
            let end = position as usize;
            let (events, tail) = payload.as_chunks::<2>();
            if !tail.is_empty() || end > limit || site > position || (issue == 0 && end == 0) {
                return Err(invalid(
                    "invalid fragment length, error site or truncated event",
                ));
            }
            // Qualified names and uniform function signatures use two tokens
            // of lookahead, so the first colon or qualifier may precede EOF.
            if limit < body.len()
                && (end == limit
                    || ((16..=19).contains(&mode) && end + 1 == limit)
                    || ((45..=74).contains(&mode) && limit - end <= 3))
            {
                limit = body.len().min(limit.saturating_mul(2));
                continue;
            }
            let parsed = decode(&tokens[..end], events, issue, &tokens[site as usize])?;
            return Ok((parsed, end));
        }
    }

    fn run_parser(&self, input: &[u8]) -> Result<Vec<u32>, ParseError> {
        self.run_with_limits(input, PARSER_LIMITS)
            .map_err(|err| ParseError::new(START, format!("running Laminar parser: {err}")))
    }
}

// Earlier snapshots use different reply versions and diagnostic sites for
// each fragment. Validate the header before inspecting the event payload.
fn fragment_header(mode: u8, reply: &[u32]) -> Result<(u32, u32, u32, &[u32]), ParseError> {
    Ok(match (mode, reply) {
        (1..=4, [2, position, issue, rest @ ..]) | (8..=10, [4, position, issue, rest @ ..]) => {
            (*position, *issue, *position, rest)
        }
        (5..=7, [3, position, issue, site, rest @ ..]) if *issue != 0 || *site == 0 => {
            (*position, *issue, *site, rest)
        }
        (11..=12, [5, position, issue, site, rest @ ..])
        | (20, [9, position, issue, site, rest @ ..])
        | (13, [6, position, issue, site, rest @ ..])
            if match *issue {
                0 => *site == 0,
                63 => mode != 12 && site < position,
                _ => site == position,
            } =>
        {
            (*position, *issue, *site, rest)
        }
        (14 | 15, [7, position, issue, site, rest @ ..])
            if match *issue {
                0 => *site == 0,
                23 if mode == 15 => site <= position,
                1..=27 => site == position,
                _ => false,
            } =>
        {
            (*position, *issue, *site, rest)
        }
        (16..=19, [8, position, issue, site, rest @ ..])
            if match *issue {
                0 => *site == 0,
                1..=10 | 14..=16 | 28..=47 => site == position,
                _ => false,
            } =>
        {
            (*position, *issue, *site, rest)
        }
        (22..=23, [11, position, issue, site, rest @ ..])
            if match *issue {
                0 => *site == 0,
                99 if mode == 23 => position.checked_sub(2) == Some(*site),
                111 if mode == 23 => *site == 1,
                _ => site == position,
            } =>
        {
            (*position, *issue, *site, rest)
        }
        (28 | 29, [13, position, issue, site, rest @ ..])
            if match *issue {
                0 => *site == 0,
                6 | 13 if mode == 28 => position.checked_sub(2) == Some(*site),
                16..=19 if mode == 28 => site < position,
                _ => site == position,
            } =>
        {
            (*position, *issue, *site, rest)
        }
        (30 | 31, [14, position, issue, site, rest @ ..])
        | (39..=44, [16, position, issue, site, rest @ ..])
        | (45, [17, position, issue, site, rest @ ..])
        | (54..=59, [19, position, issue, site, rest @ ..])
        | (60..=65, [20, position, issue, site, rest @ ..])
        | (66..=71, [21, position, issue, site, rest @ ..])
        | (72..=74, [22, position, issue, site, rest @ ..])
            if (*issue == 0 && *site == 0) || (*issue != 0 && site == position) =>
        {
            (*position, *issue, *site, rest)
        }
        (46..=53, [18, position, issue, site, rest @ ..])
            if match *issue {
                0 => *site == 0,
                29 => mode == 48 && position.checked_sub(3) == Some(*site),
                _ => site == position,
            } =>
        {
            (*position, *issue, *site, rest)
        }
        (32..=38, [15, position, issue, site, rest @ ..])
            if match *issue {
                0 => *site == 0,
                21 if mode == 38 => position.checked_sub(2) == Some(*site),
                _ => site == position,
            } =>
        {
            (*position, *issue, *site, rest)
        }
        _ => return Err(invalid("invalid fragment header")),
    })
}

fn before_eof(tokens: &[Token]) -> Result<&[Token], ParseError> {
    match tokens.split_last() {
        Some((Token { kind: K::Eof, .. }, body)) => Ok(body),
        _ => Err(ParseError::new(START, "missing final EOF token")),
    }
}

// A fragment dimension and a comptime codec field accept different suffixes.
// A hex literal arrives from the lexer as 0 followed by an adjacent identifier.
fn suffix(previous: &Token, name: &str, span: Span, codec: bool) -> Option<u8> {
    let K::Int(n) = previous.kind else {
        return None;
    };
    if previous.span.line != span.line {
        return None;
    }
    match name {
        "u" | "u32" | "u64" => Some(37),
        "usize" => Some(38),
        "i" | "i32" | "i64" => Some(39),
        _ if codec
            && n == 0
            && name.starts_with(['x', 'X'])
            && previous.span.col.checked_add(1) == Some(span.col) =>
        {
            Some(39)
        }
        _ => None,
    }
}

// Same tag numbers as the general lexer. Identifiers are the only payload
// needed by the parser. String values and source locations stay in tokens.
fn encode(prefix: &[u8], tokens: &[Token]) -> Result<Vec<u8>, ParseError> {
    encode_with_registry(prefix, tokens, None)
}

// Scalar requests use tags 40–44 to carry information the ordinary token
// stream drops. Only a registered call keeps its identifier payload.
fn encode_with_registry(
    prefix: &[u8],
    tokens: &[Token],
    scalars: Option<&V2Registry>,
) -> Result<Vec<u8>, ParseError> {
    let mut input = Vec::with_capacity(prefix.len() + tokens.len() + 1);
    input.extend_from_slice(prefix);
    let definitions = matches!(prefix, [255, 14..=19]);
    let codec = prefix == [255, 15];
    let block_expr = matches!(prefix, [255, 45..=74]);
    for (index, token) in tokens.iter().enumerate() {
        let tag = match &token.kind {
            K::Eof => return Err(ParseError::new(token.span, "early EOF token")),
            K::Ident(name) => {
                validate_identifier(name, token.span)?;
                if definitions
                    && index > 0
                    && let Some(tag) = suffix(&tokens[index - 1], name, token.span, codec)
                {
                    input.push(tag);
                    continue;
                }
                if index > 0
                    && ((scalars.is_some()
                        && scalars::suffix(&tokens[index - 1], name, token.span))
                        || (block_expr
                            && block_exprs::suffix(&tokens[index - 1], name, token.span)))
                {
                    input.push(42);
                    continue;
                }
                let callable =
                    scalars.is_some_and(|registry| scalars::registered(&tokens[index..], registry));
                input.push(if callable { 40 } else { 1 });
                input.extend_from_slice(name.as_bytes());
                input.push(0);
                continue;
            }
            K::Int(0) if scalars.is_some() => 41,
            K::Int(_) => 2,
            K::Float(_) => 3,
            K::String(_) => 4,
            K::Hash => 5,
            K::LBracket => 6,
            K::RBracket => 7,
            K::LParen => 8,
            K::RParen => 9,
            K::LBrace => 10,
            K::RBrace => 11,
            K::Comma => 12,
            K::Colon => 13,
            K::Semi => 14,
            K::Eq => 15,
            K::Plus => 16,
            K::Minus => 17,
            K::Star => 18,
            K::Slash => 19,
            K::Percent => 20,
            K::Dot => 21,
            K::Bang => 22,
            K::EqEq => 23,
            K::BangEq => 24,
            // Preserve two token offsets and mark only the first of a pair.
            K::Lt | K::Gt
                if (scalars.is_some() || block_expr)
                    && scalars::shift(&tokens[index..])
                    && !matches!(input.last(), Some(43 | 44)) =>
            {
                if token.kind == K::Lt {
                    43
                } else {
                    44
                }
            }
            K::Lt => 25,
            K::Le => 26,
            K::Gt => 27,
            K::Ge => 28,
            K::AndAnd => 29,
            K::OrOr => 30,
            K::Amp => 31,
            K::Pipe => 32,
            K::Caret => 33,
            K::Arrow => 34,
            K::FatArrow => 35,
            K::Question => 36,
        };
        input.push(tag);
    }
    input.push(0);
    Ok(input)
}

fn validate_identifier(name: &str, span: Span) -> Result<(), ParseError> {
    if name.is_empty()
        || name.as_bytes()[0].is_ascii_digit()
        || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
    {
        return Err(ParseError::new(span, "invalid identifier token"));
    }
    Ok(())
}

fn invalid(reason: &str) -> ParseError {
    ParseError::new(START, format!("invalid Laminar parser reply: {reason}"))
}

const ROUTES: [ItemKind; 12] = [
    ItemKind::Unknown,
    ItemKind::Mod,
    ItemKind::Import,
    ItemKind::Prelude,
    ItemKind::Alias,
    ItemKind::Function,
    ItemKind::Codec,
    ItemKind::Template,
    ItemKind::Export,
    ItemKind::Kernel,
    ItemKind::Graph,
    ItemKind::Rewrite,
];

// Check the reported endpoints against the original tokens. The Laminar
// scanner owns nested brackets, generic arguments and delimiter depth.
fn valid_route(kind: ItemKind, attrs: &[Token], examined: &[Token]) -> bool {
    let keyword = &examined[0].kind;
    if !kind.matches_keyword(keyword) {
        return false;
    }
    if !attrs.is_empty()
        && (attrs[0].kind != K::Hash
            || attrs.get(1).is_none_or(|t| t.kind != K::LBracket)
            || (*keyword != K::Eof && attrs.last().is_none_or(|t| t.kind != K::RBracket)))
    {
        return false;
    }
    let K::Ident(name) = keyword else {
        return if *keyword == K::Hash {
            examined.len() == 2 && examined[1].kind != K::LBracket
        } else {
            examined.len() == 1
        };
    };
    match name.as_str() {
        "uniform" | "comptime" | "for" => {
            examined.len() == 2
                && match (kind, &examined[1].kind) {
                    (ItemKind::Function, K::Ident(second)) => second == "fn",
                    (ItemKind::Export, K::Ident(second)) => matches!(
                        (name.as_str(), second.as_str()),
                        ("comptime", "if") | ("for", "comptime")
                    ),
                    (ItemKind::Unknown, _) => true,
                    _ => false,
                }
        }
        "kernel" => valid_kernel_route(kind, &examined[1..]),
        _ => examined.len() == 1,
    }
}

fn valid_kernel_route(kind: ItemKind, tail: &[Token]) -> bool {
    let Some((name, rest)) = tail.split_first() else {
        return false;
    };
    if !matches!(name.kind, K::Ident(_)) {
        return kind == ItemKind::Kernel && rest.is_empty();
    }
    let Some((open, args)) = rest.split_first() else {
        return false;
    };
    if open.kind != K::Lt {
        return kind == ItemKind::Kernel && args.is_empty();
    }
    match (kind, args.last().map(|t| &t.kind)) {
        (ItemKind::Kernel, Some(K::Gt | K::Eof)) => true,
        (ItemKind::Template, Some(K::Ident(marker))) => {
            matches!(marker.as_str(), "comptime" | "dtype" | "Codec")
        }
        _ => false,
    }
}

fn decode(tokens: &[Token], reply: &[u32]) -> Result<ModuleItems, ParseError> {
    let [1..=PARSER_VERSION, payload @ ..] = reply else {
        return Err(invalid("missing or unsupported version"));
    };
    let (records, tail) = payload.as_chunks::<4>();
    if !tail.is_empty() {
        return Err(invalid("truncated item"));
    }
    let mut items = ModuleItems::new();
    for &[kind, start, position, issue] in records {
        let (start, position) = (start as usize, position as usize);
        if items
            .last_key_value()
            .is_some_and(|(&prev, _)| prev >= start)
        {
            return Err(invalid("duplicate or out-of-order keyword"));
        }
        let Some((first, fields)) = tokens.get(start..position).and_then(<[Token]>::split_first)
        else {
            return Err(invalid("invalid token range"));
        };
        let keyword = match kind {
            1 => "mod",
            2 => "import",
            3 => "prelude",
            _ => return Err(invalid("unknown item kind")),
        };
        if !matches!(&first.kind, K::Ident(name) if name == keyword) {
            return Err(invalid("incorrect keyword"));
        }
        let result = if issue == 0 {
            Ok(item(kind, fields)?)
        } else {
            let token = tokens
                .get(position)
                .ok_or_else(|| invalid("invalid error position"))?;
            let message = diagnostic(kind, issue, position - start, &token.kind)?;
            Err(ParseError::new(token.span, message))
        };
        items.insert(start, result);
    }
    Ok(items)
}

fn valid_backend(backend: &str) -> bool {
    matches!(backend, "cuda" | "metal" | "vulkan" | "cpu")
}

// Read all names, paths and code from the checked token stream, never
// from arbitrary strings supplied by the parser.
fn item(kind: u32, fields: &[Token]) -> Result<ModuleItem, ParseError> {
    let ident = |t: &Token| match &t.kind {
        K::Ident(value) => Ok(value.clone()),
        _ => Err(invalid("expected identifier token")),
    };
    let string = |t: &Token| match &t.kind {
        K::String(value) => Ok(value.clone()),
        _ => Err(invalid("expected string token")),
    };
    match (kind, fields) {
        (1, [name, semi]) if semi.kind == K::Semi => Ok(ModuleItem::Mod(ident(name)?)),
        (2, [path, semi]) if semi.kind == K::Semi => Ok(ModuleItem::Import(string(path)?)),
        (3, [backend, name, left, code, semi, right])
            if left.kind == K::LBrace && semi.kind == K::Semi && right.kind == K::RBrace =>
        {
            let backend = ident(backend)?;
            if !valid_backend(&backend) {
                return Err(invalid("invalid prelude backend"));
            }
            Ok(ModuleItem::Prelude(PreludeDef {
                backend,
                name: ident(name)?,
                code: string(code)?,
            }))
        }
        _ => Err(invalid("incorrect item shape")),
    }
}

fn diagnostic(kind: u32, issue: u32, offset: usize, found: &K) -> Result<String, ParseError> {
    let expected = match (kind, issue, offset, found) {
        (1, 1, 1, _) if !matches!(found, K::Ident(_)) => "module name",
        (2, 2, 1, _) if !matches!(found, K::String(_)) => "import path",
        (1 | 2, 3, 2, _) | (3, 3, 5, _) if *found != K::Semi => "`;`",
        (3, 4, 1, _) if !matches!(found, K::Ident(_)) => {
            "prelude backend (`cuda`, `metal`, `vulkan`, or `cpu`)"
        }
        (3, 5, 1, K::Ident(backend)) if !valid_backend(backend) => {
            return Ok(format!(
                "unknown prelude backend `{backend}`; expected `cuda`, `metal`, `vulkan`, or `cpu`"
            ));
        }
        (3, 6, 2, _) if !matches!(found, K::Ident(_)) => "prelude name",
        (3, 7, 3, _) if *found != K::LBrace => "`{`",
        (3, 8, 4, _) if !matches!(found, K::String(_)) => "prelude code string",
        (3, 9, 6, _) if *found != K::RBrace => "`}`",
        _ => return Err(invalid("invalid diagnostic")),
    };
    Ok(format!("expected {expected}, found {}", found.describe()))
}
