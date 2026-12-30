//! Decode completed inline target fields in order. An earlier duplicate or
//! overflowing min_sm must win over a later syntax error in a partial reply.

use laminar_core::dsl::{InlineTarget, PdlMode, SourceLoc};

use super::super::segments::Cursor;
use super::{CLOSE, INTRINSIC, K, KernelMember, OPEN, ParseError, Token, expected, invalid};

const END: u32 = 138;
const BACKEND: u32 = 157;
const ARCH: u32 = 158;
const MIN_SM: u32 = 159;
const PDL: u32 = 160;
const INCLUDES: u32 = 161;
const EXTENSIONS: u32 = 162;
const TARGET: u32 = 163;
const HELPER: u32 = 164;
const BODY: u32 = 165;

pub(super) fn decode(
    tokens: &[Token],
    events: &[[u32; 2]],
    issue: u32,
    site: &Token,
) -> Result<KernelMember, ParseError> {
    let mut cursor = Cursor {
        tokens,
        events,
        pos: 0,
        error: None,
    };
    if cursor.name(INTRINSIC)? != "intrinsic" {
        return Err(invalid("expected intrinsic keyword"));
    }
    if cursor.finished() && matches!(issue, 96 | 97) {
        return Err(diagnostic(issue, site, "", &[]));
    }
    let family = cursor.name(BACKEND)?;
    if !matches!(family, "cuda" | "cpu" | "vulkan" | "metal") {
        return Err(invalid("invalid intrinsic backend"));
    }
    let mut fields = Fields::default();
    if cursor.consume(&K::LParen) {
        while let Some(tag @ ARCH..=TARGET) = cursor.peek() {
            fields.option(family, tag, &mut cursor)?;
            if !cursor.consume(&K::Comma) {
                break;
            }
        }
        if cursor.events.is_empty() && matches!(issue, 3 | 5 | 6 | 17 | 98..=106) {
            return Err(diagnostic(issue, site, family, &tokens[cursor.pos..]));
        }
        cursor.expect(&K::RParen)?;
    }
    if issue == 69 && cursor.finished() {
        return Err(diagnostic(issue, site, family, &tokens[cursor.pos..]));
    }
    cursor.event(OPEN)?;
    cursor.expect(&K::LBrace)?;
    while let Some(tag @ (HELPER | BODY)) = cursor.peek() {
        cursor.event(tag)?;
        let key = cursor.token()?;
        let (name, slot) = match (tag, &key.kind) {
            (HELPER, K::Ident(s)) if s == "helper" => ("helper", &mut fields.helper),
            (BODY, K::Ident(s)) if s == "body" => ("body", &mut fields.body),
            _ => return Err(invalid("invalid intrinsic member")),
        };
        let value = cursor.string()?;
        cursor.expect(&K::Semi)?;
        set_once(slot, value, name, key)?;
    }
    if cursor.events.is_empty() && matches!(issue, 18 | 107..=110) {
        return Err(diagnostic(issue, site, family, &tokens[cursor.pos..]));
    }
    cursor.event(CLOSE)?;
    cursor.expect(&K::RBrace)?;
    if !cursor.finished() {
        return Err(invalid("trailing intrinsic data"));
    }
    match (issue, fields.body.take()) {
        (111, None) => Err(ParseError::new(
            site.span,
            "missing required field `body` in `intrinsic`",
        )),
        (0, Some(body)) => Ok(fields.finish(family, body)),
        _ => Err(invalid("inconsistent intrinsic body or diagnostic")),
    }
}

impl<'a> Cursor<'a> {
    fn finished(&self) -> bool {
        self.events.is_empty() && self.pos == self.tokens.len()
    }

    fn peek(&self) -> Option<u32> {
        self.events.first().map(|e| e[0])
    }

    fn token(&mut self) -> Result<&'a Token, ParseError> {
        let token = self
            .tokens
            .get(self.pos)
            .ok_or_else(|| invalid("incomplete intrinsic event"))?;
        self.pos += 1;
        Ok(token)
    }

    fn string(&mut self) -> Result<(String, u32), ParseError> {
        let token = self.token()?;
        let K::String(text) = &token.kind else {
            return Err(invalid("expected intrinsic string"));
        };
        Ok((
            text.clone(),
            u32::try_from(token.span.line).unwrap_or(u32::MAX),
        ))
    }

    fn strings(&mut self) -> Result<Vec<String>, ParseError> {
        self.expect(&K::LBracket)?;
        let mut values = Vec::new();
        while !self.consume(&K::RBracket) {
            values.push(self.string()?.0);
            if !self.consume(&K::Comma) {
                self.expect(&K::RBracket)?;
                break;
            }
        }
        // The event points one past the list and can coincide with EOF
        // if the next delimiter is missing.
        let Some((&[END, end], rest)) = self.events.split_first() else {
            return Err(invalid("missing intrinsic list boundary"));
        };
        if end as usize != self.pos {
            return Err(invalid("misplaced intrinsic list boundary"));
        }
        self.events = rest;
        Ok(values)
    }
}

fn option_tag(family: &str, key: &str) -> Option<u32> {
    match (family, key) {
        (_, "arch") => Some(ARCH),
        ("cuda", "min_sm") => Some(MIN_SM),
        ("cuda", "pdl") => Some(PDL),
        ("cuda" | "cpu", "includes") => Some(INCLUDES),
        ("vulkan", "ext" | "extensions") => Some(EXTENSIONS),
        ("cpu", "target") => Some(TARGET),
        _ => None,
    }
}

#[derive(Default)]
struct Fields {
    arch: Option<String>,
    min_sm: Option<u32>,
    pdl: Option<PdlMode>,
    includes: Option<Vec<String>>,
    extensions: Option<Vec<String>>,
    target_attr: Option<String>,
    helper: Option<(String, u32)>,
    body: Option<(String, u32)>,
}

impl Fields {
    fn option(
        &mut self,
        family: &str,
        tag: u32,
        cursor: &mut Cursor<'_>,
    ) -> Result<(), ParseError> {
        cursor.event(tag)?;
        let key = cursor.token()?;
        let K::Ident(name) = &key.kind else {
            return Err(invalid("expected intrinsic option name"));
        };
        cursor.expect(&K::Eq)?;
        if option_tag(family, name) != Some(tag) {
            return Err(invalid("inconsistent intrinsic option"));
        }
        match tag {
            ARCH => set_once(&mut self.arch, cursor.string()?.0, name, key),
            MIN_SM => {
                let token = cursor.token()?;
                let K::Int(n) = token.kind else {
                    return Err(invalid("invalid min_sm value"));
                };
                let n = u32::try_from(n).map_err(|_| {
                    ParseError::new(token.span, format!("min_sm value `{n}` overflows u32"))
                })?;
                set_once(&mut self.min_sm, n, name, key)
            }
            PDL => {
                let K::Ident(mode) = &cursor.token()?.kind else {
                    return Err(invalid("expected intrinsic pdl mode"));
                };
                let mode = match mode.as_str() {
                    "manual" => PdlMode::Manual,
                    "auto" | "true" => PdlMode::Auto,
                    "off" | "false" => PdlMode::Off,
                    _ => return Err(invalid("invalid intrinsic pdl value")),
                };
                set_once(&mut self.pdl, mode, name, key)
            }
            INCLUDES => set_once(&mut self.includes, cursor.strings()?, name, key),
            EXTENSIONS => set_once(&mut self.extensions, cursor.strings()?, "ext", key),
            TARGET => set_once(&mut self.target_attr, cursor.string()?.0, name, key),
            _ => Err(invalid("invalid intrinsic option")),
        }
    }

    fn finish(self, family: &str, (body_code, line): (String, u32)) -> KernelMember {
        let key = self.arch.unwrap_or_else(|| family.to_owned());
        let (helper_code, helper_line) = self
            .helper
            .map_or((String::new(), None), |(s, n)| (s, Some(n)));
        let source_loc = SourceLoc {
            file: None,
            helper_line,
            body_line: Some(line),
        };
        let target = match family {
            "cuda" => InlineTarget::CudaPtx {
                min_sm: self.min_sm.unwrap_or(89),
                includes: self.includes.unwrap_or_default(),
                helper_code,
                body_code,
                uses_pdl: matches!(self.pdl, Some(PdlMode::Manual | PdlMode::Auto)),
                pdl_mode: self.pdl.filter(|mode| *mode == PdlMode::Manual),
                source_loc,
            },
            "metal" => InlineTarget::MetalMsl {
                helper_code,
                body_code,
                source_loc,
            },
            "vulkan" => InlineTarget::VulkanGlsl {
                extensions: self.extensions.unwrap_or_default(),
                helper_code,
                body_code,
            },
            _ => InlineTarget::CpuSimd {
                target_attr: self.target_attr,
                includes: self.includes.unwrap_or_default(),
                helper_code,
                body_code,
            },
        };
        KernelMember::Intrinsic { key, target }
    }
}

fn set_once<T>(slot: &mut Option<T>, value: T, name: &str, key: &Token) -> Result<(), ParseError> {
    if slot.is_some() {
        return Err(ParseError::new(
            key.span,
            format!("duplicate field `{name}`"),
        ));
    }
    *slot = Some(value);
    Ok(())
}

// The last unfinished option or member emits no event. Check that the
// diagnostic belongs to that tail before attaching it to the original token.
fn diagnostic(issue: u32, site: &Token, family: &str, tail: &[Token]) -> ParseError {
    let key = match tail.first().map(|t| &t.kind) {
        Some(K::Ident(name)) => name.as_str(),
        _ => "",
    };
    let assignment = !key.is_empty() && tail.get(1).is_some_and(|t| t.kind == K::Eq);
    let option = option_tag(family, key);
    let list = assignment && tail.get(2).is_some_and(|t| t.kind == K::LBracket);
    let scalar = assignment && tail.len() == 2;
    let found = &site.kind;
    let code =
        matches!(key, "body" | "helper") && tail.len() == 2 && matches!(tail[1].kind, K::String(_));
    let list_value = list && !matches!(found, K::String(_) | K::RBracket);
    let what = match issue {
        3 if tail.is_empty() && *found != K::RParen => "`)`",
        5 if scalar && matches!(option, Some(INCLUDES | EXTENSIONS)) && *found != K::LBracket => {
            "`[`"
        }
        6 if list && matches!(option, Some(INCLUDES | EXTENSIONS)) && *found != K::RBracket => {
            "`]`"
        }
        17 if !key.is_empty() && tail.len() == 1 && *found != K::Eq => "`=`",
        18 if code && *found != K::Semi => "`;`",
        69 if tail.is_empty() && *found != K::LBrace => "`{`",
        96 if !matches!(found, K::Ident(_)) => {
            "intrinsic backend (`cuda`, `metal`, `vulkan`, or `cpu`)"
        }
        98 if tail.is_empty() && !matches!(found, K::Ident(_) | K::RParen) => {
            return expected(site, &format!("{family} intrinsic option"));
        }
        99 if scalar && option.is_none() => {
            return ParseError::new(
                site.span,
                format!("unknown `intrinsic {family}` option `{key}`"),
            );
        }
        100 if scalar && option == Some(ARCH) && !matches!(found, K::String(_)) => "arch key",
        101 if scalar && option == Some(MIN_SM) && !matches!(found, K::Int(_)) => "min_sm",
        102 if scalar && option == Some(PDL) && !matches!(found, K::Ident(_)) => {
            "pdl mode (`manual`, `auto`, `off`, `true`, `false`)"
        }
        104 if list_value && option == Some(INCLUDES) => "include header",
        105 if list_value && option == Some(EXTENSIONS) => "GLSL extension name",
        106 if scalar && option == Some(TARGET) && !matches!(found, K::String(_)) => {
            "CPU target attribute"
        }
        107 if tail.is_empty() && !matches!(found, K::Ident(_) | K::RBrace) => {
            "intrinsic member (`helper` or `body`)"
        }
        109 if key == "helper" && tail.len() == 1 && !matches!(found, K::String(_)) => {
            "helper code string"
        }
        110 if key == "body" && tail.len() == 1 && !matches!(found, K::String(_)) => {
            "body code string"
        }
        97 | 108 if tail.is_empty() => return unknown(issue, site),
        103 if scalar && option == Some(PDL) => return unknown(issue, site),
        _ => return invalid("unexpected intrinsic diagnostic"),
    };
    expected(site, what)
}

fn unknown(issue: u32, site: &Token) -> ParseError {
    let K::Ident(name) = &site.kind else {
        return invalid("invalid intrinsic diagnostic");
    };
    let message = match issue {
        97 if !matches!(name.as_str(), "cuda" | "cpu" | "vulkan" | "metal") => format!(
            "unknown intrinsic backend `{name}`; expected `cuda`, `metal`, `vulkan`, or `cpu`"
        ),
        103 if !matches!(name.as_str(), "off" | "auto" | "manual" | "true" | "false") => {
            format!(
                "invalid `pdl` mode `{name}`; expected `manual`, `auto`, `off`, `true`, or `false`"
            )
        }
        108 if !matches!(name.as_str(), "helper" | "body") => {
            format!("unknown intrinsic member `{name}`; expected `helper` or `body`")
        }
        _ => return invalid("invalid intrinsic diagnostic"),
    };
    ParseError::new(site.span, message)
}
