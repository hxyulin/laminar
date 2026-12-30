//! Decode declaration events from the version three Laminar parser.

use laminar_core::{
    dsl::{KernelArgSpec, MemLayout, OccupancyContract, PdlPolicy, PdlTrigger},
    lang::{
        DimParam,
        parser::{
            DeclarationRequest, KernelAttrs, KernelParameter, ParsedDeclaration, ParsedType,
            TypeRequest, default_read_only, lam_scalar_to_c_type, parse_arg_role,
        },
    },
};

use super::{K, ParseError, Token, WordExecutable, invalid, types};

impl WordExecutable {
    /// Parse consecutive attributes, a kernel parameter list or symbolic dimensions.
    /// The returned count includes the closing delimiter but excludes EOF.
    pub fn parse_declaration(
        &self,
        tokens: &[Token],
        request: DeclarationRequest,
    ) -> Result<(ParsedDeclaration, usize), ParseError> {
        let mode = match request {
            DeclarationRequest::Attributes => 5,
            DeclarationRequest::Parameters => 6,
            DeclarationRequest::Dimensions => 7,
        };
        self.parse_fragment(tokens, mode, |prefix, events, issue, site| {
            decode(request, prefix, events, issue, site)
        })
    }
}

pub(super) fn decode(
    request: DeclarationRequest,
    prefix: &[Token],
    events: &[[u32; 2]],
    issue: u32,
    site: &Token,
) -> Result<ParsedDeclaration, ParseError> {
    let (open, close) = match request {
        DeclarationRequest::Attributes => (K::Hash, K::RBracket),
        DeclarationRequest::Parameters => (K::LParen, K::RParen),
        DeclarationRequest::Dimensions => (K::Lt, K::Gt),
    };
    let error = if issue == 0 {
        None
    } else {
        check_error(request, issue, events, prefix.len())?;
        Some(diagnostic(issue, site, prefix)?)
    };
    if error.is_none()
        && (prefix.first().is_none_or(|t| t.kind != open)
            || prefix.last().is_none_or(|t| t.kind != close))
    {
        return Err(invalid("invalid declaration extent"));
    }
    let mut decoder = Decoder {
        tokens: prefix,
        events,
        floor: 0,
        error,
    };
    let parsed = match request {
        DeclarationRequest::Attributes => ParsedDeclaration::Attributes(decoder.attributes()?),
        DeclarationRequest::Parameters => ParsedDeclaration::Parameters(decoder.parameters()?),
        DeclarationRequest::Dimensions => ParsedDeclaration::Dimensions(decoder.dimensions()?),
    };
    if let Some(err) = decoder.error {
        return Err(err);
    }
    if !decoder.events.is_empty() {
        return Err(invalid("trailing declaration events"));
    }
    decoder.check_gap(prefix.len())?;
    Ok(parsed)
}

struct Decoder<'a> {
    tokens: &'a [Token],
    events: &'a [[u32; 2]],
    floor: usize,
    // Apply earlier numeric and encoding conversions before later syntax errors.
    error: Option<ParseError>,
}

fn ident(token: &Token) -> Result<&str, ParseError> {
    if let K::Ident(name) = &token.kind {
        Ok(name)
    } else {
        Err(invalid("expected declaration identifier"))
    }
}

fn number<T: TryFrom<u64>>(token: &Token, field: &str) -> Result<T, ParseError> {
    let K::Int(n) = token.kind else {
        return Err(invalid("expected declaration integer"));
    };
    T::try_from(n).map_err(|_| {
        ParseError::new(
            token.span,
            format!(
                "{field} value `{n}` overflows {}",
                std::any::type_name::<T>()
            ),
        )
    })
}

fn optional_number(token: &Token, field: &str) -> Result<Option<u32>, ParseError> {
    if matches!(&token.kind, K::Ident(name) if name == "none") {
        Ok(None)
    } else {
        number(token, field).map(Some)
    }
}

impl<'a> Decoder<'a> {
    fn next(&self) -> Option<u32> {
        self.events.first().map(|event| event[0])
    }

    // Between data events only delimiters may be skipped. Keywords that are
    // implied by a tag (e.g. "param") are checked separately by take().
    fn check_gap(&self, end: usize) -> Result<(), ParseError> {
        let gap = self
            .tokens
            .get(self.floor..end)
            .ok_or_else(|| invalid("misplaced declaration event"))?;
        if gap.iter().any(|t| {
            !matches!(
                t.kind,
                K::Hash
                    | K::LBracket
                    | K::RBracket
                    | K::LParen
                    | K::RParen
                    | K::Lt
                    | K::Gt
                    | K::Comma
                    | K::Colon
                    | K::Eq
            )
        }) {
            return Err(invalid("incomplete declaration coverage"));
        }
        Ok(())
    }

    fn take(&mut self, tag: u32) -> Result<&'a Token, ParseError> {
        let Some((&[kind, index], rest)) = self.events.split_first() else {
            return Err(self
                .error
                .take()
                .unwrap_or_else(|| invalid("missing declaration event")));
        };
        let i = index as usize;
        let Some(token) = self.tokens.get(i).filter(|_| kind == tag) else {
            return Err(invalid("unexpected declaration event or index"));
        };
        let key = match tag {
            18 => "doc",
            19 => "entry",
            20 => "op_doc",
            22 => "enabled",
            23 => "wait_after_preload",
            24 => "trigger",
            27 => "min_blocks",
            28 => "max_regs",
            29 => "max_spills",
            30 => "max_smem",
            31 => "smem_carveout",
            32 => "param",
            _ => "",
        };
        if key.is_empty() {
            self.check_gap(i)?;
        } else {
            let offset = if tag == 32 { 1 } else { 2 };
            let start = i
                .checked_sub(offset)
                .ok_or_else(|| invalid("missing declaration key"))?;
            self.check_gap(start)?;
            if ident(&self.tokens[start])? != key
                || (offset == 2
                    && self.tokens[i - 1].kind != if tag <= 20 { K::LParen } else { K::Eq })
            {
                return Err(invalid("incorrect declaration key"));
            }
        }
        self.events = rest;
        self.floor = i + 1;
        Ok(token)
    }

    fn attributes(&mut self) -> Result<KernelAttrs, ParseError> {
        let mut attrs = KernelAttrs::default();
        let mut seen = [false; 32];
        let mut group = 0;
        while let Some(tag @ 18..=31) = self.next() {
            let token = self.take(tag)?;
            if std::mem::replace(&mut seen[tag as usize], true) && self.error.is_none() {
                return Err(invalid("duplicate attribute event"));
            }
            match tag {
                18..=20 => {
                    group = 0;
                    let K::String(value) = &token.kind else {
                        return Err(invalid("expected attribute string"));
                    };
                    let slot = match tag {
                        18 => &mut attrs.doc,
                        19 => &mut attrs.entry,
                        _ => &mut attrs.op_doc,
                    };
                    *slot = Some(value.clone());
                }
                21 if ident(token)? == "pdl" => {
                    group = 21;
                    attrs.pdl = Some(PdlPolicy {
                        enabled: true,
                        ..PdlPolicy::default()
                    });
                }
                22..=24 if group == 21 => {
                    let policy = attrs.pdl.as_mut().ok_or_else(|| invalid("missing pdl"))?;
                    let value = ident(token)?;
                    match (tag, value) {
                        (22, "true" | "false") => policy.enabled = value == "true",
                        (23, "true" | "false") => policy.wait_after_preload = value == "true",
                        (24, name) => {
                            policy.trigger = match name {
                                "none" => PdlTrigger::None,
                                "before_epilogue" => PdlTrigger::BeforeEpilogue,
                                "after_store" => PdlTrigger::AfterStore,
                                "early_stage" => PdlTrigger::EarlyStage(number(
                                    self.take(25)?,
                                    "early_stage index",
                                )?),
                                _ => return Err(invalid("invalid pdl trigger")),
                            }
                        }
                        _ => return Err(invalid("invalid boolean")),
                    }
                }
                26 if ident(token)? == "occupancy" => {
                    group = 26;
                    attrs.occupancy = Some(OccupancyContract::default());
                }
                27..=31 if group == 26 => {
                    let c = attrs
                        .occupancy
                        .as_mut()
                        .ok_or_else(|| invalid("missing occupancy"))?;
                    match tag {
                        27 => c.min_blocks_per_sm = number(token, "min_blocks")?,
                        28 => c.max_registers = optional_number(token, "max_regs")?,
                        29 => c.max_spills = number(token, "max_spills")?,
                        30 => c.max_dynamic_smem = number(token, "max_smem")?,
                        _ => c.smem_carveout = optional_number(token, "smem_carveout")?,
                    }
                }
                _ => return Err(invalid("misplaced attribute event")),
            }
        }
        if attrs == KernelAttrs::default() && self.error.is_none() {
            return Err(invalid("missing attribute events"));
        }
        Ok(attrs)
    }

    fn parameters(&mut self) -> Result<Vec<KernelParameter>, ParseError> {
        let mut params = Vec::new();
        while let Some(tag) = self.next() {
            if tag == 32 {
                let name = ident(self.take(32)?)?.to_owned();
                let ty = match &self.take(33)?.kind {
                    K::Ident(name) => lam_scalar_to_c_type(name).to_owned(),
                    K::String(raw) => raw.clone(),
                    _ => return Err(invalid("invalid scalar type")),
                };
                params.push(KernelParameter::Scalar { name, ty });
                continue;
            }
            let token = self.take(34)?;
            let role =
                parse_arg_role(ident(token)?, token.span).map_err(|_| invalid("invalid role"))?;
            let mut read_only = default_read_only(role);
            let mut layout = MemLayout::RowMajor;
            while self.next() == Some(35) {
                match ident(self.take(35)?)? {
                    "const" => read_only = true,
                    "mut" => read_only = false,
                    "row_major" => layout = MemLayout::RowMajor,
                    "col_major" => layout = MemLayout::ColMajor,
                    "paired_mma" => layout = MemLayout::PairedMma,
                    "paged_kv" => layout = MemLayout::PagedKv,
                    _ => return Err(invalid("invalid argument modifier")),
                }
            }
            let name = ident(self.take(36)?)?.to_owned();
            let ParsedType::Buffer(encoding, shape) = self.buffer()? else {
                return Err(invalid("expected buffer type"));
            };
            params.push(KernelParameter::Buffer(KernelArgSpec {
                name,
                role,
                encoding,
                layout,
                read_only,
                shape,
            }));
        }
        Ok(params)
    }

    fn buffer(&mut self) -> Result<ParsedType, ParseError> {
        // Only completed types carry a boundary event. A failed type may
        // still carry the encoding that caused the first semantic error.
        let (events, end, error) = if let Some(n) = self.events.iter().position(|e| e[0] == 37) {
            let (events, tail) = self.events.split_at(n);
            self.events = &tail[1..];
            (events, tail[0][1] as usize, None)
        } else {
            (
                self.events,
                self.tokens.len(),
                Some(
                    self.error
                        .take()
                        .ok_or_else(|| invalid("missing buffer boundary"))?,
                ),
            )
        };
        let prefix = self
            .tokens
            .get(..end)
            .ok_or_else(|| invalid("invalid buffer boundary"))?;
        if error.is_none() && prefix.get(self.floor).is_none_or(|t| t.kind != K::Colon) {
            return Err(invalid("missing buffer colon"));
        }
        let parsed = types::decode(TypeRequest::Buffer, prefix, self.floor + 1, events, error)?;
        self.floor = end;
        Ok(parsed)
    }

    fn dimensions(&mut self) -> Result<Vec<DimParam>, ParseError> {
        if let Some(err) = self.error.take() {
            return Err(err);
        }
        let mut dims = Vec::new();
        while self.next().is_some() {
            let name = ident(self.take(38)?)?.to_owned();
            let Some([colon, keyword, ..]) = self.tokens.get(self.floor..) else {
                return Err(invalid("missing dimension keyword"));
            };
            if colon.kind != K::Colon || ident(keyword)? != "dim" {
                return Err(invalid("invalid dimension keyword"));
            }
            self.floor += 2;
            let default = if self.next() == Some(39) {
                Some(number(self.take(39)?, "dimension default value")?)
            } else {
                None
            };
            dims.push(DimParam { name, default });
        }
        Ok(dims)
    }
}

// Incomplete lists can end before their next required event. Even when
// deferring an error, reject references outside the reported prefix.
fn check_error(
    request: DeclarationRequest,
    issue: u32,
    events: &[[u32; 2]],
    len: usize,
) -> Result<(), ParseError> {
    let allowed = match request {
        DeclarationRequest::Attributes => matches!(issue, 3 | 5 | 6 | 17 | 19 | 21..=43 | 54),
        DeclarationRequest::Parameters => matches!(issue, 1..=10 | 19 | 20 | 44..=50),
        DeclarationRequest::Dimensions => matches!(issue, 4 | 7 | 20 | 51..=53),
    };
    if !allowed {
        return Err(invalid("unexpected declaration diagnostic"));
    }
    for &[tag, index] in events {
        let valid = match request {
            DeclarationRequest::Attributes => matches!(tag, 18..=31),
            DeclarationRequest::Parameters => matches!(tag, 1..=7 | 12..=17 | 32..=37),
            DeclarationRequest::Dimensions => matches!(tag, 38 | 39),
        };
        let index = index as usize;
        if !valid || index > len || (index == len && tag != 37) {
            return Err(invalid("invalid partial declaration event"));
        }
    }
    Ok(())
}

fn diagnostic(issue: u32, token: &Token, prefix: &[Token]) -> Result<ParseError, ParseError> {
    let message = match issue {
        1..=10 | 17 => return types::diagnostic(issue, token, prefix),
        25 => format!(
            "unknown attribute `#[{}]`; expected `doc`, `entry`, `op_doc`, `pdl`, or `occupancy`",
            ident(token)?
        ),
        26 => format!("duplicate `#[{}(...)]` attribute", ident(token)?),
        28 => format!(
            "unknown `#[pdl]` option `{}`; expected `enabled`, `wait_after_preload`, or `trigger`",
            ident(token)?
        ),
        30 | 32 => {
            let field = if issue == 30 {
                "pdl enabled"
            } else {
                "wait_after_preload"
            };
            format!(
                "expected `true` or `false` for {field}, found `{}`",
                ident(token)?
            )
        }
        34 => format!(
            "unknown pdl trigger `{}`; expected `none`, `early_stage(N)`, `before_epilogue`, or `after_store`",
            ident(token)?
        ),
        37 => format!(
            "unknown `#[occupancy]` field `{}`; expected `min_blocks`, `max_regs`, `max_spills`, `max_smem`, or `smem_carveout`",
            ident(token)?
        ),
        43 => format!("duplicate field `{}`", ident(token)?),
        45 => {
            return parse_arg_role(ident(token)?, token.span)
                .err()
                .ok_or_else(|| invalid("expected unknown argument role"));
        }
        47 => format!(
            "unknown argument modifier `{}`; expected `const`, `mut`, `row_major`, `col_major`, `paired_mma`, or `paged_kv`",
            ident(token)?
        ),
        _ => {
            let expected = match issue {
                19 => "`(`",
                20 => "`:`",
                21 => "attribute name",
                22 => "doc string",
                23 => "entry string",
                24 => "op_doc string",
                27 => "pdl option",
                29 => "pdl enabled",
                31 => "wait_after_preload",
                33 => "pdl trigger",
                35 => "early_stage index",
                36 => "occupancy field",
                38 => "min_blocks",
                39 => "max_regs",
                40 => "max_spills",
                41 => "max_smem",
                42 => "smem_carveout",
                44 => {
                    "parameter role (`weight`, `act`, `out`, `scratch`, `state`, `meta`, or `param`)"
                }
                46 => "argument modifier",
                48 => "argument name",
                49 => "scalar parameter name",
                50 => "scalar type",
                51 => "symbolic dimension name",
                52 => "`dim`",
                53 => "dimension default value",
                54 => "`#`",
                _ => return Err(invalid("unknown declaration diagnostic")),
            };
            format!("expected {expected}, found {}", token.kind.describe())
        }
    };
    Ok(ParseError::new(token.span, message))
}
