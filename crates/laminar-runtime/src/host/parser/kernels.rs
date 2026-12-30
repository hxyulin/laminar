//! Version eleven reads a concrete kernel header and then one member at a time.
//! Structured members leave their bodies for the corresponding subparser.

mod intrinsic;

use laminar_core::lang::{
    DimExpr,
    parser::{
        DeclarationRequest, KernelMember, KernelRequest, ParsedDeclaration, ParsedKernel,
        ParsedType, TypeRequest,
    },
};

use super::{
    K, ParseError, Token, WordExecutable, declarations, invalid,
    segments::{END, Reader},
    types,
};

const NAME: u32 = 72;
const OPEN: u32 = 84;
const CLOSE: u32 = 85;
const PARAMS: u32 = 139;
const USES: u32 = 152;
const GRID: u32 = 153;
const SMEM: u32 = 154;
const INTRINSIC: u32 = 155;
const AXIS: u32 = 156;

impl WordExecutable {
    /// Read a kernel header through its opening brace or one body member.
    /// The consumed count includes the keyword and excludes the final EOF.
    pub fn parse_kernel(
        &self,
        tokens: &[Token],
        request: KernelRequest,
    ) -> Result<(ParsedKernel, usize), ParseError> {
        match request {
            KernelRequest::Header => self.parse_fragment(tokens, 22, header),
            KernelRequest::Member => {
                self.parse_fragment(tokens, 23, |tokens, events, issue, site| {
                    member(tokens, events, issue, site).map(ParsedKernel::Member)
                })
            }
        }
    }
}

fn expected(site: &Token, what: &str) -> ParseError {
    ParseError::new(
        site.span,
        format!("expected {what}, found {}", site.kind.describe()),
    )
}

fn header(
    tokens: &[Token],
    events: &[[u32; 2]],
    issue: u32,
    site: &Token,
) -> Result<ParsedKernel, ParseError> {
    let error = match issue {
        90 if tokens.is_empty() && !matches!(&site.kind, K::Ident(s) if s == "kernel") => {
            Some(expected(site, "`kernel`"))
        }
        91 if tokens.len() == 1 && !matches!(site.kind, K::Ident(_)) => {
            Some(expected(site, "kernel name"))
        }
        69 if tokens.len() >= 2 && site.kind != K::LBrace => Some(expected(site, "`{`")),
        // The nested declaration decoders handle these, resolving completed
        // parameters before later syntax errors.
        0..=10 | 19 | 20 | 44..=53 => None,
        _ => return Err(invalid("unknown kernel header diagnostic")),
    };
    let mut reader = Reader::new(tokens, events, issue, site, error);
    reader.cursor.expect(&K::Ident("kernel".into()))?;
    let name = reader.cursor.name(NAME)?.to_owned();
    let dimensions = reader.dimensions()?;
    let parameters = if reader.peek() == Some(PARAMS) {
        let seg = reader.segment(PARAMS)?;
        let ParsedDeclaration::Parameters(params) = declarations::decode(
            DeclarationRequest::Parameters,
            seg.tokens,
            seg.events,
            seg.issue,
            seg.site,
        )?
        else {
            return Err(invalid("expected kernel parameters"));
        };
        Some(params)
    } else {
        None
    };
    reader.cursor.event(OPEN)?;
    reader.cursor.expect(&K::LBrace)?;
    reader.finish()?;
    Ok(ParsedKernel::Header {
        name,
        dimensions,
        parameters,
    })
}

fn member(
    tokens: &[Token],
    events: &[[u32; 2]],
    issue: u32,
    site: &Token,
) -> Result<KernelMember, ParseError> {
    use KernelMember as M;
    let Some(&[tag, 0]) = events.first() else {
        if tokens.is_empty() && events.is_empty() {
            return Err(member_error(issue, site));
        }
        return Err(invalid("expected kernel member event"));
    };
    if tag == INTRINSIC {
        return intrinsic::decode(tokens, events, issue, site);
    }
    if tag == CLOSE
        && issue == 0
        && events.len() == 1
        && tokens.len() == 1
        && tokens[0].kind == K::RBrace
    {
        return Ok(M::Close);
    }
    let Some(K::Ident(word)) = tokens.first().map(|t| &t.kind) else {
        return Err(invalid("expected kernel member keyword"));
    };
    if matches!(tag, USES | GRID | SMEM) {
        return launch(tokens, events, issue, site, tag, word);
    }
    if tokens.len() != 1 || events.len() != 1 || issue != 0 {
        return Err(invalid("invalid kernel member extent"));
    }
    let member = match tag {
        140 => M::Block,
        141 => M::Map,
        142 => M::ReduceRows,
        143 => M::Contract,
        144 => M::TiledGemm,
        145 => M::Scan,
        146 => M::AttentionDesc,
        147 => M::UtilityDesc,
        148 => M::MoeDesc,
        149 => M::Schedule,
        150 => M::Epilogue,
        151 => M::Tune,
        _ => return Err(invalid("invalid kernel member tag")),
    };
    if M::structured(word).as_ref() != Some(&member) {
        return Err(invalid("invalid kernel member spelling"));
    }
    Ok(member)
}

fn member_error(issue: u32, site: &Token) -> ParseError {
    match (issue, &site.kind) {
        (93, K::Ident(other))
            if KernelMember::structured(other).is_none()
                && !matches!(other.as_str(), "uses" | "smem" | "grid" | "intrinsic") =>
        {
            ParseError::new(
                site.span,
                format!(
                    "unexpected kernel member `{other}`; expected `op`, `map`, `reduce_rows`, `contract`, `tiled_gemm`, `scan`, `*_desc`, `grid`, `smem`, `uses`, `schedule`, `epilogue`, `tune`, or `intrinsic`"
                ),
            )
        }
        (92, kind) if !matches!(kind, K::Ident(_) | K::RBrace) => expected(
            site,
            "kernel member (`block`, `map`, `reduce_rows`, `contract`, `tiled_gemm`, `scan`, `*_desc`, `grid`, `smem`, `uses`, `schedule`, `epilogue`, `tune`, or `intrinsic`)",
        ),
        _ => invalid("invalid kernel member diagnostic"),
    }
}

fn launch(
    tokens: &[Token],
    events: &[[u32; 2]],
    issue: u32,
    site: &Token,
    tag: u32,
    word: &str,
) -> Result<KernelMember, ParseError> {
    let error = match (tag, issue) {
        (_, 0) => None,
        (_, 18)
            if site.kind != K::Semi
                && matches!(
                    (tag, events.last()),
                    (USES, Some([NAME, _])) | (SMEM, Some([1, _])) | (GRID, Some([END, _]))
                ) =>
        {
            Some(expected(site, "`;`"))
        }
        (USES, 94)
            if !matches!(site.kind, K::Ident(_))
                && (tokens.len() == 1 || tokens.last().is_some_and(|t| t.kind == K::Comma)) =>
        {
            Some(expected(site, "prelude name"))
        }
        (SMEM, 95) if tokens.len() == 1 && !matches!(site.kind, K::Int(_)) => {
            Some(expected(site, "smem bytes"))
        }
        (GRID, 19) if tokens.len() == 1 && site.kind != K::LParen => Some(expected(site, "`(`")),
        // Commas and parentheses can belong to a nested ceil_div expression.
        (GRID, 1..=3) if matches!(events.last(), Some([AXIS | 1..=7, _])) => None,
        (GRID, 2 | 3) => Some(types::diagnostic(issue, site, tokens)?),
        _ => return Err(invalid("invalid kernel launch diagnostic")),
    };
    let mut reader = Reader::new(tokens, events, issue, site, error);
    reader.cursor.name(tag)?;
    let value = match (tag, word) {
        (USES, "uses") => {
            let mut names = vec![reader.cursor.name(NAME)?.to_owned()];
            while reader.cursor.consume(&K::Comma) {
                names.push(reader.cursor.name(NAME)?.to_owned());
            }
            KernelMember::Uses(names)
        }
        (GRID, "grid") => {
            reader.cursor.expect(&K::LParen)?;
            let x = axis(&mut reader)?;
            reader.cursor.expect(&K::Comma)?;
            let y = axis(&mut reader)?;
            reader.cursor.expect(&K::Comma)?;
            let z = axis(&mut reader)?;
            reader.cursor.consume(&K::Comma);
            reader.cursor.expect(&K::RParen)?;
            KernelMember::Grid([x, y, z])
        }
        (SMEM, "smem") => {
            reader.cursor.event(1)?;
            let t = &tokens[reader.cursor.pos];
            let K::Int(n) = t.kind else {
                return Err(invalid("invalid smem integer"));
            };
            reader.cursor.pos += 1;
            let bytes = usize::try_from(n).map_err(|_| {
                ParseError::new(t.span, format!("smem bytes value `{n}` overflows usize"))
            })?;
            KernelMember::Smem(bytes)
        }
        _ => return Err(invalid("invalid kernel launch keyword")),
    };
    reader.cursor.expect(&K::Semi)?;
    reader.finish()?;
    Ok(value)
}

fn axis(reader: &mut Reader<'_>) -> Result<DimExpr, ParseError> {
    let seg = reader.segment(AXIS)?;
    let error = (seg.issue != 0)
        .then(|| types::diagnostic(seg.issue, seg.site, seg.tokens))
        .transpose()?;
    let ParsedType::Dimension(dim) =
        types::decode(TypeRequest::Dimension, seg.tokens, 0, seg.events, error)?
    else {
        return Err(invalid("expected grid dimension"));
    };
    Ok(dim)
}
