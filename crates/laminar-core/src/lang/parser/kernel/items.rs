//! Concrete kernel headers and individual members, including expanded kernels.

use super::{DimExpr, InlineTarget, ParseError, Parser, TokenKind as K};
use crate::lang::{DimParam, lexer::Token, parser::KernelParameter};

/// The input starts at the kernel keyword or the next member, respectively.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelRequest {
    /// Name, optional dimensions and parameter list, through the opening brace.
    Header,
    /// A member keyword, a complete launch or intrinsic clause, or the closing brace.
    Member,
}

/// Values returned by the selected concrete kernel parser.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedKernel {
    /// The kernel header after the caller has processed its attributes.
    Header {
        /// Declared or expanded kernel identifier.
        name: String,
        /// Symbolic dimensions and optional defaults.
        dimensions: Vec<DimParam>,
        /// Ordered ABI parameters. An explicit empty list differs from no list.
        parameters: Option<Vec<KernelParameter>>,
    },
    /// One body member or the end of the kernel.
    Member(KernelMember),
}

/// Structured members consume just the keyword. The corresponding subparser
/// reads the body with the kernel's ABI and definitions in scope.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelMember {
    /// The kernel's closing brace.
    Close,
    /// A scheduled block body.
    Block,
    /// An elementwise scalar domain.
    Map,
    /// A row-wise reduction domain.
    ReduceRows,
    /// A contraction descriptor.
    Contract,
    /// A tiled matrix multiply.
    TiledGemm,
    /// A scan descriptor.
    Scan,
    /// An attention descriptor.
    AttentionDesc,
    /// A utility descriptor.
    UtilityDesc,
    /// A mixture-of-experts descriptor.
    MoeDesc,
    /// A tile or block launch schedule.
    Schedule,
    /// Post-accumulation operations.
    Epilogue,
    /// Tuning parameters.
    Tune,
    /// Referenced prelude names through the semicolon.
    Uses(Vec<String>),
    /// All three launch grid expressions through the semicolon.
    Grid([DimExpr; 3]),
    /// Shared memory in bytes through the semicolon.
    Smem(usize),
    /// Complete inline backend implementation through its closing brace.
    Intrinsic {
        /// The architecture override or the backend family name.
        key: String,
        /// Code and options with original source lines. The caller sets the file.
        target: InlineTarget,
    },
}

/// Parse the requested prefix of a token stream ending in EOF. Return its
/// value and consumed token count, excluding EOF.
pub type KernelParser<'a> =
    dyn Fn(&[Token], KernelRequest) -> Result<(ParsedKernel, usize), ParseError> + 'a;

pub(super) struct Header {
    pub name: String,
    pub dimensions: Vec<DimParam>,
    pub parameters: Option<super::ParsedParams>,
}

impl Parser<'_> {
    pub(super) fn parse_kernel_header(&mut self) -> Result<Header, ParseError> {
        if let Some(parse) = self.v2_registry.kernels {
            let start = self.pos;
            let header = self.cur().parse_fragment(
                "kernel header",
                |tokens| parse(tokens, KernelRequest::Header),
                |parsed| match parsed {
                    ParsedKernel::Header {
                        name,
                        dimensions,
                        parameters,
                    } => Some(Header {
                        name,
                        dimensions,
                        parameters: parameters.map(super::ParsedParams::from_ordered),
                    }),
                    ParsedKernel::Member(_) => None,
                },
            )?;
            let tokens = &self.tokens[start..self.pos];
            let prefix = &tokens[..tokens.len() - 1];
            if tokens.last().is_none_or(|t| t.kind != K::LBrace)
                || !matches!(&tokens[0].kind, K::Ident(word) if word == "kernel")
                || !matches!(prefix.get(1).map(|t| &t.kind), Some(K::Ident(_)))
                || prefix
                    .iter()
                    .any(|t| matches!(t.kind, K::LBrace | K::RBrace | K::Semi))
            {
                return Err(ParseError::new(
                    tokens[0].span,
                    "invalid kernel header extent",
                ));
            }
            return Ok(header);
        }

        self.cur().expect_keyword("kernel")?;
        let (name, _) = self.cur().expect_ident("kernel name")?;
        let dimensions = if self.at(&K::Lt) {
            self.parse_dim_params()?
        } else {
            Vec::new()
        };
        let parameters = if self.at(&K::LParen) {
            Some(self.parse_param_list()?)
        } else {
            None
        };
        self.cur().expect(&K::LBrace)?;
        Ok(Header {
            name,
            dimensions,
            parameters,
        })
    }

    pub(super) fn parse_kernel_member(&mut self) -> Result<KernelMember, ParseError> {
        if let Some(parse) = self.v2_registry.kernels {
            let start = self.pos;
            let member = self.cur().parse_fragment(
                "kernel member",
                |tokens| parse(tokens, KernelRequest::Member),
                |parsed| match parsed {
                    ParsedKernel::Member(member) => Some(member),
                    ParsedKernel::Header { .. } => None,
                },
            )?;
            if !member.valid_extent(&self.tokens[start..self.pos]) {
                return Err(ParseError::new(
                    self.tokens[start].span,
                    "invalid kernel member extent",
                ));
            }
            return Ok(member);
        }

        if self.at(&K::RBrace) {
            self.cur().bump();
            return Ok(KernelMember::Close);
        }
        let (kw, span) = self.cur().expect_ident(
            "kernel member (`block`, `map`, `reduce_rows`, `contract`, `tiled_gemm`, `scan`, `*_desc`, `grid`, `smem`, `uses`, `schedule`, `epilogue`, `tune`, or `intrinsic`)",
        )?;
        match kw.as_str() {
            "uses" => {
                let mut names = Vec::new();
                loop {
                    names.push(self.cur().expect_ident("prelude name")?.0);
                    if !self.at(&K::Comma) {
                        break;
                    }
                    self.cur().bump();
                }
                self.cur().expect(&K::Semi)?;
                Ok(KernelMember::Uses(names))
            }
            "grid" => {
                let types = self.v2_registry.types;
                Ok(KernelMember::Grid(self.cur().parse_grid(types)?))
            }
            "smem" => {
                let bytes = self.cur().expect_usize("smem bytes")?;
                self.cur().expect(&K::Semi)?;
                Ok(KernelMember::Smem(bytes))
            }
            "intrinsic" => self.parse_intrinsic_block(),
            _ => KernelMember::structured(&kw).ok_or_else(|| {
                ParseError::new(
                    span,
                    format!(
                        "unexpected kernel member `{kw}`; expected `op`, `map`, `reduce_rows`, `contract`, `tiled_gemm`, `scan`, `*_desc`, `grid`, `smem`, `uses`, `schedule`, `epilogue`, `tune`, or `intrinsic`"
                    ),
                )
            }),
        }
    }
}

impl KernelMember {
    /// Look up a member whose body is handled by a separate subparser.
    #[must_use]
    pub fn structured(keyword: &str) -> Option<Self> {
        Some(match keyword {
            "block" => Self::Block,
            "map" => Self::Map,
            "reduce_rows" => Self::ReduceRows,
            "contract" => Self::Contract,
            "tiled_gemm" => Self::TiledGemm,
            "scan" => Self::Scan,
            "attention_desc" => Self::AttentionDesc,
            "utility_desc" => Self::UtilityDesc,
            "moe_desc" => Self::MoeDesc,
            "schedule" => Self::Schedule,
            "epilogue" => Self::Epilogue,
            "tune" => Self::Tune,
            _ => return None,
        })
    }

    // Keep the next member and the kernel's closing brace with the caller.
    // TokenCursor::parse_fragment has already rejected empty and past-EOF results.
    fn valid_extent(&self, tokens: &[Token]) -> bool {
        let K::Ident(keyword) = &tokens[0].kind else {
            return *self == Self::Close && tokens.len() == 1 && tokens[0].kind == K::RBrace;
        };
        let before_end = &tokens[..tokens.len() - 1];
        let end = &tokens[tokens.len() - 1].kind;
        match self {
            Self::Close => false,
            Self::Uses(_) | Self::Grid(_) | Self::Smem(_) => {
                let expected = match self {
                    Self::Uses(_) => "uses",
                    Self::Grid(_) => "grid",
                    _ => "smem",
                };
                keyword == expected
                    && tokens.len() >= 3
                    && *end == K::Semi
                    && !before_end
                        .iter()
                        .any(|t| matches!(t.kind, K::Semi | K::LBrace | K::RBrace))
            }
            Self::Intrinsic { target, .. } => {
                keyword == "intrinsic"
                    && matches!(tokens.get(1).map(|t| &t.kind), Some(K::Ident(name)) if name == target.family_name())
                    && *end == K::RBrace
                    && before_end
                        .iter()
                        .map(|t| &t.kind)
                        .filter(|k| matches!(k, K::LBrace | K::RBrace))
                        .eq([&K::LBrace])
            }
            _ => tokens.len() == 1 && Self::structured(keyword).as_ref() == Some(self),
        }
    }
}
