//! Frontend generic type parameters (`<T: dtype>`) and compile-time metaprogramming
//! (`comptime K: u32`, `comptime if`, `comptime for`, `for comptime`, `export ... as ...`,
//! `ident("...")`) for `.lam` kernels.
//!
//! All generic templates and `export` / `for comptime` sweeps are monomorphized in the
//! `.lam` frontend into concrete [`crate::dsl::KernelProgram`]s before `BlockIr` lowering,
//! so every backend (`CUDA`, `Metal`, `Vulkan`, `Level Zero`, `CPU`, `Keel`), the 4-pass
//! `BlockIr` verifier, and the `FP64` oracle automatically handle every instantiation with
//! zero runtime overhead.

use std::{collections::BTreeMap, fmt::Write as _};

use serde::{Deserialize, Serialize};

use super::{
    ParseError, Span,
    lexer::{Token, TokenKind, tokenize},
    types::DimParam,
    v2::{
        FnTypeSig, V2Registry,
        eval_comptime::{eval_codec_assoc, eval_comptime_fn_call},
        inline::{
            CodecParamBinding, expand_codec_param_list_tokens, try_expand_codec_path_in_tokens,
            validate_fn_arg_matches_sig,
        },
        parse::parse_fn_type_sig,
    },
};

/// Maximum concrete instantiations allowed from a single `for comptime` / `comptime for` loop
/// to guard against accidental runaway expansion.
const MAX_COMPTIME_ITERS: usize = 4096;

/// Kind of a generic parameter on a `.lam` kernel template.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelGenericParamKind {
    /// Element/storage dtype (`T: dtype`).
    Dtype,
    /// First-class quantization codec (`W: Codec`).
    Codec,
    /// Compile-time unsigned 32-bit integer (`comptime K: u32`).
    ComptimeU32,
    /// Compile-time signed 64-bit integer (`comptime N: i64`).
    ComptimeI64,
    /// Compile-time boolean (`comptime B: bool`).
    ComptimeBool,
    /// Compile-time string (`comptime S: str`).
    ComptimeStr,
    /// Compile-time keyword / identifier (`comptime W: ident`).
    ComptimeIdent,
    /// Higher-order compile-time function parameter (`comptime Ep: fn(f32) -> f32`).
    ComptimeFn(FnTypeSig),
}

impl KernelGenericParamKind {
    /// Short static `.lam` kind name (`"dtype"`, `"Codec"`, `"u32"`, `"fn"`, ...).
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Dtype => "dtype",
            Self::Codec => "Codec",
            Self::ComptimeU32 => "u32",
            Self::ComptimeI64 => "i64",
            Self::ComptimeBool => "bool",
            Self::ComptimeStr => "str",
            Self::ComptimeIdent => "ident",
            Self::ComptimeFn(_) => "fn",
        }
    }

    /// Canonical `.lam` type name for diagnostics and formatting (including full `fn(...) -> ...` signature).
    #[must_use]
    pub fn display_label(&self) -> String {
        match self {
            Self::ComptimeFn(sig) => sig.to_string(),
            other => other.as_str().to_owned(),
        }
    }
}

/// A single generic type or `comptime` value parameter in a kernel template header.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelGenericParam {
    /// Parameter identifier (e.g. `T`, `In`, `Out`, `K`, `W`, `IsCsr`).
    pub name: String,
    /// Parameter kind (`dtype` or `comptime u32/i64/bool/str/ident`).
    pub kind: KernelGenericParamKind,
    /// Optional default expression evaluated in the environment of preceding parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<ComptimeExpr>,
}

/// Evaluated compile-time value during `.lam` monomorphization.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum ComptimeValue {
    /// Concrete `.lam` element/storage dtype (e.g. `bf16`, `f16`, `f32`, `fp8_e4m3`).
    Dtype(String),
    /// Bound `codec` name (e.g. `Bf16Codec`, `Int4G128Codec`).
    Codec(String),
    /// Bound function reference (e.g. `ep_silu`, `ep_identity`).
    FnRef(String),
    /// Signed 64-bit integer (also backs `u32` values after range check).
    Int(i64),
    /// Boolean value (`true` / `false`).
    Bool(bool),
    /// String value.
    Str(String),
    /// Identifier / descriptor keyword (e.g. `absvq_4d256`, `t16_k4`, `clamped_swiglu`).
    Ident(String),
}

impl ComptimeValue {
    /// String representation used inside `{...}` interpolation and default export names.
    #[must_use]
    pub fn display_text(&self) -> String {
        match self {
            Self::Dtype(s) | Self::Codec(s) | Self::FnRef(s) | Self::Str(s) | Self::Ident(s) => {
                s.clone()
            }
            Self::Int(n) => n.to_string(),
            Self::Bool(b) => b.to_string(),
        }
    }

    /// Emits concrete `.lam` tokens representing this value at `span`.
    fn push_tokens(&self, span: Span, out: &mut Vec<Token>) {
        match self {
            Self::Dtype(s) | Self::Codec(s) | Self::FnRef(s) | Self::Ident(s) => out.push(Token {
                kind: TokenKind::Ident(s.clone()),
                span,
            }),
            Self::Bool(b) => out.push(Token {
                kind: TokenKind::Ident(if *b { "true" } else { "false" }.to_owned()),
                span,
            }),
            Self::Str(s) => out.push(Token {
                kind: TokenKind::String(s.clone()),
                span,
            }),
            Self::Int(n) => {
                if *n < 0 {
                    out.push(Token {
                        kind: TokenKind::Minus,
                        span,
                    });
                }
                out.push(Token {
                    kind: TokenKind::Int(n.unsigned_abs()),
                    span,
                });
            }
        }
    }
}

/// Unary operator in a `.lam` compile-time expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComptimeUnaryOp {
    /// Arithmetic negation (`-x`).
    Neg,
    /// Logical negation (`!x`).
    Not,
}

/// Binary operator in a `.lam` compile-time expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComptimeBinOp {
    /// `+` (integer addition or string concatenation)
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `%`
    Rem,
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `&&`
    And,
    /// `||`
    Or,
}

impl ComptimeBinOp {
    const fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Rem => "%",
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::And => "&&",
            Self::Or => "||",
        }
    }
}

/// Compile-time expression evaluated during `.lam` monomorphization.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComptimeExpr {
    /// Integer literal.
    Int(i64),
    /// Boolean literal.
    Bool(bool),
    /// String literal (supports `{expr}` interpolation when evaluated).
    Str(String),
    /// Identifier: resolves to an in-scope `comptime` variable, a dtype, or a bare keyword ident.
    Ident(String),
    /// `ident("prefix_{K}_suffix")` constructing a concrete identifier from an interpolated string.
    IdentInterp(Box<Self>),
    /// Unary operation (`-x`, `!x`).
    Unary {
        /// Unary operator.
        op: ComptimeUnaryOp,
        /// Operand expression.
        expr: Box<Self>,
    },
    /// Binary operation.
    Binary {
        /// Binary operator.
        op: ComptimeBinOp,
        /// Left operand.
        lhs: Box<Self>,
        /// Right operand.
        rhs: Box<Self>,
    },
    /// Conditional expression (`if cond { then_expr } else { else_expr }`).
    If {
        /// Boolean condition.
        cond: Box<Self>,
        /// Value when condition is `true`.
        then_expr: Box<Self>,
        /// Value when condition is `false`.
        else_expr: Box<Self>,
    },
    /// Call to a declared `comptime fn` (e.g. `cdiv(128, 32)` or `Codec::ct_helper(8)`).
    Call {
        /// Function name (bare or `Codec::method`).
        callee: String,
        /// Positional argument expressions.
        args: Vec<Self>,
    },
    /// Associated constant/type on a codec (`W::group_size`, `Int4G128Codec::storage`).
    CodecAssoc {
        /// Codec name or `W: Codec` parameter name.
        codec: String,
        /// Associated member (`storage`, `group_size`, `elems_per_word`, `num_companions`).
        member: String,
    },
}

/// Loop binding in `for comptime` / `comptime for`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "names", rename_all = "snake_case")]
pub enum ComptimeBinding {
    /// Single variable (`for comptime K in 2..=8`).
    Single(String),
    /// Tuple destructuring (`for comptime (W, Slug) in [(mxfp4, "mxfp4"), ...]`).
    Tuple(Vec<String>),
}

/// Iterable domain in `for comptime` / `comptime for`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComptimeIterable {
    /// Exclusive integer range `start..end`.
    Exclusive {
        /// Inclusive start bound.
        start: ComptimeExpr,
        /// Exclusive end bound.
        end: ComptimeExpr,
    },
    /// Inclusive integer range `start..=end`.
    Inclusive {
        /// Inclusive start bound.
        start: ComptimeExpr,
        /// Inclusive end bound.
        end: ComptimeExpr,
    },
    /// List of single expressions `[bf16, f16, f32]`.
    List(Vec<ComptimeExpr>),
    /// List of tuples `[(absvq_4d256, "absvq4d256"), ...]`.
    TupleList(Vec<Vec<ComptimeExpr>>),
}

/// A parsed generic `.lam` kernel template (`kernel foo<T: dtype, comptime K: u32>(...) { ... }`).
#[derive(Clone, Debug, Eq, Serialize, Deserialize)]
pub struct KernelTemplateDef {
    /// Template name.
    pub name: String,
    /// Generic `dtype` and `comptime` parameters in declaration order.
    pub params: Vec<KernelGenericParam>,
    /// Optional trailing/mixed symbolic `dim` parameters preserved on concrete instantiations.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dim_params: Vec<DimParam>,
    /// Exact trimmed source text of the template (leading attributes through closing `}`),
    /// used for lossless formatting and token-stream monomorphization.
    pub source: String,
    /// 1-based starting line in the originating source file (for accurate diagnostics).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub start_line: usize,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires &usize signature."
)]
const fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl PartialEq for KernelTemplateDef {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.params == other.params
            && self.dim_params == other.dim_params
            && self.source == other.source
    }
}

/// Provenance record describing where a concrete kernel symbol in [`super::LamModule::kernels`]
/// originated — either directly from a concrete `kernel` declaration or via monomorphization
/// of a generic template through an `export` / `for comptime` directive.
#[derive(Clone, Debug, Eq, Serialize, Deserialize)]
pub struct SymbolProvenance {
    /// Concrete kernel name (matches [`crate::dsl::KernelProgram::name`]).
    pub name: String,
    /// Optional `#[entry("...")]` symbol override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_symbol: Option<String>,
    /// Originating `.lam` file path (when parsed from a file or VFS).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// 1-based line of the concrete `kernel` or `export` declaration.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub line: usize,
    /// 1-based column of the concrete `kernel` or `export` declaration.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub col: usize,
    /// Generic template name when monomorphized via `export` / `for comptime`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template: Option<String>,
    /// 1-based line of the generic template declaration (when monomorphized).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template_line: Option<usize>,
    /// Concrete bound generic arguments in parameter order (`(param_name, value_text)`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_args: Vec<(String, String)>,
}

impl PartialEq for SymbolProvenance {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.entry_symbol == other.entry_symbol
            && self.template == other.template
            && self.bound_args == other.bound_args
    }
}

/// An explicit monomorphized export statement (`export tmpl<args...> as name;`).
#[derive(Clone, Debug, Eq, Serialize, Deserialize)]
pub struct KernelExportSpec {
    /// Optional `#[doc("...")]` override on the export (supports `{...}` interpolation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc: Option<String>,
    /// Target generic kernel template name.
    pub template: String,
    /// Compile-time / dtype argument expressions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<ComptimeExpr>,
    /// Optional exported kernel symbol (`as ident` or `as "interp_{K}"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alias: Option<ComptimeExpr>,
    /// 1-based line of the `export` keyword in the source file.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub line: usize,
    /// 1-based column of the `export` keyword in the source file.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub col: usize,
}

impl PartialEq for KernelExportSpec {
    fn eq(&self, other: &Self) -> bool {
        self.doc == other.doc
            && self.template == other.template
            && self.args == other.args
            && self.alias == other.alias
    }
}

/// Top-level monomorphization directive in a `.lam` module.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportItem {
    /// Single `export tmpl<...> as ...;` declaration.
    Export(KernelExportSpec),
    /// Compile-time loop `for comptime ... in ... { ... }`.
    ForComptime {
        /// Loop variable(s).
        binding: ComptimeBinding,
        /// Range or list iterable.
        iter: ComptimeIterable,
        /// Nested export items.
        body: Vec<Self>,
    },
    /// Top-level `comptime if cond { ... } else { ... }`.
    ComptimeIf {
        /// Boolean condition.
        cond: ComptimeExpr,
        /// Items emitted when `cond` is true.
        then_body: Vec<Self>,
        /// Items emitted when `cond` is false.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        else_body: Vec<Self>,
    },
}

/// Concrete monomorphized token stream ready to be parsed by `Parser::parse_kernel_with_attrs`.
pub(super) struct ExpandedKernelTokens {
    /// Resolved concrete kernel name.
    pub name: String,
    /// Source span of the `export` site for diagnostics and provenance.
    pub span: Span,
    /// Originating template name.
    pub template: String,
    /// Originating template 1-based start line.
    pub template_line: usize,
    /// Resolved `(param_name, value_text)` pairs in declaration order.
    pub bound_args: Vec<(String, String)>,
    /// Concrete tokens (starting with optional `#[...]` attributes, then `kernel <name> ...`,
    /// ending with `TokenKind::Eof`).
    pub tokens: Vec<Token>,
}

/// Returns `true` if `ident` is a valid `.lam` element or storage dtype name.
#[must_use]
pub fn is_valid_lam_dtype(ident: &str) -> bool {
    matches!(
        ident,
        "f64"
            | "f32"
            | "bf16"
            | "f16"
            | "fp8_e4m3"
            | "int8"
            | "i8"
            | "i16"
            | "mxfp8"
            | "nvfp4"
            | "int4_g32"
            | "int4_g64"
            | "u8"
            | "u16"
            | "i32"
            | "u32"
            | "i64"
            | "u64"
    )
}

/// Returns `true` if `s` is a valid `.lam` / C / Metal / GLSL identifier.
fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Advances past any leading `#[...]` attribute blocks starting at `start`, returning the
/// token index of the item keyword immediately following the attributes.
pub(super) fn skip_attr_tokens(tokens: &[Token], start: usize) -> usize {
    let mut i = start;
    while i + 1 < tokens.len()
        && tokens[i].kind == TokenKind::Hash
        && tokens[i + 1].kind == TokenKind::LBracket
    {
        i += 2;
        let mut depth = 1usize;
        while i < tokens.len() && depth > 0 {
            match tokens[i].kind {
                TokenKind::LBracket => depth += 1,
                TokenKind::RBracket => depth -= 1,
                TokenKind::Eof => break,
                _ => {}
            }
            i += 1;
        }
    }
    i.min(tokens.len().saturating_sub(1))
}

/// Returns `true` when `tokens[kw_pos]` starts a generic `kernel <name><...>` template
/// (i.e. `<...>` contains at least one `: dtype` or `comptime` parameter, distinguishing it
/// from existing concrete `kernel foo<N: dim = 1>` declarations).
pub(super) fn is_generic_kernel_at(tokens: &[Token], kw_pos: usize) -> bool {
    if !matches!(&tokens[kw_pos].kind, TokenKind::Ident(s) if s == "kernel") {
        return false;
    }
    if kw_pos + 2 >= tokens.len() {
        return false;
    }
    if !matches!(tokens[kw_pos + 1].kind, TokenKind::Ident(_)) {
        return false;
    }
    if tokens[kw_pos + 2].kind != TokenKind::Lt {
        return false;
    }
    let mut i = kw_pos + 3;
    let mut angle_depth = 1usize;
    let mut paren_depth = 0usize;
    let mut brace_depth = 0usize;
    while i < tokens.len() && angle_depth > 0 {
        match &tokens[i].kind {
            TokenKind::Eof => return false,
            TokenKind::LParen => paren_depth += 1,
            TokenKind::RParen => paren_depth = paren_depth.saturating_sub(1),
            TokenKind::LBrace => brace_depth += 1,
            TokenKind::RBrace => brace_depth = brace_depth.saturating_sub(1),
            TokenKind::Lt if paren_depth == 0 && brace_depth == 0 => angle_depth += 1,
            TokenKind::Gt if paren_depth == 0 && brace_depth == 0 => angle_depth -= 1,
            TokenKind::Ident(s)
                if angle_depth == 1
                    && paren_depth == 0
                    && brace_depth == 0
                    && (s == "comptime" || s == "dtype" || s == "Codec") =>
            {
                return true;
            }
            _ => {}
        }
        i += 1;
    }
    false
}

/// Returns `true` when `tokens[kw_pos]` starts a top-level `export`, `for comptime`, or
/// `comptime if` monomorphization directive.
pub(super) fn is_export_item_at(tokens: &[Token], kw_pos: usize) -> bool {
    match &tokens[kw_pos].kind {
        TokenKind::Ident(s) if s == "export" => true,
        TokenKind::Ident(s) if s == "for" => {
            kw_pos + 1 < tokens.len()
                && matches!(&tokens[kw_pos + 1].kind, TokenKind::Ident(next) if next == "comptime")
        }
        TokenKind::Ident(s) if s == "comptime" => {
            kw_pos + 1 < tokens.len()
                && matches!(&tokens[kw_pos + 1].kind, TokenKind::Ident(next) if next == "if")
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Source-span slicing (for lossless template formatting & diagnostics)
// ---------------------------------------------------------------------------

fn span_to_byte_offset(src: &str, target: Span) -> usize {
    let mut line = 1usize;
    let mut col = 1usize;
    for (idx, ch) in src.char_indices() {
        if line == target.line && col == target.col {
            return idx;
        }
        if ch == '\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    src.len()
}

fn slice_source_inclusive_brace(src: &str, start_span: Span, end_brace_span: Span) -> String {
    let start = span_to_byte_offset(src, start_span);
    let end_brace = span_to_byte_offset(src, end_brace_span);
    let end = (end_brace + 1).min(src.len());
    src[start..end].trim().to_owned()
}

// ---------------------------------------------------------------------------
// Recursive-Descent & Pratt Parser for Generic Headers & Export Items
// ---------------------------------------------------------------------------

use super::cursor::{TokenCursor, TokenCursor as Cursor};

impl TokenCursor<'_> {
    #[expect(
        clippy::too_many_lines,
        reason = "Parses dtype, Codec, dim, and comptime scalar/fn generic template parameters."
    )]
    fn parse_generic_param_list(
        &mut self,
    ) -> Result<(Vec<KernelGenericParam>, Vec<DimParam>), ParseError> {
        self.expect(&TokenKind::Lt)?;
        let mut params = Vec::new();
        let mut dim_params = Vec::new();
        let mut seen = std::collections::BTreeSet::new();

        while !self.at(&TokenKind::Gt) {
            let is_comptime = if self.at_ident("comptime") {
                self.bump();
                true
            } else {
                false
            };
            let (pname, pspan) = self.expect_ident("generic parameter name")?;
            if !seen.insert(pname.clone()) {
                return Err(ParseError::new(
                    pspan,
                    format!("duplicate generic parameter `{pname}`"),
                ));
            }
            self.expect(&TokenKind::Colon)?;
            // Higher-order `comptime Ep: fn(...) -> ...` or `comptime Step: uniform fn(...)`
            if is_comptime
                && (self.at_ident("fn")
                    || (self.at_ident("uniform")
                        && matches!(&self.peek_next().kind, TokenKind::Ident(n) if n == "fn")))
            {
                let sig = parse_fn_type_sig(self)?;
                let default = if self.at(&TokenKind::Eq) {
                    self.bump();
                    Some(self.parse_comptime_expr(true)?)
                } else {
                    None
                };
                params.push(KernelGenericParam {
                    name: pname,
                    kind: KernelGenericParamKind::ComptimeFn(sig),
                    default,
                });
                if self.at(&TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
                continue;
            }
            let (kind_kw, kspan) = self.expect_ident("generic parameter kind")?;
            if !is_comptime && kind_kw == "dim" {
                let default = if self.at(&TokenKind::Eq) {
                    self.bump();
                    let tok = self.bump();
                    match tok.kind {
                        TokenKind::Int(n) => Some(n),
                        other => {
                            return Err(ParseError::new(
                                tok.span,
                                format!(
                                    "expected integer default for dim parameter `{pname}`, found {}",
                                    other.describe()
                                ),
                            ));
                        }
                    }
                } else {
                    None
                };
                dim_params.push(DimParam {
                    name: pname,
                    default,
                });
            } else {
                let kind = match (is_comptime, kind_kw.as_str()) {
                    (false, "dtype") => KernelGenericParamKind::Dtype,
                    (false, "Codec") => KernelGenericParamKind::Codec,
                    (true, "u32") => KernelGenericParamKind::ComptimeU32,
                    (true, "i64") => KernelGenericParamKind::ComptimeI64,
                    (true, "bool") => KernelGenericParamKind::ComptimeBool,
                    (true, "str") => KernelGenericParamKind::ComptimeStr,
                    (true, "ident") => KernelGenericParamKind::ComptimeIdent,
                    (true, "dtype") => {
                        return Err(ParseError::new(
                            kspan,
                            "use `T: dtype` without `comptime` prefix for dtype parameters",
                        ));
                    }
                    (true, "Codec") => {
                        return Err(ParseError::new(
                            kspan,
                            "use `W: Codec` without `comptime` prefix for codec parameters",
                        ));
                    }
                    (false, other) => {
                        return Err(ParseError::new(
                            kspan,
                            format!(
                                "unknown generic parameter kind `{other}`; expected `dtype`, `Codec`, `dim`, or `comptime {pname}: u32|i64|bool|str|ident|fn(...)`"
                            ),
                        ));
                    }
                    (true, other) => {
                        return Err(ParseError::new(
                            kspan,
                            format!(
                                "unknown comptime parameter type `{other}`; expected `u32`, `i64`, `bool`, `str`, `ident`, or `fn(...)`"
                            ),
                        ));
                    }
                };
                let default = if self.at(&TokenKind::Eq) {
                    self.bump();
                    Some(self.parse_comptime_expr(true)?)
                } else {
                    None
                };
                params.push(KernelGenericParam {
                    name: pname,
                    kind,
                    default,
                });
            }

            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::Gt)?;
        Ok((params, dim_params))
    }

    /// Parses a compile-time expression. When `stop_at_gt` is `true`, a top-level `>` is not
    /// consumed as a comparison operator (so `<A, B>` closes cleanly).
    fn parse_comptime_expr(&mut self, stop_at_gt: bool) -> Result<ComptimeExpr, ParseError> {
        if self.at_ident("if") {
            return self.parse_comptime_if_expr();
        }
        self.parse_comptime_binary(1, stop_at_gt)
    }

    fn parse_comptime_if_expr(&mut self) -> Result<ComptimeExpr, ParseError> {
        self.expect_keyword("if")?;
        let cond = self.parse_comptime_expr(false)?;
        self.expect(&TokenKind::LBrace)?;
        let then_expr = self.parse_comptime_expr(false)?;
        self.expect(&TokenKind::RBrace)?;
        self.expect_keyword("else")?;
        let else_expr = if self.at_ident("if") {
            self.parse_comptime_if_expr()?
        } else {
            self.expect(&TokenKind::LBrace)?;
            let e = self.parse_comptime_expr(false)?;
            self.expect(&TokenKind::RBrace)?;
            e
        };
        Ok(ComptimeExpr::If {
            cond: Box::new(cond),
            then_expr: Box::new(then_expr),
            else_expr: Box::new(else_expr),
        })
    }

    fn parse_comptime_binary(
        &mut self,
        min_prec: u8,
        stop_at_gt: bool,
    ) -> Result<ComptimeExpr, ParseError> {
        let mut lhs = self.parse_comptime_unary()?;
        loop {
            let (op, prec) = match self.peek().kind {
                TokenKind::OrOr => (ComptimeBinOp::Or, 1),
                TokenKind::AndAnd => (ComptimeBinOp::And, 2),
                TokenKind::EqEq => (ComptimeBinOp::Eq, 3),
                TokenKind::BangEq => (ComptimeBinOp::Ne, 3),
                TokenKind::Lt => (ComptimeBinOp::Lt, 3),
                TokenKind::Le => (ComptimeBinOp::Le, 3),
                TokenKind::Gt if !stop_at_gt => (ComptimeBinOp::Gt, 3),
                TokenKind::Ge => (ComptimeBinOp::Ge, 3),
                TokenKind::Plus => (ComptimeBinOp::Add, 4),
                TokenKind::Minus => (ComptimeBinOp::Sub, 4),
                TokenKind::Star => (ComptimeBinOp::Mul, 5),
                TokenKind::Slash => (ComptimeBinOp::Div, 5),
                TokenKind::Percent => (ComptimeBinOp::Rem, 5),
                _ => break,
            };
            if prec < min_prec {
                break;
            }
            self.bump();
            let rhs = self.parse_comptime_binary(prec + 1, stop_at_gt)?;
            lhs = ComptimeExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_comptime_unary(&mut self) -> Result<ComptimeExpr, ParseError> {
        if self.at(&TokenKind::Minus) {
            self.bump();
            let expr = self.parse_comptime_unary()?;
            if let ComptimeExpr::Int(n) = expr {
                return Ok(ComptimeExpr::Int(-n));
            }
            return Ok(ComptimeExpr::Unary {
                op: ComptimeUnaryOp::Neg,
                expr: Box::new(expr),
            });
        }
        if self.at(&TokenKind::Bang) {
            self.bump();
            let expr = self.parse_comptime_unary()?;
            return Ok(ComptimeExpr::Unary {
                op: ComptimeUnaryOp::Not,
                expr: Box::new(expr),
            });
        }
        self.parse_comptime_primary()
    }

    fn parse_comptime_primary(&mut self) -> Result<ComptimeExpr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Int(n) => {
                self.bump();
                if let TokenKind::Ident(ref suf) = self.peek().kind
                    && self.peek().span.line == tok.span.line
                    && matches!(suf.as_str(), "u" | "u32" | "u64" | "i" | "i32" | "i64")
                {
                    self.bump();
                }
                let v = i64::try_from(n).map_err(|_| {
                    ParseError::new(tok.span, format!("comptime integer `{n}` exceeds i64::MAX"))
                })?;
                Ok(ComptimeExpr::Int(v))
            }
            TokenKind::String(s) => {
                self.bump();
                Ok(ComptimeExpr::Str(s))
            }
            TokenKind::LParen => {
                self.bump();
                let e = self.parse_comptime_expr(false)?;
                self.expect(&TokenKind::RParen)?;
                Ok(e)
            }
            TokenKind::Ident(s) if s == "true" => {
                self.bump();
                Ok(ComptimeExpr::Bool(true))
            }
            TokenKind::Ident(s) if s == "false" => {
                self.bump();
                Ok(ComptimeExpr::Bool(false))
            }
            TokenKind::Ident(s) if s == "ident" && self.peek_next().kind == TokenKind::LParen => {
                self.bump();
                self.expect(&TokenKind::LParen)?;
                let inner = self.parse_comptime_expr(false)?;
                self.expect(&TokenKind::RParen)?;
                Ok(ComptimeExpr::IdentInterp(Box::new(inner)))
            }
            TokenKind::Ident(s)
                if s == "comptime" && self.peek_next().kind == TokenKind::LParen =>
            {
                self.bump();
                self.expect(&TokenKind::LParen)?;
                let inner = self.parse_comptime_expr(false)?;
                self.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::Ident(s) if s == "if" => self.parse_comptime_if_expr(),
            TokenKind::Ident(s) => {
                self.bump();
                if self.at_colon_colon() {
                    self.bump_colon_colon()?;
                    let (member, _) = self.expect_ident("associated member name")?;
                    if self.at(&TokenKind::LParen) {
                        self.bump();
                        let mut args = Vec::new();
                        while !self.at(&TokenKind::RParen) {
                            args.push(self.parse_comptime_expr(false)?);
                            if self.at(&TokenKind::Comma) {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                        self.expect(&TokenKind::RParen)?;
                        return Ok(ComptimeExpr::Call {
                            callee: format!("{s}::{member}"),
                            args,
                        });
                    }
                    return Ok(ComptimeExpr::CodecAssoc { codec: s, member });
                }
                if self.at(&TokenKind::LParen) {
                    self.bump();
                    let mut args = Vec::new();
                    while !self.at(&TokenKind::RParen) {
                        args.push(self.parse_comptime_expr(false)?);
                        if self.at(&TokenKind::Comma) {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RParen)?;
                    return Ok(ComptimeExpr::Call { callee: s, args });
                }
                Ok(ComptimeExpr::Ident(s))
            }
            other => Err(ParseError::new(
                tok.span,
                format!("expected comptime expression, found {}", other.describe()),
            )),
        }
    }

    fn parse_comptime_binding(&mut self) -> Result<ComptimeBinding, ParseError> {
        if self.at(&TokenKind::LParen) {
            self.bump();
            let mut names = Vec::new();
            while !self.at(&TokenKind::RParen) {
                let (name, _) = self.expect_ident("comptime loop variable name")?;
                names.push(name);
                if self.at(&TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
            let rspan = self.expect(&TokenKind::RParen)?;
            if names.is_empty() {
                return Err(ParseError::new(
                    rspan,
                    "tuple binding in `for comptime` cannot be empty",
                ));
            }
            Ok(ComptimeBinding::Tuple(names))
        } else {
            let (name, _) = self.expect_ident("comptime loop variable name")?;
            Ok(ComptimeBinding::Single(name))
        }
    }

    fn parse_comptime_iterable(&mut self) -> Result<ComptimeIterable, ParseError> {
        if self.at(&TokenKind::LBracket) {
            self.bump();
            if self.at(&TokenKind::LParen) {
                let mut rows = Vec::new();
                while !self.at(&TokenKind::RBracket) {
                    self.expect(&TokenKind::LParen)?;
                    let mut elems = Vec::new();
                    while !self.at(&TokenKind::RParen) {
                        elems.push(self.parse_comptime_expr(false)?);
                        if self.at(&TokenKind::Comma) {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RParen)?;
                    rows.push(elems);
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&TokenKind::RBracket)?;
                Ok(ComptimeIterable::TupleList(rows))
            } else {
                let mut items = Vec::new();
                while !self.at(&TokenKind::RBracket) {
                    items.push(self.parse_comptime_expr(false)?);
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&TokenKind::RBracket)?;
                Ok(ComptimeIterable::List(items))
            }
        } else {
            let start = self.parse_comptime_expr(false)?;
            self.expect(&TokenKind::Dot)?;
            self.expect(&TokenKind::Dot)?;
            let inclusive = if self.at(&TokenKind::Eq) {
                self.bump();
                true
            } else {
                false
            };
            let end = self.parse_comptime_expr(false)?;
            if inclusive {
                Ok(ComptimeIterable::Inclusive { start, end })
            } else {
                Ok(ComptimeIterable::Exclusive { start, end })
            }
        }
    }

    fn parse_optional_export_doc(&mut self) -> Result<Option<String>, ParseError> {
        let mut doc = None;
        while self.at(&TokenKind::Hash) {
            let hspan = self.bump().span;
            self.expect(&TokenKind::LBracket)?;
            let (attr_name, aspan) = self.expect_ident("attribute name")?;
            if attr_name != "doc" {
                return Err(ParseError::new(
                    aspan,
                    format!(
                        "only `#[doc(\"...\")]` is supported on `export` statements (found `#[{attr_name}]`)"
                    ),
                ));
            }
            if doc.is_some() {
                return Err(ParseError::new(
                    hspan,
                    "duplicate `#[doc(...)]` attribute on `export`",
                ));
            }
            self.expect(&TokenKind::LParen)?;
            let (s, _) = self.expect_string("doc string")?;
            self.expect(&TokenKind::RParen)?;
            self.expect(&TokenKind::RBracket)?;
            doc = Some(s);
        }
        Ok(doc)
    }

    fn parse_export_item(&mut self) -> Result<ExportItem, ParseError> {
        let doc = self.parse_optional_export_doc()?;
        let tok = self.peek().clone();
        match &tok.kind {
            TokenKind::Ident(s) if s == "export" => {
                self.bump();
                let (template, _) = self.expect_ident("generic kernel template name")?;
                let mut args = Vec::new();
                if self.at(&TokenKind::Lt) {
                    self.bump();
                    while !self.at(&TokenKind::Gt) {
                        args.push(self.parse_comptime_expr(true)?);
                        if self.at(&TokenKind::Comma) {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    self.expect(&TokenKind::Gt)?;
                }
                let alias = if self.at_ident("as") {
                    self.bump();
                    Some(self.parse_comptime_expr(false)?)
                } else {
                    None
                };
                self.expect(&TokenKind::Semi)?;
                Ok(ExportItem::Export(KernelExportSpec {
                    doc,
                    template,
                    args,
                    alias,
                    line: tok.span.line,
                    col: tok.span.col,
                }))
            }
            TokenKind::Ident(s) if s == "for" => {
                if doc.is_some() {
                    return Err(ParseError::new(
                        tok.span,
                        "`#[doc(...)]` is not supported on `for comptime` blocks",
                    ));
                }
                self.bump();
                self.expect_keyword("comptime")?;
                let binding = self.parse_comptime_binding()?;
                self.expect_keyword("in")?;
                let iter = self.parse_comptime_iterable()?;
                self.expect(&TokenKind::LBrace)?;
                let mut body = Vec::new();
                while !self.at(&TokenKind::RBrace) {
                    body.push(self.parse_export_item()?);
                }
                self.expect(&TokenKind::RBrace)?;
                Ok(ExportItem::ForComptime {
                    binding,
                    iter,
                    body,
                })
            }
            TokenKind::Ident(s) if s == "comptime" => {
                if doc.is_some() {
                    return Err(ParseError::new(
                        tok.span,
                        "`#[doc(...)]` is not supported on `comptime if` blocks",
                    ));
                }
                self.bump();
                self.parse_top_comptime_if()
            }
            _ => Err(ParseError::new(
                tok.span,
                format!(
                    "expected `export`, `for comptime`, or `comptime if`, found {}",
                    tok.kind.describe()
                ),
            )),
        }
    }

    fn parse_top_comptime_if(&mut self) -> Result<ExportItem, ParseError> {
        self.expect_keyword("if")?;
        let cond = self.parse_comptime_expr(false)?;
        self.expect(&TokenKind::LBrace)?;
        let mut then_body = Vec::new();
        while !self.at(&TokenKind::RBrace) {
            then_body.push(self.parse_export_item()?);
        }
        self.expect(&TokenKind::RBrace)?;
        let else_body = if self.at_ident("else") {
            self.bump();
            if self.at_ident("if") {
                vec![self.parse_top_comptime_if()?]
            } else {
                self.expect(&TokenKind::LBrace)?;
                let mut eb = Vec::new();
                while !self.at(&TokenKind::RBrace) {
                    eb.push(self.parse_export_item()?);
                }
                self.expect(&TokenKind::RBrace)?;
                eb
            }
        } else {
            Vec::new()
        };
        Ok(ExportItem::ComptimeIf {
            cond,
            then_body,
            else_body,
        })
    }
}

/// Parses a generic `kernel <name><...>(...) { ... }` template starting at `pos` (including
/// any leading `#[...]` attributes).
pub(super) fn parse_kernel_template(
    tokens: &[Token],
    pos: &mut usize,
    src: &str,
) -> Result<KernelTemplateDef, ParseError> {
    let start_span = tokens[*pos].span;
    *pos = skip_attr_tokens(tokens, *pos);
    let mut cur = TokenCursor::new(tokens, pos);
    cur.expect_keyword("kernel")?;
    let (name, _) = cur.expect_ident("generic kernel template name")?;
    let (params, dim_params) = cur.parse_generic_param_list()?;

    // Skip optional `(...)` parameter list with balanced delimiters.
    if cur.at(&TokenKind::LParen) {
        cur.bump();
        let mut pdepth = 1usize;
        while pdepth > 0 {
            let t = cur.bump();
            match t.kind {
                TokenKind::LParen => pdepth += 1,
                TokenKind::RParen => pdepth -= 1,
                TokenKind::Eof => {
                    return Err(ParseError::new(
                        t.span,
                        format!("unterminated parameter list in generic kernel `{name}`"),
                    ));
                }
                _ => {}
            }
        }
    }

    // Skip `{ ... }` kernel body with balanced braces.
    let open_span = cur.expect(&TokenKind::LBrace)?;
    let mut bdepth = 1usize;
    let mut close_span = open_span;
    while bdepth > 0 {
        let t = cur.bump();
        match t.kind {
            TokenKind::LBrace => bdepth += 1,
            TokenKind::RBrace => {
                bdepth -= 1;
                if bdepth == 0 {
                    close_span = t.span;
                }
            }
            TokenKind::Eof => {
                return Err(ParseError::new(
                    open_span,
                    format!("unterminated body `{{` in generic kernel `{name}`"),
                ));
            }
            _ => {}
        }
    }

    let source = slice_source_inclusive_brace(src, start_span, close_span);
    Ok(KernelTemplateDef {
        name,
        params,
        dim_params,
        source,
        start_line: start_span.line,
    })
}

/// Parses a top-level `export`, `for comptime`, or `comptime if` item.
pub(super) fn parse_export_item(
    tokens: &[Token],
    pos: &mut usize,
) -> Result<ExportItem, ParseError> {
    let mut cur = TokenCursor::new(tokens, pos);
    cur.parse_export_item()
}

// ---------------------------------------------------------------------------
// Comptime Evaluator & String Interpolation
// ---------------------------------------------------------------------------

type ComptimeEnv = BTreeMap<String, ComptimeValue>;

#[expect(
    clippy::too_many_lines,
    reason = "Evaluates all ComptimeExpr variants including comptime fn calls and codec associated constants."
)]
fn eval_comptime_expr(
    expr: &ComptimeExpr,
    env: &ComptimeEnv,
    registry: &V2Registry,
    span: Span,
) -> Result<ComptimeValue, ParseError> {
    match expr {
        ComptimeExpr::Int(n) => Ok(ComptimeValue::Int(*n)),
        ComptimeExpr::Bool(b) => Ok(ComptimeValue::Bool(*b)),
        ComptimeExpr::Str(s) => Ok(ComptimeValue::Str(interpolate_string(
            s, env, registry, span,
        )?)),
        ComptimeExpr::Ident(name) => {
            if let Some(v) = env.get(name) {
                Ok(v.clone())
            } else if is_valid_lam_dtype(name) {
                Ok(ComptimeValue::Dtype(name.clone()))
            } else if registry.lookup_codec(name).is_some() {
                Ok(ComptimeValue::Codec(name.clone()))
            } else {
                Ok(ComptimeValue::Ident(name.clone()))
            }
        }
        ComptimeExpr::IdentInterp(inner) => {
            let val = eval_comptime_expr(inner, env, registry, span)?;
            let text = match val {
                ComptimeValue::Str(s)
                | ComptimeValue::Ident(s)
                | ComptimeValue::Dtype(s)
                | ComptimeValue::Codec(s)
                | ComptimeValue::FnRef(s) => s,
                other => {
                    return Err(ParseError::new(
                        span,
                        format!(
                            "`ident(...)` expects a string expression, found `{}`",
                            other.display_text()
                        ),
                    ));
                }
            };
            if !is_valid_ident(&text) {
                return Err(ParseError::new(
                    span,
                    format!("`ident(...)` produced invalid identifier `{text}`"),
                ));
            }
            Ok(ComptimeValue::Ident(text))
        }
        ComptimeExpr::Unary { op, expr } => {
            let v = eval_comptime_expr(expr, env, registry, span)?;
            match (op, v) {
                (ComptimeUnaryOp::Neg, ComptimeValue::Int(n)) => Ok(ComptimeValue::Int(-n)),
                (ComptimeUnaryOp::Not, ComptimeValue::Bool(b)) => Ok(ComptimeValue::Bool(!b)),
                (ComptimeUnaryOp::Neg, other) => Err(ParseError::new(
                    span,
                    format!(
                        "unary `-` requires integer operand, found `{}`",
                        other.display_text()
                    ),
                )),
                (ComptimeUnaryOp::Not, other) => Err(ParseError::new(
                    span,
                    format!(
                        "unary `!` requires bool operand, found `{}`",
                        other.display_text()
                    ),
                )),
            }
        }
        ComptimeExpr::Binary { op, lhs, rhs } => {
            // Short-circuit logical ops.
            if *op == ComptimeBinOp::And {
                let l = eval_bool(lhs, env, registry, span)?;
                return Ok(ComptimeValue::Bool(
                    l && eval_bool(rhs, env, registry, span)?,
                ));
            }
            if *op == ComptimeBinOp::Or {
                let l = eval_bool(lhs, env, registry, span)?;
                return Ok(ComptimeValue::Bool(
                    l || eval_bool(rhs, env, registry, span)?,
                ));
            }
            let lv = eval_comptime_expr(lhs, env, registry, span)?;
            let rv = eval_comptime_expr(rhs, env, registry, span)?;
            eval_binary_values(*op, lv, rv, span)
        }
        ComptimeExpr::If {
            cond,
            then_expr,
            else_expr,
        } => {
            if eval_bool(cond, env, registry, span)? {
                eval_comptime_expr(then_expr, env, registry, span)
            } else {
                eval_comptime_expr(else_expr, env, registry, span)
            }
        }
        ComptimeExpr::Call { callee, args } => {
            let mut eval_args = Vec::with_capacity(args.len());
            for a in args {
                eval_args.push(eval_comptime_expr(a, env, registry, span)?);
            }
            let resolved_callee = if let Some((head, member)) = callee.split_once("::") {
                let cname = match env.get(head) {
                    Some(ComptimeValue::Codec(c)) => c.as_str(),
                    _ => head,
                };
                format!("{cname}::{member}")
            } else {
                callee.clone()
            };
            eval_comptime_fn_call(&resolved_callee, &eval_args, registry, span)
        }
        ComptimeExpr::CodecAssoc { codec, member } => {
            let resolved_codec = match env.get(codec) {
                Some(ComptimeValue::Codec(c)) => c.as_str(),
                _ => codec.as_str(),
            };
            eval_codec_assoc(resolved_codec, member, registry, span)
        }
    }
}

fn eval_bool(
    expr: &ComptimeExpr,
    env: &ComptimeEnv,
    registry: &V2Registry,
    span: Span,
) -> Result<bool, ParseError> {
    match eval_comptime_expr(expr, env, registry, span)? {
        ComptimeValue::Bool(b) => Ok(b),
        other => Err(ParseError::new(
            span,
            format!("expected comptime `bool`, found `{}`", other.display_text()),
        )),
    }
}

fn eval_int(
    expr: &ComptimeExpr,
    env: &ComptimeEnv,
    registry: &V2Registry,
    span: Span,
) -> Result<i64, ParseError> {
    match eval_comptime_expr(expr, env, registry, span)? {
        ComptimeValue::Int(n) => Ok(n),
        other => Err(ParseError::new(
            span,
            format!(
                "expected comptime integer, found `{}`",
                other.display_text()
            ),
        )),
    }
}

fn eval_binary_values(
    op: ComptimeBinOp,
    lhs: ComptimeValue,
    rhs: ComptimeValue,
    span: Span,
) -> Result<ComptimeValue, ParseError> {
    match (op, lhs, rhs) {
        (ComptimeBinOp::Add, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Int(a.wrapping_add(b)))
        }
        (ComptimeBinOp::Add, ComptimeValue::Str(a), ComptimeValue::Str(b)) => {
            Ok(ComptimeValue::Str(format!("{a}{b}")))
        }
        (ComptimeBinOp::Sub, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Int(a.wrapping_sub(b)))
        }
        (ComptimeBinOp::Mul, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Int(a.wrapping_mul(b)))
        }
        (ComptimeBinOp::Div, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            if b == 0 {
                return Err(ParseError::new(span, "comptime integer division by zero"));
            }
            Ok(ComptimeValue::Int(a / b))
        }
        (ComptimeBinOp::Rem, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            if b == 0 {
                return Err(ParseError::new(span, "comptime integer remainder by zero"));
            }
            Ok(ComptimeValue::Int(a % b))
        }
        (ComptimeBinOp::Lt, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Bool(a < b))
        }
        (ComptimeBinOp::Le, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Bool(a <= b))
        }
        (ComptimeBinOp::Gt, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Bool(a > b))
        }
        (ComptimeBinOp::Ge, ComptimeValue::Int(a), ComptimeValue::Int(b)) => {
            Ok(ComptimeValue::Bool(a >= b))
        }
        (ComptimeBinOp::Eq, a, b) => Ok(ComptimeValue::Bool(comptime_values_equal(&a, &b))),
        (ComptimeBinOp::Ne, a, b) => Ok(ComptimeValue::Bool(!comptime_values_equal(&a, &b))),
        (op, a, b) => Err(ParseError::new(
            span,
            format!(
                "invalid comptime binary operation `{}` on `{}` and `{}`",
                op.symbol(),
                a.display_text(),
                b.display_text()
            ),
        )),
    }
}

fn comptime_values_equal(a: &ComptimeValue, b: &ComptimeValue) -> bool {
    match (a, b) {
        (
            ComptimeValue::Dtype(x)
            | ComptimeValue::Ident(x)
            | ComptimeValue::Codec(x)
            | ComptimeValue::FnRef(x),
            ComptimeValue::Dtype(y)
            | ComptimeValue::Ident(y)
            | ComptimeValue::Codec(y)
            | ComptimeValue::FnRef(y),
        ) => x == y,
        _ => a == b,
    }
}

/// Interpolates `{comptime_expr}` placeholders inside a string literal (`{{` / `}}` escape
/// literal braces).
fn interpolate_string(
    s: &str,
    env: &ComptimeEnv,
    registry: &V2Registry,
    span: Span,
) -> Result<String, ParseError> {
    if !s.contains('{') && !s.contains('}') {
        return Ok(s.to_owned());
    }
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '{' {
            if i + 1 < chars.len() && chars[i + 1] == '{' {
                out.push('{');
                i += 2;
                continue;
            }
            let start = i + 1;
            let mut j = start;
            let mut depth = 1usize;
            while j < chars.len() && depth > 0 {
                if chars[j] == '{' {
                    depth += 1;
                } else if chars[j] == '}' {
                    depth -= 1;
                }
                if depth > 0 {
                    j += 1;
                }
            }
            if depth != 0 {
                return Err(ParseError::new(
                    span,
                    format!("unterminated `{{` interpolation in string \"{s}\""),
                ));
            }
            let inner: String = chars[start..j].iter().collect();
            let toks = tokenize(&inner).map_err(|e| {
                ParseError::new(
                    span,
                    format!("invalid interpolation `{{{inner}}}`: {}", e.message),
                )
            })?;
            let mut p = 0usize;
            let mut cur = Cursor {
                tokens: &toks,
                pos: &mut p,
            };
            let expr = cur.parse_comptime_expr(false).map_err(|e| {
                ParseError::new(
                    span,
                    format!("invalid interpolation `{{{inner}}}`: {}", e.message),
                )
            })?;
            if cur.peek().kind != TokenKind::Eof {
                return Err(ParseError::new(
                    span,
                    format!("unexpected trailing tokens in interpolation `{{{inner}}}`"),
                ));
            }
            let val = eval_comptime_expr(&expr, env, registry, span)?;
            out.push_str(&val.display_text());
            i = j + 1;
        } else if chars[i] == '}' {
            if i + 1 < chars.len() && chars[i + 1] == '}' {
                out.push('}');
                i += 2;
            } else {
                return Err(ParseError::new(
                    span,
                    format!("unmatched `}}` in interpolated string \"{s}\" (escape as `}}}}`)"),
                ));
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    Ok(out)
}

fn eval_iterable(
    binding: &ComptimeBinding,
    iter: &ComptimeIterable,
    env: &ComptimeEnv,
    registry: &V2Registry,
    span: Span,
) -> Result<Vec<Vec<(String, ComptimeValue)>>, ParseError> {
    match (binding, iter) {
        (ComptimeBinding::Single(var), ComptimeIterable::Exclusive { start, end }) => {
            let s = eval_int(start, env, registry, span)?;
            let e = eval_int(end, env, registry, span)?;
            let count = e.saturating_sub(s).max(0);
            if usize::try_from(count).unwrap_or(usize::MAX) > MAX_COMPTIME_ITERS {
                return Err(ParseError::new(
                    span,
                    format!(
                        "comptime range `{s}..{e}` exceeds limit of {MAX_COMPTIME_ITERS} iterations"
                    ),
                ));
            }
            Ok((s..e)
                .map(|v| vec![(var.clone(), ComptimeValue::Int(v))])
                .collect())
        }
        (ComptimeBinding::Single(var), ComptimeIterable::Inclusive { start, end }) => {
            let s = eval_int(start, env, registry, span)?;
            let e = eval_int(end, env, registry, span)?;
            let count = if e >= s {
                e.saturating_sub(s).saturating_add(1)
            } else {
                0
            };
            if usize::try_from(count).unwrap_or(usize::MAX) > MAX_COMPTIME_ITERS {
                return Err(ParseError::new(
                    span,
                    format!(
                        "comptime range `{s}..={e}` exceeds limit of {MAX_COMPTIME_ITERS} iterations"
                    ),
                ));
            }
            Ok((s..=e)
                .map(|v| vec![(var.clone(), ComptimeValue::Int(v))])
                .collect())
        }
        (ComptimeBinding::Single(var), ComptimeIterable::List(items)) => {
            let mut rows = Vec::with_capacity(items.len());
            for item in items {
                let v = eval_comptime_expr(item, env, registry, span)?;
                rows.push(vec![(var.clone(), v)]);
            }
            Ok(rows)
        }
        (ComptimeBinding::Tuple(vars), ComptimeIterable::TupleList(tuple_rows)) => {
            let mut rows = Vec::with_capacity(tuple_rows.len());
            for elems in tuple_rows {
                if elems.len() != vars.len() {
                    return Err(ParseError::new(
                        span,
                        format!(
                            "comptime tuple arity mismatch: expected {} elements, found {}",
                            vars.len(),
                            elems.len()
                        ),
                    ));
                }
                let mut row = Vec::with_capacity(vars.len());
                for (var, expr) in vars.iter().zip(elems.iter()) {
                    row.push((var.clone(), eval_comptime_expr(expr, env, registry, span)?));
                }
                rows.push(row);
            }
            Ok(rows)
        }
        (ComptimeBinding::Tuple(_), _) => Err(ParseError::new(
            span,
            "tuple binding `for comptime (a, b)` requires a list of tuples `[(...), ...]`",
        )),
        (ComptimeBinding::Single(_), ComptimeIterable::TupleList(_)) => Err(ParseError::new(
            span,
            "single binding `for comptime x` cannot iterate over a list of tuples; use `for comptime (a, b)`",
        )),
    }
}

fn coerce_param_value(
    param: &KernelGenericParam,
    val: ComptimeValue,
    registry: &V2Registry,
    span: Span,
) -> Result<ComptimeValue, ParseError> {
    match (&param.kind, val) {
        (KernelGenericParamKind::Dtype, ComptimeValue::Dtype(d)) => Ok(ComptimeValue::Dtype(d)),
        (KernelGenericParamKind::Dtype, ComptimeValue::Ident(d)) if is_valid_lam_dtype(&d) => {
            Ok(ComptimeValue::Dtype(d))
        }
        (KernelGenericParamKind::Dtype, other) => Err(ParseError::new(
            span,
            format!(
                "generic dtype parameter `{}` expects a valid `.lam` dtype (`bf16`, `f16`, `f32`, ...), found `{}`",
                param.name,
                other.display_text()
            ),
        )),
        (KernelGenericParamKind::Codec, ComptimeValue::Codec(c) | ComptimeValue::Ident(c)) => {
            if registry.lookup_codec(&c).is_none() {
                return Err(ParseError::new(
                    span,
                    format!(
                        "generic `Codec` parameter `{}` references unknown codec `{c}` (declare `codec {c} {{ ... }}`)",
                        param.name
                    ),
                ));
            }
            Ok(ComptimeValue::Codec(c))
        }
        (KernelGenericParamKind::Codec, other) => Err(ParseError::new(
            span,
            format!(
                "generic `Codec` parameter `{}` expects a declared `codec` name, found `{}`",
                param.name,
                other.display_text()
            ),
        )),
        (KernelGenericParamKind::ComptimeU32, ComptimeValue::Int(n)) => {
            if u32::try_from(n).is_err() {
                return Err(ParseError::new(
                    span,
                    format!(
                        "comptime `u32` parameter `{}` out of range: `{n}`",
                        param.name
                    ),
                ));
            }
            Ok(ComptimeValue::Int(n))
        }
        (KernelGenericParamKind::ComptimeI64, ComptimeValue::Int(n)) => Ok(ComptimeValue::Int(n)),
        (KernelGenericParamKind::ComptimeBool, ComptimeValue::Bool(b)) => {
            Ok(ComptimeValue::Bool(b))
        }
        (KernelGenericParamKind::ComptimeStr, ComptimeValue::Str(s)) => Ok(ComptimeValue::Str(s)),
        (
            KernelGenericParamKind::ComptimeIdent,
            ComptimeValue::Ident(id)
            | ComptimeValue::Dtype(id)
            | ComptimeValue::Codec(id)
            | ComptimeValue::FnRef(id),
        ) => Ok(ComptimeValue::Ident(id)),
        (
            KernelGenericParamKind::ComptimeFn(sig),
            ComptimeValue::FnRef(fname) | ComptimeValue::Ident(fname),
        ) => {
            validate_fn_arg_matches_sig(&fname, sig, registry, span)?;
            Ok(ComptimeValue::FnRef(fname))
        }
        (kind, other) => Err(ParseError::new(
            span,
            format!(
                "comptime parameter `{}: {}` received incompatible value `{}`",
                param.name,
                kind.display_label(),
                other.display_text()
            ),
        )),
    }
}

// ---------------------------------------------------------------------------
// Token-Stream Monomorphizer
// ---------------------------------------------------------------------------

/// Expands top-level `export` / `for comptime` / `comptime if` directives against the
/// registered `templates` map, producing concrete kernel token streams ready for
/// `Parser::parse_kernel_with_attrs`.
pub(super) fn expand_export_items(
    items: &[ExportItem],
    templates: &BTreeMap<String, &KernelTemplateDef>,
    registry: &V2Registry,
    base_span: Span,
) -> Result<Vec<ExpandedKernelTokens>, ParseError> {
    let mut out = Vec::new();
    let env = ComptimeEnv::new();
    expand_export_items_rec(items, templates, registry, &env, base_span, &mut out)?;
    Ok(out)
}

fn expand_export_items_rec(
    items: &[ExportItem],
    templates: &BTreeMap<String, &KernelTemplateDef>,
    registry: &V2Registry,
    env: &ComptimeEnv,
    span: Span,
    out: &mut Vec<ExpandedKernelTokens>,
) -> Result<(), ParseError> {
    for item in items {
        match item {
            ExportItem::Export(spec) => {
                let expanded = instantiate_export(spec, templates, registry, env, span)?;
                out.push(expanded);
            }
            ExportItem::ForComptime {
                binding,
                iter,
                body,
            } => {
                let rows = eval_iterable(binding, iter, env, registry, span)?;
                for row in rows {
                    let mut child_env = env.clone();
                    for (k, v) in row {
                        child_env.insert(k, v);
                    }
                    expand_export_items_rec(body, templates, registry, &child_env, span, out)?;
                }
            }
            ExportItem::ComptimeIf {
                cond,
                then_body,
                else_body,
            } => {
                let branch = if eval_bool(cond, env, registry, span)? {
                    then_body
                } else {
                    else_body
                };
                expand_export_items_rec(branch, templates, registry, env, span, out)?;
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Binds positional/default comptime args, resolves alias/doc override, and captures SymbolProvenance."
)]
fn instantiate_export(
    spec: &KernelExportSpec,
    templates: &BTreeMap<String, &KernelTemplateDef>,
    registry: &V2Registry,
    outer_env: &ComptimeEnv,
    span: Span,
) -> Result<ExpandedKernelTokens, ParseError> {
    let Some(&tmpl) = templates.get(&spec.template) else {
        return Err(ParseError::new(
            span,
            format!(
                "`export` references unknown generic kernel template `{}`",
                spec.template
            ),
        ));
    };
    if spec.args.len() > tmpl.params.len() {
        return Err(ParseError::new(
            span,
            format!(
                "template `{}` takes at most {} generic argument(s), got {}",
                tmpl.name,
                tmpl.params.len(),
                spec.args.len()
            ),
        ));
    }

    let mut tmpl_env = ComptimeEnv::new();
    let mut resolved_args = Vec::with_capacity(tmpl.params.len());
    for (idx, param) in tmpl.params.iter().enumerate() {
        let raw_val = if let Some(arg_expr) = spec.args.get(idx) {
            eval_comptime_expr(arg_expr, outer_env, registry, span)?
        } else if let Some(default_expr) = &param.default {
            eval_comptime_expr(default_expr, &tmpl_env, registry, span)?
        } else {
            return Err(ParseError::new(
                span,
                format!(
                    "missing required generic argument `{}` for template `{}`",
                    param.name, tmpl.name
                ),
            ));
        };
        let coerced = coerce_param_value(param, raw_val, registry, span)?;
        resolved_args.push(coerced.clone());
        tmpl_env.insert(param.name.clone(), coerced);
    }

    // Resolve exported kernel symbol name.
    let export_name = if let Some(alias_expr) = &spec.alias {
        // Allow alias expression to reference both outer loop vars AND template params.
        let mut name_env = outer_env.clone();
        for (k, v) in &tmpl_env {
            name_env.insert(k.clone(), v.clone());
        }
        let val = eval_comptime_expr(alias_expr, &name_env, registry, span)?;
        match val {
            ComptimeValue::Str(s)
            | ComptimeValue::Ident(s)
            | ComptimeValue::Dtype(s)
            | ComptimeValue::Codec(s)
            | ComptimeValue::FnRef(s) => s,
            other => {
                return Err(ParseError::new(
                    span,
                    format!(
                        "`export ... as ...` expects an identifier or string, found `{}`",
                        other.display_text()
                    ),
                ));
            }
        }
    } else {
        let mut s = tmpl.name.clone();
        for a in &resolved_args {
            s.push('_');
            s.push_str(&a.display_text());
        }
        s
    };
    if !is_valid_ident(&export_name) {
        return Err(ParseError::new(
            span,
            format!("exported kernel name `{export_name}` is not a valid identifier"),
        ));
    }

    let doc_override = if let Some(doc_tmpl) = &spec.doc {
        let mut doc_env = outer_env.clone();
        for (k, v) in &tmpl_env {
            doc_env.insert(k.clone(), v.clone());
        }
        Some(interpolate_string(doc_tmpl, &doc_env, registry, span)?)
    } else {
        None
    };

    let export_span = if spec.line > 0 {
        Span {
            line: spec.line,
            col: spec.col.max(1),
        }
    } else {
        span
    };
    let bound_args: Vec<(String, String)> = tmpl
        .params
        .iter()
        .zip(resolved_args.iter())
        .map(|(p, v)| (p.name.clone(), v.display_text()))
        .collect();
    let tokens = monomorphize_template_tokens(
        tmpl,
        &tmpl_env,
        registry,
        &export_name,
        doc_override.as_deref(),
    )?;
    Ok(ExpandedKernelTokens {
        name: export_name,
        span: export_span,
        template: tmpl.name.clone(),
        template_line: tmpl.start_line,
        bound_args,
        tokens,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "Assembles doc override, attributes, preserved dim params, codec ABI expansion, and expanded template token stream."
)]
fn monomorphize_template_tokens(
    tmpl: &KernelTemplateDef,
    env: &ComptimeEnv,
    registry: &V2Registry,
    export_name: &str,
    doc_override: Option<&str>,
) -> Result<Vec<Token>, ParseError> {
    let mut raw_tokens = tokenize(&tmpl.source)?;
    let line_offset = tmpl.start_line.saturating_sub(1);
    for tok in &mut raw_tokens {
        tok.span.line += line_offset;
    }

    let empty_codec_bindings = BTreeMap::new();
    let kw_pos = skip_attr_tokens(&raw_tokens, 0);
    let mut out = Vec::with_capacity(raw_tokens.len());

    // 1. Expand leading attributes (stripping template #[doc(...)] if export overrides it).
    if let Some(doc) = doc_override {
        let dspan = raw_tokens[0].span;
        out.push(Token {
            kind: TokenKind::Hash,
            span: dspan,
        });
        out.push(Token {
            kind: TokenKind::LBracket,
            span: dspan,
        });
        out.push(Token {
            kind: TokenKind::Ident("doc".to_owned()),
            span: dspan,
        });
        out.push(Token {
            kind: TokenKind::LParen,
            span: dspan,
        });
        out.push(Token {
            kind: TokenKind::String(doc.to_owned()),
            span: dspan,
        });
        out.push(Token {
            kind: TokenKind::RParen,
            span: dspan,
        });
        out.push(Token {
            kind: TokenKind::RBracket,
            span: dspan,
        });
    }
    let mut ai = 0usize;
    while ai < kw_pos {
        let attr_end = skip_single_attr(&raw_tokens, ai);
        let is_doc_attr = ai + 2 < attr_end
            && matches!(&raw_tokens[ai + 2].kind, TokenKind::Ident(s) if s == "doc");
        if !(is_doc_attr && doc_override.is_some()) {
            expand_token_slice(
                &raw_tokens[ai..attr_end],
                env,
                registry,
                &empty_codec_bindings,
                &mut out,
            )?;
        }
        ai = attr_end;
    }

    // 2. Emit `kernel <export_name>` + optional preserved `<dim_params>`.
    let kspan = raw_tokens[kw_pos].span;
    out.push(Token {
        kind: TokenKind::Ident("kernel".to_owned()),
        span: kspan,
    });
    out.push(Token {
        kind: TokenKind::Ident(export_name.to_owned()),
        span: raw_tokens[kw_pos + 1].span,
    });
    if !tmpl.dim_params.is_empty() {
        out.push(Token {
            kind: TokenKind::Lt,
            span: kspan,
        });
        for (i, dp) in tmpl.dim_params.iter().enumerate() {
            if i > 0 {
                out.push(Token {
                    kind: TokenKind::Comma,
                    span: kspan,
                });
            }
            out.push(Token {
                kind: TokenKind::Ident(dp.name.clone()),
                span: kspan,
            });
            out.push(Token {
                kind: TokenKind::Colon,
                span: kspan,
            });
            out.push(Token {
                kind: TokenKind::Ident("dim".to_owned()),
                span: kspan,
            });
            if let Some(def) = dp.default {
                out.push(Token {
                    kind: TokenKind::Eq,
                    span: kspan,
                });
                out.push(Token {
                    kind: TokenKind::Int(def),
                    span: kspan,
                });
            }
        }
        out.push(Token {
            kind: TokenKind::Gt,
            span: kspan,
        });
    }

    // 3. Skip the `<...>` generic parameter header.
    let mut after_gen = kw_pos + 2;
    if raw_tokens[after_gen].kind == TokenKind::Lt {
        after_gen += 1;
        let mut depth = 1usize;
        let mut pdepth = 0usize;
        let mut bdepth = 0usize;
        while after_gen < raw_tokens.len() && depth > 0 {
            match raw_tokens[after_gen].kind {
                TokenKind::LParen => pdepth += 1,
                TokenKind::RParen => pdepth = pdepth.saturating_sub(1),
                TokenKind::LBrace => bdepth += 1,
                TokenKind::RBrace => bdepth = bdepth.saturating_sub(1),
                TokenKind::Lt if pdepth == 0 && bdepth == 0 => depth += 1,
                TokenKind::Gt if pdepth == 0 && bdepth == 0 => depth -= 1,
                TokenKind::Eof => break,
                _ => {}
            }
            after_gen += 1;
        }
    }

    // 4. If a `(...)` parameter list follows, expand comptime conditionals inside it first, then
    //    expand any `W: Codec` parameters into `<storage>` + companion buffers and capture
    //    `codec_bindings` for auto-companion threading in `W::decode_*(w, ...)`.
    let mut codec_bindings = BTreeMap::new();
    let mut body_start = after_gen;
    if after_gen < raw_tokens.len() && raw_tokens[after_gen].kind == TokenKind::LParen {
        let lparen_span = raw_tokens[after_gen].span;
        let mut pi = after_gen + 1;
        let mut pdepth = 1usize;
        while pi < raw_tokens.len() && pdepth > 0 {
            match raw_tokens[pi].kind {
                TokenKind::LParen => pdepth += 1,
                TokenKind::RParen => pdepth -= 1,
                TokenKind::Eof => break,
                _ => {}
            }
            if pdepth > 0 {
                pi += 1;
            }
        }
        let rparen_idx = pi;
        let rparen_span = raw_tokens.get(rparen_idx).map_or(lparen_span, |t| t.span);

        // First expand any `comptime if` / dtype params inside the parameter list, keeping
        // `Codec` names intact so `expand_codec_param_list_tokens` sees them.
        let mut expanded_params_raw = Vec::new();
        expand_token_slice(
            &raw_tokens[after_gen + 1..rparen_idx],
            env,
            registry,
            &empty_codec_bindings,
            &mut expanded_params_raw,
        )?;
        let (expanded_params, bindings) =
            expand_codec_param_list_tokens(&expanded_params_raw, env, registry);
        codec_bindings = bindings;

        out.push(Token {
            kind: TokenKind::LParen,
            span: lparen_span,
        });
        out.extend(expanded_params);
        out.push(Token {
            kind: TokenKind::RParen,
            span: rparen_span,
        });
        body_start = (rparen_idx + 1).min(raw_tokens.len());
    }

    let end_without_eof = raw_tokens.len().saturating_sub(usize::from(matches!(
        raw_tokens.last().map(|t| &t.kind),
        Some(TokenKind::Eof)
    )));
    expand_token_slice(
        &raw_tokens[body_start..end_without_eof],
        env,
        registry,
        &codec_bindings,
        &mut out,
    )?;

    let eof_span = raw_tokens
        .last()
        .map_or(Span { line: 1, col: 1 }, |t| t.span);
    out.push(Token {
        kind: TokenKind::Eof,
        span: eof_span,
    });
    Ok(out)
}

fn skip_single_attr(tokens: &[Token], start: usize) -> usize {
    if start + 1 >= tokens.len()
        || tokens[start].kind != TokenKind::Hash
        || tokens[start + 1].kind != TokenKind::LBracket
    {
        return start + 1;
    }
    let mut i = start + 2;
    let mut depth = 1usize;
    while i < tokens.len() && depth > 0 {
        match tokens[i].kind {
            TokenKind::LBracket => depth += 1,
            TokenKind::RBracket => depth -= 1,
            TokenKind::Eof => break,
            _ => {}
        }
        i += 1;
    }
    i
}

fn capture_braced_slice(tokens: &[Token], pos: &mut usize) -> Result<(usize, usize), ParseError> {
    if *pos >= tokens.len() || tokens[*pos].kind != TokenKind::LBrace {
        let sp = tokens
            .get(*pos)
            .map_or(Span { line: 1, col: 1 }, |t| t.span);
        return Err(ParseError::new(sp, "expected `{` in comptime block"));
    }
    let open_span = tokens[*pos].span;
    *pos += 1;
    let body_start = *pos;
    let mut depth = 1usize;
    while *pos < tokens.len() && depth > 0 {
        match tokens[*pos].kind {
            TokenKind::LBrace => depth += 1,
            TokenKind::RBrace => depth -= 1,
            TokenKind::Eof => {
                return Err(ParseError::new(
                    open_span,
                    "unterminated `{` in comptime block",
                ));
            }
            _ => {}
        }
        if depth > 0 {
            *pos += 1;
        }
    }
    if depth != 0 {
        return Err(ParseError::new(
            open_span,
            "unterminated `{` in comptime block",
        ));
    }
    let body_end = *pos;
    *pos += 1; // consume closing `}`
    Ok((body_start, body_end))
}

#[expect(
    clippy::too_many_lines,
    reason = "Expands codec paths, comptime if/for, comptime(...), ident(...), string interpolation, and bound params."
)]
fn expand_token_slice(
    tokens: &[Token],
    env: &ComptimeEnv,
    registry: &V2Registry,
    codec_bindings: &BTreeMap<String, CodecParamBinding>,
    out: &mut Vec<Token>,
) -> Result<(), ParseError> {
    let mut i = 0usize;
    while i < tokens.len() {
        // Codec associated paths (`W::group_size`, `W::storage`, `W::decode_elem(w, ...)`).
        if let Some(next_i) = try_expand_codec_path_in_tokens(
            tokens,
            i,
            env,
            registry,
            codec_bindings,
            out,
            |arg_toks, dst| expand_token_slice(arg_toks, env, registry, codec_bindings, dst),
        )? {
            i = next_i;
            continue;
        }
        let tok = &tokens[i];
        match &tok.kind {
            // `comptime if <cond> { ... } [else if ...]* [else { ... }]`
            TokenKind::Ident(s)
                if s == "comptime"
                    && i + 1 < tokens.len()
                    && matches!(&tokens[i + 1].kind, TokenKind::Ident(n) if n == "if") =>
            {
                i += 1; // consume `comptime`, now at `if`
                expand_comptime_if_tokens(tokens, &mut i, env, registry, codec_bindings, out)?;
            }
            // `comptime for <binding> in <iterable> { ... }`
            TokenKind::Ident(s)
                if s == "comptime"
                    && i + 1 < tokens.len()
                    && matches!(&tokens[i + 1].kind, TokenKind::Ident(n) if n == "for") =>
            {
                let span = tok.span;
                i += 2; // consume `comptime for`
                let mut cur = Cursor {
                    tokens,
                    pos: &mut i,
                };
                let binding = cur.parse_comptime_binding()?;
                cur.expect_keyword("in")?;
                let iter = cur.parse_comptime_iterable()?;
                let (bstart, bend) = capture_braced_slice(tokens, &mut i)?;
                let rows = eval_iterable(&binding, &iter, env, registry, span)?;
                for row in rows {
                    let mut child_env = env.clone();
                    for (k, v) in row {
                        child_env.insert(k, v);
                    }
                    expand_token_slice(
                        &tokens[bstart..bend],
                        &child_env,
                        registry,
                        codec_bindings,
                        out,
                    )?;
                }
            }
            // `comptime(<expr>)`
            TokenKind::Ident(s)
                if s == "comptime"
                    && i + 1 < tokens.len()
                    && tokens[i + 1].kind == TokenKind::LParen =>
            {
                let span = tok.span;
                i += 2; // consume `comptime (`
                let mut cur = Cursor {
                    tokens,
                    pos: &mut i,
                };
                let expr = cur.parse_comptime_expr(false)?;
                cur.expect(&TokenKind::RParen)?;
                let val = eval_comptime_expr(&expr, env, registry, span)?;
                val.push_tokens(span, out);
            }
            // `ident(<str_expr>)`
            TokenKind::Ident(s)
                if s == "ident"
                    && i + 1 < tokens.len()
                    && tokens[i + 1].kind == TokenKind::LParen =>
            {
                let span = tok.span;
                i += 2; // consume `ident (`
                let mut cur = Cursor {
                    tokens,
                    pos: &mut i,
                };
                let inner = cur.parse_comptime_expr(false)?;
                cur.expect(&TokenKind::RParen)?;
                let val = eval_comptime_expr(
                    &ComptimeExpr::IdentInterp(Box::new(inner)),
                    env,
                    registry,
                    span,
                )?;
                val.push_tokens(span, out);
            }
            TokenKind::String(s) => {
                let resolved = interpolate_string(s, env, registry, tok.span)?;
                out.push(Token {
                    kind: TokenKind::String(resolved),
                    span: tok.span,
                });
                i += 1;
            }
            TokenKind::Ident(s) => {
                if let Some(val) = env.get(s) {
                    val.push_tokens(tok.span, out);
                } else {
                    out.push(tok.clone());
                }
                i += 1;
            }
            _ => {
                out.push(tok.clone());
                i += 1;
            }
        }
    }
    Ok(())
}

fn expr_references_target_predicate(expr: &ComptimeExpr, env: &ComptimeEnv) -> bool {
    match expr {
        ComptimeExpr::Ident(name) => {
            !env.contains_key(name) && crate::dsl::block_comptime::is_target_comptime_ident(name)
        }
        ComptimeExpr::IdentInterp(inner) | ComptimeExpr::Unary { expr: inner, .. } => {
            expr_references_target_predicate(inner, env)
        }
        ComptimeExpr::Binary { lhs, rhs, .. } => {
            expr_references_target_predicate(lhs, env) || expr_references_target_predicate(rhs, env)
        }
        ComptimeExpr::If {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_references_target_predicate(cond, env)
                || expr_references_target_predicate(then_expr, env)
                || expr_references_target_predicate(else_expr, env)
        }
        ComptimeExpr::Call { args, .. } => args
            .iter()
            .any(|a| expr_references_target_predicate(a, env)),
        ComptimeExpr::CodecAssoc { .. }
        | ComptimeExpr::Int(_)
        | ComptimeExpr::Bool(_)
        | ComptimeExpr::Str(_) => false,
    }
}

fn emit_braced_expansion(
    tokens: &[Token],
    env: &ComptimeEnv,
    registry: &V2Registry,
    codec_bindings: &BTreeMap<String, CodecParamBinding>,
    span: Span,
    out: &mut Vec<Token>,
) -> Result<(), ParseError> {
    out.push(Token {
        kind: TokenKind::LBrace,
        span,
    });
    expand_token_slice(tokens, env, registry, codec_bindings, out)?;
    out.push(Token {
        kind: TokenKind::RBrace,
        span,
    });
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Evaluates monomorphization-time comptime if chains while deferring target-arch predicates to Pass 0."
)]
fn expand_comptime_if_tokens(
    tokens: &[Token],
    pos: &mut usize,
    env: &ComptimeEnv,
    registry: &V2Registry,
    codec_bindings: &BTreeMap<String, CodecParamBinding>,
    out: &mut Vec<Token>,
) -> Result<(), ParseError> {
    let mut taken = false;
    let mut deferred = false;
    loop {
        let if_span = tokens[*pos].span;
        *pos += 1; // consume `if` or `comptime_if`
        let cond_start = *pos;
        let mut cur = Cursor { tokens, pos };
        let cond = cur.parse_comptime_expr(false)?;
        let cond_end = *pos;
        let (tstart, tend) = capture_braced_slice(tokens, pos)?;
        if !taken {
            if expr_references_target_predicate(&cond, env) {
                if deferred {
                    out.push(Token {
                        kind: TokenKind::Ident("else".to_owned()),
                        span: if_span,
                    });
                }
                deferred = true;
                out.push(Token {
                    kind: TokenKind::Ident("comptime_if".to_owned()),
                    span: if_span,
                });
                out.push(Token {
                    kind: TokenKind::LParen,
                    span: if_span,
                });
                expand_token_slice(
                    &tokens[cond_start..cond_end],
                    env,
                    registry,
                    codec_bindings,
                    out,
                )?;
                out.push(Token {
                    kind: TokenKind::RParen,
                    span: if_span,
                });
                emit_braced_expansion(
                    &tokens[tstart..tend],
                    env,
                    registry,
                    codec_bindings,
                    if_span,
                    out,
                )?;
            } else if eval_bool(&cond, env, registry, if_span)? {
                taken = true;
                if deferred {
                    out.push(Token {
                        kind: TokenKind::Ident("else".to_owned()),
                        span: if_span,
                    });
                    emit_braced_expansion(
                        &tokens[tstart..tend],
                        env,
                        registry,
                        codec_bindings,
                        if_span,
                        out,
                    )?;
                } else {
                    expand_token_slice(&tokens[tstart..tend], env, registry, codec_bindings, out)?;
                }
            }
        }
        if *pos < tokens.len() && matches!(&tokens[*pos].kind, TokenKind::Ident(s) if s == "else") {
            let else_span = tokens[*pos].span;
            *pos += 1; // consume `else`
            if *pos < tokens.len()
                && matches!(&tokens[*pos].kind, TokenKind::Ident(s) if s == "if" || s == "comptime_if")
            {
                continue;
            }
            if *pos + 1 < tokens.len()
                && matches!(&tokens[*pos].kind, TokenKind::Ident(s) if s == "comptime")
                && matches!(&tokens[*pos + 1].kind, TokenKind::Ident(s) if s == "if")
            {
                *pos += 1; // consume `comptime`, now at `if`
                continue;
            }
            let (estart, eend) = capture_braced_slice(tokens, pos)?;
            if !taken {
                if deferred {
                    out.push(Token {
                        kind: TokenKind::Ident("else".to_owned()),
                        span: else_span,
                    });
                    emit_braced_expansion(
                        &tokens[estart..eend],
                        env,
                        registry,
                        codec_bindings,
                        else_span,
                        out,
                    )?;
                } else {
                    expand_token_slice(&tokens[estart..eend], env, registry, codec_bindings, out)?;
                }
            }
        }
        break;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Canonical Pretty-Printer for Templates & Export Items
// ---------------------------------------------------------------------------

/// Formats a [`KernelTemplateDef`] preserving its canonical source definition.
pub(super) fn format_kernel_template(out: &mut String, tmpl: &KernelTemplateDef) {
    out.push_str(tmpl.source.trim());
}

/// Formats a top-level [`ExportItem`] (`export`, `for comptime`, or `comptime if`).
pub(super) fn format_export_item(out: &mut String, item: &ExportItem, indent: &str) {
    match item {
        ExportItem::Export(spec) => {
            if let Some(doc) = &spec.doc {
                let _ = writeln!(out, "{indent}#[doc({})]", format_quoted(doc));
            }
            let _ = write!(out, "{indent}export {}", spec.template);
            if !spec.args.is_empty() {
                out.push('<');
                for (i, arg) in spec.args.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    format_comptime_expr(out, arg, true);
                }
                out.push('>');
            }
            if let Some(alias) = &spec.alias {
                out.push_str(" as ");
                format_comptime_expr(out, alias, false);
            }
            out.push(';');
        }
        ExportItem::ForComptime {
            binding,
            iter,
            body,
        } => {
            let _ = write!(out, "{indent}for comptime ");
            match binding {
                ComptimeBinding::Single(v) => out.push_str(v),
                ComptimeBinding::Tuple(vs) => {
                    out.push('(');
                    for (i, v) in vs.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        out.push_str(v);
                    }
                    out.push(')');
                }
            }
            out.push_str(" in ");
            format_comptime_iterable(out, iter, indent);
            out.push_str(" {\n");
            let child_indent = format!("{indent}    ");
            for child in body {
                format_export_item(out, child, &child_indent);
                out.push('\n');
            }
            let _ = write!(out, "{indent}}}");
        }
        ExportItem::ComptimeIf {
            cond,
            then_body,
            else_body,
        } => {
            let _ = write!(out, "{indent}comptime if ");
            format_comptime_expr(out, cond, false);
            out.push_str(" {\n");
            let child_indent = format!("{indent}    ");
            for child in then_body {
                format_export_item(out, child, &child_indent);
                out.push('\n');
            }
            let _ = write!(out, "{indent}}}");
            if !else_body.is_empty() {
                out.push_str(" else {\n");
                for child in else_body {
                    format_export_item(out, child, &child_indent);
                    out.push('\n');
                }
                let _ = write!(out, "{indent}}}");
            }
        }
    }
}

fn format_comptime_iterable(out: &mut String, iter: &ComptimeIterable, indent: &str) {
    match iter {
        ComptimeIterable::Exclusive { start, end } => {
            format_comptime_expr(out, start, false);
            out.push_str("..");
            format_comptime_expr(out, end, false);
        }
        ComptimeIterable::Inclusive { start, end } => {
            format_comptime_expr(out, start, false);
            out.push_str("..=");
            format_comptime_expr(out, end, false);
        }
        ComptimeIterable::List(items) => {
            out.push('[');
            for (i, it) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                format_comptime_expr(out, it, false);
            }
            out.push(']');
        }
        ComptimeIterable::TupleList(rows) => {
            if rows.len() <= 2 {
                out.push('[');
                for (i, row) in rows.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    format_tuple_row(out, row);
                }
                out.push(']');
            } else {
                out.push_str("[\n");
                let row_indent = format!("{indent}    ");
                for row in rows {
                    out.push_str(&row_indent);
                    format_tuple_row(out, row);
                    out.push_str(",\n");
                }
                let _ = write!(out, "{indent}]");
            }
        }
    }
}

fn format_tuple_row(out: &mut String, row: &[ComptimeExpr]) {
    out.push('(');
    for (i, e) in row.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        format_comptime_expr(out, e, false);
    }
    out.push(')');
}

fn format_comptime_expr(out: &mut String, expr: &ComptimeExpr, in_angles: bool) {
    match expr {
        ComptimeExpr::Int(n) => {
            let _ = write!(out, "{n}");
        }
        ComptimeExpr::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        ComptimeExpr::Str(s) => out.push_str(&format_quoted(s)),
        ComptimeExpr::Ident(id) => out.push_str(id),
        ComptimeExpr::IdentInterp(inner) => {
            out.push_str("ident(");
            format_comptime_expr(out, inner, false);
            out.push(')');
        }
        ComptimeExpr::Unary { op, expr } => {
            out.push_str(match op {
                ComptimeUnaryOp::Neg => "-",
                ComptimeUnaryOp::Not => "!",
            });
            let wrap = matches!(
                expr.as_ref(),
                ComptimeExpr::Binary { .. } | ComptimeExpr::If { .. }
            );
            if wrap {
                out.push('(');
            }
            format_comptime_expr(out, expr, false);
            if wrap {
                out.push(')');
            }
        }
        ComptimeExpr::Binary { op, lhs, rhs } => {
            let wrap = in_angles && *op == ComptimeBinOp::Gt;
            if wrap {
                out.push('(');
            }
            let wrap_l = needs_parens(lhs, *op, false);
            if wrap_l {
                out.push('(');
            }
            format_comptime_expr(out, lhs, in_angles && !wrap);
            if wrap_l {
                out.push(')');
            }
            let _ = write!(out, " {} ", op.symbol());
            let wrap_r = needs_parens(rhs, *op, true);
            if wrap_r {
                out.push('(');
            }
            format_comptime_expr(out, rhs, in_angles && !wrap);
            if wrap_r {
                out.push(')');
            }
            if wrap {
                out.push(')');
            }
        }
        ComptimeExpr::If {
            cond,
            then_expr,
            else_expr,
        } => {
            out.push_str("if ");
            format_comptime_expr(out, cond, false);
            out.push_str(" { ");
            format_comptime_expr(out, then_expr, false);
            out.push_str(" } else { ");
            format_comptime_expr(out, else_expr, false);
            out.push_str(" }");
        }
        ComptimeExpr::Call { callee, args } => {
            out.push_str(callee);
            out.push('(');
            for (i, arg) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                format_comptime_expr(out, arg, false);
            }
            out.push(')');
        }
        ComptimeExpr::CodecAssoc { codec, member } => {
            let _ = write!(out, "{codec}::{member}");
        }
    }
}

const fn bin_prec(op: ComptimeBinOp) -> u8 {
    match op {
        ComptimeBinOp::Or => 1,
        ComptimeBinOp::And => 2,
        ComptimeBinOp::Eq
        | ComptimeBinOp::Ne
        | ComptimeBinOp::Lt
        | ComptimeBinOp::Le
        | ComptimeBinOp::Gt
        | ComptimeBinOp::Ge => 3,
        ComptimeBinOp::Add | ComptimeBinOp::Sub => 4,
        ComptimeBinOp::Mul | ComptimeBinOp::Div | ComptimeBinOp::Rem => 5,
    }
}

fn needs_parens(child: &ComptimeExpr, parent_op: ComptimeBinOp, is_rhs: bool) -> bool {
    match child {
        ComptimeExpr::Binary { op, .. } => {
            let cp = bin_prec(*op);
            let pp = bin_prec(parent_op);
            cp < pp || (is_rhs && cp == pp)
        }
        ComptimeExpr::If { .. } => true,
        _ => false,
    }
}

fn format_quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use crate::{
        dsl::{KernelBody, MoeBatchMode, MoeOp, MoeWeightEnc, TargetArch, UtilityOp},
        lang::{format_lam_module, parse_lam_module, parse_lam_module_unresolved},
    };

    #[test]
    fn generic_scalar_kernel_monomorphizes_emits_and_round_trips_fmt() {
        let src = r#"
#[doc("Generic SwiGLU ({In} -> {Out}).")]
#[occupancy(min_blocks = 2, max_spills = 0)]
kernel swiglu_gen<In: dtype, Out: dtype = In>(
    act gate: In,
    act up: In,
    out y: Out,
    param n_elems: u32,
) {
    map idx in 0..n_elems {
        let g = gate[idx];
        let u = up[idx];
        y[idx] = silu(g) * u;
    }
}

export swiglu_gen<bf16, f32> as swiglu_bf16_to_f32;

for comptime T in [bf16, f16, f32] {
    export swiglu_gen<T> as "swiglu_{T}";
}
"#;
        let m1 = parse_lam_module(src).expect("parse generic scalar kernel");
        assert_eq!(m1.kernel_templates.len(), 1);
        assert_eq!(m1.exports.len(), 2);
        let names: Vec<&str> = m1.kernels.iter().map(|k| k.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "swiglu_bf16_to_f32",
                "swiglu_bf16",
                "swiglu_f16",
                "swiglu_f32"
            ]
        );
        assert_eq!(m1.kernels[0].description, "Generic SwiGLU (bf16 -> f32).");
        assert_eq!(m1.kernels[1].description, "Generic SwiGLU (bf16 -> bf16).");

        // Every instantiation lowers cleanly to BlockIr and emits across CUDA/Metal/Vulkan.
        for k in &m1.kernels {
            for arch in [
                TargetArch::CudaSm120a,
                TargetArch::Metal,
                TargetArch::VulkanCoopMat,
            ] {
                let emitted = k
                    .adapted_for(arch)
                    .emit(arch)
                    .unwrap_or_else(|e| panic!("emit `{}` ({arch}) failed: {e}", k.name));
                assert!(emitted.source.contains(&k.name));
            }
        }

        // Lossless, idempotent `laminar fmt` round-trip.
        let fmt1 = format_lam_module(&m1);
        let m2 = parse_lam_module_unresolved(&fmt1, None).expect("reparse formatted module");
        let fmt2 = format_lam_module(&m2);
        assert_eq!(fmt1, fmt2, "formatter must be idempotent");
        assert_eq!(
            m1.kernels, m2.kernels,
            "monomorphized kernels must match exactly"
        );
        assert_eq!(m1.kernel_templates, m2.kernel_templates);
        assert_eq!(m1.exports, m2.exports);
    }

    #[test]
    fn comptime_if_and_comptime_for_eliminate_dead_branches_and_unroll() {
        let src = r"
kernel norm_opt<T: dtype, comptime HasBias: bool = false, comptime Unroll: u32 = 1>(
    act x: T,
    comptime if HasBias {
        weight bias: T,
    }
    out y: T,
    param n_elems: u32,
) {
    map idx in 0..n_elems {
        let mut v = x[idx];
        comptime for step in 0..Unroll {
            v = v + f32(step);
        }
        comptime if HasBias {
            y[idx] = v + bias[idx];
        } else {
            y[idx] = v;
        }
    }
}

export norm_opt<bf16, false, 1> as norm_plain_bf16;
export norm_opt<f32, true, 3> as norm_bias_u3_f32;
";
        let m = parse_lam_module(src).expect("parse comptime if/for kernel");
        assert_eq!(m.kernels.len(), 2);
        let k_plain = &m.kernels[0];
        let k_bias = &m.kernels[1];
        if let KernelBody::BlockKernel(bk) = &k_plain.body {
            assert_eq!(
                bk.abi.params.len(),
                3,
                "dead `bias` buffer param must be eliminated"
            );
        } else {
            panic!("expected BlockKernel");
        }
        if let KernelBody::BlockKernel(bk) = &k_bias.body {
            assert_eq!(
                bk.abi.params.len(),
                4,
                "live `bias` buffer param must be present"
            );
        } else {
            panic!("expected BlockKernel");
        }
        // Verify emitted CUDA compiles cleanly without any leftover `comptime` tokens.
        for k in &m.kernels {
            let cu = k.emit(TargetArch::CudaSm120a).expect("emit cuda");
            assert!(!cu.source.contains("comptime"));
            assert!(cu.source.contains(&k.name));
        }
    }

    #[test]
    fn descriptor_tuple_and_range_comptime_sweeps_with_ident_interp() {
        let src = r#"
#[doc("MoE {W} csr={IsCsr}")]
#[occupancy(min_blocks = 2, max_spills = 0)]
kernel moe_gu<comptime W: ident, comptime IsCsr: bool = false> {
    moe_desc(
        op = expert_gate_up,
        weight = W,
        activation = clamped_swiglu,
        comptime if IsCsr {
            batch_mode = csr,
        }
    );
}

#[doc("T16 K={K} encoder ({K * 16} B/chunk).")]
#[occupancy(min_blocks = MinBlocks, max_spills = 0)]
kernel t16_enc<comptime K: u32, comptime MinBlocks: u32> {
    utility_desc(
        op = ident("ldlq_chunk_t16_k{K}"),
    );
}

for comptime (W, Slug) in [(absvq_4d256, "absvq4d256"), (absvq_8d16, "absvq8d16")] {
    export moe_gu<W> as "laminar_moe_{Slug}_gu";
    export moe_gu<W, true> as "laminar_moe_{Slug}_gu_csr";
}

for comptime K in 2..=4 {
    export t16_enc<K, if K <= 3 { 5 } else { 4 }> as "laminar_ldlq_chunk_t16_k{K}";
}
"#;
        let m = parse_lam_module(src).expect("parse descriptor sweeps");
        assert_eq!(m.kernels.len(), 7);
        assert_eq!(m.kernels[0].name, "laminar_moe_absvq4d256_gu");
        assert_eq!(m.kernels[1].name, "laminar_moe_absvq4d256_gu_csr");
        if let KernelBody::MoeDesc(spec) = &m.kernels[0].body {
            assert_eq!(spec.op, MoeOp::ExpertGateUp);
            assert_eq!(spec.weight_enc, MoeWeightEnc::AbsVq4d256);
            assert_eq!(spec.batch_mode, MoeBatchMode::default());
        } else {
            panic!("expected MoeDesc");
        }
        if let KernelBody::MoeDesc(spec) = &m.kernels[1].body {
            assert_eq!(spec.batch_mode, MoeBatchMode::Csr);
        } else {
            panic!("expected MoeDesc");
        }
        assert_eq!(m.kernels[4].name, "laminar_ldlq_chunk_t16_k2");
        assert_eq!(m.kernels[4].description, "T16 K=2 encoder (32 B/chunk).");
        assert_eq!(m.kernels[4].schedule.occupancy.min_blocks_per_sm, 5);
        assert_eq!(m.kernels[6].name, "laminar_ldlq_chunk_t16_k4");
        assert_eq!(m.kernels[6].description, "T16 K=4 encoder (64 B/chunk).");
        assert_eq!(m.kernels[6].schedule.occupancy.min_blocks_per_sm, 4);
        if let KernelBody::UtilityDesc(spec) = &m.kernels[6].body {
            assert_eq!(spec.op, UtilityOp::LdlqChunkT16K4);
        } else {
            panic!("expected UtilityDesc");
        }
    }

    #[test]
    fn rejects_invalid_generic_arguments_and_duplicate_exports() {
        let bad_dtype = r"
kernel k<T: dtype>(act x: T, out y: T, param n: u32) {
    map i in 0..n { y[i] = x[i]; }
}
export k<not_a_dtype> as k_bad;
";
        let err = parse_lam_module(bad_dtype).unwrap_err();
        assert!(err.message.contains("valid `.lam` dtype"), "{err}");

        let dup_export = r"
kernel k<T: dtype>(act x: T, out y: T, param n: u32) {
    map i in 0..n { y[i] = x[i]; }
}
export k<bf16> as same_name;
export k<f16> as same_name;
";
        let err = parse_lam_module(dup_export).unwrap_err();
        assert!(err.message.contains("duplicate exported kernel"), "{err}");

        let unknown_tmpl = "export missing_tmpl<bf16> as foo;";
        let err = parse_lam_module(unknown_tmpl).unwrap_err();
        assert!(
            err.message.contains("unknown generic kernel template"),
            "{err}"
        );
    }

    #[test]
    fn generic_scalar_kernel_matches_fp64_oracle_via_block_ir() {
        use crate::dsl::{EvalPrecision, EvalScalar, eval_block_ir, try_lower_to_block_ir};

        let src = r"
kernel affine_act<In: dtype, Out: dtype, comptime HasBias: bool = false, comptime Scale: u32 = 2>(
    act x: In,
    comptime if HasBias {
        weight bias: In,
    }
    out y: Out,
    param n_elems: u32,
) {
    map idx in 0..n_elems {
        let base = silu(x[idx]) * f32(Scale);
        comptime if HasBias {
            y[idx] = base + bias[idx];
        } else {
            y[idx] = base;
        }
    }
}

export affine_act<f32, f32, true, 3> as affine_bias_f32;
export affine_act<f32, f32, false, 2> as affine_plain_f32;
";
        let m = parse_lam_module(src).expect("parse generic affine");
        assert_eq!(m.kernels.len(), 2);

        let x: Vec<f32> = vec![-1.5, -0.25, 0.0, 0.5, 1.25, 2.0, -0.75, 3.0];
        let bias: Vec<f32> = vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8];
        let mut x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut b_bytes: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut y_f32 = vec![0u8; x_bytes.len()];
        let mut y_f64 = vec![0u8; x_bytes.len()];

        // 1. With bias + Scale=3
        let (bk_bias, _report) = try_lower_to_block_ir(&m.kernels[0])
            .expect("lowerable")
            .expect("valid BlockIr");
        eval_block_ir(
            &bk_bias,
            &mut [&mut x_bytes, &mut b_bytes, &mut y_f32],
            &[EvalScalar::U32(8)],
            [1, 1, 1],
            [64, 1, 1],
            EvalPrecision::F32,
        )
        .expect("eval f32");
        eval_block_ir(
            &bk_bias,
            &mut [&mut x_bytes, &mut b_bytes, &mut y_f64],
            &[EvalScalar::U32(8)],
            [1, 1, 1],
            [64, 1, 1],
            EvalPrecision::F64,
        )
        .expect("eval f64");
        for i in 0..8 {
            let got = f32::from_le_bytes(y_f32[i * 4..(i + 1) * 4].try_into().unwrap());
            let ref64 = f32::from_le_bytes(y_f64[i * 4..(i + 1) * 4].try_into().unwrap());
            let xv = f64::from(x[i]);
            let expected = (xv / (1.0 + (-xv).exp())) * 3.0 + f64::from(bias[i]);
            assert!(
                (f64::from(got) - expected).abs() < 1e-5,
                "i={i}: got={got} expected={expected}"
            );
            assert!((got - ref64).abs() < 1e-5, "i={i}: f32={got} f64={ref64}");
        }

        // 2. Without bias + Scale=2
        let (bk_plain, _) = try_lower_to_block_ir(&m.kernels[1])
            .expect("lowerable")
            .expect("valid BlockIr");
        eval_block_ir(
            &bk_plain,
            &mut [&mut x_bytes, &mut y_f32],
            &[EvalScalar::U32(8)],
            [1, 1, 1],
            [64, 1, 1],
            EvalPrecision::F32,
        )
        .expect("eval plain f32");
        for i in 0..8 {
            let got = f32::from_le_bytes(y_f32[i * 4..(i + 1) * 4].try_into().unwrap());
            let xv = f64::from(x[i]);
            let expected = (xv / (1.0 + (-xv).exp())) * 2.0;
            assert!(
                (f64::from(got) - expected).abs() < 1e-5,
                "i={i}: got={got} expected={expected}"
            );
        }
    }
}
