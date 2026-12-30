//! Laminar `.lam` v2 language items:
//! - Top-level inline functions (`comptime fn`, `fn`, `uniform fn`)
//! - First-class quantization codec modules (`codec Name { storage, group_size, elems_per_word, companions, fn decode_* }`)
//! - Higher-order compile-time function signatures (`comptime Ep: fn(f32) -> f32`)
//! - Fuel-bounded `comptime fn` evaluation and hygienic zero-overhead inlining.

pub mod eval_comptime;
pub mod inline;
pub mod parse;
pub(crate) mod plan;
pub(super) mod values;

use std::{collections::BTreeMap, fmt};

use serde::{Deserialize, Serialize};

use crate::dsl::ArgRole;

use super::{
    ParseError, Span,
    lexer::{Token, TokenKind, Tokenizer, tokenize_using},
    parser::{
        AssemblyPlanner, BlockBindingParser, BlockExprParser, BlockFlowParser, BlockHelperParser,
        BlockMemoryParser, BlockParserFn, BlockTileParser, BlockViewParser, ClauseParser,
        ConstantEvaluator, DeclarationParser, DefinitionParser, DescriptorParser, ExpansionPlanner,
        ExpressionParser, GenericParser, GenericPlanner, GraphDefinitionParser, GraphParser,
        InlinePlanner, InlineRenamer, KernelParser, RewriteParser, ScalarChecker, ScalarGrammar,
        ScheduleParser, SignatureChecker, TextPlanner, TileParser, TypeParser, ValueEvaluator,
    },
};

/// Function execution / staging category in `.lam` v2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FnKind {
    /// Pure compile-time function evaluated with fuel bounds in Pass 0 / frontend (`comptime fn`).
    Comptime,
    /// Pure lane/expression helper inlined with hygienic alpha-renaming into `BlockIr` or `ScalarIr` (`fn`).
    Inline,
    /// CTA-uniform inline helper allowed to contain barriers/collectives (`uniform fn`);
    /// statically rejected if called inside `lane_if` / `lane_for` / `lane_predicated` or `map`/`reduce_rows`.
    Uniform,
}

impl FnKind {
    /// Canonical `.lam` keyword prefix.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Comptime => "comptime fn",
            Self::Inline => "fn",
            Self::Uniform => "uniform fn",
        }
    }
}

/// Typed parameter annotation on a `.lam` v2 function definition.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FnParamType {
    /// Value scalar or comptime parameter (`x: f32`, `a: u32`, `flag: bool`).
    Scalar(String),
    /// Mutable scalar reference (`m_prev: &mut f32`), bound directly to caller's variable.
    MutScalar(String),
    /// Buffer reference (`w: &global<u32>`, `s: &mut shared<f32>`).
    BufRef {
        /// Address space (`"global"`, `"shared"`, `"local"`, `"constant"`).
        space: String,
        /// Element dtype name (`"bf16"`, `"u32"`, `"f32"`, ...).
        elem: String,
        /// Whether declared `&mut`.
        mutable: bool,
    },
    /// Cooperative matrix tile fragment reference (`s_tile: &frag<f32, 16, 16>`, `&mut frag<...>`).
    FragRef {
        /// Fragment element dtype (`"f32"`, ...).
        elem: String,
        /// Static row dimension.
        rows: u8,
        /// Static column dimension.
        cols: u8,
        /// Whether declared `&mut`.
        mutable: bool,
    },
}

impl FnParamType {
    /// Short type label used when matching higher-order `fn(...) -> ...` signatures.
    #[must_use]
    pub fn canonical_label(&self) -> String {
        match self {
            Self::Scalar(t) => t.clone(),
            Self::MutScalar(t) => format!("&mut {t}"),
            Self::BufRef {
                space,
                elem,
                mutable,
            } => {
                if *mutable {
                    format!("&mut {space}<{elem}>")
                } else {
                    format!("&{space}<{elem}>")
                }
            }
            Self::FragRef {
                elem,
                rows,
                cols,
                mutable,
            } => {
                if *mutable {
                    format!("&mut frag<{elem}, {rows}, {cols}>")
                } else {
                    format!("&frag<{elem}, {rows}, {cols}>")
                }
            }
        }
    }

    /// Returns `true` when this parameter binds directly by symbol name (buffer / mutable ref)
    /// rather than evaluating into a temporary `let` binding.
    #[must_use]
    pub const fn is_by_ref(&self) -> bool {
        matches!(
            self,
            Self::MutScalar(_) | Self::BufRef { .. } | Self::FragRef { .. }
        )
    }
}

/// Single parameter of a `.lam` v2 function definition.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FnParam {
    /// Parameter identifier.
    pub name: String,
    /// Parameter type annotation.
    pub ty: FnParamType,
}

/// Higher-order compile-time function type signature used in generic template headers,
/// e.g. `comptime Ep: fn(f32) -> f32` or `comptime Step: uniform fn(&mut f32)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FnTypeSig {
    /// Whether `uniform fn(...)` is permitted.
    #[serde(default)]
    pub is_uniform: bool,
    /// Positional parameter type labels (e.g. `["f32"]`, `["f32", "f32", "f32"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub params: Vec<String>,
    /// Optional return type label (`Some("f32")`, or `None` for void).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ret: Option<String>,
}

impl fmt::Display for FnTypeSig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_uniform {
            f.write_str("uniform ")?;
        }
        write!(f, "fn({})", self.params.join(", "))?;
        if let Some(ret) = &self.ret {
            write!(f, " -> {ret}")?;
        }
        Ok(())
    }
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires &usize signature."
)]
const fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// Top-level or codec-scoped `.lam` v2 inline function definition (`comptime fn`, `fn`, `uniform fn`).
#[derive(Clone, Debug, Eq, Serialize, Deserialize)]
pub struct FnDef {
    /// Staging / uniformity category.
    pub kind: FnKind,
    /// Optional `#[doc("...")]` text.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub doc: String,
    /// Function identifier.
    pub name: String,
    /// Declared parameters in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub params: Vec<FnParam>,
    /// Optional return type name (e.g. `"f32"`, `"u32"`, `"bool"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ret_type: Option<String>,
    /// Exact trimmed body source (from `{` through matching `}`) for evaluation/inlining.
    pub body_source: String,
    /// Exact trimmed full item source (leading attributes through closing `}`) for lossless `laminar fmt`.
    pub source: String,
    /// 1-based starting line in originating file.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub start_line: usize,
    /// 1-based starting line of the `{ ... }` body.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub body_start_line: usize,
}

impl PartialEq for FnDef {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.doc == other.doc
            && self.name == other.name
            && self.params == other.params
            && self.ret_type == other.ret_type
            && self.body_source == other.body_source
            && self.source == other.source
    }
}

/// A companion buffer declared inside a `codec` definition (`companions: (weight scales: bf16,)`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CodecCompanion {
    /// Semantic buffer role (`weight`, `meta`, `act`, ...).
    pub role: ArgRole,
    /// Companion suffix name (`scales`, `outer`, `codebook`, ...); expands `w` -> `w_<name>`.
    pub name: String,
    /// Element/storage dtype name (`bf16`, `f32`, `fp8_e4m3`, `u8`, ...).
    pub encoding: String,
}

/// First-class quantization `codec` declaration in `.lam` v2.
#[derive(Clone, Debug, Eq, Serialize, Deserialize)]
pub struct CodecDef {
    /// Optional `#[doc("...")]` text.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub doc: String,
    /// Codec identifier (e.g. `Bf16Codec`, `Fp8B128Codec`, `Int4G128Codec`).
    pub name: String,
    /// Primary storage dtype name (e.g. `"bf16"`, `"u8"`, `"u32"`).
    pub storage: String,
    /// Quantization group size (elements per scale group, default `1`).
    pub group_size: u32,
    /// Logical elements packed per primary storage word (default `1`).
    pub elems_per_word: u32,
    /// Companion buffers synthesized alongside any `weight w: W` parameter.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub companions: Vec<CodecCompanion>,
    /// Associated methods (`fn decode_elem(...)`, `uniform fn ...`, `comptime fn ...`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub methods: Vec<FnDef>,
    /// Exact trimmed full item source for lossless `laminar fmt`.
    pub source: String,
    /// 1-based starting line in originating file.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub start_line: usize,
}

impl PartialEq for CodecDef {
    fn eq(&self, other: &Self) -> bool {
        self.doc == other.doc
            && self.name == other.name
            && self.storage == other.storage
            && self.group_size == other.group_size
            && self.elems_per_word == other.elems_per_word
            && self.companions == other.companions
            && self.methods == other.methods
            && self.source == other.source
    }
}

/// Parser-local environment. Nested expansions inherit the lexer along with the
/// visible definitions, without tying the public registry to a parser lifetime.
#[derive(Clone, Default)]
pub(crate) struct ExpansionRegistry<'a> {
    pub items: V2Registry,
    pub lex: Option<&'a Tokenizer<'a>>,
    pub types: Option<&'a TypeParser<'a>>,
    pub declarations: Option<&'a DeclarationParser<'a>>,
    /// Parse graph signatures, bindings and returned names in the current alias scope.
    pub graph: Option<&'a GraphParser<'a>>,
    /// Parse graph right-hand sides and standalone rewrite attribute values.
    pub expressions: Option<&'a ExpressionParser<'a>>,
    /// Parse entire rewrite rules after checking their outer attributes.
    pub rewrites: Option<&'a RewriteParser<'a>>,
    /// Parse complete function and codec definitions, including doc attributes.
    pub definitions: Option<&'a DefinitionParser<'a>>,
    /// Parse templates, export directives and compile-time expansion fragments.
    pub generics: Option<&'a GenericParser<'a>>,
    /// Plan generic parameter binding, argument conversion and compile-time iteration.
    pub generic_planner: Option<&'a GenericPlanner<'a>>,
    /// Scan and render generic strings, select export names and format bound arguments.
    pub text_planner: Option<&'a TextPlanner<'a>>,
    /// Plan template substitutions and select compile-time branches.
    pub expansion_planner: Option<&'a ExpansionPlanner<'a>>,
    /// Plan template headers, codec parameters and codec paths.
    pub assembly_planner: Option<&'a AssemblyPlanner<'a>>,
    /// Parse an entire graph, including local aliases, in one request.
    pub graph_definitions: Option<&'a GraphDefinitionParser<'a>>,
    /// Parse concrete kernel headers and body members, including expanded templates.
    pub kernels: Option<&'a KernelParser<'a>>,
    /// Parse scalar domains and statements, including inlined helper bodies.
    pub scalars: Option<&'a ScalarGrammar<'a>>,
    /// Parse epilogue and tuning blocks after kernel template expansion.
    pub clauses: Option<&'a ClauseParser<'a>>,
    /// Parse tile schedules and block launch geometry after template expansion.
    pub schedules: Option<&'a ScheduleParser<'a>>,
    /// Parse the argument lists of structured kernel descriptors.
    pub descriptors: Option<&'a DescriptorParser<'a>>,
    /// Parse tile epilogues on contracts, tiled GEMMs and scans.
    pub tiles: Option<&'a TileParser<'a>>,
    /// Select block and lane statements and parse complete synchronization and comment calls.
    pub blocks: Option<&'a BlockParserFn<'a>>,
    /// Parse block declarations and binding headers.
    pub block_bindings: Option<&'a BlockBindingParser<'a>>,
    /// Parse block expressions, including generic calls and inlined bodies.
    pub block_exprs: Option<&'a BlockExprParser<'a>>,
    /// Parse block and lane loop headers, conditionals and branch continuations.
    pub block_flow: Option<&'a BlockFlowParser<'a>>,
    /// Parse assignments, stores, atomic additions and asynchronous copies.
    pub block_memory: Option<&'a BlockMemoryParser<'a>>,
    /// Parse explicit tile copies, register fragments and matrix operations.
    pub block_tiles: Option<&'a BlockTileParser<'a>>,
    /// Parse shared tiles, views and operations on subtiles and register fragments.
    pub block_views: Option<&'a BlockViewParser<'a>>,
    /// Parse registered block helper calls and individual items of inlined bodies.
    pub block_helpers: Option<&'a BlockHelperParser<'a>>,
    /// Select parameter and local substitutions before parsing helper bodies.
    pub inline_renamer: Option<&'a InlineRenamer<'a>>,
    /// Check calls and plan parameter binding before expansion.
    pub inline_planner: Option<&'a InlinePlanner<'a>>,
    /// Check a named helper or builtin against a higher-order parameter.
    pub signature_checker: Option<&'a SignatureChecker<'a>>,
    /// Evaluate binary operations in compile-time functions and constant token expressions.
    pub constant_evaluator: Option<&'a ConstantEvaluator<'a>>,
    /// Evaluate template operations, unary expressions, builtin calls and scalar conversions.
    pub value_evaluator: Option<&'a ValueEvaluator<'a>>,
    /// Check scalar kernel bodies before lowering them.
    pub scalar_checker: Option<&'a ScalarChecker<'a>>,
}

impl ExpansionRegistry<'_> {
    pub fn tokenize(&self, src: &str) -> Result<Vec<Token>, ParseError> {
        tokenize_using(src, self.lex)
    }
}

/// In-memory lookup table of `.lam` v2 functions and codecs visible during parsing and expansion.
#[derive(Clone, Debug, Default)]
pub struct V2Registry {
    /// Top-level `comptime fn`, `fn`, and `uniform fn` indexed by name.
    pub functions: BTreeMap<String, FnDef>,
    /// Top-level `codec` definitions indexed by name.
    pub codecs: BTreeMap<String, CodecDef>,
    /// Codec-scoped methods indexed by `"CodecName::method"`.
    pub codec_methods: BTreeMap<String, FnDef>,
}

impl V2Registry {
    /// Constructs a [`V2Registry`] from slices of top-level functions and codecs.
    #[must_use]
    pub fn from_items(functions: &[FnDef], codecs: &[CodecDef]) -> Self {
        let mut reg = Self::default();
        for f in functions {
            reg.insert_fn(f.clone());
        }
        for c in codecs {
            reg.insert_codec(c.clone());
        }
        reg
    }

    /// Inserts a top-level function definition.
    pub fn insert_fn(&mut self, def: FnDef) {
        self.functions.insert(def.name.clone(), def);
    }

    /// Inserts a top-level codec definition along with all of its associated methods.
    pub fn insert_codec(&mut self, def: CodecDef) {
        for m in &def.methods {
            self.codec_methods
                .insert(format!("{}::{}", def.name, m.name), m.clone());
        }
        self.codecs.insert(def.name.clone(), def);
    }

    /// Looks up a top-level function or qualified `Codec::method`.
    #[must_use]
    pub fn lookup_fn(&self, name: &str) -> Option<&FnDef> {
        self.functions
            .get(name)
            .or_else(|| self.codec_methods.get(name))
    }

    /// Looks up a declared `codec` by name.
    #[must_use]
    pub fn lookup_codec(&self, name: &str) -> Option<&CodecDef> {
        self.codecs.get(name)
    }

    /// The codec at a position in name order, as used by assembly plans.
    ///
    /// # Panics
    ///
    /// Panics when the index is out of range. Plans are checked before use.
    pub(crate) fn codec_at(&self, index: usize) -> &CodecDef {
        let codec = self.codecs.values().nth(index);
        codec.unwrap_or_else(|| panic!("codec index {index} of {}", self.codecs.len()))
    }

    /// Returns `true` if no functions or codecs are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.functions.is_empty() && self.codecs.is_empty()
    }
}

/// Returns `true` when `tokens[kw_pos]` starts a top-level `fn`, `uniform fn`, or `comptime fn`.
pub(super) fn is_fn_def_at(tokens: &[Token], kw_pos: usize) -> bool {
    match &tokens[kw_pos].kind {
        TokenKind::Ident(s) if s == "fn" => true,
        TokenKind::Ident(s) if s == "comptime" || s == "uniform" => {
            kw_pos + 1 < tokens.len()
                && matches!(&tokens[kw_pos + 1].kind, TokenKind::Ident(n) if n == "fn")
        }
        _ => false,
    }
}

/// Returns `true` when `tokens[kw_pos]` starts a top-level `codec <Name> { ... }` definition.
pub(super) fn is_codec_def_at(tokens: &[Token], kw_pos: usize) -> bool {
    matches!(&tokens[kw_pos].kind, TokenKind::Ident(s) if s == "codec")
}

/// Formats a [`FnDef`] preserving its canonical source definition.
pub(super) fn format_fn_def(out: &mut String, def: &FnDef) {
    out.push_str(def.source.trim());
}

/// Formats a [`CodecDef`] preserving its canonical source definition.
pub(super) fn format_codec_def(out: &mut String, def: &CodecDef) {
    out.push_str(def.source.trim());
}

/// Converts a 1-based `(line, col)` [`Span`] into a byte offset inside `src`.
pub(super) fn span_to_byte_offset(src: &str, target: Span) -> usize {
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

/// Slices `src` inclusively from `start_span` through the single-char closing brace at `end_brace_span`.
pub(super) fn slice_source_inclusive_brace(
    src: &str,
    start_span: Span,
    end_brace_span: Span,
) -> Result<String, ParseError> {
    let start = span_to_byte_offset(src, start_span);
    let end_brace = span_to_byte_offset(src, end_brace_span);
    let text = src
        .get(start..=end_brace)
        .filter(|s| s.ends_with('}'))
        .ok_or_else(|| ParseError::new(start_span, "invalid definition source range"))?;
    Ok(text.trim().to_owned())
}
