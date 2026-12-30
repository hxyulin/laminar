//! Share a module's tokens and indexed declarations between discovery and parsing.

use super::{
    AssemblyPlanner, BarrierSynthesizer, BlockBindingParser, BlockExprParser, BlockFlowParser,
    BlockHelperParser, BlockMemoryParser, BlockParserFn, BlockTileParser, BlockViewParser,
    ClauseParser, ConstantEvaluator, DeclarationParser, DefinitionParser, DescriptorParser,
    DimExpr, ExpansionPlanner, ExpressionParser, GenericParser, GenericPlanner,
    GraphDefinitionParser, GraphParser, InlinePlanner, ItemRouter, KernelParser, ParseError,
    Parser, PreludeDef, QuantEncoding, RewriteParser, RuleChecker, ScalarChecker, ScalarGrammar,
    ScheduleParser, SignatureChecker, Span, SpecChecker, TextPlanner, TileParser, Token,
    TokenCursor, TokenKind, Tokenizer, TypeAliasDef, TypeChecker, ValueEvaluator, tokenize_using,
};
use crate::lang::GraphTypeRef;
use std::collections::BTreeMap;

/// One fixed-width declaration parsed by the selected frontend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModuleItem {
    /// A `mod name;` declaration.
    Mod(String),
    /// An `import "path";` declaration.
    Import(String),
    /// A backend-specific prelude definition.
    Prelude(PreludeDef),
}

impl ModuleItem {
    const fn layout(&self) -> (&'static str, usize) {
        match self {
            Self::Mod(_) => ("mod", 3),
            Self::Import(_) => ("import", 3),
            Self::Prelude(_) => ("prelude", 7),
        }
    }
}

/// Parsed declarations or syntax errors keyed by the zero-based index of the
/// opening keyword. Syntax errors are raised when the dispatcher reaches them.
pub type ModuleItems = BTreeMap<usize, Result<ModuleItem, ParseError>>;

/// Parse all module declarations in one invocation. Return an outer error for
/// a failed pass and store individual syntax errors in [`ModuleItems`].
pub type ItemParser<'a> = dyn Fn(&[Token]) -> Result<ModuleItems, ParseError> + 'a;

/// Grammar to parse at the current token position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypeRequest {
    /// One symbolic or concrete dimension expression.
    Dimension,
    /// A tensor or named type, including optional dimension arguments.
    Reference,
    /// A complete `type` declaration including its semicolon.
    Alias,
    /// A kernel buffer type in either tensor or shorthand notation.
    Buffer,
}

/// One parsed fragment. The variant must match the requested grammar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedType {
    /// A dimension expression.
    Dimension(DimExpr),
    /// A tensor or named type.
    Reference(GraphTypeRef),
    /// An alias and the position of its target for resolution errors.
    Alias(TypeAliasDef, Span),
    /// Element encoding and optional dimensions.
    Buffer(QuantEncoding, Option<Vec<DimExpr>>),
}

/// Parse a prefix of the remaining tokens, including a final EOF in the input.
/// Return the parsed fragment and the number of tokens consumed, excluding EOF.
pub type TypeParser<'a> =
    dyn Fn(&[Token], TypeRequest) -> Result<(ParsedType, usize), ParseError> + 'a;

/// Binding selected for one occurrence in an inlined helper body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InlineSource {
    /// Zero-based index in the lexicographically sorted formal parameter names.
    Parameter(usize),
    /// Zero-based body token index of the first local declaration of this name.
    Local(usize),
}

/// Identifier substitution selected before a scalar or block helper is parsed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InlineRename {
    /// Zero-based index of the identifier in the original body token stream.
    pub at: usize,
    /// Parameter or local that supplies the replacement.
    pub source: InlineSource,
}

/// Select substitutions in strictly increasing token order. The body includes
/// both braces and EOF. Parameter names are sorted and unique.
pub type InlineRenamer<'a> =
    dyn Fn(&[Token], &[&str]) -> Result<Vec<InlineRename>, ParseError> + 'a;

/// Frontend passes used for each source file in a parse.
#[derive(Clone, Copy)]
pub struct Frontend<'a> {
    /// Lexer for files and expansion fragments.
    pub lex: &'a Tokenizer<'a>,
    /// Optional parser for `mod`, `import`, and `prelude`. When supplied it
    /// must handle all three forms. Its values control file discovery.
    pub items: Option<&'a ItemParser<'a>>,
    /// Select the next top-level grammar without consuming its attributes.
    pub route: Option<&'a ItemRouter<'a>>,
    /// Parse aliases, tensor and buffer types, and dimension expressions.
    pub types: Option<&'a TypeParser<'a>>,
    /// Parse attributes, kernel parameters and symbolic dimension declarations.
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
    /// Parse epilogue and tuning blocks, including those in expanded kernels.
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
    /// Check registered helper calls and plan runtime expansion.
    pub inline_planner: Option<&'a InlinePlanner<'a>>,
    /// Check a named helper or builtin against a higher-order parameter.
    pub signature_checker: Option<&'a SignatureChecker<'a>>,
    /// Evaluate binary operations in compile-time functions and constant token expressions.
    pub constant_evaluator: Option<&'a ConstantEvaluator<'a>>,
    /// Evaluate template operations, unary expressions, builtin calls and scalar conversions.
    pub value_evaluator: Option<&'a ValueEvaluator<'a>>,
    /// Check scalar kernel bodies before lowering them.
    pub scalar_checker: Option<&'a ScalarChecker<'a>>,
    /// Check graphs and intrinsic kernels after parsing. Pass it to
    /// [`typecheck_module_with`](crate::lang::typecheck_module_with).
    pub type_checker: Option<&'a TypeChecker<'a>>,
    /// Check rewrites and tuning spaces after parsing, in the same way.
    pub rule_checker: Option<&'a RuleChecker<'a>>,
    /// Check descriptor and intrinsic bodies after parsing, in the same way.
    pub spec_checker: Option<&'a SpecChecker<'a>>,
    /// Add memory flags to the barriers of block kernels after `spec_checker`.
    pub barrier_synthesizer: Option<&'a BarrierSynthesizer<'a>>,
}

impl<'a> Frontend<'a> {
    /// Use the supplied lexer and the Rust grammar for all parser passes.
    #[must_use]
    pub const fn new(lex: &'a Tokenizer<'a>) -> Self {
        Self {
            lex,
            items: None,
            route: None,
            types: None,
            declarations: None,
            graph: None,
            expressions: None,
            rewrites: None,
            definitions: None,
            generics: None,
            generic_planner: None,
            text_planner: None,
            expansion_planner: None,
            assembly_planner: None,
            graph_definitions: None,
            kernels: None,
            scalars: None,
            clauses: None,
            schedules: None,
            descriptors: None,
            tiles: None,
            blocks: None,
            block_bindings: None,
            block_exprs: None,
            block_flow: None,
            block_memory: None,
            block_tiles: None,
            block_views: None,
            block_helpers: None,
            inline_renamer: None,
            inline_planner: None,
            signature_checker: None,
            constant_evaluator: None,
            value_evaluator: None,
            scalar_checker: None,
            type_checker: None,
            rule_checker: None,
            spec_checker: None,
            barrier_synthesizer: None,
        }
    }
}

pub(super) fn read_module(
    src: &str,
    frontend: Option<&Frontend<'_>>,
) -> Result<(Vec<Token>, Option<ModuleItems>), ParseError> {
    let tokens = tokenize_using(src, frontend.map(|f| f.lex))?;
    let Some(parse) = frontend.and_then(|f| f.items) else {
        return Ok((tokens, None));
    };
    let items = parse(&tokens)?;
    // Check indices and widths before following any paths or advancing the parser.
    // The lexer always supplies a final EOF that cannot belong to a declaration.
    for (&index, result) in &items {
        let Some(token) = tokens.get(index) else {
            return Err(ParseError::new(tokens[0].span, "invalid module item index"));
        };
        if let Ok(item) = result {
            let (keyword, width) = item.layout();
            if !matches!(&token.kind, TokenKind::Ident(kw) if kw == keyword)
                || tokens.len() - index <= width
            {
                return Err(ParseError::new(token.span, "invalid module item layout"));
            }
        }
    }
    Ok((tokens, Some(items)))
}

pub(super) fn directives(items: &ModuleItems) -> (Vec<String>, Vec<String>) {
    let mut mods = Vec::new();
    let mut imports = Vec::new();
    for item in items.values().flatten() {
        match item {
            ModuleItem::Mod(name) => mods.push(name.clone()),
            ModuleItem::Import(path) => imports.push(path.clone()),
            ModuleItem::Prelude(_) => {}
        }
    }
    (mods, imports)
}

impl Parser<'_> {
    pub(super) fn parse_module_item(
        &mut self,
        keyword: &str,
        items: Option<&mut ModuleItems>,
    ) -> Result<ModuleItem, ParseError> {
        if let Some(items) = items {
            let item = items.remove(&self.pos).ok_or_else(|| {
                ParseError::new(self.peek().span, format!("missing parsed `{keyword}` item"))
            })??;
            self.pos += item.layout().1;
            return Ok(item);
        }
        if keyword == "prelude" {
            return self.parse_prelude().map(ModuleItem::Prelude);
        }
        self.cur().bump();
        let item = if keyword == "mod" {
            ModuleItem::Mod(self.cur().expect_ident("module name")?.0)
        } else {
            ModuleItem::Import(self.cur().expect_string("import path")?.0)
        };
        self.cur().expect(&TokenKind::Semi)?;
        Ok(item)
    }
}

impl TokenCursor<'_> {
    pub(super) fn parse_type_with<T>(
        &mut self,
        parse: &TypeParser<'_>,
        request: TypeRequest,
        extract: impl FnOnce(ParsedType) -> Option<T>,
    ) -> Result<T, ParseError> {
        self.parse_fragment("type", |tokens| parse(tokens, request), extract)
    }

    // Graphs, rewrites and kernel clauses each own one non-nested braced body.
    pub(super) fn parse_flat_item<T>(
        &mut self,
        grammar: &str,
        parse: impl FnOnce(&[Token]) -> Result<(T, usize), ParseError>,
    ) -> Result<T, ParseError> {
        let start = *self.pos;
        let item = self.parse_fragment(grammar, parse, Some)?;
        let end = *self.pos - 1;
        let inner_braces = self.tokens[start..end]
            .iter()
            .map(|token| &token.kind)
            .filter(|kind| matches!(kind, TokenKind::LBrace | TokenKind::RBrace));
        if self.tokens[end].kind != TokenKind::RBrace || !inner_braces.eq([&TokenKind::LBrace]) {
            return Err(ParseError::new(
                self.tokens[start].span,
                format!("invalid {grammar} parser token count"),
            ));
        }
        Ok(item)
    }

    pub(super) fn parse_fragment<T, R>(
        &mut self,
        grammar: &str,
        parse: impl FnOnce(&[Token]) -> Result<(R, usize), ParseError>,
        extract: impl FnOnce(R) -> Option<T>,
    ) -> Result<T, ParseError> {
        let remaining = &self.tokens[*self.pos..];
        let (parsed, consumed) = parse(remaining)?;
        // The caller owns the delimiter following a fragment and the final EOF.
        if consumed == 0 || consumed >= remaining.len() {
            return Err(ParseError::new(
                self.peek().span,
                format!("invalid {grammar} parser token count"),
            ));
        }
        let value = extract(parsed).ok_or_else(|| {
            ParseError::new(
                self.peek().span,
                format!("unexpected {grammar} parser result"),
            )
        })?;
        *self.pos += consumed;
        Ok(value)
    }

    pub(in crate::lang) fn parse_buffer_with(
        &mut self,
        parse: &TypeParser<'_>,
    ) -> Result<(QuantEncoding, Option<Vec<DimExpr>>), ParseError> {
        self.parse_type_with(parse, TypeRequest::Buffer, |result| match result {
            ParsedType::Buffer(encoding, shape) => Some((encoding, shape)),
            _ => None,
        })
    }

    fn dimension(&mut self, types: Option<&TypeParser<'_>>) -> Result<DimExpr, ParseError> {
        if let Some(parse) = types {
            return self.parse_type_with(parse, TypeRequest::Dimension, |result| match result {
                ParsedType::Dimension(expr) => Some(expr),
                _ => None,
            });
        }
        self.parse_dim_expr()
    }

    pub(in crate::lang) fn parse_grid(
        &mut self,
        types: Option<&TypeParser<'_>>,
    ) -> Result<[DimExpr; 3], ParseError> {
        self.expect(&TokenKind::LParen)?;
        let gx = self.dimension(types)?;
        self.expect(&TokenKind::Comma)?;
        let gy = self.dimension(types)?;
        self.expect(&TokenKind::Comma)?;
        let gz = self.dimension(types)?;
        if self.at(&TokenKind::Comma) {
            self.bump();
        }
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Semi)?;
        Ok([gx, gy, gz])
    }
}

impl Parser<'_> {
    pub(super) fn parse_dimension(&mut self) -> Result<DimExpr, ParseError> {
        let types = self.v2_registry.types;
        self.cur().dimension(types)
    }
}
