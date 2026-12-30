//! Deterministic LL(1) / LALR(1) parser for Laminar's `.lam` kernel language.
//!
//! Parses one or more `kernel`, `graph`, `rewrite`, `type`, `prelude`, `template`, and `export`
//! items into [`LamModule`] / [`KernelProgram`] values with precise `line:col` [`ParseError`]
//! diagnostics.

mod declarations;
mod definitions;
mod descriptor_events;
mod descriptors;
mod expressions;
mod frontend;
mod generic;
mod graph;
mod kernel;
mod rewrites;
mod routing;
mod schedule;
mod schedule_events;
mod tile_expr;

pub use super::block_parser::{
    BlockBindingEvent, BlockBindingParser, BlockBindingRequest, BlockBindingSyntax, BlockExprEvent,
    BlockExprParser, BlockExprSyntax, BlockFlowEvent, BlockFlowParser, BlockFlowRequest,
    BlockFlowSyntax, BlockHelperEvent, BlockHelperParser, BlockHelperRequest, BlockHelperSyntax,
    BlockMemoryEvent, BlockMemoryParser, BlockMemoryRequest, BlockMemorySyntax, BlockTileEvent,
    BlockTileParser, BlockTileRequest, BlockTileSyntax, BlockViewEvent, BlockViewParser,
    BlockViewRequest, BlockViewSyntax,
    dispatch::{
        BlockContext, BlockHead, BlockParserFn, BlockSyntax, resolve_async_wait,
        resolve_block_sync, resolve_sync_scope,
    },
};
pub use super::cursor::{parse_arg_role, parse_encoding};
pub use super::generics::MAX_COMPTIME_ITERS;
pub use super::generics::assemble::{
    AssemblyDecision, AssemblyPlanner, AssemblyRequest, AttributeAction, CodecBuffer, CodecMember,
    CodecMethod, CodecParam, CodecPath, CodecPathForm, CodecScope, DocSource, TemplateAttribute,
    TemplateParams, TemplatePlan,
};
pub use super::generics::expand::{
    BranchAction, BranchTest, ExpansionDecision, ExpansionPlanner, ExpansionRequest, ExpansionStep,
};
pub use super::generics::plan::{
    COMPTIME_FUNCTION_BATCH, GenericDecision, GenericPlanRequest, GenericPlanner, GenericSource,
};
pub use super::generics::text::{TextDecision, TextPart, TextPlanner, TextRequest};
pub use super::scalar_parser::{ScalarEvent, ScalarGrammar, ScalarRequest, ScalarSyntax};
pub use super::typecheck::check::{
    CheckDecision, CheckRequest, GraphIssue, GraphOp, GraphTypes, KernelIssue, MatchSite,
    OperatorRule, TypeChecker, TypeSite,
};
pub use super::typecheck::rewrite::{
    PatternOp, PatternStep, RewriteIssue, RewriteTypes, RuleChecker, RuleDecision, RuleRequest,
    guard_comparisons, pattern_steps,
};
pub use super::typecheck::spec::{BarrierSynthesizer, SpecChecker, SpecIssue, SpecRequest};
pub use super::types::TypeMismatch;
pub use super::v2::eval_comptime::{ConstantDecision, ConstantEvaluator, ConstantOp};
pub use super::v2::inline::{SignatureChecker, SignatureDecision};
pub use super::v2::plan::{
    InlineBinding, InlineDecision, InlinePlanner, InlineRegion, InlineRequest, InlineUse,
};
pub use super::v2::values::{ValueDecision, ValueEvaluator, ValueRequest};
pub use declarations::{
    DeclarationParser, DeclarationRequest, KernelAttrs, KernelParameter, ParsedDeclaration,
};
pub use definitions::{
    DefinitionConstant, DefinitionInput, DefinitionParser, DefinitionRequest, ParsedDefinition,
};
pub use descriptor_events::{
    DescriptorEvent, DescriptorParser, DescriptorRequest, DescriptorSyntax,
};
pub use expressions::{ExpressionParser, ExpressionRequest, GraphExpression, ParsedExpression};
pub use frontend::{
    Frontend, InlineRename, InlineRenamer, InlineSource, ItemParser, ModuleItem, ModuleItems,
    ParsedType, TypeParser, TypeRequest,
};
pub use generic::{GenericParser, GenericRequest, ParsedGeneric};
pub use graph::{
    GraphBindings, GraphDefinitionParser, GraphParser, GraphRequest, GraphSignature, ParsedGraph,
    validate_graph_alias,
};
pub use kernel::{KernelMember, KernelParser, KernelRequest, ParsedKernel, ScalarChecker};
pub use rewrites::RewriteParser;
pub use routing::{ItemKind, ItemRouter};
pub use schedule::{ClauseParser, ClauseRequest, ParsedClause};
pub(super) use schedule_events::ScheduleEvents;
pub use schedule_events::{ScheduleEvent, ScheduleParser, ScheduleRequest, ScheduleSyntax};
pub use tile_expr::{TileEvent, TileParser, TileSyntax};

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Component, Path, PathBuf},
};

use crate::dsl::{ArgRole, KernelArgSpec, KernelBody, KernelProgram, QuantEncoding, TileParam};

use super::{
    ParseError, Span,
    cursor::TokenCursor,
    generics,
    graph_ast::{GraphDef, LamModule, PreludeDef, TypeAliasDef},
    lexer::{Token, TokenKind, Tokenizer, tokenize_using},
    types::{DimExpr, TensorType},
    v2::{self, ExpansionRegistry, V2Registry},
};

/// Parses a `.lam` source file containing zero or more `kernel` and `graph` definitions.
pub fn parse_module(src: &str) -> Result<LamModule, ParseError> {
    parse_module_with_file(src, None)
}

/// Parses a `.lam` source file without resolving `uses <name>;` prelude references.
pub fn parse_module_unresolved(
    src: &str,
    source_file: Option<&str>,
) -> Result<LamModule, ParseError> {
    Ok(parse_module_unresolved_with_spans(src, source_file, None)?.0)
}

/// Parses a source file without resolving preludes, using `lex` for the file
/// and any template, interpolation, or function bodies expanded from it.
pub fn parse_module_unresolved_using(
    src: &str,
    source_file: Option<&str>,
    lex: &Tokenizer<'_>,
) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(src, source_file, Frontend::new(lex))
}

/// Parse one file with the selected frontend passes.
/// Leave `uses` and dependencies unresolved.
pub fn parse_module_unresolved_with_frontend(
    src: &str,
    source_file: Option<&str>,
    frontend: Frontend<'_>,
) -> Result<LamModule, ParseError> {
    Ok(parse_module_unresolved_with_spans(src, source_file, Some(&frontend))?.0)
}

fn reject_attrs_on(attrs: &KernelAttrs, what: &str, span: Span) -> Result<(), ParseError> {
    if attrs.has_any() {
        return Err(ParseError::new(
            span,
            format!("attributes are not supported on {what}"),
        ));
    }
    Ok(())
}

fn expansion_registry<'a>(
    frontend: Option<&Frontend<'a>>,
    items: V2Registry,
) -> ExpansionRegistry<'a> {
    ExpansionRegistry {
        items,
        lex: frontend.map(|f| f.lex),
        types: frontend.and_then(|f| f.types),
        declarations: frontend.and_then(|f| f.declarations),
        graph: frontend.and_then(|f| f.graph),
        expressions: frontend.and_then(|f| f.expressions),
        rewrites: frontend.and_then(|f| f.rewrites),
        definitions: frontend.and_then(|f| f.definitions),
        generics: frontend.and_then(|f| f.generics),
        generic_planner: frontend.and_then(|f| f.generic_planner),
        text_planner: frontend.and_then(|f| f.text_planner),
        expansion_planner: frontend.and_then(|f| f.expansion_planner),
        assembly_planner: frontend.and_then(|f| f.assembly_planner),
        graph_definitions: frontend.and_then(|f| f.graph_definitions),
        kernels: frontend.and_then(|f| f.kernels),
        scalars: frontend.and_then(|f| f.scalars),
        clauses: frontend.and_then(|f| f.clauses),
        schedules: frontend.and_then(|f| f.schedules),
        descriptors: frontend.and_then(|f| f.descriptors),
        tiles: frontend.and_then(|f| f.tiles),
        blocks: frontend.and_then(|f| f.blocks),
        block_bindings: frontend.and_then(|f| f.block_bindings),
        block_exprs: frontend.and_then(|f| f.block_exprs),
        block_flow: frontend.and_then(|f| f.block_flow),
        block_memory: frontend.and_then(|f| f.block_memory),
        block_tiles: frontend.and_then(|f| f.block_tiles),
        block_views: frontend.and_then(|f| f.block_views),
        block_helpers: frontend.and_then(|f| f.block_helpers),
        inline_renamer: frontend.and_then(|f| f.inline_renamer),
        inline_planner: frontend.and_then(|f| f.inline_planner),
        signature_checker: frontend.and_then(|f| f.signature_checker),
        constant_evaluator: frontend.and_then(|f| f.constant_evaluator),
        value_evaluator: frontend.and_then(|f| f.value_evaluator),
        scalar_checker: frontend.and_then(|f| f.scalar_checker),
    }
}

fn parse_module_unresolved_with_spans(
    src: &str,
    source_file: Option<&str>,
    frontend: Option<&Frontend<'_>>,
) -> Result<(LamModule, Vec<(usize, Span)>), ParseError> {
    let (tokens, items) = frontend::read_module(src, frontend)?;
    parse_module_tokens(
        src,
        source_file,
        tokens,
        items,
        frontend,
        V2Registry::default(),
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "Top-level .lam module dispatcher handling mod/import/prelude/type/fn/codec/kernel/export/graph/rewrite."
)]
fn parse_module_tokens(
    src: &str,
    source_file: Option<&str>,
    tokens: Vec<Token>,
    mut items: Option<ModuleItems>,
    frontend: Option<&Frontend<'_>>,
    registry: V2Registry,
) -> Result<(LamModule, Vec<(usize, Span)>), ParseError> {
    let mut parser = Parser::new(tokens, source_file.map(ToOwned::to_owned));
    parser.v2_registry = expansion_registry(frontend, registry);
    let route = frontend.and_then(|f| f.route);
    let mut module = LamModule::default();
    let mut prelude_spans: BTreeMap<String, Span> = BTreeMap::new();
    let mut fn_spans: BTreeMap<String, Span> = BTreeMap::new();
    let mut codec_spans: BTreeMap<String, Span> = BTreeMap::new();
    let mut template_spans: BTreeMap<String, Span> = BTreeMap::new();
    let mut deferred_exports: Vec<(generics::ExportItem, Span)> = Vec::new();
    let mut kernel_use_spans: Vec<(usize, Span)> = Vec::new();
    let mut known_kernel_names: BTreeSet<String> = BTreeSet::new();

    while !parser.at_eof() {
        let (kind, span, attrs) = parser.route_item(route)?;
        match kind {
            ItemKind::Function => {
                let def = parser.parse_function(src)?;
                if fn_spans.insert(def.name.clone(), span).is_some() {
                    return Err(ParseError::new(
                        span,
                        format!("duplicate top-level function `{}`", def.name),
                    ));
                }
                parser.v2_registry.items.insert_fn(def.clone());
                module.functions.push(def);
            }
            ItemKind::Codec => {
                let def = parser.parse_codec(src)?;
                if codec_spans.insert(def.name.clone(), span).is_some() {
                    return Err(ParseError::new(
                        span,
                        format!("duplicate top-level `codec` `{}`", def.name),
                    ));
                }
                parser.v2_registry.items.insert_codec(def.clone());
                module.codecs.push(def);
            }
            ItemKind::Template => {
                let tmpl = parser.parse_template(src)?;
                if template_spans.insert(tmpl.name.clone(), span).is_some() {
                    return Err(ParseError::new(
                        span,
                        format!("duplicate generic kernel template `{}`", tmpl.name),
                    ));
                }
                module.kernel_templates.push(tmpl);
            }
            ItemKind::Export => {
                let item = parser.parse_export(src)?;
                module.exports.push(item.clone());
                deferred_exports.push((item, span));
            }
            ItemKind::Mod | ItemKind::Import | ItemKind::Prelude => {
                let (kw, what) = match kind {
                    ItemKind::Import => ("import", "`import` directives"),
                    ItemKind::Mod => ("mod", "`mod` declarations"),
                    _ => ("prelude", "`prelude` definitions"),
                };
                reject_attrs_on(&attrs, what, span)?;
                match parser.parse_module_item(kw, items.as_mut())? {
                    ModuleItem::Import(path) => module.imports.push(path),
                    ModuleItem::Mod(name) => module.mods.push(name),
                    ModuleItem::Prelude(def) => {
                        let pkey = format!("{}::{}", def.backend, def.name);
                        if prelude_spans.insert(pkey, span).is_some() {
                            return Err(ParseError::new(
                                span,
                                format!(
                                    "duplicate `prelude {}` definition `{}`",
                                    def.backend, def.name
                                ),
                            ));
                        }
                        module.preludes.push(def);
                    }
                }
            }
            ItemKind::Alias => {
                reject_attrs_on(&attrs, "`type` alias declarations", span)?;
                let alias = parser.parse_module_alias()?;
                module.type_aliases.push(alias);
            }
            ItemKind::Kernel => {
                let idx = module.kernels.len();
                let prog = parser.parse_kernel_with_attrs(attrs)?;
                known_kernel_names.insert(prog.name.clone());
                module.symbol_provenance.insert(
                    prog.name.clone(),
                    generics::SymbolProvenance {
                        name: prog.name.clone(),
                        entry_symbol: prog.entry_symbol.clone(),
                        file: source_file.map(ToOwned::to_owned),
                        line: span.line,
                        col: span.col,
                        template: None,
                        template_line: None,
                        bound_args: Vec::new(),
                    },
                );
                module.kernels.push(prog);
                kernel_use_spans.push((idx, span));
            }
            ItemKind::Graph => {
                module.graphs.push(parser.parse_graph_with_attrs(attrs)?);
            }
            ItemKind::Rewrite => {
                module
                    .rewrites
                    .push(parser.parse_rewrite_with_attrs(attrs)?);
            }
            ItemKind::Unknown => {
                return Err(ParseError::new(
                    span,
                    format!(
                        "expected `mod`, `import`, `prelude`, `type`, `fn`, `uniform fn`, `comptime fn`, `codec`, `kernel`, `export`, `for comptime`, `comptime if`, `graph`, or `rewrite`, found {}",
                        parser.peek().kind.describe()
                    ),
                ));
            }
        }
    }

    if !deferred_exports.is_empty() {
        let tmpl_map: BTreeMap<String, &generics::KernelTemplateDef> = module
            .kernel_templates
            .iter()
            .map(|t| (t.name.clone(), t))
            .collect();
        for (item, exp_span) in &deferred_exports {
            for expanded in generics::expand_export_items(
                std::slice::from_ref(item),
                &tmpl_map,
                &parser.v2_registry,
                *exp_span,
            )? {
                let mut sub = Parser::new(expanded.tokens, source_file.map(ToOwned::to_owned));
                sub.module_type_aliases
                    .clone_from(&parser.module_type_aliases);
                sub.v2_registry = parser.v2_registry.clone();
                let wrap = |e: ParseError| {
                    ParseError::new(
                        e.span,
                        format!("in exported kernel `{}`: {}", expanded.name, e.message),
                    )
                };
                let sub_attrs = sub.parse_attrs().map_err(wrap)?;
                let prog = sub.parse_kernel_with_attrs(sub_attrs).map_err(wrap)?;
                if !known_kernel_names.insert(prog.name.clone()) {
                    return Err(ParseError::new(
                        expanded.span,
                        format!("duplicate exported kernel name `{}`", prog.name),
                    ));
                }
                let idx = module.kernels.len();
                module.expanded_kernel_names.insert(prog.name.clone());
                module.symbol_provenance.insert(
                    prog.name.clone(),
                    generics::SymbolProvenance {
                        name: prog.name.clone(),
                        entry_symbol: prog.entry_symbol.clone(),
                        file: source_file.map(ToOwned::to_owned),
                        line: expanded.span.line,
                        col: expanded.span.col,
                        template: Some(expanded.template),
                        template_line: (expanded.template_line > 0)
                            .then_some(expanded.template_line),
                        bound_args: expanded.bound_args,
                    },
                );
                module.kernels.push(prog);
                kernel_use_spans.push((idx, expanded.span));
            }
        }
    }
    Ok((module, kernel_use_spans))
}

fn resolve_preludes_with_spans(
    module: &mut LamModule,
    kernel_use_spans: &[(usize, Span)],
    extra_preludes: &[PreludeDef],
) -> Result<(), ParseError> {
    let mut prelude_by_name: BTreeMap<&str, Vec<(&str, &str)>> = BTreeMap::new();
    for p in module.preludes.iter().chain(extra_preludes.iter()) {
        let entries = prelude_by_name.entry(p.name.as_str()).or_default();
        if !entries.iter().any(|&(b, _)| b == p.backend.as_str()) {
            entries.push((p.backend.as_str(), p.code.as_str()));
        }
    }
    for &(idx, kspan) in kernel_use_spans {
        let kname = module.kernels[idx].name.clone();
        if let KernelBody::Custom(custom) = &mut module.kernels[idx].body {
            for pname in &custom.uses_preludes {
                let Some(entries) = prelude_by_name.get(pname.as_str()) else {
                    return Err(ParseError::new(
                        kspan,
                        format!("kernel `{kname}` references unknown prelude `{pname}`"),
                    ));
                };
                for &(backend, code) in entries {
                    custom
                        .preludes
                        .insert(format!("{backend}::{pname}"), code.to_owned());
                }
            }
        }
    }
    Ok(())
}

/// Resolves `uses <name>;` references on all custom kernels in `module`.
pub fn resolve_preludes(
    module: &mut LamModule,
    extra_preludes: &[PreludeDef],
) -> Result<(), ParseError> {
    let spans: Vec<(usize, Span)> = (0..module.kernels.len())
        .map(|idx| (idx, Span { line: 1, col: 1 }))
        .collect();
    resolve_preludes_with_spans(module, &spans, extra_preludes)
}

/// Parses a `.lam` source file, recording optional `source_file` and resolving preludes.
pub fn parse_module_with_preludes(
    src: &str,
    source_file: Option<&str>,
    extra_preludes: &[PreludeDef],
) -> Result<LamModule, ParseError> {
    let (mut module, kernel_use_spans) =
        parse_module_unresolved_with_spans(src, source_file, None)?;
    resolve_preludes_with_spans(&mut module, &kernel_use_spans, extra_preludes)?;
    Ok(module)
}

/// Parses a `.lam` source file, recording optional `source_file` in [`SourceLoc`].
pub fn parse_module_with_file(
    src: &str,
    source_file: Option<&str>,
) -> Result<LamModule, ParseError> {
    parse_module_with_preludes(src, source_file, &[])
}

/// Parses a multi-file `.lam` suite `(filename, source)`, merging preludes across all files.
pub fn parse_suite(files: &[(&str, &str)]) -> Result<LamModule, ParseError> {
    let mut state = ImportLoaderState::new();
    for &(file, src) in files {
        let (parsed, spans) = parse_module_unresolved_with_spans(src, Some(file), None)
            .map_err(|err| ParseError::new(err.span, format!("{file}: {}", err.message)))?;
        state.merge_parsed(file, parsed, spans)?;
    }
    resolve_preludes_with_spans(&mut state.merged, &state.kernel_use_spans, &[])?;
    Ok(state.merged)
}

// ============================================================================
// Unified Recursive Module Import Loader (Filesystem & Virtual FS)
// ============================================================================

fn normalize_vfs_path(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split(['/', '\\']) {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

fn normalize_fs_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp);
                }
            }
            other => out.push(other),
        }
    }
    out
}

struct ImportLoaderState {
    merged: LamModule,
    prelude_owners: BTreeMap<String, String>,
    kernel_use_spans: Vec<(usize, Span)>,
    visited: BTreeSet<String>,
    visiting: Vec<String>,
}

impl ImportLoaderState {
    fn new() -> Self {
        Self {
            merged: LamModule::default(),
            prelude_owners: BTreeMap::new(),
            kernel_use_spans: Vec::new(),
            visited: BTreeSet::new(),
            visiting: Vec::new(),
        }
    }

    fn merge_parsed(
        &mut self,
        file_label: &str,
        mut parsed: LamModule,
        spans: Vec<(usize, Span)>,
    ) -> Result<(), ParseError> {
        for def in parsed.preludes {
            let pkey = format!("{}::{}", def.backend, def.name);
            if let Some(prev) = self.prelude_owners.insert(pkey, file_label.to_owned()) {
                return Err(ParseError::new(
                    Span { line: 1, col: 1 },
                    format!(
                        "{file_label}: duplicate `prelude {}` definition `{}` (already defined in `{prev}`)",
                        def.backend, def.name
                    ),
                ));
            }
            self.merged.preludes.push(def);
        }
        let base_idx = self.merged.kernels.len();
        for (idx, span) in spans {
            self.kernel_use_spans.push((base_idx + idx, span));
        }
        self.merged.type_aliases.append(&mut parsed.type_aliases);
        self.merged.functions.append(&mut parsed.functions);
        self.merged.codecs.append(&mut parsed.codecs);
        self.merged.kernels.append(&mut parsed.kernels);
        self.merged
            .kernel_templates
            .append(&mut parsed.kernel_templates);
        self.merged.exports.append(&mut parsed.exports);
        self.merged
            .expanded_kernel_names
            .extend(parsed.expanded_kernel_names);
        self.merged
            .symbol_provenance
            .extend(parsed.symbol_provenance);
        self.merged.graphs.append(&mut parsed.graphs);
        self.merged.rewrites.append(&mut parsed.rewrites);
        Ok(())
    }
}

trait ImportSource {
    type Id;
    fn key(&self, id: &Self::Id) -> String;
    fn label(&self, id: &Self::Id) -> String;
    fn read(&self, id: &Self::Id) -> Result<String, ParseError>;
    fn resolve_mod(
        &self,
        current: &Self::Id,
        label: &str,
        mod_name: &str,
    ) -> Result<Self::Id, ParseError>;
    fn resolve_import(
        &self,
        current: &Self::Id,
        label: &str,
        rel: &str,
    ) -> Result<Self::Id, ParseError>;
}

struct FsSource;

impl ImportSource for FsSource {
    type Id = PathBuf;

    fn key(&self, path: &PathBuf) -> String {
        fs::canonicalize(path)
            .unwrap_or_else(|_| normalize_fs_path(path))
            .display()
            .to_string()
    }

    fn label(&self, path: &PathBuf) -> String {
        path.display().to_string()
    }

    fn read(&self, path: &PathBuf) -> Result<String, ParseError> {
        fs::read_to_string(path).map_err(|err| {
            ParseError::new(
                Span { line: 1, col: 1 },
                format!("failed to read `{}`: {err}", path.display()),
            )
        })
    }

    fn resolve_mod(
        &self,
        current: &PathBuf,
        label: &str,
        mod_name: &str,
    ) -> Result<PathBuf, ParseError> {
        let dir = current.parent().unwrap_or_else(|| Path::new(""));
        let stem = current.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let candidates = if stem == "mod" {
            vec![
                normalize_fs_path(&dir.join(format!("{mod_name}.lam"))),
                normalize_fs_path(&dir.join(mod_name).join("mod.lam")),
            ]
        } else {
            vec![
                normalize_fs_path(&dir.join(stem).join(format!("{mod_name}.lam"))),
                normalize_fs_path(&dir.join(format!("{mod_name}.lam"))),
                normalize_fs_path(&dir.join(mod_name).join("mod.lam")),
            ]
        };
        candidates
            .iter()
            .find(|c| c.is_file())
            .cloned()
            .ok_or_else(|| {
                let tried: Vec<String> =
                    candidates.iter().map(|c| c.display().to_string()).collect();
                ParseError::new(
                    Span { line: 1, col: 1 },
                    format!(
                        "{label}: cannot resolve `mod {mod_name};` (tried: {})",
                        tried.join(", ")
                    ),
                )
            })
    }

    fn resolve_import(
        &self,
        current: &PathBuf,
        label: &str,
        rel: &str,
    ) -> Result<PathBuf, ParseError> {
        let dir = current.parent().unwrap_or_else(|| Path::new(""));
        let target = normalize_fs_path(&dir.join(rel));
        if target.is_file() {
            Ok(target)
        } else {
            Err(ParseError::new(
                Span { line: 1, col: 1 },
                format!(
                    "{label}: cannot resolve `import \"{rel}\";` (missing `{}`)",
                    target.display()
                ),
            ))
        }
    }
}

struct VfsSource<'a, F>(F, std::marker::PhantomData<&'a ()>);

impl<'a, F: Fn(&str) -> Option<&'a str>> ImportSource for VfsSource<'a, F> {
    type Id = String;

    fn key(&self, path: &String) -> String {
        normalize_vfs_path(path)
    }

    fn label(&self, path: &String) -> String {
        normalize_vfs_path(path)
    }

    fn read(&self, path: &String) -> Result<String, ParseError> {
        let key = normalize_vfs_path(path);
        (self.0)(&key).map(ToOwned::to_owned).ok_or_else(|| {
            ParseError::new(
                Span { line: 1, col: 1 },
                format!("embedded `.lam` module `{key}` not found"),
            )
        })
    }

    fn resolve_mod(
        &self,
        current: &String,
        label: &str,
        mod_name: &str,
    ) -> Result<String, ParseError> {
        let norm = normalize_vfs_path(current);
        let (dir, file_name) = norm.rsplit_once('/').unwrap_or(("", norm.as_str()));
        let stem = file_name.strip_suffix(".lam").unwrap_or(file_name);
        let join = |rel: &str| {
            if dir.is_empty() {
                normalize_vfs_path(rel)
            } else {
                normalize_vfs_path(&format!("{dir}/{rel}"))
            }
        };
        let candidates = if stem == "mod" {
            vec![
                join(&format!("{mod_name}.lam")),
                join(&format!("{mod_name}/mod.lam")),
            ]
        } else {
            vec![
                join(&format!("{stem}/{mod_name}.lam")),
                join(&format!("{mod_name}.lam")),
                join(&format!("{mod_name}/mod.lam")),
            ]
        };
        candidates
            .iter()
            .find(|c| (self.0)(c).is_some())
            .cloned()
            .ok_or_else(|| {
                ParseError::new(
                    Span { line: 1, col: 1 },
                    format!(
                        "{label}: cannot resolve `mod {mod_name};` in virtual FS (tried: {})",
                        candidates.join(", ")
                    ),
                )
            })
    }

    fn resolve_import(
        &self,
        current: &String,
        label: &str,
        rel: &str,
    ) -> Result<String, ParseError> {
        let key = normalize_vfs_path(current);
        let dir = key.rsplit_once('/').map_or("", |(d, _)| d);
        let target = if dir.is_empty() {
            normalize_vfs_path(rel)
        } else {
            normalize_vfs_path(&format!("{dir}/{rel}"))
        };
        if (self.0)(&target).is_some() {
            Ok(target)
        } else {
            Err(ParseError::new(
                Span { line: 1, col: 1 },
                format!(
                    "{label}: cannot resolve `import \"{rel}\";` in virtual FS (missing `{target}`)"
                ),
            ))
        }
    }
}

fn prescan_mod_and_import_directives(tokens: &[Token]) -> (Vec<String>, Vec<String>) {
    let mut mods = Vec::new();
    let mut imports = Vec::new();
    let mut i = 0usize;
    let mut depth = 0usize;
    while i < tokens.len() {
        match &tokens[i].kind {
            TokenKind::LBrace | TokenKind::LParen | TokenKind::LBracket => depth += 1,
            TokenKind::RBrace | TokenKind::RParen | TokenKind::RBracket => {
                depth = depth.saturating_sub(1);
            }
            TokenKind::Ident(kw) if depth == 0 && kw == "mod" => {
                if i + 2 < tokens.len()
                    && let TokenKind::Ident(ref name) = tokens[i + 1].kind
                    && tokens[i + 2].kind == TokenKind::Semi
                {
                    mods.push(name.clone());
                    i += 3;
                    continue;
                }
            }
            TokenKind::Ident(kw) if depth == 0 && kw == "import" => {
                if i + 2 < tokens.len()
                    && let TokenKind::String(ref rel) = tokens[i + 1].kind
                    && tokens[i + 2].kind == TokenKind::Semi
                {
                    imports.push(rel.clone());
                    i += 3;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    (mods, imports)
}

fn load_imports_recursive<S: ImportSource>(
    source: &S,
    id: &S::Id,
    is_root: bool,
    state: &mut ImportLoaderState,
    frontend: Option<&Frontend<'_>>,
) -> Result<(), ParseError> {
    let key = source.key(id);
    if let Some(pos) = state.visiting.iter().position(|p| p == &key) {
        let mut chain: Vec<&str> = state.visiting[pos..].iter().map(String::as_str).collect();
        chain.push(&key);
        return Err(ParseError::new(
            Span { line: 1, col: 1 },
            format!(
                "cyclic `.lam` module import detected: {}",
                chain.join(" -> ")
            ),
        ));
    }
    if state.visited.contains(&key) {
        return Ok(());
    }
    let src = source.read(id)?;
    let label = source.label(id);
    let with_file =
        |err: ParseError| ParseError::new(err.span, format!("{label}: {}", err.message));
    let (tokens, items) = frontend::read_module(&src, frontend).map_err(with_file)?;
    let (mods, imports) = items.as_ref().map_or_else(
        || prescan_mod_and_import_directives(&tokens),
        frontend::directives,
    );

    if is_root {
        state.merged.mods.clone_from(&mods);
        state.merged.imports.clone_from(&imports);
    }

    state.visiting.push(key.clone());
    for mod_name in &mods {
        let target = source.resolve_mod(id, &label, mod_name)?;
        load_imports_recursive(source, &target, false, state, frontend)?;
    }
    for rel in &imports {
        let target = source.resolve_import(id, &label, rel)?;
        load_imports_recursive(source, &target, false, state, frontend)?;
    }
    state.visiting.pop();

    let registry = V2Registry::from_items(&state.merged.functions, &state.merged.codecs);
    let (parsed, spans) =
        parse_module_tokens(&src, Some(&label), tokens, items, frontend, registry)
            .map_err(with_file)?;

    state.visited.insert(key);
    state.merge_parsed(&label, parsed, spans)
}

/// Parses a `.lam` file from disk, recursively resolving `mod` / `import` without preludes.
pub fn parse_module_with_imports_unresolved(path: &Path) -> Result<LamModule, ParseError> {
    let mut state = ImportLoaderState::new();
    load_imports_recursive(&FsSource, &path.to_path_buf(), true, &mut state, None)?;
    Ok(state.merged)
}

/// Parses a disk module without resolving preludes. Each file reached through
/// `mod` or `import` is lexed once. Nested expansions also use `lex`.
pub fn parse_module_with_imports_unresolved_using(
    path: &Path,
    lex: &Tokenizer<'_>,
) -> Result<LamModule, ParseError> {
    parse_module_with_imports_unresolved_with_frontend(path, Frontend::new(lex))
}

/// Parse a disk module and its dependencies using the same frontend for
/// each file. Discovery and parsing share one set of module items per file.
pub fn parse_module_with_imports_unresolved_with_frontend(
    path: &Path,
    frontend: Frontend<'_>,
) -> Result<LamModule, ParseError> {
    let mut state = ImportLoaderState::new();
    load_imports_recursive(
        &FsSource,
        &path.to_path_buf(),
        true,
        &mut state,
        Some(&frontend),
    )?;
    Ok(state.merged)
}

/// Parses a `.lam` file from disk, recursively resolving `mod`, `import`, and `uses` preludes.
pub fn parse_module_with_imports(path: &Path) -> Result<LamModule, ParseError> {
    let mut state = ImportLoaderState::new();
    load_imports_recursive(&FsSource, &path.to_path_buf(), true, &mut state, None)?;
    resolve_preludes_with_spans(&mut state.merged, &state.kernel_use_spans, &[])?;
    Ok(state.merged)
}

/// Parses a `.lam` module from an in-memory virtual filesystem map, resolving `mod`/`import`/preludes.
pub fn parse_module_with_imports_vfs<'a, F>(
    entry_path: &str,
    lookup: F,
    extra_preludes: &[PreludeDef],
) -> Result<LamModule, ParseError>
where
    F: Fn(&str) -> Option<&'a str>,
{
    let mut state = ImportLoaderState::new();
    load_imports_recursive(
        &VfsSource(lookup, std::marker::PhantomData),
        &entry_path.to_owned(),
        true,
        &mut state,
        None,
    )?;
    resolve_preludes_with_spans(&mut state.merged, &state.kernel_use_spans, extra_preludes)?;
    Ok(state.merged)
}

/// Parses a `.lam` module from an in-memory virtual filesystem map without resolving preludes.
pub fn parse_module_with_imports_vfs_unresolved<'a, F>(
    entry_path: &str,
    lookup: F,
) -> Result<LamModule, ParseError>
where
    F: Fn(&str) -> Option<&'a str>,
{
    parse_module_with_imports_vfs_unresolved_with_frontend(entry_path, lookup, None)
}

/// Parse a virtual module and all its imports with the selected frontend.
/// Leave preludes unresolved so symbol indexing can report original locations.
pub fn parse_module_with_imports_vfs_unresolved_with_frontend<'a, F>(
    entry_path: &str,
    lookup: F,
    frontend: Option<&Frontend<'_>>,
) -> Result<LamModule, ParseError>
where
    F: Fn(&str) -> Option<&'a str>,
{
    let mut state = ImportLoaderState::new();
    load_imports_recursive(
        &VfsSource(lookup, std::marker::PhantomData),
        &entry_path.to_owned(),
        true,
        &mut state,
        frontend,
    )?;
    Ok(state.merged)
}

/// Parses a `.lam` source file containing zero or more `kernel` items.
pub fn parse_programs(src: &str) -> Result<Vec<KernelProgram>, ParseError> {
    Ok(parse_module(src)?.kernels)
}

// ============================================================================
// Core Parser State & Shared Helpers
// ============================================================================

pub(super) struct Parser<'a> {
    pub(super) tokens: Vec<Token>,
    pub(super) pos: usize,
    pub(super) source_file: Option<String>,
    pub(super) module_type_aliases: BTreeMap<String, TypeAliasDef>,
    pub(super) v2_registry: ExpansionRegistry<'a>,
}

#[derive(Default)]
pub(super) struct ParsedParams {
    pub(super) args: Vec<KernelArgSpec>,
    pub(super) scalar_params: Vec<(String, String)>,
    pub(super) param_order: Vec<bool>,
    pub(super) raw_order: Vec<bool>,
}

impl Parser<'_> {
    pub(super) fn parse_module_alias(&mut self) -> Result<TypeAliasDef, ParseError> {
        let site = self.peek().span;
        let scope = self.module_type_aliases.clone();
        let alias = self.parse_type_alias(&scope)?;
        if self
            .module_type_aliases
            .insert(alias.name.clone(), alias.clone())
            .is_some()
        {
            return Err(ParseError::new(
                site,
                format!("duplicate top-level `type` alias `{}`", alias.name),
            ));
        }
        Ok(alias)
    }

    pub(super) fn parse_host_graph(&mut self) -> Result<GraphDef, ParseError> {
        let attrs = self.parse_attrs()?;
        self.parse_graph_with_attrs(attrs)
    }

    pub(super) fn new(tokens: Vec<Token>, source_file: Option<String>) -> Self {
        Self {
            tokens,
            pos: 0,
            source_file,
            module_type_aliases: BTreeMap::new(),
            v2_registry: ExpansionRegistry::default(),
        }
    }

    pub(super) fn cur(&mut self) -> TokenCursor<'_> {
        TokenCursor::new(&self.tokens, &mut self.pos)
    }

    pub(super) fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    pub(super) fn peek_next(&self) -> &Token {
        &self.tokens[(self.pos + 1).min(self.tokens.len() - 1)]
    }

    pub(super) fn at_eof(&self) -> bool {
        self.peek().kind == TokenKind::Eof
    }

    pub(super) fn at(&self, kind: &TokenKind) -> bool {
        &self.peek().kind == kind
    }

    pub(super) fn expect_encoding(&mut self) -> Result<QuantEncoding, ParseError> {
        self.cur().expect_encoding("quantization encoding")
    }

    /// Parses comma-separated `key = value` pairs until `)` (caller consumes `(` and `)`).
    pub(super) fn parse_kv_until_rparen(
        &mut self,
        what: &str,
        mut handle: impl FnMut(&mut Self, &str, Span) -> Result<(), ParseError>,
    ) -> Result<(), ParseError> {
        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.cur().expect_ident(what)?;
            self.cur().expect(&TokenKind::Eq)?;
            handle(self, &field, fspan)?;
            if self.at(&TokenKind::Comma) {
                self.cur().bump();
            } else {
                break;
            }
        }
        Ok(())
    }

    fn parse_prelude(&mut self) -> Result<PreludeDef, ParseError> {
        self.cur().expect_keyword("prelude")?;
        let (backend, bspan) = self
            .cur()
            .expect_ident("prelude backend (`cuda`, `metal`, `vulkan`, or `cpu`)")?;
        if !matches!(backend.as_str(), "cuda" | "metal" | "vulkan" | "cpu") {
            return Err(ParseError::new(
                bspan,
                format!(
                    "unknown prelude backend `{backend}`; expected `cuda`, `metal`, `vulkan`, or `cpu`"
                ),
            ));
        }
        let (name, _) = self.cur().expect_ident("prelude name")?;
        self.cur().expect(&TokenKind::LBrace)?;
        let (code, _) = self.cur().expect_string("prelude code string")?;
        self.cur().expect(&TokenKind::Semi)?;
        self.cur().expect(&TokenKind::RBrace)?;
        Ok(PreludeDef {
            backend,
            name,
            code,
        })
    }

    pub(super) fn parse_tensor_type(&mut self) -> Result<TensorType, ParseError> {
        if let Some(parse) = self.v2_registry.types
            && self.cur().at_ident("Tensor")
        {
            return self.cur().parse_type_with(
                parse,
                TypeRequest::Reference,
                |result| match result {
                    ParsedType::Reference(super::GraphTypeRef::Tensor(ty)) => Some(ty),
                    _ => None,
                },
            );
        }
        self.cur().expect_keyword("Tensor")?;
        self.cur().expect(&TokenKind::Lt)?;
        self.cur().expect(&TokenKind::LBracket)?;
        let mut shape = Vec::new();
        while !self.at(&TokenKind::RBracket) {
            shape.push(self.cur().parse_dim_expr()?);
            if self.at(&TokenKind::Comma) {
                self.cur().bump();
            } else {
                break;
            }
        }
        self.cur().expect(&TokenKind::RBracket)?;
        self.cur().expect(&TokenKind::Comma)?;
        let dtype = self.expect_encoding()?;
        self.cur().expect(&TokenKind::Gt)?;
        Ok(TensorType::new(shape, dtype))
    }
}

/// Whether this role defaults to read-only access without a modifier.
#[must_use]
pub const fn default_read_only(role: ArgRole) -> bool {
    matches!(
        role,
        ArgRole::ReadOnlyWeight | ArgRole::ActivationIn | ArgRole::Metadata
    )
}

/// Convert a scalar type identifier to its C spelling. Quoted types are already verbatim.
#[must_use]
pub fn lam_scalar_to_c_type(ty: &str) -> &str {
    match ty {
        "i32" => "int",
        "f32" => "float",
        "u32" => "uint32_t",
        "i64" => "int64_t",
        "u64" => "uint64_t",
        "usize" => "size_t",
        other => other,
    }
}

fn c_scalar_to_quant_encoding(ty: &str, span: Span) -> Result<QuantEncoding, ParseError> {
    match ty {
        "int" | "int32_t" | "i32" => Ok(QuantEncoding::I32),
        "uint32_t" | "u32" | "uint" => Ok(QuantEncoding::U32),
        "int64_t" | "i64" => Ok(QuantEncoding::I64),
        "uint64_t" | "u64" | "size_t" | "usize" => Ok(QuantEncoding::U64),
        "float" | "f32" => Ok(QuantEncoding::F32),
        "double" | "f64" => Ok(QuantEncoding::F64),
        "uint8_t" | "u8" => Ok(QuantEncoding::U8),
        "int8_t" | "i8" | "int8" => Ok(QuantEncoding::Int8),
        "uint16_t" | "u16" => Ok(QuantEncoding::U16),
        other => Err(ParseError::new(
            span,
            format!("unsupported kernel scalar parameter type `{other}`"),
        )),
    }
}

pub(super) fn collect_tile_params(
    raw_order: &[bool],
    args: &[KernelArgSpec],
    scalar_params: &[(String, String)],
    span: Span,
) -> Result<Vec<TileParam>, ParseError> {
    let mut params = Vec::with_capacity(raw_order.len());
    let (mut ai, mut si) = (0usize, 0usize);
    for &is_arg in raw_order {
        if is_arg {
            let a = &args[ai];
            params.push(TileParam::Buffer {
                name: a.name.clone(),
                role: a.role,
                encoding: a.encoding,
                read_only: a.read_only,
                layout: a.layout,
                shape: a.shape.clone(),
            });
            ai += 1;
        } else {
            let (ty, pname) = &scalar_params[si];
            params.push(TileParam::Scalar {
                name: pname.clone(),
                encoding: c_scalar_to_quant_encoding(ty, span)?,
            });
            si += 1;
        }
    }
    Ok(params)
}
