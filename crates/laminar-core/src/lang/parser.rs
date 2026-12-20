//! Deterministic LL(1) / LALR(1) parser for Laminar's `.lam` kernel language.
//!
//! Parses one or more `kernel` items into [`KernelProgram`] values with precise
//! `line:col` [`ParseError`] diagnostics.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Component, Path, PathBuf},
    str::FromStr as _,
};

use crate::dsl::{
    ArgRole, AttentionBatchMode, AttentionMaskKind, AttentionOp, AttentionSpec, BindAxis,
    BlockQuantSpec, ContractGeometry, ContractSpec, CustomKernelOp, DflashOp, DflashSpec,
    EpilogueOp, IndexCmpOp, IndexCond, IndexExpr, InlineTarget, KReductionOrder, KernelArgSpec,
    KernelBody, KernelProgram, L2Swizzle, LoadPolicy, MemLayout, MemSpace, MmaInst, MoeActivation,
    MoeBatchMode, MoeOp, MoeRouterMode, MoeSpec, MoeWeightEnc, OccupancyContract, OutputFusion,
    OutputGateKind, PdlMode, PdlPolicy, PdlTrigger, PosEncKind, QkNormKind, QuantEncoding,
    QuantFormat, ReduceScope, ScalarDomain, ScalarKernelSpec, ScalarStmt, ScanExecMode, ScanKind,
    ScanSpec, ScheduleTransform, SourceLoc, StageCopyKind, StagingMode, TileBinaryOp, TileDomain,
    TileExpr, TileParam, TileProgramSpec, TileReduceKind, TileSchedule, TileStmt, TileStoreOp,
    TileUnaryOp, TiledGemmSpec, TiledGemmSwizzle, TuneBinOp, TuneConstraint, TuneExpr, TuneParam,
    TuneSpace, TuneUnaryOp, TuneValue, UtilityOp, UtilitySpec, VectorizeProofHint, WarpSpecialize,
};

use super::{
    ParseError, Span,
    graph_ast::{
        GraphAttrValue, GraphBinSugar, GraphDef, GraphParam, GraphStmt, GraphTypeRef, LamModule,
        PatternExpr, PreludeDef, RewriteCmpOp, RewriteDef, RewriteGuard, RewriteParam,
        RewriteParamType, TypeAliasDef,
    },
    lexer::{Token, TokenKind, tokenize},
    types::{DimExpr, DimParam, TensorType},
};

/// Parses a `.lam` source file containing zero or more `kernel` and `graph` definitions.
pub fn parse_module(src: &str) -> Result<LamModule, ParseError> {
    parse_module_with_file(src, None)
}

/// Parses a `.lam` source file without resolving `uses <name>;` prelude references.
///
/// Useful for single-file formatting (`laminar fmt`) or multi-file suite parsing where a
/// prelude is defined in another `.lam` file.
pub fn parse_module_unresolved(
    src: &str,
    source_file: Option<&str>,
) -> Result<LamModule, ParseError> {
    Ok(parse_module_unresolved_with_spans(src, source_file)?.0)
}

#[expect(
    clippy::too_many_lines,
    reason = "Top-level item dispatcher for mod, import, prelude, type, kernel, graph, and rewrite declarations."
)]
fn parse_module_unresolved_with_spans(
    src: &str,
    source_file: Option<&str>,
) -> Result<(LamModule, Vec<(usize, Span)>), ParseError> {
    let tokens = tokenize(src)?;
    let mut parser = Parser::new(tokens, source_file.map(ToOwned::to_owned));
    let mut module = LamModule::default();
    let mut prelude_spans: BTreeMap<String, Span> = BTreeMap::new();
    let mut kernel_use_spans: Vec<(usize, Span)> = Vec::new();
    while !parser.at_eof() {
        let attrs = parser.parse_attrs()?;
        let tok = parser.peek().clone();
        match &tok.kind {
            TokenKind::Ident(kw) if kw == "import" => {
                if attrs.doc.is_some()
                    || attrs.entry.is_some()
                    || attrs.op_doc.is_some()
                    || attrs.pdl.is_some()
                    || attrs.occupancy.is_some()
                {
                    return Err(ParseError::new(
                        tok.span,
                        "attributes are not supported on `import` directives",
                    ));
                }
                parser.bump();
                let (rel_path, _) = parser.expect_string("import path")?;
                parser.expect(&TokenKind::Semi)?;
                module.imports.push(rel_path);
            }
            TokenKind::Ident(kw) if kw == "mod" => {
                if attrs.doc.is_some()
                    || attrs.entry.is_some()
                    || attrs.op_doc.is_some()
                    || attrs.pdl.is_some()
                    || attrs.occupancy.is_some()
                {
                    return Err(ParseError::new(
                        tok.span,
                        "attributes are not supported on `mod` declarations",
                    ));
                }
                parser.bump();
                let (mod_name, _) = parser.expect_ident("module name")?;
                parser.expect(&TokenKind::Semi)?;
                module.mods.push(mod_name);
            }
            TokenKind::Ident(kw) if kw == "prelude" => {
                if attrs.doc.is_some()
                    || attrs.entry.is_some()
                    || attrs.op_doc.is_some()
                    || attrs.pdl.is_some()
                    || attrs.occupancy.is_some()
                {
                    return Err(ParseError::new(
                        tok.span,
                        "attributes are not supported on `prelude` definitions",
                    ));
                }
                let def = parser.parse_prelude()?;
                let pkey = format!("{}::{}", def.backend, def.name);
                if prelude_spans.insert(pkey, tok.span).is_some() {
                    return Err(ParseError::new(
                        tok.span,
                        format!(
                            "duplicate `prelude {}` definition `{}`",
                            def.backend, def.name
                        ),
                    ));
                }
                module.preludes.push(def);
            }
            TokenKind::Ident(kw) if kw == "type" => {
                if attrs.doc.is_some()
                    || attrs.entry.is_some()
                    || attrs.op_doc.is_some()
                    || attrs.pdl.is_some()
                    || attrs.occupancy.is_some()
                {
                    return Err(ParseError::new(
                        tok.span,
                        "attributes are not supported on `type` alias declarations",
                    ));
                }
                let scope = parser.module_type_aliases.clone();
                let alias = parser.parse_type_alias(&scope)?;
                if parser
                    .module_type_aliases
                    .insert(alias.name.clone(), alias.clone())
                    .is_some()
                {
                    return Err(ParseError::new(
                        tok.span,
                        format!("duplicate top-level `type` alias `{}`", alias.name),
                    ));
                }
                module.type_aliases.push(alias);
            }
            TokenKind::Ident(kw) if kw == "kernel" => {
                let idx = module.kernels.len();
                module.kernels.push(parser.parse_kernel_with_attrs(attrs)?);
                kernel_use_spans.push((idx, tok.span));
            }
            TokenKind::Ident(kw) if kw == "graph" => {
                module.graphs.push(parser.parse_graph_with_attrs(attrs)?);
            }
            TokenKind::Ident(kw) if kw == "rewrite" => {
                module
                    .rewrites
                    .push(parser.parse_rewrite_with_attrs(attrs)?);
            }
            _ => {
                return Err(ParseError::new(
                    tok.span,
                    format!(
                        "expected `mod`, `import`, `prelude`, `type`, `kernel`, `graph`, or `rewrite`, found {}",
                        tok.kind.describe()
                    ),
                ));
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
    // Resolve `uses <name>;` references on custom kernels against top-level `prelude` blocks
    // (local module preludes + any external suite preludes).
    // Supports coexisting per-backend preludes with the same name (e.g. `prelude cuda foo` +
    // `prelude metal foo`) by keying resolved entries as `<backend>::<name>`.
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

/// Resolves `uses <name>;` references on all custom kernels in `module` against `module.preludes`
/// plus `extra_preludes`.
pub fn resolve_preludes(
    module: &mut LamModule,
    extra_preludes: &[PreludeDef],
) -> Result<(), ParseError> {
    let spans: Vec<(usize, Span)> = (0..module.kernels.len())
        .map(|idx| (idx, Span { line: 1, col: 1 }))
        .collect();
    resolve_preludes_with_spans(module, &spans, extra_preludes)
}

/// Parses a `.lam` source file, recording optional `source_file` in [`SourceLoc`] for `#line`
/// directives, and resolving `uses <name>;` against both local and `extra_preludes`.
pub fn parse_module_with_preludes(
    src: &str,
    source_file: Option<&str>,
    extra_preludes: &[PreludeDef],
) -> Result<LamModule, ParseError> {
    let (mut module, kernel_use_spans) = parse_module_unresolved_with_spans(src, source_file)?;
    resolve_preludes_with_spans(&mut module, &kernel_use_spans, extra_preludes)?;
    Ok(module)
}

/// Parses a `.lam` source file, recording optional `source_file` in [`SourceLoc`] for `#line` directives.
pub fn parse_module_with_file(
    src: &str,
    source_file: Option<&str>,
) -> Result<LamModule, ParseError> {
    parse_module_with_preludes(src, source_file, &[])
}

/// Parses a multi-file `.lam` suite `(filename, source)`, merging top-level `prelude` blocks
/// across all files before resolving `uses <name>;` references on custom kernels.
pub fn parse_suite(files: &[(&str, &str)]) -> Result<LamModule, ParseError> {
    let mut merged = LamModule::default();
    let mut prelude_owners: BTreeMap<String, &str> = BTreeMap::new();
    let mut kernel_use_spans: Vec<(usize, Span)> = Vec::new();

    for &(file, src) in files {
        let (mut parsed, spans) = parse_module_unresolved_with_spans(src, Some(file))
            .map_err(|err| ParseError::new(err.span, format!("{file}: {}", err.message)))?;
        for def in parsed.preludes {
            let pkey = format!("{}::{}", def.backend, def.name);
            if let Some(prev_file) = prelude_owners.insert(pkey, file) {
                return Err(ParseError::new(
                    Span { line: 1, col: 1 },
                    format!(
                        "{file}: duplicate `prelude {}` definition `{}` (already defined in `{prev_file}`)",
                        def.backend, def.name
                    ),
                ));
            }
            merged.preludes.push(def);
        }
        let base_idx = merged.kernels.len();
        for (idx, span) in spans {
            kernel_use_spans.push((base_idx + idx, span));
        }
        merged.type_aliases.append(&mut parsed.type_aliases);
        merged.kernels.append(&mut parsed.kernels);
        merged.graphs.append(&mut parsed.graphs);
        merged.rewrites.append(&mut parsed.rewrites);
    }

    resolve_preludes_with_spans(&mut merged, &kernel_use_spans, &[])?;
    Ok(merged)
}

/// Normalizes a relative or virtual path by collapsing `.` and `..` components with `/` separators.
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

/// Normalizes a filesystem [`Path`] lexically without requiring it to exist yet.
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

/// Candidate relative paths for `mod <name>;` declared inside `current_path`.
fn mod_candidates_vfs(current_path: &str, mod_name: &str) -> Vec<String> {
    let norm = normalize_vfs_path(current_path);
    let (dir, file_name) = match norm.rsplit_once('/') {
        Some((d, f)) => (d, f),
        None => ("", norm.as_str()),
    };
    let stem = file_name.strip_suffix(".lam").unwrap_or(file_name);
    let join = |rel: &str| {
        if dir.is_empty() {
            normalize_vfs_path(rel)
        } else {
            normalize_vfs_path(&format!("{dir}/{rel}"))
        }
    };
    if stem == "mod" {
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
    }
}

/// Candidate filesystem paths for `mod <name>;` declared inside `current_path`.
fn mod_candidates_fs(current_path: &Path, mod_name: &str) -> Vec<PathBuf> {
    let dir = current_path.parent().unwrap_or_else(|| Path::new(""));
    let stem = current_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if stem == "mod" {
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
    }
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
        self.merged.kernels.append(&mut parsed.kernels);
        self.merged.graphs.append(&mut parsed.graphs);
        self.merged.rewrites.append(&mut parsed.rewrites);
        Ok(())
    }
}

fn load_fs_recursive(
    path: &Path,
    is_root: bool,
    state: &mut ImportLoaderState,
) -> Result<(), ParseError> {
    let canonical = fs::canonicalize(path).unwrap_or_else(|_| normalize_fs_path(path));
    let key = canonical.display().to_string();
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
    let src = fs::read_to_string(path).map_err(|err| {
        ParseError::new(
            Span { line: 1, col: 1 },
            format!("failed to read `{}`: {err}", path.display()),
        )
    })?;
    let label = path.display().to_string();
    let (parsed, spans) = parse_module_unresolved_with_spans(&src, Some(&label))
        .map_err(|err| ParseError::new(err.span, format!("{label}: {}", err.message)))?;

    let mods = parsed.mods.clone();
    let imports = parsed.imports.clone();
    if is_root {
        state.merged.mods.clone_from(&mods);
        state.merged.imports.clone_from(&imports);
    }

    state.visiting.push(key.clone());
    let dir = path.parent().unwrap_or_else(|| Path::new(""));
    for mod_name in &mods {
        let candidates = mod_candidates_fs(path, mod_name);
        let Some(target) = candidates.iter().find(|c| c.is_file()) else {
            let tried: Vec<String> = candidates.iter().map(|c| c.display().to_string()).collect();
            return Err(ParseError::new(
                Span { line: 1, col: 1 },
                format!(
                    "{label}: cannot resolve `mod {mod_name};` (tried: {})",
                    tried.join(", ")
                ),
            ));
        };
        load_fs_recursive(target, false, state)?;
    }
    for rel in &imports {
        let target = normalize_fs_path(&dir.join(rel));
        if !target.is_file() {
            return Err(ParseError::new(
                Span { line: 1, col: 1 },
                format!(
                    "{label}: cannot resolve `import \"{rel}\";` (missing `{}`)",
                    target.display()
                ),
            ));
        }
        load_fs_recursive(&target, false, state)?;
    }
    state.visiting.pop();
    state.visited.insert(key);
    state.merge_parsed(&label, parsed, spans)?;
    Ok(())
}

/// Parses a `.lam` file from disk, recursively resolving `mod <name>;` and `import "<rel>";`
/// directives with cycle detection and diamond deduplication, without resolving external preludes.
pub fn parse_module_with_imports_unresolved(path: &Path) -> Result<LamModule, ParseError> {
    let mut state = ImportLoaderState::new();
    load_fs_recursive(path, true, &mut state)?;
    Ok(state.merged)
}

/// Parses a `.lam` file from disk, recursively resolving `mod <name>;` and `import "<rel>";`
/// directives (with cycle detection and diamond deduplication) and resolving all `uses <name>;`
/// preludes across the imported module graph.
pub fn parse_module_with_imports(path: &Path) -> Result<LamModule, ParseError> {
    let mut state = ImportLoaderState::new();
    load_fs_recursive(path, true, &mut state)?;
    resolve_preludes_with_spans(&mut state.merged, &state.kernel_use_spans, &[])?;
    Ok(state.merged)
}

fn load_vfs_recursive<'a, F>(
    entry_path: &str,
    is_root: bool,
    lookup: &F,
    state: &mut ImportLoaderState,
) -> Result<(), ParseError>
where
    F: Fn(&str) -> Option<&'a str>,
{
    let key = normalize_vfs_path(entry_path);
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
    let Some(src) = lookup(&key) else {
        return Err(ParseError::new(
            Span { line: 1, col: 1 },
            format!("embedded `.lam` module `{key}` not found"),
        ));
    };
    let (parsed, spans) = parse_module_unresolved_with_spans(src, Some(&key))
        .map_err(|err| ParseError::new(err.span, format!("{key}: {}", err.message)))?;

    let mods = parsed.mods.clone();
    let imports = parsed.imports.clone();
    if is_root {
        state.merged.mods.clone_from(&mods);
        state.merged.imports.clone_from(&imports);
    }

    state.visiting.push(key.clone());
    let dir = key.rsplit_once('/').map_or("", |(d, _)| d);
    for mod_name in &mods {
        let candidates = mod_candidates_vfs(&key, mod_name);
        let Some(target) = candidates.iter().find(|c| lookup(c).is_some()) else {
            return Err(ParseError::new(
                Span { line: 1, col: 1 },
                format!(
                    "{key}: cannot resolve `mod {mod_name};` in virtual FS (tried: {})",
                    candidates.join(", ")
                ),
            ));
        };
        load_vfs_recursive(target, false, lookup, state)?;
    }
    for rel in &imports {
        let target = if dir.is_empty() {
            normalize_vfs_path(rel)
        } else {
            normalize_vfs_path(&format!("{dir}/{rel}"))
        };
        if lookup(&target).is_none() {
            return Err(ParseError::new(
                Span { line: 1, col: 1 },
                format!(
                    "{key}: cannot resolve `import \"{rel}\";` in virtual FS (missing `{target}`)"
                ),
            ));
        }
        load_vfs_recursive(&target, false, lookup, state)?;
    }
    state.visiting.pop();
    state.visited.insert(key.clone());
    state.merge_parsed(&key, parsed, spans)?;
    Ok(())
}

/// Parses a `.lam` module from an in-memory virtual filesystem map, recursively resolving
/// `mod <name>;` and `import "<rel>";` directives with cycle detection and diamond deduplication.
pub fn parse_module_with_imports_vfs<'a, F>(
    entry_path: &str,
    lookup: F,
    extra_preludes: &[PreludeDef],
) -> Result<LamModule, ParseError>
where
    F: Fn(&str) -> Option<&'a str>,
{
    let mut state = ImportLoaderState::new();
    load_vfs_recursive(entry_path, true, &lookup, &mut state)?;
    resolve_preludes_with_spans(&mut state.merged, &state.kernel_use_spans, extra_preludes)?;
    Ok(state.merged)
}

/// Parses a `.lam` module from an in-memory virtual filesystem map without resolving external preludes.
pub fn parse_module_with_imports_vfs_unresolved<'a, F>(
    entry_path: &str,
    lookup: F,
) -> Result<LamModule, ParseError>
where
    F: Fn(&str) -> Option<&'a str>,
{
    let mut state = ImportLoaderState::new();
    load_vfs_recursive(entry_path, true, &lookup, &mut state)?;
    Ok(state.merged)
}

/// Parses a `.lam` source file containing zero or more `kernel` items.
pub fn parse_programs(src: &str) -> Result<Vec<KernelProgram>, ParseError> {
    let module = parse_module(src)?;
    Ok(module.kernels)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    source_file: Option<String>,
    module_type_aliases: BTreeMap<String, TypeAliasDef>,
}

#[derive(Default)]
struct KernelAttrs {
    doc: Option<String>,
    entry: Option<String>,
    op_doc: Option<String>,
    pdl: Option<PdlPolicy>,
    occupancy: Option<OccupancyContract>,
}

struct ParsedParams {
    args: Vec<KernelArgSpec>,
    scalar_params: Vec<(String, String)>,
    param_order: Vec<bool>,
    raw_order: Vec<bool>,
}

impl Parser {
    const fn new(tokens: Vec<Token>, source_file: Option<String>) -> Self {
        Self {
            tokens,
            pos: 0,
            source_file,
            module_type_aliases: BTreeMap::new(),
        }
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_next(&self) -> &Token {
        &self.tokens[(self.pos + 1).min(self.tokens.len() - 1)]
    }

    fn at_eof(&self) -> bool {
        self.peek().kind == TokenKind::Eof
    }

    fn at(&self, kind: &TokenKind) -> bool {
        &self.peek().kind == kind
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<Span, ParseError> {
        let tok = self.peek();
        if &tok.kind == expected {
            let sp = tok.span;
            self.bump();
            Ok(sp)
        } else {
            Err(ParseError::new(
                tok.span,
                format!(
                    "expected {}, found {}",
                    expected.describe(),
                    tok.kind.describe()
                ),
            ))
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<(String, Span), ParseError> {
        let tok = self.peek().clone();
        if let TokenKind::Ident(s) = tok.kind {
            self.bump();
            Ok((s, tok.span))
        } else {
            Err(ParseError::new(
                tok.span,
                format!("expected {what}, found {}", tok.kind.describe()),
            ))
        }
    }

    fn expect_keyword(&mut self, kw: &str) -> Result<Span, ParseError> {
        let tok = self.peek().clone();
        if let TokenKind::Ident(ref s) = tok.kind
            && s == kw
        {
            self.bump();
            return Ok(tok.span);
        }
        Err(ParseError::new(
            tok.span,
            format!("expected `{kw}`, found {}", tok.kind.describe()),
        ))
    }

    fn expect_string(&mut self, what: &str) -> Result<(String, Span), ParseError> {
        let tok = self.peek().clone();
        if let TokenKind::String(s) = tok.kind {
            self.bump();
            Ok((s, tok.span))
        } else {
            Err(ParseError::new(
                tok.span,
                format!("expected {what}, found {}", tok.kind.describe()),
            ))
        }
    }

    fn expect_u64(&mut self, what: &str) -> Result<(u64, Span), ParseError> {
        let tok = self.peek().clone();
        if let TokenKind::Int(n) = tok.kind {
            self.bump();
            Ok((n, tok.span))
        } else {
            Err(ParseError::new(
                tok.span,
                format!("expected {what}, found {}", tok.kind.describe()),
            ))
        }
    }

    fn expect_u32(&mut self, what: &str) -> Result<u32, ParseError> {
        let (n, span) = self.expect_u64(what)?;
        u32::try_from(n)
            .map_err(|_| ParseError::new(span, format!("{what} value `{n}` overflows u32")))
    }

    fn expect_u8(&mut self, what: &str) -> Result<u8, ParseError> {
        let (n, span) = self.expect_u64(what)?;
        u8::try_from(n)
            .map_err(|_| ParseError::new(span, format!("{what} value `{n}` overflows u8")))
    }

    fn expect_usize(&mut self, what: &str) -> Result<usize, ParseError> {
        let (n, span) = self.expect_u64(what)?;
        usize::try_from(n)
            .map_err(|_| ParseError::new(span, format!("{what} value `{n}` overflows usize")))
    }

    fn expect_bool(&mut self, what: &str) -> Result<bool, ParseError> {
        let (ident, span) = self.expect_ident(what)?;
        match ident.as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            _ => Err(ParseError::new(
                span,
                format!("expected `true` or `false` for {what}, found `{ident}`"),
            )),
        }
    }

    fn expect_f32(&mut self, what: &str) -> Result<f32, ParseError> {
        let neg = if self.at(&TokenKind::Minus) {
            self.bump();
            true
        } else {
            false
        };
        let tok = self.peek().clone();
        let val = match tok.kind {
            TokenKind::Float(f) => {
                self.bump();
                f
            }
            TokenKind::Int(n) => {
                self.bump();
                n as f64
            }
            _ => {
                return Err(ParseError::new(
                    tok.span,
                    format!("expected {what}, found {}", tok.kind.describe()),
                ));
            }
        };
        let signed = if neg { -val } else { val };
        Ok(signed as f32)
    }

    fn expect_encoding(&mut self) -> Result<QuantEncoding, ParseError> {
        let (ident, span) = self.expect_ident("quantization encoding")?;
        if ident == "BlockQuant" && self.at(&TokenKind::Lt) {
            return self.parse_block_quant_encoding(span);
        }
        parse_encoding(&ident, span)
    }

    fn parse_block_quant_encoding(&mut self, span: Span) -> Result<QuantEncoding, ParseError> {
        self.expect(&TokenKind::Lt)?;
        let (fmt_ident, fmt_span) = self.expect_ident("BlockQuant format")?;
        let format = QuantFormat::from_str(&fmt_ident)
            .map_err(|err| ParseError::new(fmt_span, err.to_string()))?;
        let spec = if self.at(&TokenKind::Comma) {
            self.bump();
            let group_size = self.expect_u32("BlockQuant group_size")?;
            if self.at(&TokenKind::Comma) {
                self.bump();
            }
            BlockQuantSpec::from_format_and_group(format, group_size)
                .map_err(|err| ParseError::new(span, err.to_string()))?
        } else {
            format.default_spec()
        };
        self.expect(&TokenKind::Gt)?;
        Ok(spec.to_quant_encoding())
    }

    fn parse_string_list(&mut self, what: &str) -> Result<Vec<String>, ParseError> {
        self.expect(&TokenKind::LBracket)?;
        let mut items = Vec::new();
        while !self.at(&TokenKind::RBracket) {
            let (s, _) = self.expect_string(what)?;
            items.push(s);
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RBracket)?;
        Ok(items)
    }

    fn parse_prelude(&mut self) -> Result<PreludeDef, ParseError> {
        let _kw = self.expect_keyword("prelude")?;
        let (backend, bspan) =
            self.expect_ident("prelude backend (`cuda`, `metal`, `vulkan`, or `cpu`)")?;
        if !matches!(backend.as_str(), "cuda" | "metal" | "vulkan" | "cpu") {
            return Err(ParseError::new(
                bspan,
                format!(
                    "unknown prelude backend `{backend}`; expected `cuda`, `metal`, `vulkan`, or `cpu`"
                ),
            ));
        }
        let (name, _) = self.expect_ident("prelude name")?;
        self.expect(&TokenKind::LBrace)?;
        let (code, _) = self.expect_string("prelude code string")?;
        self.expect(&TokenKind::Semi)?;
        self.expect(&TokenKind::RBrace)?;
        Ok(PreludeDef {
            backend,
            name,
            code,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Top-level kernel parser dispatches all member forms and validates structured vs custom assembly."
    )]
    fn parse_kernel_with_attrs(&mut self, attrs: KernelAttrs) -> Result<KernelProgram, ParseError> {
        let kernel_span = self.expect_keyword("kernel")?;
        let (name, _) = self.expect_ident("kernel name")?;

        let dim_params = if self.at(&TokenKind::Lt) {
            self.parse_dim_params()?
        } else {
            Vec::new()
        };

        let (has_param_list, parsed_params) = if self.at(&TokenKind::LParen) {
            (true, self.parse_param_list()?)
        } else {
            (
                false,
                ParsedParams {
                    args: Vec::new(),
                    scalar_params: Vec::new(),
                    param_order: Vec::new(),
                    raw_order: Vec::new(),
                },
            )
        };
        let args = parsed_params.args;
        let scalar_params = parsed_params.scalar_params;
        let param_order = parsed_params.param_order;
        let raw_order = parsed_params.raw_order;

        self.expect(&TokenKind::LBrace)?;

        let mut op_body: Option<KernelBody> = None;
        let mut tile_program_body: Option<(TileDomain, Vec<TileStmt>)> = None;
        let mut scalar_kernel_body: Option<(ScalarDomain, Vec<ScalarStmt>)> = None;
        let mut contract_body: Option<ContractSpec> = None;
        let mut tiled_gemm_body: Option<TiledGemmSpec> = None;
        let mut scan_body: Option<ScanSpec> = None;
        let mut attention_desc_body: Option<AttentionSpec> = None;
        let mut dflash_desc_body: Option<DflashSpec> = None;
        let mut utility_desc_body: Option<UtilitySpec> = None;
        let mut moe_desc_body: Option<MoeSpec> = None;
        let mut fallback_op: Option<Box<KernelBody>> = None;
        let mut grid_exprs: Option<[DimExpr; 3]> = None;
        let mut smem: Option<usize> = None;
        let mut uses_preludes: Vec<String> = Vec::new();
        let mut schedule_parsed: Option<(TileSchedule, bool, Span)> = None;
        let mut epilogue: Option<Vec<EpilogueOp>> = None;
        let mut tune_space: Option<TuneSpace> = None;
        let mut targets: BTreeMap<String, InlineTarget> = BTreeMap::new();

        let scalar_name_set: std::collections::BTreeSet<String> =
            scalar_params.iter().map(|(_, n)| n.clone()).collect();

        while !self.at(&TokenKind::RBrace) {
            let (kw, kw_span) = self.expect_ident(
                "kernel member (`op`, `tile_program`, `grid`, `smem`, `uses`, `schedule`, `epilogue`, `tune`, or `intrinsic`)",
            )?;
            match kw.as_str() {
                "op" => {
                    if op_body.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `op` declaration in kernel `{name}`"),
                        ));
                    }
                    op_body = Some(self.parse_op_decl()?);
                }
                "tile_program" => {
                    if tile_program_body.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `tile_program` block in kernel `{name}`"),
                        ));
                    }
                    tile_program_body = Some(self.parse_tile_program_block(&scalar_name_set)?);
                }
                "map" => {
                    if scalar_kernel_body.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!(
                                "duplicate scalar kernel block (`map`/`reduce_rows`) in kernel `{name}`"
                            ),
                        ));
                    }
                    scalar_kernel_body = Some(super::scalar_parser::parse_scalar_map_block(
                        &self.tokens,
                        &mut self.pos,
                    )?);
                }
                "reduce_rows" => {
                    if scalar_kernel_body.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!(
                                "duplicate scalar kernel block (`map`/`reduce_rows`) in kernel `{name}`"
                            ),
                        ));
                    }
                    scalar_kernel_body =
                        Some(super::scalar_parser::parse_scalar_reduce_rows_block(
                            &self.tokens,
                            &mut self.pos,
                        )?);
                }
                "contract" => {
                    if contract_body.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `contract` block in kernel `{name}`"),
                        ));
                    }
                    contract_body = Some(self.parse_contract_block(&scalar_name_set)?);
                }
                "tiled_gemm" => {
                    if tiled_gemm_body.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `tiled_gemm` block in kernel `{name}`"),
                        ));
                    }
                    tiled_gemm_body = Some(self.parse_tiled_gemm_block(&scalar_name_set)?);
                }
                "scan" => {
                    if scan_body.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `scan` block in kernel `{name}`"),
                        ));
                    }
                    scan_body = Some(self.parse_scan_block(&scalar_name_set)?);
                }
                "attention_desc" => {
                    if attention_desc_body.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `attention_desc` block in kernel `{name}`"),
                        ));
                    }
                    attention_desc_body = Some(self.parse_attention_desc_block(kw_span)?);
                }
                "dflash_desc" => {
                    if dflash_desc_body.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `dflash_desc` block in kernel `{name}`"),
                        ));
                    }
                    dflash_desc_body = Some(self.parse_dflash_desc_block(kw_span)?);
                }
                "utility_desc" => {
                    if utility_desc_body.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `utility_desc` block in kernel `{name}`"),
                        ));
                    }
                    utility_desc_body = Some(self.parse_utility_desc_block(kw_span)?);
                }
                "moe_desc" => {
                    if moe_desc_body.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `moe_desc` block in kernel `{name}`"),
                        ));
                    }
                    moe_desc_body = Some(self.parse_moe_desc_block(kw_span)?);
                }
                "fallback" => {
                    let (next_kw, next_span) = self.expect_ident("`op` after `fallback`")?;
                    if next_kw != "op" {
                        return Err(ParseError::new(
                            next_span,
                            format!("expected `op` after `fallback`, found `{next_kw}`"),
                        ));
                    }
                    if fallback_op.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `fallback op` declaration in kernel `{name}`"),
                        ));
                    }
                    fallback_op = Some(Box::new(self.parse_op_decl()?));
                }
                "uses" => {
                    loop {
                        let (pname, _) = self.expect_ident("prelude name")?;
                        if !uses_preludes.contains(&pname) {
                            uses_preludes.push(pname);
                        }
                        if self.at(&TokenKind::Comma) {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    self.expect(&TokenKind::Semi)?;
                }
                "grid" => {
                    if grid_exprs.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `grid` declaration in kernel `{name}`"),
                        ));
                    }
                    self.expect(&TokenKind::LParen)?;
                    let gx = self.parse_dim_expr()?;
                    self.expect(&TokenKind::Comma)?;
                    let gy = self.parse_dim_expr()?;
                    self.expect(&TokenKind::Comma)?;
                    let gz = self.parse_dim_expr()?;
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    }
                    self.expect(&TokenKind::RParen)?;
                    self.expect(&TokenKind::Semi)?;
                    grid_exprs = Some([gx, gy, gz]);
                }
                "smem" => {
                    if smem.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `smem` declaration in kernel `{name}`"),
                        ));
                    }
                    let bytes = self.expect_usize("smem bytes")?;
                    self.expect(&TokenKind::Semi)?;
                    smem = Some(bytes);
                }
                "schedule" => {
                    if schedule_parsed.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `schedule` block in kernel `{name}`"),
                        ));
                    }
                    let (sched, has_tile, sched_span) = self.parse_schedule_block(
                        attrs.pdl.unwrap_or_else(PdlPolicy::disabled),
                        attrs.occupancy.unwrap_or_default(),
                    )?;
                    schedule_parsed = Some((sched, has_tile, sched_span));
                }
                "epilogue" => {
                    if epilogue.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `epilogue` block in kernel `{name}`"),
                        ));
                    }
                    epilogue = Some(self.parse_epilogue_block()?);
                }
                "tune" => {
                    if tune_space.is_some() {
                        return Err(ParseError::new(
                            kw_span,
                            format!("duplicate `tune` block in kernel `{name}`"),
                        ));
                    }
                    tune_space = Some(self.parse_tune_block()?);
                }
                "intrinsic" => {
                    let (key, target, key_span) = self.parse_intrinsic_block()?;
                    if targets.insert(key.clone(), target).is_some() {
                        return Err(ParseError::new(
                            key_span,
                            format!("duplicate `intrinsic` target `{key}` in kernel `{name}`"),
                        ));
                    }
                }
                other => {
                    return Err(ParseError::new(
                        kw_span,
                        format!(
                            "unexpected kernel member `{other}`; expected `op`, `tile_program`, `contract`, `grid`, `smem`, `uses`, `schedule`, `epilogue`, `tune`, or `intrinsic`"
                        ),
                    ));
                }
            }
        }
        self.expect(&TokenKind::RBrace)?;

        if let Some(mut spec) = tiled_gemm_body {
            if op_body.is_some()
                || tile_program_body.is_some()
                || contract_body.is_some()
                || scan_body.is_some()
                || !targets.is_empty()
                || !uses_preludes.is_empty()
            {
                return Err(ParseError::new(
                    kernel_span,
                    format!(
                        "kernel `{name}` cannot combine `tiled_gemm` with `op`, `tile_program`, `contract`, `scan`, `uses`, or `intrinsic` blocks"
                    ),
                ));
            }
            let mut extra_params = Vec::with_capacity(raw_order.len());
            let mut ai = 0usize;
            let mut si = 0usize;
            for &is_arg in &raw_order {
                if is_arg {
                    let a = &args[ai];
                    extra_params.push(TileParam::Buffer {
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
                    let enc = c_scalar_to_quant_encoding(ty, kernel_span)?;
                    extra_params.push(TileParam::Scalar {
                        name: pname.clone(),
                        encoding: enc,
                    });
                    si += 1;
                }
            }
            spec.extra_params = extra_params;
            let schedule = if let Some((sched, _, _)) = schedule_parsed {
                sched
            } else {
                let mut s = spec.default_schedule();
                if let Some(pdl) = attrs.pdl {
                    s.pdl = pdl;
                }
                if let Some(occ) = attrs.occupancy {
                    s.occupancy = occ;
                }
                s
            };
            return Ok(KernelProgram {
                name,
                entry_symbol: attrs.entry,
                body: KernelBody::TiledGemmDesc(spec),
                schedule,
                epilogue: epilogue.unwrap_or_default(),
                tune_space,
                description: attrs.doc.unwrap_or_default(),
            });
        }

        if let Some(mut spec) = scan_body {
            if op_body.is_some()
                || tile_program_body.is_some()
                || contract_body.is_some()
                || !targets.is_empty()
                || !uses_preludes.is_empty()
            {
                return Err(ParseError::new(
                    kernel_span,
                    format!(
                        "kernel `{name}` cannot combine `scan` with `op`, `tile_program`, `contract`, `uses`, or `intrinsic` blocks"
                    ),
                ));
            }
            let mut scan_params = Vec::with_capacity(raw_order.len());
            let mut ai = 0usize;
            let mut si = 0usize;
            for &is_arg in &raw_order {
                if is_arg {
                    let a = &args[ai];
                    scan_params.push(TileParam::Buffer {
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
                    let enc = c_scalar_to_quant_encoding(ty, kernel_span)?;
                    scan_params.push(TileParam::Scalar {
                        name: pname.clone(),
                        encoding: enc,
                    });
                    si += 1;
                }
            }
            spec.params = scan_params;
            let schedule = if let Some((sched, _, _)) = schedule_parsed {
                sched
            } else {
                let mut s = spec.default_schedule();
                if let Some(pdl) = attrs.pdl {
                    s.pdl = pdl;
                }
                if let Some(occ) = attrs.occupancy {
                    s.occupancy = occ;
                }
                s
            };
            return Ok(KernelProgram {
                name,
                entry_symbol: attrs.entry,
                body: KernelBody::Scan(spec),
                schedule,
                epilogue: epilogue.unwrap_or_default(),
                tune_space,
                description: attrs.doc.unwrap_or_default(),
            });
        }

        if let Some(mut spec) = attention_desc_body {
            if op_body.is_some()
                || tile_program_body.is_some()
                || contract_body.is_some()
                || tiled_gemm_body.is_some()
                || !targets.is_empty()
                || !uses_preludes.is_empty()
            {
                return Err(ParseError::new(
                    kernel_span,
                    format!(
                        "kernel `{name}` cannot combine `attention_desc` with `op`, `tile_program`, `contract`, `tiled_gemm`, `uses`, or `intrinsic` blocks"
                    ),
                ));
            }
            if !raw_order.is_empty() {
                let mut attn_params = Vec::with_capacity(raw_order.len());
                let mut ai = 0usize;
                let mut si = 0usize;
                for &is_arg in &raw_order {
                    if is_arg {
                        let a = &args[ai];
                        attn_params.push(TileParam::Buffer {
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
                        let enc = c_scalar_to_quant_encoding(ty, kernel_span)?;
                        attn_params.push(TileParam::Scalar {
                            name: pname.clone(),
                            encoding: enc,
                        });
                        si += 1;
                    }
                }
                spec.params = attn_params;
            }
            let schedule = if let Some((sched, _, _)) = schedule_parsed {
                sched
            } else {
                let mut s = spec.default_schedule();
                if let Some(pdl) = attrs.pdl {
                    s.pdl = pdl;
                }
                if let Some(occ) = attrs.occupancy {
                    s.occupancy = occ;
                }
                s
            };
            return Ok(KernelProgram {
                name,
                entry_symbol: attrs.entry,
                body: KernelBody::AttentionDesc(spec),
                schedule,
                epilogue: epilogue.unwrap_or_default(),
                tune_space,
                description: attrs.doc.unwrap_or_default(),
            });
        }

        if let Some(mut spec) = dflash_desc_body {
            if op_body.is_some()
                || tile_program_body.is_some()
                || contract_body.is_some()
                || tiled_gemm_body.is_some()
                || !targets.is_empty()
                || !uses_preludes.is_empty()
            {
                return Err(ParseError::new(
                    kernel_span,
                    format!(
                        "kernel `{name}` cannot combine `dflash_desc` with `op`, `tile_program`, `contract`, `tiled_gemm`, `uses`, or `intrinsic` blocks"
                    ),
                ));
            }
            if !raw_order.is_empty() {
                let mut params_vec = Vec::with_capacity(raw_order.len());
                let mut ai = 0usize;
                let mut si = 0usize;
                for &is_arg in &raw_order {
                    if is_arg {
                        let a = &args[ai];
                        params_vec.push(TileParam::Buffer {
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
                        let enc = c_scalar_to_quant_encoding(ty, kernel_span)?;
                        params_vec.push(TileParam::Scalar {
                            name: pname.clone(),
                            encoding: enc,
                        });
                        si += 1;
                    }
                }
                spec.params = params_vec;
            }
            let schedule = if let Some((sched, _, _)) = schedule_parsed {
                sched
            } else {
                let mut s = spec.default_schedule();
                if let Some(pdl) = attrs.pdl {
                    s.pdl = pdl;
                }
                if let Some(occ) = attrs.occupancy {
                    s.occupancy = occ;
                }
                s
            };
            return Ok(KernelProgram {
                name,
                entry_symbol: attrs.entry,
                body: KernelBody::DflashDesc(spec),
                schedule,
                epilogue: epilogue.unwrap_or_default(),
                tune_space,
                description: attrs.doc.unwrap_or_default(),
            });
        }

        if let Some(mut spec) = utility_desc_body {
            if op_body.is_some()
                || tile_program_body.is_some()
                || contract_body.is_some()
                || tiled_gemm_body.is_some()
                || !targets.is_empty()
                || !uses_preludes.is_empty()
            {
                return Err(ParseError::new(
                    kernel_span,
                    format!(
                        "kernel `{name}` cannot combine `utility_desc` with `op`, `tile_program`, `contract`, `tiled_gemm`, `uses`, or `intrinsic` blocks"
                    ),
                ));
            }
            if !raw_order.is_empty() {
                let mut params_vec = Vec::with_capacity(raw_order.len());
                let mut ai = 0usize;
                let mut si = 0usize;
                for &is_arg in &raw_order {
                    if is_arg {
                        let a = &args[ai];
                        params_vec.push(TileParam::Buffer {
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
                        let enc = c_scalar_to_quant_encoding(ty, kernel_span)?;
                        params_vec.push(TileParam::Scalar {
                            name: pname.clone(),
                            encoding: enc,
                        });
                        si += 1;
                    }
                }
                spec.params = params_vec;
            }
            let schedule = if let Some((sched, _, _)) = schedule_parsed {
                sched
            } else {
                let mut s = spec.default_schedule();
                if let Some(pdl) = attrs.pdl {
                    s.pdl = pdl;
                }
                if let Some(occ) = attrs.occupancy {
                    s.occupancy = occ;
                }
                s
            };
            return Ok(KernelProgram {
                name,
                entry_symbol: attrs.entry,
                body: KernelBody::UtilityDesc(spec),
                schedule,
                epilogue: epilogue.unwrap_or_default(),
                tune_space,
                description: attrs.doc.unwrap_or_default(),
            });
        }

        if let Some(mut spec) = moe_desc_body {
            if op_body.is_some()
                || tile_program_body.is_some()
                || contract_body.is_some()
                || tiled_gemm_body.is_some()
                || !targets.is_empty()
                || !uses_preludes.is_empty()
            {
                return Err(ParseError::new(
                    kernel_span,
                    format!(
                        "kernel `{name}` cannot combine `moe_desc` with `op`, `tile_program`, `contract`, `tiled_gemm`, `uses`, or `intrinsic` blocks"
                    ),
                ));
            }
            if !raw_order.is_empty() {
                let mut params_vec = Vec::with_capacity(raw_order.len());
                let mut ai = 0usize;
                let mut si = 0usize;
                for &is_arg in &raw_order {
                    if is_arg {
                        let a = &args[ai];
                        params_vec.push(TileParam::Buffer {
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
                        let enc = c_scalar_to_quant_encoding(ty, kernel_span)?;
                        params_vec.push(TileParam::Scalar {
                            name: pname.clone(),
                            encoding: enc,
                        });
                        si += 1;
                    }
                }
                spec.params = params_vec;
            }
            let schedule = if let Some((sched, _, _)) = schedule_parsed {
                sched
            } else {
                let mut s = spec.default_schedule();
                if let Some(pdl) = attrs.pdl {
                    s.pdl = pdl;
                }
                if let Some(occ) = attrs.occupancy {
                    s.occupancy = occ;
                }
                s
            };
            return Ok(KernelProgram {
                name,
                entry_symbol: attrs.entry,
                body: KernelBody::MoeDesc(spec),
                schedule,
                epilogue: epilogue.unwrap_or_default(),
                tune_space,
                description: attrs.doc.unwrap_or_default(),
            });
        }

        if let Some(mut spec) = contract_body {
            if op_body.is_some()
                || tile_program_body.is_some()
                || !targets.is_empty()
                || !uses_preludes.is_empty()
            {
                return Err(ParseError::new(
                    kernel_span,
                    format!(
                        "kernel `{name}` cannot combine `contract` with `op`, `tile_program`, `uses`, or `intrinsic` blocks"
                    ),
                ));
            }
            let mut extra_params = Vec::with_capacity(raw_order.len());
            let mut ai = 0usize;
            let mut si = 0usize;
            for &is_arg in &raw_order {
                if is_arg {
                    let a = &args[ai];
                    extra_params.push(TileParam::Buffer {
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
                    let enc = c_scalar_to_quant_encoding(ty, kernel_span)?;
                    extra_params.push(TileParam::Scalar {
                        name: pname.clone(),
                        encoding: enc,
                    });
                    si += 1;
                }
            }
            spec.extra_params = extra_params;
            let schedule = if let Some((sched, _, _)) = schedule_parsed {
                sched
            } else {
                spec.default_schedule(
                    attrs.pdl.unwrap_or_else(PdlPolicy::disabled),
                    attrs.occupancy.unwrap_or_default(),
                )
            };
            return Ok(KernelProgram {
                name,
                entry_symbol: attrs.entry,
                body: KernelBody::Contract(spec),
                schedule,
                epilogue: epilogue.unwrap_or_default(),
                tune_space,
                description: attrs.doc.unwrap_or_default(),
            });
        }

        if let Some((domain, stmts)) = scalar_kernel_body {
            if op_body.is_some()
                || tile_program_body.is_some()
                || !targets.is_empty()
                || !uses_preludes.is_empty()
            {
                return Err(ParseError::new(
                    kernel_span,
                    format!(
                        "kernel `{name}` cannot combine `map`/`reduce_rows` with `op`, `tile_program`, `uses`, or `intrinsic` blocks"
                    ),
                ));
            }
            let mut tile_params = Vec::with_capacity(raw_order.len());
            let mut ai = 0usize;
            let mut si = 0usize;
            for &is_arg in &raw_order {
                if is_arg {
                    let a = &args[ai];
                    tile_params.push(TileParam::Buffer {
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
                    let enc = c_scalar_to_quant_encoding(ty, kernel_span)?;
                    tile_params.push(TileParam::Scalar {
                        name: pname.clone(),
                        encoding: enc,
                    });
                    si += 1;
                }
            }
            let spec = ScalarKernelSpec {
                params: tile_params,
                domain,
                stmts,
            };
            let schedule = if let Some((sched, _, _)) = schedule_parsed {
                sched
            } else {
                spec.default_schedule(
                    attrs.pdl.unwrap_or_else(PdlPolicy::disabled),
                    attrs.occupancy.unwrap_or_default(),
                )
            };
            return Ok(KernelProgram {
                name,
                entry_symbol: attrs.entry,
                body: KernelBody::ScalarKernel(spec),
                schedule,
                epilogue: epilogue.unwrap_or_default(),
                tune_space,
                description: attrs.doc.unwrap_or_default(),
            });
        }

        if let Some((domain, stmts)) = tile_program_body {
            if op_body.is_some() || !targets.is_empty() || !uses_preludes.is_empty() {
                return Err(ParseError::new(
                    kernel_span,
                    format!(
                        "kernel `{name}` cannot combine `tile_program` with `op`, `uses`, or `intrinsic` blocks"
                    ),
                ));
            }
            let mut tile_params = Vec::with_capacity(raw_order.len());
            let mut ai = 0usize;
            let mut si = 0usize;
            for &is_arg in &raw_order {
                if is_arg {
                    let a = &args[ai];
                    tile_params.push(TileParam::Buffer {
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
                    let enc = c_scalar_to_quant_encoding(ty, kernel_span)?;
                    tile_params.push(TileParam::Scalar {
                        name: pname.clone(),
                        encoding: enc,
                    });
                    si += 1;
                }
            }
            let spec = TileProgramSpec {
                params: tile_params,
                domain,
                stmts,
            };
            let schedule = if let Some((sched, _, _)) = schedule_parsed {
                sched
            } else {
                spec.default_schedule(
                    attrs.pdl.unwrap_or_else(PdlPolicy::disabled),
                    attrs.occupancy.unwrap_or_default(),
                )
            };
            return Ok(KernelProgram {
                name,
                entry_symbol: attrs.entry,
                body: KernelBody::TileProgram(spec),
                schedule,
                epilogue: epilogue.unwrap_or_default(),
                tune_space,
                description: attrs.doc.unwrap_or_default(),
            });
        }

        let Some((schedule, has_tile, sched_span)) = schedule_parsed else {
            return Err(ParseError::new(
                kernel_span,
                format!("kernel `{name}` is missing a `schedule {{ ... }}` block"),
            ));
        };

        let has_custom = has_param_list
            || !dim_params.is_empty()
            || grid_exprs.is_some()
            || smem.is_some()
            || !uses_preludes.is_empty()
            || !targets.is_empty()
            || attrs.op_doc.is_some();

        if !has_custom && !has_tile {
            return Err(ParseError::new(
                sched_span,
                "missing required field `tile` in `schedule`",
            ));
        }

        let mut entry_override = attrs.entry;
        let body = match (op_body, has_custom) {
            (Some(body), false) => body,
            (Some(_), true) => {
                return Err(ParseError::new(
                    kernel_span,
                    format!(
                        "kernel `{name}` cannot combine `op ...;` with custom parameters, `grid`, `smem`, or `intrinsic` blocks"
                    ),
                ));
            }
            (None, false) => {
                return Err(ParseError::new(
                    kernel_span,
                    format!(
                        "kernel `{name}` must define either an `op ...;` declaration or `intrinsic` target block(s)"
                    ),
                ));
            }
            (None, true) => {
                if targets.is_empty() {
                    return Err(ParseError::new(
                        kernel_span,
                        format!(
                            "custom kernel `{name}` must define at least one `intrinsic` target block"
                        ),
                    ));
                }
                let mut dim_env = BTreeMap::new();
                for dp in &dim_params {
                    dim_env.insert(dp.name.clone(), dp.default.unwrap_or(1));
                }
                let (grid_expr, grid_sym) = if let Some(exprs) = grid_exprs {
                    let all_const = exprs.iter().all(|e| matches!(e, DimExpr::Const(_)));
                    let mut concrete = [1u32; 3];
                    for (i, expr) in exprs.iter().enumerate() {
                        let val = expr.eval(&dim_env).unwrap_or(1).max(1);
                        concrete[i] = u32::try_from(val).map_err(|_| {
                            ParseError::new(
                                kernel_span,
                                format!("grid dimension {i} value `{val}` overflows u32"),
                            )
                        })?;
                    }
                    let sym = if all_const { None } else { Some(exprs) };
                    (concrete, sym)
                } else {
                    ([1, 1, 1], None)
                };
                KernelBody::Custom(CustomKernelOp {
                    op_name: entry_override.take().unwrap_or_else(|| name.clone()),
                    dim_params,
                    args,
                    scalar_params,
                    param_order,
                    grid_expr,
                    grid_sym,
                    smem_bytes: smem.unwrap_or(0),
                    targets,
                    uses_preludes,
                    preludes: BTreeMap::new(),
                    fallback_op,
                    doc: attrs.op_doc.unwrap_or_default(),
                })
            }
        };

        Ok(KernelProgram {
            name,
            entry_symbol: entry_override,
            body,
            schedule,
            epilogue: epilogue.unwrap_or_default(),
            tune_space,
            description: attrs.doc.unwrap_or_default(),
        })
    }

    fn parse_attrs(&mut self) -> Result<KernelAttrs, ParseError> {
        let mut attrs = KernelAttrs::default();
        while self.at(&TokenKind::Hash) {
            self.bump();
            self.expect(&TokenKind::LBracket)?;
            let (attr_name, attr_span) = self.expect_ident("attribute name")?;
            match attr_name.as_str() {
                "doc" => {
                    if attrs.doc.is_some() {
                        return Err(ParseError::new(
                            attr_span,
                            "duplicate `#[doc(...)]` attribute",
                        ));
                    }
                    self.expect(&TokenKind::LParen)?;
                    let (s, _) = self.expect_string("doc string")?;
                    self.expect(&TokenKind::RParen)?;
                    attrs.doc = Some(s);
                }
                "entry" => {
                    if attrs.entry.is_some() {
                        return Err(ParseError::new(
                            attr_span,
                            "duplicate `#[entry(...)]` attribute",
                        ));
                    }
                    self.expect(&TokenKind::LParen)?;
                    let (s, _) = self.expect_string("entry symbol name")?;
                    self.expect(&TokenKind::RParen)?;
                    attrs.entry = Some(s);
                }
                "op_doc" => {
                    if attrs.op_doc.is_some() {
                        return Err(ParseError::new(
                            attr_span,
                            "duplicate `#[op_doc(...)]` attribute",
                        ));
                    }
                    self.expect(&TokenKind::LParen)?;
                    let (s, _) = self.expect_string("custom op doc string")?;
                    self.expect(&TokenKind::RParen)?;
                    attrs.op_doc = Some(s);
                }
                "pdl" => {
                    if attrs.pdl.is_some() {
                        return Err(ParseError::new(
                            attr_span,
                            "duplicate `#[pdl(...)]` attribute",
                        ));
                    }
                    attrs.pdl = Some(self.parse_pdl_attr()?);
                }
                "occupancy" => {
                    if attrs.occupancy.is_some() {
                        return Err(ParseError::new(
                            attr_span,
                            "duplicate `#[occupancy(...)]` attribute",
                        ));
                    }
                    attrs.occupancy = Some(self.parse_occupancy_attr()?);
                }
                other => {
                    return Err(ParseError::new(
                        attr_span,
                        format!(
                            "unknown attribute `#[{other}]`; expected `doc`, `entry`, `op_doc`, `pdl`, or `occupancy`"
                        ),
                    ));
                }
            }
            self.expect(&TokenKind::RBracket)?;
        }
        Ok(attrs)
    }

    fn parse_pdl_attr(&mut self) -> Result<PdlPolicy, ParseError> {
        let mut policy = PdlPolicy {
            enabled: true,
            wait_after_preload: false,
            trigger: PdlTrigger::None,
        };
        if !self.at(&TokenKind::LParen) {
            return Ok(policy);
        }
        self.bump();
        let mut seen_enabled = false;
        let mut seen_wait = false;
        let mut seen_trigger = false;
        while !self.at(&TokenKind::RParen) {
            let (key, key_span) = self.expect_ident("pdl option")?;
            self.expect(&TokenKind::Eq)?;
            match key.as_str() {
                "enabled" => {
                    if seen_enabled {
                        return Err(ParseError::new(key_span, "duplicate `enabled` in `#[pdl]`"));
                    }
                    seen_enabled = true;
                    policy.enabled = self.expect_bool("pdl enabled")?;
                }
                "wait_after_preload" => {
                    if seen_wait {
                        return Err(ParseError::new(
                            key_span,
                            "duplicate `wait_after_preload` in `#[pdl]`",
                        ));
                    }
                    seen_wait = true;
                    policy.wait_after_preload = self.expect_bool("wait_after_preload")?;
                }
                "trigger" => {
                    if seen_trigger {
                        return Err(ParseError::new(key_span, "duplicate `trigger` in `#[pdl]`"));
                    }
                    seen_trigger = true;
                    policy.trigger = self.parse_pdl_trigger()?;
                }
                other => {
                    return Err(ParseError::new(
                        key_span,
                        format!(
                            "unknown `#[pdl]` option `{other}`; expected `enabled`, `wait_after_preload`, or `trigger`"
                        ),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(policy)
    }

    fn parse_pdl_trigger(&mut self) -> Result<PdlTrigger, ParseError> {
        let (ident, span) = self.expect_ident("pdl trigger")?;
        match ident.as_str() {
            "none" => Ok(PdlTrigger::None),
            "before_epilogue" => Ok(PdlTrigger::BeforeEpilogue),
            "after_store" => Ok(PdlTrigger::AfterStore),
            "early_stage" => {
                self.expect(&TokenKind::LParen)?;
                let stage = self.expect_u8("early_stage index")?;
                self.expect(&TokenKind::RParen)?;
                Ok(PdlTrigger::EarlyStage(stage))
            }
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown pdl trigger `{other}`; expected `none`, `early_stage(N)`, `before_epilogue`, or `after_store`"
                ),
            )),
        }
    }

    fn parse_occupancy_attr(&mut self) -> Result<OccupancyContract, ParseError> {
        let mut contract = OccupancyContract::default();
        self.expect(&TokenKind::LParen)?;
        let mut seen_blocks = false;
        let mut seen_regs = false;
        let mut seen_spills = false;
        let mut seen_smem = false;
        let mut seen_carveout = false;
        while !self.at(&TokenKind::RParen) {
            let (key, key_span) = self.expect_ident("occupancy field")?;
            self.expect(&TokenKind::Eq)?;
            match key.as_str() {
                "min_blocks" => {
                    if seen_blocks {
                        return Err(ParseError::new(
                            key_span,
                            "duplicate `min_blocks` in `#[occupancy]`",
                        ));
                    }
                    seen_blocks = true;
                    contract.min_blocks_per_sm = self.expect_u32("min_blocks")?;
                }
                "max_regs" => {
                    if seen_regs {
                        return Err(ParseError::new(
                            key_span,
                            "duplicate `max_regs` in `#[occupancy]`",
                        ));
                    }
                    seen_regs = true;
                    if let TokenKind::Ident(ref s) = self.peek().kind
                        && s == "none"
                    {
                        self.bump();
                        contract.max_registers = None;
                    } else {
                        contract.max_registers = Some(self.expect_u32("max_regs")?);
                    }
                }
                "max_spills" => {
                    if seen_spills {
                        return Err(ParseError::new(
                            key_span,
                            "duplicate `max_spills` in `#[occupancy]`",
                        ));
                    }
                    seen_spills = true;
                    contract.max_spills = self.expect_u32("max_spills")?;
                }
                "max_smem" => {
                    if seen_smem {
                        return Err(ParseError::new(
                            key_span,
                            "duplicate `max_smem` in `#[occupancy]`",
                        ));
                    }
                    seen_smem = true;
                    contract.max_dynamic_smem = self.expect_usize("max_smem")?;
                }
                "smem_carveout" => {
                    if seen_carveout {
                        return Err(ParseError::new(
                            key_span,
                            "duplicate `smem_carveout` in `#[occupancy]`",
                        ));
                    }
                    seen_carveout = true;
                    if let TokenKind::Ident(ref s) = self.peek().kind
                        && s == "none"
                    {
                        self.bump();
                        contract.smem_carveout = None;
                    } else {
                        contract.smem_carveout = Some(self.expect_u32("smem_carveout")?);
                    }
                }
                other => {
                    return Err(ParseError::new(
                        key_span,
                        format!(
                            "unknown `#[occupancy]` field `{other}`; expected `min_blocks`, `max_regs`, `max_spills`, `max_smem`, or `smem_carveout`"
                        ),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(contract)
    }

    fn parse_param_list(&mut self) -> Result<ParsedParams, ParseError> {
        self.expect(&TokenKind::LParen)?;
        let mut args = Vec::new();
        let mut scalars = Vec::new();
        let mut raw_order = Vec::new();
        while !self.at(&TokenKind::RParen) {
            let (role_kw, role_span) = self.expect_ident(
                "parameter role (`weight`, `act`, `out`, `scratch`, `state`, `meta`, or `param`)",
            )?;
            if role_kw == "param" {
                let (pname, _) = self.expect_ident("scalar parameter name")?;
                self.expect(&TokenKind::Colon)?;
                let pty = self.parse_scalar_type()?;
                scalars.push((pty, pname));
                raw_order.push(false);
            } else {
                let role = parse_arg_role(&role_kw, role_span)?;
                let mut read_only = default_read_only(role);
                let mut layout = MemLayout::RowMajor;
                if self.at(&TokenKind::LParen) {
                    self.bump();
                    while !self.at(&TokenKind::RParen) {
                        let (m, m_span) = self.expect_ident("argument modifier")?;
                        match m.as_str() {
                            "const" => read_only = true,
                            "mut" => read_only = false,
                            "row_major" => layout = MemLayout::RowMajor,
                            "col_major" => layout = MemLayout::ColMajor,
                            "paired_mma" => layout = MemLayout::PairedMma,
                            "paged_kv" => layout = MemLayout::PagedKv,
                            other => {
                                return Err(ParseError::new(
                                    m_span,
                                    format!(
                                        "unknown argument modifier `{other}`; expected `const`, `mut`, `row_major`, `col_major`, `paired_mma`, or `paged_kv`"
                                    ),
                                ));
                            }
                        }
                        if self.at(&TokenKind::Comma) {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RParen)?;
                }
                let (aname, _) = self.expect_ident("argument name")?;
                self.expect(&TokenKind::Colon)?;
                let (encoding, shape) = if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "Tensor")
                {
                    let tt = self.parse_tensor_type()?;
                    (tt.dtype, Some(tt.shape))
                } else {
                    (self.expect_encoding()?, None)
                };
                args.push(KernelArgSpec {
                    name: aname,
                    role,
                    encoding,
                    layout,
                    read_only,
                    shape,
                });
                raw_order.push(true);
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        // Only store `param_order` when pointers and scalars are actually interleaved.
        let saw_scalar_before_ptr = raw_order.windows(2).any(|w| !w[0] && w[1]);
        let param_order = if saw_scalar_before_ptr {
            raw_order.clone()
        } else {
            Vec::new()
        };
        Ok(ParsedParams {
            args,
            scalar_params: scalars,
            param_order,
            raw_order,
        })
    }

    fn parse_scalar_type(&mut self) -> Result<String, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(s) => {
                self.bump();
                Ok(lam_scalar_to_c_type(&s).to_owned())
            }
            TokenKind::String(s) => {
                self.bump();
                Ok(s)
            }
            _ => Err(ParseError::new(
                tok.span,
                format!("expected scalar type, found {}", tok.kind.describe()),
            )),
        }
    }

    fn parse_dim_params(&mut self) -> Result<Vec<DimParam>, ParseError> {
        self.expect(&TokenKind::Lt)?;
        let mut params = Vec::new();
        while !self.at(&TokenKind::Gt) {
            let (name, _) = self.expect_ident("symbolic dimension name")?;
            self.expect(&TokenKind::Colon)?;
            self.expect_keyword("dim")?;
            let default = if self.at(&TokenKind::Eq) {
                self.bump();
                let (v, _) = self.expect_u64("dimension default value")?;
                Some(v)
            } else {
                None
            };
            params.push(DimParam { name, default });
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::Gt)?;
        Ok(params)
    }

    fn parse_dim_expr(&mut self) -> Result<DimExpr, ParseError> {
        let mut lhs = self.parse_dim_term()?;
        loop {
            if self.at(&TokenKind::Plus) {
                self.bump();
                let rhs = self.parse_dim_term()?;
                lhs = DimExpr::Add(Box::new(lhs), Box::new(rhs));
            } else if self.at(&TokenKind::Minus) {
                self.bump();
                let rhs = self.parse_dim_term()?;
                lhs = DimExpr::Sub(Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_dim_term(&mut self) -> Result<DimExpr, ParseError> {
        let mut lhs = self.parse_dim_atom()?;
        loop {
            if self.at(&TokenKind::Star) {
                self.bump();
                let rhs = self.parse_dim_atom()?;
                lhs = DimExpr::Mul(Box::new(lhs), Box::new(rhs));
            } else if self.at(&TokenKind::Slash) {
                self.bump();
                let rhs = self.parse_dim_atom()?;
                lhs = DimExpr::Div(Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_dim_atom(&mut self) -> Result<DimExpr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Int(n) => {
                self.bump();
                Ok(DimExpr::Const(n))
            }
            TokenKind::Ident(s) => {
                self.bump();
                if s == "ceil_div" && self.at(&TokenKind::LParen) {
                    self.bump();
                    let a = self.parse_dim_expr()?;
                    self.expect(&TokenKind::Comma)?;
                    let b = self.parse_dim_expr()?;
                    self.expect(&TokenKind::RParen)?;
                    Ok(DimExpr::CeilDiv(Box::new(a), Box::new(b)))
                } else {
                    Ok(DimExpr::Sym(s))
                }
            }
            TokenKind::LParen => {
                self.bump();
                let inner = self.parse_dim_expr()?;
                self.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            _ => Err(ParseError::new(
                tok.span,
                format!(
                    "expected dimension expression, found {}",
                    tok.kind.describe()
                ),
            )),
        }
    }

    fn parse_tensor_type(&mut self) -> Result<TensorType, ParseError> {
        self.expect_keyword("Tensor")?;
        self.expect(&TokenKind::Lt)?;
        self.expect(&TokenKind::LBracket)?;
        let mut shape = Vec::new();
        while !self.at(&TokenKind::RBracket) {
            shape.push(self.parse_dim_expr()?);
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RBracket)?;
        self.expect(&TokenKind::Comma)?;
        let dtype = self.expect_encoding()?;
        self.expect(&TokenKind::Gt)?;
        Ok(TensorType::new(shape, dtype))
    }

    fn parse_graph_type_ref(&mut self) -> Result<GraphTypeRef, ParseError> {
        if matches!(&self.peek().kind, TokenKind::Ident(kw) if kw == "Tensor") {
            return Ok(GraphTypeRef::Tensor(self.parse_tensor_type()?));
        }
        let (name, _) = self.expect_ident("tensor type or type alias")?;
        let mut args = Vec::new();
        if self.at(&TokenKind::Lt) {
            self.bump();
            while !self.at(&TokenKind::Gt) {
                args.push(self.parse_dim_expr()?);
                if self.at(&TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::Gt)?;
        }
        Ok(GraphTypeRef::Alias { name, args })
    }

    fn parse_type_alias(
        &mut self,
        scope_aliases: &BTreeMap<String, TypeAliasDef>,
    ) -> Result<TypeAliasDef, ParseError> {
        let _kw = self.expect_keyword("type")?;
        let (name, name_span) = self.expect_ident("type alias name")?;
        if name == "Tensor" || is_arg_role_keyword(&name) {
            return Err(ParseError::new(
                name_span,
                format!("cannot name a `type` alias `{name}` (reserved keyword)"),
            ));
        }
        let mut params = Vec::new();
        if self.at(&TokenKind::Lt) {
            self.bump();
            let mut seen_params = BTreeSet::new();
            while !self.at(&TokenKind::Gt) {
                let (p, pspan) = self.expect_ident("type alias dimension parameter")?;
                if !seen_params.insert(p.clone()) {
                    return Err(ParseError::new(
                        pspan,
                        format!("duplicate type alias parameter `{p}` in `type {name}`"),
                    ));
                }
                params.push(p);
                if self.at(&TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::Gt)?;
        }
        self.expect(&TokenKind::Eq)?;
        let role = if matches!(&self.peek().kind, TokenKind::Ident(kw) if is_arg_role_keyword(kw)) {
            let (rkw, rspan) = self.expect_ident("type alias role")?;
            Some(parse_arg_role(&rkw, rspan)?)
        } else {
            None
        };
        let target_span = self.peek().span;
        let target = self.parse_graph_type_ref()?;
        self.expect(&TokenKind::Semi)?;

        // Eagerly validate alias RHS resolution (arity, existence, role consistency, cycles).
        if matches!(target, GraphTypeRef::Alias { .. }) {
            let mut visiting = vec![name.clone()];
            let _ = resolve_graph_type_ref_inner(
                &target,
                role,
                scope_aliases,
                target_span,
                &mut visiting,
            )?;
        }

        Ok(TypeAliasDef {
            name,
            params,
            role,
            target,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses a complete typed SSA dataflow `graph` definition with type aliases, inputs, outputs, let statements, and return."
    )]
    fn parse_graph_with_attrs(&mut self, attrs: KernelAttrs) -> Result<GraphDef, ParseError> {
        let graph_span = self.expect_keyword("graph")?;
        if attrs.pdl.is_some()
            || attrs.occupancy.is_some()
            || attrs.entry.is_some()
            || attrs.op_doc.is_some()
        {
            return Err(ParseError::new(
                graph_span,
                "`graph` items only accept `#[doc(...)]` attributes",
            ));
        }
        let (name, _) = self.expect_ident("graph name")?;
        let dim_params = if self.at(&TokenKind::Lt) {
            self.parse_dim_params()?
        } else {
            Vec::new()
        };

        self.expect(&TokenKind::LParen)?;
        let mut inputs = Vec::new();
        while !self.at(&TokenKind::RParen) {
            let (pname, _) = self.expect_ident("graph parameter name")?;
            self.expect(&TokenKind::Colon)?;
            let explicit_role = if matches!(
                &self.peek().kind,
                TokenKind::Ident(kw) if is_arg_role_keyword(kw)
            ) {
                let (rkw, rspan) = self.expect_ident("graph parameter role")?;
                Some(parse_arg_role(&rkw, rspan)?)
            } else {
                None
            };
            let type_span = self.peek().span;
            let type_ref = self.parse_graph_type_ref()?;
            let (resolved_role, ty, role_from_alias) = resolve_graph_type_ref(
                &type_ref,
                explicit_role,
                &self.module_type_aliases,
                type_span,
            )?;
            let type_alias = match type_ref {
                GraphTypeRef::Tensor(_) => None,
                other @ GraphTypeRef::Alias { .. } => Some(other),
            };
            inputs.push(GraphParam {
                name: pname,
                role: resolved_role.unwrap_or(ArgRole::ActivationIn),
                ty,
                type_alias,
                role_from_alias,
            });
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;

        self.expect(&TokenKind::Arrow)?;
        let mut outputs = Vec::new();
        let mut output_type_refs = Vec::new();
        let mut parse_output = |parser: &mut Self| -> Result<(), ParseError> {
            let type_span = parser.peek().span;
            let type_ref = parser.parse_graph_type_ref()?;
            let (resolved_role, ty, _) =
                resolve_graph_type_ref(&type_ref, None, &parser.module_type_aliases, type_span)?;
            if let Some(r) = resolved_role {
                return Err(ParseError::new(
                    type_span,
                    format!(
                        "graph return type cannot carry parameter role `{}`",
                        arg_role_keyword(r)
                    ),
                ));
            }
            outputs.push(ty);
            output_type_refs.push(match type_ref {
                GraphTypeRef::Tensor(_) => None,
                other @ GraphTypeRef::Alias { .. } => Some(other),
            });
            Ok(())
        };
        if self.at(&TokenKind::LParen) {
            self.bump();
            while !self.at(&TokenKind::RParen) {
                parse_output(self)?;
                if self.at(&TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::RParen)?;
        } else {
            parse_output(self)?;
        }
        if output_type_refs.iter().all(Option::is_none) {
            output_type_refs.clear();
        }

        self.expect(&TokenKind::LBrace)?;
        let mut graph_aliases = self.module_type_aliases.clone();
        let mut local_aliases: Vec<TypeAliasDef> = Vec::new();
        let mut local_alias_names: BTreeSet<String> = BTreeSet::new();
        let mut stmts = Vec::new();
        let mut return_values: Option<Vec<String>> = None;
        while !self.at(&TokenKind::RBrace) {
            let tok = self.peek().clone();
            match &tok.kind {
                TokenKind::Ident(kw) if kw == "type" => {
                    if return_values.is_some() {
                        return Err(ParseError::new(
                            tok.span,
                            "unreachable `type` alias after `return`",
                        ));
                    }
                    let alias = self.parse_type_alias(&graph_aliases)?;
                    if !local_alias_names.insert(alias.name.clone()) {
                        return Err(ParseError::new(
                            tok.span,
                            format!(
                                "duplicate local `type` alias `{}` in graph `{name}`",
                                alias.name
                            ),
                        ));
                    }
                    graph_aliases.insert(alias.name.clone(), alias.clone());
                    local_aliases.push(alias);
                }
                TokenKind::Ident(kw) if kw == "let" => {
                    self.bump();
                    if return_values.is_some() {
                        return Err(ParseError::new(
                            tok.span,
                            "unreachable `let` statement after `return`",
                        ));
                    }
                    let mut bindings = Vec::new();
                    let mut binding_type_refs = Vec::new();
                    let mut parse_binding = |parser: &mut Self| -> Result<(), ParseError> {
                        let (bname, _) = parser.expect_ident("binding name")?;
                        let (ty, tref) = if parser.at(&TokenKind::Colon) {
                            parser.bump();
                            let tspan = parser.peek().span;
                            let tr = parser.parse_graph_type_ref()?;
                            let (resolved_role, tt, _) =
                                resolve_graph_type_ref(&tr, None, &graph_aliases, tspan)?;
                            if let Some(r) = resolved_role {
                                return Err(ParseError::new(
                                    tspan,
                                    format!(
                                        "`let` binding `{bname}` type annotation cannot carry parameter role `{}`",
                                        arg_role_keyword(r)
                                    ),
                                ));
                            }
                            let alias_ref = match tr {
                                GraphTypeRef::Tensor(_) => None,
                                other @ GraphTypeRef::Alias { .. } => Some(other),
                            };
                            (Some(tt), alias_ref)
                        } else {
                            (None, None)
                        };
                        bindings.push((bname, ty));
                        binding_type_refs.push(tref);
                        Ok(())
                    };
                    if self.at(&TokenKind::LParen) {
                        self.bump();
                        while !self.at(&TokenKind::RParen) {
                            parse_binding(self)?;
                            if self.at(&TokenKind::Comma) {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                        self.expect(&TokenKind::RParen)?;
                    } else {
                        parse_binding(self)?;
                    }
                    if binding_type_refs.iter().all(Option::is_none) {
                        binding_type_refs.clear();
                    }
                    self.expect(&TokenKind::Eq)?;

                    let (op, args, op_attrs, bin_sugar) =
                        if matches!(&self.peek().kind, TokenKind::Ident(_))
                            && matches!(self.peek_next().kind, TokenKind::Plus | TokenKind::Star)
                        {
                            let (lhs, _) = self.expect_ident("left tensor operand")?;
                            let (sugar, op_name) = if self.at(&TokenKind::Plus) {
                                self.bump();
                                (GraphBinSugar::Add, "add")
                            } else {
                                self.bump();
                                (GraphBinSugar::Mul, "mul")
                            };
                            let (rhs, _) = self.expect_ident("right tensor operand")?;
                            self.expect(&TokenKind::Semi)?;
                            (
                                op_name.to_owned(),
                                vec![lhs, rhs],
                                BTreeMap::new(),
                                Some(sugar),
                            )
                        } else {
                            let (op, _) = self.expect_ident("operator or kernel name")?;
                            self.expect(&TokenKind::LParen)?;
                            let mut args = Vec::new();
                            let mut op_attrs = BTreeMap::new();
                            while !self.at(&TokenKind::RParen) {
                                if matches!(&self.peek().kind, TokenKind::Ident(_))
                                    && self.peek_next().kind == TokenKind::Eq
                                {
                                    let (ak, ak_span) = self.expect_ident("attribute key")?;
                                    self.expect(&TokenKind::Eq)?;
                                    let av = self.parse_graph_attr_value()?;
                                    if op_attrs.insert(ak.clone(), av).is_some() {
                                        return Err(ParseError::new(
                                            ak_span,
                                            format!("duplicate attribute `{ak}` in call to `{op}`"),
                                        ));
                                    }
                                } else {
                                    let (arg_name, _) =
                                        self.expect_ident("tensor argument name")?;
                                    args.push(arg_name);
                                }
                                if self.at(&TokenKind::Comma) {
                                    self.bump();
                                } else {
                                    break;
                                }
                            }
                            self.expect(&TokenKind::RParen)?;
                            self.expect(&TokenKind::Semi)?;
                            (op, args, op_attrs, None)
                        };

                    stmts.push(GraphStmt {
                        bindings,
                        binding_type_refs,
                        op,
                        args,
                        attrs: op_attrs,
                        bin_sugar,
                    });
                }
                TokenKind::Ident(kw) if kw == "return" => {
                    self.bump();
                    if return_values.is_some() {
                        return Err(ParseError::new(
                            tok.span,
                            format!("duplicate `return` statement in graph `{name}`"),
                        ));
                    }
                    let mut vals = Vec::new();
                    if self.at(&TokenKind::LParen) {
                        self.bump();
                        while !self.at(&TokenKind::RParen) {
                            let (v, _) = self.expect_ident("return value name")?;
                            vals.push(v);
                            if self.at(&TokenKind::Comma) {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                        self.expect(&TokenKind::RParen)?;
                    } else {
                        let (v, _) = self.expect_ident("return value name")?;
                        vals.push(v);
                    }
                    self.expect(&TokenKind::Semi)?;
                    return_values = Some(vals);
                }
                _ => {
                    return Err(ParseError::new(
                        tok.span,
                        format!(
                            "unexpected graph statement {}; expected `type`, `let`, or `return`",
                            tok.kind.describe()
                        ),
                    ));
                }
            }
        }
        self.expect(&TokenKind::RBrace)?;

        let return_values = return_values.ok_or_else(|| {
            ParseError::new(
                graph_span,
                format!("graph `{name}` is missing a `return ...;` statement"),
            )
        })?;

        Ok(GraphDef {
            name,
            doc: attrs.doc.unwrap_or_default(),
            dim_params,
            inputs,
            outputs,
            output_type_refs,
            type_aliases: local_aliases,
            stmts,
            return_values,
        })
    }

    fn parse_rewrite_with_attrs(&mut self, attrs: KernelAttrs) -> Result<RewriteDef, ParseError> {
        let rw_span = self.expect_keyword("rewrite")?;
        if attrs.pdl.is_some()
            || attrs.occupancy.is_some()
            || attrs.entry.is_some()
            || attrs.op_doc.is_some()
        {
            return Err(ParseError::new(
                rw_span,
                "`rewrite` items only accept `#[doc(...)]` attributes",
            ));
        }
        let (name, _) = self.expect_ident("rewrite name")?;
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        while !self.at(&TokenKind::RParen) {
            let (pname, _) = self.expect_ident("rewrite parameter name")?;
            self.expect(&TokenKind::Colon)?;
            let ty = self.parse_rewrite_param_type()?;
            params.push(RewriteParam { name: pname, ty });
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;

        self.expect(&TokenKind::LBrace)?;
        let lhs = self.parse_pattern_expr()?;
        self.expect(&TokenKind::FatArrow)?;
        let rhs = self.parse_pattern_expr()?;
        let guard = if matches!(&self.peek().kind, TokenKind::Ident(kw) if kw == "where") {
            self.bump();
            Some(self.parse_rewrite_guard()?)
        } else {
            None
        };
        self.expect(&TokenKind::Semi)?;
        self.expect(&TokenKind::RBrace)?;

        let max_abs_tol = guard
            .as_ref()
            .and_then(RewriteGuard::min_max_abs_err)
            .unwrap_or(1e-5);

        Ok(RewriteDef {
            name,
            doc: attrs.doc.unwrap_or_default(),
            params,
            lhs,
            rhs,
            guard,
            max_abs_tol,
        })
    }

    fn parse_rewrite_param_type(&mut self) -> Result<RewriteParamType, ParseError> {
        let tok = self.peek().clone();
        match &tok.kind {
            TokenKind::Ident(kw) if kw == "Tensor" => {
                let ty = self.parse_tensor_type()?;
                Ok(RewriteParamType::Tensor {
                    role: ArgRole::ActivationIn,
                    ty,
                })
            }
            TokenKind::Ident(kw) if kw == "bool" => {
                self.bump();
                Ok(RewriteParamType::Bool)
            }
            TokenKind::Ident(kw) if parse_encoding(kw, tok.span).is_ok() => {
                let enc = parse_encoding(kw, tok.span)?;
                self.bump();
                Ok(RewriteParamType::Scalar(enc))
            }
            TokenKind::Ident(_) => {
                let (rkw, rspan) = self.expect_ident("rewrite parameter role or type")?;
                let role = parse_arg_role(&rkw, rspan)?;
                let ty = self.parse_tensor_type()?;
                Ok(RewriteParamType::Tensor { role, ty })
            }
            _ => Err(ParseError::new(
                tok.span,
                format!(
                    "expected `Tensor`, role + `Tensor`, scalar dtype, or `bool`, found {}",
                    tok.kind.describe()
                ),
            )),
        }
    }

    fn parse_pattern_expr(&mut self) -> Result<PatternExpr, ParseError> {
        let (ident, _) = self.expect_ident("pattern expression identifier")?;
        if !self.at(&TokenKind::LParen) {
            return Ok(PatternExpr::Var(ident));
        }
        self.bump();
        let mut args = Vec::new();
        let mut attrs = BTreeMap::new();
        while !self.at(&TokenKind::RParen) {
            if matches!(&self.peek().kind, TokenKind::Ident(_))
                && self.peek_next().kind == TokenKind::Eq
            {
                let (ak, ak_span) = self.expect_ident("pattern attribute key")?;
                self.expect(&TokenKind::Eq)?;
                let av = self.parse_graph_attr_value()?;
                if attrs.insert(ak.clone(), av).is_some() {
                    return Err(ParseError::new(
                        ak_span,
                        format!("duplicate attribute `{ak}` in pattern `{ident}`"),
                    ));
                }
            } else {
                args.push(self.parse_pattern_expr()?);
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(PatternExpr::Call {
            op: ident,
            args,
            attrs,
        })
    }

    fn parse_rewrite_guard(&mut self) -> Result<RewriteGuard, ParseError> {
        self.parse_rewrite_guard_or()
    }

    fn parse_rewrite_guard_or(&mut self) -> Result<RewriteGuard, ParseError> {
        let mut lhs = self.parse_rewrite_guard_and()?;
        while self.at(&TokenKind::OrOr) {
            self.bump();
            let rhs = self.parse_rewrite_guard_and()?;
            lhs = RewriteGuard::Or(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_rewrite_guard_and(&mut self) -> Result<RewriteGuard, ParseError> {
        let mut lhs = self.parse_rewrite_guard_atom()?;
        while self.at(&TokenKind::AndAnd) {
            self.bump();
            let rhs = self.parse_rewrite_guard_atom()?;
            lhs = RewriteGuard::And(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses all atomic rewrite guard predicates (max_abs_err, dtype, rank, parenthesized)."
    )]
    fn parse_rewrite_guard_atom(&mut self) -> Result<RewriteGuard, ParseError> {
        if self.at(&TokenKind::LParen) {
            self.bump();
            let inner = self.parse_rewrite_guard()?;
            self.expect(&TokenKind::RParen)?;
            return Ok(inner);
        }
        let (kw, span) = self.expect_ident("rewrite guard predicate")?;
        match kw.as_str() {
            "max_abs_err" => {
                self.expect(&TokenKind::Le)?;
                let tok = self.peek().clone();
                let tol = match tok.kind {
                    TokenKind::Float(f) => {
                        self.bump();
                        f
                    }
                    TokenKind::Int(n) => {
                        self.bump();
                        n as f64
                    }
                    _ => {
                        return Err(ParseError::new(
                            tok.span,
                            format!(
                                "expected numeric tolerance after `max_abs_err <=`, found {}",
                                tok.kind.describe()
                            ),
                        ));
                    }
                };
                Ok(RewriteGuard::MaxAbsErrLe(tol))
            }
            "dtype" => {
                self.expect(&TokenKind::LParen)?;
                let (var, _) = self.expect_ident("tensor variable name")?;
                self.expect(&TokenKind::RParen)?;
                let eq = if self.at(&TokenKind::EqEq) {
                    self.bump();
                    true
                } else if self.at(&TokenKind::BangEq) {
                    self.bump();
                    false
                } else {
                    return Err(ParseError::new(
                        self.peek().span,
                        format!(
                            "expected `==` or `!=` after `dtype({var})`, found {}",
                            self.peek().kind.describe()
                        ),
                    ));
                };
                let (enc_name, enc_span) = self.expect_ident("dtype encoding")?;
                let dtype = parse_encoding(&enc_name, enc_span)?;
                Ok(RewriteGuard::DtypeCmp { var, eq, dtype })
            }
            "rank" => {
                self.expect(&TokenKind::LParen)?;
                let (var, _) = self.expect_ident("tensor variable name")?;
                self.expect(&TokenKind::RParen)?;
                let op = match self.peek().kind {
                    TokenKind::EqEq => {
                        self.bump();
                        RewriteCmpOp::Eq
                    }
                    TokenKind::BangEq => {
                        self.bump();
                        RewriteCmpOp::Ne
                    }
                    TokenKind::Lt => {
                        self.bump();
                        RewriteCmpOp::Lt
                    }
                    TokenKind::Le => {
                        self.bump();
                        RewriteCmpOp::Le
                    }
                    TokenKind::Gt => {
                        self.bump();
                        RewriteCmpOp::Gt
                    }
                    TokenKind::Ge => {
                        self.bump();
                        RewriteCmpOp::Ge
                    }
                    _ => {
                        return Err(ParseError::new(
                            self.peek().span,
                            format!(
                                "expected comparison operator after `rank({var})`, found {}",
                                self.peek().kind.describe()
                            ),
                        ));
                    }
                };
                let rank = self.expect_usize("rank")?;
                Ok(RewriteGuard::RankCmp { var, op, rank })
            }
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown rewrite guard predicate `{other}`; expected `max_abs_err`, `dtype(...)`, or `rank(...)`"
                ),
            )),
        }
    }

    fn parse_graph_attr_value(&mut self) -> Result<GraphAttrValue, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::String(s) => {
                self.bump();
                Ok(GraphAttrValue::Str(s))
            }
            TokenKind::Float(f) => {
                self.bump();
                Ok(GraphAttrValue::Float(f))
            }
            TokenKind::Minus => {
                let f = self.expect_f32("negative float attribute")?;
                Ok(GraphAttrValue::Float(f64::from(f)))
            }
            TokenKind::Ident(ref s) if s == "true" || s == "false" => {
                let b = s == "true";
                self.bump();
                Ok(GraphAttrValue::Bool(b))
            }
            TokenKind::Ident(ref s)
                if s == "BlockQuant" && self.peek_next().kind == TokenKind::Lt =>
            {
                self.bump();
                let enc = self.parse_block_quant_encoding(tok.span)?;
                Ok(GraphAttrValue::Encoding(enc))
            }
            TokenKind::Ident(ref s) if parse_encoding(s, tok.span).is_ok() => {
                let enc = parse_encoding(s, tok.span)?;
                self.bump();
                Ok(GraphAttrValue::Encoding(enc))
            }
            _ => {
                let d = self.parse_dim_expr()?;
                Ok(GraphAttrValue::Dim(d))
            }
        }
    }

    fn parse_op_decl(&mut self) -> Result<KernelBody, ParseError> {
        let (kind, kind_span) = self.expect_ident("op kind")?;
        self.expect(&TokenKind::LParen)?;
        let body = match kind.as_str() {
            "quant_gemv" => self.parse_op_quant_gemv(kind_span)?,
            "tiled_gemm" => self.parse_op_tiled_gemm(kind_span)?,
            "rms_norm" => self.parse_op_rms_norm(kind_span)?,
            "swiglu_fused" => self.parse_op_swiglu_fused(kind_span)?,
            "moe_combine" => self.parse_op_moe_combine(kind_span)?,
            "attention_decode" => self.parse_op_attention_decode(kind_span)?,
            "attention_split_reduce" => self.parse_op_attention_split_reduce(kind_span)?,
            "attention_prefill" => self.parse_op_attention_prefill(kind_span)?,
            "mla_decode" => self.parse_op_mla_decode(kind_span)?,
            "recurrent_gdn_step" => self.parse_op_recurrent_gdn_step(kind_span)?,
            "causal_conv1d_step" => self.parse_op_causal_conv1d_step(kind_span)?,
            "recurrent_ssm_step" => self.parse_op_recurrent_ssm_step(kind_span)?,
            "rope_qknorm_kv_write" => self.parse_op_rope_qknorm_kv_write(kind_span)?,
            "cross_entropy_loss" => self.parse_op_cross_entropy_loss(kind_span)?,
            "rms_norm_bwd" => self.parse_op_rms_norm_bwd(kind_span)?,
            "silu_mul_bwd" => self.parse_op_silu_mul_bwd(kind_span)?,
            "rope_bwd" => self.parse_op_rope_bwd(kind_span)?,
            "attention_bwd" => self.parse_op_attention_bwd(kind_span)?,
            "adamw_step" => self.parse_op_adamw_step(kind_span)?,
            "quantize_mxfp8" => self.parse_op_quantize_mxfp8(kind_span)?,
            "hyper_connections" => self.parse_op_hyper_connections(kind_span)?,
            "ple_gather_add" => self.parse_op_ple_gather_add(kind_span)?,
            "h256_quant_b256f" => self.parse_op_h256_quant_b256f(kind_span)?,
            "hint4xl_gemm" => self.parse_op_hint4xl_gemm(kind_span)?,
            "hint4xl_moe" => self.parse_op_hint4xl_moe(kind_span)?,
            "moe_router" => self.parse_op_moe_router(kind_span)?,
            "argmax_partials" => self.parse_op_argmax_partials(kind_span)?,
            other => {
                return Err(ParseError::new(
                    kind_span,
                    format!(
                        "unknown op kind `{other}`; expected `quant_gemv`, `tiled_gemm`, `rms_norm`, `swiglu_fused`, `moe_combine`, `attention_decode`, `attention_split_reduce`, `attention_prefill`, `mla_decode`, `recurrent_gdn_step`, `causal_conv1d_step`, `recurrent_ssm_step`, `rope_qknorm_kv_write`, `hyper_connections`, `ple_gather_add`, `h256_quant_b256f`, `hint4xl_gemm`, or `hint4xl_moe`"
                    ),
                ));
            }
        };
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Semi)?;
        Ok(body)
    }

    fn parse_optional_usize(&mut self, what: &str) -> Result<Option<usize>, ParseError> {
        if let TokenKind::Ident(ref s) = self.peek().kind
            && s == "none"
        {
            self.bump();
            return Ok(None);
        }
        self.expect_usize(what).map(Some)
    }

    fn parse_optional_f32(&mut self, what: &str) -> Result<Option<f32>, ParseError> {
        if let TokenKind::Ident(ref s) = self.peek().kind
            && s == "none"
        {
            self.bump();
            return Ok(None);
        }
        self.expect_f32(what).map(Some)
    }

    fn parse_op_quant_gemv(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut m = None;
        let mut k = None;
        let mut weight = None;
        let mut act = None;
        let mut out = None;
        let mut grouped_experts = None;
        let mut seen_grouped = false;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("quant_gemv field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "m" => set_once(&mut m, self.expect_usize("m")?, "m", fspan)?,
                "k" => set_once(&mut k, self.expect_usize("k")?, "k", fspan)?,
                "weight" => set_once(&mut weight, self.expect_encoding()?, "weight", fspan)?,
                "act" => set_once(&mut act, self.expect_encoding()?, "act", fspan)?,
                "out" => set_once(&mut out, self.expect_encoding()?, "out", fspan)?,
                "grouped_experts" => {
                    if seen_grouped {
                        return Err(ParseError::new(fspan, "duplicate field `grouped_experts`"));
                    }
                    seen_grouped = true;
                    grouped_experts = self.parse_optional_usize("grouped_experts")?;
                }
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `quant_gemv` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }

        Ok(KernelBody::QuantGemv {
            m: require_field(m, "m", "quant_gemv", op_span)?,
            k: require_field(k, "k", "quant_gemv", op_span)?,
            weight_enc: require_field(weight, "weight", "quant_gemv", op_span)?,
            act_enc: require_field(act, "act", "quant_gemv", op_span)?,
            out_enc: require_field(out, "out", "quant_gemv", op_span)?,
            grouped_experts,
        })
    }

    fn parse_op_tiled_gemm(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut m = None;
        let mut n = None;
        let mut k = None;
        let mut weight = None;
        let mut act = None;
        let mut out = None;

        let mut trans_a = None;
        let mut trans_b = None;
        let mut accumulate = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("tiled_gemm field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "m" => set_once(&mut m, self.expect_usize("m")?, "m", fspan)?,
                "n" => set_once(&mut n, self.expect_usize("n")?, "n", fspan)?,
                "k" => set_once(&mut k, self.expect_usize("k")?, "k", fspan)?,
                "weight" => set_once(&mut weight, self.expect_encoding()?, "weight", fspan)?,
                "act" => set_once(&mut act, self.expect_encoding()?, "act", fspan)?,
                "out" => set_once(&mut out, self.expect_encoding()?, "out", fspan)?,
                "trans_a" => {
                    set_once(&mut trans_a, self.expect_bool("trans_a")?, "trans_a", fspan)?;
                }
                "trans_b" => {
                    set_once(&mut trans_b, self.expect_bool("trans_b")?, "trans_b", fspan)?;
                }
                "accumulate" => set_once(
                    &mut accumulate,
                    self.expect_bool("accumulate")?,
                    "accumulate",
                    fspan,
                )?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `tiled_gemm` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }

        Ok(KernelBody::TiledGemm {
            m: require_field(m, "m", "tiled_gemm", op_span)?,
            n: require_field(n, "n", "tiled_gemm", op_span)?,
            k: require_field(k, "k", "tiled_gemm", op_span)?,
            weight_enc: require_field(weight, "weight", "tiled_gemm", op_span)?,
            act_enc: require_field(act, "act", "tiled_gemm", op_span)?,
            out_enc: require_field(out, "out", "tiled_gemm", op_span)?,
            trans_a: trans_a.unwrap_or(false),
            trans_b: trans_b.unwrap_or(true),
            accumulate: accumulate.unwrap_or(false),
        })
    }

    fn parse_op_rms_norm(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut hidden = None;
        let mut eps = None;
        let mut one_plus_weight = None;
        let mut residual_add = None;
        let mut act = None;
        let mut grouped = None;
        let mut round_normed_bf16 = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("rms_norm field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "hidden" => set_once(&mut hidden, self.expect_usize("hidden")?, "hidden", fspan)?,
                "eps" => set_once(&mut eps, self.expect_f32("eps")?, "eps", fspan)?,
                "one_plus_weight" => set_once(
                    &mut one_plus_weight,
                    self.expect_bool("one_plus_weight")?,
                    "one_plus_weight",
                    fspan,
                )?,
                "residual_add" => set_once(
                    &mut residual_add,
                    self.expect_bool("residual_add")?,
                    "residual_add",
                    fspan,
                )?,
                "act" => set_once(&mut act, self.expect_encoding()?, "act", fspan)?,
                "grouped" => {
                    set_once(&mut grouped, self.expect_bool("grouped")?, "grouped", fspan)?;
                }
                "round_normed_bf16" => {
                    set_once(
                        &mut round_normed_bf16,
                        self.expect_bool("round_normed_bf16")?,
                        "round_normed_bf16",
                        fspan,
                    )?;
                }
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `rms_norm` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }

        Ok(KernelBody::RmsNorm {
            hidden: require_field(hidden, "hidden", "rms_norm", op_span)?,
            eps: eps.unwrap_or(1e-6),
            one_plus_weight: one_plus_weight.unwrap_or(false),
            residual_add: residual_add.unwrap_or(false),
            act_enc: act,
            grouped: grouped.unwrap_or(false),
            round_normed_bf16: round_normed_bf16.unwrap_or(false),
        })
    }

    fn parse_op_swiglu_fused(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut hidden = None;
        let mut intermediate = None;
        let mut weight = None;
        let mut act = None;
        let mut out = None;
        let mut grouped_experts = None;
        let mut seen_grouped = false;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("swiglu_fused field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "hidden" => set_once(&mut hidden, self.expect_usize("hidden")?, "hidden", fspan)?,
                "intermediate" => set_once(
                    &mut intermediate,
                    self.expect_usize("intermediate")?,
                    "intermediate",
                    fspan,
                )?,
                "weight" => set_once(&mut weight, self.expect_encoding()?, "weight", fspan)?,
                "act" => set_once(&mut act, self.expect_encoding()?, "act", fspan)?,
                "out" => set_once(&mut out, self.expect_encoding()?, "out", fspan)?,
                "grouped_experts" => {
                    if seen_grouped {
                        return Err(ParseError::new(fspan, "duplicate field `grouped_experts`"));
                    }
                    seen_grouped = true;
                    grouped_experts = self.parse_optional_usize("grouped_experts")?;
                }
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `swiglu_fused` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }

        Ok(KernelBody::SwiGluFused {
            hidden: require_field(hidden, "hidden", "swiglu_fused", op_span)?,
            intermediate: require_field(intermediate, "intermediate", "swiglu_fused", op_span)?,
            weight_enc: require_field(weight, "weight", "swiglu_fused", op_span)?,
            act_enc: require_field(act, "act", "swiglu_fused", op_span)?,
            out_enc: require_field(out, "out", "swiglu_fused", op_span)?,
            grouped_experts,
        })
    }

    fn parse_op_moe_combine(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut hidden = None;
        let mut top_k = None;
        let mut weight = None;
        let mut shared_gate = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("moe_combine field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "hidden" => set_once(&mut hidden, self.expect_usize("hidden")?, "hidden", fspan)?,
                "top_k" => set_once(&mut top_k, self.expect_usize("top_k")?, "top_k", fspan)?,
                "weight" => set_once(&mut weight, self.expect_encoding()?, "weight", fspan)?,
                "shared_gate" => set_once(
                    &mut shared_gate,
                    self.expect_bool("shared_gate")?,
                    "shared_gate",
                    fspan,
                )?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `moe_combine` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }

        Ok(KernelBody::MoeCombine {
            hidden: require_field(hidden, "hidden", "moe_combine", op_span)?,
            top_k: require_field(top_k, "top_k", "moe_combine", op_span)?,
            weight_enc: require_field(weight, "weight", "moe_combine", op_span)?,
            shared_gate: shared_gate.unwrap_or(false),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses all attention_decode fields including optional SWA, sinks, softcap, GQA sharing, output gate, and paged KV."
    )]
    fn parse_op_attention_decode(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut head_dim = None;
        let mut q_heads = None;
        let mut kv_heads = None;
        let mut kv = None;
        let mut split_kv = None;
        let mut sliding_window = None;
        let mut seen_sliding_window = false;
        let mut sink_tokens = None;
        let mut logit_softcap = None;
        let mut seen_softcap = false;
        let mut gqa_group_shared = None;
        let mut output_gate = None;
        let mut paged_block_size = None;
        let mut seen_paged = false;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("attention_decode field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "head_dim" => {
                    set_once(
                        &mut head_dim,
                        self.expect_usize("head_dim")?,
                        "head_dim",
                        fspan,
                    )?;
                }
                "q_heads" => {
                    set_once(
                        &mut q_heads,
                        self.expect_usize("q_heads")?,
                        "q_heads",
                        fspan,
                    )?;
                }
                "kv_heads" => {
                    set_once(
                        &mut kv_heads,
                        self.expect_usize("kv_heads")?,
                        "kv_heads",
                        fspan,
                    )?;
                }
                "kv" => set_once(&mut kv, self.expect_encoding()?, "kv", fspan)?,
                "split_kv" => {
                    set_once(
                        &mut split_kv,
                        self.expect_usize("split_kv")?,
                        "split_kv",
                        fspan,
                    )?;
                }
                "sliding_window" => {
                    if seen_sliding_window {
                        return Err(ParseError::new(fspan, "duplicate field `sliding_window`"));
                    }
                    seen_sliding_window = true;
                    sliding_window = match self.parse_optional_usize("sliding_window")? {
                        Some(0) | None => None,
                        Some(w) => Some(w),
                    };
                }
                "sink_tokens" => {
                    set_once(
                        &mut sink_tokens,
                        self.expect_usize("sink_tokens")?,
                        "sink_tokens",
                        fspan,
                    )?;
                }
                "logit_softcap" => {
                    if seen_softcap {
                        return Err(ParseError::new(fspan, "duplicate field `logit_softcap`"));
                    }
                    seen_softcap = true;
                    logit_softcap = self.parse_optional_f32("logit_softcap")?;
                }
                "gqa_group_shared" => {
                    set_once(
                        &mut gqa_group_shared,
                        self.expect_bool("gqa_group_shared")?,
                        "gqa_group_shared",
                        fspan,
                    )?;
                }
                "output_gate" => {
                    set_once(
                        &mut output_gate,
                        self.expect_bool("output_gate")?,
                        "output_gate",
                        fspan,
                    )?;
                }
                "paged_block_size" => {
                    if seen_paged {
                        return Err(ParseError::new(fspan, "duplicate field `paged_block_size`"));
                    }
                    seen_paged = true;
                    paged_block_size = self.parse_optional_usize("paged_block_size")?;
                }
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `attention_decode` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }

        Ok(KernelBody::AttentionDecode {
            head_dim: require_field(head_dim, "head_dim", "attention_decode", op_span)?,
            num_q_heads: require_field(q_heads, "q_heads", "attention_decode", op_span)?,
            num_kv_heads: require_field(kv_heads, "kv_heads", "attention_decode", op_span)?,
            kv_enc: require_field(kv, "kv", "attention_decode", op_span)?,
            split_kv: split_kv.unwrap_or(1),
            sliding_window,
            sink_tokens: sink_tokens.unwrap_or(0),
            logit_softcap,
            gqa_group_shared: gqa_group_shared.unwrap_or(false),
            output_gate: output_gate.unwrap_or(false),
            paged_block_size,
        })
    }

    fn parse_op_attention_split_reduce(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut head_dim = None;
        let mut q_heads = None;
        let mut split_kv = None;
        let mut out = None;
        let mut output_gate = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("attention_split_reduce field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "head_dim" => set_once(
                    &mut head_dim,
                    self.expect_usize("head_dim")?,
                    "head_dim",
                    fspan,
                )?,
                "q_heads" => set_once(
                    &mut q_heads,
                    self.expect_usize("q_heads")?,
                    "q_heads",
                    fspan,
                )?,
                "split_kv" => set_once(
                    &mut split_kv,
                    self.expect_usize("split_kv")?,
                    "split_kv",
                    fspan,
                )?,
                "out" => set_once(&mut out, self.expect_encoding()?, "out", fspan)?,
                "output_gate" => set_once(
                    &mut output_gate,
                    self.expect_bool("output_gate")?,
                    "output_gate",
                    fspan,
                )?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `attention_split_reduce` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }

        Ok(KernelBody::AttentionSplitReduce {
            head_dim: require_field(head_dim, "head_dim", "attention_split_reduce", op_span)?,
            num_q_heads: require_field(q_heads, "q_heads", "attention_split_reduce", op_span)?,
            split_kv: require_field(split_kv, "split_kv", "attention_split_reduce", op_span)?,
            out_enc: require_field(out, "out", "attention_split_reduce", op_span)?,
            output_gate: output_gate.unwrap_or(false),
        })
    }

    fn parse_op_attention_prefill(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut head_dim = None;
        let mut q_heads = None;
        let mut kv_heads = None;
        let mut sliding_window = None;
        let mut seen_sliding_window = false;
        let mut logit_softcap = None;
        let mut seen_softcap = false;
        let mut causal = None;
        let mut save_lse = None;
        let mut varlen = None;
        let mut out_enc = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("attention_prefill field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "head_dim" => set_once(
                    &mut head_dim,
                    self.expect_usize("head_dim")?,
                    "head_dim",
                    fspan,
                )?,
                "q_heads" => set_once(
                    &mut q_heads,
                    self.expect_usize("q_heads")?,
                    "q_heads",
                    fspan,
                )?,
                "kv_heads" => set_once(
                    &mut kv_heads,
                    self.expect_usize("kv_heads")?,
                    "kv_heads",
                    fspan,
                )?,
                "sliding_window" => {
                    if seen_sliding_window {
                        return Err(ParseError::new(fspan, "duplicate field `sliding_window`"));
                    }
                    seen_sliding_window = true;
                    sliding_window = match self.parse_optional_usize("sliding_window")? {
                        Some(0) | None => None,
                        Some(w) => Some(w),
                    };
                }
                "logit_softcap" => {
                    if seen_softcap {
                        return Err(ParseError::new(fspan, "duplicate field `logit_softcap`"));
                    }
                    seen_softcap = true;
                    logit_softcap = self.parse_optional_f32("logit_softcap")?;
                }
                "causal" => set_once(&mut causal, self.expect_bool("causal")?, "causal", fspan)?,
                "save_lse" => set_once(
                    &mut save_lse,
                    self.expect_bool("save_lse")?,
                    "save_lse",
                    fspan,
                )?,
                "varlen" => set_once(&mut varlen, self.expect_bool("varlen")?, "varlen", fspan)?,
                "out" | "out_enc" => {
                    set_once(&mut out_enc, self.expect_encoding()?, "out", fspan)?;
                }
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `attention_prefill` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }

        Ok(KernelBody::AttentionPrefill {
            head_dim: require_field(head_dim, "head_dim", "attention_prefill", op_span)?,
            num_q_heads: require_field(q_heads, "q_heads", "attention_prefill", op_span)?,
            num_kv_heads: require_field(kv_heads, "kv_heads", "attention_prefill", op_span)?,
            sliding_window,
            logit_softcap,
            causal: causal.unwrap_or(true),
            save_lse: save_lse.unwrap_or(false),
            varlen: varlen.unwrap_or(false),
            out_enc,
        })
    }

    fn parse_op_mla_decode(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut kv_lora_rank = None;
        let mut qk_rope_head_dim = None;
        let mut v_head_dim = None;
        let mut q_heads = None;
        let mut kv = None;
        let mut split_kv = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("mla_decode field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "kv_lora_rank" => set_once(
                    &mut kv_lora_rank,
                    self.expect_usize("kv_lora_rank")?,
                    "kv_lora_rank",
                    fspan,
                )?,
                "qk_rope_head_dim" => set_once(
                    &mut qk_rope_head_dim,
                    self.expect_usize("qk_rope_head_dim")?,
                    "qk_rope_head_dim",
                    fspan,
                )?,
                "v_head_dim" => set_once(
                    &mut v_head_dim,
                    self.expect_usize("v_head_dim")?,
                    "v_head_dim",
                    fspan,
                )?,
                "q_heads" => set_once(
                    &mut q_heads,
                    self.expect_usize("q_heads")?,
                    "q_heads",
                    fspan,
                )?,
                "kv" => set_once(&mut kv, self.expect_encoding()?, "kv", fspan)?,
                "split_kv" => set_once(
                    &mut split_kv,
                    self.expect_usize("split_kv")?,
                    "split_kv",
                    fspan,
                )?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `mla_decode` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }

        Ok(KernelBody::MlaDecode {
            kv_lora_rank: require_field(kv_lora_rank, "kv_lora_rank", "mla_decode", op_span)?,
            qk_rope_head_dim: require_field(
                qk_rope_head_dim,
                "qk_rope_head_dim",
                "mla_decode",
                op_span,
            )?,
            v_head_dim: require_field(v_head_dim, "v_head_dim", "mla_decode", op_span)?,
            num_q_heads: require_field(q_heads, "q_heads", "mla_decode", op_span)?,
            kv_enc: require_field(kv, "kv", "mla_decode", op_span)?,
            split_kv: split_kv.unwrap_or(1),
        })
    }

    fn parse_op_recurrent_gdn_step(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut head_dim = None;
        let mut heads = None;
        let mut state = None;
        let mut num_k_heads = None;
        let mut l2_norm_qk = None;
        let mut gated_rmsnorm = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("recurrent_gdn_step field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "head_dim" => {
                    set_once(
                        &mut head_dim,
                        self.expect_usize("head_dim")?,
                        "head_dim",
                        fspan,
                    )?;
                }
                "heads" => set_once(&mut heads, self.expect_usize("heads")?, "heads", fspan)?,
                "state" => set_once(&mut state, self.expect_encoding()?, "state", fspan)?,
                "k_heads" | "num_k_heads" => set_once(
                    &mut num_k_heads,
                    self.expect_usize("k_heads")?,
                    "k_heads",
                    fspan,
                )?,
                "l2_norm_qk" => set_once(
                    &mut l2_norm_qk,
                    self.expect_bool("l2_norm_qk")?,
                    "l2_norm_qk",
                    fspan,
                )?,
                "gated_rmsnorm" => set_once(
                    &mut gated_rmsnorm,
                    self.expect_bool("gated_rmsnorm")?,
                    "gated_rmsnorm",
                    fspan,
                )?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `recurrent_gdn_step` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }

        Ok(KernelBody::RecurrentGdnStep {
            head_dim: require_field(head_dim, "head_dim", "recurrent_gdn_step", op_span)?,
            num_heads: require_field(heads, "heads", "recurrent_gdn_step", op_span)?,
            state_enc: require_field(state, "state", "recurrent_gdn_step", op_span)?,
            num_k_heads: num_k_heads.unwrap_or(0),
            l2_norm_qk: l2_norm_qk.unwrap_or(false),
            gated_rmsnorm: gated_rmsnorm.unwrap_or(false),
        })
    }

    fn parse_op_causal_conv1d_step(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut channels = None;
        let mut kernel_size = None;
        let mut silu = None;
        let mut act = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("causal_conv1d_step field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "channels" => set_once(
                    &mut channels,
                    self.expect_usize("channels")?,
                    "channels",
                    fspan,
                )?,
                "kernel_size" => set_once(
                    &mut kernel_size,
                    self.expect_usize("kernel_size")?,
                    "kernel_size",
                    fspan,
                )?,
                "silu" => set_once(&mut silu, self.expect_bool("silu")?, "silu", fspan)?,
                "act" => set_once(&mut act, self.expect_encoding()?, "act", fspan)?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `causal_conv1d_step` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }

        Ok(KernelBody::CausalConv1dStep {
            channels: require_field(channels, "channels", "causal_conv1d_step", op_span)?,
            kernel_size: require_field(kernel_size, "kernel_size", "causal_conv1d_step", op_span)?,
            silu: silu.unwrap_or(false),
            act_enc: require_field(act, "act", "causal_conv1d_step", op_span)?,
        })
    }

    fn parse_op_recurrent_ssm_step(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut heads = None;
        let mut head_dim = None;
        let mut d_state = None;
        let mut state = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("recurrent_ssm_step field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "heads" | "num_heads" => {
                    set_once(&mut heads, self.expect_usize("heads")?, "heads", fspan)?;
                }
                "head_dim" => set_once(
                    &mut head_dim,
                    self.expect_usize("head_dim")?,
                    "head_dim",
                    fspan,
                )?,
                "d_state" => set_once(
                    &mut d_state,
                    self.expect_usize("d_state")?,
                    "d_state",
                    fspan,
                )?,
                "state" => set_once(&mut state, self.expect_encoding()?, "state", fspan)?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `recurrent_ssm_step` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }

        Ok(KernelBody::RecurrentSsmStep {
            num_heads: require_field(heads, "heads", "recurrent_ssm_step", op_span)?,
            head_dim: require_field(head_dim, "head_dim", "recurrent_ssm_step", op_span)?,
            d_state: require_field(d_state, "d_state", "recurrent_ssm_step", op_span)?,
            state_enc: require_field(state, "state", "recurrent_ssm_step", op_span)?,
        })
    }

    fn parse_op_rope_qknorm_kv_write(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut head_dim = None;
        let mut q_heads = None;
        let mut kv_heads = None;
        let mut rot_dim = None;
        let mut rope_theta = None;
        let mut one_plus_weight = None;
        let mut qk_norm = None;
        let mut kv = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("rope_qknorm_kv_write field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "head_dim" => set_once(
                    &mut head_dim,
                    self.expect_usize("head_dim")?,
                    "head_dim",
                    fspan,
                )?,
                "q_heads" => set_once(
                    &mut q_heads,
                    self.expect_usize("q_heads")?,
                    "q_heads",
                    fspan,
                )?,
                "kv_heads" => set_once(
                    &mut kv_heads,
                    self.expect_usize("kv_heads")?,
                    "kv_heads",
                    fspan,
                )?,
                "rot_dim" => set_once(
                    &mut rot_dim,
                    self.expect_usize("rot_dim")?,
                    "rot_dim",
                    fspan,
                )?,
                "rope_theta" => set_once(
                    &mut rope_theta,
                    self.expect_f32("rope_theta")?,
                    "rope_theta",
                    fspan,
                )?,
                "one_plus_weight" => set_once(
                    &mut one_plus_weight,
                    self.expect_bool("one_plus_weight")?,
                    "one_plus_weight",
                    fspan,
                )?,
                "qk_norm" => {
                    set_once(&mut qk_norm, self.expect_bool("qk_norm")?, "qk_norm", fspan)?;
                }
                "kv" => set_once(&mut kv, self.expect_encoding()?, "kv", fspan)?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `rope_qknorm_kv_write` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }

        Ok(KernelBody::RopeQkNormKvWrite {
            head_dim: require_field(head_dim, "head_dim", "rope_qknorm_kv_write", op_span)?,
            num_q_heads: require_field(q_heads, "q_heads", "rope_qknorm_kv_write", op_span)?,
            num_kv_heads: require_field(kv_heads, "kv_heads", "rope_qknorm_kv_write", op_span)?,
            rot_dim: require_field(rot_dim, "rot_dim", "rope_qknorm_kv_write", op_span)?,
            rope_theta: rope_theta.unwrap_or(1_000_000.0),
            one_plus_weight: one_plus_weight.unwrap_or(false),
            qk_norm: qk_norm.unwrap_or(false),
            kv_enc: require_field(kv, "kv", "rope_qknorm_kv_write", op_span)?,
        })
    }

    fn parse_op_cross_entropy_loss(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut vocab_size = None;
        let mut act = None;
        let mut backward = None;
        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("cross_entropy_loss field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "vocab_size" => set_once(
                    &mut vocab_size,
                    self.expect_usize("vocab_size")?,
                    "vocab_size",
                    fspan,
                )?,
                "act" => set_once(&mut act, self.expect_encoding()?, "act", fspan)?,
                "backward" => set_once(
                    &mut backward,
                    self.expect_bool("backward")?,
                    "backward",
                    fspan,
                )?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `cross_entropy_loss` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(KernelBody::CrossEntropyLoss {
            vocab_size: require_field(vocab_size, "vocab_size", "cross_entropy_loss", op_span)?,
            act_enc: act.unwrap_or(QuantEncoding::F32),
            backward: backward.unwrap_or(false),
        })
    }

    fn parse_op_rms_norm_bwd(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut hidden = None;
        let mut eps = None;
        let mut one_plus_weight = None;
        let mut act = None;
        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("rms_norm_bwd field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "hidden" => set_once(&mut hidden, self.expect_usize("hidden")?, "hidden", fspan)?,
                "eps" => set_once(&mut eps, self.expect_f32("eps")?, "eps", fspan)?,
                "one_plus_weight" => set_once(
                    &mut one_plus_weight,
                    self.expect_bool("one_plus_weight")?,
                    "one_plus_weight",
                    fspan,
                )?,
                "act" => set_once(&mut act, self.expect_encoding()?, "act", fspan)?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `rms_norm_bwd` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(KernelBody::RmsNormBwd {
            hidden: require_field(hidden, "hidden", "rms_norm_bwd", op_span)?,
            eps: eps.unwrap_or(1e-6),
            one_plus_weight: one_plus_weight.unwrap_or(false),
            act_enc: act.unwrap_or(QuantEncoding::F32),
        })
    }

    fn parse_op_silu_mul_bwd(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut hidden = None;
        let mut act = None;
        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("silu_mul_bwd field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "hidden" => set_once(&mut hidden, self.expect_usize("hidden")?, "hidden", fspan)?,
                "act" => set_once(&mut act, self.expect_encoding()?, "act", fspan)?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `silu_mul_bwd` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(KernelBody::SiluMulBwd {
            hidden: require_field(hidden, "hidden", "silu_mul_bwd", op_span)?,
            act_enc: act.unwrap_or(QuantEncoding::F32),
        })
    }

    fn parse_op_rope_bwd(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut head_dim = None;
        let mut q_heads = None;
        let mut kv_heads = None;
        let mut rot_dim = None;
        let mut rope_theta = None;
        let mut act = None;
        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("rope_bwd field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "head_dim" => set_once(
                    &mut head_dim,
                    self.expect_usize("head_dim")?,
                    "head_dim",
                    fspan,
                )?,
                "q_heads" => set_once(
                    &mut q_heads,
                    self.expect_usize("q_heads")?,
                    "q_heads",
                    fspan,
                )?,
                "kv_heads" => set_once(
                    &mut kv_heads,
                    self.expect_usize("kv_heads")?,
                    "kv_heads",
                    fspan,
                )?,
                "rot_dim" => set_once(
                    &mut rot_dim,
                    self.expect_usize("rot_dim")?,
                    "rot_dim",
                    fspan,
                )?,
                "rope_theta" => set_once(
                    &mut rope_theta,
                    self.expect_f32("rope_theta")?,
                    "rope_theta",
                    fspan,
                )?,
                "act" => set_once(&mut act, self.expect_encoding()?, "act", fspan)?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `rope_bwd` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        let hd = require_field(head_dim, "head_dim", "rope_bwd", op_span)?;
        Ok(KernelBody::RopeBwd {
            head_dim: hd,
            num_q_heads: require_field(q_heads, "q_heads", "rope_bwd", op_span)?,
            num_kv_heads: require_field(kv_heads, "kv_heads", "rope_bwd", op_span)?,
            rot_dim: rot_dim.unwrap_or(hd),
            rope_theta: rope_theta.unwrap_or(1_000_000.0),
            act_enc: act.unwrap_or(QuantEncoding::F32),
        })
    }

    fn parse_op_attention_bwd(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut head_dim = None;
        let mut q_heads = None;
        let mut kv_heads = None;
        let mut causal = None;
        let mut sliding_window = None;
        let mut act = None;
        let mut use_lse = None;
        let mut varlen = None;
        let mut out_enc = None;
        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("attention_bwd field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "head_dim" => set_once(
                    &mut head_dim,
                    self.expect_usize("head_dim")?,
                    "head_dim",
                    fspan,
                )?,
                "q_heads" => set_once(
                    &mut q_heads,
                    self.expect_usize("q_heads")?,
                    "q_heads",
                    fspan,
                )?,
                "kv_heads" => set_once(
                    &mut kv_heads,
                    self.expect_usize("kv_heads")?,
                    "kv_heads",
                    fspan,
                )?,
                "causal" => set_once(&mut causal, self.expect_bool("causal")?, "causal", fspan)?,
                "sliding_window" => set_once(
                    &mut sliding_window,
                    self.expect_usize("sliding_window")?,
                    "sliding_window",
                    fspan,
                )?,
                "act" => set_once(&mut act, self.expect_encoding()?, "act", fspan)?,
                "use_lse" => {
                    set_once(&mut use_lse, self.expect_bool("use_lse")?, "use_lse", fspan)?;
                }
                "varlen" => set_once(&mut varlen, self.expect_bool("varlen")?, "varlen", fspan)?,
                "out" | "out_enc" => {
                    set_once(&mut out_enc, self.expect_encoding()?, "out", fspan)?;
                }
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `attention_bwd` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(KernelBody::AttentionBwd {
            head_dim: require_field(head_dim, "head_dim", "attention_bwd", op_span)?,
            num_q_heads: require_field(q_heads, "q_heads", "attention_bwd", op_span)?,
            num_kv_heads: require_field(kv_heads, "kv_heads", "attention_bwd", op_span)?,
            causal: causal.unwrap_or(true),
            sliding_window,
            act_enc: act.unwrap_or(QuantEncoding::F32),
            use_lse: use_lse.unwrap_or(false),
            varlen: varlen.unwrap_or(false),
            out_enc,
        })
    }

    fn parse_op_adamw_step(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut num_elems = None;
        let mut lr = None;
        let mut beta1 = None;
        let mut beta2 = None;
        let mut eps = None;
        let mut weight_decay = None;
        let mut param = None;
        let mut state = None;
        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("adamw_step field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "num_elems" => set_once(
                    &mut num_elems,
                    self.expect_usize("num_elems")?,
                    "num_elems",
                    fspan,
                )?,
                "lr" => set_once(&mut lr, self.expect_f32("lr")?, "lr", fspan)?,
                "beta1" => set_once(&mut beta1, self.expect_f32("beta1")?, "beta1", fspan)?,
                "beta2" => set_once(&mut beta2, self.expect_f32("beta2")?, "beta2", fspan)?,
                "eps" => set_once(&mut eps, self.expect_f32("eps")?, "eps", fspan)?,
                "weight_decay" => set_once(
                    &mut weight_decay,
                    self.expect_f32("weight_decay")?,
                    "weight_decay",
                    fspan,
                )?,
                "param" => set_once(&mut param, self.expect_encoding()?, "param", fspan)?,
                "state" => set_once(&mut state, self.expect_encoding()?, "state", fspan)?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `adamw_step` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(KernelBody::AdamWStep {
            num_elems: require_field(num_elems, "num_elems", "adamw_step", op_span)?,
            lr: lr.unwrap_or(1e-4),
            beta1: beta1.unwrap_or(0.9),
            beta2: beta2.unwrap_or(0.999),
            eps: eps.unwrap_or(1e-8),
            weight_decay: weight_decay.unwrap_or(0.01),
            param_enc: param.unwrap_or(QuantEncoding::F32),
            state_enc: state.unwrap_or(QuantEncoding::F32),
        })
    }

    fn parse_op_quantize_mxfp8(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut cols = None;
        let mut act = None;
        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("quantize_mxfp8 field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "cols" => set_once(&mut cols, self.expect_usize("cols")?, "cols", fspan)?,
                "act" => set_once(&mut act, self.expect_encoding()?, "act", fspan)?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `quantize_mxfp8` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(KernelBody::QuantizeMxfp8 {
            cols: require_field(cols, "cols", "quantize_mxfp8", op_span)?,
            act_enc: act.unwrap_or(QuantEncoding::Bf16),
        })
    }

    fn parse_op_hyper_connections(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut hidden = None;
        let mut streams = None;
        let mut is_down = None;
        let mut eps = None;
        let mut act = None;
        let mut inject_mode = None;
        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("hyper_connections field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "hidden" => set_once(&mut hidden, self.expect_usize("hidden")?, "hidden", fspan)?,
                "streams" => {
                    set_once(
                        &mut streams,
                        self.expect_usize("streams")?,
                        "streams",
                        fspan,
                    )?;
                }
                "is_down" => {
                    set_once(&mut is_down, self.expect_bool("is_down")?, "is_down", fspan)?;
                }
                "direction" => {
                    let (dir, dspan) = self.expect_ident("direction (`up` or `down`)")?;
                    let down = match dir.as_str() {
                        "up" => false,
                        "down" => true,
                        other => {
                            return Err(ParseError::new(
                                dspan,
                                format!("unknown `direction` `{other}`; expected `up` or `down`"),
                            ));
                        }
                    };
                    set_once(&mut is_down, down, "direction", fspan)?;
                }
                "eps" => set_once(&mut eps, self.expect_f32("eps")?, "eps", fspan)?,
                "act" => set_once(&mut act, self.expect_encoding()?, "act", fspan)?,
                "mode" => {
                    let (m, mspan) =
                        self.expect_ident("mode (`mix`, `inject`, or `inject_rms_norm`)")?;
                    let mode = match m.as_str() {
                        "mix" | "none" => crate::dsl::HcInjectMode::None,
                        "inject" => crate::dsl::HcInjectMode::Inject,
                        "inject_rms_norm" | "inject_rms_norm_1p" => {
                            crate::dsl::HcInjectMode::InjectRmsNorm1p
                        }
                        other => {
                            return Err(ParseError::new(
                                mspan,
                                format!(
                                    "unknown `mode` `{other}`; expected `mix`, `inject`, or `inject_rms_norm`"
                                ),
                            ));
                        }
                    };
                    set_once(&mut inject_mode, mode, "mode", fspan)?;
                }
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `hyper_connections` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(KernelBody::HyperConnectionsMix {
            hidden: require_field(hidden, "hidden", "hyper_connections", op_span)?,
            streams: streams.unwrap_or(4),
            is_down: is_down.unwrap_or(false),
            eps: eps.unwrap_or(1e-6),
            act_enc: act.unwrap_or(QuantEncoding::Bf16),
            inject_mode: inject_mode.unwrap_or_default(),
        })
    }

    fn parse_op_ple_gather_add(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut hidden = None;
        let mut act = None;
        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("ple_gather_add field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "hidden" => set_once(&mut hidden, self.expect_usize("hidden")?, "hidden", fspan)?,
                "act" => set_once(&mut act, self.expect_encoding()?, "act", fspan)?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `ple_gather_add` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(KernelBody::PleGatherAdd {
            hidden: require_field(hidden, "hidden", "ple_gather_add", op_span)?,
            act_enc: act.unwrap_or(QuantEncoding::Bf16),
        })
    }

    fn parse_op_moe_router(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut num_experts = None;
        let mut top_k = None;
        let mut sigmoid_bias = None;
        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("moe_router field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "num_experts" => set_once(
                    &mut num_experts,
                    self.expect_usize("num_experts")?,
                    "num_experts",
                    fspan,
                )?,
                "top_k" => set_once(&mut top_k, self.expect_usize("top_k")?, "top_k", fspan)?,
                "sigmoid_bias" => set_once(
                    &mut sigmoid_bias,
                    self.expect_bool("sigmoid_bias")?,
                    "sigmoid_bias",
                    fspan,
                )?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `moe_router` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(KernelBody::MoeRouter {
            num_experts: require_field(num_experts, "num_experts", "moe_router", op_span)?,
            top_k: require_field(top_k, "top_k", "moe_router", op_span)?,
            sigmoid_bias: sigmoid_bias.unwrap_or(false),
        })
    }

    fn parse_op_argmax_partials(&mut self, _op_span: Span) -> Result<KernelBody, ParseError> {
        let mut block_threads = None;
        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("argmax_partials field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "block_threads" | "threads" => set_once(
                    &mut block_threads,
                    self.expect_usize("block_threads")?,
                    "block_threads",
                    fspan,
                )?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `argmax_partials` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(KernelBody::ArgmaxPartials {
            block_threads: block_threads.unwrap_or(256),
        })
    }

    fn parse_op_h256_quant_b256f(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut cols = None;
        let mut act = None;
        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("h256_quant_b256f field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "cols" => set_once(&mut cols, self.expect_usize("cols")?, "cols", fspan)?,
                "act" => set_once(&mut act, self.expect_encoding()?, "act", fspan)?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `h256_quant_b256f` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(KernelBody::H256QuantB256f {
            cols: require_field(cols, "cols", "h256_quant_b256f", op_span)?,
            act_enc: act.unwrap_or(QuantEncoding::Bf16),
        })
    }

    fn parse_op_hint4xl_gemm(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut m = None;
        let mut n = None;
        let mut k = None;
        let mut per_row = None;
        let mut out = None;
        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("hint4xl_gemm field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "m" => set_once(&mut m, self.expect_usize("m")?, "m", fspan)?,
                "n" => set_once(&mut n, self.expect_usize("n")?, "n", fspan)?,
                "k" => set_once(&mut k, self.expect_usize("k")?, "k", fspan)?,
                "per_row" => {
                    set_once(&mut per_row, self.expect_bool("per_row")?, "per_row", fspan)?;
                }
                "out" => set_once(&mut out, self.expect_encoding()?, "out", fspan)?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `hint4xl_gemm` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(KernelBody::Hint4XlGemm {
            m: require_field(m, "m", "hint4xl_gemm", op_span)?,
            n: require_field(n, "n", "hint4xl_gemm", op_span)?,
            k: require_field(k, "k", "hint4xl_gemm", op_span)?,
            per_row: per_row.unwrap_or(false),
            out_enc: out.unwrap_or(QuantEncoding::Bf16),
        })
    }

    fn parse_op_hint4xl_moe(&mut self, op_span: Span) -> Result<KernelBody, ParseError> {
        let mut hidden = None;
        let mut intermediate = None;
        let mut top_k = None;
        let mut is_down = None;
        let mut out = None;
        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("hint4xl_moe field")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "hidden" => set_once(&mut hidden, self.expect_usize("hidden")?, "hidden", fspan)?,
                "intermediate" => set_once(
                    &mut intermediate,
                    self.expect_usize("intermediate")?,
                    "intermediate",
                    fspan,
                )?,
                "top_k" => set_once(&mut top_k, self.expect_usize("top_k")?, "top_k", fspan)?,
                "is_down" => {
                    set_once(&mut is_down, self.expect_bool("is_down")?, "is_down", fspan)?;
                }
                "stage" => {
                    let (st, sspan) = self.expect_ident("stage (`gate_up` or `down_combine`)")?;
                    let down = match st.as_str() {
                        "gate_up" => false,
                        "down_combine" => true,
                        other => {
                            return Err(ParseError::new(
                                sspan,
                                format!(
                                    "unknown `stage` `{other}`; expected `gate_up` or `down_combine`"
                                ),
                            ));
                        }
                    };
                    set_once(&mut is_down, down, "stage", fspan)?;
                }
                "out" => set_once(&mut out, self.expect_encoding()?, "out", fspan)?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `hint4xl_moe` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        Ok(KernelBody::Hint4XlMoe {
            hidden: require_field(hidden, "hidden", "hint4xl_moe", op_span)?,
            intermediate: require_field(intermediate, "intermediate", "hint4xl_moe", op_span)?,
            top_k: top_k.unwrap_or(8),
            is_down: is_down.unwrap_or(false),
            out_enc: out.unwrap_or(QuantEncoding::Bf16),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Declarative field-by-field parser for schedule { ... } blocks."
    )]
    fn parse_schedule_block(
        &mut self,
        pdl: PdlPolicy,
        occupancy: OccupancyContract,
    ) -> Result<(TileSchedule, bool, Span), ParseError> {
        let block_span = self.expect(&TokenKind::LBrace)?;
        let mut threads = None;
        let mut rows_per_warp = None;
        let mut tile = None;
        let mut split_k = None;
        let mut vec_bytes = None;
        let mut unroll = None;
        let mut load = None;
        let mut stages = None;
        let mut preload = None;
        let mut reduce = None;
        let mut mma = None;
        let mut staging = None;
        let mut k_reduce = None;
        let mut l2_swizzle = None;
        let mut warp_spec = None;
        let mut transforms = Vec::new();

        while !self.at(&TokenKind::RBrace) {
            let (field, fspan) = self.expect_ident("schedule field or transform")?;
            if self.at(&TokenKind::LParen) {
                let tr = self.parse_schedule_transform(&field, fspan)?;
                self.expect(&TokenKind::Semi)?;
                transforms.push(tr);
                continue;
            }
            self.expect(&TokenKind::Colon)?;
            match field.as_str() {
                "threads" => set_once(&mut threads, self.expect_u32("threads")?, "threads", fspan)?,
                "rows_per_warp" => set_once(
                    &mut rows_per_warp,
                    self.expect_u32("rows_per_warp")?,
                    "rows_per_warp",
                    fspan,
                )?,
                "tile" => {
                    let (tm, tn, tk) = if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "Tile")
                    {
                        self.bump();
                        self.expect(&TokenKind::Lt)?;
                        let tm = self.expect_u32("tile_m")?;
                        self.expect(&TokenKind::Comma)?;
                        let tn = self.expect_u32("tile_n")?;
                        self.expect(&TokenKind::Comma)?;
                        let tk = self.expect_u32("tile_k")?;
                        if self.at(&TokenKind::Comma) {
                            self.bump();
                        }
                        self.expect(&TokenKind::Gt)?;
                        (tm, tn, tk)
                    } else {
                        self.expect(&TokenKind::LParen)?;
                        let tm = self.expect_u32("tile_m")?;
                        self.expect(&TokenKind::Comma)?;
                        let tn = self.expect_u32("tile_n")?;
                        self.expect(&TokenKind::Comma)?;
                        let tk = self.expect_u32("tile_k")?;
                        if self.at(&TokenKind::Comma) {
                            self.bump();
                        }
                        self.expect(&TokenKind::RParen)?;
                        (tm, tn, tk)
                    };
                    set_once(&mut tile, (tm, tn, tk), "tile", fspan)?;
                }
                "split_k" => set_once(&mut split_k, self.expect_u32("split_k")?, "split_k", fspan)?,
                "vec_bytes" => {
                    set_once(
                        &mut vec_bytes,
                        self.expect_u32("vec_bytes")?,
                        "vec_bytes",
                        fspan,
                    )?;
                }
                "unroll" => set_once(&mut unroll, self.expect_u32("unroll")?, "unroll", fspan)?,
                "load" => set_once(&mut load, self.parse_load_policy()?, "load", fspan)?,
                "stages" => set_once(&mut stages, self.expect_u32("stages")?, "stages", fspan)?,
                "preload" => set_once(&mut preload, self.expect_u32("preload")?, "preload", fspan)?,
                "reduce" => set_once(&mut reduce, self.parse_reduce_scope()?, "reduce", fspan)?,
                "mma" => set_once(&mut mma, self.parse_mma_inst()?, "mma", fspan)?,
                "staging" => set_once(&mut staging, self.parse_staging_mode()?, "staging", fspan)?,
                "k_reduce" => set_once(
                    &mut k_reduce,
                    self.parse_k_reduction_order()?,
                    "k_reduce",
                    fspan,
                )?,
                "l2_swizzle" => set_once(
                    &mut l2_swizzle,
                    self.parse_l2_swizzle()?,
                    "l2_swizzle",
                    fspan,
                )?,
                "warp_spec" => set_once(
                    &mut warp_spec,
                    self.parse_warp_specialize()?,
                    "warp_spec",
                    fspan,
                )?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `schedule` field `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else if !self.at(&TokenKind::RBrace) {
                // Allow transitioning directly from legacy `field: val` without trailing comma
                // into transform directives (`ident(...)`) only if comma is present; otherwise break
                // to let `expect(RBrace)` produce the standard diagnostic.
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;

        let has_tile = tile.is_some();
        let (tile_m, tile_n, tile_k) = tile.unwrap_or((1, 1, 1));
        Ok((
            TileSchedule {
                block_threads: require_field(threads, "threads", "schedule", block_span)?,
                rows_per_warp: rows_per_warp.unwrap_or(1),
                tile_m,
                tile_n,
                tile_k,
                split_k: split_k.unwrap_or(1),
                vec_bytes: vec_bytes.unwrap_or(16),
                unroll: unroll.unwrap_or(1),
                load_policy: load.unwrap_or(LoadPolicy::CachedCa),
                stages: stages.unwrap_or(1),
                preload_stages: preload.unwrap_or(0),
                pdl,
                reduce_scope: reduce.unwrap_or(ReduceScope::Warp),
                mma: mma.unwrap_or(MmaInst::None),
                staging: staging.unwrap_or(StagingMode::Smem),
                k_reduce: k_reduce.unwrap_or(KReductionOrder::Default),
                l2_swizzle: l2_swizzle.unwrap_or(L2Swizzle::None),
                warp_spec: warp_spec.unwrap_or(WarpSpecialize::None),
                occupancy,
                transforms,
            },
            has_tile,
            block_span,
        ))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses all 6 composable Exo-style schedule transform directives with named or positional arguments."
    )]
    fn parse_schedule_transform(
        &mut self,
        name: &str,
        span: Span,
    ) -> Result<ScheduleTransform, ParseError> {
        self.expect(&TokenKind::LParen)?;
        let tr = match name {
            "tile" => {
                let mut m = None;
                let mut n = None;
                let mut k = None;
                let mut pos = 0usize;
                while !self.at(&TokenKind::RParen) {
                    if matches!(&self.peek().kind, TokenKind::Ident(_))
                        && self.peek_next().kind == TokenKind::Eq
                    {
                        let (key, kspan) = self.expect_ident("tile argument")?;
                        self.expect(&TokenKind::Eq)?;
                        let v = self.expect_u32(&key)?;
                        match key.as_str() {
                            "m" => set_once(&mut m, v, "m", kspan)?,
                            "n" => set_once(&mut n, v, "n", kspan)?,
                            "k" => set_once(&mut k, v, "k", kspan)?,
                            other => {
                                return Err(ParseError::new(
                                    kspan,
                                    format!("unknown `tile(...)` argument `{other}`"),
                                ));
                            }
                        }
                    } else {
                        let v = self.expect_u32("tile dimension")?;
                        match pos {
                            0 => set_once(&mut m, v, "m", span)?,
                            1 => set_once(&mut n, v, "n", span)?,
                            2 => set_once(&mut k, v, "k", span)?,
                            _ => {
                                return Err(ParseError::new(
                                    span,
                                    "`tile(...)` expects at most 3 dimensions (m, n, k)",
                                ));
                            }
                        }
                        pos += 1;
                    }
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                ScheduleTransform::Tile {
                    m: require_field(m, "m", "tile", span)?,
                    n: require_field(n, "n", "tile", span)?,
                    k: require_field(k, "k", "tile", span)?,
                }
            }
            "stage_to" => {
                let mut space = None;
                let mut buf = None;
                let mut copy = None;
                let mut stages = None;
                let mut swizzle = None;
                let mut pos = 0usize;
                while !self.at(&TokenKind::RParen) {
                    if matches!(&self.peek().kind, TokenKind::Ident(_))
                        && self.peek_next().kind == TokenKind::Eq
                    {
                        let (key, kspan) = self.expect_ident("stage_to argument")?;
                        self.expect(&TokenKind::Eq)?;
                        match key.as_str() {
                            "space" => {
                                set_once(&mut space, self.parse_mem_space()?, "space", kspan)?;
                            }
                            "buf" => {
                                let (b, _) = self.expect_ident("buffer name")?;
                                set_once(&mut buf, b, "buf", kspan)?;
                            }
                            "copy" => {
                                set_once(&mut copy, self.parse_stage_copy_kind()?, "copy", kspan)?;
                            }
                            "stages" => {
                                set_once(&mut stages, self.expect_u32("stages")?, "stages", kspan)?;
                            }
                            "swizzle" => {
                                set_once(
                                    &mut swizzle,
                                    self.parse_tiled_gemm_swizzle()?,
                                    "swizzle",
                                    kspan,
                                )?;
                            }
                            other => {
                                return Err(ParseError::new(
                                    kspan,
                                    format!("unknown `stage_to(...)` argument `{other}`"),
                                ));
                            }
                        }
                    } else {
                        match pos {
                            0 => set_once(&mut space, self.parse_mem_space()?, "space", span)?,
                            1 => {
                                let (b, _) = self.expect_ident("buffer name")?;
                                set_once(&mut buf, b, "buf", span)?;
                            }
                            2 => set_once(&mut copy, self.parse_stage_copy_kind()?, "copy", span)?,
                            3 => set_once(&mut stages, self.expect_u32("stages")?, "stages", span)?,
                            4 => set_once(
                                &mut swizzle,
                                self.parse_tiled_gemm_swizzle()?,
                                "swizzle",
                                span,
                            )?,
                            _ => {
                                return Err(ParseError::new(
                                    span,
                                    "`stage_to(...)` expects at most 5 arguments",
                                ));
                            }
                        }
                        pos += 1;
                    }
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                ScheduleTransform::StageTo {
                    space: require_field(space, "space", "stage_to", span)?,
                    buf: require_field(buf, "buf", "stage_to", span)?,
                    copy: copy.unwrap_or(StageCopyKind::Sync),
                    stages: stages.unwrap_or(1),
                    swizzle: swizzle.unwrap_or(TiledGemmSwizzle::None),
                }
            }
            "vectorize" => {
                let mut buf = None;
                let mut width = None;
                let mut proof = None;
                let mut pos = 0usize;
                while !self.at(&TokenKind::RParen) {
                    if matches!(&self.peek().kind, TokenKind::Ident(_))
                        && self.peek_next().kind == TokenKind::Eq
                    {
                        let (key, kspan) = self.expect_ident("vectorize argument")?;
                        self.expect(&TokenKind::Eq)?;
                        match key.as_str() {
                            "buf" => {
                                let (b, _) = self.expect_ident("buffer name")?;
                                set_once(&mut buf, b, "buf", kspan)?;
                            }
                            "width" => {
                                let w = u8::try_from(self.expect_u32("width")?).map_err(|_| {
                                    ParseError::new(kspan, "vectorize width out of u8 range")
                                })?;
                                set_once(&mut width, w, "width", kspan)?;
                            }
                            "proof" => {
                                set_once(
                                    &mut proof,
                                    self.parse_vectorize_proof_hint()?,
                                    "proof",
                                    kspan,
                                )?;
                            }
                            other => {
                                return Err(ParseError::new(
                                    kspan,
                                    format!("unknown `vectorize(...)` argument `{other}`"),
                                ));
                            }
                        }
                    } else {
                        match pos {
                            0 => {
                                let (b, _) = self.expect_ident("buffer name")?;
                                set_once(&mut buf, b, "buf", span)?;
                            }
                            1 => {
                                let w = u8::try_from(self.expect_u32("width")?).map_err(|_| {
                                    ParseError::new(span, "vectorize width out of u8 range")
                                })?;
                                set_once(&mut width, w, "width", span)?;
                            }
                            2 => set_once(
                                &mut proof,
                                self.parse_vectorize_proof_hint()?,
                                "proof",
                                span,
                            )?,
                            _ => {
                                return Err(ParseError::new(
                                    span,
                                    "`vectorize(...)` expects at most 3 arguments",
                                ));
                            }
                        }
                        pos += 1;
                    }
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                ScheduleTransform::Vectorize {
                    buf: require_field(buf, "buf", "vectorize", span)?,
                    width: require_field(width, "width", "vectorize", span)?,
                    proof: proof.unwrap_or(VectorizeProofHint::Unaligned),
                }
            }
            "guard_tail" => {
                let mut mma_label = None;
                let mut cond_var = None;
                let mut pos = 0usize;
                while !self.at(&TokenKind::RParen) {
                    if matches!(&self.peek().kind, TokenKind::Ident(_))
                        && self.peek_next().kind == TokenKind::Eq
                    {
                        let (key, kspan) = self.expect_ident("guard_tail argument")?;
                        self.expect(&TokenKind::Eq)?;
                        let (val, _) = self.expect_ident(&key)?;
                        match key.as_str() {
                            "mma_label" => set_once(&mut mma_label, val, "mma_label", kspan)?,
                            "cond_var" => set_once(&mut cond_var, val, "cond_var", kspan)?,
                            other => {
                                return Err(ParseError::new(
                                    kspan,
                                    format!("unknown `guard_tail(...)` argument `{other}`"),
                                ));
                            }
                        }
                    } else {
                        let (val, _) = self.expect_ident("guard_tail argument")?;
                        match pos {
                            0 => set_once(&mut mma_label, val, "mma_label", span)?,
                            1 => set_once(&mut cond_var, val, "cond_var", span)?,
                            _ => {
                                return Err(ParseError::new(
                                    span,
                                    "`guard_tail(...)` expects 2 arguments (mma_label, cond_var)",
                                ));
                            }
                        }
                        pos += 1;
                    }
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                ScheduleTransform::GuardTail {
                    mma_label: require_field(mma_label, "mma_label", "guard_tail", span)?,
                    cond_var: require_field(cond_var, "cond_var", "guard_tail", span)?,
                }
            }
            "unroll" => {
                let mut loop_var = None;
                let mut factor = None;
                let mut pos = 0usize;
                while !self.at(&TokenKind::RParen) {
                    if matches!(&self.peek().kind, TokenKind::Ident(_))
                        && self.peek_next().kind == TokenKind::Eq
                    {
                        let (key, kspan) = self.expect_ident("unroll argument")?;
                        self.expect(&TokenKind::Eq)?;
                        match key.as_str() {
                            "loop_var" => {
                                let (v, _) = self.expect_ident("loop_var")?;
                                set_once(&mut loop_var, v, "loop_var", kspan)?;
                            }
                            "factor" => {
                                set_once(&mut factor, self.expect_u32("factor")?, "factor", kspan)?;
                            }
                            other => {
                                return Err(ParseError::new(
                                    kspan,
                                    format!("unknown `unroll(...)` argument `{other}`"),
                                ));
                            }
                        }
                    } else {
                        match pos {
                            0 => {
                                let (v, _) = self.expect_ident("loop_var")?;
                                set_once(&mut loop_var, v, "loop_var", span)?;
                            }
                            1 => set_once(&mut factor, self.expect_u32("factor")?, "factor", span)?,
                            _ => {
                                return Err(ParseError::new(
                                    span,
                                    "`unroll(...)` expects 2 arguments (loop_var, factor)",
                                ));
                            }
                        }
                        pos += 1;
                    }
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                ScheduleTransform::Unroll {
                    loop_var: require_field(loop_var, "loop_var", "unroll", span)?,
                    factor: require_field(factor, "factor", "unroll", span)?,
                }
            }
            "bind" => {
                let mut axis = None;
                let mut dim = None;
                let mut pos = 0usize;
                while !self.at(&TokenKind::RParen) {
                    if matches!(&self.peek().kind, TokenKind::Ident(_))
                        && self.peek_next().kind == TokenKind::Eq
                    {
                        let (key, kspan) = self.expect_ident("bind argument")?;
                        self.expect(&TokenKind::Eq)?;
                        match key.as_str() {
                            "axis" => {
                                let (a, _) = self.expect_ident("axis")?;
                                set_once(&mut axis, a, "axis", kspan)?;
                            }
                            "dim" => set_once(&mut dim, self.parse_bind_axis()?, "dim", kspan)?,
                            other => {
                                return Err(ParseError::new(
                                    kspan,
                                    format!("unknown `bind(...)` argument `{other}`"),
                                ));
                            }
                        }
                    } else {
                        match pos {
                            0 => {
                                let (a, _) = self.expect_ident("axis")?;
                                set_once(&mut axis, a, "axis", span)?;
                            }
                            1 => set_once(&mut dim, self.parse_bind_axis()?, "dim", span)?,
                            _ => {
                                return Err(ParseError::new(
                                    span,
                                    "`bind(...)` expects 2 arguments (axis, dim)",
                                ));
                            }
                        }
                        pos += 1;
                    }
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                ScheduleTransform::Bind {
                    axis: require_field(axis, "axis", "bind", span)?,
                    dim: require_field(dim, "dim", "bind", span)?,
                }
            }
            other => {
                return Err(ParseError::new(
                    span,
                    format!(
                        "unknown schedule transform `{other}`; expected `tile`, `stage_to`, `vectorize`, `guard_tail`, `unroll`, or `bind`"
                    ),
                ));
            }
        };
        self.expect(&TokenKind::RParen)?;
        Ok(tr)
    }

    fn parse_mem_space(&mut self) -> Result<MemSpace, ParseError> {
        let (ident, span) = self.expect_ident("memory space")?;
        match ident.as_str() {
            "global" => Ok(MemSpace::Global),
            "shared" => Ok(MemSpace::Shared),
            "register" => Ok(MemSpace::Register),
            "constant" => Ok(MemSpace::Constant),
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown memory space `{other}`; expected `global`, `shared`, `register`, or `constant`"
                ),
            )),
        }
    }

    fn parse_stage_copy_kind(&mut self) -> Result<StageCopyKind, ParseError> {
        let (ident, span) = self.expect_ident("stage copy kind")?;
        match ident.as_str() {
            "sync" => Ok(StageCopyKind::Sync),
            "cp_async" => Ok(StageCopyKind::CpAsync),
            "tma_bulk" => Ok(StageCopyKind::TmaBulk),
            other => Err(ParseError::new(
                span,
                format!("unknown copy kind `{other}`; expected `sync`, `cp_async`, or `tma_bulk`"),
            )),
        }
    }

    fn parse_tiled_gemm_swizzle(&mut self) -> Result<TiledGemmSwizzle, ParseError> {
        let (ident, span) = self.expect_ident("swizzle mode")?;
        match ident.as_str() {
            "none" => Ok(TiledGemmSwizzle::None),
            "xor_128b" => Ok(TiledGemmSwizzle::Xor128B),
            "pad_16b" => Ok(TiledGemmSwizzle::Pad16B),
            "l2_raster" => Ok(TiledGemmSwizzle::L2Raster),
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown swizzle `{other}`; expected `none`, `xor_128b`, `pad_16b`, or `l2_raster`"
                ),
            )),
        }
    }

    fn parse_vectorize_proof_hint(&mut self) -> Result<VectorizeProofHint, ParseError> {
        let (ident, span) = self.expect_ident("vectorize proof hint")?;
        match ident.as_str() {
            "static_multiple" => {
                self.expect(&TokenKind::LParen)?;
                let align = self.expect_usize("alignment")?;
                self.expect(&TokenKind::RParen)?;
                Ok(VectorizeProofHint::StaticMultiple(align))
            }
            "runtime_guarded" => {
                self.expect(&TokenKind::LParen)?;
                let alignment = self.expect_usize("alignment")?;
                self.expect(&TokenKind::Comma)?;
                let (guard_expr, _) = self.expect_ident("guard expression")?;
                self.expect(&TokenKind::RParen)?;
                Ok(VectorizeProofHint::RuntimeGuarded {
                    alignment,
                    guard_expr,
                })
            }
            "unaligned" => Ok(VectorizeProofHint::Unaligned),
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown vectorize proof `{other}`; expected `static_multiple(N)`, `runtime_guarded(N, guard)`, or `unaligned`"
                ),
            )),
        }
    }

    fn parse_bind_axis(&mut self) -> Result<BindAxis, ParseError> {
        let (ident, span) = self.expect_ident("bind axis")?;
        match ident.as_str() {
            "block_x" => Ok(BindAxis::BlockX),
            "block_y" => Ok(BindAxis::BlockY),
            "block_z" => Ok(BindAxis::BlockZ),
            "thread_x" => Ok(BindAxis::ThreadX),
            "thread_y" => Ok(BindAxis::ThreadY),
            "thread_z" => Ok(BindAxis::ThreadZ),
            "warp" => Ok(BindAxis::Warp),
            "lane" => Ok(BindAxis::Lane),
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown bind axis `{other}`; expected `block_x`, `block_y`, `block_z`, `thread_x`, `thread_y`, `thread_z`, `warp`, or `lane`"
                ),
            )),
        }
    }

    fn parse_staging_mode(&mut self) -> Result<StagingMode, ParseError> {
        let (ident, span) = self.expect_ident("staging mode")?;
        match ident.as_str() {
            "smem" => Ok(StagingMode::Smem),
            "register_direct" => Ok(StagingMode::RegisterDirect),
            other => Err(ParseError::new(
                span,
                format!("unknown staging mode `{other}`; expected `smem` or `register_direct`"),
            )),
        }
    }

    fn parse_k_reduction_order(&mut self) -> Result<KReductionOrder, ParseError> {
        let (ident, span) = self.expect_ident("k_reduce mode")?;
        match ident.as_str() {
            "default" => Ok(KReductionOrder::Default),
            "row_invariant_tree" => Ok(KReductionOrder::RowInvariantTree),
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown k_reduce mode `{other}`; expected `default` or `row_invariant_tree`"
                ),
            )),
        }
    }

    fn parse_l2_swizzle(&mut self) -> Result<L2Swizzle, ParseError> {
        let (ident, span) = self.expect_ident("l2_swizzle")?;
        match ident.as_str() {
            "none" => Ok(L2Swizzle::None),
            "row_group" => {
                self.expect(&TokenKind::LParen)?;
                let group_m = self.expect_u32("group_m")?;
                self.expect(&TokenKind::RParen)?;
                Ok(L2Swizzle::RowGroup { group_m })
            }
            "col_group" => {
                self.expect(&TokenKind::LParen)?;
                let group_n = self.expect_u32("group_n")?;
                self.expect(&TokenKind::RParen)?;
                Ok(L2Swizzle::ColGroup { group_n })
            }
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown l2_swizzle `{other}`; expected `none`, `row_group(N)`, or `col_group(N)`"
                ),
            )),
        }
    }

    fn parse_warp_specialize(&mut self) -> Result<WarpSpecialize, ParseError> {
        let (ident, span) = self.expect_ident("warp_spec")?;
        match ident.as_str() {
            "none" => Ok(WarpSpecialize::None),
            "producer_consumer" => {
                self.expect(&TokenKind::LParen)?;
                let producer_warps = self.expect_u32("producer_warps")?;
                self.expect(&TokenKind::Comma)?;
                let consumer_warps = self.expect_u32("consumer_warps")?;
                self.expect(&TokenKind::RParen)?;
                Ok(WarpSpecialize::ProducerConsumer {
                    producer_warps,
                    consumer_warps,
                })
            }
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown warp_spec `{other}`; expected `none` or `producer_consumer(P, C)`"
                ),
            )),
        }
    }

    fn parse_load_policy(&mut self) -> Result<LoadPolicy, ParseError> {
        let (ident, span) = self.expect_ident("load policy")?;
        match ident.as_str() {
            "cached_ca" => Ok(LoadPolicy::CachedCa),
            "streaming_cs" => Ok(LoadPolicy::StreamingCs),
            "evict_first_l2" => Ok(LoadPolicy::EvictFirstL2),
            "cp_async" => Ok(LoadPolicy::CpAsync),
            "tma_bulk" => Ok(LoadPolicy::TmaBulk),
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown load policy `{other}`; expected `cached_ca`, `streaming_cs`, `evict_first_l2`, `cp_async`, or `tma_bulk`"
                ),
            )),
        }
    }

    fn parse_reduce_scope(&mut self) -> Result<ReduceScope, ParseError> {
        let (ident, span) = self.expect_ident("reduce scope")?;
        match ident.as_str() {
            "warp" => Ok(ReduceScope::Warp),
            "block" => Ok(ReduceScope::Block),
            "cluster" => {
                self.expect(&TokenKind::LParen)?;
                let size = self.expect_u8("cluster size")?;
                self.expect(&TokenKind::RParen)?;
                Ok(ReduceScope::Cluster { size })
            }
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown reduce scope `{other}`; expected `warp`, `block`, or `cluster(N)`"
                ),
            )),
        }
    }

    fn parse_mma_inst(&mut self) -> Result<MmaInst, ParseError> {
        let (ident, span) = self.expect_ident("mma instruction")?;
        match ident.as_str() {
            "none" => Ok(MmaInst::None),
            "cuda_m16n8k8_f16" => Ok(MmaInst::CudaM16n8k8F16),
            "cuda_m16n8k8_f16_accum" => Ok(MmaInst::CudaM16n8k8F16Accum),
            "cuda_m8n8k16_int8" => Ok(MmaInst::CudaM8n8k16Int8),
            "cuda_m16n8k16_bf16" => Ok(MmaInst::CudaM16n8k16Bf16),
            "cuda_m16n8k16_f16" => Ok(MmaInst::CudaM16n8k16F16),
            "cuda_m16n8k16_f16_accum" => Ok(MmaInst::CudaM16n8k16F16Accum),
            "cuda_m16n8k32_int8" => Ok(MmaInst::CudaM16n8k32Int8),
            "cuda_m16n8k32_fp8_f16_accum" => Ok(MmaInst::CudaM16n8k32Fp8F16Accum),
            "cuda_wgmma_sm90" => Ok(MmaInst::CudaWgmmaSm90),
            "cuda_mxf4nvf4_sm120" => Ok(MmaInst::CudaMxf4Nvf4Sm120),
            "cuda_mxf8_sm120" => Ok(MmaInst::CudaMxf8Sm120),
            "metal_simdgroup_8x8" => Ok(MmaInst::MetalSimdgroup8x8),
            "vulkan_coopmat_16x16" => Ok(MmaInst::VulkanCoopMat16x16),
            "cpu_avx2_fma_16x4" => Ok(MmaInst::CpuAvx2Fma16x4),
            "cpu_avx2_vnni_16x6" => Ok(MmaInst::CpuAvx2Vnni16x6),
            "cpu_avx2_vnni_8x12" => Ok(MmaInst::CpuAvx2Vnni8x12),
            "cpu_avx512_fma_32x6" => Ok(MmaInst::CpuAvx512Fma32x6),
            "cpu_neon_fma_8x4" => Ok(MmaInst::CpuNeonFma8x4),
            other => Err(ParseError::new(
                span,
                format!("unknown mma instruction `{other}`"),
            )),
        }
    }

    fn parse_epilogue_block(&mut self) -> Result<Vec<EpilogueOp>, ParseError> {
        self.expect(&TokenKind::LBrace)?;
        let mut ops = Vec::new();
        while !self.at(&TokenKind::RBrace) {
            let (name, span) = self.expect_ident("epilogue op")?;
            self.expect(&TokenKind::LParen)?;
            let op = match name.as_str() {
                "scale_outer" => EpilogueOp::ScaleOuter,
                "add_residual" => EpilogueOp::AddResidual,
                "bias_add" => EpilogueOp::BiasAdd,
                "silu" => EpilogueOp::Silu,
                "silu_mul_gate" => EpilogueOp::SiluMulGate,
                "gelu" => EpilogueOp::Gelu,
                "relu2" => EpilogueOp::Relu2,
                "weighted_scatter_add" => EpilogueOp::WeightedScatterAdd,
                "split_k_atomic_add" => EpilogueOp::SplitKAtomicAdd,
                "quantize_out" => EpilogueOp::QuantizeOut(self.expect_encoding()?),
                "clamp" => {
                    let mut min = None;
                    let mut max = None;
                    while !self.at(&TokenKind::RParen) {
                        let (k, kspan) = self.expect_ident("clamp bound (`min` or `max`)")?;
                        self.expect(&TokenKind::Eq)?;
                        match k.as_str() {
                            "min" => set_once(&mut min, self.expect_f32("min")?, "min", kspan)?,
                            "max" => set_once(&mut max, self.expect_f32("max")?, "max", kspan)?,
                            other => {
                                return Err(ParseError::new(
                                    kspan,
                                    format!(
                                        "unknown `clamp` argument `{other}`; expected `min` or `max`"
                                    ),
                                ));
                            }
                        }
                        if self.at(&TokenKind::Comma) {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    EpilogueOp::Clamp {
                        min: require_field(min, "min", "clamp", span)?,
                        max: require_field(max, "max", "clamp", span)?,
                    }
                }
                other => {
                    return Err(ParseError::new(
                        span,
                        format!("unknown epilogue op `{other}`"),
                    ));
                }
            };
            self.expect(&TokenKind::RParen)?;
            self.expect(&TokenKind::Semi)?;
            ops.push(op);
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(ops)
    }

    fn parse_tune_block(&mut self) -> Result<TuneSpace, ParseError> {
        self.expect(&TokenKind::LBrace)?;
        let mut params = Vec::new();
        let mut constraints = Vec::new();

        while !self.at(&TokenKind::RBrace) {
            let (ident, _span) = self.expect_ident("tune parameter name or `where`")?;
            if ident == "where" {
                let expr = self.parse_tune_expr()?;
                self.expect(&TokenKind::Semi)?;
                constraints.push(TuneConstraint::new(expr));
            } else {
                self.expect_keyword("in")?;
                self.expect(&TokenKind::LBracket)?;
                let mut values = Vec::new();
                while !self.at(&TokenKind::RBracket) {
                    values.push(self.parse_tune_value()?);
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&TokenKind::RBracket)?;
                let default = if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "default")
                {
                    self.bump();
                    Some(self.parse_tune_value()?)
                } else {
                    None
                };
                self.expect(&TokenKind::Semi)?;
                params.push(TuneParam {
                    name: ident,
                    values,
                    default,
                });
            }
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(TuneSpace {
            params,
            constraints,
        })
    }

    fn parse_tune_value(&mut self) -> Result<TuneValue, ParseError> {
        if self.at(&TokenKind::Minus) {
            let minus_span = self.bump().span;
            let (n, span) = self.expect_u64("negative integer tune value")?;
            let signed = i64::try_from(n).map_err(|_| {
                ParseError::new(span, format!("tune integer literal `-{n}` overflows i64"))
            })?;
            let _ = minus_span;
            return Ok(TuneValue::Int(-signed));
        }
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Int(n) => {
                self.bump();
                let signed = i64::try_from(n).map_err(|_| {
                    ParseError::new(
                        tok.span,
                        format!("tune integer literal `{n}` overflows i64"),
                    )
                })?;
                Ok(TuneValue::Int(signed))
            }
            TokenKind::Ident(s) => {
                self.bump();
                match s.as_str() {
                    "true" => Ok(TuneValue::Bool(true)),
                    "false" => Ok(TuneValue::Bool(false)),
                    _ => Ok(TuneValue::Ident(s)),
                }
            }
            _ => Err(ParseError::new(
                tok.span,
                format!(
                    "expected tune value (integer, bool, or identifier), found {}",
                    tok.kind.describe()
                ),
            )),
        }
    }

    fn parse_tune_expr(&mut self) -> Result<TuneExpr, ParseError> {
        self.parse_tune_or()
    }

    fn parse_tune_or(&mut self) -> Result<TuneExpr, ParseError> {
        let mut lhs = self.parse_tune_and()?;
        while self.at(&TokenKind::OrOr) {
            self.bump();
            let rhs = self.parse_tune_and()?;
            lhs = TuneExpr::binary(TuneBinOp::Or, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_tune_and(&mut self) -> Result<TuneExpr, ParseError> {
        let mut lhs = self.parse_tune_cmp()?;
        while self.at(&TokenKind::AndAnd) {
            self.bump();
            let rhs = self.parse_tune_cmp()?;
            lhs = TuneExpr::binary(TuneBinOp::And, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_tune_cmp(&mut self) -> Result<TuneExpr, ParseError> {
        let lhs = self.parse_tune_add()?;
        let op = match self.peek().kind {
            TokenKind::EqEq => Some(TuneBinOp::Eq),
            TokenKind::BangEq => Some(TuneBinOp::Ne),
            TokenKind::Lt => Some(TuneBinOp::Lt),
            TokenKind::Le => Some(TuneBinOp::Le),
            TokenKind::Gt => Some(TuneBinOp::Gt),
            TokenKind::Ge => Some(TuneBinOp::Ge),
            _ => None,
        };
        if let Some(op) = op {
            self.bump();
            let rhs = self.parse_tune_add()?;
            Ok(TuneExpr::binary(op, lhs, rhs))
        } else {
            Ok(lhs)
        }
    }

    fn parse_tune_add(&mut self) -> Result<TuneExpr, ParseError> {
        let mut lhs = self.parse_tune_mul()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => Some(TuneBinOp::Add),
                TokenKind::Minus => Some(TuneBinOp::Sub),
                _ => None,
            };
            if let Some(op) = op {
                self.bump();
                let rhs = self.parse_tune_mul()?;
                lhs = TuneExpr::binary(op, lhs, rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_tune_mul(&mut self) -> Result<TuneExpr, ParseError> {
        let mut lhs = self.parse_tune_unary()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => Some(TuneBinOp::Mul),
                TokenKind::Slash => Some(TuneBinOp::Div),
                TokenKind::Percent => Some(TuneBinOp::Mod),
                _ => None,
            };
            if let Some(op) = op {
                self.bump();
                let rhs = self.parse_tune_unary()?;
                lhs = TuneExpr::binary(op, lhs, rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_tune_unary(&mut self) -> Result<TuneExpr, ParseError> {
        if self.at(&TokenKind::Bang) {
            self.bump();
            let inner = self.parse_tune_unary()?;
            return Ok(TuneExpr::unary(TuneUnaryOp::Not, inner));
        }
        if self.at(&TokenKind::Minus) {
            self.bump();
            let inner = self.parse_tune_unary()?;
            return Ok(TuneExpr::unary(TuneUnaryOp::Neg, inner));
        }
        self.parse_tune_primary()
    }

    fn parse_tune_primary(&mut self) -> Result<TuneExpr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::LParen => {
                self.bump();
                let inner = self.parse_tune_expr()?;
                self.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::Int(n) => {
                self.bump();
                let signed = i64::try_from(n).map_err(|_| {
                    ParseError::new(
                        tok.span,
                        format!("tune integer literal `{n}` overflows i64"),
                    )
                })?;
                Ok(TuneExpr::lit(TuneValue::Int(signed)))
            }
            TokenKind::Ident(s) => {
                self.bump();
                match s.as_str() {
                    "true" => Ok(TuneExpr::lit(TuneValue::Bool(true))),
                    "false" => Ok(TuneExpr::lit(TuneValue::Bool(false))),
                    "target" if self.at(&TokenKind::Dot) => {
                        self.bump();
                        let (prop, _) = self.expect_ident("target hardware property")?;
                        Ok(TuneExpr::target_prop(prop))
                    }
                    _ => Ok(TuneExpr::param(s)),
                }
            }
            _ => Err(ParseError::new(
                tok.span,
                format!(
                    "expected tune constraint expression, found {}",
                    tok.kind.describe()
                ),
            )),
        }
    }

    fn parse_intrinsic_block(&mut self) -> Result<(String, InlineTarget, Span), ParseError> {
        let (family, family_span) =
            self.expect_ident("intrinsic backend (`cuda`, `metal`, `vulkan`, or `cpu`)")?;
        match family.as_str() {
            "cuda" => self.parse_intrinsic_cuda(family_span),
            "metal" => self.parse_intrinsic_metal(family_span),
            "vulkan" => self.parse_intrinsic_vulkan(family_span),
            "cpu" => self.parse_intrinsic_cpu(family_span),
            other => Err(ParseError::new(
                family_span,
                format!(
                    "unknown intrinsic backend `{other}`; expected `cuda`, `metal`, `vulkan`, or `cpu`"
                ),
            )),
        }
    }

    fn parse_intrinsic_body_members(
        &mut self,
        block_span: Span,
    ) -> Result<(String, Option<u32>, String, Option<u32>), ParseError> {
        self.expect(&TokenKind::LBrace)?;
        let mut helper: Option<(String, u32)> = None;
        let mut body: Option<(String, u32)> = None;
        while !self.at(&TokenKind::RBrace) {
            let (member, mspan) = self.expect_ident("intrinsic member (`helper` or `body`)")?;
            match member.as_str() {
                "helper" => {
                    let (s, sspan) = self.expect_string("helper code string")?;
                    self.expect(&TokenKind::Semi)?;
                    let line = u32::try_from(sspan.line).unwrap_or(u32::MAX);
                    set_once(&mut helper, (s, line), "helper", mspan)?;
                }
                "body" => {
                    let (s, sspan) = self.expect_string("body code string")?;
                    self.expect(&TokenKind::Semi)?;
                    let line = u32::try_from(sspan.line).unwrap_or(u32::MAX);
                    set_once(&mut body, (s, line), "body", mspan)?;
                }
                other => {
                    return Err(ParseError::new(
                        mspan,
                        format!("unknown intrinsic member `{other}`; expected `helper` or `body`"),
                    ));
                }
            }
        }
        self.expect(&TokenKind::RBrace)?;
        let (body_code, body_line) = require_field(body, "body", "intrinsic", block_span)?;
        let (helper_code, helper_line) = match helper {
            Some((code, line)) => (code, Some(line)),
            None => (String::new(), None),
        };
        Ok((helper_code, helper_line, body_code, Some(body_line)))
    }

    fn expect_pdl_mode(&mut self) -> Result<PdlMode, ParseError> {
        let (ident, span) =
            self.expect_ident("pdl mode (`manual`, `auto`, `off`, `true`, `false`)")?;
        match ident.as_str() {
            "manual" => Ok(PdlMode::Manual),
            "auto" | "true" => Ok(PdlMode::Auto),
            "off" | "false" => Ok(PdlMode::Off),
            other => Err(ParseError::new(
                span,
                format!(
                    "invalid `pdl` mode `{other}`; expected `manual`, `auto`, `off`, `true`, or `false`"
                ),
            )),
        }
    }

    fn parse_intrinsic_cuda(
        &mut self,
        span: Span,
    ) -> Result<(String, InlineTarget, Span), ParseError> {
        let mut arch_key: Option<String> = None;
        let mut min_sm: Option<u32> = None;
        let mut pdl_mode: Option<PdlMode> = None;
        let mut includes: Option<Vec<String>> = None;

        if self.at(&TokenKind::LParen) {
            self.bump();
            while !self.at(&TokenKind::RParen) {
                let (k, kspan) = self.expect_ident("cuda intrinsic option")?;
                self.expect(&TokenKind::Eq)?;
                match k.as_str() {
                    "arch" => {
                        let (s, _) = self.expect_string("arch key")?;
                        set_once(&mut arch_key, s, "arch", kspan)?;
                    }
                    "min_sm" => set_once(&mut min_sm, self.expect_u32("min_sm")?, "min_sm", kspan)?,
                    "pdl" => set_once(&mut pdl_mode, self.expect_pdl_mode()?, "pdl", kspan)?,
                    "includes" => set_once(
                        &mut includes,
                        self.parse_string_list("include header")?,
                        "includes",
                        kspan,
                    )?,
                    other => {
                        return Err(ParseError::new(
                            kspan,
                            format!(
                                "unknown `intrinsic cuda` option `{other}`; expected `arch`, `min_sm`, `pdl`, or `includes`"
                            ),
                        ));
                    }
                }
                if self.at(&TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::RParen)?;
        }

        let (helper_code, helper_line, body_code, body_line) =
            self.parse_intrinsic_body_members(span)?;
        let key = arch_key.unwrap_or_else(|| "cuda".to_owned());
        let resolved_mode = pdl_mode.unwrap_or(PdlMode::Off);
        let (uses_pdl, canonical_mode) = match resolved_mode {
            PdlMode::Off => (false, None),
            PdlMode::Auto => (true, None),
            PdlMode::Manual => (true, Some(PdlMode::Manual)),
        };
        Ok((
            key,
            InlineTarget::CudaPtx {
                min_sm: min_sm.unwrap_or(89),
                includes: includes.unwrap_or_default(),
                helper_code,
                body_code,
                uses_pdl,
                pdl_mode: canonical_mode,
                source_loc: SourceLoc {
                    file: self.source_file.clone(),
                    helper_line,
                    body_line,
                },
            },
            span,
        ))
    }

    fn parse_intrinsic_metal(
        &mut self,
        span: Span,
    ) -> Result<(String, InlineTarget, Span), ParseError> {
        let mut arch_key: Option<String> = None;
        if self.at(&TokenKind::LParen) {
            self.bump();
            while !self.at(&TokenKind::RParen) {
                let (k, kspan) = self.expect_ident("metal intrinsic option")?;
                self.expect(&TokenKind::Eq)?;
                match k.as_str() {
                    "arch" => {
                        let (s, _) = self.expect_string("arch key")?;
                        set_once(&mut arch_key, s, "arch", kspan)?;
                    }
                    other => {
                        return Err(ParseError::new(
                            kspan,
                            format!("unknown `intrinsic metal` option `{other}`; expected `arch`"),
                        ));
                    }
                }
                if self.at(&TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::RParen)?;
        }

        let (helper_code, helper_line, body_code, body_line) =
            self.parse_intrinsic_body_members(span)?;
        let key = arch_key.unwrap_or_else(|| "metal".to_owned());
        Ok((
            key,
            InlineTarget::MetalMsl {
                helper_code,
                body_code,
                source_loc: SourceLoc {
                    file: self.source_file.clone(),
                    helper_line,
                    body_line,
                },
            },
            span,
        ))
    }

    fn parse_intrinsic_vulkan(
        &mut self,
        span: Span,
    ) -> Result<(String, InlineTarget, Span), ParseError> {
        let mut arch_key: Option<String> = None;
        let mut extensions: Option<Vec<String>> = None;

        if self.at(&TokenKind::LParen) {
            self.bump();
            while !self.at(&TokenKind::RParen) {
                let (k, kspan) = self.expect_ident("vulkan intrinsic option")?;
                self.expect(&TokenKind::Eq)?;
                match k.as_str() {
                    "arch" => {
                        let (s, _) = self.expect_string("arch key")?;
                        set_once(&mut arch_key, s, "arch", kspan)?;
                    }
                    "ext" | "extensions" => set_once(
                        &mut extensions,
                        self.parse_string_list("GLSL extension name")?,
                        "ext",
                        kspan,
                    )?,
                    other => {
                        return Err(ParseError::new(
                            kspan,
                            format!(
                                "unknown `intrinsic vulkan` option `{other}`; expected `arch` or `ext`"
                            ),
                        ));
                    }
                }
                if self.at(&TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::RParen)?;
        }

        let (helper_code, _, body_code, _) = self.parse_intrinsic_body_members(span)?;
        let key = arch_key.unwrap_or_else(|| "vulkan".to_owned());
        Ok((
            key,
            InlineTarget::VulkanGlsl {
                extensions: extensions.unwrap_or_default(),
                helper_code,
                body_code,
            },
            span,
        ))
    }

    fn parse_intrinsic_cpu(
        &mut self,
        span: Span,
    ) -> Result<(String, InlineTarget, Span), ParseError> {
        let mut arch_key: Option<String> = None;
        let mut target_attr: Option<String> = None;
        let mut includes: Option<Vec<String>> = None;

        if self.at(&TokenKind::LParen) {
            self.bump();
            while !self.at(&TokenKind::RParen) {
                let (k, kspan) = self.expect_ident("cpu intrinsic option")?;
                self.expect(&TokenKind::Eq)?;
                match k.as_str() {
                    "arch" => {
                        let (s, _) = self.expect_string("arch key")?;
                        set_once(&mut arch_key, s, "arch", kspan)?;
                    }
                    "target" => {
                        let (s, _) = self.expect_string("CPU target attribute")?;
                        set_once(&mut target_attr, s, "target", kspan)?;
                    }
                    "includes" => set_once(
                        &mut includes,
                        self.parse_string_list("include header")?,
                        "includes",
                        kspan,
                    )?,
                    other => {
                        return Err(ParseError::new(
                            kspan,
                            format!(
                                "unknown `intrinsic cpu` option `{other}`; expected `arch`, `target`, or `includes`"
                            ),
                        ));
                    }
                }
                if self.at(&TokenKind::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::RParen)?;
        }

        let (helper_code, _, body_code, _) = self.parse_intrinsic_body_members(span)?;
        let key = arch_key.unwrap_or_else(|| "cpu".to_owned());
        Ok((
            key,
            InlineTarget::CpuSimd {
                target_attr,
                includes: includes.unwrap_or_default(),
                helper_code,
                body_code,
            },
            span,
        ))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses all three tile_program domain headers (`rows`, `group_rows`, `elements`) and body statements."
    )]
    fn parse_tile_program_block(
        &mut self,
        scalar_params: &std::collections::BTreeSet<String>,
    ) -> Result<(TileDomain, Vec<TileStmt>), ParseError> {
        let (dom_kw, dom_span) =
            self.expect_ident("tile_program domain (`rows`, `group_rows`, or `elements`)")?;
        self.expect(&TokenKind::LParen)?;
        let empty_loops = std::collections::BTreeSet::new();
        let domain = match dom_kw.as_str() {
            "rows" | "warp_rows" => {
                let mut rows = None;
                let mut width = None;
                while !self.at(&TokenKind::RParen) {
                    let (k, kspan) = self.expect_ident("`rows` or `width`")?;
                    self.expect(&TokenKind::Eq)?;
                    let val = self.parse_tile_index_expr(&empty_loops)?;
                    match k.as_str() {
                        "rows" => set_once(&mut rows, val, "rows", kspan)?,
                        "width" => set_once(&mut width, val, "width", kspan)?,
                        other => {
                            return Err(ParseError::new(
                                kspan,
                                format!(
                                    "unknown `{dom_kw}(...)` field `{other}`; expected `rows` or `width`"
                                ),
                            ));
                        }
                    }
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&TokenKind::RParen)?;
                let rows = rows.ok_or_else(|| {
                    ParseError::new(
                        dom_span,
                        format!("missing `rows` in `tile_program {dom_kw}(...)`"),
                    )
                })?;
                let width = width.ok_or_else(|| {
                    ParseError::new(
                        dom_span,
                        format!("missing `width` in `tile_program {dom_kw}(...)`"),
                    )
                })?;
                if dom_kw == "warp_rows" {
                    TileDomain::WarpRowParallel { rows, width }
                } else {
                    TileDomain::RowParallel { rows, width }
                }
            }
            "group_rows" => {
                let mut rows = None;
                let mut groups = None;
                let mut width = None;
                while !self.at(&TokenKind::RParen) {
                    let (k, kspan) = self.expect_ident("`rows`, `groups`, or `width`")?;
                    self.expect(&TokenKind::Eq)?;
                    let val = self.parse_tile_index_expr(&empty_loops)?;
                    match k.as_str() {
                        "rows" => set_once(&mut rows, val, "rows", kspan)?,
                        "groups" => set_once(&mut groups, val, "groups", kspan)?,
                        "width" | "group_width" => set_once(&mut width, val, "width", kspan)?,
                        other => {
                            return Err(ParseError::new(
                                kspan,
                                format!(
                                    "unknown `group_rows(...)` field `{other}`; expected `rows`, `groups`, or `width`"
                                ),
                            ));
                        }
                    }
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&TokenKind::RParen)?;
                TileDomain::GroupRowParallel {
                    rows: rows.ok_or_else(|| {
                        ParseError::new(
                            dom_span,
                            "missing `rows` in `tile_program group_rows(...)`",
                        )
                    })?,
                    groups: groups.ok_or_else(|| {
                        ParseError::new(
                            dom_span,
                            "missing `groups` in `tile_program group_rows(...)`",
                        )
                    })?,
                    group_width: width.ok_or_else(|| {
                        ParseError::new(
                            dom_span,
                            "missing `width` in `tile_program group_rows(...)`",
                        )
                    })?,
                }
            }
            "elements" => {
                let mut count = None;
                while !self.at(&TokenKind::RParen) {
                    let (k, kspan) = self.expect_ident("`count`")?;
                    self.expect(&TokenKind::Eq)?;
                    let val = self.parse_tile_index_expr(&empty_loops)?;
                    match k.as_str() {
                        "count" => set_once(&mut count, val, "count", kspan)?,
                        other => {
                            return Err(ParseError::new(
                                kspan,
                                format!(
                                    "unknown `elements(...)` field `{other}`; expected `count`"
                                ),
                            ));
                        }
                    }
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&TokenKind::RParen)?;
                TileDomain::ElementParallel {
                    count: count.ok_or_else(|| {
                        ParseError::new(dom_span, "missing `count` in `tile_program elements(...)`")
                    })?,
                }
            }
            other => {
                return Err(ParseError::new(
                    dom_span,
                    format!(
                        "unknown `tile_program` domain `{other}`; expected `rows`, `group_rows`, or `elements`"
                    ),
                ));
            }
        };

        self.expect(&TokenKind::LBrace)?;
        let mut local_vars = std::collections::BTreeSet::new();
        let mut loop_vars = std::collections::BTreeSet::new();
        let stmts = self.parse_tile_stmts(scalar_params, &mut local_vars, &mut loop_vars)?;
        self.expect(&TokenKind::RBrace)?;
        Ok((domain, stmts))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses `let`, `store_tile`, `for`, and local variable assignment statements."
    )]
    fn parse_tile_stmts(
        &mut self,
        scalar_params: &std::collections::BTreeSet<String>,
        local_vars: &mut std::collections::BTreeSet<String>,
        loop_vars: &mut std::collections::BTreeSet<String>,
    ) -> Result<Vec<TileStmt>, ParseError> {
        let mut stmts = Vec::new();
        while !self.at(&TokenKind::RBrace) {
            let (kw, kw_span) =
                self.expect_ident("tile statement (`let`, `store_tile`, `for`, or assignment)")?;
            match kw.as_str() {
                "let" => {
                    let mutable = matches!(&self.peek().kind, TokenKind::Ident(s) if s == "mut");
                    if mutable {
                        self.bump();
                    }
                    let (vname, _) = self.expect_ident("local variable name")?;
                    self.expect(&TokenKind::Eq)?;
                    let expr = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                    self.expect(&TokenKind::Semi)?;
                    local_vars.insert(vname.clone());
                    stmts.push(TileStmt::Let {
                        name: vname,
                        mutable,
                        expr,
                    });
                }
                "store_tile" | "store_tile_add" | "store_scalar" | "store_scalar_add" => {
                    let is_scalar = kw == "store_scalar" || kw == "store_scalar_add";
                    let mut op = if kw == "store_tile_add" || kw == "store_scalar_add" {
                        TileStoreOp::AddAssign
                    } else {
                        TileStoreOp::Assign
                    };
                    self.expect(&TokenKind::LParen)?;
                    let (buf, _) = self.expect_ident("destination buffer name")?;
                    self.expect(&TokenKind::Comma)?;
                    let base = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::Comma)?;
                    let value = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                        if self.at(&TokenKind::Plus) {
                            self.bump();
                            self.expect(&TokenKind::Eq)?;
                            op = TileStoreOp::AddAssign;
                        } else if self.at(&TokenKind::Eq) {
                            self.bump();
                            op = TileStoreOp::Assign;
                        }
                    }
                    self.expect(&TokenKind::RParen)?;
                    self.expect(&TokenKind::Semi)?;
                    if is_scalar {
                        stmts.push(TileStmt::StoreScalar {
                            buf,
                            index: base,
                            value,
                            op,
                        });
                    } else {
                        stmts.push(TileStmt::Store {
                            buf,
                            base,
                            value,
                            op,
                        });
                    }
                }
                "let_int" => {
                    let mutable = matches!(&self.peek().kind, TokenKind::Ident(s) if s == "mut");
                    if mutable {
                        self.bump();
                    }
                    let (vname, _) = self.expect_ident("local integer variable name")?;
                    self.expect(&TokenKind::Eq)?;
                    let expr = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::Semi)?;
                    loop_vars.insert(vname.clone());
                    stmts.push(TileStmt::LetInt {
                        name: vname,
                        mutable,
                        expr,
                    });
                }
                "set_int" => {
                    let (vname, _) = self.expect_ident("mutable integer variable name")?;
                    self.expect(&TokenKind::Eq)?;
                    let expr = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::Semi)?;
                    stmts.push(TileStmt::AssignInt { name: vname, expr });
                }
                "store_int" => {
                    self.expect(&TokenKind::LParen)?;
                    let (buf, _) = self.expect_ident("destination integer buffer name")?;
                    self.expect(&TokenKind::Comma)?;
                    let index = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::Comma)?;
                    let value = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::RParen)?;
                    self.expect(&TokenKind::Semi)?;
                    stmts.push(TileStmt::StoreInt { buf, index, value });
                }
                "store_ptr_int" => {
                    self.expect(&TokenKind::LParen)?;
                    let encoding = self.expect_encoding()?;
                    self.expect(&TokenKind::Comma)?;
                    let ptr = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::Comma)?;
                    let index = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::Comma)?;
                    let value = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::RParen)?;
                    self.expect(&TokenKind::Semi)?;
                    stmts.push(TileStmt::StorePtrInt {
                        ptr,
                        encoding,
                        index,
                        value,
                    });
                }
                "store_ptr_tile" => {
                    self.expect(&TokenKind::LParen)?;
                    let encoding = self.expect_encoding()?;
                    self.expect(&TokenKind::Comma)?;
                    let ptr = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::Comma)?;
                    let base = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::Comma)?;
                    let value = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                    let mut op = TileStoreOp::Assign;
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                        if self.at(&TokenKind::Plus) {
                            self.bump();
                            self.expect(&TokenKind::Eq)?;
                            op = TileStoreOp::AddAssign;
                        } else if self.at(&TokenKind::Eq) {
                            self.bump();
                            op = TileStoreOp::Assign;
                        }
                    }
                    self.expect(&TokenKind::RParen)?;
                    self.expect(&TokenKind::Semi)?;
                    stmts.push(TileStmt::StorePtrTile {
                        ptr,
                        encoding,
                        base,
                        value,
                        op,
                    });
                }
                "if" => {
                    let stmt = self.parse_tile_if_stmt(scalar_params, local_vars, loop_vars)?;
                    stmts.push(stmt);
                }
                "once" => {
                    self.expect(&TokenKind::LBrace)?;
                    let mut inner_locals = local_vars.clone();
                    let mut inner_loops = loop_vars.clone();
                    let body =
                        self.parse_tile_stmts(scalar_params, &mut inner_locals, &mut inner_loops)?;
                    self.expect(&TokenKind::RBrace)?;
                    stmts.push(TileStmt::Once { body });
                }
                "for" => {
                    let (var, _) = self.expect_ident("loop induction variable")?;
                    self.expect_keyword("in")?;
                    let start_expr = self.parse_tile_index_expr(loop_vars)?;
                    let start = if start_expr == IndexExpr::Const(0) {
                        None
                    } else {
                        Some(start_expr)
                    };
                    self.expect(&TokenKind::Dot)?;
                    self.expect(&TokenKind::Dot)?;
                    let bound = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::LBrace)?;
                    let mut inner_loops = loop_vars.clone();
                    inner_loops.insert(var.clone());
                    let mut inner_locals = local_vars.clone();
                    let body =
                        self.parse_tile_stmts(scalar_params, &mut inner_locals, &mut inner_loops)?;
                    self.expect(&TokenKind::RBrace)?;
                    stmts.push(TileStmt::ForUnroll {
                        var,
                        start,
                        bound,
                        body,
                    });
                }
                var_name => {
                    let op = if self.at(&TokenKind::Plus) {
                        self.bump();
                        self.expect(&TokenKind::Eq)?;
                        TileStoreOp::AddAssign
                    } else if self.at(&TokenKind::Eq) {
                        self.bump();
                        TileStoreOp::Assign
                    } else {
                        return Err(ParseError::new(
                            kw_span,
                            format!(
                                "unexpected tile statement `{var_name}`; expected `let`, `store_tile`, `for`, or `<var> = ...` / `<var> += ...`"
                            ),
                        ));
                    };
                    let expr = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                    self.expect(&TokenKind::Semi)?;
                    stmts.push(TileStmt::Assign {
                        name: var_name.to_owned(),
                        expr,
                        op,
                    });
                }
            }
        }
        Ok(stmts)
    }

    fn parse_tile_index_expr(
        &mut self,
        loop_vars: &std::collections::BTreeSet<String>,
    ) -> Result<IndexExpr, ParseError> {
        let mut lhs = self.parse_tile_index_term(loop_vars)?;
        loop {
            if self.at(&TokenKind::Plus) {
                self.bump();
                let rhs = self.parse_tile_index_term(loop_vars)?;
                lhs = IndexExpr::add_expr(lhs, rhs);
            } else if self.at(&TokenKind::Minus) {
                self.bump();
                let rhs = self.parse_tile_index_term(loop_vars)?;
                lhs = IndexExpr::sub_expr(lhs, rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_tile_index_term(
        &mut self,
        loop_vars: &std::collections::BTreeSet<String>,
    ) -> Result<IndexExpr, ParseError> {
        let mut lhs = self.parse_tile_index_factor(loop_vars)?;
        loop {
            if self.at(&TokenKind::Star) {
                self.bump();
                let rhs = self.parse_tile_index_factor(loop_vars)?;
                lhs = IndexExpr::mul_expr(lhs, rhs);
            } else if self.at(&TokenKind::Slash) {
                self.bump();
                let rhs = self.parse_tile_index_factor(loop_vars)?;
                lhs = IndexExpr::div_expr(lhs, rhs);
            } else if self.at(&TokenKind::Percent) {
                self.bump();
                let rhs = self.parse_tile_index_factor(loop_vars)?;
                lhs = IndexExpr::modulo(lhs, rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_tile_index_factor(
        &mut self,
        loop_vars: &std::collections::BTreeSet<String>,
    ) -> Result<IndexExpr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Minus => {
                self.bump();
                let inner = self.parse_tile_index_factor(loop_vars)?;
                if let IndexExpr::Const(v) = inner {
                    Ok(IndexExpr::Const(-v))
                } else {
                    Ok(IndexExpr::sub_expr(IndexExpr::Const(0), inner))
                }
            }
            TokenKind::Int(n) => {
                self.bump();
                let v = i64::try_from(n).map_err(|_| {
                    ParseError::new(tok.span, format!("index integer `{n}` overflows i64"))
                })?;
                Ok(IndexExpr::Const(v))
            }
            TokenKind::Ident(s) => {
                self.bump();
                if s == "load_idx" && self.at(&TokenKind::LParen) {
                    self.bump();
                    let (buf, _) = self.expect_ident("index buffer parameter name")?;
                    self.expect(&TokenKind::Comma)?;
                    let index = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::RParen)?;
                    return Ok(IndexExpr::load_int(buf, index));
                }
                if s == "load_ptr_idx" && self.at(&TokenKind::LParen) {
                    self.bump();
                    let encoding = self.expect_encoding()?;
                    self.expect(&TokenKind::Comma)?;
                    let ptr = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::Comma)?;
                    let index = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::RParen)?;
                    return Ok(IndexExpr::load_ptr_int(encoding, ptr, index));
                }
                if s == "select_idx" && self.at(&TokenKind::LParen) {
                    self.bump();
                    let cond = self.parse_tile_index_cond(loop_vars)?;
                    self.expect(&TokenKind::Comma)?;
                    let then_val = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::Comma)?;
                    let else_val = self.parse_tile_index_expr(loop_vars)?;
                    self.expect(&TokenKind::RParen)?;
                    return Ok(IndexExpr::select(cond, then_val, else_val));
                }
                match s.as_str() {
                    "row" => Ok(IndexExpr::Row),
                    "group" => Ok(IndexExpr::Group),
                    "elem" => Ok(IndexExpr::Elem),
                    "grid_rows" => Ok(IndexExpr::GridRows),
                    "grid_groups" => Ok(IndexExpr::GridGroups),
                    _ if loop_vars.contains(&s) => Ok(IndexExpr::LoopVar(s)),
                    _ => Ok(IndexExpr::Param(s)),
                }
            }
            TokenKind::LParen => {
                self.bump();
                let inner = self.parse_tile_index_expr(loop_vars)?;
                self.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            _ => Err(ParseError::new(
                tok.span,
                format!("expected index expression, found {}", tok.kind.describe()),
            )),
        }
    }

    fn parse_tile_if_stmt(
        &mut self,
        scalar_params: &std::collections::BTreeSet<String>,
        local_vars: &std::collections::BTreeSet<String>,
        loop_vars: &std::collections::BTreeSet<String>,
    ) -> Result<TileStmt, ParseError> {
        let cond = self.parse_tile_index_cond(loop_vars)?;
        self.expect(&TokenKind::LBrace)?;
        let mut then_locals = local_vars.clone();
        let mut then_loops = loop_vars.clone();
        let then_body = self.parse_tile_stmts(scalar_params, &mut then_locals, &mut then_loops)?;
        self.expect(&TokenKind::RBrace)?;
        let else_body = if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "else") {
            self.bump();
            if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "if") {
                self.bump();
                vec![self.parse_tile_if_stmt(scalar_params, local_vars, loop_vars)?]
            } else {
                self.expect(&TokenKind::LBrace)?;
                let mut else_locals = local_vars.clone();
                let mut else_loops = loop_vars.clone();
                let body =
                    self.parse_tile_stmts(scalar_params, &mut else_locals, &mut else_loops)?;
                self.expect(&TokenKind::RBrace)?;
                body
            }
        } else {
            Vec::new()
        };
        Ok(TileStmt::If {
            cond,
            then_body,
            else_body,
        })
    }

    fn parse_tile_index_cond(
        &mut self,
        loop_vars: &std::collections::BTreeSet<String>,
    ) -> Result<IndexCond, ParseError> {
        let mut lhs = self.parse_tile_index_cond_and(loop_vars)?;
        while self.at(&TokenKind::OrOr) {
            self.bump();
            let rhs = self.parse_tile_index_cond_and(loop_vars)?;
            lhs = IndexCond::or_expr(lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_tile_index_cond_and(
        &mut self,
        loop_vars: &std::collections::BTreeSet<String>,
    ) -> Result<IndexCond, ParseError> {
        let mut lhs = self.parse_tile_index_cond_atom(loop_vars)?;
        while self.at(&TokenKind::AndAnd) {
            self.bump();
            let rhs = self.parse_tile_index_cond_atom(loop_vars)?;
            lhs = IndexCond::and_expr(lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_tile_index_cond_atom(
        &mut self,
        loop_vars: &std::collections::BTreeSet<String>,
    ) -> Result<IndexCond, ParseError> {
        if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "non_null") {
            self.bump();
            self.expect(&TokenKind::LParen)?;
            let (buf, _) = self.expect_ident("buffer parameter name")?;
            self.expect(&TokenKind::RParen)?;
            return Ok(IndexCond::NonNull(buf));
        }
        let lhs = self.parse_tile_index_expr(loop_vars)?;
        let tok = self.peek().clone();
        let op = match tok.kind {
            TokenKind::EqEq => IndexCmpOp::Eq,
            TokenKind::BangEq => IndexCmpOp::Ne,
            TokenKind::Lt => IndexCmpOp::Lt,
            TokenKind::Le => IndexCmpOp::Le,
            TokenKind::Gt => IndexCmpOp::Gt,
            TokenKind::Ge => IndexCmpOp::Ge,
            _ => {
                return Err(ParseError::new(
                    tok.span,
                    format!(
                        "expected comparison operator (`==`, `!=`, `<`, `<=`, `>`, `>=`), found {}",
                        tok.kind.describe()
                    ),
                ));
            }
        };
        self.bump();
        let rhs = self.parse_tile_index_expr(loop_vars)?;
        Ok(IndexCond::cmp(op, lhs, rhs))
    }

    fn parse_tile_expr(
        &mut self,
        scalar_params: &std::collections::BTreeSet<String>,
        local_vars: &std::collections::BTreeSet<String>,
        loop_vars: &std::collections::BTreeSet<String>,
    ) -> Result<TileExpr, ParseError> {
        let mut lhs = self.parse_tile_expr_term(scalar_params, local_vars, loop_vars)?;
        loop {
            if self.at(&TokenKind::Plus) {
                self.bump();
                let rhs = self.parse_tile_expr_term(scalar_params, local_vars, loop_vars)?;
                lhs = TileExpr::binary(TileBinaryOp::Add, lhs, rhs);
            } else if self.at(&TokenKind::Minus) {
                self.bump();
                let rhs = self.parse_tile_expr_term(scalar_params, local_vars, loop_vars)?;
                lhs = TileExpr::binary(TileBinaryOp::Sub, lhs, rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_tile_expr_term(
        &mut self,
        scalar_params: &std::collections::BTreeSet<String>,
        local_vars: &std::collections::BTreeSet<String>,
        loop_vars: &std::collections::BTreeSet<String>,
    ) -> Result<TileExpr, ParseError> {
        let mut lhs = self.parse_tile_expr_unary(scalar_params, local_vars, loop_vars)?;
        loop {
            if self.at(&TokenKind::Star) {
                self.bump();
                let rhs = self.parse_tile_expr_unary(scalar_params, local_vars, loop_vars)?;
                lhs = TileExpr::binary(TileBinaryOp::Mul, lhs, rhs);
            } else if self.at(&TokenKind::Slash) {
                self.bump();
                let rhs = self.parse_tile_expr_unary(scalar_params, local_vars, loop_vars)?;
                lhs = TileExpr::binary(TileBinaryOp::Div, lhs, rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_tile_expr_unary(
        &mut self,
        scalar_params: &std::collections::BTreeSet<String>,
        local_vars: &std::collections::BTreeSet<String>,
        loop_vars: &std::collections::BTreeSet<String>,
    ) -> Result<TileExpr, ParseError> {
        if self.at(&TokenKind::Minus) {
            self.bump();
            let inner = self.parse_tile_expr_unary(scalar_params, local_vars, loop_vars)?;
            return Ok(TileExpr::unary(TileUnaryOp::Neg, inner));
        }
        self.parse_tile_expr_primary(scalar_params, local_vars, loop_vars)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses tile expression primaries, literals, loads, unary/binary/ternary intrinsics, and reductions."
    )]
    fn parse_tile_expr_primary(
        &mut self,
        scalar_params: &std::collections::BTreeSet<String>,
        local_vars: &std::collections::BTreeSet<String>,
        loop_vars: &std::collections::BTreeSet<String>,
    ) -> Result<TileExpr, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Float(f) => {
                self.bump();
                Ok(TileExpr::ConstF32(f as f32))
            }
            TokenKind::Int(n) => {
                self.bump();
                let v = i32::try_from(n).map_err(|_| {
                    ParseError::new(tok.span, format!("integer `{n}` overflows i32"))
                })?;
                Ok(TileExpr::ConstI32(v))
            }
            TokenKind::LParen => {
                self.bump();
                let inner = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                self.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::Ident(name) => {
                self.bump();
                if self.at(&TokenKind::LParen) {
                    self.bump();
                    let expr = match name.as_str() {
                        "load_tile" => {
                            let (buf, _) = self.expect_ident("buffer parameter name")?;
                            self.expect(&TokenKind::Comma)?;
                            let base = self.parse_tile_index_expr(loop_vars)?;
                            TileExpr::load_tile(buf, base)
                        }
                        "load_ptr_tile" => {
                            let encoding = self.expect_encoding()?;
                            self.expect(&TokenKind::Comma)?;
                            let ptr = self.parse_tile_index_expr(loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let base = self.parse_tile_index_expr(loop_vars)?;
                            TileExpr::load_ptr_tile(encoding, ptr, base)
                        }
                        "load_scalar" => {
                            let (buf, _) = self.expect_ident("buffer parameter name")?;
                            self.expect(&TokenKind::Comma)?;
                            let index = self.parse_tile_index_expr(loop_vars)?;
                            TileExpr::load_scalar(buf, index)
                        }
                        "float_idx" => {
                            let index = self.parse_tile_index_expr(loop_vars)?;
                            TileExpr::IndexAsF32(index)
                        }
                        "load_scalar_or" => {
                            let (buf, _) = self.expect_ident("buffer parameter name")?;
                            self.expect(&TokenKind::Comma)?;
                            let index = self.parse_tile_index_expr(loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let default =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::load_scalar_opt(buf, index, default)
                        }
                        "select" => {
                            let cond =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let then_val =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let else_val =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::select(cond, then_val, else_val)
                        }
                        "round_to" => {
                            let enc = self.expect_encoding()?;
                            self.expect(&TokenKind::Comma)?;
                            let inner =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::unary(TileUnaryOp::RoundTo(enc), inner)
                        }
                        "abs" | "sqrt" | "rsqrt" | "exp" | "sigmoid" | "silu" | "tanh"
                        | "gelu_tanh" | "gelu_erf" | "log" | "relu2" | "sign" => {
                            let op = match name.as_str() {
                                "abs" => TileUnaryOp::Abs,
                                "sqrt" => TileUnaryOp::Sqrt,
                                "rsqrt" => TileUnaryOp::Rsqrt,
                                "exp" => TileUnaryOp::Exp,
                                "sigmoid" => TileUnaryOp::Sigmoid,
                                "silu" => TileUnaryOp::Silu,
                                "tanh" => TileUnaryOp::Tanh,
                                "gelu_tanh" => TileUnaryOp::GeluTanh,
                                "gelu_erf" => TileUnaryOp::GeluErf,
                                "log" => TileUnaryOp::Log,
                                "relu2" => TileUnaryOp::Relu2,
                                "sign" => TileUnaryOp::Sign,
                                _ => unreachable!(),
                            };
                            let inner =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::unary(op, inner)
                        }
                        "rms_norm" | "rms_norm_1p" | "rms_norm_centered" => {
                            let x = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let w = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let eps = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            match name.as_str() {
                                "rms_norm" => TileExpr::rms_norm(x, w, eps),
                                "rms_norm_1p" => TileExpr::rms_norm_1p(x, w, eps),
                                _ => TileExpr::rms_norm_centered(x, w, eps),
                            }
                        }
                        "rms_norm_weightless" => {
                            let x = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let eps = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::rms_norm_weightless(x, eps)
                        }
                        "rms_norm_mode" => {
                            let x = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let w = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let eps = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let plus_one =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::rms_norm_mode(x, w, eps, plus_one)
                        }
                        "silu_mul" => {
                            let gate =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let up = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::silu_mul(gate, up)
                        }
                        "gated_add" => {
                            let gate =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let val = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let acc = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::gated_add(gate, val, acc)
                        }
                        "unit_norm" => {
                            let x = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let eps = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::unit_norm(x, eps)
                        }
                        "softcap" => {
                            let x = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let cap = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::softcap(x, cap)
                        }
                        "relu" => {
                            let x = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::relu(x)
                        }
                        "requant_u8" => {
                            let x = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let inv_s =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::requant_u8(x, inv_s)
                        }
                        "upsample_add" => {
                            let lo = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let lat = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let s_lo =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let s_lat =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::upsample_add(lo, lat, s_lo, s_lat)
                        }
                        "softmax_norm" => {
                            let x = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::softmax_norm(x)
                        }
                        "max" | "min" => {
                            let op = if name == "max" {
                                TileBinaryOp::Max
                            } else {
                                TileBinaryOp::Min
                            };
                            let a = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let b = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::binary(op, a, b)
                        }
                        "fma" => {
                            let a = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let b = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            self.expect(&TokenKind::Comma)?;
                            let c = self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::fma(a, b, c)
                        }
                        "reduce_sum" | "reduce_max" | "reduce_min" => {
                            let kind = match name.as_str() {
                                "reduce_sum" => TileReduceKind::Sum,
                                "reduce_max" => TileReduceKind::Max,
                                "reduce_min" => TileReduceKind::Min,
                                _ => unreachable!(),
                            };
                            let inner =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::reduce(kind, inner)
                        }
                        "mean" => {
                            let inner =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::mean(inner)
                        }
                        "fwht256" => {
                            let inner =
                                self.parse_tile_expr(scalar_params, local_vars, loop_vars)?;
                            TileExpr::fwht256(inner)
                        }
                        other => {
                            return Err(ParseError::new(
                                tok.span,
                                format!("unknown tile_program intrinsic `{other}(...)`"),
                            ));
                        }
                    };
                    self.expect(&TokenKind::RParen)?;
                    Ok(expr)
                } else if local_vars.contains(&name) {
                    Ok(TileExpr::Var(name))
                } else if scalar_params.contains(&name) || name == "row" || name == "group" {
                    Ok(TileExpr::Param(name))
                } else {
                    Ok(TileExpr::Var(name))
                }
            }
            _ => Err(ParseError::new(
                tok.span,
                format!("expected tile expression, found {}", tok.kind.describe()),
            )),
        }
    }

    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "Parses composable `contract <geometry>(...) { epilogue { <TileExpr> } }` blocks."
    )]
    fn parse_contract_block(
        &mut self,
        scalar_params: &std::collections::BTreeSet<String>,
    ) -> Result<ContractSpec, ParseError> {
        let (geom_kw, geom_span) = self.expect_ident(
            "contract geometry (`dense_gemv`, `grouped_moe_gate_up`, `grouped_moe_down_combine`, `tiled_gemm`, or `conv2d`)",
        )?;
        self.expect(&TokenKind::LParen)?;

        let mut m: Option<usize> = None;
        let mut n: Option<usize> = None;
        let mut k: Option<usize> = None;
        let mut hidden: Option<usize> = None;
        let mut intermediate: Option<usize> = None;
        let mut top_k: Option<usize> = None;
        let mut in_ch: Option<usize> = None;
        let mut out_ch: Option<usize> = None;
        let mut in_h: Option<usize> = None;
        let mut in_w: Option<usize> = None;
        let mut kernel_h: Option<usize> = None;
        let mut kernel_w: Option<usize> = None;
        let mut stride: Option<usize> = None;
        let mut pad: Option<usize> = None;
        let mut packed_weights: Option<bool> = None;
        let mut weight_enc: Option<QuantEncoding> = None;
        let mut act_enc: Option<QuantEncoding> = None;
        let mut out_enc: Option<QuantEncoding> = None;
        let mut round_expert: Option<QuantEncoding> = None;
        let mut absvq_variant: Option<crate::dsl::AbsVqVariant> = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("contract parameter name")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "m" => set_once(&mut m, self.expect_usize("m")?, "m", fspan)?,
                "n" => set_once(&mut n, self.expect_usize("n")?, "n", fspan)?,
                "k" => set_once(&mut k, self.expect_usize("k")?, "k", fspan)?,
                "hidden" => set_once(&mut hidden, self.expect_usize("hidden")?, "hidden", fspan)?,
                "intermediate" => set_once(
                    &mut intermediate,
                    self.expect_usize("intermediate")?,
                    "intermediate",
                    fspan,
                )?,
                "top_k" => set_once(&mut top_k, self.expect_usize("top_k")?, "top_k", fspan)?,
                "in_ch" => set_once(&mut in_ch, self.expect_usize("in_ch")?, "in_ch", fspan)?,
                "out_ch" => set_once(&mut out_ch, self.expect_usize("out_ch")?, "out_ch", fspan)?,
                "in_h" => set_once(&mut in_h, self.expect_usize("in_h")?, "in_h", fspan)?,
                "in_w" => set_once(&mut in_w, self.expect_usize("in_w")?, "in_w", fspan)?,
                "kernel_h" => set_once(
                    &mut kernel_h,
                    self.expect_usize("kernel_h")?,
                    "kernel_h",
                    fspan,
                )?,
                "kernel_w" => set_once(
                    &mut kernel_w,
                    self.expect_usize("kernel_w")?,
                    "kernel_w",
                    fspan,
                )?,
                "stride" => set_once(&mut stride, self.expect_usize("stride")?, "stride", fspan)?,
                "pad" => set_once(&mut pad, self.expect_usize("pad")?, "pad", fspan)?,
                "packed_weights" => set_once(
                    &mut packed_weights,
                    self.expect_bool("packed_weights")?,
                    "packed_weights",
                    fspan,
                )?,
                "variant" => {
                    let (vkw, vspan) = self.expect_ident(
                        "AbsVQ variant (`absvq_4d256`, `absvq_8d16`, or `absvq_256`)",
                    )?;
                    let parsed = crate::dsl::AbsVqVariant::from_keyword(&vkw).ok_or_else(|| {
                        ParseError::new(
                            vspan,
                            format!("unknown AbsVQ variant `{vkw}`; expected `absvq_4d256`, `absvq_8d16`, or `absvq_256`"),
                        )
                    })?;
                    set_once(&mut absvq_variant, parsed, "variant", fspan)?;
                }
                "weight" => set_once(&mut weight_enc, self.expect_encoding()?, "weight", fspan)?,
                "act" => set_once(&mut act_enc, self.expect_encoding()?, "act", fspan)?,
                "out" => set_once(&mut out_enc, self.expect_encoding()?, "out", fspan)?,
                "round_expert" => set_once(
                    &mut round_expert,
                    self.expect_encoding()?,
                    "round_expert",
                    fspan,
                )?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `contract {geom_kw}` parameter `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;

        let geometry = match geom_kw.as_str() {
            "dense_gemv" => ContractGeometry::DenseGemv {
                m: require_field(m, "m", "contract dense_gemv", geom_span)?,
                k: require_field(k, "k", "contract dense_gemv", geom_span)?,
            },
            "grouped_moe_gate_up" => ContractGeometry::GroupedMoeGateUp {
                hidden: require_field(hidden, "hidden", "contract grouped_moe_gate_up", geom_span)?,
                intermediate: require_field(
                    intermediate,
                    "intermediate",
                    "contract grouped_moe_gate_up",
                    geom_span,
                )?,
                top_k: require_field(top_k, "top_k", "contract grouped_moe_gate_up", geom_span)?,
            },
            "grouped_moe_down_combine" => ContractGeometry::GroupedMoeDownCombine {
                hidden: require_field(
                    hidden,
                    "hidden",
                    "contract grouped_moe_down_combine",
                    geom_span,
                )?,
                intermediate: require_field(
                    intermediate,
                    "intermediate",
                    "contract grouped_moe_down_combine",
                    geom_span,
                )?,
                top_k: require_field(
                    top_k,
                    "top_k",
                    "contract grouped_moe_down_combine",
                    geom_span,
                )?,
            },
            "grouped_moe_absvq_w1" => ContractGeometry::GroupedMoeAbsVqW1 {
                hidden: require_field(
                    hidden,
                    "hidden",
                    "contract grouped_moe_absvq_w1",
                    geom_span,
                )?,
                intermediate: require_field(
                    intermediate,
                    "intermediate",
                    "contract grouped_moe_absvq_w1",
                    geom_span,
                )?,
                top_k: require_field(top_k, "top_k", "contract grouped_moe_absvq_w1", geom_span)?,
                variant: require_field(
                    absvq_variant,
                    "variant",
                    "contract grouped_moe_absvq_w1",
                    geom_span,
                )?,
            },
            "grouped_moe_absvq_w2_combine" => ContractGeometry::GroupedMoeAbsVqW2Combine {
                hidden: require_field(
                    hidden,
                    "hidden",
                    "contract grouped_moe_absvq_w2_combine",
                    geom_span,
                )?,
                intermediate: require_field(
                    intermediate,
                    "intermediate",
                    "contract grouped_moe_absvq_w2_combine",
                    geom_span,
                )?,
                top_k: require_field(
                    top_k,
                    "top_k",
                    "contract grouped_moe_absvq_w2_combine",
                    geom_span,
                )?,
                variant: require_field(
                    absvq_variant,
                    "variant",
                    "contract grouped_moe_absvq_w2_combine",
                    geom_span,
                )?,
            },
            "tiled_gemm" => ContractGeometry::TiledGemm {
                m: require_field(m, "m", "contract tiled_gemm", geom_span)?,
                n: require_field(n, "n", "contract tiled_gemm", geom_span)?,
                k: require_field(k, "k", "contract tiled_gemm", geom_span)?,
            },
            "conv2d" => ContractGeometry::Conv2d {
                in_ch: require_field(in_ch, "in_ch", "contract conv2d", geom_span)?,
                out_ch: require_field(out_ch, "out_ch", "contract conv2d", geom_span)?,
                in_h: require_field(in_h, "in_h", "contract conv2d", geom_span)?,
                in_w: require_field(in_w, "in_w", "contract conv2d", geom_span)?,
                kernel_h: require_field(kernel_h, "kernel_h", "contract conv2d", geom_span)?,
                kernel_w: require_field(kernel_w, "kernel_w", "contract conv2d", geom_span)?,
                stride: stride.unwrap_or(1),
                pad: pad.unwrap_or(0),
                packed_weights: packed_weights.unwrap_or(false),
            },
            other => {
                return Err(ParseError::new(
                    geom_span,
                    format!(
                        "unknown contract geometry `{other}`; expected `dense_gemv`, `grouped_moe_gate_up`, `grouped_moe_down_combine`, `grouped_moe_absvq_w1`, `grouped_moe_absvq_w2_combine`, or `tiled_gemm`"
                    ),
                ));
            }
        };

        let weight_enc = match geometry {
            ContractGeometry::GroupedMoeAbsVqW1 { variant, .. }
            | ContractGeometry::GroupedMoeAbsVqW2Combine { variant, .. } => {
                weight_enc.unwrap_or_else(|| variant.payload_encoding())
            }
            _ => require_field(weight_enc, "weight", "contract", geom_span)?,
        };
        let act_enc = act_enc.unwrap_or(QuantEncoding::Bf16);
        let out_enc = out_enc.unwrap_or(QuantEncoding::Bf16);

        let mut epilogue_expr: Option<TileExpr> = None;
        if self.at(&TokenKind::LBrace) {
            self.bump();
            while !self.at(&TokenKind::RBrace) {
                let (kw, kw_span) = self.expect_ident("`epilogue` inside `contract { ... }`")?;
                if kw != "epilogue" {
                    return Err(ParseError::new(
                        kw_span,
                        format!(
                            "unexpected member `{kw}` in `contract` block; expected `epilogue`"
                        ),
                    ));
                }
                if epilogue_expr.is_some() {
                    return Err(ParseError::new(
                        kw_span,
                        "duplicate `epilogue` block inside `contract`",
                    ));
                }
                self.expect(&TokenKind::LBrace)?;
                let mut local_vars = std::collections::BTreeSet::new();
                for sym in ["acc", "outer_scale", "gate", "up", "routed"] {
                    local_vars.insert(sym.to_owned());
                }
                let empty_loops = std::collections::BTreeSet::new();
                let expr = self.parse_tile_expr(scalar_params, &local_vars, &empty_loops)?;
                if self.at(&TokenKind::Semi) {
                    self.bump();
                }
                self.expect(&TokenKind::RBrace)?;
                epilogue_expr = Some(expr);
            }
            self.expect(&TokenKind::RBrace)?;
        } else {
            self.expect(&TokenKind::Semi)?;
        }

        Ok(ContractSpec {
            geometry,
            weight_enc,
            act_enc,
            out_enc,
            round_expert,
            extra_params: Vec::new(),
            epilogue: epilogue_expr,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses composable `tiled_gemm(...) { epilogue { <TileExpr> } }` blocks."
    )]
    fn parse_tiled_gemm_block(
        &mut self,
        scalar_params: &std::collections::BTreeSet<String>,
    ) -> Result<TiledGemmSpec, ParseError> {
        let block_span = self.peek().span;
        self.expect(&TokenKind::LParen)?;

        let mut m: Option<usize> = None;
        let mut n: Option<usize> = None;
        let mut k: Option<usize> = None;
        let mut bm: Option<u32> = None;
        let mut bn: Option<u32> = None;
        let mut bk: Option<u32> = None;
        let mut weight_enc: Option<QuantEncoding> = None;
        let mut act_enc: Option<QuantEncoding> = None;
        let mut out_enc: Option<QuantEncoding> = None;
        let mut stages: Option<u32> = None;
        let mut swizzle: Option<TiledGemmSwizzle> = None;
        let mut output_fusion: Option<OutputFusion> = None;
        let mut trans_a: Option<bool> = None;
        let mut trans_b: Option<bool> = None;
        let mut accumulate: Option<bool> = None;
        let mut interleaved_scales: Option<bool> = None;
        let mut scalar_outer_scale: Option<bool> = None;
        let mut u32_dims: Option<bool> = None;
        let mut strided_io: Option<bool> = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("tiled_gemm parameter name")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "m" => set_once(&mut m, self.expect_usize("m")?, "m", fspan)?,
                "n" => set_once(&mut n, self.expect_usize("n")?, "n", fspan)?,
                "k" => set_once(&mut k, self.expect_usize("k")?, "k", fspan)?,
                "tile" => {
                    self.expect(&TokenKind::LParen)?;
                    let t_m = self.expect_u32("tile.bm")?;
                    self.expect(&TokenKind::Comma)?;
                    let t_n = self.expect_u32("tile.bn")?;
                    self.expect(&TokenKind::Comma)?;
                    let t_k = self.expect_u32("tile.bk")?;
                    if self.at(&TokenKind::Comma) {
                        self.bump();
                    }
                    self.expect(&TokenKind::RParen)?;
                    set_once(&mut bm, t_m, "bm", fspan)?;
                    set_once(&mut bn, t_n, "bn", fspan)?;
                    set_once(&mut bk, t_k, "bk", fspan)?;
                }
                "bm" => set_once(&mut bm, self.expect_u32("bm")?, "bm", fspan)?,
                "bn" => set_once(&mut bn, self.expect_u32("bn")?, "bn", fspan)?,
                "bk" => set_once(&mut bk, self.expect_u32("bk")?, "bk", fspan)?,
                "weight" => set_once(&mut weight_enc, self.expect_encoding()?, "weight", fspan)?,
                "act" => set_once(&mut act_enc, self.expect_encoding()?, "act", fspan)?,
                "out" => set_once(&mut out_enc, self.expect_encoding()?, "out", fspan)?,
                "stages" => set_once(&mut stages, self.expect_u32("stages")?, "stages", fspan)?,
                "swizzle" => {
                    let (sw, sw_span) = self.expect_ident("swizzle mode")?;
                    let parsed = match sw.as_str() {
                        "none" => TiledGemmSwizzle::None,
                        "xor_128b" => TiledGemmSwizzle::Xor128B,
                        "pad_16b" => TiledGemmSwizzle::Pad16B,
                        "l2_raster" => TiledGemmSwizzle::L2Raster,
                        other => {
                            return Err(ParseError::new(
                                sw_span,
                                format!(
                                    "unknown swizzle `{other}`; expected `none`, `xor_128b`, `pad_16b`, or `l2_raster`"
                                ),
                            ));
                        }
                    };
                    set_once(&mut swizzle, parsed, "swizzle", fspan)?;
                }
                "fusion" | "output_fusion" => {
                    let (fu, fu_span) = self.expect_ident("output_fusion mode")?;
                    let parsed = match fu.as_str() {
                        "single" => OutputFusion::Single,
                        "dual_swiglu" => OutputFusion::DualSwiGlu,
                        "multi_concat" => OutputFusion::MultiConcat,
                        "lm_head" => OutputFusion::LmHead,
                        other => {
                            return Err(ParseError::new(
                                fu_span,
                                format!(
                                    "unknown output_fusion `{other}`; expected `single`, `dual_swiglu`, `multi_concat`, or `lm_head`"
                                ),
                            ));
                        }
                    };
                    set_once(&mut output_fusion, parsed, "fusion", fspan)?;
                }
                "trans_a" => {
                    set_once(&mut trans_a, self.expect_bool("trans_a")?, "trans_a", fspan)?;
                }
                "trans_b" => {
                    set_once(&mut trans_b, self.expect_bool("trans_b")?, "trans_b", fspan)?;
                }
                "accumulate" => set_once(
                    &mut accumulate,
                    self.expect_bool("accumulate")?,
                    "accumulate",
                    fspan,
                )?,
                "interleaved_scales" => set_once(
                    &mut interleaved_scales,
                    self.expect_bool("interleaved_scales")?,
                    "interleaved_scales",
                    fspan,
                )?,
                "scalar_outer_scale" => set_once(
                    &mut scalar_outer_scale,
                    self.expect_bool("scalar_outer_scale")?,
                    "scalar_outer_scale",
                    fspan,
                )?,
                "u32_dims" => set_once(
                    &mut u32_dims,
                    self.expect_bool("u32_dims")?,
                    "u32_dims",
                    fspan,
                )?,
                "strided_io" => set_once(
                    &mut strided_io,
                    self.expect_bool("strided_io")?,
                    "strided_io",
                    fspan,
                )?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `tiled_gemm` parameter `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;

        let mut epilogue_expr: Option<TileExpr> = None;
        if self.at(&TokenKind::LBrace) {
            self.bump();
            while !self.at(&TokenKind::RBrace) {
                let (kw, kw_span) = self.expect_ident("`epilogue` inside `tiled_gemm { ... }`")?;
                if kw != "epilogue" {
                    return Err(ParseError::new(
                        kw_span,
                        format!(
                            "unexpected member `{kw}` in `tiled_gemm` block; expected `epilogue`"
                        ),
                    ));
                }
                if epilogue_expr.is_some() {
                    return Err(ParseError::new(
                        kw_span,
                        "duplicate `epilogue` block inside `tiled_gemm`",
                    ));
                }
                self.expect(&TokenKind::LBrace)?;
                let mut local_vars = std::collections::BTreeSet::new();
                local_vars.insert("acc".to_owned());
                local_vars.insert("outer_scale".to_owned());
                let empty_loops = std::collections::BTreeSet::new();
                let expr = self.parse_tile_expr(scalar_params, &local_vars, &empty_loops)?;
                if self.at(&TokenKind::Semi) {
                    self.bump();
                }
                self.expect(&TokenKind::RBrace)?;
                epilogue_expr = Some(expr);
            }
            self.expect(&TokenKind::RBrace)?;
        } else {
            self.expect(&TokenKind::Semi)?;
        }

        let weight_enc = require_field(weight_enc, "weight", "tiled_gemm", block_span)?;
        Ok(TiledGemmSpec {
            m: require_field(m, "m", "tiled_gemm", block_span)?,
            n: require_field(n, "n", "tiled_gemm", block_span)?,
            k: require_field(k, "k", "tiled_gemm", block_span)?,
            bm: bm.unwrap_or(64),
            bn: bn.unwrap_or(64),
            bk: bk.unwrap_or(32),
            weight_enc,
            act_enc: act_enc.unwrap_or(QuantEncoding::Bf16),
            out_enc: out_enc.unwrap_or(QuantEncoding::Bf16),
            stages: stages.unwrap_or(2),
            swizzle: swizzle.unwrap_or_default(),
            output_fusion: output_fusion.unwrap_or_default(),
            trans_a: trans_a.unwrap_or(false),
            trans_b: trans_b.unwrap_or(true),
            accumulate: accumulate.unwrap_or(false),
            interleaved_scales: interleaved_scales.unwrap_or(false),
            scalar_outer_scale: scalar_outer_scale.unwrap_or(false),
            u32_dims: u32_dims.unwrap_or(false),
            strided_io: strided_io.unwrap_or(false),
            extra_params: Vec::new(),
            epilogue: epilogue_expr,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses composable `scan <kind>(...) { epilogue { <TileExpr> } }` blocks."
    )]
    fn parse_scan_block(
        &mut self,
        scalar_params: &std::collections::BTreeSet<String>,
    ) -> Result<ScanSpec, ParseError> {
        let (kind_kw, kind_span) =
            self.expect_ident("scan kind (`causal_conv1d`, `linear_recurrence`, or `delta_rule`)")?;
        let kind = match kind_kw.as_str() {
            "causal_conv1d" => ScanKind::CausalConv1d,
            "linear_recurrence" => ScanKind::LinearRecurrence,
            "delta_rule" => ScanKind::DeltaRule,
            other => {
                return Err(ParseError::new(
                    kind_span,
                    format!(
                        "unknown scan kind `{other}`; expected `causal_conv1d`, `linear_recurrence`, or `delta_rule`"
                    ),
                ));
            }
        };
        self.expect(&TokenKind::LParen)?;

        let mut mode: Option<ScanExecMode> = None;
        let mut kernel_size: Option<usize> = None;
        let mut dilation: Option<usize> = None;
        let mut state_enc: Option<QuantEncoding> = None;
        let mut householder_rank: Option<u32> = None;
        let mut nominal_channels: Option<usize> = None;
        let mut nominal_rows: Option<usize> = None;
        let mut input_buf: Option<String> = None;
        let mut weight_buf: Option<String> = None;
        let mut decay_buf: Option<String> = None;
        let mut state_buf: Option<String> = None;
        let mut output_buf: Option<String> = None;
        let mut hist_buf: Option<String> = None;
        let mut ptrs_buf: Option<String> = None;
        let mut slot_ids_buf: Option<String> = None;
        let mut branch_parent_buf: Option<String> = None;
        let mut channels_param: Option<String> = None;
        let mut rows_param: Option<String> = None;
        let mut batch_param: Option<String> = None;
        let mut window_param: Option<String> = None;
        let mut input_stride_param: Option<String> = None;
        let mut save_snapshots_param: Option<String> = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("scan parameter name")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "mode" => {
                    let (mkw, mspan) = self.expect_ident("scan mode")?;
                    let parsed = match mkw.as_str() {
                        "sequential" => ScanExecMode::Sequential,
                        "parallel" => {
                            let rpb = if self.at(&TokenKind::LParen) {
                                self.bump();
                                let v = self.expect_u32("rows_per_block")?;
                                self.expect(&TokenKind::RParen)?;
                                v
                            } else {
                                32
                            };
                            ScanExecMode::Parallel {
                                rows_per_block: rpb,
                            }
                        }
                        "update_state" => ScanExecMode::UpdateStateOnly,
                        "verify_history" => ScanExecMode::VerifyHistory,
                        "batch_indirect" => {
                            let by = if self.at(&TokenKind::LParen) {
                                self.bump();
                                let (axis, aspan) = self.expect_ident("batch axis (`y` or `x`)")?;
                                self.expect(&TokenKind::RParen)?;
                                match axis.as_str() {
                                    "y" => true,
                                    "x" => false,
                                    other => {
                                        return Err(ParseError::new(
                                            aspan,
                                            format!("expected `x` or `y`, found `{other}`"),
                                        ));
                                    }
                                }
                            } else {
                                true
                            };
                            ScanExecMode::BatchIndirect { batch_on_y: by }
                        }
                        "batch_verify_indirect" => {
                            let by = if self.at(&TokenKind::LParen) {
                                self.bump();
                                let (axis, aspan) = self.expect_ident("batch axis (`y` or `x`)")?;
                                self.expect(&TokenKind::RParen)?;
                                match axis.as_str() {
                                    "y" => true,
                                    "x" => false,
                                    other => {
                                        return Err(ParseError::new(
                                            aspan,
                                            format!("expected `x` or `y`, found `{other}`"),
                                        ));
                                    }
                                }
                            } else {
                                true
                            };
                            ScanExecMode::BatchVerifyIndirect { batch_on_y: by }
                        }
                        "in_place_snapshots" => ScanExecMode::InPlaceSnapshots,
                        "verify_record" => ScanExecMode::VerifyRecord,
                        "commit_replay" => ScanExecMode::CommitReplay,
                        "commit_replay_batch" => ScanExecMode::CommitReplayBatch,
                        "commit_replay_multi_slot" => ScanExecMode::CommitReplayMultiSlot,
                        other => {
                            return Err(ParseError::new(
                                mspan,
                                format!("unknown scan mode `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut mode, parsed, "mode", fspan)?;
                }
                "kernel_size" => set_once(
                    &mut kernel_size,
                    self.expect_usize("kernel_size")?,
                    "kernel_size",
                    fspan,
                )?,
                "dilation" => set_once(
                    &mut dilation,
                    self.expect_usize("dilation")?,
                    "dilation",
                    fspan,
                )?,
                "state_enc" => {
                    set_once(&mut state_enc, self.expect_encoding()?, "state_enc", fspan)?;
                }
                "householder_rank" => set_once(
                    &mut householder_rank,
                    self.expect_u32("householder_rank")?,
                    "householder_rank",
                    fspan,
                )?,
                "nominal_channels" => set_once(
                    &mut nominal_channels,
                    self.expect_usize("nominal_channels")?,
                    "nominal_channels",
                    fspan,
                )?,
                "nominal_rows" => set_once(
                    &mut nominal_rows,
                    self.expect_usize("nominal_rows")?,
                    "nominal_rows",
                    fspan,
                )?,
                "input" => set_once(
                    &mut input_buf,
                    self.expect_ident("input")?.0,
                    "input",
                    fspan,
                )?,
                "weight" => {
                    set_once(
                        &mut weight_buf,
                        self.expect_ident("weight")?.0,
                        "weight",
                        fspan,
                    )?;
                }
                "decay" => set_once(
                    &mut decay_buf,
                    self.expect_ident("decay")?.0,
                    "decay",
                    fspan,
                )?,
                "state" => set_once(
                    &mut state_buf,
                    self.expect_ident("state")?.0,
                    "state",
                    fspan,
                )?,
                "output" => {
                    set_once(
                        &mut output_buf,
                        self.expect_ident("output")?.0,
                        "output",
                        fspan,
                    )?;
                }
                "hist" => set_once(&mut hist_buf, self.expect_ident("hist")?.0, "hist", fspan)?,
                "ptrs" => set_once(&mut ptrs_buf, self.expect_ident("ptrs")?.0, "ptrs", fspan)?,
                "slot_ids" => set_once(
                    &mut slot_ids_buf,
                    self.expect_ident("slot_ids")?.0,
                    "slot_ids",
                    fspan,
                )?,
                "branch_parent" => set_once(
                    &mut branch_parent_buf,
                    self.expect_ident("branch_parent")?.0,
                    "branch_parent",
                    fspan,
                )?,
                "channels" => set_once(
                    &mut channels_param,
                    self.expect_ident("channels")?.0,
                    "channels",
                    fspan,
                )?,
                "rows" => set_once(&mut rows_param, self.expect_ident("rows")?.0, "rows", fspan)?,
                "batch" => {
                    set_once(
                        &mut batch_param,
                        self.expect_ident("batch")?.0,
                        "batch",
                        fspan,
                    )?;
                }
                "window" => set_once(
                    &mut window_param,
                    self.expect_ident("window")?.0,
                    "window",
                    fspan,
                )?,
                "input_stride" => set_once(
                    &mut input_stride_param,
                    self.expect_ident("input_stride")?.0,
                    "input_stride",
                    fspan,
                )?,
                "save_snapshots" => set_once(
                    &mut save_snapshots_param,
                    self.expect_ident("save_snapshots")?.0,
                    "save_snapshots",
                    fspan,
                )?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `scan {kind_kw}` parameter `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;

        let mut epilogue_expr: Option<TileExpr> = None;
        if self.at(&TokenKind::LBrace) {
            self.bump();
            while !self.at(&TokenKind::RBrace) {
                let (kw, kw_span) = self.expect_ident("`epilogue` inside `scan { ... }`")?;
                if kw != "epilogue" {
                    return Err(ParseError::new(
                        kw_span,
                        format!("unexpected member `{kw}` in `scan` block; expected `epilogue`"),
                    ));
                }
                if epilogue_expr.is_some() {
                    return Err(ParseError::new(
                        kw_span,
                        "duplicate `epilogue` block inside `scan`",
                    ));
                }
                self.expect(&TokenKind::LBrace)?;
                let mut local_vars = std::collections::BTreeSet::new();
                local_vars.insert("acc".to_owned());
                let empty_loops = std::collections::BTreeSet::new();
                let expr = self.parse_tile_expr(scalar_params, &local_vars, &empty_loops)?;
                if self.at(&TokenKind::Semi) {
                    self.bump();
                }
                self.expect(&TokenKind::RBrace)?;
                epilogue_expr = Some(expr);
            }
            self.expect(&TokenKind::RBrace)?;
        } else {
            self.expect(&TokenKind::Semi)?;
        }

        Ok(ScanSpec {
            params: Vec::new(),
            kind,
            mode: mode.unwrap_or_default(),
            kernel_size: kernel_size.unwrap_or(if kind == ScanKind::CausalConv1d { 4 } else { 1 }),
            dilation: dilation.unwrap_or(1),
            state_enc: state_enc.unwrap_or(QuantEncoding::F32),
            householder_rank: householder_rank.unwrap_or(1),
            nominal_channels: nominal_channels.unwrap_or(2048),
            nominal_rows: nominal_rows.unwrap_or(1),
            input_buf: require_field(input_buf, "input", "scan", kind_span)?,
            weight_buf,
            decay_buf,
            state_buf,
            output_buf,
            hist_buf,
            ptrs_buf,
            slot_ids_buf,
            branch_parent_buf,
            channels_param: require_field(channels_param, "channels", "scan", kind_span)?,
            rows_param,
            batch_param,
            window_param,
            input_stride_param,
            save_snapshots_param,
            epilogue: epilogue_expr,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses composable `attention_desc(...)` blocks across all orthogonal attention axes."
    )]
    fn parse_attention_desc_block(
        &mut self,
        block_span: Span,
    ) -> Result<AttentionSpec, ParseError> {
        self.expect(&TokenKind::LParen)?;
        let mut op: Option<AttentionOp> = None;
        let mut kv_enc: Option<QuantEncoding> = None;
        let mut pos_enc: Option<PosEncKind> = None;
        let mut mask: Option<AttentionMaskKind> = None;
        let mut qk_norm: Option<QkNormKind> = None;
        let mut output_gate: Option<OutputGateKind> = None;
        let mut batch_mode: Option<AttentionBatchMode> = None;
        let mut head_dim: Option<usize> = None;
        let mut num_q_heads: Option<usize> = None;
        let mut num_kv_heads: Option<usize> = None;
        let mut num_splits: Option<usize> = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("attention_desc parameter name")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "op" => {
                    let (kw, sp) = self.expect_ident("attention_desc op")?;
                    let parsed = match kw.as_str() {
                        "qk_norm_kv_append" => AttentionOp::QkNormKvAppend,
                        "gqa_attn" => AttentionOp::GqaAttn,
                        "gqa_splitk" => AttentionOp::GqaSplitk,
                        "splitk_reduce" => AttentionOp::SplitkReduce,
                        "dsa_kv_append" => AttentionOp::DsaKvAppend,
                        "mqa_attn" => AttentionOp::MqaAttn,
                        "dflash_qk_norm_kv_append" => AttentionOp::DflashQkNormKvAppend,
                        "dflash_block_attn" => AttentionOp::DflashBlockAttn,
                        "dsa_indexer_scores" => AttentionOp::DsaIndexerScores,
                        "dsa_idx_k_norm_append" => AttentionOp::DsaIdxKNormAppend,
                        "dsa_indexer_topk" => AttentionOp::DsaIndexerTopk,
                        "gqa_attn_sink" => AttentionOp::GqaAttnSink,
                        "rope_interleaved_partial" => AttentionOp::RopeInterleavedPartial,
                        "sparse_kv_attn_sink" => AttentionOp::SparseKvAttnSink,
                        "indexer_score" => AttentionOp::IndexerScore,
                        other => {
                            return Err(ParseError::new(
                                sp,
                                format!("unknown attention_desc op `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut op, parsed, "op", fspan)?;
                }
                "kv_enc" => set_once(&mut kv_enc, self.expect_encoding()?, "kv_enc", fspan)?,
                "pos_enc" => {
                    let (kw, sp) = self.expect_ident("pos_enc")?;
                    let parsed = match kw.as_str() {
                        "none" => PosEncKind::None,
                        "rope_half_split" => PosEncKind::RopeHalfSplit,
                        "rope_interleaved" => PosEncKind::RopeInterleaved,
                        other => {
                            return Err(ParseError::new(sp, format!("unknown pos_enc `{other}`")));
                        }
                    };
                    set_once(&mut pos_enc, parsed, "pos_enc", fspan)?;
                }
                "mask" => {
                    let (kw, sp) = self.expect_ident("mask")?;
                    let parsed = match kw.as_str() {
                        "causal" => AttentionMaskKind::Causal,
                        "sliding_window" => AttentionMaskKind::SlidingWindow,
                        "sparse_topk" => AttentionMaskKind::SparseTopK,
                        other => {
                            return Err(ParseError::new(sp, format!("unknown mask `{other}`")));
                        }
                    };
                    set_once(&mut mask, parsed, "mask", fspan)?;
                }
                "qk_norm" => {
                    let (kw, sp) = self.expect_ident("qk_norm")?;
                    let parsed = match kw.as_str() {
                        "none" => QkNormKind::None,
                        "weightless" => QkNormKind::Weightless,
                        "standard" => QkNormKind::Standard,
                        "one_plus_w" => QkNormKind::OnePlusW,
                        other => {
                            return Err(ParseError::new(sp, format!("unknown qk_norm `{other}`")));
                        }
                    };
                    set_once(&mut qk_norm, parsed, "qk_norm", fspan)?;
                }
                "output_gate" => {
                    let (kw, sp) = self.expect_ident("output_gate")?;
                    let parsed = match kw.as_str() {
                        "none" => OutputGateKind::None,
                        "sigmoid_gate" => OutputGateKind::SigmoidGate,
                        other => {
                            return Err(ParseError::new(
                                sp,
                                format!("unknown output_gate `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut output_gate, parsed, "output_gate", fspan)?;
                }
                "batch_mode" => {
                    let (kw, sp) = self.expect_ident("batch_mode")?;
                    let parsed = match kw.as_str() {
                        "single_slot" => AttentionBatchMode::SingleSlot,
                        "batched_indirect" => AttentionBatchMode::BatchedIndirect,
                        other => {
                            return Err(ParseError::new(
                                sp,
                                format!("unknown batch_mode `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut batch_mode, parsed, "batch_mode", fspan)?;
                }
                "head_dim" => {
                    set_once(
                        &mut head_dim,
                        self.expect_usize("head_dim")?,
                        "head_dim",
                        fspan,
                    )?;
                }
                "num_q_heads" => set_once(
                    &mut num_q_heads,
                    self.expect_usize("num_q_heads")?,
                    "num_q_heads",
                    fspan,
                )?,
                "num_kv_heads" => set_once(
                    &mut num_kv_heads,
                    self.expect_usize("num_kv_heads")?,
                    "num_kv_heads",
                    fspan,
                )?,
                "num_splits" => set_once(
                    &mut num_splits,
                    self.expect_usize("num_splits")?,
                    "num_splits",
                    fspan,
                )?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `attention_desc` parameter `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Semi)?;

        Ok(AttentionSpec {
            op: require_field(op, "op", "attention_desc", block_span)?,
            kv_enc: kv_enc.unwrap_or(QuantEncoding::Bf16),
            pos_enc: pos_enc.unwrap_or_default(),
            mask: mask.unwrap_or_default(),
            qk_norm: qk_norm.unwrap_or_default(),
            output_gate: output_gate.unwrap_or_default(),
            batch_mode: batch_mode.unwrap_or_default(),
            head_dim: head_dim.unwrap_or(128),
            num_q_heads: num_q_heads.unwrap_or(32),
            num_kv_heads: num_kv_heads.unwrap_or(2),
            num_splits: num_splits.unwrap_or(1),
            params: Vec::new(),
        })
    }

    fn parse_dflash_desc_block(&mut self, block_span: Span) -> Result<DflashSpec, ParseError> {
        self.expect(&TokenKind::LParen)?;
        let mut op: Option<DflashOp> = None;
        let mut act_enc: Option<QuantEncoding> = None;
        let mut logits_enc: Option<QuantEncoding> = None;
        let mut num_taps: Option<usize> = None;
        let mut max_top_k: Option<usize> = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("dflash_desc parameter name")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "op" => {
                    let (kw, sp) = self.expect_ident("dflash_desc op")?;
                    let parsed = match kw.as_str() {
                        "conv_apply" => DflashOp::ConvApply,
                        "topk_vocab" => DflashOp::TopkVocab,
                        "selector_score" => DflashOp::SelectorScore,
                        "pack_taps" => DflashOp::PackTaps,
                        "sample_topkp_verify" => DflashOp::SampleTopkpVerify,
                        other => {
                            return Err(ParseError::new(
                                sp,
                                format!("unknown dflash_desc op `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut op, parsed, "op", fspan)?;
                }
                "act_enc" => set_once(&mut act_enc, self.expect_encoding()?, "act_enc", fspan)?,
                "logits_enc" => {
                    set_once(
                        &mut logits_enc,
                        self.expect_encoding()?,
                        "logits_enc",
                        fspan,
                    )?;
                }
                "num_taps" => {
                    set_once(
                        &mut num_taps,
                        self.expect_usize("num_taps")?,
                        "num_taps",
                        fspan,
                    )?;
                }
                "max_top_k" => set_once(
                    &mut max_top_k,
                    self.expect_usize("max_top_k")?,
                    "max_top_k",
                    fspan,
                )?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `dflash_desc` parameter `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Semi)?;

        Ok(DflashSpec {
            op: require_field(op, "op", "dflash_desc", block_span)?,
            act_enc: act_enc.unwrap_or(QuantEncoding::Bf16),
            logits_enc: logits_enc.unwrap_or(QuantEncoding::F32),
            num_taps: num_taps.unwrap_or(5),
            max_top_k: max_top_k.unwrap_or(16),
            params: Vec::new(),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses all UtilityOp variants and derives canonical default encodings."
    )]
    fn parse_utility_desc_block(&mut self, block_span: Span) -> Result<UtilitySpec, ParseError> {
        self.expect(&TokenKind::LParen)?;
        let mut op: Option<UtilityOp> = None;
        let mut in_enc: Option<QuantEncoding> = None;
        let mut out_enc: Option<QuantEncoding> = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("utility_desc parameter name")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "op" => {
                    let (kw, sp) = self.expect_ident("utility_desc op")?;
                    let parsed = match kw.as_str() {
                        "embed_quant" => UtilityOp::EmbedQuant,
                        "argmax" => UtilityOp::Argmax,
                        "quant_act_nvfp4" => UtilityOp::QuantActNvfp4,
                        "quant_act_fp8_e4m3" => UtilityOp::QuantActFp8E4m3,
                        "quant_act_int8" => UtilityOp::QuantActInt8,
                        "embed_wide_init" => UtilityOp::EmbedWideInit,
                        "gemv_fp8" => UtilityOp::GemvFp8,
                        "linear_int8_dp4a" => UtilityOp::LinearInt8Dp4a,
                        "mamba2_conv1d_silu" => UtilityOp::Mamba2Conv1dSilu,
                        "mamba2_ssd_scan" => UtilityOp::Mamba2SsdScan,
                        "mamba_rmsnorm_gated" => UtilityOp::MambaRmsnormGated,
                        "attn_res_mix" => UtilityOp::AttnResMix,
                        "mhc_mix" => UtilityOp::MhcMix,
                        "conv1d_short" => UtilityOp::Conv1dShort,
                        "delta_rule_step" => UtilityOp::DeltaRuleStep,
                        "mhc_sinkhorn" => UtilityOp::MhcSinkhorn,
                        "mhc_pre" => UtilityOp::MhcPre,
                        "mhc_post" => UtilityOp::MhcPost,
                        "gated_stream_inject" => UtilityOp::GatedStreamInject,
                        "gemm_fp8_b32_ue8m0" => UtilityOp::GemmFp8B32Ue8m0,
                        "topk_f32_i32" => UtilityOp::TopkF32I32,
                        "quant_pack_nvfp4_b16" => UtilityOp::QuantPackNvfp4B16,
                        "gemv_int8_rowwise_f32" => UtilityOp::GemvInt8RowwiseF32,
                        "quant_nvfp4_to_absvq4d256" => UtilityOp::QuantNvfp4ToAbsvq4d256,
                        "quant_nvfp4_to_absvq4096" => UtilityOp::QuantNvfp4ToAbsvq4096,
                        "quant_nvfp4_to_absvq8d256" => UtilityOp::QuantNvfp4ToAbsvq8d256,
                        "quant_nvfp4_to_absvq8d16" => UtilityOp::QuantNvfp4ToAbsvq8d16,
                        "fwht256_bf16_to_f32" => UtilityOp::Fwht256Bf16ToF32,
                        "fwht256_bf16" => UtilityOp::Fwht256Bf16,
                        other => {
                            return Err(ParseError::new(
                                sp,
                                format!("unknown utility_desc op `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut op, parsed, "op", fspan)?;
                }
                "in_enc" => set_once(&mut in_enc, self.expect_encoding()?, "in_enc", fspan)?,
                "out_enc" => set_once(&mut out_enc, self.expect_encoding()?, "out_enc", fspan)?,
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `utility_desc` parameter `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Semi)?;

        let op_val = require_field(op, "op", "utility_desc", block_span)?;
        let default_in = match op_val {
            UtilityOp::Argmax | UtilityOp::MhcSinkhorn | UtilityOp::TopkF32I32 => {
                QuantEncoding::F32
            }
            UtilityOp::EmbedQuant
            | UtilityOp::QuantNvfp4ToAbsvq4d256
            | UtilityOp::QuantNvfp4ToAbsvq4096
            | UtilityOp::QuantNvfp4ToAbsvq8d256
            | UtilityOp::QuantNvfp4ToAbsvq8d16 => QuantEncoding::Nvfp4,
            UtilityOp::QuantActNvfp4
            | UtilityOp::QuantActFp8E4m3
            | UtilityOp::QuantActInt8
            | UtilityOp::QuantPackNvfp4B16
            | UtilityOp::EmbedWideInit
            | UtilityOp::GemvFp8
            | UtilityOp::LinearInt8Dp4a
            | UtilityOp::Mamba2Conv1dSilu
            | UtilityOp::Mamba2SsdScan
            | UtilityOp::MambaRmsnormGated
            | UtilityOp::AttnResMix
            | UtilityOp::MhcMix
            | UtilityOp::Conv1dShort
            | UtilityOp::DeltaRuleStep
            | UtilityOp::MhcPre
            | UtilityOp::MhcPost
            | UtilityOp::GatedStreamInject
            | UtilityOp::GemmFp8B32Ue8m0
            | UtilityOp::GemvInt8RowwiseF32
            | UtilityOp::Fwht256Bf16ToF32
            | UtilityOp::Fwht256Bf16 => QuantEncoding::Bf16,
        };
        let default_out = match op_val {
            UtilityOp::EmbedQuant
            | UtilityOp::GemvFp8
            | UtilityOp::LinearInt8Dp4a
            | UtilityOp::Mamba2Conv1dSilu
            | UtilityOp::Mamba2SsdScan
            | UtilityOp::MambaRmsnormGated
            | UtilityOp::AttnResMix
            | UtilityOp::MhcMix
            | UtilityOp::Conv1dShort
            | UtilityOp::DeltaRuleStep
            | UtilityOp::MhcPre
            | UtilityOp::MhcPost
            | UtilityOp::GatedStreamInject
            | UtilityOp::GemmFp8B32Ue8m0
            | UtilityOp::Fwht256Bf16 => QuantEncoding::Bf16,
            UtilityOp::Argmax => QuantEncoding::U32,
            UtilityOp::TopkF32I32 => QuantEncoding::I32,
            UtilityOp::QuantActNvfp4
            | UtilityOp::QuantPackNvfp4B16
            | UtilityOp::QuantNvfp4ToAbsvq4d256
            | UtilityOp::QuantNvfp4ToAbsvq4096
            | UtilityOp::QuantNvfp4ToAbsvq8d256
            | UtilityOp::QuantNvfp4ToAbsvq8d16 => QuantEncoding::Nvfp4,
            UtilityOp::QuantActFp8E4m3 => QuantEncoding::Fp8E4m3,
            UtilityOp::QuantActInt8 => QuantEncoding::Int8,
            UtilityOp::EmbedWideInit
            | UtilityOp::MhcSinkhorn
            | UtilityOp::GemvInt8RowwiseF32
            | UtilityOp::Fwht256Bf16ToF32 => QuantEncoding::F32,
        };
        Ok(UtilitySpec {
            op: op_val,
            in_enc: in_enc.unwrap_or(default_in),
            out_enc: out_enc.unwrap_or(default_out),
            params: Vec::new(),
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Parses all orthogonal moe_desc fields (op, weight, router, activation, dims, batch_mode)."
    )]
    fn parse_moe_desc_block(&mut self, block_span: Span) -> Result<MoeSpec, ParseError> {
        self.expect(&TokenKind::LParen)?;
        let mut op: Option<MoeOp> = None;
        let mut weight_enc: Option<MoeWeightEnc> = None;
        let mut router_mode: Option<MoeRouterMode> = None;
        let mut activation: Option<MoeActivation> = None;
        let mut act_enc: Option<QuantEncoding> = None;
        let mut out_enc: Option<QuantEncoding> = None;
        let mut num_experts: Option<usize> = None;
        let mut top_k: Option<usize> = None;
        let mut hidden_dim: Option<usize> = None;
        let mut intermediate_dim: Option<usize> = None;
        let mut batch_mode: Option<MoeBatchMode> = None;

        while !self.at(&TokenKind::RParen) {
            let (field, fspan) = self.expect_ident("moe_desc parameter name")?;
            self.expect(&TokenKind::Eq)?;
            match field.as_str() {
                "op" => {
                    let (kw, sp) = self.expect_ident("moe_desc op")?;
                    let parsed = match kw.as_str() {
                        "router_topk" => MoeOp::RouterTopK,
                        "expert_w1_act" => MoeOp::ExpertW1Act,
                        "expert_gate_up" => MoeOp::ExpertGateUp,
                        "expert_down_combine" => MoeOp::ExpertDownCombine,
                        "expert_group" => MoeOp::ExpertGroup,
                        "expert_csr_group" => MoeOp::ExpertCsrGroup,
                        other => {
                            return Err(ParseError::new(
                                sp,
                                format!("unknown moe_desc op `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut op, parsed, "op", fspan)?;
                }
                "weight" | "weight_enc" => {
                    let (kw, sp) = self.expect_ident("moe_desc weight")?;
                    let parsed = match kw.as_str() {
                        "bf16" => MoeWeightEnc::Bf16,
                        "fp8_e4m3" => MoeWeightEnc::Fp8E4m3,
                        "fp8_b128" => MoeWeightEnc::Fp8B128,
                        "mxfp8" => MoeWeightEnc::Mxfp8,
                        "mxfp4" => MoeWeightEnc::Mxfp4,
                        "nvfp4" => MoeWeightEnc::Nvfp4,
                        "nvfp4_pe" => MoeWeightEnc::Nvfp4Pe,
                        "int8" => MoeWeightEnc::Int8,
                        "absvq_256" => MoeWeightEnc::AbsVq256,
                        "absvq_8d256" => MoeWeightEnc::AbsVq8d256,
                        "absvq_4096" => MoeWeightEnc::AbsVq4096,
                        "absvq_4d256" => MoeWeightEnc::AbsVq4d256,
                        "absvq_8d16" => MoeWeightEnc::AbsVq8d16,
                        other => {
                            return Err(ParseError::new(
                                sp,
                                format!("unknown moe_desc weight encoding `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut weight_enc, parsed, "weight", fspan)?;
                }
                "router" | "router_mode" => {
                    let (kw, sp) = self.expect_ident("moe_desc router")?;
                    let parsed = match kw.as_str() {
                        "sigmoid_bias" => MoeRouterMode::SigmoidBias,
                        "softmax" => MoeRouterMode::Softmax,
                        "softmax_256" => MoeRouterMode::Softmax256,
                        "group_topk" => MoeRouterMode::GroupTopk,
                        other => {
                            return Err(ParseError::new(
                                sp,
                                format!("unknown moe_desc router `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut router_mode, parsed, "router", fspan)?;
                }
                "activation" => {
                    let (kw, sp) = self.expect_ident("moe_desc activation")?;
                    let parsed = match kw.as_str() {
                        "none" => MoeActivation::None,
                        "swiglu" => MoeActivation::SwiGlu,
                        "clamped_swiglu" => MoeActivation::ClampedSwiGlu,
                        "clamped_relu2" => MoeActivation::ClampedRelu2,
                        "relu2" => MoeActivation::Relu2,
                        other => {
                            return Err(ParseError::new(
                                sp,
                                format!("unknown moe_desc activation `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut activation, parsed, "activation", fspan)?;
                }
                "act" | "act_enc" => {
                    set_once(&mut act_enc, self.expect_encoding()?, "act_enc", fspan)?;
                }
                "out" | "out_enc" => {
                    set_once(&mut out_enc, self.expect_encoding()?, "out_enc", fspan)?;
                }
                "num_experts" => set_once(
                    &mut num_experts,
                    self.expect_usize("num_experts")?,
                    "num_experts",
                    fspan,
                )?,
                "top_k" => set_once(&mut top_k, self.expect_usize("top_k")?, "top_k", fspan)?,
                "hidden_dim" => set_once(
                    &mut hidden_dim,
                    self.expect_usize("hidden_dim")?,
                    "hidden_dim",
                    fspan,
                )?,
                "intermediate_dim" => set_once(
                    &mut intermediate_dim,
                    self.expect_usize("intermediate_dim")?,
                    "intermediate_dim",
                    fspan,
                )?,
                "batch_mode" => {
                    let (kw, sp) = self.expect_ident("moe_desc batch_mode")?;
                    let parsed = match kw.as_str() {
                        "token_parallel" => MoeBatchMode::TokenParallel,
                        "grouped" => MoeBatchMode::Grouped,
                        "csr" => MoeBatchMode::Csr,
                        other => {
                            return Err(ParseError::new(
                                sp,
                                format!("unknown moe_desc batch_mode `{other}`"),
                            ));
                        }
                    };
                    set_once(&mut batch_mode, parsed, "batch_mode", fspan)?;
                }
                other => {
                    return Err(ParseError::new(
                        fspan,
                        format!("unknown `moe_desc` parameter `{other}`"),
                    ));
                }
            }
            if self.at(&TokenKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Semi)?;

        Ok(MoeSpec {
            op: require_field(op, "op", "moe_desc", block_span)?,
            weight_enc: weight_enc.unwrap_or_default(),
            router_mode: router_mode.unwrap_or_default(),
            activation: activation.unwrap_or_default(),
            act_enc: act_enc.unwrap_or(QuantEncoding::Bf16),
            out_enc: out_enc.unwrap_or(QuantEncoding::Bf16),
            num_experts: num_experts.unwrap_or(512),
            top_k: top_k.unwrap_or(10),
            hidden_dim: hidden_dim.unwrap_or(768),
            intermediate_dim: intermediate_dim.unwrap_or(4096),
            batch_mode: batch_mode.unwrap_or_default(),
            params: Vec::new(),
        })
    }
}

fn set_once<T>(slot: &mut Option<T>, val: T, name: &str, span: Span) -> Result<(), ParseError> {
    if slot.is_some() {
        return Err(ParseError::new(span, format!("duplicate field `{name}`")));
    }
    *slot = Some(val);
    Ok(())
}

fn require_field<T>(
    slot: Option<T>,
    field: &str,
    container: &str,
    span: Span,
) -> Result<T, ParseError> {
    slot.ok_or_else(|| {
        ParseError::new(
            span,
            format!("missing required field `{field}` in `{container}`"),
        )
    })
}

fn parse_encoding(ident: &str, span: Span) -> Result<QuantEncoding, ParseError> {
    match ident {
        "f64" => Ok(QuantEncoding::F64),
        "f32" => Ok(QuantEncoding::F32),
        "bf16" => Ok(QuantEncoding::Bf16),
        "f16" => Ok(QuantEncoding::F16),
        "fp8_e4m3" => Ok(QuantEncoding::Fp8E4m3),
        "int8" | "i8" => Ok(QuantEncoding::Int8),
        "mxfp8" => Ok(QuantEncoding::Mxfp8),
        "nvfp4" => Ok(QuantEncoding::Nvfp4),
        "int4_g32" => Ok(QuantEncoding::Int4G32),
        "int4_g64" => Ok(QuantEncoding::Int4G64),
        "u8" => Ok(QuantEncoding::U8),
        "u16" => Ok(QuantEncoding::U16),
        "i32" => Ok(QuantEncoding::I32),
        "u32" => Ok(QuantEncoding::U32),
        "i64" => Ok(QuantEncoding::I64),
        "u64" => Ok(QuantEncoding::U64),
        other => Err(ParseError::new(
            span,
            format!(
                "unknown encoding `{other}`; expected `f64`, `f32`, `bf16`, `f16`, `fp8_e4m3`, `int8`, `mxfp8`, `nvfp4`, `int4_g32`, `int4_g64`, `u8`, `u16`, `i32`, `u32`, `i64`, or `u64`"
            ),
        )),
    }
}

fn is_arg_role_keyword(ident: &str) -> bool {
    matches!(
        ident,
        "weight" | "act" | "out" | "scratch" | "state" | "meta"
    )
}

const fn arg_role_keyword(role: ArgRole) -> &'static str {
    match role {
        ArgRole::ReadOnlyWeight => "weight",
        ArgRole::ActivationIn => "act",
        ArgRole::Output => "out",
        ArgRole::Scratch => "scratch",
        ArgRole::State => "state",
        ArgRole::Metadata => "meta",
    }
}

fn resolve_graph_type_ref(
    ty_ref: &GraphTypeRef,
    explicit_role: Option<ArgRole>,
    aliases: &BTreeMap<String, TypeAliasDef>,
    span: Span,
) -> Result<(Option<ArgRole>, TensorType, bool), ParseError> {
    let mut visiting = Vec::new();
    resolve_graph_type_ref_inner(ty_ref, explicit_role, aliases, span, &mut visiting)
}

fn resolve_graph_type_ref_inner(
    ty_ref: &GraphTypeRef,
    explicit_role: Option<ArgRole>,
    aliases: &BTreeMap<String, TypeAliasDef>,
    span: Span,
    visiting: &mut Vec<String>,
) -> Result<(Option<ArgRole>, TensorType, bool), ParseError> {
    match ty_ref {
        GraphTypeRef::Tensor(tt) => Ok((explicit_role, tt.clone(), false)),
        GraphTypeRef::Alias { name, args } => {
            if visiting.iter().any(|v| v == name) {
                return Err(ParseError::new(
                    span,
                    format!("cyclic `type` alias reference `{name}`"),
                ));
            }
            let Some(def) = aliases.get(name) else {
                return Err(ParseError::new(
                    span,
                    format!("unknown type alias `{name}`"),
                ));
            };
            if args.len() != def.params.len() {
                return Err(ParseError::new(
                    span,
                    format!(
                        "type alias `{name}` expects {} dimension argument(s), found {}",
                        def.params.len(),
                        args.len()
                    ),
                ));
            }
            visiting.push(name.clone());
            let (inner_role, inner_tt, _) =
                resolve_graph_type_ref_inner(&def.target, None, aliases, span, visiting)?;
            visiting.pop();

            let alias_role = match (def.role, inner_role) {
                (Some(r1), Some(r2)) if r1 != r2 => {
                    return Err(ParseError::new(
                        span,
                        format!(
                            "conflicting parameter roles `{}` and `{}` in type alias `{name}`",
                            arg_role_keyword(r1),
                            arg_role_keyword(r2)
                        ),
                    ));
                }
                (r1, r2) => r1.or(r2),
            };

            let (final_role, role_from_alias) = match (explicit_role, alias_role) {
                (Some(er), Some(ar)) if er != ar => {
                    return Err(ParseError::new(
                        span,
                        format!(
                            "conflicting parameter role `{}` with type alias `{name}` (role `{}`)",
                            arg_role_keyword(er),
                            arg_role_keyword(ar)
                        ),
                    ));
                }
                (Some(er), _) => (Some(er), false),
                (None, Some(ar)) => (Some(ar), true),
                (None, None) => (None, false),
            };

            let resolved_tt = if def.params.is_empty() {
                inner_tt
            } else {
                let mut sub = BTreeMap::new();
                for (p, a) in def.params.iter().zip(args.iter()) {
                    sub.insert(p.clone(), a.clone());
                }
                inner_tt.substitute(&sub)
            };
            Ok((final_role, resolved_tt, role_from_alias))
        }
    }
}

fn parse_arg_role(ident: &str, span: Span) -> Result<ArgRole, ParseError> {
    match ident {
        "weight" => Ok(ArgRole::ReadOnlyWeight),
        "act" => Ok(ArgRole::ActivationIn),
        "out" => Ok(ArgRole::Output),
        "scratch" => Ok(ArgRole::Scratch),
        "state" => Ok(ArgRole::State),
        "meta" => Ok(ArgRole::Metadata),
        other => Err(ParseError::new(
            span,
            format!(
                "unknown parameter role `{other}`; expected `weight`, `act`, `out`, `scratch`, `state`, `meta`, or `param`"
            ),
        )),
    }
}

pub(super) const fn default_read_only(role: ArgRole) -> bool {
    matches!(
        role,
        ArgRole::ReadOnlyWeight | ArgRole::ActivationIn | ArgRole::Metadata
    )
}

fn lam_scalar_to_c_type(ty: &str) -> &str {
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
            format!("unsupported TileProgram scalar parameter type `{other}`"),
        )),
    }
}
