//! Deterministic LL(1) / LALR(1) parser for Laminar's `.lam` kernel language.
//!
//! Parses one or more `kernel`, `graph`, `rewrite`, `type`, `prelude`, `template`, and `export`
//! items into [`LamModule`] / [`KernelProgram`] values with precise `line:col` [`ParseError`]
//! diagnostics.

mod descriptors;
mod graph;
mod kernel;
mod schedule;
mod tile_expr;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Component, Path, PathBuf},
};

use crate::dsl::{
    ArgRole, KernelArgSpec, KernelBody, KernelProgram, MemLayout, OccupancyContract, PdlPolicy,
    PdlTrigger, QuantEncoding, TileParam,
};

use super::{
    ParseError, Span,
    cursor::{TokenCursor, parse_arg_role, set_once},
    generics,
    graph_ast::{LamModule, PreludeDef, TypeAliasDef},
    lexer::{Token, TokenKind, tokenize},
    types::{DimExpr, DimParam, TensorType},
    v2::{self, V2Registry},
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
    Ok(parse_module_unresolved_with_spans(src, source_file)?.0)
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

fn parse_module_unresolved_with_spans(
    src: &str,
    source_file: Option<&str>,
) -> Result<(LamModule, Vec<(usize, Span)>), ParseError> {
    parse_module_unresolved_with_spans_v2(src, source_file, &V2Registry::default())
}

#[expect(
    clippy::too_many_lines,
    reason = "Top-level .lam module dispatcher handling mod/import/prelude/type/fn/codec/kernel/export/graph/rewrite."
)]
fn parse_module_unresolved_with_spans_v2(
    src: &str,
    source_file: Option<&str>,
    inherited_v2: &V2Registry,
) -> Result<(LamModule, Vec<(usize, Span)>), ParseError> {
    let tokens = tokenize(src)?;
    let mut parser = Parser::new(tokens, source_file.map(ToOwned::to_owned));
    parser.v2_registry = inherited_v2.clone();
    let mut module = LamModule::default();
    let mut prelude_spans: BTreeMap<String, Span> = BTreeMap::new();
    let mut fn_spans: BTreeMap<String, Span> = BTreeMap::new();
    let mut codec_spans: BTreeMap<String, Span> = BTreeMap::new();
    let mut template_spans: BTreeMap<String, Span> = BTreeMap::new();
    let mut deferred_exports: Vec<(generics::ExportItem, Span)> = Vec::new();
    let mut kernel_use_spans: Vec<(usize, Span)> = Vec::new();
    let mut known_kernel_names: BTreeSet<String> = BTreeSet::new();

    while !parser.at_eof() {
        let kw_pos = generics::skip_attr_tokens(&parser.tokens, parser.pos);
        if v2::is_fn_def_at(&parser.tokens, kw_pos) {
            let fn_span = parser.tokens[kw_pos].span;
            let def = v2::parse::parse_fn_def(&parser.tokens, &mut parser.pos, src)?;
            if fn_spans.insert(def.name.clone(), fn_span).is_some() {
                return Err(ParseError::new(
                    fn_span,
                    format!("duplicate top-level function `{}`", def.name),
                ));
            }
            parser.v2_registry.insert_fn(def.clone());
            module.functions.push(def);
            continue;
        }
        if v2::is_codec_def_at(&parser.tokens, kw_pos) {
            let codec_span = parser.tokens[kw_pos].span;
            let def = v2::parse::parse_codec_def(
                &parser.tokens,
                &mut parser.pos,
                src,
                &parser.v2_registry,
            )?;
            if codec_spans.insert(def.name.clone(), codec_span).is_some() {
                return Err(ParseError::new(
                    codec_span,
                    format!("duplicate top-level `codec` `{}`", def.name),
                ));
            }
            parser.v2_registry.insert_codec(def.clone());
            module.codecs.push(def);
            continue;
        }
        if generics::is_generic_kernel_at(&parser.tokens, kw_pos) {
            let tmpl_span = parser.tokens[kw_pos].span;
            let tmpl = generics::parse_kernel_template(&parser.tokens, &mut parser.pos, src)?;
            if template_spans
                .insert(tmpl.name.clone(), tmpl_span)
                .is_some()
            {
                return Err(ParseError::new(
                    tmpl_span,
                    format!("duplicate generic kernel template `{}`", tmpl.name),
                ));
            }
            module.kernel_templates.push(tmpl);
            continue;
        }
        if generics::is_export_item_at(&parser.tokens, kw_pos) {
            let exp_span = parser.tokens[kw_pos].span;
            let item = generics::parse_export_item(&parser.tokens, &mut parser.pos)?;
            module.exports.push(item.clone());
            deferred_exports.push((item, exp_span));
            continue;
        }
        let attrs = parser.parse_attrs()?;
        let tok = parser.peek().clone();
        match &tok.kind {
            TokenKind::Ident(kw) if kw == "import" => {
                reject_attrs_on(&attrs, "`import` directives", tok.span)?;
                parser.cur().bump();
                let (rel_path, _) = parser.cur().expect_string("import path")?;
                parser.cur().expect(&TokenKind::Semi)?;
                module.imports.push(rel_path);
            }
            TokenKind::Ident(kw) if kw == "mod" => {
                reject_attrs_on(&attrs, "`mod` declarations", tok.span)?;
                parser.cur().bump();
                let (mod_name, _) = parser.cur().expect_ident("module name")?;
                parser.cur().expect(&TokenKind::Semi)?;
                module.mods.push(mod_name);
            }
            TokenKind::Ident(kw) if kw == "prelude" => {
                reject_attrs_on(&attrs, "`prelude` definitions", tok.span)?;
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
                reject_attrs_on(&attrs, "`type` alias declarations", tok.span)?;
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
                let prog = parser.parse_kernel_with_attrs(attrs)?;
                known_kernel_names.insert(prog.name.clone());
                module.symbol_provenance.insert(
                    prog.name.clone(),
                    generics::SymbolProvenance {
                        name: prog.name.clone(),
                        entry_symbol: prog.entry_symbol.clone(),
                        file: source_file.map(ToOwned::to_owned),
                        line: tok.span.line,
                        col: tok.span.col,
                        template: None,
                        template_line: None,
                        bound_args: Vec::new(),
                    },
                );
                module.kernels.push(prog);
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
                        "expected `mod`, `import`, `prelude`, `type`, `fn`, `uniform fn`, `comptime fn`, `codec`, `kernel`, `export`, `for comptime`, `comptime if`, `graph`, or `rewrite`, found {}",
                        tok.kind.describe()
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
    let (mut module, kernel_use_spans) = parse_module_unresolved_with_spans(src, source_file)?;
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
        let (parsed, spans) = parse_module_unresolved_with_spans(src, Some(file))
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

fn prescan_mod_and_import_directives(src: &str) -> Result<(Vec<String>, Vec<String>), ParseError> {
    let tokens = tokenize(src)?;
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
    Ok((mods, imports))
}

fn load_imports_recursive<S: ImportSource>(
    source: &S,
    id: &S::Id,
    is_root: bool,
    state: &mut ImportLoaderState,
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
    let (mods, imports) = prescan_mod_and_import_directives(&src)
        .map_err(|err| ParseError::new(err.span, format!("{label}: {}", err.message)))?;

    if is_root {
        state.merged.mods.clone_from(&mods);
        state.merged.imports.clone_from(&imports);
    }

    state.visiting.push(key.clone());
    for mod_name in &mods {
        let target = source.resolve_mod(id, &label, mod_name)?;
        load_imports_recursive(source, &target, false, state)?;
    }
    for rel in &imports {
        let target = source.resolve_import(id, &label, rel)?;
        load_imports_recursive(source, &target, false, state)?;
    }
    state.visiting.pop();

    let inherited_v2 = V2Registry::from_items(&state.merged.functions, &state.merged.codecs);
    let (parsed, spans) = parse_module_unresolved_with_spans_v2(&src, Some(&label), &inherited_v2)
        .map_err(|err| ParseError::new(err.span, format!("{label}: {}", err.message)))?;

    state.visited.insert(key);
    state.merge_parsed(&label, parsed, spans)
}

/// Parses a `.lam` file from disk, recursively resolving `mod` / `import` without preludes.
pub fn parse_module_with_imports_unresolved(path: &Path) -> Result<LamModule, ParseError> {
    let mut state = ImportLoaderState::new();
    load_imports_recursive(&FsSource, &path.to_path_buf(), true, &mut state)?;
    Ok(state.merged)
}

/// Parses a `.lam` file from disk, recursively resolving `mod`, `import`, and `uses` preludes.
pub fn parse_module_with_imports(path: &Path) -> Result<LamModule, ParseError> {
    let mut state = ImportLoaderState::new();
    load_imports_recursive(&FsSource, &path.to_path_buf(), true, &mut state)?;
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
    let mut state = ImportLoaderState::new();
    load_imports_recursive(
        &VfsSource(lookup, std::marker::PhantomData),
        &entry_path.to_owned(),
        true,
        &mut state,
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

pub(super) struct Parser {
    pub(super) tokens: Vec<Token>,
    pub(super) pos: usize,
    pub(super) source_file: Option<String>,
    pub(super) module_type_aliases: BTreeMap<String, TypeAliasDef>,
    pub(super) v2_registry: V2Registry,
}

#[derive(Default)]
pub(super) struct KernelAttrs {
    pub(super) doc: Option<String>,
    pub(super) entry: Option<String>,
    pub(super) op_doc: Option<String>,
    pub(super) pdl: Option<PdlPolicy>,
    pub(super) occupancy: Option<OccupancyContract>,
}

impl KernelAttrs {
    const fn has_any(&self) -> bool {
        self.doc.is_some()
            || self.entry.is_some()
            || self.op_doc.is_some()
            || self.pdl.is_some()
            || self.occupancy.is_some()
    }
}

pub(super) struct ParsedParams {
    pub(super) args: Vec<KernelArgSpec>,
    pub(super) scalar_params: Vec<(String, String)>,
    pub(super) param_order: Vec<bool>,
    pub(super) raw_order: Vec<bool>,
}

impl Parser {
    fn new(tokens: Vec<Token>, source_file: Option<String>) -> Self {
        Self {
            tokens,
            pos: 0,
            source_file,
            module_type_aliases: BTreeMap::new(),
            v2_registry: V2Registry::default(),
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

    /// Parses positional or `key = value` call arguments inside `(...)` (caller consumes `(` and `)`).
    pub(super) fn parse_call_args(
        &mut self,
        what: &str,
        span: Span,
        positional_keys: &[&str],
        mut handle: impl FnMut(&mut Self, &str, Span) -> Result<(), ParseError>,
    ) -> Result<(), ParseError> {
        let mut pos_idx = 0usize;
        while !self.at(&TokenKind::RParen) {
            if matches!(&self.peek().kind, TokenKind::Ident(_))
                && self.peek_next().kind == TokenKind::Eq
            {
                let (key, kspan) = self.cur().expect_ident(what)?;
                self.cur().expect(&TokenKind::Eq)?;
                handle(self, &key, kspan)?;
            } else {
                let &key = positional_keys.get(pos_idx).ok_or_else(|| {
                    ParseError::new(
                        span,
                        format!(
                            "`{what}` expects at most {} argument(s)",
                            positional_keys.len()
                        ),
                    )
                })?;
                handle(self, key, span)?;
                pos_idx += 1;
            }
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

    fn parse_attrs(&mut self) -> Result<KernelAttrs, ParseError> {
        let mut attrs = KernelAttrs::default();
        while self.at(&TokenKind::Hash) {
            self.cur().bump();
            self.cur().expect(&TokenKind::LBracket)?;
            let (attr_name, attr_span) = self.cur().expect_ident("attribute name")?;
            match attr_name.as_str() {
                "doc" | "entry" | "op_doc" => {
                    self.cur().expect(&TokenKind::LParen)?;
                    let (s, _) = self.cur().expect_string(&format!("{attr_name} string"))?;
                    self.cur().expect(&TokenKind::RParen)?;
                    let slot = match attr_name.as_str() {
                        "doc" => &mut attrs.doc,
                        "entry" => &mut attrs.entry,
                        _ => &mut attrs.op_doc,
                    };
                    if slot.is_some() {
                        return Err(ParseError::new(
                            attr_span,
                            format!("duplicate `#[{attr_name}(...)]` attribute"),
                        ));
                    }
                    *slot = Some(s);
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
            self.cur().expect(&TokenKind::RBracket)?;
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
        self.cur().bump();
        let (mut enabled, mut wait, mut trigger) = (None, None, None);
        self.parse_kv_until_rparen("pdl option", |p, key, kspan| {
            match key {
                "enabled" => set_once(&mut enabled, p.cur().expect_bool("pdl enabled")?, "enabled", kspan)?,
                "wait_after_preload" => set_once(
                    &mut wait,
                    p.cur().expect_bool("wait_after_preload")?,
                    "wait_after_preload",
                    kspan,
                )?,
                "trigger" => set_once(&mut trigger, p.parse_pdl_trigger()?, "trigger", kspan)?,
                other => {
                    return Err(ParseError::new(
                        kspan,
                        format!(
                            "unknown `#[pdl]` option `{other}`; expected `enabled`, `wait_after_preload`, or `trigger`"
                        ),
                    ));
                }
            }
            Ok(())
        })?;
        self.cur().expect(&TokenKind::RParen)?;
        if let Some(v) = enabled {
            policy.enabled = v;
        }
        if let Some(v) = wait {
            policy.wait_after_preload = v;
        }
        if let Some(v) = trigger {
            policy.trigger = v;
        }
        Ok(policy)
    }

    fn parse_pdl_trigger(&mut self) -> Result<PdlTrigger, ParseError> {
        let (ident, span) = self.cur().expect_ident("pdl trigger")?;
        match ident.as_str() {
            "none" => Ok(PdlTrigger::None),
            "before_epilogue" => Ok(PdlTrigger::BeforeEpilogue),
            "after_store" => Ok(PdlTrigger::AfterStore),
            "early_stage" => {
                self.cur().expect(&TokenKind::LParen)?;
                let stage = self.cur().expect_u8("early_stage index")?;
                self.cur().expect(&TokenKind::RParen)?;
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
        self.cur().expect(&TokenKind::LParen)?;
        let (mut blocks, mut regs, mut spills, mut smem, mut carveout) =
            (None, None, None, None, None);
        self.parse_kv_until_rparen("occupancy field", |p, key, kspan| {
            match key {
                "min_blocks" => {
                    set_once(&mut blocks, p.cur().expect_u32("min_blocks")?, "min_blocks", kspan)?;
                }
                "max_regs" => {
                    let v = if p.cur().at_ident("none") {
                        p.cur().bump();
                        None
                    } else {
                        Some(p.cur().expect_u32("max_regs")?)
                    };
                    set_once(&mut regs, v, "max_regs", kspan)?;
                }
                "max_spills" => {
                    set_once(&mut spills, p.cur().expect_u32("max_spills")?, "max_spills", kspan)?;
                }
                "max_smem" => {
                    set_once(&mut smem, p.cur().expect_usize("max_smem")?, "max_smem", kspan)?;
                }
                "smem_carveout" => {
                    let v = if p.cur().at_ident("none") {
                        p.cur().bump();
                        None
                    } else {
                        Some(p.cur().expect_u32("smem_carveout")?)
                    };
                    set_once(&mut carveout, v, "smem_carveout", kspan)?;
                }
                other => {
                    return Err(ParseError::new(
                        kspan,
                        format!(
                            "unknown `#[occupancy]` field `{other}`; expected `min_blocks`, `max_regs`, `max_spills`, `max_smem`, or `smem_carveout`"
                        ),
                    ));
                }
            }
            Ok(())
        })?;
        self.cur().expect(&TokenKind::RParen)?;
        if let Some(v) = blocks {
            contract.min_blocks_per_sm = v;
        }
        if let Some(v) = regs {
            contract.max_registers = v;
        }
        if let Some(v) = spills {
            contract.max_spills = v;
        }
        if let Some(v) = smem {
            contract.max_dynamic_smem = v;
        }
        if let Some(v) = carveout {
            contract.smem_carveout = v;
        }
        Ok(contract)
    }

    pub(super) fn parse_param_list(&mut self) -> Result<ParsedParams, ParseError> {
        self.cur().expect(&TokenKind::LParen)?;
        let mut args = Vec::new();
        let mut scalars = Vec::new();
        let mut raw_order = Vec::new();
        while !self.at(&TokenKind::RParen) {
            let (role_kw, role_span) = self.cur().expect_ident(
                "parameter role (`weight`, `act`, `out`, `scratch`, `state`, `meta`, or `param`)",
            )?;
            if role_kw == "param" {
                let (pname, _) = self.cur().expect_ident("scalar parameter name")?;
                self.cur().expect(&TokenKind::Colon)?;
                let pty = self.parse_scalar_type()?;
                scalars.push((pty, pname));
                raw_order.push(false);
            } else {
                let role = parse_arg_role(&role_kw, role_span)?;
                let mut read_only = default_read_only(role);
                let mut layout = MemLayout::RowMajor;
                if self.at(&TokenKind::LParen) {
                    self.cur().bump();
                    while !self.at(&TokenKind::RParen) {
                        let (m, m_span) = self.cur().expect_ident("argument modifier")?;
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
                            self.cur().bump();
                        } else {
                            break;
                        }
                    }
                    self.cur().expect(&TokenKind::RParen)?;
                }
                let (aname, _) = self.cur().expect_ident("argument name")?;
                self.cur().expect(&TokenKind::Colon)?;
                let (encoding, shape) = self.parse_buffer_type_spec()?;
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
                self.cur().bump();
            } else {
                break;
            }
        }
        self.cur().expect(&TokenKind::RParen)?;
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

    fn parse_buffer_type_spec(
        &mut self,
    ) -> Result<(QuantEncoding, Option<Vec<DimExpr>>), ParseError> {
        if self.cur().at_ident("Tensor") {
            let tt = self.parse_tensor_type()?;
            return Ok((tt.dtype, Some(tt.shape)));
        }
        let enc = self.expect_encoding()?;
        let shape = if self.at(&TokenKind::LBracket) {
            self.cur().bump();
            let mut dims = Vec::new();
            while !self.at(&TokenKind::RBracket) {
                dims.push(self.cur().parse_dim_expr()?);
                if self.at(&TokenKind::Comma) {
                    self.cur().bump();
                } else {
                    break;
                }
            }
            self.cur().expect(&TokenKind::RBracket)?;
            Some(dims)
        } else {
            None
        };
        Ok((enc, shape))
    }

    fn parse_scalar_type(&mut self) -> Result<String, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(s) => {
                self.cur().bump();
                Ok(lam_scalar_to_c_type(&s).to_owned())
            }
            TokenKind::String(s) => {
                self.cur().bump();
                Ok(s)
            }
            _ => Err(ParseError::new(
                tok.span,
                format!("expected scalar type, found {}", tok.kind.describe()),
            )),
        }
    }

    pub(super) fn parse_dim_params(&mut self) -> Result<Vec<DimParam>, ParseError> {
        self.cur().expect(&TokenKind::Lt)?;
        let mut params = Vec::new();
        while !self.at(&TokenKind::Gt) {
            let (name, _) = self.cur().expect_ident("symbolic dimension name")?;
            self.cur().expect(&TokenKind::Colon)?;
            self.cur().expect_keyword("dim")?;
            let default = if self.at(&TokenKind::Eq) {
                self.cur().bump();
                Some(self.cur().expect_u64("dimension default value")?.0)
            } else {
                None
            };
            params.push(DimParam { name, default });
            if self.at(&TokenKind::Comma) {
                self.cur().bump();
            } else {
                break;
            }
        }
        self.cur().expect(&TokenKind::Gt)?;
        Ok(params)
    }

    pub(super) fn parse_tensor_type(&mut self) -> Result<TensorType, ParseError> {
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
