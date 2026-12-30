//! Built-in Language Server Protocol (`laminar lsp`) over stdio JSON-RPC 2.0.
//!
//! Zero external async or LSP crate dependencies: reuses `laminar-core`'s real `.lam` lexer,
//! parser, `comptime` monomorphizer, `typecheck_module`, `BlockIr` 4-pass verifier, and
//! `format_lam_module` directly so every diagnostic, hover, go-to-definition, workspace symbol
//! search, and formatting result is 100% consistent with `laminar check` and `laminar fmt`.

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs,
    io::{self, BufRead},
    path::{Path, PathBuf},
};

use anyhow::{Context as _, Result};
use clap::Command;
use laminar_core::{
    dsl::try_lower_to_block_ir,
    lang::{
        format_lam_module,
        host::HostProgram,
        lexer::{TokenKind, tokenize},
        parse_lam_module_unresolved, typecheck_module,
    },
};
use serde_json::{Value, json};

use super::symbols_expand::{SymbolEntry, collect_lam_files, matches_pattern, symbols_from_module};

/// Semantic token legend indices shared between `initialize` capabilities and
/// `textDocument/semanticTokens/full`.
const SEM_TOKEN_TYPES: &[&str] = &[
    "keyword", // 0: kernel, graph, map, reduce_rows, if, else, for, let, mut, return, mod, import, schedule
    "macro",   // 1: comptime, export, ident (compile-time metaprogramming stands out visually!)
    "type",    // 2: bf16, f16, f32, fp8_e4m3, nvfp4, dtype, dim, Tensor, ...
    "parameter", // 3: act, weight, out, state, meta, param (buffer roles & scalar param keyword)
    "function", // 4: kernel/template names & builtin math functions (silu, rsqrt, round_to, ...)
    "number",  // 5: int & float literals
    "string",  // 6: string literals
    "operator", // 7: arithmetic / comparison / logical operators
];

pub(crate) fn lsp_command() -> Command {
    Command::new("lsp").about(
        "Run the Laminar .lam Language Server (LSP) over stdio (diagnostics, hover, go-to-def, workspace symbols, semantic tokens, formatting)",
    )
}

pub(crate) fn run_lsp() -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    let mut server = LspServer::new();
    server.run_loop(&mut reader, &mut writer)
}

#[derive(Default)]
struct LspServer {
    workspace_roots: Vec<PathBuf>,
    open_docs: BTreeMap<String, String>,
    shutdown_requested: bool,
}

impl LspServer {
    fn new() -> Self {
        Self::default()
    }

    fn run_loop<R: BufRead, W: io::Write>(&mut self, reader: &mut R, writer: &mut W) -> Result<()> {
        while let Some(msg) = read_lsp_message(reader)? {
            let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
            let id = msg.get("id").cloned();
            let params = msg.get("params").cloned().unwrap_or(Value::Null);

            if method == "exit" {
                break;
            }
            if let Some(req_id) = id {
                let result = self.handle_request(method, &params);
                let payload = json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": result,
                });
                write_lsp_message(writer, &payload)?;
            } else {
                let notifications = self.handle_notification(method, &params);
                for notif in notifications {
                    write_lsp_message(writer, &notif)?;
                }
            }
        }
        Ok(())
    }

    fn handle_request(&mut self, method: &str, params: &Value) -> Value {
        match method {
            "initialize" => {
                self.workspace_roots = extract_workspace_roots(params);
                json!({
                    "capabilities": {
                        "textDocumentSync": 1,
                        "hoverProvider": true,
                        "definitionProvider": true,
                        "documentSymbolProvider": true,
                        "workspaceSymbolProvider": true,
                        "documentFormattingProvider": true,
                        "semanticTokensProvider": {
                            "legend": {
                                "tokenTypes": SEM_TOKEN_TYPES,
                                "tokenModifiers": []
                            },
                            "full": true
                        }
                    },
                    "serverInfo": {
                        "name": "laminar-lsp",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                })
            }
            "shutdown" => {
                self.shutdown_requested = true;
                Value::Null
            }
            "textDocument/hover" => self.handle_hover(params),
            "textDocument/definition" => self.handle_definition(params),
            "textDocument/documentSymbol" => self.handle_document_symbols(params),
            "workspace/symbol" => self.handle_workspace_symbols(params),
            "textDocument/formatting" => self.handle_formatting(params),
            "textDocument/semanticTokens/full" => self.handle_semantic_tokens(params),
            _ => Value::Null,
        }
    }

    fn handle_notification(&mut self, method: &str, params: &Value) -> Vec<Value> {
        match method {
            "textDocument/didOpen" => {
                if let (Some(uri), Some(text)) = (
                    params.pointer("/textDocument/uri").and_then(Value::as_str),
                    params.pointer("/textDocument/text").and_then(Value::as_str),
                ) {
                    self.open_docs.insert(uri.to_owned(), text.to_owned());
                    return vec![publish_diagnostics(uri, text)];
                }
            }
            "textDocument/didChange" => {
                if let (Some(uri), Some(text)) = (
                    params.pointer("/textDocument/uri").and_then(Value::as_str),
                    params
                        .pointer("/contentChanges/0/text")
                        .and_then(Value::as_str),
                ) {
                    self.open_docs.insert(uri.to_owned(), text.to_owned());
                    return vec![publish_diagnostics(uri, text)];
                }
            }
            "textDocument/didSave" => {
                if let Some(uri) = params.pointer("/textDocument/uri").and_then(Value::as_str)
                    && let Some(text) = self.doc_text(uri)
                {
                    return vec![publish_diagnostics(uri, &text)];
                }
            }
            "textDocument/didClose" => {
                if let Some(uri) = params.pointer("/textDocument/uri").and_then(Value::as_str) {
                    self.open_docs.remove(uri);
                    return vec![json!({
                        "jsonrpc": "2.0",
                        "method": "textDocument/publishDiagnostics",
                        "params": { "uri": uri, "diagnostics": [] }
                    })];
                }
            }
            _ => {}
        }
        Vec::new()
    }

    fn doc_text(&self, uri: &str) -> Option<String> {
        if let Some(text) = self.open_docs.get(uri) {
            return Some(text.clone());
        }
        uri_to_path(uri).and_then(|p| fs::read_to_string(p).ok())
    }

    fn all_workspace_symbols(&self) -> Vec<(String, SymbolEntry)> {
        let mut out = Vec::new();
        let mut covered_uris = std::collections::BTreeSet::new();

        for (uri, text) in &self.open_docs {
            covered_uris.insert(uri.clone());
            let label = uri_label(uri);
            if let Ok(module) = parse_lam_module_unresolved(text, Some(&label)) {
                for entry in symbols_from_module(&module, Some(&label), true) {
                    out.push((uri.clone(), entry));
                }
            }
        }

        if let Ok(files) = collect_lam_files(&self.workspace_roots) {
            for path in files {
                let uri = path_to_uri(&path);
                if covered_uris.contains(&uri) {
                    continue;
                }
                if let Ok(text) = fs::read_to_string(&path)
                    && let Ok(module) =
                        parse_lam_module_unresolved(&text, Some(&path.display().to_string()))
                {
                    let label = path.display().to_string();
                    for entry in symbols_from_module(&module, Some(&label), true) {
                        out.push((uri.clone(), entry));
                    }
                }
            }
        }
        out
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Dispatches hover across comptime expansion sites, generic templates, concrete kernels, and builtins."
    )]
    fn handle_hover(&self, params: &Value) -> Value {
        let Some(uri) = params.pointer("/textDocument/uri").and_then(Value::as_str) else {
            return Value::Null;
        };
        let Some(line0) = params
            .pointer("/position/line")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
        else {
            return Value::Null;
        };
        let Some(col0) = params
            .pointer("/position/character")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
        else {
            return Value::Null;
        };
        let Some(text) = self.doc_text(uri) else {
            return Value::Null;
        };
        let line1 = line0 + 1;

        // 1. Check if hovering on an `export` / `for comptime` line in this file.
        let label = uri_label(uri);
        if let Ok(module) = parse_lam_module_unresolved(&text, Some(&label)) {
            let expanded_here: Vec<&laminar_core::lang::SymbolProvenance> = module
                .symbol_provenance
                .values()
                .filter(|p| p.line == line1 && p.template.is_some())
                .collect();
            if !expanded_here.is_empty() {
                let mut md = format!(
                    "**`comptime` expansion** ({} kernel{}):\n\n```lam\n",
                    expanded_here.len(),
                    if expanded_here.len() == 1 { "" } else { "s" }
                );
                for prov in expanded_here.iter().take(16) {
                    let args: Vec<&str> = prov.bound_args.iter().map(|(_, v)| v.as_str()).collect();
                    let tmpl = prov.template.as_deref().unwrap_or("");
                    let _ = writeln!(md, "{}  // {}<{}>", prov.name, tmpl, args.join(", "));
                }
                if expanded_here.len() > 16 {
                    let _ = writeln!(md, "// ... and {} more", expanded_here.len() - 16);
                }
                md.push_str("```");
                return hover_markdown(&md);
            }

            if let Some(word) = word_at_position(&text, line0, col0) {
                // 2. Hover on a generic kernel template name.
                if let Some(tmpl) = module.kernel_templates.iter().find(|t| t.name == word) {
                    let params_str: Vec<String> = tmpl
                        .params
                        .iter()
                        .map(|p| format!("{}: {}", p.name, p.kind.display_label()))
                        .collect();
                    let instances: Vec<&str> = module
                        .symbol_provenance
                        .values()
                        .filter(|p| p.template.as_deref() == Some(tmpl.name.as_str()))
                        .map(|p| p.name.as_str())
                        .collect();
                    let mut md = format!(
                        "**Generic Kernel Template** `{}<{}>`\n\nExports **{}** concrete kernel(s)",
                        tmpl.name,
                        params_str.join(", "),
                        instances.len()
                    );
                    if !instances.is_empty() {
                        md.push_str(":\n```text\n");
                        for name in instances.iter().take(12) {
                            md.push_str(name);
                            md.push('\n');
                        }
                        if instances.len() > 12 {
                            let _ = writeln!(md, "... (+{} more)", instances.len() - 12);
                        }
                        md.push_str("```");
                    }
                    return hover_markdown(&md);
                }

                // 3. Hover on a concrete or monomorphized kernel name.
                if let Some(prog) = module
                    .kernels
                    .iter()
                    .find(|k| k.name == word || k.entry_symbol.as_deref() == Some(word.as_str()))
                {
                    let mut md = format!(
                        "**Kernel** `{}`\n\n- threads: `{}` | min_blocks: `{}` | max_spills: `{}`",
                        prog.name,
                        prog.schedule.block_threads,
                        prog.schedule.occupancy.min_blocks_per_sm,
                        prog.schedule.occupancy.max_spills,
                    );
                    if !prog.description.is_empty() {
                        md.push_str("\n\n");
                        md.push_str(&prog.description);
                    }
                    return hover_markdown(&md);
                }
            }
        }

        // 4. Built-in keyword / dtype hover.
        if let Some(word) = word_at_position(&text, line0, col0)
            && let Some(doc) = builtin_hover_doc(&word)
        {
            return hover_markdown(doc);
        }

        Value::Null
    }

    fn handle_definition(&self, params: &Value) -> Value {
        let Some(uri) = params.pointer("/textDocument/uri").and_then(Value::as_str) else {
            return Value::Null;
        };
        let Some(line0) = params
            .pointer("/position/line")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
        else {
            return Value::Null;
        };
        let Some(col0) = params
            .pointer("/position/character")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
        else {
            return Value::Null;
        };
        let Some(text) = self.doc_text(uri) else {
            return Value::Null;
        };
        let Some(word) = word_at_position(&text, line0, col0) else {
            return Value::Null;
        };

        // 1. Check `mod <word>;` navigation to sibling file.
        if let Some(cur_line) = text.lines().nth(line0)
            && cur_line.trim_start().starts_with("mod ")
            && let Some(cur_path) = uri_to_path(uri)
            && let Some(dir) = cur_path.parent()
        {
            for cand in [
                dir.join(format!("{word}.lam")),
                dir.join(&word).join("mod.lam"),
            ] {
                if cand.is_file() {
                    return location_json(&path_to_uri(&cand), 0, 0);
                }
            }
        }

        // 2. Check current file templates & kernels first.
        let label = uri_label(uri);
        if let Ok(module) = parse_lam_module_unresolved(&text, Some(&label)) {
            if let Some(tmpl) = module.kernel_templates.iter().find(|t| t.name == word) {
                return location_json(uri, tmpl.start_line.saturating_sub(1), 0);
            }
            if let Some(prov) = module.symbol_provenance.get(&word) {
                return location_json(uri, prov.line.saturating_sub(1), prov.col.saturating_sub(1));
            }
        }

        // 3. Fallback: search entire workspace (finds generated comptime symbols too).
        for (sym_uri, entry) in self.all_workspace_symbols() {
            if entry.name == word || entry.entry_symbol.as_deref() == Some(word.as_str()) {
                return location_json(
                    &sym_uri,
                    entry.line.saturating_sub(1),
                    entry.col.saturating_sub(1),
                );
            }
        }
        Value::Null
    }

    fn handle_document_symbols(&self, params: &Value) -> Value {
        let Some(uri) = params.pointer("/textDocument/uri").and_then(Value::as_str) else {
            return Value::Array(Vec::new());
        };
        let Some(text) = self.doc_text(uri) else {
            return Value::Array(Vec::new());
        };
        let label = uri_label(uri);
        let Ok(module) = parse_lam_module_unresolved(&text, Some(&label)) else {
            return Value::Array(Vec::new());
        };
        let symbols: Vec<Value> = symbols_from_module(&module, Some(&label), true)
            .into_iter()
            .map(|entry| symbol_info_json(uri, &entry))
            .collect();
        Value::Array(symbols)
    }

    fn handle_workspace_symbols(&self, params: &Value) -> Value {
        let query = params.get("query").and_then(Value::as_str).unwrap_or("");
        let symbols: Vec<Value> = self
            .all_workspace_symbols()
            .into_iter()
            .filter(|(_, e)| {
                matches_pattern(&e.name, query)
                    || e.entry_symbol
                        .as_deref()
                        .is_some_and(|s| matches_pattern(s, query))
                    || e.template
                        .as_deref()
                        .is_some_and(|t| matches_pattern(t, query))
            })
            .take(256)
            .map(|(uri, entry)| symbol_info_json(&uri, &entry))
            .collect();
        Value::Array(symbols)
    }

    fn handle_formatting(&self, params: &Value) -> Value {
        let Some(uri) = params.pointer("/textDocument/uri").and_then(Value::as_str) else {
            return Value::Array(Vec::new());
        };
        let Some(text) = self.doc_text(uri) else {
            return Value::Array(Vec::new());
        };
        let label = uri_label(uri);
        let formatted = match parse_lam_module_unresolved(&text, Some(&label)) {
            Ok(module) => format_lam_module(&module),
            // The experimental printer cannot yet preserve comments.
            Err(_) if !text.contains("//") && !text.contains("/*") => {
                let Ok(program) = HostProgram::parse(&text, "main") else {
                    return Value::Array(Vec::new());
                };
                program.to_string()
            }
            Err(_) => return Value::Array(Vec::new()),
        };
        if formatted == text {
            return Value::Array(Vec::new());
        }
        let end_line = text.lines().count();
        json!([{
            "range": {
                "start": { "line": 0, "character": 0 },
                "end": { "line": end_line, "character": 0 }
            },
            "newText": formatted
        }])
    }

    fn handle_semantic_tokens(&self, params: &Value) -> Value {
        let Some(uri) = params.pointer("/textDocument/uri").and_then(Value::as_str) else {
            return json!({ "data": [] });
        };
        let Some(text) = self.doc_text(uri) else {
            return json!({ "data": [] });
        };
        let Ok(tokens) = tokenize(&text) else {
            return json!({ "data": [] });
        };
        let mut data: Vec<u32> = Vec::new();
        let mut prev_line = 0u32;
        let mut prev_col = 0u32;
        for (i, tok) in tokens.iter().enumerate() {
            let Some((tok_type, len)) = classify_semantic_token(&tokens, i) else {
                continue;
            };
            let line = u32::try_from(tok.span.line.saturating_sub(1)).unwrap_or(0);
            let col = u32::try_from(tok.span.col.saturating_sub(1)).unwrap_or(0);
            let delta_line = line.saturating_sub(prev_line);
            let delta_start = if delta_line == 0 {
                col.saturating_sub(prev_col)
            } else {
                col
            };
            data.extend_from_slice(&[delta_line, delta_start, len, tok_type, 0]);
            prev_line = line;
            prev_col = col;
        }
        json!({ "data": data })
    }
}

fn classify_semantic_token(
    tokens: &[laminar_core::lang::lexer::Token],
    i: usize,
) -> Option<(u32, u32)> {
    let tok = &tokens[i];
    let prev = i.checked_sub(1).and_then(|p| tokens.get(p));
    let next = tokens.get(i + 1);
    match &tok.kind {
        TokenKind::Ident(s) => {
            let len = u32::try_from(s.chars().count()).unwrap_or(1);
            let kind = match s.as_str() {
                "comptime" | "export" | "ident" => 1, // macro (compile-time)
                "kernel" | "graph" | "rewrite" | "prelude" | "type" | "mod" | "import" | "uses"
                | "map" | "reduce_rows" | "once" | "schedule" | "tune" | "epilogue"
                | "intrinsic" | "for" | "in" | "if" | "else" | "let" | "mut" | "return" | "as"
                | "true" | "false" => 0, // keyword
                "bf16" | "f16" | "f32" | "f64" | "i8" | "u8" | "i16" | "u16" | "i32" | "u32"
                | "i64" | "u64" | "int8" | "fp8_e4m3" | "nvfp4" | "mxfp8" | "int4_g64"
                | "int4_g32" | "dtype" | "dim" | "bool" | "str" | "Tensor" => 2, // type
                "act" | "weight" | "out" | "state" | "meta" | "scratch" | "param" => 3, // parameter
                "silu" | "sigmoid" | "gelu" | "relu" | "relu2" | "erf" | "sign" | "exp" | "log"
                | "sqrt" | "rsqrt" | "abs" | "tanh" | "floor" | "ceil" | "sin" | "cos"
                | "round_to" | "max" | "min" | "pow" | "clamp" | "fma" | "select" | "sum"
                | "mean" | "moe_desc" | "utility_desc" | "tiled_gemm" | "attention_desc"
                | "dflash_desc" | "scan" | "contract" => 4, // function
                _ if matches!(prev.map(|t| &t.kind), Some(TokenKind::Ident(p)) if p == "kernel" || p == "export" || p == "graph") => {
                    4
                }
                _ if matches!(next.map(|t| &t.kind), Some(TokenKind::LParen)) => 4,
                _ => return None,
            };
            Some((kind, len))
        }
        TokenKind::Int(n) => {
            let len = u32::try_from(n.to_string().len()).unwrap_or(1);
            Some((5, len))
        }
        TokenKind::Float(f) => {
            let len = u32::try_from(f.to_string().len()).unwrap_or(1);
            Some((5, len))
        }
        TokenKind::String(s) => {
            if s.contains('\n') {
                return None; // multiline raw strings handled by grammar highlighter
            }
            let len = u32::try_from(s.chars().count() + 2).unwrap_or(2);
            Some((6, len))
        }
        TokenKind::Plus
        | TokenKind::Question
        | TokenKind::Minus
        | TokenKind::Star
        | TokenKind::Slash
        | TokenKind::Percent
        | TokenKind::EqEq
        | TokenKind::BangEq
        | TokenKind::Lt
        | TokenKind::Le
        | TokenKind::Gt
        | TokenKind::Ge
        | TokenKind::AndAnd
        | TokenKind::OrOr
        | TokenKind::Arrow
        | TokenKind::FatArrow => {
            let len = match tok.kind {
                TokenKind::EqEq
                | TokenKind::BangEq
                | TokenKind::Le
                | TokenKind::Ge
                | TokenKind::AndAnd
                | TokenKind::OrOr
                | TokenKind::Arrow
                | TokenKind::FatArrow => 2,
                _ => 1,
            };
            Some((7, len))
        }
        _ => None,
    }
}

fn publish_diagnostics(uri: &str, text: &str) -> Value {
    let label = uri_label(uri);
    let mut diagnostics = Vec::new();
    match parse_lam_module_unresolved(text, Some(&label)) {
        Ok(module) => {
            if let Err(err) = typecheck_module(&module) {
                diagnostics.push(diagnostic_json(0, 0, &format!("{err:#}")));
            }
            for prog in &module.kernels {
                if let Some(Err(err)) = try_lower_to_block_ir(prog) {
                    let (line0, col0) = module
                        .symbol_provenance
                        .get(&prog.name)
                        .map_or((0, 0), |p| {
                            (p.line.saturating_sub(1), p.col.saturating_sub(1))
                        });
                    diagnostics.push(diagnostic_json(
                        line0,
                        col0,
                        &format!("BlockIr verification failed for `{}`: {err:#}", prog.name),
                    ));
                }
            }
        }
        Err(err) => {
            // Legacy syntax always gets first refusal. A Result signature
            // distinguishes an experimental entry from a broken inline fn.
            let host_signature = tokenize(text).is_ok_and(|tokens| {
                tokens.windows(3).any(|t| {
                    t[0].kind == TokenKind::Arrow
                        && matches!(&t[1].kind, TokenKind::Ident(s) if s == "Result")
                        && t[2].kind == TokenKind::Lt
                })
            });
            let err = if host_signature {
                HostProgram::parse(text, "main").err()
            } else {
                Some(err)
            };
            if let Some(err) = err {
                diagnostics.push(diagnostic_json(
                    err.span.line.saturating_sub(1),
                    err.span.col.saturating_sub(1),
                    &err.message,
                ));
            }
        }
    }
    json!({
        "jsonrpc": "2.0",
        "method": "textDocument/publishDiagnostics",
        "params": {
            "uri": uri,
            "diagnostics": diagnostics
        }
    })
}

fn diagnostic_json(line0: usize, col0: usize, message: &str) -> Value {
    json!({
        "range": {
            "start": { "line": line0, "character": col0 },
            "end": { "line": line0, "character": col0 + 1 }
        },
        "severity": 1,
        "source": "laminar",
        "message": message
    })
}

fn hover_markdown(md: &str) -> Value {
    json!({
        "contents": {
            "kind": "markdown",
            "value": md
        }
    })
}

fn location_json(uri: &str, line0: usize, col0: usize) -> Value {
    json!({
        "uri": uri,
        "range": {
            "start": { "line": line0, "character": col0 },
            "end": { "line": line0, "character": col0 }
        }
    })
}

fn symbol_info_json(uri: &str, entry: &SymbolEntry) -> Value {
    // LSP SymbolKind: 12 = Function, 23 = Struct (template)
    let kind = if entry.kind == "template" { 23 } else { 12 };
    let container = entry.template.as_deref().unwrap_or(&entry.kind);
    json!({
        "name": entry.name,
        "kind": kind,
        "containerName": container,
        "location": location_json(uri, entry.line.saturating_sub(1), entry.col.saturating_sub(1))
    })
}

fn word_at_position(text: &str, line0: usize, col0: usize) -> Option<String> {
    let line = text.lines().nth(line0)?;
    let chars: Vec<char> = line.chars().collect();
    if chars.is_empty() {
        return None;
    }
    let idx = col0.min(chars.len().saturating_sub(1));
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    if !is_word(chars[idx]) {
        return None;
    }
    let mut start = idx;
    while start > 0 && is_word(chars[start - 1]) {
        start -= 1;
    }
    let mut end = idx + 1;
    while end < chars.len() && is_word(chars[end]) {
        end += 1;
    }
    Some(chars[start..end].iter().collect())
}

fn builtin_hover_doc(word: &str) -> Option<&'static str> {
    match word {
        "comptime" => Some(
            "**`comptime`** — Compile-time parameter, conditional (`comptime if`), loop (`comptime for` / `for comptime`), or expression evaluated during `.lam` frontend monomorphization.",
        ),
        "export" => Some(
            "**`export tmpl<args...> as name;`** — Monomorphizes a generic `kernel` template into a concrete `KernelProgram` with stable ABI symbol `name`.",
        ),
        "ident" => Some(
            "**`ident(\"prefix_{K}\")`** — Synthesizes a concrete `.lam` identifier token from an interpolated compile-time string.",
        ),
        "map" => Some(
            "**`map idx in 0..N { ... }`** — 1D elementwise/spatial `ScalarKernel` lowered through 4-pass verified `BlockIr` to CUDA, Metal, Vulkan, Level Zero, CPU SIMD, Keel, and FP64 oracle.",
        ),
        "reduce_rows" => Some(
            "**`reduce_rows [g in 0..G,] r in 0..R, c in 0..C { ... }`** — 2D/3D row-wise reduction `ScalarKernel` supporting `sum`, `max`, `min`, `mean`, `once { ... }`, and `schedule { reduce: block | warp }`.",
        ),
        "dtype" => Some(
            "**`dtype`** — Generic element/storage type parameter (`bf16`, `f16`, `f32`, `f64`, `fp8_e4m3`, `nvfp4`, `mxfp8`, `i8`/`u8`/`i32`/`u32`/`i64`/`u64`, `int4_g32`, `int4_g64`).",
        ),
        _ => None,
    }
}

fn extract_workspace_roots(params: &Value) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(folders) = params.get("workspaceFolders").and_then(Value::as_array) {
        for f in folders {
            if let Some(uri) = f.get("uri").and_then(Value::as_str)
                && let Some(p) = uri_to_path(uri)
            {
                roots.push(p);
            }
        }
    }
    if roots.is_empty()
        && let Some(uri) = params.get("rootUri").and_then(Value::as_str)
        && let Some(p) = uri_to_path(uri)
    {
        roots.push(p);
    }
    if roots.is_empty()
        && let Some(rp) = params.get("rootPath").and_then(Value::as_str)
    {
        roots.push(PathBuf::from(rp));
    }
    roots
}

fn uri_label(uri: &str) -> String {
    uri_to_path(uri).map_or_else(|| uri.to_owned(), |p| p.display().to_string())
}

fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let stripped = uri.strip_prefix("file://")?;
    let decoded = stripped.replace("%20", " ");
    Some(PathBuf::from(decoded))
}

fn path_to_uri(path: &Path) -> String {
    let abs = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    format!("file://{}", abs.display().to_string().replace(' ', "%20"))
}

fn read_lsp_message<R: BufRead>(reader: &mut R) -> Result<Option<Value>> {
    let mut content_length: Option<usize> = None;
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).context("reading LSP header")?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
            content_length = Some(
                rest.trim()
                    .parse::<usize>()
                    .context("invalid Content-Length")?,
            );
        }
    }
    let Some(len) = content_length else {
        return Ok(None);
    };
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).context("reading LSP payload")?;
    let val: Value = serde_json::from_slice(&buf).context("parsing LSP JSON payload")?;
    Ok(Some(val))
}

fn write_lsp_message<W: io::Write>(writer: &mut W, payload: &Value) -> Result<()> {
    let bytes = serde_json::to_vec(payload)?;
    write!(writer, "Content-Length: {}\r\n\r\n", bytes.len())?;
    writer.write_all(&bytes)?;
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_example_uses_value_map_diagnostics_and_formatting() {
        let source = include_str!("../../../../examples/host/twice.lam");
        let uri = "file:///twice.lam";
        assert_eq!(
            publish_diagnostics(uri, source)["params"]["diagnostics"],
            json!([])
        );
        let broken = source.replace("x[i]", "x[i+1]");
        let result = publish_diagnostics(uri, &broken);
        assert!(
            result["params"]["diagnostics"][0]["message"]
                .as_str()
                .unwrap()
                .contains("bounds")
        );
        let mut server = LspServer::new();
        let params = json!({"textDocument": {"uri": uri}});
        server
            .open_docs
            .insert(uri.into(), source.replace(" + ", "+"));
        assert_eq!(server.handle_formatting(&params)[0]["newText"], source);
    }

    #[test]
    fn scalar_helper_diagnostics_and_formatting_retain_source_calls() {
        let source = include_str!("../../../../examples/host/squares.lam");
        let uri = "file:///squares.lam";
        assert_eq!(
            publish_diagnostics(uri, source)["params"]["diagnostics"],
            json!([])
        );
        let broken = source.replace("square_value(x[i])", "square_value(x[i], x[i])");
        let diagnostics = publish_diagnostics(uri, &broken);
        let error = &diagnostics["params"]["diagnostics"][0];
        assert_eq!(error["range"]["start"]["line"], 5);
        assert!(
            error["message"]
                .as_str()
                .unwrap()
                .contains("declared at 1:4")
        );

        let mut server = LspServer::new();
        let params = json!({"textDocument": {"uri": uri}});
        server
            .open_docs
            .insert(uri.into(), source.replace(" * ", "*"));
        assert_eq!(server.handle_formatting(&params)[0]["newText"], source);
    }

    #[test]
    fn mixed_device_closures_check_and_format_offline() {
        let source = include_str!("../../../../examples/host/enhance.lam");
        let uri = "file:///enhance.lam";
        assert_eq!(
            publish_diagnostics(uri, source)["params"]["diagnostics"],
            json!([])
        );
        let broken = source.replace("v * gain", "v * dev");
        let diag = publish_diagnostics(uri, &broken);
        let message = diag["params"]["diagnostics"][0]["message"]
            .as_str()
            .unwrap();
        assert!(message.contains("dev"), "{message}");
        let mut server = LspServer::new();
        server
            .open_docs
            .insert(uri.into(), source.replace("v * gain", "v*gain"));
        let params = json!({"textDocument":{"uri":uri}});
        assert_eq!(server.handle_formatting(&params)[0]["newText"], source);
    }

    #[test]
    fn host_control_checks_both_branches_offline() {
        let source = include_str!("../../../../examples/host/choose.lam");
        let uri = "file:///choose.lam";
        assert_eq!(
            publish_diagnostics(uri, source)["params"]["diagnostics"],
            json!([])
        );
        for receiver in ["gpu", "cpu"] {
            let broken = source.replace(&format!("{receiver}.run"), "unknown_device.run");
            let diag = publish_diagnostics(uri, &broken);
            assert!(
                diag["params"]["diagnostics"][0]["message"]
                    .as_str()
                    .unwrap()
                    .contains("unknown_device")
            );
        }
        let mut server = LspServer::new();
        server
            .open_docs
            .insert(uri.into(), source.replace(" == ", "=="));
        let params = json!({"textDocument":{"uri":uri}});
        assert_eq!(server.handle_formatting(&params)[0]["newText"], source);
    }

    #[test]
    fn host_views_format_and_report_escaping_borrows() {
        let source = include_str!("../../../../examples/host/window.lam");
        let uri = "file:///window.lam";
        assert_eq!(
            publish_diagnostics(uri, source)["params"]["diagnostics"],
            json!([])
        );
        let invalid = source.replace("cpu.run(twice, &window)", "Ok(window)");
        let diag = publish_diagnostics(uri, &invalid);
        let error = &diag["params"]["diagnostics"][0];
        assert!(error["message"].as_str().unwrap().contains("borrowed view"));
        assert_eq!(error["range"]["start"]["line"], 7);
        let mut server = LspServer::new();
        server
            .open_docs
            .insert(uri.into(), source.replace("start..end", "start .. end"));
        let params = json!({"textDocument":{"uri":uri}});
        assert_eq!(server.handle_formatting(&params)[0]["newText"], source);
    }

    #[test]
    fn matrix_maps_format_and_diagnose_reordered_indices() {
        let source = include_str!("../../../../examples/host/matrix.lam");
        let uri = "file:///matrix.lam";
        assert_eq!(
            publish_diagnostics(uri, source)["params"]["diagnostics"],
            json!([])
        );
        let invalid = source.replace("x[r, c]", "x[c, r]");
        let diagnostics = publish_diagnostics(uri, &invalid);
        let error = &diagnostics["params"]["diagnostics"][0];
        assert!(error["message"].as_str().unwrap().contains("x[r, c]"));
        assert_eq!(error["range"]["start"]["line"], 1);
        let mut server = LspServer::new();
        server
            .open_docs
            .insert(uri.into(), source.replace(", ", ",").replace(" -> ", "->"));
        let params = json!({"textDocument":{"uri":uri}});
        assert_eq!(server.handle_formatting(&params)[0]["newText"], source);
    }

    #[test]
    fn host_results_and_buffer_calls_format_and_report_invalid_uses() {
        let uri = "file:///results.lam";
        for (source, from, to) in [
            (
                include_str!("../../../../examples/host/normalize.lam"),
                "v * inv, inv",
                "v * inv, v",
            ),
            (
                include_str!("../../../../examples/host/split_sign.lam"),
                "Ok((positive, negative))",
                "Ok((positive, positive))",
            ),
            (
                include_str!("../../../../examples/host/postfix.lam"),
                "depth >= 2",
                "unknown >= 2",
            ),
            (
                include_str!("../../../../examples/host/compact.lam"),
                "Result<u8[_]>",
                "Result<u8[N]>",
            ),
            (
                include_str!("../../../../examples/host/mark.lam"),
                "32u, 0u",
                "256u, 0u",
            ),
            (
                include_str!("../../../../examples/host/resident.lam"),
                "gpu.download(&result)",
                "gpu.download(&x)",
            ),
            (
                include_str!("../../../../examples/host/queues.lam"),
                "right = gpu.queue()",
                "right = left.queue()",
            ),
            (
                include_str!("../../../../examples/host/jobs.lam"),
                "b.join()",
                "a.join()",
            ),
            (
                include_str!("../../../../examples/host/partition.lam"),
                "left.map(",
                "cpu.map(",
            ),
            (
                include_str!("../../../../examples/host/residual_graph.lam"),
                "relu(x)",
                "gelu(x)",
            ),
            (
                include_str!("../../../../examples/host/matmul.lam"),
                "kb < inner",
                "kb <= inner",
            ),
            (
                include_str!("../../../../examples/host/transpose.lam"),
                "sync(cta, shared);",
                "sync(warp, shared);",
            ),
            (
                include_str!("../../../../examples/host/tile_relu.lam"),
                "row < rows && col < cols",
                "row < rows",
            ),
            (
                include_str!("../../../../examples/host/block_relu.lam"),
                "threads: 128",
                "threads: 64",
            ),
            (
                include_str!("../../../../examples/host/accumulate.lam"),
                "&x, &y, &mut acc",
                "&x, &acc, &mut acc",
            ),
            (
                include_str!("../../../../examples/host/add_bias_inplace.lam"),
                "&mut y",
                "&mut x",
            ),
            (
                include_str!("../../../../examples/host/rectify_into.lam"),
                "&x, &mut y",
                "&y, &mut y",
            ),
        ] {
            check_host_example(uri, source, from, to);
        }
    }

    #[test]
    fn sequential_host_examples_are_checked_and_formatted() {
        for (source, from, to) in [
            (
                include_str!("../../../../examples/host/bootstrap.lam"),
                "lexer::lex(",
                "lexer::missing(",
            ),
            (
                include_str!("../../../../examples/host/bootstrap.lam"),
                "kw_fn = 13166",
                "src = 13166",
            ),
            (
                include_str!("../../../../examples/host/token_spans.lam"),
                "Kind::Number",
                "Kind::Missing",
            ),
            (
                include_str!("../../../../examples/host/vocabulary.lam"),
                "cpu.unique",
                "cpu.unknown",
            ),
        ] {
            check_host_example("file:///sequential.lam", source, from, to);
        }
    }

    fn check_host_example(uri: &str, source: &str, from: &str, to: &str) {
        assert_eq!(
            publish_diagnostics(uri, source)["params"]["diagnostics"],
            json!([])
        );
        let invalid = source.replace(from, to);
        assert_ne!(
            publish_diagnostics(uri, &invalid)["params"]["diagnostics"],
            json!([])
        );
        let mut server = LspServer::new();
        server
            .open_docs
            .insert(uri.into(), source.replace(", ", ",").replace(" -> ", "->"));
        let params = json!({"textDocument":{"uri":uri}});
        assert_eq!(server.handle_formatting(&params)[0]["newText"], source);
    }

    fn encode_msg(v: &Value) -> Vec<u8> {
        let mut out = Vec::new();
        write_lsp_message(&mut out, v).expect("encode");
        out
    }

    #[test]
    fn lsp_handles_init_diagnostics_workspace_symbols_hover_definition_and_formatting() {
        let doc_uri = "file:///tmp/test_generic.lam";
        let src = r#"kernel swiglu_t<T: dtype>(act g: T, act u: T, out y: T, param n: u32) {
    map i in 0..n {
        y[i] = silu(g[i]) * u[i];
    }
}

for comptime T in [bf16, f16] {
    export swiglu_t<T> as "laminar_swiglu_{T}";
}
"#;

        let mut input = Vec::new();
        input.extend(encode_msg(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        })));
        input.extend(encode_msg(&json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": { "uri": doc_uri, "languageId": "laminar", "version": 1, "text": src }
            }
        })));
        input.extend(encode_msg(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "workspace/symbol",
            "params": { "query": "swiglu_f16" }
        })));
        input.extend(encode_msg(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "textDocument/hover",
            "params": {
                "textDocument": { "uri": doc_uri },
                "position": { "line": 7, "character": 12 }
            }
        })));
        input.extend(encode_msg(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "textDocument/definition",
            "params": {
                "textDocument": { "uri": doc_uri },
                "position": { "line": 7, "character": 14 }
            }
        })));
        input.extend(encode_msg(&json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "textDocument/semanticTokens/full",
            "params": { "textDocument": { "uri": doc_uri } }
        })));
        input.extend(encode_msg(&json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "shutdown"
        })));
        input.extend(encode_msg(&json!({
            "jsonrpc": "2.0",
            "method": "exit"
        })));

        let mut reader = io::BufReader::new(input.as_slice());
        let mut output = Vec::new();
        let mut server = LspServer::new();
        server.run_loop(&mut reader, &mut output).expect("lsp loop");

        let mut out_reader = io::BufReader::new(output.as_slice());
        let mut msgs = Vec::new();
        while let Some(m) = read_lsp_message(&mut out_reader).expect("read out") {
            msgs.push(m);
        }

        // 1. initialize response
        assert_eq!(msgs[0]["id"], 1);
        assert!(
            msgs[0]["result"]["capabilities"]["workspaceSymbolProvider"]
                .as_bool()
                .unwrap()
        );

        // 2. didOpen publishes 0 diagnostics for valid generic file
        assert_eq!(msgs[1]["method"], "textDocument/publishDiagnostics");
        assert_eq!(
            msgs[1]["params"]["diagnostics"].as_array().unwrap().len(),
            0
        );

        // 3. workspace/symbol finds comptime-generated `laminar_swiglu_f16`
        assert_eq!(msgs[2]["id"], 2);
        let syms = msgs[2]["result"].as_array().unwrap();
        assert_eq!(syms.len(), 1);
        assert_eq!(syms[0]["name"], "laminar_swiglu_f16");
        assert_eq!(syms[0]["containerName"], "swiglu_t");

        // 4. hover on `export` line lists both expanded kernels
        assert_eq!(msgs[3]["id"], 3);
        let hover_val = msgs[3]["result"]["contents"]["value"].as_str().unwrap();
        assert!(hover_val.contains("laminar_swiglu_bf16"), "{hover_val}");
        assert!(hover_val.contains("laminar_swiglu_f16"), "{hover_val}");

        // 5. go-to-definition on `swiglu_t` jumps to line 0 (template def)
        assert_eq!(msgs[4]["id"], 4);
        assert_eq!(msgs[4]["result"]["range"]["start"]["line"], 0);

        // 6. semantic tokens non-empty
        assert_eq!(msgs[5]["id"], 5);
        assert!(msgs[5]["result"]["data"].as_array().unwrap().len() >= 5);
    }
}
