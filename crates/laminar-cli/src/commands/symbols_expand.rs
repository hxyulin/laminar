//! Provenance-aware symbol search (`laminar symbols`) and macro-style `comptime` expansion
//! (`laminar expand`) for `.lam` source files and the embedded stdlib.

use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, bail, ensure};
use clap::{Arg, ArgAction, Command, ValueHint, value_parser};
use laminar_core::{
    dsl::{KernelBody, KernelProgram, embedded_stdlib_vfs_lookup},
    lang::{
        LamModule, SymbolProvenance, format_lam_file, parse_lam_module_unresolved,
        parse_lam_module_with_imports_unresolved,
        parser::{self, Frontend},
    },
};
use serde::Serialize;

/// Structured symbol entry emitted by `laminar symbols --json` and reused by `laminar lsp`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct SymbolEntry {
    pub(crate) name: String,
    pub(crate) kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) entry_symbol: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) file: Option<String>,
    pub(crate) line: usize,
    pub(crate) col: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) template: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) template_line: Option<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) bound_args: Vec<(String, String)>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) doc: String,
}

pub(crate) fn symbols_command() -> Command {
    Command::new("symbols")
        .about("Search concrete and comptime-generated .lam kernel symbols with exact source provenance")
        .arg(
            Arg::new("pattern")
                .value_name("PATTERN")
                .help("Optional substring or `*` glob filter (e.g. `t16_k3`, `*moe*csr*`); omit to list all"),
        )
        .arg(
            Arg::new("paths")
                .long("path")
                .short('p')
                .value_name("FILE_OR_DIR")
                .value_hint(ValueHint::AnyPath)
                .value_parser(value_parser!(PathBuf))
                .action(ArgAction::Append)
                .help("Search specific .lam file(s) or director(ies) (defaults to ./stdlib or embedded stdlib)"),
        )
        .arg(
            Arg::new("templates")
                .long("templates")
                .action(ArgAction::SetTrue)
                .help("Include generic kernel template definitions in output"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit matched symbols and provenance as JSON"),
        )
}

pub(crate) fn expand_command() -> Command {
    Command::new("expand")
        .about("Expand generic templates, `export`, and `for comptime` blocks into concrete .lam source")
        .arg(
            Arg::new("file")
                .value_name("FILE")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Path to a .lam file to monomorphize and print")
                .required(true),
        )
        .arg(
            Arg::new("kernel")
                .long("kernel")
                .short('k')
                .value_name("PATTERN")
                .help("Filter expanded kernels by substring or `*` glob (e.g. `*t16_k3*`)"),
        )
        .arg(
            Arg::new("out")
                .long("out")
                .short('o')
                .value_name("FILE")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Write expanded .lam source to FILE instead of stdout"),
        )
}

/// Wildcard (`*`) or case-insensitive substring matcher shared by `symbols`, `expand`, and `lsp`.
pub(crate) fn matches_pattern(haystack: &str, pattern: &str) -> bool {
    let p = pattern.trim();
    if p.is_empty() || p == "*" {
        return true;
    }
    let h_low = haystack.to_ascii_lowercase();
    let p_low = p.to_ascii_lowercase();
    if !p_low.contains('*') {
        return h_low.contains(&p_low);
    }
    let parts: Vec<&str> = p_low.split('*').collect();
    let mut cursor = 0usize;
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if idx == 0 {
            if !h_low.starts_with(part) {
                return false;
            }
            cursor = part.len();
        } else if idx + 1 == parts.len() {
            return h_low[cursor..].ends_with(part);
        } else if let Some(pos) = h_low[cursor..].find(part) {
            cursor += pos + part.len();
        } else {
            return false;
        }
    }
    true
}

/// Recursively collects all `*.lam` files under `paths` in deterministic sorted order.
pub(crate) fn collect_lam_files(paths: &[PathBuf]) -> anyhow::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for p in paths {
        if p.is_file() {
            files.push(p.clone());
        } else if p.is_dir() {
            collect_lam_dir(p, &mut files)?;
        } else {
            bail!("path does not exist: {}", p.display());
        }
    }
    files.sort();
    files.dedup();
    Ok(files)
}

fn collect_lam_dir(dir: &Path, out: &mut Vec<PathBuf>) -> anyhow::Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("reading directory {}", dir.display()))?
        .filter_map(|e| e.ok().map(|d| d.path()))
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with('.') || n == "target")
            {
                continue;
            }
            collect_lam_dir(&path, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("lam") {
            out.push(path);
        }
    }
    Ok(())
}

fn kernel_body_kind(body: &KernelBody) -> &'static str {
    match body {
        KernelBody::BlockKernel(bk) => {
            if bk.scalar_source().is_some() {
                "scalar_kernel"
            } else {
                "block_kernel"
            }
        }
        KernelBody::MoeDesc(_) => "moe_desc",
        KernelBody::UtilityDesc(_) => "utility_desc",
        KernelBody::TiledGemmDesc(_) => "tiled_gemm",
        KernelBody::AttentionDesc(_) => "attention_desc",
        KernelBody::Scan(_) => "scan",
        KernelBody::Contract(_) => "contract",
        KernelBody::Custom(_) => "custom",
    }
}

/// Extracts all concrete, monomorphized, and (optionally) template symbols from a parsed module.
pub(crate) fn symbols_from_module(
    module: &LamModule,
    default_file: Option<&str>,
    include_templates: bool,
) -> Vec<SymbolEntry> {
    let mut out = Vec::new();
    if include_templates {
        for tmpl in &module.kernel_templates {
            out.push(SymbolEntry {
                name: tmpl.name.clone(),
                kind: "template".to_owned(),
                entry_symbol: None,
                file: default_file.map(ToOwned::to_owned),
                line: tmpl.start_line.max(1),
                col: 1,
                template: None,
                template_line: None,
                bound_args: tmpl
                    .params
                    .iter()
                    .map(|p| (p.name.clone(), p.kind.display_label()))
                    .collect(),
                doc: String::new(),
            });
        }
    }
    for prog in &module.kernels {
        let prov: Option<&SymbolProvenance> = module.symbol_provenance.get(&prog.name);
        out.push(SymbolEntry {
            name: prog.name.clone(),
            kind: kernel_body_kind(&prog.body).to_owned(),
            entry_symbol: prog.entry_symbol.clone(),
            file: prov
                .and_then(|p| p.file.clone())
                .or_else(|| default_file.map(ToOwned::to_owned)),
            line: prov.map_or(1, |p| p.line.max(1)),
            col: prov.map_or(1, |p| p.col.max(1)),
            template: prov.and_then(|p| p.template.clone()),
            template_line: prov.and_then(|p| p.template_line),
            bound_args: prov.map_or_else(Vec::new, |p| p.bound_args.clone()),
            doc: prog.description.clone(),
        });
    }
    out
}

/// Indexes symbols across explicit paths, `./stdlib`, or the embedded stdlib VFS.
fn index_symbols(
    paths: &[PathBuf],
    include_templates: bool,
    frontend: Option<&Frontend<'_>>,
) -> anyhow::Result<Vec<SymbolEntry>> {
    let mut all = Vec::new();
    let mut seen_keys: BTreeSet<(String, String, usize)> = BTreeSet::new();

    if !paths.is_empty() {
        for file in collect_lam_files(paths)? {
            let label = file.display().to_string();
            let src =
                fs::read_to_string(&file).with_context(|| format!("reading {}", file.display()))?;
            let module = match frontend {
                Some(frontend) => {
                    parser::parse_module_unresolved_with_frontend(&src, Some(&label), *frontend)
                }
                None => parse_lam_module_unresolved(&src, Some(&label)),
            }
            .with_context(|| format!("parsing {}", file.display()))?;
            for entry in symbols_from_module(&module, Some(&label), include_templates) {
                let key = (
                    entry.name.clone(),
                    entry.file.clone().unwrap_or_default(),
                    entry.line,
                );
                if seen_keys.insert(key) {
                    all.push(entry);
                }
            }
        }
        return Ok(all);
    }

    let local_stdlib = Path::new("stdlib");
    if local_stdlib.is_dir() {
        return index_symbols(&[local_stdlib.to_path_buf()], include_templates, frontend);
    }

    // Fallback: index embedded canonical stdlib VFS (`stdlib/core/mod.lam`).
    let module = parser::parse_module_with_imports_vfs_unresolved_with_frontend(
        "stdlib/core/mod.lam",
        embedded_stdlib_vfs_lookup,
        frontend,
    )
    .context("parsing embedded stdlib/core/mod.lam")?;
    for entry in symbols_from_module(&module, Some("stdlib/core/mod.lam"), include_templates) {
        all.push(entry);
    }
    Ok(all)
}

pub(crate) fn run_symbols(
    pattern: Option<&str>,
    paths: &[PathBuf],
    include_templates: bool,
    json: bool,
    frontend: Option<&Frontend<'_>>,
) -> anyhow::Result<()> {
    let all = index_symbols(paths, include_templates, frontend)?;
    let pat = pattern.unwrap_or("");
    let matched: Vec<SymbolEntry> = all
        .into_iter()
        .filter(|e| {
            matches_pattern(&e.name, pat)
                || e.entry_symbol
                    .as_deref()
                    .is_some_and(|s| matches_pattern(s, pat))
                || e.template
                    .as_deref()
                    .is_some_and(|t| matches_pattern(t, pat))
        })
        .collect();

    if json {
        println!("{}", serde_json::to_string_pretty(&matched)?);
        return Ok(());
    }

    if matched.is_empty() {
        println!("(no matching .lam symbols for pattern `{pat}`)");
        return Ok(());
    }

    for entry in &matched {
        let loc = match &entry.file {
            Some(f) => format!("{f}:{}", entry.line),
            None => format!("line {}", entry.line),
        };
        if let Some(tmpl) = &entry.template {
            let args: Vec<String> = entry.bound_args.iter().map(|(_, v)| v.clone()).collect();
            let tmpl_loc = entry
                .template_line
                .map_or_else(String::new, |l| format!(" (template line {l})"));
            println!(
                "{}  [{}]\n  export:   {}  ({}<{}>){}",
                entry.name,
                entry.kind,
                loc,
                tmpl,
                args.join(", "),
                tmpl_loc
            );
        } else if entry.kind == "template" {
            let params: Vec<String> = entry
                .bound_args
                .iter()
                .map(|(n, k)| format!("{n}: {k}"))
                .collect();
            println!("{}<{}>  [template]  {}", entry.name, params.join(", "), loc);
        } else {
            println!("{}  [{}]  {}", entry.name, entry.kind, loc);
        }
    }
    println!("\n{} symbol(s) matched.", matched.len());
    Ok(())
}

pub(crate) fn run_expand(
    file: &Path,
    kernel_pattern: Option<&str>,
    out_path: Option<&Path>,
    frontend: Option<&Frontend<'_>>,
) -> anyhow::Result<()> {
    let module = match frontend {
        Some(frontend) => {
            parser::parse_module_with_imports_unresolved_with_frontend(file, *frontend)
        }
        None => parse_lam_module_with_imports_unresolved(file),
    }
    .with_context(|| format!("expanding {}", file.display()))?;
    let selected: Vec<KernelProgram> = match kernel_pattern {
        Some(pat) => module
            .kernels
            .into_iter()
            .filter(|k| {
                matches_pattern(&k.name, pat)
                    || k.entry_symbol
                        .as_deref()
                        .is_some_and(|s| matches_pattern(s, pat))
            })
            .collect(),
        None => module.kernels,
    };
    ensure!(
        !selected.is_empty(),
        "no expanded kernels matched in {}",
        file.display()
    );
    let expanded = format_lam_file(&selected);
    if let Some(out) = out_path {
        fs::write(out, &expanded)
            .with_context(|| format!("writing expanded .lam to {}", out.display()))?;
    } else {
        print!("{expanded}");
    }
    Ok(())
}
