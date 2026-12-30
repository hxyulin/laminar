//! Opt-in source tools. Only index declarations after checking the complete
//! host module. No command here opens a device or runs an entry.
use std::{
    fmt::{self, Write as _},
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, ensure};
use clap::Arg;
use laminar_core::lang::{
    Span,
    host::HostProgram,
    lexer::{Token, TokenKind as K, tokenize},
};
use serde::Serialize;

use super::symbols_expand::{collect_lam_files, matches_pattern};

pub(crate) fn entry_arg() -> Arg {
    Arg::new("host-entry")
        .long("host-entry")
        .value_name("NAME")
        .help("Check each file as a host module and select this entry")
}

fn parse(path: &Path, source: &str, entry: &str) -> anyhow::Result<HostProgram> {
    HostProgram::parse(source, entry).map_err(|err| anyhow::anyhow!("{}:{err}", path.display()))
}

fn read(path: &Path) -> anyhow::Result<String> {
    fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))
}

pub(crate) fn check(specs: &[String], entry: &str) -> anyhow::Result<()> {
    for spec in specs {
        let file = Path::new(spec);
        parse(file, &read(file)?, entry)?;
        println!("ok: {spec} (host entry {entry})");
    }
    Ok(())
}

pub(crate) fn format(
    path: &Path,
    source: &str,
    entry: &str,
    write: bool,
) -> anyhow::Result<String> {
    let formatted = parse(path, source, entry)?.to_string();
    // The printer preserves comment markers in literals but drops comments.
    // Never let an in-place rewrite remove them.
    ensure!(
        !write
            || ["//", "/*"]
                .iter()
                .all(|m| source.matches(m).count() == formatted.matches(m).count()),
        "{}: host formatting cannot safely rewrite comments",
        path.display()
    );
    Ok(formatted)
}

struct Declaration<'a> {
    kind: &'a str,
    name: &'a str,
    tokens: &'a [Token],
}

fn ident(token: &Token) -> Option<&str> {
    if let K::Ident(name) = &token.kind {
        Some(name)
    } else {
        None
    }
}

// Delimit by tokens so nested control flow, strings and comments cannot
// introduce spurious declarations. Top-level aliases end at a semicolon.
fn declarations(tokens: &[Token]) -> Vec<Declaration<'_>> {
    let mut result = Vec::new();
    let mut start = 0;
    let mut depth = 0;
    for (i, token) in tokens.iter().enumerate() {
        match token.kind {
            K::LBrace => depth += 1,
            K::RBrace => depth -= 1,
            K::Semi => {}
            _ => continue,
        }
        if depth == 0 {
            let item = &tokens[start..=i];
            if let [head, name, ..] = item
                && let (Some(kind), Some(name)) = (ident(head), ident(name))
            {
                result.push(Declaration {
                    kind,
                    name,
                    tokens: item,
                });
            }
            start = i + 1;
        }
    }
    result
}

#[derive(Serialize)]
struct Symbol {
    name: String,
    kind: String,
    file: String,
    line: usize,
    col: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    stage: Option<Stage>,
}

#[derive(Serialize)]
struct Stage {
    target: String,
    device: String,
    declaration: Option<[usize; 2]>,
    capture_slots: Vec<usize>,
}

impl Symbol {
    fn new(path: &Path, name: &str, kind: &str, span: Span) -> Self {
        Self {
            name: name.to_owned(),
            kind: kind.to_owned(),
            file: path.display().to_string(),
            line: span.line,
            col: span.col,
            stage: None,
        }
    }
}

impl fmt::Display for Symbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}  [{}]  {}:{}:{}",
            self.name,
            self.kind,
            self.file.escape_debug(),
            self.line,
            self.col
        )?;
        if let Some(stage) = &self.stage {
            write!(
                f,
                "  device={} captures={:?}",
                stage.device, stage.capture_slots
            )?;
            if let Some([row, col]) = stage.declaration {
                write!(f, "  declared={row}:{col}")?;
            }
        }
        Ok(())
    }
}

fn index(
    path: &Path,
    source: &str,
    entry: &str,
    program: &HostProgram,
) -> anyhow::Result<Vec<Symbol>> {
    let tokens = tokenize(source)?;
    let items = declarations(&tokens);
    let mut symbols = Vec::new();
    for item in &items {
        symbols.push(Symbol::new(path, item.name, item.kind, item.tokens[1].span));
        if item.kind == "mod"
            && let [_, _, _, body @ .., _] = item.tokens
        {
            for member in declarations(body) {
                let name = format!("{}::{}", item.name, member.name);
                symbols.push(Symbol::new(path, &name, member.kind, member.tokens[1].span));
            }
        }
    }
    let mut ordinal = 0;
    let mut stage =
        |name: &str, call: Span, decl: Option<Span>, device: String, captures: Vec<usize>| {
            let qualified = format!("{entry}::{name}#{ordinal}");
            let mut symbol = Symbol::new(path, &qualified, "stage", call);
            symbol.stage = Some(Stage {
                target: name.to_owned(),
                device,
                declaration: decl.map(|s| [s.line, s.col]),
                capture_slots: captures,
            });
            symbols.push(symbol);
            ordinal += 1;
        };
    for ir in program.stages() {
        stage(
            ir.kernel_name(),
            ir.dispatch.span,
            Some(ir.kernel_span()),
            format!("{:?}", ir.device()),
            ir.captures.clone(),
        );
    }
    if let Some(integer) = program.integer()
        && !integer.stages().is_empty()
    {
        // Integer dispatches are straight-line and contain only named
        // arguments. Resolve the original references in dispatch order.
        let body = items
            .iter()
            .find(|item| item.kind == "fn" && item.name == entry)
            .context("missing integer entry declaration")?
            .tokens;
        let mut calls = body
            .windows(3)
            .enumerate()
            .filter(|(_, t)| t[0].kind == K::Dot && t[2].kind == K::LParen);
        for ir in integer.stages() {
            let (i, call) = calls.next().context("missing integer dispatch site")?;
            let target = if ir.primitive().is_some() {
                &call[1]
            } else {
                &body[i + 3]
            };
            ensure!(
                ident(target) == Some(ir.name()),
                "unsupported integer dispatch at {}",
                target.span
            );
            let decl = items
                .iter()
                .find(|item| {
                    item.kind == "kernel" && item.name == ir.name() && ir.primitive().is_none()
                })
                .map(|item| item.tokens[1].span);
            let captures = body[i + 3..]
                .iter()
                .take_while(|t| t.kind != K::RParen)
                .filter_map(ident)
                .filter_map(|name| integer.scalars().iter().position(|(n, _)| name == n))
                .collect();
            stage(
                ir.name(),
                target.span,
                decl,
                format!("{:?}", ir.device()),
                captures,
            );
        }
    }
    Ok(symbols)
}

pub(crate) fn symbols(
    pattern: Option<&str>,
    paths: &[PathBuf],
    entry: &str,
    json: bool,
) -> anyhow::Result<()> {
    let mut matched = Vec::new();
    for file in collect_lam_files(paths)? {
        let source = read(&file)?;
        let program = parse(&file, &source, entry)?;
        matched.extend(
            index(&file, &source, entry, &program)?
                .into_iter()
                .filter(|s| matches_pattern(&s.name, pattern.unwrap_or(""))),
        );
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&matched)?);
    } else {
        for s in &matched {
            println!("{s}");
        }
        println!("{} symbol(s) matched.", matched.len());
    }
    Ok(())
}

pub(crate) fn expand(
    file: &Path,
    pattern: Option<&str>,
    out: Option<&Path>,
    entry: &str,
) -> anyhow::Result<()> {
    let source = read(file)?;
    let program = parse(file, &source, entry)?;
    let symbols = index(file, &source, entry, &program)?;
    let canonical = program.to_string();
    let mut text = String::new();
    for symbol in symbols {
        if let Some(stage) = &symbol.stage
            && pattern.is_none_or(|pat| matches_pattern(&stage.target, pat))
        {
            writeln!(text, "// {symbol}")?;
        }
    }
    if let Some(pat) = pattern {
        let tokens = tokenize(&canonical)?;
        let lines: Vec<_> = canonical.lines().collect();
        let mut found = false;
        for item in declarations(&tokens) {
            if item.kind == "kernel" && matches_pattern(item.name, pat) {
                if found {
                    text.push('\n');
                }
                let start = item.tokens[0].span.line - 1;
                let end = item.tokens.last().unwrap().span.line;
                writeln!(text, "{}", lines[start..end].join("\n"))?;
                found = true;
            }
        }
        ensure!(
            found,
            "no declared host kernels matched in {}",
            file.display()
        );
    } else {
        text.push_str(&canonical);
    }
    if let Some(path) = out {
        fs::write(path, text).with_context(|| format!("writing {}", path.display()))?;
    } else {
        print!("{text}");
    }
    Ok(())
}
