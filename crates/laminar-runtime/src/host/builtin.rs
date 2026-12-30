//! Frontend passes compiled into this library from their Laminar source.
use anyhow::Context as _;
use laminar_core::lang::host::HostProgram;

use super::WordExecutable;
use crate::KernelCache;

/// Source of the general lexer.
pub const LEXER_SOURCE: &str = include_str!("../../../../host/compiler/lexer.lam");

/// Source of the module parser, followed by each of its function modules.
pub const PARSER_SOURCE: &str = concat!(
    include_str!("../../../../host/compiler/parser.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/definitions.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/generics.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/graphs.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/kernels.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/scalars.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/clauses.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/schedules.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/descriptors.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/tiles.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/blocks.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/bindings.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/block_calls.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/block_exprs.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/block_flow.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/block_memory.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/block_tiles.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/block_views.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/block_helpers.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/inline.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/inline_plan.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/signatures.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/constant.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/values.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/specialize.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/text.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/expand.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/assemble.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/typecheck.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/rules.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/bodies.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/specs.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/limits.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/uniform.lam"),
    "\n",
    include_str!("../../../../host/compiler/parser/barriers.lam"),
);

impl WordExecutable {
    /// Compile [`LEXER_SOURCE`], or load its saved native image.
    pub fn builtin_lexer(cache: Option<&KernelCache>) -> anyhow::Result<Self> {
        builtin(LEXER_SOURCE, cache).context("preparing the built-in Laminar lexer")
    }

    /// Compile [`PARSER_SOURCE`], or load its saved native image.
    pub fn builtin_parser(cache: Option<&KernelCache>) -> anyhow::Result<Self> {
        builtin(PARSER_SOURCE, cache).context("preparing the built-in Laminar parser")
    }
}

// The Rust seed takes a few milliseconds here. The bootstrap checks that the
// Laminar compiler produces identical bytecode from the same source.
fn builtin(source: &str, cache: Option<&KernelCache>) -> anyhow::Result<WordExecutable> {
    let program = HostProgram::parse(source, "main")?;
    let code = program
        .integer()
        .and_then(|p| p.bytecode())
        .context("expected a sequential byte-to-word program")?;
    match cache {
        Some(cache) => WordExecutable::compile_cached(code, cache),
        None => WordExecutable::compile(code),
    }
}
