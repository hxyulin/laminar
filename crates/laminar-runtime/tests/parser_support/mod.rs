//! Compile the full parser snapshot or a small protocol fixture.
use laminar_core::lang::host::HostProgram;
use laminar_runtime::host::WordExecutable;
// Most tests need only one of these items.
pub use laminar_runtime::host::PARSER_SOURCE as PARSER;

pub fn compile(source: &str) -> anyhow::Result<WordExecutable> {
    let program = HostProgram::parse(source, "main")?;
    WordExecutable::compile(program.integer().unwrap().bytecode().unwrap())
}
