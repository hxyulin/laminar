//! Checks the descriptor bodies `scan` and `contract` through an injectable checker.

use std::fmt;

use super::super::ParseError;
use crate::dsl::{ContractIssue, ContractSpec, KernelBody, KernelProgram, ScanIssue, ScanSpec};

/// A descriptor body to check.
#[derive(Clone, Copy, Debug)]
pub enum SpecRequest<'a> {
    /// `scan <kind>(...)`
    Scan(&'a ScanSpec),
    /// `contract <geometry>(...)`
    Contract(&'a ContractSpec),
}

/// The reason a descriptor body is invalid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpecIssue {
    /// A scan is invalid.
    Scan(ScanIssue),
    /// A contraction is invalid.
    Contract(ContractIssue),
}

impl fmt::Display for SpecIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scan(issue) => issue.fmt(f),
            Self::Contract(issue) => issue.fmt(f),
        }
    }
}

/// Injectable checker for descriptor bodies.
///
/// The outer error reports a failure of the checker itself.
pub type SpecChecker<'a> =
    dyn Fn(SpecRequest<'_>) -> Result<Result<(), SpecIssue>, ParseError> + 'a;

/// Run the checker before the Rust rules. Rust still validates an accepted body.
pub(super) fn check_spec(
    program: &KernelProgram,
    checker: Option<&SpecChecker<'_>>,
) -> anyhow::Result<()> {
    let request = match &program.body {
        KernelBody::Scan(spec) => SpecRequest::Scan(spec),
        KernelBody::Contract(spec) => SpecRequest::Contract(spec),
        _ => return Ok(()),
    };
    let Some(check) = checker else {
        return Ok(());
    };
    match check(request)? {
        Ok(()) => Ok(()),
        Err(issue) => Err(anyhow::Error::msg(issue)),
    }
}
