//! Checks the structure of kernel bodies through an injectable checker.

use std::fmt;

use super::{super::ParseError, Checkers};
use crate::dsl::{
    ContractIssue, ContractSpec, CustomKernelOp, IntrinsicIssue, KernelBody, KernelProgram,
    ScanIssue, ScanSpec, TiledGemmIssue, TiledGemmSpec, UtilityIssue, UtilitySpec,
};

/// A kernel body to check.
#[derive(Clone, Copy, Debug)]
pub enum SpecRequest<'a> {
    /// `scan <kind>(...)`
    Scan(&'a ScanSpec),
    /// `contract <geometry>(...)`
    Contract(&'a ContractSpec),
    /// `tiled_gemm(...)`
    TiledGemm(&'a TiledGemmSpec),
    /// `utility_desc(op = <operation>, ...)`
    Utility(&'a UtilitySpec),
    /// `intrinsic <target> { ... }`
    Intrinsic(&'a CustomKernelOp),
}

/// The reason a kernel body is invalid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpecIssue {
    /// A scan is invalid.
    Scan(ScanIssue),
    /// A contraction is invalid.
    Contract(ContractIssue),
    /// A tiled GEMM is invalid.
    TiledGemm(TiledGemmIssue),
    /// A utility operation is invalid.
    Utility(UtilityIssue),
    /// An intrinsic kernel is invalid.
    Intrinsic(IntrinsicIssue),
}

impl fmt::Display for SpecIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scan(issue) => issue.fmt(f),
            Self::Contract(issue) => issue.fmt(f),
            Self::TiledGemm(issue) => issue.fmt(f),
            Self::Utility(issue) => issue.fmt(f),
            Self::Intrinsic(issue) => issue.fmt(f),
        }
    }
}

/// Injectable checker for the structure of kernel bodies.
///
/// The outer error reports a failure of the checker itself.
pub type SpecChecker<'a> =
    dyn Fn(SpecRequest<'_>) -> Result<Result<(), SpecIssue>, ParseError> + 'a;

/// Run the checker before the Rust rules. Rust still validates an accepted body.
/// Intrinsic kernels are checked by [`check_intrinsic`] instead.
pub(super) fn check_spec(
    program: &KernelProgram,
    checker: Option<&SpecChecker<'_>>,
) -> anyhow::Result<()> {
    let request = match &program.body {
        KernelBody::Scan(spec) => SpecRequest::Scan(spec),
        KernelBody::Contract(spec) => SpecRequest::Contract(spec),
        KernelBody::TiledGemmDesc(spec) => SpecRequest::TiledGemm(spec),
        KernelBody::UtilityDesc(spec) => SpecRequest::Utility(spec),
        _ => return Ok(()),
    };
    run(request, checker)
}

/// Check the structure of an intrinsic kernel with the supplied checker. Other
/// bodies are part of type checking.
///
/// Call this before [`KernelProgram::validate_structural`] or
/// [`KernelProgram::validate`], which repeat the check in Rust.
///
/// # Errors
///
/// Returns the first issue, or a failure of the checker itself.
pub fn check_intrinsic(program: &KernelProgram, checkers: Checkers<'_>) -> anyhow::Result<()> {
    match &program.body {
        KernelBody::Custom(kernel) => run(SpecRequest::Intrinsic(kernel), checkers.specs),
        _ => Ok(()),
    }
}

fn run(request: SpecRequest<'_>, checker: Option<&SpecChecker<'_>>) -> anyhow::Result<()> {
    let Some(check) = checker else {
        return Ok(());
    };
    match check(request)? {
        Ok(()) => Ok(()),
        Err(issue) => Err(anyhow::Error::msg(issue)),
    }
}
