//! Checks the structure of kernel bodies and schedules through an injectable checker.

use std::fmt;

use super::{super::ParseError, Checkers};
use crate::dsl::{
    AttentionIssue, AttentionSpec, BarrierIssue, BlockKernel, BlockPassError, ContractIssue,
    ContractSpec, CustomKernelOp, IntrinsicIssue, KernelBody, KernelProgram, MoeIssue, MoeSpec,
    ScanIssue, ScanSpec, ScheduleIssue, TargetArch, TileSchedule, TiledGemmIssue, TiledGemmSpec,
    UtilityIssue, UtilitySpec, block_passes::prepare_block_kernel,
    lower_to_block_ir::build_block_kernel, schedule::validate_body_structural,
};

/// A kernel body or schedule to check.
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
    /// `attention_desc(...)`
    Attention(&'a AttentionSpec),
    /// `moe_desc(...)`
    Moe(&'a MoeSpec),
    /// `schedule { ... }`
    Schedule {
        /// The schedule to check.
        schedule: &'a TileSchedule,
        /// The body that it runs.
        body: &'a KernelBody,
        /// The target whose limits apply, if any.
        arch: Option<TargetArch>,
    },
    /// A lowered block kernel that the passes over `BlockIr` have not checked yet.
    Block(&'a BlockKernel),
}

/// The reason a kernel body or schedule is invalid.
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
    /// An attention descriptor is invalid.
    Attention(AttentionIssue),
    /// A mixture-of-experts descriptor is invalid.
    Moe(MoeIssue),
    /// A schedule is invalid.
    Schedule(ScheduleIssue),
    /// A lowered block kernel is invalid.
    Block(BlockPassError),
}

impl fmt::Display for SpecIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scan(issue) => issue.fmt(f),
            Self::Contract(issue) => issue.fmt(f),
            Self::TiledGemm(issue) => issue.fmt(f),
            Self::Utility(issue) => issue.fmt(f),
            Self::Intrinsic(issue) => issue.fmt(f),
            Self::Attention(issue) => issue.fmt(f),
            Self::Moe(issue) => issue.fmt(f),
            Self::Schedule(issue) => issue.fmt(f),
            Self::Block(issue) => issue.fmt(f),
        }
    }
}

/// Injectable checker for the structure of kernel bodies and schedules.
///
/// The outer error reports a failure of the checker itself.
pub type SpecChecker<'a> =
    dyn Fn(SpecRequest<'_>) -> Result<Result<(), SpecIssue>, ParseError> + 'a;

/// Replacement for Pass 2 on a lowered block kernel. It adds memory flags to the
/// barriers of the kernel.
///
/// The outer error reports a failure of the synthesizer itself.
pub type BarrierSynthesizer<'a> =
    dyn Fn(&mut BlockKernel) -> Result<Result<(), BarrierIssue>, ParseError> + 'a;

/// Run the checkers before the Rust rules. Rust still validates an accepted
/// body and its schedule. Intrinsic kernels are checked by [`check_program`]
/// instead.
pub(super) fn check_spec(program: &KernelProgram, checkers: Checkers<'_>) -> anyhow::Result<()> {
    let checker = checkers.specs;
    let request = match &program.body {
        KernelBody::Scan(spec) => Some(SpecRequest::Scan(spec)),
        KernelBody::Contract(spec) => Some(SpecRequest::Contract(spec)),
        KernelBody::TiledGemmDesc(spec) => Some(SpecRequest::TiledGemm(spec)),
        KernelBody::UtilityDesc(spec) => Some(SpecRequest::Utility(spec)),
        KernelBody::AttentionDesc(spec) => Some(SpecRequest::Attention(spec)),
        KernelBody::MoeDesc(spec) => Some(SpecRequest::Moe(spec)),
        KernelBody::BlockKernel(_) | KernelBody::Custom(_) => None,
    };
    if let Some(request) = request {
        run(request, checker)?;
    }
    check_schedule(program, None, checker)?;
    check_block(program, checkers)
}

/// Lower a block or scalar kernel and check the result.
fn check_block(program: &KernelProgram, checkers: Checkers<'_>) -> anyhow::Result<()> {
    if checkers.specs.is_none() || !matches!(program.body, KernelBody::BlockKernel(_)) {
        return Ok(());
    }
    let Some(kernel) = build_block_kernel(program) else {
        return Ok(());
    };
    let mut kernel = kernel?;
    prepare_block_kernel(&mut kernel)?;
    run(SpecRequest::Block(&kernel), checkers.specs)?;
    if let Some(synthesize) = checkers.barriers {
        synthesize(&mut kernel)?.map_err(BlockPassError::from)?;
    }
    Ok(())
}

/// Check what type checking leaves out: the structure and schedule of an
/// intrinsic kernel, and the limits of `arch` for every kernel.
///
/// Call this before [`KernelProgram::validate_structural`] or
/// [`KernelProgram::validate`], which repeat the checks in Rust.
///
/// # Errors
///
/// Returns the first issue, or a failure of the checker itself.
pub fn check_program(
    program: &KernelProgram,
    arch: Option<TargetArch>,
    checkers: Checkers<'_>,
) -> anyhow::Result<()> {
    if let KernelBody::Custom(kernel) = &program.body {
        run(SpecRequest::Intrinsic(kernel), checkers.specs)?;
    } else if arch.is_none() {
        return Ok(());
    }
    check_schedule(program, arch, checkers.specs)
}

fn check_schedule(
    program: &KernelProgram,
    arch: Option<TargetArch>,
    checker: Option<&SpecChecker<'_>>,
) -> anyhow::Result<()> {
    if checker.is_none() {
        return Ok(());
    }
    // An issue in the body comes before an issue in the schedule.
    validate_body_structural(&program.body)?;
    let request = SpecRequest::Schedule {
        schedule: &program.schedule,
        body: &program.body,
        arch,
    };
    run(request, checker)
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
