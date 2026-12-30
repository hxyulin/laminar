//! Checks the bindings and epilogue of a scan descriptor.

use std::{collections::BTreeSet, error::Error, fmt};

use super::{ScanExecMode as Mode, ScanKind, ScanSpec};
use crate::dsl::{
    epilogue_expr::{IndexExpr, IndexName, TileExpr, TileParam},
    spec::QuantEncoding,
};

/// A binding of a scan descriptor, in the order in which they are checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanField {
    /// `input`
    Input,
    /// `channels`
    Channels,
    /// `weight`
    Weight,
    /// `decay`
    Decay,
    /// `state`
    State,
    /// `output`
    Output,
    /// `hist`
    Hist,
    /// `ptrs`
    Ptrs,
    /// `slot_ids`
    SlotIds,
    /// `branch_parent`
    BranchParent,
    /// `rows`
    Rows,
    /// `batch`
    Batch,
    /// `window`
    Window,
    /// `input_stride`
    InputStride,
    /// `save_snapshots`
    SaveSnapshots,
}

impl ScanField {
    /// Every field, in the order in which they are checked.
    pub const ALL: [Self; 15] = [
        Self::Input,
        Self::Channels,
        Self::Weight,
        Self::Decay,
        Self::State,
        Self::Output,
        Self::Hist,
        Self::Ptrs,
        Self::SlotIds,
        Self::BranchParent,
        Self::Rows,
        Self::Batch,
        Self::Window,
        Self::InputStride,
        Self::SaveSnapshots,
    ];

    const fn is_scalar(self) -> bool {
        matches!(
            self,
            Self::Channels
                | Self::Rows
                | Self::Batch
                | Self::Window
                | Self::InputStride
                | Self::SaveSnapshots
        )
    }

    const fn keyword(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Channels => "channels",
            Self::Weight => "weight",
            Self::Decay => "decay",
            Self::State => "state",
            Self::Output => "output",
            Self::Hist => "hist",
            Self::Ptrs => "ptrs",
            Self::SlotIds => "slot_ids",
            Self::BranchParent => "branch_parent",
            Self::Rows => "rows",
            Self::Batch => "batch",
            Self::Window => "window",
            Self::InputStride => "input_stride",
            Self::SaveSnapshots => "save_snapshots",
        }
    }

    /// The parameter bound to this field.
    #[must_use]
    pub fn binding(self, spec: &ScanSpec) -> Option<&str> {
        match self {
            Self::Input => Some(&spec.input_buf),
            Self::Channels => Some(&spec.channels_param),
            Self::Weight => spec.weight_buf.as_deref(),
            Self::Decay => spec.decay_buf.as_deref(),
            Self::State => spec.state_buf.as_deref(),
            Self::Output => spec.output_buf.as_deref(),
            Self::Hist => spec.hist_buf.as_deref(),
            Self::Ptrs => spec.ptrs_buf.as_deref(),
            Self::SlotIds => spec.slot_ids_buf.as_deref(),
            Self::BranchParent => spec.branch_parent_buf.as_deref(),
            Self::Rows => spec.rows_param.as_deref(),
            Self::Batch => spec.batch_param.as_deref(),
            Self::Window => spec.window_param.as_deref(),
            Self::InputStride => spec.input_stride_param.as_deref(),
            Self::SaveSnapshots => spec.save_snapshots_param.as_deref(),
        }
    }
}

/// The reason a scan descriptor is invalid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScanIssue {
    /// Two buffers have the same name.
    DuplicateBuffer(String),
    /// Two scalars have the same name.
    DuplicateScalar(String),
    /// A field is bound to an undeclared parameter.
    Undeclared(ScanField, String),
    /// The state encoding is not a floating-point format.
    StateEncoding(QuantEncoding),
    /// The Householder rank is out of range.
    HouseholderRank(u32),
    /// The convolution kernel size is out of range.
    KernelSize(usize),
    /// The convolution dilation is out of range.
    Dilation(usize),
    /// The kind of scan needs a field that is not bound.
    KindRequires(ScanKind, Mode, ScanField),
    /// The execution mode needs a field that is not bound.
    ModeRequires(Mode, ScanField),
    /// A parallel block has no rows.
    EmptyBlock,
    /// The epilogue loads a tile.
    TileLoad,
    /// The epilogue loads from an undeclared buffer.
    UnknownBuffer(String),
    /// The epilogue reads an undeclared scalar.
    UnknownScalar(String),
    /// The epilogue reads a variable other than `acc`.
    UnknownVariable(String),
    /// An index in the epilogue reads an undeclared scalar.
    UnknownIndex(String),
    /// An index in the epilogue reads a loop variable.
    LoopVariable(String),
    /// The epilogue contains a reduction.
    Reduction,
}

impl fmt::Display for ScanIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateBuffer(name) => write!(f, "duplicate scan buffer parameter `{name}`"),
            Self::DuplicateScalar(name) => write!(f, "duplicate scan scalar parameter `{name}`"),
            Self::Undeclared(field, name) => {
                let class = if field.is_scalar() {
                    "scalar"
                } else {
                    "buffer"
                };
                let field = field.keyword();
                write!(f, "scan `{field}` references undeclared {class} `{name}`")
            }
            Self::StateEncoding(encoding) => write!(
                f,
                "scan `state_enc` ({encoding}) must be one of f32, f16, bf16, fp8_e4m3"
            ),
            Self::HouseholderRank(rank) => {
                write!(f, "scan `householder_rank` ({rank}) must be in 1..=4")
            }
            Self::KernelSize(size) => write!(
                f,
                "scan causal_conv1d `kernel_size` ({size}) must be in 2..=16"
            ),
            Self::Dilation(dilation) => write!(
                f,
                "scan causal_conv1d `dilation` ({dilation}) must be in 1..=16"
            ),
            Self::KindRequires(kind, mode, field) => {
                write!(f, "scan {} ", kind.keyword())?;
                if (*kind, *mode) == (ScanKind::CausalConv1d, Mode::InPlaceSnapshots) {
                    f.write_str("in_place_snapshots ")?;
                }
                write!(f, "requires `{} = <buf>`", field.keyword())
            }
            Self::ModeRequires(mode, field) => {
                let name = mode.keyword();
                match mode {
                    Mode::Sequential
                    | Mode::Parallel { .. }
                    | Mode::UpdateStateOnly
                    | Mode::VerifyRecord => write!(f, "scan mode `{name}` ")?,
                    _ => write!(f, "scan {name} ")?,
                }
                let class = if field.is_scalar() { "param" } else { "buf" };
                write!(f, "requires `{} = <{class}>`", field.keyword())
            }
            Self::EmptyBlock => f.write_str("scan parallel `rows_per_block` must be >= 1"),
            Self::TileLoad => {
                f.write_str("scan epilogue uses `load_scalar(buf, elem)`, not `load_tile`")
            }
            Self::UnknownBuffer(name) => {
                write!(f, "scan epilogue references undeclared buffer `{name}`")
            }
            Self::UnknownScalar(name) => {
                write!(f, "scan epilogue references undeclared scalar `{name}`")
            }
            Self::UnknownVariable(name) => {
                write!(f, "scan epilogue references unknown variable `{name}`")
            }
            Self::UnknownIndex(name) => write!(
                f,
                "scan epilogue index references undeclared scalar `{name}`"
            ),
            Self::LoopVariable(name) => write!(
                f,
                "scan epilogue index cannot reference loop variable `{name}`"
            ),
            Self::Reduction => f.write_str("scan epilogue cannot contain CTA-wide reductions"),
        }
    }
}

impl Error for ScanIssue {}

fn ensure(valid: bool, issue: impl FnOnce() -> ScanIssue) -> Result<(), ScanIssue> {
    if valid { Ok(()) } else { Err(issue()) }
}

#[derive(Default)]
struct Names<'a> {
    buffers: BTreeSet<&'a str>,
    scalars: BTreeSet<&'a str>,
}

impl ScanSpec {
    /// Checks the bindings, limits and epilogue.
    ///
    /// # Errors
    /// Returns the first issue.
    pub fn check(&self) -> Result<(), ScanIssue> {
        let mut names = Names::default();
        for param in &self.params {
            match param {
                TileParam::Buffer { name, .. } => ensure(names.buffers.insert(name), || {
                    ScanIssue::DuplicateBuffer(name.clone())
                })?,
                TileParam::Scalar { name, .. } => ensure(names.scalars.insert(name), || {
                    ScanIssue::DuplicateScalar(name.clone())
                })?,
            }
        }
        for field in ScanField::ALL {
            let Some(name) = field.binding(self) else {
                continue;
            };
            let declared = if field.is_scalar() {
                &names.scalars
            } else {
                &names.buffers
            };
            ensure(declared.contains(name), || {
                ScanIssue::Undeclared(field, name.to_owned())
            })?;
        }
        ensure(
            matches!(
                self.state_enc,
                QuantEncoding::F32
                    | QuantEncoding::F16
                    | QuantEncoding::Bf16
                    | QuantEncoding::Fp8E4m3
            ),
            || ScanIssue::StateEncoding(self.state_enc),
        )?;
        ensure((1..=4).contains(&self.householder_rank), || {
            ScanIssue::HouseholderRank(self.householder_rank)
        })?;
        self.check_kind()?;
        self.check_mode()?;
        self.epilogue
            .as_ref()
            .map_or(Ok(()), |expr| check_epilogue(expr, &names))
    }

    fn check_kind(&self) -> Result<(), ScanIssue> {
        use ScanField::{Decay, Output, Weight};

        let required: &[ScanField] = match (self.kind, self.mode) {
            (ScanKind::CausalConv1d, Mode::UpdateStateOnly)
            | (
                ScanKind::DeltaRule,
                Mode::CommitReplay | Mode::CommitReplayBatch | Mode::CommitReplayMultiSlot,
            ) => &[],
            (ScanKind::CausalConv1d, Mode::InPlaceSnapshots) => &[Weight],
            (ScanKind::CausalConv1d, _) => &[Weight, Output],
            (ScanKind::LinearRecurrence | ScanKind::DeltaRule, _) => &[Decay, Output],
        };
        if self.kind == ScanKind::CausalConv1d {
            ensure((2..=16).contains(&self.kernel_size), || {
                ScanIssue::KernelSize(self.kernel_size)
            })?;
            ensure((1..=16).contains(&self.dilation), || {
                ScanIssue::Dilation(self.dilation)
            })?;
        }
        for &field in required {
            ensure(field.binding(self).is_some(), || {
                ScanIssue::KindRequires(self.kind, self.mode, field)
            })?;
        }
        Ok(())
    }

    fn check_mode(&self) -> Result<(), ScanIssue> {
        use ScanField::{Batch, Hist, Ptrs, Rows, SlotIds, State, Window};

        let required: &[ScanField] = match self.mode {
            Mode::Sequential
            | Mode::Parallel { .. }
            | Mode::UpdateStateOnly
            | Mode::VerifyRecord => &[State, Rows],
            Mode::CommitReplay | Mode::CommitReplayBatch | Mode::CommitReplayMultiSlot => &[],
            Mode::VerifyHistory | Mode::InPlaceSnapshots => &[State, Hist, Rows],
            Mode::BatchIndirect { .. } => &[Ptrs, SlotIds, Batch],
            Mode::BatchVerifyIndirect { .. } => &[Ptrs, SlotIds, Hist, Batch, Window],
        };
        for &field in required {
            ensure(field.binding(self).is_some(), || {
                ScanIssue::ModeRequires(self.mode, field)
            })?;
        }
        ensure(self.mode != Mode::Parallel { rows_per_block: 0 }, || {
            ScanIssue::EmptyBlock
        })
    }
}

fn check_buffer(name: &str, names: &Names<'_>) -> Result<(), ScanIssue> {
    ensure(names.buffers.contains(name), || {
        ScanIssue::UnknownBuffer(name.to_owned())
    })
}

fn check_index(index: &IndexExpr, names: &Names<'_>) -> Result<(), ScanIssue> {
    index.try_for_each_name(&mut |name| match name {
        IndexName::Param(name) => ensure(names.scalars.contains(name), || {
            ScanIssue::UnknownIndex(name.to_owned())
        }),
        IndexName::LoopVar(name) => Err(ScanIssue::LoopVariable(name.to_owned())),
        IndexName::Load(buf) | IndexName::NonNull(buf) => check_buffer(buf, names),
    })
}

fn check_epilogue(expr: &TileExpr, names: &Names<'_>) -> Result<(), ScanIssue> {
    match expr {
        TileExpr::LoadTile { .. } | TileExpr::LoadPtrTile { .. } => Err(ScanIssue::TileLoad),
        TileExpr::LoadScalar { buf, index } => {
            check_buffer(buf, names)?;
            check_index(index, names)
        }
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => {
            check_buffer(buf, names)?;
            check_index(index, names)?;
            check_epilogue(default, names)
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            check_epilogue(cond, names)?;
            check_epilogue(then_val, names)?;
            check_epilogue(else_val, names)
        }
        TileExpr::Param(name) => ensure(names.scalars.contains(name.as_str()), || {
            ScanIssue::UnknownScalar(name.clone())
        }),
        TileExpr::Var(name) => ensure(name == "acc", || ScanIssue::UnknownVariable(name.clone())),
        TileExpr::ConstF32(_) | TileExpr::ConstI32(_) => Ok(()),
        TileExpr::IndexAsF32(index) => check_index(index, names),
        TileExpr::Unary { operand, .. } => check_epilogue(operand, names),
        TileExpr::Binary { lhs, rhs, .. } => {
            check_epilogue(lhs, names)?;
            check_epilogue(rhs, names)
        }
        TileExpr::Fma { a, b, c } => {
            check_epilogue(a, names)?;
            check_epilogue(b, names)?;
            check_epilogue(c, names)
        }
        TileExpr::Macro { args, .. } => args.iter().try_for_each(|arg| check_epilogue(arg, names)),
        TileExpr::Reduce { .. } | TileExpr::Mean(_) | TileExpr::Fwht256(_) => {
            Err(ScanIssue::Reduction)
        }
    }
}
