//! Checks the sizes, formats, parameters and epilogue of a tiled GEMM descriptor.

use std::{collections::BTreeSet, error::Error, fmt};

use super::TiledGemmSpec;
use crate::dsl::{
    codec::FormatCodec,
    epilogue_expr::{IndexExpr, IndexName, TileExpr, TileParam},
    spec::QuantEncoding,
};

/// The reason a tiled GEMM descriptor is invalid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TiledGemmIssue {
    /// `m`, `n` or `k` is zero. Holds the name of the size.
    EmptySize(&'static str),
    /// A `ModelOpt` GEMV has activations other than BF16.
    GemvActivation,
    /// The tile width of a `ModelOpt` GEMV is not a multiple of 4.
    GemvWidth(u32),
    /// The tile of a strided GEMV is out of range.
    StridedTile,
    /// The tile of a small BF16 product is empty.
    SmallTile,
    /// A tile size is not a positive multiple of 16. Holds the name of the size.
    TileSize(&'static str, u32),
    /// The pipeline depth is out of range.
    Stages(u32),
    /// No codec supports the weight encoding.
    WeightEncoding(QuantEncoding),
    /// No codec supports the activation encoding.
    ActivationEncoding(QuantEncoding),
    /// No codec supports the output encoding.
    OutputEncoding(QuantEncoding),
    /// The output encoding is not BF16, F16 or F32.
    OutputFormat(QuantEncoding),
    /// Interleaved scales need two extra parameters.
    MissingScales,
    /// Two buffers have the same name.
    DuplicateBuffer(String),
    /// Two scalars have the same name.
    DuplicateScalar(String),
    /// The epilogue loads a tile.
    TileLoad,
    /// The epilogue loads from an undeclared buffer.
    UnknownBuffer(String),
    /// The epilogue reads an undeclared scalar.
    UnknownScalar(String),
    /// The epilogue reads an unknown variable.
    UnknownVariable(String),
    /// The epilogue contains a reduction.
    Reduction,
    /// An index uses an undeclared scalar.
    UnknownIndex(String),
    /// An index uses a loop variable.
    LoopVariable(String),
}

impl fmt::Display for TiledGemmIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySize(name) => write!(f, "tiled_gemm `{name}` must be > 0"),
            Self::GemvActivation => f.write_str("tiled_gemm GEMV (`bm = 1`) requires `act = bf16`"),
            Self::GemvWidth(size) => write!(f, "tiled_gemm GEMV `bn` ({size}) must be a multiple of 4"),
            Self::StridedTile => {
                f.write_str("tiled_gemm strided_io GEMV requires bm in 1..=8 and bn multiple of 4")
            }
            Self::SmallTile => f.write_str("tiled_gemm small-N `bm`/`bn` must be >= 1"),
            Self::TileSize(name, size) => write!(f, "tiled_gemm `{name}` ({size}) must be a multiple of 16"),
            Self::Stages(stages) => write!(f, "tiled_gemm `stages` ({stages}) must be in 1..=4"),
            Self::WeightEncoding(encoding) => {
                write!(f, "tiled_gemm unsupported weight encoding `{encoding}`")
            }
            Self::ActivationEncoding(encoding) => {
                write!(f, "tiled_gemm unsupported activation encoding `{encoding}`")
            }
            Self::OutputEncoding(encoding) => {
                write!(f, "tiled_gemm unsupported output encoding `{encoding}`")
            }
            Self::OutputFormat(encoding) => write!(
                f,
                "tiled_gemm output encoding must be bf16, f16, or f32 (got `{encoding}`)"
            ),
            Self::MissingScales => f.write_str(
                "tiled_gemm with `interleaved_scales = true` requires at least 2 extra_params (x_scale, w_scale)",
            ),
            Self::DuplicateBuffer(name) => {
                write!(f, "duplicate tiled_gemm buffer parameter `{name}`")
            }
            Self::DuplicateScalar(name) => {
                write!(f, "duplicate tiled_gemm scalar parameter `{name}`")
            }
            Self::TileLoad => {
                f.write_str("tiled_gemm epilogue uses scalar `load_scalar(buf, idx)`, not `load_tile`")
            }
            Self::UnknownBuffer(name) => {
                write!(f, "tiled_gemm epilogue references undeclared buffer `{name}`")
            }
            Self::UnknownScalar(name) => {
                write!(f, "tiled_gemm epilogue references undeclared scalar param `{name}`")
            }
            Self::UnknownVariable(name) => {
                write!(f, "tiled_gemm epilogue references unknown variable `{name}`")
            }
            Self::Reduction => f.write_str("tiled_gemm epilogue cannot contain CTA-wide reductions"),
            Self::UnknownIndex(name) => {
                write!(f, "tiled_gemm epilogue index references undeclared scalar `{name}`")
            }
            Self::LoopVariable(name) => {
                write!(f, "tiled_gemm epilogue index cannot reference loop variable `{name}`")
            }
        }
    }
}

impl Error for TiledGemmIssue {}

fn ensure(valid: bool, issue: impl FnOnce() -> TiledGemmIssue) -> Result<(), TiledGemmIssue> {
    if valid { Ok(()) } else { Err(issue()) }
}

#[derive(Default)]
struct Names<'a> {
    buffers: BTreeSet<&'a str>,
    scalars: BTreeSet<&'a str>,
    variables: BTreeSet<&'a str>,
}

impl TiledGemmSpec {
    /// Checks the sizes, formats, parameter names and epilogue.
    ///
    /// # Errors
    /// Returns the first issue.
    pub fn check(&self) -> Result<(), TiledGemmIssue> {
        for (name, size) in [("m", self.m), ("n", self.n), ("k", self.k)] {
            ensure(size > 0, || TiledGemmIssue::EmptySize(name))?;
        }
        self.check_tile()?;
        ensure((1..=4).contains(&self.stages), || {
            TiledGemmIssue::Stages(self.stages)
        })?;
        ensure(self.weight_codec().is_some(), || {
            TiledGemmIssue::WeightEncoding(self.weight_enc)
        })?;
        ensure(self.act_codec().is_some(), || {
            TiledGemmIssue::ActivationEncoding(self.act_enc)
        })?;
        ensure(self.out_codec().is_some(), || {
            TiledGemmIssue::OutputEncoding(self.out_enc)
        })?;
        ensure(
            matches!(
                self.out_enc,
                QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::F32
            ),
            || TiledGemmIssue::OutputFormat(self.out_enc),
        )?;
        ensure(
            !self.interleaved_scales || self.extra_params.len() >= 2,
            || TiledGemmIssue::MissingScales,
        )?;

        let params = self.full_cuda_params();
        let mut names = Names::default();
        for param in &params {
            match param {
                TileParam::Buffer { name, .. } => ensure(names.buffers.insert(name), || {
                    TiledGemmIssue::DuplicateBuffer(name.clone())
                })?,
                TileParam::Scalar { name, .. } => ensure(names.scalars.insert(name), || {
                    TiledGemmIssue::DuplicateScalar(name.clone())
                })?,
            }
        }
        names.variables.insert("acc");
        if self
            .weight_codec()
            .is_some_and(FormatCodec::has_outer_scale)
        {
            names.variables.insert("outer_scale");
        }
        self.epilogue
            .as_ref()
            .map_or(Ok(()), |expr| check_epilogue(expr, &names))
    }

    fn check_tile(&self) -> Result<(), TiledGemmIssue> {
        let narrow = self.bn >= 4 && self.bn.is_multiple_of(4);
        let whole = |name, size: u32| {
            ensure(size >= 16 && size.is_multiple_of(16), || {
                TiledGemmIssue::TileSize(name, size)
            })
        };
        if self.is_modelopt_nvfp4() && self.bm == 1 {
            ensure(self.act_enc == QuantEncoding::Bf16, || {
                TiledGemmIssue::GemvActivation
            })?;
            ensure(narrow, || TiledGemmIssue::GemvWidth(self.bn))?;
        } else if self.is_strided_io() && self.bm <= 8 {
            ensure(self.bm >= 1 && narrow, || TiledGemmIssue::StridedTile)?;
        } else if self.is_u32_bf16() && self.bm <= 4 && self.bn <= 8 {
            ensure(self.bm >= 1 && self.bn >= 1, || TiledGemmIssue::SmallTile)?;
        } else {
            whole("bm", self.bm)?;
            whole("bn", self.bn)?;
        }
        whole("bk", self.bk)
    }
}

fn check_buffer(name: &str, names: &Names<'_>) -> Result<(), TiledGemmIssue> {
    ensure(names.buffers.contains(name), || {
        TiledGemmIssue::UnknownBuffer(name.to_owned())
    })
}

fn check_epilogue(expr: &TileExpr, names: &Names<'_>) -> Result<(), TiledGemmIssue> {
    match expr {
        TileExpr::LoadTile { .. } | TileExpr::LoadPtrTile { .. } => Err(TiledGemmIssue::TileLoad),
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
            TiledGemmIssue::UnknownScalar(name.clone())
        }),
        TileExpr::Var(name) => ensure(names.variables.contains(name.as_str()), || {
            TiledGemmIssue::UnknownVariable(name.clone())
        }),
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
            Err(TiledGemmIssue::Reduction)
        }
    }
}

fn check_index(index: &IndexExpr, names: &Names<'_>) -> Result<(), TiledGemmIssue> {
    index.try_for_each_name(&mut |name| match name {
        IndexName::Param(name) => ensure(names.scalars.contains(name), || {
            TiledGemmIssue::UnknownIndex(name.to_owned())
        }),
        IndexName::LoopVar(name) => Err(TiledGemmIssue::LoopVariable(name.to_owned())),
        IndexName::Load(buf) | IndexName::NonNull(buf) => check_buffer(buf, names),
    })
}
