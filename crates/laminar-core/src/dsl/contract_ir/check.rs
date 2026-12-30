//! Checks the formats, sizes, parameters and epilogue of a contraction.

use std::{collections::BTreeSet, error::Error, fmt};

use super::{ContractGeometry as Geometry, ContractSpec};
use crate::dsl::{
    codec::FormatCodec,
    epilogue_expr::{IndexExpr, TileExpr, TileMacroOp, TileParam},
    spec::QuantEncoding,
};

/// An expression that loads from a named buffer in a contraction epilogue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractLoad {
    /// `load_scalar(buf, index)`
    Scalar,
    /// `load_scalar_or(buf, index, default)`
    ScalarOr,
    /// `load_tile(buf, base)`
    Tile,
    /// `load_idx(buf, index)`
    Index,
}

/// The reason a contraction is invalid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContractIssue {
    /// No codec supports the weight encoding.
    WeightEncoding(QuantEncoding),
    /// No codec supports the activation encoding.
    ActivationEncoding(QuantEncoding),
    /// No codec supports the output encoding.
    OutputEncoding(QuantEncoding),
    /// A size is zero or not a multiple of the group size.
    Size(Geometry),
    /// The convolution kernel is larger than the padded input.
    KernelTooLarge(Geometry),
    /// A parameter has no name.
    EmptyName,
    /// Two parameters have the same name. The core parameters count as well.
    DuplicateParam(String),
    /// The epilogue reads an unknown name.
    UnknownSymbol {
        /// Name in the epilogue.
        name: String,
        /// Accumulators that the epilogue can read.
        available: BTreeSet<String>,
    },
    /// The epilogue reads an unknown scalar parameter.
    UnknownScalar(String),
    /// The epilogue loads from an unknown buffer.
    UnknownBuffer(ContractLoad, String),
    /// An index reads an unknown scalar parameter.
    UnknownIndex(String),
    /// An index reads a loop variable.
    LoopVariable(String),
    /// The epilogue loads a tile through a pointer.
    PointerTile,
    /// The epilogue contains a reduction.
    Reduction,
    /// A macro has the wrong number of arguments.
    MacroArity(TileMacroOp, usize),
    /// A macro expands to a reduction.
    ReductionMacro(TileMacroOp),
}

impl fmt::Display for ContractIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WeightEncoding(encoding) => write!(
                f,
                "Contract weight encoding `{encoding:?}` is not supported by FormatCodec"
            ),
            Self::ActivationEncoding(encoding) => write!(
                f,
                "Contract activation encoding `{encoding:?}` is not supported by FormatCodec"
            ),
            Self::OutputEncoding(encoding) => write!(
                f,
                "Contract output encoding `{encoding:?}` is not supported by FormatCodec"
            ),
            Self::Size(geometry) => f.write_str(match geometry {
                Geometry::DenseGemv { .. } => "DenseGemv requires m > 0 and k > 0",
                Geometry::GroupedMoeGateUp { .. } => {
                    "GroupedMoeGateUp requires hidden, intermediate, top_k > 0"
                }
                Geometry::GroupedMoeDownCombine { .. } => {
                    "GroupedMoeDownCombine requires hidden, intermediate, top_k > 0"
                }
                Geometry::GroupedMoeAbsVqW1 { .. } => {
                    "GroupedMoeAbsVqW1 requires hidden > 0 (multiple of 256), intermediate > 0, top_k > 0"
                }
                Geometry::GroupedMoeAbsVqW2Combine { .. } => {
                    "GroupedMoeAbsVqW2Combine requires hidden > 0, intermediate > 0 (multiple of 256), top_k > 0"
                }
                Geometry::TiledGemm { .. } => "TiledGemm requires m, n, k > 0",
                Geometry::Conv2d { .. } => {
                    "Conv2d requires positive in_ch, out_ch, in_h, in_w, kernel_h, kernel_w, stride"
                }
            }),
            Self::KernelTooLarge(geometry) => {
                let sizes = geometry.sizes();
                let [_, _, in_h, in_w, kernel_h, kernel_w, _, pad] = sizes;
                write!(
                    f,
                    "Conv2d kernel ({kernel_h}x{kernel_w}) exceeds padded input ({in_h}x{in_w} + 2*{pad})"
                )
            }
            Self::EmptyName => f.write_str("Contract parameter name cannot be empty"),
            Self::DuplicateParam(name) => write!(
                f,
                "duplicate Contract parameter `{name}` (collides with synthesized core ABI)"
            ),
            Self::UnknownSymbol { name, available } => write!(
                f,
                "Contract epilogue references unknown symbol `{name}`; available symbols: {available:?}"
            ),
            Self::UnknownScalar(name) => write!(
                f,
                "Contract epilogue references unknown scalar parameter `{name}`"
            ),
            Self::UnknownBuffer(load, name) => {
                let load = match load {
                    ContractLoad::Scalar => "load_scalar",
                    ContractLoad::ScalarOr => "load_scalar_or",
                    ContractLoad::Tile => "load_tile",
                    ContractLoad::Index => "load_idx",
                };
                write!(
                    f,
                    "Contract epilogue `{load}` references unknown buffer `{name}`"
                )
            }
            Self::UnknownIndex(name) => write!(
                f,
                "Contract epilogue index references unknown scalar `{name}`"
            ),
            Self::LoopVariable(name) => write!(
                f,
                "Contract epilogue index cannot reference loop variable `{name}`"
            ),
            Self::PointerTile => f.write_str(
                "Contract scalar epilogue DAG does not permit `load_ptr_tile` expressions",
            ),
            Self::Reduction => f.write_str(
                "Contract scalar epilogue DAG does not permit CTA-wide `reduce`/`mean` expressions",
            ),
            Self::MacroArity(op, count) => write!(
                f,
                "Contract epilogue `{}` expects {} argument(s), got {count}",
                op.name(),
                op.arity()
            ),
            Self::ReductionMacro(op) => write!(
                f,
                "Contract scalar epilogue DAG does not permit reduction macro `{}`",
                op.name()
            ),
        }
    }
}

impl Error for ContractIssue {}

fn ensure(valid: bool, issue: impl FnOnce() -> ContractIssue) -> Result<(), ContractIssue> {
    if valid { Ok(()) } else { Err(issue()) }
}

impl Geometry {
    /// Sizes in declaration order. Geometries with fewer sizes end with zeros.
    #[must_use]
    pub const fn sizes(&self) -> [usize; 8] {
        match *self {
            Self::DenseGemv { m, k } => [m, k, 0, 0, 0, 0, 0, 0],
            Self::GroupedMoeGateUp {
                hidden,
                intermediate,
                top_k,
            }
            | Self::GroupedMoeDownCombine {
                hidden,
                intermediate,
                top_k,
            }
            | Self::GroupedMoeAbsVqW1 {
                hidden,
                intermediate,
                top_k,
                ..
            }
            | Self::GroupedMoeAbsVqW2Combine {
                hidden,
                intermediate,
                top_k,
                ..
            } => [hidden, intermediate, top_k, 0, 0, 0, 0, 0],
            Self::TiledGemm { m, n, k } => [m, n, k, 0, 0, 0, 0, 0],
            Self::Conv2d {
                in_ch,
                out_ch,
                in_h,
                in_w,
                kernel_h,
                kernel_w,
                stride,
                pad,
                ..
            } => [in_ch, out_ch, in_h, in_w, kernel_h, kernel_w, stride, pad],
        }
    }

    fn check_sizes(&self) -> Result<(), ContractIssue> {
        let sizes = self.sizes();
        let [first, second, in_h, in_w, kernel_h, kernel_w, _, pad] = sizes;
        let required = match self {
            Self::DenseGemv { .. } => 2,
            Self::Conv2d { .. } => 7,
            _ => 3,
        };
        let grouped = match self {
            Self::GroupedMoeAbsVqW1 { .. } => first.is_multiple_of(256),
            Self::GroupedMoeAbsVqW2Combine { .. } => second.is_multiple_of(256),
            _ => true,
        };
        ensure(grouped && !sizes[..required].contains(&0), || {
            ContractIssue::Size(self.clone())
        })?;
        // Compare the missing half on each side, so that large pads cannot overflow.
        let covers = |input: usize, kernel: usize| kernel.saturating_sub(input).div_ceil(2) <= pad;
        ensure(
            !matches!(self, Self::Conv2d { .. })
                || covers(in_h, kernel_h) && covers(in_w, kernel_w),
            || ContractIssue::KernelTooLarge(self.clone()),
        )
    }
}

struct Names<'a> {
    symbols: BTreeSet<&'a str>,
    buffers: BTreeSet<String>,
    scalars: BTreeSet<String>,
}

impl ContractSpec {
    /// Accumulators that the epilogue can read, without the declared parameters.
    #[must_use]
    pub fn epilogue_symbols(&self) -> &'static [&'static str] {
        let outer = self
            .weight_codec()
            .is_some_and(FormatCodec::has_outer_scale);
        self.geometry.accumulator_symbols(outer)
    }

    /// Checks the formats, sizes, parameter names and epilogue.
    ///
    /// # Errors
    /// Returns the first issue.
    pub fn check(&self) -> Result<(), ContractIssue> {
        let absvq = matches!(
            self.geometry,
            Geometry::GroupedMoeAbsVqW1 { .. } | Geometry::GroupedMoeAbsVqW2Combine { .. }
        );
        let conv2d = matches!(self.geometry, Geometry::Conv2d { .. });
        ensure(absvq || self.weight_codec().is_some(), || {
            ContractIssue::WeightEncoding(self.weight_enc)
        })?;
        ensure(
            self.act_codec().is_some() || (conv2d && self.act_enc == QuantEncoding::U8),
            || ContractIssue::ActivationEncoding(self.act_enc),
        )?;
        ensure(
            self.out_codec().is_some() || (conv2d && self.out_enc == QuantEncoding::U8),
            || ContractIssue::OutputEncoding(self.out_enc),
        )?;
        self.geometry.check_sizes()?;

        let mut names = Names {
            symbols: self.epilogue_symbols().iter().copied().collect(),
            buffers: BTreeSet::new(),
            scalars: BTreeSet::new(),
        };
        for param in self.full_cuda_params() {
            let name = param.name();
            ensure(!name.is_empty(), || ContractIssue::EmptyName)?;
            ensure(
                !names.buffers.contains(name) && !names.scalars.contains(name),
                || ContractIssue::DuplicateParam(name.to_owned()),
            )?;
            match param {
                TileParam::Buffer { name, .. } => names.buffers.insert(name),
                TileParam::Scalar { name, .. } => names.scalars.insert(name),
            };
        }
        // An extra scalar of this name takes the place of the weight scale.
        if names.scalars.contains("outer_scale") {
            names.symbols.insert("outer_scale");
        }
        self.epilogue
            .as_ref()
            .map_or(Ok(()), |expr| check_epilogue(expr, &names))
    }
}

fn check_buffer(load: ContractLoad, name: &str, names: &Names<'_>) -> Result<(), ContractIssue> {
    ensure(names.buffers.contains(name), || {
        ContractIssue::UnknownBuffer(load, name.to_owned())
    })
}

fn check_epilogue(expr: &TileExpr, names: &Names<'_>) -> Result<(), ContractIssue> {
    let known = |name: &str| names.symbols.contains(name) || names.scalars.contains(name);
    match expr {
        TileExpr::Var(name) => ensure(known(name), || ContractIssue::UnknownSymbol {
            name: name.clone(),
            available: names.symbols.iter().map(|&name| name.to_owned()).collect(),
        }),
        TileExpr::Param(name) => ensure(known(name), || ContractIssue::UnknownScalar(name.clone())),
        TileExpr::LoadScalar { buf, index } => {
            check_buffer(ContractLoad::Scalar, buf, names)?;
            check_index(index, names)
        }
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => {
            check_buffer(ContractLoad::ScalarOr, buf, names)?;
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
        TileExpr::LoadTile { buf, base } => {
            check_buffer(ContractLoad::Tile, buf, names)?;
            check_index(base, names)
        }
        TileExpr::ConstF32(_) | TileExpr::ConstI32(_) | TileExpr::IndexAsF32(_) => Ok(()),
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
        TileExpr::LoadPtrTile { .. } => Err(ContractIssue::PointerTile),
        TileExpr::Reduce { .. } | TileExpr::Mean(_) | TileExpr::Fwht256(_) => {
            Err(ContractIssue::Reduction)
        }
        TileExpr::Macro { op, args } => {
            ensure(args.len() == op.arity(), || {
                ContractIssue::MacroArity(*op, args.len())
            })?;
            ensure(!op.introduces_reduction(), || {
                ContractIssue::ReductionMacro(*op)
            })?;
            args.iter().try_for_each(|arg| check_epilogue(arg, names))
        }
    }
}

fn check_index(index: &IndexExpr, names: &Names<'_>) -> Result<(), ContractIssue> {
    match index {
        IndexExpr::Const(_)
        | IndexExpr::Row
        | IndexExpr::Group
        | IndexExpr::Elem
        | IndexExpr::GridRows
        | IndexExpr::GridGroups => Ok(()),
        IndexExpr::Param(name) => ensure(names.scalars.contains(name), || {
            ContractIssue::UnknownIndex(name.clone())
        }),
        IndexExpr::LoopVar(name) => Err(ContractIssue::LoopVariable(name.clone())),
        IndexExpr::LoadInt { buf, index } => {
            check_buffer(ContractLoad::Index, buf, names)?;
            check_index(index, names)
        }
        IndexExpr::LoadPtrInt { ptr, index, .. } => {
            check_index(ptr, names)?;
            check_index(index, names)
        }
        IndexExpr::Select {
            then_val, else_val, ..
        } => {
            check_index(then_val, names)?;
            check_index(else_val, names)
        }
        IndexExpr::Add(a, b)
        | IndexExpr::Sub(a, b)
        | IndexExpr::Mul(a, b)
        | IndexExpr::Div(a, b)
        | IndexExpr::Mod(a, b) => {
            check_index(a, names)?;
            check_index(b, names)
        }
    }
}
