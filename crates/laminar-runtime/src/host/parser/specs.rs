//! Version 34 checks the descriptor bodies `scan` and `contract`. A request
//! holds the fields of the descriptor, its parameters and the epilogue steps.

use std::collections::BTreeMap;

use laminar_core::{
    dsl::{
        ContractGeometry, ContractIssue, ContractLoad as Load, ContractSpec, IndexExpr,
        ScanExecMode, ScanField, ScanIssue, ScanKind, ScanSpec, TileExpr, TileMacroOp, TileParam,
    },
    lang::{
        ParseError,
        parser::{SpecIssue, SpecRequest},
    },
};

use super::{
    WordExecutable, invalid,
    typecheck::{halves, size},
};

/// The empty name and the accumulators, which have fixed numbers.
const RESERVED: [&str; 6] = ["", "acc", "outer_scale", "gate", "up", "routed"];

/// One check in an epilogue.
#[derive(Clone, Copy)]
enum Step<'a> {
    Load(Load, &'a str),
    LoadPointer,
    Param(&'a str),
    Var(&'a str),
    Reduce,
    Macro(TileMacroOp, usize),
    IndexParam(&'a str),
    IndexLoop(&'a str),
}

impl WordExecutable {
    /// Check a descriptor body.
    pub fn check_spec(
        &self,
        request: SpecRequest<'_>,
    ) -> Result<Result<(), SpecIssue>, ParseError> {
        match request {
            SpecRequest::Scan(spec) => {
                let steps = steps(spec.epilogue.as_ref());
                let reply = self.run_parser(&encode_scan(spec, &steps)?)?;
                reply_issue(&reply, 1, |code, site| {
                    scan_issue(code, site, spec, &steps).map(SpecIssue::Scan)
                })
            }
            SpecRequest::Contract(spec) => {
                let params = spec.full_cuda_params();
                let steps = steps(spec.epilogue.as_ref());
                let reply = self.run_parser(&encode_contract(spec, &params, &steps)?)?;
                reply_issue(&reply, 2, |code, site| {
                    contract_issue(code, site, spec, &params, &steps).map(SpecIssue::Contract)
                })
            }
        }
    }
}

fn reply_issue(
    reply: &[u32],
    op: u32,
    issue: impl FnOnce(u32, usize) -> Option<SpecIssue>,
) -> Result<Result<(), SpecIssue>, ParseError> {
    match *reply {
        [34, tag, 0, 0] if tag == op => Ok(Ok(())),
        [34, tag, code, site] if tag == op => issue(code, site as usize)
            .map(Err)
            .ok_or_else(|| invalid("descriptor check does not fit the kernel")),
        _ => Err(invalid("invalid descriptor check")),
    }
}

/// Describe an issue in a scan, or return `None` when it cannot occur there.
fn scan_issue(code: u32, site: usize, spec: &ScanSpec, steps: &[Step<'_>]) -> Option<ScanIssue> {
    let field = || ScanField::ALL.get(site).copied();
    // These bindings are optional, so a missing one can be an issue.
    let missing = || field().filter(|field| field.binding(spec).is_none());
    let issue = match (code, site) {
        (2, _) => match spec.params.get(site)? {
            TileParam::Buffer { name, .. } => ScanIssue::DuplicateBuffer(name.clone()),
            TileParam::Scalar { name, .. } => ScanIssue::DuplicateScalar(name.clone()),
        },
        (3, _) => ScanIssue::Undeclared(field()?, field()?.binding(spec)?.to_owned()),
        (4, 0) => ScanIssue::StateEncoding(spec.state_enc),
        (5, 0) => ScanIssue::HouseholderRank(spec.householder_rank),
        (6, 0) => ScanIssue::KernelSize(spec.kernel_size),
        (7, 0) => ScanIssue::Dilation(spec.dilation),
        (8, _) => ScanIssue::KindRequires(spec.kind, spec.mode, missing()?),
        (9, _) => ScanIssue::ModeRequires(spec.mode, missing()?),
        (10, 0) => ScanIssue::EmptyBlock,
        _ => match (code, *steps.get(site)?) {
            (16, Step::Load(Load::Tile, _) | Step::LoadPointer) => ScanIssue::TileLoad,
            (17, Step::Load(Load::Scalar | Load::ScalarOr, name)) => {
                ScanIssue::UnknownBuffer(name.to_owned())
            }
            (18, Step::Param(name)) => ScanIssue::UnknownScalar(name.to_owned()),
            (19, Step::Var(name)) => ScanIssue::UnknownVariable(name.to_owned()),
            (20, Step::Reduce) => ScanIssue::Reduction,
            _ => return None,
        },
    };
    Some(issue)
}

/// Describe an issue in a contraction, or return `None` when it cannot occur there.
fn contract_issue(
    code: u32,
    site: usize,
    spec: &ContractSpec,
    params: &[TileParam],
    steps: &[Step<'_>],
) -> Option<ContractIssue> {
    let conv2d = matches!(spec.geometry, ContractGeometry::Conv2d { .. });
    let issue = match (code, site) {
        (1, _) => {
            params.get(site)?;
            ContractIssue::EmptyName
        }
        (2, _) => ContractIssue::DuplicateParam(params.get(site)?.name().to_owned()),
        (11, 0) => ContractIssue::WeightEncoding(spec.weight_enc),
        (12, 0) => ContractIssue::ActivationEncoding(spec.act_enc),
        (13, 0) => ContractIssue::OutputEncoding(spec.out_enc),
        (14, 0) => ContractIssue::Size(spec.geometry.clone()),
        (15, 0) if conv2d => ContractIssue::KernelTooLarge(spec.geometry.clone()),
        _ => match (code, *steps.get(site)?) {
            (16, Step::LoadPointer) => ContractIssue::PointerTile,
            (17, Step::Load(load, name)) => ContractIssue::UnknownBuffer(load, name.to_owned()),
            (18, Step::Param(name)) => ContractIssue::UnknownScalar(name.to_owned()),
            (19, Step::Var(name)) => {
                let mut available = spec.epilogue_symbols().to_vec();
                let outer = |param: &TileParam| param.is_scalar() && param.name() == "outer_scale";
                if params.iter().any(outer) {
                    available.push("outer_scale");
                }
                ContractIssue::UnknownSymbol {
                    name: name.to_owned(),
                    available: available.into_iter().map(str::to_owned).collect(),
                }
            }
            (20, Step::Reduce) => ContractIssue::Reduction,
            (21, Step::Macro(op, count)) => ContractIssue::MacroArity(op, count),
            (22, Step::Macro(op, _)) => ContractIssue::ReductionMacro(op),
            (23, Step::IndexParam(name)) => ContractIssue::UnknownIndex(name.to_owned()),
            (24, Step::IndexLoop(name)) => ContractIssue::LoopVariable(name.to_owned()),
            _ => return None,
        },
    };
    Some(issue)
}

struct Encoder<'a> {
    names: BTreeMap<&'a str, u32>,
    words: Vec<u32>,
}

impl<'a> Encoder<'a> {
    fn new() -> Self {
        Self {
            names: RESERVED.into_iter().zip(0..).collect(),
            words: vec![0],
        }
    }

    fn symbol(&mut self, name: &'a str) -> Result<u32, ParseError> {
        let next = size(self.names.len())?;
        Ok(*self.names.entry(name).or_insert(next))
    }

    fn params(&mut self, params: &'a [TileParam]) -> Result<(), ParseError> {
        self.words.push(size(params.len())?);
        for param in params {
            let name = self.symbol(param.name())?;
            self.words.extend([param.is_scalar().into(), name, 0, 0]);
        }
        Ok(())
    }

    fn steps(&mut self, steps: &[Step<'a>]) -> Result<(), ParseError> {
        for step in steps {
            let words = match *step {
                Step::Load(Load::Tile, name) => [2, self.symbol(name)?, 0, 0],
                Step::LoadPointer => [3, 0, 0, 0],
                Step::Load(Load::Scalar | Load::ScalarOr, name) => [4, self.symbol(name)?, 0, 0],
                Step::Param(name) => [5, self.symbol(name)?, 0, 0],
                Step::Var(name) => [6, self.symbol(name)?, 0, 0],
                Step::Reduce => [7, 0, 0, 0],
                Step::Macro(op, count) => [8, op as u32, size(count)?, 0],
                Step::IndexParam(name) => [9, self.symbol(name)?, 0, 0],
                Step::IndexLoop(name) => [10, self.symbol(name)?, 0, 0],
                Step::Load(Load::Index, name) => [11, self.symbol(name)?, 0, 0],
            };
            self.words.extend(words);
        }
        Ok(())
    }

    fn finish(mut self, op: u8) -> Result<Vec<u8>, ParseError> {
        self.words[0] = size(self.names.len())?;
        let mut input = vec![255, 86, op];
        input.extend(self.words.into_iter().flat_map(u32::to_le_bytes));
        Ok(input)
    }
}

fn encode_scan<'a>(spec: &'a ScanSpec, steps: &[Step<'a>]) -> Result<Vec<u8>, ParseError> {
    let kind = match spec.kind {
        ScanKind::CausalConv1d => 0,
        ScanKind::LinearRecurrence => 1,
        ScanKind::DeltaRule => 2,
    };
    let (mode, rows) = match spec.mode {
        ScanExecMode::Sequential => (0, 0),
        ScanExecMode::Parallel { rows_per_block } => (1, rows_per_block),
        ScanExecMode::UpdateStateOnly => (2, 0),
        ScanExecMode::VerifyHistory => (3, 0),
        ScanExecMode::BatchIndirect { .. } => (4, 0),
        ScanExecMode::BatchVerifyIndirect { .. } => (5, 0),
        ScanExecMode::InPlaceSnapshots => (6, 0),
        ScanExecMode::VerifyRecord => (7, 0),
        ScanExecMode::CommitReplay => (8, 0),
        ScanExecMode::CommitReplayBatch => (9, 0),
        ScanExecMode::CommitReplayMultiSlot => (10, 0),
    };
    let mut encoder = Encoder::new();
    encoder.words.extend([kind, mode, rows]);
    encoder.words.extend(halves(spec.kernel_size as u64));
    encoder.words.extend(halves(spec.dilation as u64));
    encoder
        .words
        .extend([spec.state_enc as u32, spec.householder_rank]);
    for field in ScanField::ALL {
        let name = field.binding(spec).map(|name| encoder.symbol(name));
        let name = name.transpose()?.map_or(0, |name| name + 1);
        encoder.words.push(name);
    }
    encoder.params(&spec.params)?;
    encoder.steps(steps)?;
    encoder.finish(1)
}

fn encode_contract<'a>(
    spec: &ContractSpec,
    params: &'a [TileParam],
    steps: &[Step<'a>],
) -> Result<Vec<u8>, ParseError> {
    let geometry = match spec.geometry {
        ContractGeometry::DenseGemv { .. } => 0,
        ContractGeometry::GroupedMoeGateUp { .. } => 1,
        ContractGeometry::GroupedMoeDownCombine { .. } => 2,
        ContractGeometry::GroupedMoeAbsVqW1 { .. } => 3,
        ContractGeometry::GroupedMoeAbsVqW2Combine { .. } => 4,
        ContractGeometry::TiledGemm { .. } => 5,
        ContractGeometry::Conv2d { .. } => 6,
    };
    let encodings = [spec.weight_enc, spec.act_enc, spec.out_enc];
    let sizes = spec.geometry.sizes();
    let mut encoder = Encoder::new();
    encoder.words.push(geometry);
    encoder
        .words
        .extend(encodings.map(|encoding| encoding as u32));
    encoder
        .words
        .extend(sizes.into_iter().flat_map(|size| halves(size as u64)));
    encoder.params(params)?;
    encoder.steps(steps)?;
    encoder.finish(2)
}

/// List the checks of an epilogue in order.
fn steps(epilogue: Option<&TileExpr>) -> Vec<Step<'_>> {
    let mut steps = Vec::new();
    if let Some(expr) = epilogue {
        push_expr(expr, &mut steps);
    }
    steps
}

fn push_expr<'a>(expr: &'a TileExpr, steps: &mut Vec<Step<'a>>) {
    match expr {
        TileExpr::LoadTile { buf, base } => {
            steps.push(Step::Load(Load::Tile, buf));
            push_index(base, steps);
        }
        TileExpr::LoadPtrTile { .. } => steps.push(Step::LoadPointer),
        TileExpr::LoadScalar { buf, index } => {
            steps.push(Step::Load(Load::Scalar, buf));
            push_index(index, steps);
        }
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => {
            steps.push(Step::Load(Load::ScalarOr, buf));
            push_index(index, steps);
            push_expr(default, steps);
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            for expr in [cond, then_val, else_val] {
                push_expr(expr, steps);
            }
        }
        TileExpr::Param(name) => steps.push(Step::Param(name)),
        TileExpr::Var(name) => steps.push(Step::Var(name)),
        TileExpr::ConstF32(_) | TileExpr::ConstI32(_) | TileExpr::IndexAsF32(_) => {}
        TileExpr::Unary { operand, .. } => push_expr(operand, steps),
        TileExpr::Binary { lhs, rhs, .. } => {
            push_expr(lhs, steps);
            push_expr(rhs, steps);
        }
        TileExpr::Fma { a, b, c } => {
            for expr in [a, b, c] {
                push_expr(expr, steps);
            }
        }
        TileExpr::Reduce { .. } | TileExpr::Mean(_) | TileExpr::Fwht256(_) => {
            steps.push(Step::Reduce);
        }
        TileExpr::Macro { op, args } => {
            steps.push(Step::Macro(*op, args.len()));
            for arg in args {
                push_expr(arg, steps);
            }
        }
    }
}

fn push_index<'a>(index: &'a IndexExpr, steps: &mut Vec<Step<'a>>) {
    match index {
        IndexExpr::Const(_)
        | IndexExpr::Row
        | IndexExpr::Group
        | IndexExpr::Elem
        | IndexExpr::GridRows
        | IndexExpr::GridGroups => {}
        IndexExpr::Param(name) => steps.push(Step::IndexParam(name)),
        IndexExpr::LoopVar(name) => steps.push(Step::IndexLoop(name)),
        IndexExpr::LoadInt { buf, index } => {
            steps.push(Step::Load(Load::Index, buf));
            push_index(index, steps);
        }
        IndexExpr::LoadPtrInt { ptr, index, .. } => {
            push_index(ptr, steps);
            push_index(index, steps);
        }
        // Rust does not check the condition either.
        IndexExpr::Select {
            then_val, else_val, ..
        } => {
            push_index(then_val, steps);
            push_index(else_val, steps);
        }
        IndexExpr::Add(a, b)
        | IndexExpr::Sub(a, b)
        | IndexExpr::Mul(a, b)
        | IndexExpr::Div(a, b)
        | IndexExpr::Mod(a, b) => {
            push_index(a, steps);
            push_index(b, steps);
        }
    }
}
