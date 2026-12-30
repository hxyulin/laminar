//! Version 35 checks the structure of descriptors and intrinsic kernels.
//! Version 36 adds attention, mixtures of experts and schedules. A request holds
//! the fields of the body. Descriptors with an epilogue also send their
//! parameters and the steps of the epilogue.

use std::collections::BTreeMap;

use laminar_core::{
    dsl::{
        AttentionIssue, AttentionOp, AttentionSpec, ContractGeometry, ContractIssue,
        ContractLoad as Load, ContractSpec, CustomKernelOp, IndexCond, IndexExpr, IntrinsicIssue,
        MoeIssue, MoeSpec,
        QuantEncoding::{Int4G32, Nvfp4},
        ScanExecMode, ScanField, ScanIssue, ScanKind, ScanSpec, TileExpr, TileMacroOp, TileParam,
        TiledGemmIssue, TiledGemmSpec, UtilityIssue, UtilitySpec,
    },
    lang::{
        ParseError,
        parser::{SpecIssue, SpecRequest},
    },
};

use super::{
    WordExecutable, invalid, limits,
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
    /// Check a descriptor, the structure of an intrinsic kernel, a schedule or a
    /// lowered block kernel.
    pub fn check_spec(
        &self,
        request: SpecRequest<'_>,
    ) -> Result<Result<(), SpecIssue>, ParseError> {
        match request {
            SpecRequest::Scan(spec) => {
                let steps = Steps::new(spec.epilogue.as_ref());
                let reply = self.run_parser(&encode_scan(spec, &steps)?)?;
                reply_issue(&reply, 1, |code, site| {
                    scan_issue(code, site, spec, &steps).map(SpecIssue::Scan)
                })
            }
            SpecRequest::Contract(spec) => {
                let params = spec.full_cuda_params();
                let steps = Steps::new(spec.epilogue.as_ref());
                let reply = self.run_parser(&encode_contract(spec, &params, &steps)?)?;
                reply_issue(&reply, 2, |code, site| {
                    contract_issue(code, site, spec, &params, &steps).map(SpecIssue::Contract)
                })
            }
            SpecRequest::TiledGemm(spec) => {
                let params = spec.full_cuda_params();
                let steps = Steps::new(spec.epilogue.as_ref());
                let reply = self.run_parser(&encode_gemm(spec, &params, &steps)?)?;
                reply_issue(&reply, 3, |code, site| {
                    gemm_issue(code, site, spec, &params, &steps).map(SpecIssue::TiledGemm)
                })
            }
            SpecRequest::Utility(spec) => {
                let reply = self.run_parser(&encode_utility(spec))?;
                reply_issue(&reply, 4, |code, site| {
                    let issue = SpecIssue::Utility(UtilityIssue(spec.op));
                    ((code, site) == (34, 0)).then_some(issue)
                })
            }
            SpecRequest::Intrinsic(kernel) => {
                let reply = self.run_parser(&encode_intrinsic(kernel)?)?;
                reply_issue(&reply, 5, |code, site| {
                    intrinsic_issue(code, site, kernel).map(SpecIssue::Intrinsic)
                })
            }
            SpecRequest::Attention(spec) => {
                let reply = self.run_parser(&encode_attention(spec))?;
                reply_issue(&reply, 6, |code, site| {
                    attention_issue(code, site, spec).map(SpecIssue::Attention)
                })
            }
            SpecRequest::Moe(spec) => {
                let reply = self.run_parser(&encode_moe(spec))?;
                reply_issue(&reply, 7, |code, site| {
                    moe_issue(code, site, spec).map(SpecIssue::Moe)
                })
            }
            SpecRequest::Schedule {
                schedule,
                body,
                arch,
            } => {
                let reply = self.run_parser(&limits::encode(schedule, body, arch))?;
                reply_issue(&reply, 8, |code, site| {
                    let issue = limits::issue(code, schedule, body, arch);
                    issue.filter(|_| site == 0).map(SpecIssue::Schedule)
                })
            }
            SpecRequest::Block(kernel) => {
                let result = self.check_uniformity(kernel)?;
                Ok(result.map_err(|issue| SpecIssue::Block(issue.into())))
            }
        }
    }
}

fn reply_issue(
    reply: &[u32],
    op: u32,
    issue: impl FnOnce(u32, usize) -> Option<SpecIssue>,
) -> Result<Result<(), SpecIssue>, ParseError> {
    let version = if op > 5 { 36 } else { 35 };
    match *reply {
        [first, tag, 0, 0] if (first, tag) == (version, op) => Ok(Ok(())),
        [first, tag, code, site] if (first, tag) == (version, op) => issue(code, site as usize)
            .map(Err)
            .ok_or_else(|| invalid("descriptor check does not fit the kernel")),
        _ => Err(invalid("invalid descriptor check")),
    }
}

/// Describe an issue in a scan, or return `None` when it cannot occur there.
fn scan_issue(code: u32, site: usize, spec: &ScanSpec, steps: &Steps<'_>) -> Option<ScanIssue> {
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
        _ => match (code, *steps.list.get(site)?) {
            (16, Step::Load(Load::Tile, _) | Step::LoadPointer) => ScanIssue::TileLoad,
            (18, Step::Param(name)) => ScanIssue::UnknownScalar(name.to_owned()),
            (19, Step::Var(name)) => ScanIssue::UnknownVariable(name.to_owned()),
            (17, Step::Load(load, name)) if load != Load::Tile => {
                ScanIssue::UnknownBuffer(name.to_owned())
            }
            (20, Step::Reduce) => ScanIssue::Reduction,
            (23, Step::IndexParam(name)) => ScanIssue::UnknownIndex(name.to_owned()),
            (24, Step::IndexLoop(name)) => ScanIssue::LoopVariable(name.to_owned()),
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
    steps: &Steps<'_>,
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
        _ => match (code, *steps.list.get(site)?) {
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

/// Describe an issue in a tiled GEMM, or return `None` when it cannot occur there.
fn gemm_issue(
    code: u32,
    site: usize,
    spec: &TiledGemmSpec,
    params: &[TileParam],
    steps: &Steps<'_>,
) -> Option<TiledGemmIssue> {
    let issue = match (code, site) {
        (2, _) => match params.get(site)? {
            TileParam::Buffer { name, .. } => TiledGemmIssue::DuplicateBuffer(name.clone()),
            TileParam::Scalar { name, .. } => TiledGemmIssue::DuplicateScalar(name.clone()),
        },
        (11, 0) => TiledGemmIssue::WeightEncoding(spec.weight_enc),
        (12, 0) => TiledGemmIssue::ActivationEncoding(spec.act_enc),
        (13, 0) => TiledGemmIssue::OutputEncoding(spec.out_enc),
        (25, _) => TiledGemmIssue::EmptySize(["m", "n", "k"].get(site)?),
        (26, 0) => TiledGemmIssue::GemvActivation,
        (27, 0) => TiledGemmIssue::GemvWidth(spec.bn),
        (28, 0) => TiledGemmIssue::StridedTile,
        (29, 0) => TiledGemmIssue::SmallTile,
        (30, _) => {
            let (name, value) = *[("bm", spec.bm), ("bn", spec.bn), ("bk", spec.bk)].get(site)?;
            TiledGemmIssue::TileSize(name, value)
        }
        (31, 0) => TiledGemmIssue::Stages(spec.stages),
        (32, 0) => TiledGemmIssue::OutputFormat(spec.out_enc),
        (33, 0) => TiledGemmIssue::MissingScales,
        _ => match (code, *steps.list.get(site)?) {
            (16, Step::Load(Load::Tile, _) | Step::LoadPointer) => TiledGemmIssue::TileLoad,
            (17, Step::Load(load, name)) if load != Load::Tile => {
                TiledGemmIssue::UnknownBuffer(name.to_owned())
            }
            (23, Step::IndexParam(name)) => TiledGemmIssue::UnknownIndex(name.to_owned()),
            (24, Step::IndexLoop(name)) => TiledGemmIssue::LoopVariable(name.to_owned()),
            (18, Step::Param(name)) => TiledGemmIssue::UnknownScalar(name.to_owned()),
            (19, Step::Var(name)) => TiledGemmIssue::UnknownVariable(name.to_owned()),
            (20, Step::Reduce) => TiledGemmIssue::Reduction,
            _ => return None,
        },
    };
    Some(issue)
}

/// Describe an issue in an intrinsic kernel. None of them has a position.
fn intrinsic_issue(code: u32, site: usize, kernel: &CustomKernelOp) -> Option<IntrinsicIssue> {
    let op = kernel.op_name.clone();
    match (code, site) {
        (35, 0) => Some(IntrinsicIssue::EmptyName),
        (36, 0) => Some(IntrinsicIssue::EmptyGrid(op, kernel.grid_expr)),
        (37, 0) => Some(IntrinsicIssue::NoTargets(op)),
        (38, 0) => Some(IntrinsicIssue::EmptyArg(op)),
        (39, 0) => Some(IntrinsicIssue::EmptyScalar(op)),
        _ => None,
    }
}

/// Describe an issue in an attention descriptor. None of them has a position.
fn attention_issue(code: u32, site: usize, spec: &AttentionSpec) -> Option<AttentionIssue> {
    let (queries, caches) = (spec.num_q_heads, spec.num_kv_heads);
    let issue = match (code, site) {
        (40, 0) => AttentionIssue::CacheEncoding(spec.kv_enc),
        (41, 0)
            if spec.op != AttentionOp::SplitkReduce && matches!(spec.kv_enc, Nvfp4 | Int4G32) =>
        {
            AttentionIssue::HeadSize(spec.head_dim, spec.kv_enc)
        }
        (41, 0) if spec.head_dim == 0 => AttentionIssue::EmptyHead,
        (42, 0) => AttentionIssue::Heads { queries, caches },
        (43, 0) => AttentionIssue::HeadRatio { queries, caches },
        (44, 0) => AttentionIssue::Splits(spec.num_splits),
        (45, 0) => AttentionIssue::UnsplitCache,
        _ => return None,
    };
    Some(issue)
}

/// Describe an issue in a mixture-of-experts descriptor, or return `None` when it
/// cannot occur there.
fn moe_issue(code: u32, site: usize, spec: &MoeSpec) -> Option<MoeIssue> {
    match (code, site) {
        (46, _) => Some(MoeIssue::EmptySize(spec.sizes().get(site)?.0)),
        (47, 0) => Some(MoeIssue::TopK(spec.top_k)),
        (48, 0) => Some(MoeIssue::Experts(spec.num_experts)),
        _ => None,
    }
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

    fn steps(&mut self, steps: &Steps<'a>) -> Result<(), ParseError> {
        for step in &steps.list {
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
                Step::Load(Load::Index | Load::NonNull, name) => [11, self.symbol(name)?, 0, 0],
            };
            self.words.extend(words);
        }
        Ok(())
    }

    fn finish(mut self, op: u8) -> Result<Vec<u8>, ParseError> {
        self.words[0] = size(self.names.len())?;
        Ok(bytes(op, self.words))
    }
}

fn encode_scan<'a>(spec: &'a ScanSpec, steps: &Steps<'a>) -> Result<Vec<u8>, ParseError> {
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
    steps: &Steps<'a>,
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

fn encode_gemm<'a>(
    spec: &TiledGemmSpec,
    params: &'a [TileParam],
    steps: &Steps<'a>,
) -> Result<Vec<u8>, ParseError> {
    let mut encoder = Encoder::new();
    encoder
        .words
        .extend([spec.bm, spec.bn, spec.bk, spec.stages]);
    let encodings = [spec.weight_enc, spec.act_enc, spec.out_enc];
    encoder
        .words
        .extend(encodings.map(|encoding| encoding as u32));
    encoder.words.extend(
        [
            spec.interleaved_scales,
            spec.scalar_outer_scale,
            spec.u32_dims,
            spec.strided_io,
        ]
        .map(u32::from),
    );
    encoder.words.push(size(spec.extra_params.len())?);
    let sizes = [spec.m, spec.n, spec.k];
    encoder
        .words
        .extend(sizes.into_iter().flat_map(|size| halves(size as u64)));
    encoder.params(params)?;
    encoder.steps(steps)?;
    encoder.finish(3)
}

fn encode_utility(spec: &UtilitySpec) -> Vec<u8> {
    bytes(4, [spec.op as u32, spec.in_enc as u32, spec.out_enc as u32])
}

/// Names are sent as their lengths without surrounding white space.
fn encode_intrinsic(kernel: &CustomKernelOp) -> Result<Vec<u8>, ParseError> {
    let length = |text: &str| size(text.trim().len());
    let mut words = vec![
        length(&kernel.op_name)?,
        size(kernel.targets.len())?,
        size(kernel.args.len())?,
        size(kernel.scalar_params.len())?,
    ];
    words.extend(kernel.grid_expr);
    for arg in &kernel.args {
        words.push(length(&arg.name)?);
    }
    for (ty, name) in &kernel.scalar_params {
        words.extend([length(ty)?, length(name)?]);
    }
    Ok(bytes(5, words))
}

fn encode_attention(spec: &AttentionSpec) -> Vec<u8> {
    let sizes = [
        spec.head_dim,
        spec.num_q_heads,
        spec.num_kv_heads,
        spec.num_splits,
    ];
    let header = [spec.op as u32, spec.kv_enc as u32];
    let sizes = sizes.into_iter().flat_map(|size| halves(size as u64));
    bytes(6, header.into_iter().chain(sizes))
}

fn encode_moe(spec: &MoeSpec) -> Vec<u8> {
    let header = [spec.op as u32, spec.router_mode as u32];
    let sizes = spec.sizes().into_iter();
    let sizes = sizes.flat_map(|(_, size)| halves(size as u64));
    bytes(7, header.into_iter().chain(sizes))
}

pub(super) fn bytes(op: u8, words: impl IntoIterator<Item = u32>) -> Vec<u8> {
    let words = words.into_iter().flat_map(u32::to_le_bytes);
    [255, 86, op].into_iter().chain(words).collect()
}

/// The checks of an epilogue in order.
struct Steps<'a> {
    list: Vec<Step<'a>>,
}

impl<'a> Steps<'a> {
    fn new(epilogue: Option<&'a TileExpr>) -> Self {
        let mut steps = Self { list: Vec::new() };
        if let Some(expr) = epilogue {
            steps.expr(expr);
        }
        steps
    }

    fn expr(&mut self, expr: &'a TileExpr) {
        match expr {
            TileExpr::LoadTile { buf, base } => {
                self.list.push(Step::Load(Load::Tile, buf));
                self.index(base);
            }
            TileExpr::LoadPtrTile { .. } => self.list.push(Step::LoadPointer),
            TileExpr::LoadScalar { buf, index } => {
                self.list.push(Step::Load(Load::Scalar, buf));
                self.index(index);
            }
            TileExpr::LoadScalarOpt {
                buf,
                index,
                default,
            } => {
                self.list.push(Step::Load(Load::ScalarOr, buf));
                self.index(index);
                self.expr(default);
            }
            TileExpr::Select {
                cond,
                then_val,
                else_val,
            } => {
                for expr in [cond, then_val, else_val] {
                    self.expr(expr);
                }
            }
            TileExpr::Param(name) => self.list.push(Step::Param(name)),
            TileExpr::Var(name) => self.list.push(Step::Var(name)),
            TileExpr::ConstF32(_) | TileExpr::ConstI32(_) => {}
            TileExpr::IndexAsF32(index) => self.index(index),
            TileExpr::Unary { operand, .. } => self.expr(operand),
            TileExpr::Binary { lhs, rhs, .. } => {
                self.expr(lhs);
                self.expr(rhs);
            }
            TileExpr::Fma { a, b, c } => {
                for expr in [a, b, c] {
                    self.expr(expr);
                }
            }
            TileExpr::Reduce { .. } | TileExpr::Mean(_) | TileExpr::Fwht256(_) => {
                self.list.push(Step::Reduce);
            }
            TileExpr::Macro { op, args } => {
                self.list.push(Step::Macro(*op, args.len()));
                for arg in args {
                    self.expr(arg);
                }
            }
        }
    }

    fn index(&mut self, index: &'a IndexExpr) {
        match index {
            IndexExpr::Const(_)
            | IndexExpr::Row
            | IndexExpr::Group
            | IndexExpr::Elem
            | IndexExpr::GridRows
            | IndexExpr::GridGroups => {}
            IndexExpr::Param(name) => self.list.push(Step::IndexParam(name)),
            IndexExpr::LoopVar(name) => self.list.push(Step::IndexLoop(name)),
            IndexExpr::LoadInt { buf, index } => {
                self.list.push(Step::Load(Load::Index, buf));
                self.index(index);
            }
            IndexExpr::LoadPtrInt { ptr, index, .. } => {
                self.index(ptr);
                self.index(index);
            }
            IndexExpr::Select {
                cond,
                then_val,
                else_val,
            } => {
                self.cond(cond);
                self.index(then_val);
                self.index(else_val);
            }
            IndexExpr::Add(a, b)
            | IndexExpr::Sub(a, b)
            | IndexExpr::Mul(a, b)
            | IndexExpr::Div(a, b)
            | IndexExpr::Mod(a, b) => {
                self.index(a);
                self.index(b);
            }
        }
    }

    fn cond(&mut self, cond: &'a IndexCond) {
        match cond {
            IndexCond::Cmp { lhs, rhs, .. } => {
                self.index(lhs);
                self.index(rhs);
            }
            IndexCond::NonNull(buf) => self.list.push(Step::Load(Load::NonNull, buf)),
            IndexCond::And(a, b) | IndexCond::Or(a, b) => {
                self.cond(a);
                self.cond(b);
            }
        }
    }
}
