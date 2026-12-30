//! Version 35 checks the structure of descriptors and intrinsic kernels.
use std::collections::BTreeSet;

use laminar_core::{
    dsl::{
        AbsVqVariant, ArgRole, ContractGeometry as Geometry, ContractIssue, ContractSpec,
        CustomKernelOp, IndexCmpOp, IndexCond, IndexExpr as Index, IntrinsicIssue, KernelBody,
        MemLayout, OutputFusion, QuantEncoding as Q, ScanExecMode as Mode, ScanField, ScanKind,
        ScanSpec, TileBinaryOp, TileExpr as E, TileMacroOp as M, TileParam, TileReduceKind,
        TileUnaryOp, TiledGemmSpec, TiledGemmSwizzle, UtilityOp, UtilitySpec,
    },
    lang::parser::{SpecIssue, SpecRequest, parse_module_unresolved},
};

mod parser_support;
#[path = "parser_support/random.rs"]
mod random;
use parser_support::{PARSER, compile};
use random::Random;

const MACROS: [M; 13] = [
    M::RmsNorm,
    M::RmsNorm1p,
    M::RmsNormCentered,
    M::RmsNormWeightless,
    M::RmsNormMode,
    M::SiluMul,
    M::GatedAdd,
    M::UnitNorm,
    M::Softcap,
    M::Relu,
    M::RequantU8,
    M::UpsampleAdd,
    M::SoftmaxNorm,
];
const ENCODINGS: [Q; 16] = [
    Q::F64,
    Q::F32,
    Q::Bf16,
    Q::F16,
    Q::Fp8E4m3,
    Q::Int8,
    Q::Mxfp8,
    Q::Nvfp4,
    Q::Int4G32,
    Q::Int4G64,
    Q::U8,
    Q::U16,
    Q::I32,
    Q::U32,
    Q::I64,
    Q::U64,
];
/// Names of every kind, in the place of a buffer, scalar or variable.
const STRANGE: [&str; 9] = [
    "",
    "acc",
    "outer_scale",
    "gate",
    "up",
    "routed",
    "x",
    "missing",
    "s",
];

fn buffer(name: &str) -> TileParam {
    TileParam::Buffer {
        name: name.to_owned(),
        role: ArgRole::ActivationIn,
        encoding: Q::Bf16,
        read_only: true,
        layout: MemLayout::RowMajor,
        shape: None,
    }
}

fn scalar(name: &str) -> TileParam {
    TileParam::Scalar {
        name: name.to_owned(),
        encoding: Q::I32,
    }
}

/// The names that usually resolve in an epilogue.
#[derive(Clone, Copy)]
struct Names {
    buffers: &'static [&'static str],
    scalars: &'static [&'static str],
    variables: &'static [&'static str],
}

/// Every part of a descriptor is usually valid, so that late checks also run.
struct Specs {
    random: Random,
    names: Names,
}

impl Specs {
    fn name(&mut self, usual: &[&str]) -> String {
        let usual = if self.random.one_in(40) {
            &STRANGE
        } else {
            usual
        };
        self.random.pick(usual).to_owned()
    }

    fn index(&mut self, depth: usize) -> Index {
        let choice = self.random.below(if depth == 0 { 6 } else { 14 });
        if choice == 0 && self.random.one_in(20) {
            return Index::LoopVar("i".to_owned());
        }
        let mut next = || Box::new(self.index(depth - 1));
        match choice {
            0 => Index::Row,
            1 => self.random.pick(&[Index::GridRows, Index::GridGroups]),
            2 => self.random.pick(&[Index::Elem, Index::Group]),
            3 => Index::Const(4),
            6 => Index::Add(next(), next()),
            7 => Index::Sub(next(), next()),
            8 => Index::Mul(next(), next()),
            9 => Index::Div(next(), next()),
            10 => Index::Mod(next(), next()),
            11 => Index::LoadPtrInt {
                ptr: next(),
                encoding: Q::I32,
                index: next(),
            },
            12 => Index::LoadInt {
                buf: self.name(self.names.buffers),
                index: Box::new(self.index(depth - 1)),
            },
            13 => Index::Select {
                cond: Box::new(self.cond(depth - 1)),
                then_val: Box::new(self.index(depth - 1)),
                else_val: Box::new(self.index(depth - 1)),
            },
            _ => Index::Param(self.name(self.names.scalars)),
        }
    }

    fn cond(&mut self, depth: usize) -> IndexCond {
        match self.random.below(if depth == 0 { 2 } else { 4 }) {
            0 => IndexCond::NonNull(self.name(self.names.buffers)),
            2 => IndexCond::And(
                Box::new(self.cond(depth - 1)),
                Box::new(self.cond(depth - 1)),
            ),
            3 => IndexCond::Or(
                Box::new(self.cond(depth - 1)),
                Box::new(self.cond(depth - 1)),
            ),
            _ => IndexCond::Cmp {
                op: IndexCmpOp::Eq,
                lhs: Box::new(self.index(depth)),
                rhs: Box::new(self.index(depth)),
            },
        }
    }

    fn call(&mut self, depth: usize) -> E {
        let op = self.random.pick(&MACROS);
        let reduces = !matches!(
            op,
            M::SiluMul | M::GatedAdd | M::Softcap | M::Relu | M::RequantU8 | M::UpsampleAdd
        );
        if reduces && !self.random.one_in(12) {
            return E::Var(self.name(self.names.variables));
        }
        let extra = usize::from(self.random.one_in(25));
        E::Macro {
            op,
            args: (0..op.arity() + extra)
                .map(|_| self.expr(depth - 1))
                .collect(),
        }
    }

    fn expr(&mut self, depth: usize) -> E {
        if self.random.one_in(250) {
            let expr = Box::new(E::ConstF32(1.0));
            return match self.random.below(4) {
                0 => E::Reduce {
                    kind: TileReduceKind::Sum,
                    expr,
                },
                1 => E::Mean(expr),
                2 => E::Fwht256(expr),
                _ => E::LoadPtrTile {
                    ptr: Index::Row,
                    encoding: Q::F32,
                    base: Index::Row,
                },
            };
        }
        let choice = self.random.below(if depth == 0 { 7 } else { 13 });
        let mut next = || Box::new(self.expr(depth - 1));
        match choice {
            0 => E::Param(self.name(self.names.scalars)),
            1 => E::ConstF32(0.5),
            2 => E::ConstI32(2),
            3 => E::IndexAsF32(self.index(1)),
            4 => {
                let buf = self.name(self.names.buffers);
                let index = self.index(2);
                if self.random.one_in(30) {
                    E::LoadTile { buf, base: index }
                } else {
                    E::LoadScalar { buf, index }
                }
            }
            7 => E::Unary {
                op: TileUnaryOp::Neg,
                operand: next(),
            },
            8 => E::Binary {
                op: TileBinaryOp::Add,
                lhs: next(),
                rhs: next(),
            },
            9 => E::Fma {
                a: next(),
                b: next(),
                c: next(),
            },
            10 => E::Select {
                cond: next(),
                then_val: next(),
                else_val: next(),
            },
            11 => E::LoadScalarOpt {
                buf: self.name(self.names.buffers),
                index: self.index(1),
                default: Box::new(self.expr(depth - 1)),
            },
            12 => self.call(depth),
            _ => E::Var(self.name(self.names.variables)),
        }
    }

    fn epilogue(&mut self) -> Option<E> {
        (!self.random.one_in(4)).then(|| self.expr(2))
    }

    fn field(&mut self, usual: &str) -> Option<String> {
        if self.random.one_in(25) {
            None
        } else if self.random.one_in(100) {
            Some(self.random.pick(&STRANGE).to_owned())
        } else {
            Some(usual.to_owned())
        }
    }

    fn scan(&mut self) -> ScanSpec {
        const BUFFERS: [&str; 10] = [
            "x", "weight", "decay", "state", "out", "hist", "ptrs", "ids", "parent", "n",
        ];
        // Buffers and scalars have separate names, so both can be called `n`.
        const SCALARS: [&str; 7] = ["n", "channels", "batch", "window", "s", "stride", "save"];
        self.names = Names {
            buffers: &BUFFERS,
            scalars: &SCALARS,
            variables: &["acc"],
        };
        let mut params: Vec<_> = BUFFERS.map(buffer).to_vec();
        params.extend(SCALARS.map(scalar));
        let param = self.random.below(params.len());
        match self.random.below(20) {
            0 => params.push(params[param].clone()),
            1 => {
                params.remove(param);
            }
            _ => {}
        }
        let batch_on_y = self.random.one_in(2);
        let rows_per_block = self.random.pick(&[0, 1, 4, 8, u32::MAX]);
        let mode = self.random.pick(&[
            Mode::Sequential,
            Mode::Parallel { rows_per_block },
            Mode::UpdateStateOnly,
            Mode::VerifyHistory,
            Mode::BatchIndirect { batch_on_y },
            Mode::BatchVerifyIndirect { batch_on_y },
            Mode::InPlaceSnapshots,
            Mode::VerifyRecord,
            Mode::CommitReplay,
            Mode::CommitReplayBatch,
            Mode::CommitReplayMultiSlot,
        ]);
        let floats = [Q::F32, Q::F16, Q::Bf16, Q::Fp8E4m3];
        let encodings = if self.random.one_in(30) {
            &ENCODINGS[..]
        } else {
            &floats
        };
        let kinds = [
            ScanKind::CausalConv1d,
            ScanKind::LinearRecurrence,
            ScanKind::DeltaRule,
        ];
        ScanSpec {
            params,
            kind: self.random.pick(&kinds),
            mode,
            kernel_size: if self.random.one_in(20) {
                self.random
                    .pick(&[0, 1, 17, 1 << 32, (1 << 32) + 4, usize::MAX])
            } else {
                self.random.pick(&[2, 4, 16])
            },
            dilation: if self.random.one_in(20) {
                self.random.pick(&[0, 17, (1 << 32) + 1, usize::MAX])
            } else {
                self.random.pick(&[1, 3, 16])
            },
            state_enc: self.random.pick(encodings),
            householder_rank: if self.random.one_in(30) {
                self.random.pick(&[0, 5, u32::MAX])
            } else {
                self.random.pick(&[1, 4])
            },
            input_buf: self.field("x").unwrap_or_default(),
            weight_buf: self.field("weight"),
            decay_buf: self.field("decay"),
            state_buf: self.field("state"),
            output_buf: self.field("out"),
            hist_buf: self.field("hist"),
            ptrs_buf: self.field("ptrs"),
            slot_ids_buf: self.field("ids"),
            branch_parent_buf: self.field("parent"),
            channels_param: self.field("channels").unwrap_or_default(),
            rows_param: self.field("n"),
            batch_param: self.field("batch"),
            window_param: self.field("window"),
            input_stride_param: self.field("stride"),
            save_snapshots_param: self.field("save"),
            epilogue: self.epilogue(),
            ..ScanSpec::causal_conv1d(8, 4, false, Q::F32)
        }
    }

    fn size(&mut self) -> usize {
        if self.random.one_in(60) {
            self.random.pick(&[0, 255, 1 << 32, (1 << 32) + 255])
        } else {
            self.random.pick(&[256, 512, (1 << 32) + 256])
        }
    }

    fn geometry(&mut self) -> Geometry {
        let [hidden, intermediate, top_k] = [(); 3].map(|()| self.size());
        let variant = AbsVqVariant::V4d256;
        match self.random.below(7) {
            0 => Geometry::DenseGemv {
                m: hidden,
                k: intermediate,
            },
            1 => Geometry::GroupedMoeGateUp {
                hidden,
                intermediate,
                top_k,
            },
            2 => Geometry::GroupedMoeDownCombine {
                hidden,
                intermediate,
                top_k,
            },
            3 => Geometry::GroupedMoeAbsVqW1 {
                hidden,
                intermediate,
                top_k,
                variant,
            },
            4 => Geometry::GroupedMoeAbsVqW2Combine {
                hidden,
                intermediate,
                top_k,
                variant,
            },
            5 => Geometry::TiledGemm {
                m: hidden,
                n: intermediate,
                k: top_k,
            },
            _ => Geometry::Conv2d {
                in_ch: hidden,
                out_ch: intermediate,
                in_h: self.size(),
                in_w: self.size(),
                kernel_h: self.random.pick(&[1, 3, 256, 257]),
                kernel_w: self.random.pick(&[1, 3, 256, 257]),
                stride: top_k,
                pad: self.random.pick(&[0, 1, 1, 1]),
                packed_weights: false,
            },
        }
    }

    fn encoding(&mut self) -> Q {
        if self.random.one_in(30) {
            self.random.pick(&ENCODINGS)
        } else {
            self.random.pick(&[Q::Bf16, Q::Nvfp4, Q::Int4G64, Q::F16])
        }
    }

    fn contract(&mut self) -> ContractSpec {
        let geometry = self.geometry();
        let variables: &[&str] = match geometry {
            Geometry::GroupedMoeGateUp { .. } => &["gate", "up"],
            Geometry::GroupedMoeDownCombine { .. } | Geometry::GroupedMoeAbsVqW2Combine { .. } => {
                &["routed"]
            }
            _ => &["acc"],
        };
        self.names = Names {
            buffers: &["residual", "bias"],
            scalars: &["s", "t"],
            variables,
        };
        let mut extra_params = vec![buffer("residual"), scalar("s"), buffer("bias"), scalar("t")];
        if self.random.one_in(10) {
            let name = self.random.pick(&["outer_scale", "acc", "", "s", "x", "M"]);
            let declare = self.random.pick(&[buffer as fn(&str) -> TileParam, scalar]);
            extra_params.push(declare(name));
        }
        ContractSpec {
            geometry,
            weight_enc: self.encoding(),
            act_enc: self.encoding(),
            out_enc: self.encoding(),
            round_expert: None,
            extra_params,
            epilogue: self.epilogue(),
        }
    }
}

impl Specs {
    /// A tile size that fits one of the ABI variants, and sometimes no variant.
    fn tile(&mut self) -> [u32; 3] {
        let narrow = self.random.one_in(2);
        let mut tile = if narrow {
            [
                self.random.pick(&[1, 1, 1, 2, 4, 5, 8]),
                self.random.pick(&[1, 2, 4, 8, 12]),
                16,
            ]
        } else {
            [16, self.random.pick(&[16, 64]), 32]
        };
        if self.random.one_in(8) {
            let at = self.random.below(3);
            tile[at] = self.random.pick(&[0, 1, 6, 9, 15, 24, 1 << 31]);
        }
        tile
    }

    fn gemm(&mut self) -> TiledGemmSpec {
        self.names = Names {
            buffers: &["residual", "bias"],
            scalars: &["s", "t"],
            variables: &["acc", "acc", "acc", "outer_scale"],
        };
        let mut extra_params = vec![buffer("residual"), scalar("s"), buffer("bias"), scalar("t")];
        if self.random.one_in(10) {
            let name = self
                .random
                .pick(&["residual", "s", "x", "M", "m", "k", "a"]);
            let declare = self.random.pick(&[buffer as fn(&str) -> TileParam, scalar]);
            extra_params.push(declare(name));
        } else if self.random.one_in(15) {
            extra_params.truncate(self.random.below(3));
        }
        let [bm, bn, bk] = self.tile();
        let [m, n, k] = [(); 3].map(|()| {
            if self.random.one_in(80) {
                self.random.pick(&[0, 1 << 32])
            } else {
                256
            }
        });
        let half = [Q::Bf16, Q::Bf16, Q::Bf16, Q::F32];
        let weights = [Q::Bf16, Q::Bf16, Q::Nvfp4, Q::Nvfp4, Q::Mxfp8, Q::Int8];
        let mut encoding = |usual: &[Q]| {
            if self.random.one_in(30) {
                self.random.pick(&ENCODINGS)
            } else {
                self.random.pick(usual)
            }
        };
        let [weight_enc, act_enc, out_enc] = [encoding(&weights), encoding(&half), encoding(&half)];
        TiledGemmSpec {
            m,
            n,
            k,
            bm,
            bn,
            bk,
            weight_enc,
            act_enc,
            out_enc,
            stages: if self.random.one_in(30) {
                self.random.pick(&[0, 5, u32::MAX])
            } else {
                self.random.pick(&[1, 4])
            },
            swizzle: TiledGemmSwizzle::None,
            output_fusion: self.random.pick(&[
                OutputFusion::Single,
                OutputFusion::DualSwiGlu,
                OutputFusion::MultiConcat,
                OutputFusion::LmHead,
            ]),
            trans_a: false,
            trans_b: true,
            accumulate: false,
            interleaved_scales: self.random.one_in(4),
            scalar_outer_scale: self.random.one_in(2),
            u32_dims: self.random.one_in(2),
            strided_io: self.random.one_in(2),
            extra_params,
            epilogue: self.epilogue(),
        }
    }
}

/// Keep the variant and the first operands of an issue, but no names or numbers.
fn kind(issue: &SpecIssue) -> String {
    let text = format!("{issue:?}");
    let end = text.find(['"', '{']).unwrap_or(text.len());
    text[..end].replace(|c: char| c.is_ascii_digit(), "")
}

#[test]
fn seeded_specs_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let mut specs = Specs {
        random: Random(34),
        names: Names {
            buffers: &[],
            scalars: &[],
            variables: &[],
        },
    };
    let mut seen = [(); 3].map(|()| BTreeSet::new());
    let mut valid = [0; 3];
    for case in 0..18000 {
        let family = case % 3;
        let (scan, contract, gemm);
        let (request, expected) = if family == 0 {
            scan = specs.scan();
            (
                SpecRequest::Scan(&scan),
                scan.check().map_err(SpecIssue::Scan),
            )
        } else if family == 1 {
            contract = specs.contract();
            (
                SpecRequest::Contract(&contract),
                contract.check().map_err(SpecIssue::Contract),
            )
        } else {
            gemm = specs.gemm();
            (
                SpecRequest::TiledGemm(&gemm),
                gemm.check().map_err(SpecIssue::TiledGemm),
            )
        };
        let actual = parser.check_spec(request)?;
        assert_eq!(actual, expected, "case {case}: {request:#?}");
        match expected {
            Ok(()) => valid[family] += 1,
            Err(issue) => {
                seen[family].insert(kind(&issue));
            }
        }
    }
    // Every issue occurs in each family.
    for (family, issues) in [
        "DuplicateBuffer DuplicateScalar Undeclared StateEncoding HouseholderRank KernelSize \
         Dilation KindRequires ModeRequires EmptyBlock TileLoad UnknownBuffer UnknownScalar \
         UnknownVariable UnknownIndex LoopVariable Reduction",
        "WeightEncoding ActivationEncoding OutputEncoding Size KernelTooLarge EmptyName \
         DuplicateParam UnknownSymbol UnknownScalar UnknownBuffer UnknownIndex LoopVariable \
         PointerTile Reduction MacroArity ReductionMacro",
        "EmptySize GemvActivation GemvWidth StridedTile SmallTile TileSize Stages WeightEncoding \
         ActivationEncoding OutputEncoding OutputFormat MissingScales DuplicateBuffer \
         DuplicateScalar TileLoad UnknownBuffer UnknownScalar UnknownVariable Reduction \
         UnknownIndex LoopVariable",
    ]
    .into_iter()
    .enumerate()
    {
        for issue in issues.split_whitespace() {
            let found = |text: &String| text.split(['(', ')', ' ']).nth(1) == Some(issue);
            assert!(
                seen[family].iter().any(found),
                "{issue} {:#?}",
                seen[family]
            );
        }
    }
    for field in ScanField::ALL {
        let text = format!("Scan(Undeclared({field:?}, ");
        assert!(seen[0].contains(&text), "{text} {:#?}", seen[0]);
    }
    assert!(valid.iter().all(|&count| count > 1200), "{valid:?}");
    Ok(())
}

#[test]
fn format_symbol_and_macro_tables_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let check = |spec: &ContractSpec| -> anyhow::Result<()> {
        let actual = parser.check_spec(SpecRequest::Contract(spec))?;
        let expected = spec.check().map_err(SpecIssue::Contract);
        assert_eq!(actual, expected, "{spec:?}");
        Ok(())
    };
    let [hidden, intermediate, top_k] = [256; 3];
    let variant = AbsVqVariant::V8d256;
    let geometries = [
        Geometry::DenseGemv { m: 1, k: 1 },
        Geometry::GroupedMoeGateUp {
            hidden,
            intermediate,
            top_k,
        },
        Geometry::GroupedMoeDownCombine {
            hidden,
            intermediate,
            top_k,
        },
        Geometry::GroupedMoeAbsVqW1 {
            hidden,
            intermediate,
            top_k,
            variant,
        },
        Geometry::GroupedMoeAbsVqW2Combine {
            hidden,
            intermediate,
            top_k,
            variant,
        },
        Geometry::TiledGemm { m: 1, n: 1, k: 1 },
        Geometry::Conv2d {
            in_ch: 1,
            out_ch: 1,
            in_h: 1,
            in_w: 1,
            kernel_h: 1,
            kernel_w: 1,
            stride: 1,
            pad: 0,
            packed_weights: false,
        },
    ];
    for geometry in geometries {
        let good = ContractSpec {
            geometry,
            weight_enc: Q::F32,
            act_enc: Q::F32,
            out_enc: Q::F32,
            round_expert: None,
            extra_params: Vec::new(),
            epilogue: None,
        };
        for encoding in ENCODINGS {
            let mut specs = [(); 3].map(|()| good.clone());
            specs[0].weight_enc = encoding;
            specs[1].act_enc = encoding;
            specs[2].out_enc = encoding;
            for spec in &specs {
                check(spec)?;
            }
            for name in STRANGE {
                for expr in [E::Var(name.to_owned()), E::Param(name.to_owned())] {
                    check(&ContractSpec {
                        weight_enc: encoding,
                        epilogue: Some(expr),
                        ..good.clone()
                    })?;
                }
            }
        }
        for op in MACROS {
            for count in 0..6 {
                let args = vec![E::ConstF32(1.0); count];
                check(&ContractSpec {
                    epilogue: Some(E::Macro { op, args }),
                    ..good.clone()
                })?;
            }
        }
    }
    Ok(())
}

#[test]
fn utility_formats_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    // The operations are declared without gaps, so their names cover every number.
    let names = include_str!("../../laminar-core/src/lang/parser/descriptors.rs");
    let mut ops = BTreeSet::new();
    for name in names
        .split('"')
        .filter(|name| !name.contains(char::is_whitespace))
    {
        let source = format!("kernel k {{ utility_desc(op = {name}); }}");
        let Ok(module) = parse_module_unresolved(&source, None) else {
            continue;
        };
        let KernelBody::UtilityDesc(spec) = &module.kernels[0].body else {
            continue;
        };
        if ops.insert(spec.op as u32) {
            let mut valid = 0;
            for in_enc in ENCODINGS {
                for out_enc in ENCODINGS {
                    let spec = UtilitySpec {
                        in_enc,
                        out_enc,
                        ..spec.clone()
                    };
                    let expected = spec.check().map_err(SpecIssue::Utility);
                    valid += usize::from(expected.is_ok());
                    assert_eq!(
                        parser.check_spec(SpecRequest::Utility(&spec))?,
                        expected,
                        "{spec:?}"
                    );
                }
            }
            // Both encodings are fixed, one of them, or none.
            assert!([1, 16, 256].contains(&valid), "{name} {valid}");
        }
    }
    let last = UtilityOp::Fwht256Bf16 as u32;
    assert_eq!(ops, (0..=last).collect());
    Ok(())
}

/// A change to a valid intrinsic kernel.
type Edit = fn(&mut CustomKernelOp);

#[test]
fn intrinsic_structure_matches_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let source = "kernel k(act x: f32, out y: f32, param n: u32, param m: i32) {
        schedule { threads: 32 }
        grid (4, 2, 1);
        intrinsic cpu { body r#\";\"#; }
        intrinsic metal { body r#\";\"#; }
    }";
    let module = parse_module_unresolved(source, None)?;
    let KernelBody::Custom(good) = &module.kernels[0].body else {
        anyhow::bail!("expected an intrinsic kernel");
    };
    let name = || good.op_name.clone();
    let edits: [(Edit, Option<IntrinsicIssue>); 14] = [
        (|_| {}, None),
        (|k| k.args.clear(), None),
        (|k| k.scalar_params.clear(), None),
        (
            |k| k.op_name = " \u{2003}".into(),
            Some(IntrinsicIssue::EmptyName),
        ),
        (
            |k| k.grid_expr[0] = 0,
            Some(IntrinsicIssue::EmptyGrid(name(), [0, 2, 1])),
        ),
        (
            |k| k.grid_expr[2] = 0,
            Some(IntrinsicIssue::EmptyGrid(name(), [4, 2, 0])),
        ),
        (
            |k| k.targets.clear(),
            Some(IntrinsicIssue::NoTargets(name())),
        ),
        (
            |k| k.args[0].name.clear(),
            Some(IntrinsicIssue::EmptyArg(name())),
        ),
        (
            |k| k.args[1].name = "\t".into(),
            Some(IntrinsicIssue::EmptyArg(name())),
        ),
        (
            |k| k.scalar_params[0].0.clear(),
            Some(IntrinsicIssue::EmptyScalar(name())),
        ),
        (
            |k| k.scalar_params[1].1 = " ".into(),
            Some(IntrinsicIssue::EmptyScalar(name())),
        ),
        // The first issue wins.
        (
            |k| {
                k.targets.clear();
                k.args[0].name.clear();
            },
            Some(IntrinsicIssue::NoTargets(name())),
        ),
        (
            |k| {
                k.args[1].name.clear();
                k.scalar_params[0].1.clear();
            },
            Some(IntrinsicIssue::EmptyArg(name())),
        ),
        (
            |k| {
                k.grid_expr[1] = 0;
                k.targets.clear();
            },
            Some(IntrinsicIssue::EmptyGrid(name(), [4, 0, 1])),
        ),
    ];
    for (edit, issue) in edits {
        let mut kernel = good.clone();
        edit(&mut kernel);
        let expected = issue.map_or(Ok(()), Err);
        assert_eq!(kernel.check(), expected, "{kernel:?}");
        assert_eq!(
            parser.check_spec(SpecRequest::Intrinsic(&kernel))?,
            expected.map_err(SpecIssue::Intrinsic),
            "{kernel:?}"
        );
    }
    Ok(())
}

#[test]
fn padding_uses_all_bits() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let mut random = Random(35);
    let edges = [
        1,
        2,
        (1 << 31) - 1,
        1 << 31,
        (1 << 32) - 1,
        1 << 32,
        (1 << 32) + 1,
        (1 << 63) - 1,
        1 << 63,
        usize::MAX - 1,
        usize::MAX,
    ];
    let mut valid = 0;
    for case in 0..3000 {
        let mut near = || {
            let edge: usize = random.pick(&edges);
            edge.saturating_add(random.below(3))
                .saturating_sub(random.below(3))
                .max(1)
        };
        let [in_h, kernel_h, in_w, kernel_w] = [near(), near(), near(), near()];
        // Test paddings on both sides of the limit.
        let missing = kernel_h
            .saturating_sub(in_h)
            .max(kernel_w.saturating_sub(in_w));
        let limit = missing.div_ceil(2);
        let pad = match case % 4 {
            0 => limit,
            1 => limit.saturating_sub(1),
            2 => near(),
            _ => 0,
        };
        let spec = ContractSpec {
            geometry: Geometry::Conv2d {
                in_ch: 1,
                out_ch: 1,
                in_h,
                in_w,
                kernel_h,
                kernel_w,
                stride: 1,
                pad,
                packed_weights: false,
            },
            weight_enc: Q::F32,
            act_enc: Q::U8,
            out_enc: Q::U8,
            round_expert: None,
            extra_params: Vec::new(),
            epilogue: None,
        };
        let fits = |input: usize, kernel: usize| input as u128 + 2 * pad as u128 >= kernel as u128;
        let expected = if fits(in_h, kernel_h) && fits(in_w, kernel_w) {
            valid += 1;
            Ok(())
        } else {
            Err(ContractIssue::KernelTooLarge(spec.geometry.clone()))
        };
        assert_eq!(spec.check(), expected, "{spec:?}");
        assert_eq!(
            parser.check_spec(SpecRequest::Contract(&spec))?,
            expected.map_err(SpecIssue::Contract),
            "{spec:?}"
        );
    }
    assert!((1000..2500).contains(&valid), "{valid}");
    Ok(())
}
