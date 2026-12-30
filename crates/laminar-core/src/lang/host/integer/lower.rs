//! One typed, guarded BlockIR kernel for the interpreter, Keel and Metal.
//! A status word per lane makes overflow deterministic without atomics.
use super::{
    IntTensor, IntType, IntegerProgram, IntegerStage, Launch, Map,
    expr::{Expression, Node},
    launch,
};
use crate::dsl::{
    ArgRole, BlockExpr as E, BlockKernel, BlockPassReport, CompiledBlockKernel, EvalPrecision,
    EvalScalar, KernelAbi, LaneStmt, LaunchGeometry, MemLayout, QuantEncoding,
    ScalarBinaryOp as Op, ScalarType as T, TileParam,
    block_dsl::{
        elementwise_1d, l_assign, l_for_u32, l_if, l_let, l_store_global, l_store_u32, load_global,
        select, u32_lit, u64_lit, var,
    },
    eval_compiled_block_ir, run_block_passes,
};
use anyhow::ensure;

const SCATTER_SYMBOL: &str = "laminar_integer_scatter_map";
const SYMBOL: &str = "laminar_integer_map";

#[derive(Default)]
struct Body {
    scatter: bool,
    iteration_args: Option<usize>,
    stmts: Vec<LaneStmt>,
    errors: Vec<E>,
}

impl Body {
    fn local(&mut self, ty: T, value: E) -> E {
        let name = format!("tmp{}", self.stmts.len());
        self.stmts.push(l_let(&name, ty, value));
        var(name)
    }

    fn checked(&mut self, ty: IntType, wide: E, unsigned: bool) -> E {
        // i32 products fit i64. Only u32 multiplication can exceed i64::MAX.
        let wide = self.local(if unsigned { T::U64 } else { T::I64 }, wide);
        let (lo, hi) = ty.limits();
        let bad = if unsigned {
            wide.clone().gt(u64_lit(u64::from(u32::MAX)))
        } else {
            wide.clone()
                .lt(E::IntLit(lo, T::I64))
                .or(wide.clone().gt(E::IntLit(hi, T::I64)))
        };
        let failed = self.local(T::Bool, bad);
        self.errors.push(failed.clone());
        let zero = if unsigned {
            u64_lit(0)
        } else {
            E::IntLit(0, T::I64)
        };
        // Keep later operations defined even for a lane whose result is withheld.
        let safe = select(failed, zero, wide);
        self.local(
            ty.scalar(),
            E::Cast {
                expr: Box::new(safe),
                to: ty.scalar(),
            },
        )
    }

    fn status(&mut self, previous: E) -> E {
        self.errors
            .drain(..)
            .rev()
            .fold(previous, |rest, flag| select(flag, u32_lit(1), rest))
    }

    fn map(&mut self, map: &Map) -> (E, E) {
        let Some(iter) = &map.iteration else {
            return (self.expr(&map.expr), self.status(u32_lit(0)));
        };
        self.iteration_args = Some(map.sig.scalars.len());
        let ty = map.sig.ty.scalar();
        self.stmts
            .push(l_let("lane_input", ty, load_global("src", ty, var("idx"))));
        let initial = self.expr(&map.expr);
        let initial_error = self.status(u32_lit(0));
        self.stmts
            .push(l_let("acc", map.sig.output.scalar(), initial));
        self.stmts.push(l_let("failed", T::U32, initial_error));

        // Keep a single checked update in BlockIR. The carried error must
        // survive even if a later update overwrites the accumulator.
        let start = self.stmts.len();
        let update = self.expr(&iter.update);
        let failed = self.status(var("failed"));
        let mut body = self.stmts.split_off(start);
        body.push(l_assign("acc", update));
        body.push(l_assign("failed", failed));
        self.stmts.push(l_for_u32(
            "step",
            u32_lit(0),
            u32_lit(iter.count),
            u32_lit(1),
            body,
        ));
        (var("acc"), var("failed"))
    }

    fn expr(&mut self, e: &Expression) -> E {
        let ty = || e.ty.expect("checked integer value");
        match &e.node {
            Node::Input if self.iteration_args.is_some() => var("lane_input"),
            Node::Input => load_global("src", ty().scalar(), var("idx")),
            Node::Index => var(if self.scatter { "offset" } else { "idx" }),
            Node::Scalar(i) if Some(*i) == self.iteration_args => var("acc"),
            Node::Scalar(i) if self.iteration_args.is_some_and(|n| *i == n + 1) => var("step"),
            Node::Scalar(i) => var(format!("arg{i}")),
            Node::Literal(v, _) => {
                if ty() == IntType::I32 {
                    E::IntLit(*v, T::I32)
                } else {
                    E::UIntLit(v.cast_unsigned(), ty().scalar())
                }
            }
            Node::Cast(to, a) => {
                let x = self.expr(a).to_i64();
                self.checked(*to, x, false)
            }
            Node::Select(p, a, b) => {
                let cond = self.expr(p);
                let yes = self.expr(a);
                let no = self.expr(b);
                self.local(ty().scalar(), select(cond, yes, no))
            }
            Node::Binary(op, left, right) => {
                let a = self.expr(left);
                let b = self.expr(right);
                match op {
                    Op::Eq => a.eq_val(b),
                    Op::Ne => a.ne_val(b),
                    Op::Lt => a.lt(b),
                    Op::Le => a.le(b),
                    Op::Gt => a.gt(b),
                    Op::Ge => a.ge(b),
                    Op::Add => self.checked(ty(), a.to_i64() + b.to_i64(), false),
                    Op::Sub => self.checked(ty(), a.to_i64() - b.to_i64(), false),
                    Op::Mul if ty() == IntType::U32 => {
                        self.checked(ty(), a.to_u64() * b.to_u64(), true)
                    }
                    Op::Mul => self.checked(ty(), a.to_i64() * b.to_i64(), false),
                    _ => unreachable!("parser restricts integer operators"),
                }
            }
        }
    }
}

// All loads precede the conditional store. At index zero use prefix[0]
// for both loads so eager selection can never address a negative index.
fn guarded_scatter(idx: E, mut stores: Vec<LaneStmt>) -> Vec<LaneStmt> {
    let zero = idx.clone().eq_val(u32_lit(0));
    let prev = idx.clone() - select(zero.clone(), u32_lit(0), u32_lit(1));
    let before = select(zero, u32_lit(0), load_global("prefix", T::U32, prev));
    let selected = var("count").gt(before).and(var("count").le(var("n")));
    stores.insert(0, l_let("offset", T::U32, var("count") - u32_lit(1)));
    vec![
        l_let("count", T::U32, load_global("prefix", T::U32, idx)),
        l_if(selected, stores, vec![]),
    ]
}

impl IntegerStage {
    fn lower(&self, scatter: bool) -> anyhow::Result<(BlockKernel, BlockPassReport)> {
        let map = self.map()?;
        let buffer = |name: &str, role, encoding| TileParam::Buffer {
            name: name.into(),
            role,
            encoding,
            read_only: role == ArgRole::ActivationIn,
            layout: MemLayout::RowMajor,
            shape: None,
        };
        let mut params = vec![
            buffer("src", ArgRole::ActivationIn, self.input_type().encoding()),
            buffer("dst", ArgRole::Output, self.output_type().encoding()),
            buffer("fault", ArgRole::Output, QuantEncoding::U32),
        ];
        if scatter {
            params.push(buffer("prefix", ArgRole::ActivationIn, QuantEncoding::U32));
            params.push(buffer("offsets", ArgRole::Output, QuantEncoding::U32));
        }
        for (i, (_, ty)) in map.sig.scalars.iter().enumerate() {
            params.push(TileParam::Scalar {
                name: format!("arg{i}"),
                encoding: if *ty == IntType::I32 {
                    QuantEncoding::I32
                } else {
                    QuantEncoding::U32
                },
            });
        }
        params.push(TileParam::Scalar {
            name: "n".into(),
            encoding: QuantEncoding::U32,
        });
        let mut kernel = elementwise_1d(
            if scatter { SCATTER_SYMBOL } else { SYMBOL },
            KernelAbi::from_tile_params(&params),
            LaunchGeometry {
                block_dim: launch::BLOCK,
                ..LaunchGeometry::default()
            },
            "n",
            |idx| {
                let mut body = Body {
                    scatter,
                    ..Body::default()
                };
                let dst = if scatter { var("offset") } else { idx.clone() };
                let (result, status) = body.map(map);
                body.stmts.push(l_store_global(
                    "dst",
                    self.output_type().scalar(),
                    dst.clone(),
                    result,
                ));
                body.stmts.push(l_store_u32("fault", dst.clone(), status));
                if scatter {
                    body.stmts.push(l_store_u32("offsets", dst, idx.clone()));
                    guarded_scatter(idx, body.stmts)
                } else {
                    body.stmts
                }
            },
        );
        let report = run_block_passes(&mut kernel)?;
        Ok((kernel, report))
    }

    /// Emit verified integer Keel code with a fixed, private entry symbol.
    #[cfg(feature = "backend-keel")]
    pub fn emit_keel(&self) -> anyhow::Result<(String, &'static str)> {
        ensure!(
            self.device() == super::Device::Cpu,
            "expected CPU placement"
        );
        let (kernel, report) = self.lower(false)?;
        Ok((crate::dsl::emit_block_kernel_keel(&kernel, &report), SYMBOL))
    }

    /// Emit verified integer Metal source.
    pub fn emit_metal(&self) -> anyhow::Result<(String, &'static str)> {
        self.emit_metal_variant(false)
    }

    #[cfg(feature = "backend-metal")]
    pub(super) fn emit_metal_variant(
        &self,
        scatter: bool,
    ) -> anyhow::Result<(String, &'static str)> {
        ensure!(
            matches!(self.device(), super::Device::Gpu(_)),
            "expected GPU placement"
        );
        let (kernel, _) = self.lower(scatter)?;
        let mut source = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
        crate::dsl::emit_block_kernel_metal(&mut source, &kernel);
        Ok((source, if scatter { SCATTER_SYMBOL } else { SYMBOL }))
    }

    /// Check argument slots and geometry before using a native entry.
    pub fn validate(&self, input: &IntTensor, args: &[u32]) -> anyhow::Result<Launch> {
        ensure!(
            input.ty() == self.input_type() && args.len() == self.args.len(),
            "invalid integer kernel arguments"
        );
        for ((_, ty), &word) in self.map()?.sig.scalars.iter().zip(args) {
            ensure!(
                *ty != IntType::U8 || u8::try_from(word).is_ok(),
                "invalid u8 argument"
            );
        }
        IntegerProgram::plan(input.len())
    }

    /// Report unsupported placement in builds without a Metal emitter.
    #[cfg(not(feature = "backend-metal"))]
    pub(super) fn emit_metal_variant(
        &self,
        _scatter: bool,
    ) -> anyhow::Result<(String, &'static str)> {
        anyhow::bail!(
            "{}: Metal emission requires laminar-core/backend-metal",
            self.name()
        )
    }

    /// Validate little-endian status words from a staged backend.
    pub fn check_status_bytes(status: &[u8]) -> anyhow::Result<()> {
        let (words, tail) = status.as_chunks::<4>();
        ensure!(tail.is_empty(), "partial integer status word");
        if let Some(i) = words.iter().position(|w| *w != [0; 4]) {
            anyhow::bail!("integer overflow at element {i}");
        }
        Ok(())
    }
}

/// Verified BlockIR interpreter for a reusable integer stage.
pub struct IntegerCpuMap {
    stage: IntegerStage,
    kernel: CompiledBlockKernel,
}
impl IntegerCpuMap {
    /// Check CPU placement and compile the guarded kernel once.
    pub fn compile(stage: &IntegerStage) -> anyhow::Result<Self> {
        ensure!(
            stage.device() == super::Device::Cpu,
            "GPU placement requires the runtime"
        );
        Ok(Self {
            stage: stage.clone(),
            kernel: CompiledBlockKernel::compile(&stage.lower(false)?.0)?,
        })
    }

    /// Run with checked integer scalar words.
    pub fn run(&self, input: &IntTensor, args: &[u32]) -> anyhow::Result<IntTensor> {
        let launch = self.stage.validate(input, args)?;
        let mut src = input.bytes();
        let mut dst = vec![0; input.len() * self.stage.output_type().width()];
        let mut status = vec![0; launch.bytes_per_buffer];
        let mut params: Vec<_> = self
            .stage
            .map()?
            .sig
            .scalars
            .iter()
            .zip(args)
            .map(|((_, ty), &v)| {
                if *ty == IntType::I32 {
                    EvalScalar::I32(v.cast_signed())
                } else {
                    EvalScalar::U32(v)
                }
            })
            .collect();
        params.push(EvalScalar::U32(launch.len));
        if !input.is_empty() {
            eval_compiled_block_ir(
                &self.kernel,
                &mut [&mut src, &mut dst, &mut status],
                &params,
                launch.grid,
                launch.block,
                EvalPrecision::F32,
            )?;
        }
        IntegerStage::check_status_bytes(&status)?;
        IntTensor::from_bytes(self.stage.output_type(), &dst)
    }
}
