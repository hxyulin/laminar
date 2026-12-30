//! Checked host IR for one dispatch, including stages submitted as CPU jobs.
//!
//! A map binds its length from the selected operands, which may be views.

use anyhow::Context as _;

use super::{Device, Launch, OutputShape, launch, legacy::BlockKind};
use crate::{
    dsl::{
        ArgRole, BlockKernel, BlockPassReport, KernelAbi, LaunchGeometry, ScalarKernelSpec,
        lower_scalar_kernel_to_block_ir, run_block_passes,
    },
    lang::Span,
};

/// An owned input with one or two logical axes.
#[derive(Clone, Debug)]
pub struct TensorInput {
    /// Storage element type in the source signature.
    pub element: crate::dsl::ScalarType,
    /// Parameter name in the entry, before inlining.
    pub name: String,
    /// Parameter declaration.
    pub span: Span,
    /// Vector length or row dimension local to the entry.
    pub length: char,
    /// Declaration of the length in the input shape.
    pub length_span: Span,
    /// Column dimension and its source location for a rank-two input.
    pub columns: Option<(char, Span)>,
}

/// Original name for the f32 pipeline's input descriptor.
pub type F32Input = TensorInput;

/// A fallible, explicit executor construction.
#[derive(Debug, Clone, Copy)]
pub struct OpenDevice {
    /// CPU or GPU selected by the constructor.
    pub device: Device,
    /// Location of the constructor expression.
    pub span: Span,
}

/// Source locations for a statically inlined helper.
#[derive(Clone, Debug)]
pub struct InlinedHelper {
    /// Name of the helper borrowing the device and input.
    pub name: String,
    /// Call in the entry.
    pub call: Span,
    /// Helper declaration.
    pub declaration: Span,
}

/// One logical argument of a checked buffer kernel, before staging.
/// Aliases keep distinct argument positions even when their owners coincide.
#[derive(Clone, Debug)]
pub struct BufferAccess {
    /// Binding at the call site.
    pub name: String,
    /// Slot of the tensor or view passed to the kernel.
    pub slot: usize,
    /// Original allocation slot after following any nested views.
    pub owner: usize,
    /// Declared activation input, write-only output or read/write state.
    pub role: ArgRole,
}

/// An operation producing one or two owned tensors.
/// The kernel may name its axes differently from the caller.
#[derive(Clone, Debug)]
pub struct F32MapDispatch {
    /// Kernel reference at the run call.
    pub span: Span,
    /// Present only when the entry dispatches through a helper.
    pub helper: Option<InlinedHelper>,
    /// Graph containing this operation, if expanded from a named graph call.
    pub graph: Option<String>,
    pub(super) name: String,
    pub(super) declaration: Span,
    pub(super) accesses: Vec<BufferAccess>,
    // Keep the checked buffer sizes and preconditions attached to the kernel
    // even if an embedding replaces the entire public dispatch.
    pub(super) outputs: Vec<OutputShape>,
    pub(super) epsilon: Option<usize>,
    pub(super) spec: ScalarKernelSpec,
    /// Verified one-store block with the staging ABI. Its scalar equivalent
    /// above is used only for the standalone Rust implementation.
    pub(super) block: Option<Box<BlockKernel>>,
    pub(super) kind: BlockKind,
}

/// One dispatch of the selected entry after lexical checks and helper inlining.
/// Each backend consumes this same resolved dispatch.
#[derive(Clone, Debug)]
pub struct HostIr {
    pub(super) entry: String,
    /// Location of the entry declaration.
    pub entry_span: Span,
    /// First entry tensor, which binds the original input dimension.
    pub input: F32Input,
    /// Executed before any launch planning or allocation.
    pub open: OpenDevice,
    /// Slots of the tensors or views consumed by this stage.
    pub inputs: Vec<usize>,
    /// Scalar slots in kernel argument order, or lexical capture order for callbacks.
    pub captures: Vec<usize>,
    /// First result binding, or None for a tail expression.
    pub output: Option<String>,
    /// The operation executed at this stage.
    pub dispatch: F32MapDispatch,
}

impl HostIr {
    /// Declared buffer arguments in source order, including the mutable one.
    /// Value kernels have no explicit output or state argument and return an empty list.
    #[must_use]
    pub fn buffer_accesses(&self) -> &[BufferAccess] {
        &self.dispatch.accesses
    }

    /// Result shapes in buffer order.
    #[must_use]
    pub fn outputs(&self) -> &[OutputShape] {
        &self.dispatch.outputs
    }

    /// Whether this stage exchanges rows and columns through a shared tile.
    #[must_use]
    pub fn is_transpose(&self) -> bool {
        self.dispatch.kind == BlockKind::Transpose
    }

    /// Whether this stage contracts two matrices over a shared inner axis.
    #[must_use]
    pub fn is_matmul(&self) -> bool {
        self.dispatch.kind == BlockKind::Matmul
    }

    /// Plan a matrix product for M rows, N columns and contraction length K.
    pub fn plan_matmul_for(&self, shape: [usize; 3]) -> anyhow::Result<Launch> {
        anyhow::ensure!(self.is_matmul(), "expected a matrix product stage");
        let tile = self.tile().context("missing product tile")?;
        super::matrix::plan_matmul_for(shape, tile).map_err(anyhow::Error::msg)
    }

    /// Workgroup barriers per tile, counting the body once for a uniform loop.
    #[must_use]
    pub fn barriers_per_tile(&self) -> usize {
        use crate::dsl::BlockStmt;
        let Some(block) = &self.dispatch.block else {
            return 0;
        };
        block
            .body
            .iter()
            .map(|stmt| match stmt {
                BlockStmt::Sync(_) => 1,
                BlockStmt::UniformFor { body, .. } => body
                    .iter()
                    .filter(|s| matches!(s, BlockStmt::Sync(_)))
                    .count(),
                _ => 0,
            })
            .sum()
    }

    /// Static shared storage per workgroup in the checked block.
    #[must_use]
    pub fn shared_bytes(&self) -> usize {
        self.dispatch
            .block
            .iter()
            .flat_map(|b| &b.shared_allocs)
            .map(crate::dsl::SharedAlloc::size_bytes)
            .sum()
    }

    /// Whether one workgroup cooperates on each row.
    #[must_use]
    pub fn is_rows(&self) -> bool {
        matches!(
            self.kernel().domain,
            crate::dsl::ScalarDomain::ReduceRows { .. }
        )
    }

    /// Capture index of an additive normalization stabilizer, when present.
    #[must_use]
    pub fn epsilon(&self) -> Option<usize> {
        self.dispatch.epsilon
    }

    /// Name selected by the embedding.
    #[must_use]
    pub fn entry_name(&self) -> &str {
        &self.entry
    }

    /// Executor selected by the entry.
    #[must_use]
    pub const fn device(&self) -> Device {
        self.open.device
    }

    /// Resolved kernel symbol.
    #[must_use]
    pub fn kernel_name(&self) -> &str {
        &self.dispatch.name
    }

    /// Declaration of the selected kernel.
    #[must_use]
    pub const fn kernel_span(&self) -> Span {
        self.dispatch.declaration
    }

    /// The checked scalar operation, including its buffer and scalar parameters.
    #[must_use]
    pub const fn kernel(&self) -> &ScalarKernelSpec {
        &self.dispatch.spec
    }

    /// Both CPU paths must accept the same placement and pass BlockIR verification.
    pub(super) fn lower_cpu(&self) -> anyhow::Result<BlockKernel> {
        Ok(self.cpu_kernel()?.0)
    }

    fn cpu_kernel(&self) -> anyhow::Result<(BlockKernel, BlockPassReport)> {
        if let Device::Gpu(index) = self.device() {
            anyhow::bail!(
                "{}: Gpu::new({index}) is unavailable for CPU execution of `{}`",
                self.open.span,
                self.entry_name()
            );
        }
        self.lower_kernel()
    }

    /// Emit verified Keel IR and the symbol used by its CPU grid thunk.
    /// The symbol is independent of user identifiers and Keel reserved words.
    pub fn emit_keel(&self) -> anyhow::Result<(String, &'static str)> {
        #[cfg(feature = "backend-keel")]
        {
            const SYMBOL: &str = "laminar_host_map";
            let (mut kernel, mut report) = self.cpu_kernel()?;
            if let Some(tile) = self.tile() {
                linear_lanes(&mut kernel, tile)?;
                // Keel iterates one linear lane loop in each 2D workgroup.
                kernel.launch.block_dim = [tile[0] * tile[1], 1, 1];
                report = run_block_passes(&mut kernel)?;
            }
            SYMBOL.clone_into(&mut kernel.name);
            Ok((crate::dsl::emit_block_kernel_keel(&kernel, &report), SYMBOL))
        }
        #[cfg(not(feature = "backend-keel"))]
        anyhow::bail!("Keel emission requires laminar-core/backend-keel")
    }

    /// Check the portable launch limits without opening a device. The runtime
    /// additionally checks the selected pipeline and device allocation limits.
    pub fn plan(len: usize) -> anyhow::Result<Launch> {
        launch::plan(len).map_err(anyhow::Error::msg)
    }

    /// Explicit thread count for a guarded block, or None for a scheduled map.
    #[must_use]
    pub fn block_threads(&self) -> Option<u32> {
        self.dispatch
            .block
            .as_ref()
            .map(|b| b.launch.block_dim[0] * b.launch.block_dim[1])
    }

    /// Logical x (column) and y (row) thread counts for a matrix block.
    #[must_use]
    pub fn tile(&self) -> Option<[u32; 2]> {
        if self.dispatch.kind == BlockKind::Flat {
            return None;
        }
        let [x, y, _] = self.dispatch.block.as_ref()?.launch.block_dim;
        Some([x, y])
    }

    /// Plan a row-major matrix block or an ordinary pointwise matrix map.
    pub fn plan_matrix_for(&self, shape: [usize; 2]) -> anyhow::Result<Launch> {
        anyhow::ensure!(self.input.columns.is_some(), "expected a matrix entry");
        anyhow::ensure!(!self.is_matmul(), "matrix product requires M, N and K");
        super::matrix::plan_matrix_for(shape, self.tile()).map_err(anyhow::Error::msg)
    }

    /// Plan this stage for a vector operand. Row reductions additionally bind
    /// their grid to the row count when matrix dimensions are available.
    pub fn plan_for(&self, len: usize) -> anyhow::Result<Launch> {
        anyhow::ensure!(
            self.tile().is_none(),
            "matrix block requires both dimensions"
        );
        launch::plan_for(len, self.block_threads()).map_err(anyhow::Error::msg)
    }

    /// Emit a verified single-entry Metal library and its entry symbol.
    /// This is an offline operation. Only the runtime opens a GPU.
    pub fn emit_metal(&self) -> anyhow::Result<(String, &'static str)> {
        anyhow::ensure!(
            matches!(self.device(), Device::Gpu(_)),
            "Metal emission requires a GPU entry"
        );
        #[cfg(feature = "backend-metal")]
        {
            // Keep source identifiers (including MSL keywords) out of shader symbols.
            const SYMBOL: &str = "laminar_host_map";
            let (mut kernel, _) = self.lower_kernel()?;
            if let Some(tile) = self.tile() {
                // Metal supplies the linear thread_index_in_threadgroup, but
                // dispatches the actual rectangular workgroup.
                linear_lanes(&mut kernel, tile)?;
                run_block_passes(&mut kernel)?;
            }
            SYMBOL.clone_into(&mut kernel.name);
            // Safe math still permits contraction within one expression on Metal.
            let mut source = String::from(
                "#include <metal_stdlib>\nusing namespace metal;\n#pragma clang fp contract(off)\n\
                 static inline float silu_f32(float x) { return x / (1.0f + exp(-x)); }\n",
            );
            crate::dsl::emit_block_kernel_metal(&mut source, &kernel);
            Ok((source, SYMBOL))
        }
        #[cfg(not(feature = "backend-metal"))]
        anyhow::bail!("Metal emission requires laminar-core/backend-metal")
    }

    fn lower_kernel(&self) -> anyhow::Result<(BlockKernel, BlockPassReport)> {
        self.verified_kernel().with_context(|| {
            format!(
                "{}: lowering kernel `{}` declared at {}",
                self.dispatch.span,
                self.kernel_name(),
                self.kernel_span()
            )
        })
    }

    fn verified_kernel(&self) -> anyhow::Result<(BlockKernel, BlockPassReport)> {
        let spec = self.kernel();
        let mut kernel = if let Some(block) = &self.dispatch.block {
            (**block).clone()
        } else {
            lower_scalar_kernel_to_block_ir(
                self.kernel_name(),
                KernelAbi::from_tile_params(&spec.params),
                LaunchGeometry {
                    block_dim: launch::BLOCK,
                    ..LaunchGeometry::default()
                },
                spec,
            )?
        };
        let report = run_block_passes(&mut kernel)?;
        let expected = if self.is_matmul() {
            self.plan_matmul_for([1, 1, 1])?
        } else if self.tile().is_some() {
            self.plan_matrix_for([1, 1])?
        } else {
            self.plan_for(1)?
        };
        anyhow::ensure!(
            kernel.launch.block_dim == expected.block,
            "verified block size differs from the host launch plan"
        );
        Ok((kernel, report))
    }
}

// Both emitters expose the linear thread number as tid_x. The only reads
// of the hardware coordinates are the two declarations checked at parse time.
#[cfg(any(feature = "backend-keel", feature = "backend-metal"))]
fn linear_lanes(kernel: &mut BlockKernel, [x, y]: [u32; 2]) -> anyhow::Result<()> {
    use crate::dsl::{
        BlockStmt,
        block_dsl::{bid_x, bid_y, tid_x, u32_lit},
    };
    if !kernel.shared_allocs.is_empty() {
        let [
            BlockStmt::Let { expr: tx, .. },
            BlockStmt::Let { expr: ty, .. },
            ..,
        ] = kernel.body.as_mut_slice()
        else {
            anyhow::bail!("unexpected shared tile after verification");
        };
        *tx = tid_x() % u32_lit(x);
        *ty = tid_x() / u32_lit(x);
        return Ok(());
    }
    let [
        BlockStmt::Let { expr: col, .. },
        BlockStmt::Let { expr: row, .. },
        BlockStmt::LanePredicated { .. },
    ] = kernel.body.as_mut_slice()
    else {
        anyhow::bail!("unexpected matrix block after verification");
    };
    *col = bid_x() * u32_lit(x) + tid_x() % u32_lit(x);
    *row = bid_y() * u32_lit(y) + tid_x() / u32_lit(x);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::host::HostProgram;

    const SOURCE: &str = "fn start(data: f32[B]) -> Result<f32[B]> {
    let cpu = Cpu::new()?;
    forward(&cpu, &data)
}
kernel unused(x: f32[N]) -> f32[N] { map i in 0..N { x[i] } }
fn forward(d: &Device, y: &f32[M]) -> Result<f32[M]> {
    d.run(square, y)
}
kernel square(a: f32[K]) -> f32[K] { map j in 0..K { a[j] * a[j] } }";

    #[test]
    fn inlining_keeps_entry_shape_and_source_sites() -> anyhow::Result<()> {
        let program = HostProgram::parse(SOURCE, "start")?;
        let ir = program.ir();
        assert_eq!(ir.entry_name(), "start");
        assert_eq!(ir.entry_span, Span { line: 1, col: 4 });
        assert_eq!(ir.input.name, "data");
        assert_eq!(ir.input.length, 'B');
        assert_eq!(ir.input.span.col, 10);
        assert_eq!(ir.input.length_span.col, 20);
        assert_eq!(ir.open.span, Span { line: 2, col: 15 });
        assert_eq!(ir.device(), Device::Cpu);
        let helper = ir.dispatch.helper.as_ref().unwrap();
        assert_eq!(helper.name, "forward");
        assert_eq!(helper.call.line, 3);
        assert_eq!(helper.declaration.line, 6);
        assert_eq!(ir.dispatch.span, Span { line: 7, col: 11 });
        assert_eq!(ir.kernel_name(), "square");
        assert_eq!(ir.kernel_span().line, 9);
        let printed = program.to_string();
        let reparsed = HostProgram::parse(&printed, "start")?;
        assert!(printed.contains("kernel unused"));
        assert_eq!(reparsed.ir().kernel(), ir.kernel());
        assert_eq!(reparsed.to_string(), printed);
        Ok(())
    }

    #[test]
    fn direct_call_resolves_the_same_map_without_helper_provenance() -> anyhow::Result<()> {
        let direct = SOURCE.replace("forward(&cpu, &data)", "cpu.run(square, &data)");
        let program = HostProgram::parse(&direct, "start")?;
        let ir = program.ir();
        assert!(ir.dispatch.helper.is_none());
        assert_eq!(ir.dispatch.span.line, 3);
        assert_eq!(ir.kernel(), HostProgram::parse(SOURCE, "start")?.kernel());
        Ok(())
    }

    #[test]
    fn cpu_paths_both_diagnose_unsupported_placement_at_the_constructor() {
        let source = SOURCE.replace("Cpu::new()", "Gpu::new(8)");
        let program = HostProgram::parse(&source, "start").unwrap();
        let Err(error) = program.compile() else {
            panic!("expected placement error")
        };
        assert!(error.to_string().starts_with("2:15: Gpu::new(8)"));
        assert_eq!(
            program.emit_rust().unwrap_err().to_string(),
            error.to_string()
        );
    }
}
