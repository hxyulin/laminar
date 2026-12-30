//! Structured host control. Tensor and scalar slots are fixed at check time.
//! Every run starts with fresh bindings, while backend stages can be reused.
use std::{borrow::Cow, cell::RefCell, ops::Range, sync::Arc};

use super::{
    Cpu, Device, HostIr, HostProgram, Launch, MatrixRef, OpenDevice, OutputShape,
    launch::{require_length, validate_inputs},
    plan_matrix, validate_matrices, validate_rows,
    view::checked_range,
};
use crate::lang::Span;
use anyhow::{Context as _, ensure};

/// Checked host statements with lexical control flow.
#[derive(Clone, Debug, Default)]
pub struct Flow {
    /// Owned result shapes of the entry, in declaration order.
    pub outputs: Vec<OutputShape>,
    /// Statements in evaluation order.
    pub ops: Vec<Op>,
    /// Tensor slots including inputs and intermediate results.
    pub tensors: usize,
    /// Scalar slots including f32 arguments and explicit reads.
    pub scalars: usize,
    /// The owning entry explicitly allows a runtime-sized output.
    pub dynamic_result: bool,
    /// At least one path constructs a borrowed tensor view.
    pub has_views: bool,
    /// Static submission sites, including both arms of each branch.
    pub job_sites: usize,
    /// Submission sites using a GPU, including its default queue.
    pub gpu_job_sites: usize,
    /// Explicit GPU queue constructors in the source.
    pub queue_sites: usize,
    /// Explicit host-to-GPU copies in the source.
    pub upload_sites: usize,
    /// Explicit GPU-to-host copies in the source.
    pub download_sites: usize,
    pub(super) counts: usize,
    pub(super) lists: usize,
    pub(super) dynamic: bool,
}

impl Flow {
    pub(super) fn requires_gpu(&self) -> bool {
        fn uses_gpu(op: &Op) -> bool {
            match op {
                Op::Open { device, .. } => matches!(device.device, Device::Gpu(_)),
                Op::Discover { .. } => true,
                Op::If { yes, no, .. } => yes.iter().chain(no).any(uses_gpu),
                Op::For { body, .. } => body.iter().any(uses_gpu),
                _ => false,
            }
        }
        self.ops.iter().any(uses_gpu)
    }
}

/// A change to the set of owned CPU executors. Source locations identify
/// lexical bindings for the duration of one invocation.
#[derive(Clone, Copy, Debug)]
pub enum CpuOp {
    /// Construct an unpinned CPU with an explicit maximum worker count.
    WithThreads { to: Span, count: Bound },
    /// Consume a CPU and bind two nonempty child budgets.
    Split {
        from: Span,
        left: Span,
        right: Span,
        count: Bound,
    },
    /// Consume two compatible CPU budgets.
    Combine { left: Span, right: Span, to: Span },
}

/// A checked host operation. Indices refer to slots local to one invocation.
#[derive(Clone, Debug)]
pub enum Op {
    /// Construct a device, optionally from a discovery snapshot.
    Open {
        device: OpenDevice,
        list: Option<usize>,
    },
    /// Create an ordered queue on an already opened GPU.
    Queue {
        parent: OpenDevice,
        queue: OpenDevice,
    },
    /// Snapshot host storage into an immutable GPU tensor.
    Upload {
        device: OpenDevice,
        from: usize,
        to: usize,
        span: Span,
    },
    /// Materialize a completed GPU tensor on the host.
    Download {
        device: OpenDevice,
        from: usize,
        to: usize,
        span: Span,
    },
    /// Release a local GPU tensor. In-flight readers retain their own references.
    Release { slot: usize },
    /// Submit a single-output pointwise stage. Its index identifies this job.
    Submit { stage: usize },
    /// Consume the pending job and publish its fresh result.
    Join { stage: usize, to: usize, span: Span },
    /// Construct or repartition CPU executors.
    Cpu(CpuOp),
    /// Snapshot visible adapter identities without constructing an executor.
    Discover { slot: usize, span: Span },
    /// Copy the only tensor element to a host scalar.
    Read { from: usize, to: usize, span: Span },
    /// Borrow a checked half-open range relative to the source tensor.
    Slice {
        from: usize,
        to: usize,
        start: Bound,
        end: Bound,
        span: Span,
    },
    /// Check shared dimensions even for arguments unused by an inlined helper.
    CheckLength { first: usize, other: usize },
    /// Allocate a zero-initialized vector matching the entry input.
    Zeros { to: usize },
    /// A checked explicit buffer call must cover the full input and output.
    CheckExtent { end: Bound },
    /// Bind each checked matrix argument in row, column order.
    CheckAxis { axis: usize, end: Bound },
    /// Initialize a mutable tensor.
    Copy { from: usize, to: usize },
    /// Replace the destination only after synchronous success.
    Dispatch {
        stage: usize,
        to: usize,
        /// Tensor constraining this result, if its shape is already bound.
        expected: Option<usize>,
    },
    /// A multi-store map or a row reduction, with fresh result slots.
    DispatchMany { stage: usize, targets: Vec<usize> },
    /// Return an ordered tuple of owned tensors.
    ReturnMany(Vec<usize>),
    /// Return the selected tensor.
    Return(usize),
    /// Execute exactly one arm.
    If {
        test: Test,
        yes: Vec<Self>,
        no: Vec<Self>,
    },
    /// Half-open host range starting at zero.
    For {
        counter: usize,
        end: Bound,
        body: Vec<Self>,
    },
}

/// Endpoint of a host range.
#[derive(Clone, Copy, Debug)]
pub enum Bound {
    /// Matrix row or column extent.
    Axis(usize),
    /// Length of a tensor or a view in scope.
    TensorLength(usize),
    /// The entry input dimension.
    Length,
    /// A constant count.
    Literal(u32),
    /// Entry count or enclosing loop counter.
    Count(usize),
}

/// Scalar comparison, preserving IEEE unordered comparisons.
#[derive(Clone, Debug)]
pub struct Test {
    /// Host-side data or metadata query.
    pub left: Operand,
    /// Comparison operator.
    pub op: Cmp,
    /// Literal in the operand's numeric domain.
    pub right: f64,
}

/// Host scalars and device properties available in conditions.
#[derive(Clone, Debug)]
pub enum Operand {
    /// Matrix row or column extent.
    Axis(usize),
    /// f32 argument or explicit read.
    Scalar(usize),
    /// u32 argument or counter.
    Count(usize),
    /// The entry input dimension.
    Length,
    /// Length of the current tensor or view.
    TensorLength(usize),
    /// Adapter count in a previously evaluated snapshot.
    Adapters(usize),
    /// Maximum workers of a particular live CPU executor.
    Threads(Span),
    /// Native class count, optionally filtered by exact label.
    Classes(Option<String>),
    /// Whether the runtime can enforce hard placement.
    Affinity,
    /// Whether the runtime exposes individual physical core identities.
    CoreTopology,
    /// Maximum byte length of a single Metal buffer.
    MaxBuffer(OpenDevice),
    /// Parallelism available to this process.
    Parallelism,
}

/// Host comparison operators.
#[derive(Clone, Copy, Debug)]
pub enum Cmp {
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
    /// Less.
    Lt,
    /// Less or equal.
    Le,
    /// Greater.
    Gt,
    /// Greater or equal.
    Ge,
}

/// Work that can be moved to a CPU job thread with its owned inputs.
pub type CpuTask = Box<dyn FnOnce(&Cpu) -> anyhow::Result<Vec<f32>> + Send>;

/// A compiled pointwise job. The image stays on its compiling thread.
/// Launch dimensions, arguments and worker budget may change on every call.
pub type CpuJobKernel = Box<dyn Fn(&Cpu, Launch, &[f32], &[f32]) -> anyhow::Result<Vec<f32>>>;

/// Build a worker-local kernel from immutable, checked IR.
pub type CpuJobCompiler = fn(&HostIr) -> anyhow::Result<CpuJobKernel>;

type KernelCache = std::collections::BTreeMap<usize, CpuJobKernel>;

/// Wait for a committed device operation and return its owned output.
/// Device handles can stay on the host thread. Dropping the completion must
/// also release its resources safely if the caller unwinds.
pub type GpuCompletion = Box<dyn FnOnce() -> anyhow::Result<Vec<f32>>>;

#[path = "resident.rs"]
mod resident;
pub use resident::{GpuTensor, ResidentCompletion};

/// Only operations reached during evaluation call the device backend.
pub trait FlowBackend {
    /// Return adapter identities in ordinal order.
    fn discover(&mut self) -> anyhow::Result<Vec<u64>>;
    /// Open the selected constructor and check a descriptor's identity.
    fn open(&mut self, device: OpenDevice, expected_id: Option<u64>) -> anyhow::Result<()>;
    /// Create a separate submission order on the parent's adapter.
    fn open_queue(&mut self, _parent: OpenDevice, _queue: OpenDevice) -> anyhow::Result<()> {
        anyhow::bail!("this backend does not support GPU queues")
    }

    /// Copy a nonempty host slice into an immutable backend allocation.
    fn upload(&mut self, _device: OpenDevice, _input: &[f32]) -> anyhow::Result<GpuTensor> {
        anyhow::bail!("this backend does not support GPU uploads")
    }

    /// Copy a completed nonempty allocation back to the host.
    fn download(&mut self, _device: OpenDevice, _input: &GpuTensor) -> anyhow::Result<Vec<f32>> {
        anyhow::bail!("this backend does not support GPU downloads")
    }

    /// Commit a pointwise operation on nonempty GPU allocations. The completion
    /// must retain all input buffers until the device finishes, even on drop.
    fn submit_resident(
        &mut self,
        _stage: usize,
        _ir: &HostIr,
        _launch: Launch,
        _inputs: &[&GpuTensor],
        _captures: &[f32],
    ) -> anyhow::Result<ResidentCompletion> {
        anyhow::bail!("this backend does not support resident GPU dispatch")
    }

    /// Commit a nonempty pointwise job. No input borrow survives this call.
    fn submit_gpu(
        &mut self,
        _stage: usize,
        _ir: &HostIr,
        _launch: Launch,
        _input: &[f32],
        _captures: &[f32],
    ) -> anyhow::Result<GpuCompletion> {
        anyhow::bail!("this backend does not support GPU jobs")
    }

    /// Query an already opened GPU.
    fn max_buffer_length(&self, device: OpenDevice) -> anyhow::Result<usize>;
    /// Execute a multi-store map or a row reduction as one dispatch.
    fn dispatch_many(
        &mut self,
        _index: usize,
        _ir: &HostIr,
        _launch: Launch,
        _inputs: &[&[f32]],
        _captures: &[f32],
        _axes: [u32; 2],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        anyhow::bail!("this backend does not implement multi-output maps or row reductions")
    }
    /// Opt in to per-stage compilation on the owning worker. Backends with
    /// submission-specific checks can instead implement `prepare_cpu_job`.
    fn cpu_job_compiler(&self) -> Option<CpuJobCompiler> {
        None
    }

    /// Prepare a task without borrowing the backend across the host call.
    fn prepare_cpu_job(
        &mut self,
        _index: usize,
        _ir: &HostIr,
        _launch: Launch,
        _input: Vec<f32>,
        _captures: Vec<f32>,
    ) -> anyhow::Result<CpuTask> {
        anyhow::bail!("this backend does not support CPU jobs")
    }

    /// Dispatch a CPU map with the current executor. Serial adapters may
    /// use the default implementation, which consumes at most one worker.
    fn dispatch_cpu(
        &mut self,
        _cpu: &Cpu,
        index: usize,
        ir: &HostIr,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        self.dispatch(index, ir, launch, inputs, captures)
    }
    /// Dispatch one nonempty synchronous stage.
    fn dispatch(
        &mut self,
        index: usize,
        ir: &HostIr,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
    ) -> anyhow::Result<Vec<f32>>;
}

/// A reusable program with branch-local device construction.
pub struct FlowExecutable<B> {
    flow: Flow,
    matrix: bool,
    matmul: bool,
    stages: Arc<[HostIr]>,
    pool: RefCell<super::workers::JobPool<KernelCache>>,
    inputs: usize,
    scalars: usize,
    counts: usize,
    backend: RefCell<B>,
}

impl<B: FlowBackend> FlowExecutable<B> {
    /// Retain checked operations without opening any hardware.
    #[must_use]
    pub fn new(program: &HostProgram, backend: B) -> Self {
        Self {
            flow: program.flow.clone(),
            matrix: program.is_matrix(),
            matmul: program.is_matmul(),
            stages: Arc::from(program.stages.as_slice()),
            pool: RefCell::default(),
            inputs: program.inputs.len(),
            scalars: program.scalars.len(),
            counts: program.counts.len(),
            backend: RefCell::new(backend),
        }
    }

    /// Plan the first vector dispatch site without reaching a constructor.
    /// Each reached site checks its own geometry against its actual operand.
    pub fn plan(&self, len: usize) -> anyhow::Result<Launch> {
        ensure!(!self.matrix, "matrix entry requires both dimensions");
        self.stages
            .first()
            .map_or_else(|| HostIr::plan(len), |ir| ir.plan_for(len))
    }

    /// Plan the first contraction in an entry with three independent axes.
    pub fn plan_matmul(&self, shape: [usize; 3]) -> anyhow::Result<Launch> {
        ensure!(self.matmul, "expected a matrix product entry");
        self.stages
            .iter()
            .find(|ir| ir.is_matmul())
            .context("missing matrix product")?
            .plan_matmul_for(shape)
    }

    /// Check matrix geometry without reaching a constructor.
    pub fn plan_matrix(&self, shape: [usize; 2]) -> anyhow::Result<Launch> {
        ensure!(self.matrix, "expected a matrix entry");
        ensure!(!self.matmul, "matrix product requires M, N and K");
        match self.stages.first() {
            Some(ir) => ir.plan_matrix_for(shape),
            None => plan_matrix(shape).map_err(anyhow::Error::msg),
        }
    }

    /// Bind both axes before executing any host statement.
    pub fn run_matrices(
        &self,
        matrices: &[MatrixRef<'_>],
        scalars: &[f32],
        counts: &[u32],
    ) -> anyhow::Result<Vec<f32>> {
        ensure!(
            self.flow.outputs.len() == 1,
            "tuple entry requires run_matrix_outputs"
        );
        Ok(self
            .run_matrix_outputs(matrices, scalars, counts)?
            .remove(0))
    }

    /// Execute a matrix entry and return its fields in declaration order.
    pub fn run_matrix_outputs(
        &self,
        matrices: &[MatrixRef<'_>],
        scalars: &[f32],
        counts: &[u32],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        ensure!(self.matrix, "expected a matrix entry");
        let (axes, launch) = if self.matmul {
            let shape @ [m, n, _] = super::validate_matmul(matrices).map_err(anyhow::Error::msg)?;
            ([m, n], self.plan_matmul(shape.map(|v| v as usize))?)
        } else {
            let axes = validate_matrices(matrices, self.inputs).map_err(anyhow::Error::msg)?;
            (axes, self.plan_matrix(axes.map(|v| v as usize))?)
        };
        ensure!(
            scalars.len() == self.scalars,
            "expected {} scalar arguments, got {}",
            self.scalars,
            scalars.len()
        );
        let inputs: Vec<_> = matrices.iter().map(|m| m.data).collect();
        self.execute(&inputs, scalars, counts, axes, launch)
    }

    /// Validate the input shape and execute the selected path until return or failure.
    pub fn run_with_counts(
        &self,
        inputs: &[&[f32]],
        scalars: &[f32],
        counts: &[u32],
    ) -> anyhow::Result<Vec<f32>> {
        ensure!(
            self.flow.outputs.len() == 1,
            "tuple entry requires run_outputs"
        );
        Ok(self.run_outputs(inputs, scalars, counts)?.remove(0))
    }

    /// Execute a vector entry and return its fields in declaration order.
    pub fn run_outputs(
        &self,
        inputs: &[&[f32]],
        scalars: &[f32],
        counts: &[u32],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        ensure!(
            !self.matrix,
            "matrix entry requires explicit shapes via run_matrices"
        );
        let len = validate_inputs(inputs, scalars, self.inputs, self.scalars)
            .map_err(anyhow::Error::msg)?;
        self.execute(inputs, scalars, counts, [0; 2], self.plan(len)?)
    }

    fn execute(
        &self,
        inputs: &[&[f32]],
        scalars: &[f32],
        counts: &[u32],
        axes: [u32; 2],
        launch: Launch,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let len = launch.len as usize;
        ensure!(
            counts.len() == self.counts,
            "expected {} u32 arguments, got {}",
            self.counts,
            counts.len()
        );
        let mut tensors: Vec<_> = inputs
            .iter()
            .map(|&input| Tensor::Storage(Cow::Borrowed(input)))
            .collect();
        tensors.resize_with(self.flow.tensors, || Tensor::Storage(Cow::default()));
        let mut values = scalars.to_vec();
        values.resize(self.flow.scalars, 0.);
        let mut counters = counts.to_vec();
        counters.resize(self.flow.counts, 0);
        let mut backend = self.backend.try_borrow_mut()?;
        let mut pool = self.pool.try_borrow_mut()?;
        let mut state = State {
            pool: &mut pool,
            axes,
            tensors,
            scalars: values,
            counts: counters,
            jobs: super::workers::Jobs::default(),
            cpus: std::collections::HashMap::new(),
            lists: vec![vec![]; self.flow.lists],
            stages: &self.stages,
            backend: &mut *backend,
            launch,
        };
        let result = state
            .block(&self.flow.ops)
            .map_err(|err| {
                let cleanup = state.jobs.drain();
                if cleanup.is_empty() {
                    err
                } else {
                    anyhow::anyhow!("{err:#}{cleanup}")
                }
            })?
            .context("host entry did not return")?;
        ensure!(
            result.len() == self.flow.outputs.len(),
            "wrong host result arity"
        );
        result
            .into_iter()
            .zip(&self.flow.outputs)
            .map(|(slot, shape)| {
                let Tensor::Storage(value) = &mut state.tensors[slot] else {
                    anyhow::bail!("cannot return a borrowed tensor view")
                };
                if !self.flow.dynamic_result {
                    require_length(value.len(), shape.length(len, axes))
                        .map_err(anyhow::Error::msg)?;
                }
                Ok(std::mem::take(value).into_owned())
            })
            .collect()
    }
}

// Flatten nested views at construction. The checker keeps the owner bound
// until all views in its lexical scope have expired.
#[derive(Clone)]
enum Tensor<'a> {
    Storage(Cow<'a, [f32]>),
    Resident(GpuTensor),
    View { owner: usize, range: Range<usize> },
}

impl From<Vec<f32>> for Tensor<'_> {
    fn from(data: Vec<f32>) -> Self {
        Self::Storage(Cow::Owned(data))
    }
}

impl Tensor<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Storage(data) => data.len(),
            Self::View { range, .. } => range.len(),
            Self::Resident(input) => input.len,
        }
    }

    fn data<'a>(&'a self, slots: &'a [Self]) -> &'a [f32] {
        match self {
            Self::Resident(_) => unreachable!("GPU data requires an explicit download"),
            Self::Storage(data) => data,
            Self::View { owner, range } => {
                let Self::Storage(data) = &slots[*owner] else {
                    unreachable!("views reference the root storage")
                };
                &data[range.clone()]
            }
        }
    }

    fn slice(&self, from: usize, start: u32, end: u32) -> Result<Self, String> {
        let (owner, base, len) = match self {
            Self::Resident(_) => return Err("download the GPU tensor before slicing".into()),
            Self::Storage(data) => (from, 0, data.len()),
            Self::View { owner, range } => (*owner, range.start, range.len()),
        };
        let relative = checked_range(len, start, end)?;
        // Both sums are bounded by the already checked parent endpoint.
        let range = base + relative.start..base + relative.end;
        Ok(Self::View { owner, range })
    }
}

struct State<'a, B> {
    axes: [u32; 2],
    tensors: Vec<Tensor<'a>>,
    scalars: Vec<f32>,
    counts: Vec<u32>,
    jobs: super::workers::Jobs<Tensor<'a>>,
    cpus: std::collections::HashMap<Span, Cpu>,
    lists: Vec<Vec<u64>>,
    stages: &'a Arc<[HostIr]>,
    pool: &'a mut super::workers::JobPool<KernelCache>,
    backend: &'a mut B,
    launch: Launch,
}

impl<B: FlowBackend> State<'_, B> {
    fn axis(&self, index: usize) -> u32 {
        if index == 2 {
            self.launch.inner.expect("only a matrix product binds K")
        } else {
            self.axes[index]
        }
    }

    fn bound(&self, bound: Bound) -> u32 {
        match bound {
            Bound::Axis(i) => self.axis(i),
            Bound::Literal(n) => n,
            Bound::Count(i) => self.counts[i],
            Bound::Length => self.launch.len,
            // The entry plan bounds all view and intermediate lengths.
            Bound::TensorLength(i) => self.tensors[i].len() as u32,
        }
    }

    fn data(&self, slot: usize) -> &[f32] {
        self.tensors[slot].data(&self.tensors)
    }

    fn join(&mut self, stage: usize, to: usize, span: Span) -> anyhow::Result<()> {
        let ir = &self.stages[stage];
        let result = self.jobs.join(stage).map_err(|err| {
            anyhow::anyhow!(
                "{span}: joining {:?} kernel `{}` submitted at {}: {err}",
                ir.device(),
                ir.kernel_name(),
                ir.dispatch.span
            )
        })?;
        self.tensors[to] = result;
        Ok(())
    }

    fn submit_checked(&mut self, stage: usize) -> anyhow::Result<()> {
        let ir = &self.stages[stage];
        self.submit(stage).with_context(|| {
            format!(
                "{}: submitting {:?} kernel `{}`",
                ir.dispatch.span,
                ir.device(),
                ir.kernel_name()
            )
        })
    }

    fn submit(&mut self, stage: usize) -> anyhow::Result<()> {
        let ir = &self.stages[stage];
        if matches!(self.tensors[ir.inputs[0]], Tensor::Resident(_)) {
            let wait = self.resident_job(stage)?;
            return self
                .jobs
                .gpu(stage, move || {
                    wait()
                        .map(Tensor::Resident)
                        .map_err(|err| format!("{err:#}"))
                })
                .map_err(anyhow::Error::msg);
        }
        let owner = ir.open.span;
        let data = self.tensors[ir.inputs[0]].data(&self.tensors);
        let len = data.len();
        let launch = ir.plan_for(len)?;
        let captures: Vec<_> = ir.captures.iter().map(|&i| self.scalars[i]).collect();
        if matches!(ir.device(), Device::Gpu(_)) {
            let completion = if len == 0 {
                None
            } else {
                Some(
                    self.backend
                        .submit_gpu(stage, ir, launch, data, &captures)?,
                )
            };
            return self
                .jobs
                .gpu(stage, move || {
                    let result = completion.map_or_else(
                        || Ok(Vec::new()),
                        |wait| wait().map_err(|err| format!("{err:#}")),
                    )?;
                    if result.len() != len {
                        return Err(format!("stage {stage} returned the wrong tensor length"));
                    }
                    Ok(result.into())
                })
                .map_err(anyhow::Error::msg);
        }
        let cpu = self.cpus.get(&owner).context("missing CPU executor")?;
        let mut input = Vec::new();
        input.try_reserve_exact(len)?;
        input.extend_from_slice(data);
        let owner = (owner.line, owner.col);
        if let Some(compile) = self.backend.cpu_job_compiler() {
            let stages = Arc::clone(self.stages);
            self.jobs
                .submit(self.pool, stage, owner, cpu, len, move |cpu, cache| {
                    use std::collections::btree_map::Entry;
                    let kernel = match cache.entry(stage) {
                        Entry::Occupied(entry) => entry.into_mut(),
                        Entry::Vacant(entry) => {
                            let kernel =
                                compile(&stages[stage]).map_err(|err| format!("{err:#}"))?;
                            entry.insert(kernel)
                        }
                    };
                    kernel(cpu, launch, &input, &captures).map_err(|err| format!("{err:#}"))
                })
        } else {
            let task = self
                .backend
                .prepare_cpu_job(stage, ir, launch, input, captures)?;
            self.jobs
                .submit(self.pool, stage, owner, cpu, len, move |cpu, _| {
                    task(cpu).map_err(|err| format!("{err:#}"))
                })
        }
        .map_err(anyhow::Error::msg)
    }

    fn dispatch(&mut self, stage: usize, to: usize, expected: Option<usize>) -> anyhow::Result<()> {
        let ir = &self.stages[stage];
        if matches!(self.tensors[ir.inputs[0]], Tensor::Resident(_)) {
            let result = self
                .resident_job(stage)
                .and_then(|wait| wait())
                .with_context(|| {
                    format!(
                        "{}: dispatching GPU kernel {}",
                        ir.dispatch.span,
                        ir.kernel_name()
                    )
                })?;
            self.tensors[to] = Tensor::Resident(result);
            return Ok(());
        }
        if ir.tile().is_some() {
            return self.dispatch_many(stage, &[to]);
        }
        let inputs: Vec<_> = ir
            .inputs
            .iter()
            .map(|&i| self.tensors[i].data(&self.tensors))
            .collect();
        let len = inputs[0].len();
        for input in &inputs[1..] {
            require_length(input.len(), len).map_err(anyhow::Error::msg)?;
        }
        if let Some(slot) = expected {
            require_length(len, self.data(slot).len()).map_err(anyhow::Error::msg)?;
        }
        let launch = ir.plan_for(len)?;
        let output = if len == 0 {
            Vec::new()
        } else {
            let captures: Vec<_> = ir.captures.iter().map(|&i| self.scalars[i]).collect();
            match ir.device() {
                Device::Cpu => {
                    let cpu = self
                        .cpus
                        .get(&ir.open.span)
                        .context("missing CPU executor")?;
                    self.jobs.wait_for((ir.open.span.line, ir.open.span.col));
                    self.backend
                        .dispatch_cpu(cpu, stage, ir, launch, &inputs, &captures)
                }
                Device::Gpu(_) => self.backend.dispatch(stage, ir, launch, &inputs, &captures),
            }
            .with_context(|| format!("{}: dispatching `{}`", ir.dispatch.span, ir.kernel_name()))?
        };
        ensure!(
            output.len() == len,
            "stage {stage} returned the wrong tensor length"
        );
        self.tensors[to] = Tensor::Storage(Cow::Owned(output));
        Ok(())
    }

    #[expect(
        clippy::float_cmp,
        reason = "source equality and inequality are exact IEEE comparisons"
    )]
    fn compare(&self, test: &Test) -> anyhow::Result<bool> {
        let left = match test.left {
            Operand::Axis(i) => f64::from(self.axis(i)),
            Operand::Scalar(i) => f64::from(self.scalars[i]),
            Operand::Count(i) => f64::from(self.counts[i]),
            Operand::Length => f64::from(self.launch.len),
            Operand::TensorLength(i) => self.tensors[i].len() as f64,
            Operand::Threads(site) => f64::from(
                self.cpus
                    .get(&site)
                    .context("missing CPU executor")?
                    .threads(),
            ),
            Operand::Classes(ref name) => {
                let info = Cpu::info().map_err(anyhow::Error::msg)?;
                name.as_ref()
                    .map_or(info.classes.len(), |name| info.class(name).count())
                    as f64
            }
            Operand::Affinity => {
                f64::from(Cpu::info().map_err(anyhow::Error::msg)?.supports_affinity)
            }
            Operand::CoreTopology => {
                f64::from(Cpu::info().map_err(anyhow::Error::msg)?.has_core_topology)
            }
            Operand::Adapters(i) => self.lists[i].len() as f64,
            Operand::MaxBuffer(device) => self.backend.max_buffer_length(device)? as f64,
            Operand::Parallelism => std::thread::available_parallelism()?.get() as f64,
        };
        Ok(match test.op {
            Cmp::Eq => left == test.right,
            Cmp::Ne => left != test.right,
            Cmp::Lt => left < test.right,
            Cmp::Le => left <= test.right,
            Cmp::Gt => left > test.right,
            Cmp::Ge => left >= test.right,
        })
    }

    fn dispatch_many(&mut self, stage: usize, targets: &[usize]) -> anyhow::Result<()> {
        let ir = &self.stages[stage];
        let inputs: Vec<_> = ir
            .inputs
            .iter()
            .map(|&i| self.tensors[i].data(&self.tensors))
            .collect();
        let len = inputs[0].len();
        let captures: Vec<_> = ir.captures.iter().map(|&i| self.scalars[i]).collect();
        let mut launch = if ir.is_matmul() {
            let [m, n] = self.axes;
            let k = self.launch.inner.context("missing contraction length")?;
            ir.plan_matmul_for([m as usize, n as usize, k as usize])?
        } else if ir.tile().is_some() {
            ir.plan_matrix_for(self.axes.map(|v| v as usize))?
        } else {
            HostIr::plan(len)?
        };
        if ir.is_rows() {
            validate_rows(self.axes, &captures, ir.epsilon()).map_err(anyhow::Error::msg)?;
            launch.grid = [self.axes[0], 1, 1];
        }
        let results = if launch.grid[0] == 0 {
            launch.zero_outputs(targets.len())?
        } else {
            if ir.device() == Device::Cpu {
                self.jobs.wait_for((ir.open.span.line, ir.open.span.col));
            }
            self.backend
                .dispatch_many(stage, ir, launch, &inputs, &captures, self.axes)
                .with_context(|| {
                    format!("{}: dispatching `{}`", ir.dispatch.span, ir.kernel_name())
                })?
        };
        ensure!(
            results.len() == targets.len(),
            "stage {stage} returned the wrong number of tensors"
        );
        for (result, shape) in results.iter().zip(ir.outputs()) {
            require_length(result.len(), shape.length(launch.len as usize, self.axes))
                .map_err(anyhow::Error::msg)?;
        }
        for (&slot, result) in targets.iter().zip(results) {
            self.tensors[slot] = Tensor::Storage(Cow::Owned(result));
        }
        Ok(())
    }

    fn cpu_op(&mut self, op: CpuOp) -> anyhow::Result<()> {
        match op {
            CpuOp::WithThreads { to, count } => {
                let cpu = Cpu::with_threads(self.bound(count))
                    .map_err(|e| anyhow::anyhow!("{to}: {e}"))?;
                self.cpus.insert(to, cpu);
            }
            CpuOp::Split {
                from,
                left,
                right,
                count,
            } => {
                let parent = self.cpus.remove(&from).context("missing CPU parent")?;
                let (a, b) = parent
                    .split_at(self.bound(count))
                    .map_err(|e| anyhow::anyhow!("{left}: {e}"))?;
                self.cpus.insert(left, a);
                self.cpus.insert(right, b);
            }
            CpuOp::Combine { left, right, to } => {
                let a = self.cpus.remove(&left).context("missing left CPU")?;
                let b = self.cpus.remove(&right).context("missing right CPU")?;
                self.cpus.insert(
                    to,
                    Cpu::combine(a, b).map_err(|e| anyhow::anyhow!("{to}: {e}"))?,
                );
            }
        }
        Ok(())
    }

    fn queue(&mut self, parent: OpenDevice, queue: OpenDevice) -> anyhow::Result<()> {
        self.backend
            .open_queue(parent, queue)
            .with_context(|| format!("{}: creating GPU queue for {}", queue.span, parent.span))
    }

    fn open(&mut self, device: OpenDevice, list: Option<usize>) -> anyhow::Result<()> {
        if device.device == Device::Cpu {
            self.cpus
                .insert(device.span, Cpu::new().map_err(anyhow::Error::msg)?);
        }
        let id =
            if let (Some(slot), Device::Gpu(index)) = (list, device.device) {
                Some(*self.lists[slot].get(index as usize).with_context(|| {
                    format!("{}: no GPU descriptor at index {index}", device.span)
                })?)
            } else {
                None
            };
        self.backend
            .open(device, id)
            .with_context(|| match (device.device, list) {
                (Device::Cpu, _) => format!("{}: Cpu::new()", device.span),
                (Device::Gpu(i), None) => format!("{}: Gpu::new({i})", device.span),
                (Device::Gpu(i), Some(_)) => {
                    format!("{}: opening GPU descriptor {i}", device.span)
                }
            })?;
        Ok(())
    }

    fn read(&mut self, from: usize, to: usize, span: crate::lang::Span) -> anyhow::Result<()> {
        let values = self.data(from);
        ensure!(
            values.len() == 1,
            "{span}: read_one requires exactly one element, got {}",
            values.len()
        );
        self.scalars[to] = values[0];
        Ok(())
    }

    fn block(&mut self, ops: &[Op]) -> anyhow::Result<Option<Vec<usize>>> {
        for op in ops {
            match *op {
                Op::Cpu(op) => self.cpu_op(op)?,
                Op::Queue { parent, queue } => self.queue(parent, queue)?,
                Op::Upload {
                    device,
                    from,
                    to,
                    span,
                } => self
                    .upload(device, from, to)
                    .with_context(|| format!("{span}: GPU upload"))?,
                Op::Download {
                    device,
                    from,
                    to,
                    span,
                } => self
                    .download(device, from, to)
                    .with_context(|| format!("{span}: GPU download"))?,
                Op::Release { slot } => self.tensors[slot] = Vec::new().into(),
                Op::Submit { stage } => self.submit_checked(stage)?,
                Op::Join { stage, to, span } => self.join(stage, to, span)?,
                Op::Discover { slot, span } => {
                    self.lists[slot] = self
                        .backend
                        .discover()
                        .with_context(|| format!("{span}: Gpu::list()"))?;
                }
                Op::Open { device, list } => self.open(device, list)?,
                Op::Read { from, to, span } => self.read(from, to, span)?,
                Op::Zeros { to } => {
                    let len = self.launch.len as usize;
                    let mut values = Vec::new();
                    values.try_reserve_exact(len)?;
                    values.resize(len, 0.0);
                    self.tensors[to] = Tensor::Storage(Cow::Owned(values));
                }
                Op::CheckAxis { axis, end } => {
                    require_length(self.bound(end) as usize, self.axis(axis) as usize)
                        .map_err(anyhow::Error::msg)?;
                }
                Op::CheckExtent { end } => {
                    require_length(self.bound(end) as usize, self.launch.len as usize)
                        .map_err(anyhow::Error::msg)?;
                }
                Op::Copy { from, to } => self.tensors[to] = self.tensors[from].clone(),
                Op::Return(slot) => return Ok(Some(vec![slot])),
                Op::ReturnMany(ref slots) => return Ok(Some(slots.clone())),
                Op::DispatchMany { stage, ref targets } => self.dispatch_many(stage, targets)?,
                Op::Slice {
                    from,
                    to,
                    start,
                    end,
                    span,
                } => {
                    self.tensors[to] = self.tensors[from]
                        .slice(from, self.bound(start), self.bound(end))
                        .map_err(|err| anyhow::anyhow!("{span}: {err}"))?;
                }
                Op::CheckLength { first, other } => {
                    require_length(self.data(other).len(), self.data(first).len())
                        .map_err(anyhow::Error::msg)?;
                }
                Op::Dispatch {
                    stage,
                    to,
                    expected,
                } => self.dispatch(stage, to, expected)?,
                Op::If {
                    ref test,
                    ref yes,
                    ref no,
                } => {
                    let arm = if self.compare(test)? { yes } else { no };
                    if let Some(slot) = self.block(arm)? {
                        return Ok(Some(slot));
                    }
                }
                Op::For {
                    counter,
                    end,
                    ref body,
                } => {
                    let limit = self.bound(end);
                    for i in 0..limit {
                        self.counts[counter] = i;
                        if let Some(slot) = self.block(body)? {
                            return Ok(Some(slot));
                        }
                    }
                }
            }
        }
        Ok(None)
    }
}
