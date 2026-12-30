# Execution and lowering

[Heterogeneous Laminar proposal](README.md) · [Language](language.md) · [Worked programs](programs.md)

The [current implementation](delivery.md#2d-multi-axis-maps) supports host branches and loops over synchronous vector and matrix maps and zips on CPU and the [default Metal device](delivery.md#1c-metal-adapter). The [CPU implementation](delivery.md#4a-cpu-partitioning-and-discovery) supports unpinned worker budgets and aggregate class discovery. Independent CPU partitions can run [scoped jobs](delivery.md#4b-scoped-cpu-jobs) concurrently. The [Metal runtime](delivery.md#4d-metal-queues-and-scoped-gpu-jobs) supports explicit queues and scoped GPU jobs. Individual core selection and hardware GPU partitions remain proposals. API tables show the successful result. Calls that can fail return [a host result](language.md#results-and-propagation).

## Device discovery and lifetime

The host explicitly calls constructors. `main` is an ordinary host function. Neither a parameter name nor its type triggers device discovery, initialization or argument injection. An embedding such as Siphon can call a function with its own handles directly.

### Inspect before opening

The [runnable example](../../../examples/host/choose.lam) below uses the current discovery API. The runtime exposes zero or one adapter, the system default Metal device. It checks the registry ID again before creating a command queue. In conditions, `Cpu::info()?.parallelism` reports the process parallelism estimate, `cpu.threads()` reports the configured worker limit and `gpu.info().max_buffer_length` reports a byte limit. The table also describes proposed queries and additional adapters.

| Call | Result |
| --- | --- |
| `Cpu::info()` | Snapshot of process-available parallelism, visible logical CPU count, optional physical core count, SIMD capabilities and affinity support |
| `Cpu::cores()` | A filterable `CoreSet` of addressable physical cores, each with its usable logical CPU IDs |
| `cpu.topology()` | The executor's eligible core set when known, binding mode, worker budget and available class summaries |
| `Gpu::list()` | Visible adapter descriptors with index, identity, backend, name, capabilities and optional memory capacity |
| `Gpu::new(i)` | Open the adapter at zero-based index `i` in the current visible list |
| `adapter.open()` | Open the exact backend and adapter identified by a descriptor from `Gpu::list()` |
| `gpu.info()` | Descriptor for this handle's actual adapter |
| `cpu.threads()` | Configured maximum worker count for this executor |

Queries are host library calls. They may probe drivers but create no executor or compute queue. A successful query with no visible GPUs returns an empty list. Discovery errors remain distinct from an empty list. Unknown topology or memory values are unavailable rather than zero. Report shared memory separately from dedicated VRAM. Multiple backends can expose the same hardware. An adapter ordinal is local to the visible list, so use a descriptor to preserve a choice across a change in enumeration.

```rust
fn main(x: f32[N]) -> Result<f32[N]> {
    let adapters = Gpu::list()?;
    if adapters.len() == 0 {
        let cpu = Cpu::new()?;
        cpu.run(twice, &x)
    } else {
        let gpu = adapters[0].open()?;
        gpu.run(twice, &x)
    }
}
```

Here `twice` is the [example kernel](delivery.md#first-executable-slice). The empty-list branch explicitly chooses the CPU. A missing ordinal, a stale adapter or a failed constructor returns an execution error at that call. No implicit fallback occurs. A future runtime with multiple adapters could open two with separate calls, such as `Gpu::new(0)` and `Gpu::new(1)`. Opening the same ordinal twice does not create a second physical GPU.

### CPU workers and cores

A `Cpu` is an executor with a worker budget. A **worker** runs part of a dispatch. A **logical CPU** is a scheduling target exposed by the OS. A **physical core** may expose several logical CPUs through simultaneous multithreading. CPU vector lanes are a separate level of parallelism. Passing one `Cpu` is enough for the runtime to divide tiles among workers.

- `Cpu::new()` selects a limit based on process-available parallelism and runtime policy. The existing [RustHybridPool](../../../crates/laminar-runtime/src/cpu_pool.rs) defaults to at most 16 workers and uses fewer for small tile counts. This cap belongs to that implementation.
- `Cpu::with_threads(n)` requests a positive maximum of `n` workers. Reject zero or an unsupportable request. One worker permits serial execution without promising a particular core. The OS schedules unpinned workers. A worker budget never reserves hardware exclusively.
- `Cpu::on_cores(&cores[0..4])` accepts a nonempty slice of physical core descriptors from `Cpu::cores()`. Check the length before slicing. Bind one worker per selected core, restricted to its permitted logical CPUs. Reject duplicate, stale or inaccessible cores. If accurate topology or hard affinity is unavailable, return an unsupported-operation error. Never silently replace explicit affinity with a scheduling hint.

Core descriptors are metadata. A slice selects placement once during construction. Code running a kernel still takes one executor. Do not expose an ordinal as both a thread count and a core ID.

## CPU classes and locality

Use an open list of classes. A fixed three-way enum would confuse a class label with a performance rank. These two example layouts were read from macOS using `hw.nperflevels` and each level's `name` and `physicalcpu`. They describe the sampled machines only.

| Processor | Level 0 | Level 1 | Highest-performance level |
| --- | --- | --- | --- |
| Apple M3 Pro, 11 cores | 5 Performance | 6 Efficiency | Performance |
| Apple M5 Max, 18 cores | 6 Super | 12 Performance | Super |

`Cpu::info()?.classes` returns a list of records. Each has an opaque ID scoped to the topology snapshot, a native label if known, an optional performance rank, physical and logical counts when known, and the source of the observation. Repeated ranks, absent labels and unranked classes are valid. Preserve native IDs and labels, including new ones. Unknown membership stays unknown. A uniform CPU need not invent a class. Report system-wide counts separately from process eligibility.

The class list supports `class(name)` and `fastest()` even when only counts are available. Both return lists of matching **summaries**. The corresponding operations on `Cpu::cores()` return a **core set**. Only a core set can be passed to `Cpu::on_cores`. Reuse one snapshot for identity-based queries. Reject stale IDs after a topology change.

On Darwin, enumerate [all reported performance levels](https://developer.apple.com/documentation/kernel/1387446-sysctlbyname/determining_system_capabilities). A smaller level number ranks higher on this platform. A level count gives no per-core identity. Never manufacture a list of physical CPU IDs by assigning the first six CPUs to a six-core class. Use the following selectors only where membership is known.

| Selector on a `CoreSet` | Result |
| --- | --- |
| `cores.class("Performance")` | All members with that exact reported label, regardless of rank |
| `cores.class_id(id)` | Members of one observed class, even if labels repeat |
| `cores.fastest()` | All classes tied at the highest known rank within this set |
| `cores.package(0)?.ccd(1)` | Physical cores in the specified package and AMD core complex die |
| `cores.numa(0)`, `cores.l3(id)` | Cores associated with the specified NUMA node or shared L3 cache |

Every `CoreSet` filter returns `Result<CoreSet>`. For aggregate summaries `class(name)` is a direct label filter and `fastest()` is fallible. Filters intersect, preserve the underlying core identities and never duplicate simultaneous multithreading siblings. `fastest()` requires a comparable rank for every eligible member. It is a hardware rank, not a benchmark prediction. A known missing class yields an empty set. Missing topology information yields an unavailable-query error. An empty set cannot construct an executor. Do not widen an empty or unknown selection.

Each physical core descriptor has independent optional fields for package, die, CCD, cluster, NUMA node, shared cache IDs, class ID and usable instruction sets. A CCD identifier is package-local. Require a single package before selecting a CCD. The [Linux x86 topology reference](https://docs.kernel.org/arch/x86/topology.html) describes AMD's extended CPUID topology levels. Require explicit CCD evidence. A cache-sharing group or a NUMA node alone cannot establish a CCD. Preserve cache sizes per shared cache, including asymmetric configurations. On a mixed pool, choose instructions supported by every eligible worker or generate separately checked variants per worker class.

### Exact placement and preferences

`Cpu::on_cores(&selection)` requires verifiable affinity for every selected core. `cpu.topology()` on a pinned child reports its exact subset. An unpinned child inherits eligibility and a smaller worker budget. A split by count makes no promise about classes or chiplets. To separate CCDs or classes, filter the core set first and create executors from disjoint selections. Combining pinned executors preserves their individual core metadata.

Use `cpu.with(qos(Qos::Interactive))` or `cpu.with(qos(Qos::Background))` for scheduling intent where exact placement is unavailable. These are borrowed scheduling preferences. They convey urgency and never certify core residency. Apple's [scheduling guidance](https://developer.apple.com/documentation/apple-silicon/tuning-your-code-s-performance-for-apple-silicon/) assigns core selection to the system. The Darwin adapter exposes aggregate classes. QoS preferences are proposed. It rejects strict class placement unless it has verified per-core membership and affinity. A plan records the requested policy, applied mechanism and guarantees. Never infer successful placement from the requested QoS.

## CPU partitioning

The [current unpinned executor](delivery.md#4a-cpu-partitioning-and-discovery) stores a count because its worker slots are interchangeable. The following design also covers future pinned executors.

A CPU executor owns an ordered set of worker slots. A slot is a unit of permitted parallelism and may carry a physical core binding. Its identity is independent of OS thread IDs. The runtime may reuse scoped workers, execute one tile range on the calling thread or use a persistent pool. Charge the caller against the same budget when it participates.

| Operation | Ownership and capacity |
| --- | --- |
| `cpu.split_at(k)` | Consume an idle executor of size `n`. Return the first `k` slots and the remaining `n - k` slots. Require `0 < k < n` |
| `Cpu::combine(a, b)` | Consume two idle, compatible, disjoint executors. Concatenate their slot lists in argument order and check the resulting size |
| `cpu.run(...)`, `cpu.submit(...)` | Borrow the executor. All concurrent dispatches sharing it obey its aggregate worker limit |
| `cpu.with(...)`, `std::auto(&cpu, &gpu)` | Borrow the underlying resources. A configured view or policy cannot mint slots or be partitioned |

Splits can nest. An eight-worker executor can split into three and five. Splitting the five into two and three allows combining the first three with the two to obtain five, leaving three available independently. Siblings recombined in original order recover the parent slot order. In a pinned executor each slot keeps its original binding.

Combining independent executors is legal when they share a compatible runtime and scheduling implementation. Two unpinned pools contribute their configured budgets and can oversubscribe hardware. Two pinned pools must have disjoint physical core sets. Reject mixed pinned and unpinned inputs, incompatible runtimes, overlapping slots and size overflow. This operation combines scheduling capacity only. It does not copy tensors, merge results or synchronize pending work.

Only an owning `Cpu` may split or combine. A parameter of type `&Cpu` borrows the executor. A parameter of type `Cpu` moves it. A partition operation moves its inputs. Reject use after move, copying an owner, or moving while a job, configured view or policy still borrows it. A job retains the borrow through `join()`, even if its event has already completed. Check conflicts involving external handles dynamically. Keep a scheduling budget shared across concurrent submissions. Splitting an executor and immediately running both children must never also leave the parent available for work.

See the [complete split and combine example](README.md#one-cpu-executor-can-use-many-cores). The [job scheduler](../../../crates/laminar-core/src/lang/host/jobs.rs) runs at most one dispatch per CPU executor at a time. Its pointwise workers share that executor’s budget. A later call on the same executor can wait for an earlier job without observing its result. Only an explicit join releases the borrow. [Worker and code reuse](delivery.md#4c-reusable-cpu-workers-and-compiled-jobs) preserves this rule across loop iterations and repeated entry calls.

## GPU queues and partitions

A `Gpu` owns an execution context or a managed reference to one. A single launch can occupy many compute units. The [queue example](README.md#running-several-jobs-on-a-gpu) is the portable way to issue independent work. More queues do not imply more compute capacity.

The [resident tensor example](delivery.md#4e-gpu-resident-tensors) shares buffers across queues of one GPU. Each input allocation retains the runtime that created it. The consumer checks the Metal registry identity and binds the existing buffer. A successful join exposes the completed allocation to other queues. An explicit download copies the values into a host vector.

### What counts as a GPU core?

Use `gpu.info()` for three distinct properties. Record unknown values explicitly. A target preset is useful for code generation but cannot certify a live partition.

| Property | Examples | Meaning for scheduling |
| --- | --- | --- |
| Compute topology | NVIDIA SM, AMD CU or WGP, vendor-reported GPU core, optional die or cluster membership | Report native kind, count and hierarchy. Partition only units the driver can assign |
| Execution capabilities | Scalar and vector arithmetic, tensor or matrix operations by format, subgroup widths, async copy | Choose compatible kernels and instructions. No independent handles for arithmetic lanes |
| Submission and transfer engines | Compute queues, DMA paths, peer transfer support | Plan ordering, copies and potential overlap separately from arithmetic |

NVIDIA [schedules work within SMs](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html). AMD documents [matrix units, compute units and workgroup processors](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/hardware_implementation.html). Metal exposes [GPU feature families](https://developer.apple.com/documentation/metal/mtlgpufamily). Keep native units tagged. Never add a CU count to its parent WGP count or convert a vendor's arithmetic lane count into a number of independently available workers.

For example, `gpu.info().native_fp8_mma` can guide selection of a native matrix kernel. The compiler still validates shape, accumulation type, layout and target requirements. A matrix feature does not create a separate tensor-only device. A future GPU exposing independently assignable compute classes can advertise each class and its valid partition options without changing this interface.

### Queue semantics

`gpu.queue()` returns a borrowed `GpuQueue` with the same dispatch methods, allocator and device identity. Each call creates a distinct logical submission order. The GPU itself retains its default queue. Preserve observable order within a queue. Independent queues may overlap or serialize. A second queue never authorizes a conflicting tensor access. Join outstanding jobs before reusing mutable inputs. A queue borrow ends after its final use and all its jobs have joined.

A backend can map queues to [CUDA streams](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html) or [Metal command queues and events](https://developer.apple.com/documentation/metal/synchronizing-events-within-a-single-device). An adapter with only one execution path can serialize logical queues. Report that fact in the trace. Correctness cannot depend on simultaneous progress.

### Optional compute partitioning

`gpu.split_points()` lists legal first-child counts in the reported native partition unit. Return an empty list when the adapter cannot validate a split. The count describes compute placement, never a percentage of time, throughput, bandwidth or VRAM. A backend must report the actual unit kind and both resulting counts. Suppress ambiguous plans or plans with unassigned remainders in the initial API.

```rust
fn partitioned(x: &f32[N], y: &f32[N], k: u32) -> Result<f32[N]> {
    let gpu = Gpu::new(0)?;
    let (a, b) = gpu.split_at(k)?;
    let u = a.submit(square, x)?;
    let v = b.submit(square, y)?;
    let p = u.join()?;
    let q = v.join()?;
    let whole = Gpu::combine(a, b)?;
    whole.zip(&p, &q, |i, j| i + j)
}
```

Here `square` is the [portable kernel from the overview](README.md#one-cpu-executor-can-use-many-cores). Check the requested split again at construction. A split consumes one idle owner and returns two restricted GPU executors with disjoint compute assignments. Reject active borrows, outstanding jobs, unsupported counts and unverified restrictions. Never substitute queues for a requested partition. Other processes and independently opened handles can still contend for resources.

`Gpu::combine` consumes both idle siblings from the same split and restores the original executor. Reject different roots, unrelated contexts and live queue views. Initially permit only one split level. The runtime must keep result allocations usable through recombination, including any necessary context leases. Disable splitting if it cannot preserve that contract. Revalidate kernel occupancy, cluster constraints and captured plans for each child.

[NVIDIA green contexts](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GREEN__CONTEXTS.html) are one possible backend. Query granularity, restrictions and exceptions at runtime. Even disjoint SM assignments cannot guarantee forward progress or concurrency. Expose no split points on configurations where resource assignments may overlap. AMD [HIP stream CU masks](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/stream_management.html) are another candidate when the adapter can validate the effective masks. The initial Metal path offers queues only.

## Resource lifetime

A handle references a CPU scheduling resource or a GPU context, queue and allocator. Handle types are host-only. Reject device captures, kernel arguments and serialization of live handles. Compiled plans record target requirements and resolve handles at execution. Recheck context-specific cache guards at each binding.

A successful return requires all jobs to have been joined. On failure drain outstanding work before releasing resources. A returned resident tensor retains its allocation and the resources needed to read or release it. These references do not grant worker slots. An embedding retains ownership of externally supplied resources and must provide a lifetime lease for escaping tensors. Otherwise materialize the result before returning.

## Reference semantics

Start with an interpreter that executes each region in order and waits for completion. A region is the work submitted by one executor call. Synchronous `run` returns completed results. The data can remain resident on the selected device. Only `submit` exposes concurrency to the program. An optimizer may defer a wait across pure work when results, access ordering, resource lifetime and error observation remain equivalent.

1. Evaluate host operands once, left to right. Resolve shape bindings, placement, required capabilities and contracts. Acquire the region's read and write permissions.
2. Select or compile all variants. Check launch bounds, reserve storage and prepare input versions. Reject an invalid region before its first effect whenever the failure is knowable at entry.
3. Order dispatches, transfers and fences according to dependencies. The reference order is source order. Preserve the order of observable effects.
4. Join the region's final events, check execution status, publish valid results and release permissions. For explicit `submit`, publication and permission release occur at `job.join()`.

An inline map is one logical dispatch with a lexical capture list. Capture used scalar values by copy, tensor values by shared access and declared writes by exclusive access. Never capture a host stack pointer or a collection. Captured dimensions are immutable. Reject accidental writes to a host variable inside a lane. A sum across lanes requires a reduction.

### Placement

| Spelling | Selection rule |
| --- | --- |
| `cpu.run(...)` | The pool bound to the supplied `Cpu` handle |
| `gpu.run(...)` | The adapter and queue bound to the supplied `Gpu` handle |
| `dev.run(...)` | The exact device handle supplied by host code |
| `exec.run(...)` after `let exec = std::auto(&cpu, &gpu);` | Choose among these handles using compute, queue, memory and transfer costs |

No explicit placement silently falls back across families. Automatic placement excludes incompatible variants, applies a stable tie break by argument order in `std::auto` and reports its choice. A region must fit the selected memory budget including temporaries. The first implementation uses explicit placement. Splitting a workload between devices requires separate regions. A [GPU group](programs.md#one-map-across-two-gpus) constructs one such region per shard. Model-specific hybrid plans remain available through graph calls with an explicitly compatible policy.

### Managed tensors and explicit storage

A tensor has a logical identity, element type, dimensions and a current version. The runtime tracks valid replicas by device and a completion event for each pending use. A fresh result has a new identity. A successful state update advances its version. Old replicas become stale. An immutable input can be replicated across any number of readers.

| Operation | Data movement |
| --- | --- |
| `gpu.run(f, x)` | Ensure the GPU can read the current version of `x` |
| `cpu.run(f, x)` | Ensure the CPU executor can read the current version |
| `read(&x)`, `read_one(&x)` | Wait and materialize a host value |
| `x.shape` | Metadata only |
| `x.to(dev)` | Explicitly materialize a fresh independent tensor on the selected device |
| `Buffer<T, Space>` | Fixed residence. No implicit copy to satisfy an incompatible call |

A managed tensor can require a transfer at a placement boundary. This is the only implicit transfer rule. A strict build mode rejects implicit movement when residency cannot be established. The plan must expose conditional and actual copies, bytes, reasons and waits. An explicitly placed buffer uses `Host`, `Pinned`, `Device` or `Unified` plus a runtime device or context identity. Use explicit copies or a validated scoped view to cross that interface. Views borrow the original allocation. An independent copy has no alias.

A shared physical allocation may avoid the copy while still requiring ownership transitions, cache maintenance or a fence. Unified memory never waives synchronization. Peer copies require a compatible path, otherwise the plan records both staging legs. An output with proven full coverage does not require uploading old contents.

## Ownership and asynchronous work

The [synchronous state example](delivery.md#3b-whole-buffer-state-updates) requires an exclusive whole-vector borrow until the call returns. Its extent must equal the vector length. Both [CPU](delivery.md#4b-scoped-cpu-jobs) and [Metal](delivery.md#4d-metal-queues-and-scoped-gpu-jobs) jobs support shared input borrows and fresh outputs. The asynchronous mutation example below remains a proposal.

Bindings are immutable by default. Assigning an owned tensor moves it. Use `&x` to share a read and `&mut x` for exclusive mutation. To keep both an original and a separately writable tensor, explicitly copy the data. The checker can end a borrow after its last use. No implicit copy occurs to resolve a write conflict.

```rust
fn update(gpu: &Gpu, x: &mut f32[N], bias: f32) -> Result<()> {
    let job = gpu.submit(add_bias_inplace, x, bias, u32::try_from(N)?)?;
    job.join()
}

kernel add_bias_inplace<N: dim>(state x: f32[N], param bias: f32, param n: u32) {
    map i in 0..n {
        x[i] = x[i] + bias;
    }
}
```

The buffer form makes the extent argument explicit. Here the checker establishes `n <= N` at the call. A caller owning the tensor writes `update(&gpu, &mut x, bias)?`. Inside `update`, passing the existing reference reborrows it through the join. Immutable captures may overlap. Exclusive captures exclude every other overlapping read, write, move, resize, release or export until the job is joined.

- `dev.submit(...)` validates the region, acquires its permissions and returns `Result<Job<T>>`. A successful job must be consumed exactly once. For a configured executor or queue the receiver must be a binding that outlives the job. Execution may start immediately. Overlap is allowed, never promised. The job owns the storage leases and events it needs.
- Each success path must consume a job exactly once with `join()` before leaving the creating scope. No detaching, storing a job in a tensor, passing it to a kernel, returning it or waiting twice. A job created in a loop must be joined within that iteration in the first design.
- At a control-flow join, job and exclusive-borrow states must agree on all incoming normal paths. At a loop back-edge they must agree with loop entry. Report both source locations on a conflict.
- Resolve storage conflicts by allocation identity and overlapping byte ranges. Initially treat a whole allocation as borrowed. Later, checked disjoint slices can be borrowed independently. Treat unknown strided overlap conservatively. Imported aliases require a shared identity or an explicit unsafe contract.
- Within one region, sequence conflicting operations. Between explicit concurrent regions reject conflicting captures. Never resolve a source-level race by adding a silent wait.

### Failure and cleanup

Invalid syntax, unsupported statically known targets, unresolved contracts and illegal captures are compilation errors. Dynamic mismatch, allocation failure, device loss, loop exhaustion or a failed check produces a structured execution error with the host call site, region, operation, target and underlying cause. Expose these conditions in the host `Error` type. Return the source-level `Result<T>` directly across the Rust boundary. Do not wrap the same error channel twice.

Entry failures release reservations without dispatch. A started region may have performed writes. On failure withhold fresh outputs and invalidate potentially written state until discarded or explicitly reinitialized. No rollback is implied. A submitted job reports execution errors at `join()`. On a propagated failure stop submitting dependent work and drain outstanding jobs before releasing storage. Preserve the first observed error and attach cleanup failures. If completion is unknowable, quarantine the resources until context teardown. An early success with an unjoined job is rejected.

For example, a GPU submission succeeds and a CPU submission then fails. The error arm of `cpu.submit(...)?` drains the GPU job, releases both sets of borrows and returns the CPU error. If both submissions succeed and the first `join()?` fails, drain the second job. Cleanup runs only for jobs owned by this scope. A caller handling an error locally with `match` still owns its other jobs. It must join them before reusing borrowed storage. Error cleanup does not require user-defined destructors or device unwinding.

`split_at` and `combine` consume their inputs on both result paths. Query split support first to avoid known rejections. A successful query cannot guarantee a later split will succeed. Recovery of the original owner on failure would require a different return type. Any failed construction releases partial resources. A partition operation must never leave a live child alongside a usable copy of its parent.

## Compiler structure

| Representation | Responsibility |
| --- | --- |
| Parsed module | Preserve source form, spans, attributes, import provenance and existing item kinds |
| Typed host control flow (HostIR) | Blocks, branches, loop back-edges, host calls, tensor identities, borrows, regions, jobs, errors and cleanup |
| Region operations | Ordered calls, result types, access ranges, target requirements and dispatch dependencies |
| Existing graph IR | Represent compatible typed dataflow subgraphs for graph optimization and memory planning |
| Existing kernel IR | Lower scalar domains, structured blocks and descriptors through their respective current paths |
| Execution plan | Device assignments, concrete variants, allocations, copies, launches, fences, joins and releases |

The [named graph adapter](delivery.md#3i-named-graph-calls) expands each checked SSA binding into one synchronous HostIR dispatch. All dispatches inherit the caller's executor. A static pipeline frees each temporary after its last use. In a dynamic entry the dispatches stay inside the surrounding branch or loop. This path uses the graph language and type checker even when the optional model optimizer is disabled.

Keep generic region operations in HostIR. A list of calls does not need a new graph optimizer. Extract a graph only where the existing [graph IR](../../../crates/laminar-core/src/graph/ir.rs) can describe the operations, shapes and effects. Unknown operations remain ordered calls. A host branch on a downloaded count terminates the current extraction region. Specialize separately on either side of the branch.

Reuse [execution targets and streams](../../../crates/laminar-core/src/graph/ir.rs), [compiled graph steps](../../../crates/laminar-core/src/graph/compile.rs) and [memory planning](../../../crates/laminar-core/src/graph/planner.rs) for compatible graphs. A model plan alone cannot represent a dynamic host loop. Generate ordinary Rust control flow for HostIR initially. Drive backend adapters through typed handles. Keep the existing [Rust bindings](../../../crates/laminar-core/src/codegen_rust.rs) usable by Siphon. A future native host backend must pass the same interpreter tests.

### ABI lowering

The ABI is the ordered list of buffer and scalar arguments that a backend receives. Use [KernelAbi and KernelLaunchMeta](../../../crates/laminar-core/src/dsl/abi.rs) for its physical description. Add an accompanying checked call contract for shapes, element formats, ownership, required initialization, address spaces, alias rules, extents and result construction.

The [host compiler](../../../crates/laminar-core/src/lang/host/value.rs) groups input buffers first, followed by one output buffer per result field. Named scalar arguments follow in declaration order. A callback captures scalars in order of first lexical use and deduplicates them by binding identity. Extents come last. A flat map receives its length. A row reduction receives both row and column counts. Compile-time constants consume no ABI slots. Adapters may repack constants to satisfy backend layout requirements.

```text
Source    adjust<N>(x: f32[N], gain: f32, bias: f32) -> f32[N]
Physical  read x, write result_0, value gain, value bias, value extent_N
Checks    N fits u32, x covers N values, fresh result covers N values
Domain    i in 0..extent_N
Store     result_0[i] = x[i] * gain + bias
```

Preserve existing ABI order, symbols, schedules and layouts. Keep the external buffer ABI free of hidden parameters. Pass runtime dimensions used inside their bodies as explicit scalar arguments. A symbolic host grid alone needs no new kernel argument. A raw block requires an explicit grid formula or a checked launcher supplying one. Never infer full coverage from the thread count. Skip empty launches only if no other observable work is required.

For a [guarded block](delivery.md#3d-checked-block-grids), `grid_x = ceil_div(n, threads)`. The largest lane index in a nonempty grid is `grid_x * threads - 1`. The host evaluates this bound in u64 before launch. Even inactive lanes compute an index before testing the guard. A wrapped lane could pass the guard and write an earlier element twice. Each backend checks the supplied launch against the stage's contract before executing it.

A [matrix block](delivery.md#3e-matrix-blocks-and-fixed-local-arrays) checks that bound independently for each axis. The interpreter uses the two lane coordinates directly. Keel iterates a linear lane number inside each workgroup. Metal supplies a linear thread index within the rectangular threadgroup. For a tile of width `X` the emitters recover `x = lane % X` and `y = lane / X`. Both keep the original two-dimensional grid. Only active lanes compute a flat memory address. The block ABI carries the row and column counts after the f32 captures.

A [tiled transpose](delivery.md#3f-shared-tiles-and-transpose) uses the same input grid. Each workgroup owns a square array of f32 values. The compiler marks shared accesses as potentially crossing warps. Keel completes the producer phase for the group before starting the consumer phase. Metal emits a threadgroup barrier with a threadgroup memory fence. Standalone Rust reads each input column into one output row. A zero axis skips both phases and still reverses the result dimensions.

A [matrix product](delivery.md#3g-tiled-matrix-multiplication) plans the output on axes M and N. Its third extent K determines the shared tile loop count. The planner checks the input and output byte spans separately. The interpreter and Metal stage each input using its own byte count. Keel binds the two validated input slices directly. The block ABI takes left, right, output, rows, columns and inner extent in that order. If K is zero, the executor returns a zero matrix without submitting the product kernel. If M or N is zero, it returns an empty matrix.

For [checked shared blocks](delivery.md#3h-checked-shared-blocks), `--plan` reports the total shared allocation including padding. The barrier count includes every expanded iteration of a fixed loop. For a reduction it counts barriers in one K tile. Keel and Metal execute the checked block. Standalone Rust follows the producer of each shared load to reconstruct the same arithmetic on the original inputs. It needs no shared buffer or barrier.

Compute read/write sets from declared roles plus checked body effects. Treat state and unresolved writable accesses as read/write. Require a full initialization proof before publishing a fresh uninitialized allocation. The current ABI mask helpers cover the first 32 buffer positions. Build the correctness check from the full ordered argument list and only use compact masks when representable. Treat opaque calls as optimization boundaries.

For [checked buffer calls](delivery.md#3c-shared-inputs-and-mutable-state), `HostIr::buffer_accesses()` records each argument in declaration order with its binding, slot, original owner and role. Views inherit the owner of their source. The checker compares every shared owner with the exclusive destination, including arguments the body never reads. The private map implementation takes the old state in its declared position and writes a separate result. A write-only `out` has no input slot in that implementation.

### Scheduling and execution

Maintain the last writer and outstanding readers for each overlapping storage range. A read waits on the writer. A write waits on the writer and all readers. Apply the same rules to copies, scratch reuse and imported buffers. Same-queue ordering can discharge an edge. Across queues use an event, a backend synchronization primitive or a host wait. A workgroup barrier never discharges a cross-dispatch edge.

A CPU adapter partitions maps into disjoint ranges and joins worker tasks before completion. A GPU adapter records commands and retains resources through the completion event. A synchronous driver can implement the initial adapter by returning an already completed event. Its timeline must report serialization honestly. Keep backend-specific launch geometry, stream handles and raw pointers behind this interface.

Only fuse calls when aliasing, output identity, storage rounding, reduction order, failure behavior and target constraints remain valid. Re-run the applicable kernel verifier after fusion. Do not move work across observable host reads or state updates without proof. Plan scratch reuse against the last completing consumer on every stream. Lexical order alone cannot prove disjoint lifetimes.

Cache variants by normalized computation, compiler and ABI versions, target capabilities, numeric policy, layout, schedule and specialization inputs. Include concrete dimensions only for variants specialized to them. Cache a captured sequence separately, guarded by shape, address, context and resource lifetime requirements. A guard miss rebuilds the plan or uses ordinary dispatch.

### Observability

A proposed `laminar plan` view should explain placement, specialized symbol, fused operations, input and output versions, checks, physical allocations, transfers, dependencies and trusted obligations. Distinguish estimates from observed execution. A plan is inspectable without a device when its assumptions are supplied. Runtime traces record realized sizes, fallbacks allowed by automatic policy and actual waits.
