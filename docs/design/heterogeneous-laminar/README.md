# Heterogeneous Laminar

The [opening example](../../../examples/host/enhance.lam) runs on macOS with Metal. It composes a CPU map with a GPU map. See [composition](delivery.md#2b-composition), [host control](delivery.md#2c-host-control), [tensor views](delivery.md#2d-read-only-tensor-views) and [multi-axis maps](delivery.md#2d-multi-axis-maps) for runnable examples and limits. Later sections also describe proposed features.

The [integer map examples](delivery.md#5a-checked-integer-maps) show how to process bytes and preserve full-width words on Keel and Metal. The [byte marker](../../../examples/host/mark.lam) and [stable compaction](delivery.md#5b-prefix-sums-and-stable-compaction) feed the [postfix compiler](../../../examples/host/postfix.lam). It emits bytecode and checks stack depth using [sequential host checks](delivery.md#5c-postfix-compiler-and-host-checks).

The [compiler guide](compiler.md) covers original byte locations, checked vectors and records, bounded lane loops, [parallel CPU operations](parallel.md) and optimized Metal compaction. The [subset compiler](bootstrap-source.md) builds itself and a separate compiler for map expressions. Its [lexer](compiler.md#tokenize-kernel-source-in-laminar) and [module parser](compiler.md#parse-module-declarations-in-laminar) can also process kernel source through `check` and `fmt`.

The [design review](review.md) explains the tradeoffs. The [language reference](../../LAM_LANGUAGE.md) covers the existing kernel DSL.

Create the executors you need inside `main`. Pass them to other functions like ordinary values. There are no global devices or automatically supplied arguments.

```rust
fn main(x: f32[N], gain: f32) -> Result<f32[N]> {
    let cpu = Cpu::new()?;
    let gpu = Gpu::new(0)?;

    let clean = cpu.map(&x, |v| clamp(v, -10.0, 10.0))?;
    enhance(&gpu, &clean, gain)
}

fn enhance(dev: &Device, x: &f32[N], gain: f32) -> Result<f32[N]> {
    dev.map(x, |v| silu(v * gain))
}
```

`N` binds the input length. `Device` accepts a CPU or GPU executor. The runtime stages `clean` in shared Metal storage. Changing `gain` reuses the same compiled kernels. A CPU-only program can skip GPU discovery and construction entirely.

The [device selection example](../../../examples/host/choose.lam) uses `Gpu::list()?` and opens a GPU only in the branch that needs it. The [loop example](../../../examples/host/repeat.lam) updates a tensor after each successful map. The [scalar read example](../../../examples/host/threshold.lam) branches on the value of a one-element tensor.

In the [window example](../../../examples/host/window.lam), `x.slice(start..end)?` borrows part of a tensor. The map returns a new tensor with one value per selected element. Its type is `f32[_]` because the caller supplies the range.

The [matrix example](../../../examples/host/matrix.lam) uses `map r in 0..R, c in 0..C` to process an `f32[R, C]` input. A [matrix zip](../../../examples/host/matrix_zip.lam) checks both dimensions before combining corresponding elements.

A kernel can return [two owned tensors](delivery.md#2d-tuple-outputs). The [normalization example](delivery.md#2d-row-reductions) computes a full matrix and a vector of row statistics in one dispatch. A [checked buffer call](delivery.md#3a-checked-buffer-calls) writes an explicitly supplied output. A [state update](delivery.md#3b-whole-buffer-state-updates) reads the previous value of a mutable tensor. The [accumulator](delivery.md#3c-shared-inputs-and-mutable-state) combines two shared inputs with that value. A [guarded block](delivery.md#3d-checked-block-grids) declares an explicit grid and thread count. A [matrix block](delivery.md#3e-matrix-blocks-and-fixed-local-arrays) covers a rectangular tile and gives each lane private scratch storage. A [tiled transpose](delivery.md#3f-shared-tiles-and-transpose) uses a workgroup barrier so that lanes can safely read each other's values. [Tiled matrix multiplication](delivery.md#3g-tiled-matrix-multiplication) uses a second barrier before reusing shared storage for the next pair of tiles.

[Checked shared blocks](delivery.md#3h-checked-shared-blocks) let you write your own tile layouts and arithmetic. Try a loop that reuses two shared arrays or a reduction that computes squared distances.

A [named graph](delivery.md#3i-named-graph-calls) groups pointwise operations into a reusable computation. The [residual example](../../../examples/host/residual_graph.lam) calls `cpu.run(residual, &x, &gain)`.

## One CPU executor can use many cores

`Cpu::new()` chooses up to 16 workers from process parallelism. `Cpu::with_threads(8)?` requests up to eight. The [partition example](../../../examples/host/partition.lam) splits a CPU for two synchronous maps and combines the children for a zip. See [CPU partitioning and discovery](delivery.md#4a-cpu-partitioning-and-discovery) for current limits.

The [jobs example](../../../examples/host/jobs.lam) submits a square to each partition. The two [scoped CPU jobs](delivery.md#4b-scoped-cpu-jobs) can run concurrently. Both must join before the program can combine their executors. Repeated submissions at the same site [reuse workers and compiled code](delivery.md#4c-reusable-cpu-workers-and-compiled-jobs).

```rust
kernel square(x: f32[N]) -> f32[N] {
    map i in 0..N { x[i] * x[i] }
}

fn main(x: f32[N], y: f32[N]) -> Result<f32[N]> {
    let cpu = Cpu::with_threads(8)?;
    let (left, right) = cpu.split_at(3)?;
    let a = left.submit(square, &x)?;
    let b = right.submit(square, &y)?;
    let u = a.join()?;
    let v = b.join()?;
    let all = Cpu::combine(left, right)?;
    all.zip(&u, &v, |p, q| p + q)
}
```

Splitting consumes the parent and combining consumes both inputs. The final operation can again use all eight workers. The split partitions worker capacity. Selecting specific cores through `Cpu::on_cores` is proposed. See [device discovery and lifetime](execution.md#device-discovery-and-lifetime) and [CPU partitioning](execution.md#cpu-partitioning).

## Selecting CPU classes and chiplets

Run `laminar host --cpu-info` for the native labels, counts and ranks. The list can have any length. A core named Performance can be the highest tier on one processor and the second tier on another. Keep the hardware label, relative rank and location independent.

The proposed collection API would expose these records directly in Laminar.

```rust
let classes = Cpu::info()?.classes;
let top = classes.fastest()?;
let performance = classes.class("Performance");
```

These queries work with aggregate counts. To select individual cores, use a core set on systems that expose membership.

| Goal | Selection when physical core membership is known |
| --- | --- |
| Highest ranked class on this processor | `Cpu::cores()?.fastest()` |
| Exact hardware class | `Cpu::cores()?.class("Super")`, `.class("Performance")` or `.class("Efficiency")` |
| One AMD chiplet | `Cpu::cores()?.package(0)?.ccd(1)` |
| A class within one chiplet | `cores.package(0)?.ccd(1)?.class_id(id)` |

Use `Cpu::on_cores(&selection)` for strict placement. Where only scheduling preferences are available, use `cpu.with(qos(Qos::Interactive))`. See [class discovery and placement guarantees](execution.md#cpu-classes-and-locality).

## Running several jobs on a GPU

Start with one `Gpu`. The [Metal queues example](../../../examples/host/queues.lam) submits two independent maps and uses the original GPU for the final zip. See [queue ordering and completion](delivery.md#4d-metal-queues-and-scoped-gpu-jobs) for limits.

```rust
kernel square(x: f32[N]) -> f32[N] {
    map i in 0..N { x[i] * x[i] }
}

fn main(x: f32[N], y: f32[N]) -> Result<f32[N]> {
    let gpu = Gpu::new(0)?;
    let left = gpu.queue()?;
    let right = gpu.queue()?;
    let a = left.submit(square, &x)?;
    let b = right.submit(square, &y)?;
    let u = a.join()?;
    let v = b.join()?;
    gpu.zip(&u, &v, |p, q| p + q)
}
```

Both queues share the GPU and its memory. Execution may overlap. Joining the jobs is enough to use their results. The GPU was never divided.

To keep intermediates on Metal, [upload once and download the final result](delivery.md#4e-gpu-resident-tensors). The [resident example](../../../examples/host/resident.lam) shares one input between two queues and joins the result before combining the outputs.

| Goal | API | What it provides |
| --- | --- | --- |
| Schedule independent work on one GPU | `gpu.queue()` | An ordered submission queue borrowing the GPU |
| Divide compute units on supported hardware | `gpu.split_at(k)` | Two owning partitions at a supported split point |
| Restore the parent GPU | `Gpu::combine(left, right)` | The original executor after both partitions are idle |
| Distribute data over different GPUs | `GpuGroup::new(&a, &b)` | An ordered group of devices with separate memory |

Query `gpu.info()` for native compute units and instruction capabilities. A tensor instruction is a kernel capability. Only a driver-supported compute partition can become an independent executor. Choose queues for concurrency, partitions for compute placement and groups for sharding. See the [GPU execution rules](execution.md#gpu-queues-and-partitions) and [multi-GPU example](programs.md#one-map-across-two-gpus).

## Executor calls

These fragments assume owned executors, a borrowed `x` and a host function returning `Result`. A bare fallible call shows its result before handling.

| Task | Spelling |
| --- | --- |
| Inspect CPU topology and available parallelism | `Cpu::info()` |
| List visible GPU adapters | `Gpu::list()` |
| Inspect an open GPU | `gpu.info()` |
| Run a named kernel | `gpu.run(scale, x, gain)` |
| Choose a device at runtime | `dev.run(scale, x, gain)` |
| Let the runtime choose from supplied devices | `let exec = std::auto(&cpu, &gpu);` then `exec.run(scale, x, gain)` |
| Execute a sequence together | `gpu.run(\|\| { let y = scale(x, gain); rectify(&y) })` |
| Overlap independent work | `let job = cpu.submit(scale, x, gain)?;` |
| Consume the completed result | `job.join()` |
| Tune a single dispatch | `gpu.with(threads(256))?.run(scale, x, gain)` |

The standard library provides types and functions. It exports no executor instances. The compiler checks callback types and borrows. A small set of intrinsics connects the library to the runtime. See [the library boundary](language.md#library-boundary) and [the map template](language.md#how-much-of-this-can-live-in-laminar).

## Read the design

| Document | Decisions |
| --- | --- |
| [Design review](review.md) | Proposed scope, counterexamples and decisions to revisit before implementation |
| [Language and syntax](language.md) | Grammar, types, dimensions, kernel returns, portable helpers, block control flow and safety |
| [Execution and lowering](execution.md) | Ownership, transfers, asynchronous work, errors, graph extraction, ABI and compiler architecture |
| [Worked programs](programs.md) | A complete hybrid example, row reductions, stateful graphs, a compiler pipeline and failure cases |
| [Implementation and acceptance](delivery.md) | Compatibility, first runnable slice, implementation order and observable tests |

## The same operation at three levels

For a one-off operation, use `gpu.map(x, positive)`. Give the operation a kernel name when it needs a schedule or a stable entry point.

```rust
fn positive(x: f32) -> f32 { max(x, 0.0) }

kernel rectify(x: f32[N]) -> f32[N] {
    map i in 0..N { positive(x[i]) }
}

fn run(dev: &Device, x: &f32[N]) -> Result<f32[N]> {
    dev.run(rectify, x)
}
```

The same kernel can participate in a larger region. The compiler can fuse the two maps if the intermediate rounding, effects and target constraints permit it.

```rust
fn postprocess(gpu: &Gpu, x: &f32[N], bias: f32) -> Result<f32[N]> {
    gpu.run(|| {
        let y = rectify(x);
        map(&y, |v| v + bias)
    })
}
```

When explicit output buffers or hardware control matter, keep the current syntax. The [runnable example](../../../examples/host/rectify_into.lam) uses this existing kernel form.

```rust
kernel rectify_into(act x: f32, out y: f32, param n: u32) {
    map i in 0..n {
        y[i] = max(x[i], 0.0);
    }
}
```

Both forms can reach the same scalar IR. The return form also tells the host how much storage to allocate and who owns it. A legacy pointer signature alone does not establish those facts.

## What each construct promises

| Construct | Unit of execution | Main restriction |
| --- | --- | --- |
| `fn` | Ordinary function or inline helper | Its signature and operations determine where it can run |
| `dev.run`, `dev.submit` | One or more operations on a selected device | No host effects or device-dependent host branching inside a region |
| `kernel` | One logical parallel operation | Body must be legal on the selected target |
| `map`, `reduce_rows`, `block` | Element, row or workgroup code | No nested dispatch or host allocation |
| `uniform fn` | An inline collective helper | Requires uniform workgroup control |
| `graph` | A reusable typed dataflow region | Existing graph shape and operator rules apply |
| `comptime fn` | Compiler evaluation | Keep the depth and evaluation limits |
| `unsafe` | The enclosing context | The author assumes a named obligation such as pointer validity |

### Why use a region?

`gpu.run(normalize, &x, eps)` has the same meaning whether the implementation needs one launch or five. A callback passed to `run` can group several operations without a new block keyword. A `block` inside a kernel still describes one cooperative workgroup. Only a dispatch dependency can order independent grids in the portable model.

The Rust analogy is lexical scope. A callback inherits the restrictions of its parameter type. Entering `unsafe` accepts a specific additional responsibility. The compiler still checks synchronization, target capabilities and placement inside an unsafe block.

### Where general computation lives

The proposed host language includes data-dependent loops and growable storage. The current implementation supports counted loops over fixed-shape tensors. Under the usual idealization of unbounded storage it can simulate a machine with a growable tape. Real allocations can fail. The portable kernel subset keeps explicit bounds on work and scratch space. A CPU kernel is parallel computation with these same constraints. General CPU control flow belongs in a host function.

This distinction also gives a path to a compiler written in Laminar. Start with host-controlled worklists and parallel passes. Move individual passes to GPU execution when the size of the input justifies it. The [compiler example](programs.md#building-a-compiler) describes a testable first target.

### Scope

The first backend for host functions generates Rust. Existing kernel emitters, the Rust compiler and the verification tools remain usable independently. No new language runtime is required for modules containing only existing kernels. Host code can orchestrate arithmetic and state updates for inference. Checkpoint loading, cache policy, batching and serving stay in Siphon.

The proposal assumes a broader CPU language. A browser could eventually use a WebAssembly host and WebGPU kernels. That would require a separate asynchronous host adapter, capability checks and its own conformance run. Browser support is outside the first implementation.
