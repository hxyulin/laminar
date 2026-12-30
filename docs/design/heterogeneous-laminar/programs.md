# Worked programs

[Heterogeneous Laminar proposal](README.md) · [Language](language.md) · [Execution rules](execution.md)

The examples specify proposed behavior. Links to runnable examples identify the subsets available today.

## Choosing CPU resources

Use the [runnable partition example](../../../examples/host/partition.lam) for portable multithreading. To overlap work on independent partitions, see [scoped CPU jobs](delivery.md#4b-scoped-cpu-jobs). The rest of this section proposes exact core selection. Use core descriptors when a workload needs specific hardware placement. This example requests four distinct physical cores when possible and chooses an ordinary CPU executor otherwise.

```rust
fn choose_cpu() -> Result<Cpu> {
    let info = Cpu::info()?;
    if info.supports_affinity && info.has_core_topology {
        let cores = Cpu::cores()?;
        if cores.len() >= 4 {
            return Cpu::on_cores(&cores[0..4]);
        }
    }
    Cpu::new()
}
```

The fallback here is written by the application. A failed affinity request still reports an error. Selecting the first four physical cores makes no assumption about their performance class. See [splitting one executor for two jobs](README.md#one-cpu-executor-can-use-many-cores).

### Separating core classes or CCDs

These fragments assume the selected groups exist and that the OS provides strict affinity. They show alternative layouts.

```rust
let cores = Cpu::cores()?;
let p = cores.class("Performance")?;
let e = cores.class("Efficiency")?;
let foreground = Cpu::on_cores(&p)?;
let background = Cpu::on_cores(&e)?;
```

```rust
let package = Cpu::cores()?.package(0)?;
let first = package.ccd(0)?;
let second = package.ccd(1)?;
let a = Cpu::on_cores(&first)?;
let b = Cpu::on_cores(&second)?;
```

Enumerate `Cpu::info()?.classes` to discover arbitrary classes before choosing one. Use `cores.fastest()` when the goal is the highest performance tier regardless of its label. A processor with only aggregate counts can still inform pool sizing. A worker count matching a tier's size gives no placement guarantee. Keep the two CCD executors separate for locality or combine them after joining all outstanding jobs. Check shared cache capacities separately before assigning a cache-sensitive workload.

## One map across two GPUs

```rust
fn distributed(x: &f32[N]) -> Result<f32[N]> {
    let first = Gpu::new(0)?;
    let second = Gpu::new(1)?;
    let group = GpuGroup::new(&first, &second)?;
    let parts = group.map(x, |v| v * v)?;
    parts.gather(&first)
}
```

A group borrows ordered, distinct GPU devices. Verify physical identities across backend aliases. Reject duplicates or ambiguous identities in this first version. Group construction launches no work and pools no VRAM. It has no implicit single-device `run` operation.

Start with a pure elementwise map capturing scalars only. Divide the leading dimension into contiguous, balanced slices. Give one extra element to earlier members until the remainder is exhausted. Skip empty shards. Check all required variants and per-device memory budgets before dispatch. Each nonempty shard executes in its own region and returns a resident part. The synchronous map joins all regions. If one fails, drain the others and withhold the result.

For five inputs the two devices process indices `[0, 3)` and `[3, 5)`. `parts.gather(&first)` assembles the results on the chosen device in original index order. Account for every transfer, including host staging when peer access is unavailable. A sharded value retains its storage leases. Releasing the group ends its handle borrows. A general kernel with reductions or cross-shard dependencies needs an explicit sharding rule and any necessary collectives. Reuse the [distributed graph transformations](../../../crates/laminar-core/src/graph/distributed.rs) where applicable.

## A complete hybrid program

The [runnable mixed example](../../../examples/host/mixed_jobs.lam) uses the default Metal queue and a CPU inside `main`. The following design also uses proposed target annotations and typed device parameters.

Suppose a GPU computes the main response while a CPU computes a correction from a different input. Both tensors have the same length. After `let cpu = choose_cpu()?;` and `let gpu = Gpu::new(0)?;`, the caller passes owned tensors by reference with `combine(&cpu, &gpu, &x, &residual)`. The join point is explicit.

```rust
kernel response(x: f32[N]) -> f32[N] {
    map i in 0..N { x[i] * x[i] }
}

#[target(cpu)]
kernel correction(residual: f32[N]) -> f32[N] {
    map i in 0..N { clamp(residual[i], -1.0, 1.0) }
}

fn combine(cpu: &Cpu, gpu: &Gpu, x: &f32[N], residual: &f32[N]) -> Result<f32[N]> {
    let main = gpu.submit(response, x)?;
    let side = cpu.submit(correction, residual)?;
    let a = main.join()?;
    let b = side.join()?;
    gpu.zip(&a, &b, |u, v| u + v)
}
```

For `x = [-2, 0, 3]` and `residual = [2, -0.25, -3]`, the result is `[5, -0.25, 8]`. This plan assumes both inputs start in host memory and the GPU has separate memory.

| Step | Executor | Work | Depends on |
| --- | --- | --- | --- |
| A | Transfer queue | Upload 12 bytes of `x` | Entry checks |
| B | CPU pool | Clamp `residual` into `b` | Entry checks |
| C | GPU | Square `x` into `a` | A |
| D | Host | Join both jobs | B, C |
| E | Transfer queue | Upload 12 bytes of `b` | D |
| F | GPU | Add `a` and `b` | C, E |
| G | Host | Return the completed GPU result handle | F |

There is no download of `a`. Calling `read` on the final result would add a 12-byte download. A unified-memory implementation can replace the transfers with visibility transitions. Neither case guarantees that concurrent execution is faster.

## A map in two dimensions

The [runnable matrix map](../../../examples/host/matrix.lam) and [zip](../../../examples/host/matrix_zip.lam) preserve both axes. The following proposal adds a vector indexed by the column coordinate.

```rust
kernel add_columns(x: f32[R, C], bias: f32[C]) -> f32[R, C] {
    map r in 0..R, c in 0..C {
        x[r, c] + bias[c]
    }
}
```

The first lowering flattens the domain to `0..R * C`. Recover `r = i / C` and `c = i % C` only when the domain is nonempty. A CPU schedule can tile rows and vectorize across columns. A GPU schedule can assign adjacent columns to adjacent lanes. The index into `bias` is explicit.

## Returning a row statistic and a full tensor

Run the [normalization example](../../../examples/host/normalize.lam) on CPU or switch its constructor to `Gpu::new(0)?` for Metal. See the [row reduction checkpoint](delivery.md#2d-row-reductions) for input and output examples.

```rust
kernel normalize(x: f32[R, C], eps: f32) -> (f32[R, C], f32[R]) {
    reduce_rows r in 0..R, c in 0..C {
        let v = x[r, c];
        let inv = rsqrt(sum(v * v) / f32(C) + eps);
        (v * inv, inv)
    }
}

fn main(x: f32[R, C], eps: f32) -> Result<(f32[R, C], f32[R])> {
    let cpu = Cpu::new()?;
    cpu.run(normalize, &x, eps)
}
```

The host checks `C > 0` and finite, positive `eps` at the dispatch site. Write `inv` once per row. Each column writes one normalized value. If the second result were `v`, the compiler would point to the column-dependent expression and reject the row-shaped return. A schedule that changes the order of floating-point additions must satisfy the selected numeric policy.

## Stateful graph calls

The current [graph adapter](delivery.md#3i-named-graph-calls) supports read-only activation inputs. The following stateful example is a proposal.

An application can import the existing [decode graph](../../../stdlib/graphs.lam) and bind its dimensions from actual tensors. The following region is a fragment inside a host function with a `gpu: &Gpu` parameter. Its arguments are already bound and the graph's state parameter is passed exclusively.

```rust
let out = gpu.run(
    llama3_decode_layer, &x, &attn_norm_w, &q_w, &k_w, &v_w, &o_w,
    &ffn_norm_w, &gate_w, &up_w, &down_w, &mut kv_cache,
)?;
```

A host loop can use the new cache version at the next iteration. Separate calls that mutate the same cache cannot run concurrently. The graph adapter must check graph layout, weight formats, executable operator coverage and state contracts before dispatch. Missing operators yield an explicit error. Siphon retains responsibility for allocating and managing the cache pool.

For a split expert layer, first partition the routed pairs by expert residence. Keep the original pair index and routing weight for each pair. Run two independent jobs like `combine`, each consuming its partition and returning contributions indexed by pair. Merge in the original top-k order per token. Empty partitions return empty contributions. Test repeated expert IDs, empty batches, ties and skewed routes against a single-device reference. Account for moving the CPU partition's inputs and outputs when choosing a split.

## Building a compiler

The [postfix compiler](../../../examples/host/postfix.lam) is a complete example written in Laminar. It accepts single-digit operands, `+`, `*` and ASCII spaces. Run `laminar host examples/host/postfix.lam --input '"2 3 + 4 *"'` to emit `[2,3,10,4,11]`.

```rust
fn main(src: u8[N]) -> Result<u32[_]> {
    let cpu = Cpu::new()?;
    let mask = cpu.run(mark, &src)?;
    let tokens = cpu.compact(&src, &mask)?;
    let code = cpu.run(encode, &tokens)?;
    validate_stack(code)
}
```

The [byte marker](../../../examples/host/mark.lam) and [stable compaction](delivery.md#5b-prefix-sums-and-stable-compaction) remove spaces. The encoding kernel maps digits to pushes, `+` to 10, `*` to 11 and invalid bytes to 12. The [host check](delivery.md#5c-postfix-compiler-and-host-checks) rejects invalid instructions, operators with fewer than two operands and a final depth other than one. The [test evaluator](../../../crates/laminar-runtime/tests/host_postfix.rs) independently executes successful instruction sequences.

For byte input, diagnostics report both the compacted instruction index and the original byte offset. A final depth error points to the end of the source. [Bounded Metal execution](compiler.md#bounded-metal-execution) keeps the selected count on the GPU until the result is ready. A zero count still reaches stack validation.

In the future form, a bounded tensor has capacity `N` and a device-resident logical length `L <= N`. Launch the consumer over capacity and guard each lane by `i < L`. The library map inherits this guarded domain from `tokens`. Only the prefix is initialized. A host query for the exact length requires an explicit read. Neither a shape query nor a copy may expose the unused tail. Reject unbounded allocations inside a region.

| Source | Expected result |
| --- | --- |
| `2 3 + 4 *` | Instructions `[2, 3, 10, 4, 11]`, evaluated value `20` |
| `2 +` | Stack underflow at instruction 1 |
| `2 3` | Final depth 2 |
| `2 a +` | Invalid instruction at index 1 |
| Only spaces | Final depth 0 |

### From postfix to Laminar

The [map compiler](../../../examples/host/map_compiler.lam) compiles expressions such as `map i in 0..N { x[i] * 3 + i }` to checked word instructions. The [subset compiler](../../../examples/host/bootstrap.lam) compiles both the map compiler and itself. See the [stage comparison](compiler.md#bootstrap) for the exact checks and the boundary of the self-hosted language.

The [gpucc architecture](https://github.com/kklemon/gpucc/blob/master/docs/architecture.md) suggests parallel lexical scans, delimiter indexing and separate function workspaces. Laminar's nested block comments and variable-length raw string delimiters require extra state. Start with a correct host scanner for those cases. Test boundaries that split comments, delimiters, escape sequences and multibyte text before implementing a parallel replacement.

The current sequential runtime bounds aggregate owned words and instruction count. Future parallel passes will need separate workspaces and measured transfer costs. Only retry a pass after growing its workspace if it has no observable side effects.

## Diagnostics as part of the interface

| Rejected program | Primary diagnostic | Related location or remedy |
| --- | --- | --- |
| `gpu.run(response, x)` with no local `gpu` | Unknown name `gpu` | Construct the executor or accept it from the caller |
| `gpu.run(correction, x)` with `gpu: &Gpu` | CPU-only kernel in a GPU region | Show the target attribute and call |
| `response(x)` directly in host code | Missing execution placement | Pass a handle and use `dev.run(response, x)` |
| `map i in 0..N { x[i + 1] }` for `x: f32[N]` | Cannot establish a valid access at the upper bound | Guard the last element or change the domain |
| `read(&x)` during a pending exclusive write | Tensor borrowed by outstanding job | Show the submission and suggest `job.join()` |
| A job consumed in only one branch | Inconsistent job state at merge | Show both incoming paths |
| `sync` under a lane-dependent exit | Collective may be skipped | Show the divergent condition and collective |
| An unsafe block calling a host allocator in a map | Host capability unavailable in kernel | Allocate before entering the region |
| Raw output pointer with unknown extent | No checked buffer contract | Supply a verified adapter or state the unsafe obligation |
