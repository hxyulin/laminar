# Implementation and acceptance

[Heterogeneous Laminar proposal](README.md) · [Syntax](language.md) · [Execution](execution.md) · [Programs](programs.md) · [Design review](review.md)

## First executable slice

Compile this one module to a generated Rust function callable from an embedding. The test harness supplies an input tensor. The entry opens its CPU executor explicitly. It reads the result through the public host interface.

```rust
kernel twice(x: f32[N]) -> f32[N] {
    map i in 0..N { x[i] + x[i] }
}

fn main(x: f32[N]) -> Result<f32[N]> {
    let dev = Cpu::new()?;
    demo(&dev, &x)
}

fn demo(dev: &Device, x: &f32[N]) -> Result<f32[N]> {
    dev.run(twice, x)
}
```

Acceptance requires these observations.

1. `[-2, 0, 3]` yields `[-4, 0, 6]` with one logical dispatch. Empty input returns an empty tensor without a dispatch. A 257-element input exercises the tail. Check output guards and that the input remains intact.
2. The first implementation runs through the existing scalar lowering and CPU interpreter. Then generate Rust for the same HostIR and compare results. For live Metal, change only the constructor in `main` to `Gpu::new(0)?`. Leave `demo` and `twice` unchanged. Report separately which backends actually ran.
3. A typed plan exposes the input, fresh output, checked extent conversion, selected variant, launch geometry, copies and wait. Repeated calls with different valid lengths reuse the same dynamic variant. An unavailable GPU fails at construction before dispatch.
4. Reject a mismatched return shape, unknown capture, unguarded out-of-range access, impure host call inside a map and a direct kernel call outside placement. Include both the failing expression and the relevant declaration in diagnostics.
5. Parse, format, reparse and compare the typed module. Existing modules retain the same formatted text, entry names, parameter order and emitted ABI.

Limit the first map to one contiguous rank-one `f32[N]` input, fresh output of the same shape and reads at the current index. Start with `+` and `*` on f32. Only the synchronous host calls shown above are needed. The host subset needs owned bindings, scoped shared references, a trailing result and `?`. The embedding owns input construction and readback. Check the [launch limits](review.md#can-a-valid-length-still-loop-forever) before committing to this lowering.

## CPU interpreter checkpoint

The [example](../../../examples/host/twice.lam) above originally ran through the CPU interpreter. The CLI now uses [Keel](#native-cpu-execution) by default on supported hosts. From the repository root, build once and try the following commands.

```sh
cargo build -p laminar-cli
./target/debug/laminar host examples/host/twice.lam
./target/debug/laminar host examples/host/twice.lam --plan 257
./target/debug/laminar host examples/host/twice.lam --input '[-2,0,3]'
./target/debug/laminar host examples/host/twice.lam --format
```

The first command after the build checks the module and resolves `main`. Use `--entry name` to select another owning function. The plan reports a grid of two blocks with 256 lanes per block and 1,028 bytes per tensor. Keel reads the input and writes the result directly. The run returns `[-4.0,0.0,6.0]`. The CLI accepts finite JSON numbers and reports an error if the output cannot be represented as finite JSON numbers. Formatting prints canonical source to stdout and omits comments.

Embeddings can use the reference interpreter directly and reuse a single compiled variant across lengths.

```rust
use laminar_core::lang::host::HostProgram;

fn evaluate(source: &str) -> anyhow::Result<()> {
    let program = HostProgram::parse(source, "main")?;
    let entry = program.compile()?;
    assert_eq!(entry.run(&[-2., 0., 3.])?, [-4., 0., 6.]);
    assert_eq!(entry.plan(257)?.grid, [2, 1, 1]);
    Ok(())
}
```

### Review of this checkpoint

- In this first example the host entry owns one input. It constructs one executor and returns a single `run` call, directly or through one helper borrowing a device and tensor. The parser checks these forms explicitly. The [typed host IR](#1b-typed-host-ir-and-generated-rust) represents this as one stage. General borrow checking and control flow remain future work.
- Value maps support reads of the current element, parentheses, addition, multiplication and [scalar helper calls](#2a-concrete-scalar-helpers). The [map parser](../../../crates/laminar-core/src/lang/host/value.rs) emits the existing scalar IR with an explicit input, output and length. Existing kernel-only parsing stays separate.
- The [CPU executor](../../../crates/laminar-core/src/lang/host/cpu.rs) checks the stride, verifies BlockIR and interprets f32 operations. It stages input and output through byte buffers. This establishes reference semantics. The 256 lanes describe the simulated block and say nothing about CPU worker count.
- `Gpu::new(i)?` can be checked and printed. The CPU interpreter rejects GPU placement. Use the [runtime](#1c-metal-adapter) to open the requested device.
- The language server recognizes host diagnostics and comment-free formatting for the default entry. Use [`--host-entry`](compiler.md#tools-and-plans) to select the host parser in the ordinary CLI tools. Mixed modules and imports remain out of scope.

## Native CPU execution

The [runtime](../../../crates/laminar-runtime/src/host/mod.rs) and CLI use the [Keel JIT adapter](../../../crates/laminar-keel/src/host.rs) by default for CPU stages on Apple Silicon macOS and x86-64 Linux. This applies to named kernels, maps, zips, reductions, output buffers and state updates. A mixed program can send the result of a CPU kernel to Metal. The host still runs control flow synchronously.

Use `laminar_runtime::host::HostExecutable::compile(&program)?` for native execution. The adapter emits verified BlockIR as Keel IR, compiles it and retains the executable code for the lifetime of the stage. Straight-line programs prepare stages at compilation. A dynamic program compiles a stage on its first nonempty dispatch. Later iterations can change inputs, dimensions and scalar values. A JIT failure propagates to the caller.

The plan identifies Keel as `cpu-keel-jit-f32`. Native calls pass checked, read-only slices directly and write into fresh owned vectors. Their `stage_in` and `read_out` counts are zero. Metal transfers are counted separately. The [CPU worker budget](#4a-cpu-partitioning-and-discovery) limits parallel execution of independent map ranges. Logical lanes describe kernel geometry.

The default build needs the Git revision pinned in [the adapter manifest](../../../crates/laminar-keel/Cargo.toml). Cache the dependency before using the default build offline. To build the CLI with the interpreter, use `cargo build --locked -p laminar-cli --no-default-features`. Other host targets also select the interpreter at build time. Its variant is `cpu-block-ir-f32`. The core API `HostProgram::compile` remains available as a reference implementation. The standalone Rust emitter has no JIT dependency.

## 1B. Typed host IR and generated Rust

Use `laminar host --emit-rust` to compile one entry into a dependency-free Rust module. Select a different entry with `--entry name`. The command writes the module to stdout. The embedding can compile it with ordinary Rust tooling and call it repeatedly without installing Laminar.

After building the CLI above, run this example from the repository root. It compiles the generated module together with a small caller.

```sh
(
  set -eu
  dir=$(mktemp -d)
  trap 'rm -rf "$dir"' EXIT
  ./target/debug/laminar host examples/host/twice.lam --emit-rust > "$dir/twice.rs"
  cat > "$dir/main.rs" <<'RS'
mod twice;

fn main() -> Result<(), String> {
    let result = twice::run(&[-2.0, 0.0, 3.0])?;
    assert_eq!(result, [-4.0, 0.0, 6.0]);
    assert_eq!(twice::plan(257)?.grid, [2, 1, 1]);
    println!("{result:?}");
    Ok(())
}
RS
  rustc --edition=2024 -O "$dir/main.rs" -o "$dir/demo"
  "$dir/demo"
)
```

### What the two paths share

After `let program = HostProgram::parse(source, entry)?;`, `program.ir()` exposes the resolved [HostIr](../../../crates/laminar-core/src/lang/host/ir.rs). It records the input and its length symbol, the explicit constructor and the synchronous map returning a fresh tensor of that length. Resolution inlines the optional borrowing helper. Source locations for the entry, constructor, helper and kernel survive this step. The CLI's `--plan N` shows the length binding and call sites.

Both `program.compile()?` and `program.emit_rust()?` check the selected device and run the same BlockIR verification. A GPU constructor produces a diagnostic at the constructor before emission. The [launch checks](../../../crates/laminar-core/src/lang/host/launch.rs) are compiled into the interpreter and included verbatim in the generated source. Both paths reject lengths outside the portable u32 domain, including lengths whose last grid-stride increment could wrap.

The [Rust generator](../../../crates/laminar-core/src/lang/host/rust.rs) emits only the selected map. It uses fixed Rust identifiers and preserves f32 evaluation order with one local per arithmetic operation. The generated `run(&[f32]) -> Result<Vec<f32>, String>` reads the slice directly and reserves a fresh output. It checks the length even though the native loop needs no physical grid. The logical plan describes the equivalent dispatch. Generated Rust needs no staging buffers. Allocation success depends on available memory.

### Review of generated Rust

The [parity test](../../../crates/laminar-cli/tests/host_rust.rs) compiles emitted Rust with optimizations and compares f32 bits, dynamic launch geometry and errors to the interpreter. The fixed entry type covers today's grammar. The [composition checkpoint](#2b-composition) adds explicit order and lifetime tracking for intermediates.

## 1C. Metal adapter

The [Metal example](../../../examples/host/twice_metal.lam) differs from the [CPU example](../../../examples/host/twice.lam) by one constructor.

```diff
-    let dev = Cpu::new()?;
+    let dev = Gpu::new(0)?;
```

Checking and formatting work offline. On macOS, the default build uses the system Metal device for ordinal zero. The first run compiles a small Objective-C++ bridge with `clang++`. An unavailable device or any other ordinal fails at construction, even for an empty input. There is no automatic fallback.

```sh
./target/debug/laminar host examples/host/twice_metal.lam --plan 257
./target/debug/laminar host examples/host/twice_metal.lam --input '[-2,0,3]'
./target/debug/laminar host examples/host/twice_metal.lam --input '[]'
```

The plan opens the device and compiles the pipeline without allocating tensors. It reports the device name, two threadgroups of 256 threads, 1,028 bytes staged each way and one wait for completion. The two runs return `[-4.0,0.0,6.0]` and `[]`. Empty maps skip both buffers, the dispatch and the wait.

Use [HostExecutable](../../../crates/laminar-runtime/src/host/mod.rs) in a Rust embedding to honor the constructor in either file. Reuse the executable across input lengths. The core-only `HostProgram::compile` and `--emit-rust` remain CPU paths.

```rust
use laminar_core::lang::host::HostProgram;
use laminar_runtime::host::HostExecutable;

fn evaluate(source: &str) -> anyhow::Result<()> {
    let program = HostProgram::parse(source, "main")?;
    let entry = HostExecutable::compile(&program)?;
    assert_eq!(entry.plan(257)?.grid, [2, 1, 1]);
    assert_eq!(entry.run(&[-2., 0., 3.])?, [-4., 0., 6.]);
    assert!(entry.run(&[])?.is_empty());
    Ok(())
}
```

The [adapter](../../../crates/laminar-runtime/src/host/metal.rs) uses the same verified BlockIR and grid-stride checks as the interpreter. It checks the pipeline thread limit and the device's maximum buffer length. For nonempty work, it copies input to shared Metal storage, binds the fresh output and u32 length, dispatches once and waits before reading a new host vector. Allocation can still fail under memory pressure.

### Floating-point behavior

Host maps request safe Metal math and disable multiply-add contraction. Without the latter, the Apple M5 Max fused the first two operations of `(x * x + x) * (x + x)` at `x = -1.0001`. This changed the result compared with separately rounded f32 operations.

**Subnormal arithmetic can differ.** On the M5 Max, copying `2^-127` preserved its bits. Adding it to itself produced zero on Metal and `2^-126` on the CPU. Squaring the normal input `2^-65` produced zero on Metal and `2^-130` on the CPU. Use the CPU paths if a calculation depends on gradual underflow. The adapter does not rerun the work on the CPU.

### Review of Metal execution

Run the [three-way comparison](../../../crates/laminar-runtime/tests/host_metal.rs) on a Metal machine with `LAMINAR_REQUIRE_METAL=1 cargo test -p laminar-runtime --test host_metal -- --nocapture`. The flag makes an unavailable GPU a test failure. The test compares f32 bits for the interpreter, optimized generated Rust and Metal across repeated runs, empty inputs, a partial final group and an expression sensitive to multiply-add contraction. These fixtures do not establish bitwise equivalence for every floating-point input.

## 2A. Concrete scalar helpers

The [squares example](../../../examples/host/squares.lam) factors out one calculation. The helper receives an element. The kernel still owns the iteration domain and the host still chooses the device.

```rust
fn square_value(x: f32) -> f32 {
    x * x
}

kernel squares(x: f32[N]) -> f32[N] {
    map i in 0..N { square_value(x[i]) }
}
```

```sh
cargo run -p laminar-cli -- host examples/host/squares.lam --input '[-2,0,3]'
cargo run -p laminar-cli -- host examples/host/squares.lam --format
cargo run -p laminar-cli -- host examples/host/squares.lam --emit-rust
```

The first command returns `[4.0,0.0,9.0]`. Formatting preserves the call and its declaration. The generated Rust contains the multiplication. As in 1C, switching to `Gpu::new(0)?` selects Metal without changing the helper.

A helper can take several f32 values and call another helper declared later. For example, the following helper can replace the expression in the map with `scaled(x[i], x[i] + x[i])`.

```rust
fn scaled(x: f32, factor: f32) -> f32 {
    (square_value(x) + x) * factor
}
```

The [parser](../../../crates/laminar-core/src/lang/host/scalar.rs) accepts one to 64 f32 parameters, one f32 result and a single expression. Parameters, parentheses, addition, multiplication and scalar calls are available. Only the map can load a tensor element. Passing a tensor, a map index or a dimension as an f32 argument is an error. A helper cannot capture a value, open a device, call a host function, dispatch a kernel or serve as the entry.

The [resolver](../../../crates/laminar-core/src/lang/host/resolve.rs) checks every declaration and argument, including unused ones. It rejects cycles and binds parameters by position to keep caller and callee names separate. Call chains may contain up to 64 helper declarations. Each source expression permits 64 operators, calls and grouping pairs combined. Each expanded expression can contain up to 64 arithmetic operations. For instance, nesting six squares creates 63 multiplies. A seventh exceeds the limit.

### Review of scalar helpers

The [equivalence test](../../../crates/laminar-cli/tests/host_rust.rs) compares the scalar IR, generated Rust and Metal source to a handwritten multiply. The [live test](../../../crates/laminar-runtime/tests/host_metal.rs) also runs nested calls through all three paths. Inlining needs no extra dispatch or device buffer. It can repeat arithmetic when a parameter occurs more than once.

Keep [operator bounds](language.md#basic-operator-traits) at the proposal stage until a second scalar type has defined arithmetic across backends.

## 2B. Composition

Use `map` for one tensor and `zip` for two tensors of the same length. A named helper or an inline closure supplies the element calculation. Both use the existing scalar and BlockIR lowering. A callback has no independent dispatch and cannot escape the call.

| Source | Operation | Result with the inputs below |
| --- | --- | --- |
| [map.lam](../../../examples/host/map.lam) | `dev.map(&x, square_value)` | `[4.0,0.0,9.0]` |
| [zip.lam](../../../examples/host/zip.lam) | `dev.zip(&x, &y, \|a, b\| a * gain + b)` | `[12.0,14.0]` |
| [enhance.lam](../../../examples/host/enhance.lam) | CPU clamp followed by Metal SiLU | Two synchronous dispatches for nonempty input |

From the repository root, build once and run the examples.

```sh
cargo build -p laminar-cli
./target/debug/laminar host examples/host/map.lam --input '[-2,0,3]'
./target/debug/laminar host examples/host/zip.lam --input '{"x":[1,-3],"y":[10,20],"gain":2}'
./target/debug/laminar host examples/host/zip.lam --emit-rust
# The following commands open the default Metal device on macOS.
./target/debug/laminar host examples/host/enhance.lam --plan 257
./target/debug/laminar host examples/host/enhance.lam --input '{"x":[-30,-2,0,3,30],"gain":0.25}'
```

The CLI binds object fields by parameter name. A single array still works for an entry taking exactly one tensor and no scalars. Checking and formatting stay offline. `--plan` shows each selected executor, input slots by name, scalar captures, intermediate results and waits. The byte counts cover tensor staging and readback. Scalar parameters and the u32 length are separate.

### Reusing a compiled entry

Pass tensors and scalars in declaration order within each group. Changing values or lengths reuses the compiled stages.

```rust
use laminar_core::lang::host::HostProgram;
use laminar_runtime::host::HostExecutable;

fn evaluate(zip_source: &str) -> anyhow::Result<()> {
    let program = HostProgram::parse(zip_source, "main")?;
    let executable = HostExecutable::compile(&program)?;
    let inputs: [&[f32]; 2] = [&[1., -3.], &[10., 20.]];
    assert_eq!(executable.run_with(&inputs, &[2.])?, [12., 14.]);
    assert_eq!(executable.run_with(&inputs, &[0.5])?, [10.5, 18.5]);
    Ok(())
}
```

`HostProgram::stages()` exposes all dispatches. The existing `ir()`, `device()` and `kernel()` accessors describe the final dispatch. Both the interpreter and emitted Rust support `run_with` for CPU-only programs. Use `HostExecutable` for mixed placement. Any GPU stage prevents standalone Rust emission.

### Current rules

- Declare owned rank-one f32 tensors with one shared length symbol, followed by f32 scalar parameters. Every input length and launch is checked before the first dispatch. Empty work returns an empty vector. A length mismatch is an error even when one input is empty.
- Construct the devices at the start of the entry. Each declared device must be used. Bind each intermediate with `let clean = cpu.map(...)?;` and return the final call directly. An entry may call a helper taking a borrowed device, borrowed tensors and copied scalars. Such a helper returns one dispatch.
- A callback takes one or two f32 elements. Its expression can use finite literals, `+`, `*`, `clamp`, `silu` and pure scalar helpers. It can capture f32 parameters by value. Capturing a tensor, dimension or executor is an error. A name may occur repeatedly or pass through multiple helper parameters. The [resolver](../../../crates/laminar-core/src/lang/host/compose.rs) binds each distinct captured scalar once in first-use order before helper inlining.
- Each stage binds input buffers, a fresh output buffer, f32 captures and the u32 length. The [pipeline](../../../crates/laminar-core/src/lang/host/pipeline.rs) waits for each stage and releases intermediates after their last use. The [Metal adapter](../../../crates/laminar-runtime/src/host/metal.rs) stages each input from a host slice and reads each result back into a host vector, including between GPU stages. Use [explicit transfers](#4e-gpu-resident-tensors) to keep intermediate pointwise results on Metal. Fusion remains future work.

### Composition checks

The [compiler tests](../../../crates/laminar-core/tests/host_composition.rs) check that a named callback produces the same scalar IR and Rust as an explicit map. The [live tests](../../../crates/laminar-runtime/tests/host_composition.rs) vary captures on the same executable and exercise the [opening example](README.md). SiLU uses a tolerance because the exponential can round differently across devices. See also the [Metal floating-point limits](#floating-point-behavior).

## 2C. Host control

The host can choose a device, run a map zero or more times and use a tensor value in a decision. The [loop example](../../../examples/host/repeat.lam) takes a count at runtime.

```rust
fn main(x: f32[N], gain: f32, steps: u32) -> Result<f32[N]> {
    let cpu = Cpu::new()?;
    let mut y = x;
    for step in 0..steps {
        y = cpu.map(&y, |v| v * gain)?;
    }
    Ok(y)
}
```

```sh
# [8.0,-16.0] after three maps. Set steps to 0 to return [1.0,-2.0].
laminar host examples/host/repeat.lam --input '{"x":[1,-2],"gain":2,"steps":3}'
# [9.0] for [3]. A negative value returns unchanged.
laminar host examples/host/threshold.lam --input '[3]'
# [4.0,-6.0] on either selected device
laminar host examples/host/choose.lam --input '[2,-3]'
laminar host examples/host/choose.lam --plan 257
laminar host examples/host/repeat.lam --emit-rust
```

### Which code runs

- The [checker](../../../crates/laminar-core/src/lang/host/compose.rs) resolves every branch, including a loop body with a constant zero bound. Each block has its own bindings. Shadowing a visible name is an error. Both arms of a final `if` must produce a tensor result. A statement `if` has two statement blocks. Use `{}` for an empty arm.
- A range starts at zero and excludes its upper bound. Use a `u32` literal, a count parameter or an enclosing loop counter. `let mut y = x;` preserves the value of `x`. Only a successful synchronous call replaces `y`. `Ok(y)` returns its current value. Each invocation starts with fresh bindings.
- Compare a scalar, count, dimension, length or supported device property with a numeric literal. A tensor needs an explicit [scalar read](../../../examples/host/threshold.lam). `let a = read_one(&y)?;` requires exactly one element when reached. A callback can capture the resulting f32. The runtime still reads each Metal stage back in full.
- The [executor](../../../crates/laminar-core/src/lang/host/flow.rs) stops at the first error. A skipped branch or loop body performs no reads, discovery, construction or dispatch. An empty tensor skips the dispatch itself. A selected constructor can still fail, even with an empty input.
- The [device example](../../../examples/host/choose.lam) explicitly chooses CPU when discovery succeeds with no adapters. `Gpu::list()?` probes for the system default Metal device without opening a queue. `adapters[0].open()?` checks its identity again. A failed probe, invalid ordinal, changed adapter or failed dispatch propagates to the caller. The [runtime](../../../crates/laminar-runtime/src/host/flow.rs) caches queues by constructor site and identity, and compiled maps by dispatch site.
- `Cpu::info()?.parallelism` estimates available process parallelism. `cpu.threads()` reports the configured worker budget. `gpu.info().max_buffer_length` is the largest single buffer in bytes. The remaining [topology and device APIs](execution.md#inspect-before-opening) are proposals.

### Embedding and inspection

Declare tensors first, then f32 scalars, then `u32` counts. Pass each group in declaration order to `run_with_counts(&[&x], &[gain], &[steps])`. The CLI accepts named fields in any order. It rejects negative, fractional and overflowing counts. CPU-only entries can emit [standalone Rust](../../../crates/laminar-core/src/lang/host/rust_flow.rs) with the same control flow. Any GPU discovery or placement in the selected entry requires the runtime.

For a dynamic entry, `--plan N` checks portable geometry and shows the possible paths offline. The actual dispatch count and device limits depend on the path taken. Inspect `HostProgram::flow()` with `stages()` for these entries. An identity entry can have zero dispatch sites. The earlier straight-line plans still report the device and transfer sizes for each stage.

### Host control checks

The [control tests](../../../crates/laminar-core/tests/host_control.rs) simulate changing adapter lists and dispatch failures. The [live tests](../../../crates/laminar-runtime/tests/host_control.rs) cover the default Metal device and loop feedback. The [generated Rust tests](../../../crates/laminar-cli/tests/host_rust.rs) compare optimized CPU code with the interpreter.

## 2D. Read-only tensor views

This first tensor access checkpoint lets a synchronous kernel consume a contiguous window. The [example](../../../examples/host/window.lam) keeps the kernel unchanged.

```rust
kernel twice(x: f32[N]) -> f32[N] {
    map i in 0..N { x[i] + x[i] }
}

fn main(x: f32[N], start: u32, end: u32) -> Result<f32[_]> {
    let window = x.slice(start..end)?;
    let cpu = Cpu::new()?;
    cpu.run(twice, &window)
}
```

```sh
# [40.0,60.0]
laminar host examples/host/window.lam --input '{"x":[10,20,30,40],"start":1,"end":3}'
# [] without a dispatch
laminar host examples/host/window.lam --input '{"x":[10,20,30,40],"start":4,"end":4}'
laminar host examples/host/window.lam --plan 1024
laminar host examples/host/window.lam --emit-rust
```

### Shape and lifetime

- `N` in the entry stays bound to the input length. The kernel's own `N` is `window.len()`. In this example, the lengths are four and two. The entry returns an owned tensor of runtime length via `Result<f32[_]>`. Use `Result<f32[N]>` to require the original length.
- The [range check](../../../crates/laminar-core/src/lang/host/view.rs) runs when control reaches the slice. Both the interpreter and generated Rust use it. The interpreter stores an owner slot and absolute range. A nested slice checks its bounds relative to its immediate parent before adding the parent's offset.
- Views borrow storage until their block ends. The [checker](../../../crates/laminar-core/src/lang/host/compose.rs) rejects an escaping view, a write to a view and replacement of a borrowed owner. An overlapping pair of read-only windows is valid. See [tensor views](language.md#tensor-views) for endpoint and binding rules.
- `read_one`, `len()`, loop bounds and branches see the selected extent. A map uses that extent to compute its grid and buffer sizes. Before dispatch the executor checks equal input lengths, including unused helper arguments, and any required assignment or direct result length. A separate `Ok(y)` checks the result length at return.
- The offline plan reports the size of the entry input. Map lengths depend on the operands. A view itself copies no tensor data. The Metal runtime stages the selected elements and returns each map result to host memory.

### View checks

The [core tests](../../../crates/laminar-core/tests/host_views.rs) check pointer identity and count backend calls. They cover reversed and oversized ranges, relative bounds, empty windows and conflicting shapes. The [runtime tests](../../../crates/laminar-runtime/tests/host_views.rs) reuse CPU and Metal stages across different window offsets and lengths. The [generated Rust tests](../../../crates/laminar-cli/tests/host_rust.rs) compare values and errors across seven view programs.

## 2D. Multi-axis maps

The [matrix example](../../../examples/host/matrix.lam) doubles every element of a rectangular tensor. Its entry and kernel preserve the input shape.

```rust
kernel twice(x: f32[R, C]) -> f32[R, C] {
    map r in 0..R, c in 0..C { x[r, c] + x[r, c] }
}

fn main(x: f32[R, C]) -> Result<f32[R, C]> {
    let cpu = Cpu::new()?;
    cpu.run(twice, &x)
}
```

```sh
laminar host examples/host/matrix.lam --plan 2x3
laminar host examples/host/matrix.lam --input '{"x":{"shape":[2,3],"data":[1,2,3,4,5,6]}}'
laminar host examples/host/matrix_zip.lam --input '{"x":{"shape":[2,2],"data":[1,2,3,4]},"y":{"shape":[2,2],"data":[10,20,30,40]},"gain":2}'
laminar host examples/host/matrix.lam --emit-rust
```

The first run returns `{"shape":[2,3],"data":[2.0,4.0,6.0,8.0,10.0,12.0]}`. The [zip](../../../examples/host/matrix_zip.lam) computes `x * gain + y` at each coordinate. Its result has shape `[2,2]` and data `[12,24,36,48]`.

### Binding and lowering

- The CLI takes a shape and a flat row-major array per matrix. `[2, 3]` and `[3, 2]` describe different matrices. The same rule distinguishes `[0, 3]` from `[3, 0]` even though both have empty data.
- The [shape validator](../../../crates/laminar-core/src/lang/host/matrix.rs) checks each axis against u32, multiplies the extents with overflow checking and applies the existing byte and launch limits. Every tensor must match the ordered shape and contain exactly that many elements. An empty domain skips the dispatch. Host statements still execute.
- Each [map](../../../crates/laminar-core/src/lang/host/value.rs) declares its axes in signature order. The [expression checker](../../../crates/laminar-core/src/lang/host/scalar.rs) accepts only the current coordinate `x[r, c]`. Both the input and output use the same linear offset `r * C + c`. The flat CPU and Metal kernels can therefore use a single index without dividing by the width.
- In host control flow, `R` and `C` retain their individual values for comparisons and loop bounds. `x.len()` counts all elements. Scalar captures work in both `map` and `zip`. Matrix entries preserve both dimensions through helpers, branches and reassignment.
- The interpreter, runtime and generated Rust accept `run_matrices(&[MatrixRef { shape: [2, 3], data: &x }], &[], &[])`. The final arguments supply f32 scalars and u32 counts. The returned vector contains row-major data with the input shape. Use `plan_matrix([2, 3])` to check geometry without tensor storage.

### Review before multiple outputs

The [core tests](../../../crates/laminar-core/tests/host_matrix.rs) check rank mismatches, empty shapes and overflow before dispatch. The [runtime tests](../../../crates/laminar-runtime/tests/host_matrix.rs) reuse compiled stages across different rectangles. The [generated Rust tests](../../../crates/laminar-cli/tests/host_rust.rs) compare scalar captures, shape-dependent branches and loops with the interpreter.

This checkpoint covers equal-shape, rank-two pointwise maps. The [column bias proposal](programs.md#a-map-in-two-dimensions) needs an additional vector input and a different access rule. Matrix slicing, transposition and broadcasting remain outside this subset.

## 2D. Tuple outputs

[Split a vector by sign](../../../examples/host/split_sign.lam) with a single map. Both results are independently owned. The caller can return them together, reorder them or use either in a later dispatch.

```rust
kernel split_sign(x: f32[N]) -> (f32[N], f32[N]) {
    map i in 0..N {
        let v = x[i];
        (max(v, 0.0), max(-v, 0.0))
    }
}

fn main(x: f32[N]) -> Result<(f32[N], f32[N])> {
    let cpu = Cpu::new()?;
    let (positive, negative) = cpu.run(split_sign, &x)?;
    Ok((positive, negative))
}
```

```sh
laminar host examples/host/split_sign.lam --input '[-2,0,3]'
```

The result is `[[0.0,0.0,3.0],[2.0,0.0,0.0]]`. A map over a matrix preserves both axes in each result. A map over a vector view uses the view length. Named kernels accept one tensor followed by f32 scalars passed by value. Local `let` bindings share scalar expressions within a kernel.

The checker matches one or two fields against the declared result, including shape and order. A pair requires two distinct bindings. An owned tensor cannot appear twice in the same return. The runtime validates the complete set of output lengths before publishing any field.

For tuple entries use `run_outputs` or `run_matrix_outputs` in the interpreter and runtime. The single-result APIs reject tuple entries. Standalone Rust returns a pair of vectors. JSON wraps fields in an array in return order. A matrix field retains its `shape` and `data`.

## 2D. Row reductions

[Normalize a matrix](../../../examples/host/normalize.lam) and retain the inverse root mean square of each row. To return only one number per row, see [row sums](../../../examples/host/row_sums.lam).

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

```sh
laminar host examples/host/normalize.lam --plan 2x3
laminar host examples/host/normalize.lam --input '{"x":{"shape":[2,2],"data":[1,1,1,1]},"eps":3}'
laminar host examples/host/row_sums.lam --input '{"x":{"shape":[2,3],"data":[1,2,3,4,5,6]}}'
```

The plan for two rows and three columns has two workgroups. The matrix needs 24 output bytes and the row vector needs eight. The normalization run returns `[{"shape":[2,2],"data":[0.5,0.5,0.5,0.5]},[0.5,0.5]]`. The sum run returns `[6.0,15.0]`.

- Each workgroup has 256 lanes. Only its leader stores the row result. A row expression may use a reduced sum. The checker rejects column-dependent values, including dependencies through locals.
- An executed `reduce_rows` requires at least one column. Zero rows with positive width return empty fields without dispatch. The additive scalar in the example's `rsqrt` must be finite and positive. Validation runs when the call is reached.
- A row vector can feed a vector kernel or callback. It cannot be zipped directly with a matrix. This restriction also applies when the matrix has one column.
- [Runtime tests](../../../crates/laminar-runtime/tests/host_results.rs) compare CPU and Metal normalization against an independent f64 reference. Floating-point reduction order can affect the last bits. [Generated Rust tests](../../../crates/laminar-cli/tests/host_rust.rs) cover widths above one workgroup.

## 3A. Checked buffer calls

[Call a buffer kernel](../../../examples/host/rectify_into.lam) from a host entry using an explicit output. This synchronous call returns unit on success.

```rust
kernel rectify_into(
    act x: f32,
    out y: f32,
    param n: u32,
) {
    map i in 0..n {
        y[i] = max(x[i], 0.0);
    }
}

fn main(x: f32[N]) -> Result<f32[N]> {
    let cpu = Cpu::new()?;
    let mut y = zeros::<f32>(N)?;
    cpu.run(rectify_into, &x, &mut y, u32::try_from(N)?)?;
    Ok(y)
}
```

```sh
laminar host examples/host/rectify_into.lam --input '[-2,0,3]'
```

The result is `[0.0,0.0,3.0]`. The [adapter](../../../crates/laminar-core/src/lang/host/legacy.rs) checks the legacy declaration and scalar IR. It accepts one contiguous f32 input, one f32 output and one u32 extent in that order. The map must cover the entire vector. Every iteration stores once at its own index. Reads may access only the corresponding input element. The store is limited to 64 tokens. Expressions whose grouping would change during legacy formatting are rejected.

The caller must supply a distinct mutable owner with no live views. Both buffer lengths and the explicit extent must equal the entry length, including for empty inputs. The runtime stages a fresh result and replaces the destination after success. Physical allocation reuse is optional. [Host checks](../../../crates/laminar-core/tests/host_results.rs) and [runtime tests](../../../crates/laminar-runtime/tests/host_buffer.rs) exercise aliasing, incorrect extents and recovery.

## 3B. Whole-buffer state updates

[Add a bias repeatedly](../../../examples/host/add_bias_inplace.lam) to a mutable vector. Each call sees the previous successful result. Change only the constructor to `Gpu::new(0)?` to run the same kernel on Metal.

```rust
kernel add_bias_inplace(
    state x: f32,
    param bias: f32,
    param n: u32,
) {
    map i in 0..n {
        x[i] = x[i] + bias;
    }
}

fn main(x: f32[N], bias: f32, steps: u32) -> Result<f32[N]> {
    let cpu = Cpu::new()?;
    let mut y = x;
    for step in 0..steps {
        cpu.run(add_bias_inplace, &mut y, bias, u32::try_from(N)?)?;
    }
    Ok(y)
}
```

```sh
laminar host examples/host/add_bias_inplace.lam --plan 257
laminar host examples/host/add_bias_inplace.lam --input '{"x":[-1,0,2],"bias":0.5,"steps":3}'
laminar host examples/host/add_bias_inplace.lam --emit-rust
```

The run returns `[0.5,1.5,3.5]`. Zero iterations preserve the initial value. The current `let mut y = x` gives `y` its own logical value. The embedding's input slice remains unchanged.

- A declaration takes a single `state` vector, zero or more f32 parameters and a final u32 extent. A call borrows the mutable owner exclusively and passes named f32 bindings by value in declaration order. The checked extent and state length must equal the entry length. Empty calls validate the arguments and skip device work.
- The body reads the current element and stores its replacement exactly once. The checker rejects shared or immutable destinations, live views of the owner, neighbor accesses, partial coverage and mismatched arguments. A write-only kernel uses the [output form](#3a-checked-buffer-calls).
- The runtime reads the old version and writes a fresh buffer. After success it replaces the local binding. A failed dispatch or an incomplete result stops the loop before any further read. No partially updated tensor escapes. The name `inplace` refers to the source-level update. Reusing physical storage remains a future optimization.
- [Core tests](../../../crates/laminar-core/tests/host_state.rs) inject a failure on the second iteration. [Runtime tests](../../../crates/laminar-runtime/tests/host_state.rs) check repeated rounding, scalar order and reuse after invalid extents. The [generated Rust tests](../../../crates/laminar-cli/tests/host_rust.rs) compare with the interpreter.

## 3C. Shared inputs and mutable state

[Accumulate two inputs](../../../examples/host/accumulate.lam) into one mutable vector. Each iteration adds `x[i] * gain + y[i]` to the previous value of `acc[i]`.

```rust
kernel accumulate(
    act x: f32,
    act y: f32,
    state acc: f32,
    param gain: f32,
    param n: u32,
) {
    map i in 0..n {
        acc[i] = acc[i] + x[i] * gain + y[i];
    }
}

fn main(x: f32[N], y: f32[N], initial: f32[N], gain: f32, steps: u32) -> Result<f32[N]> {
    let cpu = Cpu::new()?;
    let mut acc = initial;
    for step in 0..steps {
        cpu.run(accumulate, &x, &y, &mut acc, gain, u32::try_from(N)?)?;
    }
    Ok(acc)
}
```

```sh
laminar host examples/host/accumulate.lam --plan 257
laminar host examples/host/accumulate.lam --input '{"steps":2,"initial":[10,20],"gain":2,"y":[3,4],"x":[1,-2]}'
```

The plan shows `buffers=[read x, read y, read/write acc]`. The run returns `[20.0,20.0]`. The second element stays at 20 because its two contributions cancel.

- Place one `state` anywhere among the `act` buffers. Follow the buffers with named f32 arguments and the u32 extent. Pass buffers in declaration order with `&mut` on the state. The [write-only form](#3a-checked-buffer-calls) still takes one `act` and one `out`.
- Shared arguments can overlap. For example, `cpu.run(accumulate, &x, &x, &mut acc, gain, N)?;` is valid. Using `&acc` for either input conflicts with `&mut acc`. A live view of `acc` also blocks the update, even through another view or when omitted from the call.
- Every buffer must span the entry length. A full-length view of a shared input works. A short view fails before dispatch, even when the body ignores it. The kernel reads only the current element and must write that element once. The runtime publishes the new state only after a successful full-length result.
- The Metal backend has 31 buffer slots. A state update reserves one for the previous value, one for the result and one for packed scalars. This leaves 28 shared inputs. Repeated arguments consume separate slots.

[Access tests](../../../crates/laminar-core/tests/host_access.rs) cover nested views, incomplete results and conflicts beyond the first 32 arguments. [Device tests](../../../crates/laminar-runtime/tests/host_access.rs) cover repeated updates, argument order and Metal binding limits. [Generated Rust tests](../../../crates/laminar-cli/tests/host_rust.rs) exercise the same borrowing rules.

## 3D. Checked block grids

[Block ReLU](../../../examples/host/block_relu.lam) gives each lane one input element. Declare the grid in the kernel so every caller uses the same coverage rule. The host supplies `n` through the existing buffer call.

```rust
kernel block_relu(
    act x: f32,
    out y: f32,
    param n: u32,
) {
    grid (ceil_div(n, 128), 1, 1);
    block {
        let i: u32 = bid_x() * bdim_x() + tid_x();
        lane_if (i < n) {
            y[i] = max(x[i], 0.0);
        }
    }
    schedule {
        threads: 128;
    }
}

fn main(x: f32[N]) -> Result<f32[N]> {
    let cpu = Cpu::new()?;
    let mut y = zeros::<f32>(N)?;
    cpu.run(block_relu, &x, &mut y, u32::try_from(N)?)?;
    Ok(y)
}
```

```sh
laminar host examples/host/block_relu.lam --plan 257
laminar host examples/host/block_relu.lam --input '[-3.0,1,4]'
laminar host examples/host/block_relu.lam --emit-rust
```

The plan shows `grid=[3, 1, 1] block=[128, 1, 1]`. Only the first lane of the third block writes a value. The run returns `[0.0,1.0,4.0]`. Use `Gpu::new(0)?` in place of `Cpu::new()?` to launch the same block on Metal.

### What the checker proves

1. The [grid checker](../../../crates/laminar-core/src/lang/host/guarded_block.rs) requires `grid (ceil_div(n, T), 1, 1);` with the same literal `T` in `schedule { threads: T; }`. The width must be between 1 and 1024. The selected backend can impose a lower limit. The final u32 parameter names the extent.
2. A u32 lane index must be `bid_x() * bdim_x() + tid_x()`. The guard `lane_if (i < n)` protects a single global f32 store to the current index. Every global load must use that index. Together these rules assign each element exactly one writer. Names may vary.
3. The [output](#3a-checked-buffer-calls) and [state](#3c-shared-inputs-and-mutable-state) forms keep their argument, ownership and full-length checks. A state block reads its current value and writes a separate result. The body supports finite f32 literals, `+`, `*`, `/`, unary minus, `max`, `rsqrt` and `silu`.
4. The [planner](../../../crates/laminar-core/src/lang/host/launch.rs) checks byte counts and the largest lane index, including lanes that fail the guard. It rejects an index that would wrap to zero. Empty calls check arguments and skip dispatch.

Keel, the interpreter and Metal run the checked block body. Standalone Rust evaluates the equivalent expression for each active element. `HostIr::plan_for(len)` plans one stage. The vector executable's `plan(len)` reports the first dispatch site. Each reached site uses its own geometry. A 256-thread map followed by the example block needs two groups and three groups respectively for 257 elements.

[Core tests](../../../crates/laminar-core/tests/host_block.rs) cover incorrect grids, guards, loads, stores and overflow. [Device tests](../../../crates/laminar-runtime/tests/host_block.rs) mix maps and blocks and repeat state updates. [Generated Rust tests](../../../crates/laminar-cli/tests/host_rust.rs) compare plans and values with the interpreter.

## 3E. Matrix blocks and fixed local arrays

[Tiled ReLU](../../../examples/host/tile_relu.lam) runs one lane per matrix element. This example uses a two-element local array to show how a lane can save and reuse intermediate values. A direct `max` expression also works.

```rust
kernel tile_relu(
    act x: f32,
    out y: f32,
    param rows: u32,
    param cols: u32,
) {
    grid (ceil_div(cols, 16), ceil_div(rows, 8), 1);
    block {
        local scratch: [f32; 2];
        let col: u32 = bid_x() * bdim_x() + tid_x();
        let row: u32 = bid_y() * 8u + tid_y();
        lane_if (row < rows && col < cols) {
            let i: u32 = row * cols + col;
            scratch[0u] = x[i];
            scratch[1u] = max(scratch[0u], 0.0);
            y[i] = scratch[1u];
        }
    }
    schedule {
        threads: [16, 8, 1];
    }
}

fn main(x: f32[R, C]) -> Result<f32[R, C]> {
    let cpu = Cpu::new()?;
    let mut y = zeros::<f32>(R, C)?;
    cpu.run(tile_relu, &x, &mut y, R, C)?;
    Ok(y)
}
```

```sh
laminar host examples/host/tile_relu.lam --plan 9x33
laminar host examples/host/tile_relu.lam --input '{"x":{"shape":[2,3],"data":[-2,1,3,4,-1,6]}}'
laminar host examples/host/tile_relu.lam --emit-rust
```

The plan shows `grid=[3, 2, 1] block=[16, 8, 1]`. A 9-row, 33-column matrix needs three tiles across and two down. Only one lane in the bottom-right tile writes a value. The second command returns `{"shape":[2,3],"data":[0.0,1.0,3.0,4.0,0.0,6.0]}`.

### Matrix coverage

- Tensor shapes, `zeros::<f32>(R, C)?` and the final two u32 arguments use **row, column** order. The grid and thread dimensions use **x, y, z** order. X advances across columns and Y advances down rows. The checker rejects swapped dimension symbols. Runtime counts must match each axis when the call is reached, even if their product is correct.
- Declare `grid (ceil_div(cols, X), ceil_div(rows, Y), 1);` and `schedule { threads: [X, Y, 1]; }` with positive literal widths and heights. The thread product cannot exceed 1024 or the target's limit. The Y index multiplies `bid_y()` by the scheduled height as a u32 literal. The guard checks both coordinates before computing `row * cols + col`.
- [Planning](../../../crates/laminar-core/src/lang/host/matrix.rs) checks both padded axes, the element count and the byte size. An empty axis skips execution. `plan_matrix([rows, cols])` reports the first dispatch site. `HostIr::plan_matrix_for` plans an individual block. Maps, blocks and state updates can run in sequence.

### Lane-local storage

One optional `local scratch: [f32; K];` declaration precedes the lane indices in a vector or matrix block. The array has 1 through 64 slots and lives for a single lane invocation. Use constant u32 indices. Initialize a slot before reading it. Assignments occur inside the guard before the single final global store. A lane cannot read a value from another lane or an earlier dispatch.

The [local checker](../../../crates/laminar-core/src/lang/host/guarded_locals.rs) gives every write a fresh scalar binding. Reusing a slot leaves earlier computed values intact. A state update must depend on the old state after any overwrites. The compiler can eliminate the array itself. No device allocation or synchronization is required for the local array.

[Core coverage tests](../../../crates/laminar-core/tests/host_tile.rs) exercise invalid guards, shape mismatches and overflow. [Storage tests](../../../crates/laminar-core/tests/host_local.rs) check initialization and reuse. [Runtime tests](../../../crates/laminar-runtime/tests/host_tile.rs) exercise Keel and Metal on empty and partial tiles and repeated updates. [Standalone Rust](../../../crates/laminar-cli/tests/host_rust.rs) checks the same shapes and evaluates the same expressions.

## 3F. Shared tiles and transpose

[Tiled transpose](../../../examples/host/transpose.lam) reads a row-major matrix into a shared tile. After the barrier each lane reads the value written by the lane with reversed coordinates. This gives contiguous output rows even when the input has more columns than rows.

```rust
kernel transpose(
    act x: f32,
    out y: f32,
    param rows: u32,
    param cols: u32,
) {
    grid (ceil_div(cols, 16), ceil_div(rows, 16), 1);
    block {
        shared tile: [f32; 256];

        let tx: u32 = tid_x();
        let ty: u32 = tid_y();
        let col: u32 = bid_x() * 16u + tx;
        let row: u32 = bid_y() * 16u + ty;
        lane_if (row < rows && col < cols) {
            tile[ty * 16u + tx] = x[row * cols + col];
        }
        sync(cta, shared);
        let out_col: u32 = bid_y() * 16u + tx;
        let out_row: u32 = bid_x() * 16u + ty;
        lane_if (out_row < cols && out_col < rows) {
            y[out_row * rows + out_col] = tile[tx * 16u + ty];
        }
    }
    schedule {
        threads: [16, 16, 1];
    }
}

fn main(x: f32[R, C]) -> Result<f32[C, R]> {
    let cpu = Cpu::new()?;
    let mut y = zeros::<f32>(C, R)?;
    cpu.run(transpose, &x, &mut y, R, C)?;
    Ok(y)
}
```

```sh
laminar host examples/host/transpose.lam --plan 17x33
laminar host examples/host/transpose.lam --input '{"x":{"shape":[2,3],"data":[1,2,3,4,5,6]}}'
```

The plan for 17 rows and 33 columns has a `3 × 2` grid of `16 × 16` workgroups. Each workgroup uses 1024 bytes of shared memory. The second command returns `{"shape":[3,2],"data":[1.0,4.0,2.0,5.0,3.0,6.0]}`. Use `Gpu::new(0)?` for Metal.

### What the checker proves

- The [checker](../../../crates/laminar-core/src/lang/host/guarded_shared.rs) checks the relationship between the store and the load. Transpose uses a square tile with 1 through 32 lanes per side, subject to device limits. Both grid divisors must match the side length. The shared array can include padding if the two accesses agree on its layout.
- The consumer at `(tx, ty)` reads from the producer at `(ty, tx)`. Substituting those coordinates into the producer's bounds gives exactly the consumer's bounds. Each active read therefore has one initialized slot even at a partial edge. Every lane reaches the unconditional `sync(cta, shared)`. A warp barrier is insufficient.
- [Shape checking](../../../crates/laminar-core/tests/host_transpose_shapes.rs) distinguishes `f32[C, R]` from `f32[R, C]` even when the runtime extents coincide. Pass the input extents to `run` and allocate a separate output in reversed order. Copies, callback maps, same-shape zips and tuple results preserve axis order. Named kernels and borrowed helpers currently require input matrices in entry order.
- [Interpreter tests](../../../crates/laminar-core/tests/host_transpose.rs) cover the bounds and synchronization rules. [Device tests](../../../crates/laminar-runtime/tests/host_transpose.rs) check Keel and Metal against the same row-major reference. An empty axis skips the launch and the result still swaps dimensions.

## 3G. Tiled matrix multiplication

The [matrix product](../../../examples/host/matmul.lam) multiplies an `M × K` matrix by a `K × N` matrix. Each workgroup computes one output tile. Each lane owns one accumulator across all the tiles along K.

```rust
kernel matmul(
    act a: f32,
    act b: f32,
    out c: f32,
    param rows: u32,
    param cols: u32,
    param inner: u32,
) {
    grid (ceil_div(cols, 16), ceil_div(rows, 16), 1);
    block {
        shared lhs: [f32; 256];
        shared rhs: [f32; 256];

        let tx: u32 = tid_x();
        let ty: u32 = tid_y();
        let col: u32 = bid_x() * 16u + tx;
        let row: u32 = bid_y() * 16u + ty;
        let acc: f32 = 0.0;
        for_uniform t in 0u..inner / 16u + select(inner % 16u != 0u, 1u, 0u) {
            let ka: u32 = t * 16u + tx;
            let kb: u32 = t * 16u + ty;
            lane_if (row < rows && ka < inner) {
                lhs[ty * 16u + tx] = a[row * inner + ka];
            } else {
                lhs[ty * 16u + tx] = 0.0;
            }
            lane_if (kb < inner && col < cols) {
                rhs[ty * 16u + tx] = b[kb * cols + col];
            } else {
                rhs[ty * 16u + tx] = 0.0;
            }
            sync(cta, shared);
            lane_for p in 0u..16u {
                acc = acc + lhs[ty * 16u + p] * rhs[p * 16u + tx];
            }
            sync(cta, shared);
        }
        lane_if (row < rows && col < cols) {
            c[row * cols + col] = acc;
        }
    }
    schedule {
        threads: [16, 16, 1];
    }
}

fn main(a: f32[M, K], b: f32[K, N]) -> Result<f32[M, N]> {
    let cpu = Cpu::new()?;
    let mut c = zeros::<f32>(M, N)?;
    cpu.run(matmul, &a, &b, &mut c, M, N, K)?;
    Ok(c)
}
```

```sh
laminar host examples/host/matmul.lam --plan 17x33x35
laminar host examples/host/matmul.lam --input '{"a":{"shape":[2,3],"data":[1,2,3,4,5,6]},"b":{"shape":[3,1],"data":[1,2,3]}}'
```

The plan takes `M × N × K` in the same order as the call. This example uses a `3 × 2` grid and three iterations along K. Each workgroup uses 2048 bytes of shared storage. The second command returns `{"shape":[2,1],"data":[14.0,32.0]}`. Replace `Cpu::new()?` with `Gpu::new(0)?` to run the same block on Metal.

### Cooperative loads and tile reuse

1. Every lane fills one slot of each shared array. For an out-of-bounds coordinate the lane contributes zero. The [checker](../../../crates/laminar-core/src/lang/host/guarded_shared.rs) lowers each conditional load to a private value and one unconditional shared store.
2. The first `sync(cta, shared)` makes both arrays visible to the workgroup. The lane loop reads one row of the left tile and one column of the right tile in increasing K order.
3. The second barrier keeps the next iteration from overwriting either array while a lane still reads it. All lanes participate in both barriers. Only lanes within M and N write the final output.

### Shape and execution rules

Use two contiguous f32 matrices and three distinct dimension symbols. The [shape checker](../../../crates/laminar-core/tests/host_matmul_shapes.rs) tracks the two operand shapes and the product independently. Map callbacks can transform an operand before multiplication. Zip callbacks require matching shapes. The product can feed another map, a transpose or a row reduction.

Use `plan_matmul([m, n, k])` to plan the first product in an entry. Use `HostIr::plan_matmul_for` for a specific product stage. The [planner](../../../crates/laminar-core/src/lang/host/matmul.rs) checks all three element counts, byte limits and padded coordinates. A zero K gives an `M × N` matrix of zeros. A zero M or N gives an empty matrix. Both cases skip the product launch.

[Block tests](../../../crates/laminar-core/tests/host_matmul_block.rs) cover missing barriers, incorrect strides and incomplete initialization. [Launch tests](../../../crates/laminar-core/tests/host_matmul_launch.rs) check input lengths and arithmetic limits. [Runtime tests](../../../crates/laminar-runtime/tests/host_matmul.rs) compare Keel and Metal with a separate f64 dot product. [Generated Rust](../../../crates/laminar-cli/tests/host_rust.rs) computes each output element in ascending K order.

## 3H. Checked shared blocks

You can change the layout, arithmetic and number of shared-memory phases in a `block`. The compiler checks where each active lane gets its value. This lets a new kernel use the same checks as transpose and matrix multiplication.

### Reuse storage in a fixed loop

[Tile mix](../../../examples/host/tile_mix.lam) starts with `stage = x`. Each pass computes `stage = stage * stage + x`. A lane with swapped coordinates squares the value, then the original lane adds the input. The first array has nine slots per row for eight lanes. The second has eight.

```rust
kernel tile_mix(
    act x: f32,
    out y: f32,
    param rows: u32,
    param cols: u32,
) {
    grid (ceil_div(cols, 8), ceil_div(rows, 8), 1);
    block {
        shared stage: [f32; 72];
        shared squares: [f32; 64];

        let ty: u32 = tid_y();
        let tx: u32 = tid_x();
        let row: u32 = ty + 8u * bid_y();
        let col: u32 = tx + 8u * bid_x();
        let slot: u32 = tx + ty * 9u;
        lane_if (col < cols && row < rows) {
            stage[slot] = x[row * cols + col];
        }
        sync(cta, shared);
        let other_row: u32 = bid_x() * 8u + ty;
        let other_col: u32 = bid_y() * 8u + tx;
        let reverse: u32 = tx * 9u + ty;
        for_uniform pass in 0u..2u {
            lane_if (other_row < cols && other_col < rows) {
                squares[ty * 8u + tx] = stage[reverse] * stage[reverse];
            }
            sync(cta, shared);
            lane_if (row < rows && col < cols) {
                stage[slot] = squares[tx * 8u + ty] + x[row * cols + col];
            }
            sync(cta, shared);
        }
        lane_if (row < rows && col < cols) {
            y[row * cols + col] = stage[slot];
        }
    }
    schedule {
        threads: [8, 8, 1];
    }
}

fn main(x: f32[R, C]) -> Result<f32[R, C]> {
    let cpu = Cpu::new()?;
    let mut y = zeros::<f32>(R, C)?;
    cpu.run(tile_mix, &x, &mut y, R, C)?;
    Ok(y)
}
```

```sh
laminar host examples/host/tile_mix.lam --plan 9x17
laminar host examples/host/tile_mix.lam --input '{"x":{"shape":[2,3],"data":[1,2,3,4,5,6]}}'
```

The plan uses 544 bytes of shared memory per workgroup. Each workgroup reaches five barriers, one after the initial load and two per pass. The result is `{"shape":[2,3],"data":[5.0,38.0,147.0,404.0,905.0,1770.0]}`. For example, the input `2` becomes `6` on the first pass and `38` on the second.

### Change the reduction

[Squared distance](../../../examples/host/squared_distance.lam) sums squared differences between each row of `a` and each column of `b`. The left tile uses a padded column-major layout. The right tile uses a dense row-major layout. Each lane reads the same logical pair of operands as the matrix product.

```rust
kernel squared_distance(
    act a: f32,
    act b: f32,
    out c: f32,
    param rows: u32,
    param cols: u32,
    param inner: u32,
) {
    grid (ceil_div(cols, 16), ceil_div(rows, 16), 1);
    block {
        shared lhs: [f32; 272];
        shared rhs: [f32; 256];

        let tx: u32 = tid_x();
        let ty: u32 = tid_y();
        let col: u32 = bid_x() * 16u + tx;
        let row: u32 = bid_y() * 16u + ty;
        let acc: f32 = 0.0;
        for_uniform t in 0u..inner / 16u + select(inner % 16u != 0u, 1u, 0u) {
            let ka: u32 = t * 16u + tx;
            let kb: u32 = t * 16u + ty;
            lane_if (row < rows && ka < inner) {
                lhs[tx * 17u + ty] = a[row * inner + ka];
            } else {
                lhs[tx * 17u + ty] = 0.0;
            }
            lane_if (kb < inner && col < cols) {
                rhs[ty * 16u + tx] = b[kb * cols + col];
            } else {
                rhs[ty * 16u + tx] = 0.0;
            }
            sync(cta, shared);
            lane_for p in 0u..16u {
                acc = acc + (lhs[p * 17u + ty] - rhs[p * 16u + tx]) * (lhs[p * 17u + ty] - rhs[p * 16u + tx]);
            }
            sync(cta, shared);
        }
        lane_if (row < rows && col < cols) {
            c[row * cols + col] = acc;
        }
    }
    schedule {
        threads: [16, 16, 1];
    }
}

fn main(a: f32[M, K], b: f32[K, N]) -> Result<f32[M, N]> {
    let cpu = Cpu::new()?;
    let mut c = zeros::<f32>(M, N)?;
    cpu.run(squared_distance, &a, &b, &mut c, M, N, K)?;
    Ok(c)
}
```

```sh
laminar host examples/host/squared_distance.lam --plan 17x9x19
laminar host examples/host/squared_distance.lam --input '{"a":{"shape":[2,3],"data":[1,2,3,4,5,6]},"b":{"shape":[3,2],"data":[1,3,2,2,3,1]}}'
```

The plan uses 2112 bytes of shared memory and two barriers per K tile. The result is `{"shape":[2,2],"data":[0.0,8.0,27.0,35.0]}`. The first row of `a` matches the first column of `b`, so their distance is zero.

### What passes the checks

- Use separate input and output matrices. Declare up to 16 KiB of shared `f32` arrays in total. Each guarded statement writes one value. Finish with one guarded row-major output store.
- Form `u32` coordinates with aliases, addition and multiplication by constants. The [index checker](../../../crates/laminar-core/src/lang/host/shared_affine.rs) verifies that all lanes write distinct slots inside the allocation. It substitutes the producer coordinates into the slot expression for each read. For example, swapping `tx` and `ty` in `tx + ty * 9u` yields `ty + tx * 9u`. The guards must cover the corresponding input and output coordinates even on a partial tile.
- Use an unconditional `sync(cta, shared)` between writing and reading an array, and again before reusing it. A fixed `for_uniform` loop starts at zero, runs one through eight times and ends with a barrier. The checker expands the loop and tracks initialized slots across iterations.
- A reduction over K uses square tiles, a zero accumulator, explicit zero fills for inactive lanes and a bounded `lane_for` that adds one expression using both operands. The uniform outer loop covers K once. The term and final expression can combine values with `+`, `-`, `*` and `max`. Only zero is allowed as a literal in those two expressions so padding and empty sums stay zero.

The [checker tests](../../../crates/laminar-core/tests/host_shared.rs) include missing barriers, wrong strides, overlapping writes and reads without a matching producer. Indirect indexing, arbitrary permutations, nested fixed loops and in-place shared updates remain outside this subset.

## 3I. Named graph calls

Use `device.run` to execute a named graph on one executor. The [residual example](../../../examples/host/residual_graph.lam) computes `x + max(x, 0) * gain` for each matrix element. It combines a user-defined kernel with two graph operators. The input `x` feeds both the first operation and the final addition.

```rust
type Matrix<R, C> = Tensor<[R, C], f32>;

kernel relu(x: f32[R, C]) -> f32[R, C] {
    map r in 0..R, c in 0..C { max(x[r, c], 0.0) }
}

graph residual<R: dim, C: dim>(
    x: Matrix<R, C>,
    gain: Matrix<R, C>,
) -> Matrix<R, C> {
    let positive = relu(x);
    let scaled = positive * gain;
    let result = x + scaled;
    return result;
}

fn main(x: f32[R, C], gain: f32[R, C]) -> Result<f32[R, C]> {
    let cpu = Cpu::new()?;
    cpu.run(residual, &x, &gain)
}
```

```sh
laminar host examples/host/residual_graph.lam --plan 2x3
laminar host examples/host/residual_graph.lam --input '{"x":{"shape":[2,3],"data":[-2,1,0,2,-3,4]},"gain":{"shape":[2,3],"data":[0,2,4,-1,1,3]}}'
```

The result is `{"shape":[2,3],"data":[-2.0,3.0,0.0,0.0,-3.0,16.0]}`. The plan shows the three stages `relu`, `mul` and `add`. Each stage identifies its graph. Change `Cpu::new()?` to `Gpu::new(0)?` for Metal. The CPU version also supports `--emit-rust`.

### Operator coverage

| Graph operation | Element result |
| --- | --- |
| `add(x, y)` or `x + y` | `x + y` |
| `mul(x, y)` or `x * y` | `x * y` |
| `silu_mul(x, y)` | `silu(x) * y` |
| `my_map(x)` | One output from a named pointwise value kernel of the same rank, with no scalar parameters |

Declare explicit symbolic dimensions and use a single shape for every tensor. The host binds these dimensions from the input vectors or matrices. All arguments are read-only `f32` activations. The checker compares axes in order, even if two dimension defaults happen to match. Slices must have equal lengths before the first graph operation runs. This applies even to unused arguments.

Use one to 64 single-result operations and return the final binding. Graph-local names stay private to each call. Bindings can feed multiple later operations. A host loop can call the graph repeatedly. An assignment replaces its destination only after the last operation succeeds.

The [adapter](../../../crates/laminar-core/src/lang/host/graph.rs) uses the existing graph parser and [type checker](../../../crates/laminar-core/src/lang/typecheck.rs). It checks every graph, including uncalled declarations. Unknown operators, operator attributes, weights, mutable state, shape changes and extra results fail before execution. Put buffer kernels and reductions in surrounding host code. Graph fusion, asynchronous scheduling and model-specific memory planning remain separate work.

See the [graph checks](../../../crates/laminar-core/tests/host_graph.rs), [device tests](../../../crates/laminar-runtime/tests/host_composition.rs) and [standalone Rust tests](../../../crates/laminar-cli/tests/host_rust.rs).

## 4A. CPU partitioning and discovery

A `Cpu` owns a worker budget. Use `Cpu::new()?` for the default, which takes the smaller of process parallelism and 16. Use `Cpu::with_threads(1)?` for serial execution. A positive `u32` argument requests a maximum. Each dispatch can use fewer workers.

The [partition example](../../../examples/host/partition.lam) splits one executor for two maps and recombines it for the final zip. With five workers and a cut at two, the three calls have budgets of two, three and five.

```rust
fn main(x: f32[N], workers: u32, cut: u32) -> Result<f32[N]> {
    let cpu = Cpu::with_threads(workers)?;
    let (left, right) = cpu.split_at(cut)?;
    let a = left.map(&x, |v| v * v)?;
    let b = right.map(&x, |v| v + v)?;
    let all = Cpu::combine(left, right)?;
    all.zip(&a, &b, |u, v| u + v)
}
```

```sh
laminar host --cpu-info
laminar host examples/host/partition.lam --plan 32771
laminar host examples/host/partition.lam --input '{"x":[-2,0,3],"workers":5,"cut":2}'
```

The last command returns `[0.0,0.0,15.0]`. Each element is `x * x + 2 * x`. The calls run in order. The small sample uses one worker per call.

### Ownership and scheduling

- `cpu.split_at(k)?` consumes `cpu`. The children have `k` and `cpu.threads() - k` slots, using the parent count before the split. Both must be positive. Children can split again.
- `Cpu::combine(left, right)?` consumes both unpinned executors and adds their budgets with checked arithmetic. Independently constructed executors can combine. Reusing either name or passing one name twice is a compile error.
- The compiler tracks moves across branches. A loop can partition owners created within that iteration. Moving an outer owner would leave it unavailable on a later iteration and is rejected.
- Zero workers, an invalid split or addition overflow returns an error when execution reaches the call, even for an empty tensor. A later invocation starts with fresh owners.
- Each single-output pointwise map or zip can use scoped workers. The [scheduler](../../../crates/laminar-core/src/lang/host/workers.rs) chooses at most one worker per 4096 elements, rounding up, subject to process parallelism and the executor budget. The calling thread counts as one worker. Each synchronous call waits for all its workers. Row reductions, multi-output operations and tiled block dispatches currently use one worker in the runtime.

### Reading topology

`laminar host --cpu-info` prints JSON without a source file. `parallelism` estimates process capacity. `physical_cores` and `logical_cpus` are system-wide observations when available. Missing counts are `null`. On macOS, `classes` preserves every reported performance level, label and count. Smaller ranks indicate faster levels. Linux reads CPU records from `/proc/cpuinfo` and counts distinct package and core pairs when every record supplies both IDs.

In a host condition, use `cpu.threads() == 4`, `Cpu::info()?.parallelism > 1`, `Cpu::info()?.classes.len() > 0` or `Cpu::info()?.classes.class("Super").len() > 0`. The last expression counts matching class records. Rust embedders can use `Cpu::info()?.class("Super")` and `Cpu::info()?.fastest()?` to inspect [class summaries](../../../crates/laminar-core/src/lang/host/topology.rs).

The conditions `if Cpu::info()?.supports_affinity` and `if Cpu::info()?.has_core_topology` report this adapter's capabilities. Both currently return false. The OS chooses where each worker runs. Class counts cannot identify the logical CPUs belonging to a class. Exact core binding, CCD selection and scheduling preferences remain proposed extensions.

See [ownership and worker tests](../../../crates/laminar-core/tests/host_workers.rs), [runtime parity](../../../crates/laminar-runtime/tests/host_control.rs) and [standalone Rust checks](../../../crates/laminar-cli/tests/host_rust.rs).

## 4B. Scoped CPU jobs

The [jobs example](../../../examples/host/jobs.lam) computes `x² + y²` element by element. It splits eight worker slots into groups of three and five. Each job may start as soon as the host submits it. The final zip can use all eight slots again.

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

```sh
laminar host examples/host/jobs.lam --plan 32771
laminar host examples/host/jobs.lam --input '{"x":[3,0,-5],"y":[4,-2,12]}'
```

The result is `[25.0,4.0,169.0]`. The plan counts submission sites in the source. Actual dispatch counts depend on the path through the program.

### Scope and completion

- Submit a named pointwise value kernel on a CPU. It takes one shared vector, contiguous vector view or matrix, optional copied f32 arguments and returns one fresh tensor. Graphs, reductions, mutable buffers and multiple outputs still use synchronous calls. See [Metal queues](#4d-metal-queues-and-scoped-gpu-jobs) for GPU submissions.
- Bind the job with `let`. Join it exactly once on every successful path before leaving the block. A tail `job.join()` returns the result directly. Both arms of a branch must agree on which outer jobs remain live. Each loop iteration joins its own jobs.
- A job keeps a shared borrow of the input owner and its executor through `join()`. Other readers can use the same tensor. A write to the owner, a split or a combine must wait until the last relevant join. The checker enforces this even for empty inputs and jobs that have already finished.
- The [scheduler](../../../crates/laminar-core/src/lang/host/jobs.rs) serializes calls on the same CPU to respect its worker limit. Independent executors may overlap. The OS schedules workers, so no particular speedup or core assignment is guaranteed.
- A submission can fail during planning, input allocation or thread creation. Execution failures surface at the corresponding join. A propagated error drains all outstanding jobs before returning. The original error comes first, followed by any cleanup failures.

The interpreter, runtime and generated Rust copy the submitted range into job storage. This costs one extra input buffer per active job. The [CPU worker cache](#4c-reusable-cpu-workers-and-compiled-jobs) reuses compiled code. For small maps, copying and scheduling can still cost more than the work itself.

The [job tests](../../../crates/laminar-core/tests/host_jobs.rs) use a two-way signal to check independent progress and inject submission, execution and cleanup errors. [Runtime tests](../../../crates/laminar-runtime/tests/host_control.rs) and [generated Rust tests](../../../crates/laminar-cli/tests/host_rust.rs) check results across empty and uneven lengths.

## 4C. Reusable CPU workers and compiled jobs

The [loop example](../../../examples/host/repeat_jobs.lam) applies `y = gain * y + 1` three times with the arguments below. The submission runs on the same CPU worker each iteration. The synchronous map updates `y` after the job releases its borrow.

```rust
kernel scale(x: f32[N], gain: f32) -> f32[N] {
    map i in 0..N { x[i] * gain }
}

fn main(x: f32[N], gain: f32, steps: u32, workers: u32) -> Result<f32[N]> {
    let cpu = Cpu::with_threads(workers)?;
    let mut y = x;
    for i in 0..steps {
        let job = cpu.submit(scale, &y, gain)?;
        let scaled = job.join()?;
        y = cpu.map(&scaled, |v| v + 1.0)?;
    }
    Ok(y)
}
```

```sh
laminar host examples/host/repeat_jobs.lam --input '{"x":[2,-1],"gain":2,"steps":3,"workers":4}'
```

The result is `[23.0,-1.0]`. The first nonempty submission starts a [worker](../../../crates/laminar-core/src/lang/host/jobs.rs) for that CPU binding. Planning, skipped branches, zero iterations and empty inputs leave the job pool untouched.

- A compiled host executable keeps its job workers between calls. Each worker compiles a stage on first use and keeps its own Keel image or interpreter kernel. Two source sites have separate cache entries, even if they name the same kernel. Each submission supplies fresh arguments, dimensions and a worker limit.
- A failed compilation leaves the site available for retry. If a job panics, the worker clears its cache and reports the error at join. Dropping the executable stops its job workers and releases images on the threads that compiled them.
- Large pointwise maps split the output into disjoint [ranges](../../../crates/laminar-core/src/lang/host/chunks.rs). The calling thread handles one range. Its private Rayon pool grows to the largest helper count needed so far and lives until that thread exits. Each call schedules only as many ranges as the current budget, grain size and available parallelism allow. Idle threads can outnumber the active budget.
- Standalone Rust keeps one job pool for the duration of an entry call. Loop iterations reuse job workers. Its range helpers remain scoped to individual calls so generated modules still require only the standard library.

The [cache tests](../../../crates/laminar-core/tests/host_jobs.rs) count compilations and check thread identity through retries and teardown. [Runtime tests](../../../crates/laminar-runtime/tests/host_control.rs) change tensor lengths, worker counts and scalar values between calls.

## 4D. Metal queues and scoped GPU jobs

The [queues example](../../../examples/host/queues.lam) submits a square to each of two queues on the same adapter. After both joins it uses the original GPU’s default queue for a zip.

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

The [mixed example](../../../examples/host/mixed_jobs.lam) submits a GPU map and a CPU map that read the same vector. The host joins the CPU job first. Each join returns a fresh host tensor.

```rust
kernel scale(x: f32[N], gain: f32) -> f32[N] {
    map i in 0..N { x[i] * gain }
}

fn main(x: f32[N], gain: f32) -> Result<f32[N]> {
    let gpu = Gpu::new(0)?;
    let cpu = Cpu::new()?;

    let a = gpu.submit(scale, &x, gain)?;
    let b = cpu.submit(scale, &x, gain)?;
    let u = b.join()?;
    let v = a.join()?;
    cpu.zip(&u, &v, |p, q| p + q)
}
```

```sh
laminar host examples/host/queues.lam --plan 32771
laminar host examples/host/queues.lam --input '{"x":[3,0,-5],"y":[4,-2,12]}'
laminar host examples/host/mixed_jobs.lam --input '{"x":[1,-2,4],"gain":3}'
```

The results are `[25.0,4.0,169.0]` and `[6.0,-12.0,24.0]`. Planning reports explicit queue sites and GPU submission sites without opening hardware.

### Queue ordering and completion

- Only an owning GPU can create a queue. Each reached queue binding uses a distinct Metal command queue on the parent adapter. The [runtime](../../../crates/laminar-runtime/src/host/flow.rs) checks the registry identity and caches queues and pipelines by source location. A queue also accepts synchronous dispatches and borrowed device helpers.
- A single queue preserves submission order. Jobs may join in another order. Separate queues share device capacity. Metal decides whether kernels overlap. A queue gives no exclusive claim to GPU cores.
- The [same job rules](#scope-and-completion) apply across queues and devices. Submit a named pointwise kernel on one shared vector, view or matrix with optional f32 captures. A job keeps the input owner borrowed until join. A second reader is legal. A write through another executor still conflicts.
- The [Metal adapter](../../../crates/laminar-runtime/src/host/metal.rs) stages the input and commits a command buffer at submission. A [pending command](../../../crates/laminar-runtime/src/metal/submission.rs) retains its buffers and runtime through completion. Join waits for the command and checks its status before reading the output. Empty jobs skip the command. Errors drain pending CPU and GPU jobs before the entry returns.
- Only the default Metal adapter is available. Standalone CPU Rust rejects GPU placement. Dedicated transfer queues, asynchronous writes and GPU partitions remain future work.

The [backend-independent tests](../../../crates/laminar-core/tests/host_queues.rs) record submissions and waits and inject failures. [Live Metal tests](../../../crates/laminar-runtime/tests/host_queues.rs) check queue reuse, reverse joins, matrices and recovery after a failed host read. These checks do not measure hardware overlap.

## 4E. GPU-resident tensors

The [resident example](../../../examples/host/resident.lam) computes `x² + gain * x` with one upload and one download. Both queues read the same allocation. Joining the square gives the zip a completed Metal buffer.

```rust
kernel square(x: f32[N]) -> f32[N] {
    map i in 0..N { x[i] * x[i] }
}

fn main(x: f32[N], gain: f32) -> Result<f32[N]> {
    let gpu = Gpu::new(0)?;
    let queue = gpu.queue()?;
    let input = gpu.upload(&x)?;
    let job = queue.submit(square, &input)?;
    let scaled = gpu.map(&input, |v| v * gain)?;
    let squared = job.join()?;
    let result = gpu.zip(&squared, &scaled, |a, b| a + b)?;
    gpu.download(&result)
}
```

```sh
laminar host examples/host/resident.lam --plan 32771
laminar host examples/host/resident.lam --input '{"x":[3,-2,4],"gain":2}'
```

The result is `[15.0,0.0,24.0]`. The plan counts explicit transfer sites across all branches. Actual transfers depend on control flow. Empty tensors skip allocation, copying and dispatch.

### Placement and lifetime

- `gpu.upload(&x)?` takes a snapshot of a host vector, contiguous vector view or matrix. Uploads and downloads are synchronous. A queue can perform either operation on behalf of its parent.
- `run`, `map` and `zip` preserve input placement for single-output pointwise operations. A named pointwise kernel can also use `submit`. A resident job returns a resident tensor on `join`. Calls on host tensors retain the [staged behavior](#4d-metal-queues-and-scoped-gpu-jobs).
- All tensor operands of a resident call must belong to the same GPU binding. Its queues share access. A second `Gpu::new(0)?` creates a different owner. Scalar arguments are copied by value. A length query uses host metadata.
- `let y = gpu.download(&result)?;` returns fresh host storage. Use it before host reads, CPU work, slicing, mutation, borrowed host helpers, graph calls or returning an entry result. A tail `gpu.download(&result)` returns the download result directly.
- The [checker](../../../crates/laminar-core/src/lang/host/residency.rs) releases straight-line intermediates after their last use. It keeps outer tensors alive across branches and loops that may need them. Each [pending Metal command](../../../crates/laminar-runtime/src/metal/submission.rs) retains its own references until completion. On failure the host drains outstanding jobs and drops their buffers.

The [transfer tests](../../../crates/laminar-core/tests/host_resident.rs) trace the backend calls and check allocation identity and release. The [Metal tests](../../../crates/laminar-runtime/tests/host_queues.rs) exercise cross-queue reads, dynamic views, matrices and reuse after errors. These checks establish the transfer behavior of the host adapter. They do not measure physical memory traffic or kernel overlap.

## 5A. Checked integer maps

The [byte marker](../../../examples/host/mark.lam) implements the first step of the [postfix compiler example](programs.md#building-a-compiler). It emits a zero for each ASCII space and a one for every other byte.

```rust
kernel mark(src: u8[N]) -> u32[N] {
    map i in 0..N { select(src[i] == 32u, 0u, 1u) }
}

fn main(src: u8[N]) -> Result<u32[N]> {
    let cpu = Cpu::new()?;
    cpu.run(mark, &src)
}
```

```sh
laminar host examples/host/mark.lam --plan 257
laminar host examples/host/mark.lam --input '[50,32,51,32,43]'
```

The bytes spell `2 3 +`. The result is `[1,0,1,0,1]`. To run on the default Metal adapter, change the constructor to `let gpu = Gpu::new(0)?;` and the tail call to `gpu.run(mark, &src)`.

The [signed example](../../../examples/host/integers.lam) uses a scalar argument and chains two maps. The intermediate vector contains signed words. The second kernel returns a byte per element.

```rust
kernel scale(x: i32[N], gain: i32) -> i32[N] {
    map i in 0..N { x[i] * gain + 1 }
}

kernel positive(x: i32[N]) -> u8[N] {
    map i in 0..N { select(x[i] > 0, 1, 0) }
}

fn main(x: i32[N], gain: i32) -> Result<u8[N]> {
    let cpu = Cpu::new()?;
    let scaled = cpu.run(scale, &x, gain)?;
    cpu.run(positive, &scaled)
}
```

```sh
laminar host examples/host/integers.lam --input '{"x":[-3,0,2],"gain":-2}'
laminar host examples/host/integers.lam --emit-rust
```

The result is `[1,1,0]`. For an input containing `-2147483648` with a gain of `-1`, multiplication fails before the second map runs.

### Integer types and errors

- An integer module contains named value kernels and owning entries. Each signature takes one vector and optional scalar parameters. Each named kernel preserves its input dimension. Input, scalar and result types can independently be `u8`, `u32` or `i32`. The loop index is `u32`. Each load uses the current index.
- Each map body is one expression. Unsuffixed literals take the operand or result type. The suffix `u` requires an unsigned context. The suffixes `u8`, `u32` and `i32` fix a literal’s type. For example, use `u32(src[i]) + 1` to widen a byte before addition.
- Operands of `+`, `-`, `*`, `==`, `!=`, `<`, `<=`, `>` and `>=` must agree in type. A comparison produces the predicate of `select(condition, yes, no)`. Both values have the same type. Both are evaluated, including their arithmetic checks.
- Arithmetic and explicit casts are checked at each operation. An overflow, unsigned underflow or out-of-range cast fails the stage and discards its output. The diagnostic identifies the first failing element in index order. Division, remainder and wrapping operations are outside this slice.
- Construct executors before the first call. Borrow the input or an earlier result by name and return the final call directly. The [runtime](../../../crates/laminar-runtime/src/host/integer.rs) supports Keel, the CPU interpreter and the default Metal GPU. Each call returns host storage. Integer support for callbacks, matrices, jobs, resident tensors and mixed float and integer modules remains future work.

### Execution and checks

[Integer expressions](../../../crates/laminar-core/src/lang/host/integer/expr.rs) preserve literal magnitudes through type checking. The [BlockIR lowering](../../../crates/laminar-core/src/lang/host/integer/lower.rs) uses a guarded lane per element. It computes unsigned word products in `u64` and other arithmetic in `i64`. A failed operation substitutes zero before narrowing so subsequent operations remain defined. A separate `u32` status word per lane records failures. The host checks these words before publishing the result. The plan reports input, output and status bytes separately.

Rust callers use `HostProgram::parse` and inspect `program.integer()` for the typed stages and scalar signature. Use `program.compile()?.run_integer(&input, &scalars)` for the interpreter or `HostExecutable::compile(&program)?.run_integer(&input, &scalars)` for runtime placement. Pass `IntTensor::U8`, `IntTensor::U32` or `IntTensor::I32` with the corresponding native vector. Scalar arguments are range-checked `i64` values in declaration order. Standalone CPU Rust instead emits a `run` function with a typed slice and individual typed scalar arguments.

[Core tests](../../../crates/laminar-core/tests/host_integers.rs) check precision, overflow and invalid signatures. [Device tests](../../../crates/laminar-runtime/tests/host_integers.rs) cover all byte values, partial groups, empty inputs, signed boundaries, mixed execution and reuse after errors. [Standalone Rust tests](../../../crates/laminar-cli/tests/host_rust.rs) compile and execute the generated code independently.

## 5B. Prefix sums and stable compaction

The [compaction example](../../../examples/host/compact.lam) turns the mask from 5A into a dense byte vector. Run it on `2 3 +` and the retained bytes spell `23+`. Only ASCII space is removed. A tab or an invalid byte remains available to a later validator.

```rust
kernel mark(src: u8[N]) -> u32[N] {
    map i in 0..N { select(src[i] == 32u, 0u, 1u) }
}

fn main(src: u8[N]) -> Result<u8[_]> {
    let cpu = Cpu::new()?;
    let mask = cpu.run(mark, &src)?;
    cpu.compact(&src, &mask)
}
```

```sh
laminar host examples/host/compact.lam --input '[50,32,51,32,43]'
laminar host examples/host/compact.lam --plan 257
```

The result is `[50,51,43]`. To run the same two stages on Metal, use `let gpu = Gpu::new(0)?;` and call `gpu.run` and `gpu.compact`. The mask and the result of each call are host vectors, so stages can also use different executors.

### Shapes and order

- `dev.compact(&src, &mask)` accepts a `u8`, `u32` or `i32` source and a `u32` mask of the same shape. Each one retains the corresponding element. A zero drops it. Any other value fails the stage at the first invalid index.
- The output type matches the source element type. The output length is the number of ones, including zero for empty and all-false masks. Write `Result<u8[_]>` for an entry returning compacted bytes. The plan shows an upper bound on the output size.
- Every compact creates a new length identity. Subsequent maps and scans use the actual length and preserve that identity. A second compact can use a mask computed from this shorter vector. Reusing the original mask is a shape error, even if the first mask happened to retain every element.

### Checked prefix sums

The [scan example](../../../examples/host/scan.lam) uses addition of `u32` values with zero as the identity. Exclusive scan returns the sum before each element. Inclusive scan includes that element. Both check the entire total and report the first index where the sum exceeds `u32::MAX`. Even an overflow caused by the final add of an exclusive scan fails the call. Both return an empty vector on empty input.

```rust
fn main(x: u32[N]) -> Result<u32[N]> {
    let cpu = Cpu::new()?;
    cpu.exclusive_scan(&x)
}

fn inclusive(x: u32[N]) -> Result<u32[N]> {
    let cpu = Cpu::new()?;
    cpu.inclusive_scan(&x)
}
```

```sh
laminar host examples/host/scan.lam --input '[1,0,1,0,1]'
laminar host examples/host/scan.lam --entry inclusive --input '[1,0,1,0,1]'
```

The exclusive offsets are `[0,1,1,2,2]`. The inclusive counts are `[1,1,2,2,3]`. Selected elements at indices 0, 2 and 4 have distinct destinations 0, 1 and 2. This establishes write disjointness and preserves order.

### Execution

The [CPU library](../../../crates/laminar-core/src/lang/host/integer/scan.rs) sums contiguous ranges in parallel. It computes checked starting offsets from the range totals. Each worker then writes only its assigned output slice. Named CPU maps still default to Keel. The interpreter and standalone Rust share the scan and compact algorithms. Standalone Rust uses scoped threads.

The [Metal adapter](../../../crates/laminar-runtime/src/host/scan.rs) widens words to `u64` on upload and checks binary flags during staging. The [kernels](../../../crates/laminar-runtime/src/host/scan.metal) scan groups of 256, recursively scan group sums and add each preceding group's cumulative sum. For staged compaction the host reads the final count, checks it against the input length and allocates exactly that many elements. The GPU scatters directly from the prefix buffer. Zero results skip the scatter. The [bounded Metal path](compiler.md#bounded-metal-execution) avoids this round trip for eligible pipelines.

[Checker tests](../../../crates/laminar-core/tests/host_scan.rs), [runtime tests](../../../crates/laminar-runtime/tests/host_scan.rs) and [generated Rust tests](../../../crates/laminar-cli/tests/host_rust.rs) cover shape errors, checked totals, invalid flags, empty ranges, ordering across multiple groups and reuse after failure. Custom scan operators and general device-resident dynamic lengths remain future work.

## 5C. Postfix compiler and host checks

The [postfix compiler](../../../examples/host/postfix.lam) takes a byte vector and returns a validated instruction vector. Run it with a JSON string or an array of bytes. A JSON string supplies its UTF-8 bytes to a `u8` vector.

```sh
laminar host examples/host/postfix.lam --input '"2 3 + 4 *"'
laminar host examples/host/postfix.lam --input '[50,32,51,32,43]'
laminar host examples/host/postfix.lam --entry validate_stack --input '[2,3,10,4,11]'
laminar host examples/host/postfix.lam --emit-rust
```

The first command emits `[2,3,10,4,11]`. These instructions push 2 and 3, add, push 4 and multiply. The [test evaluator](../../../crates/laminar-runtime/tests/host_postfix.rs) obtains 20. The compiler returns the instructions. The second command emits `[2,3,10]`. The third checks an existing instruction vector without opening a device.

```rust
kernel mark(src: u8[N]) -> u32[N] {
    map i in 0..N { select(src[i] == 32u, 0u, 1u) }
}

kernel encode(x: u8[N]) -> u32[N] {
    map i in 0..N { u32(select(x[i] == 43, 10, select(x[i] == 42, 11, select(x[i] < 48, 12, select(x[i] > 57, 12, i32(x[i]) - 48))))) }
}

fn validate_stack(code: u32[N]) -> Result<u32[N]> {
    let mut depth = 0u32;
    for i in 0..code.len() {
        ensure(code[i] < 12, "invalid instruction")?;
        if code[i] < 10 {
            depth = depth + 1;
        } else {
            ensure(depth >= 2, "stack underflow")?;
            depth = depth - 1;
        }
    }
    ensure(depth == 1, "invalid final depth")?;
    Ok(code)
}

fn main(src: u8[N]) -> Result<u32[_]> {
    let cpu = Cpu::new()?;
    let mask = cpu.run(mark, &src)?;
    let tokens = cpu.compact(&src, &mask)?;
    let code = cpu.run(encode, &tokens)?;
    validate_stack(code)
}
```

### What runs where

The named kernels use Keel by default on supported CPUs. The CPU worker pool handles compaction. To run the three parallel stages on Metal, replace `Cpu::new()?` with `Gpu::new(0)?` and rename the executor binding and its uses to `gpu`. The host checks the resulting words in order on either path. The CPU version also supports standalone Rust emission.

The source language has single-digit operands, `+`, `*` and ASCII spaces. Each digit emits its value. The operators emit 10 and 11. All other retained bytes emit 12, which validation rejects. The digit subtraction runs in `i32` because `select` evaluates both arms. The outer cast to `u32` only sees the selected value. For example, the subtraction for `+` produces -5 but the selected opcode is 10.

### Sequential host checks

The [host checker](../../../crates/laminar-core/src/lang/host/integer/validation.rs) accepts a function from one owned `u32[N]` vector to `Result<u32[N]>`. It can run as an entry or as the final call of an integer pipeline. A compacted argument binds its actual length to the helper's dimension. The helper preserves that length and returns the same words with `Ok(code)`.

- Initialize mutable `u32` locals from integer literals before one forward loop over `0..code.len()`. Every invocation starts with fresh locals.
- Within the loop, read the current word and index, assign locals, branch with `if` and `else`, and check comparisons with `ensure(condition, "message")?`. Checked arithmetic, casts and `select` share the integer map rules. Only the selected branch of an `if` executes.
- The first failed check stops execution and withholds the whole output. Loop diagnostics identify the zero-based index in the compacted vector. [Byte inputs](compiler.md#source-locations) also retain original positions. After the loop, checks may only use locals and literals. A failure reports the left operand's value. These checks also run on empty input.

The [language tests](../../../crates/laminar-core/tests/host_postfix.rs) cover every byte, malformed helpers, scope, arithmetic and reuse. The [device tests](../../../crates/laminar-runtime/tests/host_postfix.rs) cover the [postfix corpus](programs.md#building-a-compiler) and expressions longer than 65,536 instructions. The [Rust tests](../../../crates/laminar-cli/tests/host_rust.rs) compile the emitted compiler and checker independently.

## Order of implementation

| Phase | Add | Exit test |
| --- | --- | --- |
| 1A. CPU interpreter | Named value map, explicit constructor, shape binding and `dev.run` | Run `demo` through BlockIR |
| 1B. Generated Rust | Typed host IR, shared launch checks and a standalone module | Compare compiled Rust with the CPU interpreter |
| 1C. Metal adapter | GPU construction and synchronous dispatch | Change only the constructor and compare results on live Metal |
| [2A. Scalar helpers](#2a-concrete-scalar-helpers) | Concrete f32 helpers and nested calls | Inline `square_value` to the same scalar operations as the handwritten square |
| Operator bounds (proposed) | [Closed operator bounds](language.md#basic-operator-traits) once a second arithmetic type justifies them | Reject missing bounds before specialization |
| [2B. Composition](#2b-composition) | A nonescaping scalar callback, `map`, `zip`, scalar captures and shape equality | Run the [opening example](README.md). Vary the gain without creating another kernel variant |
| [2C. Host control](#2c-host-control) | Device queries, branches, loops and explicit host reads | Run zero or more maps and propagate the first error |
| [2D. Read-only tensor views](#2d-read-only-tensor-views) | Checked half-open ranges and per-dispatch lengths | Reject invalid views before dispatch and run nested views on CPU and Metal |
| [2D. Multi-axis maps](#2d-multi-axis-maps) | Explicit row and column dimensions, checked row-major indexing | Check dimension equality independently of element count |
| [2D. Tuple outputs](#2d-tuple-outputs) | Two owned outputs from a single dispatch | Check field lengths and return order |
| [2D. Row reductions](#2d-row-reductions) | Row sums and mixed-shape results | Verify the [row example](programs.md#returning-a-row-statistic-and-a-full-tensor) |
| [3A. Checked buffer calls](#3a-checked-buffer-calls) | Explicit mutable output and full coverage | Reject aliases and incorrect extents before dispatch |
| [3B. Whole-buffer state updates](#3b-whole-buffer-state-updates) | Exclusive state borrow and same-index update | Repeat updates on Keel and Metal, then inject a failed dispatch |
| [3C. Shared inputs and mutable state](#3c-shared-inputs-and-mutable-state) | Check all buffer roles and owners | Permit overlapping reads and reject aliases of state through nested views |
| [3D. Checked block grids](#3d-checked-block-grids) | Explicit grid, guarded lane index and per-stage geometry | Check tails, reject incomplete coverage and mix maps with blocks |
| [3E. Matrix blocks and fixed local arrays](#3e-matrix-blocks-and-fixed-local-arrays) | Rectangular grid and block geometry, checked per-lane scratch | Check initialization, both partial edges and repeated state updates |
| [3F. Shared tiles and transpose](#3f-shared-tiles-and-transpose) | Checked shared storage, workgroup barrier and reversed axes | Verify each read has a writer on both partial edges |
| [3G. Tiled matrix multiplication](#3g-tiled-matrix-multiplication) | Independent matrix shapes, cooperative loads and a uniform loop | Check both barriers, empty sums and partial tiles along all three axes |
| [3H. Checked shared blocks](#3h-checked-shared-blocks) | Affine layouts, shared array reuse and custom reductions | Run tile mix and squared distance on partial tiles and reject missing barriers |
| [3I. Named graph calls](#3i-named-graph-calls) | Checked graph operators and named pointwise kernels | Run the residual graph on both devices and reject unsupported operators before dispatch |
| [4A. CPU partitioning and discovery](#4a-cpu-partitioning-and-discovery) | Unpinned worker budgets, consuming split and combine, native class summaries | Verify uneven ranges, nested splits, move errors and budget conservation |
| [4B. Scoped CPU jobs](#4b-scoped-cpu-jobs) | Single-output named CPU maps, shared borrows and failure cleanup | Check independent progress, bounded same-executor work, exact joins and sibling failures |
| [4C. Reusable CPU workers and compiled jobs](#4c-reusable-cpu-workers-and-compiled-jobs) | Persistent job workers, reusable range helpers and per-stage compilation | Check reuse, fresh bindings, retry after failure and thread-local destruction |
| [4D. Metal queues and scoped GPU jobs](#4d-metal-queues-and-scoped-gpu-jobs) | Ordered GPU queues and mixed CPU/GPU submissions | Check queue identity, completion order, shared borrows and cleanup on both devices |
| [4E. GPU-resident tensors](#4e-gpu-resident-tensors) | Explicit transfers and resident pointwise results | Share an upload across queues and download only the final zip |
| Later concurrency work | Affinity, asynchronous transfers, GPU events and device-specific schedules | Run `combine` and every conflict test below with a deterministic fake scheduler and live adapters |
| [5A. Checked integer maps](#5a-checked-integer-maps) | Exact byte and word tensors, checked arithmetic, casts and comparisons | Produce a mask for every byte and report the first arithmetic fault on CPU and Metal |
| [5B. Prefix sums and stable compaction](#5b-prefix-sums-and-stable-compaction) | Checked word sums and masked integer vectors with runtime lengths | Produce the same dense bytes across worker and workgroup boundaries |
| [5C. Postfix compiler and host checks](#5c-postfix-compiler-and-host-checks) | Ordered word checks, local counters and comparison failures | Compile the postfix corpus and reject malformed stacks on CPU and Metal |
| [5D. Source locations](compiler.md#source-locations) | Original byte offsets through compaction | Report both instruction and source positions on CPU and Metal |
| [5E. General programs](compiler.md#checked-host-programs) | Checked vectors, portable records, enums, bounded lane loops and parallel CPU operations | Compile and evaluate map expressions with checked storage and source locations |
| [6. Optimization](compiler.md#bounded-metal-execution) | Bounded lengths, graph extraction, fusion, plan caching and optional placement | Remove the intermediate count read and preserve identical code and diagnostics |
| [7. Bootstrap](compiler.md#bootstrap) | Sequential subset compiler, verified bytecode and interpreter | Rebuild the compiler twice and compare exact instructions and source positions on separate programs |
| [8A. Word functions](bootstrap-source.md#functions-and-lexical-scopes) | Calls, recursion, scopes, local words and returns | [Rebuild from saved bytecode](compiler.md#rebuild-from-a-saved-compiler) without invoking the Rust frontend |
| [8B. Borrowed arguments](bootstrap-source.md#borrowed-arguments) | Shared slices, exclusive word vectors and forwarding between helpers | [Run programs using a saved compiler](compiler.md#run-programs-using-a-saved-compiler) with separate lexer, parser and emitter functions |
| [9A. Records and enum tags](bootstrap-source.md#records-and-enum-tags) | Fixed-width record vectors, field reads and qualified enum variants in the subset compiler | Rebuild the compiler using tagged control flow records and compare the [token scanner](../../../examples/host/token_spans.lam) against the seed |
| [9B. Checked collections and CPU calls](bootstrap-source.md#checked-collections-and-cpu-calls) | Checked pop, truncation and six explicit CPU operations in the subset compiler | [Rebuild from a saved compiler](compiler.md#rebuild-from-a-saved-compiler), check storage reuse and run the vocabulary example |
| [10A. Function modules](bootstrap-source.md#function-modules) | Qualified calls, explicit module files and [byte and word functions](bootstrap-source.md#host-standard-library) | Rebuild the four-module compiler and run the [source location example](compiler.md#compile-multiple-files) with the saved compiler |
| [11A. Native sequential execution](compiler.md#native-execution) | Verified stack effects, Keel control flow, checked storage and `--emit-keel` | Compare rebuilt bytecode and Keel IR across stages and check outputs and failures against the VM |
| [11B. Keel lowering in Laminar](compiler.md#rebuild-the-frontend-and-keel-lowerer) | [Quoted text](bootstrap-source.md#quoted-text), frame layout and Keel emission from portable instruction triples | Rebuild the frontend and lowerer together, compare both IR outputs and run held-out programs through the rebuilt pair |
| [11C. Bytecode verification in Laminar](compiler.md#verify-bytecode-in-laminar) | Check raw snapshots and compiler outputs, including stack types, live borrows and branch destinations | Rebuild the verifier with the frontend and lowerer, compare inferred effects and rejection diagnostics with Rust and run the same checks on a VM build |
| [12A. General lexer in Laminar](compiler.md#tokenize-kernel-source-in-laminar) | Feed kernel source, imports and expansion fragments to a saved lexer in `check` and `fmt` | Rebuild the lexer through three stages, compare tokens and diagnostics with Rust and check the standard library |
| [12B. Module parser in Laminar](compiler.md#parse-module-declarations-in-laminar) | Parse `mod`, `import` and `prelude` once per file and reuse the results for discovery | Check nested dependencies, duplicate paths and diagnostic order against Rust and rebuild the parser with the lexer |
| [12C. Types and dimensions in Laminar](compiler.md#parse-types-and-dimensions-in-laminar) | Parse aliases, tensor types, buffer shapes and dimension expressions through version 2 of the saved parser | Check operator precedence, nested `ceil_div`, quantization, diagnostics and compatibility with version 1 |
| [12D. Kernel declarations in Laminar](compiler.md#parse-kernel-declarations-in-laminar) | Parse attributes, ordered kernel parameters and kernel and graph dimension lists with version 3 | Compare argument order, nested types and diagnostics with Rust and check compatibility with versions 1 and 2 |
| [12E. Graph signatures, bindings and returns](compiler.md#parse-graph-signatures-bindings-and-returns-in-laminar) | Parse graph inputs, outputs, typed bindings and return lists with version 4 | Compare tuple order, alias scopes, parameter roles and diagnostic order against Rust |
| [12F. Graph expressions](compiler.md#parse-graph-expressions-in-laminar) | Parse graph calls, binary operators and attribute values in graphs and rewrites with version 5 | Compare argument order, literal conversion, duplicate keys and error locations with Rust |
| [12G. Rewrite rules](compiler.md#parse-rewrite-rules-in-laminar) | Parse rule parameters, nested patterns and guards with version 6 | Compare per-call attribute scopes, guard precedence, tolerances and first errors with Rust |
| [12H. Functions and codecs](compiler.md#parse-functions-and-codecs-in-laminar) | Parse function signatures, body boundaries, codec fields and methods with version 7 | Compare original source ranges, constant expressions, staging checks and first diagnostics with Rust |
| [12I. Generic kernels and exports](compiler.md#parse-generic-kernels-and-exports-in-laminar) | Parse template parameters, export trees, loop headers and compile-time expressions with version 8 | Compare expanded kernels, source locations, operator precedence and diagnostics with Rust |
| [12J. Complete graphs](compiler.md#parse-complete-graphs-in-laminar) | Parse each graph through its final return and closing brace with version 9 | Compare graph structure, local alias scope, statement order and first diagnostics with Rust |
| [12K. Top-level dispatch](compiler.md#select-the-top-level-grammar-in-laminar) | Select the grammar for each declaration in Laminar with version 10 | Compare mixed modules, attribute boundaries, template lookahead and diagnostics with Rust |
| [12L. Concrete kernels](compiler.md#parse-concrete-kernels-in-laminar) | Read headers, select body members and parse launch clauses and inline targets with version 11 | Compare ABI order, symbolic grids, backend options, source locations and first errors across ordinary and expanded kernels |
| [12M. Scalar kernel bodies](compiler.md#parse-scalar-kernel-bodies-in-laminar) | Parse maps, row reductions and inline helper bodies with version 12 | Compare operator precedence, evaluation order, diagnostics and lowered kernels with Rust |
| [12N. Epilogues and tuning](compiler.md#parse-epilogues-and-tuning-constraints-in-laminar) | Parse both clauses with version 13 and [emit kernels directly](compiler.md#emit-kernels-with-a-saved-frontend) from the selected frontend | Compare operation order, quantization, constraint precedence, diagnostics and generated code with Rust |
| [12O. Schedules](compiler.md#parse-schedules-in-laminar) | Parse tile transforms and block launch schedules with version 14 | Compare typed fields, expression boundaries, transform order and diagnostics with Rust |
| [12P. Structured descriptors](compiler.md#parse-structured-descriptors-in-laminar) | Parse six descriptor families and nested tile expressions with version 15 | Compare expanded kernels, first diagnostics and generated source with Rust |
| [12Q. Block statements and bindings](compiler.md#parse-block-statements-and-bindings-in-laminar) | Select block and lane statements and parse synchronization calls and declarations with version 16 | Compare expanded bodies, shared layouts, collective diagnostics and generated kernels with Rust |
| [12R. Block expressions](compiler.md#parse-block-expressions-in-laminar) | Parse expressions, predicates, casts, indexing and generic calls with version 17 | Check postfix order, typed bodies, first errors, window boundaries and generated code against Rust |
| [12S. Block control flow](compiler.md#parse-block-control-flow-in-laminar) | Parse uniform, lane and compile-time branches and loops with version 18 | Check range boundaries, early returns, scope, branch aliases and first errors against Rust |
| [12T. Block memory statements](compiler.md#parse-block-memory-statements-in-laminar) | Parse assignments, indexed and typed stores, atomic addition, vector stores and asynchronous copies with version 19 | Compare first errors, memory effects and every copied byte across backends |
| [12U. Explicit tile and matrix statements](compiler.md#parse-explicit-tile-and-matrix-statements-in-laminar) | Parse tile copies, fragments, matrix operations and their clauses with version 20 | Compare scoped bodies, option values, first diagnostics and emitted kernels with Rust |
| [12V. Tile views and shorthand](compiler.md#parse-tile-views-and-shorthand-in-laminar) | Parse shared tiles, view constructors, subtiles, fragment initialization and shorthand calls with version 21 | Compare scoped binding and diagnostics with Rust, check clipped copies and compare Keel output before and after expansion |
| [12W. Block helper calls and returns](compiler.md#parse-block-helper-calls-and-returns-in-laminar) | Parse statement calls, explicit returns and trailing values with version 22 | Compare inlined scopes and first diagnostics with Rust and check signed floating-point results through Keel |
| [12X. Inline bindings](compiler.md#bind-inline-helper-names-in-laminar) | Resolve parameter and local substitutions in scalar and block helpers with version 23 | Check nested expansions, references, member names, loop bounds and first diagnostics against Rust and execute the expanded kernels on Keel |
| [12Y. Helper expansion plans](compiler.md#plan-helper-expansion-in-laminar) | Check runtime helper calls and choose the body region, temporaries and aliases with version 24 | Compare scalar and block decisions, diagnostic priority, recursion limits and Keel results against Rust |
| [12Z. Higher-order arguments and constants](compiler.md#check-function-arguments-and-evaluate-constants-in-laminar) | Check function signatures and evaluate binary operators inside `comptime fn` with version 25 | Compare builtin arities, diagnostic order, signed boundary values and exported kernels with Rust |
| [13A. Compile-time values](compiler.md#evaluate-template-and-function-values-in-laminar) | Evaluate unary operators, conversions, builtin calls and template operations with version 26 | Compare decisions, skipped operands, diagnostics, coercion boundaries and exported kernels with Rust |
| [13B. Generic specialization](compiler.md#specialize-generic-kernels-in-laminar) | Plan generic arguments, conversions, tuple rows and signed ranges with version 27 | Compare default scopes, first diagnostics, signed endpoints, loop limits and native kernel results |
| [13C. Interpolation and export names](compiler.md#interpolate-strings-and-name-exports-in-laminar) | Scan interpolations and format bound values, default names and aliases with version 28 | Compare escaped braces, Unicode boundaries, diagnostics and symbol provenance with Rust and execute generated exports on Keel |
| [13D. Template expansion](compiler.md#expand-template-tokens-in-laminar) | Resolve token bindings, emit values and select compile-time or deferred branches with version 29 | Compare loop scopes, skipped expressions, codec arguments and diagnostics against Rust and execute nested expansions on Keel |
| [13E. Template assembly and codecs](compiler.md#assemble-templates-and-resolve-codecs-in-laminar) | Find template parts and resolve codec parameters, method calls and constants with version 30 | Compare damaged parameter lists and calls, companion rules and diagnostic order with Rust and execute codec methods on Keel |
| [13F. Graph and kernel types](compiler.md#check-graphs-and-kernels-in-laminar) | Infer graph types and check intrinsic kernel shapes with version 31 | Compare generated graphs, first diagnostics and 64-bit dimension arithmetic with Rust |
| [13G. Rewrites and tuning spaces](compiler.md#check-rewrites-and-tuning-spaces-in-laminar) | Infer pattern types and check guards, value lists and constraint names with version 32 | Compare generated definitions, first diagnostics and the builtin name lists with Rust |
| [13H. Scalar kernel bodies](compiler.md#check-scalar-kernel-bodies-in-laminar) | Check names, buffer access, indexing and reductions in `map` and `reduce_rows` with version 33 | Compare generated bodies and scopes with the Rust checker and keep saved versions separate |
| [13I. Scans and contractions](compiler.md#check-descriptors-in-laminar) | Check bindings, formats, sizes and epilogues of `scan` and `contract` with version 34 | Compare generated descriptors, every format and macro and 64-bit padding with the Rust checkers |
| [13J. Products, utilities and intrinsic kernels](compiler.md#check-descriptors-in-laminar) | Check `tiled_gemm`, `utility_desc` and the structure of intrinsic kernels, and names in scan indices and `select_idx` conditions, with version 35 | Compare generated descriptors, every utility format and invalid intrinsic kernels with the Rust checkers |
| [13K. Attention, experts and schedules](compiler.md#check-schedules-in-laminar) | Check `attention_desc`, `moe_desc`, every schedule and its target limits, and all names in epilogue indices, with version 36 | Compare every target, matrix instruction and load policy, and generated schedules and descriptors, with the Rust checkers |
| [14A. Uniformity of block kernels](compiler.md#check-uniformity-in-laminar) | Find values that differ between threads and reject them in collective control flow and operands with version 37 | Compare generated kernels and the standard kernels, and the first diagnostic, with the Rust pass |
| [14B. Barriers in block kernels](compiler.md#synthesize-barriers-in-laminar) | Choose the memory that each barrier orders and reject reads of pending copies and unfinished kernels with version 38 | Compare the resulting kernels and the first diagnostic with the Rust pass on generated and standard kernels |

Treat extensions beyond these examples as separate proposals. Mutable subviews require the [additional coherence checks](review.md#can-two-disjoint-writes-lose-data) even after whole-buffer jobs work.

Expand backend coverage independently. A feature is available for a target only after its lowering, runtime path and conformance tests exist. A CPU reference result establishes semantics for the tested input. It cannot certify GPU synchronization, binary output or performance.

## Where the changes belong

- Extend [module parsing](../../../crates/laminar-core/src/lang/parser/mod.rs) and [module representation](../../../crates/laminar-core/src/lang/graph_ast.rs) with ordinary function bodies and value-kernel items. Resolve the host entry and its callees before selecting inline or host lowering. Preserve spans and imports. Keep legacy kernel construction intact. A program-only API must surface an unsupported host entry rather than silently treating it as executable.
- Put host resolution, shape checking, access analysis and typed control flow in dedicated modules under [laminar-core](../../../crates/laminar-core/src). Lower value domains through the [scalar kernel IR](../../../crates/laminar-core/src/dsl/scalar_ir/mod.rs). Preserve [block verification](../../../crates/laminar-core/src/dsl/block_passes) for every applicable specialization.
- Generate host Rust separately from the existing [binding generator](../../../crates/laminar-core/src/codegen_rust.rs). Keep host execution optional. A kernel-only build must not pull a device driver into the compiler. Runtime adapters and resource leases belong in [laminar-runtime](../../../crates/laminar-runtime/src).
- Extend `check`, `fmt`, `symbols`, `expand` and the language server in the same phase as each syntax addition. Show the source span and capture list of extracted kernels. Use stable qualified names based on module path, enclosing function and normalized domain identity with a deterministic duplicate ordinal. Keep legacy exports stable.
- Use the [versioned source plan](compiler.md#tools-and-plans) beside existing bundles. Unknown versions fail explicitly. Preserve old kernel manifests for old consumers. Cache entries for host programs must be independent of the current kernel-only ABI cache.
- Update public documentation and runnable examples when the corresponding phase passes. Keep proposal-only code outside the standard library and normal example discovery.

## Library conformance

Start with named kernel references and synchronous `run`. The first implementation can lower it to an internal submit followed immediately by a join. Expose asynchronous jobs only after scope and conflict checks exist. Export types and policy constructors. Open executors only when the program requests them. Keep backend handles inside the runtime.

| Test | Expected result |
| --- | --- |
| A helper references the entry's `gpu` without receiving it | Unknown name at the use site |
| Rename `let gpu = Gpu::new(0)?;` and update references | Same adapter and dispatch |
| A CPU-only entry on a machine without GPU drivers | Runs without GPU initialization |
| An untaken branch contains `Gpu::new(0)` | No GPU initialization on that path |
| `Gpu::new(1)` with one visible adapter | Error at the constructor with no CPU fallback |
| Enumerate, remove an adapter, then open its descriptor | Fail without opening a replacement at the old index |
| Two concurrent calls select different adapters | Each execution uses its own receiver |
| Split eight slots at three, then recombine | Three and five disjoint slots, original eight in order after combination |
| Split at zero or at the worker count | Invalid split error |
| Use a moved parent, combine an owner with itself or split a borrowed view | Ownership error before execution |
| Combine children before both jobs join | Reject live borrow even if the device event has completed |
| Join both jobs, combine and run again | All slots available, same output as an unsplit reference |
| Two simultaneous jobs on one four-worker CPU | At most four active worker slots across both jobs |
| Duplicate core, overlapping pinned sets or unsupported affinity | Explicit error, no unpinned substitution |
| An executor captured by a map callback | Reject the host-only capture before lowering |
| A completed job returns a resident tensor beyond entry exit | Reading the tensor succeeds and final release frees its lease |
| A local variable named `gpu` or a user function named `join` | Normal lexical lookup. No accidental scheduling effect |
| A wrapper around a real submit operation | The same borrowing and completion requirements apply |
| `dev.run(k, x)` and `dev.run(|| k(x))` | Equivalent typed dispatch and output for the same captured input |
| `gpu.map(x, positive)` and the corresponding explicit map | Same element conversions and results, no per-element host call |
| Infix logical OR, bitwise OR and a zero-argument callback | Logical and bitwise expressions retain their old parse trees |
| Return shape mentions `M` when the only input extent is `N` | Unknown dimension error at the return type |
| A GPU executor configured with a CPU grain size | Reject the option before dispatch |

## Topology and GPU conformance

Use snapshots for topology tests and backend probes for live capabilities. The current [CPU microkernels](../../../crates/laminar-core/src/dsl/cpu_microkernels.rs) use a two-class scheduling model. Keep the legacy behavior available while replacing that assumption in new discovery code. Preserve [TargetSpec](../../../crates/laminar-core/src/target.rs) presets for offline compilation. Its `sm_count` spans different unit kinds and cannot establish live partition support.

Implement logical queues first. The current [CUDA](../../../crates/laminar-runtime/src/cuda.rs) and [ROCm](../../../crates/laminar-runtime/src/rocm.rs) runtime objects store one stream each. The [Metal](../../../crates/laminar-runtime/src/metal.rs) bridge can wait synchronously or retain a submitted command until join. A serialized adapter can establish functional semantics. Verify real overlap separately using backend timelines. Introduce strict compute partitioning and sharded groups as independent optional extensions after queue conformance.

| Test | Expected result |
| --- | --- |
| Two levels named Performance and Efficiency, then Super and Performance | Exact Performance selects different ranks. Highest rank selects different names |
| A single class, four classes, tied ranks, unfamiliar names and missing ranks | Preserve every label and tie. Reject a rank query that cannot be resolved |
| Aggregate class counts without per-core membership | Report counts, refuse exact class binding and expose available QoS separately |
| Sparse visible CPU IDs, SMT siblings, repeated CCD IDs across packages | Intersect the allowed set, count physical cores once and require package scope |
| One CCD with multiple cache groups or unknown CCD IDs | Keep cache and CCD identities separate. Never fabricate a chiplet from L3 |
| A mixed-class pool with different SIMD capabilities | Select a common legal variant or verified class-specific variants |
| Two queues on one GPU, independent reads and conflicting writes | Allow independent jobs even on a serial adapter. Reject overlapping writes |
| GPU with matrix support and no partition support | Permit supported matrix kernels and reject hardware splits |
| Invalid split granularity, unsupported mask or mismatched GPU siblings | Explicit error without silent queue substitution |
| Split, compute, join, recombine, then consume part results | Preserve allocation visibility and revalidate the parent plan |
| Two physical GPUs, sizes zero, one and five | Skip empty work, preserve element order and account for gathering |
| Repeated adapter or device loss during a sharded map | Reject duplicate membership or drain work and report failure |

## Parallel library contracts

These library operations can expand into multiple dispatches. [5B](#5b-prefix-sums-and-stable-compaction) covers addition of unsigned words and stable compaction. The [CPU library](parallel.md) implements partition, histogram, scatter, stable word sorting, unique and segmented sums. The wider contracts below include future work. An existing model-specific scan descriptor does not imply an arbitrary device-wide prefix operation.

| Operation | Contract and first test |
| --- | --- |
| Exclusive and inclusive scan | Associative combine with an identity, preserving input order. Test empty input and noncommutative composition across workgroup boundaries |
| Stable compact and partition | Preserve order within each output. Return checked lengths. Test all-false, all-true and alternating masks |
| Histogram and scatter | Define invalid-key behavior, overflow policy and destination ownership. Test repeated indices and the last bin |
| Stable radix sort and unique | Specify key width and ordering. Preserve input order for equal keys. Test repeated keys across tiles |
| Segmented scan | Reset at each segment boundary. Test empty segments and segments spanning workgroups |
| Arena and work queue | Reserve checked ranges and report capacity exhaustion. Start with separate producer and consumer dispatches. Require explicit memory ordering and progress guarantees before adding a persistent queue |

A first stable compact computes a zero-or-one flag per element, exclusive offsets and a checked total. A selected item writes to its offset. Two selected items have strictly increasing offsets, which establishes write disjointness. Use this invariant in the library adapter. A general user scatter needs its own proof.

## Adversarial acceptance cases

| Case | Required observation |
| --- | --- |
| Repeated dimensions disagree, a product overflows, or exact division has a remainder | Fail before an allocation or submission for the region |
| Empty dimensions and a zero-column mean | Empty map succeeds. Undefined reduction fails before dispatch |
| Two readers of the same tensor on CPU and GPU | Both jobs legal, no mutable alias |
| One pending writer and a reader through a view | Reject before submit or reject the borrow at compile time |
| Only buffer 33 conflicts | Preserve the dependency even though the compact ABI mask lacks the bit |
| A job is dropped, joined twice or returned from its scope | Reject with submission and use locations |
| A late failure while the other job is running | Drain outstanding work, withhold outputs and invalidate affected state |
| Zero iterations followed by `require_done(true)` and `require_done(false)` | First succeeds, second reports exhaustion |
| Divergent break before a collective, including inside unsafe code | Reject before emission |
| Unified and discrete memory runs | Same values and version changes, independently checked transfers and fences |
| A record with padding or an invalid enum tag | Check canonical bytes and reject unknown tags before use |
| Captured execution after storage relocation | Rebind safely or invalidate capture, never reuse stale addresses |
| Unsupported target in explicit and automatic placement | Explicit request fails. Automatic policy chooses only legal variants and explains why |

Use differential tests against the interpreter, effect traces against a serial reference and randomized completion orders for independent jobs. For floating point, state the precision, rounding policy and permitted tolerance per operation. Compare indices, tokens, control decisions and bytecode exactly.

For implementation changes follow the repository's [contribution gates](../../../CONTRIBUTING.md). Keep static IR legality, target binary audit and live adversarial testing distinct. Measure end-to-end latency, compile time, peak live memory and transfer bytes compared with the same manually orchestrated kernels. Report cold and warm runs separately. No speedup is assumed by this proposal.
