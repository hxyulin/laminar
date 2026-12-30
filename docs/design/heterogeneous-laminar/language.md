# Language and syntax

[Heterogeneous Laminar proposal](README.md) · [Execution rules](execution.md) · [Examples](programs.md)

This document specifies the proposed language. See the [CPU interpreter](delivery.md#cpu-interpreter-checkpoint), [generated Rust](delivery.md#1b-typed-host-ir-and-generated-rust), [Metal](delivery.md#1c-metal-adapter), [scalar helper](delivery.md#2a-concrete-scalar-helpers), [composition](delivery.md#2b-composition), [host control](delivery.md#2c-host-control), [tensor view](delivery.md#2d-read-only-tensor-views), [multi-axis map](delivery.md#2d-multi-axis-maps), [tuple](delivery.md#2d-tuple-outputs), [row reduction](delivery.md#2d-row-reductions), [buffer call](delivery.md#3a-checked-buffer-calls) and [state update](delivery.md#3b-whole-buffer-state-updates) checkpoints for what currently runs. A feature's delivery phase is listed in the [implementation plan](delivery.md).

## One module, separate contexts

Use `fn` for both ordinary host functions and portable helpers. Infer the legal callers from the signature and body. An allocation, dispatch, host collection or runtime recursion requires the host. A lane ID requires kernel code. A pure scalar helper can work in both contexts. If no context satisfies all requirements, point to the two incompatible operations. Never silently move computation between processors.

Keep the current [inline helper path](../../../crates/laminar-core/src/lang/v2/parse.rs) for kernel calls. Only build HostIR for functions reachable from a selected host entry. The current parser classifies ordinary functions as inline up front. The proposal defers that decision until after name and type resolution. Existing `uniform fn` and `comptime fn` remain explicit.

```rust
fn affine(v: f32, gain: f32, bias: f32) -> f32 {
    v * gain + bias
}

kernel adjust(x: f32[N], gain: f32, bias: f32) -> f32[N] {
    map i in 0..N { affine(x[i], gain, bias) }
}

fn repeat(dev: &Device, x: f32[N], steps: u32) -> Result<f32[N]> {
    let mut y = x;
    for step in 0..steps {
        y = dev.run(adjust, &y, 0.5, 1.0)?;
    }
    Ok(y)
}
```

The [runnable loop](../../../examples/host/repeat.lam) uses a closure to pass a scalar into a map. Named kernels accept f32 bindings by value. The example above also needs literal arguments at the dispatch site and loops in borrowed helpers. Those remain proposed extensions.

Here `dev` selects a concrete device. The compiler builds variants for the requested target set. Region entry checks for a compatible variant. A failed lookup reports the missing target and kernel before that region submits work.

| Caller | May directly invoke |
| --- | --- |
| Compile-time expression | Pure compile-time helpers with constant arguments |
| Host function | Host functions, compatible scalar helpers and placement regions |
| Region | Kernels, graphs, parallel library operations and inline domains |
| Map or lane code | Compatible inline helpers and scalar intrinsics |
| Uniform block code | Compatible inline helpers, uniform helpers and collectives |

Compute the operations required by each specialized body after removing dead compile-time branches. Propagate the requirements through calls. A runtime branch must typecheck both arms. A `comptime if` only requires the selected arm on that target. Keep the current bounded expansion of inline helpers. Only host functions may recurse at runtime. A kernel cannot call another kernel directly. Compose dispatches in a region.

## Library boundary

The following names describe proposed modules. The existing [core standard library](../../../stdlib/core/mod.lam) exports kernels. Host modules can import executor types and library functions. No prelude or qualified name supplies a live executor. Referencing an unbound `gpu` is an ordinary name error. Host code [discovers and constructs executors](execution.md#device-discovery-and-lifetime) or receives them as ordinary function parameters. No argument is synthesized for `main`.

| Layer | Owns | How it is checked |
| --- | --- | --- |
| Language | Functions, closures, types, value kernels, existing domains, control flow and `unsafe` | Name resolution, capability inference, capture and lifetime checks |
| Compiler intrinsics | Construct a typed dispatch, submit a region, join a job, allocate and transfer storage, signal a checked failure | Private compiler-known declarations with stable identities and verified signatures |
| `core` | Host-only `Cpu`, `Gpu`, `Device` and job types, typed wrappers over intrinsics, kernel references, map and reduce templates, schedule values | Ordinary type checking plus intrinsic contracts |
| `std` | Device discovery, constructors, CPU partitioning, placement policies, executor methods, collection helpers, compact and scan | Library functions built on `core` and the runtime adapters |

Resolve the callee before recognizing any intrinsic. A user-defined `run` or `join` has no special behavior. Aliasing a library function preserves its type and obligations. Reject user attempts to declare compiler intrinsics. The compiler can inline wrappers without trusting arbitrary code that uses the same name.

### Constructors and ownership

`Gpu::new(0)`, `Cpu::info()` and `Cpu::combine(a, b)` are library calls resolved by qualified name. Constructors and discovery may call runtime adapters on the host. They are unavailable in device code and compile-time evaluation. They add no reserved words.

Use Rust's ownership spelling in host functions. `gpu: Gpu` accepts ownership, `gpu: &Gpu` borrows the executor and `x: &mut f32[N]` grants temporary exclusive access. Assignment moves a non-copyable value. Calls borrow a method receiver according to the method signature. The caller writes `&x` or `&mut x` for other borrowed arguments unless already holding a compatible reference.

The initial host subset has only scoped borrows. A reference cannot be returned, stored in a collection or captured by an escaping closure. There are no user-written lifetime parameters. A later library-owned job or view can carry a checked borrow within its scope. The checker must have explicit rules for each such type before enabling it.

A new executor is owned by its binding. The signatures of `split_at` and `combine` consume their owning arguments. The checker tracks this effect by resolved declaration, including through aliases. A borrowed argument or configured view cannot be returned as an owner. See [CPU partitioning](execution.md#cpu-partitioning) and [GPU partitioning](execution.md#gpu-queues-and-partitions).

A `CoreSet` is filterable host metadata. `&selection` borrows its descriptors for construction. Class names are data so an unfamiliar class requires no grammar or enum change. `GpuQueue` borrows one GPU executor. `GpuGroup` borrows distinct GPU handles and exposes sharded operations. Neither type owns a partition. Only two idle GPU siblings can restore their original owner. These restrictions are checked independently of kernel arithmetic.

### Calls and callbacks

- For [named graph calls](delivery.md#3i-named-graph-calls), write `dev.run(residual, &x, &gain)`. Graph signatures use `Tensor<[R, C], f32>` or a type alias. Host signatures use `f32[R, C]`. A helper that receives borrowed tensors passes them directly.
- `dev.run(k, x, a)` passes a typed kernel or graph reference followed by its arguments. Its result is `Result<T>`. For a supported pointwise map, its observable behavior matches `dev.submit(k, x, a)?.join()` with submission errors returned to the caller. Typecheck against the declaration before lowering to a dispatch. Use the existing parameter list as a typed tuple internally. No untyped variable arguments cross the ABI.
- For [resident Metal tensors](delivery.md#4e-gpu-resident-tensors), use `let a = gpu.upload(&x)?;` and `let y = gpu.download(&a)?;`. Pointwise calls preserve placement. Use one GPU binding and its queues for all resident operands.
- In the [scoped CPU subset](delivery.md#4b-scoped-cpu-jobs), use `let job = cpu.submit(k, &x, a)?;` followed by `let y = job.join()?;` or a tail `job.join()`. The [Metal adapter](delivery.md#4d-metal-queues-and-scoped-gpu-jobs) accepts the same calls on the GPU or a queue from `gpu.queue()?`. The general form `dev.submit(k, x, a)` returns `Result<Job<T>>` where `T` is the result of the checked call. A successful job retains its borrows until `join(self) -> Result<T>` consumes it. Synchronous implementations may elide the temporary job.
- `dev.run(|| { ... })` and `dev.submit(|| { ... })` accept a zero-argument region callback. Its body is a sequence of immutable bindings, kernel or graph calls and parallel library operations. It returns a tensor, tuple or unit. A trailing semicolon discards an ordinary value. Ignoring a job or fallible host result is an error. Inside the callback kernel calls construct region operations. Execution errors reach the outer `run` or `join`. A single kernel call is equivalent to the named form with the same pre-evaluated arguments. Use the named form for host argument expressions that have effects.
- `dev.map(x, f)` is a synchronous wrapper for `dev.run(|| map(x, f))`. The library function `map(x, f)` instantiates a portable map template with the shape of `x`. It takes a scalar function or a nonescaping closure. `zip(a, b, f)` checks equal shapes and supplies corresponding elements. Indexed maps and row reductions retain their existing domain syntax for explicit control.
- A callback is specialized at its call site. Infer parameter types from the expected signature. Capture immutable scalars by value and tensors by checked access. Lift a captured scalar into the generated ABI once. A closure cannot escape its scope, recurse, invoke a nested executor or capture a host collection. Only a region callback may request an exclusive tensor borrow for a stateful call.
- Method lookup uses the receiver type. `&Cpu` and `&Gpu` each coerce to a shared `&Device` view without changing the executor. This is a closed library conversion and requires no trait objects. A family-specific parameter rejects the opposite family. A generic `Device` call checks any remaining target requirements at region entry. Methods evaluate their receiver and arguments once, left to right.
- `std::auto(&cpu, &gpu)` constructs a local policy over exactly the supplied handles. It exposes executor methods but has no single storage location. A transfer such as `x.to(dev)` requires a concrete device. A policy cannot discover or create additional devices.

### How much of this can live in Laminar?

The current [host compiler](../../../crates/laminar-core/src/lang/host/compose.rs) checks `map` and `zip` on explicit devices and lowers their callbacks into scalar IR. It handles `clamp` and `silu` as builtins unless a local declaration takes precedence. Moving the wrappers into the library remains a proposal.

For an ordinary elementwise operation, `core` can supply a map template using the existing compile-time function parameter mechanism. This is the f32 vector specialization in the proposed return syntax.

```rust
kernel map_f32<comptime F: fn(f32) -> f32>(x: f32[N]) -> f32[N] {
    map i in 0..N { F(x[i]) }
}
```

In a function taking `gpu: &Gpu` and `x: &f32[N]`, the call `gpu.map(x, positive)` specializes the template with `positive`. The wrapper passes the resulting kernel reference and `x` to `gpu.run`. For `gpu.map(x, |v| v + bias)`, closure conversion lifts `bias` into a scalar launch argument. The callback code specializes the template. The runtime value of `bias` stays out of the specialization key. Both cases reach the existing map lowering. No backend needs a new instruction for the method.

The library can expose these methods as functions taking a receiver first. Resolve `dev.map(x, f)` to the corresponding library function with arguments `(dev, x, f)`. Resolve the named-kernel and callback forms of `run` by the type of the first argument after the receiver. Keep kernel references static so the first implementation can generate a checked wrapper for each signature. Dynamic function pointers and a general method declaration language are unnecessary.

Application code can use the same API to add a helper.

```rust
fn square_plus(dev: &Device, x: &f32[N], bias: f32) -> Result<f32[N]> {
    dev.map(x, |v| v * v + bias)
}
```

## Syntax delta

Keep the [current syntax](../../LAM_LANGUAGE.md) for legacy kernels, graphs and helpers. Extend ordinary function types and expressions. Execution uses normal calls. No placement, task or target-family production is needed. Quotes denote terminals, braces repetition and brackets optional syntax.

```ebnf
item         = function | value-kernel | legacy-kernel | record | enum | other-item
function     = "fn" name [generics] fn-params ["->" type] function-block
fn-params    = "(" [fn-param {"," fn-param} [","]] ")"
fn-param     = name ":" ["&" ["mut"]] type
value-kernel = "kernel" name [generics] params "->" result
               "{" domain [schedule] "}"
params       = "(" [param {"," param} [","]] ")"
param        = ["act" | "weight" | "meta" | "state"] name ":" type
result       = tensor | "(" tensor "," tensor {"," tensor} ")"
tensor       = element "[" dim-expr {"," dim-expr} "]" | tensor-alias
             | "Tensor" "<" "[" dim-expr {"," dim-expr} "]" "," element ">"
domain       = map-expr | rows-expr
map-expr     = "map" axis {"," axis} value-block
axis         = name "in" "0" ".." extent
rows-expr    = "reduce_rows" axis "," axis ["," axis] value-block
closure      = ("||" | "|" name {"," name} "|") (expr | function-block)
path         = name {"::" name} ["::" "<" type ">"]
postfix      = primary { "(" [args] ")" | "." name | "[" indices "]" | "?" }
borrow       = "&" ["mut"] place
host-slice   = "&" name "[" expr ".." expr "]"
function-block = "{" {stmt} [expr] "}"
value-block  = "{" {kernel-stmt} scalar-or-tuple-expr "}"
record       = "struct" name "{" fields "}"
enum         = "enum" name "{" variants "}"
```

- A qualified path is a primary expression. In an expression use `name::<T>(...)` for explicit type arguments. A host slice borrows a checked half-open range. The ordinary `&name` expression borrows the whole value. `Cpu::on_cores` copies the validated descriptors and holds no borrow of the original list.
- Add closures and `unsafe` blocks in expression position. Parse `|` and `||` as callback delimiters only where an operand can begin. Existing bitwise and logical operators retain their precedence. Keep `map i in ...` as a domain. Parse `map(...)` as a call.
- A place is a binding or an addressable field or element of one. Host statements include bindings, assignment, expression statements, `return`, `if`, `match`, `for`, `while`, `break` and `continue`. A trailing expression supplies the block value. An absent value has type `()`. A return cannot cross a callback boundary. Buffer roles such as `state` belong to kernels and graphs. Host functions express access with references.
- In a kernel header, parse the balanced parameter list before selecting the form. An arrow after the closing parenthesis selects the value form. Preserve the source form in the formatter. Keep existing buffer-kernel diagnostics.
- `unsafe { ... }` inherits its enclosing context. Only checked library calls can grant access to the private runtime interface. A data-dependent decision between launches belongs in a host function.

## Results and propagation

`Result<T>` abbreviates `Result<T, Error>` in host code. Initially `Error` is the runtime's built-in error type. A function can return a result directly, construct `Ok(value)` or `Err(error)`, or use postfix `?` to extract success and return the same error early. First require identical error types. No implicit error conversion, custom `Try`, exceptions or unwinding. Returning `Err` follows the [cleanup rules](execution.md#failure-and-cleanup). A deliberate recovery uses `match` when that feature lands.

Constructors, discovery, checked resource selection, allocation, transfers, host reads, dispatch and joining are fallible. Accessing a known handle's cached metadata is infallible. A policy such as `std::auto` just borrows its inputs and checks placement when invoked. A job result must be handled before it can become a tensor input. `?` is illegal in a kernel, compile-time expression or region callback. Device failures use the runtime status path.

## Basic operator traits

Today the [host subset](delivery.md#2a-concrete-scalar-helpers) accepts concrete f32 helpers. The following generic syntax is proposed. Start with scalar functions and a closed list of bounds. Use Rust spellings so the required operation, output and copying behavior are visible. Supply these bounds through the `core` prelude. Resolve their identities through the same name lookup as other library declarations.

```rust
fn square_value<T: Copy + Mul<Output = T>>(x: T) -> T {
    x * x
}

kernel squares(x: f32[N]) -> f32[N] {
    map i in 0..N { square_value(x[i]) }
}
```

| Bound | Accepted expression | Initial rule |
| --- | --- | --- |
| `Copy` | Reuse an owned input | Built-in copyable scalars only |
| `Add`, `Sub`, `Mul`, `Div` | `a + b`, `a - b`, `a * b`, `a / b` | Same scalar type for both operands and output |
| `Neg` | `-a` | Signed or floating-point scalars with a defined lowering |

The first generic helper accepts one type parameter and a list of bounds joined by `+`. Spell every arithmetic bound as `Op<Output = T>`. Treat it as a fixed equality check. There is no general associated-type solver. Check the generic body against its declared bounds before specializing it. `x * x` consumes the input twice, so omitting `Copy` fails even when all current call sites use f32. A single-use argument needs no `Copy` bound. For example, `fn product<T: Mul<Output = T>>(a: T, b: T) -> T { a * b }` consumes each argument once. A caller passing the same value twice must itself have permission to copy that value.

Infer the type from scalar arguments. Specialize per concrete value type and target. Reject a missing implementation, mixed operand types, unproven integer division or an unsupported target at the responsible operation. Start with f32. Extend to existing integer operations only with defined overflow, zero-divisor and signed-minimum handling. Keep primitive comparisons, bitwise operations and casts built in. The bounds introduce no dispatch table, new ABI parameter or runtime dictionary.

Apply the existing load promotion before resolving the helper. A bf16 element loaded as f32 selects the f32 implementation. The output store applies its declared rounding. Keep storage formats in the existing `dtype` and codec system. A whole tensor, buffer, executor or job cannot satisfy these arithmetic bounds. Existing graph arithmetic retains its graph-specific meaning.

Defer user-defined traits, general `impl` blocks, blanket implementations, dynamic dispatch, operator assignment, indexing overloads and automatic differentiation through custom operators. The next extension to consider is a concrete arithmetic implementation for a local fixed-layout record after its representation and reference evaluator are specified.

## Values, dimensions and arithmetic

Use the shaped spelling Laminar's [buffer parser](../../../crates/laminar-core/src/lang/parser/mod.rs) already recognizes. `f32[B, H]` and `Tensor<[B, H], f32>` describe the same logical shape and element format. A tensor type has rank at least one. Host scalar `f32` and tensor `f32[1]` are distinct. Device reductions can return a one-element tensor without waiting for the CPU.

* In ordinary functions and value kernels, a bare unbound uppercase letter in an input shape binds a dimension. Thus `fn f(x: f32[N])` abbreviates `fn f<N: dim>(x: f32[N])`. Bind all other symbolic names explicitly. An explicit dimension list disables implicit binding. A list containing only type or function parameters still permits implicit dimensions. Keep explicit dimensions in graphs and buffer kernels. Never infer a new dimension from an output or an expression. Check every repeated occurrence for equality. Evaluate expressions such as `2 * H` after binding the symbols. Reject an unbound dimension instead of guessing a solution. A declared default applies only to an otherwise unbound symbol. Shape arithmetic is checked before allocation.
* A `dim` is host-known for a call. It does not require a new binary for every size. A `comptime` argument selects a specialization. Static shared arrays and tile sizes still require constants. Keep explicit compilation and export of legacy templates.
* Host lengths and products use checked `u64`. The built-in `u32::try_from(N)` returns `Result<u32>` on the host. Validate allocation byte sizes against addressability and backend limits. The first portable kernels use `u32` indices. Check each extent, linear index, stride product and launch calculation before narrowing. Reject oversized work until a checked chunking implementation exists. Do not rely on induction variable wraparound.
* [Integer value maps](delivery.md#5a-checked-integer-maps) use exact `u8`, `u32` and `i32` operands, explicit checked casts and comparisons inside `select`. Both arguments of `select` are evaluated. The first failing lane aborts the stage.
* Preserve existing scalar promotions, explicit casts and storage rounding. New host integer arithmetic is checked by default. Use explicit wrapping operations when wraparound is intended. For new portable kernels, prove integer operations defined or insert checked operations with a defined error path. Unsupported checks reject the program. Existing kernel semantics stay unchanged.
* Tensor arithmetic never silently broadcasts dimensions. Scalars can be captured by value inside a map. An empty map produces an initialized empty tensor without a dispatch. The proposed identity for empty sums is zero. The current two-axis `reduce_rows` requires a positive column count, including for a sum. A zero-length reduction with no defined identity, including a mean, fails before dispatch unless the library operation defines an explicit empty case.

Host data includes scalars, tuples, records, enums, `Vec<T>`, `String`, `Option<T>` and `Result<T, E>`. Host collections own their storage. Allocation and I/O are host operations. A host vector becomes a tensor through `tensor(vec)?`, which consumes the vector and checks its layout. `read(&t)?` returns a host-owned flat vector in logical row-major order. `read_one(&t)?` requires exactly one element. Accessing shape metadata never reads tensor contents.

### Matrix inputs

The [implemented matrix subset](delivery.md#2d-multi-axis-maps) accepts two distinct uppercase symbols, such as `f32[R, C]`. Both values may be equal at runtime. All tensor parameters and the result of a function use the same ordered symbols. Different declarations can rename them. The first axis counts rows and the second counts columns.

A map uses `map r in 0..R, c in 0..C { x[r, c] + x[r, c] }`. Each input access must use exactly those coordinates in order. A pointwise callback on a matrix still receives scalar elements. Matrix entries use the same control statements as vector entries. The dynamic result spelling `f32[_]` and `slice` are limited to vectors.

### Tensor views

The [current implementation](delivery.md#2d-read-only-tensor-views) supports read-only contiguous views in owning host entries. A [complete example](../../../examples/host/window.lam) uses this form.

```rust
let window = x.slice(start..end)?;
let cpu = Cpu::new()?;
cpu.run(twice, &window)
```

The range is half-open. Both endpoints are required. Use a u32 literal, a u32 parameter, a loop counter, the entry dimension or a tensor's `len()`. The host checks `start <= end <= x.len()` and byte addressability. Typed f32 slices preserve alignment. A nested range is relative to its immediate parent. An empty view is legal. The view borrows the original storage and records a range without copying tensor data. A dispatch may still require an ordinary placement transfer.

A view can be passed by shared reference to a map, zip or borrowed helper. The callee binds its own dimension to the view length. All tensor arguments sharing that dimension must agree, even unused arguments. Use `Result<f32[_]>` on an owning entry when the length of the returned tensor depends on the range. The underscore does not introduce a dimension name. `Result<f32[N]>` requires the original input length. Both forms return an owned value.

A view cannot be returned, assigned to, or used to initialize a mutable binding. The owner cannot be reassigned while any view of it is in scope. The current checker ends a borrow at the end of its lexical block. Use a map to create an independent result.

Keep host descriptor slicing such as `&cores[0..4]` separate from tensor element access. Initially allow descriptor indexing and slicing only with established bounds, as in [the guarded core selection](programs.md#choosing-cpu-resources). Use a fallible library call for dynamic ranges. Kernel indexing such as `x[i]` reads an element. Host tensor indexing must never cause an implicit scalar transfer. Use `read_one(&window)?` to read exactly one element.

Later, allow `x.reshape([rows, cols])?` only when element count and layout permit a view. Make materializing an independent contiguous tensor explicit with `x.contiguous()?`. Defer general striding, negative steps and indexing overloads. A future `x.split_at_mut(k)?` can lend two exclusive ranges only after the [replica coherence tests](review.md#can-two-disjoint-writes-lose-data) pass. Freeze the parent until both ranges and their jobs are released.

### Data shared between targets

```rust
enum Kind { Number, Plus, Star, End }

struct Token {
    kind: Kind,
    start: u32,
    len: u32,
}
```

A portable record is a finite, acyclic collection of fixed-width scalar fields, fieldless enums and other portable records. No pointers, dynamic collections or implicit references cross a dispatch. A fieldless enum has a checked `u32` discriminant in declaration order starting at zero. Pattern matching is exhaustive. Payload enums initially stay on the host.

The external representation of `Token` is three little-endian 32-bit words at byte offsets 0, 4 and 8. In general use declaration order, natural scalar alignment, explicit zero padding and a stride rounded to record alignment. Exclude platform-sized integers and native booleans from this representation. Lower to scalar buffer fields or pack and unpack when backend storage rules differ. Record the chosen physical layout in the manifest. Never reinterpret host compiler struct bytes without a layout check. Structure-of-arrays is an internal optimization only when every observer sees the declared layout.

## Kernel forms

### Value kernels

The default tensor parameter is a shared read. A kernel header describes the per-dispatch buffer role. Host calls pass `&x` for read buffers and `&mut y` for writable ones. Scalar launch arguments are copied. Optional `act`, `weight` and `meta` preserve semantic roles for scheduling. A `state` parameter is a mutable borrow. A returned tensor is always a fresh logical value. Explicit `out` and `scratch` belong to the existing buffer form.

```rust
kernel split_sign(x: f32[N]) -> (f32[N], f32[N]) {
    map i in 0..N {
        let v = x[i];
        (max(v, 0.0), max(-v, 0.0))
    }
}
```

Each map axis contributes one dimension in source order. The output shape must match the Cartesian product exactly. Flatten for an existing 1D domain only when the index computation and shape product are valid. A final tuple writes one element to each result. Every path produces all fields. The [runnable host example](../../../examples/host/split_sign.lam) binds both fields with `let (positive, negative) = cpu.run(split_sign, &x)?;`. A map may use immutable scalar locals, `+`, `*`, `/`, unary minus, `max`, `rsqrt`, `clamp` and `silu`.

The [implemented form](delivery.md#2d-row-reductions) supports a row axis, a column axis, `sum` and an explicit column-count conversion such as `f32(C)`. Group axes and inline region syntax remain proposals. Each result has either the full domain shape or the shape with the last axis removed. A row result must be independent of the column index after reductions and uses the existing single-leader store. An inline row expression needs a declared result shape to distinguish row and element results. Supply it via a typed region callback binding such as `let sums: f32[R] = reduce_rows ...;` where the pattern carries the type. A named kernel gets the shape from its return type. No implicit choice between a row and a full result is allowed.

### Buffer kernels and adapters

Keep existing `map`, `reduce_rows`, `block`, descriptors, `schedule`, codecs and explicit buffer roles. A synchronous dispatch of a buffer kernel returns unit. The caller passes arguments in the declared ABI order. The [checked adapter](delivery.md#3a-checked-buffer-calls) accepts the following call in an owning host entry.

```rust
fn main(x: f32[N]) -> Result<f32[N]> {
    let cpu = Cpu::new()?;
    let mut y = zeros::<f32>(N)?;
    cpu.run(rectify_into, &x, &mut y, u32::try_from(N)?)?;
    Ok(y)
}
```

The call requires a proof that both buffers cover `0..n`, that the writes are independent, and that the access roles are accurate. An inferred precondition can become a host check. For opaque code, use an audited adapter with explicit shape, alias, initialization and lifetime obligations, or require an unsafe call. A role annotation alone cannot certify a raw kernel. See [ABI lowering](execution.md#abi-lowering).

For a [whole-buffer state update](delivery.md#3b-whole-buffer-state-updates), declare `state x: f32` and call `cpu.run(add_bias_inplace, &mut y, bias, u32::try_from(N)?)?;`. The state kernel reads and replaces the current element. The binding must be mutable and free of live views.

A [state kernel with shared inputs](delivery.md#3c-shared-inputs-and-mutable-state) can place `state` anywhere among `act` parameters. Write `cpu.run(accumulate, &x, &y, &mut acc, gain, N)?;` for two inputs followed by the state. Shared inputs may refer to the same owner. The state requires a distinct owner. All buffers must have length `N`.

### Family-specific kernels and blocks

A [checked pointwise block](delivery.md#3d-checked-block-grids) can declare `grid (ceil_div(n, 128), 1, 1);` before `block` in a host module. The denominator must equal the scheduled thread count. Write the lane index as `bid_x() * bdim_x() + tid_x()` and guard its store with `lane_if (i < n)`. The [ReLU example](../../../examples/host/block_relu.lam) runs on Keel or Metal. Use `laminar host` for this syntax.

The [matrix form](delivery.md#3e-matrix-blocks-and-fixed-local-arrays) takes rows and columns as separate u32 parameters. Use `zeros::<f32>(R, C)?` for a full matrix output and `cpu.run(tile_relu, &x, &mut y, R, C)?;` to fill it. Grid X indexes columns. Grid Y indexes rows. Guard both coordinates before forming the flat row-major index. The [tiled example](../../../examples/host/tile_relu.lam) uses a fixed `local scratch: [f32; 2];` array. A constant slot index must be in bounds and the lane must write the slot before reading it.

The [transpose example](delivery.md#3f-shared-tiles-and-transpose) declares one `shared` array for the workgroup. Every lane reaches `sync(cta, shared);` between the guarded write and the guarded read. The input shape is `f32[R, C]` and the result is `f32[C, R]`. Allocate the destination with `zeros::<f32>(C, R)?` and pass the input extents `R, C` to `run`.

The [matrix product](delivery.md#3g-tiled-matrix-multiplication) takes `a: f32[M, K]` and `b: f32[K, N]`. Allocate `zeros::<f32>(M, N)?` and pass `M, N, K` to `run`. The compiler tracks these axes by name even if all three counts happen to be equal. You can map over each operand separately and use the result with other matrix operations.

In a [shared block](delivery.md#3h-checked-shared-blocks), use `let` bindings for coordinates and constant strides for shared arrays. Guard global accesses on both axes. Put `sync(cta, shared)` outside the guard so every lane reaches it. Use `for_uniform pass in 0u..2u` for two passes over the same tile. A fixed loop can run one through eight times. Transposes and reductions over K require square tiles.

Infer target requirements from the body. The family labels in target attributes are static metadata and do not create executor objects. Use an optional `#[target(cpu)]` or `#[target(gpu)]` attribute when a kernel requires a stricter deployment contract. CPU maps can use vectorization, cache tiling and worker partitioning. GPU blocks can use shared memory, subgroup operations and tensor instructions subject to target checks. The plain `kernel` form remains available to every backend that implements its requirements. A CPU implementation of block operations must preserve barriers and collective results.

```rust
#[target(gpu)]
kernel bins<N: dim, K: dim>(
    meta ids: u32[N], state counts: u32[K], param n: u32, param k: u32,
) {
    grid (ceil_div(N, 256), 1, 1);
    block {
        let i: u32 = bid_x() * bdim_x() + tid_x();
        lane_if (i < n) {
            let bin: u32 = ids[i];
            lane_if (bin < k) {
                atomic_add(global, counts[bin], 1u);
            }
        }
    }
    schedule { threads: 256 }
}
```

The histogram above proposes a wider contract for atomics and data-dependent addresses. The [launch rules](execution.md#abi-lowering) require explicit grid information for raw blocks. An adapter binds `n = N` and `k = K`, verifies index widths and requires zeroed counts so no counter can exceed `N`. The explicit scalar parameters keep the block ABI visible.

### Scheduling one kernel for both families

Leave an existing kernel's `schedule` intact. A host can derive a configured executor with ordinary library values. The original handle stays unchanged.

```rust
kernel scale(x: f32[N], a: f32) -> f32[N] {
    map i in 0..N { a * x[i] }
}

fn compare(cpu: &Cpu, gpu: &Gpu, x: &f32[N], a: f32) -> Result<(f32[N], f32[N])> {
    let c = cpu.with(grain(4096), vec_bytes(16))?;
    let g = gpu.with(threads(256))?;
    Ok((c.run(scale, x, a)?, g.run(scale, x, a)?))
}
```

The CPU executor groups adjacent elements into tasks with a preferred size of 4,096 elements. Each 16-byte vector holds four f32 values. Handle short tails with masking or a scalar loop. The GPU executor uses 256 threads per workgroup and guards the last group.

Options are typed, constant schedule values. Reject duplicates, family mismatches and conflicts with fixed kernel requirements before submitting. Apply compatible settings to the named dispatch, then fill unspecified fields from its default schedule. Keep schedule inputs in the variant cache key. A configured executor rejects a multi-operation callback until per-operation settings can be expressed unambiguously.

### Control flow inside a kernel

Retain the existing block control constructs. For a bounded data-dependent walk, use an ordinary range and `break`. This fragment scans up to `end` or a zero byte under the precondition `start <= end <= bytes.len()`.

```rust
let mut p = start;
for i in 0..end - start {
    if bytes[p] == 0u { break; }
    p = p + 1u;
}
```

For algorithms that require convergence, the library helper `require_done(done)` reports exhaustion through a checked failure intrinsic after the loop. Recheck the condition even when the budget is zero. This avoids a special loop-limit keyword. Host `while` has no mandatory limit. Compile-time `while` retains the evaluator's fuel budget.

Start with lane-only exits. A `break` exits the innermost loop and `continue` begins the next iteration. A lane-dependent `match` arm is divergent. A loop containing a collective needs uniform conditions, exits and back-edges. A failing lane must never exit past a pending workgroup barrier. Targets lacking a safe error path must reject that kernel.

## Safety boundary

Checked code must preserve bounds, initialization, access exclusivity, lifetime, valid layout and synchronization. A proof may be static or an explicit runtime check. For scatter writes, require an injectivity proof, a checked permutation, a permitted atomic operation or a documented unsafe obligation. An index bounds check alone cannot prove race freedom.

An unsafe block can authorize a raw access or a call to an unsafe adapter. Record the source location, operation and obligations in the plan. Require a local safety explanation for reviewed library adapters. Safe wrappers check everything they can at entry. External callers must uphold any remaining stated preconditions.

Consider a host function with a `gpu: Gpu` parameter and a foreign gather that reads an opaque index table. The adapter checks the table length, types, layout and destination capacity. The caller must establish that every index is valid. Keep that assumption visible at the call.

```rust
// The checked partition builder produced these indices for this input.
unsafe { gpu.run(foreign_gather, &input, &indices, &mut output) }?;
```

This authorization covers only the named call. A safe caller needs a proof that the builder has run and the indices have stayed unchanged. Otherwise its own interface must carry the obligation. Hiding the call inside a helper cannot erase that requirement.

Unsafe code does not authorize cross-device function calls, uninitialized safe results, invalid barriers, unsupported instructions or skipping backend audit. The compiler cannot prove facts hidden inside foreign code. Report those facts as trusted obligations separately from verified properties.
