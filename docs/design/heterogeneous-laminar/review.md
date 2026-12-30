# Design review before implementation

[Overview](README.md) · [First executable slice](delivery.md#first-executable-slice) · [Language](language.md) · [Execution](execution.md)

**Recommendation.** The [concrete helper checkpoint](delivery.md#2a-concrete-scalar-helpers) runs on CPU and Metal. Keep the same inlining and placement rules as the language grows. Require a second useful scalar type before committing to generic syntax as a stable part of Laminar.

The [first program](delivery.md#first-executable-slice) tests the boundary between host control and portable arithmetic. The following program tests the proposed upper limit for generics in the first round.

```rust
fn square_value<T: Copy + Mul<Output = T>>(x: T) -> T {
    x * x
}

kernel squares(x: f32[N]) -> f32[N] {
    map i in 0..N { square_value(x[i]) }
}
```

The same operation also has a useful concrete spelling, `fn square_value(x: f32) -> f32 { x * x }`. Both should lower to the same multiply with the same argument types. With only one legal type the concrete helper is shorter and equally expressive. Measure reuse again when a second type has defined arithmetic on both backends.

## Which Rust features earn their place?

| Keep | Why | Limit |
| --- | --- | --- |
| `let`, `fn`, tail expressions and `Type::method` | Use the same vocabulary for construction and helpers | Keep `kernel` for a dispatchable unit |
| Moves, `&` and later `&mut` | Distinguish reuse from giving up a resource | Scoped borrows with no user lifetime parameters |
| `Result<T>` and `?` | Discovery and execution can fail at different calls | One host error type. No propagation inside a lane |
| `Copy`, `Add`, `Sub`, `Mul`, `Div`, `Neg` | Check a generic body from its signature | One scalar parameter and fixed output equality |
| Closures after named calls work | Express a one-off map and capture a scalar | Static specialization and no escaping captures |

Keep constructor names, scheduling options, queues and topology selectors in libraries. Recognize operations by their resolved declarations. Reserve no keywords for CPU or GPU placement. Leave user-defined traits, general `impl`, trait objects, arbitrary associated types, lifetime inference across functions and async syntax outside this proposal's first stages.

## What could break the design?

### Can an existing helper change meaning?

The [module parser](../../../crates/laminar-core/src/lang/parser/mod.rs) routes functions through the [current helper parser](../../../crates/laminar-core/src/lang/v2/parse.rs). An ordinary function is classified as inline there. The parser expects `(` immediately after its name. A generic function, a borrowed tensor and a result type each exercise a missing part of this path.

Parse the signature and body once. Resolve ordinary calls before choosing host or inline lowering. Require an explicitly selected host entry in the embedding. A legacy helper called `main` must keep working in a kernel-only build. Parse `?` as a postfix operator and `>>` in nested type arguments as closing brackets in type context. Test `Result<Vec<u32>>`, the nested `Mul` bound, bit shifts, old generic exports and ordinary comparisons in the same fixture. Preserve existing AST meaning, formatted text and kernel ABI for legacy inputs.

### Does a bound actually constrain the body?

| Change to the example | Required behavior |
| --- | --- |
| Remove `Copy` | Diagnose the second consumption of `x`, even with only f32 callers |
| Remove `Mul<Output = T>` | Diagnose the missing operation at `*` |
| Return a different output type or multiply unlike types | Reject without guessing a cast or an implementation |
| Pass a whole tensor | Reject and point to the elementwise map |
| Load a storage format promoted to f32 | Resolve the operation on f32 and preserve the declared store conversion |
| Define a different function called `run` | Resolve it ordinarily. Grant no dispatch or access permissions |

A generic helper is checked once against its bounds. A separate specialization check verifies target support. For a second type, try `u32` multiplication with a specified overflow policy. Replacing f32 input storage with bf16 while still computing in f32 would exercise only one implementation. Keep existing dtype templates responsible for storage formats. A scalar arithmetic bound carries no promise about layout, vectorization or hardware support.

### Where does shape checking end?

For a call with two `f32[N]` inputs, bind the first length and check the second before allocation or submission. For independent lengths `N` and `M`, a body mapping over `N` cannot assume `y[i]` is valid for `y: f32[M]`. Reject that access until a sufficient constraint is present. For the first map accept only reads at the current index. A stencil such as `x[i + 1]` requires its own boundary rule.

A fresh output permits a simple coverage proof. Each valid index writes exactly once. The empty map produces an empty result with no launch. Keep an in-place operation separate until there is a checked exclusive borrow and an explicit policy for failed writes.

### Can a valid length still loop forever?

The [scalar map lowering](../../../crates/laminar-core/src/dsl/scalar_ir/lower.rs) uses a [u32 grid-stride loop](../../../crates/laminar-core/src/dsl/block_dsl.rs). The [scalar bound evaluator](../../../crates/laminar-core/src/dsl/scalar_ir/mod.rs) also has wrapping arithmetic. Checking the final length alone cannot establish safety for the proposed host adapter.

Consider `N = 4_294_967_295` and one block of 256 threads. Lane zero reaches `4_294_967_040`. The next u32 increment wraps to zero and repeats the work. A different geometry of 16,777,216 blocks of 256 makes the stride itself wrap to zero. These are arithmetic counterexamples for the loop form. They do not establish which geometries a live backend selects.

For nonempty work compute the stride `S = grid_x * threads` in checked u64. Validate the backend geometry and require `0 < S <= u32::MAX` and `N - 1 + S <= u32::MAX` before using this loop. Every participating index is at most `N - 1`, so this also bounds its final increment. Check byte counts and intermediate products independently. Skip empty work before subtracting one. Reject unsupported sizes or use a separately verified wider or guarded loop. Test these cases with a launch planner without allocating huge tensors.

### Who owns an executor after failure?

Borrow for `run`. Move for `split_at` and `combine`. A failed consuming call also consumes its inputs. Capability queries help avoid unsupported requests but cannot guarantee that a later allocation succeeds. If applications need to retry with the same handle, revisit a recoverable split error that returns ownership before stabilizing this API.

A tempting shortcut is to let a temporary configured executor disappear after `gpu.with(opts)?.submit(k, x)?`. A pending job still depends on that configuration. Initially require a named configured view that stays alive through the join. Reject moving the underlying GPU before then.

### What happens when the second submission fails?

In the [hybrid example](programs.md#a-complete-hybrid-program), the GPU can be running when CPU submission fails. The error exit of `?` must drain the GPU job before releasing its input. The same rule applies if the first join fails while the second job is live. A normal return with an outstanding job is a compile error. Force each failure independently and check the exact release order with a fake executor. Keep [cleanup](execution.md#failure-and-cleanup) an explicit part of host lowering.

### Can two disjoint writes lose data?

Start with `[0, 0, 0, 0]` on two devices. The CPU updates the left half to ones. The GPU updates the right half to twos. Both writes are disjoint. Copying the last completed whole replica back loses one update. The required result is `[1, 1, 2, 2]` in either completion order.

Start with whole-allocation exclusion. Allow read-only [views](language.md#tensor-views) first. Concurrent mutable slices require either a shared coherent backing with the required fences or tracking and merging dirty ranges. Reject the operation where neither is available. A borrow checker alone cannot prove replica coherence.

### Can a faster plan change values?

Store `1.0 + 1.0 / 256.0` to bf16 using round-to-nearest ties-to-even, reload as f32 and subtract one. The answer is zero. Eliminating the rounding step leaves `1.0 / 256.0`. A fused implementation must preserve the conversion under this policy. Compare the reference and optimized plans at the bit level for this case. Keep fusion outside the first milestone.

## Decision before coding

Proceed with the [synchronous acceptance cases](delivery.md#first-executable-slice) as the proposed implementation boundary. Review the typed plan, one diagnostic for every rejected construct and the unchanged legacy fixtures before extending it. The first follow-up decision is whether the closed operator bounds justify their complexity across two concrete types. Jobs, mutable views, partitioning and compiler bootstrapping each have independent acceptance criteria.
