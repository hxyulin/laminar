# Parallel operations on CPU words

The [CPU library](../../../crates/laminar-core/src/lang/host/parallel.rs) operates on flat slices of unsigned 32-bit words. Each call returns owned vectors and reports failures as `Result<_, String>`. The executor controls the worker budget. The runtime reuses the [range workers](../../../crates/laminar-core/src/lang/host/chunks.rs) and small inputs run on the calling thread. Standalone Rust uses [scoped threads](../../../crates/laminar-core/src/lang/host/rust_chunks.rs). These methods run on the CPU and never open a GPU.

```rust
use laminar_core::lang::host::Cpu;

fn example() -> Result<(), String> {
    let cpu = Cpu::with_threads(4)?;
    let words = [9, 4, 9, 2];
    let flags = [1, 0, 1, 0];
    let (kept, rejected) = cpu.stable_partition(&words, &flags)?;
    assert_eq!(kept, [9, 9]);
    assert_eq!(rejected, [4, 2]);
    assert_eq!(cpu.histogram(&flags, 2)?, [2, 2]);
    assert_eq!(cpu.scatter(&words, &[1, 0, 3, 2])?, [4, 9, 2, 9]);
    assert_eq!(cpu.radix_sort(&words)?, [2, 4, 9, 9]);
    assert_eq!(cpu.unique(&words)?, [9, 4, 2]);
    assert_eq!(cpu.segmented_scan(&words, &flags, true)?, [9, 13, 9, 11]);
    assert_eq!(cpu.segmented_scan(&words, &flags, false)?, [0, 9, 0, 9]);
    Ok(())
}
```

## Use from Laminar

The [vocabulary example](../../../examples/host/vocabulary.lam) collects distinct bytes, then sorts them. Run `laminar host examples/host/vocabulary.lam --input '"banana"'` to get `[97,98,110]`.

```rust
fn main(src: u8[N]) -> Result<u32[_]> {
    let mut keys = Vec::new();
    let mut i = 0;
    let cpu = Cpu::new()?;
    while i < src.len() {
        keys.push(src[i])?;
        i = i + 1;
    }
    keys = cpu.unique(&keys)?;
    keys = cpu.radix_sort(&keys)?;
    Ok(keys)
}
```

Sequential Laminar programs support `radix_sort`, `unique`, `histogram`, `scatter`, `segmented_inclusive_scan` and `segmented_exclusive_scan` on word vectors. A histogram takes a literal bin count. The two segmented operations accept the values and flags as borrowed arguments. The result may replace an input variable after the call succeeds. Two-vector partition and key-payload sorting are available through the Rust API.

## Contracts

Input lengths must fit in `u32`. Every second slice must have the same length as the first. An empty input produces empty vectors, except for a histogram with a positive bin count. A failure withholds the entire result. Error positions are zero-based input indices.

| Method | Behavior |
| --- | --- |
| `stable_partition(values, flags)` | Return two vectors, selected first. Each flag must be one or zero. Preserve order within both outputs. |
| `histogram(keys, bins)` | Count repeated keys in the half-open range `0..bins`. A zero bin count accepts only empty input. The dense output has exactly `bins` words. The caller should bound this allocation when the count comes from external input. |
| `scatter(values, destinations)` | Set `output[destinations[i]] = values[i]`. Require a permutation. Reject the first out-of-range destination or repeated destination in source order. |
| `radix_sort(keys)` | Sort unsigned keys in ascending order. |
| `radix_sort_pairs(pairs)` | Sort `(key, payload)` pairs by unsigned key. Preserve payload order on ties. |
| `unique(values)` | Return each distinct word once in order of first appearance. Equal words may be far apart. |
| `segmented_scan(values, heads, inclusive)` | Index zero starts a segment. Each one starts another segment at that element. Each zero continues the current segment. Both modes check every sum, including the final addition. Consecutive starts create single-element segments. |

## Parallel safety

Partition and radix sort use the same redistribution pass. Each worker counts the keys in its input range. The caller reserves disjoint output slices by bin, then by source range. Workers fill their own slices in source order. Four stable passes from the least significant byte to the most significant byte sort all 32 bits. To find unique values, the library sorts source indices by their keys and retains only the first index of each group.

Histogram bins use atomic increments. No bin can exceed the input length. Scatter uses atomic minimum to identify the earliest source index for each destination. After the workers join, the caller checks that every source owns its destination. Equal input and output lengths make this one-to-one assignment a permutation. Workers then gather the values into disjoint output ranges.

A segmented scan computes two facts for each range. It records whether any segment starts there and the total after its last start. Without a start, the range extends the preceding sum. With a start, the trailing total replaces that sum. A second pass uses the resulting carries and detects the first overflowing addition, including one hidden by a later reset.

The [conformance tests](../../../crates/laminar-core/tests/host_parallel.rs) compare multiple worker budgets and exercise cross-range ties, conflicting destinations, the last histogram bin, empty input and overflow. Run `cargo test -p laminar-core --test host_parallel` to repeat them.
