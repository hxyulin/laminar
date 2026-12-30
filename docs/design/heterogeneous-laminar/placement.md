# Automatic placement for integer entries

A Rust caller can opt into [whole-entry placement](../../../crates/laminar-runtime/src/host/placement.rs) between two compiled integer plans. Declare both entries in the same Laminar module. One must use only CPU stages and the other only Metal GPU ordinal zero. Both adapters must already be open. Calling either executable directly keeps its original placement.

```lam
kernel widen(x: u8[N]) -> u32[N] {
    map i in 0..N { u32(x[i]) }
}

fn on_cpu(src: u8[N]) -> Result<u32[N]> {
    let cpu = Cpu::new()?;
    cpu.run(widen, &src)
}

fn on_gpu(src: u8[N]) -> Result<u32[N]> {
    let gpu = Gpu::new(0)?;
    gpu.run(widen, &src)
}
```

The following Rust example uses illustrative costs. Supply your own estimates for the complete entry. The two cost slots always follow the order of the executables passed to `new`.

```rust
use laminar_core::lang::host::IntTensor;
use laminar_runtime::host::{IntegerCosts, IntegerPlacement, IntegerPlanCache};

fn run(module: &str, input: &IntTensor) -> anyhow::Result<IntTensor> {
    let mut cache = IntegerPlanCache::new(2);
    let cpu = cache.compile(module, "on_cpu")?;
    let gpu = cache.compile(module, "on_gpu")?;
    let placement = IntegerPlacement::new(&cpu, &gpu)?;
    let costs = [
        Some(IntegerCosts {
            startup_ns: 500,
            compute_ns_per_element: 20,
            transfer_ns_per_byte: 0,
            max_bytes: 128 << 20,
        }),
        Some(IntegerCosts {
            startup_ns: 20_000,
            compute_ns_per_element: 2,
            transfer_ns_per_byte: 1,
            max_bytes: 256 << 20,
        }),
    ];
    let (choice, result) = placement.run(input, &[], costs)?;
    eprintln!("{choice}");
    Ok(result)
}
```

Keep the handles and placement across calls to reuse compilation. Use `placement.choose(len, costs)` to inspect an estimate without dispatching. Pass `None` in a cost slot to exclude that device for a call. If only one executable can be compiled, call it directly.

## Equivalence and selection

[The checker](../../../crates/laminar-core/src/lang/host/integer/optimization.rs) compares the entire canonical module, the entry parameters including names and dimensions, and the result and validator. Each stage must use the same kernel declaration or primitive with identical vector slots, mask, scalar arguments and offset tracking. The entry names, local names and placement may differ. The checker rejects mixed-device entries and entries without dispatches. Rust callers can check parsed programs with `IntegerProgram::check_placement_pair` before opening devices.

For each eligible plan the estimate is `startup_ns + input_len * compute_ns_per_element + transfer_bytes * transfer_ns_per_byte`. Include queue delay in startup. Ties favor the first argument. The choice records the device, estimate, storage, transfer count and any reason for excluding the other plan. If neither fits, the error gives both reasons.

Logical tensor estimates reserve each compacted vector at its input capacity. CPU charges all result slots, the input, validator offsets and the largest per-stage staging or scan scratch. Metal charges peak device buffers, including scan group sums and deferred status. It also checks the adapter's per-buffer limit. Transfer counts include staged Metal tensor uploads and readbacks. The bounded Metal path charges its final count, both status buffers and any source-offset readback. CPU has no Metal transfers. These estimates exclude allocator overhead, driver storage, compiled code, worker metadata and host storage outside the selected device. They do not predict physical memory traffic on unified memory.

The selected plan runs once. If it fails, `error.downcast_ref::<PlacementChoice>()` recovers the decision and any original typed diagnostic remains available. [Tests](../../../crates/laminar-runtime/tests/host_placement.rs) exercise explicit placement, mismatched entries, limits, stable ties, CPU and Metal results and original byte locations.
