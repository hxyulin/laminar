//! Native checks for BlockIR memory operations, independent of GPU drivers.
#![cfg(feature = "keel")]

use laminar_core::lang::parse_lam_single;
use laminar_keel::KeelJitRuntime;

const THREADS: usize = 32;

fn check(body: &str, expected: &[usize]) -> anyhow::Result<()> {
    let source = format!(
        "kernel transfer(act x: u32, out y: u32) {{
            block {{ {body} }}
            schedule {{ threads: {THREADS}; }}
        }}"
    );
    let program = parse_lam_single(&source)?;
    let (block, _) = laminar_core::dsl::try_lower_to_block_ir(&program).expect("block kernel")?;
    assert_eq!(block.launch.block_dim, [THREADS as u32, 1, 1]);
    let input: Vec<_> = (0u32..512)
        .flat_map(|i| (0x8070_6001 + 0x0001_0101 * i).to_ne_bytes())
        .collect();
    let mut wanted = vec![0x55; 16 + 4 * expected.len() + 16];
    for (i, &index) in expected.iter().enumerate() {
        wanted[16 + 4 * i..20 + 4 * i].copy_from_slice(&input[4 * index..4 * index + 4]);
    }
    for optimize in [false, true] {
        let mut rt = KeelJitRuntime::with_optimize(optimize)?;
        rt.compile_and_load(&program)?;
        let mut x = input.clone();
        let mut y = vec![0x55; wanted.len()];
        rt.launch("transfer", &mut [&mut x, &mut y[16..]], &[], [1; 3])?;
        assert_eq!(y, wanted, "{body} with optimize={optimize}");
        assert_eq!(x, input);
    }
    Ok(())
}

#[test]
fn copy_reads_and_writes_the_full_byte_count_before_the_next_phase() -> anyhow::Result<()> {
    for width in [1, 2, 4] {
        let expected: Vec<_> = (0..THREADS)
            .rev()
            .flat_map(|i| (0..width).map(move |j| 16 * i + j))
            .collect();
        let bytes = 4 * width;
        check(
            &format!(
                "shared tile: [u32; 128];
                 let i = tid_x();
                 async_copy(tile[4u * i], x[16u * i], {bytes}, align=static({bytes}));
                 async_commit();
                 async_wait(0);
                 sync(cta, shared);
                 lane_for j in 0u..{width}u {{
                     y[{width}u * i + j] = tile[(31u - i) * 4u + j];
                 }}"
            ),
            &expected,
        )?;
    }
    Ok(())
}

#[test]
fn vectors_keep_all_components_across_phases_and_memory_spaces() -> anyhow::Result<()> {
    let expected: Vec<_> = (0..THREADS).rev().flat_map(|i| 4 * i..4 * i + 4).collect();
    check(
        "shared tile: [u32; 128];
         let i = tid_x() * 4u;
         let v = vec_load<u32x4>(x, i);
         vec_store<u32x4>(tile, i, v);
         sync(cta, shared);
         lane_if i < 128u {
             let w = vec_load<u32x4>(tile, 124u - i);
             vec_store<u32x4>(y, i, w);
         }",
        &expected,
    )
}

#[test]
fn nested_vector_loads_and_uniform_values_reach_every_lane() -> anyhow::Result<()> {
    let expected: Vec<_> = (0..THREADS)
        .flat_map(|i| (8 * i..8 * i + 8).chain(8..16))
        .collect();
    check(
        "let fixed = vec_load<u32x8>(x, 8u);
         let i = tid_x();
         vec_store<u32x8>(y, i * 16u, vec_load<u32x8>(x, i * 8u));
         vec_store<u32x8>(y, i * 16u + 8u, fixed);",
        &expected,
    )
}

#[test]
fn local_vectors_keep_assignment_aliases_and_extracts() -> anyhow::Result<()> {
    let expected: Vec<_> = (0..THREADS).flat_map(|i| [63 - 2 * i, 2 * i]).collect();
    check(
        "let i = tid_x() * 2u;
         lane_if i < 64u {
             local scratch: [u32; 2];
             vec_store<u32x2>(scratch, 0u, vec_load<u32x2>(x, i));
             let original = vec_load<u32x2>(scratch, 0u);
             let mut pair = original;
             pair = vec_load<u32x2>(x, 62u - i);
             y[i] = vec_extract<u32>(pair, 1);
             y[i + 1u] = vec_extract<u32>(original, 0);
         }",
        &expected,
    )
}
