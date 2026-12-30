//! The tile shape belongs to the checked block, not to the input storage.
use laminar_core::lang::host::{CpuMap, HostProgram, MatrixRef, Stage};

const TILE: &str = include_str!("../../../examples/host/tile_relu.lam");

#[test]
fn tiled_blocks_round_trip_and_validate_the_physical_launch() -> anyhow::Result<()> {
    let p = HostProgram::parse(TILE, "main")?;
    assert_eq!(p.to_string(), TILE);
    let ir = p.ir();
    assert_eq!(ir.tile(), Some([16, 8]));
    assert_eq!(ir.block_threads(), Some(128));
    assert!(ir.plan_for(297).is_err());
    let shape = [9, 33];
    let launch = ir.plan_matrix_for(shape)?;
    assert_eq!(launch.block, [16, 8, 1]);
    assert_eq!(launch.grid, [3, 2, 1]);
    assert_eq!(launch.bytes_per_buffer, 297 * 4);
    let cpu = CpuMap::compile(ir)?;
    let input: Vec<_> = (-120_i16..177).map(f32::from).collect();
    let expected: Vec<_> = input.iter().map(|v| v.max(0.)).collect();
    let stage = |grid, axes| cpu.execute_many(grid, &[&input], &[], axes);
    assert!(cpu.execute(launch, &[&input], &[]).is_err());
    assert!(stage(launch, [33, 9]).is_err());
    assert!(stage(launch, [9, 34]).is_err());
    let mut wrong = launch;
    wrong.block = [128, 1, 1];
    assert!(stage(wrong, [9, 33]).is_err());
    wrong = launch;
    wrong.grid.swap(0, 1);
    assert!(stage(wrong, [9, 33]).is_err());
    assert_eq!(stage(launch, [9, 33])?[0], expected);
    let exec = p.compile()?;
    let matrix = MatrixRef {
        shape,
        data: &input,
    };
    assert_eq!(exec.run_matrices(&[matrix], &[], &[])?, expected);
    for shape in [[0, 0], [0, 7], [7, 0]] {
        assert_eq!(exec.plan_matrix(shape)?.grid[0], 0);
        let empty = MatrixRef { shape, data: &[] };
        assert_eq!(exec.run_matrices(&[empty], &[], &[])?, Vec::<f32>::new());
    }
    Ok(())
}

#[test]
fn reject_incomplete_tile_proofs_and_wrong_buffer_shapes() {
    for (from, to) in [
        ("ceil_div(cols, 16)", "ceil_div(rows, 16)"),
        ("ceil_div(rows, 8)", "ceil_div(rows, 7)"),
        ("ceil_div(rows, 8)", "1"),
        ("[16, 8, 1]", "[8, 16, 1]"),
        ("[16, 8, 1]", "[16, 8, 2]"),
        ("16", "0"),
        ("16", "129"),
        ("* 8u", "* 7u"),
        ("+ tid_y()", "+ tid_x()"),
        ("bid_y()", "bid_x()"),
        ("row < rows && ", ""),
        (" && col < cols", ""),
        ("row < rows", "row <= rows"),
        ("col < cols", "col < rows"),
        ("row * cols + col", "col * rows + row"),
        ("row * cols + col", "row * rows + col"),
        ("row * cols + col", "row * cols + col + 1u"),
        ("x[i]", "x[col]"),
        ("scratch[0u] = x[i];", ""),
        ("scratch[1u] = max", "scratch[2u] = max"),
        ("scratch", "row"),
        ("zeros::<f32>(R, C)", "zeros::<f32>(C, R)"),
        ("zeros::<f32>(R, C)", "zeros::<f32>(R)"),
        ("&mut y, R, C", "&mut y, C, R"),
        ("&mut y, R, C", "&mut y, R"),
        ("&x, &mut y", "&y, &mut y"),
        ("[R, C]", "[R]"),
    ] {
        let bad = TILE.replace(from, to);
        assert_ne!(bad, TILE);
        assert!(HostProgram::parse(&bad, "main").is_err(), "accepted {bad}");
    }
}

#[test]
fn checked_axis_conversions_and_blocks_without_scratch() -> anyhow::Result<()> {
    let source = TILE
        .replace("local scratch: [f32; 2];", "")
        .replace("scratch[0u] = x[i];", "")
        .replace("scratch[1u] = max(scratch[0u], 0.0);", "")
        .replace("y[i] = scratch[1u];", "y[i] = x[i];")
        .replace(
            "&mut y, R, C",
            "&mut y, u32::try_from(R)?, u32::try_from(C)?",
        );
    let p = HostProgram::parse(&source, "main")?;
    let canonical = p.to_string();
    assert_eq!(
        HostProgram::parse(&canonical, "main")?.to_string(),
        canonical
    );
    let m = MatrixRef {
        shape: [2, 2],
        data: &[-1., 2., 3., 4.],
    };
    assert_eq!(p.compile()?.run_matrices(&[m], &[], &[])?, m.data);
    Ok(())
}

#[test]
#[cfg(target_pointer_width = "64")]
fn tile_planning_checks_padded_coordinates_and_flat_addresses_separately() -> anyhow::Result<()> {
    let exec = HostProgram::parse(TILE, "main")?.compile()?;
    let max = u32::MAX as usize;
    for shape in [[max, 1], [1, max], [max, 0]] {
        assert_eq!(exec.plan_matrix(shape)?.len as usize, shape[0] * shape[1]);
    }
    for shape in [[max + 1, 0], [0, max + 1], [65_536, 65_536]] {
        assert!(exec.plan_matrix(shape).is_err());
    }
    let odd = TILE.replace("16", "7").replace('8', "11");
    let other = HostProgram::parse(&odd, "main")?.compile()?;
    for shape in [[max, 1], [1, max]] {
        let error = other.plan_matrix(shape).unwrap_err();
        assert!(error.to_string().contains("wrap"), "{error}");
    }
    Ok(())
}
