//! Both block frontends preserve explicit launch expressions independently of defaults.
use laminar_core::{
    dsl::{BlockKernel, KernelBody},
    lang::{parse_block_kernel_source, parse_lam_single, print_block_kernel_source},
};

#[test]
fn explicit_grid_round_trips_through_both_block_parsers() -> anyhow::Result<()> {
    for grid in [
        "3, 4, 2",
        "ceil_div(cols, 16), ceil_div(rows, 8), 1",
        "cols * (rows / 2), cols + (rows - 1), 1",
    ] {
        let src = format!(
            "kernel copy(param rows: u32, param cols: u32) {{
                grid ({grid},);
                block {{}}
                schedule {{ threads: [16, 8, 1], grid: [9, 8, 7] }}
            }}"
        );
        let program = parse_lam_single(&src)?;
        let KernelBody::BlockKernel(block) = &program.body else {
            panic!("expected block kernel");
        };
        assert!(block.grid_exprs.is_some());
        assert_eq!(block.launch.default_grid, [9, 8, 7]);
        assert_eq!(parse_block_kernel_source(&src)?, **block);

        let formatted = program.to_lam();
        assert!(
            formatted.contains(&format!("grid ({grid});")),
            "{formatted}"
        );
        assert_eq!(parse_lam_single(&formatted)?, program);
        assert_eq!(
            parse_block_kernel_source(&print_block_kernel_source(block))?,
            **block
        );
        let json = serde_json::to_string(block)?;
        assert_eq!(serde_json::from_str::<BlockKernel>(&json)?, **block);
    }
    Ok(())
}

#[test]
fn legacy_block_serialization_omits_an_absent_grid() -> anyhow::Result<()> {
    let block = parse_block_kernel_source("kernel k() { block {} schedule { grid: 4 } }")?;
    let json = serde_json::to_value(&block)?;
    assert!(json.get("grid_exprs").is_none());
    let restored: BlockKernel = serde_json::from_value(json)?;
    assert_eq!(restored.grid_exprs, None);
    assert_eq!(restored.launch.default_grid, [4, 1, 1]);
    Ok(())
}

#[test]
fn duplicate_grid_is_rejected_in_both_frontends() {
    let source = "kernel k() { grid (2,1,1); block {} grid (3,1,1); }";
    let direct = parse_block_kernel_source(source).unwrap_err().to_string();
    let general = parse_lam_single(source).unwrap_err().to_string();
    assert!(direct.contains("duplicate field `grid`"), "{direct}");
    assert_eq!(direct, general);
}
