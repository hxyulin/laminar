//! Direct stage callers must supply the complete checked contraction geometry.
use laminar_core::lang::host::{CpuMap, HostProgram, MatrixRef};

const SOURCE: &str = include_str!("../../../examples/host/matmul.lam");

#[test]
fn reject_a_forged_launch_or_operand_before_execution() -> anyhow::Result<()> {
    let program = HostProgram::parse(SOURCE, "main")?;
    let ir = program.ir();
    let stage = CpuMap::compile(ir)?;
    let launch = ir.plan_matmul_for([2, 1, 3])?;
    let a = [1., 2., 3., 4., 5., 6.];
    let b = [1., 2., 3.];
    let run = |dispatch, operands: &[&[f32]]| stage.execute_many(dispatch, operands, &[], [2, 1]);
    assert_eq!(run(launch, &[&a, &b])?, [vec![14., 32.]]);
    for operands in [
        &[&a[..5], &b[..]][..],
        &[&a, &b[..2]],
        &[&b[..], &a[..]],
        &[&a[..]],
    ] {
        assert!(run(launch, operands).is_err());
    }
    for inner in [None, Some(0), Some(2), Some(4)] {
        let mut wrong = launch;
        wrong.inner = inner;
        assert!(run(wrong, &[&a, &b]).is_err());
    }
    let mut wrong = launch;
    wrong.grid[0] = 0;
    assert!(run(wrong, &[&a, &b]).is_err());
    assert_eq!(
        run(ir.plan_matmul_for([2, 1, 0])?, &[&[], &[]])?,
        [vec![0.; 2]]
    );
    let input = MatrixRef {
        shape: [2, 3],
        data: &a,
    };
    let exec = program.compile()?;
    for rhs in [
        MatrixRef {
            shape: [3, 2],
            data: &b,
        },
        input,
    ] {
        assert!(exec.run_matrices(&[input, rhs], &[], &[]).is_err());
    }
    Ok(())
}

#[test]
fn product_planning_checks_every_buffer_and_the_padded_inner_axis() -> anyhow::Result<()> {
    let odd = SOURCE.replace("256", "49").replace("16", "7");
    let exec = HostProgram::parse(&odd, "main")?.compile()?;
    let max = u32::MAX as usize;
    for shape in [
        [1, 1, max],
        [max, 1, 1],
        [1, max, 1],
        [65536, 65536, 0],
        [65536, 0, 65536],
        [0, 65536, 65536],
    ] {
        assert!(exec.plan_matmul(shape).is_err(), "{shape:?}");
    }
    let empty = exec.plan_matmul([0, 0, max])?;
    assert_eq!(empty.grid[0], 0);
    let zero_sum = exec.plan_matmul([2, 3, 0])?;
    assert_eq!(zero_sum.grid[0], 0);
    assert_eq!(zero_sum.len, 6);
    Ok(())
}
