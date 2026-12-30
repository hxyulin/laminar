// Included alongside matrix.rs in both the host and standalone Rust.

/// Bind `A[M,K]` and `B[K,N]` in kernel argument order M, N, K.
pub fn validate_matmul(inputs: &[MatrixRef<'_>]) -> Result<[u32; 3], String> {
    let [left, right] = inputs else {
        return Err(format!(
            "expected two matrix product inputs, got {}",
            inputs.len()
        ));
    };
    let [m, k] = validate_matrices(std::slice::from_ref(left), 1)?;
    let [other, n] = validate_matrices(std::slice::from_ref(right), 1)?;
    if k != other {
        return Err(format!(
            "matrix product inner dimensions differ: {k} and {other}"
        ));
    }
    checked_layout(matrix_len([m as usize, n as usize])?).map_err(str::to_owned)?;
    Ok([m, n, k])
}

/// Check the input, output and padded tile coordinates independently.
pub fn plan_matmul_for([m, n, k]: [usize; 3], tile: [u32; 2]) -> Result<Launch, String> {
    if tile[0] != tile[1] {
        return Err("matrix product requires a square workgroup".into());
    }
    for shape in [[m, k], [k, n]] {
        checked_layout(matrix_len(shape)?)
            .map_err(|error| format!("operand {shape:?}: {error}"))?;
    }
    let mut launch = plan_matrix_for([m, n], Some(tile))?;
    let k = k as u32;
    if launch.len != 0 {
        checked_groups(k, tile[0]).map_err(str::to_owned)?;
    }
    launch.inner = Some(k);
    if k == 0 {
        launch.grid = [0, 1, 1];
    }
    Ok(launch)
}
