// Shared verbatim with standalone Rust. Bind the two logical axes before
// translating a same-coordinate map to the flat pointwise launch ABI.

/// A contiguous row-major matrix. The shape is explicit even for empty data.
#[derive(Clone, Copy, Debug)]
pub struct MatrixRef<'a> {
    /// Row count followed by column count.
    pub shape: [usize; 2],
    /// Exactly rows * columns elements in row-major order.
    pub data: &'a [f32],
}

fn matrix_len(shape: [usize; 2]) -> Result<usize, String> {
    let [rows, cols] = shape;
    if u32::try_from(rows).is_err() || u32::try_from(cols).is_err() {
        return Err(format!(
            "matrix shape {shape:?} contains an axis exceeding u32"
        ));
    }
    let len = rows
        .checked_mul(cols)
        .ok_or_else(|| format!("matrix shape {shape:?} overflows the element count"))?;
    Ok(len)
}

/// Check individual dimensions, element count, byte addressing and grid stride.
pub fn plan_matrix_for(shape: [usize; 2], tile: Option<[u32; 2]>) -> Result<Launch, String> {
    let len = matrix_len(shape)?;
    let Some([x, y]) = tile else {
        return plan_for(len, None).map_err(|error| format!("matrix shape {shape:?}: {error}"));
    };
    if x == 0 || y == 0 || u64::from(x) * u64::from(y) > 1024 {
        return Err("matrix tile must contain 1..=1024 threads".into());
    }
    // The flat index is formed only for active lanes. Each coordinate is
    // formed before the guard, so check the padded extent of each axis too.
    let (len, bytes_per_buffer) =
        checked_layout(len).map_err(|error| format!("matrix shape {shape:?}: {error}"))?;
    let [rows, cols] = shape.map(|v| v as u32);
    let grid = if len == 0 {
        [0, 1, 1]
    } else {
        [checked_groups(cols, x)?, checked_groups(rows, y)?, 1]
    };
    Ok(Launch {
        len,
        bytes_per_buffer,
        inner: None,
        block: [x, y, 1],
        grid,
    })
}

/// Bind an entry's two axes and verify every argument before device work.
pub fn validate_matrices(inputs: &[MatrixRef<'_>], expected: usize) -> Result<[u32; 2], String> {
    if inputs.len() != expected || inputs.is_empty() {
        return Err(format!(
            "expected {expected} matrix inputs, got {}",
            inputs.len()
        ));
    }
    let shape = inputs[0].shape;
    let len = matrix_len(shape)?;
    checked_layout(len).map_err(|error| format!("matrix shape {shape:?}: {error}"))?;
    for (i, input) in inputs.iter().enumerate() {
        if input.shape != shape {
            return Err(format!(
                "matrix input {i} has shape {:?}, expected {shape:?}",
                input.shape
            ));
        }
        if input.data.len() != len {
            return Err(format!(
                "matrix input {i} with shape {shape:?} has {} elements, expected {}",
                input.data.len(),
                len
            ));
        }
    }
    Ok(shape.map(|axis| axis as u32))
}
