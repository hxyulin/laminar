// Compiled into laminar-core and embedded verbatim in emitted Rust.
// Keep this file self-contained so both paths enforce the same limits.
pub(crate) const BLOCK: [u32; 3] = [256, 1, 1];

/// Launch geometry and output storage for a checked f32 stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    /// Element count in the launch domain, M × N for a product.
    pub len: u32,
    /// Contraction length for matrix multiplication, including an empty sum.
    pub inner: Option<u32>,
    /// Size of a full output. Product operands can have different lengths.
    pub bytes_per_buffer: usize,
    /// Block counts. A zero x dimension indicates no dispatch.
    pub grid: [u32; 3],
    /// Threads per block.
    pub block: [u32; 3],
}

pub(crate) fn checked_layout(len: usize) -> Result<(u32, usize), &'static str> {
    let n = u32::try_from(len).map_err(|_| "map length exceeds u32")?;
    let bytes_per_buffer = len
        .checked_mul(size_of::<f32>())
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or("map buffer exceeds host address space")?;
    Ok((n, bytes_per_buffer))
}

pub(crate) fn checked_groups(n: u32, width: u32) -> Result<u32, &'static str> {
    if !(1..=1024).contains(&width) {
        return Err("block threads must be in 1..=1024");
    }
    let groups = n.div_ceil(width);
    // Inactive lanes also compute their index. Exactly 2^32 lanes fit.
    if u64::from(groups) * u64::from(width) > u64::from(u32::MAX) + 1 {
        return Err("block grid would wrap a u32 lane index");
    }
    Ok(groups)
}

/// Plan a grid-stride map or an explicitly guarded block without allocating.
pub fn plan_for(len: usize, threads: Option<u32>) -> Result<Launch, &'static str> {
    let (n, bytes_per_buffer) = checked_layout(len)?;
    if let Some(width) = threads {
        let groups = checked_groups(n, width)?;
        return Ok(Launch {
            len: n,
            inner: None,
            bytes_per_buffer,
            grid: [groups, 1, 1],
            block: [width, 1, 1],
        });
    }
    let grid_x = if n == 0 {
        0
    } else {
        // The loop advances once after the last store. Use at most enough
        // blocks to keep (n - 1) + grid_x * threads within u32.
        let max_blocks = (u32::MAX - (n - 1)) / BLOCK[0];
        if max_blocks == 0 {
            return Err("map grid stride would wrap a u32 index");
        }
        n.div_ceil(BLOCK[0]).min(max_blocks)
    };
    Ok(Launch {
        len: n,
        inner: None,
        bytes_per_buffer,
        grid: [grid_x, 1, 1],
        block: BLOCK,
    })
}

/// Bind all entry arguments before any tensor storage is allocated.
pub(crate) fn validate_inputs(
    inputs: &[&[f32]],
    scalars: &[f32],
    expected_inputs: usize,
    expected_scalars: usize,
) -> Result<usize, String> {
    if inputs.len() != expected_inputs {
        return Err(format!(
            "expected {expected_inputs} tensor inputs, got {}",
            inputs.len()
        ));
    }
    if scalars.len() != expected_scalars {
        return Err(format!(
            "expected {expected_scalars} scalar arguments, got {}",
            scalars.len()
        ));
    }
    let Some((first, rest)) = inputs.split_first() else {
        return Err("expected at least one tensor input".to_owned());
    };
    let len = first.len();
    for other in rest {
        require_length(other.len(), len)?;
    }
    Ok(len)
}

/// Check shared shape constraints before dispatch or return.
pub(crate) fn require_length(actual: usize, expected: usize) -> Result<(), String> {
    if actual != expected {
        return Err(format!(
            "expected equal tensor lengths, got {expected} and {actual}"
        ));
    }
    Ok(())
}
