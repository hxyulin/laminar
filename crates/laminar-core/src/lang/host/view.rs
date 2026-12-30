// Shared with emitted Rust. Offsets are in elements of a typed f32 slice, so
// every endpoint is aligned. A valid parent bounds the absolute byte extent.
pub(crate) fn checked_range(
    len: usize,
    start: u32,
    end: u32,
) -> Result<std::ops::Range<usize>, String> {
    let range = start as usize..end as usize;
    if start > end || range.end > len {
        return Err(format!(
            "slice {start}..{end} is invalid for tensor length {len}"
        ));
    }
    range
        .end
        .checked_mul(size_of::<f32>())
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| "slice byte offset exceeds host address space".to_owned())?;
    Ok(range)
}
