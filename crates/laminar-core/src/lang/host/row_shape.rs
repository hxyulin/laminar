/// A row reduction needs a column domain. Normalization also needs a finite,
/// strictly positive stabilizer before any output storage can be committed.
pub fn validate_rows(
    axes: [u32; 2],
    captures: &[f32],
    epsilon: Option<usize>,
) -> Result<(), String> {
    if axes[1] == 0 {
        return Err("reduce_rows requires at least one column".to_owned());
    }
    if let Some(index) = epsilon
        && !captures
            .get(index)
            .is_some_and(|eps| eps.is_finite() && *eps > 0.0)
    {
        return Err("normalization requires a finite positive epsilon".to_owned());
    }
    Ok(())
}
