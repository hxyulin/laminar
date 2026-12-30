// Also embedded in standalone Rust, so its diagnostics match the interpreter.

/// First failed comparison or arithmetic operation in a sequential word check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegerDiagnostic {
    /// The message supplied to ensure, or a checked arithmetic failure.
    pub message: String,
    /// Zero-based index in the checked words. Absent after the loop.
    pub index: Option<u32>,
    /// Original zero-based byte offset for a byte entry, or its length at EOF.
    pub source_byte: Option<u32>,
    /// Left operand of a failed post-loop comparison.
    pub value: Option<i64>,
}

impl std::fmt::Display for IntegerDiagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)?;
        if let Some(i) = self.index {
            write!(f, " at index {i}")?;
        }
        if let Some(v) = self.value {
            write!(f, " (got {v})")?;
        }
        if let Some(byte) = self.source_byte {
            if self.index.is_some() {
                write!(f, " (byte {byte})")?;
            } else {
                write!(f, " at byte {byte} (EOF)")?;
            }
        }
        Ok(())
    }
}

impl std::error::Error for IntegerDiagnostic {}

impl IntegerDiagnostic {
    pub(super) fn new(
        message: &str,
        index: Option<u32>,
        value: Option<i64>,
        byte_len: Option<u32>,
        offsets: Option<&[u32]>,
    ) -> Self {
        let source_byte = byte_len.map(|len| match index {
            None => len,
            Some(i) => offsets.map_or(i, |v| v[i as usize]),
        });
        Self {
            message: message.to_owned(),
            index,
            source_byte,
            value,
        }
    }
}

// The first compact records positions. Further compacts filter them in place.
// The masks have already passed each backend's binary flag checks.
pub(super) fn compact_offsets(
    previous: &mut Option<Vec<u32>>,
    mask: &[u32],
    kept: usize,
) -> Result<(), String> {
    if let Some(offsets) = previous {
        if offsets.len() != mask.len() {
            return Err("incorrect source offset count".into());
        }
        let mut flags = mask.iter();
        offsets.retain(|_| flags.next() == Some(&1));
    } else {
        let mut offsets = Vec::with_capacity(kept);
        offsets.extend(
            mask.iter()
                .enumerate()
                .filter_map(|(i, &v)| (v == 1).then_some(i as u32)),
        );
        *previous = Some(offsets);
    }
    if previous.as_ref().is_none_or(|v| v.len() != kept) {
        return Err("incorrect compact result count".into());
    }
    Ok(())
}
