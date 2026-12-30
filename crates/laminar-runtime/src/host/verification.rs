//! Run the Laminar verifier on raw instruction triples, including malformed
//! snapshots. Keep Rust as an independent reference before using any layout.
use laminar_core::lang::host::{WordEffect, WordLimits, WordProgram, WordType};

use super::WordExecutable;

const VERIFICATION_LIMITS: WordLimits = WordLimits {
    steps: 1_000_000_000,
    words: 16 * 1024 * 1024,
};

impl WordExecutable {
    /// Verify a snapshot (`None`) or compiler result (`Some(source.len())`).
    /// The verifier receives the mode, source length and original words as
    /// little-endian u32s. It must agree with Rust even on rejected inputs.
    pub fn verify_host(
        &self,
        words: &[u32],
        source_len: Option<usize>,
    ) -> Result<WordProgram, String> {
        if words.len() > u32::MAX as usize / 4 - 2 {
            return Err("Laminar verifier input exceeds u32 bytes".into());
        }
        let length = u32::try_from(source_len.unwrap_or(0))
            .map_err(|_| "Laminar verifier source length exceeds u32")?;
        let header = [u32::from(source_len.is_some()), length];
        let input: Vec<u8> = header
            .iter()
            .chain(words)
            .copied()
            .flat_map(u32::to_le_bytes)
            .collect();
        let reply = self
            .run_with_limits(&input, VERIFICATION_LIMITS)
            .map_err(|err| format!("running Laminar verifier: {err}"))?;
        let reference = match source_len {
            Some(len) => WordProgram::decode_host(words, len),
            None => WordProgram::decode(words),
        };
        match reply.as_slice() {
            [0, payload @ ..] => {
                let program = reference.map_err(|err| {
                    format!("Laminar verifier accepted bytecode rejected by Rust: {err}")
                })?;
                let (records, tail) = payload.as_chunks::<6>();
                if !tail.is_empty() {
                    return Err("Laminar verifier returned a partial instruction effect".into());
                }
                let effects = records
                    .iter()
                    .enumerate()
                    .map(|(pc, record)| {
                        effect(record)
                            .map_err(|err| format!("Laminar verifier {err} at instruction {pc}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                program
                    .with_checked_effects(effects)
                    .map_err(|err| format!("Laminar verifier {err}"))
            }
            [1, payload @ ..] => {
                let message = diagnostic(payload)?;
                if reference.as_ref().err() == Some(&message) {
                    return Err(message);
                }
                // Bound and escape the untrusted part of a mismatch report.
                let preview: String = message.chars().take(256).collect();
                match reference {
                    Err(err) => Err(format!(
                        "Laminar verifier diagnostic mismatch: expected {err:?}, got {preview:?}"
                    )),
                    Ok(_) => Err(format!(
                        "Laminar verifier rejected bytecode accepted by Rust: {preview:?}"
                    )),
                }
            }
            [] => Err("Laminar verifier omitted the status".into()),
            [status, ..] => Err(format!("invalid Laminar verifier status {status}")),
        }
    }

    /// Verify the compiler's exact output before any of its code can execute.
    pub fn compile_host_with(&self, source: &[u8], verifier: &Self) -> Result<WordProgram, String> {
        verifier.verify_host(&self.run(source)?, Some(source.len()))
    }
}

fn effect(record: &[u32; 6]) -> Result<WordEffect, &'static str> {
    let &[operands, consumed, result, low, high, block_start] = record;
    Ok(WordEffect {
        operands: operands as usize,
        consumed: consumed as usize,
        result: match result {
            0 => None,
            1 => Some(WordType::Word),
            2 => Some(WordType::Bytes),
            3 => Some(WordType::Words),
            4 => Some(WordType::MutableWords),
            _ => return Err("invalid result type"),
        },
        locals: usize::try_from(u64::from(high) << 32 | u64::from(low))
            .map_err(|_| "local count exceeds usize")?,
        block_start: match block_start {
            0 => false,
            1 => true,
            _ => return Err("invalid block flag"),
        },
    })
}

fn diagnostic(words: &[u32]) -> Result<String, String> {
    let bytes = words
        .iter()
        .map(|&word| u8::try_from(word).map_err(|_| "Laminar verifier diagnostic byte exceeds u8"))
        .collect::<Result<Vec<_>, _>>()?;
    String::from_utf8(bytes).map_err(|_| "invalid UTF-8 in Laminar verifier diagnostic".into())
}
