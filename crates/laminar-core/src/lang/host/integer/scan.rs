// Shared with standalone Rust. The entry bounds the length by u32::MAX,
// so even the sum of a whole vector of u32::MAX fits in u64.
struct Ranges {
    width: usize,
    offsets: Vec<u32>,
}

fn ranges(words: &[u32], mask: bool) -> Result<Ranges, String> {
    let workers = Cpu::new()?.chunks(words.len()).max(1);
    let width = words.len().div_ceil(workers).max(1);
    let mut totals = vec![0u64; words.len().div_ceil(width)];
    Cpu::for_parts(totals.chunks_mut(1), |i, total| {
        let start = i * width;
        let chunk = &words[start..words.len().min(start + width)];
        if mask && let Some(bad) = chunk.iter().position(|&v| v > 1) {
            return Err(format!(
                "compact mask must be 0 or 1 at element {}",
                start + bad
            ));
        }
        total[0] = chunk.iter().map(|&v| u64::from(v)).sum();
        Ok(())
    })?;

    let mut offsets = vec![0u32];
    let mut carry = 0u32;
    for (i, total) in totals.into_iter().enumerate() {
        let Ok(next) = u32::try_from(total + u64::from(carry)) else {
            // Only the first overflowing range needs a second read.
            let start = i * width;
            for (j, &word) in words[start..].iter().enumerate() {
                carry = carry
                    .checked_add(word)
                    .ok_or_else(|| format!("integer overflow at element {}", start + j))?;
            }
            unreachable!();
        };
        carry = next;
        offsets.push(carry);
    }
    Ok(Ranges { width, offsets })
}

pub(super) fn prefix(words: &[u32], inclusive: bool) -> Result<Vec<u32>, String> {
    let Ranges { width, offsets } = ranges(words, false)?;
    let mut result = vec![0; words.len()];
    Cpu::for_parts(result.chunks_mut(width), |i, dst| {
        let mut carry = offsets[i];
        for (out, &word) in dst.iter_mut().zip(&words[i * width..]) {
            let next = carry + word;
            *out = if inclusive { next } else { carry };
            carry = next;
        }
        Ok(())
    })?;
    Ok(result)
}

pub(super) fn compact<T: Copy + Default + Send + Sync>(
    src: &[T],
    flags: &[u32],
) -> Result<Vec<T>, String> {
    if src.len() != flags.len() {
        return Err("compact mask length mismatch".into());
    }
    let Ranges { width, offsets } = ranges(flags, true)?;
    let mut result = vec![T::default(); *offsets.last().unwrap() as usize];
    // The exclusive counts split the output into disjoint ranges, including
    // empty ones. Each worker walks its selected elements in source order.
    let mut rest = result.as_mut_slice();
    let mut parts = Vec::with_capacity(offsets.len() - 1);
    for ends in offsets.windows(2) {
        let (dst, tail) = rest.split_at_mut((ends[1] - ends[0]) as usize);
        parts.push(dst);
        rest = tail;
    }
    Cpu::for_parts(parts.into_iter(), |i, dst| {
        let start = i * width;
        let mut pos = 0;
        for (&v, &flag) in src[start..].iter().zip(&flags[start..]).take(width) {
            if flag == 1 {
                dst[pos] = v;
                pos += 1;
            }
        }
        Ok(())
    })?;
    Ok(result)
}
