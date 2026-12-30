// Shared between the runtime and standalone Rust programs. All operations
// use the caller's CPU budget. The only parallel writes are disjoint slices
// or atomic reductions whose final values are independent of worker order.
use super::Cpu;
use std::sync::atomic::{AtomicU32, Ordering};

fn storage<T: Default>(n: usize) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|e| format!("allocating {n} elements: {e}"))?;
    out.resize_with(n, T::default);
    Ok(out)
}

fn width(cpu: &Cpu, len: usize) -> Result<usize, String> {
    u32::try_from(len).map_err(|_| "parallel input length exceeds u32")?;
    Ok(len.div_ceil(cpu.chunks(len).max(1)).max(1))
}

fn validate_flags(len: usize, flags: &[u32]) -> Result<(), String> {
    if len != flags.len() {
        return Err("flag length mismatch".into());
    }
    if let Some(i) = flags.iter().position(|&v| v > 1) {
        return Err(format!("expected flag 0 or 1 at element {i}"));
    }
    Ok(())
}

// Partition and each radix pass share one stable redistribution. For each
// bin, reserve one disjoint slice per input range in increasing source order.
// Return the size of bin zero for the two-way partition.
fn redistribute<const BINS: usize, T: Copy + Send + Sync>(
    input: &[T],
    output: &mut [T],
    chunk: usize,
    bin: impl Fn(usize, T) -> usize + Sync,
) -> Result<usize, String> {
    let chunks = input.chunks(chunk);
    let mut counts = vec![[0usize; BINS]; chunks.len()];
    Cpu::for_parts(counts.chunks_mut(1), |i, local| {
        let start = i * chunk;
        for (j, &x) in input[start..].iter().take(chunk).enumerate() {
            local[0][bin(start + j, x)] += 1;
        }
        Ok(())
    })?;
    let first = counts.iter().map(|c| c[0]).sum();
    let mut destinations: Vec<Vec<&mut [T]>> = (0..chunks.len())
        .map(|_| Vec::with_capacity(BINS))
        .collect();
    let mut rest = output;
    for b in 0..BINS {
        for (range, c) in destinations.iter_mut().zip(&counts) {
            let (part, tail) = rest.split_at_mut(c[b]);
            range.push(part);
            rest = tail;
        }
    }
    Cpu::for_parts(destinations.chunks_mut(1), |i, parts| {
        let mut next = [0usize; BINS];
        let start = i * chunk;
        for (j, &x) in input[start..].iter().take(chunk).enumerate() {
            let b = bin(start + j, x);
            parts[0][b][next[b]] = x;
            next[b] += 1;
        }
        Ok(())
    })?;
    Ok(first)
}

fn sorted<T: Default + Copy + Send + Sync>(
    cpu: &Cpu,
    input: &[T],
    key: impl Fn(T) -> u32 + Sync,
) -> Result<Vec<T>, String> {
    let chunk = width(cpu, input.len())?;
    let mut values = storage(input.len())?;
    values.copy_from_slice(input);
    let mut scratch = storage(input.len())?;
    for shift in [0, 8, 16, 24] {
        redistribute::<256, _>(&values, &mut scratch, chunk, |_, x| {
            ((key(x) >> shift) & 255) as usize
        })?;
        std::mem::swap(&mut values, &mut scratch);
    }
    Ok(values)
}

impl Cpu {
    /// Split into selected and rejected words, preserving order on both sides.
    pub fn stable_partition(
        &self,
        values: &[u32],
        flags: &[u32],
    ) -> Result<(Vec<u32>, Vec<u32>), String> {
        let chunk = width(self, values.len())?;
        validate_flags(values.len(), flags)?;
        let mut selected = storage(values.len())?;
        let mid = redistribute::<2, _>(values, &mut selected, chunk, |i, _| {
            usize::from(flags[i] == 0)
        })?;
        let rejected = selected.split_off(mid);
        Ok((selected, rejected))
    }

    /// Count keys in 0..bins. Total length bounds every count by u32::MAX.
    pub fn histogram(&self, keys: &[u32], bins: u32) -> Result<Vec<u32>, String> {
        let chunk = width(self, keys.len())?;
        let mut jobs = vec![(); keys.len().div_ceil(chunk)];
        let counts = storage::<AtomicU32>(bins as usize)?;
        Self::for_parts(jobs.chunks_mut(1), |i, _| {
            let start = i * chunk;
            for (j, &key) in keys[start..].iter().take(chunk).enumerate() {
                let bin = counts.get(key as usize).ok_or_else(|| {
                    format!(
                        "histogram key {key} outside 0..{bins} at element {}",
                        start + j
                    )
                })?;
                bin.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        })?;
        Ok(counts.into_iter().map(AtomicU32::into_inner).collect())
    }

    /// Place values at a checked permutation of destinations. Reject duplicate
    /// destinations at the second occurrence, independent of worker timing.
    pub fn scatter(&self, values: &[u32], destinations: &[u32]) -> Result<Vec<u32>, String> {
        let chunk = width(self, values.len())?;
        if values.len() != destinations.len() {
            return Err("scatter length mismatch".into());
        }
        let mut owners = storage::<AtomicU32>(values.len())?;
        for owner in &mut owners {
            *owner.get_mut() = u32::MAX;
        }
        let mut output = storage(values.len())?;
        // Minimum source index wins. The sentinel exceeds all valid indices.
        Self::for_parts(output.chunks_mut(chunk), |i, part| {
            let start = i * chunk;
            for (j, &dst) in destinations[start..].iter().take(part.len()).enumerate() {
                if let Some(owner) = owners.get(dst as usize) {
                    owner.fetch_min((start + j) as u32, Ordering::Relaxed);
                }
            }
            Ok(())
        })?;
        // Check ownership in source order before gathering. A full injective
        // permutation also proves every destination has an initialized owner.
        for (i, &dst) in destinations.iter().enumerate() {
            let owner = owners
                .get(dst as usize)
                .ok_or_else(|| format!("scatter destination {dst} out of range at element {i}"))?;
            if owner.load(Ordering::Relaxed) != i as u32 {
                return Err(format!(
                    "duplicate scatter destination {dst} at element {i}"
                ));
            }
        }
        Self::for_parts(output.chunks_mut(chunk), |i, part| {
            for (out, owner) in part.iter_mut().zip(&owners[i * chunk..]) {
                *out = values[owner.load(Ordering::Relaxed) as usize];
            }
            Ok(())
        })?;
        Ok(output)
    }

    /// Stable ascending unsigned word sort using four low-to-high byte passes.
    pub fn radix_sort(&self, keys: &[u32]) -> Result<Vec<u32>, String> {
        sorted(self, keys, |key| key)
    }

    /// Sort (key, payload) pairs by unsigned key, preserving ties in input order.
    pub fn radix_sort_pairs(&self, pairs: &[(u32, u32)]) -> Result<Vec<(u32, u32)>, String> {
        sorted(self, pairs, |pair| pair.0)
    }

    /// Keep the first occurrence of each word, in order of first appearance.
    pub fn unique(&self, values: &[u32]) -> Result<Vec<u32>, String> {
        let n = u32::try_from(values.len()).map_err(|_| "parallel input length exceeds u32")?;
        let indices: Vec<u32> = (0..n).collect();
        let order = sorted(self, &indices, |i| values[i as usize])?;
        let mut first = storage(values.len())?;
        let mut previous = None;
        for i in order {
            let key = values[i as usize];
            if previous != Some(key) {
                first[i as usize] = 1;
                previous = Some(key);
            }
        }
        self.stable_partition(values, &first)
            .map(|(unique, _)| unique)
    }

    /// Sum each segment with checked u32 totals. One starts a new segment.
    /// Index zero is always a start. Even exclusive scans check the final add.
    pub fn segmented_scan(
        &self,
        values: &[u32],
        heads: &[u32],
        inclusive: bool,
    ) -> Result<Vec<u32>, String> {
        let chunk = width(self, values.len())?;
        validate_flags(values.len(), heads)?;
        // A range with no head extends the previous sum. A head anywhere
        // replaces it with the range's trailing segment. u32 x u32 fits u64.
        let mut summaries = vec![(false, 0u64); values.len().div_ceil(chunk)];
        Self::for_parts(summaries.chunks_mut(1), |i, summary| {
            let start = i * chunk;
            for (&value, &head) in values[start..].iter().zip(&heads[start..]).take(chunk) {
                if head == 1 {
                    summary[0] = (true, 0);
                }
                summary[0].1 += u64::from(value);
            }
            Ok(())
        })?;
        let mut carry = 0u64;
        for (reset, total) in &mut summaries {
            let previous = carry;
            carry = if *reset { *total } else { carry + *total };
            *total = previous;
        }
        let mut result = storage(values.len())?;
        Self::for_parts(result.chunks_mut(chunk), |i, part| {
            let mut sum = summaries[i].1;
            for (j, out) in part.iter_mut().enumerate() {
                let k = i * chunk + j;
                if heads[k] == 1 {
                    sum = 0;
                }
                let before = sum;
                sum += u64::from(values[k]);
                let after =
                    u32::try_from(sum).map_err(|_| format!("integer overflow at element {k}"))?;
                *out = if inclusive { after } else { before as u32 };
            }
            Ok(())
        })?;
        Ok(result)
    }
}
