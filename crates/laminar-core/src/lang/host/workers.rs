// Also embedded in dependency-free CPU Rust. An owner has no Clone or Copy.
// Unpinned worker slots are interchangeable, so only their count is stored.

/// An owned maximum worker count. The operating system chooses placement.
#[derive(Debug)]
pub struct Cpu {
    workers: u32,
}

impl Cpu {
    /// Use process parallelism with the same default cap as the hybrid pool.
    pub fn new() -> Result<Self, String> {
        let available = std::thread::available_parallelism().map_err(|e| e.to_string())?;
        Self::with_threads(available.get().min(16) as u32)
    }

    /// Request an unpinned worker budget. A small dispatch can use fewer.
    pub fn with_threads(workers: u32) -> Result<Self, String> {
        if workers == 0 {
            return Err("Cpu::with_threads requires a positive worker count".into());
        }
        Ok(Self { workers })
    }

    /// The configured maximum, including the calling thread when it participates.
    #[must_use]
    pub const fn threads(&self) -> u32 {
        self.workers
    }

    /// Consume this executor, returning two independently usable budgets.
    pub fn split_at(self, k: u32) -> Result<(Self, Self), String> {
        if k == 0 || k >= self.workers {
            return Err(format!(
                "split_at({k}) requires a split strictly inside 0..{}",
                self.workers
            ));
        }
        Ok((
            Self { workers: k },
            Self {
                workers: self.workers - k,
            },
        ))
    }

    /// Consume two unpinned executors and combine their capacities.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "combination consumes both owners"
    )]
    pub fn combine(left: Self, right: Self) -> Result<Self, String> {
        let workers = left
            .workers
            .checked_add(right.workers)
            .ok_or("Cpu::combine worker count overflow")?;
        Ok(Self { workers })
    }

    // Keep setup bounded even for very large requested budgets. No scheduler
    // thread is needed: the caller participates and joins every spawned range.
    pub(crate) fn chunks(&self, len: usize) -> usize {
        const GRAIN: usize = 4096;
        let limit = (self.workers as usize).min(len.div_ceil(GRAIN));
        if limit <= 1 {
            return limit;
        }
        limit.min(std::thread::available_parallelism().map_or(1, std::num::NonZero::get))
    }
}
