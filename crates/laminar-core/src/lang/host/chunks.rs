//! Reuse range workers on the thread driving a CPU map. A job worker owns
//! its own helpers, so independent partitions never wait on one another's pool.
use std::{cell::RefCell, rc::Rc};

use rayon_core::{ThreadPool, ThreadPoolBuilder};

use super::Cpu;

fn helpers(count: usize) -> Result<Rc<ThreadPool>, String> {
    thread_local! {
        static HELPERS: RefCell<Option<Rc<ThreadPool>>> = const { RefCell::new(None) };
    }
    HELPERS.with(|slot| {
        if let Some(pool) = slot.borrow().as_ref()
            && pool.current_num_threads() >= count
        {
            return Ok(Rc::clone(pool));
        }
        let pool = ThreadPoolBuilder::new()
            .num_threads(count)
            .thread_name(|i| format!("laminar-range-{i}"))
            .build()
            .map_err(|err| format!("starting CPU workers: {err}"))?;
        let pool = Rc::new(pool);
        slot.replace(Some(Rc::clone(&pool)));
        Ok(pool)
    })
}

impl Cpu {
    pub(crate) fn for_each_chunk(
        &self,
        output: &mut [f32],
        run: impl Fn(usize, &mut [f32]) -> Result<(), String> + Sync,
    ) -> Result<(), String> {
        let workers = self.chunks(output.len());
        match workers {
            0 => return Ok(()),
            1 => return run(0, output),
            _ => {}
        }
        let width = output.len().div_ceil(workers);
        Self::for_parts(output.chunks_mut(width), |i, chunk| run(i * width, chunk))
    }

    // Also used by integer scans, where the output ranges can have different lengths.
    pub(crate) fn for_parts<'a, T: Send + 'a>(
        mut parts: impl ExactSizeIterator<Item = &'a mut [T]> + Send,
        run: impl Fn(usize, &mut [T]) -> Result<(), String> + Sync,
    ) -> Result<(), String> {
        let workers = parts.len();
        let Some(first) = parts.next() else {
            return Ok(());
        };
        if workers == 1 {
            return run(0, first);
        }

        // A previous dispatch may have grown a larger pool. The number of
        // scheduled ranges, including the caller, enforces this call's budget.
        let mut results = vec![Ok(()); workers - 1];
        let pool = helpers(workers - 1)?;
        if pool.current_num_threads() < workers - 1 {
            return Err("CPU range count exceeds thread pool capacity".into());
        }
        let first_result = pool.in_place_scope(|scope| {
            let run = &run;
            // Ordinary work stealing can assign several short ranges to one
            // worker. Broadcast once and take one disjoint borrow per helper.
            let ranges = std::sync::Mutex::new(parts.zip(&mut results).enumerate());
            scope.spawn_broadcast(move |_, worker| {
                if worker.index() >= workers - 1 {
                    return;
                }
                let (i, (chunk, result)) = ranges
                    .lock()
                    .expect("range iterator")
                    .next()
                    .expect("one range per worker");
                *result =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(i + 1, chunk)))
                        .unwrap_or_else(|_| Err("CPU worker panicked".into()));
            });
            run(0, first)
        });
        first_result?;
        results.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn helpers_are_reused_and_smaller_dispatches_respect_their_budget() -> Result<(), String> {
        let first = helpers(1)?;
        let id = first.install(|| std::thread::current().id());
        assert_eq!(helpers(1)?.install(|| std::thread::current().id()), id);
        let grown = helpers(3)?;
        assert!(Rc::ptr_eq(&grown, &helpers(1)?));

        let cpu = Cpu::with_threads(2)?;
        let mut out = vec![0.; 32_771];
        let calls = AtomicUsize::new(0);
        cpu.for_each_chunk(&mut out, |_, chunk| {
            calls.fetch_add(1, Ordering::Relaxed);
            chunk.fill(1.);
            Ok(())
        })?;
        assert_eq!(calls.load(Ordering::Relaxed), cpu.chunks(out.len()));
        assert_eq!(out, vec![1.; 32_771]);
        Ok(())
    }

    #[test]
    fn errors_do_not_abandon_siblings_or_poison_the_pool() -> Result<(), String> {
        let cpu = Cpu::with_threads(4)?;
        let mut out = vec![0.; 16_384];
        let calls = AtomicUsize::new(0);
        let err = cpu
            .for_each_chunk(&mut out, |start, _| {
                calls.fetch_add(1, Ordering::Relaxed);
                Err(start.to_string())
            })
            .unwrap_err();
        assert_eq!(err, "0");
        assert_eq!(calls.load(Ordering::Relaxed), cpu.chunks(out.len()));
        cpu.for_each_chunk(&mut out, |_, _| Ok(()))
    }
}
