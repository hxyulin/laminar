// Standalone Rust has no Rayon dependency. Range helpers live for one call.
impl Cpu {
    pub(crate) fn for_each_chunk(
        &self,
        output: &mut [f32],
        run: impl Fn(usize, &mut [f32]) -> Result<(), String> + Sync,
    ) -> Result<(), String> {
        let workers = self.chunks(output.len());
        if workers == 0 {
            return Ok(());
        }
        if workers == 1 {
            return run(0, output);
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

        std::thread::scope(|scope| {
            let run = &run;
            let mut handles = Vec::with_capacity(workers - 1);
            for (i, chunk) in parts.enumerate() {
                let handle = std::thread::Builder::new()
                    .spawn_scoped(scope, move || run(i + 1, chunk))
                    .map_err(|e| format!("starting CPU worker: {e}"))?;
                handles.push(handle);
            }
            let mut result = run(0, first);
            for handle in handles {
                result = result.and(
                    handle
                        .join()
                        .unwrap_or_else(|_| Err("CPU worker panicked".into())),
                );
            }
            result
        })
    }
}
