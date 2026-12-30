//! Explicitly owned cache of compiled integer host programs.
use std::{collections::VecDeque, rc::Rc};

use super::{HostExecutable, HostProgram};

struct Entry {
    source: Box<str>,
    name: Box<str>,
    staged: bool,
    executable: Rc<HostExecutable>,
}

/// A bounded, least-recently-used cache of reusable integer plans.
///
/// The exact source bytes, entry name and staging mode form the key. Exact
/// text preserves diagnostics and device constructors. Each plan retains
/// its compiled images and device bindings. Calls bind new inputs, lengths
/// and scalars. A returned handle remains valid after eviction.
///
/// Keep one cache per calling thread. An `Rc` keeps JIT images and Metal
/// handles on their creating thread without requiring a process-wide lock.
pub struct IntegerPlanCache {
    capacity: usize,
    entries: VecDeque<Entry>,
}

impl IntegerPlanCache {
    /// Retain at most this many compiled plans. Zero disables retention.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: VecDeque::new(),
        }
    }

    /// Drop cached references, including any bindings to previously selected
    /// devices. Existing handles remain usable.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Parse and compile on a miss. A failed attempt leaves the cache intact.
    pub fn compile(&mut self, source: &str, entry: &str) -> anyhow::Result<Rc<HostExecutable>> {
        self.lookup(source, entry, false)
    }

    /// Compile with explicit host staging, even for an optimizable Metal graph.
    pub fn compile_staged(
        &mut self,
        source: &str,
        entry: &str,
    ) -> anyhow::Result<Rc<HostExecutable>> {
        self.lookup(source, entry, true)
    }

    fn lookup(
        &mut self,
        source: &str,
        entry: &str,
        staged: bool,
    ) -> anyhow::Result<Rc<HostExecutable>> {
        if let Some(index) = self.entries.iter().position(|e| {
            e.staged == staged && e.name.as_ref() == entry && e.source.as_ref() == source
        }) {
            let hit = self.entries.remove(index).expect("index found above");
            let executable = Rc::clone(&hit.executable);
            self.entries.push_back(hit);
            return Ok(executable);
        }

        let program = HostProgram::parse(source, entry)?;
        anyhow::ensure!(program.integer().is_some(), "expected an integer program");
        let executable = Rc::new(if staged {
            HostExecutable::compile_staged_integer(&program)?
        } else {
            HostExecutable::compile(&program)?
        });
        if self.capacity != 0 {
            if self.entries.len() == self.capacity {
                self.entries.pop_front();
            }
            self.entries.push_back(Entry {
                source: source.into(),
                name: entry.into(),
                staged,
                executable: Rc::clone(&executable),
            });
        }
        Ok(executable)
    }
}
