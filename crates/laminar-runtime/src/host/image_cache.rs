//! Saved native images of sequential programs.
use std::{env, path::PathBuf, time::UNIX_EPOCH};

use laminar_core::{dsl::sha256_hex, lang::host::WordProgram};

use crate::KernelCache;

/// Length of a SHA-256 digest in hexadecimal.
const DIGEST: usize = 64;

/// One file per program. Its leading digest covers the program, the object and
/// the executable that wrote it. A rebuilt compiler replaces the entry, so
/// development builds do not accumulate stale images.
pub(super) struct Entry<'a> {
    cache: &'a KernelCache,
    path: PathBuf,
    identity: String,
}

impl<'a> Entry<'a> {
    /// Returns `None` when the running executable cannot be identified.
    pub(super) fn new(program: &WordProgram, cache: &'a KernelCache) -> Option<Self> {
        let words: Vec<u8> = program
            .words()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let digest = sha256_hex(&words);
        let tag = format!("words-{}-{}", env::consts::OS, env::consts::ARCH);
        Some(Self {
            path: cache.artifact_path(&tag, &digest, "obj"),
            identity: format!("{}\n{digest}", executable()?),
            cache,
        })
    }

    pub(super) fn read(&self) -> Option<Vec<u8>> {
        let mut bytes = self.cache.get_bytes(&self.path)?;
        if bytes.len() < DIGEST {
            return None;
        }
        let object = bytes.split_off(DIGEST);
        (bytes == self.digest(&object).into_bytes()).then_some(object)
    }

    pub(super) fn write(&self, object: &[u8]) -> anyhow::Result<()> {
        let mut bytes = self.digest(object).into_bytes();
        bytes.extend_from_slice(object);
        self.cache.put_bytes(&self.path, &bytes)
    }

    fn digest(&self, object: &[u8]) -> String {
        sha256_hex(format!("{}\n{}", self.identity, sha256_hex(object)).as_bytes())
    }
}

/// Path, size and modification time of the running executable. Any change to
/// the emitter, Keel or its options produces a new executable.
fn executable() -> Option<String> {
    let path = env::current_exe().ok()?;
    let meta = path.metadata().ok()?;
    let modified = meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    Some(format!(
        "{}\n{}\n{}",
        path.display(),
        meta.len(),
        modified.as_nanos()
    ))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use laminar_core::lang::host::HostProgram;

    use super::*;
    use crate::host::WordExecutable;

    fn program(add: u32) -> WordProgram {
        let source = format!(
            "fn main(src: u8[N]) -> Result<u32[_]> {{
                let mut out = Vec::new();
                out.push(src[0] + {add})?;
                Ok(out)
            }}"
        );
        let program = HostProgram::parse(&source, "main").unwrap();
        program.integer().unwrap().bytecode().unwrap().clone()
    }

    #[test]
    fn entries_reject_other_programs_executables_and_damage() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let cache = KernelCache::new(dir.path())?;
        let code = program(1);
        let entry = Entry::new(&code, &cache).unwrap();
        assert_eq!(entry.read(), None);
        entry.write(b"object")?;
        assert_eq!(entry.read().as_deref(), Some(&b"object"[..]));
        assert_ne!(Entry::new(&program(2), &cache).unwrap().path, entry.path);

        let mut rebuilt = Entry::new(&code, &cache).unwrap();
        rebuilt.identity.push('x');
        assert_eq!(rebuilt.path, entry.path);
        assert_eq!(rebuilt.read(), None);

        let saved = fs::read(&entry.path)?;
        for at in 0..saved.len() {
            let mut bytes = saved.clone();
            bytes[at] ^= 1;
            fs::write(&entry.path, &bytes)?;
            assert_eq!(entry.read(), None, "flipped byte {at}");
            fs::write(&entry.path, &saved[..at])?;
            assert_eq!(entry.read(), None, "truncated to {at} bytes");
        }
        Ok(())
    }

    #[test]
    fn cached_images_match_a_fresh_compile() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let cache = KernelCache::new(dir.path())?;
        let code = program(7);
        let path = Entry::new(&code, &cache).unwrap().path;
        let run = || {
            WordExecutable::compile_cached(&code, &cache)?
                .run(&[3])
                .map_err(anyhow::Error::msg)
        };
        assert_eq!(run()?, [10]);
        let saved = fs::read(&path)?;
        assert_eq!(run()?, [10]);
        // A damaged entry is replaced with the same object.
        fs::write(&path, &saved[..saved.len() / 2])?;
        assert_eq!(run()?, [10]);
        assert_eq!(fs::read(&path)?, saved);
        // Neither reading nor writing works when a file blocks the directory.
        fs::remove_dir_all(dir.path())?;
        fs::write(dir.path(), "")?;
        assert_eq!(run()?, [10]);
        fs::remove_file(dir.path())?;
        Ok(())
    }
}
