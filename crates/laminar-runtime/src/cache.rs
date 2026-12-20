//! Persistent content-addressed kernel & schedule cache (`~/.cache/laminar/kernels/`).

use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use anyhow::Context as _;
use laminar_core::dsl::sha256_hex;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Content-addressed disk cache for compiled kernel artifacts (`.cubin`, `.dylib`, `.so`, `.spv`).
#[derive(Debug, Clone)]
pub struct KernelCache {
    root: PathBuf,
}

impl KernelCache {
    /// Opens (or creates) the default cache directory (`$LAMINAR_CACHE_DIR` or `~/.cache/laminar`).
    pub fn default_dir() -> anyhow::Result<Self> {
        let root = if let Ok(explicit) = env::var("LAMINAR_CACHE_DIR") {
            PathBuf::from(explicit)
        } else if let Ok(home) = env::var("HOME") {
            PathBuf::from(home).join(".cache").join("laminar")
        } else {
            env::temp_dir().join("laminar_cache")
        };
        Self::new(root)
    }

    /// Opens (or creates) a cache rooted at `root`.
    pub fn new(root: impl Into<PathBuf>) -> anyhow::Result<Self> {
        let root = root.into();
        fs::create_dir_all(root.join("kernels"))
            .with_context(|| format!("failed to create cache dir {}", root.display()))?;
        fs::create_dir_all(root.join("shims"))
            .with_context(|| format!("failed to create shim dir {}", root.display()))?;
        Ok(Self { root })
    }

    /// Returns the root cache directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Computes a deterministic cache path for `(arch_tag, source_text, ext)`.
    #[must_use]
    pub fn artifact_path(&self, arch_tag: &str, key_material: &str, ext: &str) -> PathBuf {
        let digest = sha256_hex(format!("{arch_tag}:{key_material}").as_bytes());
        self.root
            .join("kernels")
            .join(format!("{arch_tag}_{}.{ext}", &digest[..24]))
    }

    /// Computes a deterministic path inside `shims/` for helper runtime bridges.
    #[must_use]
    pub fn shim_path(&self, name: &str, key_material: &str, ext: &str) -> PathBuf {
        let digest = sha256_hex(key_material.as_bytes());
        self.root
            .join("shims")
            .join(format!("{name}_{}.{ext}", &digest[..16]))
    }

    /// Reads cached bytes if `path` exists.
    #[must_use]
    pub fn get_bytes(&self, path: &Path) -> Option<Vec<u8>> {
        fs::read(path).ok()
    }

    /// Atomically writes bytes to `path` (temp file + rename so concurrent processes never read partial artifacts).
    pub fn put_bytes(&self, path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let pid = std::process::id();
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("tmp.{pid}.{seq}"));
        fs::write(&tmp, bytes)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }
}
