//! Cross-platform dynamic library loader backed by [`libloading`].

use std::{
    ffi::{CString, c_void},
    path::Path,
};

use anyhow::{Context as _, bail};
use libloading::{Library, Symbol};

/// Handle to a dynamically loaded shared library (`.dylib` / `.so` / `.dll`).
#[derive(Debug)]
pub struct DynLib {
    lib: Library,
}

impl DynLib {
    /// Opens a shared library by name or path.
    pub fn open(name: &str) -> anyhow::Result<Self> {
        let _ = CString::new(name).context("library name contains interior NUL")?;
        // SAFETY: Loading a shared library runs its platform init routines; callers only load
        // trusted system driver libraries or freshly compiled runtime artifacts.
        let lib = unsafe { Library::new(name) }
            .with_context(|| format!("failed to load dynamic library {name:?}"))?;
        Ok(Self { lib })
    }

    /// Opens a shared library at `path`.
    pub fn open_path(path: &Path) -> anyhow::Result<Self> {
        // SAFETY: Loading a shared library runs its platform init routines; callers only load
        // trusted system driver libraries or freshly compiled runtime artifacts.
        let lib = unsafe { Library::new(path) }
            .with_context(|| format!("failed to load dynamic library {}", path.display()))?;
        Ok(Self { lib })
    }

    /// Resolves a typed symbol (such as an `extern "C" fn(...)` pointer) by name.
    ///
    /// # Safety
    ///
    /// - `T` must match the exact ABI and pointer representation of the exported symbol.
    /// - The returned symbol must not be invoked or dereferenced after this [`DynLib`] is dropped.
    pub unsafe fn get_symbol<T: Copy>(&self, name: &str) -> anyhow::Result<T> {
        let cstr = CString::new(name).context("symbol name contains interior NUL")?;
        if size_of::<Option<T>>() == size_of::<*mut c_void>() {
            // SAFETY: `T` has a null-pointer niche (e.g. `extern "C" fn`), so `Option<T>` is
            // pointer-sized and safely guards against a null symbol address before dereference.
            let sym: Symbol<'_, Option<T>> = unsafe { self.lib.get(cstr.as_bytes_with_nul()) }
                .with_context(|| format!("failed to resolve symbol {name:?}"))?;
            let Some(sym) = sym.lift_option() else {
                bail!("symbol {name:?} resolved to null");
            };
            return Ok(*sym);
        }
        // SAFETY: Caller guarantees `T` is pointer-sized and matches the symbol's ABI.
        let sym: Symbol<'_, T> = unsafe { self.lib.get(cstr.as_bytes_with_nul()) }
            .with_context(|| format!("failed to resolve symbol {name:?}"))?;
        Ok(*sym)
    }

    /// Resolves a raw symbol pointer by name.
    pub fn symbol(&self, name: &str) -> anyhow::Result<*mut c_void> {
        // SAFETY: `*mut c_void` is an untyped raw symbol pointer.
        let ptr = unsafe { self.get_symbol::<*mut c_void>(name)? };
        if ptr.is_null() {
            bail!("symbol {name:?} resolved to null");
        }
        Ok(ptr)
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DynLib>();
};
