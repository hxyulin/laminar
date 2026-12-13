//! Minimal POSIX dynamic library loader (`dlopen`/`dlsym`/`dlclose`) with zero external crates.

use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    path::Path,
};

use anyhow::{Context as _, bail};

const RTLD_NOW: c_int = 0x2;
#[cfg(target_os = "macos")]
const RTLD_LOCAL: c_int = 0x4;
#[cfg(not(target_os = "macos"))]
const RTLD_LOCAL: c_int = 0x0;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

/// Handle to a dynamically loaded shared library (`.dylib` / `.so`).
pub struct DynLib {
    handle: *mut c_void,
}

// SAFETY: Dynamic library handles returned by `dlopen` are process-global and thread-safe for `dlsym`.
unsafe impl Send for DynLib {}
// SAFETY: Dynamic library handles returned by `dlopen` are process-global and thread-safe for `dlsym`.
unsafe impl Sync for DynLib {}

impl DynLib {
    /// Opens a shared library by name or absolute path.
    pub fn open(name: &str) -> anyhow::Result<Self> {
        let cstr = CString::new(name).context("library name contains interior NUL")?;
        // SAFETY: `cstr` is a valid NUL-terminated string.
        let handle = unsafe { dlopen(cstr.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            let err = last_dlerror().unwrap_or_else(|| "unknown dlopen error".to_owned());
            bail!("dlopen({name:?}) failed: {err}");
        }
        Ok(Self { handle })
    }

    /// Opens a shared library at `path`.
    pub fn open_path(path: &Path) -> anyhow::Result<Self> {
        Self::open(&path.to_string_lossy())
    }

    /// Resolves a symbol pointer by name.
    pub fn symbol(&self, name: &str) -> anyhow::Result<*mut c_void> {
        let cstr = CString::new(name).context("symbol name contains interior NUL")?;
        // SAFETY: `self.handle` is a valid `dlopen` handle and `cstr` is NUL-terminated.
        let ptr = unsafe { dlsym(self.handle, cstr.as_ptr()) };
        if ptr.is_null() {
            let err = last_dlerror().unwrap_or_else(|| "symbol not found".to_owned());
            bail!("dlsym({name:?}) failed: {err}");
        }
        Ok(ptr)
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was created by `dlopen` and is closed once on drop.
            unsafe {
                let _ = dlclose(self.handle);
            }
        }
    }
}

fn last_dlerror() -> Option<String> {
    // SAFETY: `dlerror` returns a thread-local C string or null.
    let err = unsafe { dlerror() };
    if err.is_null() {
        None
    } else {
        // SAFETY: non-null `dlerror` pointer is a valid NUL-terminated C string.
        Some(
            unsafe { CStr::from_ptr(err) }
                .to_string_lossy()
                .into_owned(),
        )
    }
}
