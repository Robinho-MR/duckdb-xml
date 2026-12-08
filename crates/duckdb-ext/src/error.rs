//! Errors, and the plumbing that turns the C API's error slots into them (and back, for callbacks).
//!
//! Every function of the C API reports failure through a return code and an optional `duckdb_v2_error_info_handle`
//! out-parameter. [`call`] and the [`api_call!`](crate::api_call) macro wrap that protocol for calls *into* DuckDB;
//! [`guard`] wraps it for callbacks *called by* DuckDB, where no Rust panic or error may unwind into the host.
use std::fmt;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::sys;

/// A DuckDB error: the API's error code with the message that came with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    /// The `DUCKDB_V2_ERROR_*` code.
    pub code: sys::DUCKDB_V2_ERROR,
    /// The message as DuckDB reports it, including the error-type prefix (`Invalid Input Error: ...`) when the error
    /// came out of the engine.
    pub message: String,
    /// The message without the error-type prefix. Errors raised on the Rust side have the same text in both fields.
    pub raw_message: String,
}

/// Shorthand for `std::result::Result<T, duckdb_ext::Error>`.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// An error with an explicit code. `message` is used as both the display and the raw message.
    pub fn new(code: sys::DUCKDB_V2_ERROR, message: impl Into<String>) -> Self {
        let message = message.into();
        Error { code, raw_message: message.clone(), message }
    }

    /// `ERROR_INPUT_INVALID`: the arguments are wrong (bad option, bad type, ...).
    pub fn invalid_input(message: impl Into<String>) -> Self {
        Self::new(sys::DUCKDB_V2_ERROR_INPUT_INVALID, message)
    }

    /// `ERROR_IO_GENERAL`: reading or writing a file failed.
    pub fn io(message: impl Into<String>) -> Self {
        Self::new(sys::DUCKDB_V2_ERROR_IO_GENERAL, message)
    }

    /// `ERROR_RUNTIME_INTERNAL`: a bug, or a broken invariant.
    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(sys::DUCKDB_V2_ERROR_RUNTIME_INTERNAL, message)
    }

    /// `ERROR_QUERY_NOT_IMPLEMENTED`: valid, but not supported (yet).
    pub fn not_implemented(message: impl Into<String>) -> Self {
        Self::new(sys::DUCKDB_V2_ERROR_QUERY_NOT_IMPLEMENTED, message)
    }

    /// `ERROR_QUERY_BINDER`: the query does not bind.
    pub fn binder(message: impl Into<String>) -> Self {
        Self::new(sys::DUCKDB_V2_ERROR_QUERY_BINDER, message)
    }

    /// `ERROR_TYPE_CONVERSION`: a value does not convert.
    pub fn conversion(message: impl Into<String>) -> Self {
        Self::new(sys::DUCKDB_V2_ERROR_TYPE_CONVERSION, message)
    }

    /// `ERROR_INPUT_OUT_OF_RANGE`: a value does not fit.
    pub fn out_of_range(message: impl Into<String>) -> Self {
        Self::new(sys::DUCKDB_V2_ERROR_INPUT_OUT_OF_RANGE, message)
    }

    /// Whether this is `ERROR_INPUT_INVALID`.
    pub fn is_invalid_input(&self) -> bool {
        self.code == sys::DUCKDB_V2_ERROR_INPUT_INVALID
    }

    /// Whether the query was interrupted (cancelled, or timed out).
    pub fn is_interrupt(&self) -> bool {
        self.code == sys::DUCKDB_V2_ERROR_RUNTIME_INTERRUPT
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

impl From<std::str::Utf8Error> for Error {
    fn from(e: std::str::Utf8Error) -> Self {
        Error::conversion(format!("invalid UTF-8: {e}"))
    }
}

impl From<std::string::FromUtf8Error> for Error {
    fn from(e: std::string::FromUtf8Error) -> Self {
        Error::conversion(format!("invalid UTF-8: {e}"))
    }
}

impl From<std::num::TryFromIntError> for Error {
    fn from(e: std::num::TryFromIntError) -> Self {
        Error::out_of_range(e.to_string())
    }
}

//===--------------------------------------------------------------------===//
// Helpers shared by the wrappers
//===--------------------------------------------------------------------===//

/// Copies a `(pointer, length)` text view of the C API into a `String` (lossy: the API promises UTF-8).
///
/// # Safety
/// `ptr` must be null or valid for reads of `len` bytes.
pub(crate) unsafe fn string_from_raw(ptr: *const c_char, len: sys::idx_t) -> String {
    if ptr.is_null() || len == 0 {
        return String::new();
    }
    String::from_utf8_lossy(std::slice::from_raw_parts(ptr.cast::<u8>(), len as usize)).into_owned()
}

/// Borrows a `(pointer, length)` view of bytes of the C API.
///
/// # Safety
/// `ptr` must be null or valid for reads of `len` bytes for the lifetime `'a`.
pub(crate) unsafe fn bytes_from_raw<'a>(ptr: *const c_char, len: sys::idx_t) -> &'a [u8] {
    if ptr.is_null() || len == 0 {
        return &[];
    }
    std::slice::from_raw_parts(ptr.cast::<u8>(), len as usize)
}

/// Runs the C API's two-call text protocol: `render(null, 0, &mut len, err)` sizes the text, then
/// `render(buffer, len + 1, &mut len, err)` fills it.
pub(crate) fn render_text(
    render: impl Fn(*mut c_char, sys::idx_t, *mut sys::idx_t, *mut sys::duckdb_v2_error_info_handle) -> sys::DUCKDB_V2_ERROR,
) -> Result<String> {
    let mut length: sys::idx_t = 0;
    call(|err| render(std::ptr::null_mut(), 0, &mut length, err))?;
    let mut buffer = vec![0u8; length as usize + 1];
    call(|err| render(buffer.as_mut_ptr() as *mut c_char, length + 1, &mut length, err))?;
    buffer.truncate(length as usize);
    Ok(String::from_utf8_lossy(&buffer).into_owned())
}

/// Converts a Rust length to the API's `idx_t`.
#[inline]
pub(crate) fn idx(len: usize) -> sys::idx_t {
    len as sys::idx_t
}

/// Declares an owned handle wrapper: a struct holding the raw handle, with `raw()`, `from_raw()`, `into_raw()` and a
/// `Drop` that calls the matching `*_destroy`.
macro_rules! owned_handle {
    ($(#[$meta:meta])* $name:ident, $raw:ty, $destroy:path) => {
        $(#[$meta])*
        pub struct $name {
            handle: $raw,
        }

        impl $name {
            /// Wraps an owned raw handle; it is destroyed when the wrapper is dropped.
            ///
            /// # Safety
            /// `handle` must be a valid, owned handle that nothing else destroys.
            pub unsafe fn from_raw(handle: $raw) -> Self {
                Self { handle }
            }

            /// The raw handle, still owned by `self`.
            pub fn raw(&self) -> $raw {
                self.handle
            }

            /// Gives up ownership of the raw handle; the caller must destroy it.
            pub fn into_raw(self) -> $raw {
                let handle = self.handle;
                std::mem::forget(self);
                handle
            }
        }

        impl Drop for $name {
            fn drop(&mut self) {
                // SAFETY: the handle is owned and valid; it is never used again.
                unsafe {
                    $destroy(&mut self.handle);
                }
            }
        }
    };
}
pub(crate) use owned_handle;

//===--------------------------------------------------------------------===//
// Calling into DuckDB
//===--------------------------------------------------------------------===//

/// Consumes an error info handle into an [`Error`].
fn take_error(code: sys::DUCKDB_V2_ERROR, mut info: sys::duckdb_v2_error_info_handle) -> Error {
    let mut message = None;
    let mut raw = None;
    if !info.is_null() {
        // SAFETY: `info` is a live handle that we own; the text views are copied before it is destroyed.
        unsafe {
            let mut text: *const c_char = std::ptr::null();
            let mut len: sys::idx_t = 0;
            if sys::duckdb_v2_error_info_get_text(info, &mut text, &mut len) == sys::DUCKDB_V2_ERROR_NONE
                && !text.is_null()
            {
                message = Some(string_from_raw(text, len));
            }
            let mut text: *const c_char = std::ptr::null();
            let mut len: sys::idx_t = 0;
            if sys::duckdb_v2_error_info_get_raw_text(info, &mut text, &mut len) == sys::DUCKDB_V2_ERROR_NONE
                && !text.is_null()
            {
                raw = Some(string_from_raw(text, len));
            }
            sys::duckdb_v2_error_info_destroy(&mut info);
        }
    }
    let message = message.unwrap_or_else(|| "unknown error".to_string());
    let raw_message = raw.filter(|r| !r.is_empty()).unwrap_or_else(|| message.clone());
    Error { code, message, raw_message }
}

/// Calls a function of the C API and turns its failure into an [`Error`].
///
/// `f` receives the error slot to pass as the function's trailing `err` argument and returns its result code. Prefer
/// the [`api_call!`](crate::api_call) macro, which does the plumbing for a plain call.
pub fn call(f: impl FnOnce(*mut sys::duckdb_v2_error_info_handle) -> sys::DUCKDB_V2_ERROR) -> Result<()> {
    let mut info: sys::duckdb_v2_error_info_handle = std::ptr::null_mut();
    let code = f(&mut info);
    if code == sys::DUCKDB_V2_ERROR_NONE {
        if !info.is_null() {
            // SAFETY: a handle handed to us is ours to destroy.
            unsafe { sys::duckdb_v2_error_info_destroy(&mut info) };
        }
        return Ok(());
    }
    Err(take_error(code, info))
}

/// Calls `sys::duckdb_v2_*(args..., err)` and returns a [`Result<()>`](crate::Result).
///
/// The expansion contains an `unsafe` block: the caller vouches that the arguments are valid for the function.
/// ```ignore
/// let mut size = 0;
/// duckdb_ext::api_call!(sys::duckdb_v2_vector_get_size, handle, &mut size)?;
/// ```
#[macro_export]
macro_rules! api_call {
    ($function:path $(, $argument:expr)* $(,)?) => {
        $crate::error::call(|err| {
            #[allow(clippy::macro_metavars_in_unsafe)]
            let code = unsafe { $function($($argument,)* err) };
            code
        })
    };
}

//===--------------------------------------------------------------------===//
// Callbacks
//===--------------------------------------------------------------------===//

/// The text of a panic payload.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

/// Runs the body of a C callback so that nothing unwinds into DuckDB.
///
/// A panic becomes `ERROR_RUNTIME_INTERNAL`; an `Err` keeps its code. Either is written to `*err` (code and text) when
/// `err` and `*err` are non-null, as the C API requires of a callback that fails, and the code is returned.
/// `ERROR_NONE` means the body succeeded.
///
/// `err` must be null or the error slot DuckDB passed to the callback (a pointer to a live handle or to null).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn guard(err: *mut sys::duckdb_v2_error_info_handle, f: impl FnOnce() -> Result<()>) -> sys::DUCKDB_V2_ERROR {
    let error = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => return sys::DUCKDB_V2_ERROR_NONE,
        Ok(Err(error)) => error,
        Err(payload) => Error::internal(format!("panic in extension: {}", panic_message(&*payload))),
    };
    let text = if error.raw_message.is_empty() { &error.message } else { &error.raw_message };
    // SAFETY: the slot is the live one DuckDB passed to the callback; the text outlives the calls.
    unsafe {
        if !err.is_null() && !(*err).is_null() {
            sys::duckdb_v2_error_info_set_code(*err, error.code);
            sys::duckdb_v2_error_info_set_text(*err, text.as_ptr() as *const c_char, idx(text.len()));
        }
    }
    error.code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_map_codes() {
        assert_eq!(Error::invalid_input("x").code, sys::DUCKDB_V2_ERROR_INPUT_INVALID);
        assert_eq!(Error::io("x").code, sys::DUCKDB_V2_ERROR_IO_GENERAL);
        assert_eq!(Error::internal("x").code, sys::DUCKDB_V2_ERROR_RUNTIME_INTERNAL);
        assert_eq!(Error::not_implemented("x").code, sys::DUCKDB_V2_ERROR_QUERY_NOT_IMPLEMENTED);
        assert_eq!(Error::binder("x").code, sys::DUCKDB_V2_ERROR_QUERY_BINDER);
        assert_eq!(Error::conversion("x").code, sys::DUCKDB_V2_ERROR_TYPE_CONVERSION);
        assert_eq!(Error::out_of_range("x").code, sys::DUCKDB_V2_ERROR_INPUT_OUT_OF_RANGE);
        let e = Error::binder("boom");
        assert_eq!(e.to_string(), "boom");
        assert_eq!(e.raw_message, "boom");
        assert!(Error::invalid_input("x").is_invalid_input());
        assert!(!Error::invalid_input("x").is_interrupt());
    }

    #[test]
    fn guard_ok_and_err_without_slot() {
        assert_eq!(guard(std::ptr::null_mut(), || Ok(())), sys::DUCKDB_V2_ERROR_NONE);
        assert_eq!(guard(std::ptr::null_mut(), || Err(Error::io("x"))), sys::DUCKDB_V2_ERROR_IO_GENERAL);
    }

    #[test]
    fn guard_catches_panics() {
        let code = guard(std::ptr::null_mut(), || panic!("kaboom"));
        assert_eq!(code, sys::DUCKDB_V2_ERROR_RUNTIME_INTERNAL);
        // A null inner slot is tolerated too
        let mut slot: sys::duckdb_v2_error_info_handle = std::ptr::null_mut();
        let code = guard(&mut slot, || Err(Error::internal("x")));
        assert_eq!(code, sys::DUCKDB_V2_ERROR_RUNTIME_INTERNAL);
    }

    /// Compile-only: the macro expands to a well-typed call (it cannot run without a host).
    #[allow(dead_code)]
    fn api_call_expands(vector: sys::duckdb_v2_vector_handle) -> Result<usize> {
        let mut size: sys::idx_t = 0;
        crate::api_call!(sys::duckdb_v2_vector_get_size, vector, &mut size)?;
        Ok(size as usize)
    }

    #[test]
    fn panic_payloads() {
        assert_eq!(panic_message(&"abc"), "abc");
        assert_eq!(panic_message(&String::from("def")), "def");
        assert_eq!(panic_message(&42u32), "unknown panic");
    }

    #[test]
    fn byte_views() {
        // SAFETY: the pointer/length pairs describe live buffers.
        unsafe {
            assert_eq!(bytes_from_raw(std::ptr::null(), 3), b"");
            let text = b"hello";
            assert_eq!(bytes_from_raw(text.as_ptr() as *const c_char, 5), b"hello");
            assert_eq!(string_from_raw(text.as_ptr() as *const c_char, 2), "he");
        }
    }
}
