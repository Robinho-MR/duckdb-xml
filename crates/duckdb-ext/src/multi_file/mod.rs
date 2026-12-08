//! Multi-file table functions built on registered single-file readers: `read_x('file.x')`, `read_x('data/*.x')`,
//! `read_x(['a.x', 'b.x'])`.
//!
//! The wrapper adds globbing, file lists, hive partitioning, the `filename` column, `union_by_name`, and the like on
//! top of a table function that reads a *single* file. Register that
//! [`TableFunctionBuilder`](crate::table_function::TableFunctionBuilder) first; it must take the file as its only
//! positional parameter (of type `ANY`, so it can receive either the VARCHAR path or a STRUCT with the path in
//! `filename` and file options) and may use projection pushdown, the `FileRowNumber` virtual column,
//! [`TableClaimBatchCallbacks`](crate::table_function::TableClaimBatchCallbacks), statistics and
//! [`TableGetBindInfoCallbacks`](crate::table_function::TableGetBindInfoCallbacks) to take part in the multi-file
//! machinery. Every named parameter of the single-file function is also a named parameter of the multi-file one.
//!
//! ```ignore
//! TableFunctionBuilder::new("orc_scan_file", signature, OrcScan)./* ... */.register(&extension)?;
//! for name in ["read_orc", "orc_scan"] {
//!     MultiFileFunctionBuilder::new(name, "orc_scan_file")
//!         .reader_type("ORC")
//!         .file_extension("orc")
//!         .register(&extension)?;
//! }
//! ```
use std::ptr;

use crate::error::{owned_handle, Result};
use crate::extension::Extension;
use crate::sys;
use crate::table_function::{call, out, str_parts};

owned_handle!(
    /// A multi-file function handle being configured for registration.
    MultiFileFunctionHandle,
    sys::duckdb_v2_multi_file_function_handle,
    sys::duckdb_v2_multi_file_function_destroy
);

/// Builds and registers a multi-file table function; see the [module documentation](self).
#[derive(Debug)]
pub struct MultiFileFunctionBuilder {
    name: String,
    reader_type: Option<String>,
    file_extension: Option<String>,
    function_name: String,
}

impl MultiFileFunctionBuilder {
    /// Creates a builder for `name` that wraps the registered table function `function_name`.
    pub fn new(name: impl Into<String>, function_name: impl Into<String>) -> Self {
        Self { name: name.into(), reader_type: None, file_extension: None, function_name: function_name.into() }
    }

    /// Sets the reader label used in messages, such as `"Avro"`; defaults to the function name.
    pub fn reader_type(mut self, value: impl Into<String>) -> Self {
        self.reader_type = Some(value.into());
        self
    }

    /// Sets the file extension to match when reading a directory, without a leading dot. Without one, every path
    /// must match a file.
    pub fn file_extension(mut self, extension: impl Into<String>) -> Self {
        self.file_extension = Some(extension.into());
        self
    }

    /// Registers on the database of an extension, consuming the builder. Returns an error if the single-file
    /// function is missing or has an unsupported signature.
    pub fn register(self, extension: &Extension) -> Result<()> {
        let factory = extension.factory()?.raw();
        let created = out!(ptr::null_mut(), sys::duckdb_v2_multi_file_function_create, factory)?;
        // SAFETY: the function was just created and is owned by the guard
        let handle = unsafe { MultiFileFunctionHandle::from_raw(created) };
        let function = handle.raw();
        let (text, length) = str_parts(&self.name);
        call!(sys::duckdb_v2_multi_file_function_set_name, function, text, length)?;
        if let Some(file_extension) = &self.file_extension {
            let (text, length) = str_parts(file_extension);
            call!(sys::duckdb_v2_multi_file_function_set_file_extension, function, text, length)?;
        }
        if let Some(reader_type) = &self.reader_type {
            let (text, length) = str_parts(reader_type);
            call!(sys::duckdb_v2_multi_file_function_set_reader_type, function, text, length)?;
        }
        let (text, length) = str_parts(&self.function_name);
        call!(sys::duckdb_v2_multi_file_function_set_single_file_function, function, text, length)?;
        call!(sys::duckdb_v2_extension_register_multi_file_function, extension.raw(), function)
    }
}
