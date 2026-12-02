//! Safe Rust wrapper over DuckDB's unstable C extension API (v2), for loadable extensions.
//!
//! Mirrors the structure of the C++ API (`tools/cpp/duckdb_cpp.hpp` in the DuckDB repository), restricted to what
//! extensions like `orc` need. `duckdb_capi_sys` is re-exported as `sys` for the rare raw call.
pub use duckdb_capi_sys as sys;

// Core (error handling, handles, types, values, vectors, context, files, entry point)
pub mod chunk;
pub mod context;
pub mod entry;
pub mod error;
pub mod extension;
pub mod file_system;
pub mod logical_type;
pub mod value;
pub mod vector;

// Function registration
pub mod bind_arguments;
pub mod copy_function;
pub mod expression;
pub mod multi_file;
pub mod replacement_scan;
pub mod scalar_function;
pub mod signature;
pub mod stats;
pub mod table_function;

pub use error::{Error, Result};
