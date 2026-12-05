//! The extension being loaded.
use crate::context::{Context, Factory};
use crate::error::Result;
use crate::sys;

/// The extension that is being loaded, borrowed for the duration of the entry point.
///
/// Functionality is registered through it: `TableFunctionBuilder::register(&extension)`,
/// `MultiFileFunctionBuilder::register(&extension)`, ...
#[derive(Clone, Copy, Debug)]
pub struct Extension {
    handle: sys::duckdb_v2_extension_handle,
    context: Context,
}

impl Extension {
    /// Wraps a borrowed extension handle and the context of its load.
    pub fn from_raw(handle: sys::duckdb_v2_extension_handle, context: Context) -> Self {
        Extension { handle, context }
    }

    /// The raw handle.
    pub fn raw(&self) -> sys::duckdb_v2_extension_handle {
        self.handle
    }

    /// The context of the load.
    pub fn context(&self) -> Context {
        self.context
    }

    /// The factory of the database being loaded into.
    pub fn factory(&self) -> Result<Factory> {
        self.context.try_factory()
    }
}
