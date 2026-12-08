//! The extension entry point.

/// Defines the entry point DuckDB looks up when it loads a C-API (v2) extension: `<name>_init_c_api_v2`.
///
/// The body is a block returning [`Result<()>`](crate::Result); it receives the [`Extension`](crate::extension::Extension)
/// being loaded and the [`Context`](crate::context::Context) to register through. A panic or an `Err` fails the load
/// and is reported to DuckDB; nothing unwinds into the host.
///
/// ```ignore
/// duckdb_ext::entrypoint!(orc, |extension, context| {
///     register_functions(extension, context)?;
///     Ok(())
/// });
/// ```
///
/// Use it once per extension. `name` must be the name of the extension (the file stem of the loadable).
#[macro_export]
macro_rules! entrypoint {
    ($name:ident, |$extension:ident, $context:ident| $body:block) => {
        /// Entry point called by DuckDB with the extension input.
        ///
        /// # Safety
        /// `input` must be the pointer DuckDB passes to the entry point of a V2 extension.
        #[export_name = concat!(stringify!($name), "_init_c_api_v2")]
        pub unsafe extern "C" fn __duckdb_ext_init_c_api_v2(input: *mut $crate::sys::duckdb_v2_extension_input) {
            // SAFETY: DuckDB passes a valid input for the duration of the call.
            unsafe { $crate::entry::run(input, |$extension, $context| $body) }
        }
    };
}

/// Initializes the API table, then runs the extension body under [`guard`](crate::error::guard).
///
/// # Safety
/// `input` must be the pointer DuckDB passes to the entry point of a V2 extension.
#[doc(hidden)]
pub unsafe fn run(
    input: *mut crate::sys::duckdb_v2_extension_input,
    body: impl FnOnce(crate::extension::Extension, crate::context::Context) -> crate::Result<()>,
) {
    let (extension, context, err) = {
        let input = &*input;
        (input.extension, input.context, input.err)
    };
    // Without the function table nothing can be reported to the host either, so an unsupported host just returns.
    if !crate::sys::init(input) {
        return;
    }
    crate::error::guard(err, || {
        let context = crate::context::Context::from_raw(context);
        body(crate::extension::Extension::from_raw(extension, context), context)
    });
}

#[cfg(test)]
mod tests {
    // The macro expands to an exported C symbol named after the extension.
    crate::entrypoint!(example, |extension, context| {
        let _ = (extension, context);
        Ok(())
    });

    #[test]
    fn entrypoint_has_the_loader_signature() {
        let entry: unsafe extern "C" fn(*mut crate::sys::duckdb_v2_extension_input) = __duckdb_ext_init_c_api_v2;
        let _ = entry;
    }
}
