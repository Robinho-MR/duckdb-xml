//! Replacement scans: `SELECT * FROM 'file.orc'` resolving to a table function.
//!
//! A replacement scan is consulted for every table reference the catalog could not resolve. Its callback inspects
//! the name and either *claims* the reference by naming a table function (with arguments) to call instead, or
//! returns without doing anything to decline it.
//!
//! ```ignore
//! let scan = ReplacementScan::new(context.factory()).callback(|input| {
//!     let name = input.name()?;
//!     let [path] = name.parts()?.as_slice() else { return Ok(()) };
//!     if !path.to_lowercase().ends_with(".orc") {
//!         return Ok(());
//!     }
//!     input.set_function_name("read_orc")?;
//!     input.add_argument(&Value::varchar(input.context().factory(), path)?)
//! });
//! extension.register_replacement_scan(scan)?;
//! ```
//!
//! The callback is invoked from many connections at once while they bind queries: it is `Fn + Send + Sync`, and may
//! read settings through the context but must not run queries.
use std::cell::Cell;
use std::marker::PhantomData;
use std::ptr;

use crate::context::{Context, Factory};
use crate::error::{owned_handle, Error, Result};
use crate::extension::Extension;
use crate::sys;
use crate::table_function::{call, input_struct, install, out, out_string, slot_ref, str_parts};
use crate::value::Value;

//----------------------------------------------------------------------------------------------------------------------
// QualifiedName
//----------------------------------------------------------------------------------------------------------------------

/// A possibly qualified name (`catalog.schema.name`) as a list of parts. Owned; destroyed on drop.
pub struct QualifiedName {
    raw: sys::duckdb_v2_qname_handle,
}

impl QualifiedName {
    /// Takes ownership of a name handle.
    ///
    /// # Safety
    /// `raw` must be a valid name handle owned by the caller; it is destroyed when the wrapper is dropped.
    pub unsafe fn from_raw(raw: sys::duckdb_v2_qname_handle) -> Self {
        Self { raw }
    }

    /// The raw handle (still owned by `self`).
    pub fn raw(&self) -> sys::duckdb_v2_qname_handle {
        self.raw
    }

    /// Parses a name written the way SQL writes it (`schema."my table"`).
    pub fn parse(text: &str) -> Result<Self> {
        let (text, length) = str_parts(text);
        let raw = out!(ptr::null_mut(), sys::duckdb_v2_qname_parse, text, length)?;
        Ok(Self { raw })
    }

    /// Builds a name from its parts, outermost first. The parts are copied.
    pub fn from_parts<S: AsRef<str>>(parts: &[S]) -> Result<Self> {
        let mut pointers: Vec<*const std::ffi::c_char> = parts.iter().map(|part| str_parts(part.as_ref()).0).collect();
        let lengths: Vec<sys::idx_t> = parts.iter().map(|part| part.as_ref().len() as sys::idx_t).collect();
        let raw = out!(
            ptr::null_mut(),
            sys::duckdb_v2_qname_create,
            pointers.as_mut_ptr(),
            lengths.as_ptr(),
            parts.len() as sys::idx_t
        )?;
        Ok(Self { raw })
    }

    /// How many parts the name has: 1 for an unqualified name.
    pub fn part_count(&self) -> Result<usize> {
        out!(0, sys::duckdb_v2_qname_get_part_count, self.raw).map(|count| count as usize)
    }

    /// One part of the name (copied).
    pub fn part(&self, index: usize) -> Result<String> {
        out_string!(sys::duckdb_v2_qname_get_part, self.raw, index as sys::idx_t)
    }

    /// All parts of the name, outermost first (copied).
    pub fn parts(&self) -> Result<Vec<String>> {
        (0..self.part_count()?).map(|index| self.part(index)).collect()
    }

    /// Whether two names have the same parts.
    pub fn equals(&self, other: &QualifiedName) -> Result<bool> {
        out!(false, sys::duckdb_v2_qname_equals, self.raw, other.raw)
    }
}

impl Drop for QualifiedName {
    fn drop(&mut self) {
        // SAFETY: the name is owned by this wrapper and destroyed exactly once
        unsafe { sys::duckdb_v2_qname_destroy(&mut self.raw) };
    }
}

impl std::fmt::Debug for QualifiedName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.parts() {
            Ok(parts) => f.debug_tuple("QualifiedName").field(&parts).finish(),
            Err(_) => f.write_str("QualifiedName(<invalid>)"),
        }
    }
}

//----------------------------------------------------------------------------------------------------------------------
// Replacement scan
//----------------------------------------------------------------------------------------------------------------------

input_struct!(
    /// What the replacement scan callback works with. Valid for the duration of the callback.
    ReplacementScanInput,
    sys::duckdb_v2_replacement_scan_info_handle
);

impl<'a> ReplacementScanInput<'a> {
    /// The name the catalog could not resolve, as written in the query: an unqualified reference has a single part,
    /// and for a file-backed one that part is the path with the quotes stripped. An owned copy.
    pub fn name(&self) -> Result<QualifiedName> {
        let raw = out!(ptr::null_mut(), sys::duckdb_v2_replacement_scan_get_name, self.raw)?;
        // SAFETY: the returned name is owned by the caller
        Ok(unsafe { QualifiedName::from_raw(raw) })
    }

    /// Claims the reference by naming an (unqualified) table function to call instead; supply its arguments with
    /// [`Self::add_argument`] and [`Self::add_named_argument`]. The name is not resolved here: an unknown function
    /// fails later, when the replacement is bound. The three claim forms (function, subquery, collection) are
    /// mutually exclusive. Calling this again replaces the name and keeps the arguments added so far.
    pub fn set_function_name(&self, name: &str) -> Result<()> {
        self.set_qualified_function_name(&QualifiedName::from_parts(&[name])?)
    }

    /// [`Self::set_function_name`] for a function in a particular schema or catalog.
    pub fn set_qualified_function_name(&self, name: &QualifiedName) -> Result<()> {
        call!(sys::duckdb_v2_replacement_scan_set_function_name, self.raw, name.raw())
    }

    /// Appends a positional argument to the claimed table function, in the order added and before any named ones.
    /// The value is copied. Requires [`Self::set_function_name`] first.
    pub fn add_argument(&self, value: &Value) -> Result<()> {
        call!(sys::duckdb_v2_replacement_scan_add_argument, self.raw, value.raw())
    }

    /// Appends a named argument (`name := value`) to the claimed table function. Requires
    /// [`Self::set_function_name`] first.
    pub fn add_named_argument(&self, name: &str, value: &Value) -> Result<()> {
        let (name, name_length) = str_parts(name);
        call!(sys::duckdb_v2_replacement_scan_add_named_argument, self.raw, name, name_length, value.raw())
    }

    /// Claims the reference by naming a query to run instead. The text is parsed here and must be exactly one
    /// `SELECT` statement.
    pub fn set_subquery(&self, sql: &str) -> Result<()> {
        let (sql, sql_length) = str_parts(sql);
        call!(sys::duckdb_v2_replacement_scan_set_subquery, self.raw, sql, sql_length)
    }

    /// Sets the alias the claimed replacement is bound under. An alias written in the query takes precedence;
    /// without either, the reference's own name (the path, for a file) is used.
    pub fn set_alias(&self, alias: &str) -> Result<()> {
        let (alias, alias_length) = str_parts(alias);
        call!(sys::duckdb_v2_replacement_scan_set_alias, self.raw, alias, alias_length)
    }
}

type Callback = Box<dyn for<'a, 'b> Fn(&'a mut ReplacementScanInput<'b>) -> Result<()> + Send + Sync>;

/// The closure of a scan: the user data of the registered scan.
struct ReplacementScanInfo {
    callback: Callback,
}

owned_handle!(ReplacementScanHandle, sys::duckdb_v2_replacement_scan_handle, sys::duckdb_v2_replacement_scan_destroy);

/// A replacement scan being built; see the [module documentation](self). Register it with
/// [`Extension::register_replacement_scan`].
pub struct ReplacementScan {
    factory: sys::duckdb_v2_factory_handle,
    callback: Option<Callback>,
}

impl ReplacementScan {
    /// Starts a replacement scan; it can only be registered on the database `factory` belongs to.
    #[must_use]
    pub fn new(factory: Factory) -> Self {
        Self { factory: factory.raw(), callback: None }
    }

    /// Sets the callback, invoked once per table reference the catalog could not resolve; it claims the reference
    /// or declines it by returning without claiming. Required. It may run on many connections at once.
    #[must_use]
    pub fn callback(
        mut self,
        callback: impl for<'a, 'b> Fn(&'a mut ReplacementScanInput<'b>) -> Result<()> + Send + Sync + 'static,
    ) -> Self {
        self.callback = Some(Box::new(callback));
        self
    }

    fn register(self, extension: sys::duckdb_v2_extension_handle) -> Result<()> {
        let callback = self.callback.ok_or_else(|| Error::invalid_input("a replacement scan needs a callback"))?;
        let created = out!(ptr::null_mut(), sys::duckdb_v2_replacement_scan_create, self.factory)?;
        // SAFETY: the scan was just created and is owned by the guard
        let handle = unsafe { ReplacementScanHandle::from_raw(created) };
        let scan = handle.raw();
        call!(sys::duckdb_v2_replacement_scan_set_callback, scan, Some(trampoline))?;
        // The closure rides the user data slot; the engine destroys it with the instance
        install(ReplacementScanInfo { callback }, |opaque| {
            call!(sys::duckdb_v2_replacement_scan_set_user_data, scan, opaque)
        })?;
        call!(sys::duckdb_v2_extension_register_replacement_scan, extension, scan)
    }
}

impl Extension {
    /// Registers a replacement scan on the database of this extension, visible to every connection until the
    /// instance is destroyed. A scan cannot be unregistered.
    pub fn register_replacement_scan(&self, scan: ReplacementScan) -> Result<()> {
        scan.register(self.raw())
    }
}

unsafe extern "C" fn trampoline(
    info: sys::duckdb_v2_replacement_scan_info_handle,
    context: sys::duckdb_v2_context_handle,
    err: *mut sys::duckdb_v2_error_info_handle,
) {
    let _ = crate::error::guard(err, || {
        let ptr = out!(ptr::null_mut::<std::ffi::c_void>(), sys::duckdb_v2_replacement_scan_get_user_data, info)?;
        // SAFETY: the user data of the scan is the `ReplacementScanInfo` slot installed at registration
        let scan: &ReplacementScanInfo = unsafe { slot_ref(ptr, "replacement scan")? };
        (scan.callback)(&mut ReplacementScanInput::new(info, context))
    });
}
