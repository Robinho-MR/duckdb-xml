//! User-defined table functions and their scan lifecycle.
//!
//! Implement [`TableFunctionCallbacks`] to bind arguments and declare output columns, initialize shared and
//! worker-local scan state, and produce chunks. [`TableFunctionBuilder`] registers the implementation and configures
//! projection pushdown. Optional progress reports help DuckDB track execution. Functions that can apply the query's
//! filters themselves implement [`TableFilterPushdownCallbacks`] on top, and functions that can describe the batches
//! they produce implement [`TablePartitioningCallbacks`]. Readers wrapped by a
//! [`MultiFileFunctionBuilder`](crate::multi_file::MultiFileFunctionBuilder) can also implement
//! [`TableGetBindInfoCallbacks`] and [`TableClaimBatchCallbacks`].
//!
//! Beyond that, this module has three extension points `duckdb-neo` lacks: [`TableStatisticsCallbacks`]
//! (`with_statistics`), [`TableMetricsCallbacks`] (`with_metrics`) and virtual columns (`with_virtual_column`).
//!
//! The lifecycle of a scan is
//!
//! 1. **bind** ([`TableFunctionCallbacks::bind`]), once per call site while the query is planned: declares the result
//!    columns and returns the *bind data*;
//! 2. **filter pushdown**, optional, while the query is optimized;
//! 3. **init global** ([`TableFunctionCallbacks::init_global_state`]), once per scan: creates the *global state* shared
//!    by all scanning threads and the maximum thread count;
//! 4. **init local** ([`TableFunctionCallbacks::init_local_state`]), once per scanning thread: creates the *local state*
//!    of that thread;
//! 5. **claim batch**, optional, on a thread that wants its next unit of work;
//! 6. **exec** ([`TableFunctionCallbacks::exec`]), repeatedly, until it leaves the output chunk empty.
//!
//! # State and threading
//!
//! The implementation is stored in the registered function and called concurrently from many threads, hence
//! `Send + Sync + 'static`. The bind data and global state are shared and read as `&T` (`Send + Sync`: use interior
//! mutability for the rare mutation); the local state belongs to one scanning thread and is read as `&mut T`, and may
//! be created on one thread and used or dropped on another (`Send`). Reading a slot with a type other than the one it
//! was stored with is an [`Error`], not undefined behaviour.
//!
//! # Ownership
//!
//! Everything handed to the engine (the implementation, the states) is owned by the engine from then on and destroyed
//! with the matching destructor when the engine is done with it: the implementation when the database shuts down, the
//! bind data when the bound call site is destroyed, the global state at the end of the scan, the local state at the
//! end of the thread's scan.
//!
//! # Example
//!
//! ```ignore
//! struct CountTo;
//!
//! impl TableFunctionCallbacks for CountTo {
//!     type BindData = i64;
//!     type GlobalState = std::sync::atomic::AtomicI64;
//!     type LocalState = ();
//!
//!     fn bind(&self, context: &Context, arguments: Vec<BindArgument>, bind: BindFunctionHandle<'_>) -> Result<i64> {
//!         let n = arguments[0].value.as_ref().ok_or_else(|| Error::invalid_input("n must be constant"))?.get_i64()?;
//!         bind.add_result_column("i", &context.factory().create_type(LogicalTypeId::Bigint)?)?;
//!         bind.set_cardinality(n as usize, true)?;
//!         Ok(n)
//!     }
//!
//!     fn init_global_state(&self, _: &i64, _: &Context, _: InitColumnData<'_>) -> Result<(Option<AtomicI64>, Option<usize>)> {
//!         Ok((Some(AtomicI64::new(0)), None))
//!     }
//!
//!     fn exec(&self, n: &i64, global: Option<&AtomicI64>, _: Option<&mut ()>, _: &Context, output: DataChunk<'_>, _: ExecColumnInfo<'_>) -> Result<()> {
//!         /* write at most one vector of rows, leave the chunk empty when done */
//!         Ok(())
//!     }
//! }
//!
//! let signature = SignatureBuilder::new().param(FunctionParameter::with_type("n", bigint));
//! TableFunctionBuilder::new("count_to", signature, CountTo).register(&extension)?;
//! ```
use std::any::{type_name, Any, TypeId};
use std::ffi::{c_char, c_void};
use std::marker::PhantomData;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

use crate::bind_arguments::{BindArgument, BindArguments};
use crate::chunk::DataChunk;
use crate::context::Context;
use crate::error::{self, owned_handle, Error, Result};
use crate::expression::Expression;
use crate::extension::Extension;
use crate::logical_type::LogicalType;
use crate::signature::SignatureBuilder;
use crate::stats::Stats;
use crate::sys;
use crate::value::Value;

#[cfg(not(target_pointer_width = "64"))]
compile_error!("duckdb-ext requires a 64-bit target: column indices are `usize` and virtual columns start at 2^63");

//----------------------------------------------------------------------------------------------------------------------
// Shared internals (also used by the other registration modules)
//----------------------------------------------------------------------------------------------------------------------

/// Calls a sys function whose last parameter is the error slot: `call!(sys::f, a, b)` is `f(a, b, err)`.
macro_rules! call {
    ($f:path $(, $arg:expr)* $(,)?) => {
        $crate::error::call(|err| unsafe { $f($($arg,)* err) })
    };
}

/// Calls a sys function with one out-parameter before the error slot: `out!(init, sys::f, a)` is `f(a, &mut v, err)`
/// and evaluates to `Result<V>`, `V` being the type of `init`.
macro_rules! out {
    ($init:expr, $f:path $(, $arg:expr)* $(,)?) => {{
        let mut value = $init;
        $crate::error::call(|err| unsafe { $f($($arg,)* &mut value, err) }).map(|()| value)
    }};
}

/// Like `out!`, for functions with a borrowed `(ptr, len)` string out-parameter pair; evaluates to `Result<String>`.
macro_rules! out_string {
    ($f:path $(, $arg:expr)* $(,)?) => {{
        let mut text: *const ::std::ffi::c_char = ::std::ptr::null();
        let mut length: $crate::sys::idx_t = 0;
        $crate::error::call(|err| unsafe { $f($($arg,)* &mut text, &mut length, err) })
            // SAFETY: on success the engine returned a string of `length` bytes that is valid until the handle is
            // changed or destroyed; it is copied right away
            .map(|()| unsafe { $crate::error::string_from_raw(text, length) })
    }};
}

/// Generates a method reading a shared slot (bind data, global state, ...) through a sys getter taking `self.raw`.
macro_rules! state_ref {
    ($(#[$meta:meta])* $name:ident, $what:literal, $f:path) => {
        $(#[$meta])*
        pub fn $name<T: 'static>(&self) -> $crate::error::Result<&'a T> {
            let ptr = $crate::table_function::out!(::std::ptr::null_mut::<::std::ffi::c_void>(), $f, self.raw)?;
            // SAFETY: the slot outlives the callback this input is handed to ('a)
            unsafe { $crate::table_function::slot_ref(ptr, $what) }
        }
    };
}

/// Generates a method reading a slot that only one thread uses as `&mut T`. It can be taken once per callback, which
/// keeps the exclusive borrows from aliasing.
macro_rules! state_mut {
    ($(#[$meta:meta])* $name:ident, $what:literal, $f:path) => {
        $(#[$meta])*
        pub fn $name<T: 'static>(&self) -> $crate::error::Result<&'a mut T> {
            if self.taken.replace(true) {
                return Err($crate::error::Error::invalid_input(concat!(
                    $what,
                    " was already borrowed in this callback"
                )));
            }
            let ptr = $crate::table_function::out!(::std::ptr::null_mut::<::std::ffi::c_void>(), $f, self.raw)?;
            // SAFETY: the slot belongs to this thread's scan and outlives the callback ('a); `taken` guarantees that
            // no other reference to it was handed out in this callback
            unsafe { $crate::table_function::slot_mut(ptr, $what) }
        }
    };
}

/// Generates a method handing a value over to the engine as a slot (`set_bind_data`, `set_global_state`, ...).
macro_rules! state_set {
    ($(#[$meta:meta])* $name:ident, [$($bound:tt)+], $f:path) => {
        $(#[$meta])*
        pub fn $name<T: $($bound)+ + 'static>(&self, value: T) -> $crate::error::Result<()> {
            $crate::table_function::install(value, |opaque| $crate::table_function::call!($f, self.raw, opaque))
        }
    };
}

/// Declares an input struct: the raw sys handle, the borrowed context and the lifetime of the callback.
macro_rules! input_struct {
    ($(#[$meta:meta])* $name:ident, $raw:ty) => {
        $(#[$meta])*
        pub struct $name<'a> {
            raw: $raw,
            context: Context,
            #[allow(dead_code)]
            taken: Cell<bool>,
            _callback: PhantomData<&'a ()>,
        }

        impl<'a> $name<'a> {
            pub(crate) fn new(raw: $raw, context: $crate::sys::duckdb_v2_context_handle) -> Self {
                Self {
                    raw,
                    context: Context::from_raw(context),
                    taken: Cell::new(false),
                    _callback: PhantomData,
                }
            }

            /// The context of the query. Borrowed, valid for the duration of the callback.
            pub fn context(&self) -> Context {
                self.context
            }
        }
    };
}

/// Declares an extern "C" trampoline that finds the closure `$field` in the function's info struct (`$info`, the
/// user data of the function) and calls it with a fresh `$input`.
macro_rules! trampoline {
    ($name:ident, $handle:ty, $user_data:path, $info:ty, $field:ident, $input:ident) => {
        unsafe extern "C" fn $name(
            handle: $handle,
            context: $crate::sys::duckdb_v2_context_handle,
            err: *mut $crate::sys::duckdb_v2_error_info_handle,
        ) {
            let _ = $crate::error::guard(err, || {
                let ptr =
                    $crate::table_function::out!(::std::ptr::null_mut::<::std::ffi::c_void>(), $user_data, handle)?;
                // SAFETY: the user data of the function is the `$info` slot installed at registration
                let function: &$info = unsafe { $crate::table_function::slot_ref(ptr, "function")? };
                let callback =
                    function.$field.as_ref().ok_or_else(|| $crate::table_function::missing(stringify!($field)))?;
                callback(&mut $input::new(handle, context))
            });
        }
    };
}

pub(crate) use {call, input_struct, out, out_string, state_mut, state_ref, state_set, trampoline};

pub(crate) fn missing(callback: &str) -> Error {
    Error::internal(format!("the {callback} callback was invoked but is not set"))
}

/// The `(pointer, length)` pair of a string, as the C API takes strings.
pub(crate) fn str_parts(text: &str) -> (*const c_char, sys::idx_t) {
    (text.as_ptr().cast(), text.len() as sys::idx_t)
}

/// A typed value behind a `void *`. `repr(C)` keeps `type_id` at offset 0 for every `T`, so the type can be checked
/// before the slot is interpreted.
#[repr(C)]
struct Slot<T> {
    type_id: TypeId,
    value: T,
}

unsafe extern "C" fn destroy_slot<T>(ptr: *mut c_void) {
    if !ptr.is_null() {
        // A destructor must not unwind into the engine
        let _ = catch_unwind(AssertUnwindSafe(|| drop(Box::from_raw(ptr.cast::<Slot<T>>()))));
    }
}

/// Boxes `value` into a slot and describes it as the C API's opaque (pointer, destructor, no equality) triple.
pub(crate) fn into_opaque<T: 'static>(value: T) -> sys::duckdb_v2_opaque {
    let slot = Box::new(Slot { type_id: TypeId::of::<T>(), value });
    sys::duckdb_v2_opaque { ptr: Box::into_raw(slot).cast(), destroy: Some(destroy_slot::<T>), equals: None }
}

/// Hands `value` to the engine through `set` (which receives the opaque). The engine takes ownership when `set`
/// succeeds; when it fails the slot is destroyed here.
pub(crate) fn install<T: 'static>(value: T, set: impl FnOnce(*mut sys::duckdb_v2_opaque) -> Result<()>) -> Result<()> {
    let mut opaque = into_opaque(value);
    let result = set(&mut opaque);
    if result.is_err() {
        if let Some(destroy) = opaque.destroy {
            // SAFETY: the engine did not take ownership
            unsafe { destroy(opaque.ptr) };
        }
    }
    result
}

fn check_slot<T: 'static>(ptr: *mut c_void, what: &str) -> Result<()> {
    if ptr.is_null() {
        return Err(Error::invalid_input(format!("no {what} was set")));
    }
    // SAFETY: every slot is a `repr(C)` `Slot<_>`, which starts with its `TypeId`
    let stored = unsafe { *ptr.cast::<TypeId>() };
    if stored != TypeId::of::<T>() {
        return Err(Error::invalid_input(format!("the {what} is not a `{}`", type_name::<T>())));
    }
    Ok(())
}

/// Reads a slot as `&T`, checking the type.
///
/// # Safety
/// `ptr` must be null or a slot created by [`into_opaque`] that stays alive for `'a`.
pub(crate) unsafe fn slot_ref<'a, T: 'static>(ptr: *mut c_void, what: &str) -> Result<&'a T> {
    check_slot::<T>(ptr, what)?;
    Ok(&(*ptr.cast::<Slot<T>>()).value)
}

/// Reads a slot as `&mut T`, checking the type.
///
/// # Safety
/// As [`slot_ref`], and no other reference to the slot may be alive.
pub(crate) unsafe fn slot_mut<'a, T: 'static>(ptr: *mut c_void, what: &str) -> Result<&'a mut T> {
    check_slot::<T>(ptr, what)?;
    Ok(&mut (*ptr.cast::<Slot<T>>()).value)
}

owned_handle!(
    /// A data source handle being configured for registration.
    DataSourceHandle, sys::duckdb_v2_data_source_handle,
    sys::duckdb_v2_data_source_destroy
);

owned_handle!(
    /// A table function handle being configured for registration.
    TableFunctionHandle, sys::duckdb_v2_table_function_handle,
    sys::duckdb_v2_table_function_destroy
);

/// Reads a slot through a sys getter taking the handle, as `&T`.
macro_rules! get_ref {
    ($t:ty, $what:literal, $f:path, $handle:expr) => {{
        let ptr = out!(ptr::null_mut::<c_void>(), $f, $handle)?;
        // SAFETY: the slot outlives the callback this is called from
        unsafe { slot_ref::<$t>(ptr, $what) }?
    }};
}

/// Like `get_ref!`, but a slot that was not set is `None`.
macro_rules! get_opt_ref {
    ($t:ty, $what:literal, $f:path, $handle:expr) => {{
        let ptr = out!(ptr::null_mut::<c_void>(), $f, $handle)?;
        if ptr.is_null() {
            None
        } else {
            // SAFETY: the slot outlives the callback this is called from
            Some(unsafe { slot_ref::<$t>(ptr, $what) }?)
        }
    }};
}

/// Like `get_opt_ref!`, as `&mut T`. Only for the local state, which belongs to the thread of the callback and is
/// read once per callback.
macro_rules! get_opt_mut {
    ($t:ty, $what:literal, $f:path, $handle:expr) => {{
        let ptr = out!(ptr::null_mut::<c_void>(), $f, $handle)?;
        if ptr.is_null() {
            None
        } else {
            // SAFETY: the slot belongs to this thread's scan and outlives the callback; no other reference to it is
            // handed out in the callback
            Some(unsafe { slot_mut::<$t>(ptr, $what) }?)
        }
    }};
}

/// Declares the extern "C" callback `$name` of a table function trait bound `$bound`: the function the engine calls
/// runs `$body` on `$info` (the handle) and `$context`, with the errors and panics reported to the engine.
macro_rules! callback {
    ($name:ident, $bound:ident, $handle:ty, |$info:ident, $context:ident| $body:block) => {
        unsafe extern "C" fn $name<T: $bound>(
            $info: $handle,
            context: sys::duckdb_v2_context_handle,
            err: *mut sys::duckdb_v2_error_info_handle,
        ) {
            let _ = error::guard(err, || -> Result<()> {
                let $context = Context::from_raw(context);
                $body
            });
        }
    };
}

//----------------------------------------------------------------------------------------------------------------------
// Enums
//----------------------------------------------------------------------------------------------------------------------

/// The order guarantee of the rows a table function call produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum OrderPreservation {
    /// The rows arrive in no particular order; a multi-threaded scan then runs in parallel into query results.
    None = sys::DUCKDB_V2_ORDER_PRESERVATION_NO_ORDER,
    /// The rows arrive in insertion order (the default).
    Insertion = sys::DUCKDB_V2_ORDER_PRESERVATION_INSERTION_ORDER,
    /// The rows have a fixed order that must be kept.
    Fixed = sys::DUCKDB_V2_ORDER_PRESERVATION_FIXED_ORDER,
}

/// A column a function can produce next to the columns it declares in bind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum VirtualColumn {
    /// `file_row_number`: a BIGINT with the position of the row in the file it was read from, counting from 0.
    /// Produced by a function that reads a single file when it is wrapped in a multi-file function.
    FileRowNumber = sys::DUCKDB_V2_TABLE_VIRTUAL_COLUMN_FILE_ROW_NUMBER,
}

/// The first column index that stands for a virtual column rather than a declared one.
pub const VIRTUAL_COLUMN_START: usize = 1 << 63;

/// Whether a column index reported by `get_column_index` stands for a virtual column.
pub fn is_virtual_column(column_index: usize) -> bool {
    column_index >= VIRTUAL_COLUMN_START
}

/// The virtual column a column index stands for.
pub fn virtual_column(column_index: usize) -> Result<VirtualColumn> {
    match column_index.checked_sub(VIRTUAL_COLUMN_START) {
        Some(0) => Ok(VirtualColumn::FileRowNumber),
        _ => Err(Error::invalid_input(format!("column index {column_index} is not a known virtual column"))),
    }
}

/// A column the scan has to produce: a declared one, or a virtual one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanColumn {
    /// The declared column (in `add_result_column` order) with this index.
    Declared(usize),
    /// A virtual column.
    Virtual(VirtualColumn),
}

impl ScanColumn {
    fn from_index(column_index: usize) -> Result<Self> {
        if is_virtual_column(column_index) {
            virtual_column(column_index).map(ScanColumn::Virtual)
        } else {
            Ok(ScanColumn::Declared(column_index))
        }
    }
}

/// Whether, and how, a scan's partitions line up with a set of columns.
///
/// Reported by [`TablePartitioningCallbacks::partitioning`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum TablePartitionInfo {
    /// The scan is not known to be partitioned by the requested columns.
    NotPartitioned = sys::DUCKDB_V2_TABLE_PARTITION_INFO_NOT_PARTITIONED,
    /// Each produced partition carries exactly one distinct value for the requested columns.
    ///
    /// The only variant that unlocks the partitioned aggregate optimization.
    SingleValuePartitions = sys::DUCKDB_V2_TABLE_PARTITION_INFO_SINGLE_VALUE_PARTITIONS,
    /// The produced partitions overlap only at their boundaries.
    OverlappingPartitions = sys::DUCKDB_V2_TABLE_PARTITION_INFO_OVERLAPPING_PARTITIONS,
    /// The produced partitions are disjoint ranges.
    DisjointPartitions = sys::DUCKDB_V2_TABLE_PARTITION_INFO_DISJOINT_PARTITIONS,
}

//----------------------------------------------------------------------------------------------------------------------
// Callback data
//----------------------------------------------------------------------------------------------------------------------

/// Callback-scoped output-schema builder.
#[derive(Debug)]
pub struct BindFunctionHandle<'a> {
    handle: sys::duckdb_v2_table_function_bind_info_handle,
    _callback: PhantomData<&'a ()>,
}

impl<'a> BindFunctionHandle<'a> {
    /// Appends a result column in declaration order. At least one column is required, and the type must be a
    /// concrete type (`ANY` is rejected).
    pub fn add_result_column(&self, name: &str, logical_type: &LogicalType) -> Result<()> {
        let (name, name_length) = str_parts(name);
        call!(sys::duckdb_v2_table_function_bind_add_result_column, self.handle, name, name_length, logical_type.raw())
    }

    /// Hints the output row count to the optimizer; a different actual count is not an error.
    /// Setting `is_exact` also makes the estimate an upper bound.
    pub fn set_cardinality(&self, cardinality: usize, is_exact: bool) -> Result<()> {
        call!(sys::duckdb_v2_table_function_bind_set_cardinality, self.handle, cardinality as sys::idx_t, is_exact)
    }

    /// Sets the output ordering; defaults to [`OrderPreservation::Insertion`]. [`OrderPreservation::None`] allows
    /// parallel output without a partition-data callback.
    pub fn set_order(&self, order: OrderPreservation) -> Result<()> {
        call!(
            sys::duckdb_v2_table_function_bind_set_order_preservation,
            self.handle,
            order as sys::DUCKDB_V2_ORDER_PRESERVATION
        )
    }
}

/// Column layout of the scan's output during the exec callback.
///
/// With projection pushdown enabled, the columns here are the subset of declared columns the query actually uses.
#[derive(Debug)]
pub struct ExecColumnInfo<'a> {
    handle: sys::duckdb_v2_data_source_exec_info_handle,
    _callback: PhantomData<&'a ()>,
}

impl<'a> ExecColumnInfo<'a> {
    /// Returns the number of columns the scan produces (the number of vectors in the output chunk).
    pub fn count(&self) -> Result<usize> {
        out!(0, sys::duckdb_v2_data_source_exec_get_column_count, self.handle).map(|count| count as usize)
    }

    /// Returns the index of the declared column that the scan's column at `index` stands for. Virtual columns are
    /// reported as an index at or above [`VIRTUAL_COLUMN_START`]; see [`Self::scan_column`].
    ///
    /// Fails if `index` is out of bounds.
    pub fn get_column_index(&self, index: usize) -> Result<usize> {
        out!(0, sys::duckdb_v2_data_source_exec_get_column_index, self.handle, index as sys::idx_t)
            .map(|index| index as usize)
    }

    /// [`Self::get_column_index`], with virtual columns resolved.
    pub fn scan_column(&self, index: usize) -> Result<ScanColumn> {
        ScanColumn::from_index(self.get_column_index(index)?)
    }
}

#[derive(Clone, Copy, Debug)]
enum InitColumnHandle {
    Local(sys::duckdb_v2_data_source_init_local_info_handle),
    Global(sys::duckdb_v2_data_source_init_global_info_handle),
}

/// Projected-column metadata supplied during table-function initialization.
#[derive(Debug)]
pub struct InitColumnData<'a> {
    handle: InitColumnHandle,
    _callback: PhantomData<&'a ()>,
}

impl<'a> InitColumnData<'a> {
    /// Returns the number of columns the scan produces: with projection pushdown the columns the query uses (the
    /// number of vectors in the output chunk), else the declared columns.
    pub fn count(&self) -> Result<usize> {
        match self.handle {
            InitColumnHandle::Local(handle) => {
                out!(0, sys::duckdb_v2_data_source_init_local_get_column_count, handle)
            }
            InitColumnHandle::Global(handle) => {
                out!(0, sys::duckdb_v2_data_source_init_global_get_column_count, handle)
            }
        }
        .map(|count| count as usize)
    }

    /// Maps a projected position to its bind-declared result-column index. The identity without projection
    /// pushdown. Virtual columns are reported as an index at or above [`VIRTUAL_COLUMN_START`]; see
    /// [`Self::scan_column`].
    pub fn get_column_index(&self, projected_index: usize) -> Result<usize> {
        match self.handle {
            InitColumnHandle::Local(handle) => out!(
                0,
                sys::duckdb_v2_data_source_init_local_get_column_index,
                handle,
                projected_index as sys::idx_t
            ),
            InitColumnHandle::Global(handle) => out!(
                0,
                sys::duckdb_v2_data_source_init_global_get_column_index,
                handle,
                projected_index as sys::idx_t
            ),
        }
        .map(|index| index as usize)
    }

    /// [`Self::get_column_index`], with virtual columns resolved.
    pub fn scan_column(&self, projected_index: usize) -> Result<ScanColumn> {
        ScanColumn::from_index(self.get_column_index(projected_index)?)
    }
}

/// Candidate filters and column mappings offered for pushdown.
///
/// A function with projection pushdown is offered the single-column predicates once more right before the scan
/// starts (accepting then has no effect), which is how the callback of a function wrapped in a multi-file function
/// sees them.
#[derive(Debug)]
pub struct PushdownData<'a> {
    handle: sys::duckdb_v2_table_function_filter_pushdown_info_handle,
    _callback: PhantomData<&'a ()>,
}

impl<'a> PushdownData<'a> {
    /// Returns the number of columns in the pushdown-time column list (what [`Expression::column_index`] indexes).
    pub fn count(&self) -> Result<usize> {
        out!(0, sys::duckdb_v2_table_function_filter_pushdown_get_column_count, self.handle).map(|count| count as usize)
    }

    /// Maps a pushdown-time position to its bind-declared column index. Virtual columns are reported as an index at
    /// or above [`VIRTUAL_COLUMN_START`]; see [`Self::scan_column`].
    pub fn get_column_index(&self, projected_index: usize) -> Result<usize> {
        out!(
            0,
            sys::duckdb_v2_table_function_filter_pushdown_get_column_index,
            self.handle,
            projected_index as sys::idx_t
        )
        .map(|index| index as usize)
    }

    /// [`Self::get_column_index`], with virtual columns resolved.
    pub fn scan_column(&self, projected_index: usize) -> Result<ScanColumn> {
        ScanColumn::from_index(self.get_column_index(projected_index)?)
    }

    /// Returns the number of filter predicates offered for pushdown, combined with `AND`.
    pub fn filter_count(&self) -> Result<usize> {
        out!(0, sys::duckdb_v2_table_function_filter_pushdown_get_filter_count, self.handle).map(|count| count as usize)
    }

    /// Borrows the bound boolean filter expression at `index` for the duration of the callback.
    pub fn filter(&self, index: usize) -> Result<Expression<'a>> {
        let handle = out!(
            ptr::null_mut(),
            sys::duckdb_v2_table_function_filter_pushdown_get_filter,
            self.handle,
            index as sys::idx_t
        )?;
        // SAFETY: the expression is borrowed from the engine and valid for the duration of the callback
        Ok(unsafe { Expression::from_raw(handle) })
    }

    /// Accepts responsibility for applying the filter at `index` in the table function.
    ///
    /// DuckDB stops applying accepted filters, so every emitted row must satisfy them. Unaccepted filters remain
    /// enforced by DuckDB.
    pub fn accept_pushdown(&self, index: usize) -> Result<()> {
        call!(sys::duckdb_v2_table_function_filter_pushdown_accept, self.handle, index as sys::idx_t)
    }
}

/// What a downstream operator wants to know about the batch just produced.
#[derive(Debug)]
pub struct PartitionData<'a> {
    handle: sys::duckdb_v2_data_source_partition_data_info_handle,
    _callback: PhantomData<&'a ()>,
}

impl<'a> PartitionData<'a> {
    /// Returns whether a downstream operator needs this batch's ordering position.
    pub fn requires_batch_index(&self) -> Result<bool> {
        out!(false, sys::duckdb_v2_data_source_partition_data_requires_batch_index, self.handle)
    }

    /// Returns whether a downstream operator needs this batch's partitioning-column values.
    ///
    /// When true, call [`set_partition_value`](Self::set_partition_value) once for every index below
    /// [`count`](Self::count).
    pub fn requires_partition_columns(&self) -> Result<bool> {
        out!(false, sys::duckdb_v2_data_source_partition_data_requires_partition_columns, self.handle)
    }

    /// Returns the number of partitioning columns values are requested for.
    ///
    /// Zero when [`requires_partition_columns`](Self::requires_partition_columns) is false.
    pub fn count(&self) -> Result<usize> {
        out!(0, sys::duckdb_v2_data_source_partition_data_get_partition_column_count, self.handle)
            .map(|count| count as usize)
    }

    /// Maps a requested partitioning column to its bind-declared column index.
    pub fn get_column_index(&self, partition_index: usize) -> Result<usize> {
        out!(
            0,
            sys::duckdb_v2_data_source_partition_data_get_partition_column_index,
            self.handle,
            partition_index as sys::idx_t
        )
        .map(|index| index as usize)
    }

    /// Reports the single value the batch carries for the partitioning column at `partition_index`.
    ///
    /// The value must have the declared type of the corresponding result column. Calling this again for the same
    /// index overwrites the previous value. Reported values only take effect together with a changed batch index, so
    /// [`TablePartitioningCallbacks::partition_data`] must return a new index whenever these values change.
    pub fn set_partition_value(&self, partition_index: usize, value: &Value) -> Result<()> {
        call!(
            sys::duckdb_v2_data_source_partition_data_set_partition_value,
            self.handle,
            partition_index as sys::idx_t,
            value.raw()
        )
    }
}

/// The candidate `GROUP BY` column set the optimizer is asking about.
#[derive(Debug)]
pub struct PartitioningData<'a> {
    handle: sys::duckdb_v2_table_function_partitioning_info_handle,
    _callback: PhantomData<&'a ()>,
}

impl<'a> PartitioningData<'a> {
    /// Returns the number of columns in the candidate column set.
    pub fn count(&self) -> Result<usize> {
        out!(0, sys::duckdb_v2_table_function_partitioning_get_partition_column_count, self.handle)
            .map(|count| count as usize)
    }

    /// Maps a candidate column to its bind-declared column index.
    pub fn get_column_index(&self, partition_index: usize) -> Result<usize> {
        out!(
            0,
            sys::duckdb_v2_table_function_partitioning_get_partition_column_index,
            self.handle,
            partition_index as sys::idx_t
        )
        .map(|index| index as usize)
    }
}

/// Callback-scoped access to column identifiers and reader metadata.
#[derive(Debug)]
pub struct BindInfoApi<'a> {
    handle: sys::duckdb_v2_table_function_get_bind_info_info_handle,
    _callback: PhantomData<&'a ()>,
}

impl<'a> BindInfoApi<'a> {
    /// Assigns an `INTEGER` field ID or `VARCHAR` name to a result column or nested field.
    ///
    /// `child_indexes` identifies the nested field: a `STRUCT` field index or `0` for `LIST` elements at each level
    /// (a MAP's keys are 0 and its values 1, a UNION member its index). An empty path identifies the column itself.
    pub fn set_column_identifier(&self, col_index: usize, child_indexes: &[u64], identifier: &Value) -> Result<()> {
        call!(
            sys::duckdb_v2_table_function_get_bind_info_set_column_identifier,
            self.handle,
            col_index as sys::idx_t,
            child_indexes.as_ptr(),
            child_indexes.len() as sys::idx_t,
            identifier.raw()
        )
    }

    /// Sets a reader metadata option, replacing any existing value for the key. Multi-file functions expose these
    /// options as per-file reader metadata.
    pub fn set_option(&self, key: impl AsRef<str>, value: &Value) -> Result<()> {
        let (key, key_length) = str_parts(key.as_ref());
        call!(sys::duckdb_v2_table_function_get_bind_info_set_option, self.handle, key, key_length, value.raw())
    }
}

/// The column the engine asks statistics for, and the statistics to narrow.
#[derive(Debug)]
pub struct StatisticsData<'a> {
    handle: sys::duckdb_v2_table_function_stats_info_handle,
    _callback: PhantomData<&'a ()>,
}

impl<'a> StatisticsData<'a> {
    /// Returns the declared column (in `add_result_column` order) the statistics describe.
    pub fn get_column_index(&self) -> Result<usize> {
        out!(0, sys::duckdb_v2_table_function_stats_get_column_index, self.handle).map(|index| index as usize)
    }

    /// Returns the statistics of the column, for the callback to narrow. They start out unknown and must describe
    /// every value the scan produces for the column; leaving them unchanged tells the engine nothing.
    pub fn result_stats(&self) -> Result<Stats<'a>> {
        let handle = out!(ptr::null_mut(), sys::duckdb_v2_table_function_stats_get_result_stats, self.handle)?;
        // SAFETY: borrowed from the engine, valid for the duration of the callback
        Ok(unsafe { Stats::from_raw_borrowed(handle) })
    }
}

/// Reports operator metrics of the scan to the profiler.
#[derive(Debug)]
pub struct MetricsApi<'a> {
    handle: sys::duckdb_v2_data_source_metrics_info_handle,
    _callback: PhantomData<&'a ()>,
}

impl<'a> MetricsApi<'a> {
    /// Reports an operator metric of the scan by its profiler name, e.g. `"operator.row_groups_scanned"`. The
    /// callback may run more than once: report what was added since.
    pub fn set_metric(&self, name: &str, value: u64) -> Result<()> {
        let (name, name_length) = str_parts(name);
        call!(sys::duckdb_v2_data_source_metrics_set, self.handle, name, name_length, value)
    }
}

//----------------------------------------------------------------------------------------------------------------------
// Callbacks
//----------------------------------------------------------------------------------------------------------------------

unsafe extern "C" fn bind_callback<T: TableFunctionCallbacks>(
    info: sys::duckdb_v2_function_bind_info_handle,
    result: sys::duckdb_v2_table_function_bind_info_handle,
    context: sys::duckdb_v2_context_handle,
    err: *mut sys::duckdb_v2_error_info_handle,
) {
    let _ = error::guard(err, || {
        let function = get_ref!(T, "function", sys::duckdb_v2_function_bind_get_user_data, info);
        let bind_data = function.bind(
            &Context::from_raw(context),
            BindArguments::new(info).collect()?,
            BindFunctionHandle { handle: result, _callback: PhantomData },
        )?;
        install(bind_data, |opaque| call!(sys::duckdb_v2_function_bind_set_bind_data, info, opaque))
    });
}

callback!(exec_callback, TableFunctionCallbacks, sys::duckdb_v2_data_source_exec_info_handle, |info, context| {
    let function = get_ref!(T, "function", sys::duckdb_v2_data_source_exec_get_user_data, info);
    let bind_data = get_ref!(T::BindData, "bind data", sys::duckdb_v2_data_source_exec_get_bind_data, info);
    let global_state =
        get_opt_ref!(T::GlobalState, "global state", sys::duckdb_v2_data_source_exec_get_global_state, info);
    let local_state =
        get_opt_mut!(T::LocalState, "local state", sys::duckdb_v2_data_source_exec_get_local_state, info);
    let output = DataChunk::from_raw(out!(ptr::null_mut(), sys::duckdb_v2_data_source_exec_get_output_chunk, info)?);
    function.exec(
        bind_data,
        global_state,
        local_state,
        &context,
        output,
        ExecColumnInfo { handle: info, _callback: PhantomData },
    )
});

callback!(
    init_global_callback,
    TableFunctionCallbacks,
    sys::duckdb_v2_data_source_init_global_info_handle,
    |info, context| {
        let function = get_ref!(T, "function", sys::duckdb_v2_data_source_init_global_get_user_data, info);
        let bind_data =
            get_ref!(T::BindData, "bind data", sys::duckdb_v2_data_source_init_global_get_bind_data, info);
        let (global_state, max_threads) = function.init_global_state(
            bind_data,
            &context,
            InitColumnData { handle: InitColumnHandle::Global(info), _callback: PhantomData },
        )?;
        if let Some(global_state) = global_state {
            install(global_state, |opaque| {
                call!(sys::duckdb_v2_data_source_init_global_set_global_state, info, opaque)
            })?;
        }
        if let Some(max_threads) = max_threads {
            call!(sys::duckdb_v2_data_source_init_global_set_max_threads, info, max_threads as sys::idx_t)?;
        }
        Ok(())
    }
);

callback!(
    init_local_callback,
    TableFunctionCallbacks,
    sys::duckdb_v2_data_source_init_local_info_handle,
    |info, context| {
        let function = get_ref!(T, "function", sys::duckdb_v2_data_source_init_local_get_user_data, info);
        let bind_data =
            get_ref!(T::BindData, "bind data", sys::duckdb_v2_data_source_init_local_get_bind_data, info);
        let global_state = get_opt_ref!(
            T::GlobalState,
            "global state",
            sys::duckdb_v2_data_source_init_local_get_global_state,
            info
        );
        let local_state = function.init_local_state(
            bind_data,
            global_state,
            &context,
            InitColumnData { handle: InitColumnHandle::Local(info), _callback: PhantomData },
        )?;
        if let Some(local_state) = local_state {
            install(local_state, |opaque| {
                call!(sys::duckdb_v2_data_source_init_local_set_local_state, info, opaque)
            })?;
        }
        Ok(())
    }
);

callback!(
    progress_callback,
    TableFunctionCallbacks,
    sys::duckdb_v2_data_source_progress_info_handle,
    |info, context| {
        let function = get_ref!(T, "function", sys::duckdb_v2_data_source_progress_get_user_data, info);
        let bind_data = get_ref!(T::BindData, "bind data", sys::duckdb_v2_data_source_progress_get_bind_data, info);
        let global_state =
            get_opt_ref!(T::GlobalState, "global state", sys::duckdb_v2_data_source_progress_get_global_state, info);
        if let Some(progress) = function.progress(bind_data, global_state, &context)? {
            call!(sys::duckdb_v2_data_source_progress_set_progress, info, progress)?;
        }
        Ok(())
    }
);

callback!(
    filter_pushdown_callback,
    TableFilterPushdownCallbacks,
    sys::duckdb_v2_table_function_filter_pushdown_info_handle,
    |info, context| {
        let function = get_ref!(T, "function", sys::duckdb_v2_table_function_filter_pushdown_get_user_data, info);
        let bind_data =
            get_ref!(T::BindData, "bind data", sys::duckdb_v2_table_function_filter_pushdown_get_bind_data, info);
        function.pushdown_filter(bind_data, &context, PushdownData { handle: info, _callback: PhantomData })
    }
);

callback!(
    get_bind_info_callback,
    TableGetBindInfoCallbacks,
    sys::duckdb_v2_table_function_get_bind_info_info_handle,
    |info, context| {
        let function = get_ref!(T, "function", sys::duckdb_v2_table_function_get_bind_info_get_user_data, info);
        let bind_data =
            get_ref!(T::BindData, "bind data", sys::duckdb_v2_table_function_get_bind_info_get_bind_data, info);
        function.bind_info(bind_data, &context, BindInfoApi { handle: info, _callback: PhantomData })
    }
);

callback!(
    claim_batch_callback,
    TableClaimBatchCallbacks,
    sys::duckdb_v2_data_source_claim_batch_info_handle,
    |info, context| {
        let function = get_ref!(T, "function", sys::duckdb_v2_data_source_claim_batch_get_user_data, info);
        let bind_data =
            get_ref!(T::BindData, "bind data", sys::duckdb_v2_data_source_claim_batch_get_bind_data, info);
        let global_state = get_opt_ref!(
            T::GlobalState,
            "global state",
            sys::duckdb_v2_data_source_claim_batch_get_global_state,
            info
        );
        let local_state =
            get_opt_mut!(T::LocalState, "local state", sys::duckdb_v2_data_source_claim_batch_get_local_state, info);
        let claimed = function.claim_batch(bind_data, global_state, local_state, &context)?;
        call!(sys::duckdb_v2_data_source_claim_batch_set_claimed, info, claimed)
    }
);

callback!(
    partition_data_callback,
    TablePartitioningCallbacks,
    sys::duckdb_v2_data_source_partition_data_info_handle,
    |info, context| {
        let function = get_ref!(T, "function", sys::duckdb_v2_data_source_partition_data_get_user_data, info);
        let bind_data =
            get_ref!(T::BindData, "bind data", sys::duckdb_v2_data_source_partition_data_get_bind_data, info);
        let global_state = get_opt_ref!(
            T::GlobalState,
            "global state",
            sys::duckdb_v2_data_source_partition_data_get_global_state,
            info
        );
        let local_state = get_opt_mut!(
            T::LocalState,
            "local state",
            sys::duckdb_v2_data_source_partition_data_get_local_state,
            info
        );
        let batch_index = function.partition_data(
            bind_data,
            global_state,
            local_state,
            &context,
            PartitionData { handle: info, _callback: PhantomData },
        )?;
        // DuckDB validates the batch index on every call, whether or not a downstream operator ends up using it
        call!(sys::duckdb_v2_data_source_partition_data_set_batch_index, info, batch_index as sys::idx_t)
    }
);

callback!(
    partitioning_callback,
    TablePartitioningCallbacks,
    sys::duckdb_v2_table_function_partitioning_info_handle,
    |info, context| {
        let function = get_ref!(T, "function", sys::duckdb_v2_table_function_partitioning_get_user_data, info);
        let bind_data =
            get_ref!(T::BindData, "bind data", sys::duckdb_v2_table_function_partitioning_get_bind_data, info);
        let partition_info =
            function.partitioning(bind_data, &context, PartitioningData { handle: info, _callback: PhantomData })?;
        call!(
            sys::duckdb_v2_table_function_partitioning_set_partition_info,
            info,
            partition_info as sys::DUCKDB_V2_TABLE_PARTITION_INFO
        )
    }
);

callback!(
    statistics_callback,
    TableStatisticsCallbacks,
    sys::duckdb_v2_table_function_stats_info_handle,
    |info, context| {
        let function = get_ref!(T, "function", sys::duckdb_v2_table_function_stats_get_user_data, info);
        let bind_data = get_ref!(T::BindData, "bind data", sys::duckdb_v2_table_function_stats_get_bind_data, info);
        function.statistics(bind_data, &context, StatisticsData { handle: info, _callback: PhantomData })
    }
);

callback!(
    metrics_callback,
    TableMetricsCallbacks,
    sys::duckdb_v2_data_source_metrics_info_handle,
    |info, context| {
        let function = get_ref!(T, "function", sys::duckdb_v2_data_source_metrics_get_user_data, info);
        let bind_data = get_ref!(T::BindData, "bind data", sys::duckdb_v2_data_source_metrics_get_bind_data, info);
        let global_state =
            get_opt_ref!(T::GlobalState, "global state", sys::duckdb_v2_data_source_metrics_get_global_state, info);
        function.metrics(bind_data, global_state, &context, MetricsApi { handle: info, _callback: PhantomData })
    }
);

//----------------------------------------------------------------------------------------------------------------------
// The function
//----------------------------------------------------------------------------------------------------------------------

/// Builds and registers a user-defined table function.
pub struct TableFunctionBuilder<T: TableFunctionCallbacks> {
    name: String,
    signature: SignatureBuilder,
    implementation: T,
    projection_pushdown: bool,
    virtual_columns: Vec<VirtualColumn>,
    progress_callback: sys::duckdb_v2_data_source_progress_callback_fn,
    filter_pushdown_callback: sys::duckdb_v2_table_function_filter_pushdown_callback_fn,
    partition_data_callback: sys::duckdb_v2_data_source_partition_data_callback_fn,
    partitioning_callback: sys::duckdb_v2_table_function_partitioning_callback_fn,
    claim_batch_callback: sys::duckdb_v2_data_source_claim_batch_callback_fn,
    get_bind_info_callback: sys::duckdb_v2_table_function_get_bind_info_callback_fn,
    stats_callback: sys::duckdb_v2_table_function_stats_callback_fn,
    metrics_callback: sys::duckdb_v2_data_source_metrics_callback_fn,
}

impl<T: TableFilterPushdownCallbacks> TableFunctionBuilder<T> {
    /// Claims filters in the scan, enabling [`TableFilterPushdownCallbacks`].
    ///
    /// Without this DuckDB never offers the function its filters and applies all of them itself.
    pub fn with_filter_pushdown(mut self) -> Self {
        self.filter_pushdown_callback = Some(filter_pushdown_callback::<T>);
        self
    }
}

impl<T: TableGetBindInfoCallbacks> TableFunctionBuilder<T> {
    /// Enables column identifiers and reader metadata through [`TableGetBindInfoCallbacks`].
    /// Without this callback, multi-file readers match columns by name only.
    pub fn with_get_bind_info(mut self) -> Self {
        self.get_bind_info_callback = Some(get_bind_info_callback::<T>);
        self
    }
}

impl<T: TableClaimBatchCallbacks> TableFunctionBuilder<T> {
    /// Enables batch-based scanning through [`TableClaimBatchCallbacks`].
    pub fn with_claim_batch(mut self) -> Self {
        self.claim_batch_callback = Some(claim_batch_callback::<T>);
        self
    }
}

impl<T: TablePartitioningCallbacks> TableFunctionBuilder<T> {
    /// Registers both callbacks; DuckDB requires partition data when partitioning is set.
    /// Batch indices preserve insertion order; single-value partitions can optimize aggregation.
    pub fn with_partitioning(mut self) -> Self {
        self.partition_data_callback = Some(partition_data_callback::<T>);
        self.partitioning_callback = Some(partitioning_callback::<T>);
        self
    }
}

impl<T: TableStatisticsCallbacks> TableFunctionBuilder<T> {
    /// Lets the function narrow the statistics of its columns through [`TableStatisticsCallbacks`].
    pub fn with_statistics(mut self) -> Self {
        self.stats_callback = Some(statistics_callback::<T>);
        self
    }
}

impl<T: TableMetricsCallbacks> TableFunctionBuilder<T> {
    /// Lets the function report what the scan did through [`TableMetricsCallbacks`].
    pub fn with_metrics(mut self) -> Self {
        self.metrics_callback = Some(metrics_callback::<T>);
        self
    }
}

impl<T: TableFunctionCallbacks> TableFunctionBuilder<T> {
    /// Creates a builder from a name, signature, and callback implementation.
    pub fn new(name: &str, signature: SignatureBuilder, implementation: T) -> Self {
        TableFunctionBuilder {
            name: name.to_string(),
            signature,
            implementation,
            projection_pushdown: false,
            virtual_columns: Vec::new(),
            progress_callback: None,
            filter_pushdown_callback: None,
            partition_data_callback: None,
            partitioning_callback: None,
            claim_batch_callback: None,
            get_bind_info_callback: None,
            stats_callback: None,
            metrics_callback: None,
        }
    }

    /// Enables or disables projection pushdown.
    ///
    /// When enabled, [`InitColumnData`] reports only requested columns and maps them back to the bind-declared
    /// schema. Execution output contains those projected columns in the reported order.
    pub fn with_projection_pushdown(mut self, projection_pushdown: bool) -> Self {
        self.projection_pushdown = projection_pushdown;
        self
    }

    /// Reports scan progress through [`TableFunctionCallbacks::progress`].
    ///
    /// Without this DuckDB treats the function's progress as unknown.
    pub fn with_progress(mut self) -> Self {
        self.progress_callback = Some(progress_callback::<T>);
        self
    }

    /// Declares that the function can produce a virtual column, which a query asks for by name. Requires projection
    /// pushdown.
    pub fn with_virtual_column(mut self, column: VirtualColumn) -> Self {
        self.virtual_columns.push(column);
        self
    }

    /// Registers on the database of an extension, consuming the builder.
    pub fn register(self, extension: &Extension) -> Result<()> {
        let factory = extension.factory()?.raw();
        let created = out!(ptr::null_mut(), sys::duckdb_v2_table_function_create, factory)?;
        // SAFETY: the function was just created and is owned by the guard
        let handle = unsafe { TableFunctionHandle::from_raw(created) };
        let function = handle.raw();

        let (name, name_length) = str_parts(&self.name);
        call!(sys::duckdb_v2_table_function_set_name, function, name, name_length)?;
        let signature = out!(ptr::null_mut(), sys::duckdb_v2_table_function_get_signature, function)?;
        let docs = out!(ptr::null_mut(), sys::duckdb_v2_table_function_get_docs, function)?;
        self.signature.build(signature, docs)?;

        if self.projection_pushdown {
            call!(sys::duckdb_v2_table_function_set_projection_pushdown, function, true)?;
        }
        for column in self.virtual_columns {
            call!(
                sys::duckdb_v2_table_function_add_virtual_column,
                function,
                column as sys::DUCKDB_V2_TABLE_VIRTUAL_COLUMN
            )?;
        }

        call!(sys::duckdb_v2_table_function_set_bind_callback, function, Some(bind_callback::<T>))?;

        // The scan phases belong to a data source, which the function scans with
        let created = out!(ptr::null_mut(), sys::duckdb_v2_data_source_create, factory)?;
        // SAFETY: the data source was just created and is owned by the guard
        let source_handle = unsafe { DataSourceHandle::from_raw(created) };
        let source = source_handle.raw();
        call!(sys::duckdb_v2_data_source_set_init_global_callback, source, Some(init_global_callback::<T>))?;
        call!(sys::duckdb_v2_data_source_set_init_local_callback, source, Some(init_local_callback::<T>))?;
        call!(sys::duckdb_v2_data_source_set_exec_callback, source, Some(exec_callback::<T>))?;

        // The optional callbacks are only set when enabled: once a progress callback is set DuckDB reports 0% rather
        // than unknown progress when it sets no value, and the engine asks filter pushdown of every function that has
        // the callback.
        macro_rules! set_optional {
            ($target:expr, $callback:expr, $setter:path) => {
                if $callback.is_some() {
                    call!($setter, $target, $callback)?;
                }
            };
        }
        set_optional!(source, self.progress_callback, sys::duckdb_v2_data_source_set_progress_callback);
        set_optional!(function, self.filter_pushdown_callback, sys::duckdb_v2_table_function_set_filter_pushdown_callback);
        // Partitioning requires partition data
        set_optional!(source, self.partition_data_callback, sys::duckdb_v2_data_source_set_partition_data_callback);
        set_optional!(function, self.partitioning_callback, sys::duckdb_v2_table_function_set_partitioning_callback);
        set_optional!(source, self.claim_batch_callback, sys::duckdb_v2_data_source_set_claim_batch_callback);
        set_optional!(function, self.get_bind_info_callback, sys::duckdb_v2_table_function_set_get_bind_info_callback);
        set_optional!(function, self.stats_callback, sys::duckdb_v2_table_function_set_stats_callback);
        set_optional!(source, self.metrics_callback, sys::duckdb_v2_data_source_set_metrics_callback);
        call!(sys::duckdb_v2_table_function_set_data_source, function, source)?;

        // The implementation rides the C user data slot; the engine destroys it with the registered function
        install(self.implementation, |opaque| call!(sys::duckdb_v2_table_function_set_user_data, function, opaque))?;
        call!(sys::duckdb_v2_extension_register_table_function, extension.raw(), function)
    }
}

/// Binds the schema, initializes shared and worker-local state, then produces chunks.
/// Progress is optional; filter pushdown, partitioning, statistics and metrics use separate callback traits.
pub trait TableFunctionCallbacks: Send + Sync + 'static {
    /// Data shared from binding through optimization and execution.
    type BindData: Any + Send + Sync;
    /// Mutable state local to one execution worker.
    type LocalState: Any + Send;
    /// State shared by all workers scanning one function instance.
    type GlobalState: Any + Send + Sync;

    /// Produces one output chunk: write the rows into the vectors (the writer sets the size) or leave the chunk
    /// empty when exhausted. With a claim batch callback, an empty chunk ends the current batch.
    fn exec(
        &self,
        bind_data: &Self::BindData,
        global_state: Option<&Self::GlobalState>,
        local_state: Option<&mut Self::LocalState>,
        context: &Context,
        output: DataChunk<'_>,
        column_info: ExecColumnInfo<'_>,
    ) -> Result<()>;

    /// **Bind:** validates arguments, declares columns, and creates shared data.
    fn bind(
        &self,
        context: &Context,
        arguments: Vec<BindArgument>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData>;

    /// **Progress:** reports execution progress from `0.0` to `1.0`.
    ///
    /// Only called when the function is registered with [`TableFunctionBuilder::with_progress`]. Returning `None`
    /// reports `0.0`. The global state is `None` when the scan has not been initialized yet.
    fn progress(
        &self,
        _bind_data: &Self::BindData,
        _global_state: Option<&Self::GlobalState>,
        _context: &Context,
    ) -> Result<Option<f64>> {
        Ok(None)
    }

    /// **Initialize local:** creates state for one execution worker.
    fn init_local_state(
        &self,
        _bind_data: &Self::BindData,
        _global_state: Option<&Self::GlobalState>,
        _context: &Context,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::LocalState>> {
        Ok(None)
    }

    /// **Initialize global:** creates shared scan state and an optional thread limit (default 1).
    fn init_global_state(
        &self,
        _bind_data: &Self::BindData,
        _context: &Context,
        _column_data: InitColumnData<'_>,
    ) -> Result<(Option<Self::GlobalState>, Option<usize>)> {
        Ok((None, None))
    }
}

/// Applies query filters inside a table function.
///
/// Implement this for table functions that can evaluate some of the query's filters while scanning, for instance by
/// skipping files, row groups, or rows that cannot match. Enable the callback with
/// [`TableFunctionBuilder::with_filter_pushdown`]; it is ignored, and never registered, without it.
pub trait TableFilterPushdownCallbacks: TableFunctionCallbacks {
    /// Claims filters with [`PushdownData::accept_pushdown`]; every emitted row must satisfy them. Recording what
    /// the filters select in the shared `BindData` requires interior mutability.
    fn pushdown_filter(
        &self,
        bind_data: &Self::BindData,
        context: &Context,
        pushdown_data: PushdownData<'_>,
    ) -> Result<()>;
}

/// Describes the batches a table function produces to DuckDB.
///
/// Implement this for table functions that can report where the batch they just produced sits in the scan's order,
/// and optionally that their partitions carry a single distinct value for some columns. Enable the callbacks with
/// [`TableFunctionBuilder::with_partitioning`]; they are ignored, and never registered, without it.
///
/// Reporting batch indices makes DuckDB order the scan's output by them instead of by the order batches arrive in,
/// which is what lets an insertion-order preserving query stay parallel. Claiming single-value partitions lets the
/// optimizer replace a hash aggregate with a partitioned one.
pub trait TablePartitioningCallbacks: TableFunctionCallbacks {
    /// **Partition data:** describes the batch [`exec`](TableFunctionCallbacks::exec) just produced.
    ///
    /// Runs on the worker thread that produced the batch, and only when a downstream operator needs the batch's
    /// ordering position, the values of a set of partitioning columns, or both; [`PartitionData`] reports which of
    /// those were requested and receives the column values.
    ///
    /// The returned batch index is the batch's ordering position. It must not decrease across successive calls on
    /// the same thread, must be unique across threads for the ordering to be meaningful, must stay below roughly
    /// `10^13`, and must change whenever the reported partitioning column values change. It is reported on every
    /// call, since DuckDB validates it even when nothing consumes it.
    fn partition_data(
        &self,
        bind_data: &Self::BindData,
        global_state: Option<&Self::GlobalState>,
        local_state: Option<&mut Self::LocalState>,
        context: &Context,
        partition_data: PartitionData<'_>,
    ) -> Result<usize>;

    /// **Partitioning:** reports how the scan partitions a candidate `GROUP BY` column set.
    ///
    /// Runs on the planning thread, once per candidate column set, and must be deterministic for a given set because
    /// the optimizer may discard the plan it was called for. Only [`TablePartitionInfo::SingleValuePartitions`]
    /// unlocks the partitioned aggregate optimization; every other variant keeps the regular hash aggregate.
    ///
    /// Claiming single-value partitions commits [`partition_data`](Self::partition_data) to reporting the values of
    /// those columns for every batch.
    fn partitioning(
        &self,
        _bind_data: &Self::BindData,
        _context: &Context,
        _partitioning_data: PartitioningData<'_>,
    ) -> Result<TablePartitionInfo> {
        Ok(TablePartitionInfo::NotPartitioned)
    }
}

/// Reports column identifiers and reader metadata for a bound table function.
///
/// Implement this for single-file readers wrapped by a
/// [`MultiFileFunctionBuilder`](crate::multi_file::MultiFileFunctionBuilder). The wrapper requests this information
/// for each file it binds, matches columns by the reported identifiers (so field IDs can identify renamed columns),
/// and exposes the options as per-file reader metadata. The callback is only registered when
/// [`TableFunctionBuilder::with_get_bind_info`] is called.
pub trait TableGetBindInfoCallbacks: TableFunctionCallbacks {
    /// **Bind info:** reports column identifiers and reader metadata for `bind_data` through `api`.
    /// May run multiple times per bind; report only information established by
    /// [`bind`](TableFunctionCallbacks::bind).
    fn bind_info(&self, bind_data: &Self::BindData, context: &Context, api: BindInfoApi<'_>) -> Result<()>;
}

/// Distributes scan work across threads in batches.
///
/// Each scanning thread claims a batch into its local state before its first [`exec`](TableFunctionCallbacks::exec)
/// call and whenever `exec` returns an empty output chunk. Each `exec` call produces rows only from the current
/// batch. Returning `false` from `claim_batch` ends the scan for that thread.
///
/// Batch boundaries let multi-file functions preserve per-file row order across threads. The callback is only
/// registered when [`TableFunctionBuilder::with_claim_batch`] is called.
pub trait TableClaimBatchCallbacks: TableFunctionCallbacks {
    /// **Claim batch:** reserves the next batch in `local_state`, returning `false` if none remain.
    /// Other threads may block on this callback; reserve the work here and read it in `exec`.
    fn claim_batch(
        &self,
        bind_data: &Self::BindData,
        global_state: Option<&Self::GlobalState>,
        local_state: Option<&mut Self::LocalState>,
        context: &Context,
    ) -> Result<bool>;
}

/// Lets a table function narrow the statistics of the columns it produces. Not part of `duckdb-neo`.
///
/// The callback runs while the query is optimized, once per column. Enable it with
/// [`TableFunctionBuilder::with_statistics`].
pub trait TableStatisticsCallbacks: TableFunctionCallbacks {
    /// **Statistics:** narrows `statistics_data.result_stats()` for the column
    /// `statistics_data.get_column_index()`, so that it describes every value the scan produces for it.
    fn statistics(
        &self,
        bind_data: &Self::BindData,
        context: &Context,
        statistics_data: StatisticsData<'_>,
    ) -> Result<()>;
}

/// Lets a table function report what the scan did. Not part of `duckdb-neo`.
///
/// The callback may run while the scan is still running and more than once. Enable it with
/// [`TableFunctionBuilder::with_metrics`].
pub trait TableMetricsCallbacks: TableFunctionCallbacks {
    /// **Metrics:** reports operator metrics through `metrics`. The global state is `None` when the scan has not
    /// been initialized or planted none.
    fn metrics(
        &self,
        bind_data: &Self::BindData,
        global_state: Option<&Self::GlobalState>,
        context: &Context,
        metrics: MetricsApi<'_>,
    ) -> Result<()>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct Probe(Arc<AtomicUsize>);

    impl Drop for Probe {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn slots_are_type_checked() {
        let opaque = into_opaque(String::from("hello"));
        // SAFETY: the slot was just created and is destroyed below
        unsafe {
            assert_eq!(slot_ref::<String>(opaque.ptr, "x").unwrap(), "hello");
            assert!(slot_ref::<u64>(opaque.ptr, "x").is_err());
            assert!(slot_ref::<String>(ptr::null_mut(), "x").is_err());
            slot_mut::<String>(opaque.ptr, "x").unwrap().push('!');
            assert_eq!(slot_ref::<String>(opaque.ptr, "x").unwrap(), "hello!");
            opaque.destroy.unwrap()(opaque.ptr);
        }
    }

    #[test]
    fn slots_drop_their_value() {
        let counter = Arc::new(AtomicUsize::new(0));
        let opaque = into_opaque(Probe(counter.clone()));
        assert_eq!(counter.load(Ordering::SeqCst), 0);
        // SAFETY: destroys the slot exactly once
        unsafe { opaque.destroy.unwrap()(opaque.ptr) };
        assert_eq!(counter.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn install_drops_the_value_when_the_engine_refuses() {
        let counter = Arc::new(AtomicUsize::new(0));
        let result = install(Probe(counter.clone()), |_| Err(Error::invalid_input("refused")));
        assert!(result.is_err());
        assert_eq!(counter.load(Ordering::SeqCst), 1);
        // When the engine accepts, it owns the slot: stand in for it and destroy it
        let result = install(Probe(counter.clone()), |opaque| {
            // SAFETY: `opaque` points at the live opaque of `install`
            unsafe { ((*opaque).destroy.unwrap())((*opaque).ptr) };
            Ok(())
        });
        assert!(result.is_ok());
        assert_eq!(counter.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn virtual_columns() {
        assert!(!is_virtual_column(5));
        assert!(is_virtual_column(VIRTUAL_COLUMN_START));
        assert_eq!(virtual_column(VIRTUAL_COLUMN_START).unwrap(), VirtualColumn::FileRowNumber);
        assert!(virtual_column(VIRTUAL_COLUMN_START + 1).is_err());
        assert!(virtual_column(3).is_err());
        assert_eq!(ScanColumn::from_index(2).unwrap(), ScanColumn::Declared(2));
    }

    #[test]
    fn enums_match_the_c_values() {
        assert_eq!(OrderPreservation::Insertion as u32, 1);
        assert_eq!(TablePartitionInfo::DisjointPartitions as u32, 3);
    }
}
