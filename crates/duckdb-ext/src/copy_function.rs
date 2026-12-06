//! User-defined `COPY TO` and `COPY FROM` formats, mirroring `duckdb-neo`'s `copy_function` module.
//!
//! Implement [`CopyToFunctionCallbacks`] to inspect the input columns, initialize the destination, prepare batch data,
//! flush it alongside the retained input [`ColumnDataCollection`] and finalize the output. Implement
//! [`CopyFromFunctionCallbacks`] to bind the file path and target columns, optionally set up shared and worker-local
//! read state, and produce output chunks. A type may implement either trait, or both to support the format's name on
//! both sides of `COPY`. Register with [`CopyFunctionBuilder`]; opt into `RETURN_STATS` statistics with
//! [`CopyToStatisticsCallbacks`] and [`CopyFunctionBuilder::with_statistics`].
//!
//! # COPY TO
//!
//! The rows being written are gathered into batches (of the size [`CopyToFunctionCallbacks::batch_size`] picks) and
//! the callbacks run in this order: `bind` (once, while planning), `batch_size` (once, while planning, unless the
//! statement sets `BATCH_SIZE`), `init` (once per output file), `batch` (once per batch, possibly on several threads
//! at once), `flush` (once per prepared batch, in order and never concurrently for the same file), `finalize` (once
//! per output file) and the optional `statistics`.
//!
//! # Example
//!
//! ```ignore
//! struct Orc;
//!
//! impl CopyToFunctionCallbacks for Orc {
//!     type InitData = Writer;
//!     type BindData = WriteBind;
//!     type BatchData = Prepared;
//!
//!     fn bind(&self, context: &Context, info: &CopyToBindInfo) -> Result<WriteBind> { /* ... */ }
//!     fn init(&self, context: &Context, bind: &WriteBind, file_path: &str) -> Result<Writer> { /* ... */ }
//!     fn batch(&self, context: &Context, bind: &WriteBind, init: &Writer, input: &ColumnDataCollection)
//!         -> Result<Prepared> { /* ... */ }
//!     fn flush(&self, context: &Context, bind: &WriteBind, init: &Writer, input: &ColumnDataCollection,
//!         batch: &mut Prepared) -> Result<()> { /* ... */ }
//!     fn finalize(&self, context: &Context, bind: &WriteBind, init: &Writer) -> Result<()> { /* ... */ }
//! }
//!
//! CopyFunctionBuilder::new("orc", Orc).with_fallback_extension("orc").register(&extension)?;
//! ```
use std::any::Any;
use std::cell::Cell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::ptr;
use std::sync::Arc;

use crate::chunk::{ColumnDataCollection, DataChunk};
use crate::context::{Context, Factory};
use crate::error::{owned_handle, Error, Result};
use crate::extension::Extension;
use crate::logical_type::LogicalType;
use crate::sys;
use crate::table_function::{
    call, input_struct, install, out, out_string, state_mut, state_ref, state_set, str_parts, trampoline,
};
use crate::value::Value;

//----------------------------------------------------------------------------------------------------------------------
// Inputs
//----------------------------------------------------------------------------------------------------------------------

/// Generates the accessors of the file path, columns and options the two bind inputs share.
macro_rules! bind_getters {
    (
        file_path: $file_path:path,
        column_count: $column_count:path,
        column_type: $column_type:path,
        column_name: $column_name:path,
        option_count: $option_count:path,
        option_name: $option_name:path,
        option_value: $option_value:path
    ) => {
        /// The path of the file being read or written.
        pub fn file_path(&self) -> Result<String> {
            out_string!($file_path, self.raw)
        }

        /// How many columns the statement copies.
        pub fn column_count(&self) -> Result<usize> {
            out!(0, $column_count, self.raw).map(|count| count as usize)
        }

        /// The type of one column (an owned copy).
        pub fn column_type(&self, index: usize) -> Result<LogicalType> {
            let raw = out!(ptr::null_mut(), $column_type, self.raw, index as sys::idx_t)?;
            // SAFETY: the returned type is owned by the caller
            Ok(unsafe { LogicalType::from_raw(raw) })
        }

        /// The name of one column.
        pub fn column_name(&self, index: usize) -> Result<String> {
            out_string!($column_name, self.raw, index as sys::idx_t)
        }

        /// The names of all columns, in order.
        pub fn column_names(&self) -> Result<Vec<String>> {
            (0..self.column_count()?).map(|index| self.column_name(index)).collect()
        }

        /// The types of all columns, in order.
        pub fn column_types(&self) -> Result<Vec<LogicalType>> {
            (0..self.column_count()?).map(|index| self.column_type(index)).collect()
        }

        /// How many options the statement passed (`COPY ... (FORMAT orc, COMPRESSION zstd)`; `FORMAT` and the
        /// options the engine handles itself are not included).
        pub fn option_count(&self) -> Result<usize> {
            out!(0, $option_count, self.raw).map(|count| count as usize)
        }

        /// The name of one option, as written.
        pub fn option_name(&self, index: usize) -> Result<String> {
            out_string!($option_name, self.raw, index as sys::idx_t)
        }

        /// The value of one option (an owned copy).
        pub fn option_value(&self, index: usize) -> Result<Value> {
            let raw = out!(ptr::null_mut(), $option_value, self.raw, index as sys::idx_t)?;
            // SAFETY: the returned value is owned by the caller
            Ok(unsafe { Value::from_raw(raw) })
        }

        /// The number of columns, as neo's `len`.
        pub fn len(&self) -> Result<usize> {
            self.column_count()
        }

        /// Whether there are no columns.
        pub fn is_empty(&self) -> Result<bool> {
            Ok(self.column_count()? == 0)
        }

        /// A column's name and owned logical type. An out-of-range index returns an error.
        pub fn get_column(&self, index: usize) -> Result<(String, LogicalType)> {
            Ok((self.column_name(index)?, self.column_type(index)?))
        }

        /// An option's case-preserving name and owned value. An out-of-range index returns an error.
        pub fn get_option(&self, index: usize) -> Result<(String, Value)> {
            Ok((self.option_name(index)?, self.option_value(index)?))
        }

        /// All options in an unordered map with case-preserving keys.
        pub fn options(&self) -> Result<HashMap<String, Value>> {
            (0..self.option_count()?).map(|index| self.get_option(index)).collect()
        }
    };
}

input_struct!(
    /// What the COPY TO bind callback works with. Valid for the duration of the callback.
    CopyToBindInfo,
    sys::duckdb_v2_copy_to_bind_info_handle
);

impl<'a> CopyToBindInfo<'a> {
    bind_getters!(
        file_path: sys::duckdb_v2_copy_to_bind_get_file_path,
        column_count: sys::duckdb_v2_copy_to_bind_get_column_count,
        column_type: sys::duckdb_v2_copy_to_bind_get_column_type,
        column_name: sys::duckdb_v2_copy_to_bind_get_column_name,
        option_count: sys::duckdb_v2_copy_to_bind_get_option_count,
        option_name: sys::duckdb_v2_copy_to_bind_get_option_name,
        option_value: sys::duckdb_v2_copy_to_bind_get_option_value
    );

    pub(crate) fn set_bind_data<T: Send + Sync + 'static>(&self, value: T) -> Result<()> {
        install(value, |opaque| call!(sys::duckdb_v2_copy_to_bind_set_bind_data, self.raw, opaque))
    }
}

input_struct!(
    /// What the COPY TO batch size callback works with. Valid for the duration of the callback.
    CopyToBatchSizeInput,
    sys::duckdb_v2_copy_to_batch_size_info_handle
);

impl<'a> CopyToBatchSizeInput<'a> {
    state_ref!(
        /// The bind data planted with [`CopyToBindInfo::set_bind_data`].
        bind_data,
        "bind data",
        sys::duckdb_v2_copy_to_batch_size_get_bind_data
    );

    /// Sets how many rows a batch should carry: the engine cuts the rows into batches of this size and hands each to
    /// the batch callback. A batch can still be smaller (the last of a file). Without a batch size, a batch is cut
    /// for every chunk of rows sunk.
    pub fn set_target(&self, rows: usize) -> Result<()> {
        call!(sys::duckdb_v2_copy_to_batch_size_set_target, self.raw, rows as sys::idx_t)
    }
}

input_struct!(
    /// What the COPY TO init callback works with. Valid for the duration of the callback.
    CopyToInitInput,
    sys::duckdb_v2_copy_to_init_info_handle
);

impl<'a> CopyToInitInput<'a> {
    state_ref!(
        /// The bind data planted with [`CopyToBindInfo::set_bind_data`].
        bind_data,
        "bind data",
        sys::duckdb_v2_copy_to_init_get_bind_data
    );

    /// The path of the output file this init is for.
    pub fn file_path(&self) -> Result<String> {
        out_string!(sys::duckdb_v2_copy_to_init_get_file_path, self.raw)
    }

    state_set!(
        /// Plants the init data of this output file, shared (`Send + Sync`) by the batch, flush, finalize and
        /// statistics callbacks of the file.
        set_init_data,
        [Send + Sync],
        sys::duckdb_v2_copy_to_init_set_init_data
    );
}

input_struct!(
    /// What the COPY TO batch callback works with. Valid for the duration of the callback, which may run on several
    /// threads at once for the same file.
    CopyToBatchInput,
    sys::duckdb_v2_copy_to_batch_info_handle
);

impl<'a> CopyToBatchInput<'a> {
    state_ref!(
        /// The bind data planted with [`CopyToBindInfo::set_bind_data`].
        bind_data,
        "bind data",
        sys::duckdb_v2_copy_to_batch_get_bind_data
    );

    state_ref!(
        /// The init data planted with [`CopyToInitInput::set_init_data`], of one of the files the COPY writes:
        /// with `PARTITION_BY`, the batches of every file are prepared with the first file's, so state of the file
        /// itself belongs in the flush callback. Other batches are prepared concurrently: synchronize mutation
        /// inside it.
        init_data,
        "init data",
        sys::duckdb_v2_copy_to_batch_get_init_data
    );

    /// Takes the rows of the batch: one column per column of the statement, in order. Can be taken once per
    /// callback. The caller owns the collection and it is destroyed when dropped; a batch that is never taken is
    /// destroyed when the callback returns.
    pub fn take_batch(&self) -> Result<ColumnDataCollection> {
        let raw = out!(ptr::null_mut(), sys::duckdb_v2_copy_to_batch_take_input, self.raw)?;
        // SAFETY: on success the collection is owned by the caller
        Ok(unsafe { ColumnDataCollection::from_raw(raw) })
    }

    state_set!(
        /// Plants the prepared form of the batch, handed to the flush callback and destroyed once the batch was
        /// flushed. It moves from the preparing thread to the flushing one: `T: Send`.
        set_batch_data,
        [Send],
        sys::duckdb_v2_copy_to_batch_set_batch_data
    );
}

input_struct!(
    /// What the COPY TO flush callback works with. Valid for the duration of the callback.
    CopyToFlushInput,
    sys::duckdb_v2_copy_to_flush_info_handle
);

impl<'a> CopyToFlushInput<'a> {
    state_ref!(
        /// The bind data planted with [`CopyToBindInfo::set_bind_data`].
        bind_data,
        "bind data",
        sys::duckdb_v2_copy_to_flush_get_bind_data
    );

    state_ref!(
        /// The init data of the output file. Batches of the same file are prepared concurrently with a flush:
        /// synchronize mutation inside it.
        init_data,
        "init data",
        sys::duckdb_v2_copy_to_flush_get_init_data
    );

    state_mut!(
        /// The prepared batch planted with [`CopyToBatchInput::set_batch_data`], exclusively for this flush. It can
        /// be borrowed once per callback.
        batch_data,
        "batch data",
        sys::duckdb_v2_copy_to_flush_get_batch_data
    );
}

input_struct!(
    /// What the COPY TO finalize callback works with. Valid for the duration of the callback.
    CopyToFinalizeInput,
    sys::duckdb_v2_copy_to_finalize_info_handle
);

impl<'a> CopyToFinalizeInput<'a> {
    state_ref!(
        /// The bind data planted with [`CopyToBindInfo::set_bind_data`].
        bind_data,
        "bind data",
        sys::duckdb_v2_copy_to_finalize_get_bind_data
    );

    state_ref!(
        /// The init data of the output file.
        init_data,
        "init data",
        sys::duckdb_v2_copy_to_finalize_get_init_data
    );
}

input_struct!(
    /// What the COPY TO statistics callback works with. Valid for the duration of the callback.
    CopyToStatisticsInput,
    sys::duckdb_v2_copy_to_statistics_info_handle
);

impl<'a> CopyToStatisticsInput<'a> {
    state_ref!(
        /// The bind data planted with [`CopyToBindInfo::set_bind_data`].
        bind_data,
        "bind data",
        sys::duckdb_v2_copy_to_statistics_get_bind_data
    );

    state_ref!(
        /// The init data of the output file.
        init_data,
        "init data",
        sys::duckdb_v2_copy_to_statistics_get_init_data
    );

    /// Reports the number of rows written to the file.
    pub fn set_row_count(&self, row_count: usize) -> Result<()> {
        call!(sys::duckdb_v2_copy_to_statistics_set_row_count, self.raw, row_count as sys::idx_t)
    }

    /// Reports the size of the file in bytes.
    pub fn set_file_size(&self, file_size_bytes: usize) -> Result<()> {
        call!(sys::duckdb_v2_copy_to_statistics_set_file_size, self.raw, file_size_bytes as sys::idx_t)
    }
}

input_struct!(
    /// What the COPY FROM bind callback works with. Valid for the duration of the callback. The columns are those of
    /// the target table.
    CopyFromBindInfo,
    sys::duckdb_v2_copy_from_bind_info_handle
);

impl<'a> CopyFromBindInfo<'a> {
    bind_getters!(
        file_path: sys::duckdb_v2_copy_from_bind_get_file_path,
        column_count: sys::duckdb_v2_copy_from_bind_get_column_count,
        column_type: sys::duckdb_v2_copy_from_bind_get_column_type,
        column_name: sys::duckdb_v2_copy_from_bind_get_column_name,
        option_count: sys::duckdb_v2_copy_from_bind_get_option_count,
        option_name: sys::duckdb_v2_copy_from_bind_get_option_name,
        option_value: sys::duckdb_v2_copy_from_bind_get_option_value
    );

    pub(crate) fn set_cardinality(&self, cardinality: usize, is_exact: bool) -> Result<()> {
        call!(sys::duckdb_v2_copy_from_bind_set_cardinality, self.raw, cardinality as sys::idx_t, is_exact)
    }

    pub(crate) fn set_bind_data<T: Send + Sync + 'static>(&self, value: T) -> Result<()> {
        install(value, |opaque| call!(sys::duckdb_v2_copy_from_bind_set_bind_data, self.raw, opaque))
    }
}

input_struct!(
    /// What the COPY FROM global init callback works with. Valid for the duration of the callback.
    CopyFromInitGlobalInput,
    sys::duckdb_v2_data_source_init_global_info_handle
);

impl<'a> CopyFromInitGlobalInput<'a> {
    state_ref!(
        /// The bind data planted with [`CopyFromBindInfo::set_bind_data`].
        bind_data,
        "bind data",
        sys::duckdb_v2_data_source_init_global_get_bind_data
    );

    state_set!(
        /// Plants the global state of the read, shared by all reading threads (`Send + Sync`).
        set_global_state,
        [Send + Sync],
        sys::duckdb_v2_data_source_init_global_set_global_state
    );

    /// Caps how many threads may read in parallel (default 1).
    pub fn set_max_threads(&self, max_threads: usize) -> Result<()> {
        call!(sys::duckdb_v2_data_source_init_global_set_max_threads, self.raw, max_threads as sys::idx_t)
    }
}

input_struct!(
    /// What the COPY FROM local init callback works with. Valid for the duration of the callback.
    CopyFromInitLocalInput,
    sys::duckdb_v2_data_source_init_local_info_handle
);

impl<'a> CopyFromInitLocalInput<'a> {
    state_ref!(
        /// The bind data planted with [`CopyFromBindInfo::set_bind_data`].
        bind_data,
        "bind data",
        sys::duckdb_v2_data_source_init_local_get_bind_data
    );

    state_ref!(
        /// The global state; shared with all other reading threads.
        global_state,
        "global state",
        sys::duckdb_v2_data_source_init_local_get_global_state
    );

    state_set!(
        /// Plants the local state of this reading thread (`T: Send`).
        set_local_state,
        [Send],
        sys::duckdb_v2_data_source_init_local_set_local_state
    );
}

input_struct!(
    /// What the COPY FROM exec callback works with. Valid for the duration of the callback.
    CopyFromExecInput,
    sys::duckdb_v2_data_source_exec_info_handle
);

impl<'a> CopyFromExecInput<'a> {
    state_ref!(
        /// The bind data planted with [`CopyFromBindInfo::set_bind_data`].
        bind_data,
        "bind data",
        sys::duckdb_v2_data_source_exec_get_bind_data
    );

    state_ref!(
        /// The global state, if the global init callback planted one; shared with all other reading threads.
        global_state,
        "global state",
        sys::duckdb_v2_data_source_exec_get_global_state
    );

    state_mut!(
        /// The local state, if the local init callback planted one. It can be borrowed once per callback.
        local_state,
        "local state",
        sys::duckdb_v2_data_source_exec_get_local_state
    );

    /// The chunk to write the next batch of rows into, with one vector per column of the target table, in the
    /// types of the table. Starts out empty on every invocation; leaving it empty ends the read. Borrowed from the
    /// engine.
    pub fn output_chunk(&self) -> Result<DataChunk<'a>> {
        let raw = out!(ptr::null_mut(), sys::duckdb_v2_data_source_exec_get_output_chunk, self.raw)?;
        Ok(DataChunk::from_raw(raw))
    }
}

input_struct!(
    /// What the COPY FROM progress callback works with. Valid for the duration of the callback, which runs
    /// concurrently with exec.
    CopyFromProgressInput,
    sys::duckdb_v2_data_source_progress_info_handle
);

impl<'a> CopyFromProgressInput<'a> {
    state_ref!(
        /// The bind data planted with [`CopyFromBindInfo::set_bind_data`].
        bind_data,
        "bind data",
        sys::duckdb_v2_data_source_progress_get_bind_data
    );

    state_ref!(
        /// The global state; read it thread-safely.
        global_state,
        "global state",
        sys::duckdb_v2_data_source_progress_get_global_state
    );

    /// Reports how far the read has advanced, as a fraction between 0.0 and 1.0.
    pub fn set_progress(&self, progress: f64) -> Result<()> {
        call!(sys::duckdb_v2_data_source_progress_set_progress, self.raw, progress)
    }
}

//----------------------------------------------------------------------------------------------------------------------
// The function
//----------------------------------------------------------------------------------------------------------------------

macro_rules! callback_type {
    ($input:ident) => {
        Box<dyn for<'a, 'b> Fn(&'a mut $input<'b>) -> Result<()> + Send + Sync>
    };
}

type CopyToBindInfoCallback = callback_type!(CopyToBindInfo);
type CopyToBatchSizeInputCallback = callback_type!(CopyToBatchSizeInput);
type CopyToInitInputCallback = callback_type!(CopyToInitInput);
type CopyToBatchInputCallback = callback_type!(CopyToBatchInput);
type CopyToFlushInputCallback = callback_type!(CopyToFlushInput);
type CopyToFinalizeInputCallback = callback_type!(CopyToFinalizeInput);
type CopyToStatisticsInputCallback = callback_type!(CopyToStatisticsInput);
type CopyFromBindInfoCallback = callback_type!(CopyFromBindInfo);
type CopyFromInitGlobalInputCallback = callback_type!(CopyFromInitGlobalInput);
type CopyFromInitLocalInputCallback = callback_type!(CopyFromInitLocalInput);
type CopyFromExecInputCallback = callback_type!(CopyFromExecInput);
type CopyFromProgressInputCallback = callback_type!(CopyFromProgressInput);

/// The closures of a copy function: the user data of the registered function.
#[derive(Default)]
struct CopyFunctionInfo {
    copy_to_bind: Option<CopyToBindInfoCallback>,
    copy_to_batch_size: Option<CopyToBatchSizeInputCallback>,
    copy_to_init: Option<CopyToInitInputCallback>,
    copy_to_batch: Option<CopyToBatchInputCallback>,
    copy_to_flush: Option<CopyToFlushInputCallback>,
    copy_to_finalize: Option<CopyToFinalizeInputCallback>,
    copy_to_statistics: Option<CopyToStatisticsInputCallback>,
    copy_from_bind: Option<CopyFromBindInfoCallback>,
    copy_from_init_global: Option<CopyFromInitGlobalInputCallback>,
    copy_from_init_local: Option<CopyFromInitLocalInputCallback>,
    copy_from_exec: Option<CopyFromExecInputCallback>,
    copy_from_progress: Option<CopyFromProgressInputCallback>,
}

owned_handle!(
    /// A copy function handle being configured for registration.
    CopyFunctionHandle,
    sys::duckdb_v2_copy_function_handle,
    sys::duckdb_v2_copy_function_destroy
);

/// A copy function being built; see the [module documentation](self). Register it with
/// [`Extension::register_copy_function`].
pub struct CopyFunction {
    factory: sys::duckdb_v2_factory_handle,
    name: Option<String>,
    file_extension: Option<String>,
    callbacks: CopyFunctionInfo,
}

macro_rules! callback_setter {
    ($(#[$meta:meta])* $method:ident, $input:ident) => {
        $(#[$meta])*
        #[must_use]
        pub fn $method(
            mut self,
            callback: impl for<'a, 'b> Fn(&'a mut $input<'b>) -> Result<()> + Send + Sync + 'static,
        ) -> Self {
            self.callbacks.$method = Some(Box::new(callback));
            self
        }
    };
}

impl CopyFunction {
    /// Starts a copy function; it can only be registered on the database `factory` belongs to.
    #[must_use]
    pub fn new(factory: Factory) -> Self {
        Self { factory: factory.raw(), name: None, file_extension: None, callbacks: CopyFunctionInfo::default() }
    }

    /// Sets the format name, as used in `COPY ... (FORMAT name)`. Required.
    #[must_use]
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Sets the file extension (without dot) the format is inferred from, e.g. `COPY t TO 'x.orc'`.
    #[must_use]
    pub fn file_extension(mut self, extension: impl Into<String>) -> Self {
        self.file_extension = Some(extension.into());
        self
    }

    callback_setter!(
        /// COPY TO: the bind callback, once while the statement is planned. Needed for the COPY TO side.
        copy_to_bind,
        CopyToBindInfo
    );
    callback_setter!(
        /// COPY TO: the optional batch size callback.
        copy_to_batch_size,
        CopyToBatchSizeInput
    );
    callback_setter!(
        /// COPY TO: the optional init callback, once per output file.
        copy_to_init,
        CopyToInitInput
    );
    callback_setter!(
        /// COPY TO: the batch callback, once per batch, possibly concurrently. Required for the COPY TO side.
        copy_to_batch,
        CopyToBatchInput
    );
    callback_setter!(
        /// COPY TO: the flush callback, once per prepared batch, in order. Required for the COPY TO side.
        copy_to_flush,
        CopyToFlushInput
    );
    callback_setter!(
        /// COPY TO: the optional finalize callback, once per output file.
        copy_to_finalize,
        CopyToFinalizeInput
    );
    callback_setter!(
        /// COPY TO: the optional statistics callback (row count and file size of a written file).
        copy_to_statistics,
        CopyToStatisticsInput
    );
    callback_setter!(
        /// COPY FROM: the bind callback, once while the statement is planned. Needed for the COPY FROM side.
        copy_from_bind,
        CopyFromBindInfo
    );
    callback_setter!(
        /// COPY FROM: the optional global init callback, once per statement.
        copy_from_init_global,
        CopyFromInitGlobalInput
    );
    callback_setter!(
        /// COPY FROM: the optional local init callback, once per reading thread.
        copy_from_init_local,
        CopyFromInitLocalInput
    );
    callback_setter!(
        /// COPY FROM: the exec callback, repeatedly until the output chunk is left empty. Required for the COPY FROM
        /// side.
        copy_from_exec,
        CopyFromExecInput
    );
    callback_setter!(
        /// COPY FROM: the optional progress callback.
        copy_from_progress,
        CopyFromProgressInput
    );

    fn register(self, extension: sys::duckdb_v2_extension_handle) -> Result<()> {
        let Self { factory, name, file_extension, callbacks } = self;
        let name = name.ok_or_else(|| Error::invalid_input("a copy function needs a name"))?;
        let has_to =
            callbacks.copy_to_bind.is_some() || callbacks.copy_to_batch.is_some() || callbacks.copy_to_flush.is_some();
        let has_from = callbacks.copy_from_bind.is_some() || callbacks.copy_from_exec.is_some();
        if !has_to && !has_from {
            return Err(Error::invalid_input(format!("copy function {name}: neither direction has callbacks")));
        }
        if has_to && (callbacks.copy_to_batch.is_none() || callbacks.copy_to_flush.is_none()) {
            return Err(Error::invalid_input(format!(
                "copy function {name}: the COPY TO side needs a batch and a flush callback"
            )));
        }
        if has_from && (callbacks.copy_from_bind.is_none() || callbacks.copy_from_exec.is_none()) {
            return Err(Error::invalid_input(format!(
                "copy function {name}: the COPY FROM side needs a bind and an exec callback"
            )));
        }

        let created = out!(ptr::null_mut(), sys::duckdb_v2_copy_function_create, factory)?;
        // SAFETY: the function was just created and is owned by the guard
        let handle = unsafe { CopyFunctionHandle::from_raw(created) };
        let function = handle.raw();
        let (text, length) = str_parts(&name);
        call!(sys::duckdb_v2_copy_function_set_name, function, text, length)?;
        if let Some(file_extension) = &file_extension {
            let (text, length) = str_parts(file_extension);
            call!(sys::duckdb_v2_copy_function_set_file_extension, function, text, length)?;
        }

        macro_rules! set_trampoline {
            ($field:ident, $setter:path, $trampoline:ident) => {
                if callbacks.$field.is_some() {
                    call!($setter, function, Some($trampoline))?;
                }
            };
        }
        set_trampoline!(copy_to_bind, sys::duckdb_v2_copy_to_set_bind_callback, copy_to_bind_trampoline);
        set_trampoline!(
            copy_to_batch_size,
            sys::duckdb_v2_copy_to_set_batch_size_callback,
            copy_to_batch_size_trampoline
        );
        set_trampoline!(copy_to_init, sys::duckdb_v2_copy_to_set_init_callback, copy_to_init_trampoline);
        set_trampoline!(copy_to_batch, sys::duckdb_v2_copy_to_set_batch_callback, copy_to_batch_trampoline);
        set_trampoline!(copy_to_flush, sys::duckdb_v2_copy_to_set_flush_callback, copy_to_flush_trampoline);
        set_trampoline!(copy_to_finalize, sys::duckdb_v2_copy_to_set_finalize_callback, copy_to_finalize_trampoline);
        set_trampoline!(
            copy_to_statistics,
            sys::duckdb_v2_copy_to_set_statistics_callback,
            copy_to_statistics_trampoline
        );
        set_trampoline!(copy_from_bind, sys::duckdb_v2_copy_from_set_bind_callback, copy_from_bind_trampoline);
        if callbacks.copy_from_exec.is_some() {
            // The COPY FROM side scans with a data source
            let created = out!(ptr::null_mut(), sys::duckdb_v2_data_source_create, factory)?;
            // SAFETY: the data source was just created and is owned by the guard
            let source_handle = unsafe { crate::table_function::DataSourceHandle::from_raw(created) };
            let source = source_handle.raw();
            macro_rules! set_source_trampoline {
                ($field:ident, $setter:path, $trampoline:ident) => {
                    if callbacks.$field.is_some() {
                        call!($setter, source, Some($trampoline))?;
                    }
                };
            }
            set_source_trampoline!(
                copy_from_init_global,
                sys::duckdb_v2_data_source_set_init_global_callback,
                copy_from_init_global_trampoline
            );
            set_source_trampoline!(
                copy_from_init_local,
                sys::duckdb_v2_data_source_set_init_local_callback,
                copy_from_init_local_trampoline
            );
            set_source_trampoline!(
                copy_from_exec,
                sys::duckdb_v2_data_source_set_exec_callback,
                copy_from_exec_trampoline
            );
            set_source_trampoline!(
                copy_from_progress,
                sys::duckdb_v2_data_source_set_progress_callback,
                copy_from_progress_trampoline
            );
            call!(sys::duckdb_v2_copy_from_set_data_source, function, source)?;
        }

        // The closures ride the C user data slot; the engine destroys them with the registered function
        install(callbacks, |opaque| call!(sys::duckdb_v2_copy_function_set_user_data, function, opaque))?;
        call!(sys::duckdb_v2_extension_register_copy_function, extension, function)
    }
}

impl Extension {
    /// Registers a copy function on the database of this extension. The function lives on in the catalog; its
    /// closures are destroyed when the database is. On failure everything handed over is dropped.
    pub fn register_copy_function(&self, function: CopyFunction) -> Result<()> {
        function.register(self.raw())
    }
}

//----------------------------------------------------------------------------------------------------------------------
// Trampolines
//----------------------------------------------------------------------------------------------------------------------

macro_rules! copy_trampoline {
    ($name:ident, $handle:ident, $user_data:ident, $field:ident, $input:ident) => {
        trampoline!($name, sys::$handle, sys::$user_data, CopyFunctionInfo, $field, $input);
    };
}

copy_trampoline!(
    copy_to_bind_trampoline,
    duckdb_v2_copy_to_bind_info_handle,
    duckdb_v2_copy_to_bind_get_user_data,
    copy_to_bind,
    CopyToBindInfo
);
copy_trampoline!(
    copy_to_batch_size_trampoline,
    duckdb_v2_copy_to_batch_size_info_handle,
    duckdb_v2_copy_to_batch_size_get_user_data,
    copy_to_batch_size,
    CopyToBatchSizeInput
);
copy_trampoline!(
    copy_to_init_trampoline,
    duckdb_v2_copy_to_init_info_handle,
    duckdb_v2_copy_to_init_get_user_data,
    copy_to_init,
    CopyToInitInput
);
copy_trampoline!(
    copy_to_batch_trampoline,
    duckdb_v2_copy_to_batch_info_handle,
    duckdb_v2_copy_to_batch_get_user_data,
    copy_to_batch,
    CopyToBatchInput
);
copy_trampoline!(
    copy_to_flush_trampoline,
    duckdb_v2_copy_to_flush_info_handle,
    duckdb_v2_copy_to_flush_get_user_data,
    copy_to_flush,
    CopyToFlushInput
);
copy_trampoline!(
    copy_to_finalize_trampoline,
    duckdb_v2_copy_to_finalize_info_handle,
    duckdb_v2_copy_to_finalize_get_user_data,
    copy_to_finalize,
    CopyToFinalizeInput
);
copy_trampoline!(
    copy_to_statistics_trampoline,
    duckdb_v2_copy_to_statistics_info_handle,
    duckdb_v2_copy_to_statistics_get_user_data,
    copy_to_statistics,
    CopyToStatisticsInput
);
copy_trampoline!(
    copy_from_bind_trampoline,
    duckdb_v2_copy_from_bind_info_handle,
    duckdb_v2_copy_from_bind_get_user_data,
    copy_from_bind,
    CopyFromBindInfo
);
copy_trampoline!(
    copy_from_init_global_trampoline,
    duckdb_v2_data_source_init_global_info_handle,
    duckdb_v2_data_source_init_global_get_user_data,
    copy_from_init_global,
    CopyFromInitGlobalInput
);
copy_trampoline!(
    copy_from_init_local_trampoline,
    duckdb_v2_data_source_init_local_info_handle,
    duckdb_v2_data_source_init_local_get_user_data,
    copy_from_init_local,
    CopyFromInitLocalInput
);
copy_trampoline!(
    copy_from_exec_trampoline,
    duckdb_v2_data_source_exec_info_handle,
    duckdb_v2_data_source_exec_get_user_data,
    copy_from_exec,
    CopyFromExecInput
);
copy_trampoline!(
    copy_from_progress_trampoline,
    duckdb_v2_data_source_progress_info_handle,
    duckdb_v2_data_source_progress_get_user_data,
    copy_from_progress,
    CopyFromProgressInput
);

//----------------------------------------------------------------------------------------------------------------------
// The neo-style API
//----------------------------------------------------------------------------------------------------------------------

/// The batch data of the neo layer: what [`CopyToFunctionCallbacks::batch`] returned plus the retained input.
struct CopyFunctionBatchData<T> {
    data: T,
    input: ColumnDataCollection,
}

/// The `COPY FROM` states are always planted (as `Option`) so that the getters never fail on an unset slot.
type FromGlobal<T> = Option<T>;
type FromLocal<T> = Option<T>;

/// Statistics of one written file, returned by `COPY ... TO` with `RETURN_STATS`.
///
/// DuckDB reports `0` for a value left as `None`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CopyToStatistics {
    /// The number of rows written to the file.
    pub row_count: Option<usize>,
    /// The size of the file in bytes.
    pub file_size: Option<usize>,
}

/// A `COPY ... FROM` read's estimated or exact row count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyFromCardinality {
    /// The estimated number of rows the read will produce.
    pub cardinality: usize,
    /// Whether the row count is exact, which also makes it an upper bound.
    pub is_exact: bool,
}

/// Callback lifecycle for a user-defined `COPY FROM` format.
///
/// DuckDB binds the file path, target columns and options, optionally initializes shared and worker-local read
/// state, then repeatedly invokes the exec callback to produce rows until it signals an empty batch.
pub trait CopyFromFunctionCallbacks: Send + Sync + 'static {
    /// Data resolved while binding the file path, columns, and options.
    type BindData: Any + Send + Sync;
    /// Mutable state local to one execution worker.
    type LocalState: Any + Send + 'static;
    /// State shared by all workers reading one bound statement.
    type GlobalState: Any + Send + Sync;

    /// **Bind:** inspect the file path, target columns, and options; create shared bind data.
    fn bind(
        &self,
        context: &Context,
        file_path: &str,
        bind_info: &CopyFromBindInfo,
    ) -> Result<(Self::BindData, Option<CopyFromCardinality>)>;

    /// **Execute:** produce one batch of rows in the output chunk.
    ///
    /// Producing an empty batch signals the end of the read.
    fn exec(
        &self,
        bind_data: &Self::BindData,
        global_state: Option<&Self::GlobalState>,
        local_state: Option<&mut Self::LocalState>,
        context: &Context,
        output: DataChunk<'_>,
    ) -> Result<()>;

    /// **Initialize global:** create shared read state and an optional thread limit.
    fn init_global_state(
        &self,
        _bind_data: &Self::BindData,
        _context: &Context,
    ) -> Result<(Option<Self::GlobalState>, Option<NonZeroUsize>)> {
        Ok((None, None))
    }

    /// **Initialize local:** create state for one execution worker.
    fn init_local_state(
        &self,
        _bind_data: &Self::BindData,
        _context: &Context,
        _global_state: Option<&Self::GlobalState>,
    ) -> Result<Option<Self::LocalState>> {
        Ok(None)
    }

    /// **Progress:** report execution progress from `0.0` to `1.0`.
    ///
    /// Only called when the format is registered with [`CopyFunctionBuilder::with_progress`]. Returning `None`
    /// reports `0.0`.
    fn progress(
        &self,
        _bind_data: &Self::BindData,
        _global_state: Option<&Self::GlobalState>,
        _context: &Context,
    ) -> Result<Option<f64>> {
        Ok(None)
    }
}

/// Binds `COPY TO` input columns, then prepares and flushes batches.
/// Initialization and finalization run once per output file, including partitioned output.
pub trait CopyToFunctionCallbacks: Send + Sync + 'static {
    /// State for one output file; partitioned output creates one per file.
    type InitData: Any + Send + Sync;
    /// Data resolved while binding the input columns.
    type BindData: Any + Send + Sync;
    /// A prepared batch passed from [`Self::batch`] to [`Self::flush`].
    type BatchData: Any + Send + Sync;

    /// **Bind:** inspect the input columns and create shared bind data.
    fn bind(&self, context: &Context, bind_info: &CopyToBindInfo) -> Result<Self::BindData>;

    /// **Initialize:** open the output path and create file-level state.
    fn init(&self, context: &Context, bind_data: &Self::BindData, file_path: &str) -> Result<Self::InitData>;

    /// **Batch:** prepare metadata or encoded data for one input collection.
    ///
    /// The input is retained until flushing finishes. Return `()` as batch data to defer all processing to
    /// [`Self::flush`].
    fn batch(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        init_data: &Self::InitData,
        input: &ColumnDataCollection,
    ) -> Result<Self::BatchData>;

    /// **Batch size:** choose the target number of rows per batch during planning.
    ///
    /// Skipped when the statement supplies `BATCH_SIZE`. A supplied count must be positive. The final batch or a
    /// batch limited by `BATCH_SIZE_BYTES` may be smaller.
    #[allow(unused_variables)]
    fn batch_size(&self, context: &Context, bind_data: &Self::BindData) -> Result<Option<NonZeroUsize>> {
        Ok(None)
    }

    /// **Flush:** write one prepared batch to the output.
    ///
    /// `input` is the same collection passed to [`Self::batch`].
    fn flush(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        init_data: &Self::InitData,
        input: &ColumnDataCollection,
        batch_data: &mut Self::BatchData,
    ) -> Result<()>;

    /// **Finalize:** finish and close the output after all batches are flushed.
    fn finalize(&self, context: &Context, bind_data: &Self::BindData, init_data: &Self::InitData) -> Result<()>;
}

/// Reports the statistics of each file a `COPY ... TO` format writes.
///
/// Enable the callback with [`CopyFunctionBuilder::with_statistics`]; it is never registered without it.
pub trait CopyToStatisticsCallbacks: CopyToFunctionCallbacks {
    /// **Statistics:** describe one written file.
    ///
    /// Runs once per output file, after [`CopyToFunctionCallbacks::finalize`] for that file, and only when the
    /// statement asks for `RETURN_STATS`.
    fn statistics(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        init_data: &Self::InitData,
    ) -> Result<CopyToStatistics>;
}

/// Builds and registers a user-defined `COPY TO` and/or `COPY FROM` format.
pub struct CopyFunctionBuilder<T> {
    user_data: T,
    name: String,
    progress: bool,
    statistics: Option<fn(&Arc<T>, CopyFunction) -> CopyFunction>,
    fallback_file_extension: Option<String>,
}

impl<T> CopyFunctionBuilder<T> {
    /// Create a copy-function builder with its SQL format name.
    pub fn new(name: impl Into<String>, user_data: T) -> Self {
        Self { user_data, name: name.into(), progress: false, statistics: None, fallback_file_extension: None }
    }

    /// Set the extension, without a leading dot, for files DuckDB names itself (e.g. `PARTITION_BY`).
    #[must_use]
    pub fn with_fallback_extension(mut self, value: impl Into<String>) -> Self {
        self.fallback_file_extension = Some(value.into());
        self
    }

    fn function(&self, extension: &Extension) -> Result<CopyFunction> {
        let mut function = CopyFunction::new(extension.factory()?).name(self.name.clone());
        if let Some(file_extension) = &self.fallback_file_extension {
            function = function.file_extension(file_extension.clone());
        }
        Ok(function)
    }
}

impl<T: CopyToStatisticsCallbacks> CopyFunctionBuilder<T> {
    /// Report the statistics of each written file through [`CopyToStatisticsCallbacks`].
    ///
    /// Without this DuckDB rejects `COPY ... TO` statements that ask for `RETURN_STATS`.
    #[must_use]
    pub fn with_statistics(mut self) -> Self {
        self.statistics = Some(Self::add_statistics_callback);
        self
    }
}

impl<T: CopyToFunctionCallbacks> CopyFunctionBuilder<T> {
    fn add_to_callbacks(user: &Arc<T>, function: CopyFunction) -> CopyFunction {
        let (b, i, bt, bs, f, fin) =
            (user.clone(), user.clone(), user.clone(), user.clone(), user.clone(), user.clone());
        function
            .copy_to_bind(move |info| {
                let bind_data = b.bind(&info.context(), info)?;
                info.set_bind_data(bind_data)
            })
            .copy_to_batch_size(move |input| {
                let bind_data = input.bind_data::<T::BindData>()?;
                if let Some(target) = bs.batch_size(&input.context(), bind_data)? {
                    input.set_target(target.get())?;
                }
                Ok(())
            })
            .copy_to_init(move |input| {
                let init_data = i.init(&input.context(), input.bind_data::<T::BindData>()?, &input.file_path()?)?;
                input.set_init_data(init_data)
            })
            .copy_to_batch(move |input| {
                let bind_data = input.bind_data::<T::BindData>()?;
                let init_data = input.init_data::<T::InitData>()?;
                let collection = input.take_batch()?;
                let data = bt.batch(&input.context(), bind_data, init_data, &collection)?;
                input.set_batch_data(CopyFunctionBatchData { data, input: collection })
            })
            .copy_to_flush(move |input| {
                let bind_data = input.bind_data::<T::BindData>()?;
                let init_data = input.init_data::<T::InitData>()?;
                let batch = input.batch_data::<CopyFunctionBatchData<T::BatchData>>()?;
                f.flush(&input.context(), bind_data, init_data, &batch.input, &mut batch.data)
            })
            .copy_to_finalize(move |input| {
                fin.finalize(&input.context(), input.bind_data::<T::BindData>()?, input.init_data::<T::InitData>()?)
            })
    }

    /// Register the `COPY TO` side on the extension, consuming the builder.
    pub fn register(self, extension: &Extension) -> Result<()> {
        let function = self.function(extension)?;
        let user = Arc::new(self.user_data);
        let mut function = Self::add_to_callbacks(&user, function);
        if let Some(add_statistics) = self.statistics {
            function = add_statistics(&user, function);
        }
        extension.register_copy_function(function)
    }
}

impl<T: CopyToStatisticsCallbacks> CopyFunctionBuilder<T> {
    fn add_statistics_callback(user: &Arc<T>, function: CopyFunction) -> CopyFunction {
        let user = user.clone();
        function.copy_to_statistics(move |input| {
            let statistics = user.statistics(
                &input.context(),
                input.bind_data::<T::BindData>()?,
                input.init_data::<T::InitData>()?,
            )?;
            if let Some(file_size) = statistics.file_size {
                input.set_file_size(file_size)?;
            }
            if let Some(row_count) = statistics.row_count {
                input.set_row_count(row_count)?;
            }
            Ok(())
        })
    }
}

impl<T: CopyFromFunctionCallbacks> CopyFunctionBuilder<T> {
    /// Report `COPY FROM` progress through [`CopyFromFunctionCallbacks::progress`].
    ///
    /// Without this DuckDB treats the read's progress as unknown.
    #[must_use]
    pub fn with_progress(mut self) -> Self {
        self.progress = true;
        self
    }

    fn add_from_callbacks(user: &Arc<T>, progress: bool, function: CopyFunction) -> CopyFunction {
        let (b, g, l, e, p) = (user.clone(), user.clone(), user.clone(), user.clone(), user.clone());
        let mut function = function
            .copy_from_bind(move |info| {
                let (bind_data, cardinality) = b.bind(&info.context(), &info.file_path()?, info)?;
                info.set_bind_data(bind_data)?;
                if let Some(cardinality) = cardinality {
                    info.set_cardinality(cardinality.cardinality, cardinality.is_exact)?;
                }
                Ok(())
            })
            .copy_from_init_global(move |input| {
                let (global_state, max_threads) =
                    g.init_global_state(input.bind_data::<T::BindData>()?, &input.context())?;
                input.set_global_state::<FromGlobal<T::GlobalState>>(global_state)?;
                if let Some(max_threads) = max_threads {
                    input.set_max_threads(max_threads.get())?;
                }
                Ok(())
            })
            .copy_from_init_local(move |input| {
                let global_state = input.global_state::<FromGlobal<T::GlobalState>>()?.as_ref();
                let local_state =
                    l.init_local_state(input.bind_data::<T::BindData>()?, &input.context(), global_state)?;
                input.set_local_state::<FromLocal<T::LocalState>>(local_state)
            })
            .copy_from_exec(move |input| {
                let bind_data = input.bind_data::<T::BindData>()?;
                let global_state = input.global_state::<FromGlobal<T::GlobalState>>()?.as_ref();
                let local_state = input.local_state::<FromLocal<T::LocalState>>()?.as_mut();
                e.exec(bind_data, global_state, local_state, &input.context(), input.output_chunk()?)
            });
        // Only registered on request: once a callback is set, DuckDB reports 0% instead of unknown progress
        if progress {
            function = function.copy_from_progress(move |input| {
                let global_state = input.global_state::<FromGlobal<T::GlobalState>>()?.as_ref();
                if let Some(progress) = p.progress(input.bind_data::<T::BindData>()?, global_state, &input.context())? {
                    input.set_progress(progress)?;
                }
                Ok(())
            });
        }
        function
    }

    /// Register the `COPY FROM` side on the extension, consuming the builder.
    pub fn register_from(self, extension: &Extension) -> Result<()> {
        let function = self.function(extension)?;
        let user = Arc::new(self.user_data);
        extension.register_copy_function(Self::add_from_callbacks(&user, self.progress, function))
    }
}

impl<T: CopyToFunctionCallbacks + CopyFromFunctionCallbacks> CopyFunctionBuilder<T> {
    /// Register both `COPY TO` and `COPY FROM` on the extension, consuming the builder.
    pub fn register_to_and_from(self, extension: &Extension) -> Result<()> {
        let function = self.function(extension)?;
        let user = Arc::new(self.user_data);
        let mut function = Self::add_to_callbacks(&user, function);
        if let Some(add_statistics) = self.statistics {
            function = add_statistics(&user, function);
        }
        extension.register_copy_function(Self::add_from_callbacks(&user, self.progress, function))
    }
}
