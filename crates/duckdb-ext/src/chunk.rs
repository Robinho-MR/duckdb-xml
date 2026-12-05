//! Data chunks (batches of rows, one [`Vector`] per column) and column data collections (spillable buffers of chunks).
use std::marker::PhantomData;

use crate::context::Factory;
use crate::error::{call, idx, owned_handle, Error, Result};
use crate::logical_type::LogicalType;
use crate::sys;
use crate::vector::Vector;

/// A borrowed handle to a data chunk (for instance the output chunk of a scan callback), valid for the callback.
#[derive(Clone, Copy)]
pub struct DataChunk<'a> {
    handle: sys::duckdb_v2_data_chunk_handle,
    _marker: PhantomData<&'a ()>,
}

impl<'a> DataChunk<'a> {
    /// Wraps a borrowed data chunk handle.
    pub fn from_raw(handle: sys::duckdb_v2_data_chunk_handle) -> Self {
        DataChunk { handle, _marker: PhantomData }
    }

    /// The raw handle.
    pub fn raw(&self) -> sys::duckdb_v2_data_chunk_handle {
        self.handle
    }

    /// Creates an owned chunk with one empty vector per type.
    pub fn create(factory: Factory, types: &[LogicalType]) -> Result<OwnedDataChunk> {
        OwnedDataChunk::create(factory, types)
    }

    /// The number of rows.
    pub fn size(&self) -> Result<usize> {
        let mut size: sys::idx_t = 0;
        // SAFETY: the chunk handle is valid for `'a`.
        call(|err| unsafe { sys::duckdb_v2_data_chunk_get_size(self.handle, &mut size, err) })?;
        Ok(size as usize)
    }

    /// The number of rows the chunk can hold (what a scan callback may write in one call).
    pub fn capacity(&self) -> Result<usize> {
        let mut capacity: sys::idx_t = 0;
        // SAFETY: the chunk handle is valid for `'a`.
        call(|err| unsafe { sys::duckdb_v2_data_chunk_get_capacity(self.handle, &mut capacity, err) })?;
        Ok(capacity as usize)
    }

    /// The number of columns.
    pub fn column_count(&self) -> Result<usize> {
        let mut count: sys::idx_t = 0;
        // SAFETY: the chunk handle is valid for `'a`.
        call(|err| unsafe { sys::duckdb_v2_data_chunk_get_vector_count(self.handle, &mut count, err) })?;
        Ok(count as usize)
    }

    /// Column `index`.
    pub fn vector(&self, index: usize) -> Result<Vector<'a>> {
        let mut vector: sys::duckdb_v2_vector_handle = std::ptr::null_mut();
        // SAFETY: the chunk handle is valid for `'a`.
        call(|err| unsafe { sys::duckdb_v2_data_chunk_get_vector(self.handle, idx(index), &mut vector, err) })?;
        Ok(Vector::from_raw(vector))
    }

    /// Declares the number of rows of the chunk: the C API takes the size of the chunk from its first vector, so this
    /// sets that vector's size. Every other vector must be given the same size by whoever writes it.
    pub fn set_size(&self, size: usize) -> Result<()> {
        if self.column_count()? == 0 {
            return if size == 0 { Ok(()) } else { Err(Error::invalid_input("a chunk without columns has no rows")) };
        }
        self.vector(0)?.set_size(size)
    }

    /// Empties the chunk for reuse.
    pub fn clear(&self) -> Result<()> {
        // SAFETY: the chunk handle is valid for `'a`.
        call(|err| unsafe { sys::duckdb_v2_data_chunk_clear(self.handle, err) })
    }
}

owned_handle!(
    /// An owned data chunk, created by [`DataChunk::create`].
    OwnedDataChunk,
    sys::duckdb_v2_data_chunk_handle,
    sys::duckdb_v2_data_chunk_destroy
);

// SAFETY: a chunk is a plain buffer; it may move between threads, it is not shared (not `Sync`).
unsafe impl Send for OwnedDataChunk {}

impl OwnedDataChunk {
    /// Creates a chunk with one empty vector per type.
    pub fn create(factory: Factory, types: &[LogicalType]) -> Result<Self> {
        let handles: Vec<sys::duckdb_v2_logical_type_handle> = types.iter().map(LogicalType::raw).collect();
        let mut chunk: sys::duckdb_v2_data_chunk_handle = std::ptr::null_mut();
        // SAFETY: the type handles are valid and copied by the host.
        call(|err| unsafe {
            sys::duckdb_v2_data_chunk_create(factory.raw(), handles.as_ptr(), idx(handles.len()), &mut chunk, err)
        })?;
        // SAFETY: the chunk was just created and is owned by us.
        Ok(unsafe { OwnedDataChunk::from_raw(chunk) })
    }

    /// Copies the chunk.
    pub fn copy(&self, factory: Factory) -> Result<Self> {
        let mut chunk: sys::duckdb_v2_data_chunk_handle = std::ptr::null_mut();
        // SAFETY: both handles are valid.
        call(|err| unsafe { sys::duckdb_v2_data_chunk_copy(factory.raw(), self.handle, &mut chunk, err) })?;
        // SAFETY: the chunk was just created and is owned by us.
        Ok(unsafe { OwnedDataChunk::from_raw(chunk) })
    }

    /// A borrowed view of the chunk.
    pub fn chunk(&self) -> DataChunk<'_> {
        DataChunk::from_raw(self.handle)
    }

    /// The number of rows.
    pub fn size(&self) -> Result<usize> {
        self.chunk().size()
    }

    /// The number of rows the chunk can hold.
    pub fn capacity(&self) -> Result<usize> {
        self.chunk().capacity()
    }

    /// The number of columns.
    pub fn column_count(&self) -> Result<usize> {
        self.chunk().column_count()
    }

    /// Column `index`.
    pub fn vector(&self, index: usize) -> Result<Vector<'_>> {
        self.chunk().vector(index)
    }

    /// Declares the number of rows (see [`DataChunk::set_size`]).
    pub fn set_size(&self, size: usize) -> Result<()> {
        self.chunk().set_size(size)
    }

    /// Empties the chunk for reuse.
    pub fn clear(&self) -> Result<()> {
        self.chunk().clear()
    }
}

//===--------------------------------------------------------------------===//
// Column data collection
//===--------------------------------------------------------------------===//

owned_handle!(
    /// A buffer of chunks that the host may spill to disk.
    ///
    /// Filled by appending chunks; read back by scanning with a shared scan state (one per scan) and a worker scan
    /// state (one per thread). It is `Send + Sync`: concurrent scans with distinct worker states are the point.
    ColumnDataCollection,
    sys::duckdb_v2_column_data_collection_handle,
    sys::duckdb_v2_column_data_collection_destroy
);

// SAFETY: the host synchronizes access; appends are exclusive (`&mut self`) and scans use per-thread worker states.
unsafe impl Send for ColumnDataCollection {}
// SAFETY: see above.
unsafe impl Sync for ColumnDataCollection {}

owned_handle!(
    /// The state of appending to a [`ColumnDataCollection`].
    AppendState,
    sys::duckdb_v2_column_data_collection_append_state_handle,
    sys::duckdb_v2_column_data_collection_append_state_destroy
);

owned_handle!(
    /// The scan position shared by the threads of one scan.
    SharedScanState,
    sys::duckdb_v2_column_data_collection_shared_scan_state_handle,
    sys::duckdb_v2_column_data_collection_shared_scan_state_destroy
);

// SAFETY: the shared state exists to coordinate several scanning threads.
unsafe impl Send for SharedScanState {}
// SAFETY: see above.
unsafe impl Sync for SharedScanState {}

owned_handle!(
    /// The per-thread state of a scan; it keeps the chunk it produced alive until the next scan call.
    WorkerScanState,
    sys::duckdb_v2_column_data_collection_worker_scan_state_handle,
    sys::duckdb_v2_column_data_collection_worker_scan_state_destroy
);

// SAFETY: a worker state is used by one thread at a time (`&mut` to scan).
unsafe impl Send for WorkerScanState {}

impl ColumnDataCollection {
    /// An empty collection with the given column types (at least one).
    pub fn create(factory: Factory, types: &[LogicalType]) -> Result<Self> {
        let handles: Vec<sys::duckdb_v2_logical_type_handle> = types.iter().map(LogicalType::raw).collect();
        let mut collection: sys::duckdb_v2_column_data_collection_handle = std::ptr::null_mut();
        // SAFETY: the type handles are valid and copied by the host.
        call(|err| unsafe {
            sys::duckdb_v2_column_data_collection_create(
                factory.raw(),
                handles.as_ptr(),
                idx(handles.len()),
                &mut collection,
                err,
            )
        })?;
        // SAFETY: the collection was just created and is owned by us.
        Ok(unsafe { ColumnDataCollection::from_raw(collection) })
    }

    /// The number of rows.
    pub fn row_count(&self) -> Result<usize> {
        let mut rows: sys::idx_t = 0;
        // SAFETY: the collection handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_column_data_collection_row_count(self.handle, &mut rows, err) })?;
        Ok(rows as usize)
    }

    /// Starts an append.
    pub fn append_state(&self) -> Result<AppendState> {
        let mut state: sys::duckdb_v2_column_data_collection_append_state_handle = std::ptr::null_mut();
        // SAFETY: the collection handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_column_data_collection_append_state_create(self.handle, &mut state, err) })?;
        // SAFETY: the state was just created and is owned by us.
        Ok(unsafe { AppendState::from_raw(state) })
    }

    /// Appends the rows of a chunk, whose columns must have the collection's types.
    pub fn append(&mut self, state: &mut AppendState, chunk: DataChunk<'_>) -> Result<()> {
        // SAFETY: all handles are valid.
        call(|err| unsafe { sys::duckdb_v2_column_data_collection_append(self.handle, state.handle, chunk.raw(), err) })
    }

    /// Moves all chunks of `source` (same column types, same database) into this collection.
    pub fn combine(&mut self, source: ColumnDataCollection) -> Result<()> {
        let mut source = source.into_raw();
        // SAFETY: both handles are valid; on success the host destroys the source and nulls the handle.
        let result =
            call(|err| unsafe { sys::duckdb_v2_column_data_collection_combine(self.handle, &mut source, err) });
        if !source.is_null() {
            // SAFETY: the source was not consumed (the call failed), so it is still ours to destroy.
            unsafe { sys::duckdb_v2_column_data_collection_destroy(&mut source) };
        }
        result
    }

    /// Empties the collection, keeping its buffers.
    pub fn reset(&mut self) -> Result<()> {
        // SAFETY: the collection handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_column_data_collection_reset(self.handle, err) })
    }

    /// Empties the collection and releases its buffers.
    pub fn clear(&mut self) -> Result<()> {
        // SAFETY: the collection handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_column_data_collection_clear(self.handle, err) })
    }

    /// The state shared by the threads of one scan.
    pub fn shared_scan_state(&self) -> Result<SharedScanState> {
        let mut state: sys::duckdb_v2_column_data_collection_shared_scan_state_handle = std::ptr::null_mut();
        // SAFETY: the collection handle is owned by `self`.
        call(|err| unsafe {
            sys::duckdb_v2_column_data_collection_shared_scan_state_create(self.handle, &mut state, err)
        })?;
        // SAFETY: the state was just created and is owned by us.
        Ok(unsafe { SharedScanState::from_raw(state) })
    }

    /// The state of one scanning thread.
    pub fn worker_scan_state(&self) -> Result<WorkerScanState> {
        let mut state: sys::duckdb_v2_column_data_collection_worker_scan_state_handle = std::ptr::null_mut();
        // SAFETY: the collection handle is owned by `self`.
        call(|err| unsafe {
            sys::duckdb_v2_column_data_collection_worker_scan_state_create(self.handle, &mut state, err)
        })?;
        // SAFETY: the state was just created and is owned by us.
        Ok(unsafe { WorkerScanState::from_raw(state) })
    }

    /// Scans the next chunk into `chunk` (whose types must be the collection's). Returns `false` when the scan is
    /// complete. The chunk's vectors may reference the collection's buffers, so the data is only valid until the
    /// next scan call with the same worker state; it can be in any vector layout (flatten before reading raw).
    pub fn scan(
        &self,
        shared: &SharedScanState,
        worker: &mut WorkerScanState,
        chunk: &mut OwnedDataChunk,
    ) -> Result<bool> {
        let mut produced = false;
        // SAFETY: all handles are valid.
        call(|err| unsafe {
            sys::duckdb_v2_column_data_collection_scan(
                self.handle,
                shared.handle,
                worker.handle,
                chunk.handle,
                &mut produced,
                err,
            )
        })?;
        Ok(produced)
    }
}
