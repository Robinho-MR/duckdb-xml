//! DuckDB's file system: opening files (local or remote, as the host resolves the path), globbing and moving them.
use std::os::raw::{c_char, c_void};

use crate::error::{call, idx, owned_handle, string_from_raw, Error, Result};
use crate::sys;
use crate::value::Value;

/// The file system of a context, borrowed for the duration of the callback.
#[derive(Clone, Copy, Debug)]
pub struct FileSystem {
    handle: sys::duckdb_v2_file_system_handle,
}

/// A flag of [`FileOpenOptions`].
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileFlag {
    /// Open for reading.
    Read = sys::DUCKDB_V2_FILE_FLAG_READ,
    /// Open for writing.
    Write = sys::DUCKDB_V2_FILE_FLAG_WRITE,
    /// Create the file when it does not exist.
    Create = sys::DUCKDB_V2_FILE_FLAG_CREATE,
    /// Create the file, replacing an existing one.
    CreateNew = sys::DUCKDB_V2_FILE_FLAG_CREATE_NEW,
    /// Write at the end of the file.
    Append = sys::DUCKDB_V2_FILE_FLAG_APPEND,
    /// Fail when the file exists already (with `Create`).
    ExclusiveCreate = sys::DUCKDB_V2_FILE_FLAG_EXCLUSIVE_CREATE,
    /// The file will be read or written with `read_at`/`write_at` from several threads.
    ParallelAccess = sys::DUCKDB_V2_FILE_FLAG_PARALLEL_ACCESS,
    /// Read through DuckDB's external file cache.
    ExternalFileCache = sys::DUCKDB_V2_FILE_FLAG_EXTERNAL_FILE_CACHE,
}

owned_handle!(
    /// The flags and hints a file is opened with.
    FileOpenOptions,
    sys::duckdb_v2_file_open_options_handle,
    sys::duckdb_v2_file_open_options_destroy
);

impl FileOpenOptions {
    /// Empty options for opening files on `fs`.
    pub fn new(fs: FileSystem) -> Result<Self> {
        let mut handle: sys::duckdb_v2_file_open_options_handle = std::ptr::null_mut();
        // SAFETY: the file system handle is valid for the callback.
        call(|err| unsafe { sys::duckdb_v2_file_open_options_create(fs.handle, &mut handle, err) })?;
        // SAFETY: the handle was just created and is owned by us.
        Ok(unsafe { Self::from_raw(handle) })
    }

    /// Adds a flag.
    pub fn set_flag(&mut self, flag: FileFlag) -> Result<&mut Self> {
        // SAFETY: the options handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_file_open_options_set_flag(self.handle, flag as u32, err) })?;
        Ok(self)
    }

    /// Adds a flag, builder style.
    pub fn with_flag(mut self, flag: FileFlag) -> Result<Self> {
        self.set_flag(flag)?;
        Ok(self)
    }

    /// Attaches a named hint for the file system that ends up handling the path (a known size, a modification time,
    /// ...). Unknown names are ignored by the host.
    pub fn set_value(&mut self, name: &str, value: &Value) -> Result<&mut Self> {
        // SAFETY: the options handle is owned by `self`; name and value are borrowed and copied.
        call(|err| unsafe {
            sys::duckdb_v2_file_open_options_set_value(
                self.handle,
                name.as_ptr() as *const c_char,
                idx(name.len()),
                value.raw(),
                err,
            )
        })?;
        Ok(self)
    }

    /// Attaches the hints of a "file" value: either a VARCHAR path (no hints) or a STRUCT with a `filename` field
    /// whose other non-NULL fields are the hints, as the glob and list functions of DuckDB produce.
    pub fn set_values(&mut self, file: &Value) -> Result<&mut Self> {
        let ty = file_type(file)?;
        if ty.id() == crate::logical_type::LogicalTypeId::Varchar {
            return Ok(self);
        }
        file_path(file)?;
        for (i, (name, _)) in ty.struct_children()?.into_iter().enumerate() {
            if name == FILE_PATH_FIELD {
                continue;
            }
            let option = file.child(i)?;
            // A NULL option is an option that was not specified
            if !option.is_null() {
                self.set_value(&name, &option)?;
            }
        }
        Ok(self)
    }
}

const FILE_PATH_FIELD: &str = "filename";

/// Fails unless `file` is a VARCHAR path or a STRUCT, and returns its type.
fn file_type(file: &Value) -> Result<crate::logical_type::LogicalType> {
    use crate::logical_type::LogicalTypeId;
    if file.is_null() {
        return Err(Error::invalid_input("A file cannot be NULL"));
    }
    let ty = file.type_()?;
    match ty.id() {
        LogicalTypeId::Varchar | LogicalTypeId::Struct => Ok(ty),
        _ => Err(Error::invalid_input(format!(
            "A file must be a VARCHAR path or a STRUCT with a \"filename\" field, not {}",
            ty.to_text()
        ))),
    }
}

/// The path of a "file" value: a VARCHAR path, or the `filename` field of a STRUCT.
pub fn file_path(file: &Value) -> Result<String> {
    use crate::logical_type::LogicalTypeId;
    let ty = file_type(file)?;
    if ty.id() == LogicalTypeId::Varchar {
        return file.as_string();
    }
    for (i, (name, _)) in ty.struct_children()?.into_iter().enumerate() {
        if name != FILE_PATH_FIELD {
            continue;
        }
        let path = file.child(i)?;
        if path.is_null() || path.type_()?.id() != LogicalTypeId::Varchar {
            break;
        }
        return path.as_string();
    }
    Err(Error::invalid_input(
        "A file struct must have a non-NULL VARCHAR \"filename\" field holding the path of the file",
    ))
}

/// Collects the text pieces the host reports through a sink or glob callback.
unsafe extern "C" fn collect_text(
    text: *const c_char,
    len: sys::idx_t,
    user_data: *mut c_void,
    err: *mut sys::duckdb_v2_error_info_handle,
) {
    crate::error::guard(err, || {
        // SAFETY: `user_data` is the `Vec<String>` the call below passed in.
        let out = unsafe { &mut *(user_data as *mut Vec<String>) };
        // SAFETY: the view is valid for the call.
        out.push(unsafe { string_from_raw(text, len) });
        Ok(())
    });
}

impl FileSystem {
    /// Wraps a borrowed file system handle.
    pub fn from_raw(handle: sys::duckdb_v2_file_system_handle) -> Self {
        FileSystem { handle }
    }

    /// The raw handle.
    pub fn raw(&self) -> sys::duckdb_v2_file_system_handle {
        self.handle
    }

    /// Empty open options for this file system.
    pub fn open_options(&self) -> Result<FileOpenOptions> {
        FileOpenOptions::new(*self)
    }

    /// Opens a file.
    pub fn open(&self, path: &str, options: &FileOpenOptions) -> Result<File> {
        let mut file: sys::duckdb_v2_file_handle = std::ptr::null_mut();
        // SAFETY: the handles are valid; the path is borrowed for the call.
        call(|err| unsafe {
            sys::duckdb_v2_file_system_open(
                self.handle,
                path.as_ptr() as *const c_char,
                idx(path.len()),
                options.raw(),
                &mut file,
                err,
            )
        })?;
        // SAFETY: the file handle is owned by us from here on.
        Ok(unsafe { File::from_raw(file) })
    }

    /// Opens a file with the given flags and no hints.
    pub fn open_with_flags(&self, path: &str, flags: &[FileFlag]) -> Result<File> {
        let mut options = self.open_options()?;
        for flag in flags {
            options.set_flag(*flag)?;
        }
        self.open(path, &options)
    }

    /// Whether a file exists at the path.
    pub fn path_exists(&self, path: &str) -> Result<bool> {
        let mut exists = false;
        // SAFETY: the file system handle is valid; the path is borrowed for the call.
        call(|err| unsafe {
            sys::duckdb_v2_file_system_path_exists(
                self.handle,
                path.as_ptr() as *const c_char,
                idx(path.len()),
                &mut exists,
                err,
            )
        })?;
        Ok(exists)
    }

    /// Whether the path lives on a remote file system.
    pub fn path_is_remote(&self, path: &str) -> Result<bool> {
        let mut remote = false;
        // SAFETY: as for `path_exists`.
        call(|err| unsafe {
            sys::duckdb_v2_file_system_path_is_remote(
                self.handle,
                path.as_ptr() as *const c_char,
                idx(path.len()),
                &mut remote,
                err,
            )
        })?;
        Ok(remote)
    }

    /// Expands `~` and the like in a path.
    pub fn path_expand(&self, path: &str) -> Result<String> {
        let mut out: Vec<String> = Vec::new();
        // SAFETY: as for `path_exists`; `collect_text` only touches the `Vec` passed as user data.
        call(|err| unsafe {
            sys::duckdb_v2_file_system_path_expand(
                self.handle,
                path.as_ptr() as *const c_char,
                idx(path.len()),
                Some(collect_text),
                &mut out as *mut Vec<String> as *mut c_void,
                err,
            )
        })?;
        Ok(out.pop().unwrap_or_default())
    }

    /// The paths matching a glob pattern.
    pub fn path_glob(&self, pattern: &str) -> Result<Vec<String>> {
        let mut out: Vec<String> = Vec::new();
        // SAFETY: as for `path_expand`.
        call(|err| unsafe {
            sys::duckdb_v2_file_system_path_glob(
                self.handle,
                pattern.as_ptr() as *const c_char,
                idx(pattern.len()),
                Some(collect_text),
                &mut out as *mut Vec<String> as *mut c_void,
                err,
            )
        })?;
        Ok(out)
    }

    /// Removes a file; returns whether there was one to remove.
    pub fn path_remove(&self, path: &str) -> Result<bool> {
        let mut removed = false;
        // SAFETY: as for `path_exists`.
        call(|err| unsafe {
            sys::duckdb_v2_file_system_path_remove(
                self.handle,
                path.as_ptr() as *const c_char,
                idx(path.len()),
                &mut removed,
                err,
            )
        })?;
        Ok(removed)
    }

    /// Moves (renames) a file.
    pub fn path_move(&self, source: &str, target: &str) -> Result<()> {
        // SAFETY: as for `path_exists`.
        call(|err| unsafe {
            sys::duckdb_v2_file_system_path_move(
                self.handle,
                source.as_ptr() as *const c_char,
                idx(source.len()),
                target.as_ptr() as *const c_char,
                idx(target.len()),
                err,
            )
        })
    }
}

owned_handle!(
    /// An open file.
    ///
    /// `File` is `Send + Sync`: it is assumed that the host supports concurrent `read_at`/`write_at` (positional,
    /// position-independent I/O) from several threads on a file opened with [`FileFlag::ParallelAccess`], which is how
    /// scans read one file from many threads. The sequential operations (`read`, `write`, `seek`, ...) take
    /// `&mut self` where they move the position.
    File,
    sys::duckdb_v2_file_handle,
    sys::duckdb_v2_file_destroy
);

// SAFETY: see the type documentation; positional I/O on a parallel-access file is thread-safe in the host.
unsafe impl Send for File {}
// SAFETY: see above.
unsafe impl Sync for File {}

impl File {
    /// Reads exactly `buf.len()` bytes at `offset` without moving the position; a short read is an error.
    pub fn read_at(&self, buf: &mut [u8], offset: u64) -> Result<()> {
        // SAFETY: the buffer is valid for `buf.len()` writes; the file handle is owned by `self`.
        call(|err| unsafe {
            sys::duckdb_v2_file_read_at(self.handle, buf.as_mut_ptr() as *mut c_void, idx(buf.len()), offset, err)
        })
    }

    /// Writes all of `buf` at `offset` without moving the position.
    pub fn write_at(&self, buf: &[u8], offset: u64) -> Result<()> {
        // SAFETY: the buffer is valid for `buf.len()` reads; the file handle is owned by `self`.
        call(|err| unsafe {
            sys::duckdb_v2_file_write_at(self.handle, buf.as_ptr() as *const c_void, idx(buf.len()), offset, err)
        })
    }

    /// Reads up to `buf.len()` bytes at the current position and returns how many were read (0 at the end).
    pub fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let mut read: sys::idx_t = 0;
        // SAFETY: as for `read_at`.
        call(|err| unsafe {
            sys::duckdb_v2_file_read(self.handle, buf.as_mut_ptr() as *mut c_void, idx(buf.len()), &mut read, err)
        })?;
        Ok(read as usize)
    }

    /// Writes up to `buf.len()` bytes at the current position and returns how many were written.
    pub fn write(&mut self, buf: &[u8]) -> Result<usize> {
        let mut written: sys::idx_t = 0;
        // SAFETY: as for `write_at`.
        call(|err| unsafe {
            sys::duckdb_v2_file_write(self.handle, buf.as_ptr() as *const c_void, idx(buf.len()), &mut written, err)
        })?;
        Ok(written as usize)
    }

    /// Writes all of `buf` at the current position.
    pub fn write_all(&mut self, mut buf: &[u8]) -> Result<()> {
        while !buf.is_empty() {
            let written = self.write(buf)?;
            if written == 0 {
                return Err(Error::io("the file accepted no more bytes"));
            }
            buf = &buf[written..];
        }
        Ok(())
    }

    /// The size of the file in bytes.
    pub fn size(&self) -> Result<u64> {
        let mut size: sys::idx_t = 0;
        // SAFETY: the file handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_file_size(self.handle, &mut size, err) })?;
        Ok(size)
    }

    /// The current position.
    pub fn tell(&self) -> Result<u64> {
        let mut position: sys::idx_t = 0;
        // SAFETY: the file handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_file_tell(self.handle, &mut position, err) })?;
        Ok(position)
    }

    /// Moves the position.
    pub fn seek(&mut self, position: u64) -> Result<()> {
        // SAFETY: the file handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_file_seek(self.handle, position, err) })
    }

    /// Forces buffered writes out.
    pub fn sync(&mut self) -> Result<()> {
        // SAFETY: the file handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_file_sync(self.handle, err) })
    }

    /// Closes the file; the handle is still released when dropped. Further I/O fails.
    pub fn close(&mut self) -> Result<()> {
        // SAFETY: the file handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_file_close(self.handle, err) })
    }
}

/// Reads a whole range of a file into a fresh buffer.
pub fn read_range(file: &File, offset: u64, len: usize) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    file.read_at(&mut buf, offset)?;
    Ok(buf)
}
