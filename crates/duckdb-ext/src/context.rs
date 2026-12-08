//! The borrowed handles DuckDB passes to callbacks: [`Context`] (a client context) and [`Factory`] (which builds types,
//! values and chunks).
//!
//! Both are `Copy` views of a raw handle that is only valid while the callback that received it runs; do not stash
//! them in state that outlives the call.
use crate::chunk::{ColumnDataCollection, OwnedDataChunk};
use crate::error::{call, idx, Error, Result};
use crate::file_system::FileSystem;
pub use crate::logical_type::TypeParam;
use crate::logical_type::{LogicalType, LogicalTypeId};
use crate::sys;
use crate::value::Value;

/// A client context: a connection seen from inside DuckDB, valid for the duration of the callback that received it.
#[derive(Clone, Copy, Debug)]
pub struct Context {
    handle: sys::duckdb_v2_context_handle,
}

impl Context {
    /// Wraps a borrowed context handle.
    pub fn from_raw(handle: sys::duckdb_v2_context_handle) -> Self {
        Context { handle }
    }

    /// The raw handle.
    pub fn raw(&self) -> sys::duckdb_v2_context_handle {
        self.handle
    }

    /// The factory of this context, which also applies the casts and settings of the client.
    pub fn try_factory(&self) -> Result<Factory> {
        let mut factory: sys::duckdb_v2_factory_handle = std::ptr::null_mut();
        // SAFETY: the context handle is valid for the callback.
        call(|err| unsafe { sys::duckdb_v2_context_get_factory(self.handle, &mut factory, err) })?;
        Ok(Factory { handle: factory })
    }

    /// The factory of this context.
    ///
    /// # Panics
    /// When the host cannot produce the factory of a live context, which does not happen; the panic is turned into
    /// an error by the surrounding [`guard`](crate::error::guard).
    pub fn factory(&self) -> Factory {
        self.try_factory().expect("a context always has a factory")
    }

    /// The file system of this context: paths resolve with the client's settings and secrets.
    pub fn file_system(&self) -> Result<FileSystem> {
        let mut fs: sys::duckdb_v2_file_system_handle = std::ptr::null_mut();
        // SAFETY: the context handle is valid for the callback.
        call(|err| unsafe { sys::duckdb_v2_context_get_file_system(self.handle, &mut fs, err) })?;
        Ok(FileSystem::from_raw(fs))
    }

    /// The effective value of a setting (`"TimeZone"`, ...) for this client, `None` when no such setting exists.
    pub fn get_setting(&self, name: &str) -> Result<Option<Value>> {
        let mut config: sys::duckdb_v2_config_handle = std::ptr::null_mut();
        // SAFETY: the context handle is valid for the callback; the config is borrowed from it.
        call(|err| unsafe { sys::duckdb_v2_context_get_config(self.handle, &mut config, err) })?;
        let mut value: sys::duckdb_v2_value_handle = std::ptr::null_mut();
        let mut scope: sys::DUCKDB_V2_SETTING_SCOPE = 0;
        // SAFETY: the config handle was just borrowed; the name is borrowed for the call.
        let result = call(|err| unsafe {
            sys::duckdb_v2_config_get_option_value(
                config,
                name.as_ptr() as *const _,
                idx(name.len()),
                &mut value,
                &mut scope,
                err,
            )
        });
        match result {
            // SAFETY: the value is owned by us.
            Ok(()) => Ok(Some(unsafe { Value::from_raw(value) })),
            // An unknown name is reported as invalid input
            Err(e) if e.is_invalid_input() => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Writes a message to DuckDB's log.
    pub fn log(&self, level: LogLevel, log_type: &str, message: &str) -> Result<()> {
        // SAFETY: the context handle is valid for the callback; the strings are borrowed for the call.
        call(|err| unsafe {
            sys::duckdb_v2_context_log(
                self.handle,
                level as sys::DUCKDB_V2_LOG_LEVEL,
                log_type.as_ptr() as *const _,
                idx(log_type.len()),
                message.as_ptr() as *const _,
                idx(message.len()),
                err,
            )
        })
    }
}

/// The severity of a log message.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Trace = sys::DUCKDB_V2_LOG_LEVEL_TRACE,
    Debug = sys::DUCKDB_V2_LOG_LEVEL_DEBUG,
    Info = sys::DUCKDB_V2_LOG_LEVEL_INFO,
    Warning = sys::DUCKDB_V2_LOG_LEVEL_WARNING,
    Error = sys::DUCKDB_V2_LOG_LEVEL_ERROR,
    Fatal = sys::DUCKDB_V2_LOG_LEVEL_FATAL,
}

/// Builds types, values and chunks; borrowed from an instance, connection or context.
#[derive(Clone, Copy, Debug)]
pub struct Factory {
    pub(crate) handle: sys::duckdb_v2_factory_handle,
}

macro_rules! primitive_types {
    ($($(#[$doc:meta])* $name:ident = $id:ident;)*) => {
        $(
            $(#[$doc])*
            pub fn $name(&self) -> Result<LogicalType> {
                self.create_type(LogicalTypeId::$id)
            }
        )*
    };
}

impl Factory {
    /// Wraps a borrowed factory handle.
    pub fn from_raw(handle: sys::duckdb_v2_factory_handle) -> Self {
        Factory { handle }
    }

    /// The raw handle.
    pub fn raw(&self) -> sys::duckdb_v2_factory_handle {
        self.handle
    }

    /// A parameterless type: BOOLEAN, the integers, FLOAT, DOUBLE, DATE, the TIME and TIMESTAMP variants, INTERVAL,
    /// VARCHAR, BLOB, BIT, BIGNUM, UUID, or ANY.
    pub fn create_type(&self, id: LogicalTypeId) -> Result<LogicalType> {
        self.create_type_with_params(id, &[])
    }

    /// A type from its id and parameters: `decimal(width, scale)`, `list(T)`, `array(T, size)`, `map(K, V)`,
    /// `struct(fields)`, `union(members)`, `enum(entries)`; see [`TypeParam`] for how each travels.
    pub fn create_type_with_params(&self, id: LogicalTypeId, params: &[TypeParam]) -> Result<LogicalType> {
        let names: Vec<*const std::os::raw::c_char> = params.iter().map(|p| p.name.as_ptr() as *const _).collect();
        let lengths: Vec<sys::idx_t> = params.iter().map(|p| idx(p.name.len())).collect();
        let values: Vec<sys::duckdb_v2_value_handle> = params.iter().map(|p| p.value.raw()).collect();
        let mut out: sys::duckdb_v2_logical_type_handle = std::ptr::null_mut();
        let (names_ptr, lengths_ptr, values_ptr) = if params.is_empty() {
            (std::ptr::null_mut(), std::ptr::null(), std::ptr::null())
        } else {
            (names.as_ptr() as *mut *const std::os::raw::c_char, lengths.as_ptr(), values.as_ptr())
        };
        // SAFETY: the arrays describe `params`, which outlives the call; names and values are copied by the host.
        call(|err| unsafe {
            sys::duckdb_v2_factory_create_type_from_id(
                self.handle,
                id.to_raw(),
                names_ptr,
                lengths_ptr,
                values_ptr,
                idx(params.len()),
                &mut out,
                err,
            )
        })?;
        // SAFETY: `out` is an owned handle we just received.
        Ok(unsafe { LogicalType::from_raw(out) })
    }

    /// Parses a type from SQL text (`"DECIMAL(10,2)"`, `"STRUCT(a INTEGER)"`, ...).
    pub fn parse_type(&self, text: &str) -> Result<LogicalType> {
        let mut out: sys::duckdb_v2_logical_type_handle = std::ptr::null_mut();
        // SAFETY: the text is borrowed for the call.
        call(|err| unsafe {
            sys::duckdb_v2_factory_create_type_from_text(
                self.handle,
                text.as_ptr() as *const _,
                idx(text.len()),
                &mut out,
                err,
            )
        })?;
        // SAFETY: `out` is an owned handle we just received.
        Ok(unsafe { LogicalType::from_raw(out) })
    }

    primitive_types! {
        /// BOOLEAN.
        boolean = Boolean;
        /// TINYINT.
        tinyint = TinyInt;
        /// SMALLINT.
        smallint = SmallInt;
        /// INTEGER.
        integer = Integer;
        /// BIGINT.
        bigint = BigInt;
        /// UTINYINT.
        utinyint = UTinyInt;
        /// USMALLINT.
        usmallint = USmallInt;
        /// UINTEGER.
        uinteger = UInteger;
        /// UBIGINT.
        ubigint = UBigInt;
        /// HUGEINT.
        hugeint = HugeInt;
        /// UHUGEINT.
        uhugeint = UHugeInt;
        /// FLOAT.
        float = Float;
        /// DOUBLE.
        double = Double;
        /// VARCHAR.
        varchar = Varchar;
        /// BLOB.
        blob = Blob;
        /// DATE.
        date = Date;
        /// TIME.
        time = Time;
        /// TIMESTAMP.
        timestamp = Timestamp;
        /// TIMESTAMP WITH TIME ZONE.
        timestamp_tz = TimestampTz;
        /// INTERVAL.
        interval = Interval;
        /// UUID.
        uuid = Uuid;
        /// The signature wildcard ANY.
        any = Any;
    }

    /// DECIMAL(width, scale).
    pub fn decimal(&self, width: u8, scale: u8) -> Result<LogicalType> {
        self.parse_type(&format!("DECIMAL({width},{scale})"))
    }

    /// LIST(child).
    pub fn list(&self, child: &LogicalType) -> Result<LogicalType> {
        let params = [TypeParam::positional(Value::type_value(*self, child)?)];
        self.create_type_with_params(LogicalTypeId::List, &params)
    }

    /// ARRAY(child, size).
    pub fn array(&self, child: &LogicalType, size: usize) -> Result<LogicalType> {
        let size = i64::try_from(size).map_err(Error::from)?;
        let params = [
            TypeParam::positional(Value::type_value(*self, child)?),
            TypeParam::positional(Value::bigint(*self, size)?),
        ];
        self.create_type_with_params(LogicalTypeId::Array, &params)
    }

    /// MAP(key, value).
    pub fn map(&self, key: &LogicalType, value: &LogicalType) -> Result<LogicalType> {
        let params = [
            TypeParam::positional(Value::type_value(*self, key)?),
            TypeParam::positional(Value::type_value(*self, value)?),
        ];
        self.create_type_with_params(LogicalTypeId::Map, &params)
    }

    fn named_type(&self, id: LogicalTypeId, fields: &[(String, LogicalType)]) -> Result<LogicalType> {
        let params = fields
            .iter()
            .map(|(name, ty)| Ok(TypeParam::named(name.clone(), Value::type_value(*self, ty)?)))
            .collect::<Result<Vec<_>>>()?;
        self.create_type_with_params(id, &params)
    }

    /// STRUCT with the given named fields.
    pub fn struct_(&self, fields: &[(String, LogicalType)]) -> Result<LogicalType> {
        self.named_type(LogicalTypeId::Struct, fields)
    }

    /// UNION with the given named members.
    pub fn union_(&self, members: &[(String, LogicalType)]) -> Result<LogicalType> {
        self.named_type(LogicalTypeId::Union, members)
    }

    /// ENUM with the given dictionary.
    pub fn enum_(&self, entries: &[String]) -> Result<LogicalType> {
        let params = entries
            .iter()
            .map(|entry| Ok(TypeParam::positional(Value::varchar(*self, entry)?)))
            .collect::<Result<Vec<_>>>()?;
        self.create_type_with_params(LogicalTypeId::Enum, &params)
    }

    /// An empty data chunk with one vector per type.
    pub fn create_data_chunk(&self, types: &[LogicalType]) -> Result<OwnedDataChunk> {
        OwnedDataChunk::create(*self, types)
    }

    /// An empty column data collection (a spillable buffer of chunks) with the given column types.
    pub fn create_column_data_collection(&self, types: &[LogicalType]) -> Result<ColumnDataCollection> {
        ColumnDataCollection::create(*self, types)
    }
}
