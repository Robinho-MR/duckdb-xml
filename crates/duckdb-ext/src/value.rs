//! DuckDB values: single, typed, possibly nested cells, owned by the host.
//!
//! Constructors take the [`Factory`] of the running context (or instance) first. Getters are exact: `as_i64` reads a
//! BIGINT value and fails on any other type, mirroring the C API; use [`Value::cast`] to convert first.
use std::fmt;

use crate::context::Factory;
use crate::error::{bytes_from_raw, call, idx, owned_handle, render_text, Error, Result};
use crate::logical_type::LogicalType;
use crate::sys;
use crate::vector::{Hugeint, Interval, UHugeint};

owned_handle!(
    /// An owned DuckDB value.
    Value,
    sys::duckdb_v2_value_handle,
    sys::duckdb_v2_value_destroy
);

// SAFETY: a value is immutable once created; the host only reads it through the handle.
unsafe impl Send for Value {}
// SAFETY: see above.
unsafe impl Sync for Value {}

/// Creates a value through one of the `duckdb_v2_value_create_*` functions.
fn make(
    f: impl FnOnce(*mut sys::duckdb_v2_value_handle, *mut sys::duckdb_v2_error_info_handle) -> sys::DUCKDB_V2_ERROR,
) -> Result<Value> {
    let mut handle: sys::duckdb_v2_value_handle = std::ptr::null_mut();
    call(|err| f(&mut handle, err))?;
    // SAFETY: the handle was just created and is owned by us.
    Ok(unsafe { Value::from_raw(handle) })
}

macro_rules! scalar_constructors {
    ($($(#[$doc:meta])* $name:ident($ty:ty) = $create:ident;)*) => {
        $(
            $(#[$doc])*
            pub fn $name(factory: Factory, value: $ty) -> Result<Value> {
                // SAFETY: the factory handle is valid for the duration of the callback it came from.
                make(|out, err| unsafe { sys::$create(factory.raw(), value, out, err) })
            }
        )*
    };
}

macro_rules! scalar_getters {
    ($($(#[$doc:meta])* $name:ident -> $ty:ty = $get:ident;)*) => {
        $(
            $(#[$doc])*
            pub fn $name(&self) -> Result<$ty> {
                let mut out = <$ty>::default();
                // SAFETY: the value handle is owned by `self`.
                call(|err| unsafe { sys::$get(self.handle, &mut out, err) })?;
                Ok(out)
            }
        )*
    };
}

impl Value {
    //===------------------------------------------------------------------===//
    // Constructors
    //===------------------------------------------------------------------===//
    scalar_constructors! {
        /// A BOOLEAN.
        boolean(bool) = duckdb_v2_value_create_bool;
        /// A TINYINT.
        tinyint(i8) = duckdb_v2_value_create_tinyint;
        /// A SMALLINT.
        smallint(i16) = duckdb_v2_value_create_smallint;
        /// An INTEGER.
        integer(i32) = duckdb_v2_value_create_int;
        /// A BIGINT.
        bigint(i64) = duckdb_v2_value_create_bigint;
        /// A UTINYINT.
        utinyint(u8) = duckdb_v2_value_create_utinyint;
        /// A USMALLINT.
        usmallint(u16) = duckdb_v2_value_create_usmallint;
        /// A UINTEGER.
        uinteger(u32) = duckdb_v2_value_create_uint;
        /// A UBIGINT.
        ubigint(u64) = duckdb_v2_value_create_ubigint;
        /// A FLOAT.
        float(f32) = duckdb_v2_value_create_float;
        /// A DOUBLE.
        double(f64) = duckdb_v2_value_create_double;
        /// A DATE, in days since 1970-01-01.
        date(i32) = duckdb_v2_value_create_date;
        /// A TIME, in microseconds since midnight.
        time(i64) = duckdb_v2_value_create_time;
        /// A TIME_NS, in nanoseconds since midnight.
        time_ns(i64) = duckdb_v2_value_create_time_ns;
        /// A TIME_TZ, in its bit-packed storage form.
        time_tz(u64) = duckdb_v2_value_create_time_tz;
        /// A TIMESTAMP, in microseconds since the epoch.
        timestamp(i64) = duckdb_v2_value_create_timestamp;
        /// A TIMESTAMP_S, in seconds since the epoch.
        timestamp_sec(i64) = duckdb_v2_value_create_timestamp_sec;
        /// A TIMESTAMP_MS, in milliseconds since the epoch.
        timestamp_ms(i64) = duckdb_v2_value_create_timestamp_ms;
        /// A TIMESTAMP_NS, in nanoseconds since the epoch.
        timestamp_ns(i64) = duckdb_v2_value_create_timestamp_ns;
        /// A TIMESTAMPTZ, in microseconds since the epoch.
        timestamp_tz(i64) = duckdb_v2_value_create_timestamp_tz;
        /// A TIMESTAMPTZ_NS, in nanoseconds since the epoch.
        timestamp_tz_ns(i64) = duckdb_v2_value_create_timestamp_tz_ns;
    }

    /// A NULL of the given type.
    pub fn null(factory: Factory, ty: &LogicalType) -> Result<Value> {
        // SAFETY: both handles are valid for the call.
        make(|out, err| unsafe { sys::duckdb_v2_value_create_null(factory.raw(), ty.raw(), out, err) })
    }

    /// A TYPE value holding `ty`, how child types travel as type parameters.
    pub fn type_value(factory: Factory, ty: &LogicalType) -> Result<Value> {
        // SAFETY: both handles are valid for the call.
        make(|out, err| unsafe { sys::duckdb_v2_value_create_type(factory.raw(), ty.raw(), out, err) })
    }

    /// A HUGEINT.
    pub fn hugeint(factory: Factory, value: i128) -> Result<Value> {
        let raw = Hugeint::from(value).to_sys();
        // SAFETY: `raw` outlives the call.
        make(|out, err| unsafe { sys::duckdb_v2_value_create_hugeint(factory.raw(), &raw, out, err) })
    }

    /// A UHUGEINT.
    pub fn uhugeint(factory: Factory, value: u128) -> Result<Value> {
        let raw = UHugeint::from(value).to_sys();
        // SAFETY: `raw` outlives the call.
        make(|out, err| unsafe { sys::duckdb_v2_value_create_uhugeint(factory.raw(), &raw, out, err) })
    }

    /// A UUID from its internal 128-bit storage form (the high bit is flipped relative to the canonical byte order).
    /// Cast a VARCHAR to build one from text.
    pub fn uuid(factory: Factory, storage: i128) -> Result<Value> {
        let raw = Hugeint::from(storage).to_sys();
        // SAFETY: `raw` outlives the call.
        make(|out, err| unsafe { sys::duckdb_v2_value_create_uuid(factory.raw(), &raw, out, err) })
    }

    /// A DECIMAL: `unscaled` is the value multiplied by 10^scale.
    pub fn decimal(factory: Factory, width: u8, scale: u8, unscaled: i128) -> Result<Value> {
        let raw = Hugeint::from(unscaled).to_sys();
        // SAFETY: `raw` outlives the call.
        make(|out, err| unsafe {
            sys::duckdb_v2_value_create_decimal(factory.raw(), &raw, u32::from(width), u32::from(scale), out, err)
        })
    }

    /// An INTERVAL.
    pub fn interval(factory: Factory, value: Interval) -> Result<Value> {
        let raw = sys::duckdb_v2_interval_t { months: value.months, days: value.days, micros: value.micros };
        // SAFETY: `raw` outlives the call.
        make(|out, err| unsafe { sys::duckdb_v2_value_create_interval(factory.raw(), &raw, out, err) })
    }

    /// A VARCHAR.
    pub fn varchar(factory: Factory, text: &str) -> Result<Value> {
        // SAFETY: the pointer/length describe `text`, which is borrowed and copied.
        make(|out, err| unsafe {
            sys::duckdb_v2_value_create_varchar(factory.raw(), text.as_ptr() as *const _, idx(text.len()), out, err)
        })
    }

    /// A BLOB.
    pub fn blob(factory: Factory, bytes: &[u8]) -> Result<Value> {
        // SAFETY: the pointer/length describe `bytes`, which is borrowed and copied.
        make(|out, err| unsafe {
            sys::duckdb_v2_value_create_blob(factory.raw(), bytes.as_ptr() as *const _, idx(bytes.len()), out, err)
        })
    }

    fn handles(values: &[Value]) -> Vec<sys::duckdb_v2_value_handle> {
        values.iter().map(Value::raw).collect()
    }

    /// A LIST of `child_type` elements.
    pub fn list(factory: Factory, child_type: &LogicalType, values: &[Value]) -> Result<Value> {
        let handles = Self::handles(values);
        // SAFETY: the handles stay alive through `values` for the call; they are borrowed and copied.
        make(|out, err| unsafe {
            sys::duckdb_v2_value_create_list(
                factory.raw(),
                child_type.raw(),
                handles.as_ptr(),
                idx(handles.len()),
                out,
                err,
            )
        })
    }

    /// An ARRAY of `child_type` elements; its size is the number of values.
    pub fn array(factory: Factory, child_type: &LogicalType, values: &[Value]) -> Result<Value> {
        let handles = Self::handles(values);
        // SAFETY: as for `list`.
        make(|out, err| unsafe {
            sys::duckdb_v2_value_create_array(
                factory.raw(),
                child_type.raw(),
                handles.as_ptr(),
                idx(handles.len()),
                out,
                err,
            )
        })
    }

    /// A STRUCT with the given named fields.
    pub fn struct_(factory: Factory, fields: &[(String, Value)]) -> Result<Value> {
        let mut names: Vec<*const std::os::raw::c_char> = fields.iter().map(|(n, _)| n.as_ptr() as *const _).collect();
        let lengths: Vec<sys::idx_t> = fields.iter().map(|(n, _)| idx(n.len())).collect();
        let handles: Vec<_> = fields.iter().map(|(_, v)| v.raw()).collect();
        // SAFETY: names/lengths/handles describe `fields`, which outlives the call; all are copied.
        make(|out, err| unsafe {
            sys::duckdb_v2_value_create_struct(
                factory.raw(),
                names.as_mut_ptr(),
                lengths.as_ptr(),
                handles.as_ptr(),
                idx(handles.len()),
                out,
                err,
            )
        })
    }

    /// An unnamed STRUCT (a TUPLE).
    pub fn tuple(factory: Factory, fields: &[Value]) -> Result<Value> {
        let handles = Self::handles(fields);
        // SAFETY: as for `list`.
        make(|out, err| unsafe {
            sys::duckdb_v2_value_create_tuple(factory.raw(), handles.as_ptr(), idx(handles.len()), out, err)
        })
    }

    /// A MAP from parallel key and value slices. The key and value types are resolved from the entries when `None`.
    pub fn map(
        factory: Factory,
        key_type: Option<&LogicalType>,
        value_type: Option<&LogicalType>,
        keys: &[Value],
        values: &[Value],
    ) -> Result<Value> {
        if keys.len() != values.len() {
            return Err(Error::invalid_input("a MAP needs as many values as keys"));
        }
        let key_handles = Self::handles(keys);
        let value_handles = Self::handles(values);
        let key_type = key_type.map_or(std::ptr::null_mut(), LogicalType::raw);
        let value_type = value_type.map_or(std::ptr::null_mut(), LogicalType::raw);
        // SAFETY: as for `list`; the optional types are null or valid handles.
        make(|out, err| unsafe {
            sys::duckdb_v2_value_create_map(
                factory.raw(),
                key_type,
                value_type,
                key_handles.as_ptr(),
                value_handles.as_ptr(),
                idx(key_handles.len()),
                out,
                err,
            )
        })
    }

    /// Converts the value to another type with SQL cast semantics.
    pub fn cast(&self, factory: Factory, target: &LogicalType) -> Result<Value> {
        // SAFETY: all handles are valid for the call.
        make(|out, err| unsafe { sys::duckdb_v2_value_cast(factory.raw(), self.handle, target.raw(), out, err) })
    }

    /// The value a VARIANT holds, with the type it was stored with (a LIST of VARIANT for mixed elements).
    pub fn variant_to_value(&self) -> Result<Value> {
        // SAFETY: the value handle is owned by `self`.
        make(|out, err| unsafe { sys::duckdb_v2_value_variant_to_value(self.handle, out, err) })
    }

    //===------------------------------------------------------------------===//
    // Inspection
    //===------------------------------------------------------------------===//

    /// The logical type of the value.
    pub fn type_(&self) -> Result<LogicalType> {
        let mut ty: sys::duckdb_v2_logical_type_handle = std::ptr::null_mut();
        // SAFETY: the value handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_value_get_logical_type(self.handle, &mut ty, err) })?;
        // SAFETY: the type handle is owned and was just created.
        Ok(unsafe { LogicalType::from_raw(ty) })
    }

    /// Whether the value is NULL.
    pub fn is_null(&self) -> bool {
        let mut null = false;
        // SAFETY: the value handle is owned by `self`.
        let result = call(|err| unsafe { sys::duckdb_v2_value_is_null(self.handle, &mut null, err) });
        result.is_ok() && null
    }

    /// The value rendered as text.
    pub fn to_text(&self) -> Result<String> {
        // SAFETY: the value handle is owned by `self`.
        render_text(|out, capacity, length, err| unsafe {
            sys::duckdb_v2_value_to_string(self.handle, out, capacity, length, err)
        })
    }

    /// The number of children of a nested value (see the C API for what each kind counts).
    pub fn child_count(&self) -> Result<usize> {
        let mut count: sys::idx_t = 0;
        // SAFETY: the value handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_value_get_child_count(self.handle, &mut count, err) })?;
        Ok(count as usize)
    }

    /// A child of a nested value, copied out.
    pub fn child(&self, index: usize) -> Result<Value> {
        // SAFETY: the value handle is owned by `self`.
        make(|out, err| unsafe { sys::duckdb_v2_value_get_child(self.handle, idx(index), out, err) })
    }

    /// All children of a nested value.
    pub fn children(&self) -> Result<Vec<Value>> {
        (0..self.child_count()?).map(|i| self.child(i)).collect()
    }

    scalar_getters! {
        /// Reads a BOOLEAN.
        as_bool -> bool = duckdb_v2_value_get_bool;
        /// Reads a TINYINT.
        as_i8 -> i8 = duckdb_v2_value_get_tinyint;
        /// Reads a SMALLINT.
        as_i16 -> i16 = duckdb_v2_value_get_smallint;
        /// Reads an INTEGER.
        as_i32 -> i32 = duckdb_v2_value_get_int;
        /// Reads a BIGINT.
        as_i64 -> i64 = duckdb_v2_value_get_bigint;
        /// Reads a UTINYINT.
        as_u8 -> u8 = duckdb_v2_value_get_utinyint;
        /// Reads a USMALLINT.
        as_u16 -> u16 = duckdb_v2_value_get_usmallint;
        /// Reads a UINTEGER.
        as_u32 -> u32 = duckdb_v2_value_get_uint;
        /// Reads a UBIGINT.
        as_u64 -> u64 = duckdb_v2_value_get_ubigint;
        /// Reads a FLOAT.
        as_f32 -> f32 = duckdb_v2_value_get_float;
        /// Reads a DOUBLE.
        as_f64 -> f64 = duckdb_v2_value_get_double;
        /// Reads a DATE as days since 1970-01-01.
        as_date -> i32 = duckdb_v2_value_get_date;
        /// Reads a TIME as microseconds since midnight.
        as_time -> i64 = duckdb_v2_value_get_time;
        /// Reads a TIME_NS as nanoseconds since midnight.
        as_time_ns -> i64 = duckdb_v2_value_get_time_ns;
        /// Reads a TIME_TZ in its bit-packed storage form.
        as_time_tz -> u64 = duckdb_v2_value_get_time_tz;
        /// Reads a TIMESTAMP as microseconds since the epoch.
        as_timestamp -> i64 = duckdb_v2_value_get_timestamp;
        /// Reads a TIMESTAMP_S as seconds since the epoch.
        as_timestamp_sec -> i64 = duckdb_v2_value_get_timestamp_sec;
        /// Reads a TIMESTAMP_MS as milliseconds since the epoch.
        as_timestamp_ms -> i64 = duckdb_v2_value_get_timestamp_ms;
        /// Reads a TIMESTAMP_NS as nanoseconds since the epoch.
        as_timestamp_ns -> i64 = duckdb_v2_value_get_timestamp_ns;
        /// Reads a TIMESTAMPTZ as microseconds since the epoch.
        as_timestamp_tz -> i64 = duckdb_v2_value_get_timestamp_tz;
        /// Reads a TIMESTAMPTZ_NS as nanoseconds since the epoch.
        as_timestamp_tz_ns -> i64 = duckdb_v2_value_get_timestamp_tz_ns;
    }

    /// Reads a HUGEINT.
    pub fn as_i128(&self) -> Result<i128> {
        let mut out = Hugeint::default().to_sys();
        // SAFETY: the value handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_value_get_hugeint(self.handle, &mut out, err) })?;
        Ok(Hugeint { lower: out.lower, upper: out.upper }.into())
    }

    /// Reads a UHUGEINT.
    pub fn as_u128(&self) -> Result<u128> {
        let mut out = UHugeint::default().to_sys();
        // SAFETY: the value handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_value_get_uhugeint(self.handle, &mut out, err) })?;
        Ok(UHugeint { lower: out.lower, upper: out.upper }.into())
    }

    /// Reads a UUID in its internal storage form (see [`Value::uuid`]).
    pub fn as_uuid(&self) -> Result<i128> {
        let mut out = Hugeint::default().to_sys();
        // SAFETY: the value handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_value_get_uuid(self.handle, &mut out, err) })?;
        Ok(Hugeint { lower: out.lower, upper: out.upper }.into())
    }

    /// Reads a DECIMAL as `(unscaled, width, scale)`.
    pub fn as_decimal(&self) -> Result<(i128, u8, u8)> {
        let mut out = Hugeint::default().to_sys();
        let (mut width, mut scale) = (0u32, 0u32);
        // SAFETY: the value handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_value_get_decimal(self.handle, &mut out, &mut width, &mut scale, err) })?;
        Ok((Hugeint { lower: out.lower, upper: out.upper }.into(), width as u8, scale as u8))
    }

    /// Reads an INTERVAL.
    pub fn as_interval(&self) -> Result<Interval> {
        let mut out = sys::duckdb_v2_interval_t { months: 0, days: 0, micros: 0 };
        // SAFETY: the value handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_value_get_interval(self.handle, &mut out, err) })?;
        Ok(Interval { months: out.months, days: out.days, micros: out.micros })
    }

    /// Reads a VARCHAR, borrowed from the value.
    pub fn as_varchar(&self) -> Result<&str> {
        let bytes = self.varchar_bytes()?;
        std::str::from_utf8(bytes).map_err(Error::from)
    }

    fn varchar_bytes(&self) -> Result<&[u8]> {
        let mut data: *const std::os::raw::c_char = std::ptr::null();
        let mut len: sys::idx_t = 0;
        // SAFETY: the value handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_value_get_varchar(self.handle, &mut data, &mut len, err) })?;
        // SAFETY: the view is valid until the value is destroyed, which the borrow of `self` prevents.
        Ok(unsafe { bytes_from_raw(data, len) })
    }

    /// Reads a VARCHAR into an owned string.
    pub fn as_string(&self) -> Result<String> {
        self.as_varchar().map(str::to_owned)
    }

    /// Reads a BLOB, borrowed from the value.
    pub fn as_blob(&self) -> Result<&[u8]> {
        let mut data: *const std::os::raw::c_char = std::ptr::null();
        let mut len: sys::idx_t = 0;
        // SAFETY: the value handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_value_get_blob(self.handle, &mut data, &mut len, err) })?;
        // SAFETY: the view is valid until the value is destroyed, which the borrow of `self` prevents.
        Ok(unsafe { bytes_from_raw(data, len) })
    }

    /// Reads a TYPE value.
    pub fn as_type(&self) -> Result<LogicalType> {
        let mut ty: sys::duckdb_v2_logical_type_handle = std::ptr::null_mut();
        // SAFETY: the value handle is owned by `self`.
        call(|err| unsafe { sys::duckdb_v2_value_get_type(self.handle, &mut ty, err) })?;
        // SAFETY: the type handle is owned and was just created.
        Ok(unsafe { LogicalType::from_raw(ty) })
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.to_text() {
            Ok(text) => write!(f, "Value({text})"),
            Err(_) => f.write_str("Value(?)"),
        }
    }
}
