//! DuckDB logical types.
//!
//! A [`LogicalType`] is an owned handle; types are immutable, so it is `Send + Sync` and may be shared freely. Types
//! are built through a [`Factory`](crate::context::Factory) and inspected through their *parameters*: the C API
//! describes a parameterized type by the values that reconstruct it (a `LIST`'s element type, a `DECIMAL`'s width and
//! scale, a `STRUCT`'s named fields, ...), and the accessors here unpack those.
use std::convert::TryFrom;
use std::fmt;

use crate::context::Factory;
use crate::error::{bytes_from_raw, call, idx, owned_handle, render_text, Error, Result};
use crate::sys;
use crate::value::Value;

macro_rules! logical_type_ids {
    ($($(#[$doc:meta])* $name:ident = $raw:ident,)*) => {
        /// The kind of a logical type: `DUCKDB_V2_LOGICAL_TYPE_ID_*`.
        #[repr(u32)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum LogicalTypeId {
            $($(#[$doc])* $name = sys::$raw,)*
        }

        impl TryFrom<u32> for LogicalTypeId {
            type Error = Error;

            fn try_from(raw: u32) -> Result<Self> {
                $(if raw == sys::$raw {
                    return Ok(LogicalTypeId::$name);
                })*
                Err(Error::invalid_input(format!("unknown logical type id {raw}")))
            }
        }
    };
}

logical_type_ids! {
    /// Not a type.
    Invalid = DUCKDB_V2_LOGICAL_TYPE_ID_INVALID,
    /// The type of a bare `NULL` literal.
    SqlNull = DUCKDB_V2_LOGICAL_TYPE_ID_SQLNULL,
    /// A type that is resolved at bind time.
    Unknown = DUCKDB_V2_LOGICAL_TYPE_ID_UNKNOWN,
    /// A function-signature wildcard.
    Any = DUCKDB_V2_LOGICAL_TYPE_ID_ANY,
    /// The type of TYPE values.
    Type = DUCKDB_V2_LOGICAL_TYPE_ID_TYPE,
    Boolean = DUCKDB_V2_LOGICAL_TYPE_ID_BOOLEAN,
    TinyInt = DUCKDB_V2_LOGICAL_TYPE_ID_TINYINT,
    SmallInt = DUCKDB_V2_LOGICAL_TYPE_ID_SMALLINT,
    Integer = DUCKDB_V2_LOGICAL_TYPE_ID_INTEGER,
    BigInt = DUCKDB_V2_LOGICAL_TYPE_ID_BIGINT,
    Date = DUCKDB_V2_LOGICAL_TYPE_ID_DATE,
    Time = DUCKDB_V2_LOGICAL_TYPE_ID_TIME,
    TimestampSec = DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_SEC,
    TimestampMs = DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_MS,
    Timestamp = DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP,
    TimestampNs = DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_NS,
    Decimal = DUCKDB_V2_LOGICAL_TYPE_ID_DECIMAL,
    Float = DUCKDB_V2_LOGICAL_TYPE_ID_FLOAT,
    Double = DUCKDB_V2_LOGICAL_TYPE_ID_DOUBLE,
    Varchar = DUCKDB_V2_LOGICAL_TYPE_ID_VARCHAR,
    Blob = DUCKDB_V2_LOGICAL_TYPE_ID_BLOB,
    Interval = DUCKDB_V2_LOGICAL_TYPE_ID_INTERVAL,
    UTinyInt = DUCKDB_V2_LOGICAL_TYPE_ID_UTINYINT,
    USmallInt = DUCKDB_V2_LOGICAL_TYPE_ID_USMALLINT,
    UInteger = DUCKDB_V2_LOGICAL_TYPE_ID_UINTEGER,
    UBigInt = DUCKDB_V2_LOGICAL_TYPE_ID_UBIGINT,
    TimestampTz = DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_TZ,
    TimestampTzNs = DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_TZ_NS,
    TimeTz = DUCKDB_V2_LOGICAL_TYPE_ID_TIME_TZ,
    TimeNs = DUCKDB_V2_LOGICAL_TYPE_ID_TIME_NS,
    Bit = DUCKDB_V2_LOGICAL_TYPE_ID_BIT,
    BigNum = DUCKDB_V2_LOGICAL_TYPE_ID_BIGNUM,
    UHugeInt = DUCKDB_V2_LOGICAL_TYPE_ID_UHUGEINT,
    HugeInt = DUCKDB_V2_LOGICAL_TYPE_ID_HUGEINT,
    Uuid = DUCKDB_V2_LOGICAL_TYPE_ID_UUID,
    Geometry = DUCKDB_V2_LOGICAL_TYPE_ID_GEOMETRY,
    Struct = DUCKDB_V2_LOGICAL_TYPE_ID_STRUCT,
    List = DUCKDB_V2_LOGICAL_TYPE_ID_LIST,
    Map = DUCKDB_V2_LOGICAL_TYPE_ID_MAP,
    Enum = DUCKDB_V2_LOGICAL_TYPE_ID_ENUM,
    Union = DUCKDB_V2_LOGICAL_TYPE_ID_UNION,
    Array = DUCKDB_V2_LOGICAL_TYPE_ID_ARRAY,
    Variant = DUCKDB_V2_LOGICAL_TYPE_ID_VARIANT,
    /// An unnamed struct.
    Tuple = DUCKDB_V2_LOGICAL_TYPE_ID_TUPLE,
}

impl LogicalTypeId {
    /// The raw `DUCKDB_V2_LOGICAL_TYPE_ID_*` value.
    pub fn to_raw(self) -> sys::DUCKDB_V2_LOGICAL_TYPE_ID {
        self as u32
    }

    /// Whether values of this kind store their data in child vectors (STRUCT, TUPLE, LIST, MAP, ARRAY, UNION).
    pub fn is_nested(self) -> bool {
        matches!(
            self,
            LogicalTypeId::Struct
                | LogicalTypeId::Tuple
                | LogicalTypeId::List
                | LogicalTypeId::Map
                | LogicalTypeId::Array
                | LogicalTypeId::Union
        )
    }
}

/// How the elements of a vector of some type are laid out in memory: the Rust type of `Vector::data`'s elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PhysicalType {
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    /// 16 bytes, `hugeint_t`.
    Hugeint,
    /// 16 bytes, `uhugeint_t`.
    UHugeint,
    /// 16 bytes, `interval_t`.
    Interval,
    /// 16 bytes, `string_t`: VARCHAR, BLOB, BIT, BIGNUM.
    String,
    /// 16 bytes, `list_entry_t`: LIST and MAP.
    List,
    /// No data of its own: the elements live in the children (STRUCT, ARRAY, UNION) or the type has no committed
    /// layout (VARIANT, ...).
    None,
}

impl PhysicalType {
    /// The size in bytes of one element, 0 when there is no data.
    pub fn size(self) -> usize {
        match self {
            PhysicalType::Bool | PhysicalType::I8 | PhysicalType::U8 => 1,
            PhysicalType::I16 | PhysicalType::U16 => 2,
            PhysicalType::I32 | PhysicalType::U32 | PhysicalType::F32 => 4,
            PhysicalType::I64 | PhysicalType::U64 | PhysicalType::F64 => 8,
            PhysicalType::Hugeint
            | PhysicalType::UHugeint
            | PhysicalType::Interval
            | PhysicalType::String
            | PhysicalType::List => 16,
            PhysicalType::None => 0,
        }
    }

    /// The layout of a non-parameterized type id. DECIMAL and ENUM depend on their parameters and give `None` here;
    /// use [`LogicalType::physical_type`].
    pub fn of_id(id: LogicalTypeId) -> PhysicalType {
        use LogicalTypeId as Id;
        match id {
            Id::Boolean => PhysicalType::Bool,
            Id::TinyInt => PhysicalType::I8,
            Id::SmallInt => PhysicalType::I16,
            Id::Integer | Id::Date => PhysicalType::I32,
            Id::BigInt
            | Id::Time
            | Id::TimeNs
            | Id::Timestamp
            | Id::TimestampSec
            | Id::TimestampMs
            | Id::TimestampNs
            | Id::TimestampTz
            | Id::TimestampTzNs => PhysicalType::I64,
            Id::UTinyInt => PhysicalType::U8,
            Id::USmallInt => PhysicalType::U16,
            Id::UInteger => PhysicalType::U32,
            Id::UBigInt | Id::TimeTz => PhysicalType::U64,
            Id::Float => PhysicalType::F32,
            Id::Double => PhysicalType::F64,
            Id::HugeInt | Id::Uuid => PhysicalType::Hugeint,
            Id::UHugeInt => PhysicalType::UHugeint,
            Id::Interval => PhysicalType::Interval,
            Id::Varchar | Id::Blob | Id::Bit | Id::BigNum | Id::Geometry => PhysicalType::String,
            Id::List | Id::Map => PhysicalType::List,
            _ => PhysicalType::None,
        }
    }

    /// The storage tier of a DECIMAL of the given width (boundaries inclusive).
    pub fn of_decimal_width(width: u8) -> PhysicalType {
        match width {
            0..=4 => PhysicalType::I16,
            5..=9 => PhysicalType::I32,
            10..=18 => PhysicalType::I64,
            _ => PhysicalType::Hugeint,
        }
    }

    /// The storage tier of an ENUM with the given number of dictionary entries.
    pub fn of_enum_size(entries: usize) -> PhysicalType {
        if entries <= 255 {
            PhysicalType::U8
        } else if entries <= 65535 {
            PhysicalType::U16
        } else {
            PhysicalType::U32
        }
    }
}

/// One parameter of a parameterized type: a (possibly empty) name and a value.
///
/// Child types travel as TYPE values ([`Value::type_value`]), DECIMAL width and scale as UTINYINT, an ARRAY's size as
/// BIGINT and ENUM entries as VARCHAR.
pub struct TypeParam {
    /// The field or member name; empty for a positional parameter.
    pub name: String,
    /// The parameter value.
    pub value: Value,
}

impl TypeParam {
    /// A positional parameter.
    pub fn positional(value: Value) -> Self {
        TypeParam { name: String::new(), value }
    }

    /// A named parameter.
    pub fn named(name: impl Into<String>, value: Value) -> Self {
        TypeParam { name: name.into(), value }
    }
}

owned_handle!(
    /// An owned DuckDB logical type.
    LogicalType,
    sys::duckdb_v2_logical_type_handle,
    sys::duckdb_v2_logical_type_destroy
);

// SAFETY: logical types are immutable once built; the host never mutates them behind a handle.
unsafe impl Send for LogicalType {}
// SAFETY: see above.
unsafe impl Sync for LogicalType {}

impl LogicalType {
    /// The kind of the type, or an error when the host reports an id this crate does not know.
    pub fn try_id(&self) -> Result<LogicalTypeId> {
        let mut id: sys::DUCKDB_V2_LOGICAL_TYPE_ID = 0;
        call(|err| unsafe { sys::duckdb_v2_logical_type_get_id(self.handle, &mut id, err) })?;
        LogicalTypeId::try_from(id)
    }

    /// The kind of the type; [`LogicalTypeId::Invalid`] when it cannot be determined.
    pub fn id(&self) -> LogicalTypeId {
        self.try_id().unwrap_or(LogicalTypeId::Invalid)
    }

    /// The alias when one is set, otherwise the canonical name of the type id (`"INTEGER"`, `"DECIMAL"`, ...).
    pub fn name(&self) -> String {
        let mut name: *const std::os::raw::c_char = std::ptr::null();
        let mut len: sys::idx_t = 0;
        let result = call(|err| unsafe { sys::duckdb_v2_logical_type_get_name(self.handle, &mut name, &mut len, err) });
        match result {
            // SAFETY: the view is valid until the type is destroyed.
            Ok(()) => String::from_utf8_lossy(unsafe { bytes_from_raw(name, len) }).into_owned(),
            Err(_) => String::new(),
        }
    }

    /// The type as SQL text (`"DECIMAL(10,2)"`, `"INTEGER[]"`, ...); empty when it cannot be rendered.
    pub fn to_text(&self) -> String {
        render_text(|out, capacity, length, err| unsafe {
            sys::duckdb_v2_logical_type_to_text(self.handle, out, capacity, length, err)
        })
        .unwrap_or_default()
    }

    /// The number of parameters (see the module documentation).
    pub fn param_count(&self) -> Result<usize> {
        let mut count: sys::idx_t = 0;
        call(|err| unsafe { sys::duckdb_v2_logical_type_get_param_count(self.handle, &mut count, err) })?;
        Ok(count as usize)
    }

    /// One parameter by index.
    pub fn param(&self, index: usize) -> Result<TypeParam> {
        let mut name: *const std::os::raw::c_char = std::ptr::null();
        let mut name_len: sys::idx_t = 0;
        let mut value: sys::duckdb_v2_value_handle = std::ptr::null_mut();
        call(|err| unsafe {
            sys::duckdb_v2_logical_type_get_param(self.handle, idx(index), &mut name, &mut name_len, &mut value, err)
        })?;
        // SAFETY: `value` is an owned handle we just received; the name view is valid until the type is destroyed.
        let (value, name) =
            unsafe { (Value::from_raw(value), String::from_utf8_lossy(bytes_from_raw(name, name_len)).into_owned()) };
        Ok(TypeParam { name, value })
    }

    /// All parameters.
    pub fn params(&self) -> Result<Vec<TypeParam>> {
        (0..self.param_count()?).map(|i| self.param(i)).collect()
    }

    fn child_type(&self, index: usize) -> Result<LogicalType> {
        self.param(index)?.value.as_type()
    }

    /// A DECIMAL's total number of digits.
    pub fn decimal_width(&self) -> Result<u8> {
        self.param(0)?.value.as_u8()
    }

    /// A DECIMAL's number of digits after the point.
    pub fn decimal_scale(&self) -> Result<u8> {
        self.param(1)?.value.as_u8()
    }

    /// A LIST's element type.
    pub fn list_child(&self) -> Result<LogicalType> {
        self.child_type(0)
    }

    /// An ARRAY's element type.
    pub fn array_child(&self) -> Result<LogicalType> {
        self.child_type(0)
    }

    /// An ARRAY's fixed size.
    pub fn array_size(&self) -> Result<usize> {
        let size = self.param(1)?.value.as_i64()?;
        usize::try_from(size).map_err(Error::from)
    }

    /// A MAP's key type.
    pub fn map_key(&self) -> Result<LogicalType> {
        self.child_type(0)
    }

    /// A MAP's value type.
    pub fn map_value(&self) -> Result<LogicalType> {
        self.child_type(1)
    }

    /// The (name, type) fields of a STRUCT (or TUPLE, with empty names), in declaration order.
    pub fn struct_children(&self) -> Result<Vec<(String, LogicalType)>> {
        self.named_children()
    }

    /// The (name, type) members of a UNION, in declaration order.
    pub fn union_members(&self) -> Result<Vec<(String, LogicalType)>> {
        self.named_children()
    }

    fn named_children(&self) -> Result<Vec<(String, LogicalType)>> {
        let mut children = Vec::new();
        for i in 0..self.param_count()? {
            let param = self.param(i)?;
            children.push((param.name, param.value.as_type()?));
        }
        Ok(children)
    }

    /// The dictionary of an ENUM.
    pub fn enum_values(&self) -> Result<Vec<String>> {
        let mut values = Vec::new();
        for i in 0..self.param_count()? {
            values.push(self.param(i)?.value.as_string()?);
        }
        Ok(values)
    }

    /// How the elements of a vector of this type are laid out; DECIMAL and ENUM are resolved through their
    /// parameters.
    pub fn physical_type(&self) -> Result<PhysicalType> {
        let id = self.try_id()?;
        Ok(match id {
            LogicalTypeId::Decimal => PhysicalType::of_decimal_width(self.decimal_width()?),
            LogicalTypeId::Enum => PhysicalType::of_enum_size(self.param_count()?),
            _ => PhysicalType::of_id(id),
        })
    }

    /// Copies the type (the handle is owned, so this is how to get a second owner).
    pub fn try_clone(&self) -> Result<LogicalType> {
        let mut copy: sys::duckdb_v2_logical_type_handle = std::ptr::null_mut();
        call(|err| unsafe { sys::duckdb_v2_logical_type_copy(self.handle, &mut copy, err) })?;
        // SAFETY: `copy` is an owned handle we just received.
        Ok(unsafe { LogicalType::from_raw(copy) })
    }

    /// The same representation under another name.
    pub fn with_alias(&self, factory: Factory, alias: &str) -> Result<LogicalType> {
        let mut out: sys::duckdb_v2_logical_type_handle = std::ptr::null_mut();
        call(|err| unsafe {
            sys::duckdb_v2_factory_create_type_with_alias(
                factory.raw(),
                self.handle,
                alias.as_ptr() as *const _,
                idx(alias.len()),
                &mut out,
                err,
            )
        })?;
        // SAFETY: `out` is an owned handle we just received.
        Ok(unsafe { LogicalType::from_raw(out) })
    }
}

impl Clone for LogicalType {
    /// # Panics
    /// When the host fails to copy the type (out of memory); use [`LogicalType::try_clone`] to handle that.
    fn clone(&self) -> Self {
        self.try_clone().expect("failed to copy a logical type")
    }
}

impl PartialEq for LogicalType {
    fn eq(&self, other: &Self) -> bool {
        let mut equal = false;
        let result =
            call(|err| unsafe { sys::duckdb_v2_logical_type_is_equal(self.handle, other.handle, &mut equal, err) });
        result.is_ok() && equal
    }
}

impl fmt::Debug for LogicalType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "LogicalType({})", self.to_text())
    }
}

impl fmt::Display for LogicalType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_text())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_round_trip() {
        for raw in 0..200u32 {
            if let Ok(id) = LogicalTypeId::try_from(raw) {
                assert_eq!(id.to_raw(), raw);
            }
        }
        assert_eq!(LogicalTypeId::try_from(sys::DUCKDB_V2_LOGICAL_TYPE_ID_BIGINT).unwrap(), LogicalTypeId::BigInt);
        assert_eq!(LogicalTypeId::try_from(104).unwrap(), LogicalTypeId::Enum);
        assert_eq!(LogicalTypeId::try_from(110).unwrap(), LogicalTypeId::Tuple);
        assert!(LogicalTypeId::try_from(5).is_err());
        assert!(LogicalTypeId::try_from(12345).is_err());
    }

    #[test]
    fn physical_layouts() {
        assert_eq!(PhysicalType::of_id(LogicalTypeId::Date), PhysicalType::I32);
        assert_eq!(PhysicalType::of_id(LogicalTypeId::TimestampTz), PhysicalType::I64);
        assert_eq!(PhysicalType::of_id(LogicalTypeId::Varchar), PhysicalType::String);
        assert_eq!(PhysicalType::of_id(LogicalTypeId::Map), PhysicalType::List);
        assert_eq!(PhysicalType::of_id(LogicalTypeId::Struct), PhysicalType::None);
        assert_eq!(PhysicalType::of_id(LogicalTypeId::Struct).size(), 0);
        assert_eq!(PhysicalType::of_id(LogicalTypeId::Interval).size(), 16);
        assert!(LogicalTypeId::List.is_nested());
        assert!(!LogicalTypeId::Varchar.is_nested());
    }

    #[test]
    fn decimal_and_enum_tiers() {
        assert_eq!(PhysicalType::of_decimal_width(4), PhysicalType::I16);
        assert_eq!(PhysicalType::of_decimal_width(5), PhysicalType::I32);
        assert_eq!(PhysicalType::of_decimal_width(9), PhysicalType::I32);
        assert_eq!(PhysicalType::of_decimal_width(10), PhysicalType::I64);
        assert_eq!(PhysicalType::of_decimal_width(18), PhysicalType::I64);
        assert_eq!(PhysicalType::of_decimal_width(19), PhysicalType::Hugeint);
        assert_eq!(PhysicalType::of_decimal_width(38), PhysicalType::Hugeint);
        assert_eq!(PhysicalType::of_enum_size(0), PhysicalType::U8);
        assert_eq!(PhysicalType::of_enum_size(255), PhysicalType::U8);
        assert_eq!(PhysicalType::of_enum_size(256), PhysicalType::U16);
        assert_eq!(PhysicalType::of_enum_size(65535), PhysicalType::U16);
        assert_eq!(PhysicalType::of_enum_size(65536), PhysicalType::U32);
    }
}
