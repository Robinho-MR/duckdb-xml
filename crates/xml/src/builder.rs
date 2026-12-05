//! Column builders: the values of a batch of records, gathered column by column and written to DuckDB vectors in one
//! go. Every builder can be truncated back to a row count, which is how a record that fails half way through is
//! taken back out again.
use duckdb_ext::chunk::OwnedDataChunk;
use duckdb_ext::context::Factory;
use duckdb_ext::value::Value;
use duckdb_ext::vector::{Hugeint, ListEntry, UHugeint, Vector, VectorElement};
use duckdb_ext::{Error, Result};
use xml_format::values::{
    parse_bool_lenient, parse_date, parse_decimal, parse_f64, parse_i128, parse_i64, parse_time,
    parse_timestamp_or_date, parse_u128, parse_u64, StrpFormat,
};

use crate::schema::{Kind, Spec, StructSpec};

/// Fixed-width values and the rows that are NULL.
#[derive(Debug, Default)]
pub struct Fixed<T> {
    pub values: Vec<T>,
    pub nulls: Vec<u32>,
}

impl<T: VectorElement> Fixed<T> {
    #[inline]
    fn push(&mut self, value: T) {
        self.values.push(value);
    }

    #[inline]
    fn push_null(&mut self) {
        self.nulls.push(self.values.len() as u32);
        self.values.push(T::default());
    }

    fn truncate(&mut self, len: usize) {
        self.values.truncate(len);
        while self.nulls.last().is_some_and(|&n| n as usize >= len) {
            self.nulls.pop();
        }
    }

    fn clear(&mut self) {
        self.values.clear();
        self.nulls.clear();
    }

    fn flush(&self, vector: &mut Vector<'_>) -> Result<()> {
        let count = self.values.len();
        vector.set_size(count)?;
        {
            let data = vector.data_mut::<T>()?;
            data[..count].copy_from_slice(&self.values);
        }
        if !self.nulls.is_empty() {
            let mut validity = vector.validity_mut()?;
            for &row in &self.nulls {
                validity.set_invalid(row as usize);
            }
        }
        Ok(())
    }
}

/// Strings, one after the other in one buffer.
#[derive(Debug, Default)]
pub struct Strings {
    pub data: Vec<u8>,
    /// End of each string in `data`.
    pub ends: Vec<usize>,
    pub nulls: Vec<u32>,
    /// Bytes of the strings too long to be inlined, for reserving them in the vector's heap in one go.
    long_bytes: usize,
}

impl Strings {
    #[inline]
    pub fn push(&mut self, bytes: &[u8]) {
        self.data.extend_from_slice(bytes);
        self.ends.push(self.data.len());
        if bytes.len() > 12 {
            self.long_bytes += bytes.len();
        }
    }

    /// Appends a string that `write` appends to the buffer.
    #[inline]
    pub fn push_with(&mut self, write: impl FnOnce(&mut Vec<u8>)) {
        let start = self.data.len();
        write(&mut self.data);
        self.push_written(start);
    }

    /// Ends a string written to `data` from `start` on.
    #[inline]
    pub fn push_written(&mut self, start: usize) {
        self.ends.push(self.data.len());
        if self.data.len() - start > 12 {
            self.long_bytes += self.data.len() - start;
        }
    }

    #[inline]
    pub fn push_null(&mut self) {
        self.nulls.push(self.ends.len() as u32);
        self.ends.push(self.data.len());
    }

    /// Removes the last string, returning it (`None` for NULL).
    pub fn take_last(&mut self) -> Option<Vec<u8>> {
        let len = self.ends.len();
        let start = if len >= 2 { self.ends[len - 2] } else { 0 };
        let is_null = self.nulls.last().is_some_and(|&n| n as usize == len - 1);
        let value = (!is_null).then(|| self.data[start..].to_vec());
        self.truncate(len - 1);
        value
    }

    fn truncate(&mut self, len: usize) {
        if len >= self.ends.len() {
            return;
        }
        let end = if len == 0 { 0 } else { self.ends[len - 1] };
        // Recount the long strings that remain
        let mut start = end;
        for &e in &self.ends[len..] {
            if e - start > 12 {
                self.long_bytes -= e - start;
            }
            start = e;
        }
        self.data.truncate(end);
        self.ends.truncate(len);
        while self.nulls.last().is_some_and(|&n| n as usize >= len) {
            self.nulls.pop();
        }
    }

    fn clear(&mut self) {
        self.data.clear();
        self.ends.clear();
        self.nulls.clear();
        self.long_bytes = 0;
    }

    fn len(&self) -> usize {
        self.ends.len()
    }

    fn flush(&self, vector: &mut Vector<'_>) -> Result<()> {
        let count = self.ends.len();
        let mut writer = vector.string_writer(count)?;
        writer.reserve(self.long_bytes)?;
        let mut nulls = self.nulls.iter().peekable();
        let mut start = 0;
        for (row, &end) in self.ends.iter().enumerate() {
            if nulls.peek().is_some_and(|&&n| n as usize == row) {
                nulls.next();
                writer.write_null()?;
            } else {
                writer.write_value(&self.data[start..end])?;
            }
            start = end;
        }
        Ok(())
    }
}

/// Values converted by DuckDB, for the types without a native conversion.
#[derive(Debug, Default)]
pub struct Values {
    pub values: Vec<Option<Value>>,
}

#[derive(Debug, Default)]
pub struct StructBuilder {
    pub fields: Vec<Builder>,
    pub nulls: Vec<u32>,
    pub len: usize,
    /// Per field, whether the current row has set it.
    pub filled: Vec<bool>,
}

#[derive(Debug, Default)]
pub struct ListBuilder {
    pub entries: Vec<ListEntry>,
    pub nulls: Vec<u32>,
    pub child: Box<Builder>,
    /// Start of the elements of the row being built, while one is.
    pub open: Option<u64>,
}

impl ListBuilder {
    /// Opens the current row's list, if it is not open yet.
    #[inline]
    pub fn open(&mut self) {
        if self.open.is_none() {
            self.open = Some(self.child.len() as u64);
        }
    }

    /// Ends the current row: the elements added since it was opened, or NULL when it never was.
    #[inline]
    pub fn close(&mut self) {
        match self.open.take() {
            Some(offset) => {
                let length = self.child.len() as u64 - offset;
                self.entries.push(ListEntry { offset, length });
            }
            None => self.push_null(),
        }
    }

    #[inline]
    pub fn push_null(&mut self) {
        self.nulls.push(self.entries.len() as u32);
        let offset = self.child.len() as u64;
        self.entries.push(ListEntry { offset, length: 0 });
    }
}

/// The values of one column or field.
#[derive(Debug)]
pub enum Builder {
    Bool(Fixed<bool>),
    I8(Fixed<i8>),
    I16(Fixed<i16>),
    I32(Fixed<i32>),
    I64(Fixed<i64>),
    I128(Fixed<Hugeint>),
    U8(Fixed<u8>),
    U16(Fixed<u16>),
    U32(Fixed<u32>),
    U64(Fixed<u64>),
    U128(Fixed<UHugeint>),
    F32(Fixed<f32>),
    F64(Fixed<f64>),
    Str(Strings),
    /// VARIANT values as typed JSON text, cast to VARIANT when written.
    Json(Strings),
    Values(Values),
    Struct(StructBuilder),
    List(ListBuilder),
}

impl Default for Builder {
    fn default() -> Self {
        Builder::Str(Strings::default())
    }
}

macro_rules! each_fixed {
    ($self:expr, $b:ident => $body:expr, $other:pat => $other_body:expr) => {
        match $self {
            Builder::Bool($b) => $body,
            Builder::I8($b) => $body,
            Builder::I16($b) => $body,
            Builder::I32($b) => $body,
            Builder::I64($b) => $body,
            Builder::I128($b) => $body,
            Builder::U8($b) => $body,
            Builder::U16($b) => $body,
            Builder::U32($b) => $body,
            Builder::U64($b) => $body,
            Builder::U128($b) => $body,
            Builder::F32($b) => $body,
            Builder::F64($b) => $body,
            $other => $other_body,
        }
    };
}

impl Builder {
    /// A builder for values of `spec`.
    pub fn new(spec: &Spec) -> Builder {
        match &spec.kind {
            Kind::Varchar | Kind::Blob => Builder::Str(Strings::default()),
            Kind::Boolean => Builder::Bool(Fixed::default()),
            Kind::TinyInt => Builder::I8(Fixed::default()),
            Kind::SmallInt => Builder::I16(Fixed::default()),
            Kind::Integer | Kind::Date => Builder::I32(Fixed::default()),
            Kind::BigInt
            | Kind::Time
            | Kind::Timestamp
            | Kind::TimestampSec
            | Kind::TimestampMs
            | Kind::TimestampNs
            | Kind::TimestampTz => Builder::I64(Fixed::default()),
            Kind::HugeInt | Kind::Uuid => Builder::I128(Fixed::default()),
            Kind::UTinyInt => Builder::U8(Fixed::default()),
            Kind::USmallInt => Builder::U16(Fixed::default()),
            Kind::UInteger => Builder::U32(Fixed::default()),
            Kind::UBigInt => Builder::U64(Fixed::default()),
            Kind::UHugeInt => Builder::U128(Fixed::default()),
            Kind::Float => Builder::F32(Fixed::default()),
            Kind::Double => Builder::F64(Fixed::default()),
            Kind::Decimal { width, .. } => match width {
                0..=4 => Builder::I16(Fixed::default()),
                5..=9 => Builder::I32(Fixed::default()),
                10..=18 => Builder::I64(Fixed::default()),
                _ => Builder::I128(Fixed::default()),
            },
            Kind::Other(_) => Builder::Values(Values::default()),
            Kind::Variant => Builder::Json(Strings::default()),
            Kind::Struct(fields) => Builder::Struct(StructBuilder::new(fields)),
            Kind::List(child) => {
                Builder::List(ListBuilder { child: Box::new(Builder::new(child)), ..Default::default() })
            }
            Kind::Map(entry) => Builder::List(ListBuilder {
                child: Box::new(Builder::Struct(StructBuilder::new(entry))),
                ..Default::default()
            }),
        }
    }

    pub fn len(&self) -> usize {
        each_fixed!(self, b => b.values.len(), other => match other {
            Builder::Str(s) | Builder::Json(s) => s.len(),
            Builder::Values(v) => v.values.len(),
            Builder::Struct(s) => s.len,
            Builder::List(l) => l.entries.len(),
            _ => unreachable!(),
        })
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the last value is NULL.
    pub fn last_is_null(&self) -> bool {
        let Some(last) = self.len().checked_sub(1) else {
            return false;
        };
        let nulls = each_fixed!(self, b => &b.nulls, other => match other {
            Builder::Str(s) | Builder::Json(s) => &s.nulls,
            Builder::Values(v) => return v.values[last].is_none(),
            Builder::Struct(s) => &s.nulls,
            Builder::List(l) => &l.nulls,
            _ => unreachable!(),
        });
        nulls.last().is_some_and(|&n| n as usize == last)
    }

    #[inline]
    pub fn push_null(&mut self) {
        each_fixed!(self, b => b.push_null(), other => match other {
            Builder::Str(s) | Builder::Json(s) => s.push_null(),
            Builder::Values(v) => v.values.push(None),
            Builder::Struct(s) => s.push_null(),
            Builder::List(l) => l.push_null(),
            _ => unreachable!(),
        })
    }

    pub fn truncate(&mut self, len: usize) {
        each_fixed!(self, b => b.truncate(len), other => match other {
            Builder::Str(s) | Builder::Json(s) => s.truncate(len),
            Builder::Values(v) => v.values.truncate(len),
            Builder::Struct(s) => s.truncate(len),
            Builder::List(l) => {
                l.open = None;
                if len < l.entries.len() {
                    let child_len = l.entries[len].offset as usize;
                    l.child.truncate(child_len);
                    l.entries.truncate(len);
                    while l.nulls.last().is_some_and(|&n| n as usize >= len) {
                        l.nulls.pop();
                    }
                } else {
                    // An open row of a list that is otherwise complete
                    let child_len = l.entries.last().map_or(0, |e| (e.offset + e.length) as usize);
                    l.child.truncate(child_len);
                }
            }
            _ => unreachable!(),
        })
    }

    pub fn clear(&mut self) {
        each_fixed!(self, b => b.clear(), other => match other {
            Builder::Str(s) | Builder::Json(s) => s.clear(),
            Builder::Values(v) => v.values.clear(),
            Builder::Struct(s) => {
                s.fields.iter_mut().for_each(Builder::clear);
                s.nulls.clear();
                s.len = 0;
            }
            Builder::List(l) => {
                l.entries.clear();
                l.nulls.clear();
                l.open = None;
                l.child.clear();
            }
            _ => unreachable!(),
        })
    }

    /// Writes the values to `vector`, which gets their count as its size.
    pub fn flush(&self, factory: Factory, vector: &mut Vector<'_>) -> Result<()> {
        each_fixed!(self, b => b.flush(vector), other => match other {
            Builder::Str(s) => s.flush(vector),
            Builder::Json(s) => {
                let json = factory.parse_type("JSON").map_err(|_| {
                    Error::invalid_input("XML: reading VARIANT values needs the json extension; LOAD json first")
                })?;
                let chunk = OwnedDataChunk::create(factory, &[json])?;
                let mut text = chunk.vector(0)?;
                text.set_size(s.len())?;
                s.flush(&mut text)?;
                text.cast(factory, vector)
            }
            Builder::Values(v) => {
                vector.set_size(v.values.len())?;
                for (row, value) in v.values.iter().enumerate() {
                    match value {
                        Some(value) => vector.set_value(row, value)?,
                        None => vector.set_null(row)?,
                    }
                }
                Ok(())
            }
            Builder::Struct(s) => s.flush(factory, vector),
            Builder::List(l) => {
                {
                    let mut writer = vector.flat_writer::<ListEntry>(l.entries.len())?;
                    let mut nulls = l.nulls.iter().peekable();
                    for (row, entry) in l.entries.iter().enumerate() {
                        if nulls.peek().is_some_and(|&&n| n as usize == row) {
                            nulls.next();
                            writer.write_null_with(*entry)?;
                        } else {
                            writer.write_value(*entry);
                        }
                    }
                }
                let mut child = vector.child(0)?;
                child.set_size(l.child.len())?;
                l.child.flush(factory, &mut child)
            }
            _ => unreachable!(),
        })
    }
}

impl StructBuilder {
    pub fn new(spec: &StructSpec) -> Self {
        let fields: Vec<Builder> = spec.fields.iter().map(|f| Builder::new(&f.spec)).collect();
        let filled = vec![false; fields.len()];
        StructBuilder { fields, nulls: Vec::new(), len: 0, filled }
    }

    pub fn push_null(&mut self) {
        self.nulls.push(self.len as u32);
        for field in &mut self.fields {
            field.push_null();
        }
        self.len += 1;
    }

    pub fn truncate(&mut self, len: usize) {
        for field in &mut self.fields {
            field.truncate(len);
        }
        self.len = self.len.min(len);
        while self.nulls.last().is_some_and(|&n| n as usize >= len) {
            self.nulls.pop();
        }
    }

    /// Writes the fields to the children of a STRUCT vector.
    pub fn flush(&self, factory: Factory, vector: &mut Vector<'_>) -> Result<()> {
        vector.set_size(self.len)?;
        for (index, field) in self.fields.iter().enumerate() {
            let mut child = vector.child(index)?;
            field.flush(factory, &mut child)?;
        }
        for &row in &self.nulls {
            vector.set_null(row as usize)?;
        }
        Ok(())
    }
}

/// What a conversion needs beyond the text.
pub struct ConvertContext<'a> {
    pub factory: Factory,
    pub date_format: Option<&'a StrpFormat>,
    pub timestamp_format: Option<&'a StrpFormat>,
}

/// Why a value could not be converted.
#[derive(Debug, Clone)]
pub struct ConvertError {
    pub message: Option<String>,
}

fn fail<T>() -> std::result::Result<T, ConvertError> {
    Err(ConvertError { message: None })
}

/// An integer, also accepting an integral number in decimal or scientific notation (`1.0`, `1e3`).
#[inline]
/// An integer, or a decimal or float rounded half away from zero, as DuckDB casts text to an integer.
fn integer(text: &[u8]) -> Option<i128> {
    if let Some(v) = parse_i64(text) {
        return Some(v as i128);
    }
    if let Some(v) = parse_i128(text) {
        return Some(v);
    }
    // A plain decimal rounds exactly, by its first fraction digit
    if let Some(dot) = text.iter().position(|&b| b == b'.') {
        let (whole, fraction) = (&text[..dot], &text[dot + 1..]);
        if fraction.iter().all(u8::is_ascii_digit) && whole.iter().any(u8::is_ascii_digit) {
            let value = if matches!(whole, [b'-' | b'+']) { Some(0) } else { parse_i128(whole) };
            if let Some(value) = value {
                let negative = whole.first() == Some(&b'-');
                let up = fraction.first().is_some_and(|&d| d >= b'5');
                return if !up {
                    Some(value)
                } else if negative {
                    value.checked_sub(1)
                } else {
                    value.checked_add(1)
                };
            }
        }
    }
    let f = parse_f64(text)?;
    (f.is_finite() && f.abs() < 1.7e38).then(|| f.round() as i128)
}

/// The nanoseconds beyond the microseconds of a timestamp's fraction of a second: its 7th to 9th digits.
/// `value / divisor`, rounded half away from zero.
fn round_div(value: i64, divisor: i64) -> i64 {
    let (quotient, remainder) = (value / divisor, value % divisor);
    if remainder.abs() * 2 >= divisor {
        quotient + remainder.signum()
    } else {
        quotient
    }
}

fn sub_micro_nanos(text: &[u8]) -> i64 {
    // The fraction of the seconds: the first `.`, as an ISO 8601 date has none (and the offset after it a `:`)
    let Some(dot) = text.iter().position(|&b| b == b'.') else { return 0 };
    let digits: Vec<u8> = text[dot + 1..].iter().take_while(|b| b.is_ascii_digit()).copied().collect();
    digits.iter().skip(6).chain(std::iter::repeat(&b'0')).take(3).fold(0, |n, &d| n * 10 + i64::from(d - b'0'))
}

fn uuid(text: &[u8]) -> Option<u128> {
    let text = text.strip_prefix(b"{").and_then(|t| t.strip_suffix(b"}")).unwrap_or(text);
    let mut value: u128 = 0;
    let mut digits = 0;
    for (i, &b) in text.iter().enumerate() {
        if b == b'-' {
            if !matches!(i, 8 | 13 | 18 | 23) {
                return None;
            }
            continue;
        }
        value = (value << 4) | (b as char).to_digit(16)? as u128;
        digits += 1;
    }
    (digits == 32).then_some(value)
}

fn timestamp(text: &[u8], context: &ConvertContext<'_>) -> Option<(i64, bool)> {
    match context.timestamp_format {
        Some(format) => format.parse(text).map(|p| (p.micros, p.offset_seconds.is_some())),
        None => parse_timestamp_or_date(text),
    }
}

/// Converts `text` to a value of `kind` and appends it. On failure nothing is appended.
#[inline]
pub fn append_text(
    kind: &Kind,
    builder: &mut Builder,
    text: &[u8],
    context: &ConvertContext<'_>,
) -> std::result::Result<(), ConvertError> {
    macro_rules! int {
        ($variant:ident, $ty:ty) => {{
            let Builder::$variant(b) = builder else { unreachable!() };
            match integer(text).and_then(|v| <$ty>::try_from(v).ok()) {
                Some(v) => b.push(v),
                None => return fail(),
            }
        }};
    }
    match kind {
        Kind::Varchar => {
            let Builder::Str(b) = builder else { unreachable!() };
            b.push(text);
        }
        Kind::Blob => {
            let Builder::Str(b) = builder else { unreachable!() };
            if !text.contains(&b'\\') {
                b.push(text);
            } else {
                match unescape_blob(text) {
                    Some(bytes) => b.push(&bytes),
                    None => return fail(),
                }
            }
        }
        Kind::Boolean => {
            let Builder::Bool(b) = builder else { unreachable!() };
            match parse_bool_lenient(text) {
                Some(v) => b.push(v),
                None => return fail(),
            }
        }
        Kind::TinyInt => int!(I8, i8),
        Kind::SmallInt => int!(I16, i16),
        Kind::Integer => int!(I32, i32),
        Kind::BigInt => {
            let Builder::I64(b) = builder else { unreachable!() };
            match parse_i64(text).or_else(|| integer(text).and_then(|v| i64::try_from(v).ok())) {
                Some(v) => b.push(v),
                None => return fail(),
            }
        }
        Kind::HugeInt => {
            let Builder::I128(b) = builder else { unreachable!() };
            match integer(text) {
                Some(v) => b.push(Hugeint::from(v)),
                None => return fail(),
            }
        }
        Kind::UTinyInt => int!(U8, u8),
        Kind::USmallInt => int!(U16, u16),
        Kind::UInteger => int!(U32, u32),
        Kind::UBigInt => {
            let Builder::U64(b) = builder else { unreachable!() };
            match parse_u64(text).or_else(|| integer(text).and_then(|v| u64::try_from(v).ok())) {
                Some(v) => b.push(v),
                None => return fail(),
            }
        }
        Kind::UHugeInt => {
            let Builder::U128(b) = builder else { unreachable!() };
            match parse_u128(text) {
                Some(v) => b.push(UHugeint::from(v)),
                None => return fail(),
            }
        }
        Kind::Float => {
            let Builder::F32(b) = builder else { unreachable!() };
            match parse_f64(text) {
                Some(v) => b.push(v as f32),
                None => return fail(),
            }
        }
        Kind::Double => {
            let Builder::F64(b) = builder else { unreachable!() };
            match parse_f64(text) {
                Some(v) => b.push(v),
                None => return fail(),
            }
        }
        Kind::Decimal { width, scale } => {
            let Some(v) = parse_decimal(text, *width as u32, *scale as u32) else { return fail() };
            match builder {
                Builder::I16(b) => b.push(v as i16),
                Builder::I32(b) => b.push(v as i32),
                Builder::I64(b) => b.push(v as i64),
                Builder::I128(b) => b.push(Hugeint::from(v)),
                _ => unreachable!(),
            }
        }
        Kind::Date => {
            let Builder::I32(b) = builder else { unreachable!() };
            let days = match context.date_format {
                Some(format) => format.parse(text).map(|p| p.days()),
                None => parse_date(text).or_else(|| xml_format::values::parse_timestamp_date(text)),
            };
            // What the fast path does not read (`(BC)`, `infinity`, ...), DuckDB's cast may
            let days = days.or_else(|| {
                let fallback = context.date_format.is_none().then(|| cast_named(text, "DATE", context)).flatten();
                fallback.and_then(|v| v.as_date().ok())
            });
            match days {
                Some(v) => b.push(v),
                None => return fail(),
            }
        }
        Kind::Time => {
            let Builder::I64(b) = builder else { unreachable!() };
            match parse_time(text).or_else(|| cast_named(text, "TIME", context).and_then(|v| v.as_time().ok())) {
                Some(v) => b.push(v),
                None => return fail(),
            }
        }
        Kind::Timestamp | Kind::TimestampSec | Kind::TimestampMs | Kind::TimestampNs => {
            let Builder::I64(b) = builder else { unreachable!() };
            let Some((micros, _)) = timestamp(text, context) else {
                let value = if context.timestamp_format.is_some() {
                    None
                } else {
                    match kind {
                        Kind::TimestampSec => {
                            cast_named(text, "TIMESTAMP_S", context).and_then(|v| v.as_timestamp_sec().ok())
                        }
                        Kind::TimestampMs => {
                            cast_named(text, "TIMESTAMP_MS", context).and_then(|v| v.as_timestamp_ms().ok())
                        }
                        Kind::TimestampNs => {
                            cast_named(text, "TIMESTAMP_NS", context).and_then(|v| v.as_timestamp_ns().ok())
                        }
                        _ => cast_named(text, "TIMESTAMP", context).and_then(|v| v.as_timestamp().ok()),
                    }
                };
                match value {
                    Some(v) => b.push(v),
                    None => return fail(),
                }
                return Ok(());
            };
            b.push(match kind {
                // Rounded half away from zero, as DuckDB casts
                // ... and only where they still convert to microseconds
                Kind::TimestampSec | Kind::TimestampMs => {
                    let divisor = if matches!(kind, Kind::TimestampSec) { 1_000_000 } else { 1_000 };
                    let value = round_div(micros, divisor);
                    match value.checked_mul(divisor) {
                        Some(v) if v > -i64::MAX && v < i64::MAX => value,
                        _ => return fail(),
                    }
                }
                Kind::TimestampNs => {
                    let nanos = if context.timestamp_format.is_none() { sub_micro_nanos(text) } else { 0 };
                    // The microseconds were rounded up by these nanoseconds
                    let nanos = if nanos >= 500 { nanos - 1_000 } else { nanos };
                    match i64::try_from(i128::from(micros) * 1_000 + i128::from(nanos)) {
                        // The extremes mean infinity and -infinity
                        Ok(v) if v > -i64::MAX && v < i64::MAX => v,
                        _ => return fail(),
                    }
                }
                _ => micros,
            });
        }
        Kind::TimestampTz => {
            let Builder::I64(b) = builder else { unreachable!() };
            match timestamp(text, context) {
                Some((micros, true)) => b.push(micros),
                // Without an offset the session's time zone applies, which only DuckDB knows
                Some((_, false)) | None => {
                    let Ok(value) = cast_text(text, kind, context) else { return fail() };
                    match value.as_timestamp_tz() {
                        Ok(v) => b.push(v),
                        Err(_) => return fail(),
                    }
                }
            }
        }
        Kind::Uuid => {
            let Builder::I128(b) = builder else { unreachable!() };
            match uuid(text) {
                // DuckDB stores a UUID with its top bit flipped, so that it sorts as unsigned
                Some(v) => b.push(Hugeint::from((v ^ (1u128 << 127)) as i128)),
                None => return fail(),
            }
        }
        Kind::Variant => {
            let Builder::Json(b) = builder else { unreachable!() };
            b.push_with(|out| crate::variant::json_scalar(text, out));
        }
        Kind::Other(_) => {
            let Builder::Values(b) = builder else { unreachable!() };
            b.values.push(Some(cast_text(text, kind, context)?));
        }
        Kind::Struct(_) | Kind::List(_) | Kind::Map(_) => unreachable!("nested values are not converted from text"),
    }
    Ok(())
}

/// `text` cast to the type named `type_name` by DuckDB; `None` when it does not convert.
fn cast_named(text: &[u8], type_name: &str, context: &ConvertContext<'_>) -> Option<Value> {
    let text = std::str::from_utf8(text).ok()?;
    let target = context.factory.parse_type(type_name).ok()?;
    Value::varchar(context.factory, text).ok()?.cast(context.factory, &target).ok()
}

fn cast_text(text: &[u8], kind: &Kind, context: &ConvertContext<'_>) -> std::result::Result<Value, ConvertError> {
    let Ok(text) = std::str::from_utf8(text) else { return fail() };
    let target = match kind {
        Kind::Other(t) => t.try_clone().map_err(|e| ConvertError { message: Some(e.raw_message) })?,
        _ => context.factory.timestamp_tz().map_err(|e| ConvertError { message: Some(e.raw_message) })?,
    };
    let value = Value::varchar(context.factory, text).map_err(|e| ConvertError { message: Some(e.raw_message) })?;
    value.cast(context.factory, &target).map_err(|e| ConvertError { message: Some(e.raw_message) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uuids() {
        assert_eq!(uuid(b"00000000-0000-0000-0000-000000000001"), Some(1));
        assert_eq!(uuid(b"{ffffffff-ffff-ffff-ffff-ffffffffffff}"), Some(u128::MAX));
        assert_eq!(uuid(b"0000000000000000000000000000000a"), Some(10));
        assert_eq!(uuid(b"0000-0000"), None);
    }

    #[test]
    fn nanoseconds() {
        assert_eq!(sub_micro_nanos(b"2020-01-01T00:00:00.123456789"), 789);
        assert_eq!(sub_micro_nanos(b"2020-01-01T00:00:00.123456789+01:00"), 789);
        assert_eq!(sub_micro_nanos(b"2020-01-01T00:00:00.1234567Z"), 700);
        assert_eq!(sub_micro_nanos(b"2020-01-01T00:00:00+01:00"), 0);
    }

    #[test]
    fn truncation() {
        let mut strings = Strings::default();
        strings.push(b"a long string over twelve");
        strings.push_null();
        strings.push(b"another long string here");
        strings.truncate(1);
        assert_eq!(strings.len(), 1);
        assert_eq!(strings.long_bytes, 25);
        assert!(strings.nulls.is_empty());
    }
}

/// Decodes DuckDB's text form of a BLOB, as the VARCHAR to BLOB cast does: `\\xHH` is one byte, other bytes stand
/// for themselves, and any other backslash is an error.
fn unescape_blob(text: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        if text[i] != b'\\' {
            out.push(text[i]);
            i += 1;
            continue;
        }
        let digits = text.get(i + 1..i + 4).filter(|d| d[0] == b'x' || d[0] == b'X')?;
        if !digits[1..].iter().all(u8::is_ascii_hexdigit) {
            return None;
        }
        out.push(u8::from_str_radix(std::str::from_utf8(&digits[1..]).ok()?, 16).ok()?);
        i += 4;
    }
    Some(out)
}

#[cfg(test)]
mod blob_tests {
    #[test]
    fn unescape_blob() {
        assert_eq!(super::unescape_blob(br"a\x00\xFFb").unwrap(), b"a\x00\xffb");
        assert!(super::unescape_blob(br"\x0").is_none());
        assert!(super::unescape_blob(br"\n").is_none());
        assert!(super::unescape_blob(br"\x+1").is_none());
    }
}
