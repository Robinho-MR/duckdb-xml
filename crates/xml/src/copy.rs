//! `COPY ... TO 'x.xml' (FORMAT xml)`.
//!
//! Every row is an element (`row_tag`) of one root element (`root_tag`). A column whose name starts with the attribute
//! prefix is an attribute of the row, the column named as the value tag is its text, and every other column is a
//! child element; a NULL is left out. As in Spark, a nested STRUCT is an element, a LIST is a repeated element.
//!
//! Batches of rows are rendered, and compressed, by several threads at once; the file only takes their bytes, in
//! insertion order. A compressed file is a series of gzip members (zstd frames, bzip2 streams), which readers of
//! these formats concatenate.
use std::io::Write as _;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use duckdb_ext::chunk::{ColumnDataCollection, OwnedDataChunk};
use duckdb_ext::context::{Context, Factory};
use duckdb_ext::copy_function::{
    CopyFunctionBuilder, CopyToBindInfo, CopyToFunctionCallbacks, CopyToStatistics, CopyToStatisticsCallbacks,
};
use duckdb_ext::extension::Extension;
use duckdb_ext::file_system::{File, FileFlag};
use duckdb_ext::logical_type::{LogicalType, LogicalTypeId};
use duckdb_ext::value::Value;
use duckdb_ext::vector::{StringT, Vector};
use duckdb_ext::{Error, Result};
use xml_format::escape::{escape_attribute, escape_text};
use xml_format::infer::MappingOptions;

use crate::functions::value_xml;

const DEFAULT_BATCH_ROWS: usize = 100_000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum WriteCompression {
    None,
    Gzip,
    Zstd,
    Bzip2,
}

#[derive(Clone)]
struct WriteOptions {
    root_tag: String,
    /// Attributes of the root element, as Spark takes them from `rootTag` (`ROWS xmlns="..."`).
    root_attributes: String,
    row_tag: String,
    mapping: MappingOptions,
    declaration: bool,
    pretty: bool,
    null_value: Option<String>,
    /// None: from the name of each file written
    compression: Option<WriteCompression>,
    batch_rows: usize,
}

/// Whether `name` can be written as the name of an element or attribute.
pub(crate) fn is_xml_name(name: &str) -> bool {
    let valid_start = name.chars().next().is_some_and(|c| c.is_alphabetic() || c == '_' || c == ':');
    valid_start
        && !name.contains(|c: char| {
            c.is_whitespace() || c.is_control() || matches!(c, '<' | '>' | '/' | '"' | '\'' | '&' | '=')
        })
}

fn check_name(option: &str, name: &str) -> Result<()> {
    if !is_xml_name(name) {
        return Err(Error::binder(format!("XML: {option} '{name}' is not an element name")));
    }
    Ok(())
}

/// Checks the names the fields of `ty` are written with, for the column `column`. MAP keys are only known per value.
fn check_field_names(column: &str, ty: &LogicalType, options: &MappingOptions) -> Result<()> {
    match ty.id() {
        LogicalTypeId::Struct => {
            for (field, field_type) in ty.struct_children()? {
                let prefix = options.attribute_prefix.as_str();
                let name = match field.strip_prefix(prefix) {
                    Some(attribute) if !prefix.is_empty() && !attribute.is_empty() => attribute,
                    _ => field.as_str(),
                };
                if field != options.value_tag && !is_xml_name(name) {
                    return Err(Error::binder(format!(
                        "XML: field \"{field}\" of column \"{column}\" is not a valid XML name"
                    )));
                }
                check_field_names(column, &field_type, options)?;
            }
        }
        LogicalTypeId::List => check_field_names(column, &ty.list_child()?, options)?,
        _ => {}
    }
    Ok(())
}

fn as_text(factory: Factory, value: &Value) -> Result<String> {
    value.cast(factory, &factory.varchar()?)?.as_string()
}

fn as_bool(factory: Factory, value: &Value) -> Result<bool> {
    value.cast(factory, &factory.boolean()?)?.as_bool()
}

/// The compression a file name asks for.
fn compression_of(path: &str) -> WriteCompression {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".gz") {
        WriteCompression::Gzip
    } else if lower.ends_with(".zst") {
        WriteCompression::Zstd
    } else if lower.ends_with(".bz2") {
        WriteCompression::Bzip2
    } else {
        WriteCompression::None
    }
}

fn parse_options(factory: Factory, options: Vec<(String, Value)>) -> Result<WriteOptions> {
    let mut result = WriteOptions {
        root_tag: "ROWS".into(),
        root_attributes: String::new(),
        row_tag: "ROW".into(),
        mapping: MappingOptions::default(),
        declaration: true,
        pretty: true,
        null_value: None,
        compression: None,
        batch_rows: DEFAULT_BATCH_ROWS,
    };
    let mut compression = None;
    for (name, value) in options {
        let key = name.to_ascii_lowercase();
        // A flag without a value, `(PRETTY)`, is true
        if value.is_null() && !matches!(key.as_str(), "null_value" | "nullvalue") {
            return Err(Error::binder(format!("XML: option {name} must not be NULL")));
        }
        match key.as_str() {
            "root_tag" | "roottag" => result.root_tag = as_text(factory, &value)?,
            "row_tag" | "rowtag" => result.row_tag = as_text(factory, &value)?,
            "attribute_prefix" | "attributeprefix" => result.mapping.attribute_prefix = as_text(factory, &value)?,
            "value_tag" | "valuetag" => result.mapping.value_tag = as_text(factory, &value)?,
            "array_element_name" | "arrayelementname" => result.mapping.array_element_name = as_text(factory, &value)?,
            "declaration" => result.declaration = as_bool(factory, &value)?,
            "pretty" | "indent" => result.pretty = as_bool(factory, &value)?,
            "null_value" | "nullvalue" => {
                result.null_value = if value.is_null() { None } else { Some(as_text(factory, &value)?) }
            }
            "compression" => {
                compression = match as_text(factory, &value)?.to_ascii_lowercase().as_str() {
                    "auto" | "auto_detect" => None,
                    "none" | "uncompressed" => Some(WriteCompression::None),
                    "gzip" | "gz" => Some(WriteCompression::Gzip),
                    "zstd" | "zst" => Some(WriteCompression::Zstd),
                    "bzip2" | "bz2" => Some(WriteCompression::Bzip2),
                    other => {
                        return Err(Error::binder(format!(
                            "XML: unknown compression '{other}'; expected one of auto, none, gzip, zstd, bzip2"
                        )))
                    }
                }
            }
            "batch_size" | "row_group_size" => {
                let rows = value.cast(factory, &factory.bigint()?)?.as_i64()?;
                if rows <= 0 {
                    return Err(Error::binder("XML: batch_size must be positive"));
                }
                result.batch_rows = rows as usize;
            }
            "encoding" => {
                let encoding = as_text(factory, &value)?;
                if !matches!(encoding.to_ascii_lowercase().as_str(), "utf-8" | "utf8") {
                    return Err(Error::not_implemented(format!(
                        "XML: writing {encoding} is not supported, only UTF-8"
                    )));
                }
            }
            _ => return Err(Error::binder(format!("XML: unknown option \"{name}\""))),
        }
    }
    result.compression = compression;
    if let Some((name, attributes)) = result.root_tag.trim().split_once(char::is_whitespace) {
        let attributes = attributes.trim();
        let parsed = xml_format::tokenizer::Attributes::new(attributes.as_bytes(), 0);
        let malformed = |a: &xml_format::tokenizer::Attribute<'_>| {
            a.value.contains(&b'<')
                || xml_format::escape::unescape_attribute(a.value, None).is_err()
                || !std::str::from_utf8(a.name).is_ok_and(is_xml_name)
        };
        // The whole start tag too, for what the attributes alone do not show (a repeated attribute)
        let tag = format!("<{name} {attributes}/>");
        let mut doc = xml_format::dom::Document::default();
        let well_formed = doc.reparse(tag.as_bytes(), &xml_format::dom::ParseOptions::default()).is_ok()
            && xml_format::tokenizer::check_strict(tag.as_bytes()).is_ok();
        if !well_formed || parsed.iter().any(|a| a.is_err() || a.is_ok_and(|a| malformed(&a))) {
            return Err(Error::binder(format!(
                "XML: the attributes of root_tag '{}' are not well-formed",
                result.root_tag
            )));
        }
        (result.root_tag, result.root_attributes) = (name.to_string(), attributes.to_string());
    }
    check_name("root_tag", &result.root_tag)?;
    check_name("row_tag", &result.row_tag)?;
    check_name("array_element_name", &result.mapping.array_element_name)?;
    if result.mapping.value_tag.is_empty() {
        return Err(Error::binder("XML: value_tag must not be empty"));
    }
    Ok(result)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Attribute,
    Value,
    Element,
}

struct Column {
    /// The name of an attribute or element.
    tag: String,
    role: Role,
}

struct WriteBindData {
    types: Vec<LogicalType>,
    columns: Vec<Column>,
    options: WriteOptions,
}

struct FileState {
    file: File,
    written: u64,
}

struct WriteInitData {
    state: Mutex<FileState>,
    rows: AtomicU64,
    compression: WriteCompression,
}

struct WriteBatchData {
    bytes: Vec<u8>,
    rows: u64,
}

fn compress(data: &[u8], compression: WriteCompression) -> Result<Vec<u8>> {
    let io = |e: std::io::Error| Error::io(format!("XML: compressing failed: {e}"));
    Ok(match compression {
        WriteCompression::None => data.to_vec(),
        WriteCompression::Gzip => {
            let mut encoder =
                flate2::write::GzEncoder::new(Vec::with_capacity(data.len() / 4), flate2::Compression::default());
            encoder.write_all(data).map_err(io)?;
            encoder.finish().map_err(io)?
        }
        WriteCompression::Zstd => zstd::bulk::compress(data, 3).map_err(io)?,
        WriteCompression::Bzip2 => {
            let mut encoder =
                bzip2::write::BzEncoder::new(Vec::with_capacity(data.len() / 4), bzip2::Compression::default());
            encoder.write_all(data).map_err(io)?;
            encoder.finish().map_err(io)?
        }
    })
}

fn push_tag(out: &mut Vec<u8>, close: bool, name: &str) {
    out.push(b'<');
    if close {
        out.push(b'/');
    }
    out.extend_from_slice(name.as_bytes());
    out.push(b'>');
}

/// Writes a double as DuckDB casts it to VARCHAR (and so as `to_xml` writes it): the shortest text that reads back
/// as it, with an exponent below 1e-4 and from 1e16 on, `nan` and `inf`.
fn write_float(out: &mut Vec<u8>, value: f64) {
    if value.is_nan() {
        out.extend_from_slice(b"nan");
    } else if value.is_infinite() {
        out.extend_from_slice(if value > 0.0 { b"inf" } else { b"-inf" });
    } else {
        // Debug switches to an exponent where DuckDB does; DuckDB writes it with a sign and two digits at least
        let start = out.len();
        let _ = write!(out, "{value:?}");
        if let Some(e) = out[start..].iter().position(|&b| b == b'e').map(|e| start + e) {
            let negative = out.get(e + 1) == Some(&b'-');
            let digits: Vec<u8> = out[e + 1 + usize::from(negative)..].to_vec();
            out.truncate(e + 1);
            out.push(if negative { b'-' } else { b'+' });
            if digits.len() < 2 {
                out.push(b'0');
            }
            out.extend_from_slice(&digits);
        }
    }
}

/// Typed reads of a column of scalars.
pub(crate) enum Cells<'a> {
    Varchar(duckdb_ext::vector::Values<'a, StringT>),
    Bool(duckdb_ext::vector::Values<'a, bool>),
    I64(Box<dyn Fn(usize) -> Option<i64> + 'a>),
    U64(Box<dyn Fn(usize) -> Option<u64> + 'a>),
    F64(Box<dyn Fn(usize) -> Option<f64> + 'a>),
    /// Days since 1970-01-01.
    Date(duckdb_ext::vector::Values<'a, i32>, Vector<'a>),
    /// Microseconds since 1970-01-01.
    Timestamp(duckdb_ext::vector::Values<'a, i64>, Vector<'a>),
    /// The unscaled value and the scale.
    Decimal(Box<dyn Fn(usize) -> Option<i128> + 'a>, u8),
    /// Through a DuckDB value, as DuckDB writes it as text.
    Generic(Vector<'a>),
}

fn cells<'a>(vector: Vector<'a>, ty: &LogicalType) -> Result<Cells<'a>> {
    macro_rules! signed {
        ($t:ty) => {{
            let values = vector.values::<$t>()?;
            Cells::I64(Box::new(move |row| values.get(row).map(|v| v as i64)))
        }};
    }
    macro_rules! unsigned {
        ($t:ty) => {{
            let values = vector.values::<$t>()?;
            Cells::U64(Box::new(move |row| values.get(row).map(|v| v as u64)))
        }};
    }
    macro_rules! decimal {
        ($t:ty, $scale:expr) => {{
            let values = vector.values::<$t>()?;
            Cells::Decimal(Box::new(move |row| values.get(row).map(i128::from)), $scale)
        }};
    }
    Ok(match ty.id() {
        LogicalTypeId::Varchar => Cells::Varchar(vector.values::<StringT>()?),
        LogicalTypeId::Boolean => Cells::Bool(vector.values::<bool>()?),
        LogicalTypeId::TinyInt => signed!(i8),
        LogicalTypeId::SmallInt => signed!(i16),
        LogicalTypeId::Integer => signed!(i32),
        LogicalTypeId::BigInt => signed!(i64),
        LogicalTypeId::UTinyInt => unsigned!(u8),
        LogicalTypeId::USmallInt => unsigned!(u16),
        LogicalTypeId::UInteger => unsigned!(u32),
        LogicalTypeId::UBigInt => unsigned!(u64),
        LogicalTypeId::Float => {
            let values = vector.values::<f32>()?;
            // Through the shortest text of the f32, so 0.1f32 is written as 0.1
            Cells::F64(Box::new(move |row| values.get(row).map(|v| v.to_string().parse::<f64>().unwrap_or(v as f64))))
        }
        LogicalTypeId::Double => {
            let values = vector.values::<f64>()?;
            Cells::F64(Box::new(move |row| values.get(row)))
        }
        LogicalTypeId::Date => Cells::Date(vector.values::<i32>()?, vector),
        LogicalTypeId::Timestamp => Cells::Timestamp(vector.values::<i64>()?, vector),
        LogicalTypeId::Decimal => {
            let scale = ty.decimal_scale()?;
            match ty.decimal_width()? {
                0..=4 => decimal!(i16, scale),
                5..=9 => decimal!(i32, scale),
                10..=18 => decimal!(i64, scale),
                _ => {
                    let values = vector.values::<duckdb_ext::vector::Hugeint>()?;
                    Cells::Decimal(Box::new(move |row| values.get(row).map(i128::from)), scale)
                }
            }
        }
        _ => Cells::Generic(vector),
    })
}

/// The civil date of a day count since 1970-01-01.
fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(month <= 2), month, day)
}

/// Writes a date as DuckDB does, for years 1 to 9999; false for others (and infinities).
fn write_date(days: i64, out: &mut Vec<u8>) -> bool {
    let (year, month, day) = civil(days);
    if !(1..=9999).contains(&year) {
        return false;
    }
    let _ = write!(out, "{year:04}-{month:02}-{day:02}");
    true
}

/// Writes a timestamp as DuckDB does (`2024-01-02 03:04:05.5`), for years 1 to 9999.
fn write_timestamp(micros: i64, out: &mut Vec<u8>) -> bool {
    let (days, time) = (micros.div_euclid(86_400_000_000), micros.rem_euclid(86_400_000_000));
    if !write_date(days, out) {
        return false;
    }
    let seconds = time / 1_000_000;
    let _ = write!(out, " {:02}:{:02}:{:02}", seconds / 3600, seconds / 60 % 60, seconds % 60);
    let fraction = time % 1_000_000;
    if fraction != 0 {
        let digits = format!("{fraction:06}");
        out.push(b'.');
        out.extend_from_slice(digits.trim_end_matches('0').as_bytes());
    }
    true
}

fn write_decimal(value: i128, scale: u8, out: &mut Vec<u8>) {
    if value < 0 {
        out.push(b'-');
    }
    let digits = value.unsigned_abs().to_string();
    let scale = scale as usize;
    if scale == 0 {
        out.extend_from_slice(digits.as_bytes());
    } else if digits.len() > scale {
        let (integer, fraction) = digits.split_at(digits.len() - scale);
        out.extend_from_slice(integer.as_bytes());
        out.push(b'.');
        out.extend_from_slice(fraction.as_bytes());
    } else {
        out.extend_from_slice(b"0.");
        out.extend(std::iter::repeat_n(b'0', scale - digits.len()));
        out.extend_from_slice(digits.as_bytes());
    }
}

/// Writes the text of a cell (escaped for an attribute or for character data); false for NULL.
fn cell_text(cells: &Cells<'_>, row: usize, attribute: bool, out: &mut Vec<u8>) -> Result<bool> {
    let escape = |text: &[u8], out: &mut Vec<u8>| {
        if attribute {
            escape_attribute(text, out)
        } else {
            escape_text(text, out)
        }
    };
    let generic = |vector: &Vector<'_>, out: &mut Vec<u8>| -> Result<bool> {
        let value = vector.value_at(row)?;
        if value.is_null() {
            return Ok(false);
        }
        escape(value.to_text()?.as_bytes(), out);
        Ok(true)
    };
    match cells {
        Cells::Varchar(values) => match values.get(row) {
            Some(text) => escape(text, out),
            None => return Ok(false),
        },
        Cells::Bool(values) => match values.get(row) {
            Some(v) => out.extend_from_slice(if v { b"true" } else { b"false" }),
            None => return Ok(false),
        },
        Cells::I64(get) => match get(row) {
            Some(v) => {
                let _ = write!(out, "{v}");
            }
            None => return Ok(false),
        },
        Cells::U64(get) => match get(row) {
            Some(v) => {
                let _ = write!(out, "{v}");
            }
            None => return Ok(false),
        },
        Cells::F64(get) => match get(row) {
            Some(v) => write_float(out, v),
            None => return Ok(false),
        },
        Cells::Date(values, vector) => match values.get(row) {
            Some(days) => {
                let start = out.len();
                if !write_date(days.into(), out) {
                    out.truncate(start);
                    return generic(vector, out);
                }
            }
            None => return Ok(false),
        },
        Cells::Timestamp(values, vector) => match values.get(row) {
            Some(micros) => {
                let start = out.len();
                if !write_timestamp(micros, out) {
                    out.truncate(start);
                    return generic(vector, out);
                }
            }
            None => return Ok(false),
        },
        Cells::Decimal(get, scale) => match get(row) {
            Some(v) => write_decimal(v, *scale, out),
            None => return Ok(false),
        },
        Cells::Generic(vector) => return generic(vector, out),
    }
    Ok(true)
}

/// How a column (or field, or list element) is written as elements, read straight from its vectors.
pub(crate) enum Node<'a> {
    Leaf(Cells<'a>),
    Struct {
        rows: duckdb_ext::vector::Rows<'a>,
        attributes: Vec<(String, Cells<'a>)>,
        value: Option<Cells<'a>>,
        elements: Vec<(String, Node<'a>)>,
    },
    List {
        entries: duckdb_ext::vector::Values<'a, duckdb_ext::vector::ListEntry>,
        child: Box<Node<'a>>,
        /// A list of lists: each inner list goes in an element of its own.
        nested: bool,
    },
    /// Through DuckDB values: MAP, VARIANT, ARRAY, UNION, ...
    Generic(Vector<'a>),
}

/// Whether a type is JSON, the alias of VARCHAR.
pub(crate) fn is_json(ty: &LogicalType) -> bool {
    ty.id() == LogicalTypeId::Varchar && ty.to_text() == "JSON"
}

/// Whether a type is written as elements of its own, never as an attribute.
pub(crate) fn is_nested(id: LogicalTypeId) -> bool {
    matches!(id, LogicalTypeId::Struct | LogicalTypeId::List | LogicalTypeId::Array | LogicalTypeId::Map)
}

/// The attribute a field or column named `name` is written as: its name after the attribute prefix, unless that is
/// empty or the value is nested (then it is an element, as it is read back).
pub(crate) fn attribute_name<'n>(name: &'n str, prefix: &str, nested: bool) -> Option<&'n str> {
    name.strip_prefix(prefix).filter(|a| !prefix.is_empty() && !a.is_empty() && !nested)
}

/// The renderer of a vector, which must be flat (recursively).
pub(crate) fn node<'a>(vector: Vector<'a>, ty: &LogicalType, options: &MappingOptions) -> Result<Node<'a>> {
    Ok(match ty.id() {
        LogicalTypeId::Struct => {
            let prefix = options.attribute_prefix.as_str();
            let rows = vector.rows(0, None)?;
            let (mut attributes, mut value, mut elements) = (Vec::new(), None, Vec::new());
            for (index, (field, field_type)) in ty.struct_children()?.into_iter().enumerate() {
                let child = vector.child(index)?;
                if field == options.value_tag {
                    value = Some(cells(child, &field_type)?);
                } else if let Some(attribute) = attribute_name(&field, prefix, is_nested(field_type.id())) {
                    attributes.push((attribute.to_string(), cells(child, &field_type)?));
                } else {
                    elements.push((field, node(child, &field_type, options)?));
                }
            }
            Node::Struct { rows, attributes, value, elements }
        }
        LogicalTypeId::List => {
            let child_type = ty.list_child()?;
            Node::List {
                entries: vector.values()?,
                nested: matches!(child_type.id(), LogicalTypeId::List | LogicalTypeId::Array),
                child: Box::new(node(vector.child(0)?, &child_type, options)?),
            }
        }
        LogicalTypeId::Map | LogicalTypeId::Variant | LogicalTypeId::Array | LogicalTypeId::Union => {
            Node::Generic(vector)
        }
        _ if is_json(ty) => Node::Generic(vector),
        _ => Node::Leaf(cells(vector, ty)?),
    })
}

impl Node<'_> {
    pub(crate) fn is_valid(&self, row: usize) -> Result<bool> {
        Ok(match self {
            Node::Leaf(Cells::Generic(vector)) | Node::Generic(vector) => !vector.value_at(row)?.is_null(),
            Node::Leaf(cells) => cell_text(cells, row, false, &mut Vec::new())?,
            Node::Struct { rows, .. } => rows.is_valid(row),
            Node::List { entries, .. } => entries.get(row).is_some(),
        })
    }

    /// [`Node::write`], but a NULL is an element holding `null`, when given.
    fn write_or_null(
        &self,
        factory: Factory,
        name: &str,
        row: usize,
        options: &MappingOptions,
        null: Option<&str>,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let start = out.len();
        self.write(factory, name, row, options, null, out)?;
        // A NULL list stays omitted: an element holding `null` would read back as a list of one NULL
        if let Some(null) = null.filter(|_| out.len() == start && !matches!(self, Node::List { .. })) {
            if !self.is_valid(row)? {
                push_tag(out, false, name);
                escape_text(null.as_bytes(), out);
                push_tag(out, true, name);
            }
        }
        Ok(())
    }

    /// Writes row `row` as the content of an element named `name` (or as repeated elements for a list), as
    /// [`value_xml`] writes a value; nothing for NULL.
    pub(crate) fn write(
        &self,
        factory: Factory,
        name: &str,
        row: usize,
        options: &MappingOptions,
        null: Option<&str>,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        match self {
            Node::Leaf(cells) => {
                let start = out.len();
                push_tag(out, false, name);
                if cell_text(cells, row, false, out)? {
                    push_tag(out, true, name);
                } else {
                    out.truncate(start);
                }
            }
            Node::Struct { rows, attributes, value, elements } => {
                if !rows.is_valid(row) {
                    return Ok(());
                }
                out.push(b'<');
                out.extend_from_slice(name.as_bytes());
                for (attribute, cells) in attributes {
                    let start = out.len();
                    out.push(b' ');
                    out.extend_from_slice(attribute.as_bytes());
                    out.extend_from_slice(b"=\"");
                    if cell_text(cells, row, true, out)? {
                        out.push(b'"');
                    } else {
                        out.truncate(start);
                    }
                }
                out.push(b'>');
                let content = out.len();
                if let Some(cells) = value {
                    cell_text(cells, row, false, out)?;
                }
                for (field, element) in elements {
                    element.write_or_null(factory, field, row, options, null, out)?;
                }
                if out.len() == content {
                    out.pop();
                    out.extend_from_slice(b"/>");
                } else {
                    push_tag(out, true, name);
                }
            }
            Node::List { entries, child, nested } => {
                let Some(entry) = entries.get(row) else { return Ok(()) };
                for item in entry.offset as usize..(entry.offset + entry.length) as usize {
                    if *nested {
                        push_tag(out, false, name);
                        let content = out.len();
                        child.write(factory, &options.array_element_name, item, options, null, out)?;
                        if let Some(null) =
                            null.filter(|_| out.len() == content && !child.is_valid(item).unwrap_or(true))
                        {
                            escape_text(null.as_bytes(), out);
                        }
                        push_tag(out, true, name);
                    } else {
                        child.write_or_null(factory, name, item, options, null, out)?;
                    }
                }
            }
            Node::Generic(vector) => {
                let value = vector.value_at(row)?;
                value_xml(factory, name, &value, options, null, out)?;
            }
        }
        Ok(())
    }
}

/// Fails on text XML 1.0 cannot represent, which a strict reader would reject.
pub(crate) fn check_representable(xml: &[u8]) -> Result<()> {
    match xml_format::escape::unrepresentable_char(xml) {
        Some(c) => Err(Error::invalid_input(format!(
            "XML: a value contains the character U+{:04X}, which XML 1.0 cannot represent",
            c as u32
        ))),
        None => Ok(()),
    }
}

struct Xml;

impl Xml {
    fn render_chunk(
        &self,
        factory: Factory,
        bind: &WriteBindData,
        chunk: &OwnedDataChunk,
        out: &mut Vec<u8>,
    ) -> Result<usize> {
        let count = chunk.size()?;
        let options = &bind.options;
        let mut columns = Vec::with_capacity(bind.columns.len());
        for (index, ty) in bind.types.iter().enumerate() {
            let mut vector = chunk.vector(index)?;
            vector.flatten_recursive()?;
            columns.push(node(vector, ty, &options.mapping)?);
        }
        let mut content = Vec::new();
        for row in 0..count {
            if options.pretty {
                out.extend_from_slice(b"  ");
            }
            out.push(b'<');
            out.extend_from_slice(options.row_tag.as_bytes());
            for (column, node) in bind.columns.iter().zip(&columns) {
                let (Role::Attribute, Node::Leaf(cells)) = (column.role, node) else { continue };
                let start = out.len();
                out.push(b' ');
                out.extend_from_slice(column.tag.as_bytes());
                out.extend_from_slice(b"=\"");
                if !cell_text(cells, row, true, out)? {
                    out.truncate(start);
                    continue;
                }
                out.push(b'"');
            }
            content.clear();
            for (column, node) in bind.columns.iter().zip(&columns) {
                if let (Role::Value, Node::Leaf(cells)) = (column.role, node) {
                    cell_text(cells, row, false, &mut content)?;
                }
            }
            // Indenting the children of a row with text would add to its text
            let indent = options.pretty && content.is_empty();
            let mut has_children = false;
            for (column, node) in bind.columns.iter().zip(&columns) {
                match (column.role, node) {
                    (Role::Attribute | Role::Value, _) => {}
                    (Role::Element, node) => {
                        let start = content.len();
                        if indent {
                            content.extend_from_slice(b"\n    ");
                        }
                        let written = content.len();
                        let null = options.null_value.as_deref();
                        node.write_or_null(factory, &column.tag, row, &options.mapping, null, &mut content)?;
                        if content.len() == written {
                            content.truncate(start);
                        }
                        has_children |= content.len() > start;
                    }
                }
            }
            if content.is_empty() {
                out.extend_from_slice(b"/>");
            } else {
                out.push(b'>');
                out.extend_from_slice(&content);
                if indent && has_children {
                    out.extend_from_slice(b"\n  ");
                }
                push_tag(out, true, &options.row_tag);
            }
            if options.pretty {
                out.push(b'\n');
            }
        }
        Ok(count)
    }

    fn write(&self, init: &WriteInitData, bytes: &[u8]) -> Result<()> {
        let mut state = init.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.file.write_all(bytes)?;
        state.written += bytes.len() as u64;
        Ok(())
    }
}

impl CopyToFunctionCallbacks for Xml {
    type InitData = WriteInitData;
    type BindData = WriteBindData;
    type BatchData = WriteBatchData;

    fn bind(&self, context: &Context, bind_info: &CopyToBindInfo) -> Result<WriteBindData> {
        let factory = context.factory();
        let mut options = Vec::new();
        for index in 0..bind_info.option_count()? {
            options.push(bind_info.get_option(index)?);
        }
        let options = parse_options(factory, options)?;
        let names = bind_info.column_names()?;
        let types = bind_info.column_types()?;
        let prefix = options.mapping.attribute_prefix.as_str();
        let mut columns = Vec::with_capacity(names.len());
        for (name, ty) in names.iter().zip(&types) {
            let nested = matches!(
                ty.id(),
                LogicalTypeId::Struct | LogicalTypeId::List | LogicalTypeId::Array | LogicalTypeId::Map
            );
            let (role, tag) = if *name == options.mapping.value_tag {
                (Role::Value, name.clone())
            } else if let Some(attribute) = attribute_name(name, prefix, nested) {
                (Role::Attribute, attribute.to_string())
            } else {
                (Role::Element, name.clone())
            };
            if role == Role::Value && nested {
                return Err(Error::binder(format!("XML: the value column \"{name}\" cannot be a nested type")));
            }
            // The value column is text, not a name in the XML
            if role != Role::Value {
                check_name("column", &tag)
                    .map_err(|_| Error::binder(format!("XML: column \"{name}\" is not a valid XML name")))?;
            }
            check_field_names(name, ty, &options.mapping)?;
            columns.push(Column { tag, role });
        }
        Ok(WriteBindData { types, columns, options })
    }

    fn init(&self, context: &Context, bind_data: &WriteBindData, file_path: &str) -> Result<WriteInitData> {
        let file = context.file_system()?.open_with_flags(file_path, &[FileFlag::Write, FileFlag::CreateNew])?;
        let compression = bind_data.options.compression.unwrap_or_else(|| compression_of(file_path));
        let state = Mutex::new(FileState { file, written: 0 });
        let init = WriteInitData { state, rows: AtomicU64::new(0), compression };
        let options = &bind_data.options;
        let mut header = Vec::new();
        if options.declaration {
            header.extend_from_slice(b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
        }
        if options.root_attributes.is_empty() {
            push_tag(&mut header, false, &options.root_tag);
        } else {
            header.extend_from_slice(format!("<{} {}>", options.root_tag, options.root_attributes).as_bytes());
        }
        if options.pretty {
            header.push(b'\n');
        }
        self.write(&init, &compress(&header, init.compression)?)?;
        Ok(init)
    }

    fn batch(
        &self,
        context: &Context,
        bind_data: &WriteBindData,
        init_data: &WriteInitData,
        input: &ColumnDataCollection,
    ) -> Result<WriteBatchData> {
        let factory = context.factory();
        let mut chunk = OwnedDataChunk::create(factory, &bind_data.types)?;
        let shared = input.shared_scan_state()?;
        let mut worker = input.worker_scan_state()?;
        let mut text = Vec::with_capacity(1 << 20);
        let mut rows = 0;
        while input.scan(&shared, &mut worker, &mut chunk)? {
            let start = text.len();
            rows += self.render_chunk(factory, bind_data, &chunk, &mut text)?;
            check_representable(&text[start..])?;
        }
        let bytes = if init_data.compression == WriteCompression::None {
            text
        } else {
            compress(&text, init_data.compression)?
        };
        Ok(WriteBatchData { bytes, rows: rows as u64 })
    }

    fn batch_size(&self, _context: &Context, bind_data: &WriteBindData) -> Result<Option<NonZeroUsize>> {
        Ok(NonZeroUsize::new(bind_data.options.batch_rows))
    }

    fn flush(
        &self,
        _context: &Context,
        _bind_data: &WriteBindData,
        init_data: &WriteInitData,
        _input: &ColumnDataCollection,
        batch_data: &mut WriteBatchData,
    ) -> Result<()> {
        let bytes = std::mem::take(&mut batch_data.bytes);
        // Counted here: a batch may be prepared with the init data of another file of the COPY
        init_data.rows.fetch_add(batch_data.rows, Ordering::Relaxed);
        self.write(init_data, &bytes)
    }

    fn finalize(&self, _context: &Context, bind_data: &WriteBindData, init_data: &WriteInitData) -> Result<()> {
        let mut footer = Vec::new();
        push_tag(&mut footer, true, &bind_data.options.root_tag);
        footer.push(b'\n');
        self.write(init_data, &compress(&footer, init_data.compression)?)?;
        let mut state = init_data.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.file.sync()?;
        state.file.close()
    }
}

impl CopyToStatisticsCallbacks for Xml {
    fn statistics(
        &self,
        _context: &Context,
        _bind_data: &WriteBindData,
        init_data: &WriteInitData,
    ) -> Result<CopyToStatistics> {
        let written = init_data.state.lock().unwrap_or_else(PoisonError::into_inner).written;
        Ok(CopyToStatistics {
            row_count: Some(init_data.rows.load(Ordering::Relaxed) as usize),
            file_size: Some(written as usize),
        })
    }
}

pub fn register(ext: &Extension) -> Result<()> {
    CopyFunctionBuilder::new("xml", Xml).with_fallback_extension("xml").with_statistics().register(ext)
}
