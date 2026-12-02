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
    compression: WriteCompression,
    batch_rows: usize,
}

fn check_name(option: &str, name: &str) -> Result<()> {
    let valid_start = name.chars().next().is_some_and(|c| c.is_alphabetic() || c == '_' || c == ':');
    if !valid_start
        || name.contains(|c: char| c.is_whitespace() || matches!(c, '<' | '>' | '/' | '"' | '\'' | '&' | '='))
    {
        return Err(Error::binder(format!("XML: {option} '{name}' is not an element name")));
    }
    Ok(())
}

fn as_text(factory: Factory, value: &Value) -> Result<String> {
    value.cast(factory, &factory.varchar()?)?.as_string()
}

fn as_bool(factory: Factory, value: &Value) -> Result<bool> {
    value.cast(factory, &factory.boolean()?)?.as_bool()
}

fn parse_options(factory: Factory, path: &str, options: Vec<(String, Value)>) -> Result<WriteOptions> {
    let mut result = WriteOptions {
        root_tag: "ROWS".into(),
        root_attributes: String::new(),
        row_tag: "ROW".into(),
        mapping: MappingOptions::default(),
        declaration: true,
        pretty: true,
        null_value: None,
        compression: WriteCompression::None,
        batch_rows: DEFAULT_BATCH_ROWS,
    };
    let lower = path.to_ascii_lowercase();
    let mut compression = if lower.ends_with(".gz") {
        WriteCompression::Gzip
    } else if lower.ends_with(".zst") {
        WriteCompression::Zstd
    } else if lower.ends_with(".bz2") {
        WriteCompression::Bzip2
    } else {
        WriteCompression::None
    };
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
                    "auto" | "auto_detect" => compression,
                    "none" | "uncompressed" => WriteCompression::None,
                    "gzip" | "gz" => WriteCompression::Gzip,
                    "zstd" | "zst" => WriteCompression::Zstd,
                    "bzip2" | "bz2" => WriteCompression::Bzip2,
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
        if parsed.iter().any(|a| a.is_err() || a.is_ok_and(|a| a.value.contains(&b'<'))) {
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

/// How the cells of a column are written.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Render {
    Varchar,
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
    /// Through a DuckDB value: dates, decimals, nested types, ...
    Generic,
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
    render: Render,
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
}

struct WriteBatchData {
    bytes: Vec<u8>,
}

fn render_for(ty: &LogicalType) -> Render {
    match ty.id() {
        LogicalTypeId::Varchar => Render::Varchar,
        LogicalTypeId::Boolean => Render::Bool,
        LogicalTypeId::TinyInt => Render::I8,
        LogicalTypeId::SmallInt => Render::I16,
        LogicalTypeId::Integer => Render::I32,
        LogicalTypeId::BigInt => Render::I64,
        LogicalTypeId::UTinyInt => Render::U8,
        LogicalTypeId::USmallInt => Render::U16,
        LogicalTypeId::UInteger => Render::U32,
        LogicalTypeId::UBigInt => Render::U64,
        LogicalTypeId::Float => Render::F32,
        LogicalTypeId::Double => Render::F64,
        _ => Render::Generic,
    }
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

fn write_float(out: &mut Vec<u8>, value: f64) {
    if value.is_nan() {
        out.extend_from_slice(b"NaN");
    } else if value.is_infinite() {
        out.extend_from_slice(if value > 0.0 { b"Infinity" } else { b"-Infinity" });
    } else {
        let _ = write!(out, "{value}");
    }
}

/// Typed reads of one column of a chunk.
enum Cells<'a> {
    Varchar(duckdb_ext::vector::Values<'a, StringT>),
    Bool(duckdb_ext::vector::Values<'a, bool>),
    I64(Box<dyn Fn(usize) -> Option<i64> + 'a>),
    U64(Box<dyn Fn(usize) -> Option<u64> + 'a>),
    F64(Box<dyn Fn(usize) -> Option<f64> + 'a>),
    Generic(Vector<'a>),
}

fn cells<'a>(vector: Vector<'a>, render: Render) -> Result<Cells<'a>> {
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
    Ok(match render {
        Render::Varchar => Cells::Varchar(vector.values::<StringT>()?),
        Render::Bool => Cells::Bool(vector.values::<bool>()?),
        Render::I8 => signed!(i8),
        Render::I16 => signed!(i16),
        Render::I32 => signed!(i32),
        Render::I64 => signed!(i64),
        Render::U8 => unsigned!(u8),
        Render::U16 => unsigned!(u16),
        Render::U32 => unsigned!(u32),
        Render::U64 => unsigned!(u64),
        Render::F32 => {
            let values = vector.values::<f32>()?;
            // Through the shortest text of the f32, so 0.1f32 is written as 0.1
            Cells::F64(Box::new(move |row| values.get(row).map(|v| v.to_string().parse::<f64>().unwrap_or(v as f64))))
        }
        Render::F64 => {
            let values = vector.values::<f64>()?;
            Cells::F64(Box::new(move |row| values.get(row)))
        }
        Render::Generic => Cells::Generic(vector),
    })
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
        Cells::Generic(vector) => {
            let value = vector.value_at(row)?;
            if value.is_null() {
                return Ok(false);
            }
            escape(value.to_text()?.as_bytes(), out);
        }
    }
    Ok(true)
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
        for (index, column) in bind.columns.iter().enumerate() {
            columns.push(cells(chunk.vector(index)?, column.render)?);
        }
        let mut content = Vec::new();
        for row in 0..count {
            if options.pretty {
                out.extend_from_slice(b"  ");
            }
            out.push(b'<');
            out.extend_from_slice(options.row_tag.as_bytes());
            for (column, cells) in bind.columns.iter().zip(&columns) {
                if column.role != Role::Attribute {
                    continue;
                }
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
            let mut has_children = false;
            for (column, cells) in bind.columns.iter().zip(&columns) {
                match column.role {
                    Role::Attribute => {}
                    Role::Value => {
                        cell_text(cells, row, false, &mut content)?;
                    }
                    Role::Element => {
                        let start = content.len();
                        if options.pretty {
                            content.extend_from_slice(b"\n    ");
                        }
                        if column.render == Render::Generic {
                            let Cells::Generic(vector) = cells else { unreachable!() };
                            let value = vector.value_at(row)?;
                            if value.is_null() {
                                match &options.null_value {
                                    Some(null) => {
                                        push_tag(&mut content, false, &column.tag);
                                        escape_text(null.as_bytes(), &mut content);
                                        push_tag(&mut content, true, &column.tag);
                                    }
                                    None => content.truncate(start),
                                }
                            } else {
                                value_xml(factory, &column.tag, &value, &options.mapping, &mut content)?;
                            }
                        } else {
                            push_tag(&mut content, false, &column.tag);
                            if !cell_text(cells, row, false, &mut content)? {
                                match &options.null_value {
                                    Some(null) => escape_text(null.as_bytes(), &mut content),
                                    None => {
                                        content.truncate(start);
                                        continue;
                                    }
                                }
                            }
                            push_tag(&mut content, true, &column.tag);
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
                if options.pretty && has_children {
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
        let options = parse_options(factory, &bind_info.file_path()?, options)?;
        let names = bind_info.column_names()?;
        let types = bind_info.column_types()?;
        let prefix = options.mapping.attribute_prefix.as_str();
        let mut columns = Vec::with_capacity(names.len());
        let mut has_value = false;
        for (name, ty) in names.iter().zip(&types) {
            let nested = matches!(
                ty.id(),
                LogicalTypeId::Struct | LogicalTypeId::List | LogicalTypeId::Array | LogicalTypeId::Map
            );
            let (role, tag) = if *name == options.mapping.value_tag {
                (Role::Value, name.clone())
            } else if !prefix.is_empty() && name.len() > prefix.len() && name.starts_with(prefix) && !nested {
                (Role::Attribute, name[prefix.len()..].to_string())
            } else {
                (Role::Element, name.clone())
            };
            if role == Role::Value {
                if nested {
                    return Err(Error::binder(format!("XML: the value column \"{name}\" cannot be a nested type")));
                }
                has_value = true;
            }
            check_name("column", &tag)
                .map_err(|_| Error::binder(format!("XML: column \"{name}\" is not a valid XML name")))?;
            columns.push(Column { tag, role, render: render_for(ty) });
        }
        if has_value && columns.iter().any(|c| c.role == Role::Element) {
            // Mixed content would not read back as the same columns
            let value = &options.mapping.value_tag;
            return Err(Error::binder(format!(
                "XML: the value column \"{value}\" can only be combined with attribute columns, not with elements"
            )));
        }
        Ok(WriteBindData { types, columns, options })
    }

    fn init(&self, context: &Context, bind_data: &WriteBindData, file_path: &str) -> Result<WriteInitData> {
        let file = context.file_system()?.open_with_flags(file_path, &[FileFlag::Write, FileFlag::CreateNew])?;
        let init = WriteInitData { state: Mutex::new(FileState { file, written: 0 }), rows: AtomicU64::new(0) };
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
        self.write(&init, &compress(&header, options.compression)?)?;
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
            rows += self.render_chunk(factory, bind_data, &chunk, &mut text)?;
        }
        init_data.rows.fetch_add(rows as u64, Ordering::Relaxed);
        let bytes = if bind_data.options.compression == WriteCompression::None {
            text
        } else {
            compress(&text, bind_data.options.compression)?
        };
        Ok(WriteBatchData { bytes })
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
        self.write(init_data, &bytes)
    }

    fn finalize(&self, _context: &Context, bind_data: &WriteBindData, init_data: &WriteInitData) -> Result<()> {
        let mut footer = Vec::new();
        push_tag(&mut footer, true, &bind_data.options.root_tag);
        footer.push(b'\n');
        self.write(init_data, &compress(&footer, bind_data.options.compression)?)?;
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
    CopyFunctionBuilder::new("xml", Xml).with_statistics().register(ext)
}
