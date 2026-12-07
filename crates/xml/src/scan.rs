//! The XML table functions.
//!
//! `read_xml` reads one file, a glob or a list of them into typed columns; `read_xml_objects` returns each record as
//! XML text. Both are multi-file functions wrapped around a table function that reads a single file, which gives
//! them globbing, `union_by_name`, hive partitioning and the `filename` column, as `read_parquet` has.
//!
//! Within a file, one thread at a time reads the next buffer and cuts it into whole records (see
//! [`crate::source`]); the parsing and conversion of the records, which is most of the work, runs on all of them.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use duckdb_ext::bind_arguments::BindArgument;
use duckdb_ext::chunk::DataChunk;
use duckdb_ext::context::{Context, Factory};
use duckdb_ext::extension::Extension;
use duckdb_ext::file_system::{file_path, File, FileFlag};
use duckdb_ext::logical_type::{LogicalType, LogicalTypeId};
use duckdb_ext::multi_file::MultiFileFunctionBuilder;
use duckdb_ext::replacement_scan::ReplacementScan;
use duckdb_ext::signature::{FunctionParameter, SignatureBuilder};
use duckdb_ext::table_function::{
    BindFunctionHandle, ExecColumnInfo, InitColumnData, ScanColumn, TableClaimBatchCallbacks, TableFunctionBuilder,
    TableFunctionCallbacks, VirtualColumn,
};
use duckdb_ext::value::Value;
use duckdb_ext::{Error, Result};
use xml_format::dom::Document;
use xml_format::infer::{record_columns, Inferrer, MappingOptions, XmlType};
use xml_format::records::element_end;
use xml_format::validate::Validator;

use crate::builder::{Builder, ConvertContext, StructBuilder};
use crate::options::{parameters, ReadOptions};
use crate::parser::{RecordError, RecordParser};
use crate::schema::{logical_type_for, record_spec, StructSpec};
use crate::source::{
    open_stream, plan_parallel, reads_in_place, repair_range, split_range, Batch, BufferPool, DecodedStream,
    FileReader, LazyRange, ParallelPlan, RangeInput, RangeOutcome, RangeValidator, RecordSource, SourceError,
};

/// The table function that reads one file into columns.
const SINGLE_FILE_FUNCTION: &str = "read_xml_file";
/// ... and the one that reads one file into XML text.
const SINGLE_FILE_OBJECTS_FUNCTION: &str = "read_xml_objects_file";

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the bind of a single file knows.
pub struct BindData {
    path: String,
    file: Arc<File>,
    size: u64,
    options: Arc<ReadOptions>,
    /// The declared columns.
    columns: Vec<(String, LogicalType)>,
    /// The schema of `row_validation_xsd`.
    validator: Option<Arc<Validator>>,
}

fn open_file(context: &Context, file: &Value) -> Result<(String, Arc<File>, u64)> {
    let path = file_path(file)?;
    let fs = context.file_system()?;
    let mut options = fs.open_options()?;
    options.set_flag(FileFlag::Read)?.set_flag(FileFlag::ParallelAccess)?.set_values(file)?;
    let file = fs.open(&path, &options)?;
    let size = file.size()?;
    Ok((path, Arc::new(file), size))
}

fn source_error(path: &str, error: SourceError) -> Error {
    match error {
        SourceError::Io(message) => Error::invalid_input(format!("XML: reading \"{path}\" failed: {message}")),
        SourceError::Malformed { offset, message } => {
            Error::invalid_input(format!("XML: \"{path}\" is not well-formed: {message} (at byte {offset})"))
        }
    }
}

fn open_source(bind_data: &BindData, consumed: Arc<AtomicU64>) -> Result<RecordSource> {
    let options = &bind_data.options;
    let reader = FileReader::new(bind_data.file.clone(), bind_data.size, consumed);
    let stream = open_stream(reader, &bind_data.path, options.compression, options.encoding.as_deref())?;
    Ok(RecordSource::new(
        stream,
        options.selector.clone(),
        options.mapping.ignore_namespaces,
        options.buffer_size,
        options.max_record_size,
    ))
}

fn read_whole(context: &Context, path: &str) -> Result<Vec<u8>> {
    let file = context.file_system()?.open_with_flags(path, &[FileFlag::Read])?;
    let mut data = vec![0u8; file.size()? as usize];
    file.read_at(&mut data, 0)?;
    Ok(data)
}

/// An XML Schema file, with the schemas it includes, imports or redefines (by `schemaLocation`, relative to it)
/// merged in: their top-level definitions follow its own, under one `schema` element.
fn read_schema(context: &Context, path: &str) -> Result<Vec<u8>> {
    let xsd = read_whole(context, path)?;
    let mut doc = xml_format::dom::Document::default();
    if doc.reparse(&xsd, &xml_format::dom::ParseOptions::default()).is_err() || location_children(&doc).is_empty() {
        // Nothing to merge, or not well-formed: as it is, for the schema parser to report
        return Ok(xsd);
    }
    let mut seen = vec![path.to_string()];
    let mut merged = String::from("<xs:schema xmlns:xs=\"http://www.w3.org/2001/XMLSchema\"");
    // The main schema's target namespace is the one wildcards' ##other and ##targetNamespace mean
    if let Some(target) = doc.attribute(doc.document_element(), "targetNamespace") {
        let mut escaped = Vec::new();
        xml_format::escape::escape_attribute(target.as_bytes(), &mut escaped);
        merged.push_str(" targetNamespace=\"");
        merged.push_str(&String::from_utf8_lossy(&escaped));
        merged.push('"');
    }
    merged.push('>');
    merge_schema(context, path, &doc, &mut seen, &mut merged, 0, &[])?;
    merged.push_str("</xs:schema>");
    Ok(merged.into_bytes())
}

/// The `include`, `import` and `redefine` children of a schema with a `schemaLocation`, and where they point.
fn location_children(doc: &xml_format::dom::Document) -> Vec<(xml_format::dom::NodeId, String)> {
    let root = doc.document_element();
    doc.children(root)
        .filter(|&c| doc.kind(c) == xml_format::dom::NodeKind::Element)
        .filter(|&c| matches!(doc.local_name(c), "include" | "import" | "redefine"))
        .filter_map(|c| doc.attribute(c, "schemaLocation").map(|l| (c, l.trim().to_string())))
        .collect()
}

fn merge_schema(
    context: &Context,
    path: &str,
    doc: &xml_format::dom::Document,
    seen: &mut Vec<String>,
    out: &mut String,
    depth: usize,
    redefined: &[String],
) -> Result<()> {
    if depth > 32 {
        return Err(Error::invalid_input(format!("XML: the includes of the schema \"{path}\" are nested too deeply")));
    }
    let locations = location_children(doc);
    let root = doc.document_element();
    for child in doc.children(root).filter(|&c| doc.kind(c) == xml_format::dom::NodeKind::Element) {
        match locations.iter().find(|(id, _)| *id == child) {
            Some((_, location)) => {
                let included = relative_path(path, location);
                if seen.contains(&included) {
                    continue;
                }
                seen.push(included.clone());
                let text = read_whole(context, &included).map_err(|e| {
                    Error::invalid_input(format!(
                        "XML: the schema \"{location}\" that \"{path}\" names: {}",
                        e.raw_message
                    ))
                })?;
                let mut included_doc = xml_format::dom::Document::default();
                included_doc.reparse(&text, &xml_format::dom::ParseOptions::default()).map_err(|e| {
                    Error::invalid_input(format!("XML: the schema \"{included}\" is not well-formed: {e}"))
                })?;
                let included_root = included_doc.document_element();
                if included_doc.local_name(included_root) != "schema" {
                    return Err(Error::invalid_input(format!(
                        "XML: \"{location}\", which \"{path}\" names as a schema, is a <{}> document, not <xs:schema>",
                        included_doc.name(included_root)
                    )));
                }
                let definitions: Vec<_> =
                    doc.children(child).filter(|&c| doc.kind(c) == xml_format::dom::NodeKind::Element).collect();
                let names: Vec<String> = definitions
                    .iter()
                    .filter_map(|&d| doc.attribute(d, "name"))
                    .map(|n| n.trim().to_string())
                    .collect();
                // What the including schemas redefine may be defined deeper
                let names = [redefined, &names].concat();
                merge_schema(context, &included, &included_doc, seen, out, depth + 1, &names)?;
                for definition in definitions {
                    // A redefinition: its reference to the name it redefines is to the original
                    let mut xml = String::new();
                    doc.outer_xml(definition, &mut xml);
                    match doc.attribute(definition, "name") {
                        Some(name) => out.push_str(&rename_references(&xml, name.trim())),
                        None => out.push_str(&xml),
                    }
                }
            }
            None => match doc.attribute(child, "name").map(str::trim).filter(|n| redefined.iter().any(|r| r == n)) {
                // A definition another schema redefines: kept under another name, for the redefinition to build on
                Some(name) => {
                    let mut xml = String::new();
                    doc.outer_xml(child, &mut xml);
                    out.push_str(&rename_attribute(&xml, "name", name, false));
                }
                None => doc.outer_xml(child, out),
            },
        }
    }
    Ok(())
}

/// The name an original definition is kept under when a schema redefines it.
fn redefined_name(name: &str) -> String {
    format!("{name}.redefined")
}

/// `xml` with the `base` and `ref` attributes naming `name` (with any prefix) renamed to its original.
fn rename_references(xml: &str, name: &str) -> String {
    let renamed = rename_attribute(xml, "base", name, true);
    rename_attribute(&renamed, "ref", name, true)
}

/// `xml` with the `attribute="value"`s whose value is `name` (or, with `prefixed`, `p:name`) renamed to the
/// original's name; only the first for a `name` attribute, which is the definition's own.
fn rename_attribute(xml: &str, attribute: &str, name: &str, prefixed: bool) -> String {
    let mut out = String::with_capacity(xml.len() + 16);
    let mut rest = xml;
    let mut done = false;
    let pattern = format!(" {attribute}=");
    while let Some(at) = rest.find(&pattern) {
        let value_start = at + pattern.len();
        let Some(quote) = rest[value_start..].chars().next().filter(|c| *c == '"' || *c == '\'') else { break };
        let Some(len) = rest[value_start + 1..].find(quote) else { break };
        let value = &rest[value_start + 1..value_start + 1 + len];
        let local = if prefixed { value.rsplit(':').next().unwrap_or(value) } else { value };
        out.push_str(&rest[..value_start + 1]);
        if !done && local.trim() == name {
            out.push_str(&value[..value.len() - local.len()]);
            out.push_str(&redefined_name(name));
            done = attribute == "name";
        } else {
            out.push_str(value);
        }
        rest = &rest[value_start + 1 + len..];
    }
    out.push_str(rest);
    out
}

/// `location` relative to the directory of `base`, unless it is absolute or a URL.
fn relative_path(base: &str, location: &str) -> String {
    if location.starts_with('/') || location.contains("://") || location.as_bytes().get(1) == Some(&b':') {
        return location.to_string();
    }
    let joined = match base.rfind(['/', '\\']) {
        Some(slash) => format!("{}{location}", &base[..=slash]),
        None => location.to_string(),
    };
    // Without `.` and `..` segments, so that a file reached two ways is seen once
    let mut parts: Vec<&str> = Vec::new();
    for part in joined.split('/') {
        match part {
            "." => {}
            ".." if parts.last().is_some_and(|p| !p.is_empty() && *p != "..") => {
                parts.pop();
            }
            _ => parts.push(part),
        }
    }
    parts.join("/")
}

/// Compiles the schema of `row_validation_xsd`.
fn row_validator(context: &Context, options: &ReadOptions, path: &str) -> Result<Validator> {
    let xsd = read_schema(context, path)?;
    let row_tag = options.selector.record_name().map(|name| String::from_utf8_lossy(name).into_owned());
    Validator::new(&xsd, row_tag.as_deref())
        .map_err(|e| Error::invalid_input(format!("XML: row_validation_xsd \"{path}\": {e}")))
}

/// The columns an XML Schema declares for the records, with `column_types` overriding some.
fn xsd_columns(context: &Context, bind_data: &BindData, path: &str) -> Result<Vec<(String, LogicalType)>> {
    let options = &bind_data.options;
    let xsd = read_schema(context, path)?;
    let row_tag = options.selector.record_name().map(|name| String::from_utf8_lossy(name).into_owned());
    let declared = xml_format::xsd::schema_columns(&xsd, row_tag.as_deref(), &options.mapping)
        .map_err(|e| Error::invalid_input(format!("XML: xsd \"{path}\": {e}")))?;
    let factory = context.factory();
    let mut columns = Vec::with_capacity(declared.len());
    for (name, ty) in declared {
        let logical_type = match options.column_types.iter().find(|(n, _)| n.eq_ignore_ascii_case(&name)) {
            Some((_, ty)) => ty.try_clone()?,
            None => factory.parse_type(&ty.to_sql())?,
        };
        columns.push((name, logical_type));
    }
    for (name, _) in &options.column_types {
        if !columns.iter().any(|(n, _)| n.eq_ignore_ascii_case(name)) {
            return Err(Error::invalid_input(format!(
                "XML: column_types names \"{name}\", which the xsd does not declare"
            )));
        }
    }
    Ok(columns)
}

/// Samples of at least this many records are inferred by several threads.
const PARALLEL_INFERENCE_RECORDS: usize = 100_000;

/// The threads DuckDB may use.
fn thread_count(context: &Context) -> usize {
    let setting = context.get_setting("threads").ok().flatten();
    let threads = setting.and_then(|v| v.as_i64().ok()).and_then(|t| usize::try_from(t).ok());
    threads.unwrap_or(1).clamp(1, 64)
}

/// What inferring a batch gave: its type, or the first record that is not well-formed.
struct BatchInference {
    index: u64,
    record_type: XmlType,
    error: Option<String>,
}

fn infer_batch(mapping: &MappingOptions, batch: &Batch, skip_bad: bool) -> BatchInference {
    let mut inferrer = Inferrer::new(mapping.clone());
    let mut error = None;
    for &(start, end) in &batch.records {
        let record = &batch.data[start as usize..end as usize];
        if let Err(e) = inferrer.add_record(record, &batch.entities, (batch.base_offset + start as u64) as usize) {
            if !skip_bad {
                error = Some(e.to_string());
                break;
            }
        }
    }
    BatchInference { index: batch.index, record_type: inferrer.record_type, error }
}

/// Infers the type of the records of a file, from up to `limit` of them.
fn infer_record_type(context: &Context, bind_data: &BindData, limit: usize) -> Result<XmlType> {
    let options = &bind_data.options;
    let mut source = open_source(bind_data, Arc::new(AtomicU64::new(0)))?;
    let not_well_formed =
        |e: String| Error::invalid_input(format!("XML: \"{}\" is not well-formed: {e}", bind_data.path));
    let threads = thread_count(context);
    if threads <= 1 || limit < PARALLEL_INFERENCE_RECORDS {
        let mut inferrer = Inferrer::new(options.mapping.clone());
        'sample: while inferrer.records < limit {
            let batch = match source.next_batch(limit - inferrer.records) {
                Ok(Some(batch)) => batch,
                Ok(None) => break,
                // A sample that stops at a malformed spot is still a sample, when errors are ignored
                Err(_) if options.skips_bad_records() && inferrer.records > 0 => break,
                Err(e) => return Err(source_error(&bind_data.path, e)),
            };
            for &(start, end) in &batch.records {
                let record = &batch.data[start as usize..end as usize];
                let offset = (batch.base_offset + start as u64) as usize;
                if let Err(e) = inferrer.add_record(record, &batch.entities, offset) {
                    if options.skips_bad_records() {
                        continue;
                    }
                    return Err(not_well_formed(e.to_string()));
                }
                if inferrer.records >= limit {
                    break 'sample;
                }
            }
        }
        return Ok(inferrer.record_type);
    }
    // Batches are split off in order and inferred by a pool of threads; their types merge in file order, so the
    // fields come in the order a sequential inference would give them
    let skip_bad = options.skips_bad_records();
    let (sender, receiver) = std::sync::mpsc::sync_channel::<Batch>(threads * 2);
    let receiver = Mutex::new(receiver);
    let results = Mutex::new(Vec::new());
    let mapping = &options.mapping;
    let split = std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let batch = match lock(&receiver).recv() {
                    Ok(batch) => batch,
                    Err(_) => return,
                };
                let inferred = infer_batch(mapping, &batch, skip_bad);
                let failed = inferred.error.is_some();
                lock(&results).push(inferred);
                if failed {
                    return;
                }
            });
        }
        let mut dispatched = 0;
        let outcome = loop {
            if dispatched >= limit {
                break Ok(());
            }
            match source.next_batch(limit - dispatched) {
                Ok(Some(batch)) => {
                    dispatched += batch.records.len();
                    if sender.send(batch).is_err() {
                        break Ok(());
                    }
                }
                Ok(None) => break Ok(()),
                Err(_) if skip_bad && dispatched > 0 => break Ok(()),
                Err(e) => break Err(e),
            }
            // A thread that found a record that is not well-formed ends the sample
            if !skip_bad && lock(&results).iter().any(|r: &BatchInference| r.error.is_some()) {
                break Ok(());
            }
        };
        drop(sender);
        outcome
    });
    let mut results = results.into_inner().unwrap_or_else(PoisonError::into_inner);
    results.sort_by_key(|r| r.index);
    let mut record_type = XmlType::Null;
    for result in results {
        if let Some(error) = result.error {
            return Err(not_well_formed(error));
        }
        record_type = xml_format::infer::merge(record_type, result.record_type, &mapping.value_tag);
    }
    split.map_err(|e| source_error(&bind_data.path, e))?;
    Ok(record_type)
}

/// Infers the columns of a file from a sample of its records.
fn infer_columns(context: &Context, bind_data: &BindData) -> Result<Vec<(String, LogicalType)>> {
    let options = &bind_data.options;
    let limit = options.sample_size.unwrap_or(usize::MAX);
    let record_type = infer_record_type(context, bind_data, limit)?;
    let factory = context.factory();
    let mut columns = Vec::new();
    for (name, ty) in record_columns(record_type, &options.mapping) {
        let logical_type = match options.column_types.iter().find(|(n, _)| n.eq_ignore_ascii_case(&name)) {
            Some((_, ty)) => ty.try_clone()?,
            None => logical_type_for(factory, &ty)?,
        };
        columns.push((name, logical_type));
    }
    for (name, _) in &options.column_types {
        if !columns.iter().any(|(n, _)| n.eq_ignore_ascii_case(name)) {
            return Err(Error::invalid_input(format!(
                "XML: column_types names \"{name}\", which \"{}\" does not have",
                bind_data.path
            )));
        }
    }
    Ok(columns)
}

//===--------------------------------------------------------------------===//
// Scan
//===--------------------------------------------------------------------===//

/// What an output column is filled with.
#[derive(Clone, Copy)]
enum Output {
    /// The field of the record builder with this index.
    Field(usize),
    /// The text of a record that could not be read.
    CorruptRecord,
    FileRowNumber,
}

/// How many ranges of a decoded stream threads may take beyond the first one not checked yet.
const MAX_RANGES_AHEAD: u64 = 48;

/// A file split into byte ranges, which the threads cut into records themselves.
struct ParallelScan {
    plan: ParallelPlan,
    input: Arc<RangeInput>,
    /// The number of ranges, when the size of the data is known.
    ranges: Option<u64>,
    range_size: u64,
    next_range: Mutex<u64>,
    validator: Mutex<RangeValidator>,
    /// Records ranges missed, for any thread to produce.
    repairs: Mutex<Vec<Batch>>,
    pool: Arc<BufferPool>,
    /// Set when a thread stops with a range it did not finish (the query was cancelled, or needs no more rows):
    /// the ranges will never all be checked, so threads must not wait for that.
    abandoned: Arc<AtomicBool>,
    /// With file row numbers: the ranges are numbered one after the other, each once the one before is.
    numbering: Option<Mutex<Numbering>>,
}

/// How far the ranges of a scan with file row numbers are numbered.
#[derive(Default)]
struct Numbering {
    /// The next range to number.
    frontier: u64,
    /// Where the next record starts, as the ranges numbered so far found it.
    expected: Option<u64>,
    /// The records of the ranges numbered so far.
    records: u64,
}

impl ParallelScan {
    /// The first range that is not checked (or numbered) yet.
    fn frontier(&self) -> u64 {
        match &self.numbering {
            Some(numbering) => lock(numbering).frontier,
            None => lock(&self.validator).frontier(),
        }
    }

    fn bounds(&self, range: u64) -> (u64, u64) {
        let start = self.plan.first_offset + range * self.range_size;
        (start, (start + self.range_size).min(self.input.size().unwrap_or(u64::MAX)))
    }
}

pub struct GlobalState {
    source: Mutex<RecordSource>,
    parallel: Option<ParallelScan>,
    spec: StructSpec,
    outputs: Vec<Output>,
    /// Bytes of the file read so far, for progress.
    consumed: Arc<AtomicU64>,
    /// The first error a thread ran into, reported by all of them.
    failed: Mutex<Option<String>>,
}

pub struct LocalState {
    /// A range claimed in a parallel scan, not split yet.
    range: Option<u64>,
    batch: Option<Batch>,
    /// The range of a parallel scan being parsed, which is cut into records as it goes.
    lazy: Option<(u64, LazyRange)>,
    next_record: usize,
    builder: StructBuilder,
    /// Scratch space for validating records.
    validation: Document,
    /// The file row number of each output row.
    row_numbers: Vec<i64>,
    /// For each output row, the record when it could not be read (with a corrupt record column).
    corrupt: Vec<Option<(u32, u32)>>,
    /// The abandoned flag of a parallel scan.
    abandoned: Option<Arc<AtomicBool>>,
}

impl Drop for LocalState {
    fn drop(&mut self) {
        let unfinished = self.range.is_some() || self.lazy.as_ref().is_some_and(|(_, lazy)| !lazy.is_done());
        if let (true, Some(abandoned)) = (unfinished, &self.abandoned) {
            abandoned.store(true, Ordering::Relaxed);
        }
    }
}

struct XmlScan {
    objects: bool,
}

fn required<T>(state: Option<T>, what: &str) -> Result<T> {
    state.ok_or_else(|| Error::internal(format!("XML: the scan has no {what}")))
}

impl TableFunctionCallbacks for XmlScan {
    type BindData = BindData;
    type GlobalState = GlobalState;
    type LocalState = LocalState;

    fn bind(
        &self,
        context: &Context,
        arguments: Vec<BindArgument>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<BindData> {
        let factory = context.factory();
        let file = required(arguments.first().and_then(|a| a.value.as_ref()), "constant file argument")?;
        let options = ReadOptions::from_arguments(factory, &arguments, self.objects)?;
        let (path, file, size) = open_file(context, file)?;
        let validator = match &options.row_validation_xsd {
            Some(xsd) => Some(Arc::new(row_validator(context, &options, xsd)?)),
            None => None,
        };
        let mut bind_data = BindData { path, file, size, options: Arc::new(options), columns: Vec::new(), validator };
        bind_data.columns = if self.objects {
            vec![("xml".to_string(), factory.varchar()?)]
        } else if let Some(column) = &bind_data.options.mapping.single_variant_column {
            if factory.parse_type("JSON").is_err() {
                return Err(Error::invalid_input(
                    "XML: single_variant_column needs the json extension; LOAD json first",
                ));
            }
            vec![(column.clone(), factory.parse_type("VARIANT")?)]
        } else if let Some(columns) = &bind_data.options.columns {
            columns.iter().map(|(n, t)| Ok((n.clone(), t.try_clone()?))).collect::<Result<_>>()?
        } else if let Some(xsd) = &bind_data.options.xsd {
            xsd_columns(context, &bind_data, xsd)?
        } else if !bind_data.options.auto_detect {
            return Err(Error::invalid_input("XML: auto_detect = false needs the columns parameter"));
        } else {
            infer_columns(context, &bind_data)?
        };
        // Columns read from the data, which the wildcard and corrupt record columns must not take over
        let found_in_data = if bind_data.options.columns.is_none() && !self.objects {
            bind_data.options.mapping.single_variant_column.is_none()
        } else {
            false
        };
        let taken = |name: &str, columns: &[(String, LogicalType)], option: &str| -> Result<()> {
            if found_in_data && columns.iter().any(|(n, _)| n.eq_ignore_ascii_case(name)) {
                return Err(Error::invalid_input(format!(
                    "XML: the records have a field \"{name}\", which {option} would hide; choose another name, or \
                     declare the columns"
                )));
            }
            Ok(())
        };
        if let Some(wildcard) = &bind_data.options.mapping.wildcard_column {
            taken(wildcard, &bind_data.columns, "wildcard_column")?;
        }
        if let Some(corrupt) = &bind_data.options.corrupt_record_column {
            taken(corrupt, &bind_data.columns, "corrupt_record_column")?;
        }
        if bind_data.columns.is_empty() {
            // No records, or only empty ones: one column for their text
            bind_data.columns.push((bind_data.options.mapping.value_tag.clone(), factory.varchar()?));
        }
        if let Some(wildcard) = &bind_data.options.mapping.wildcard_column {
            if !bind_data.columns.iter().any(|(n, _)| n == wildcard) {
                bind_data.columns.push((wildcard.clone(), factory.varchar()?));
            }
        }
        if let Some(corrupt) = &bind_data.options.corrupt_record_column {
            match bind_data.columns.iter().find(|(n, _)| n.eq_ignore_ascii_case(corrupt)) {
                Some((_, ty)) if ty.id() != LogicalTypeId::Varchar => {
                    return Err(Error::invalid_input(format!(
                        "XML: the corrupt record column \"{corrupt}\" must be a VARCHAR"
                    )));
                }
                Some(_) => {}
                None => bind_data.columns.push((corrupt.clone(), factory.varchar()?)),
            }
        }
        for (name, logical_type) in &bind_data.columns {
            bind_handle.add_result_column(name, logical_type)?;
        }
        Ok(bind_data)
    }

    fn init_global_state(
        &self,
        bind_data: &BindData,
        _context: &Context,
        column_data: InitColumnData<'_>,
    ) -> Result<(Option<GlobalState>, Option<usize>)> {
        let mut projection = Vec::new();
        let mut outputs = Vec::new();
        for index in 0..column_data.count()? {
            outputs.push(match column_data.scan_column(index)? {
                ScanColumn::Declared(column) if is_corrupt_column(bind_data, column) => Output::CorruptRecord,
                ScanColumn::Declared(column) => {
                    projection.push(column);
                    Output::Field(projection.len() - 1)
                }
                ScanColumn::Virtual(VirtualColumn::FileRowNumber) => Output::FileRowNumber,
            });
        }
        if bind_data.options.skips_bad_records() {
            // Whether a record is bad depends on all of its columns, read or not
            for column in 0..bind_data.columns.len() {
                if !is_corrupt_column(bind_data, column) && !projection.contains(&column) {
                    projection.push(column);
                }
            }
        }
        let spec = record_spec(&bind_data.columns, &projection, &bind_data.options.mapping)?;
        let consumed = Arc::new(AtomicU64::new(0));
        let source = open_source(bind_data, consumed.clone())?;
        // A thread per batch of the file, as far as its size tells
        let batches = (bind_data.size as usize / bind_data.options.buffer_size.max(1)) + 1;
        let options = &bind_data.options;
        let wants_row_numbers = outputs.iter().any(|o| matches!(o, Output::FileRowNumber));
        let range_size = options.buffer_size as u64;
        let parallel = if options.parallel {
            let in_place = reads_in_place(
                &bind_data.file,
                bind_data.size,
                &bind_data.path,
                options.compression,
                options.encoding.as_deref(),
            );
            // A compressed file decodes to several times its size
            let large = bind_data.size >= if in_place { 2 * range_size } else { range_size / 4 };
            let plan = if large {
                plan_parallel(
                    &options.selector,
                    options.mapping.ignore_namespaces,
                    open_source(bind_data, Arc::new(AtomicU64::new(0)))?,
                )
            } else {
                None
            };
            match plan {
                Some(plan) if in_place => {
                    Some((plan, RangeInput::File { file: bind_data.file.clone(), size: bind_data.size }))
                }
                Some(plan) => {
                    let reader = FileReader::new(bind_data.file.clone(), bind_data.size, consumed.clone());
                    let stream =
                        open_stream(reader, &bind_data.path, options.compression, options.encoding.as_deref())?;
                    Some((plan, RangeInput::Stream(DecodedStream::new(stream, range_size as usize))))
                }
                None => None,
            }
        } else {
            None
        };
        let parallel = parallel.map(|(plan, input)| ParallelScan {
            ranges: input.size().map(|size| (size - plan.first_offset).div_ceil(range_size)),
            input: Arc::new(input),
            plan,
            range_size,
            next_range: Mutex::new(0),
            validator: Mutex::new(RangeValidator::default()),
            repairs: Mutex::new(Vec::new()),
            pool: Arc::new(BufferPool::default()),
            abandoned: Arc::new(AtomicBool::new(false)),
            numbering: wants_row_numbers.then(|| Mutex::new(Numbering::default())),
        });
        let global_state =
            GlobalState { source: Mutex::new(source), parallel, spec, outputs, consumed, failed: Mutex::new(None) };
        Ok((Some(global_state), Some(batches.min(256))))
    }

    fn init_local_state(
        &self,
        _bind_data: &BindData,
        global_state: Option<&GlobalState>,
        _context: &Context,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<LocalState>> {
        let global_state = required(global_state, "global state")?;
        Ok(Some(LocalState {
            range: None,
            batch: None,
            lazy: None,
            next_record: 0,
            builder: StructBuilder::new(&global_state.spec),
            validation: Document::default(),
            row_numbers: Vec::new(),
            corrupt: Vec::new(),
            abandoned: global_state.parallel.as_ref().map(|p| p.abandoned.clone()),
        }))
    }

    fn exec(
        &self,
        bind_data: &BindData,
        global_state: Option<&GlobalState>,
        local_state: Option<&mut LocalState>,
        context: &Context,
        output: DataChunk<'_>,
        _column_info: ExecColumnInfo<'_>,
    ) -> Result<()> {
        let global_state = required(global_state, "global state")?;
        let local = required(local_state, "local state")?;
        if let Some(range) = local.range.take() {
            let parallel = required(global_state.parallel.as_ref(), "parallel split")?;
            if parallel.numbering.is_some() {
                local.batch = open_numbered_range(bind_data, global_state, parallel, range)?;
                local.next_record = 0;
                if local.batch.is_none() {
                    return Ok(());
                }
            } else {
                local.lazy = open_parallel_range(bind_data, global_state, parallel, range)?.map(|lazy| (range, lazy));
                if local.lazy.is_none() {
                    return Ok(());
                }
            }
        }
        let capacity = output.capacity()?;
        let options = &bind_data.options;
        local.builder.truncate(0);
        local.row_numbers.clear();
        local.corrupt.clear();
        let convert = ConvertContext {
            factory: context.factory(),
            date_format: options.date_format.as_ref(),
            timestamp_format: options.timestamp_format.as_ref(),
        };
        let spec = &global_state.spec;
        let mut rows =
            Rows { builder: &mut local.builder, row_numbers: &mut local.row_numbers, corrupt: &mut local.corrupt };
        let data: &[u8] = if let Some((range, lazy)) = local.lazy.as_mut() {
            let entities = lazy.entities.clone();
            let mut parser = RecordParser::new(&options.mapping, &entities, convert);
            let source = |error| fail(global_state, source_error(&bind_data.path, error).raw_message);
            let was_done = lazy.is_done();
            let parsed = (|| -> Result<()> {
                while rows.builder.len < capacity {
                    let Some(start) = lazy.next_start().map_err(source)? else { break };
                    let offset = lazy.base + start as u64;
                    loop {
                        let rows_before = rows.builder.len;
                        let parsed = if self.objects {
                            element_end(&lazy.data, start)
                                .map_err(RecordError::Malformed)
                                .map(|end| end.map(|e| e - start))
                        } else {
                            parser.parse_record(&lazy.data[start..], 0, spec, rows.builder).map(Some)
                        };
                        match parsed {
                            Ok(Some(len)) => {
                                let end = start + len;
                                let record = &lazy.data[start..end];
                                let result = check_size(record, options.max_record_size)
                                    .and_then(|()| check_utf8(record))
                                    .and_then(|()| check_object(self.objects || options.skips_bad_records(), record))
                                    .and_then(|()| validate(bind_data, record, &mut local.validation));
                                if result.is_ok() && self.objects {
                                    if let Some(Builder::Str(strings)) = rows.builder.fields.first_mut() {
                                        strings.push(record);
                                    }
                                    rows.builder.len += 1;
                                }
                                rows.finish(bind_data, result, rows_before, start, end, offset, None)?;
                                lazy.pos = end;
                                break;
                            }
                            Ok(None) | Err(_) => {
                                rows.builder.truncate(rows_before);
                                // The end of the record, to skip it, or more of the file when it is cut off
                                match element_end(&lazy.data, start) {
                                    Ok(Some(end)) => {
                                        let error = match parsed {
                                            Err(error) => error,
                                            Ok(_) => unreachable!("an element with an end was cut off"),
                                        };
                                        rows.finish(bind_data, Err(error), rows_before, start, end, offset, None)?;
                                        lazy.pos = end;
                                        break;
                                    }
                                    Ok(None) if lazy.grow().map_err(source)? => continue,
                                    _ if options.skips_bad_records() => {
                                        // The rest of the file cannot be split into records
                                        lazy.finish();
                                        return Ok(());
                                    }
                                    Ok(None) => {
                                        let error =
                                            xml_format::XmlError::new(0, "unexpected end of input inside a record");
                                        return Err(record_error(
                                            bind_data,
                                            offset,
                                            None,
                                            RecordError::Malformed(error),
                                        ));
                                    }
                                    Err(error) => {
                                        return Err(record_error(
                                            bind_data,
                                            offset,
                                            None,
                                            RecordError::Malformed(error),
                                        ))
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(())
            })();
            if let Err(error) = parsed {
                let parallel = required(global_state.parallel.as_ref(), "parallel split")?;
                return Err(confirm_range_error(bind_data, global_state, parallel, *range, lazy, was_done, error));
            }
            if lazy.is_done() && !was_done {
                let parallel = required(global_state.parallel.as_ref(), "parallel split")?;
                check_range(bind_data, global_state, parallel, *range, lazy.outcome())?;
            }
            &lazy.data
        } else {
            let Some(batch) = local.batch.as_ref() else { return Ok(()) };
            let mut parser = RecordParser::new(&options.mapping, &batch.entities, convert);
            while local.next_record < batch.records.len() && rows.builder.len < capacity {
                let index = local.next_record;
                local.next_record += 1;
                let (start, end) = batch.records[index];
                let record = &batch.data[start as usize..end as usize];
                let offset = batch.base_offset + start as u64;
                let rows_before = rows.builder.len;
                let result = check_size(record, options.max_record_size).and_then(|()| {
                    check_utf8(record)?;
                    check_object(self.objects || options.skips_bad_records(), record)?;
                    validate(bind_data, record, &mut local.validation)?;
                    if self.objects {
                        if let Some(Builder::Str(strings)) = rows.builder.fields.first_mut() {
                            strings.push(record);
                        }
                        rows.builder.len += 1;
                        Ok(())
                    } else {
                        parser.parse_record(record, 0, spec, rows.builder).map(|_| ())
                    }
                });
                let number = batch.first_record.map(|first| first + index as u64);
                rows.finish(bind_data, result, rows_before, start as usize, end as usize, offset, number)?;
            }
            &batch.data
        };
        let rows = local.builder.len;
        for (column, out) in global_state.outputs.iter().enumerate() {
            let mut vector = output.vector(column)?;
            match out {
                Output::Field(field) => local.builder.fields[*field].flush(context.factory(), &mut vector)?,
                Output::CorruptRecord => {
                    let mut writer = vector.string_writer(rows)?;
                    for entry in &local.corrupt {
                        match entry {
                            Some((start, end)) => writer.write_value(&data[*start as usize..*end as usize])?,
                            None => writer.write_null()?,
                        }
                    }
                }
                Output::FileRowNumber => {
                    let mut writer = vector.flat_writer::<i64>(rows)?;
                    for &number in &local.row_numbers {
                        writer.write_value(number);
                    }
                }
            }
        }
        output.set_size(rows)?;
        if rows == 0 {
            if local.lazy.as_ref().is_some_and(|(_, lazy)| !lazy.is_done()) {
                return Err(Error::internal("XML: no progress in a range"));
            }
            if local.batch.as_ref().is_some_and(|batch| local.next_record < batch.records.len()) {
                return Err(Error::internal("XML: no progress in a batch"));
            }
            // The batch or range is exhausted (or held only records that were skipped)
            local.batch = None;
            local.lazy = None;
        }
        Ok(())
    }

    fn progress(
        &self,
        bind_data: &BindData,
        global_state: Option<&GlobalState>,
        _context: &Context,
    ) -> Result<Option<f64>> {
        Ok(global_state.map(|g| {
            if bind_data.size == 0 {
                1.0
            } else {
                (g.consumed.load(Ordering::Relaxed) as f64 / bind_data.size as f64).min(1.0)
            }
        }))
    }
}

fn fail(global_state: &GlobalState, message: String) -> Error {
    *lock(&global_state.failed) = Some(message.clone());
    Error::invalid_input(message)
}

/// Opens a range of a parallel scan; `None` when no record starts in it.
fn open_parallel_range(
    bind_data: &BindData,
    global_state: &GlobalState,
    parallel: &ParallelScan,
    range: u64,
) -> Result<Option<LazyRange>> {
    let (start, end) = parallel.bounds(range);
    let opened = LazyRange::open(
        &parallel.input,
        &parallel.plan,
        start,
        end,
        range == 0,
        bind_data.options.max_record_size,
        &parallel.pool,
    );
    if parallel.input.size().is_some() {
        // A decoded stream counts what it reads itself
        global_state.consumed.fetch_add(end - start, Ordering::Relaxed);
    }
    match opened {
        Ok(Ok(lazy)) => Ok(Some(lazy)),
        Ok(Err(outcome)) => {
            check_range(bind_data, global_state, parallel, range, outcome)?;
            Ok(None)
        }
        Err(error) => Err(fail(global_state, source_error(&bind_data.path, error).raw_message)),
    }
}

/// Splits a range of a scan with file row numbers into records, and numbers them once the ranges before are: when
/// the range did not start where the one before says its next record starts, it is split again from there.
fn open_numbered_range(
    bind_data: &BindData,
    global_state: &GlobalState,
    parallel: &ParallelScan,
    range: u64,
) -> Result<Option<Batch>> {
    let numbering = required(parallel.numbering.as_ref(), "numbering")?;
    let (start, end) = parallel.bounds(range);
    let max_record_size = bind_data.options.max_record_size;
    let lenient = bind_data.options.skips_bad_records();
    let split = |from: u64, exact: bool| {
        split_range(&parallel.input, &parallel.plan, from, end, exact, lenient, max_record_size, &parallel.pool, range)
    };
    // Split ahead of the turn: usually the range did start at a record
    let speculative = split(start, range == 0);
    if parallel.input.size().is_some() {
        global_state.consumed.fetch_add(end - start, Ordering::Relaxed);
    }
    loop {
        if lock(numbering).frontier == range {
            break;
        }
        if let Some(message) = lock(&global_state.failed).as_ref() {
            return Err(Error::invalid_input(message.clone()));
        }
        if parallel.abandoned.load(Ordering::Relaxed) {
            return Ok(None);
        }
        std::thread::sleep(std::time::Duration::from_micros(50));
    }
    let mut numbering = lock(numbering);
    let expected = numbering.expected;
    let split = match (range, expected) {
        (0, _) => speculative,
        // The next record starts in this range
        (_, Some(expected)) if expected < end => match speculative {
            Ok((batch, outcome)) if outcome.first == Some(expected) => Ok((batch, outcome)),
            _ => split(expected, true),
        },
        // The records of the ranges before reach past this one, or have ended
        _ => Ok((None, RangeOutcome { first: None, next: expected })),
    };
    let (mut batch, outcome) = match split {
        Ok(split) => split,
        // As in a sequential scan: the rest of the file cannot be split into records
        Err(SourceError::Malformed { .. }) if bind_data.options.skips_bad_records() => {
            (None, RangeOutcome { first: None, next: None })
        }
        Err(error) => return Err(fail(global_state, source_error(&bind_data.path, error).raw_message)),
    };
    if let Some(batch) = batch.as_mut() {
        batch.first_record = Some(numbering.records);
        numbering.records += batch.records.len() as u64;
    }
    numbering.expected = outcome.next;
    numbering.frontier += 1;
    let (frontier, _) = parallel.bounds(numbering.frontier);
    drop(numbering);
    parallel.input.release(frontier.saturating_sub(1 << 16));
    Ok(batch)
}

/// An error reading a record of a parallel range may come from the range having started inside a record: finds the
/// rest of the record starts of the range, and waits for the ranges before to be checked, to report that instead.
fn confirm_range_error(
    bind_data: &BindData,
    global_state: &GlobalState,
    parallel: &ParallelScan,
    range: u64,
    lazy: &mut LazyRange,
    checked: bool,
    error: Error,
) -> Error {
    if error.is_interrupt() {
        return error;
    }
    if let Some(message) = lock(&global_state.failed).as_ref() {
        // The split failed: errors of ranges that may have started inside records are moot
        return Error::invalid_input(message.clone());
    }
    // A range is checked once it is cut into records, which the error may have stopped before, or come right after
    if !checked {
        while !lazy.is_done() {
            match lazy.next_start() {
                Ok(Some(start)) => match element_end(&lazy.data, start) {
                    Ok(Some(end)) => lazy.pos = end,
                    Ok(None) if matches!(lazy.grow(), Ok(true)) => lazy.pos = start,
                    _ => return error,
                },
                Ok(None) => break,
                Err(_) => return error,
            }
        }
        if let Err(split_error) = check_range(bind_data, global_state, parallel, range, lazy.outcome()) {
            return split_error;
        }
    }
    while parallel.frontier() <= range {
        if lock(&global_state.failed).is_some() || parallel.abandoned.load(Ordering::Relaxed) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_micros(200));
    }
    match lock(&global_state.failed).as_ref() {
        Some(message) => Error::invalid_input(message.clone()),
        None => error,
    }
}

/// Checks where a range of a parallel scan found records against its neighbours, reading what was missed again.
fn check_range(
    bind_data: &BindData,
    global_state: &GlobalState,
    parallel: &ParallelScan,
    range: u64,
    outcome: RangeOutcome,
) -> Result<()> {
    let ends = |r| parallel.bounds(r).1;
    let mut validator = lock(&parallel.validator);
    let mut checked = validator.add(range, outcome, ends);
    while let Err(mismatch) = checked {
        let end = ends(mismatch.range);
        let repaired = repair_range(
            &parallel.input,
            &parallel.plan,
            &mismatch,
            end,
            bind_data.options.max_record_size,
            &parallel.pool,
            mismatch.range,
        )
        .map_err(|error| fail(global_state, source_error(&bind_data.path, error).raw_message))?;
        let Some((missed, next)) = repaired else {
            let tag = String::from_utf8_lossy(&parallel.plan.tag);
            return Err(fail(
                global_state,
                format!(
                    "XML: \"{}\" could not be split in parallel near byte {}: <{tag} also appears inside comments, \
                     CDATA sections or other <{tag}> elements. Set parallel = false",
                    bind_data.path,
                    mismatch.outcome.first.unwrap_or(mismatch.expected)
                ),
            ));
        };
        if let Some(missed) = missed {
            lock(&parallel.repairs).push(missed);
        }
        checked = validator.resolve(next, ends);
    }
    // Ranges from the frontier on, and repairs, only read from there on (and a little before)
    let (frontier, _) = parallel.bounds(validator.frontier());
    parallel.input.release(frontier.saturating_sub(1 << 16));
    Ok(())
}

/// What became of a record that was read (or not), into the rows of a chunk.
struct Rows<'a> {
    builder: &'a mut StructBuilder,
    row_numbers: &'a mut Vec<i64>,
    corrupt: &'a mut Vec<Option<(u32, u32)>>,
}

impl Rows<'_> {
    /// Ends a record at `[start, end)` that took the rows from `rows_before` on.
    #[allow(clippy::too_many_arguments)]
    fn finish(
        &mut self,
        bind_data: &BindData,
        result: std::result::Result<(), RecordError>,
        rows_before: usize,
        start: usize,
        end: usize,
        offset: u64,
        number: Option<u64>,
    ) -> Result<()> {
        let options = &bind_data.options;
        let row_number = number.map_or(-1, |n| n as i64);
        match result {
            Ok(()) => {
                self.row_numbers.push(row_number);
                self.corrupt.push(None);
            }
            Err(_) if options.corrupt_record_column.is_some() => {
                self.builder.truncate(rows_before);
                self.builder.push_null();
                self.row_numbers.push(row_number);
                self.corrupt.push(Some((start as u32, end as u32)));
            }
            Err(error) => {
                self.builder.truncate(rows_before);
                if !options.ignore_errors {
                    return Err(record_error(bind_data, offset, number.map(|n| n + 1), error));
                }
            }
        }
        Ok(())
    }
}

/// Bounds each record, as the parallel scan reads whole ranges and so does not bound them as it reads.
/// Errors are at offsets within the record, which the error message adds the record's offset to.
fn check_size(record: &[u8], max_record_size: usize) -> std::result::Result<(), RecordError> {
    if record.len() <= max_record_size {
        return Ok(());
    }
    Err(RecordError::Malformed(xml_format::XmlError::new(
        0,
        format!("a record is larger than maximum_record_size ({max_record_size} bytes)"),
    )))
}

fn check_utf8(record: &[u8]) -> std::result::Result<(), RecordError> {
    if record.is_ascii() {
        return Ok(());
    }
    let Err(error) = std::str::from_utf8(record) else { return Ok(()) };
    Err(RecordError::Malformed(xml_format::XmlError::new(
        error.valid_up_to(),
        "invalid UTF-8 (set the encoding parameter if the file is not UTF-8)",
    )))
}

/// Checks that a record is well-formed throughout: as text, or when bad records are skipped, as reading only some
/// columns may not look at all of a record.
fn check_object(check: bool, record: &[u8]) -> std::result::Result<(), RecordError> {
    if check {
        xml_format::tokenizer::check_element(record).map_err(RecordError::Malformed)?;
    }
    Ok(())
}

/// Checks a record against `row_validation_xsd`.
fn validate(bind_data: &BindData, record: &[u8], scratch: &mut Document) -> std::result::Result<(), RecordError> {
    match &bind_data.validator {
        Some(validator) => validator.validate_record(record, scratch).map_err(RecordError::Invalid),
        None => Ok(()),
    }
}

fn is_corrupt_column(bind_data: &BindData, column: usize) -> bool {
    let corrupt = bind_data.options.corrupt_record_column.as_ref();
    corrupt.is_some_and(|c| c.eq_ignore_ascii_case(&bind_data.columns[column].0))
}

fn record_error(bind_data: &BindData, offset: u64, record: Option<u64>, error: RecordError) -> Error {
    let path = &bind_data.path;
    let record = match record {
        Some(number) => format!("record {number} of \"{path}\""),
        None => format!("a record of \"{path}\""),
    };
    match error {
        RecordError::Malformed(e) => Error::invalid_input(format!(
            "XML: {record} is not well-formed: {} (at byte {}); ignore_errors = true skips such records",
            e.message,
            offset + e.offset as u64
        )),
        RecordError::Invalid(message) => Error::invalid_input(format!(
            "XML: {record} (at byte {offset}) is not valid against the row_validation_xsd: {message}; \
             ignore_errors = true skips such records"
        )),
        RecordError::Convert { field, value, type_name, message } => {
            let mut value = value;
            if value.len() > 100 {
                let mut cut = 100;
                while !value.is_char_boundary(cut) {
                    cut -= 1;
                }
                value.truncate(cut);
                value.push_str("...");
            }
            let options = &bind_data.options;
            let declared = options.columns.is_some()
                || options.xsd.is_some()
                || options
                    .column_types
                    .iter()
                    .any(|(name, ty)| name.eq_ignore_ascii_case(&field) || declares(ty, &field));
            let hint = if declared {
                "Set ignore_errors = true to skip such records"
            } else {
                "Declare the column with column_types, raise sample_size so inference sees the value, or set ignore_errors = true"
            };
            Error::conversion(format!(
                "XML: {record} (at byte {offset}): could not convert \"{value}\" in field \"{field}\" to {type_name}{}. {hint}",
                message.map(|m| format!(" ({m})")).unwrap_or_default()
            ))
        }
    }
}

/// Whether a declared type has a field named `field`, at any depth: a value of the field has a declared type.
fn declares(logical_type: &LogicalType, field: &str) -> bool {
    match logical_type.id() {
        LogicalTypeId::Struct => logical_type.struct_children().is_ok_and(|children| {
            children.iter().any(|(name, child)| name.eq_ignore_ascii_case(field) || declares(child, field))
        }),
        LogicalTypeId::List => logical_type.list_child().is_ok_and(|child| declares(&child, field)),
        LogicalTypeId::Map => logical_type.map_value().is_ok_and(|value| declares(&value, field)),
        _ => false,
    }
}

impl TableClaimBatchCallbacks for XmlScan {
    fn claim_batch(
        &self,
        bind_data: &BindData,
        global_state: Option<&GlobalState>,
        local_state: Option<&mut LocalState>,
        _context: &Context,
    ) -> Result<bool> {
        let global_state = required(global_state, "global state")?;
        let local = required(local_state, "local state")?;
        local.batch = None;
        // A range that is done: whatever is claimed next replaces it
        local.lazy = None;
        if let Some(message) = lock(&global_state.failed).as_ref() {
            return Err(Error::invalid_input(message.clone()));
        }
        if let Some(parallel) = &global_state.parallel {
            loop {
                // Read before taking a repair: repairs are queued before the frontier moves past their range
                let frontier = parallel.frontier();
                if let Some(batch) = lock(&parallel.repairs).pop() {
                    local.batch = Some(batch);
                    local.next_record = 0;
                    return Ok(true);
                }
                if let Some(message) = lock(&global_state.failed).as_ref() {
                    return Err(Error::invalid_input(message.clone()));
                }
                if parallel.abandoned.load(Ordering::Relaxed) {
                    return Ok(false);
                }
                let mut next = lock(&parallel.next_range);
                let exhausted = match parallel.ranges {
                    Some(ranges) => *next >= ranges,
                    // A decoded stream is kept from the frontier on: do not run too far ahead of it
                    None if *next >= frontier + MAX_RANGES_AHEAD => {
                        drop(next);
                        std::thread::sleep(std::time::Duration::from_micros(200));
                        continue;
                    }
                    None => {
                        let (start, _) = parallel.bounds(*next);
                        parallel
                            .input
                            .ends_by(start)
                            .map_err(|error| fail(global_state, source_error(&bind_data.path, error).raw_message))?
                    }
                };
                if !exhausted {
                    local.range = Some(*next);
                    *next += 1;
                    return Ok(true);
                }
                if frontier >= *next {
                    // Every range is checked: no more repairs can come
                    return Ok(false);
                }
                // Ranges still being read may turn out to have missed records, and ending the scan of this thread
                // ends it for all of them
                drop(next);
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        }
        let mut source = lock(&global_state.source);
        match source.next_batch(usize::MAX) {
            Ok(Some(batch)) => {
                local.batch = Some(batch);
                local.next_record = 0;
                Ok(true)
            }
            Ok(None) => Ok(false),
            Err(error) => {
                if bind_data.options.skips_bad_records() && matches!(error, SourceError::Malformed { .. }) {
                    // The rest of the file cannot be split into records
                    return Ok(false);
                }
                let error = source_error(&bind_data.path, error);
                *lock(&global_state.failed) = Some(error.raw_message.clone());
                Err(error)
            }
        }
    }
}

fn register_single_file_function(ext: &Extension, factory: Factory, name: &str, objects: bool) -> Result<()> {
    let mut signature = SignatureBuilder::new().param(FunctionParameter::with_type("file", factory.any()?));
    for parameter in parameters(factory, objects)? {
        signature = signature.param(parameter);
    }
    TableFunctionBuilder::new(name, signature, XmlScan { objects })
        .with_projection_pushdown(true)
        .with_virtual_column(VirtualColumn::FileRowNumber)
        .with_claim_batch()
        .with_progress()
        .register(ext)
}

//===--------------------------------------------------------------------===//
// Replacement scan
//===--------------------------------------------------------------------===//

const EXTENSIONS: &[&str] = &[".xml", ".xml.gz", ".xml.zst", ".xml.bz2"];

/// Lets `SELECT * FROM 'file.xml'` resolve to `read_xml`.
fn replacement_scan(ext: &Extension, factory: Factory) -> Result<()> {
    let scan = ReplacementScan::new(factory).callback(|input| {
        let name = input.name()?;
        if name.part_count()? != 1 {
            return Ok(());
        }
        let path = name.part(0)?;
        let lower = path.to_lowercase();
        let Some(extension) = EXTENSIONS.iter().find(|e| lower.ends_with(*e)) else { return Ok(()) };
        input.set_function_name("read_xml")?;
        input.add_argument(&Value::varchar(input.context().factory(), &path)?)?;
        if !path.contains(['*', '?', '[']) {
            let base = path.rsplit(['/', '\\']).next().unwrap_or(&path);
            input.set_alias(&base[..base.len() - extension.len()])?;
        }
        Ok(())
    });
    ext.register_replacement_scan(scan)
}

/// Registers `read_xml` and `read_xml_objects`, the single-file functions they wrap, and the replacement scan.
pub fn register(ext: &Extension, factory: Factory) -> Result<()> {
    register_single_file_function(ext, factory, SINGLE_FILE_FUNCTION, false)?;
    register_single_file_function(ext, factory, SINGLE_FILE_OBJECTS_FUNCTION, true)?;
    MultiFileFunctionBuilder::new("read_xml", SINGLE_FILE_FUNCTION)
        .reader_type("XML")
        .file_extension("xml")
        .register(ext)?;
    MultiFileFunctionBuilder::new("read_xml_objects", SINGLE_FILE_OBJECTS_FUNCTION)
        .reader_type("XML")
        .file_extension("xml")
        .register(ext)?;
    replacement_scan(ext, factory)
}
