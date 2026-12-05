//! The options of the reading functions, from their named parameters.
use duckdb_ext::bind_arguments::BindArgument;
use duckdb_ext::context::Factory;
use duckdb_ext::logical_type::{LogicalType, LogicalTypeId};
use duckdb_ext::signature::{FunctionParameter, FunctionParameterKind};
use duckdb_ext::value::Value;
use duckdb_ext::{Error, Result};
use xml_format::infer::MappingOptions;
use xml_format::records::RecordSelector;
use xml_format::values::{InferTypes, StrpFormat};

use crate::source::Compression;

/// Default number of records schema inference reads.
pub const DEFAULT_SAMPLE_SIZE: i64 = 20480;
/// Default size of the reads a scan makes, which is also the size of the batches the threads parse.
pub const DEFAULT_BUFFER_SIZE: i64 = 4 << 20;
/// Default bound of a record.
pub const DEFAULT_MAX_RECORD_SIZE: i64 = 256 << 20;

/// The type of a named parameter.
#[derive(Clone, Copy)]
enum ParamType {
    Varchar,
    Boolean,
    BigInt,
    Any,
}

/// The named parameters of `read_xml`, in signature order.
const PARAMETERS: &[(&str, ParamType)] = &[
    ("row_tag", ParamType::Varchar),
    ("columns", ParamType::Any),
    ("column_types", ParamType::Any),
    ("auto_detect", ParamType::Boolean),
    ("sample_size", ParamType::BigInt),
    ("attribute_prefix", ParamType::Varchar),
    ("value_tag", ParamType::Varchar),
    ("exclude_attributes", ParamType::Boolean),
    ("ignore_namespaces", ParamType::Boolean),
    ("trim_whitespace", ParamType::Boolean),
    ("null_value", ParamType::Any),
    ("all_varchar", ParamType::Boolean),
    ("prefer_decimal", ParamType::Boolean),
    ("date_format", ParamType::Varchar),
    ("timestamp_format", ParamType::Varchar),
    ("ignore_errors", ParamType::Boolean),
    ("mode", ParamType::Varchar),
    ("corrupt_record_column", ParamType::Varchar),
    ("wildcard_column", ParamType::Varchar),
    ("single_variant_column", ParamType::Varchar),
    ("xsd", ParamType::Varchar),
    ("row_validation_xsd", ParamType::Varchar),
    ("encoding", ParamType::Varchar),
    ("compression", ParamType::Varchar),
    ("maximum_record_size", ParamType::BigInt),
    ("buffer_size", ParamType::BigInt),
    ("parallel", ParamType::Boolean),
];

/// The named parameters of `read_xml_objects`, which reads records as text.
const OBJECT_PARAMETERS: &[&str] = &[
    "row_tag",
    "ignore_namespaces",
    "ignore_errors",
    "row_validation_xsd",
    "encoding",
    "compression",
    "maximum_record_size",
    "buffer_size",
    "parallel",
];

fn param_type(factory: Factory, ty: ParamType) -> Result<LogicalType> {
    match ty {
        ParamType::Varchar => factory.varchar(),
        ParamType::Boolean => factory.boolean(),
        ParamType::BigInt => factory.bigint(),
        ParamType::Any => factory.any(),
    }
}

/// The parameters of a reading function, `objects` selecting those of `read_xml_objects`.
pub fn parameters(factory: Factory, objects: bool) -> Result<Vec<FunctionParameter>> {
    let mut out = Vec::new();
    for (name, ty) in PARAMETERS {
        if objects && !OBJECT_PARAMETERS.contains(name) {
            continue;
        }
        let logical_type = param_type(factory, *ty)?;
        // A NULL of type ANY cannot be made: an omitted ANY parameter is a VARCHAR NULL
        let default_type = match ty {
            ParamType::Any => factory.varchar()?,
            _ => param_type(factory, *ty)?,
        };
        let default = Value::null(factory, &default_type)?;
        out.push(
            FunctionParameter::with_type(*name, logical_type).kind(FunctionParameterKind::Named).default_value(default),
        );
    }
    Ok(out)
}

/// What the parameters say.
#[derive(Debug, Clone)]
pub struct ReadOptions {
    pub selector: RecordSelector,
    pub mapping: MappingOptions,
    /// Declared columns, which replace inference.
    pub columns: Option<Vec<(String, LogicalType)>>,
    /// Types overriding inferred ones, by column name.
    pub column_types: Vec<(String, LogicalType)>,
    /// An XML Schema file the columns are derived from.
    pub xsd: Option<String>,
    /// An XML Schema file records are validated against; invalid ones are bad records.
    pub row_validation_xsd: Option<String>,
    pub auto_detect: bool,
    /// Records inference reads; `None` for all of them.
    pub sample_size: Option<usize>,
    pub ignore_errors: bool,
    /// A column for the text of records that are malformed or do not convert, whose other columns are NULL.
    pub corrupt_record_column: Option<String>,
    pub encoding: Option<String>,
    pub compression: Compression,
    pub max_record_size: usize,
    pub buffer_size: usize,
    /// Whether threads may split an uncompressed file themselves.
    pub parallel: bool,
    pub date_format: Option<StrpFormat>,
    pub timestamp_format: Option<StrpFormat>,
}

fn varchar(value: &Value) -> Result<String> {
    value.as_string()
}

fn non_negative(name: &str, value: i64) -> Result<usize> {
    usize::try_from(value).map_err(|_| Error::invalid_input(format!("XML: {name} must not be negative")))
}

/// `{'name': 'TYPE', ...}` (a STRUCT of type names) or a MAP of the same, as (name, type) pairs.
fn column_list(factory: Factory, name: &str, value: &Value) -> Result<Vec<(String, LogicalType)>> {
    let ty = value.type_()?;
    let pairs: Vec<(String, Value)> = match ty.id() {
        LogicalTypeId::Struct => {
            let names = ty.struct_children()?;
            names.into_iter().map(|(n, _)| n).zip(value.children()?).collect()
        }
        LogicalTypeId::Map => {
            let mut pairs = Vec::new();
            for entry in value.children()? {
                let kv = entry.children()?;
                pairs.push((kv[0].as_string()?, kv[1].clone_value(factory)?));
            }
            pairs
        }
        _ => {
            return Err(Error::invalid_input(format!(
            "XML: {name} must be a STRUCT of column names to type names, e.g. {{'id': 'INTEGER', 'name': 'VARCHAR'}}"
        )))
        }
    };
    let mut out = Vec::with_capacity(pairs.len());
    for (column, type_value) in pairs {
        if type_value.is_null() {
            return Err(Error::invalid_input(format!("XML: the type of column \"{column}\" in {name} is NULL")));
        }
        let type_name = type_value.as_string()?;
        let logical_type = factory
            .parse_type(&type_name)
            .map_err(|e| Error::invalid_input(format!("XML: column \"{column}\" in {name}: {}", e.raw_message)))?;
        out.push((column, logical_type));
    }
    if out.is_empty() {
        return Err(Error::invalid_input(format!("XML: {name} needs at least one column")));
    }
    Ok(out)
}

trait CloneValue {
    fn clone_value(&self, factory: Factory) -> Result<Value>;
}

impl CloneValue for Value {
    fn clone_value(&self, factory: Factory) -> Result<Value> {
        self.cast(factory, &self.type_()?)
    }
}

impl ReadOptions {
    /// Whether a record that cannot be read is skipped (or kept as text) rather than an error.
    pub fn skips_bad_records(&self) -> bool {
        self.ignore_errors || self.corrupt_record_column.is_some()
    }

    /// Reads the options from the arguments of a bind; `arguments[0]` is the file.
    pub fn from_arguments(factory: Factory, arguments: &[BindArgument], objects: bool) -> Result<ReadOptions> {
        let mut options = ReadOptions {
            selector: RecordSelector::root_children(),
            mapping: MappingOptions::default(),
            columns: None,
            column_types: Vec::new(),
            xsd: None,
            row_validation_xsd: None,
            auto_detect: true,
            sample_size: Some(DEFAULT_SAMPLE_SIZE as usize),
            ignore_errors: false,
            corrupt_record_column: None,
            encoding: None,
            compression: Compression::Auto,
            max_record_size: DEFAULT_MAX_RECORD_SIZE as usize,
            buffer_size: DEFAULT_BUFFER_SIZE as usize,
            parallel: true,
            date_format: None,
            timestamp_format: None,
        };
        let names: Vec<&str> =
            PARAMETERS.iter().map(|(n, _)| *n).filter(|n| !objects || OBJECT_PARAMETERS.contains(n)).collect();
        let mut types = InferTypes::default();
        let mut mode = None;
        for name in names.iter() {
            let Some(argument) = arguments.iter().skip(1).find(|a| a.name.eq_ignore_ascii_case(name)) else { continue };
            let Some(value) = argument.value.as_ref() else {
                return Err(Error::invalid_input(format!("XML: {name} must be a constant")));
            };
            if value.is_null() {
                continue;
            }
            match *name {
                "row_tag" => {
                    options.selector = RecordSelector::parse(&varchar(value)?)
                        .map_err(|e| Error::invalid_input(format!("XML: row_tag: {e}")))?
                }
                "columns" => options.columns = Some(column_list(factory, name, value)?),
                "column_types" => options.column_types = column_list(factory, name, value)?,
                "auto_detect" => options.auto_detect = value.as_bool()?,
                "sample_size" => {
                    let size = value.as_i64()?;
                    options.sample_size = match size {
                        -1 => None,
                        0 => {
                            return Err(Error::invalid_input(
                                "XML: sample_size must be positive, or -1 for all records",
                            ))
                        }
                        n => Some(non_negative(name, n)?),
                    };
                }
                "attribute_prefix" => options.mapping.attribute_prefix = varchar(value)?,
                "value_tag" => {
                    options.mapping.value_tag = varchar(value)?;
                    if options.mapping.value_tag.is_empty() {
                        return Err(Error::invalid_input("XML: value_tag must not be empty"));
                    }
                }
                "exclude_attributes" => options.mapping.exclude_attributes = value.as_bool()?,
                "ignore_namespaces" => options.mapping.ignore_namespaces = value.as_bool()?,
                "trim_whitespace" => options.mapping.trim_whitespace = value.as_bool()?,
                "null_value" => {
                    let ty = value.type_()?;
                    options.mapping.null_values = if ty.id() == LogicalTypeId::List {
                        value
                            .children()?
                            .iter()
                            .filter(|v| !v.is_null())
                            .map(|v| v.as_string().map(String::into_bytes))
                            .collect::<Result<_>>()?
                    } else {
                        vec![value.as_string()?.into_bytes()]
                    };
                }
                "all_varchar" => types.all_varchar = value.as_bool()?,
                "prefer_decimal" => types.prefer_decimal = value.as_bool()?,
                // An empty format is the default, ISO 8601
                "date_format" if varchar(value)?.is_empty() => {}
                "date_format" => {
                    let format = StrpFormat::parse_format(&varchar(value)?)
                        .map_err(|e| Error::invalid_input(format!("XML: date_format: {e}")))?;
                    types.date_format = Some(format.clone());
                    options.date_format = Some(format);
                }
                // An empty format is the default, ISO 8601
                "timestamp_format" if varchar(value)?.is_empty() => {}
                "timestamp_format" => {
                    let format = StrpFormat::parse_format(&varchar(value)?)
                        .map_err(|e| Error::invalid_input(format!("XML: timestamp_format: {e}")))?;
                    types.timestamp_format = Some(format.clone());
                    options.timestamp_format = Some(format);
                }
                "ignore_errors" => options.ignore_errors = value.as_bool()?,
                "mode" => mode = Some(varchar(value)?.to_ascii_uppercase()),
                "corrupt_record_column" => {
                    let column = varchar(value)?;
                    if column.is_empty() {
                        return Err(Error::invalid_input("XML: corrupt_record_column must not be empty"));
                    }
                    options.corrupt_record_column = Some(column);
                }
                "wildcard_column" => {
                    let column = varchar(value)?;
                    if column.is_empty() {
                        return Err(Error::invalid_input("XML: wildcard_column must not be empty"));
                    }
                    options.mapping.wildcard_column = Some(column);
                }
                "single_variant_column" => {
                    let column = varchar(value)?;
                    if column.is_empty() {
                        return Err(Error::invalid_input("XML: single_variant_column must not be empty"));
                    }
                    options.mapping.single_variant_column = Some(column);
                }
                "xsd" => options.xsd = Some(varchar(value)?),
                "row_validation_xsd" => options.row_validation_xsd = Some(varchar(value)?),
                "encoding" => options.encoding = Some(varchar(value)?),
                "compression" => options.compression = Compression::parse(&varchar(value)?)?,
                "maximum_record_size" => options.max_record_size = non_negative(name, value.as_i64()?)?.max(1024),
                "parallel" => options.parallel = value.as_bool()?,
                "buffer_size" => options.buffer_size = non_negative(name, value.as_i64()?)?.clamp(4096, 1 << 30),
                _ => unreachable!("unknown parameter {name}"),
            }
        }
        options.mapping.types = types;
        // Spark's modes of handling records that cannot be read
        match mode.as_deref() {
            None | Some("FAILFAST") => {}
            Some("DROPMALFORMED") => options.ignore_errors = true,
            Some("PERMISSIVE") => {
                options.corrupt_record_column.get_or_insert_with(|| "_corrupt_record".to_string());
            }
            Some(other) => {
                return Err(Error::invalid_input(format!(
                    "XML: unknown mode '{other}', expected PERMISSIVE, DROPMALFORMED or FAILFAST"
                )))
            }
        }
        if options.corrupt_record_column.is_some()
            && options.corrupt_record_column.as_deref() == options.mapping.wildcard_column.as_deref()
        {
            return Err(Error::invalid_input("XML: corrupt_record_column and wildcard_column must differ"));
        }
        if options.mapping.single_variant_column.is_some()
            && (options.columns.is_some()
                || !options.column_types.is_empty()
                || options.mapping.wildcard_column.is_some())
        {
            return Err(Error::invalid_input(
                "XML: single_variant_column cannot be combined with columns, column_types or wildcard_column",
            ));
        }
        if options.xsd.is_some() && (options.columns.is_some() || options.mapping.single_variant_column.is_some()) {
            return Err(Error::invalid_input("XML: xsd cannot be combined with columns or single_variant_column"));
        }
        if options.columns.is_some() && !options.column_types.is_empty() {
            return Err(Error::invalid_input("XML: columns and column_types cannot be combined"));
        }
        Ok(options)
    }
}
