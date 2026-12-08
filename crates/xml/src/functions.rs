//! The XML scalar functions.
//!
//! * `xpath(xml, path)`, `xpath_string`, `xpath_boolean`, `xpath_number`/`xpath_double`, `xpath_float`,
//!   `xpath_long`/`xpath_bigint`, `xpath_int`, `xpath_short`, `xpath_exists`, `xpath_count`, as Spark and Hive have
//!   them: an XPath 1.0 expression evaluated against a document;
//! * `xml_extract(xml, path)`: the nodes an expression selects, as XML (what PostgreSQL's `xpath` returns);
//! * `xml_valid(xml)`: whether text is a well-formed document; `xml_valid(xml, xsd)` whether it is valid against an
//!   XML Schema, and `xml_validate(xml, xsd)` why it is not (NULL when it is);
//! * `from_xml(xml, schema)`: parses a document into a STRUCT of the given type, as `read_xml` reads a record;
//! * `xmltable(xml, row_path, columns)`: SQL/XML's XMLTABLE, see [`crate::xmltable`];
//! * `schema_of_xml(xml)`: the type `read_xml` would infer for a document;
//! * `xml_to_json(xml)`: a document as JSON;
//! * `to_xml(value [, row_tag])`: a value as XML;
//! * `xml_escape(text)`, `xml_unescape(text)`.
use std::fmt::Write as _;

use duckdb_ext::bind_arguments::BindArgument;
use duckdb_ext::context::{Context, Factory};
use duckdb_ext::extension::Extension;
use duckdb_ext::logical_type::{LogicalType, LogicalTypeId};
use duckdb_ext::scalar_function::{NullHandling, ScalarFunctionBuilder, ScalarFunctionCallbacks, ScalarInput};
use duckdb_ext::signature::{FunctionParameter, SignatureBuilder};
use duckdb_ext::value::Value;
use duckdb_ext::vector::{StringT, Vector};
use duckdb_ext::{Error, Result};
use xml_format::dom::{Document, NodeId, NodeKind, ParseOptions};
use xml_format::escape::{escape_attribute, escape_text, unescape, EntityMap};
use xml_format::infer::{finalize, Inferrer, MappingOptions, XmlType, MAX_DEPTH};
use xml_format::xpath::{string_of, to_boolean, to_number, to_string, write_xml, XPath, XValue};

use crate::builder::{Builder, ConvertContext, Strings, StructBuilder};
use crate::parser::RecordParser;
use crate::schema::{logical_type_for, spec_for_type, FieldSpec, Kind, Source, StructSpec};

fn invalid(message: impl Into<String>) -> Error {
    Error::invalid_input(message.into())
}

/// The constant value of argument `index`, if it is one.
fn constant(arguments: &[BindArgument], index: usize) -> Option<&Value> {
    arguments.get(index).and_then(|a| a.value.as_ref()).filter(|v| !v.is_null())
}

/// The length of a UTF-8 byte order mark at the start of `text`.
fn bom_length(text: &[u8]) -> usize {
    if text.starts_with(b"\xEF\xBB\xBF") {
        3
    } else {
        0
    }
}

/// XPath sees every text node, whitespace too, as its data model has them.
pub(crate) const XPATH_PARSE: ParseOptions = ParseOptions { ignore_namespaces: false, keep_whitespace_text: true };

fn parse_document<'d>(
    doc: &'d mut Document,
    text: &[u8],
    options: &ParseOptions,
    function: &str,
) -> Result<&'d Document> {
    doc.reparse(text, options).map_err(|e| invalid(format!("{function}: the XML is not well-formed: {e}")))?;
    Ok(doc)
}

//===--------------------------------------------------------------------===//
// XPath
//===--------------------------------------------------------------------===//

#[derive(Clone, Copy, PartialEq, Eq)]
enum XPathResult {
    Strings,
    Nodes,
    String,
    Boolean,
    Exists,
    Count,
    Double,
    Float,
    BigInt,
    Integer,
    SmallInt,
}

struct XPathFunction {
    name: &'static str,
    result: XPathResult,
}

struct XPathLocal {
    doc: Document,
    /// The last expression compiled for a non-constant path.
    cached: Option<(Vec<u8>, XPath)>,
    out: String,
}

fn compile(path: &str, function: &str) -> Result<XPath> {
    XPath::compile(path).map_err(|e| {
        let shown: String = path.chars().take(80).collect();
        let ellipsis = if shown.len() < path.len() { "..." } else { "" };
        invalid(format!("{function}: invalid XPath expression '{shown}{ellipsis}': {e}"))
    })
}

impl ScalarFunctionCallbacks for XPathFunction {
    type BindData = Option<XPath>;
    type LocalState = XPathLocal;

    fn bind(&self, _context: &Context, arguments: Vec<BindArgument>) -> Result<Option<XPath>> {
        match constant(&arguments, 1) {
            Some(path) => Ok(Some(compile(&path.as_string()?, self.name)?)),
            None => Ok(None),
        }
    }

    fn init(&self, _bind: &Option<XPath>, _context: &Context) -> Result<XPathLocal> {
        Ok(XPathLocal { doc: Document::default(), cached: None, out: String::new() })
    }

    fn exec(
        &self,
        bind: &Option<XPath>,
        local: &mut XPathLocal,
        context: &Context,
        input: ScalarInput<'_>,
        mut result: Vector<'_>,
    ) -> Result<()> {
        let count = input.row_count()?;
        let xml_vector = input.arg(0)?;
        let path_vector = input.arg(1)?;
        let xml = xml_vector.values::<StringT>()?;
        let paths = path_vector.values::<StringT>()?;
        let mut values: Vec<Option<XValue>> = Vec::with_capacity(count);
        let mut docs_ok = Vec::with_capacity(count);
        // Evaluate row by row, writing each result before the document is reused
        let mut strings = Strings::default();
        let mut list = match self.result {
            XPathResult::Strings | XPathResult::Nodes => Some(crate::builder::ListBuilder {
                child: Box::new(Builder::Str(Strings::default())),
                ..Default::default()
            }),
            _ => None,
        };
        let mut numbers: Vec<Option<f64>> = Vec::new();
        let mut booleans: Vec<Option<bool>> = Vec::new();
        for row in 0..count {
            let (Some(text), Some(path)) = (xml.get(row), paths.get(row)) else {
                values.push(None);
                docs_ok.push(false);
                match self.result {
                    XPathResult::Strings | XPathResult::Nodes => list.as_mut().unwrap().push_null(),
                    XPathResult::String => strings.push_null_value(),
                    XPathResult::Boolean | XPathResult::Exists => booleans.push(None),
                    _ => numbers.push(None),
                }
                continue;
            };
            let expression = match bind {
                Some(expression) => expression,
                None => {
                    if local.cached.as_ref().map(|(p, _)| p.as_slice()) != Some(path) {
                        let text = std::str::from_utf8(path)
                            .map_err(|_| invalid(format!("{}: the path is not UTF-8", self.name)))?;
                        local.cached = Some((path.to_vec(), compile(text, self.name)?));
                    }
                    &local.cached.as_ref().unwrap().1
                }
            };
            let doc = parse_document(&mut local.doc, text, &XPATH_PARSE, self.name)?;
            let value = expression
                .evaluate(doc, doc.root())
                .map_err(|e| invalid(format!("{}: evaluating the XPath expression failed: {e}", self.name)))?;
            match self.result {
                XPathResult::Strings | XPathResult::Nodes => {
                    let list = list.as_mut().unwrap();
                    list.open();
                    let Builder::Str(child) = list.child.as_mut() else { unreachable!() };
                    match &value {
                        XValue::NodeSet(nodes) => {
                            for node in nodes {
                                if self.result == XPathResult::Nodes {
                                    local.out.clear();
                                    write_xml(doc, node, &mut local.out);
                                    child.push(local.out.as_bytes());
                                } else {
                                    child.push(string_of(doc, node).as_bytes());
                                }
                            }
                        }
                        other => child.push(to_string(other, doc).as_bytes()),
                    }
                    list.close();
                }
                XPathResult::String => {
                    strings.push(to_string(&value, doc).as_bytes());
                }
                XPathResult::Boolean => booleans.push(Some(to_boolean(&value))),
                XPathResult::Exists => booleans.push(Some(match &value {
                    XValue::NodeSet(nodes) => !nodes.is_empty(),
                    other => to_boolean(other),
                })),
                XPathResult::Count => numbers.push(Some(match &value {
                    XValue::NodeSet(nodes) => nodes.len() as f64,
                    _ => 1.0,
                })),
                _ => {
                    let empty = matches!(&value, XValue::NodeSet(nodes) if nodes.is_empty());
                    let number = to_number(&value, doc);
                    // As in Spark: no match is zero, a match that is not a number NaN (zero for the integer
                    // results)
                    numbers.push(Some(if empty { 0.0 } else { number }));
                }
            }
        }
        match self.result {
            XPathResult::Strings | XPathResult::Nodes => {
                Builder::List(list.unwrap()).flush(context.factory(), &mut result)
            }
            XPathResult::String => Builder::Str(strings).flush(context.factory(), &mut result),
            XPathResult::Boolean | XPathResult::Exists => {
                let mut writer = result.flat_writer::<bool>(count)?;
                for value in booleans {
                    writer.write_option(value)?;
                }
                Ok(())
            }
            XPathResult::Count => {
                let mut writer = result.flat_writer::<i64>(count)?;
                for value in numbers {
                    writer.write_option(value.map(|v| v as i64))?;
                }
                Ok(())
            }
            XPathResult::Double => {
                let mut writer = result.flat_writer::<f64>(count)?;
                for value in numbers {
                    writer.write_option(value)?;
                }
                Ok(())
            }
            XPathResult::Float => {
                let mut writer = result.flat_writer::<f32>(count)?;
                for value in numbers {
                    writer.write_option(value.map(|v| v as f32))?;
                }
                Ok(())
            }
            XPathResult::BigInt => {
                let mut writer = result.flat_writer::<i64>(count)?;
                for value in numbers {
                    writer.write_option(value.and_then(integral))?;
                }
                Ok(())
            }
            XPathResult::Integer => {
                let mut writer = result.flat_writer::<i32>(count)?;
                for value in numbers {
                    writer.write_option(value.and_then(|v| i32::try_from(integral(v)?).ok()))?;
                }
                Ok(())
            }
            XPathResult::SmallInt => {
                let mut writer = result.flat_writer::<i16>(count)?;
                for value in numbers {
                    writer.write_option(value.and_then(|v| i16::try_from(integral(v)?).ok()))?;
                }
                Ok(())
            }
        }
    }
}

/// A number as an integer result: NaN is 0, a number out of range of an `i64` none.
fn integral(v: f64) -> Option<i64> {
    let v = if v.is_nan() { 0.0 } else { v.trunc() };
    // 2^63, i64::MAX as f64, is out of range
    (v >= i64::MIN as f64 && v < i64::MAX as f64).then_some(v as i64)
}

trait PushNull {
    fn push_null_value(&mut self);
}

impl PushNull for Strings {
    fn push_null_value(&mut self) {
        let mut builder = Builder::Str(std::mem::take(self));
        builder.push_null();
        let Builder::Str(s) = builder else { unreachable!() };
        *self = s;
    }
}

//===--------------------------------------------------------------------===//
// Unary text functions
//===--------------------------------------------------------------------===//

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextFunction {
    Valid,
    ToJson,
    SchemaOf,
    Escape,
    Unescape,
}

struct UnaryFunction {
    name: &'static str,
    kind: TextFunction,
}

struct UnaryLocal {
    doc: Document,
    out: String,
    /// The names of the types `schema_of_xml` inferred last: documents mostly share theirs.
    type_names: Vec<(XmlType, String)>,
}

/// Types whose names [`UnaryLocal`] keeps.
const TYPE_NAMES_KEPT: usize = 8;

/// Writes a JSON string literal.
fn json_string(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// An element as JSON: text for a text-only element, else an object of `@attributes`, children (arrays when
/// repeated) and `#text`. This is the convention of xmltodict and most XML-to-JSON tools.
fn element_json(doc: &Document, id: NodeId, out: &mut String, depth: usize) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(invalid("xml_to_json: elements are nested too deeply"));
    }
    let attributes: Vec<(&str, &str)> = doc.attributes(id).collect();
    let mut groups: Vec<(&str, Vec<NodeId>)> = Vec::new();
    let mut text = String::new();
    for child in doc.children(id) {
        match doc.kind(child) {
            NodeKind::Element => {
                let name = doc.name(child);
                match groups.iter_mut().find(|(n, _)| *n == name) {
                    Some((_, nodes)) => nodes.push(child),
                    None => groups.push((name, vec![child])),
                }
            }
            NodeKind::Text => text.push_str(doc.text(child)),
            _ => {}
        }
    }
    let text = text.trim_matches([' ', '\t', '\n', '\r']);
    if attributes.is_empty() && groups.is_empty() {
        if text.is_empty() {
            out.push_str("null");
        } else {
            json_string(text, out);
        }
        return Ok(());
    }
    out.push('{');
    let mut first = true;
    let mut separator = |out: &mut String| {
        if !first {
            out.push(',');
        }
        first = false;
    };
    for (name, value) in attributes {
        separator(out);
        json_string(&format!("@{name}"), out);
        out.push(':');
        json_string(value, out);
    }
    for (name, nodes) in groups {
        separator(out);
        json_string(name, out);
        out.push(':');
        if nodes.len() == 1 {
            element_json(doc, nodes[0], out, depth + 1)?;
        } else {
            out.push('[');
            for (i, node) in nodes.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                element_json(doc, *node, out, depth + 1)?;
            }
            out.push(']');
        }
    }
    if !text.is_empty() {
        separator(out);
        out.push_str("\"#text\":");
        json_string(text, out);
    }
    out.push('}');
    Ok(())
}

fn type_name(factory: Factory, ty: &XmlType) -> Result<String> {
    Ok(logical_type_for(factory, &finalize(ty.clone()))?.to_text())
}

/// [`type_name`], through the names of the types inferred before.
fn cached_type_name<'c>(factory: Factory, ty: &XmlType, cache: &'c mut Vec<(XmlType, String)>) -> Result<&'c str> {
    let index = match cache.iter().position(|(known, _)| known == ty) {
        Some(index) => index,
        None => {
            if cache.len() == TYPE_NAMES_KEPT {
                cache.remove(0);
            }
            cache.push((ty.clone(), type_name(factory, ty)?));
            cache.len() - 1
        }
    };
    Ok(&cache[index].1)
}

impl ScalarFunctionCallbacks for UnaryFunction {
    type BindData = ();
    type LocalState = UnaryLocal;

    fn bind(&self, _context: &Context, _arguments: Vec<BindArgument>) -> Result<()> {
        Ok(())
    }

    fn init(&self, _bind: &(), _context: &Context) -> Result<UnaryLocal> {
        Ok(UnaryLocal { doc: Document::default(), out: String::new(), type_names: Vec::new() })
    }

    fn exec(
        &self,
        _bind: &(),
        local: &mut UnaryLocal,
        context: &Context,
        input: ScalarInput<'_>,
        mut result: Vector<'_>,
    ) -> Result<()> {
        let count = input.row_count()?;
        let argument = input.arg(0)?;
        let texts = argument.values::<StringT>()?;
        if self.kind == TextFunction::Valid {
            let mut writer = result.flat_writer::<bool>(count)?;
            for row in 0..count {
                match texts.get(row) {
                    Some(text) => writer.write_value(
                        local.doc.reparse(text, &ParseOptions::default()).is_ok()
                            && xml_format::tokenizer::check_strict(text).is_ok(),
                    ),
                    None => writer.write_null()?,
                }
            }
            return Ok(());
        }
        let mut strings = Strings::default();
        for row in 0..count {
            let Some(text) = texts.get(row) else {
                strings.push_null_value();
                continue;
            };
            local.out.clear();
            match self.kind {
                TextFunction::ToJson => {
                    let doc = parse_document(&mut local.doc, text, &ParseOptions::default(), self.name)?;
                    let root = doc.document_element();
                    local.out.push('{');
                    json_string(doc.name(root), &mut local.out);
                    local.out.push(':');
                    element_json(doc, root, &mut local.out, 0)?;
                    local.out.push('}');
                }
                TextFunction::SchemaOf => {
                    let mut inferrer = Inferrer::new(MappingOptions::default());
                    let (entities, after) = crate::parser::doctype_entities(text)
                        .unwrap_or_else(|| (EntityMap::default(), bom_length(text)));
                    inferrer.add_record(&text[after..], &entities, after).map_err(|e| {
                        // The depth limit is not a well-formedness error
                        let what =
                            if e.message.contains("nested too deeply") { "" } else { "the XML is not well-formed: " };
                        invalid(format!("{}: {what}{e}", self.name))
                    })?;
                    let name = cached_type_name(context.factory(), &inferrer.record_type, &mut local.type_names)?;
                    local.out.push_str(name);
                }
                TextFunction::Escape => {
                    let mut out = Vec::with_capacity(text.len());
                    escape_attribute(text, &mut out);
                    crate::copy::check_representable(&out)?;
                    strings.push(&out);
                    continue;
                }
                TextFunction::Unescape => {
                    let value = unescape(text, None).map_err(|e| invalid(format!("{}: {e}", self.name)))?;
                    strings.push(&value);
                    continue;
                }
                TextFunction::Valid => unreachable!(),
            }
            strings.push(local.out.as_bytes());
        }
        Builder::Str(strings).flush(context.factory(), &mut result)
    }
}

//===--------------------------------------------------------------------===//
// xml_valid(xml, xsd), xml_validate(xml, xsd)
//===--------------------------------------------------------------------===//

/// Validation of documents against an XML Schema: whether they are valid, or why they are not.
struct XsdValidation {
    name: &'static str,
    /// `xml_validate`: the reason a document is invalid (NULL when it is valid), rather than a boolean.
    reason: bool,
}

struct XsdValidationLocal {
    doc: Document,
    /// The last schema compiled, which is usually the schema of every row.
    xsd: Vec<u8>,
    validator: Option<xml_format::validate::Validator>,
}

impl ScalarFunctionCallbacks for XsdValidation {
    type BindData = ();
    type LocalState = XsdValidationLocal;

    fn bind(&self, _context: &Context, _arguments: Vec<BindArgument>) -> Result<()> {
        Ok(())
    }

    fn init(&self, _bind: &(), _context: &Context) -> Result<XsdValidationLocal> {
        Ok(XsdValidationLocal { doc: Document::default(), xsd: Vec::new(), validator: None })
    }

    fn exec(
        &self,
        _bind: &(),
        local: &mut XsdValidationLocal,
        _context: &Context,
        input: ScalarInput<'_>,
        mut result: Vector<'_>,
    ) -> Result<()> {
        let count = input.row_count()?;
        let (xml_argument, xsd_argument) = (input.arg(0)?, input.arg(1)?);
        let (texts, xsds) = (xml_argument.values::<StringT>()?, xsd_argument.values::<StringT>()?);
        let mut outcomes = Vec::with_capacity(count);
        for row in 0..count {
            let (Some(text), Some(xsd)) = (texts.get(row), xsds.get(row)) else {
                outcomes.push(None);
                continue;
            };
            let validator = match &local.validator {
                Some(validator) if local.xsd == xsd => validator,
                _ => {
                    let validator = xml_format::validate::Validator::new(xsd, None)
                        .map_err(|e| invalid(format!("{}: {e}", self.name)))?;
                    local.xsd = xsd.to_vec();
                    local.validator.insert(validator)
                }
            };
            let outcome: std::result::Result<(), String> = validator.validate(text, &mut local.doc);
            outcomes.push(Some(outcome));
        }
        if self.reason {
            let mut writer = result.string_writer(count)?;
            for outcome in outcomes {
                match outcome {
                    Some(Err(reason)) => writer.write_str(&reason)?,
                    _ => writer.write_null()?,
                }
            }
        } else {
            let mut writer = result.flat_writer::<bool>(count)?;
            for outcome in outcomes {
                match outcome {
                    Some(outcome) => writer.write_value(outcome.is_ok()),
                    None => writer.write_null()?,
                }
            }
        }
        Ok(())
    }
}

//===--------------------------------------------------------------------===//
// schema_of_xsd
//===--------------------------------------------------------------------===//

/// `schema_of_xsd(xsd [, row_tag])`: the STRUCT type an XML Schema declares for the elements named `row_tag`.
struct SchemaOfXsd;

impl ScalarFunctionCallbacks for SchemaOfXsd {
    type BindData = ();
    type LocalState = ();

    fn bind(&self, _context: &Context, _arguments: Vec<BindArgument>) -> Result<()> {
        Ok(())
    }

    fn init(&self, _bind: &(), _context: &Context) -> Result<()> {
        Ok(())
    }

    fn exec(
        &self,
        _bind: &(),
        _local: &mut (),
        _context: &Context,
        input: ScalarInput<'_>,
        mut result: Vector<'_>,
    ) -> Result<()> {
        let count = input.row_count()?;
        let xsd_argument = input.arg(0)?;
        let xsds = xsd_argument.values::<StringT>()?;
        let tag_argument = if input.arg_count()? > 1 { Some(input.arg(1)?) } else { None };
        let tags = tag_argument.as_ref().map(|a| a.values::<StringT>()).transpose()?;
        let options = MappingOptions::default();
        let mut writer = result.string_writer(count)?;
        for row in 0..count {
            let Some(xsd) = xsds.get(row) else {
                writer.write_null()?;
                continue;
            };
            let tag = match &tags {
                Some(tags) => match tags.get(row) {
                    Some(tag) => Some(String::from_utf8_lossy(tag).into_owned()),
                    None => {
                        writer.write_null()?;
                        continue;
                    }
                },
                None => None,
            };
            let columns = xml_format::xsd::schema_columns(xsd, tag.as_deref(), &options)
                .map_err(|e| invalid(format!("schema_of_xsd: {e}")))?;
            writer.write_str(&xml_format::xsd::SchemaType::Struct(columns).to_sql())?;
        }
        Ok(())
    }
}

//===--------------------------------------------------------------------===//
// from_xml
//===--------------------------------------------------------------------===//

/// `from_xml(xml, schema)`: the schema is a type, `'STRUCT(a INTEGER, b VARCHAR[])'`, or just its fields,
/// `'a INTEGER, b VARCHAR[]'`.
struct FromXml;

fn schema_type(factory: Factory, arguments: &[BindArgument]) -> Result<LogicalType> {
    let Some(schema) = constant(arguments, 1) else {
        return Err(invalid("from_xml: the schema must be a constant VARCHAR, e.g. 'a INTEGER, b VARCHAR'"));
    };
    let text = schema.as_string()?;
    let trimmed = text.trim();
    let ty = if trimmed.eq_ignore_ascii_case("VARIANT") || trimmed.eq_ignore_ascii_case("JSON") {
        return factory.parse_type(&trimmed.to_ascii_uppercase());
    } else {
        // A whole type, else a list of fields (whose first name may well start with STRUCT)
        factory.parse_type(trimmed).or_else(|_| factory.parse_type(&format!("STRUCT({trimmed})")))
    }
    .map_err(|e| invalid(format!("from_xml: invalid schema '{text}': {}", e.raw_message)))?;
    if ty.id() != LogicalTypeId::Struct {
        return Err(invalid(format!("from_xml: the schema must be a STRUCT, VARIANT or JSON, not {}", ty.to_text())));
    }
    Ok(ty)
}

pub struct FromXmlBind {
    spec: StructSpec,
    /// The document as one VARIANT, the only field of `spec`.
    variant: bool,
    options: MappingOptions,
}

pub struct FromXmlLocal {
    builder: StructBuilder,
}

impl ScalarFunctionCallbacks for FromXml {
    type BindData = FromXmlBind;
    type LocalState = FromXmlLocal;

    fn return_type(&self, context: &Context, arguments: Vec<BindArgument>) -> Result<Option<LogicalType>> {
        Ok(Some(schema_type(context.factory(), &arguments)?))
    }

    fn bind(&self, context: &Context, arguments: Vec<BindArgument>) -> Result<FromXmlBind> {
        let ty = schema_type(context.factory(), &arguments)?;
        let options = MappingOptions::default();
        let spec = spec_for_type(&ty, &options)?;
        if matches!(spec.kind, Kind::Variant) {
            let field = FieldSpec { name: "variant".into(), source: Source::Record, spec };
            return Ok(FromXmlBind { spec: StructSpec::new(vec![field], &options), variant: true, options });
        }
        let Kind::Struct(spec) = spec.kind else { unreachable!() };
        Ok(FromXmlBind { spec: *spec, variant: false, options })
    }

    fn init(&self, bind: &FromXmlBind, _context: &Context) -> Result<FromXmlLocal> {
        Ok(FromXmlLocal { builder: StructBuilder::new(&bind.spec) })
    }

    fn exec(
        &self,
        bind: &FromXmlBind,
        local: &mut FromXmlLocal,
        context: &Context,
        input: ScalarInput<'_>,
        mut result: Vector<'_>,
    ) -> Result<()> {
        let count = input.row_count()?;
        let argument = input.arg(0)?;
        let texts = argument.values::<StringT>()?;
        local.builder.truncate(0);
        let entities = EntityMap::default();
        let convert = ConvertContext { factory: context.factory(), date_format: None, timestamp_format: None };
        let mut parser = RecordParser::new(&bind.options, &entities, convert);
        for row in 0..count {
            let Some(text) = texts.get(row) else {
                local.builder.push_null();
                continue;
            };
            let before = local.builder.len;
            let parsed = match crate::parser::doctype_entities(text) {
                Some((entities, after)) => RecordParser::new(
                    &bind.options,
                    &entities,
                    ConvertContext { factory: context.factory(), date_format: None, timestamp_format: None },
                )
                .parse_record(&text[after..], after, &bind.spec, &mut local.builder),
                None => {
                    let start = bom_length(text);
                    parser.parse_record(&text[start..], start, &bind.spec, &mut local.builder)
                }
            };
            if parsed.is_err() {
                // As Spark's permissive mode: a document that does not fit is NULL
                local.builder.truncate(before);
                local.builder.push_null();
            }
        }
        if bind.variant {
            return local.builder.fields[0].flush(context.factory(), &mut result);
        }
        local.builder.flush(context.factory(), &mut result)
    }
}

//===--------------------------------------------------------------------===//
// to_xml
//===--------------------------------------------------------------------===//

struct ToXml;

pub struct ToXmlBind {
    row_tag: String,
    options: MappingOptions,
}

/// Checks the names a value of type `ty` is written with, as [`value_xml`] would on each value: the fields of its
/// STRUCTs. The names of MAP keys and inside VARIANTs are only known from the values.
fn check_to_xml_names(ty: &LogicalType, options: &MappingOptions) -> Result<()> {
    match ty.id() {
        LogicalTypeId::Struct => {
            let prefix = options.attribute_prefix.as_str();
            for (field, field_type) in ty.struct_children()? {
                if field != options.value_tag {
                    let nested = crate::copy::is_nested(field_type.id());
                    match crate::copy::attribute_name(&field, prefix, nested) {
                        Some(attribute) if !crate::copy::is_xml_name(attribute) => {
                            return Err(invalid(format!(
                                "XML: '{attribute}' is not a valid XML name, for an attribute"
                            )))
                        }
                        Some(_) => {}
                        None if !crate::copy::is_xml_name(&field)
                            && field_type.id() != LogicalTypeId::Variant
                            && !crate::copy::is_json(&field_type) =>
                        {
                            return Err(invalid(format!("XML: '{field}' is not a valid XML name, for an element")))
                        }
                        None => {}
                    }
                }
                check_to_xml_names(&field_type, options)?;
            }
        }
        LogicalTypeId::List | LogicalTypeId::Array => check_to_xml_names(&ty.list_child()?, options)?,
        _ => {}
    }
    Ok(())
}

/// Writes `value` as the content of an element named `name` (or as repeated elements for a list).
/// The type of a value, that of the value inside for a VARIANT.
fn value_type(value: &Value) -> Result<LogicalType> {
    let ty = value.type_()?;
    if ty.id() == LogicalTypeId::Variant {
        return value.variant_to_value()?.type_();
    }
    Ok(ty)
}

/// Writes an element named `name` with fields: those with the attribute prefix (holding no nested value) as
/// attributes, the value tag as its text, the others as child elements.
fn element_with_fields(
    factory: Factory,
    name: &str,
    entries: &[(String, Value, bool)],
    options: &MappingOptions,
    null: Option<&str>,
    out: &mut Vec<u8>,
) -> Result<()> {
    out.push(b'<');
    out.extend_from_slice(name.as_bytes());
    let prefix = options.attribute_prefix.as_str();
    let mut attribute_fields = Vec::with_capacity(entries.len());
    for (field, field_value, _) in entries {
        let nested = !field_value.is_null() && crate::copy::is_nested(value_type(field_value)?.id());
        attribute_fields
            .push(field != &options.value_tag && crate::copy::attribute_name(field, prefix, nested).is_some());
    }
    for ((field, field_value, _), &is_attribute) in entries.iter().zip(&attribute_fields) {
        if is_attribute {
            let attribute = &field[prefix.len()..];
            if field_value.is_null() {
                continue;
            }
            if !crate::copy::is_xml_name(attribute) {
                return Err(invalid(format!("XML: '{attribute}' is not a valid XML name, for an attribute")));
            }
            out.push(b' ');
            out.extend_from_slice(attribute.as_bytes());
            out.extend_from_slice(b"=\"");
            escape_attribute(field_value.to_text()?.as_bytes(), out);
            out.push(b'"');
        }
    }
    let mut content = Vec::new();
    for ((field, field_value, is_list), &is_attribute) in entries.iter().zip(&attribute_fields) {
        if is_attribute {
            continue;
        }
        if field_value.is_null() && *is_list {
            // A NULL list stays omitted: an element holding `null` would read back as a list of one NULL
            continue;
        }
        if field == &options.value_tag {
            if !field_value.is_null() {
                escape_text(field_value.to_text()?.as_bytes(), &mut content);
            }
        } else {
            value_xml(factory, field, field_value, options, null, &mut content)?;
        }
    }
    if content.is_empty() {
        out.extend_from_slice(b"/>");
    } else {
        out.push(b'>');
        out.extend_from_slice(&content);
        out.extend_from_slice(b"</");
        out.extend_from_slice(name.as_bytes());
        out.push(b'>');
    }
    Ok(())
}

pub(crate) fn value_xml(
    factory: Factory,
    name: &str,
    value: &Value,
    options: &MappingOptions,
    null: Option<&str>,
    out: &mut Vec<u8>,
) -> Result<()> {
    if value.is_null() {
        // A NULL is left out, or an element holding the null text
        if let Some(null) = null {
            if !crate::copy::is_xml_name(name) {
                return Err(invalid(format!("XML: '{name}' is not a valid XML name, for an element")));
            }
            out.push(b'<');
            out.extend_from_slice(name.as_bytes());
            out.push(b'>');
            escape_text(null.as_bytes(), out);
            out.extend_from_slice(b"</");
            out.extend_from_slice(name.as_bytes());
            out.push(b'>');
        }
        return Ok(());
    }
    let ty = value.type_()?;
    if crate::copy::is_json(&ty) {
        // JSON is written as the VARIANT it converts to, as it is read
        let variant = value.cast(factory, &factory.parse_type("VARIANT")?)?;
        return value_xml(factory, name, &variant, options, null, out);
    }
    if ty.id() != LogicalTypeId::Variant && !crate::copy::is_xml_name(name) {
        return Err(invalid(format!("XML: '{name}' is not a valid XML name, for an element")));
    }
    match ty.id() {
        LogicalTypeId::Variant => {
            let inner = value.variant_to_value()?;
            if !inner.is_null() {
                value_xml(factory, name, &inner, options, null, out)?;
            }
        }
        LogicalTypeId::List | LogicalTypeId::Array => {
            for item in value.children()? {
                let item = if item.type_()?.id() == LogicalTypeId::Variant && !item.is_null() {
                    item.variant_to_value()?
                } else {
                    item
                };
                if matches!(item.type_()?.id(), LogicalTypeId::List | LogicalTypeId::Array) {
                    // A list of lists: each inner list in an element of its own
                    out.push(b'<');
                    out.extend_from_slice(name.as_bytes());
                    out.push(b'>');
                    match null.filter(|_| item.is_null()) {
                        Some(null) => escape_text(null.as_bytes(), out),
                        None => value_xml(factory, &options.array_element_name, &item, options, null, out)?,
                    }
                    out.extend_from_slice(b"</");
                    out.extend_from_slice(name.as_bytes());
                    out.push(b'>');
                } else {
                    value_xml(factory, name, &item, options, null, out)?;
                }
            }
        }
        LogicalTypeId::Struct => {
            let fields = ty.struct_children()?;
            let values = value.children()?;
            let entries: Vec<(String, Value, bool)> = fields
                .into_iter()
                .zip(values)
                .map(|((field, field_type), v)| {
                    let is_list = matches!(field_type.id(), LogicalTypeId::List | LogicalTypeId::Array);
                    (field, v, is_list)
                })
                .collect();
            element_with_fields(factory, name, &entries, options, null, out)?;
        }
        LogicalTypeId::Map => {
            // The children of a MAP value are its keys and values, alternating (or, from older hosts, entries)
            let children = value.children()?;
            let mut pairs = Vec::new();
            if children.iter().all(|c| c.type_().is_ok_and(|t| t.id() == LogicalTypeId::Struct)) {
                for entry in &children {
                    let mut kv = entry.children()?.into_iter();
                    if let (Some(k), Some(v)) = (kv.next(), kv.next()) {
                        pairs.push((k, v));
                    }
                }
            } else {
                let mut children = children.into_iter();
                while let (Some(k), Some(v)) = (children.next(), children.next()) {
                    pairs.push((k, v));
                }
            }
            // Keys are written as STRUCT fields are: with the attribute prefix as attributes, the value tag as text
            let mut entries = Vec::with_capacity(pairs.len());
            for (key, item) in pairs {
                let is_list =
                    !item.is_null() && matches!(value_type(&item)?.id(), LogicalTypeId::List | LogicalTypeId::Array);
                entries.push((key.to_text()?, item, is_list));
            }
            element_with_fields(factory, name, &entries, options, null, out)?;
        }
        _ => {
            out.push(b'<');
            out.extend_from_slice(name.as_bytes());
            out.push(b'>');
            escape_text(value.to_text()?.as_bytes(), out);
            out.extend_from_slice(b"</");
            out.extend_from_slice(name.as_bytes());
            out.push(b'>');
        }
    }
    Ok(())
}

impl ScalarFunctionCallbacks for ToXml {
    type BindData = ToXmlBind;
    type LocalState = ();

    fn bind(&self, _context: &Context, arguments: Vec<BindArgument>) -> Result<ToXmlBind> {
        let row_tag = match arguments.get(1) {
            Some(argument) => match argument.value.as_ref() {
                Some(v) if !v.is_null() => v.as_string()?,
                Some(_) => "ROW".to_string(),
                None => return Err(invalid("to_xml: the row tag must be a constant")),
            },
            None => "ROW".to_string(),
        };
        if !crate::copy::is_xml_name(&row_tag) {
            return Err(invalid(format!("to_xml: '{row_tag}' is not an element name")));
        }
        let options = MappingOptions::default();
        if let Some(argument) = arguments.first() {
            check_to_xml_names(&argument.logical_type, &options)?;
        }
        Ok(ToXmlBind { row_tag, options })
    }

    fn init(&self, _bind: &ToXmlBind, _context: &Context) -> Result<()> {
        Ok(())
    }

    fn exec(
        &self,
        bind: &ToXmlBind,
        _local: &mut (),
        context: &Context,
        input: ScalarInput<'_>,
        mut result: Vector<'_>,
    ) -> Result<()> {
        let count = input.row_count()?;
        let mut argument = input.arg(0)?;
        let factory = context.factory();
        let ty = argument.logical_type()?;
        // A list of rows is wrapped, so that the result is one document
        let wrap = ty.id() == LogicalTypeId::List;
        argument.flatten_recursive()?;
        let node = crate::copy::node(argument, &ty, &bind.options)?;
        let mut strings = Strings::default();
        let mut out = Vec::new();
        for row in 0..count {
            if !node.is_valid(row)? {
                strings.push_null_value();
                continue;
            }
            out.clear();
            if wrap {
                out.extend_from_slice(b"<ROWS>");
            }
            node.write(factory, &bind.row_tag, row, &bind.options, None, &mut out)?;
            if wrap {
                out.extend_from_slice(b"</ROWS>");
            }
            crate::copy::check_representable(&out)?;
            strings.push(&out);
        }
        Builder::Str(strings).flush(context.factory(), &mut result)
    }
}

//===--------------------------------------------------------------------===//
// Registration
//===--------------------------------------------------------------------===//

pub fn register(ext: &Extension, factory: Factory) -> Result<()> {
    let varchar = || factory.varchar();
    let xpath_functions: &[(&'static str, XPathResult, fn(Factory) -> Result<LogicalType>)] = &[
        ("xpath", XPathResult::Strings, |f| f.list(&f.varchar()?)),
        ("xml_extract", XPathResult::Nodes, |f| f.list(&f.varchar()?)),
        ("xpath_string", XPathResult::String, |f| f.varchar()),
        ("xpath_boolean", XPathResult::Boolean, |f| f.boolean()),
        ("xpath_exists", XPathResult::Exists, |f| f.boolean()),
        ("xpath_count", XPathResult::Count, |f| f.bigint()),
        ("xpath_number", XPathResult::Double, |f| f.double()),
        ("xpath_double", XPathResult::Double, |f| f.double()),
        ("xpath_float", XPathResult::Float, |f| f.float()),
        ("xpath_long", XPathResult::BigInt, |f| f.bigint()),
        ("xpath_bigint", XPathResult::BigInt, |f| f.bigint()),
        ("xpath_int", XPathResult::Integer, |f| f.integer()),
        ("xpath_short", XPathResult::SmallInt, |f| f.smallint()),
    ];
    for (name, result, return_type) in xpath_functions {
        let signature = SignatureBuilder::new()
            .param(FunctionParameter::with_type("xml", varchar()?))
            .param(FunctionParameter::with_type("path", varchar()?))
            .return_type(return_type(factory)?);
        ScalarFunctionBuilder::new(name, signature, XPathFunction { name, result: *result }).register(ext)?;
    }
    let unary: &[(&'static str, TextFunction, fn(Factory) -> Result<LogicalType>)] = &[
        ("xml_valid", TextFunction::Valid, |f| f.boolean()),
        ("xml_well_formed", TextFunction::Valid, |f| f.boolean()),
        ("xml_to_json", TextFunction::ToJson, |f| f.varchar()),
        ("schema_of_xml", TextFunction::SchemaOf, |f| f.varchar()),
        ("xml_escape", TextFunction::Escape, |f| f.varchar()),
        ("xml_unescape", TextFunction::Unescape, |f| f.varchar()),
    ];
    for (name, kind, return_type) in unary {
        let signature = SignatureBuilder::new()
            .param(FunctionParameter::with_type("xml", varchar()?))
            .return_type(return_type(factory)?);
        ScalarFunctionBuilder::new(name, signature, UnaryFunction { name, kind: *kind }).register(ext)?;
    }
    for (name, reason, return_type) in [("xml_valid", false, factory.boolean()?), ("xml_validate", true, varchar()?)] {
        let signature = SignatureBuilder::new()
            .param(FunctionParameter::with_type("xml", varchar()?))
            .param(FunctionParameter::with_type("xsd", varchar()?))
            .return_type(return_type);
        ScalarFunctionBuilder::new(name, signature, XsdValidation { name, reason }).register(ext)?;
    }
    for with_tag in [false, true] {
        let mut signature = SignatureBuilder::new().param(FunctionParameter::with_type("xsd", varchar()?));
        if with_tag {
            signature = signature.param(FunctionParameter::with_type("row_tag", varchar()?));
        }
        ScalarFunctionBuilder::new("schema_of_xsd", signature.return_type(varchar()?), SchemaOfXsd).register(ext)?;
    }
    let signature = SignatureBuilder::new()
        .param(FunctionParameter::with_type("xml", varchar()?))
        .param(FunctionParameter::with_type("schema", varchar()?))
        .return_type(factory.any()?);
    ScalarFunctionBuilder::new("from_xml", signature, FromXml).with_return_type().register(ext)?;
    for name in ["xmltable", "xml_table"] {
        let signature = SignatureBuilder::new()
            .param(FunctionParameter::with_type("xml", varchar()?))
            .param(FunctionParameter::with_type("row_path", varchar()?))
            .param(FunctionParameter::with_type("columns", varchar()?))
            .return_type(factory.any()?);
        ScalarFunctionBuilder::new(name, signature, crate::xmltable::XmlTable).with_return_type().register(ext)?;
    }
    for with_tag in [false, true] {
        let mut signature = SignatureBuilder::new().param(FunctionParameter::with_type("value", factory.any()?));
        if with_tag {
            signature = signature.param(FunctionParameter::with_type("row_tag", varchar()?));
        }
        ScalarFunctionBuilder::new("to_xml", signature.return_type(varchar()?), ToXml)
            .with_null_handling(NullHandling::Default)
            .register(ext)?;
    }
    Ok(())
}
