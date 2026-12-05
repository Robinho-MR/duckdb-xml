//! `xmltable(xml, row_path, columns)`: SQL/XML's XMLTABLE (PostgreSQL, Oracle, DB2) as a scalar function. The
//! nodes `row_path` selects are the rows, and each column is an XPath expression evaluated against its row. The
//! result is a LIST of STRUCTs, for `unnest`:
//!
//! ```sql
//! SELECT unnest(xmltable(doc, '/catalog/book', 'id INTEGER PATH ''@id'', title VARCHAR, n FOR ORDINALITY'), recursive := true)
//! ```
//!
//! The columns are PostgreSQL's: `name type [PATH 'xpath'] [DEFAULT 'value'] [NOT NULL | NULL]`, or `name FOR ORDINALITY`. Without a
//! PATH a column reads the child element of its name. An expression selecting nothing is the DEFAULT, or NULL. A
//! primitive column takes the string-value of the one node selected (more than one is an error, as in PostgreSQL, but
//! a LIST column takes them all), and a STRUCT, MAP or VARIANT column reads the element as `from_xml` does.
use duckdb_ext::bind_arguments::BindArgument;
use duckdb_ext::context::{Context, Factory};
use duckdb_ext::logical_type::LogicalType;
use duckdb_ext::scalar_function::{ScalarFunctionCallbacks, ScalarInput};
use duckdb_ext::vector::{StringT, Vector};
use duckdb_ext::{Error, Result};
use xml_format::dom::{Document, ParseOptions};
use xml_format::infer::MappingOptions;
use xml_format::tokenizer::trim_whitespace;
use xml_format::xpath::{string_of, to_string, write_xml, XNode, XPath, XValue};

use crate::builder::{append_text, Builder, ConvertContext};
use crate::parser::{RecordError, RecordParser};
use crate::schema::{spec_for_type, Kind, Spec};

const NAME: &str = "xmltable";

fn invalid(message: impl Into<String>) -> Error {
    Error::invalid_input(format!("{NAME}: {}", message.into()))
}

struct Column {
    name: String,
    spec: Spec,
    /// `None` for an ordinality column.
    path: Option<XPath>,
    default: Option<String>,
    not_null: bool,
}

pub struct XmlTableBind {
    row_path: XPath,
    columns: Vec<Column>,
    /// The LIST(STRUCT) of the result.
    spec: Spec,
    options: MappingOptions,
}

pub struct XmlTableLocal {
    doc: Document,
    builder: Builder,
    xml: String,
}

pub struct XmlTable;

/// Splits at the commas outside parentheses and quotes.
fn split_columns(text: &str) -> Result<Vec<&str>> {
    let mut items = Vec::new();
    let (mut depth, mut quote, mut start) = (0usize, None, 0);
    for (i, c) in text.char_indices() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), _) => {}
            (None, '\'' | '"') => quote = Some(c),
            (None, '(') => depth += 1,
            (None, ')') => depth = depth.checked_sub(1).ok_or_else(|| invalid("unbalanced ) in the columns"))?,
            (None, ',') if depth == 0 => {
                items.push(&text[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if quote.is_some() || depth != 0 {
        return Err(invalid("unterminated quote or parenthesis in the columns"));
    }
    items.push(&text[start..]);
    Ok(items)
}

/// A quoted name or string at the start of `text` (doubled quotes escape one), and the rest after it.
fn quoted(text: &str, quote: char) -> Result<(String, &str)> {
    let mut value = String::new();
    let mut chars = text.char_indices().skip(1).peekable();
    while let Some((i, c)) = chars.next() {
        if c == quote {
            if chars.peek().map(|&(_, n)| n) == Some(quote) {
                chars.next();
            } else {
                return Ok((value, &text[i + 1..]));
            }
        }
        value.push(c);
    }
    Err(invalid(format!("unterminated {quote} in the columns")))
}

/// The position of the first of `keywords` that stands as a word outside parentheses and quotes.
fn keyword_at(text: &str, keywords: &[&str]) -> Option<usize> {
    let (mut depth, mut quote) = (0usize, None);
    let bytes = text.as_bytes();
    for (i, c) in text.char_indices() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), _) => {}
            (None, '\'' | '"') => quote = Some(c),
            (None, '(') => depth += 1,
            (None, ')') => depth = depth.saturating_sub(1),
            (None, _) if depth == 0 && (i == 0 || bytes[i - 1].is_ascii_whitespace()) => {
                for keyword in keywords {
                    let end = i + keyword.len();
                    if text.get(i..end).is_some_and(|w| w.eq_ignore_ascii_case(keyword))
                        && bytes.get(end).is_none_or(|b| b.is_ascii_whitespace() || *b == b'\'')
                    {
                        return Some(i);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn string_literal<'a>(text: &'a str, clause: &str) -> Result<(String, &'a str)> {
    let text = text.trim_start();
    if !text.starts_with('\'') {
        return Err(invalid(format!("{clause} needs a string literal, e.g. {clause} 'value'")));
    }
    quoted(text, '\'')
}

fn parse_column(factory: Factory, options: &MappingOptions, item: &str) -> Result<Column> {
    let item = item.trim();
    let (name, rest) = if item.starts_with('"') {
        quoted(item, '"')?
    } else {
        let end = item.find(|c: char| c.is_whitespace()).unwrap_or(item.len());
        (item[..end].to_string(), &item[end..])
    };
    if name.is_empty() {
        return Err(invalid("a column needs a name and a type, e.g. 'id INTEGER PATH ''@id'''"));
    }
    let rest = rest.trim();
    let words: Vec<&str> = rest.split_whitespace().collect();
    if words.len() == 2 && words[0].eq_ignore_ascii_case("FOR") && words[1].eq_ignore_ascii_case("ORDINALITY") {
        let spec = spec_for_type(&factory.bigint()?, options)?;
        return Ok(Column { name, spec, path: None, default: None, not_null: false });
    }
    let type_end = keyword_at(rest, &["PATH", "DEFAULT", "NOT", "NULL"]).unwrap_or(rest.len());
    let type_text = rest[..type_end].trim();
    if type_text.is_empty() {
        return Err(invalid(format!("column {name} needs a type")));
    }
    let logical_type = factory
        .parse_type(type_text)
        .map_err(|e| invalid(format!("invalid type '{type_text}' of column {name}: {}", e.raw_message)))?;
    let spec = spec_for_type(&logical_type, options)?;
    let (mut path, mut default, mut nullability) = (None, None, None);
    let mut rest = &rest[type_end..];
    while !rest.trim().is_empty() {
        let trimmed = rest.trim_start();
        let null_clause = [("NOT NULL", true), ("NULL", false)].into_iter().find_map(|(clause, not_null)| {
            let words = clause.split(' ').collect::<Vec<_>>();
            let mut after = trimmed;
            for word in words {
                let next = after.trim_start();
                let ends = next.as_bytes().get(word.len()).is_none_or(|b| !b.is_ascii_alphanumeric() && *b != b'_');
                if next.len() < word.len() || !next[..word.len()].eq_ignore_ascii_case(word) || !ends {
                    return None;
                }
                after = &next[word.len()..];
            }
            Some((not_null, after))
        });
        if let Some((not_null, after)) = null_clause {
            if nullability.replace(not_null).is_some() {
                return Err(invalid(format!("column {name} has two NULL or NOT NULL clauses")));
            }
            rest = after;
            continue;
        }
        let (clause, after) = if trimmed.len() >= 4 && trimmed[..4].eq_ignore_ascii_case("PATH") {
            ("PATH", &trimmed[4..])
        } else if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("DEFAULT") {
            ("DEFAULT", &trimmed[7..])
        } else {
            return Err(invalid(format!("unexpected '{trimmed}' after column {name}")));
        };
        let (value, after) = string_literal(after, clause)?;
        let slot = if clause == "PATH" { &mut path } else { &mut default };
        if slot.replace(value).is_some() {
            return Err(invalid(format!("column {name} has two {clause} clauses")));
        }
        rest = after;
    }
    if default.is_some() && !is_primitive(&spec.kind) {
        return Err(invalid(format!("DEFAULT is only supported for columns of primitive types, not {name}")));
    }
    let path_text = path.unwrap_or_else(|| name.clone());
    let path = XPath::compile(&path_text)
        .map_err(|e| invalid(format!("invalid XPath expression '{path_text}' of column {name}: {e}")))?;
    Ok(Column { name, spec, path: Some(path), default, not_null: nullability == Some(true) })
}

fn is_primitive(kind: &Kind) -> bool {
    !matches!(kind, Kind::Struct(_) | Kind::List(_) | Kind::Map(_) | Kind::Variant)
}

fn constant_text(arguments: &[BindArgument], index: usize, what: &str) -> Result<String> {
    match arguments.get(index).and_then(|a| a.value.as_ref()).filter(|v| !v.is_null()) {
        Some(value) => value.as_string(),
        None => Err(invalid(format!("the {what} must be a constant VARCHAR"))),
    }
}

fn bind_table(factory: Factory, arguments: &[BindArgument]) -> Result<XmlTableBind> {
    let row_text = constant_text(arguments, 1, "row expression")?;
    let row_path =
        XPath::compile(&row_text).map_err(|e| invalid(format!("invalid XPath expression '{row_text}': {e}")))?;
    let options = MappingOptions::default();
    let columns_text = constant_text(arguments, 2, "columns")?;
    let mut columns = Vec::new();
    for item in split_columns(&columns_text)? {
        let column = parse_column(factory, &options, item)?;
        if columns.iter().any(|c: &Column| c.name.eq_ignore_ascii_case(&column.name)) {
            return Err(invalid(format!("column {} is defined twice", column.name)));
        }
        columns.push(column);
    }
    let fields: Vec<String> = columns
        .iter()
        .map(|c| format!("\"{}\" {}", c.name.replace('"', "\"\""), c.spec.logical_type.to_text()))
        .collect();
    let logical_type = factory.parse_type(&format!("STRUCT({})[]", fields.join(", ")))?;
    let spec = spec_for_type(&logical_type, &options)?;
    Ok(XmlTableBind { row_path, columns, spec, options })
}

fn record_error(column: &str, error: RecordError) -> Error {
    match error {
        RecordError::Malformed(e) => invalid(format!("column {column}: {}", e.message)),
        RecordError::Convert { field, value, type_name, .. } => {
            invalid(format!("column {column}: could not convert '{value}' of {field} to {type_name}"))
        }
        RecordError::Invalid(message) => invalid(format!("column {column}: {message}")),
    }
}

/// Converts text to a primitive. Empty text is NULL but for VARCHAR, as in PostgreSQL.
fn append_primitive(
    column: &Column,
    kind: &Kind,
    builder: &mut Builder,
    text: &str,
    convert: &ConvertContext<'_>,
) -> Result<()> {
    let bytes =
        if matches!(kind, Kind::Varchar | Kind::Blob) { text.as_bytes() } else { trim_whitespace(text.as_bytes()) };
    if bytes.is_empty() && !matches!(kind, Kind::Varchar | Kind::Blob) {
        builder.push_null();
        return Ok(());
    }
    append_text(kind, builder, bytes, convert).map_err(|_| {
        invalid(format!("could not convert '{text}' of column {} to {}", column.name, type_name(kind, column)))
    })
}

/// Text as a VARIANT scalar, classified as the text of an element is.
fn append_variant_scalar(builder: &mut Builder, text: &str) {
    let Builder::Json(strings) = builder else { unreachable!() };
    let start = strings.data.len();
    crate::variant::json_scalar(text.as_bytes(), &mut strings.data);
    strings.push_written(start);
}

fn type_name(kind: &Kind, column: &Column) -> String {
    match (&column.spec.kind, kind) {
        (Kind::List(item), _) => item.logical_type.to_text(),
        _ => column.spec.logical_type.to_text(),
    }
}

impl XmlTable {
    /// Appends one item of `spec` read from a node: its string-value for a primitive, else the element.
    #[allow(clippy::too_many_arguments)]
    fn append_node(
        column: &Column,
        spec: &Spec,
        builder: &mut Builder,
        doc: &Document,
        node: &XNode,
        parser: &mut RecordParser<'_>,
        xml: &mut String,
        convert: &ConvertContext<'_>,
    ) -> Result<()> {
        if is_primitive(&spec.kind) {
            return append_primitive(column, &spec.kind, builder, &string_of(doc, node), convert);
        }
        let is_element = matches!(*node, XNode::Node(id) if doc.kind(id) == xml_format::dom::NodeKind::Element);
        if matches!(spec.kind, Kind::Variant) && !is_element {
            // An attribute or text node: its string-value as a scalar
            append_variant_scalar(builder, &string_of(doc, node));
            return Ok(());
        }
        let XNode::Node(id) = *node else {
            return Err(invalid(format!("column {} selects an attribute, not an element", column.name)));
        };
        if doc.kind(id) != xml_format::dom::NodeKind::Element {
            return Err(invalid(format!("column {} selects a node that is not an element", column.name)));
        }
        xml.clear();
        write_xml(doc, node, xml);
        let before = builder.len();
        parser.parse_value(xml.as_bytes(), &column.name, spec, builder).map_err(|e| {
            builder.truncate(before);
            record_error(&column.name, e)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn append_column(
        column: &Column,
        builder: &mut Builder,
        doc: &Document,
        row: &XNode,
        ordinal: usize,
        parser: &mut RecordParser<'_>,
        xml: &mut String,
        convert: &ConvertContext<'_>,
    ) -> Result<()> {
        let Some(path) = &column.path else {
            return append_primitive(column, &column.spec.kind, builder, &ordinal.to_string(), convert);
        };
        let value = path.evaluate_node(doc, *row).map_err(|e| invalid(format!("column {}: {e}", column.name)))?;
        let nodes = match value {
            XValue::NodeSet(nodes) => nodes,
            other => {
                // A number, string or boolean: one item of its string form
                let text = to_string(&other, doc);
                return match &column.spec.kind {
                    Kind::List(item) if is_primitive(&item.kind) => {
                        let Builder::List(list) = builder else { unreachable!() };
                        list.open();
                        append_primitive(column, &item.kind, &mut list.child, &text, convert)?;
                        list.close();
                        Ok(())
                    }
                    kind if is_primitive(kind) => append_primitive(column, kind, builder, &text, convert),
                    Kind::Variant => {
                        append_variant_scalar(builder, &text);
                        Ok(())
                    }
                    Kind::List(item) if matches!(item.kind, Kind::Variant) => {
                        let Builder::List(list) = builder else { unreachable!() };
                        list.open();
                        append_variant_scalar(&mut list.child, &text);
                        list.close();
                        Ok(())
                    }
                    _ => Err(invalid(format!("column {} must select elements for its type", column.name))),
                };
            }
        };
        if nodes.is_empty() {
            match &column.default {
                Some(default) => append_primitive(column, &column.spec.kind, builder, default, convert)?,
                None => builder.push_null(),
            }
            return Ok(());
        }
        match &column.spec.kind {
            Kind::List(item) => {
                let Builder::List(list) = builder else { unreachable!() };
                list.open();
                for node in &nodes {
                    Self::append_node(column, item, &mut list.child, doc, node, parser, xml, convert)?;
                }
                list.close();
                Ok(())
            }
            _ if nodes.len() > 1 => Err(invalid(format!(
                "the PATH of column {} selects {} nodes, more than one: give the column a LIST type to read them all",
                column.name,
                nodes.len()
            ))),
            _ => Self::append_node(column, &column.spec, builder, doc, &nodes[0], parser, xml, convert),
        }
    }
}

impl ScalarFunctionCallbacks for XmlTable {
    type BindData = XmlTableBind;
    type LocalState = XmlTableLocal;

    fn return_type(&self, context: &Context, arguments: Vec<BindArgument>) -> Result<Option<LogicalType>> {
        Ok(Some(bind_table(context.factory(), &arguments)?.spec.logical_type))
    }

    fn bind(&self, context: &Context, arguments: Vec<BindArgument>) -> Result<XmlTableBind> {
        bind_table(context.factory(), &arguments)
    }

    fn init(&self, bind: &XmlTableBind, _context: &Context) -> Result<XmlTableLocal> {
        Ok(XmlTableLocal { doc: Document::default(), builder: Builder::new(&bind.spec), xml: String::new() })
    }

    fn exec(
        &self,
        bind: &XmlTableBind,
        local: &mut XmlTableLocal,
        context: &Context,
        input: ScalarInput<'_>,
        mut result: Vector<'_>,
    ) -> Result<()> {
        let count = input.row_count()?;
        let argument = input.arg(0)?;
        let texts = argument.values::<StringT>()?;
        local.builder.truncate(0);
        let entities = xml_format::escape::EntityMap::default();
        let convert = ConvertContext { factory: context.factory(), date_format: None, timestamp_format: None };
        let mut parser = RecordParser::new(&bind.options, &entities, convert);
        let convert = ConvertContext { factory: context.factory(), date_format: None, timestamp_format: None };
        let Builder::List(list) = &mut local.builder else { unreachable!() };
        for row in 0..count {
            let Some(text) = texts.get(row) else {
                list.push_null();
                continue;
            };
            local
                .doc
                .reparse(text, &ParseOptions::default())
                .map_err(|e| invalid(format!("the XML is not well-formed: {e}")))?;
            let doc = &local.doc;
            let rows = match bind.row_path.evaluate(doc, doc.root()) {
                Ok(XValue::NodeSet(nodes)) => nodes,
                Ok(_) => return Err(invalid("the row expression must select nodes")),
                Err(e) => return Err(invalid(e)),
            };
            list.open();
            let Builder::Struct(structs) = list.child.as_mut() else { unreachable!() };
            for (ordinal, node) in rows.iter().enumerate() {
                for (column, builder) in bind.columns.iter().zip(structs.fields.iter_mut()) {
                    Self::append_column(
                        column,
                        builder,
                        doc,
                        node,
                        ordinal + 1,
                        &mut parser,
                        &mut local.xml,
                        &convert,
                    )?;
                    if column.not_null && builder.last_is_null() {
                        return Err(invalid(format!("NULL is not allowed in column {}", column.name)));
                    }
                }
                structs.len += 1;
            }
            list.close();
        }
        local.builder.flush(context.factory(), &mut result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_split() {
        assert_eq!(
            split_columns("a INT PATH 'x,y', b DECIMAL(10, 2), \"c,d\" VARCHAR").unwrap(),
            vec!["a INT PATH 'x,y'", " b DECIMAL(10, 2)", " \"c,d\" VARCHAR"]
        );
        assert!(split_columns("a INT PATH 'x").is_err());
        assert_eq!(keyword_at("STRUCT(path INT) PATH 'p'", &["PATH"]), Some(17));
        assert_eq!(keyword_at("INT DEFAULT '0'", &["PATH", "DEFAULT"]), Some(4));
        assert_eq!(keyword_at("INT", &["PATH"]), None);
        assert_eq!(quoted("'it''s' rest", '\'').unwrap(), ("it's".to_string(), " rest"));
    }
}
