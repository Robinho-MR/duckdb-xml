//! Parsing a record into column builders, guided by the spec of the scan.
//!
//! The parser walks the tokens of the record once. Elements and attributes the spec has no field for (including
//! the columns a query does not read) are skipped without being converted, and text is only unescaped and converted
//! for the fields that want it.
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use xml_format::escape::{unescape_attribute, unescape_into, EntityMap};
use xml_format::infer::{MappingOptions, MAX_DEPTH};
use xml_format::tokenizer::{is_all_whitespace, trim_whitespace, Attributes, Token, Tokenizer};
use xml_format::XmlError;

use crate::builder::{append_text, Builder, ConvertContext, ListBuilder, StructBuilder};
use crate::schema::{Kind, Spec, StructSpec};

/// Why a record could not be read.
#[derive(Debug)]
pub enum RecordError {
    /// The record is not well-formed.
    Malformed(XmlError),
    /// A value does not convert to the type of its field.
    Convert { field: String, value: String, type_name: String, message: Option<String> },
    /// The record does not match the XSD records are validated against.
    Invalid(String),
}

impl From<XmlError> for RecordError {
    fn from(error: XmlError) -> Self {
        RecordError::Malformed(error)
    }
}

type ParseResult<T> = Result<T, RecordError>;

/// Parses records into builders; one per scanning thread.
pub struct RecordParser<'a> {
    pub options: &'a MappingOptions,
    pub entities: &'a EntityMap,
    pub convert: ConvertContext<'a>,
    /// Text being gathered, shared by the nested elements (each uses the part past where it started).
    text: Vec<u8>,
    /// The elements a VARCHAR wildcard field collects, shared like `text`.
    wildcard: Vec<u8>,
    /// JSON of the VARIANT being written: each element appends its keys and values, then its own JSON over them.
    json: Vec<u8>,
    json_fields: Vec<JsonField>,
}

/// Ends the list [`RecordParser::convert_text`] leaves open for a LIST value that is complete, such as a MAP entry's.
fn close_list(spec: &Spec, builder: &mut Builder) {
    if let (Kind::List(_), Builder::List(list)) = (&spec.kind, builder) {
        list.close();
    }
}

/// The keys a MAP has read, and the last one.
#[derive(Default)]
struct SeenKeys {
    keys: HashSet<Vec<u8>>,
    last: Option<Vec<u8>>,
}

impl SeenKeys {
    fn contains(&self, key: &[u8]) -> bool {
        self.keys.contains(key)
    }

    fn push(&mut self, key: Vec<u8>) {
        self.keys.insert(key.clone());
        self.last = Some(key);
    }

    fn last(&self) -> Option<&Vec<u8>> {
        self.last.as_ref()
    }
}

/// How deeply the elements of a VARIANT nest at most.
const MAX_VARIANT_DEPTH: usize = 63;

/// A key and value an element of a VARIANT has written to `RecordParser::json`.
#[derive(Clone, Copy)]
struct JsonField {
    key: usize,
    key_end: usize,
    end: usize,
    /// A child element, rather than an attribute.
    element: bool,
    done: bool,
}

/// The entities of a DOCTYPE before the root element of `document`, and the offset just after it.
pub fn doctype_entities(document: &[u8]) -> Option<(EntityMap, usize)> {
    let mut tokenizer = Tokenizer::new(document);
    loop {
        match tokenizer.next_token() {
            Ok(Some(Token::Doctype(content))) => return Some((EntityMap::from_doctype(content), tokenizer.position())),
            Ok(Some(Token::Comment(_) | Token::ProcessingInstruction { .. })) => {}
            Ok(Some(Token::Text(text))) if is_all_whitespace(text) => {}
            _ => return None,
        }
    }
}

fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

impl<'a> RecordParser<'a> {
    pub fn new(options: &'a MappingOptions, entities: &'a EntityMap, convert: ConvertContext<'a>) -> Self {
        RecordParser {
            options,
            entities,
            convert,
            text: Vec::new(),
            wildcard: Vec::new(),
            json: Vec::new(),
            json_fields: Vec::new(),
        }
    }

    /// Parses the record at the start of `record` as one row of `builder`, returning the bytes it took (`record` may
    /// go on past it). On error the builder may hold part of the row: truncate it back to its length from before.
    pub fn parse_record(
        &mut self,
        record: &[u8],
        base_offset: usize,
        spec: &StructSpec,
        builder: &mut StructBuilder,
    ) -> ParseResult<usize> {
        let mut tokenizer = Tokenizer::with_offset(record, base_offset);
        self.text.clear();
        self.wildcard.clear();
        loop {
            match tokenizer.next_token()? {
                Some(Token::StartTag { name, attributes, self_closing }) => {
                    if let Some(index) = spec.record_field {
                        let field = &spec.fields[index];
                        let mut b = std::mem::take(&mut builder.fields[index]);
                        let result = self.element(
                            &mut tokenizer,
                            &field.name,
                            name,
                            attributes,
                            self_closing,
                            &field.spec,
                            &mut b,
                            0,
                        );
                        builder.fields[index] = b;
                        result?;
                        for (i, other) in builder.fields.iter_mut().enumerate() {
                            if i != index {
                                other.push_null();
                            }
                        }
                        builder.len += 1;
                        return Ok(tokenizer.position());
                    }
                    self.struct_element(&mut tokenizer, name, attributes, self_closing, spec, builder, 0)?;
                    // The bytes the record took, up to the end of its end tag
                    return Ok(tokenizer.position());
                }
                Some(Token::Text(text)) if is_all_whitespace(text) => {}
                Some(Token::Comment(_) | Token::ProcessingInstruction { .. }) => {}
                Some(_) | None => return Err(XmlError::new(base_offset, "a record must be an element").into()),
            }
        }
    }

    /// Reads the element at the start of `xml` as one value of `spec`, appended to `builder`. On error the builder
    /// may hold part of the value: truncate it back to its length from before.
    pub fn parse_value(&mut self, xml: &[u8], name: &str, spec: &Spec, builder: &mut Builder) -> ParseResult<()> {
        let mut tokenizer = Tokenizer::new(xml);
        self.text.clear();
        self.wildcard.clear();
        loop {
            match tokenizer.next_token()? {
                Some(Token::StartTag { name: tag, attributes, self_closing }) => {
                    return self.element(&mut tokenizer, name, tag, attributes, self_closing, spec, builder, 0);
                }
                Some(Token::Text(text)) if is_all_whitespace(text) => {}
                Some(Token::Comment(_) | Token::ProcessingInstruction { .. }) => {}
                Some(_) | None => return Err(XmlError::new(0, "a value must be an element").into()),
            }
        }
    }

    fn error_at(&self, tokenizer: &Tokenizer<'_>, position: usize, message: impl Into<String>) -> RecordError {
        RecordError::Malformed(XmlError::new(tokenizer.base_offset() + position, message))
    }

    /// Converts the text of an attribute or element into a field.
    fn convert_text(&mut self, field_name: &str, spec: &Spec, builder: &mut Builder, text: &[u8]) -> ParseResult<()> {
        let options = self.options;
        let text = if options.trim_whitespace { trim_whitespace(text) } else { text };
        match &spec.kind {
            Kind::List(child) => {
                let Builder::List(list) = builder else { unreachable!() };
                if options.is_null(text) {
                    return Ok(());
                }
                list.open();
                self.convert_text(field_name, child, &mut list.child, text)?;
                // The text is one complete item, even when the item is itself a list
                close_list(child, &mut list.child);
                Ok(())
            }
            Kind::Struct(fields) => {
                // Text for a STRUCT goes to its value field
                let Builder::Struct(b) = builder else { unreachable!() };
                if options.is_null(text) {
                    b.push_null();
                    return Ok(());
                }
                for (i, field) in fields.fields.iter().enumerate() {
                    if Some(i) == fields.value_field {
                        self.convert_text(&field.name, &field.spec, &mut b.fields[i], text)?;
                    } else {
                        b.fields[i].push_null();
                    }
                }
                b.len += 1;
                Ok(())
            }
            Kind::Map(entry) => {
                // Text for a MAP is the entry of the value tag
                let Builder::List(list) = builder else { unreachable!() };
                if options.is_null(text) {
                    list.push_null();
                    return Ok(());
                }
                let Builder::Struct(entries) = list.child.as_mut() else { unreachable!() };
                let key = options.value_tag.clone();
                self.convert_text(field_name, &entry.fields[0].spec, &mut entries.fields[0], key.as_bytes())?;
                self.convert_text(field_name, &entry.fields[1].spec, &mut entries.fields[1], text)?;
                close_list(&entry.fields[1].spec, &mut entries.fields[1]);
                entries.len += 1;
                list.open = Some((entries.len - 1) as u64);
                list.close();
                Ok(())
            }
            kind => {
                if options.is_null(text) {
                    builder.push_null();
                    return Ok(());
                }
                append_text(kind, builder, text, &self.convert).map_err(|e| RecordError::Convert {
                    field: field_name.to_string(),
                    value: lossy(text),
                    type_name: spec.logical_type.to_text(),
                    message: e.message,
                })
            }
        }
    }

    /// Reads a repeated element of a VARIANT into an array with the value before it, the last of `builder`:
    /// `is_array` when that is already the array of the elements before.
    #[allow(clippy::too_many_arguments)]
    fn variant_repeat(
        &mut self,
        tokenizer: &mut Tokenizer<'_>,
        field_name: &str,
        name: &[u8],
        attributes: Attributes<'_>,
        self_closing: bool,
        spec: &Spec,
        builder: &mut Builder,
        depth: usize,
        is_array: bool,
    ) -> ParseResult<()> {
        let Builder::Json(strings) = builder else { unreachable!() };
        let first = strings.take_last();
        self.element(tokenizer, field_name, name, attributes, self_closing, spec, builder, depth)?;
        let Builder::Json(strings) = builder else { unreachable!() };
        let next = strings.take_last();
        let start = strings.data.len();
        let json = &mut strings.data;
        match first {
            Some(items) if is_array => json.extend_from_slice(&items[..items.len() - 1]),
            first => {
                json.push(b'[');
                json.extend_from_slice(first.as_deref().unwrap_or(b"null"));
            }
        }
        json.push(b',');
        json.extend_from_slice(next.as_deref().unwrap_or(b"null"));
        json.push(b']');
        strings.push_written(start);
        Ok(())
    }

    /// Reads an element into a value of `spec`.
    #[allow(clippy::too_many_arguments)]
    fn element(
        &mut self,
        tokenizer: &mut Tokenizer<'_>,
        field_name: &str,
        name: &[u8],
        attributes: Attributes<'_>,
        self_closing: bool,
        spec: &Spec,
        builder: &mut Builder,
        depth: usize,
    ) -> ParseResult<()> {
        match &spec.kind {
            Kind::Struct(fields) => {
                let Builder::Struct(b) = builder else { unreachable!() };
                // An empty element is NULL, as for the other types
                if attributes.is_empty() && self.null_element(tokenizer, name, self_closing, true) {
                    b.push_null();
                    return Ok(());
                }
                self.struct_element(tokenizer, name, attributes, self_closing, fields, b, depth)
            }
            Kind::Map(entry) => {
                let Builder::List(list) = builder else { unreachable!() };
                if attributes.is_empty() && !self_closing && self.null_element(tokenizer, name, self_closing, false) {
                    list.push_null();
                    return Ok(());
                }
                self.map_element(tokenizer, field_name, name, attributes, self_closing, entry, list, depth)
            }
            Kind::List(child) => {
                // An element whose type is a list itself: its child elements are the items
                let Builder::List(list) = builder else { unreachable!() };
                // Empty, it is an empty list
                if !self_closing && self.null_element(tokenizer, name, self_closing, false) {
                    list.push_null();
                    return Ok(());
                }
                list.open();
                self.items(tokenizer, field_name, name, self_closing, child, &mut list.child, depth, true)?;
                list.close();
                Ok(())
            }
            Kind::Variant => {
                let Builder::Json(strings) = builder else { unreachable!() };
                // The JSON goes straight into the column's buffer
                std::mem::swap(&mut self.json, &mut strings.data);
                let (start, fields, text) = (self.json.len(), self.json_fields.len(), self.text.len());
                // DuckDB bounds how deeply a VARIANT nests; each element can be an object in an array
                let result =
                    self.variant_element(tokenizer, name, attributes, self_closing, MAX_DEPTH - MAX_VARIANT_DEPTH);
                std::mem::swap(&mut self.json, &mut strings.data);
                if result.is_err() || &strings.data[start..] == b"null" {
                    strings.data.truncate(start);
                    self.json_fields.truncate(fields);
                    self.text.truncate(text);
                    result?;
                    strings.push_null();
                } else {
                    strings.push_written(start);
                }
                Ok(())
            }
            _ => self.primitive_element(tokenizer, field_name, name, self_closing, spec, builder, depth),
        }
    }

    /// Appends an element as JSON for a VARIANT (see [`crate::variant`]) to `self.json`.
    fn variant_element(
        &mut self,
        tokenizer: &mut Tokenizer<'_>,
        name: &[u8],
        attributes: Attributes<'_>,
        self_closing: bool,
        depth: usize,
    ) -> ParseResult<()> {
        if depth > MAX_DEPTH {
            let message =
                format!("elements are nested more than {MAX_VARIANT_DEPTH} levels deep, more than a VARIANT holds");
            return Err(self.error_at(tokenizer, tokenizer.position(), message));
        }
        let options = self.options;
        if attributes.is_empty() || options.exclude_attributes {
            // A leaf: its text, then its end tag
            if self_closing {
                self.json.extend_from_slice(b"null");
                return Ok(());
            }
            let content_start = tokenizer.position();
            let input = tokenizer.input();
            if let Some(text_end) = xml_format::tokenizer::find_byte(input, content_start, b'<') {
                let close = text_end + 2 + name.len();
                if input.get(text_end + 1) == Some(&b'/')
                    && input.get(text_end + 2..close) == Some(name)
                    && input.get(close) == Some(&b'>')
                {
                    let text = xml_format::escape::unescape(&input[content_start..text_end], Some(self.entities))
                        .map_err(|e| self.error_at(tokenizer, content_start + e.offset, e.message))?;
                    let text = if options.trim_whitespace { trim_whitespace(&text) } else { &text };
                    if text.is_empty() || options.is_null(text) {
                        self.json.extend_from_slice(b"null");
                    } else {
                        crate::variant::json_scalar(text, &mut self.json);
                    }
                    tokenizer.set_position(close + 1);
                    return Ok(());
                }
            }
        }
        let base = self.json.len();
        let fields_base = self.json_fields.len();
        let text_start = self.text.len();
        if !options.exclude_attributes {
            for attribute in attributes.iter() {
                let attribute = attribute?;
                if options.is_dropped_attribute(attribute.name) {
                    continue;
                }
                let value = unescape_attribute(attribute.value, Some(self.entities))?;
                let value = if options.trim_whitespace { trim_whitespace(&value) } else { &value };
                let key = self.json.len();
                self.json.extend_from_slice(options.attribute_prefix.as_bytes());
                self.json.extend_from_slice(options.element_name(attribute.name));
                let key_end = self.json.len();
                if options.is_null(value) {
                    self.json.extend_from_slice(b"null");
                } else {
                    crate::variant::json_scalar(value, &mut self.json);
                }
                self.json_fields.push(JsonField { key, key_end, end: self.json.len(), element: false, done: false });
            }
        }
        if !self_closing {
            loop {
                let position = tokenizer.position();
                match tokenizer.next_token()? {
                    Some(Token::StartTag { name: child, attributes, self_closing }) => {
                        let key = self.json.len();
                        self.json.extend_from_slice(options.element_name(child));
                        let key_end = self.json.len();
                        self.variant_element(tokenizer, child, attributes, self_closing, depth + 1)?;
                        self.json_fields.push(JsonField {
                            key,
                            key_end,
                            end: self.json.len(),
                            element: true,
                            done: false,
                        });
                    }
                    Some(Token::EndTag { name: end }) => {
                        if end != name {
                            return Err(self.error_at(
                                tokenizer,
                                position,
                                format!("end tag </{}> does not match <{}>", lossy(end), lossy(name)),
                            ));
                        }
                        break;
                    }
                    Some(Token::Text(raw)) => unescape_into(raw, Some(self.entities), &mut self.text)
                        .map_err(|e| self.error_at(tokenizer, position + e.offset, e.message))?,
                    Some(Token::CData(raw)) => self.text.extend_from_slice(raw),
                    Some(Token::Comment(_) | Token::ProcessingInstruction { .. }) => {}
                    Some(Token::Doctype(_)) => {
                        return Err(self.error_at(tokenizer, position, "DOCTYPE inside an element"))
                    }
                    None => {
                        return Err(self.error_at(
                            tokenizer,
                            position,
                            format!("unexpected end of input inside <{}>", lossy(name)),
                        ))
                    }
                }
            }
        }
        let text = &self.text[text_start..];
        let text = if options.trim_whitespace { trim_whitespace(text) } else { text };
        // Whitespace only between child elements is layout, not the value
        let has_children = self.json_fields[fields_base..].iter().any(|f| f.element);
        let layout = is_all_whitespace(text) && (options.trim_whitespace || has_children);
        let has_text = !text.is_empty() && !layout && !options.is_null(text);
        let json = &mut self.json;
        let fields = &mut self.json_fields[fields_base..];
        if fields.is_empty() {
            if has_text {
                crate::variant::json_scalar(text, json);
            } else {
                json.extend_from_slice(b"null");
            }
        } else {
            // For each child element, the next one of the same name (repeated child elements are an array)
            let mut next_same = vec![usize::MAX; fields.len()];
            let mut later: HashMap<&[u8], usize> = HashMap::new();
            for i in (0..fields.len()).rev() {
                if fields[i].element {
                    if let Some(next) = later.insert(&json[fields[i].key..fields[i].key_end], i) {
                        next_same[i] = next;
                    }
                }
            }
            drop(later);
            // The object is written after the pieces, then moved down over them
            let object = json.len();
            json.push(b'{');
            for i in 0..fields.len() {
                if fields[i].done {
                    continue;
                }
                if json.len() > object + 1 {
                    json.push(b',');
                }
                let field = fields[i];
                json.push(b'"');
                crate::variant::escape_json_within(json, field.key, field.key_end);
                json.extend_from_slice(b"\":");
                if next_same[i] == usize::MAX {
                    json.extend_from_within(field.key_end..field.end);
                    continue;
                }
                json.push(b'[');
                json.extend_from_within(field.key_end..field.end);
                let mut next = next_same[i];
                while next != usize::MAX {
                    let other = &mut fields[next];
                    json.push(b',');
                    json.extend_from_within(other.key_end..other.end);
                    other.done = true;
                    next = next_same[next];
                }
                json.push(b']');
            }
            if has_text {
                json.push(b',');
                crate::variant::json_string(options.value_tag.as_bytes(), json);
                json.push(b':');
                crate::variant::json_scalar(text, json);
            }
            json.push(b'}');
            let length = json.len() - object;
            json.copy_within(object.., base);
            json.truncate(base + length);
        }
        self.json_fields.truncate(fields_base);
        self.text.truncate(text_start);
        Ok(())
    }

    /// Reads the attributes and child elements of an element into a MAP, by name. Text next to them is the value tag.
    #[allow(clippy::too_many_arguments)]
    fn map_element(
        &mut self,
        tokenizer: &mut Tokenizer<'_>,
        field_name: &str,
        name: &[u8],
        attributes: Attributes<'_>,
        self_closing: bool,
        entry: &StructSpec,
        list: &mut ListBuilder,
        depth: usize,
    ) -> ParseResult<()> {
        if depth > MAX_DEPTH {
            return Err(self.error_at(tokenizer, tokenizer.position(), "elements are nested too deeply"));
        }
        let options = self.options;
        let (key_spec, value_spec) = (&entry.fields[0].spec, &entry.fields[1].spec);
        let Builder::Struct(entries) = list.child.as_mut() else { unreachable!() };
        let mut count = 0usize;
        // A MAP has unique keys: the first occurrence wins, but repeats of a LIST value's key next to it are its items
        let mut seen = SeenKeys::default();
        if !options.exclude_attributes {
            for attribute in attributes.iter() {
                let attribute = attribute?;
                if options.is_dropped_attribute(attribute.name) {
                    continue;
                }
                let key = [options.attribute_prefix.as_bytes(), options.element_name(attribute.name)].concat();
                if seen.contains(&key) {
                    continue;
                }
                let value = unescape_attribute(attribute.value, Some(self.entities))?;
                self.convert_text(field_name, key_spec, &mut entries.fields[0], &key)?;
                seen.push(key);
                self.convert_text(field_name, value_spec, &mut entries.fields[1], &value)?;
                close_list(value_spec, &mut entries.fields[1]);
                entries.len += 1;
                count += 1;
            }
        }
        let text_start = self.text.len();
        // The number of entries after the last one with a LIST value read from elements
        let mut last_list = None;
        // The number of entries after the last one with a VARIANT value read from an element, and whether its value
        // is already an array of repeated elements
        let mut last_variant: Option<(usize, bool)> = None;
        if !self_closing {
            loop {
                let position = tokenizer.position();
                match tokenizer.next_token()? {
                    Some(Token::StartTag { name: child, attributes, self_closing }) => {
                        let key = options.element_name(child);
                        let Kind::List(item) = &value_spec.kind else {
                            if let Some((after, is_array)) =
                                last_variant.filter(|_| seen.last().is_some_and(|k| k == key))
                            {
                                if after == entries.len {
                                    // A VARIANT value repeated next to it: an array of the occurrences
                                    self.variant_repeat(
                                        tokenizer,
                                        field_name,
                                        child,
                                        attributes,
                                        self_closing,
                                        value_spec,
                                        &mut entries.fields[1],
                                        depth + 1,
                                        is_array,
                                    )?;
                                    last_variant = Some((after, true));
                                    continue;
                                }
                            }
                            if seen.contains(key) {
                                if !self_closing {
                                    tokenizer.skip_element_of(child)?;
                                }
                                continue;
                            }
                            seen.push(key.to_vec());
                            self.convert_text(field_name, key_spec, &mut entries.fields[0], key)?;
                            self.element(
                                tokenizer,
                                field_name,
                                child,
                                attributes,
                                self_closing,
                                value_spec,
                                &mut entries.fields[1],
                                depth + 1,
                            )?;
                            entries.len += 1;
                            count += 1;
                            if matches!(value_spec.kind, Kind::Variant) {
                                last_variant = Some((entries.len, false));
                            }
                            continue;
                        };
                        let (keys, values) = entries.fields.split_at_mut(1);
                        let Builder::List(values) = &mut values[0] else { unreachable!() };
                        if seen.last().is_some_and(|k| k == key) && last_list == Some(entries.len) {
                            // Reopen the previous entry's list to add to it
                            let last = values.entries.pop().unwrap();
                            if values.nulls.last() == Some(&(values.entries.len() as u32)) {
                                values.nulls.pop();
                            }
                            values.open = Some(last.offset);
                        } else if seen.contains(key) {
                            if !self_closing {
                                tokenizer.skip_element_of(child)?;
                            }
                            continue;
                        } else {
                            seen.push(key.to_vec());
                            self.convert_text(field_name, key_spec, &mut keys[0], key)?;
                            entries.len += 1;
                            count += 1;
                            last_list = Some(entries.len);
                            values.open();
                        }
                        if matches!(item.kind, Kind::Struct(_) | Kind::List(_) | Kind::Map(_) | Kind::Variant) {
                            self.element(
                                tokenizer,
                                field_name,
                                child,
                                attributes,
                                self_closing,
                                item,
                                &mut values.child,
                                depth + 1,
                            )?;
                        } else {
                            self.items(
                                tokenizer,
                                field_name,
                                child,
                                self_closing,
                                item,
                                &mut values.child,
                                depth + 1,
                                false,
                            )?;
                        }
                        values.close();
                    }
                    Some(Token::EndTag { name: end }) => {
                        if end != name {
                            return Err(self.error_at(
                                tokenizer,
                                position,
                                format!("end tag </{}> does not match <{}>", lossy(end), lossy(name)),
                            ));
                        }
                        break;
                    }
                    Some(Token::Text(text)) => {
                        unescape_into(text, Some(self.entities), &mut self.text)
                            .map_err(|e| self.error_at(tokenizer, position + e.offset, e.message))?;
                    }
                    Some(Token::CData(text)) => self.text.extend_from_slice(text),
                    Some(Token::Comment(_) | Token::ProcessingInstruction { .. }) => {}
                    Some(Token::Doctype(_)) => {
                        return Err(self.error_at(tokenizer, position, "DOCTYPE inside an element"))
                    }
                    None => {
                        return Err(self.error_at(tokenizer, position, "unexpected end of input inside an element"))
                    }
                }
            }
        }
        let text = std::mem::take(&mut self.text);
        let value = trim_whitespace(&text[text_start..]);
        if !value.is_empty() && !seen.contains(options.value_tag.as_bytes()) {
            let key = options.value_tag.clone();
            self.convert_text(field_name, key_spec, &mut entries.fields[0], key.as_bytes())?;
            self.convert_text(field_name, value_spec, &mut entries.fields[1], value)?;
            close_list(value_spec, &mut entries.fields[1]);
            entries.len += 1;
            count += 1;
        }
        self.text = text;
        self.text.truncate(text_start);
        if count == 0 {
            list.push_null();
        } else {
            list.open = Some((entries.len - count) as u64);
            list.close();
        }
        Ok(())
    }

    /// Whether the element whose start tag was just read is NULL: holding a null value only, or (with `empty`)
    /// nothing. Then it is read past its end tag; otherwise the position is left at its content.
    fn null_element(&self, tokenizer: &mut Tokenizer<'_>, name: &[u8], self_closing: bool, empty: bool) -> bool {
        if self_closing {
            return true;
        }
        let input = tokenizer.input();
        let after = tokenizer.position();
        let Some(text_end) = xml_format::tokenizer::find_byte(input, after, b'<') else { return false };
        let text = trim_whitespace(&input[after..text_end]);
        if (text.is_empty() && !empty) || !self.options.is_null(text) {
            return false;
        }
        tokenizer.set_position(text_end);
        if let Ok(Some(Token::EndTag { name: end })) = tokenizer.next_token() {
            if end == name {
                return true;
            }
        }
        tokenizer.set_position(after);
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn struct_element(
        &mut self,
        tokenizer: &mut Tokenizer<'_>,
        name: &[u8],
        attributes: Attributes<'_>,
        self_closing: bool,
        spec: &StructSpec,
        builder: &mut StructBuilder,
        depth: usize,
    ) -> ParseResult<()> {
        if depth > MAX_DEPTH {
            return Err(self.error_at(tokenizer, tokenizer.position(), "elements are nested too deeply"));
        }
        let options = self.options;
        builder.filled.iter_mut().for_each(|f| *f = false);
        // An attribute named like the value tag fills the value field when the element has no text
        let mut value_attribute = None;
        if spec.has_attributes() && !options.exclude_attributes && !attributes.is_empty() {
            // Once every attribute field has its value, the other attributes need not be read
            let mut remaining = if spec.list_attributes { usize::MAX } else { spec.attribute_count() };
            for attribute in attributes.iter() {
                if remaining == 0 {
                    break;
                }
                let attribute = attribute?;
                if options.is_dropped_attribute(attribute.name) {
                    continue;
                }
                let Some(index) = spec.attribute(options.element_name(attribute.name)) else { continue };
                // Attributes named alike but for case are items of a LIST field, else the first is the value
                if builder.filled[index] && !matches!(spec.fields[index].spec.kind, Kind::List(_)) {
                    continue;
                }
                let value = unescape_attribute(attribute.value, Some(self.entities))?;
                remaining = remaining.saturating_sub(1);
                if spec.value_field == Some(index) {
                    value_attribute.get_or_insert(value.into_owned());
                    continue;
                }
                let field = &spec.fields[index];
                self.convert_text(&field.name, &field.spec, &mut builder.fields[index], &value)?;
                builder.filled[index] = true;
            }
        }
        let text_start = self.text.len();
        let wildcard_start = self.wildcard.len();
        // Whitespace only between child elements is layout, not the value
        let mut has_children = false;
        if !self_closing {
            let mut hint = usize::MAX;
            // Fields still without a value; once there are none, the rest of the element is only skipped
            let mut unfilled =
                if spec.stops_early { builder.filled.iter().filter(|f| !**f).count() } else { usize::MAX };
            // The VARIANT fields that repeated elements made arrays of
            let mut variant_arrays: Vec<usize> = Vec::new();
            loop {
                if unfilled == 0 {
                    tokenizer.skip_element_of(name)?;
                    has_children = true;
                    break;
                }
                let position = tokenizer.position();
                match tokenizer.next_token()? {
                    Some(Token::StartTag { name: child, attributes, self_closing }) => {
                        has_children = true;
                        let Some(index) = spec.element(options.element_name(child), hint) else {
                            if !self_closing {
                                tokenizer.skip_element_of(child)?;
                            }
                            if let Some(wildcard) = spec.wildcard_field {
                                if !spec.is_known(options.element_name(child)) {
                                    let xml = &tokenizer.input()[position..tokenizer.position()];
                                    let field = &spec.fields[wildcard];
                                    if matches!(field.spec.kind, Kind::List(_)) {
                                        self.convert_text(
                                            &field.name,
                                            &field.spec,
                                            &mut builder.fields[wildcard],
                                            xml,
                                        )?;
                                        builder.filled[wildcard] = true;
                                    } else {
                                        self.wildcard.extend_from_slice(xml);
                                    }
                                }
                            }
                            continue;
                        };
                        hint = spec.element_hint(index);
                        let field = &spec.fields[index];
                        match &field.spec.kind {
                            Kind::List(item) => {
                                let Builder::List(list) = &mut builder.fields[index] else { unreachable!() };
                                list.open();
                                if matches!(item.kind, Kind::Struct(_) | Kind::List(_) | Kind::Map(_) | Kind::Variant) {
                                    self.element(
                                        tokenizer,
                                        &field.name,
                                        child,
                                        attributes,
                                        self_closing,
                                        item,
                                        &mut list.child,
                                        depth + 1,
                                    )?;
                                } else {
                                    self.items(
                                        tokenizer,
                                        &field.name,
                                        child,
                                        self_closing,
                                        item,
                                        &mut list.child,
                                        depth + 1,
                                        false,
                                    )?;
                                }
                                builder.filled[index] = true;
                            }
                            Kind::Variant if builder.filled[index] => {
                                // A repeated element of a VARIANT: an array of the occurrences
                                let is_array = variant_arrays.contains(&index);
                                self.variant_repeat(
                                    tokenizer,
                                    &field.name,
                                    child,
                                    attributes,
                                    self_closing,
                                    &field.spec,
                                    &mut builder.fields[index],
                                    depth + 1,
                                    is_array,
                                )?;
                                if !is_array {
                                    variant_arrays.push(index);
                                }
                            }
                            _ if builder.filled[index] => {
                                // A repeated element of a field that is not a list: the first occurrence wins
                                if !self_closing {
                                    tokenizer.skip_element_of(child)?;
                                }
                            }
                            _ => {
                                self.element(
                                    tokenizer,
                                    &field.name,
                                    child,
                                    attributes,
                                    self_closing,
                                    &field.spec,
                                    &mut builder.fields[index],
                                    depth + 1,
                                )?;
                                builder.filled[index] = true;
                                unfilled = unfilled.wrapping_sub(1);
                            }
                        }
                    }
                    Some(Token::EndTag { name: end }) => {
                        if end != name {
                            return Err(self.error_at(
                                tokenizer,
                                position,
                                format!("end tag </{}> does not match <{}>", lossy(end), lossy(name)),
                            ));
                        }
                        break;
                    }
                    Some(Token::Text(text)) => {
                        if spec.value_field.is_some() {
                            unescape_into(text, Some(self.entities), &mut self.text)
                                .map_err(|e| self.error_at(tokenizer, position + e.offset, e.message))?;
                        }
                    }
                    Some(Token::CData(text)) => {
                        if spec.value_field.is_some() {
                            self.text.extend_from_slice(text);
                        }
                    }
                    Some(Token::Comment(_) | Token::ProcessingInstruction { .. }) => {}
                    Some(Token::Doctype(_)) => {
                        return Err(self.error_at(tokenizer, position, "DOCTYPE inside an element"))
                    }
                    None => {
                        return Err(self.error_at(
                            tokenizer,
                            position,
                            format!("unexpected end of input inside <{}>", lossy(name)),
                        ))
                    }
                }
            }
        }
        if let Some(value_index) = spec.value_field {
            if !builder.filled[value_index]
                && self.text.len() > text_start
                && (!is_all_whitespace(&self.text[text_start..]) || (!options.trim_whitespace && !has_children))
            {
                let text = std::mem::take(&mut self.text);
                let field = &spec.fields[value_index];
                let result =
                    self.convert_text(&field.name, &field.spec, &mut builder.fields[value_index], &text[text_start..]);
                self.text = text;
                result?;
                builder.filled[value_index] = true;
            } else if let Some(value) = value_attribute.filter(|_| !builder.filled[value_index]) {
                let field = &spec.fields[value_index];
                self.convert_text(&field.name, &field.spec, &mut builder.fields[value_index], &value)?;
                builder.filled[value_index] = true;
            }
        }
        self.text.truncate(text_start);
        if let Some(wildcard) = spec.wildcard_field {
            if self.wildcard.len() > wildcard_start && !builder.filled[wildcard] {
                let xml = std::mem::take(&mut self.wildcard);
                let field = &spec.fields[wildcard];
                let result =
                    self.convert_text(&field.name, &field.spec, &mut builder.fields[wildcard], &xml[wildcard_start..]);
                self.wildcard = xml;
                result?;
                builder.filled[wildcard] = true;
            }
            self.wildcard.truncate(wildcard_start);
        }
        for (index, field) in builder.fields.iter_mut().enumerate() {
            match field {
                // A LIST field collects its items in place; a MAP field is read as a whole
                Builder::List(list) if matches!(spec.fields[index].spec.kind, Kind::List(_)) => list.close(),
                _ if builder.filled[index] => {}
                _ => field.push_null(),
            }
        }
        builder.len += 1;
        Ok(())
    }

    /// Reads the items of a list of primitives from an element. Each occurrence of a list field's element is one item
    /// -- unless its content is child elements only, in which case the element wraps the items
    /// (`<tags><tag>a</tag><tag>b</tag></tags>` read as `tags VARCHAR[]` is `['a', 'b']`). With `wrapper` set the
    /// child elements are always the items.
    #[allow(clippy::too_many_arguments)]
    fn items(
        &mut self,
        tokenizer: &mut Tokenizer<'_>,
        field_name: &str,
        name: &[u8],
        self_closing: bool,
        item: &Spec,
        builder: &mut Builder,
        depth: usize,
        wrapper: bool,
    ) -> ParseResult<()> {
        if self_closing {
            if !wrapper {
                builder.push_null();
            }
            return Ok(());
        }
        if !wrapper {
            if let Some(result) = self.simple_text(tokenizer, field_name, name, item, builder) {
                return result;
            }
        }
        let content_start = tokenizer.position();
        let text_start = self.text.len();
        let mut items = 0usize;
        loop {
            let position = tokenizer.position();
            match tokenizer.next_token()? {
                Some(Token::StartTag { name: child, attributes, self_closing: child_closing }) => {
                    if !wrapper && items == 0 && !is_all_whitespace(&self.text[text_start..]) {
                        // Mixed content: read the element as one value after all
                        tokenizer.set_position(content_start);
                        self.text.truncate(text_start);
                        return self.primitive_element(tokenizer, field_name, name, false, item, builder, depth);
                    }
                    self.text.truncate(text_start);
                    self.element(tokenizer, field_name, child, attributes, child_closing, item, builder, depth + 1)?;
                    items += 1;
                }
                Some(Token::EndTag { name: end }) => {
                    if end != name {
                        return Err(self.error_at(
                            tokenizer,
                            position,
                            format!("end tag </{}> does not match <{}>", lossy(end), lossy(name)),
                        ));
                    }
                    break;
                }
                Some(Token::Text(text)) => {
                    if items == 0 {
                        unescape_into(text, Some(self.entities), &mut self.text)
                            .map_err(|e| self.error_at(tokenizer, position + e.offset, e.message))?;
                    }
                }
                Some(Token::CData(text)) => {
                    if items == 0 {
                        self.text.extend_from_slice(text);
                    }
                }
                Some(Token::Comment(_) | Token::ProcessingInstruction { .. }) => {}
                Some(Token::Doctype(_)) => return Err(self.error_at(tokenizer, position, "DOCTYPE inside an element")),
                None => {
                    return Err(self.error_at(
                        tokenizer,
                        position,
                        format!("unexpected end of input inside <{}>", lossy(name)),
                    ))
                }
            }
        }
        // A single item: the element's own text (in a list's own element, only when it is not just whitespace)
        if items == 0 && (!wrapper || !is_all_whitespace(&self.text[text_start..])) {
            let text = std::mem::take(&mut self.text);
            let result = self.convert_text_or_null(field_name, item, builder, &text[text_start..]);
            self.text = text;
            self.text.truncate(text_start);
            return result;
        }
        self.text.truncate(text_start);
        Ok(())
    }

    fn convert_text_or_null(
        &mut self,
        field_name: &str,
        spec: &Spec,
        builder: &mut Builder,
        text: &[u8],
    ) -> ParseResult<()> {
        let trimmed = if self.options.trim_whitespace { trim_whitespace(text) } else { text };
        if self.options.is_null(trimmed) && !matches!(spec.kind, Kind::List(_)) {
            builder.push_null();
            return Ok(());
        }
        match &spec.kind {
            Kind::List(_) | Kind::Struct(_) | Kind::Map(_) => self.convert_text(field_name, spec, builder, text),
            // A primitive, already trimmed and known not to be NULL
            kind => append_text(kind, builder, trimmed, &self.convert).map_err(|e| RecordError::Convert {
                field: field_name.to_string(),
                value: lossy(trimmed),
                type_name: spec.logical_type.to_text(),
                message: e.message,
            }),
        }
    }

    /// The common case of an element: text, then its end tag. Reads it as a primitive; `None` if the element is not
    /// like that, without consuming anything.
    #[inline]
    fn simple_text(
        &mut self,
        tokenizer: &mut Tokenizer<'_>,
        field_name: &str,
        name: &[u8],
        spec: &Spec,
        builder: &mut Builder,
    ) -> Option<ParseResult<()>> {
        let content_start = tokenizer.position();
        let input = tokenizer.input();
        let text_end = xml_format::tokenizer::find_byte(input, content_start, b'<')?;
        let close = text_end + 2 + name.len();
        if input.get(text_end + 1) != Some(&b'/')
            || input.get(text_end + 2..close) != Some(name)
            || input.get(close) != Some(&b'>')
        {
            return None;
        }
        let raw = &input[content_start..text_end];
        let text: Cow<'_, [u8]> = match xml_format::escape::unescape(raw, Some(self.entities)) {
            Ok(text) => text,
            Err(e) => return Some(Err(self.error_at(tokenizer, content_start + e.offset, e.message))),
        };
        tokenizer.set_position(close + 1);
        Some(self.convert_text_or_null(field_name, spec, builder, &text))
    }

    /// Reads an element into a primitive: its text, or for VARCHAR an element with child elements as its inner XML.
    #[allow(clippy::too_many_arguments)]
    fn primitive_element(
        &mut self,
        tokenizer: &mut Tokenizer<'_>,
        field_name: &str,
        name: &[u8],
        self_closing: bool,
        spec: &Spec,
        builder: &mut Builder,
        depth: usize,
    ) -> ParseResult<()> {
        if self_closing {
            builder.push_null();
            return Ok(());
        }
        let content_start = tokenizer.position();
        let input = tokenizer.input();
        if let Some(result) = self.simple_text(tokenizer, field_name, name, spec, builder) {
            return result;
        }
        let text_start = self.text.len();
        let mut nested = 0usize;
        let mut has_children = false;
        loop {
            let position = tokenizer.position();
            match tokenizer.next_token()? {
                Some(Token::StartTag { self_closing, .. }) => {
                    has_children = true;
                    if depth + nested > MAX_DEPTH {
                        return Err(self.error_at(tokenizer, position, "elements are nested too deeply"));
                    }
                    if !self_closing {
                        nested += 1;
                    }
                }
                Some(Token::EndTag { name: end }) => {
                    if nested == 0 {
                        if end != name {
                            return Err(self.error_at(
                                tokenizer,
                                position,
                                format!("end tag </{}> does not match <{}>", lossy(end), lossy(name)),
                            ));
                        }
                        if has_children && matches!(spec.kind, Kind::Varchar) {
                            // The markup of the content, as written
                            let raw = &input[content_start..position];
                            self.text.truncate(text_start);
                            let raw = if self.options.trim_whitespace { trim_whitespace(raw) } else { raw };
                            return self.convert_text_or_null(field_name, spec, builder, raw);
                        }
                        break;
                    }
                    nested -= 1;
                }
                Some(Token::Text(text)) => {
                    unescape_into(text, Some(self.entities), &mut self.text)
                        .map_err(|e| self.error_at(tokenizer, position + e.offset, e.message))?;
                }
                Some(Token::CData(text)) => self.text.extend_from_slice(text),
                Some(Token::Comment(_) | Token::ProcessingInstruction { .. }) => {}
                Some(Token::Doctype(_)) => return Err(self.error_at(tokenizer, position, "DOCTYPE inside an element")),
                None => {
                    return Err(self.error_at(
                        tokenizer,
                        position,
                        format!("unexpected end of input inside <{}>", lossy(name)),
                    ))
                }
            }
        }
        let text = std::mem::take(&mut self.text);
        let result = self.convert_text_or_null(field_name, spec, builder, &text[text_start..]);
        self.text = text;
        self.text.truncate(text_start);
        result
    }
}
