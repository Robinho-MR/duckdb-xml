//! Schema inference: the type of the records of a document, from a sample of them.
//!
//! The mapping follows Spark's XML data source, which is what most tooling expects:
//!
//! * an element with only text is a primitive, typed by its text (an empty element is NULL);
//! * an element with attributes or child elements is a STRUCT, with a field per attribute (named with the attribute
//!   prefix, `_` by default), a field per child element, and a field for its text (named by the value tag,
//!   `_VALUE` by default) if it has any;
//! * a child element that occurs more than once within the same parent is a LIST.
//!
//! Types merge over the sample: an element that is a STRUCT in one record and a primitive in another becomes a
//! STRUCT whose value tag field holds the primitive; one that is repeated anywhere is a LIST everywhere; numbers
//! widen, and unrelated primitives become VARCHAR.
use std::collections::HashMap;

use crate::error::{XmlError, XmlResult};
use crate::escape::{unescape_attribute, unescape_into, EntityMap};
use crate::tokenizer::{is_all_whitespace, local_name, trim_whitespace, Token, Tokenizer};
use crate::values::{InferTypes, Primitive};

/// Elements nested deeper than this are rejected rather than overflowing the stack.
pub const MAX_DEPTH: usize = 512;

/// An inferred type.
#[derive(Debug, Clone, PartialEq)]
pub enum XmlType {
    /// Only NULLs (empty elements) were seen.
    Null,
    Primitive(Primitive),
    Struct(StructType),
    List(Box<XmlType>),
}

/// The fields of a STRUCT, in the order they were first seen. Names that differ in case only are one field (named as
/// first seen), as DuckDB's names are case-insensitive.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StructType {
    pub fields: Vec<(String, XmlType)>,
    index: HashMap<String, usize>,
    /// By lowercased name.
    folded: HashMap<String, usize>,
}

impl StructType {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_fields(fields: Vec<(String, XmlType)>) -> Self {
        let index = fields.iter().enumerate().map(|(i, (name, _))| (name.clone(), i)).collect();
        let mut folded = HashMap::new();
        for (i, (name, _)) in fields.iter().enumerate() {
            folded.entry(name.to_lowercase()).or_insert(i);
        }
        StructType { fields, index, folded }
    }

    pub fn get(&self, name: &str) -> Option<&XmlType> {
        self.position(name).map(|i| &self.fields[i].1)
    }

    pub fn position(&self, name: &str) -> Option<usize> {
        self.index.get(name).copied().or_else(|| self.folded.get(&name.to_lowercase()).copied())
    }

    /// The position of the field `prefix` + `name`, looked for where `hint` says first (and moved past it), and then
    /// among all fields by bytes; `None` when no field has those bytes as its name.
    #[inline]
    pub fn find_hinted(&self, prefix: &[u8], name: &[u8], hint: &mut usize) -> Option<usize> {
        let matches = |field: &str| {
            let field = field.as_bytes();
            field.len() == prefix.len() + name.len() && field.starts_with(prefix) && &field[prefix.len()..] == name
        };
        let found = match self.fields.get(*hint) {
            Some((field, _)) if matches(field) => Some(*hint),
            _ if self.fields.len() <= 16 => self.fields.iter().position(|(field, _)| matches(field)),
            _ => None,
        };
        if let Some(index) = found {
            *hint = index + 1;
        }
        found
    }

    /// Adds a field, merging it with an existing one of the same name.
    pub fn add(&mut self, name: &str, ty: XmlType, value_tag: &str) {
        match self.position(name) {
            Some(i) => {
                let existing = std::mem::replace(&mut self.fields[i].1, XmlType::Null);
                self.fields[i].1 = merge(existing, ty, value_tag);
            }
            None => {
                self.index.insert(name.to_string(), self.fields.len());
                self.folded.insert(name.to_lowercase(), self.fields.len());
                self.fields.push((name.to_string(), ty));
            }
        }
    }
}

/// How elements map to types; shared by inference and the scan.
#[derive(Debug, Clone)]
pub struct MappingOptions {
    /// Prefix of the fields attributes become.
    pub attribute_prefix: String,
    /// Name of the field the text of an element with attributes or children becomes.
    pub value_tag: String,
    /// Leave attributes out.
    pub exclude_attributes: bool,
    /// Strip namespace prefixes from element and attribute names, and drop `xmlns` declarations.
    pub ignore_namespaces: bool,
    /// Trim whitespace around text values.
    pub trim_whitespace: bool,
    /// Text values that are read as NULL (compared after trimming).
    pub null_values: Vec<Vec<u8>>,
    /// Name of the field that collects, as XML, the child elements no other field of its STRUCT reads.
    pub wildcard_column: Option<String>,
    /// Name of the column that holds each record as a whole, as a VARIANT (Spark's `singleVariantColumn`).
    pub single_variant_column: Option<String>,
    /// When writing, the element of each inner list of a list of lists.
    pub array_element_name: String,
    pub types: InferTypes,
}

impl Default for MappingOptions {
    fn default() -> Self {
        MappingOptions {
            attribute_prefix: "_".to_string(),
            value_tag: "_VALUE".to_string(),
            exclude_attributes: false,
            ignore_namespaces: false,
            trim_whitespace: true,
            null_values: Vec::new(),
            wildcard_column: None,
            single_variant_column: None,
            array_element_name: "item".to_string(),
            types: InferTypes::default(),
        }
    }
}

impl MappingOptions {
    /// The name an element or attribute is known by.
    #[inline]
    pub fn element_name<'a>(&self, name: &'a [u8]) -> &'a [u8] {
        if self.ignore_namespaces {
            local_name(name)
        } else {
            name
        }
    }

    /// Whether an attribute is a namespace declaration, which is not data (as in Spark, whose StAX parser does not
    /// report them as attributes).
    #[inline]
    pub fn is_dropped_attribute(&self, name: &[u8]) -> bool {
        name == b"xmlns" || name.starts_with(b"xmlns:")
    }

    #[inline]
    pub fn is_null(&self, text: &[u8]) -> bool {
        text.is_empty() || self.null_values.iter().any(|null| null == text)
    }

    fn classify(&self, text: &[u8]) -> XmlType {
        let text = if self.trim_whitespace { trim_whitespace(text) } else { text };
        if self.is_null(text) {
            return XmlType::Null;
        }
        XmlType::Primitive(self.types.classify(text))
    }
}

/// Merges two types; see the [module documentation](self).
pub fn merge(a: XmlType, b: XmlType, value_tag: &str) -> XmlType {
    match (a, b) {
        (XmlType::Null, other) | (other, XmlType::Null) => other,
        (XmlType::List(a), XmlType::List(b)) => XmlType::List(Box::new(merge(*a, *b, value_tag))),
        // Fields keep the order they were first seen in: `a`'s first
        (XmlType::List(a), other) => XmlType::List(Box::new(merge(*a, other, value_tag))),
        (other, XmlType::List(b)) => XmlType::List(Box::new(merge(other, *b, value_tag))),
        (XmlType::Struct(mut a), XmlType::Struct(b)) => {
            for (name, ty) in b.fields {
                a.add(&name, ty, value_tag);
            }
            XmlType::Struct(a)
        }
        (XmlType::Struct(mut s), primitive @ XmlType::Primitive(_))
        | (primitive @ XmlType::Primitive(_), XmlType::Struct(mut s)) => {
            s.add(value_tag, primitive, value_tag);
            XmlType::Struct(s)
        }
        (XmlType::Primitive(a), XmlType::Primitive(b)) => XmlType::Primitive(a.merge(b)),
    }
}

/// Accumulates the type of the records of a document.
#[derive(Debug, Clone)]
pub struct Inferrer {
    pub options: MappingOptions,
    pub record_type: XmlType,
    pub records: usize,
    text: Vec<u8>,
    /// How often each field occurred in the elements being read, for all of them (each from an offset).
    counts: Vec<u32>,
    name: String,
}

impl Inferrer {
    pub fn new(options: MappingOptions) -> Self {
        Inferrer {
            options,
            record_type: XmlType::Null,
            records: 0,
            text: Vec::new(),
            counts: Vec::new(),
            name: String::new(),
        }
    }

    /// Adds one record (the bytes of its element) to the sample. The types of a record are merged into the sample's
    /// as they are read, so a record that turns out not to be well-formed may have added the fields before the error.
    pub fn add_record(&mut self, record: &[u8], entities: &EntityMap, base_offset: usize) -> XmlResult<()> {
        let mut tokenizer = Tokenizer::with_offset(record, base_offset);
        loop {
            match tokenizer.next_token()? {
                Some(Token::StartTag { name, attributes, self_closing }) => {
                    let mut record_type = std::mem::replace(&mut self.record_type, XmlType::Null);
                    let result = self.element_into(
                        &mut record_type,
                        &mut tokenizer,
                        name,
                        attributes,
                        self_closing,
                        entities,
                        0,
                    );
                    self.record_type = record_type;
                    self.counts.clear();
                    self.text.clear();
                    result?;
                    self.records += 1;
                    return Ok(());
                }
                Some(Token::Text(text)) if is_all_whitespace(text) => {}
                Some(Token::Comment(_) | Token::ProcessingInstruction { .. }) => {}
                Some(_) => {
                    return Err(XmlError::new(base_offset + tokenizer.position(), "a record must be an element"))
                }
                None => return Err(XmlError::new(base_offset, "empty record")),
            }
        }
    }

    /// Merges the type of an element into `target`, the type of the field it is (or of the record): what
    /// `merge(target, type of the element)` gives, without building that type.
    #[allow(clippy::too_many_arguments)]
    fn element_into(
        &mut self,
        mut target: &mut XmlType,
        tokenizer: &mut Tokenizer<'_>,
        name: &[u8],
        attributes: crate::tokenizer::Attributes<'_>,
        self_closing: bool,
        entities: &EntityMap,
        depth: usize,
    ) -> XmlResult<()> {
        if depth > MAX_DEPTH {
            return Err(XmlError::new(
                tokenizer.base_offset() + tokenizer.position(),
                "elements are nested too deeply",
            ));
        }
        // Merging into a list merges into its element type
        while let XmlType::List(inner) = target {
            target = inner;
        }
        // A primitive merged with a STRUCT becomes its value tag field, after the fields of the element
        let mut pending: Option<XmlType> = None;
        let mut has_fields = false;
        let counts_start = self.counts.len();
        // Where the next field is likely to be: elements mostly have their fields in the same order
        let mut hint = 0;
        if !self.options.exclude_attributes && !attributes.is_empty() {
            let mut seen: Vec<&[u8]> = Vec::new();
            for attribute in attributes.iter() {
                let attribute = attribute?;
                if self.options.is_dropped_attribute(attribute.name) {
                    continue;
                }
                // A repeated attribute, which is malformed, counts once
                let repeated = seen.contains(&attribute.name);
                if !repeated {
                    seen.push(attribute.name);
                }
                let value = unescape_attribute(attribute.value, Some(entities))?;
                let fields = promote(target, &mut pending);
                has_fields = true;
                let prefix = self.options.attribute_prefix.as_bytes();
                let name = self.options.element_name(attribute.name);
                let index = match fields.find_hinted(prefix, name, &mut hint) {
                    // Nothing widens VARCHAR: the value need not be classified
                    Some(index) if fields.fields[index].1 == XmlType::Primitive(Primitive::Varchar) => index,
                    Some(index) => {
                        let ty = self.options.classify(&value);
                        merge_into(&mut fields.fields[index].1, ty, &self.options.value_tag);
                        index
                    }
                    None => {
                        let ty = self.options.classify(&value);
                        self.name.clear();
                        self.name.push_str(&self.options.attribute_prefix);
                        push_lossy(&mut self.name, name);
                        fields.add(&self.name, ty, &self.options.value_tag);
                        fields.position(&self.name).unwrap_or(fields.fields.len() - 1)
                    }
                };
                // Counted as a child is: without a prefix, an element of the same name makes the field a list, as
                // do attributes named alike but for case, which DuckDB's column names do not tell apart
                let slot = counts_start + index;
                if self.counts.len() <= slot {
                    self.counts.resize(slot + 1, 0);
                }
                if !repeated {
                    self.counts[slot] += 1;
                }
            }
        }
        let mut has_text = false;
        let mut has_children = false;
        let text_start = self.text.len();
        if !self_closing {
            loop {
                let position = tokenizer.position();
                match tokenizer.next_token()? {
                    Some(Token::StartTag { name: child, attributes, self_closing }) => {
                        let fields = promote(target, &mut pending);
                        has_fields = true;
                        has_children = true;
                        let child_name = self.options.element_name(child);
                        let index = match fields.find_hinted(b"", child_name, &mut hint) {
                            Some(index) => index,
                            None => {
                                self.name.clear();
                                push_lossy(&mut self.name, child_name);
                                match fields.position(&self.name) {
                                    Some(index) => index,
                                    None => {
                                        fields.add(&self.name, XmlType::Null, &self.options.value_tag);
                                        fields.fields.len() - 1
                                    }
                                }
                            }
                        };
                        let slot = counts_start + index;
                        if self.counts.len() <= slot {
                            self.counts.resize(slot + 1, 0);
                        }
                        self.counts[slot] += 1;
                        let field = &mut fields.fields[index].1;
                        let mut child_type = std::mem::replace(field, XmlType::Null);
                        let result = self.element_into(
                            &mut child_type,
                            tokenizer,
                            child,
                            attributes,
                            self_closing,
                            entities,
                            depth + 1,
                        );
                        if let XmlType::Struct(fields) = target {
                            fields.fields[index].1 = child_type;
                        }
                        result?;
                    }
                    Some(Token::EndTag { name: end }) => {
                        if end != name {
                            return Err(XmlError::new(
                                tokenizer.base_offset() + position,
                                format!("end tag </{}> does not match <{}>", lossy(end), lossy(name)),
                            ));
                        }
                        break;
                    }
                    Some(Token::Text(text)) => {
                        if !has_text && is_all_whitespace(text) && self.options.trim_whitespace {
                            continue;
                        }
                        has_text = true;
                        unescape_into(text, Some(entities), &mut self.text)
                            .map_err(|e| XmlError::new(tokenizer.base_offset() + position + e.offset, e.message))?;
                    }
                    Some(Token::CData(text)) => {
                        has_text = true;
                        self.text.extend_from_slice(text);
                    }
                    Some(Token::Comment(_) | Token::ProcessingInstruction { .. }) => {}
                    Some(Token::Doctype(_)) => {
                        return Err(XmlError::new(tokenizer.base_offset() + position, "DOCTYPE inside an element"))
                    }
                    None => {
                        return Err(XmlError::new(
                            tokenizer.base_offset() + position,
                            format!("unexpected end of input inside <{}>", lossy(name)),
                        ))
                    }
                }
            }
        }
        if !has_fields && *target == XmlType::Primitive(Primitive::Varchar) {
            self.text.truncate(text_start);
            return Ok(());
        }
        let options = &self.options;
        let text = &self.text[text_start..];
        // Whitespace between child elements is formatting, not a value
        let layout = has_fields && is_all_whitespace(text) && (options.trim_whitespace || has_children);
        let text_type = if has_text && !layout { options.classify(text) } else { XmlType::Null };
        self.text.truncate(text_start);
        if !has_fields {
            // A text-only (or empty) element: a primitive, or NULL
            let merged = merge(std::mem::replace(target, XmlType::Null), text_type, &options.value_tag);
            *target = merged;
            return Ok(());
        }
        let XmlType::Struct(fields) = target else { unreachable!("an element with fields is a STRUCT") };
        if text_type != XmlType::Null {
            fields.add(&options.value_tag, text_type, &options.value_tag);
        }
        // Children repeated within the element are lists
        for (offset, &count) in self.counts[counts_start..].iter().enumerate() {
            if count > 1 {
                let ty = &mut fields.fields[offset].1;
                if !matches!(ty, XmlType::List(_)) {
                    *ty = XmlType::List(Box::new(std::mem::replace(ty, XmlType::Null)));
                }
            }
        }
        self.counts.truncate(counts_start);
        if let Some(primitive) = pending {
            fields.add(&options.value_tag, primitive, &options.value_tag);
        }
        Ok(())
    }

    /// [`Inferrer::add_record`] as it was first written: each record's type built, then merged. For testing.
    #[doc(hidden)]
    pub fn add_record_reference(&mut self, record: &[u8], entities: &EntityMap, base_offset: usize) -> XmlResult<()> {
        let mut tokenizer = Tokenizer::with_offset(record, base_offset);
        loop {
            match tokenizer.next_token()? {
                Some(Token::StartTag { name, attributes, self_closing }) => {
                    let ty = self.element(&mut tokenizer, name, attributes, self_closing, entities, 0)?;
                    let merged =
                        merge(std::mem::replace(&mut self.record_type, XmlType::Null), ty, &self.options.value_tag);
                    self.record_type = merged;
                    self.records += 1;
                    return Ok(());
                }
                Some(Token::Text(text)) if is_all_whitespace(text) => {}
                Some(Token::Comment(_) | Token::ProcessingInstruction { .. }) => {}
                Some(_) => {
                    return Err(XmlError::new(base_offset + tokenizer.position(), "a record must be an element"))
                }
                None => return Err(XmlError::new(base_offset, "empty record")),
            }
        }
    }

    fn element(
        &mut self,
        tokenizer: &mut Tokenizer<'_>,
        name: &[u8],
        attributes: crate::tokenizer::Attributes<'_>,
        self_closing: bool,
        entities: &EntityMap,
        depth: usize,
    ) -> XmlResult<XmlType> {
        if depth > MAX_DEPTH {
            return Err(XmlError::new(
                tokenizer.base_offset() + tokenizer.position(),
                "elements are nested too deeply",
            ));
        }
        let options = &self.options;
        let mut fields: Option<StructType> = None;
        // How often each child occurred, by field index
        let mut counts: Vec<u32> = Vec::new();
        if !options.exclude_attributes && !attributes.is_empty() {
            for attribute in attributes.iter() {
                let attribute = attribute?;
                if options.is_dropped_attribute(attribute.name) {
                    continue;
                }
                let value = unescape_attribute(attribute.value, Some(entities))?;
                let field = format!("{}{}", options.attribute_prefix, lossy(options.element_name(attribute.name)));
                let ty = options.classify(&value);
                let fields = fields.get_or_insert_with(StructType::new);
                fields.add(&field, ty, &options.value_tag);
                counts.resize(fields.fields.len(), 1);
            }
        }
        if self_closing {
            return Ok(fields.map_or(XmlType::Null, XmlType::Struct));
        }
        let text_start = self.text.len();
        let mut has_text = false;
        let mut has_children = false;
        loop {
            let position = tokenizer.position();
            match tokenizer.next_token()? {
                Some(Token::StartTag { name: child, attributes, self_closing }) => {
                    has_children = true;
                    let ty = self.element(tokenizer, child, attributes, self_closing, entities, depth + 1)?;
                    let options = &self.options;
                    let field = lossy(options.element_name(child));
                    let fields = fields.get_or_insert_with(StructType::new);
                    match fields.position(&field) {
                        Some(i) if i < counts.len() => counts[i] += 1,
                        _ => {}
                    }
                    fields.add(&field, ty, &options.value_tag);
                    counts.resize(fields.fields.len(), 1);
                }
                Some(Token::EndTag { name: end }) => {
                    if end != name {
                        return Err(XmlError::new(
                            tokenizer.base_offset() + position,
                            format!("end tag </{}> does not match <{}>", lossy(end), lossy(name)),
                        ));
                    }
                    break;
                }
                Some(Token::Text(text)) => {
                    if !has_text && is_all_whitespace(text) && self.options.trim_whitespace {
                        continue;
                    }
                    has_text = true;
                    unescape_into(text, Some(entities), &mut self.text)
                        .map_err(|e| XmlError::new(tokenizer.base_offset() + position + e.offset, e.message))?;
                }
                Some(Token::CData(text)) => {
                    has_text = true;
                    self.text.extend_from_slice(text);
                }
                Some(Token::Comment(_) | Token::ProcessingInstruction { .. }) => {}
                Some(Token::Doctype(_)) => {
                    return Err(XmlError::new(tokenizer.base_offset() + position, "DOCTYPE inside an element"))
                }
                None => {
                    return Err(XmlError::new(
                        tokenizer.base_offset() + position,
                        format!("unexpected end of input inside <{}>", lossy(name)),
                    ))
                }
            }
        }
        let options = &self.options;
        let text = &self.text[text_start..];
        // Whitespace between child elements is formatting, not a value
        let layout = fields.is_some() && is_all_whitespace(text) && (options.trim_whitespace || has_children);
        let text_type = if has_text && !layout { options.classify(text) } else { XmlType::Null };
        self.text.truncate(text_start);
        let Some(mut fields) = fields else { return Ok(text_type) };
        if text_type != XmlType::Null {
            fields.add(&options.value_tag, text_type, &options.value_tag);
            counts.resize(fields.fields.len(), 1);
        }
        for (i, count) in counts.iter().enumerate() {
            if *count > 1 {
                let ty = std::mem::replace(&mut fields.fields[i].1, XmlType::Null);
                fields.fields[i].1 = match ty {
                    list @ XmlType::List(_) => list,
                    other => XmlType::List(Box::new(other)),
                };
            }
        }
        Ok(XmlType::Struct(fields))
    }
}

/// Merges `ty` into `slot`, in place for two primitives.
#[inline]
fn merge_into(slot: &mut XmlType, ty: XmlType, value_tag: &str) {
    match (&mut *slot, ty) {
        (XmlType::Primitive(a), XmlType::Primitive(b)) => *a = a.merge(b),
        (_, ty) => *slot = merge(std::mem::replace(slot, XmlType::Null), ty, value_tag),
    }
}

/// Makes `target` a STRUCT, if it is not one, to add the fields of an element to: a primitive it was is added back
/// as the value tag field once the element is read.
fn promote<'t>(target: &'t mut XmlType, pending: &mut Option<XmlType>) -> &'t mut StructType {
    if !matches!(target, XmlType::Struct(_)) {
        match std::mem::replace(target, XmlType::Struct(StructType::new())) {
            XmlType::Null => {}
            primitive => *pending = Some(primitive),
        }
    }
    match target {
        XmlType::Struct(fields) => fields,
        _ => unreachable!("just made a STRUCT"),
    }
}

fn push_lossy(out: &mut String, bytes: &[u8]) {
    match std::str::from_utf8(bytes) {
        Ok(text) => out.push_str(text),
        Err(_) => out.push_str(&String::from_utf8_lossy(bytes)),
    }
}

fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Replaces types that were never seen with a value (NULL) by VARCHAR, recursively.
pub fn finalize(ty: XmlType) -> XmlType {
    match ty {
        XmlType::Null => XmlType::Primitive(Primitive::Varchar),
        XmlType::Primitive(p) => XmlType::Primitive(p),
        XmlType::List(child) => XmlType::List(Box::new(finalize(*child))),
        XmlType::Struct(s) => {
            XmlType::Struct(StructType::from_fields(s.fields.into_iter().map(|(n, t)| (n, finalize(t))).collect()))
        }
    }
}

/// The columns of a scan from the type of its records: the fields of a STRUCT, or a single value tag column.
pub fn record_columns(record_type: XmlType, options: &MappingOptions) -> Vec<(String, XmlType)> {
    match finalize(record_type) {
        XmlType::Struct(s) => s.fields,
        other => vec![(options.value_tag.clone(), other)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Primitive::*;

    fn infer(records: &[&str]) -> Vec<(String, XmlType)> {
        let mut inferrer = Inferrer::new(MappingOptions::default());
        for record in records {
            inferrer.add_record(record.as_bytes(), &EntityMap::default(), 0).unwrap();
        }
        record_columns(inferrer.record_type, &MappingOptions::default())
    }

    fn p(p: Primitive) -> XmlType {
        XmlType::Primitive(p)
    }

    #[test]
    fn attribute_and_element_of_a_name() {
        let options = MappingOptions { attribute_prefix: String::new(), ..MappingOptions::default() };
        let mut inferrer = Inferrer::new(options.clone());
        inferrer.add_record(b"<r a=\"1\"><a>2</a></r>", &EntityMap::default(), 0).unwrap();
        assert_eq!(
            record_columns(inferrer.record_type, &options),
            vec![("a".to_string(), XmlType::List(Box::new(p(BigInt))))]
        );
        // A repeated attribute (malformed) is not a list
        assert_eq!(infer(&["<r x=\"1\" x=\"2\"/>"]), vec![("_x".to_string(), p(BigInt))]);
        // Attributes named alike but for case are
        assert_eq!(infer(&["<r x=\"1\" X=\"2\"/>"]), vec![("_x".to_string(), XmlType::List(Box::new(p(BigInt))))]);
    }

    #[test]
    fn flat_records() {
        let columns = infer(&[
            r#"<book id="1"><title>A</title><price>1.5</price><year>2001</year></book>"#,
            r#"<book id="2"><title>B</title><price>2</price><isbn/></book>"#,
        ]);
        let names: Vec<_> = columns.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["_id", "title", "price", "year", "isbn"]);
        assert_eq!(columns[0].1, p(BigInt));
        assert_eq!(columns[1].1, p(Varchar));
        assert_eq!(columns[2].1, p(Double));
        assert_eq!(columns[3].1, p(BigInt));
        assert_eq!(columns[4].1, p(Varchar));
    }

    #[test]
    fn nested_lists_and_values() {
        let columns = infer(&[
            r#"<r><tag>a</tag><tag>b</tag><author><name>x</name></author><note lang="en">hi</note></r>"#,
            r#"<r><tag>c</tag><note>plain</note></r>"#,
        ]);
        assert_eq!(columns[0], ("tag".to_string(), XmlType::List(Box::new(p(Varchar)))));
        let XmlType::Struct(author) = &columns[1].1 else { panic!() };
        assert_eq!(author.get("name"), Some(&p(Varchar)));
        let XmlType::Struct(note) = &columns[2].1 else { panic!() };
        assert_eq!(note.fields.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), ["_lang", "_VALUE"]);
    }

    #[test]
    fn primitive_records() {
        let columns = infer(&["<v>1</v>", "<v>2.5</v>"]);
        assert_eq!(columns, vec![("_VALUE".to_string(), p(Double))]);
    }

    #[test]
    fn mismatched_tags() {
        let mut inferrer = Inferrer::new(MappingOptions::default());
        assert!(inferrer.add_record(b"<a><b></a></b>", &EntityMap::default(), 0).is_err());
    }
}
