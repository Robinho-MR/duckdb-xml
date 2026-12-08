//! Schemas from XML Schema (XSD) documents, as Spark's `XSDToSchema` derives them: the columns of the records an
//! element declaration describes, as DuckDB type text.
//!
//! Element declarations become columns of their type (named, inline, or by `ref`), repeated ones (`maxOccurs` above
//! 1, also of an enclosing sequence or choice) LISTs, complex types STRUCTs of their attributes (with the attribute
//! prefix) and child elements, simple content the value tag next to the attributes, and extensions of complex types
//! the fields of their base followed by their own. Types defined in terms of themselves are read as VARCHAR, their
//! XML as text.
use std::cell::Cell;
use std::collections::HashMap;

use crate::dom::{Document, NodeId, NodeKind, ParseOptions};
use crate::infer::MappingOptions;

/// A column type derived from a schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchemaType {
    /// A DuckDB type name.
    Scalar(String),
    List(Box<SchemaType>),
    Struct(Vec<(String, SchemaType)>),
}

/// A type that holds the values of both, for an element declared twice: VARCHAR when they differ, the fields of both
/// for two STRUCTs.
fn unify(a: SchemaType, b: SchemaType) -> SchemaType {
    match (a, b) {
        (a, b) if a == b => a,
        (SchemaType::Struct(mut fields), SchemaType::Struct(others)) => {
            for (name, ty) in others {
                match fields.iter_mut().find(|(n, _)| *n == name) {
                    Some((_, existing)) => {
                        let old = std::mem::replace(existing, SchemaType::varchar());
                        *existing = match (old, ty) {
                            (SchemaType::List(x), SchemaType::List(y)) => SchemaType::List(Box::new(unify(*x, *y))),
                            (SchemaType::List(x), y) | (y, SchemaType::List(x)) => {
                                SchemaType::List(Box::new(unify(*x, y)))
                            }
                            (x, y) => unify(x, y),
                        };
                    }
                    None => fields.push((name, ty)),
                }
            }
            SchemaType::Struct(fields)
        }
        _ => SchemaType::varchar(),
    }
}

/// The width and scale of a `DECIMAL(w,s)` type name.
fn decimal_precision(name: &str) -> Option<(u32, u32)> {
    let (width, scale) = name.strip_prefix("DECIMAL(")?.strip_suffix(')')?.split_once(',')?;
    Some((width.trim().parse().ok()?, scale.trim().parse().ok()?))
}

impl SchemaType {
    fn varchar() -> SchemaType {
        SchemaType::Scalar("VARCHAR".into())
    }

    /// The type as DuckDB writes it.
    pub fn to_sql(&self) -> String {
        match self {
            SchemaType::Scalar(name) => name.clone(),
            SchemaType::List(child) => format!("{}[]", child.to_sql()),
            SchemaType::Struct(fields) => {
                let fields: Vec<String> =
                    fields.iter().map(|(name, ty)| format!("{} {}", quote(name), ty.to_sql())).collect();
                format!("STRUCT({})", fields.join(", "))
            }
        }
    }
}

/// A name as a quoted SQL identifier.
pub fn quote(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// The top-level definitions of a schema, by local name.
struct Schema<'d> {
    doc: &'d Document,
    options: &'d MappingOptions,
    elements: HashMap<&'d str, NodeId>,
    complex_types: HashMap<&'d str, NodeId>,
    simple_types: HashMap<&'d str, NodeId>,
    groups: HashMap<&'d str, NodeId>,
    attribute_groups: HashMap<&'d str, NodeId>,
    attributes: HashMap<&'d str, NodeId>,
    /// How deeply the declarations being read nest, and whether they went past [`MAX_NESTING`].
    depth: Cell<usize>,
    too_deep: Cell<bool>,
}

/// Bounds the nesting of declarations, which are read recursively.
const MAX_NESTING: usize = 128;

/// Local part of a QName (`xs:string` is `string`).
fn local(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

fn max_occurs_many(doc: &Document, id: NodeId) -> bool {
    match doc.attribute(id, "maxOccurs") {
        Some("unbounded") => true,
        Some(n) => n.trim().parse::<u64>().is_ok_and(|n| n > 1),
        None => false,
    }
}

/// The DuckDB type of a built-in XSD type.
fn builtin(name: &str) -> Option<&'static str> {
    Some(match name {
        "boolean" => "BOOLEAN",
        "byte" => "TINYINT",
        "short" => "SMALLINT",
        "int" => "INTEGER",
        "long" => "BIGINT",
        "unsignedByte" => "UTINYINT",
        "unsignedShort" => "USMALLINT",
        "unsignedInt" => "UINTEGER",
        "unsignedLong" => "UBIGINT",
        "integer" | "nonNegativeInteger" | "positiveInteger" | "negativeInteger" | "nonPositiveInteger" => "HUGEINT",
        "decimal" => "DECIMAL(38,18)",
        "float" => "FLOAT",
        "double" => "DOUBLE",
        "date" => "DATE",
        "dateTime" | "dateTimeStamp" => "TIMESTAMP",
        "time" => "TIME",
        "string" | "normalizedString" | "token" | "language" | "Name" | "NCName" | "NMTOKEN" | "NMTOKENS" | "ID"
        | "IDREF" | "IDREFS" | "ENTITY" | "ENTITIES" | "anyURI" | "QName" | "NOTATION" | "duration"
        | "dayTimeDuration" | "yearMonthDuration" | "gYear" | "gYearMonth" | "gMonth" | "gMonthDay" | "gDay"
        | "base64Binary" | "hexBinary" | "anySimpleType" | "anyType" | "anyAtomicType" => "VARCHAR",
        _ => return None,
    })
}

impl<'d> Schema<'d> {
    fn new(doc: &'d Document, options: &'d MappingOptions) -> Result<Self, String> {
        let root = doc.document_element();
        if doc.local_name(root) != "schema" {
            return Err(format!("the document element is <{}>, not <xs:schema>", doc.name(root)));
        }
        let mut schema = Schema {
            doc,
            options,
            elements: HashMap::new(),
            complex_types: HashMap::new(),
            simple_types: HashMap::new(),
            groups: HashMap::new(),
            attribute_groups: HashMap::new(),
            attributes: HashMap::new(),
            depth: Cell::new(0),
            too_deep: Cell::new(false),
        };
        for child in schema.elements_of(root) {
            let Some(name) = doc.attribute(child, "name") else { continue };
            let map = match doc.local_name(child) {
                "element" => &mut schema.elements,
                "complexType" => &mut schema.complex_types,
                "simpleType" => &mut schema.simple_types,
                "group" => &mut schema.groups,
                "attributeGroup" => &mut schema.attribute_groups,
                "attribute" => &mut schema.attributes,
                _ => continue,
            };
            map.entry(name).or_insert(child);
        }
        Ok(schema)
    }

    fn elements_of(&self, id: NodeId) -> impl Iterator<Item = NodeId> + 'd {
        let doc = self.doc;
        doc.children(id).filter(move |&c| doc.kind(c) == NodeKind::Element)
    }

    fn child(&self, id: NodeId, name: &str) -> Option<NodeId> {
        self.elements_of(id).find(|&c| self.doc.local_name(c) == name)
    }

    /// Finds the declaration of elements named `name`: a global one, else the first local one in document order.
    fn find_element(&self, name: &str) -> Option<NodeId> {
        if let Some(&id) = self.elements.get(name) {
            return Some(id);
        }
        let doc = self.doc;
        let root = doc.document_element();
        let end = doc.subtree_end(root);
        (root.0..end).map(NodeId).find(|&id| {
            doc.kind(id) == NodeKind::Element
                && doc.local_name(id) == "element"
                && doc.attribute(id, "name") == Some(name)
        })
    }

    /// Runs `read` one level deeper, or gives VARCHAR (and notes it) past the nesting bound.
    fn nested(&self, read: impl FnOnce() -> SchemaType) -> SchemaType {
        if self.depth.get() >= MAX_NESTING {
            self.too_deep.set(true);
            return SchemaType::varchar();
        }
        self.depth.set(self.depth.get() + 1);
        let ty = read();
        self.depth.set(self.depth.get() - 1);
        ty
    }

    /// The type of the content of an element declaration.
    fn element_type(&self, id: NodeId, stack: &mut Vec<NodeId>) -> SchemaType {
        self.nested(|| self.element_type_of(id, stack))
    }

    fn element_type_of(&self, id: NodeId, stack: &mut Vec<NodeId>) -> SchemaType {
        let doc = self.doc;
        if let Some(target) = doc.attribute(id, "ref").and_then(|r| self.elements.get(local(r))) {
            return self.element_type(*target, stack);
        }
        if let Some(type_name) = doc.attribute(id, "type") {
            return self.named_type(type_name, stack);
        }
        if let Some(complex) = self.child(id, "complexType") {
            return self.complex_type(complex, stack);
        }
        if let Some(simple) = self.child(id, "simpleType") {
            return self.simple_type(simple, stack);
        }
        SchemaType::varchar()
    }

    fn named_type(&self, type_name: &str, stack: &mut Vec<NodeId>) -> SchemaType {
        let name = local(type_name);
        // A schema's own definitions take precedence over the built-in names
        if let Some(&complex) = self.complex_types.get(name) {
            return self.complex_type(complex, stack);
        }
        if let Some(&simple) = self.simple_types.get(name) {
            return self.simple_type(simple, stack);
        }
        SchemaType::Scalar(builtin(name).unwrap_or("VARCHAR").into())
    }

    fn simple_type(&self, id: NodeId, stack: &mut Vec<NodeId>) -> SchemaType {
        self.nested(|| self.simple_type_of(id, stack))
    }

    fn simple_type_of(&self, id: NodeId, stack: &mut Vec<NodeId>) -> SchemaType {
        let doc = self.doc;
        if stack.contains(&id) {
            return SchemaType::varchar();
        }
        let Some(restriction) = self.child(id, "restriction") else {
            // A list or union of values: their text
            return SchemaType::varchar();
        };
        stack.push(id);
        let base = match doc.attribute(restriction, "base") {
            Some(base) => self.named_type(base, stack),
            None => match self.child(restriction, "simpleType") {
                Some(inline) => self.simple_type(inline, stack),
                None => SchemaType::varchar(),
            },
        };
        stack.pop();
        // The precision a decimal is restricted to
        let facet = |name: &str| {
            self.child(restriction, name)
                .and_then(|f| doc.attribute(f, "value"))
                .and_then(|v| v.trim().parse::<u32>().ok())
        };
        if let SchemaType::Scalar(base_name) = &base {
            if let Some((base_width, base_scale)) = decimal_precision(base_name) {
                // A restricted base keeps its facets; xs:decimal itself (38,18) has none
                let restricted = (base_width, base_scale) != (38, 18);
                let digits = facet("totalDigits").or(restricted.then_some(base_width));
                let fraction = facet("fractionDigits").or(restricted.then_some(base_scale));
                let (width, scale) = match (digits, fraction) {
                    (None, None) => return base,
                    (Some(digits), Some(fraction)) => (digits, fraction.min(digits)),
                    (None, Some(fraction)) => (38, fraction),
                    // Any of the digits may be fraction digits
                    (Some(digits), None) if digits <= 19 => (2 * digits, digits),
                    (Some(_), None) => (38, 18),
                };
                let scale = scale.min(38);
                let width = width.clamp(scale.max(1), 38);
                return SchemaType::Scalar(format!("DECIMAL({width},{scale})"));
            }
        }
        base
    }

    fn complex_type(&self, id: NodeId, stack: &mut Vec<NodeId>) -> SchemaType {
        if stack.contains(&id) {
            return SchemaType::varchar();
        }
        stack.push(id);
        let mut fields = Vec::new();
        self.complex_fields(id, stack, &mut fields);
        stack.pop();
        if fields.is_empty() {
            return SchemaType::varchar();
        }
        SchemaType::Struct(fields)
    }

    /// Adds the fields of a complex type: attributes first, then the child elements.
    fn complex_fields(&self, id: NodeId, stack: &mut Vec<NodeId>, fields: &mut Vec<(String, SchemaType)>) {
        let doc = self.doc;
        let mut attributes = Vec::new();
        let mut elements = Vec::new();
        let mut value = None;
        for child in self.elements_of(id) {
            match doc.local_name(child) {
                "simpleContent" => {
                    for derivation in self.elements_of(child) {
                        let base = doc.attribute(derivation, "base").map(|b| self.named_type(b, stack));
                        match base {
                            // An extension of a complex type with simple content: its fields, with more attributes
                            Some(SchemaType::Struct(base_fields)) => {
                                for (name, ty) in base_fields {
                                    if name == self.options.value_tag {
                                        value = Some(ty);
                                    } else {
                                        attributes.push((name, ty));
                                    }
                                }
                            }
                            Some(scalar) => value = Some(scalar),
                            None => value = Some(SchemaType::varchar()),
                        }
                        self.attributes_of(derivation, stack, &mut attributes);
                    }
                }
                "complexContent" => {
                    for derivation in self.elements_of(child) {
                        if doc.local_name(derivation) == "extension" {
                            if let Some(SchemaType::Struct(base_fields)) =
                                doc.attribute(derivation, "base").map(|b| self.named_type(b, stack))
                            {
                                fields.extend(base_fields);
                            }
                        }
                        self.attributes_of(derivation, stack, &mut attributes);
                        self.particles_of(derivation, false, stack, &mut elements);
                    }
                }
                _ => {}
            }
        }
        self.attributes_of(id, stack, &mut attributes);
        self.particles_of(id, false, stack, &mut elements);
        for (name, ty) in attributes.into_iter().chain(elements) {
            match fields.iter_mut().find(|(n, _)| *n == name) {
                // An element declared twice (in a choice, or around others) is repeated
                Some((_, existing)) => {
                    let item = |ty: SchemaType| match ty {
                        SchemaType::List(item) => *item,
                        other => other,
                    };
                    let old = item(std::mem::replace(existing, SchemaType::varchar()));
                    *existing = SchemaType::List(Box::new(unify(old, item(ty))));
                }
                None => fields.push((name, ty)),
            }
        }
        // Mixed content: its text is the value, as reading without a schema infers
        let is_mixed = |node| doc.attribute(node, "mixed").is_some_and(|m| m.trim() == "true" || m.trim() == "1");
        let mixed = is_mixed(id)
            || self.elements_of(id).any(|child| doc.local_name(child) == "complexContent" && is_mixed(child));
        if value.is_none() && mixed && !fields.is_empty() && !fields.iter().any(|(n, _)| *n == self.options.value_tag) {
            value = Some(SchemaType::varchar());
        }
        if let Some(value) = value {
            fields.push((self.options.value_tag.clone(), value));
        }
    }

    fn attributes_of(&self, id: NodeId, stack: &mut Vec<NodeId>, out: &mut Vec<(String, SchemaType)>) {
        let doc = self.doc;
        for child in self.elements_of(id) {
            match doc.local_name(child) {
                "attribute" => {
                    let declaration = match doc.attribute(child, "ref") {
                        Some(r) => self.attributes.get(local(r)).copied().unwrap_or(child),
                        None => child,
                    };
                    let Some(name) = doc.attribute(declaration, "name").or(doc.attribute(child, "ref").map(local))
                    else {
                        continue;
                    };
                    if doc.attribute(child, "use") == Some("prohibited") {
                        continue;
                    }
                    let ty = match doc.attribute(declaration, "type") {
                        Some(t) => self.named_type(t, stack),
                        None => match self.child(declaration, "simpleType") {
                            Some(simple) => self.simple_type(simple, stack),
                            None => SchemaType::varchar(),
                        },
                    };
                    out.push((format!("{}{}", self.options.attribute_prefix, local(name)), ty));
                }
                "attributeGroup" => {
                    if let Some(&group) = doc.attribute(child, "ref").and_then(|r| self.attribute_groups.get(local(r)))
                    {
                        if !stack.contains(&group) {
                            stack.push(group);
                            self.attributes_of(group, stack, out);
                            stack.pop();
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Adds the child elements a model group (sequence, choice, all, group) declares; `repeated` when an enclosing
    /// group occurs more than once.
    fn particles_of(&self, id: NodeId, repeated: bool, stack: &mut Vec<NodeId>, out: &mut Vec<(String, SchemaType)>) {
        let doc = self.doc;
        for child in self.elements_of(id) {
            match doc.local_name(child) {
                "sequence" | "choice" | "all" => {
                    let many = repeated || max_occurs_many(doc, child);
                    self.particles_of(child, many, stack, out);
                }
                "group" => {
                    let many = repeated || max_occurs_many(doc, child);
                    match doc.attribute(child, "ref").and_then(|r| self.groups.get(local(r))) {
                        Some(&group) if !stack.contains(&group) => {
                            stack.push(group);
                            self.particles_of(group, many, stack, out);
                            stack.pop();
                        }
                        Some(_) => {}
                        None => self.particles_of(child, many, stack, out),
                    }
                }
                "element" => {
                    let name = match (doc.attribute(child, "name"), doc.attribute(child, "ref")) {
                        (Some(name), _) => name,
                        (None, Some(r)) => local(r),
                        (None, None) => continue,
                    };
                    let ty = self.element_type(child, stack);
                    let ty = if repeated || max_occurs_many(doc, child) { SchemaType::List(Box::new(ty)) } else { ty };
                    out.push((name.to_string(), ty));
                }
                _ => {}
            }
        }
    }
}

/// The columns of the records that elements named `row_tag` are, as an XSD declares them; with no row tag, of the
/// child elements of the only global element (the document element of the documents it describes).
pub fn schema_columns(
    xsd: &[u8],
    row_tag: Option<&str>,
    options: &MappingOptions,
) -> Result<Vec<(String, SchemaType)>, String> {
    let doc = Document::parse(xsd, &ParseOptions { ignore_namespaces: true, keep_whitespace_text: false })
        .map_err(|e| format!("the XSD is not well-formed: {e}"))?;
    let schema = Schema::new(&doc, options)?;
    let result = (|| {
        let mut stack = Vec::new();
        let record = match row_tag {
            Some(tag) => {
                let tag = local(tag);
                let element = schema.find_element(tag).ok_or_else(|| format!("the XSD declares no element <{tag}>"))?;
                schema.element_type(element, &mut stack)
            }
            None => {
                // The document element: the global element no other declaration refers to
                let doc = schema.doc;
                let root = doc.document_element();
                let referenced: std::collections::HashSet<&str> = (root.0..doc.subtree_end(root))
                    .map(NodeId)
                    .filter(|&id| doc.kind(id) == NodeKind::Element && doc.local_name(id) == "element")
                    .filter_map(|id| doc.attribute(id, "ref").map(local))
                    .collect();
                let mut globals: Vec<NodeId> =
                    schema.elements.iter().filter(|(name, _)| !referenced.contains(*name)).map(|(_, &id)| id).collect();
                globals.sort();
                let [root] = globals[..] else {
                    return Err("the XSD declares several global elements: give the row_tag".to_string());
                };
                // The records are the root's children: the only kind of child element it has
                let SchemaType::Struct(fields) = schema.element_type(root, &mut stack) else {
                    return Err("the document element of the XSD has no child elements: give the row_tag".into());
                };
                match &fields[..] {
                    [(_, SchemaType::List(row))] => (**row).clone(),
                    [(_, row)] => row.clone(),
                    _ => {
                        return Err(
                            "the document element of the XSD has several child elements: give the row_tag".into()
                        )
                    }
                }
            }
        };
        Ok(match record {
            SchemaType::Struct(fields) => fields,
            SchemaType::List(child) => vec![(options.value_tag.clone(), *child)],
            other => vec![(options.value_tag.clone(), other)],
        })
    })();
    if schema.too_deep.get() {
        return Err(format!("the XSD nests declarations more than {MAX_NESTING} deep"));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn columns(xsd: &str, row_tag: Option<&str>) -> String {
        let columns = schema_columns(xsd.as_bytes(), row_tag, &MappingOptions::default()).unwrap();
        columns.iter().map(|(n, t)| format!("{n} {}", t.to_sql())).collect::<Vec<_>>().join(", ")
    }

    const BOOKS: &str = r#"<?xml version="1.0"?>
<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
  <xs:element name="catalog">
    <xs:complexType><xs:sequence>
      <xs:element name="book" type="BookType" maxOccurs="unbounded"/>
    </xs:sequence></xs:complexType>
  </xs:element>
  <xs:complexType name="BookType">
    <xs:sequence>
      <xs:element name="author" type="xs:string"/>
      <xs:element name="price" type="Price"/>
      <xs:element name="published" type="xs:date" minOccurs="0"/>
      <xs:element name="tag" type="xs:string" minOccurs="0" maxOccurs="unbounded"/>
      <xs:element name="title"><xs:complexType><xs:simpleContent>
        <xs:extension base="xs:string"><xs:attribute name="lang" type="xs:language"/></xs:extension>
      </xs:simpleContent></xs:complexType></xs:element>
      <xs:element ref="note" minOccurs="0"/>
      <xs:element name="related" type="BookType" minOccurs="0"/>
    </xs:sequence>
    <xs:attribute name="id" type="xs:ID" use="required"/>
    <xs:attribute name="copies" type="xs:int"/>
  </xs:complexType>
  <xs:simpleType name="Price"><xs:restriction base="xs:decimal">
    <xs:totalDigits value="10"/><xs:fractionDigits value="2"/>
  </xs:restriction></xs:simpleType>
  <xs:element name="note" type="xs:string"/>
</xs:schema>"#;

    #[test]
    fn books() {
        let expected = "_id VARCHAR, _copies INTEGER, author VARCHAR, price DECIMAL(10,2), published DATE, \
                        tag VARCHAR[], title STRUCT(\"_lang\" VARCHAR, \"_VALUE\" VARCHAR), note VARCHAR, \
                        related VARCHAR";
        assert_eq!(columns(BOOKS, Some("book")), expected);
        // The root is the global element nothing refers to, and its records its only child
        assert_eq!(columns(BOOKS, None), expected);
        assert!(schema_columns(BOOKS.as_bytes(), Some("nope"), &MappingOptions::default()).is_err());
    }

    #[test]
    fn decimal_precision_facets() {
        let xsd = r#"<schema xmlns="http://www.w3.org/2001/XMLSchema"><element name="r"><complexType><sequence>
  <element name="a"><simpleType><restriction base="decimal"><totalDigits value="5"/></restriction></simpleType></element>
  <element name="b"><simpleType><restriction base="decimal"><fractionDigits value="3"/></restriction></simpleType></element>
  <element name="c"><simpleType><restriction base="decimal"><totalDigits value="40"/></restriction></simpleType></element>
  <element name="d" type="Money"/>
  <element name="e"><simpleType><restriction base="Money"><totalDigits value="6"/></restriction></simpleType></element>
  <element name="f"><simpleType><restriction base="decimal"><totalDigits value="3"/><fractionDigits value="5"/></restriction></simpleType></element>
</sequence></complexType></element>
<simpleType name="Money"><restriction base="decimal"><totalDigits value="10"/><fractionDigits value="2"/></restriction></simpleType>
</schema>"#;
        assert_eq!(
            columns(xsd, Some("r")),
            "a DECIMAL(10,5), b DECIMAL(38,3), c DECIMAL(38,18), d DECIMAL(10,2), e DECIMAL(6,2), f DECIMAL(3,3)"
        );
    }

    #[test]
    fn element_declared_twice() {
        let xsd = r#"<schema xmlns="http://www.w3.org/2001/XMLSchema"><element name="r"><complexType><sequence>
  <element name="a" type="int"/><element name="b" type="int"/><element name="a" type="string"/><element name="b" type="int"/>
  <element name="s"><complexType><sequence><element name="x" type="int"/></sequence></complexType></element>
  <element name="s"><complexType><sequence><element name="x" type="int" maxOccurs="2"/><element name="y" type="date"/></sequence></complexType></element>
</sequence></complexType></element></schema>"#;
        assert_eq!(columns(xsd, Some("r")), "a VARCHAR[], b INTEGER[], s STRUCT(\"x\" INTEGER[], \"y\" DATE)[]");
    }

    #[test]
    fn groups_and_extensions() {
        let xsd = r#"<schema xmlns="http://www.w3.org/2001/XMLSchema">
  <element name="rows"><complexType><sequence><element name="row" type="Derived" maxOccurs="unbounded"/></sequence></complexType></element>
  <complexType name="Base"><sequence><element name="a" type="long"/></sequence><attribute name="k" type="string"/></complexType>
  <complexType name="Derived"><complexContent><extension base="Base">
    <choice maxOccurs="unbounded"><element name="b" type="double"/><group ref="G"/></choice>
    <attributeGroup ref="AG"/>
  </extension></complexContent></complexType>
  <group name="G"><sequence><element name="c" type="boolean"/></sequence></group>
  <attributeGroup name="AG"><attribute name="when" type="dateTime"/></attributeGroup>
</schema>"#;
        assert_eq!(columns(xsd, None), "_k VARCHAR, a BIGINT, _when TIMESTAMP, b DOUBLE[], c BOOLEAN[]");
    }
}
