//! The shape a scan reads records into: DuckDB types, and how XML elements and attributes map onto them.
use std::collections::HashMap;

use duckdb_ext::context::Factory;
use duckdb_ext::logical_type::{LogicalType, LogicalTypeId};
use duckdb_ext::{Error, Result};
use xml_format::infer::{MappingOptions, XmlType};
use xml_format::values::Primitive;

/// How a value is converted from text.
#[derive(Debug, Clone)]
pub enum Kind {
    Varchar,
    Blob,
    Boolean,
    TinyInt,
    SmallInt,
    Integer,
    BigInt,
    HugeInt,
    UTinyInt,
    USmallInt,
    UInteger,
    UBigInt,
    UHugeInt,
    Float,
    Double,
    /// Stored in a vector of the physical width DuckDB uses for `width`.
    Decimal {
        width: u8,
        scale: u8,
    },
    Date,
    Time,
    Timestamp,
    TimestampSec,
    TimestampMs,
    TimestampNs,
    TimestampTz,
    Uuid,
    /// Any value, as an element converted to JSON and cast by DuckDB.
    Variant,
    /// Any other type: the text is cast by DuckDB, value by value.
    Other(LogicalType),
    Struct(Box<StructSpec>),
    List(Box<Spec>),
    /// A MAP: the attributes and child elements of an element, by name; the key spec is first.
    Map(Box<StructSpec>),
}

/// A column or field, with the DuckDB type it has.
#[derive(Debug, Clone)]
pub struct Spec {
    pub kind: Kind,
    pub logical_type: LogicalType,
}

/// Where a field of a STRUCT comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// A child element (or, with an empty attribute prefix, an attribute) of the same name.
    Element,
    /// An attribute: the field name minus the attribute prefix.
    Attribute,
    /// The text of the element.
    Value,
    /// The child elements no other field reads, as XML.
    Wildcard,
    /// The record element as a whole.
    Record,
}

#[derive(Debug, Clone)]
pub struct FieldSpec {
    pub name: String,
    pub source: Source,
    pub spec: Spec,
}

/// The fields of a STRUCT and the lookups from XML names to them.
#[derive(Debug, Clone, Default)]
pub struct StructSpec {
    pub fields: Vec<FieldSpec>,
    elements: NameLookup,
    attributes: NameLookup,
    pub value_field: Option<usize>,
    pub wildcard_field: Option<usize>,
    /// The field that reads the record element as a whole.
    pub record_field: Option<usize>,
    /// Elements of columns that are not read, which the wildcard field must not collect either.
    known: NameLookup,
    /// Whether the rest of an element can be skipped once every field has a value: no field collects more of it.
    pub stops_early: bool,
    /// Whether an attribute field is a LIST, which attributes named alike but for case all go to.
    pub list_attributes: bool,
}

/// Name to field index. Most elements have few children, for which a linear scan beats hashing.
#[derive(Debug, Clone, Default)]
struct NameLookup {
    names: Vec<(Vec<u8>, usize)>,
    map: Option<HashMap<Vec<u8>, usize>>,
    /// Lowercased names, for the case-insensitive fallback: DuckDB column names are case-insensitive, XML's are not.
    folded: HashMap<Vec<u8>, usize>,
}

impl NameLookup {
    fn insert(&mut self, name: &[u8], index: usize) {
        if self.names.iter().any(|(n, _)| n == name) {
            return;
        }
        self.names.push((name.to_vec(), index));
        self.folded.entry(name.to_ascii_lowercase()).or_insert(index);
    }

    fn finish(&mut self) {
        if self.names.len() > 8 {
            self.map = Some(self.names.iter().cloned().collect());
        }
    }

    #[inline]
    fn get(&self, name: &[u8], hint: usize) -> Option<usize> {
        // Elements usually come in schema order: try the one after the last match first
        if let Some((n, i)) = self.names.get(hint) {
            if n == name {
                return Some(*i);
            }
        }
        let found = match &self.map {
            Some(map) => map.get(name).copied(),
            None => self.names.iter().find(|(n, _)| n == name).map(|(_, i)| *i),
        };
        found.or_else(|| self.get_folded(name))
    }

    /// The case-insensitive fallback, without allocating for the names of elements that match no field.
    #[cold]
    fn get_folded(&self, name: &[u8]) -> Option<usize> {
        if self.folded.is_empty() {
            return None;
        }
        if self.map.is_none() {
            return self.names.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, i)| *i);
        }
        let mut buffer = [0u8; 64];
        if name.len() <= buffer.len() {
            let folded = &mut buffer[..name.len()];
            folded.copy_from_slice(name);
            folded.make_ascii_lowercase();
            self.folded.get(&*folded).copied()
        } else {
            self.folded.get(&name.to_ascii_lowercase()).copied()
        }
    }

    /// Position in `names` of a field index, for the next hint.
    #[inline]
    fn position_of(&self, index: usize) -> usize {
        self.names.iter().position(|(_, i)| *i == index).unwrap_or(usize::MAX)
    }
}

impl StructSpec {
    pub fn new(fields: Vec<FieldSpec>, options: &MappingOptions) -> Self {
        let mut spec = StructSpec { fields, ..Default::default() };
        for (index, field) in spec.fields.iter().enumerate() {
            match field.source {
                Source::Value => {
                    spec.value_field.get_or_insert(index);
                    // A child element of the value tag's name, as inference reads it, maps to it too
                    spec.elements.insert(field.name.as_bytes(), index);
                    let prefix = options.attribute_prefix.as_bytes();
                    if let Some(name) = field.name.as_bytes().strip_prefix(prefix).filter(|n| !n.is_empty()) {
                        spec.attributes.insert(name, index);
                    }
                }
                Source::Wildcard => {
                    spec.wildcard_field.get_or_insert(index);
                }
                Source::Record => {
                    spec.record_field.get_or_insert(index);
                }
                Source::Attribute => {
                    let name = &field.name.as_bytes()[options.attribute_prefix.len()..];
                    spec.attributes.insert(name, index);
                    // A child element of the field's own name, as inference reads `<_id>`, maps to it too
                    spec.elements.insert(field.name.as_bytes(), index);
                }
                Source::Element => {
                    spec.elements.insert(field.name.as_bytes(), index);
                    if options.attribute_prefix.is_empty() {
                        spec.attributes.insert(field.name.as_bytes(), index);
                    }
                }
            }
        }
        spec.elements.finish();
        spec.attributes.finish();
        spec.list_attributes = spec.fields.iter().any(|f| {
            matches!(f.spec.kind, Kind::List(_))
                && (f.source == Source::Attribute
                    || (f.source == Source::Element && options.attribute_prefix.is_empty()))
        });
        spec.stops_early = spec.value_field.is_none()
            && spec.wildcard_field.is_none()
            && !spec.fields.iter().any(|f| matches!(f.spec.kind, Kind::List(_) | Kind::Variant));
        spec
    }

    /// The field a child element maps to. `hint` is the field the previous child mapped to.
    #[inline]
    pub fn element(&self, name: &[u8], hint: usize) -> Option<usize> {
        let position = hint.wrapping_add(1);
        self.elements.get(name, position)
    }

    /// Lookup position hint for after matching `index`.
    #[inline]
    pub fn element_hint(&self, index: usize) -> usize {
        self.elements.position_of(index)
    }

    #[inline]
    pub fn attribute(&self, name: &[u8]) -> Option<usize> {
        self.attributes.get(name, usize::MAX)
    }

    /// Whether a child element that no field reads belongs to a column that is not read.
    pub fn is_known(&self, name: &[u8]) -> bool {
        !self.known.names.is_empty() && self.known.get(name, usize::MAX).is_some()
    }

    /// The number of names attributes map to.
    pub fn attribute_count(&self) -> usize {
        self.attributes.names.len()
    }

    pub fn has_attributes(&self) -> bool {
        !self.attributes.names.is_empty()
    }
}

/// Where a field named `name` comes from.
pub fn field_source(name: &str, options: &MappingOptions) -> Source {
    if options.wildcard_column.as_deref() == Some(name) {
        Source::Wildcard
    } else if name == options.value_tag {
        Source::Value
    } else if !options.attribute_prefix.is_empty()
        && name.starts_with(&options.attribute_prefix)
        && name.len() > options.attribute_prefix.len()
    {
        Source::Attribute
    } else {
        Source::Element
    }
}

/// The spec of a DuckDB type.
pub fn spec_for_type(logical_type: &LogicalType, options: &MappingOptions) -> Result<Spec> {
    let kind = match logical_type.id() {
        // JSON, an alias of VARCHAR, holds an element converted to JSON as a VARIANT does
        LogicalTypeId::Varchar if crate::copy::is_json(logical_type) => Kind::Variant,
        LogicalTypeId::Varchar => Kind::Varchar,
        LogicalTypeId::Blob => Kind::Blob,
        LogicalTypeId::Boolean => Kind::Boolean,
        LogicalTypeId::TinyInt => Kind::TinyInt,
        LogicalTypeId::SmallInt => Kind::SmallInt,
        LogicalTypeId::Integer => Kind::Integer,
        LogicalTypeId::BigInt => Kind::BigInt,
        LogicalTypeId::HugeInt => Kind::HugeInt,
        LogicalTypeId::UTinyInt => Kind::UTinyInt,
        LogicalTypeId::USmallInt => Kind::USmallInt,
        LogicalTypeId::UInteger => Kind::UInteger,
        LogicalTypeId::UBigInt => Kind::UBigInt,
        LogicalTypeId::UHugeInt => Kind::UHugeInt,
        LogicalTypeId::Float => Kind::Float,
        LogicalTypeId::Double => Kind::Double,
        LogicalTypeId::Decimal => {
            let (width, scale) = (logical_type.decimal_width()?, logical_type.decimal_scale()?);
            if width > 38 {
                Kind::Other(logical_type.try_clone()?)
            } else {
                Kind::Decimal { width, scale }
            }
        }
        LogicalTypeId::Date => Kind::Date,
        LogicalTypeId::Time => Kind::Time,
        LogicalTypeId::Timestamp => Kind::Timestamp,
        LogicalTypeId::TimestampSec => Kind::TimestampSec,
        LogicalTypeId::TimestampMs => Kind::TimestampMs,
        LogicalTypeId::TimestampNs => Kind::TimestampNs,
        LogicalTypeId::TimestampTz => Kind::TimestampTz,
        LogicalTypeId::Uuid => Kind::Uuid,
        LogicalTypeId::Variant => Kind::Variant,
        LogicalTypeId::Struct => {
            let mut fields = Vec::new();
            for (name, child) in logical_type.struct_children()? {
                let source = field_source(&name, options);
                let spec = spec_for_type(&child, options)?;
                check_wildcard(&name, source, &spec)?;
                fields.push(FieldSpec { spec, name, source });
            }
            Kind::Struct(Box::new(StructSpec::new(fields, options)))
        }
        LogicalTypeId::List => Kind::List(Box::new(spec_for_type(&logical_type.list_child()?, options)?)),
        LogicalTypeId::Map => {
            let key = spec_for_type(&logical_type.map_key()?, options)?;
            if matches!(key.kind, Kind::Struct(_) | Kind::List(_) | Kind::Map(_)) {
                return Err(Error::invalid_input(format!(
                    "XML: the keys of {} are names, which cannot be nested",
                    logical_type.to_text()
                )));
            }
            let value = spec_for_type(&logical_type.map_value()?, options)?;
            let fields = vec![
                FieldSpec { name: "key".into(), source: field_source("key", options), spec: key },
                FieldSpec { name: "value".into(), source: field_source("value", options), spec: value },
            ];
            Kind::Map(Box::new(StructSpec::new(fields, options)))
        }
        LogicalTypeId::Union | LogicalTypeId::Array => {
            return Err(Error::invalid_input(format!(
                "XML: columns of type {} are not supported; read them as VARCHAR, LIST or STRUCT and convert",
                logical_type.to_text()
            )))
        }
        _ => Kind::Other(logical_type.try_clone()?),
    };
    Ok(Spec { kind, logical_type: logical_type.try_clone()? })
}

/// The DuckDB type of an inferred type.
pub fn logical_type_for(factory: Factory, ty: &XmlType) -> Result<LogicalType> {
    match ty {
        XmlType::Null => factory.varchar(),
        XmlType::Primitive(p) => match p {
            Primitive::Boolean => factory.boolean(),
            Primitive::BigInt => factory.bigint(),
            Primitive::HugeInt => factory.hugeint(),
            Primitive::Decimal { width, scale } => factory.decimal(*width, *scale),
            Primitive::Double => factory.double(),
            Primitive::Date => factory.date(),
            Primitive::Time => factory.time(),
            Primitive::Timestamp => factory.timestamp(),
            Primitive::TimestampTz => factory.timestamp_tz(),
            Primitive::Varchar => factory.varchar(),
        },
        XmlType::List(child) => factory.list(&logical_type_for(factory, child)?),
        XmlType::Struct(fields) => {
            let mut children = Vec::with_capacity(fields.fields.len());
            for (name, child) in &fields.fields {
                children.push((name.clone(), logical_type_for(factory, child)?));
            }
            factory.struct_(&children)
        }
    }
}

/// The record-level spec of a scan: the projected columns, as the fields of the record element.
pub fn record_spec(
    columns: &[(String, LogicalType)],
    projection: &[usize],
    options: &MappingOptions,
) -> Result<StructSpec> {
    let mut fields = Vec::with_capacity(projection.len());
    for &index in projection {
        let (name, logical_type) = &columns[index];
        let source = if options.single_variant_column.as_deref() == Some(name) {
            Source::Record
        } else {
            field_source(name, options)
        };
        let spec = spec_for_type(logical_type, options)?;
        check_wildcard(name, source, &spec)?;
        fields.push(FieldSpec { name: name.clone(), source, spec });
    }
    let mut spec = StructSpec::new(fields, options);
    if spec.wildcard_field.is_some() {
        for (index, (name, _)) in columns.iter().enumerate() {
            if !projection.contains(&index) && field_source(name, options) == Source::Element {
                spec.known.insert(name.as_bytes(), index);
            }
        }
        spec.known.finish();
    }
    Ok(spec)
}

fn check_wildcard(name: &str, source: Source, spec: &Spec) -> Result<()> {
    let fits = match &spec.kind {
        Kind::Varchar => true,
        Kind::List(item) => matches!(item.kind, Kind::Varchar),
        _ => false,
    };
    if source == Source::Wildcard && !fits {
        return Err(Error::invalid_input(format!(
            "XML: the wildcard column \"{name}\" must be a VARCHAR or VARCHAR[]"
        )));
    }
    Ok(())
}
