//! Mutates sample documents and runs every part of the crate on them, checking for panics and that splitting a
//! document in pieces finds what splitting it whole does: `cargo run --release --example fuzz -- [iterations]`
use std::panic;

use xml_format::dom::{Document, ParseOptions};
use xml_format::escape::EntityMap;
use xml_format::infer::{Inferrer, MappingOptions};
use xml_format::records::{RecordSelector, RecordSplitter, Split};
use xml_format::tokenizer::Tokenizer;
use xml_format::validate::Validator;
use xml_format::values::{InferTypes, StrpFormat};
use xml_format::xpath::XPath;
use xml_format::{escape, values, xsd};

const FUZZ_XSD: &str = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
  <xs:element name="row"><xs:complexType mixed="true"><xs:sequence minOccurs="0" maxOccurs="unbounded">
    <xs:choice><xs:element name="t" type="xs:int" maxOccurs="3"/><xs:element ref="row"/><xs:any minOccurs="0"/></xs:choice>
    <xs:element name="a" minOccurs="0"><xs:simpleType><xs:list itemType="xs:date"/></xs:simpleType></xs:element>
  </xs:sequence><xs:attribute name="a" type="xs:decimal"/></xs:complexType></xs:element>
  <xs:element name="r"><xs:complexType><xs:all><xs:element name="a" minOccurs="0"/><xs:element name="b"/></xs:all></xs:complexType></xs:element>
</xs:schema>"#;

const SEEDS: &[&str] = &[
    r#"<row a="1.5">x<t>1</t><t>2</t><row><t>3</t><a>2024-01-01 2024-02-30</a></row><z/><r><b/><a/></r></row>"#,
    r#"<?xml version="1.0"?><r><a x="1" y='2'>t<b/>&amp;&#65;</a><!-- c --><a><![CDATA[<x>]]></a></r>"#,
    r#"<!DOCTYPE r [<!ENTITY e "v&amp;"><!ENTITY f "&e;&e;">]><r><row id="1"><v>&f;</v></row><row><v>2</v></row></r>"#,
    r#"<ns:r xmlns:ns="u"><ns:row ns:a="1"><ns:v>1.5</ns:v><w>2020-01-01</w></ns:row><?pi x?><ns:row/></ns:r>"#,
    "<r>\n  <row><l>1</l><l>2</l><s><t>x</t></s></row>\n  <row><l>3</l></row>\n</r>",
    r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType><xs:sequence><xs:element name="row" type="T" maxOccurs="unbounded"/></xs:sequence></xs:complexType></xs:element><xs:complexType name="T"><xs:complexContent><xs:extension base="B"><xs:choice maxOccurs="2"><xs:element name="a" type="xs:int"/><xs:group ref="G"/></xs:choice><xs:attributeGroup ref="AG"/></xs:extension></xs:complexContent></xs:complexType><xs:complexType name="B"><xs:simpleContent><xs:extension base="D"><xs:attribute name="k"/></xs:extension></xs:simpleContent></xs:complexType><xs:simpleType name="D"><xs:restriction base="xs:decimal"><xs:totalDigits value="5"/><xs:fractionDigits value="2"/></xs:restriction></xs:simpleType><xs:group name="G"><xs:sequence><xs:element ref="r"/><xs:element name="t" type="T"/></xs:sequence></xs:group><xs:attributeGroup name="AG"><xs:attribute ref="k"/></xs:attributeGroup></xs:schema>"#,
    "<r><v>-12.50</v><v>+1e3</v><v>2024-02-29T23:59:60.5+14:00</v><v>12:00:00</v><v>NaN</v><v>0x1F</v></r>",
];

const PATHS: &[&str] =
    &["//a", "/r/*[1]/@x", "count(//row)", "sum(//l) div 2", "string(/*)", "//*[text()='t']/..", "name(//*[last()])"];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

const PIECES: &[&[u8]] = &[
    b"<",
    b">",
    b"/",
    b"</a>",
    b"<a>",
    b"<row>",
    b"</row>",
    b"&",
    b";",
    b"&amp;",
    b"\"",
    b"'",
    b"<!--",
    b"-->",
    b"<![CDATA[",
    b"]]>",
    b"<?",
    b"?>",
    b"=",
    b" ",
    b"\r\n",
    b"\xff",
    b"\xc3",
    b"&#x10FFFF;",
    b"&#0;",
    b"&e;",
];

fn mutate(rng: &mut Rng, doc: &[u8]) -> Vec<u8> {
    let mut out = doc.to_vec();
    for _ in 0..1 + rng.below(4) {
        let at = rng.below(out.len() + 1);
        match rng.below(3) {
            0 if !out.is_empty() => {
                let len = rng.below(8).min(out.len() - at.min(out.len()));
                out.drain(at.min(out.len())..at.min(out.len()) + len);
            }
            1 => {
                let piece = PIECES[rng.below(PIECES.len())];
                out.splice(at..at, piece.iter().copied());
            }
            _ => {
                // Duplicate a slice
                let from = rng.below(out.len());
                let len = rng.below(16).min(out.len() - from);
                let slice = out[from..from + len].to_vec();
                out.splice(at..at, slice);
            }
        }
    }
    out
}

fn split_whole(doc: &[u8], selector: &RecordSelector) -> Result<Vec<Vec<u8>>, ()> {
    let mut splitter = RecordSplitter::new(selector.clone(), false);
    let mut pos = 0;
    let mut out = Vec::new();
    loop {
        match splitter.next_record(doc, &mut pos, true) {
            Ok(Split::Record { start, end }) => out.push(doc[start..end].to_vec()),
            Ok(Split::End) => return Ok(out),
            Ok(Split::NeedMore) => return Err(()),
            Err(_) => return Err(()),
        }
    }
}

/// Splits as a scan does, with the buffer growing by `step` bytes at a time.
fn split_pieces(doc: &[u8], selector: &RecordSelector, step: usize) -> Result<Vec<Vec<u8>>, ()> {
    let mut splitter = RecordSplitter::new(selector.clone(), false);
    let mut buffer: Vec<u8> = Vec::new();
    let mut fed = 0;
    let mut pos = 0;
    let mut out = Vec::new();
    loop {
        let eof = fed == doc.len();
        match splitter.next_record(&buffer, &mut pos, eof) {
            Ok(Split::Record { start, end }) => out.push(buffer[start..end].to_vec()),
            Ok(Split::End) => return Ok(out),
            Ok(Split::NeedMore) => {
                if eof {
                    return Err(());
                }
                buffer.drain(..pos);
                pos = 0;
                let take = step.min(doc.len() - fed);
                buffer.extend_from_slice(&doc[fed..fed + take]);
                fed += take;
            }
            Err(_) => return Err(()),
        }
    }
}

/// The text parsers, on any bytes.
fn exercise_values(text: &[u8]) {
    let _ = InferTypes::default().classify(text);
    let _ = InferTypes { prefer_decimal: true, ..InferTypes::default() }.classify(text);
    let _ = values::parse_f64(text);
    let _ = values::parse_i128(text);
    let _ = values::parse_u128(text);
    let _ = values::parse_date(text);
    let _ = values::parse_time(text);
    let _ = values::parse_timestamp(text);
    for scale in [0, 2, 37] {
        let _ = values::parse_decimal(text, 38, scale);
    }
    let _ = escape::unescape(text, None);
    let _ = escape::unescape_attribute(text, None);
    let _ = EntityMap::from_doctype(text);
    if let Ok(text) = std::str::from_utf8(text) {
        if let Ok(format) = StrpFormat::parse_format(text) {
            let _ = format.parse(b"2024-01-31 12:34:56");
        }
        let _ = XPath::compile(text);
        let _ = RecordSelector::parse(text);
        if let Ok(regex) = xml_format::xsd_regex::Regex::new(text) {
            let _ = regex.is_match(text);
            let _ = regex.is_match("abc 123");
        }
    }
    let _ = StrpFormat::parse_format("%Y-%m-%d %H:%M:%S%z").map(|f| f.parse(text));
}

fn exercise(doc: &[u8], rng: &mut Rng) {
    for (at, _) in doc.iter().enumerate().filter(|(_, &b)| b == b'<') {
        assert_eq!(
            xml_format::tokenizer::find_tag_end(doc, at + 1),
            xml_format::tokenizer::find_tag_end_quoted(doc, at + 1),
            "tag end at {at} of {:?}",
            String::from_utf8_lossy(doc)
        );
        assert_eq!(
            format!("{:?}", xml_format::records::element_end(doc, at)),
            format!("{:?}", xml_format::records::element_end_reference(doc, at)),
            "element end at {at} of {:?}",
            String::from_utf8_lossy(doc)
        );
    }
    for tag in [None, Some("row"), Some("t")] {
        let _ = xsd::schema_columns(doc, tag, &MappingOptions::default()).map(|c| xsd::SchemaType::Struct(c).to_sql());
        if let Ok(validator) = Validator::new(doc, tag) {
            let mut scratch = Document::default();
            let _ = validator.validate(doc, &mut scratch);
            let _ = validator.validate(b"<row a='1'><t>x</t><t/></row>", &mut scratch);
        }
    }
    let schema = Validator::new(FUZZ_XSD.as_bytes(), None).unwrap();
    let _ = schema.validate(doc, &mut Document::default());
    let start = rng.below(doc.len());
    let end = start + rng.below(doc.len().saturating_sub(start) + 1).min(doc.len() - start);
    exercise_values(&doc[start..end]);
    let mut tokenizer = Tokenizer::new(doc);
    while let Ok(Some(_)) = tokenizer.next_token() {}
    for selector in
        [RecordSelector::root_children(), RecordSelector::parse("row").unwrap(), RecordSelector::parse("//a").unwrap()]
    {
        let whole = split_whole(doc, &selector);
        let step = 1 + rng.below(40);
        let pieces = split_pieces(doc, &selector, step);
        if let (Ok(whole), Ok(pieces)) = (&whole, &pieces) {
            assert_eq!(whole, pieces, "splitting in pieces of {step} differs for {:?}", String::from_utf8_lossy(doc));
        }
        if let Ok(records) = whole {
            let mut inferrer = Inferrer::new(MappingOptions::default());
            let mut reference = Inferrer::new(MappingOptions::default());
            let mut all_ok = true;
            for record in &records {
                let fast = inferrer.add_record(record, &EntityMap::default(), 0);
                let slow = reference.add_record_reference(record, &EntityMap::default(), 0);
                assert_eq!(fast.is_ok(), slow.is_ok(), "inference of {:?}", String::from_utf8_lossy(record));
                all_ok &= slow.is_ok();
            }
            if all_ok {
                if inferrer.record_type != reference.record_type {
                    let _ = std::fs::write(std::env::temp_dir().join("infer_fail.xml"), doc);
                }
                assert!(
                    inferrer.record_type == reference.record_type,
                    "inference differs for {:?}: {:?} vs {:?}",
                    String::from_utf8_lossy(doc),
                    inferrer.record_type,
                    reference.record_type
                );
            }
        }
    }
    for keep_whitespace_text in [false, true] {
        let options = ParseOptions { keep_whitespace_text, ..ParseOptions::default() };
        if let Ok(document) = Document::parse(doc, &options) {
            for path in PATHS {
                let _ = XPath::compile(path).unwrap().evaluate(&document, document.root());
            }
            let mut out = String::new();
            document.outer_xml(document.document_element(), &mut out);
        }
    }
}

fn main() {
    let iterations: usize = std::env::args().nth(1).and_then(|n| n.parse().ok()).unwrap_or(200_000);
    let seed: u64 = std::env::args().nth(2).and_then(|n| n.parse().ok()).unwrap_or(0x9E3779B97F4A7C15);
    let mut rng = Rng(seed | 1);
    let mut failures = 0;
    for i in 0..iterations {
        let seed = SEEDS[i % SEEDS.len()].as_bytes();
        let doc = mutate(&mut rng, seed);
        let mut inner = Rng(rng.next() | 1);
        let result = panic::catch_unwind(panic::AssertUnwindSafe(|| exercise(&doc, &mut inner)));
        if result.is_err() {
            failures += 1;
            eprintln!("PANIC on input {:?}", String::from_utf8_lossy(&doc));
            if failures > 5 {
                break;
            }
        }
    }
    println!("{iterations} iterations, {failures} failures");
}
