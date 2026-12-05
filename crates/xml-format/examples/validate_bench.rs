//! Times parsing and validating records: `validate_bench file.xml schema.xsd row_tag`.
use std::time::Instant;

use xml_format::dom::{Document, ParseOptions};
use xml_format::validate::Validator;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).unwrap();
    let xsd = std::fs::read(&args[2]).unwrap();
    let open = format!("<{} ", args[3]);
    let close = format!("</{}>", args[3]);
    let text = std::str::from_utf8(&data).unwrap();
    let mut records = Vec::new();
    let mut pos = 0;
    while let Some(start) = text[pos..].find(&open) {
        let start = pos + start;
        let end = start + text[start..].find(&close).unwrap() + close.len();
        records.push(&data[start..end]);
        pos = end;
        if records.len() == 500_000 {
            break;
        }
    }
    let validator = Validator::new(&xsd, Some(&args[3])).unwrap();
    let mut doc = Document::default();
    let options = ParseOptions::default();
    let t = Instant::now();
    for record in &records {
        doc.reparse(record, &options).unwrap();
    }
    let parse = t.elapsed();
    let t = Instant::now();
    for record in &records {
        doc.reparse(record, &options).unwrap();
        validator.validate_document(&doc).unwrap();
    }
    let both = t.elapsed();
    println!("{} records: parse {:?}, parse+validate {:?}", records.len(), parse, both);
}
