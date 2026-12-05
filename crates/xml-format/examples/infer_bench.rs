//! Times inference against tokenizing alone: `infer_bench file.xml row_tag`.
use std::time::Instant;

use xml_format::escape::EntityMap;
use xml_format::infer::{Inferrer, MappingOptions};
use xml_format::tokenizer::Tokenizer;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).unwrap();
    let open = format!("<{} ", args[2]);
    let close_tag = format!("</{}>", args[2]);
    let text = std::str::from_utf8(&data).unwrap();
    let mut records = Vec::new();
    let mut pos = 0;
    while let Some(start) = text[pos..].find(&open) {
        let start = pos + start;
        let rest = &text[start..];
        let gt = rest.find('>').unwrap();
        let end = if rest.as_bytes()[gt - 1] == b'/' {
            start + gt + 1
        } else {
            start + rest.find(&close_tag).unwrap() + close_tag.len()
        };
        records.push(&data[start..end]);
        pos = end;
        if records.len() == 1_000_000 {
            break;
        }
    }
    let t = Instant::now();
    let mut tokens = 0usize;
    for record in &records {
        let mut tokenizer = Tokenizer::new(record);
        while let Ok(Some(_)) = tokenizer.next_token() {
            tokens += 1;
        }
    }
    let tokenize = t.elapsed();
    let entities = EntityMap::default();
    let t = Instant::now();
    let mut inferrer = Inferrer::new(MappingOptions::default());
    for record in &records {
        inferrer.add_record(record, &entities, 0).unwrap();
    }
    let infer = t.elapsed();
    let values = MappingOptions::default();
    let t = Instant::now();
    let mut count = 0usize;
    for record in &records {
        let mut tokenizer = Tokenizer::new(record);
        while let Ok(Some(token)) = tokenizer.next_token() {
            match token {
                xml_format::tokenizer::Token::Text(text) => {
                    count +=
                        (std::mem::discriminant(&values.types.classify(xml_format::tokenizer::trim_whitespace(text)))
                            == std::mem::discriminant(&xml_format::values::Primitive::Varchar))
                            as usize;
                }
                xml_format::tokenizer::Token::StartTag { attributes, .. } => {
                    for a in attributes.iter().flatten() {
                        count += (std::mem::discriminant(&values.types.classify(a.value))
                            == std::mem::discriminant(&xml_format::values::Primitive::Varchar))
                            as usize;
                    }
                }
                _ => {}
            }
        }
    }
    let classify = t.elapsed();
    println!(
        "{} records, {tokens} tokens: tokenize {tokenize:?}, tokenize+classify {classify:?} ({count}), infer {infer:?}",
        records.len()
    );
}
