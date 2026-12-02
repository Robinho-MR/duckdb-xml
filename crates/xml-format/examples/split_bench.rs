//! Times splitting and tokenizing a file: `cargo run --release --example split_bench -- file.xml`
use std::time::Instant;

use xml_format::records::{RecordSelector, RecordSplitter, Split};
use xml_format::tokenizer::Tokenizer;

fn main() {
    let path = std::env::args().nth(1).expect("a file");
    let data = std::fs::read(&path).unwrap();
    let mb = data.len() as f64 / 1e6;
    for _ in 0..3 {
        let started = Instant::now();
        let mut splitter = RecordSplitter::new(RecordSelector::root_children(), false);
        let mut pos = 0;
        let mut records = 0;
        let mut ranges = Vec::new();
        while let Split::Record { start, end } = splitter.next_record(&data, &mut pos, true).unwrap() {
            records += 1;
            ranges.push((start, end));
        }
        let split = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let mut tokens = 0usize;
        for &(start, end) in &ranges {
            let mut tokenizer = Tokenizer::new(&data[start..end]);
            while let Some(_) = tokenizer.next_token().unwrap() {
                tokens += 1;
            }
        }
        let tokenize = started.elapsed().as_secs_f64();
        println!(
            "{records} records: split {split:.3}s ({:.0} MB/s), tokenize {tokenize:.3}s ({:.0} MB/s, {tokens} tokens)",
            mb / split,
            mb / tokenize
        );
    }
}
