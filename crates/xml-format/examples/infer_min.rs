//! Minimizes a document on which streaming inference and the reference differ: `infer_min file`.
use xml_format::escape::EntityMap;
use xml_format::infer::{Inferrer, MappingOptions};
use xml_format::records::{RecordSelector, RecordSplitter, Split};

fn records(doc: &[u8], selector: &RecordSelector) -> Option<Vec<Vec<u8>>> {
    let mut splitter = RecordSplitter::new(selector.clone(), false);
    let mut pos = 0;
    let mut out = Vec::new();
    loop {
        match splitter.next_record(doc, &mut pos, true) {
            Ok(Split::Record { start, end }) => out.push(doc[start..end].to_vec()),
            Ok(Split::End) => return Some(out),
            _ => return None,
        }
    }
}

fn differs(doc: &[u8]) -> bool {
    for selector in
        [RecordSelector::root_children(), RecordSelector::parse("row").unwrap(), RecordSelector::parse("//a").unwrap()]
    {
        let Some(records) = records(doc, &selector) else { continue };
        let mut fast = Inferrer::new(MappingOptions::default());
        let mut slow = Inferrer::new(MappingOptions::default());
        let mut ok = true;
        for r in &records {
            let a = fast.add_record(r, &EntityMap::default(), 0);
            let b = slow.add_record_reference(r, &EntityMap::default(), 0);
            ok &= b.is_ok();
            if a.is_ok() != b.is_ok() {
                return true;
            }
        }
        if ok && fast.record_type != slow.record_type {
            return true;
        }
    }
    false
}

fn main() {
    let mut doc: Vec<u8> = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    assert!(differs(&doc));
    loop {
        let mut shrunk = false;
        for len in [64, 16, 4, 1] {
            let mut i = 0;
            while i + len <= doc.len() {
                let mut candidate = doc.clone();
                candidate.drain(i..i + len);
                if differs(&candidate) {
                    doc = candidate;
                    shrunk = true;
                } else {
                    i += 1;
                }
            }
        }
        if !shrunk {
            break;
        }
    }
    println!("{}", String::from_utf8_lossy(&doc));
    for selector in
        [RecordSelector::root_children(), RecordSelector::parse("row").unwrap(), RecordSelector::parse("//a").unwrap()]
    {
        if let Some(records) = records(&doc, &selector) {
            let mut fast = Inferrer::new(MappingOptions::default());
            let mut slow = Inferrer::new(MappingOptions::default());
            for r in &records {
                let _ = fast.add_record(r, &EntityMap::default(), 0);
                let _ = slow.add_record_reference(r, &EntityMap::default(), 0);
            }
            println!("{:?}\n{:?}", fast.record_type, slow.record_type);
        }
    }
}
