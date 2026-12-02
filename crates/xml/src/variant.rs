//! XML as VARIANT: an element is written as JSON, typed the way the schema inference types text, which DuckDB then
//! casts to VARIANT. Attributes and child elements are the fields of an object (repeated elements an array), the
//! text of an element with either is its value tag, and a text-only element is a scalar.
use std::io::Write;

use xml_format::values::{is_float, is_integer, parse_bool, parse_f64, parse_i64};

/// Writes `text` as a JSON string literal.
pub fn json_string(text: &[u8], out: &mut Vec<u8>) {
    out.push(b'"');
    escape_json(text, out);
    out.push(b'"');
}

#[inline]
fn needs_escape(b: u8) -> bool {
    b < 0x20 || b == b'"' || b == b'\\'
}

/// Writes the content of a JSON string literal.
fn escape_json(text: &[u8], out: &mut Vec<u8>) {
    let mut start = 0;
    for (i, &b) in text.iter().enumerate() {
        if !needs_escape(b) {
            continue;
        }
        out.extend_from_slice(&text[start..i]);
        match b {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            _ => {
                let _ = write!(out, "\\u{b:04x}");
            }
        }
        start = i + 1;
    }
    out.extend_from_slice(&text[start..]);
}

/// Appends `out[start..end]` as the content of a JSON string literal.
pub fn escape_json_within(out: &mut Vec<u8>, start: usize, end: usize) {
    if out[start..end].iter().any(|&b| needs_escape(b)) {
        let text = out[start..end].to_vec();
        escape_json(&text, out);
    } else {
        out.extend_from_within(start..end);
    }
}

/// Whether `text` is a number as JSON writes them: `-?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)?`.
fn is_json_number(text: &[u8]) -> bool {
    let digits = |from: usize| text[from..].iter().take_while(|b| b.is_ascii_digit()).count();
    let mut pos = usize::from(text.first() == Some(&b'-'));
    let integer = digits(pos);
    if integer == 0 || (integer > 1 && text[pos] == b'0') {
        return false;
    }
    pos += integer;
    if text.get(pos) == Some(&b'.') {
        let fraction = digits(pos + 1);
        if fraction == 0 {
            return false;
        }
        pos += 1 + fraction;
    }
    if matches!(text.get(pos), Some(b'e' | b'E')) {
        pos += 1;
        if matches!(text.get(pos), Some(b'+' | b'-')) {
            pos += 1;
        }
        let exponent = digits(pos);
        if exponent == 0 {
            return false;
        }
        pos += exponent;
    }
    pos == text.len()
}

/// Writes (trimmed) text as a JSON scalar: a boolean or a number as the schema inference recognises them (so `007`
/// stays text), or else a string. Integers beyond 64 bits stay text as well, as JSON numbers they would lose digits.
pub fn json_scalar(text: &[u8], out: &mut Vec<u8>) {
    let Some(&first) = text.first() else {
        out.extend_from_slice(b"\"\"");
        return;
    };
    if first.is_ascii_digit() || matches!(first, b'-' | b'+' | b'.') {
        if is_integer(text) {
            if let Some(v) = parse_i64(text) {
                if first == b'+' || text == b"-0" {
                    let _ = write!(out, "{v}");
                } else {
                    out.extend_from_slice(text);
                }
                return;
            }
        } else if is_float(text) {
            if let Some(v) = parse_f64(text).filter(|v| v.is_finite()) {
                if is_json_number(text) {
                    out.extend_from_slice(text);
                } else {
                    let _ = write!(out, "{v:?}");
                }
                return;
            }
        }
    } else if let Some(b) = parse_bool(text) {
        out.extend_from_slice(if b { b"true" } else { b"false" });
        return;
    }
    json_string(text, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar(text: &str) -> String {
        let mut out = Vec::new();
        json_scalar(text.as_bytes(), &mut out);
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn scalars() {
        assert_eq!(scalar("12"), "12");
        assert_eq!(scalar("+12"), "12");
        assert_eq!(scalar("007"), "\"007\"");
        assert_eq!(scalar("0"), "0");
        assert_eq!(scalar("-0"), "0");
        assert_eq!(scalar("-0.50"), "-0.50");
        assert_eq!(scalar(".5"), "0.5");
        assert_eq!(scalar("1e3"), "1e3");
        assert_eq!(scalar("TRUE"), "true");
        assert_eq!(scalar("99999999999999999999999"), "\"99999999999999999999999\"");
        assert_eq!(scalar("NaN"), "\"NaN\"");
        assert_eq!(scalar("2024-01-02"), "\"2024-01-02\"");
        assert_eq!(scalar("a \"b\"\n\u{1}"), "\"a \\\"b\\\"\\n\\u0001\"");
    }
}
