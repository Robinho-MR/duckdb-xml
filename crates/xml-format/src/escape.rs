//! Unescaping of character data and attribute values, entity declarations, and escaping for writing.
use std::borrow::Cow;
use std::collections::HashMap;

use memchr::{memchr, memchr2, memchr3};

use crate::error::{XmlError, XmlResult};
use crate::tokenizer::{is_whitespace, trim_whitespace};

/// Bounds the expansion of declared entities, which can otherwise grow exponentially ("billion laughs").
const MAX_ENTITY_DEPTH: usize = 8;
const MAX_ENTITY_EXPANSION: usize = 1 << 20;

/// The general entities a document declares in its internal DTD subset, `<!ENTITY name "value">`. External entities
/// (`SYSTEM`/`PUBLIC`) are never resolved: a reference to one is an error.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EntityMap {
    entities: HashMap<Vec<u8>, Vec<u8>>,
}

impl EntityMap {
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    pub fn get(&self, name: &[u8]) -> Option<&[u8]> {
        self.entities.get(name).map(Vec::as_slice)
    }

    pub fn insert(&mut self, name: &[u8], value: &[u8]) {
        // The first declaration is binding
        self.entities.entry(name.to_vec()).or_insert_with(|| value.to_vec());
    }

    /// Reads the entity declarations of a DOCTYPE's content (as the tokenizer returns it).
    pub fn from_doctype(doctype: &[u8]) -> EntityMap {
        let mut map = EntityMap::default();
        let Some(open) = memchr(b'[', doctype) else { return map };
        let subset = &doctype[open + 1..];
        let mut pos = 0;
        while let Some(found) = memchr(b'<', &subset[pos..]) {
            pos += found;
            let rest = &subset[pos..];
            if rest.starts_with(b"<!--") {
                match memchr::memmem::find(&rest[4..], b"-->") {
                    Some(end) => pos += 4 + end + 3,
                    None => break,
                }
                continue;
            }
            if !rest.starts_with(b"<!ENTITY") {
                pos += 1;
                continue;
            }
            let mut p = 8;
            while p < rest.len() && is_whitespace(rest[p]) {
                p += 1;
            }
            // Parameter entities are only used within the DTD itself
            let parameter = p < rest.len() && rest[p] == b'%';
            if parameter {
                p += 1;
                while p < rest.len() && is_whitespace(rest[p]) {
                    p += 1;
                }
            }
            let name_start = p;
            while p < rest.len() && !is_whitespace(rest[p]) && rest[p] != b'>' {
                p += 1;
            }
            let name = &rest[name_start..p];
            while p < rest.len() && is_whitespace(rest[p]) {
                p += 1;
            }
            if p < rest.len() && (rest[p] == b'"' || rest[p] == b'\'') {
                let quote = rest[p];
                if let Some(len) = memchr(quote, &rest[p + 1..]) {
                    if !parameter && !name.is_empty() {
                        map.insert(name, &rest[p + 1..p + 1 + len]);
                    }
                    p += 1 + len + 1;
                }
            }
            pos += p;
        }
        map
    }
}

/// Unescapes character data or an attribute value: the predefined entities, character references and the declared
/// entities of `entities`. Also normalises line endings (`\r\n` and lone `\r` to `\n`), as XML requires. Borrows when
/// there is nothing to replace, which is the common case.
#[inline]
pub fn unescape<'a>(raw: &'a [u8], entities: Option<&EntityMap>) -> XmlResult<Cow<'a, [u8]>> {
    let plain = if raw.len() < 32 {
        !raw.iter().any(|&b| b == b'&' || b == b'\r')
    } else {
        memchr2(b'&', b'\r', raw).is_none()
    };
    if plain {
        return Ok(Cow::Borrowed(raw));
    }
    let mut out = Vec::with_capacity(raw.len());
    unescape_into(raw, entities, &mut out)?;
    Ok(Cow::Owned(out))
}

/// Like [`unescape`], appending to `out`.
pub fn unescape_into(raw: &[u8], entities: Option<&EntityMap>, out: &mut Vec<u8>) -> XmlResult<()> {
    unescape_depth(raw, entities, out, 0)
}

fn unescape_depth(raw: &[u8], entities: Option<&EntityMap>, out: &mut Vec<u8>, depth: usize) -> XmlResult<()> {
    let mut pos = 0;
    while let Some(found) = memchr2(b'&', b'\r', &raw[pos..]) {
        let at = pos + found;
        out.extend_from_slice(&raw[pos..at]);
        if raw[at] == b'\r' {
            out.push(b'\n');
            pos = at + 1;
            if raw.get(pos) == Some(&b'\n') {
                pos += 1;
            }
            continue;
        }
        let Some(semicolon) = memchr(b';', &raw[at + 1..]).map(|n| at + 1 + n) else {
            return Err(XmlError::new(at, "unterminated entity reference"));
        };
        let name = &raw[at + 1..semicolon];
        match name {
            b"lt" => out.push(b'<'),
            b"gt" => out.push(b'>'),
            b"amp" => out.push(b'&'),
            b"apos" => out.push(b'\''),
            b"quot" => out.push(b'"'),
            [b'#', reference @ ..] => {
                let code =
                    if let [b'x', hex @ ..] = reference { parse_radix(hex, 16) } else { parse_radix(reference, 10) };
                // Only XML's Char production: no NUL or other C0 controls but tab and newlines, no U+FFFE or U+FFFF
                let Some(ch) = code
                    .and_then(char::from_u32)
                    .filter(|&c| matches!(c, '\t' | '\n' | '\r') || (c >= ' ' && c != '\u{FFFE}' && c != '\u{FFFF}'))
                else {
                    return Err(XmlError::new(at, "invalid character reference"));
                };
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
            _ => match entities.and_then(|map| map.get(name)) {
                Some(value) if depth < MAX_ENTITY_DEPTH => {
                    if out.len() + value.len() > MAX_ENTITY_EXPANSION {
                        return Err(XmlError::new(at, "entity expansion is too large"));
                    }
                    unescape_depth(value, entities, out, depth + 1)?;
                }
                Some(_) => return Err(XmlError::new(at, "entities are nested too deeply")),
                None => {
                    return Err(XmlError::new(at, format!("undefined entity '&{};'", String::from_utf8_lossy(name))))
                }
            },
        }
        pos = semicolon + 1;
    }
    out.extend_from_slice(&raw[pos..]);
    Ok(())
}

fn parse_radix(digits: &[u8], radix: u32) -> Option<u32> {
    if digits.is_empty() || digits.len() > 8 {
        return None;
    }
    let mut value = 0u32;
    for &digit in digits {
        value = value * radix + (digit as char).to_digit(radix)?;
    }
    Some(value)
}

/// Unescapes an attribute value, which additionally normalises literal whitespace characters to spaces (a line
/// break, `\r\n` included, is one space). Character references such as `&#10;` are kept as what they stand for.
pub fn unescape_attribute<'a>(raw: &'a [u8], entities: Option<&EntityMap>) -> XmlResult<Cow<'a, [u8]>> {
    if memchr3(b'\t', b'\r', b'\n', raw).is_none() {
        return unescape(raw, entities);
    }
    let mut normalized = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        match raw[i] {
            b'\r' => {
                normalized.push(b' ');
                if raw.get(i + 1) == Some(&b'\n') {
                    i += 1;
                }
            }
            b'\t' | b'\n' => normalized.push(b' '),
            other => normalized.push(other),
        }
        i += 1;
    }
    let mut out = Vec::with_capacity(normalized.len());
    unescape_into(&normalized, entities, &mut out)?;
    Ok(Cow::Owned(out))
}

/// Escapes character data for writing: `&`, `<` and `>`.
pub fn escape_text(text: &[u8], out: &mut Vec<u8>) {
    escape_with(text, out, false)
}

/// The first character of UTF-8 text that XML 1.0 cannot represent, even as a character reference: a C0 control
/// but tab, newline and carriage return, or U+FFFE or U+FFFF.
pub fn unrepresentable_char(text: &[u8]) -> Option<char> {
    let mut pos = 0;
    while let Some(found) =
        text[pos..].iter().position(|&b| (b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r')) || b == 0xEF)
    {
        let at = pos + found;
        match text[at] {
            0xEF => match text.get(at + 1..at + 3) {
                Some([0xBF, 0xBE]) => return Some('\u{FFFE}'),
                Some([0xBF, 0xBF]) => return Some('\u{FFFF}'),
                _ => pos = at + 1,
            },
            b => return Some(char::from(b)),
        }
    }
    None
}

/// Escapes an attribute value for writing between double quotes.
pub fn escape_attribute(text: &[u8], out: &mut Vec<u8>) {
    escape_with(text, out, true)
}

fn escape_with(text: &[u8], out: &mut Vec<u8>, attribute: bool) {
    let mut pos = 0;
    loop {
        let found = if attribute {
            text[pos..].iter().position(|b| matches!(b, b'&' | b'<' | b'>' | b'"' | b'\n' | b'\r' | b'\t'))
        } else {
            // A carriage return before the first markup character comes first
            let markup = memchr3(b'&', b'<', b'>', &text[pos..]);
            memchr(b'\r', &text[pos..pos + markup.unwrap_or(text.len() - pos)]).or(markup)
        };
        let Some(found) = found else {
            out.extend_from_slice(&text[pos..]);
            return;
        };
        let at = pos + found;
        out.extend_from_slice(&text[pos..at]);
        out.extend_from_slice(match text[at] {
            b'&' => b"&amp;",
            b'<' => b"&lt;",
            b'>' => b"&gt;",
            b'"' => b"&quot;",
            b'\n' => b"&#10;",
            b'\r' => b"&#13;",
            _ => b"&#9;",
        });
        pos = at + 1;
    }
}

/// Text of an element with the surrounding whitespace removed when `trim` is set.
#[inline]
pub fn maybe_trim(text: &[u8], trim: bool) -> &[u8] {
    if trim {
        trim_whitespace(text)
    } else {
        text
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn escapes_carriage_returns_anywhere() {
        let mut out = Vec::new();
        escape_text(b"a\rb&c\r<", &mut out);
        assert_eq!(out, b"a&#13;b&amp;c&#13;&lt;");
    }

    use super::*;

    #[test]
    fn predefined_and_references() {
        assert_eq!(&*unescape(b"a &lt;b&gt; &amp; &#65;&#x42;&#x20AC;", None).unwrap(), "a <b> & AB€".as_bytes());
        for bad in ["&#0;", "&#x1;", "&#xFFFE;", "&#xD800;", "&#x110000;"] {
            assert!(unescape(bad.as_bytes(), None).is_err(), "{bad}");
        }
        assert_eq!(&*unescape(b"&#9;&#xA;&#x10FFFF;", None).unwrap(), "\t\n\u{10FFFF}".as_bytes());
        assert!(matches!(unescape(b"plain", None).unwrap(), Cow::Borrowed(_)));
        assert_eq!(&*unescape(b"a\r\nb\rc", None).unwrap(), b"a\nb\nc");
        assert!(unescape(b"&nope;", None).is_err());
        assert!(unescape(b"&amp", None).is_err());
        assert!(unescape(b"&#xD800;", None).is_err());
    }

    #[test]
    fn declared_entities() {
        let map =
            EntityMap::from_doctype(br#"r [ <!ENTITY co "ACME &amp; Co"> <!ENTITY % p "x"> <!ENTITY n "&co;!"> ]"#);
        assert_eq!(&*unescape(b"&n;", Some(&map)).unwrap(), b"ACME & Co!");
        let bomb = EntityMap::from_doctype(br#"r [ <!ENTITY a "&a;&a;"> ]"#);
        assert!(unescape(b"&a;", Some(&bomb)).is_err());
    }

    #[test]
    fn escaping() {
        let mut out = Vec::new();
        escape_text(b"a<b>&c", &mut out);
        assert_eq!(out, b"a&lt;b&gt;&amp;c");
        out.clear();
        escape_attribute(b"\"x\"\n", &mut out);
        assert_eq!(out, b"&quot;x&quot;&#10;");
        assert_eq!(&*unescape_attribute(b"a\r\nb\tc&#10;", None).unwrap(), b"a b c\n");
    }

    #[test]
    fn unrepresentable() {
        assert_eq!(unrepresentable_char(b"a\tb\r\n"), None);
        assert_eq!(unrepresentable_char("é\u{FFFD}".as_bytes()), None);
        assert_eq!(unrepresentable_char(b"a\x01b"), Some('\u{1}'));
        assert_eq!(unrepresentable_char("x\u{FFFF}".as_bytes()), Some('\u{FFFF}'));
        assert_eq!(unrepresentable_char("\u{FFFE}".as_bytes()), Some('\u{FFFE}'));
    }
}
