//! A zero-copy pull tokenizer over a complete UTF-8 (or ASCII-compatible) XML buffer.
//!
//! The tokenizer recognises markup and hands out borrowed slices: it does not unescape text or attribute values (see
//! [`crate::escape`]) and does not check that end tags match their start tags (see [`crate::reader`] for a reader that
//! does). That keeps the hot loop down to a few `memchr` calls per token.
use memchr::{memchr, memchr2, memchr3, memmem};

use crate::error::{XmlError, XmlResult};

/// One piece of markup or character data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Token<'a> {
    /// `<name attr="v">` or `<name/>`.
    StartTag { name: &'a [u8], attributes: Attributes<'a>, self_closing: bool },
    /// `</name>`.
    EndTag { name: &'a [u8] },
    /// Character data between markup, still escaped.
    Text(&'a [u8]),
    /// The content of `<![CDATA[...]]>`, which is not escaped.
    CData(&'a [u8]),
    /// The content of `<!--...-->`.
    Comment(&'a [u8]),
    /// `<?target content?>`, which includes the XML declaration.
    ProcessingInstruction { target: &'a [u8], content: &'a [u8] },
    /// The content of `<!DOCTYPE ...>`, including any internal subset.
    Doctype(&'a [u8]),
}

/// The raw attributes of a start tag, parsed lazily.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attributes<'a> {
    raw: &'a [u8],
    /// Offset of `raw` in the input, for error positions.
    offset: usize,
}

impl<'a> Attributes<'a> {
    pub fn new(raw: &'a [u8], offset: usize) -> Self {
        Attributes { raw, offset }
    }

    /// Whether the tag has no attributes at all.
    pub fn is_empty(&self) -> bool {
        self.raw.iter().all(|b| is_whitespace(*b))
    }

    pub fn raw(&self) -> &'a [u8] {
        self.raw
    }

    pub fn iter(&self) -> AttributeIter<'a> {
        AttributeIter { raw: self.raw, pos: 0, offset: self.offset }
    }
}

impl<'a> IntoIterator for Attributes<'a> {
    type Item = XmlResult<Attribute<'a>>;
    type IntoIter = AttributeIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// One `name="value"` pair. The value is still escaped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attribute<'a> {
    pub name: &'a [u8],
    pub value: &'a [u8],
}

/// Iterates over the attributes of a start tag.
#[derive(Debug, Clone)]
pub struct AttributeIter<'a> {
    raw: &'a [u8],
    pos: usize,
    offset: usize,
}

impl<'a> Iterator for AttributeIter<'a> {
    type Item = XmlResult<Attribute<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        let raw = self.raw;
        let mut pos = self.pos;
        while pos < raw.len() && is_whitespace(raw[pos]) {
            pos += 1;
        }
        if pos >= raw.len() {
            self.pos = pos;
            return None;
        }
        let error = |pos: usize, message: &str| Some(Err(XmlError::new(self.offset + pos, message)));
        let name_start = pos;
        while pos < raw.len() && !is_whitespace(raw[pos]) && raw[pos] != b'=' {
            pos += 1;
        }
        let name = &raw[name_start..pos];
        while pos < raw.len() && is_whitespace(raw[pos]) {
            pos += 1;
        }
        if pos >= raw.len() || raw[pos] != b'=' {
            self.pos = raw.len();
            return error(name_start, "attribute without a value");
        }
        pos += 1;
        while pos < raw.len() && is_whitespace(raw[pos]) {
            pos += 1;
        }
        if pos >= raw.len() || (raw[pos] != b'"' && raw[pos] != b'\'') {
            self.pos = raw.len();
            return error(pos, "attribute value is not quoted");
        }
        let quote = raw[pos];
        let value_start = pos + 1;
        let Some(length) = memchr(quote, &raw[value_start..]) else {
            self.pos = raw.len();
            return error(pos, "unterminated attribute value");
        };
        let value = &raw[value_start..value_start + length];
        pos = value_start + length + 1;
        if pos < raw.len() && !is_whitespace(raw[pos]) {
            self.pos = raw.len();
            return error(pos, "attributes must be separated by whitespace");
        }
        self.pos = pos;
        Some(Ok(Attribute { name, value }))
    }
}

/// XML whitespace: space, tab, carriage return and line feed.
#[inline]
pub fn is_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
}

/// Whether a slice is only whitespace.
#[inline]
pub fn is_all_whitespace(bytes: &[u8]) -> bool {
    bytes.iter().all(|b| is_whitespace(*b))
}

/// Trims XML whitespace on both ends.
#[inline]
pub fn trim_whitespace(bytes: &[u8]) -> &[u8] {
    let start = bytes.iter().position(|b| !is_whitespace(*b)).unwrap_or(bytes.len());
    let end = bytes.iter().rposition(|b| !is_whitespace(*b)).map_or(start, |p| p + 1);
    &bytes[start..end]
}

/// Strips a namespace prefix: `ns:name` is `name`.
#[inline]
pub fn local_name(name: &[u8]) -> &[u8] {
    match name.iter().position(|&b| b == b':') {
        Some(colon) => &name[colon + 1..],
        None => name,
    }
}

/// Finds the `>` that ends a tag starting at `from`, skipping quoted attribute values.
#[inline]
pub fn find_tag_end(input: &[u8], from: usize) -> Option<usize> {
    // Most tags are short: a plain loop finds their end before a vectorised search would have set up
    let short = input.len().min(from + 32);
    let mut pos = from;
    while pos < short {
        match input[pos] {
            b'>' => return Some(pos),
            b'"' | b'\'' => break,
            _ => pos += 1,
        }
    }
    // A tag with attributes: find a `>`, then count the quotes before it. With quotes of one kind only, an even
    // count puts the `>` outside of the values, which saves stopping at every quote
    let (mut double, mut single) = (0usize, 0usize);
    let mut gt_from = pos;
    loop {
        let gt = gt_from + memchr(b'>', &input[gt_from..])?;
        for &b in &input[gt_from..gt] {
            double += usize::from(b == b'"');
            single += usize::from(b == b'\'');
        }
        if double > 0 && single > 0 {
            return find_tag_end_quoted(input, pos);
        }
        if (double | single) % 2 == 0 {
            return Some(gt);
        }
        gt_from = gt + 1;
    }
}

/// [`find_tag_end`] for tags with quotes of both kinds, stopping at each quote (and the reference it must agree with).
pub fn find_tag_end_quoted(input: &[u8], mut pos: usize) -> Option<usize> {
    loop {
        let found = memchr3(b'>', b'"', b'\'', &input[pos..])?;
        let at = pos + found;
        let byte = input[at];
        if byte == b'>' {
            return Some(at);
        }
        let close = memchr(byte, &input[at + 1..])?;
        pos = at + 1 + close + 1;
    }
}

/// The first `byte` at or after `from`: a plain loop over the first bytes, as the target is usually close.
#[inline]
pub fn find_byte(input: &[u8], from: usize, byte: u8) -> Option<usize> {
    let short = input.len().min(from + 32);
    let mut pos = from;
    while pos < short {
        if input[pos] == byte {
            return Some(pos);
        }
        pos += 1;
    }
    memchr(byte, &input[pos..]).map(|n| pos + n)
}

/// Finds the end of a `<!DOCTYPE ...>` starting at `from` (just after `<!DOCTYPE`), including an internal subset in
/// brackets that may itself contain quoted strings, comments and markup declarations. Returns the position of the
/// final `>`.
pub fn find_doctype_end(input: &[u8], from: usize) -> Option<usize> {
    let mut pos = from;
    let mut in_subset = false;
    while pos < input.len() {
        match input[pos] {
            b'"' | b'\'' => {
                let quote = input[pos];
                pos += 1 + memchr(quote, &input[pos + 1..])? + 1;
                continue;
            }
            b'[' if !in_subset => in_subset = true,
            b']' if in_subset => in_subset = false,
            b'<' if in_subset && input[pos..].starts_with(b"<!--") => {
                pos += 4 + memmem::find(&input[pos + 4..], b"-->")? + 3;
                continue;
            }
            b'>' if !in_subset => return Some(pos),
            _ => {}
        }
        pos += 1;
    }
    None
}

/// The tokenizer: call [`Tokenizer::next_token`] until it returns `None`.
#[derive(Debug, Clone)]
pub struct Tokenizer<'a> {
    input: &'a [u8],
    pos: usize,
    /// Added to positions in errors, when `input` is a window of a larger document.
    base_offset: usize,
}

impl<'a> Tokenizer<'a> {
    pub fn new(input: &'a [u8]) -> Self {
        let mut tokenizer = Tokenizer { input, pos: 0, base_offset: 0 };
        // A UTF-8 byte order mark is not part of the document
        if input.starts_with(b"\xEF\xBB\xBF") {
            tokenizer.pos = 3;
        }
        tokenizer
    }

    /// Tokenizes a window of a larger document; error positions are reported relative to the document.
    pub fn with_offset(input: &'a [u8], base_offset: usize) -> Self {
        Tokenizer { input, pos: 0, base_offset }
    }

    pub fn input(&self) -> &'a [u8] {
        self.input
    }

    /// Position of the next token within the input.
    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn set_position(&mut self, pos: usize) {
        self.pos = pos;
    }

    pub fn base_offset(&self) -> usize {
        self.base_offset
    }

    fn error(&self, pos: usize, message: impl Into<String>) -> XmlError {
        XmlError::new(self.base_offset + pos, message)
    }

    /// The next token, or `None` at the end of the input.
    #[inline]
    pub fn next_token(&mut self) -> XmlResult<Option<Token<'a>>> {
        let input = self.input;
        let pos = self.pos;
        if pos >= input.len() {
            return Ok(None);
        }
        if input[pos] != b'<' {
            let end = find_byte(input, pos, b'<').unwrap_or(input.len());
            self.pos = end;
            return Ok(Some(Token::Text(&input[pos..end])));
        }
        let Some(&next) = input.get(pos + 1) else {
            return Err(self.error(pos, "unexpected end of input after '<'"));
        };
        match next {
            b'/' => {
                let Some(end) = find_byte(input, pos + 2, b'>') else {
                    return Err(self.error(pos, "unterminated end tag"));
                };
                let name = trim_whitespace(&input[pos + 2..end]);
                if name.is_empty() {
                    return Err(self.error(pos, "end tag without a name"));
                }
                self.pos = end + 1;
                Ok(Some(Token::EndTag { name }))
            }
            b'!' => self.markup_declaration(pos),
            b'?' => {
                let Some(end) = memmem::find(&input[pos + 2..], b"?>").map(|n| pos + 2 + n) else {
                    return Err(self.error(pos, "unterminated processing instruction"));
                };
                let body = &input[pos + 2..end];
                let target_end = body.iter().position(|b| is_whitespace(*b)).unwrap_or(body.len());
                self.pos = end + 2;
                Ok(Some(Token::ProcessingInstruction {
                    target: &body[..target_end],
                    content: trim_whitespace(&body[target_end..]),
                }))
            }
            _ => self.start_tag(pos),
        }
    }

    #[inline]
    fn start_tag(&mut self, pos: usize) -> XmlResult<Option<Token<'a>>> {
        let input = self.input;
        let name_start = pos + 1;
        let mut name_end = name_start;
        while name_end < input.len() {
            let byte = input[name_end];
            if is_whitespace(byte) || byte == b'>' || byte == b'/' {
                break;
            }
            name_end += 1;
        }
        if name_end == name_start {
            return Err(self.error(pos, "'<' not followed by a tag name"));
        }
        let first = input[name_start];
        if first.is_ascii_digit() || first == b'-' || first == b'.' || first == b'<' || first == b'=' {
            return Err(self.error(pos, "invalid tag name"));
        }
        let end = if name_end < input.len() && input[name_end] == b'>' {
            name_end
        } else {
            match find_tag_end(input, name_end) {
                Some(end) => end,
                None => return Err(self.error(pos, "unterminated start tag")),
            }
        };
        let self_closing = end > name_start && input[end - 1] == b'/';
        let attributes_end = if self_closing { end - 1 } else { end };
        let attributes_start = name_end.min(attributes_end);
        self.pos = end + 1;
        Ok(Some(Token::StartTag {
            name: &input[name_start..name_end],
            attributes: Attributes::new(&input[attributes_start..attributes_end], self.base_offset + attributes_start),
            self_closing,
        }))
    }

    fn markup_declaration(&mut self, pos: usize) -> XmlResult<Option<Token<'a>>> {
        let input = self.input;
        let rest = &input[pos..];
        if rest.starts_with(b"<!--") {
            let Some(end) = memmem::find(&input[pos + 4..], b"-->").map(|n| pos + 4 + n) else {
                return Err(self.error(pos, "unterminated comment"));
            };
            self.pos = end + 3;
            return Ok(Some(Token::Comment(&input[pos + 4..end])));
        }
        if rest.starts_with(b"<![CDATA[") {
            let Some(end) = memmem::find(&input[pos + 9..], b"]]>").map(|n| pos + 9 + n) else {
                return Err(self.error(pos, "unterminated CDATA section"));
            };
            self.pos = end + 3;
            return Ok(Some(Token::CData(&input[pos + 9..end])));
        }
        if rest.len() >= 9 && rest[2..9].eq_ignore_ascii_case(b"DOCTYPE") {
            let Some(end) = find_doctype_end(input, pos + 9) else {
                return Err(self.error(pos, "unterminated DOCTYPE"));
            };
            self.pos = end + 1;
            return Ok(Some(Token::Doctype(trim_whitespace(&input[pos + 9..end]))));
        }
        Err(self.error(pos, "unrecognised markup after '<!'"))
    }

    /// [`Tokenizer::skip_element`] of an element named `name`, which its end tag must match. The tags between are
    /// only counted.
    pub fn skip_element_of(&mut self, name: &[u8]) -> XmlResult<(usize, usize)> {
        let (start, close) = self.skip_element()?;
        let rest = &self.input[close + 2..];
        let end = &rest[..rest.iter().position(|b| is_whitespace(*b) || *b == b'>').unwrap_or(rest.len())];
        if end != name {
            let message = format!(
                "end tag </{}> does not match <{}>",
                String::from_utf8_lossy(end),
                String::from_utf8_lossy(name)
            );
            return Err(self.error(close, message));
        }
        Ok((start, close))
    }

    /// Skips the content of the element whose start tag was just read, up to and including its end tag. Returns the
    /// range of the content within the input.
    pub fn skip_element(&mut self) -> XmlResult<(usize, usize)> {
        // Counts the depth from the tags alone, which is much cheaper than tokenizing what is skipped
        let start = self.pos;
        match crate::structural::find_element_end(self.input, start) {
            crate::structural::ElementEnd::Found { close, end } => {
                self.pos = end;
                Ok((start, close))
            }
            crate::structural::ElementEnd::Truncated => {
                Err(self.error(start, "unexpected end of input inside an element"))
            }
            crate::structural::ElementEnd::Markup(at) => Err(self.error(at, "unexpected markup inside an element")),
        }
    }
}

/// Checks that `input` is one element whose tags nest and match, with well-formed tags and attributes (the text and
/// its references are not checked, as they may use entities declared elsewhere).
pub fn check_element(input: &[u8]) -> XmlResult<()> {
    let mut tokenizer = Tokenizer::new(input);
    let mut open: Vec<&[u8]> = Vec::new();
    loop {
        let position = tokenizer.position();
        match tokenizer.next_token()? {
            Some(Token::StartTag { name, attributes, self_closing }) => {
                for attribute in attributes.iter() {
                    attribute?;
                }
                if !self_closing {
                    open.push(name);
                }
            }
            Some(Token::EndTag { name }) => match open.pop() {
                Some(start) if start == name => {}
                Some(start) => {
                    let message = format!(
                        "end tag </{}> does not match <{}>",
                        String::from_utf8_lossy(name),
                        String::from_utf8_lossy(start)
                    );
                    return Err(XmlError::new(position, message));
                }
                None => return Err(XmlError::new(position, "end tag without a start tag")),
            },
            Some(Token::Doctype(_)) => return Err(XmlError::new(position, "DOCTYPE inside an element")),
            Some(_) => {}
            None => break,
        }
    }
    if !open.is_empty() {
        return Err(XmlError::new(input.len(), "unexpected end of input inside an element"));
    }
    Ok(())
}

/// Whether `name` is an XML name, with the characters beyond ASCII taken as letters.
fn is_name(name: &[u8]) -> bool {
    let start = |b: u8| b.is_ascii_alphabetic() || b == b'_' || b == b':' || b >= 0x80;
    name.first().is_some_and(|&b| start(b))
        && name.iter().all(|&b| start(b) || b.is_ascii_digit() || b == b'-' || b == b'.')
}

/// The pseudo-attributes of an XML declaration: `version`, then optionally `encoding` and `standalone`.
fn check_declaration(body: &[u8]) -> Result<(), &'static str> {
    let mut rest = body;
    let mut seen = 0;
    loop {
        let trimmed = rest.trim_ascii_start();
        if trimmed.is_empty() {
            break;
        }
        if trimmed.len() == rest.len() {
            return Err("the pseudo-attributes of the XML declaration must be separated by whitespace");
        }
        let name_len = trimmed.iter().position(|b| is_whitespace(*b) || *b == b'=').unwrap_or(trimmed.len());
        let (name, after) = trimmed.split_at(name_len);
        let after = after.trim_ascii_start();
        let Some(after) = after.strip_prefix(b"=") else { return Err("malformed XML declaration") };
        let after = after.trim_ascii_start();
        let Some(&quote @ (b'"' | b'\'')) = after.first() else { return Err("malformed XML declaration") };
        let Some(len) = after[1..].iter().position(|&b| b == quote) else {
            return Err("malformed XML declaration");
        };
        let value = &after[1..1 + len];
        rest = &after[len + 2..];
        let (order, ok) = match name {
            b"version" => (1, value.len() > 2 && value.starts_with(b"1.") && value[2..].iter().all(u8::is_ascii_digit)),
            b"encoding" => (
                2,
                value.first().is_some_and(u8::is_ascii_alphabetic)
                    && value.iter().all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')),
            ),
            b"standalone" => (3, value == b"yes" || value == b"no"),
            _ => return Err("unknown pseudo-attribute in the XML declaration"),
        };
        if order <= seen || (seen == 0 && order != 1) {
            return Err("the XML declaration takes version, then encoding, then standalone");
        }
        if !ok {
            return Err("invalid value in the XML declaration");
        }
        seen = order;
    }
    if seen == 0 {
        return Err("the XML declaration needs a version");
    }
    Ok(())
}

/// The lexical rules of XML 1.0 that reading leaves unchecked, for a document that otherwise parses: only legal
/// characters, no `<` in attribute values, no `--` in comments, no `]]>` in text, and no `<?xml` but the
/// declaration at the start.
pub fn check_strict(input: &[u8]) -> XmlResult<()> {
    let text = std::str::from_utf8(input).map_err(|e| XmlError::new(e.valid_up_to(), "document is not valid UTF-8"))?;
    for (at, c) in text.char_indices() {
        let legal = match c {
            '\t' | '\n' | '\r' => true,
            '\u{0}'..='\u{1F}' | '\u{FFFE}' | '\u{FFFF}' => false,
            _ => true,
        };
        if !legal {
            return Err(XmlError::new(at, format!("character U+{:04X} is not allowed in XML", c as u32)));
        }
    }
    let declaration = if input.starts_with(b"\xEF\xBB\xBF") { 3 } else { 0 };
    let mut pos = 0;
    while let Some(at) = memchr2(b'<', b']', &input[pos..]).map(|n| pos + n) {
        let rest = &input[at..];
        let after = |open: usize, close: &[u8]| memmem::find(&rest[open..], close).map(|n| at + open + n);
        if rest[0] == b']' {
            if rest.starts_with(b"]]>") {
                return Err(XmlError::new(at, "]]> is not allowed in text"));
            }
            pos = at + 1;
        } else if rest.starts_with(b"<!--") {
            let Some(close) = after(4, b"-->") else { return Ok(()) };
            let body = &input[at + 4..close];
            if memmem::find(body, b"--").is_some() || body.ends_with(b"-") {
                return Err(XmlError::new(at, "-- is not allowed in a comment"));
            }
            pos = close + 3;
        } else if rest.starts_with(b"<![CDATA[") {
            let Some(close) = after(9, b"]]>") else { return Ok(()) };
            pos = close + 3;
        } else if rest.starts_with(b"<?") {
            let Some(close) = after(2, b"?>") else { return Ok(()) };
            let target_len = rest[2..].iter().position(|b| is_whitespace(*b) || *b == b'?').unwrap_or(0);
            let target = &rest[2..2 + target_len];
            if target.eq_ignore_ascii_case(b"xml") {
                if at != declaration {
                    return Err(XmlError::new(at, "an XML declaration is only allowed at the start"));
                }
                if target != b"xml" {
                    return Err(XmlError::new(at, "the XML declaration must be written <?xml"));
                }
                check_declaration(&input[at + 5..close]).map_err(|message| XmlError::new(at, message))?;
            }
            pos = close + 2;
        } else if rest.starts_with(b"<!") {
            // A document type declaration: its internal subset ends at `]` and its quotes hide `>`
            let (mut depth, mut quote, mut i) = (0usize, None, at + 2);
            while i < input.len() {
                match (quote, input[i]) {
                    (Some(q), b) if b == q => quote = None,
                    (Some(_), _) => {}
                    (None, b'"' | b'\'') => quote = Some(input[i]),
                    (None, b'[') => depth += 1,
                    (None, b']') => depth = depth.saturating_sub(1),
                    (None, b'>') if depth == 0 => break,
                    _ => {}
                }
                i += 1;
            }
            pos = i + 1;
        } else {
            let start = if rest.get(1) == Some(&b'/') { at + 2 } else { at + 1 };
            let name_end = input[start..].iter().position(|b| is_whitespace(*b) || *b == b'/' || *b == b'>');
            if !is_name(&input[start..start + name_end.unwrap_or(input.len() - start)]) {
                return Err(XmlError::new(start, "invalid name"));
            }
            let Some(end) = find_tag_end(input, at + 1) else { return Err(XmlError::new(at, "unterminated tag")) };
            // The names outside quotes: of the element, then of its attributes
            let (mut quote, mut name_start) = (None, Some(start));
            for i in start..end {
                let b = input[i];
                match (quote, b) {
                    (Some(q), b) if b == q => quote = None,
                    (Some(_), b'<') => return Err(XmlError::new(i, "< is not allowed in an attribute value")),
                    (Some(_), _) => {}
                    (None, b'"' | b'\'') => quote = Some(b),
                    (None, b) if is_whitespace(b) || b == b'=' || b == b'/' => {
                        if let Some(from) = name_start.take() {
                            if !is_name(&input[from..i]) {
                                return Err(XmlError::new(from, "invalid name"));
                            }
                        }
                    }
                    (None, _) => {
                        name_start.get_or_insert(i);
                    }
                }
            }
            if let Some(from) = name_start {
                if !is_name(&input[from..end]) {
                    return Err(XmlError::new(from, "invalid name"));
                }
            }
            pos = end + 1;
        }
        if pos >= input.len() {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(input: &str) -> Vec<Token<'_>> {
        let mut tokenizer = Tokenizer::new(input.as_bytes());
        let mut out = Vec::new();
        while let Some(token) = tokenizer.next_token().unwrap() {
            out.push(token);
        }
        out
    }

    #[test]
    fn declarations() {
        for good in [
            r#"<?xml version="1.0"?><a/>"#,
            "<?xml version='1.1' encoding='UTF-8' standalone='no' ?><a/>",
            r#"<?xml version = "1.0"	encoding="ISO-8859-1"?><a/>"#,
            r#"<?xml-stylesheet href="s"?><a/>"#,
        ] {
            assert!(check_strict(good.as_bytes()).is_ok(), "{good}");
        }
        for bad in [
            r#"<?xml version="2.0"?><a/>"#,
            r#"<?xml version="1."?><a/>"#,
            r#"<?xml encoding="UTF-8"?><a/>"#,
            r#"<?xml version="1.0" standalone="maybe"?><a/>"#,
            r#"<?xml version="1.0" standalone="yes" encoding="UTF-8"?><a/>"#,
            r#"<?xml version="1.0" version="1.0"?><a/>"#,
            r#"<?xml version="1.0"encoding="UTF-8"?><a/>"#,
            r#"<?xml version="1.0" encoding="8bit"?><a/>"#,
            r#"<?xml version="1.0" foo="x"?><a/>"#,
            r#"<?xml version="1.0?><a/>"#,
            "<?xml?><a/>",
            r#"<?XML version="1.0"?><a/>"#,
        ] {
            assert!(check_strict(bad.as_bytes()).is_err(), "{bad}");
        }
    }

    #[test]
    fn basic_document() {
        let input = r#"<?xml version="1.0"?><!-- c --><a x="1" y='>'><b/>text<![CDATA[<raw>]]></a>"#;
        let tokens = tokens(input);
        assert_eq!(tokens.len(), 7);
        assert!(matches!(tokens[0], Token::ProcessingInstruction { target: b"xml", .. }));
        assert_eq!(tokens[1], Token::Comment(b" c "));
        let Token::StartTag { name, attributes, self_closing } = tokens[2] else { panic!() };
        assert_eq!(name, b"a");
        assert!(!self_closing);
        let attrs: Vec<_> = attributes.iter().map(|a| a.unwrap()).collect();
        assert_eq!(attrs, vec![Attribute { name: b"x", value: b"1" }, Attribute { name: b"y", value: b">" }]);
        assert!(matches!(tokens[3], Token::StartTag { name: b"b", self_closing: true, .. }));
        assert_eq!(tokens[4], Token::Text(b"text"));
        assert_eq!(tokens[5], Token::CData(b"<raw>"));
        assert_eq!(tokens[6], Token::EndTag { name: b"a" });
    }

    #[test]
    fn doctype_with_subset() {
        let input = r#"<!DOCTYPE r [ <!ENTITY e "]>"> <!-- ] > --> ]><r/>"#;
        let tokens = tokens(input);
        assert_eq!(tokens.len(), 2);
        assert!(matches!(tokens[0], Token::Doctype(_)));
    }

    #[test]
    fn errors() {
        for bad in ["<a", "<a x=1>", "<!-- x", "</>", "< a>", "<a x='1'y='2'>"] {
            let mut tokenizer = Tokenizer::new(bad.as_bytes());
            let mut failed = false;
            loop {
                match tokenizer.next_token() {
                    Err(_) => {
                        failed = true;
                        break;
                    }
                    Ok(None) => break,
                    Ok(Some(Token::StartTag { attributes, .. })) => {
                        if attributes.iter().any(|a| a.is_err()) {
                            failed = true;
                            break;
                        }
                    }
                    Ok(Some(_)) => {}
                }
            }
            assert!(failed, "{bad} should fail");
        }
    }

    #[test]
    fn skip() {
        let input = b"<a><b><c/></b><b>x</b></a><d/>";
        let mut tokenizer = Tokenizer::new(input);
        tokenizer.next_token().unwrap();
        let (start, end) = tokenizer.skip_element().unwrap();
        assert_eq!(&input[start..end], b"<b><c/></b><b>x</b>");
        assert!(matches!(tokenizer.next_token().unwrap(), Some(Token::StartTag { name: b"d", .. })));
    }
}
