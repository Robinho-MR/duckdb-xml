//! Splitting a document into records: the elements a scan turns into rows.
//!
//! The splitter only recognises markup: it finds the start tag of a record, then counts start and end tags until the
//! record's element closes, skipping comments, CDATA sections and processing instructions and the quoted attribute
//! values that may contain `>`. Records are parsed properly (and checked for well-formedness) afterwards, in
//! parallel, which keeps the sequential part of a scan cheap.
//!
//! The splitter is incremental: it works on a buffer that may end in the middle of a record, and reports how much of
//! the buffer it is done with, so that the caller can read more and continue.
use memchr::memmem;

use crate::error::{XmlError, XmlResult};
use crate::escape::EntityMap;
use crate::structural::ElementEnd;
use crate::tokenizer::{find_byte, find_doctype_end, find_tag_end, is_whitespace, local_name};

/// Which elements are records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordSelector {
    /// Elements with this name, at any depth (but not within another record). With `ignore_namespaces` the name is
    /// compared without its prefix.
    Tag(Vec<u8>),
    /// Elements whose path from the root matches. Each step is a name or `*`; `descendant` steps (written `//`) may
    /// skip any number of levels. `/*/*`, the children of the root element, is the default.
    Path(Vec<PathStep>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathStep {
    /// `None` for `*`.
    pub name: Option<Vec<u8>>,
    /// Whether the step was preceded by `//`.
    pub descendant: bool,
}

impl RecordSelector {
    /// The children of the root element.
    pub fn root_children() -> Self {
        RecordSelector::Path(vec![
            PathStep { name: None, descendant: false },
            PathStep { name: None, descendant: false },
        ])
    }

    /// The name of the record elements, when the selector names them.
    pub fn record_name(&self) -> Option<&[u8]> {
        match self {
            RecordSelector::Tag(name) => Some(name),
            RecordSelector::Path(steps) => steps.last().and_then(|step| step.name.as_deref()),
        }
    }

    /// Parses a record selector: a bare name is a tag, anything with a `/` a path (`/catalog/book`, `//book`,
    /// `/*/item`). A relative path `a/b` is taken as `//a/b`.
    pub fn parse(text: &str) -> Result<Self, String> {
        let text = text.trim();
        if text.is_empty() {
            return Err("the record selector is empty".to_string());
        }
        if !text.contains('/') {
            if text.contains(|c: char| c.is_whitespace() || matches!(c, '<' | '>' | '[' | ']' | '@' | '"' | '\'')) {
                return Err(format!("'{text}' is not an element name"));
            }
            return Ok(RecordSelector::Tag(text.as_bytes().to_vec()));
        }
        let (mut rest, mut descendant) = if let Some(rest) = text.strip_prefix("//") {
            (rest, true)
        } else if let Some(rest) = text.strip_prefix('/') {
            (rest, false)
        } else {
            (text, true)
        };
        let mut steps = Vec::new();
        loop {
            let (step, next, next_descendant) = match rest.find('/') {
                Some(i) if rest[i + 1..].starts_with('/') => (&rest[..i], &rest[i + 2..], true),
                Some(i) => (&rest[..i], &rest[i + 1..], false),
                None => (rest, "", false),
            };
            if step.is_empty() || step.contains(|c: char| c.is_whitespace() || matches!(c, '[' | ']' | '@' | '(')) {
                return Err(format!("'{text}' is not a supported record path: use steps like /a/b, //b or /*/b"));
            }
            steps.push(PathStep { name: (step != "*").then(|| step.as_bytes().to_vec()), descendant });
            if next.is_empty() {
                if text.ends_with('/') {
                    return Err(format!("'{text}' ends with a '/'"));
                }
                break;
            }
            rest = next;
            descendant = next_descendant;
        }
        Ok(RecordSelector::Path(steps))
    }
}

fn names_match(pattern: &[u8], name: &[u8], ignore_namespaces: bool) -> bool {
    if ignore_namespaces {
        local_name(pattern) == local_name(name)
    } else {
        pattern == name
    }
}

/// Whether the open elements `stack` (outermost first), plus `name`, match `steps`.
fn path_matches(steps: &[PathStep], stack: &[Vec<u8>], name: &[u8], ignore_namespaces: bool) -> bool {
    fn step_matches(step: &PathStep, name: &[u8], ignore_namespaces: bool) -> bool {
        step.name.as_deref().is_none_or(|pattern| names_match(pattern, name, ignore_namespaces))
    }
    // Backtracking match of the steps against the full path, last step against `name`
    fn matches(steps: &[PathStep], path: &[&[u8]], ignore_namespaces: bool) -> bool {
        let Some((step, steps_before)) = steps.split_last() else { return path.is_empty() };
        let Some((last, path_before)) = path.split_last() else { return false };
        if !step_matches(step, last, ignore_namespaces) {
            return false;
        }
        if step.descendant {
            // Any number of skipped ancestors
            (0..=path_before.len()).rev().any(|keep| matches(steps_before, &path_before[..keep], ignore_namespaces))
        } else {
            matches(steps_before, path_before, ignore_namespaces)
        }
    }
    let mut path: Vec<&[u8]> = stack.iter().map(Vec::as_slice).collect();
    path.push(name);
    matches(steps, &path, ignore_namespaces)
}

/// What the splitter found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    /// A record, as the range of the buffer from its `<` to just past its end tag.
    Record { start: usize, end: usize },
    /// The buffer ends before the next record does: keep the buffer from the safe position on, read more, and call
    /// again with the safe position rebased.
    NeedMore,
    /// No more records.
    End,
}

/// Finds records in a buffer; see the [module documentation](self).
#[derive(Debug, Clone)]
pub struct RecordSplitter {
    selector: RecordSelector,
    ignore_namespaces: bool,
    /// Elements open outside records, outermost first (only tracked for path selectors).
    stack: Vec<Vec<u8>>,
    /// Depth of open elements outside records, for tag selectors, which do not need their names.
    depth: usize,
    entities: EntityMap,
    /// Splits a fragment of a document, from a position between records: the end of the input is not an error.
    fragment: bool,
    /// In a fragment: the records are all the elements at their level, so any element between records is one.
    strict_siblings: bool,
    /// Report where records start only, leaving the position there: the caller moves it past the record.
    starts_only: bool,
}

impl RecordSplitter {
    pub fn new(selector: RecordSelector, ignore_namespaces: bool) -> Self {
        RecordSplitter {
            selector,
            ignore_namespaces,
            stack: Vec::new(),
            depth: 0,
            entities: EntityMap::default(),
            fragment: false,
            strict_siblings: false,
            starts_only: false,
        }
    }

    /// A splitter for the records named `tag` of a fragment of a document that starts between records.
    /// With `strict_siblings`, any element between records is a record too.
    pub fn fragment(tag: Vec<u8>, ignore_namespaces: bool, strict_siblings: bool) -> Self {
        RecordSplitter {
            fragment: true,
            strict_siblings,
            ..RecordSplitter::new(RecordSelector::Tag(tag), ignore_namespaces)
        }
    }

    /// Makes [`RecordSplitter::next_record`] stop at the start of a record, returning it as an empty range and leaving
    /// the position at it; the caller finds its end (by parsing it) and moves the position past it.
    pub fn starts_only(mut self) -> Self {
        self.starts_only = true;
        self
    }

    /// The entities declared by the DOCTYPE, once the splitter has passed it.
    pub fn entities(&self) -> &EntityMap {
        &self.entities
    }

    /// Finds the next record in `buf`, starting at `*pos`, which must be a safe position: the start of the buffer,
    /// or a position a previous call left in `*pos`. `eof` says whether `buf` holds the rest of the document.
    pub fn next_record(&mut self, buf: &[u8], pos: &mut usize, eof: bool) -> XmlResult<Split> {
        let need_more = |message: &str, at: usize| {
            if eof {
                Err(XmlError::new(at, message))
            } else {
                Ok(Split::NeedMore)
            }
        };
        loop {
            let Some(at) = find_byte(buf, *pos, b'<') else {
                // Only text left in this buffer: done with it
                *pos = buf.len();
                return if eof { self.finish(buf.len()) } else { Ok(Split::NeedMore) };
            };
            let Some(&next) = buf.get(at + 1) else {
                *pos = at;
                return need_more("unexpected end of input after '<'", at);
            };
            match next {
                b'/' => {
                    let Some(end) = find_byte(buf, at, b'>') else {
                        *pos = at;
                        return need_more("unterminated end tag", at);
                    };
                    match &self.selector {
                        RecordSelector::Tag(_) => self.depth = self.depth.saturating_sub(1),
                        // An end tag of another name, left over from a record that is not well-formed, closes
                        // nothing: the records after it keep their path
                        RecordSelector::Path(_) => {
                            if self.stack.last().is_some_and(|open| open.as_slice() == tag_name(buf, at + 2)) {
                                self.stack.pop();
                            }
                        }
                    }
                    *pos = end + 1;
                }
                b'!' | b'?' => match self.skip_markup(buf, at)? {
                    Some(end) => *pos = end,
                    None => {
                        *pos = at;
                        return need_more("unterminated markup", at);
                    }
                },
                _ => {
                    let Some(tag_end) = find_tag_end(buf, at + 1) else {
                        *pos = at;
                        return need_more("unterminated start tag", at);
                    };
                    let name_end = buf[at + 1..tag_end]
                        .iter()
                        .position(|b| is_whitespace(*b) || *b == b'/' || *b == b'>')
                        .map_or(tag_end, |n| at + 1 + n);
                    let name = &buf[at + 1..name_end];
                    let self_closing = buf[tag_end - 1] == b'/';
                    if self.is_record(name) {
                        if self.starts_only {
                            *pos = at;
                            return Ok(Split::Record { start: at, end: at });
                        }
                        if self_closing {
                            *pos = tag_end + 1;
                            return Ok(Split::Record { start: at, end: tag_end + 1 });
                        }
                        return match self.find_record_end(buf, at, tag_end)? {
                            Some(end) => {
                                *pos = end;
                                Ok(Split::Record { start: at, end })
                            }
                            None => {
                                *pos = at;
                                need_more("unexpected end of input inside a record", at)
                            }
                        };
                    }
                    if !self_closing {
                        match &self.selector {
                            RecordSelector::Tag(_) => self.depth += 1,
                            RecordSelector::Path(_) => self.stack.push(name.to_vec()),
                        }
                    }
                    *pos = tag_end + 1;
                }
            }
        }
    }

    fn finish(&self, at: usize) -> XmlResult<Split> {
        if self.fragment {
            return Ok(Split::End);
        }
        if self.depth > 0 || !self.stack.is_empty() {
            return Err(XmlError::new(at, "unexpected end of input: the document element is not closed"));
        }
        Ok(Split::End)
    }

    fn is_record(&self, name: &[u8]) -> bool {
        if self.strict_siblings {
            // Every element between records is a sibling of them
            return true;
        }
        match &self.selector {
            RecordSelector::Tag(tag) => names_match(tag, name, self.ignore_namespaces),
            RecordSelector::Path(steps) => path_matches(steps, &self.stack, name, self.ignore_namespaces),
        }
    }

    /// Skips `<!...>` or `<?...?>` at `at`; returns the position after it, or `None` when the buffer ends first.
    fn skip_markup(&mut self, buf: &[u8], at: usize) -> XmlResult<Option<usize>> {
        let rest = &buf[at..];
        if rest[1] == b'?' {
            return Ok(memmem::find(&rest[2..], b"?>").map(|n| at + 2 + n + 2));
        }
        if rest.starts_with(b"<!--") {
            return Ok(memmem::find(&rest[4..], b"-->").map(|n| at + 4 + n + 3));
        }
        if rest.starts_with(b"<![CDATA[") {
            return Ok(memmem::find(&rest[9..], b"]]>").map(|n| at + 9 + n + 3));
        }
        if rest.len() < 9 {
            return Ok(None);
        }
        if rest[2..9].eq_ignore_ascii_case(b"DOCTYPE") {
            let Some(end) = find_doctype_end(buf, at + 9) else { return Ok(None) };
            self.entities = EntityMap::from_doctype(&buf[at + 9..end]);
            return Ok(Some(end + 1));
        }
        Err(XmlError::new(at, "unrecognised markup after '<!'"))
    }

    /// Finds the end of the record whose start tag spans `start..=tag_end`.
    fn find_record_end(&self, buf: &[u8], start: usize, tag_end: usize) -> XmlResult<Option<usize>> {
        record_end(buf, start, tag_end)
    }

    /// [`RecordSplitter::find_record_end`] one byte at a time, to check the block-wise scan against.
    #[doc(hidden)]
    pub fn find_record_end_reference(&self, buf: &[u8], from: usize, name: &[u8]) -> XmlResult<(Option<usize>, bool)> {
        let mut named = false;
        let mut depth = 1usize;
        let mut pos = from;
        while let Some(at) = find_byte(buf, pos, b'<') {
            let Some(&next) = buf.get(at + 1) else { return Ok((None, named)) };
            match next {
                b'/' => {
                    let Some(end) = find_byte(buf, at, b'>') else { return Ok((None, named)) };
                    depth -= 1;
                    pos = end + 1;
                    if depth == 0 {
                        return Ok((Some(pos), named));
                    }
                    if !name.is_empty() && buf.get(at + 2..at + 2 + name.len()) == Some(name) {
                        named = true;
                    }
                }
                b'!' => {
                    let rest = &buf[at..];
                    let end = if rest.starts_with(b"<!--") {
                        memmem::find(&rest[4..], b"-->").map(|n| at + 4 + n + 3)
                    } else if rest.starts_with(b"<![CDATA[") {
                        memmem::find(&rest[9..], b"]]>").map(|n| at + 9 + n + 3)
                    } else if rest.len() < 9 && (b"<![CDATA[".starts_with(rest) || b"<!--".starts_with(rest)) {
                        None
                    } else {
                        return Err(XmlError::new(at, "unexpected markup inside an element"));
                    };
                    let Some(end) = end else { return Ok((None, named)) };
                    pos = end;
                }
                b'?' => {
                    let Some(end) = memmem::find(&buf[at + 2..], b"?>").map(|n| at + 2 + n + 2) else {
                        return Ok((None, named));
                    };
                    pos = end;
                }
                _ => {
                    let Some(end) = find_tag_end(buf, at + 1) else { return Ok((None, named)) };
                    if buf[end - 1] != b'/' {
                        depth += 1;
                    }
                    pos = end + 1;
                }
            }
        }
        Ok((None, named))
    }
}

/// The end of the element whose start tag spans `start..=tag_end`, as [`recover_end`] finds it.
fn record_end(buf: &[u8], start: usize, tag_end: usize) -> XmlResult<Option<usize>> {
    let name = tag_name(buf, start + 1);
    if name.is_empty() {
        return Err(XmlError::new(start, "a start tag without a name"));
    }
    let (end, named) = crate::structural::find_named_element_end(buf, tag_end + 1, name);
    let end = match end {
        ElementEnd::Found { end, .. } => Some(end),
        ElementEnd::Truncated => None,
        ElementEnd::Markup(at) => return Err(XmlError::new(at, "unexpected markup inside an element")),
    };
    Ok(recover_end(buf, name, tag_end, end, named))
}

/// The end of the element whose start tag begins at `start`, or `None` when `buf` ends first.
pub fn element_end(buf: &[u8], start: usize) -> XmlResult<Option<usize>> {
    let Some(tag_end) = find_tag_end(buf, start + 1) else { return Ok(None) };
    if buf[tag_end - 1] == b'/' {
        return Ok(Some(tag_end + 1));
    }
    record_end(buf, start, tag_end)
}

/// The name of the tag whose `<` (or `</`) ends just before `from`.
fn tag_name(buf: &[u8], from: usize) -> &[u8] {
    let rest = &buf[from.min(buf.len())..];
    let len = rest.iter().position(|b| is_whitespace(*b) || *b == b'/' || *b == b'>').unwrap_or(rest.len());
    &rest[..len]
}

/// The end of an element named `name` whose start tag ends at `tag_end`, given where its nesting ends: `end`, or
/// `None` when it does not by the end of `buf`; `named` says whether an end tag before that starts with `</name`. A tag inside that is not closed would take the elements after
/// it along, so the element ends at the first end tag of its name that the nesting of its name alone closes, if that
/// comes first, as Spark finds records. A well-formed element ends there anyway. Either end is found from the bytes up
/// to it, so the result does not depend on how much of the input `buf` holds.
fn recover_end(buf: &[u8], name: &[u8], tag_end: usize, end: Option<usize>, named: bool) -> Option<usize> {
    match end {
        // Without an end tag of the name before the last, that end is the first
        Some(end) if !named => Some(end),
        Some(end) => Some(end_by_name(buf, name, tag_end, end).unwrap_or(end)),
        None => end_by_name(buf, name, tag_end, buf.len()),
    }
}

/// The position after the first end tag named `name` in `buf[..end]` that the nesting of elements of that name alone
/// closes, counted from `tag_end`, the `>` of a start tag of that name.
fn end_by_name(buf: &[u8], name: &[u8], tag_end: usize, end: usize) -> Option<usize> {
    let mut depth = 1usize;
    let mut pos = tag_end + 1;
    while let Some(at) = find_byte(&buf[..end], pos, b'<') {
        let rest = &buf[at..end];
        let skip = |open: &[u8], close: &[u8]| {
            rest.starts_with(open)
                .then(|| memmem::find(&rest[open.len()..], close).map(|n| at + open.len() + n + close.len()))
        };
        if let Some(markup_end) =
            skip(b"<!--", b"-->").or_else(|| skip(b"<![CDATA[", b"]]>")).or_else(|| skip(b"<?", b"?>"))
        {
            pos = markup_end?;
            continue;
        }
        let gt = find_tag_end(&buf[..end], at + 1)?;
        if rest.get(1) == Some(&b'/') {
            if tag_name(buf, at + 2) == name {
                depth -= 1;
                if depth == 0 {
                    return Some(gt + 1);
                }
            }
        } else if tag_name(buf, at + 1) == name && buf[gt - 1] != b'/' {
            depth += 1;
        }
        pos = gt + 1;
    }
    None
}

/// [`element_end`] one byte at a time, to check the block-wise scan against.
#[doc(hidden)]
pub fn element_end_reference(buf: &[u8], start: usize) -> XmlResult<Option<usize>> {
    let Some(tag_end) = find_tag_end(buf, start + 1) else { return Ok(None) };
    if buf[tag_end - 1] == b'/' {
        return Ok(Some(tag_end + 1));
    }
    let splitter = RecordSplitter::new(RecordSelector::root_children(), false);
    let name = tag_name(buf, start + 1);
    if name.is_empty() {
        return Err(XmlError::new(start, "a start tag without a name"));
    }
    let (end, named) = splitter.find_record_end_reference(buf, tag_end + 1, name)?;
    Ok(recover_end(buf, name, tag_end, end, named))
}

/// The first position at or after `from` where a start tag named `tag` begins, judged by the bytes alone.
pub fn find_start_tag(buf: &[u8], from: usize, tag: &[u8]) -> Option<usize> {
    let mut needle = Vec::with_capacity(tag.len() + 1);
    needle.push(b'<');
    needle.extend_from_slice(tag);
    let finder = memmem::Finder::new(&needle);
    let mut pos = from;
    while let Some(found) = finder.find(&buf[pos.min(buf.len())..]) {
        let at = pos + found;
        match buf.get(at + needle.len()) {
            Some(b) if is_whitespace(*b) || *b == b'>' || *b == b'/' => return Some(at),
            // Past the end: a candidate the caller has to read more for
            None => return Some(at),
            _ => pos = at + 1,
        }
    }
    None
}

/// Like [`find_start_tag`], but skips candidates inside a comment, CDATA section or processing instruction that
/// opens in `buf` before them.
pub fn find_start_tag_outside_markup(buf: &[u8], tag: &[u8]) -> Option<usize> {
    let mut pos = 0;
    loop {
        let at = find_start_tag(buf, pos, tag)?;
        // The last opening of markup before the candidate, and whether it was closed before the candidate
        let prefix = &buf[..at];
        let mut skip_to = None;
        for (open, close) in [(&b"<!--"[..], &b"-->"[..]), (b"<![CDATA[", b"]]>"), (b"<?", b"?>")] {
            if let Some(opened) = memmem::rfind(prefix, open) {
                let closed =
                    memmem::find(&buf[opened + open.len()..], close).map(|n| opened + open.len() + n + close.len());
                match closed {
                    Some(end) if end <= at => {}
                    Some(end) => skip_to = Some(skip_to.map_or(end, |s: usize| s.max(end))),
                    None => return None,
                }
            }
        }
        match skip_to {
            Some(end) => pos = end,
            None => return Some(at),
        }
    }
}

/// The number of start tags named `tag` in `buf`, judged by the bytes alone.
pub fn count_start_tags(buf: &[u8], tag: &[u8]) -> usize {
    let mut count = 0;
    let mut pos = 0;
    while let Some(at) = find_start_tag(buf, pos, tag) {
        count += 1;
        pos = at + 1;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nameless_start_tag_is_malformed() {
        // Its end would otherwise depend on how much of the input is buffered
        assert!(element_end(b"<>a</\nt></b>", 0).is_err());
        assert!(element_end_reference(b"<>a</\nt></b>", 0).is_err());
    }

    fn split_all(input: &[u8], selector: RecordSelector) -> Vec<String> {
        let mut splitter = RecordSplitter::new(selector, false);
        let mut pos = 0;
        let mut out = Vec::new();
        loop {
            match splitter.next_record(input, &mut pos, true).unwrap() {
                Split::Record { start, end } => out.push(String::from_utf8(input[start..end].to_vec()).unwrap()),
                Split::End => return out,
                Split::NeedMore => unreachable!(),
            }
        }
    }

    #[test]
    fn tags_and_paths() {
        let doc = br#"<?xml version="1.0"?><!-- <row> --><rows a="<row>"><row id="1"><row/>x</row><![CDATA[<row>]]><g><row>2</row></g></rows>"#;
        assert_eq!(
            split_all(doc, RecordSelector::parse("row").unwrap()),
            vec![r#"<row id="1"><row/>x</row>"#, "<row>2</row>"]
        );
        assert_eq!(
            split_all(doc, RecordSelector::root_children()),
            vec![r#"<row id="1"><row/>x</row>"#, "<g><row>2</row></g>"]
        );
        assert_eq!(split_all(doc, RecordSelector::parse("/rows/g/row").unwrap()), vec!["<row>2</row>"]);
        assert_eq!(split_all(doc, RecordSelector::parse("//g/row").unwrap()), vec!["<row>2</row>"]);
        assert_eq!(split_all(doc, RecordSelector::parse("//row").unwrap()).len(), 2);
        // The end tag a record that is not well-formed leaves behind does not close the root
        let broken = b"<rows><row>1</row><row><b></c></b></row><row>3</row></rows>";
        assert_eq!(
            split_all(broken, RecordSelector::root_children()),
            vec!["<row>1</row>", "<row><b></c></b>", "<row>3</row>"]
        );
    }

    #[test]
    fn incremental() {
        let doc = b"<r><a>1</a><a><!-- </a> -->2</a><a x='>'>3</a></r>";
        let expected = split_all(doc, RecordSelector::parse("a").unwrap());
        // Feed the document in every possible pair of pieces
        for cut in 1..doc.len() {
            let mut splitter = RecordSplitter::new(RecordSelector::parse("a").unwrap(), false);
            let mut buffer = doc[..cut].to_vec();
            let mut fed = cut;
            let mut pos = 0;
            let mut out = Vec::new();
            loop {
                let eof = fed == doc.len();
                match splitter.next_record(&buffer, &mut pos, eof).unwrap() {
                    Split::Record { start, end } => out.push(String::from_utf8(buffer[start..end].to_vec()).unwrap()),
                    Split::End => break,
                    Split::NeedMore => {
                        buffer.drain(..pos);
                        pos = 0;
                        buffer.extend_from_slice(&doc[fed..]);
                        fed = doc.len();
                    }
                }
            }
            assert_eq!(out, expected, "cut at {cut}");
        }
    }

    #[test]
    fn selector_parsing() {
        assert!(RecordSelector::parse("").is_err());
        assert!(RecordSelector::parse("a b").is_err());
        assert!(RecordSelector::parse("/a/").is_err());
        assert!(RecordSelector::parse("/a[1]").is_err());
        assert_eq!(
            RecordSelector::parse("a/b").unwrap(),
            RecordSelector::Path(vec![
                PathStep { name: Some(b"a".to_vec()), descendant: true },
                PathStep { name: Some(b"b".to_vec()), descendant: false }
            ])
        );
    }

    #[test]
    fn fragments() {
        let doc = b"<r><!-- <row> --><row a='1'><row/></row><x/><row>2</row></r>";
        assert_eq!(count_start_tags(doc, b"row"), 4);
        assert_eq!(find_start_tag(doc, 5, b"row"), Some(8));
        let start = find_start_tag(doc, 9, b"row").unwrap();
        assert_eq!(start, 17);
        let mut splitter = RecordSplitter::fragment(b"row".to_vec(), false, false);
        let mut pos = start;
        let mut records = Vec::new();
        while let Split::Record { start, end } = splitter.next_record(doc, &mut pos, true).unwrap() {
            records.push(String::from_utf8_lossy(&doc[start..end]).to_string());
        }
        assert_eq!(records, ["<row a='1'><row/></row>", "<row>2</row>"]);
        assert_eq!(find_start_tag_outside_markup(&doc[3..], b"row"), Some(14));
        assert_eq!(find_start_tag_outside_markup(b"<x><![CDATA[<row>]]></x><row/>", b"row"), Some(24));
        let mut strict = RecordSplitter::fragment(b"row".to_vec(), false, true);
        let mut pos = start;
        assert!(matches!(strict.next_record(doc, &mut pos, true), Ok(Split::Record { .. })));
        assert!(matches!(strict.next_record(doc, &mut pos, true), Ok(Split::Record { start: 40, end: 44 })));
    }

    #[test]
    fn truncated() {
        let mut splitter = RecordSplitter::new(RecordSelector::parse("a").unwrap(), false);
        let mut pos = 0;
        assert!(splitter.next_record(b"<r><a>1", &mut pos, true).is_err());
    }
}
