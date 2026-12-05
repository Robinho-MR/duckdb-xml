//! A compact arena DOM for XPath evaluation and re-serialization.
//!
//! All nodes live in one `Vec` in document order (preorder), so a node's subtree is the contiguous id range
//! `id..subtree_end(id)` and sorting node ids gives document order. All strings (names, text, attribute values) live
//! in one shared buffer and nodes refer to them by range, so parsing a document performs a handful of allocations
//! regardless of its size. [`Document::reparse`] reuses those allocations across documents.
use std::borrow::Cow;
use std::collections::HashSet;

use memchr::memchr;

use crate::error::{XmlError, XmlResult};
use crate::escape::{unescape_into, EntityMap};
use crate::tokenizer::{is_all_whitespace, Token, Tokenizer};

/// The namespace bound to the `xml` prefix.
pub const XML_NAMESPACE: &str = "http://www.w3.org/XML/1998/namespace";
/// The namespace of `xmlns` declarations themselves.
pub const XMLNS_NAMESPACE: &str = "http://www.w3.org/2000/xmlns/";

const NONE: u32 = u32::MAX;

/// Identifies a node of a [`Document`]; ids are in document order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

impl NodeId {
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeKind {
    Document,
    Element,
    Text,
    Comment,
    ProcessingInstruction,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParseOptions {
    /// Strip `prefix:` from element and attribute names and drop `xmlns`/`xmlns:*` attributes.
    pub ignore_namespaces: bool,
    /// Keep text nodes that are only whitespace (by default they are dropped).
    pub keep_whitespace_text: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct Span {
    start: u32,
    end: u32,
}

#[derive(Debug, Clone)]
struct Node {
    kind: NodeKind,
    parent: u32,
    first_child: u32,
    last_child: u32,
    next_sibling: u32,
    prev_sibling: u32,
    /// One past the last node of the subtree.
    end: u32,
    /// Element qualified name or processing instruction target.
    name: Span,
    /// Text, comment or processing instruction content.
    value: Span,
    attr_start: u32,
    attr_end: u32,
}

#[derive(Debug, Clone)]
struct Attr {
    name: Span,
    value: Span,
    owner: u32,
    /// An `xmlns` or `xmlns:p` declaration, which XPath does not treat as an attribute.
    namespace_decl: bool,
}

/// A parsed, well-formed XML document.
#[derive(Debug, Clone, Default)]
pub struct Document {
    nodes: Vec<Node>,
    attrs: Vec<Attr>,
    strings: String,
    ignore_namespaces: bool,
    // Scratch space reused across parses
    stack: Vec<(u32, usize, usize)>,
    raw_attr_names: Vec<(usize, usize)>,
}

fn offset_in(input: &[u8], slice: &[u8]) -> usize {
    slice.as_ptr() as usize - input.as_ptr() as usize
}

fn normalize_newlines(raw: &[u8], out: &mut Vec<u8>) {
    if memchr(b'\r', raw).is_none() {
        out.extend_from_slice(raw);
        return;
    }
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'\r' {
            out.push(b'\n');
            if raw.get(i + 1) == Some(&b'\n') {
                i += 1;
            }
        } else {
            out.push(raw[i]);
        }
        i += 1;
    }
}

/// Attribute-value normalization: literal whitespace becomes spaces, but whitespace from character references stays.
fn unescape_attribute_into(raw: &[u8], entities: Option<&EntityMap>, out: &mut Vec<u8>) -> XmlResult<()> {
    if !raw.iter().any(|b| matches!(b, b'\t' | b'\n' | b'\r')) {
        return unescape_into(raw, entities, out);
    }
    let mut normalized = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        match raw[i] {
            b'\r' if raw.get(i + 1) == Some(&b'\n') => {
                normalized.push(b' ');
                i += 1;
            }
            b'\t' | b'\n' | b'\r' => normalized.push(b' '),
            byte => normalized.push(byte),
        }
        i += 1;
    }
    unescape_into(&normalized, entities, out)
}

fn strip_prefix(name: &[u8]) -> &[u8] {
    match memchr(b':', name) {
        Some(colon) => &name[colon + 1..],
        None => name,
    }
}

fn is_namespace_decl(name: &[u8]) -> bool {
    name == b"xmlns" || name.starts_with(b"xmlns:")
}

struct Builder<'a> {
    input: &'a [u8],
    nodes: Vec<Node>,
    attrs: Vec<Attr>,
    buf: Vec<u8>,
}

impl Builder<'_> {
    fn push_bytes(&mut self, bytes: &[u8]) -> XmlResult<Span> {
        let start = self.buf.len();
        self.buf.extend_from_slice(bytes);
        self.span_from(start)
    }

    fn span_from(&self, start: usize) -> XmlResult<Span> {
        let end = self.buf.len();
        if end > u32::MAX as usize {
            return Err(XmlError::new(0, "document is too large"));
        }
        Ok(Span { start: start as u32, end: end as u32 })
    }

    fn push_node(&mut self, kind: NodeKind, parent: u32, name: Span, value: Span) -> XmlResult<u32> {
        let id = self.nodes.len();
        if id >= NONE as usize {
            return Err(XmlError::new(0, "document has too many nodes"));
        }
        let id = id as u32;
        self.nodes.push(Node {
            kind,
            parent,
            first_child: NONE,
            last_child: NONE,
            next_sibling: NONE,
            prev_sibling: NONE,
            end: id + 1,
            name,
            value,
            attr_start: 0,
            attr_end: 0,
        });
        let last = self.nodes[parent as usize].last_child;
        if last == NONE {
            self.nodes[parent as usize].first_child = id;
        } else {
            self.nodes[last as usize].next_sibling = id;
            self.nodes[id as usize].prev_sibling = last;
        }
        self.nodes[parent as usize].last_child = id;
        Ok(id)
    }
}

impl Document {
    /// Parses and checks a complete document.
    pub fn parse(input: &[u8], options: &ParseOptions) -> XmlResult<Document> {
        let mut document = Document::default();
        document.reparse(input, options)?;
        Ok(document)
    }

    /// Parses `input` into this document, reusing its allocations. On error the document is left empty (without
    /// even a document node), and must not be queried.
    pub fn reparse(&mut self, input: &[u8], options: &ParseOptions) -> XmlResult<()> {
        if let Err(error) = std::str::from_utf8(input) {
            self.clear();
            return Err(XmlError::new(error.valid_up_to(), "document is not valid UTF-8"));
        }
        let mut builder = Builder {
            input,
            nodes: std::mem::take(&mut self.nodes),
            attrs: std::mem::take(&mut self.attrs),
            buf: std::mem::take(&mut self.strings).into_bytes(),
        };
        builder.nodes.clear();
        builder.attrs.clear();
        builder.buf.clear();
        let result = self.build(&mut builder, options);
        let Builder { nodes, attrs, buf, .. } = builder;
        self.nodes = nodes;
        self.attrs = attrs;
        match result.and_then(|()| String::from_utf8(buf).map_err(|_| XmlError::new(0, "document is not valid UTF-8")))
        {
            Ok(strings) => {
                self.strings = strings;
                self.ignore_namespaces = options.ignore_namespaces;
                Ok(())
            }
            Err(error) => {
                self.clear();
                Err(error)
            }
        }
    }

    fn clear(&mut self) {
        self.nodes.clear();
        self.attrs.clear();
        self.strings.clear();
    }

    fn build(&mut self, b: &mut Builder<'_>, options: &ParseOptions) -> XmlResult<()> {
        let input = b.input;
        let ignore_ns = options.ignore_namespaces;
        b.nodes.push(Node {
            kind: NodeKind::Document,
            parent: NONE,
            first_child: NONE,
            last_child: NONE,
            next_sibling: NONE,
            prev_sibling: NONE,
            end: 1,
            name: Span::default(),
            value: Span::default(),
            attr_start: 0,
            attr_end: 0,
        });
        let stack = &mut self.stack;
        stack.clear();
        let raw_names = &mut self.raw_attr_names;
        let mut entities: Option<EntityMap> = None;
        let mut seen_doctype = false;
        let mut seen_root = false;
        // Start of the text being accumulated in the buffer, merging adjacent text and CDATA
        let mut pending_text: Option<usize> = None;
        let mut tokenizer = Tokenizer::new(input);
        loop {
            let offset = tokenizer.position();
            let Some(token) = tokenizer.next_token()? else { break };
            match token {
                Token::Text(raw) => {
                    if stack.is_empty() {
                        if !is_all_whitespace(raw) {
                            return Err(XmlError::new(offset, "text outside the root element"));
                        }
                        continue;
                    }
                    pending_text.get_or_insert(b.buf.len());
                    unescape_into(raw, entities.as_ref(), &mut b.buf)
                        .map_err(|e| XmlError::new(offset + e.offset, e.message))?;
                    continue;
                }
                Token::CData(raw) => {
                    if stack.is_empty() {
                        return Err(XmlError::new(offset, "CDATA section outside the root element"));
                    }
                    pending_text.get_or_insert(b.buf.len());
                    normalize_newlines(raw, &mut b.buf);
                    continue;
                }
                _ => {}
            }
            let parent = stack.last().map_or(0, |frame| frame.0);
            if let Some(start) = pending_text.take() {
                if !options.keep_whitespace_text && is_all_whitespace(&b.buf[start..]) {
                    b.buf.truncate(start);
                } else {
                    let value = b.span_from(start)?;
                    b.push_node(NodeKind::Text, parent, Span::default(), value)?;
                }
            }
            match token {
                Token::StartTag { name, attributes, self_closing } => {
                    if stack.is_empty() {
                        if seen_root {
                            return Err(XmlError::new(offset, "more than one root element"));
                        }
                        seen_root = true;
                    }
                    let stored_name = if ignore_ns { strip_prefix(name) } else { name };
                    if stored_name.is_empty() {
                        return Err(XmlError::new(offset, "invalid element name"));
                    }
                    let name_span = b.push_bytes(stored_name)?;
                    let id = b.push_node(NodeKind::Element, parent, name_span, Span::default())?;
                    let attr_start = b.attrs.len();
                    raw_names.clear();
                    // Past a few attributes, the names seen are looked up in sets rather than scanned
                    let mut raw_set: Option<HashSet<&[u8]>> = None;
                    let mut stored_set: Option<HashSet<&[u8]>> = None;
                    for attribute in attributes.iter() {
                        let attribute = attribute?;
                        let raw_name = attribute.name;
                        let raw_start = offset_in(input, raw_name);
                        let duplicate = match &mut raw_set {
                            Some(set) => !set.insert(raw_name),
                            None => {
                                let duplicate = raw_names.iter().any(|&(s, e)| &input[s..e] == raw_name);
                                if !duplicate && raw_names.len() >= 32 {
                                    let mut set: HashSet<&[u8]> =
                                        raw_names.iter().map(|&(s, e)| &input[s..e]).collect();
                                    set.insert(raw_name);
                                    raw_set = Some(set);
                                }
                                duplicate
                            }
                        };
                        if duplicate {
                            return Err(XmlError::new(
                                raw_start,
                                format!("duplicate attribute '{}'", String::from_utf8_lossy(raw_name)),
                            ));
                        }
                        raw_names.push((raw_start, raw_start + raw_name.len()));
                        let namespace_decl = is_namespace_decl(raw_name);
                        if ignore_ns && namespace_decl {
                            continue;
                        }
                        let stored = if ignore_ns { strip_prefix(raw_name) } else { raw_name };
                        if stored.is_empty() {
                            return Err(XmlError::new(raw_start, "invalid attribute name"));
                        }
                        if ignore_ns {
                            // `a:x` and `x` both become `x`: keep the first
                            let repeated = match &mut stored_set {
                                Some(set) => !set.insert(stored),
                                None => {
                                    let buf = &b.buf;
                                    let names = &b.attrs[attr_start..];
                                    let repeated = names
                                        .iter()
                                        .any(|a| &buf[a.name.start as usize..a.name.end as usize] == stored);
                                    if !repeated && names.len() >= 32 {
                                        // The names before this one, as `names` holds them
                                        let earlier = &raw_names[..raw_names.len() - 1];
                                        let mut set: HashSet<&[u8]> = earlier
                                            .iter()
                                            .map(|&(s, e)| &input[s..e])
                                            .filter(|n| !is_namespace_decl(n))
                                            .map(strip_prefix)
                                            .collect();
                                        set.insert(stored);
                                        stored_set = Some(set);
                                    }
                                    repeated
                                }
                            };
                            if repeated {
                                continue;
                            }
                        }
                        let name = b.push_bytes(stored)?;
                        let value_offset = offset_in(input, attribute.value);
                        let value_start = b.buf.len();
                        unescape_attribute_into(attribute.value, entities.as_ref(), &mut b.buf)
                            .map_err(|e| XmlError::new(value_offset + e.offset, e.message))?;
                        let value = b.span_from(value_start)?;
                        b.attrs.push(Attr { name, value, owner: id, namespace_decl });
                    }
                    if b.attrs.len() > NONE as usize {
                        return Err(XmlError::new(offset, "document has too many attributes"));
                    }
                    let node = &mut b.nodes[id as usize];
                    node.attr_start = attr_start as u32;
                    node.attr_end = b.attrs.len() as u32;
                    if !self_closing {
                        let raw_start = offset_in(input, name);
                        stack.push((id, raw_start, raw_start + name.len()));
                    }
                }
                Token::EndTag { name } => {
                    let Some((id, start, end)) = stack.pop() else {
                        return Err(XmlError::new(offset, "end tag without a matching start tag"));
                    };
                    if &input[start..end] != name {
                        return Err(XmlError::new(
                            offset,
                            format!(
                                "end tag </{}> does not match start tag <{}>",
                                String::from_utf8_lossy(name),
                                String::from_utf8_lossy(&input[start..end])
                            ),
                        ));
                    }
                    let len = b.nodes.len() as u32;
                    b.nodes[id as usize].end = len;
                }
                Token::Comment(content) => {
                    let value = b.push_bytes(content)?;
                    b.push_node(NodeKind::Comment, parent, Span::default(), value)?;
                }
                Token::ProcessingInstruction { target, content } => {
                    if target.eq_ignore_ascii_case(b"xml") {
                        // The XML declaration is not a node
                        continue;
                    }
                    if target.is_empty() {
                        return Err(XmlError::new(offset, "processing instruction without a target"));
                    }
                    let name = b.push_bytes(target)?;
                    let value = b.push_bytes(content)?;
                    b.push_node(NodeKind::ProcessingInstruction, parent, name, value)?;
                }
                Token::Doctype(content) => {
                    if seen_root {
                        return Err(XmlError::new(offset, "DOCTYPE after the root element"));
                    }
                    if seen_doctype {
                        return Err(XmlError::new(offset, "more than one DOCTYPE"));
                    }
                    seen_doctype = true;
                    let map = EntityMap::from_doctype(content);
                    if !map.is_empty() {
                        entities = Some(map);
                    }
                }
                Token::Text(_) | Token::CData(_) => unreachable!(),
            }
        }
        if let Some(&(_, start, end)) = stack.last() {
            return Err(XmlError::new(
                start.saturating_sub(1),
                format!("unclosed element <{}>", String::from_utf8_lossy(&input[start..end])),
            ));
        }
        if !seen_root {
            return Err(XmlError::new(input.len(), "document has no root element"));
        }
        b.nodes[0].end = b.nodes.len() as u32;
        Ok(())
    }

    #[inline]
    fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.index()]
    }

    #[inline]
    fn str(&self, span: Span) -> &str {
        &self.strings[span.start as usize..span.end as usize]
    }

    #[inline]
    fn link(value: u32) -> Option<NodeId> {
        (value != NONE).then_some(NodeId(value))
    }

    /// Whether the document was parsed with `ignore_namespaces`.
    pub fn ignores_namespaces(&self) -> bool {
        self.ignore_namespaces
    }

    /// Number of nodes, including the document node.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of attributes (including namespace declarations) in the document.
    pub fn attribute_count(&self) -> usize {
        self.attrs.len()
    }

    /// The document node.
    #[inline]
    pub fn root(&self) -> NodeId {
        NodeId(0)
    }

    /// The single root element.
    pub fn document_element(&self) -> NodeId {
        self.children(self.root())
            .find(|&id| self.kind(id) == NodeKind::Element)
            .expect("a parsed document has a root element")
    }

    #[inline]
    pub fn kind(&self, id: NodeId) -> NodeKind {
        self.node(id).kind
    }

    /// The qualified name of an element, the target of a processing instruction, or `""`.
    #[inline]
    pub fn name(&self, id: NodeId) -> &str {
        self.str(self.node(id).name)
    }

    /// The name without its prefix.
    pub fn local_name(&self, id: NodeId) -> &str {
        local_part(self.name(id))
    }

    /// The prefix of an element name, if it has one.
    pub fn prefix(&self, id: NodeId) -> Option<&str> {
        prefix_part(self.name(id))
    }

    #[inline]
    pub fn parent(&self, id: NodeId) -> Option<NodeId> {
        Self::link(self.node(id).parent)
    }

    #[inline]
    pub fn first_child(&self, id: NodeId) -> Option<NodeId> {
        Self::link(self.node(id).first_child)
    }

    #[inline]
    pub fn last_child(&self, id: NodeId) -> Option<NodeId> {
        Self::link(self.node(id).last_child)
    }

    #[inline]
    pub fn next_sibling(&self, id: NodeId) -> Option<NodeId> {
        Self::link(self.node(id).next_sibling)
    }

    #[inline]
    pub fn previous_sibling(&self, id: NodeId) -> Option<NodeId> {
        Self::link(self.node(id).prev_sibling)
    }

    /// One past the last node id of the subtree rooted at `id`: the descendants are `id + 1..subtree_end(id)`.
    #[inline]
    pub fn subtree_end(&self, id: NodeId) -> u32 {
        self.node(id).end
    }

    pub fn children(&self, id: NodeId) -> Children<'_> {
        Children { document: self, next: self.node(id).first_child }
    }

    /// The attributes of an element as `(name, value)`, excluding namespace declarations.
    pub fn attributes(&self, id: NodeId) -> impl Iterator<Item = (&str, &str)> + '_ {
        self.attribute_indices(id).map(move |index| (self.attribute_name(index), self.attribute_value(index)))
    }

    /// Indices (into the document's attribute arena) of the attributes of an element, excluding namespace
    /// declarations. Indices increase in document order.
    pub fn attribute_indices(&self, id: NodeId) -> impl Iterator<Item = u32> + '_ {
        let node = self.node(id);
        (node.attr_start..node.attr_end).filter(move |&index| !self.attrs[index as usize].namespace_decl)
    }

    /// The namespace declarations of an element as `(prefix, uri)`, where the default namespace has prefix `""`.
    pub fn namespace_declarations(&self, id: NodeId) -> impl Iterator<Item = (&str, &str)> + '_ {
        let node = self.node(id);
        self.attrs[node.attr_start as usize..node.attr_end as usize].iter().filter(|a| a.namespace_decl).map(|a| {
            let name = self.str(a.name);
            (name.strip_prefix("xmlns:").unwrap_or(""), self.str(a.value))
        })
    }

    /// The value of the attribute with the given (qualified, as stored) name.
    pub fn attribute(&self, id: NodeId, name: &str) -> Option<&str> {
        self.attributes(id).find(|(n, _)| *n == name).map(|(_, v)| v)
    }

    #[inline]
    pub fn attribute_name(&self, index: u32) -> &str {
        self.str(self.attrs[index as usize].name)
    }

    #[inline]
    pub fn attribute_value(&self, index: u32) -> &str {
        self.str(self.attrs[index as usize].value)
    }

    #[inline]
    pub fn attribute_owner(&self, index: u32) -> NodeId {
        NodeId(self.attrs[index as usize].owner)
    }

    /// The content of a text, comment or processing instruction node; `""` for elements and the document.
    #[inline]
    pub fn text(&self, id: NodeId) -> &str {
        self.str(self.node(id).value)
    }

    /// The XPath string-value: the concatenated descendant text for elements and the document, the content
    /// otherwise. Borrows when there is at most one text node.
    pub fn string_value(&self, id: NodeId) -> Cow<'_, str> {
        let node = self.node(id);
        match node.kind {
            NodeKind::Element | NodeKind::Document => {
                let mut texts = (id.0 + 1..node.end).filter(|&i| self.nodes[i as usize].kind == NodeKind::Text);
                let Some(first) = texts.next() else { return Cow::Borrowed("") };
                let Some(second) = texts.next() else { return Cow::Borrowed(self.text(NodeId(first))) };
                let mut out = String::new();
                out.push_str(self.text(NodeId(first)));
                out.push_str(self.text(NodeId(second)));
                for i in texts {
                    out.push_str(self.text(NodeId(i)));
                }
                Cow::Owned(out)
            }
            _ => Cow::Borrowed(self.str(node.value)),
        }
    }

    /// Appends the XPath string-value of a node to `out`.
    pub fn append_string_value(&self, id: NodeId, out: &mut String) {
        let node = self.node(id);
        match node.kind {
            NodeKind::Element | NodeKind::Document => {
                for i in id.0 + 1..node.end {
                    let n = &self.nodes[i as usize];
                    if n.kind == NodeKind::Text {
                        out.push_str(self.str(n.value));
                    }
                }
            }
            _ => out.push_str(self.str(node.value)),
        }
    }

    /// Resolves a prefix (`""` for the default namespace) in the scope of an element. Always `None` when the
    /// document was parsed with `ignore_namespaces`.
    pub fn lookup_namespace(&self, id: NodeId, prefix: &str) -> Option<&str> {
        if self.ignore_namespaces {
            return None;
        }
        match prefix {
            "xml" => return Some(XML_NAMESPACE),
            "xmlns" => return Some(XMLNS_NAMESPACE),
            _ => {}
        }
        let mut current = Some(id);
        while let Some(element) = current {
            let node = self.node(element);
            if node.kind == NodeKind::Element {
                for attr in &self.attrs[node.attr_start as usize..node.attr_end as usize] {
                    if !attr.namespace_decl {
                        continue;
                    }
                    let name = self.str(attr.name);
                    let declared = name.strip_prefix("xmlns:").unwrap_or("");
                    if declared == prefix && (name.len() == 5) == prefix.is_empty() {
                        let uri = self.str(attr.value);
                        return (!uri.is_empty()).then_some(uri);
                    }
                }
            }
            current = self.parent(element);
        }
        None
    }

    /// The namespace URI of an element (`None` when it is in no namespace or for other kinds of nodes).
    pub fn namespace_uri(&self, id: NodeId) -> Option<&str> {
        if self.kind(id) != NodeKind::Element {
            return None;
        }
        self.lookup_namespace(id, self.prefix(id).unwrap_or(""))
    }

    /// The namespace URI of an attribute: unprefixed attributes are in no namespace.
    pub fn attribute_namespace_uri(&self, index: u32) -> Option<&str> {
        let attr = &self.attrs[index as usize];
        let prefix = prefix_part(self.str(attr.name))?;
        self.lookup_namespace(NodeId(attr.owner), prefix)
    }

    /// Serializes a node: elements with their tags, text escaped, the document as its children.
    pub fn outer_xml(&self, id: NodeId, out: &mut String) {
        let node = self.node(id);
        match node.kind {
            NodeKind::Document => self.serialize_range(id.0 + 1, node.end, out),
            NodeKind::Element => {
                // The namespace declarations it inherits, so that it means the same on its own
                let inherited = self.inherited_namespaces(id);
                self.serialize_range_with(id.0, node.end, &inherited, out)
            }
            _ => self.serialize_leaf(node, out),
        }
    }

    /// The `xmlns` attributes of the ancestors of an element that it does not redeclare, the nearest first.
    fn inherited_namespaces(&self, id: NodeId) -> String {
        let mut seen: Vec<&str> = self.namespace_declarations(id).map(|(prefix, _)| prefix).collect();
        let mut out = String::new();
        let mut ancestor = self.parent(id);
        while let Some(element) = ancestor.filter(|&a| self.kind(a) == NodeKind::Element) {
            for (prefix, uri) in self.namespace_declarations(element) {
                if !seen.contains(&prefix) {
                    seen.push(prefix);
                    out.push_str(if prefix.is_empty() { " xmlns" } else { " xmlns:" });
                    out.push_str(prefix);
                    out.push_str("=\"");
                    escape_into(uri, &mut out, true);
                    out.push('"');
                }
            }
            ancestor = self.parent(element);
        }
        out
    }

    /// Serializes the children of an element or the document. For a text node this is its escaped text; comments
    /// and processing instructions have no inner XML.
    pub fn inner_xml(&self, id: NodeId, out: &mut String) {
        let node = self.node(id);
        match node.kind {
            NodeKind::Document | NodeKind::Element => self.serialize_range(id.0 + 1, node.end, out),
            NodeKind::Text => escape_into(self.str(node.value), out, false),
            NodeKind::Comment | NodeKind::ProcessingInstruction => {}
        }
    }

    /// Serializes the value of an attribute as it would appear in a document (without the quotes).
    pub fn attribute_xml(&self, index: u32, out: &mut String) {
        escape_into(self.attribute_value(index), out, true);
    }

    fn serialize_leaf(&self, node: &Node, out: &mut String) {
        match node.kind {
            NodeKind::Text => escape_into(self.str(node.value), out, false),
            NodeKind::Comment => {
                out.push_str("<!--");
                out.push_str(self.str(node.value));
                out.push_str("-->");
            }
            NodeKind::ProcessingInstruction => {
                out.push_str("<?");
                out.push_str(self.str(node.name));
                let content = self.str(node.value);
                if !content.is_empty() {
                    out.push(' ');
                    out.push_str(content);
                }
                out.push_str("?>");
            }
            NodeKind::Element | NodeKind::Document => unreachable!(),
        }
    }

    /// Serializes the nodes `start..end`, which must be a sequence of complete sibling subtrees.
    fn serialize_range(&self, start: u32, end: u32, out: &mut String) {
        self.serialize_range_with(start, end, "", out)
    }

    /// [`Self::serialize_range`], with `extra` attributes on the first element.
    fn serialize_range_with(&self, start: u32, end: u32, extra: &str, out: &mut String) {
        let mut open: Vec<u32> = Vec::new();
        for i in start..end {
            while let Some(&top) = open.last() {
                if self.nodes[top as usize].end > i {
                    break;
                }
                self.close_tag(top, out);
                open.pop();
            }
            let node = &self.nodes[i as usize];
            if node.kind != NodeKind::Element {
                self.serialize_leaf(node, out);
                continue;
            }
            out.push('<');
            out.push_str(self.str(node.name));
            for attr in &self.attrs[node.attr_start as usize..node.attr_end as usize] {
                out.push(' ');
                out.push_str(self.str(attr.name));
                out.push_str("=\"");
                escape_into(self.str(attr.value), out, true);
                out.push('"');
            }
            if i == start {
                out.push_str(extra);
            }
            if node.end == i + 1 {
                out.push_str("/>");
            } else {
                out.push('>');
                open.push(i);
            }
        }
        while let Some(top) = open.pop() {
            self.close_tag(top, out);
        }
    }

    fn close_tag(&self, id: u32, out: &mut String) {
        out.push_str("</");
        out.push_str(self.str(self.nodes[id as usize].name));
        out.push('>');
    }
}

/// The part of a qualified name after the colon.
#[inline]
pub fn local_part(name: &str) -> &str {
    match memchr(b':', name.as_bytes()) {
        Some(colon) => &name[colon + 1..],
        None => name,
    }
}

/// The part of a qualified name before the colon, if any.
#[inline]
pub fn prefix_part(name: &str) -> Option<&str> {
    memchr(b':', name.as_bytes()).map(|colon| &name[..colon])
}

/// Escapes text (`attribute == false`) or a double-quoted attribute value for serialization.
pub(crate) fn escape_into(text: &str, out: &mut String, attribute: bool) {
    let bytes = text.as_bytes();
    let mut last = 0;
    for (i, &byte) in bytes.iter().enumerate() {
        let replacement = match byte {
            b'&' => "&amp;",
            b'<' => "&lt;",
            b'>' => "&gt;",
            b'\r' => "&#13;",
            b'"' if attribute => "&quot;",
            b'\n' if attribute => "&#10;",
            b'\t' if attribute => "&#9;",
            _ => continue,
        };
        out.push_str(&text[last..i]);
        out.push_str(replacement);
        last = i + 1;
    }
    out.push_str(&text[last..]);
}

/// Iterates over the children of a node.
#[derive(Debug, Clone)]
pub struct Children<'a> {
    document: &'a Document,
    next: u32,
}

impl Iterator for Children<'_> {
    type Item = NodeId;

    #[inline]
    fn next(&mut self) -> Option<NodeId> {
        if self.next == NONE {
            return None;
        }
        let id = NodeId(self.next);
        self.next = self.document.nodes[id.index()].next_sibling;
        Some(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(input: &str) -> Document {
        Document::parse(input.as_bytes(), &ParseOptions::default()).unwrap()
    }

    fn parse_err(input: &str) -> XmlError {
        Document::parse(input.as_bytes(), &ParseOptions::default()).unwrap_err()
    }

    fn outer(doc: &Document, id: NodeId) -> String {
        let mut out = String::new();
        doc.outer_xml(id, &mut out);
        out
    }

    fn inner(doc: &Document, id: NodeId) -> String {
        let mut out = String::new();
        doc.inner_xml(id, &mut out);
        out
    }

    #[test]
    fn structure() {
        let doc = parse("<?xml version='1.0'?><!--c--><a x='1' y=\"2\"><b>t</b><c/>tail<?pi data?></a><?after?>");
        let root = doc.root();
        assert_eq!(doc.kind(root), NodeKind::Document);
        let kinds: Vec<_> = doc.children(root).map(|id| doc.kind(id)).collect();
        assert_eq!(kinds, [NodeKind::Comment, NodeKind::Element, NodeKind::ProcessingInstruction]);
        let a = doc.document_element();
        assert_eq!(doc.name(a), "a");
        assert_eq!(doc.parent(a), Some(root));
        assert_eq!(doc.parent(root), None);
        assert_eq!(doc.attributes(a).collect::<Vec<_>>(), [("x", "1"), ("y", "2")]);
        assert_eq!(doc.attribute(a, "y"), Some("2"));
        let children: Vec<_> = doc.children(a).collect();
        assert_eq!(children.len(), 4);
        assert_eq!(doc.name(children[0]), "b");
        assert_eq!(doc.text(children[2]), "tail");
        assert_eq!(doc.kind(children[3]), NodeKind::ProcessingInstruction);
        assert_eq!(doc.name(children[3]), "pi");
        assert_eq!(doc.text(children[3]), "data");
        assert_eq!(doc.string_value(a), "ttail");
        assert_eq!(doc.string_value(root), "ttail");
        assert_eq!(doc.next_sibling(children[0]), Some(children[1]));
        assert_eq!(doc.previous_sibling(children[1]), Some(children[0]));
        assert_eq!(doc.last_child(a), Some(children[3]));
        // Preorder: ids increase, the subtree is a contiguous range
        assert_eq!(doc.subtree_end(a), children[3].0 + 1);
        assert_eq!(doc.subtree_end(root) as usize, doc.node_count());
        for window in children.windows(2) {
            assert!(window[0] < window[1]);
        }
    }

    #[test]
    fn many_attributes() {
        let names: Vec<String> = (0..40).map(|i| format!("a{i}='{i}'")).collect();
        let attrs = names.join(" ");
        assert!(Document::parse(format!("<r {attrs} a39='x'/>").as_bytes(), &ParseOptions::default()).is_err());
        assert!(Document::parse(format!("<r {attrs} a40='x'/>").as_bytes(), &ParseOptions::default()).is_ok());
        // Without namespaces, `x:a5` repeats `a5` and is dropped, `x:b` is kept once
        let options = ParseOptions { ignore_namespaces: true, ..Default::default() };
        let input = format!("<r {attrs} xmlns:x='u' x:a5='y' x:b='1' y:b='2' xmlns:y='v'/>");
        let doc = Document::parse(input.as_bytes(), &options).unwrap();
        let r = doc.document_element();
        let kept: Vec<_> = doc.attributes(r).collect();
        assert_eq!(kept.len(), 41);
        assert_eq!(kept[5], ("a5", "5"));
        assert_eq!(kept[40], ("b", "1"));
    }

    #[test]
    fn whitespace_text() {
        let input = "<a>\n  <b> x </b>\n  <c>  </c>\n</a>";
        let doc = parse(input);
        let a = doc.document_element();
        assert_eq!(doc.children(a).count(), 2);
        let c = doc.children(a).nth(1).unwrap();
        assert_eq!(doc.children(c).count(), 0);
        let b = doc.first_child(a).unwrap();
        assert_eq!(doc.string_value(b), " x ");
        let options = ParseOptions { keep_whitespace_text: true, ..Default::default() };
        let doc = Document::parse(input.as_bytes(), &options).unwrap();
        assert_eq!(doc.children(doc.document_element()).count(), 5);
        assert_eq!(outer(&doc, doc.root()), input);
    }

    #[test]
    fn text_merging_and_entities() {
        let doc =
            parse("<!DOCTYPE a [<!ENTITY co \"ACME &amp; Co\">]><a>x &lt; <![CDATA[<y>]]>&co;&#65;\r\nz<!--c-->w</a>");
        let a = doc.document_element();
        let children: Vec<_> = doc.children(a).collect();
        assert_eq!(children.len(), 3);
        assert_eq!(doc.text(children[0]), "x < <y>ACME & CoA\nz");
        assert_eq!(doc.kind(children[1]), NodeKind::Comment);
        assert_eq!(doc.text(children[2]), "w");
        assert!(matches!(doc.string_value(children[0]), Cow::Borrowed(_)));
        assert_eq!(doc.string_value(a), "x < <y>ACME & CoA\nzw");
        // Whitespace-only CDATA is whitespace too
        let doc = parse("<a><b/><![CDATA[ ]]> <c/></a>");
        assert_eq!(doc.children(doc.document_element()).count(), 2);
        let doc = parse("<a x='&lt;&#9;&quot;\r\n\ty'/>");
        assert_eq!(doc.attribute(doc.document_element(), "x"), Some("<\t\"  y"));
        let error = parse_err("<a>&undefined;</a>");
        assert!(error.message.contains("undefined"));
        assert_eq!(error.offset, 3);
    }

    #[test]
    fn well_formedness() {
        for bad in [
            "",
            "   ",
            "<a>",
            "<a></b>",
            "<a><b></a></b>",
            "</a>",
            "<a/><b/>",
            "<a/>text",
            "text<a/>",
            "<a x='1' x='2'/>",
            "<a/><![CDATA[x]]>",
            "<a/><!DOCTYPE a>",
            "<!DOCTYPE a><!DOCTYPE a><a/>",
            "<a x=1/>",
            "<!-- only a comment -->",
            "<a>&bad</a>",
        ] {
            assert!(Document::parse(bad.as_bytes(), &ParseOptions::default()).is_err(), "{bad:?} should fail");
        }
        let error = parse_err("<a><b></c></a>");
        assert!(error.message.contains("</c>"), "{}", error.message);
        assert_eq!(error.offset, 6);
        assert!(parse_err("<a>").message.contains("unclosed"));
        assert!(Document::parse(b"<a>\xff</a>", &ParseOptions::default()).is_err());
        // Surroundings that are allowed
        let doc = parse("\u{feff}<?xml version='1.0'?>\n<!DOCTYPE a>\n<!--x-->\n<a/>\n<!--y-->\n<?p?>\n");
        assert_eq!(doc.children(doc.root()).count(), 4);
    }

    #[test]
    fn namespaces() {
        let input =
            r#"<r xmlns="urn:d" xmlns:p="urn:p"><p:a p:x="1" y="2"><b xmlns=""/><p:c xmlns:p="urn:q"/></p:a></r>"#;
        let doc = parse(input);
        let r = doc.document_element();
        assert_eq!(doc.attributes(r).count(), 0);
        assert_eq!(doc.namespace_declarations(r).collect::<Vec<_>>(), [("", "urn:d"), ("p", "urn:p")]);
        assert_eq!(doc.namespace_uri(r), Some("urn:d"));
        let a = doc.first_child(r).unwrap();
        assert_eq!(doc.name(a), "p:a");
        assert_eq!(doc.local_name(a), "a");
        assert_eq!(doc.prefix(a), Some("p"));
        assert_eq!(doc.namespace_uri(a), Some("urn:p"));
        let attrs: Vec<_> = doc.attribute_indices(a).collect();
        assert_eq!(doc.attribute_namespace_uri(attrs[0]), Some("urn:p"));
        assert_eq!(doc.attribute_namespace_uri(attrs[1]), None);
        let b = doc.first_child(a).unwrap();
        assert_eq!(doc.namespace_uri(b), None);
        let c = doc.next_sibling(b).unwrap();
        assert_eq!(doc.namespace_uri(c), Some("urn:q"));
        assert_eq!(doc.lookup_namespace(c, "xml"), Some(XML_NAMESPACE));
        assert_eq!(doc.lookup_namespace(c, "nope"), None);
        assert_eq!(outer(&doc, doc.root()), input);

        let options = ParseOptions { ignore_namespaces: true, ..Default::default() };
        let doc = Document::parse(input.as_bytes(), &options).unwrap();
        let r = doc.document_element();
        assert_eq!(doc.namespace_declarations(r).count(), 0);
        let a = doc.first_child(r).unwrap();
        assert_eq!(doc.name(a), "a");
        assert_eq!(doc.attributes(a).collect::<Vec<_>>(), [("x", "1"), ("y", "2")]);
        assert_eq!(doc.namespace_uri(a), None);
        assert_eq!(outer(&doc, r), r#"<r><a x="1" y="2"><b/><c/></a></r>"#);
        // Prefixed attributes that collide once stripped keep the first; the raw names must still be unique
        let doc = Document::parse(b"<a p:x='1' q:x='2'/>", &options).unwrap();
        assert_eq!(doc.attributes(doc.document_element()).collect::<Vec<_>>(), [("x", "1")]);
        let doc = Document::parse(b"<a p:x='1' x='2'/>", &options).unwrap();
        assert_eq!(doc.attributes(doc.document_element()).collect::<Vec<_>>(), [("x", "1")]);
        assert!(Document::parse(b"<a p:x='1' p:x='2'/>", &options).is_err());
        // End tags are checked against the names as written
        assert!(Document::parse(b"<p:a></q:a>", &options).is_err());
    }

    #[test]
    fn serialization() {
        let input = r#"<a x="&lt;&amp;&quot;&#10;"><b>1 &lt; 2 &amp;&amp; 3 &gt; 2</b><c></c><!--note--><?pi  some data ?><d><e/>t</d></a>"#;
        let doc = parse(input);
        let a = doc.document_element();
        let expected = r#"<a x="&lt;&amp;&quot;&#10;"><b>1 &lt; 2 &amp;&amp; 3 &gt; 2</b><c/><!--note--><?pi some data?><d><e/>t</d></a>"#;
        assert_eq!(outer(&doc, a), expected);
        assert_eq!(outer(&doc, doc.root()), expected);
        assert_eq!(inner(&doc, a), &expected[expected.find('>').unwrap() + 1..expected.len() - 4]);
        let b = doc.first_child(a).unwrap();
        assert_eq!(inner(&doc, b), "1 &lt; 2 &amp;&amp; 3 &gt; 2");
        assert_eq!(inner(&doc, doc.first_child(b).unwrap()), "1 &lt; 2 &amp;&amp; 3 &gt; 2");
        assert_eq!(doc.string_value(b), "1 < 2 && 3 > 2");
        // Round trip: re-parsing the output gives the same output
        let again = parse(&outer(&doc, doc.root()));
        assert_eq!(outer(&again, again.root()), expected);
        let cdata = parse("<a><![CDATA[<x> & ]]>]]&gt;</a>");
        assert_eq!(outer(&cdata, cdata.root()), "<a>&lt;x&gt; &amp; ]]&gt;</a>");
    }

    #[test]
    fn reparse_reuses() {
        let mut doc = parse("<a><b/></a>");
        doc.reparse(b"<x>1<y>2</y></x>", &ParseOptions::default()).unwrap();
        assert_eq!(doc.name(doc.document_element()), "x");
        assert_eq!(doc.string_value(doc.root()), "12");
        assert!(doc.reparse(b"<x>", &ParseOptions::default()).is_err());
        assert_eq!(doc.node_count(), 0);
        doc.reparse(b"<z/>", &ParseOptions::default()).unwrap();
        assert_eq!(outer(&doc, doc.root()), "<z/>");
    }

    #[test]
    fn deep_nesting() {
        let depth = 100_000;
        let input = "<a>".repeat(depth) + "x" + &"</a>".repeat(depth);
        let doc = parse(&input);
        assert_eq!(doc.node_count(), depth + 2);
        assert_eq!(doc.string_value(doc.root()), "x");
        let mut out = String::new();
        doc.outer_xml(doc.root(), &mut out);
        assert_eq!(out, input);
    }
}
