//! An XPath 1.0 engine over the arena [`Document`].
//!
//! Compile an expression once with [`XPath::compile`] and evaluate it per document with [`XPath::evaluate`].
//!
//! Supported: the full XPath 1.0 expression grammar except variable references, all axes (the `namespace` axis is
//! always empty), and the core function library (`id()` always returns an empty node-set, as there is no DTD
//! attribute type information). A few XPath 2.0 string functions are added: `ends-with`, `lower-case` and
//! `upper-case`.
//!
//! Name tests compare qualified names as written in the document: `p:a` matches elements written `p:a`, `a`
//! matches only unprefixed `a`, and `p:*` matches any element with prefix `p`. Prefixes are not resolved to
//! namespace URIs, as there is no way to bind them. When the document was parsed with `ignore_namespaces`, names
//! are stored without prefixes and a name test matches by local name: `a`, `p:a` and `q:a` all match `<x:a>`, and
//! `p:*` matches every element.
use std::borrow::Cow;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::dom::{local_part, prefix_part, Document, NodeId, NodeKind};

/// A node in an XPath node-set: a tree node, or an attribute given by its owner element and its index in the
/// document's attribute arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum XNode {
    Node(NodeId),
    Attribute(NodeId, u32),
}

impl XNode {
    /// Sort key in document order: attributes come after their element and before its children.
    #[inline]
    fn key(self) -> (u32, u64) {
        match self {
            XNode::Node(id) => (id.0, 0),
            XNode::Attribute(owner, index) => (owner.0, index as u64 + 1),
        }
    }
}

impl Ord for XNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.key().cmp(&other.key())
    }
}

impl PartialOrd for XNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// The result of an XPath expression. Node-sets are in document order without duplicates.
#[derive(Debug, Clone, PartialEq)]
pub enum XValue {
    NodeSet(Vec<XNode>),
    Number(f64),
    String(String),
    Boolean(bool),
}

/// A compiled XPath expression.
#[derive(Debug, Clone)]
pub struct XPath {
    expr: Expr,
}

impl XPath {
    pub fn compile(expr: &str) -> Result<XPath, String> {
        let tokens = lex(expr)?;
        // Expressions are parsed and evaluated recursively: bound their size and nesting
        if tokens.len() > MAX_TOKENS {
            return Err(format!("the XPath expression is too long (more than {MAX_TOKENS} tokens)"));
        }
        let mut parser = Parser { tokens, pos: 0, depth: 0 };
        let mut parsed = parser.parse_expr()?;
        if parser.pos < parser.tokens.len() {
            return Err(format!("unexpected {} in XPath expression", parser.tokens[parser.pos].describe()));
        }
        optimize(&mut parsed);
        Ok(XPath { expr: parsed })
    }

    /// Evaluates with `context` as the context node (position and size 1).
    pub fn evaluate(&self, doc: &Document, context: NodeId) -> Result<XValue, String> {
        self.evaluate_node(doc, XNode::Node(context))
    }

    /// Evaluates with any node, including an attribute, as the context node.
    pub fn evaluate_node(&self, doc: &Document, context: XNode) -> Result<XValue, String> {
        let eval = Eval::new(doc);
        let value = eval.eval(&self.expr, Ctx { node: context, pos: 1, size: 1 })?;
        Ok(match value {
            Val::Nodes(nodes) => XValue::NodeSet(nodes),
            Val::Num(n) => XValue::Number(n),
            Val::Str(s) => XValue::String(s.into_owned()),
            Val::Bool(b) => XValue::Boolean(b),
        })
    }

    /// Evaluates and converts the result to a string, as the XPath `string()` function does.
    pub fn evaluate_string(&self, doc: &Document, context: NodeId) -> Result<String, String> {
        let eval = Eval::new(doc);
        let value = eval.eval(&self.expr, Ctx { node: XNode::Node(context), pos: 1, size: 1 })?;
        Ok(eval.to_str(value).into_owned())
    }

    /// Evaluates and converts the result to a boolean, short-circuiting where possible.
    pub fn evaluate_boolean(&self, doc: &Document, context: NodeId) -> Result<bool, String> {
        Eval::new(doc).eval_bool(&self.expr, Ctx { node: XNode::Node(context), pos: 1, size: 1 })
    }

    /// Whether the expression always returns a node-set.
    pub fn returns_node_set(&self) -> bool {
        static_kind(&self.expr) == Kind::Nodes
    }
}

/// The string-value of a node.
pub fn string_of(doc: &Document, node: &XNode) -> String {
    node_str(doc, *node).into_owned()
}

/// The XPath `string()` conversion; a node-set converts to the string-value of its first node.
pub fn to_string(value: &XValue, doc: &Document) -> String {
    match value {
        XValue::NodeSet(nodes) => nodes.first().map_or_else(String::new, |n| string_of(doc, n)),
        XValue::Number(n) => number_to_string(*n),
        XValue::String(s) => s.clone(),
        XValue::Boolean(b) => b.to_string(),
    }
}

/// The XPath `number()` conversion.
pub fn to_number(value: &XValue, doc: &Document) -> f64 {
    match value {
        XValue::NodeSet(nodes) => nodes.first().map_or(f64::NAN, |n| string_to_number(&node_str(doc, *n))),
        XValue::Number(n) => *n,
        XValue::String(s) => string_to_number(s),
        XValue::Boolean(b) => bool_to_number(*b),
    }
}

/// The XPath `boolean()` conversion.
pub fn to_boolean(value: &XValue) -> bool {
    match value {
        XValue::NodeSet(nodes) => !nodes.is_empty(),
        XValue::Number(n) => *n != 0.0 && !n.is_nan(),
        XValue::String(s) => !s.is_empty(),
        XValue::Boolean(b) => *b,
    }
}

/// Serializes a node: [`Document::outer_xml`] for tree nodes, the escaped value for attributes.
pub fn write_xml(doc: &Document, node: &XNode, out: &mut String) {
    match *node {
        XNode::Node(id) => doc.outer_xml(id, out),
        XNode::Attribute(_, index) => doc.attribute_xml(index, out),
    }
}

/// Number to string per XPath 1.0: `NaN`, `Infinity`, `-Infinity`, integers without a decimal point, and never
/// exponent notation.
pub fn number_to_string(n: f64) -> String {
    if n.is_nan() {
        "NaN".to_string()
    } else if n.is_infinite() {
        if n > 0.0 { "Infinity" } else { "-Infinity" }.to_string()
    } else if n == 0.0 {
        "0".to_string()
    } else {
        // Rust's Display for f64 is the shortest round-tripping decimal, without an exponent
        n.to_string()
    }
}

/// String to number per XPath 1.0: optional whitespace, an optional `-`, digits with an optional decimal point, and
/// optional whitespace; anything else is NaN.
pub fn string_to_number(s: &str) -> f64 {
    let t = s.trim_matches(is_xml_space);
    let bytes = t.as_bytes();
    let mut i = usize::from(bytes.first() == Some(&b'-'));
    let mut digits = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 || i != bytes.len() {
        return f64::NAN;
    }
    t.parse().unwrap_or(f64::NAN)
}

#[inline]
fn is_xml_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
}

#[inline]
fn bool_to_number(b: bool) -> f64 {
    if b {
        1.0
    } else {
        0.0
    }
}

#[inline]
fn node_str(doc: &Document, node: XNode) -> Cow<'_, str> {
    match node {
        XNode::Node(id) => doc.string_value(id),
        XNode::Attribute(_, index) => Cow::Borrowed(doc.attribute_value(index)),
    }
}

/// XPath `round()`: the closest integer, ties toward positive infinity, keeping NaN, infinities and negative zero.
fn xpath_round(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let floor = x.floor();
    let rounded = if x - floor >= 0.5 { floor + 1.0 } else { floor };
    if rounded == 0.0 && x.is_sign_negative() {
        -0.0
    } else {
        rounded
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Syntax tree

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Axis {
    Ancestor,
    AncestorOrSelf,
    Attribute,
    Child,
    Descendant,
    DescendantOrSelf,
    Following,
    FollowingSibling,
    Namespace,
    Parent,
    Preceding,
    PrecedingSibling,
    SelfNode,
}

impl Axis {
    fn from_name(name: &str) -> Option<Axis> {
        Some(match name {
            "ancestor" => Axis::Ancestor,
            "ancestor-or-self" => Axis::AncestorOrSelf,
            "attribute" => Axis::Attribute,
            "child" => Axis::Child,
            "descendant" => Axis::Descendant,
            "descendant-or-self" => Axis::DescendantOrSelf,
            "following" => Axis::Following,
            "following-sibling" => Axis::FollowingSibling,
            "namespace" => Axis::Namespace,
            "parent" => Axis::Parent,
            "preceding" => Axis::Preceding,
            "preceding-sibling" => Axis::PrecedingSibling,
            "self" => Axis::SelfNode,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
enum NodeTest {
    /// A qualified name, with the offset of its local part.
    Name {
        qname: String,
        local_start: usize,
    },
    /// `prefix:*`.
    Prefix(String),
    /// `*`.
    Any,
    Text,
    Node,
    Comment,
    ProcessingInstruction(Option<String>),
}

#[derive(Debug, Clone)]
struct Step {
    axis: Axis,
    test: NodeTest,
    predicates: Vec<Expr>,
}

#[derive(Debug, Clone)]
struct LocationPath {
    absolute: bool,
    steps: Vec<Step>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CmpOp {
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    /// The operator with its operands swapped: `a < b` is `b > a`.
    fn flip(self) -> CmpOp {
        match self {
            CmpOp::Lt => CmpOp::Gt,
            CmpOp::Le => CmpOp::Ge,
            CmpOp::Gt => CmpOp::Lt,
            CmpOp::Ge => CmpOp::Le,
            other => other,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Func {
    Last,
    Position,
    Count,
    Id,
    LocalName,
    NamespaceUri,
    Name,
    String,
    Concat,
    StartsWith,
    EndsWith,
    Contains,
    SubstringBefore,
    SubstringAfter,
    Substring,
    StringLength,
    NormalizeSpace,
    Translate,
    LowerCase,
    UpperCase,
    Boolean,
    Not,
    True,
    False,
    Lang,
    Number,
    Sum,
    Floor,
    Ceiling,
    Round,
}

impl Func {
    /// The function and its minimum and maximum arity (`usize::MAX` for variadic).
    fn lookup(name: &str) -> Option<(Func, usize, usize)> {
        Some(match name {
            "last" => (Func::Last, 0, 0),
            "position" => (Func::Position, 0, 0),
            "count" => (Func::Count, 1, 1),
            "id" => (Func::Id, 1, 1),
            "local-name" => (Func::LocalName, 0, 1),
            "namespace-uri" => (Func::NamespaceUri, 0, 1),
            "name" => (Func::Name, 0, 1),
            "string" => (Func::String, 0, 1),
            "concat" => (Func::Concat, 2, usize::MAX),
            "starts-with" => (Func::StartsWith, 2, 2),
            "ends-with" => (Func::EndsWith, 2, 2),
            "contains" => (Func::Contains, 2, 2),
            "substring-before" => (Func::SubstringBefore, 2, 2),
            "substring-after" => (Func::SubstringAfter, 2, 2),
            "substring" => (Func::Substring, 2, 3),
            "string-length" => (Func::StringLength, 0, 1),
            "normalize-space" => (Func::NormalizeSpace, 0, 1),
            "translate" => (Func::Translate, 3, 3),
            "lower-case" => (Func::LowerCase, 1, 1),
            "upper-case" => (Func::UpperCase, 1, 1),
            "boolean" => (Func::Boolean, 1, 1),
            "not" => (Func::Not, 1, 1),
            "true" => (Func::True, 0, 0),
            "false" => (Func::False, 0, 0),
            "lang" => (Func::Lang, 1, 1),
            "number" => (Func::Number, 0, 1),
            "sum" => (Func::Sum, 1, 1),
            "floor" => (Func::Floor, 1, 1),
            "ceiling" => (Func::Ceiling, 1, 1),
            "round" => (Func::Round, 1, 1),
            _ => return None,
        })
    }

    fn kind(self) -> Kind {
        match self {
            Func::Last
            | Func::Position
            | Func::Count
            | Func::StringLength
            | Func::Number
            | Func::Sum
            | Func::Floor
            | Func::Ceiling
            | Func::Round => Kind::Num,
            Func::Id => Kind::Nodes,
            Func::StartsWith
            | Func::EndsWith
            | Func::Contains
            | Func::Boolean
            | Func::Not
            | Func::True
            | Func::False
            | Func::Lang => Kind::Bool,
            _ => Kind::Str,
        }
    }
}

#[derive(Debug, Clone)]
enum Expr {
    Or(Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Compare(CmpOp, Box<Expr>, Box<Expr>),
    Arith(ArithOp, Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
    Union(Box<Expr>, Box<Expr>),
    Number(f64),
    Literal(String),
    Call(Func, Vec<Expr>),
    Path(LocationPath),
    /// A primary expression with predicates and a relative path after it.
    Filter(Box<Expr>, Vec<Expr>, Vec<Step>),
}

/// The static result type of an expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Nodes,
    Num,
    Str,
    Bool,
}

fn static_kind(expr: &Expr) -> Kind {
    match expr {
        Expr::Or(..) | Expr::And(..) | Expr::Compare(..) => Kind::Bool,
        Expr::Arith(..) | Expr::Neg(_) | Expr::Number(_) => Kind::Num,
        Expr::Literal(_) => Kind::Str,
        Expr::Union(..) | Expr::Path(_) => Kind::Nodes,
        Expr::Filter(primary, predicates, steps) => {
            if predicates.is_empty() && steps.is_empty() {
                static_kind(primary)
            } else {
                Kind::Nodes
            }
        }
        Expr::Call(func, _) => func.kind(),
    }
}

/// Whether an expression depends on the context position or size (inner predicates have their own context).
fn uses_position(expr: &Expr) -> bool {
    match expr {
        Expr::Call(Func::Last | Func::Position, _) => true,
        Expr::Call(_, args) => args.iter().any(uses_position),
        Expr::Or(a, b) | Expr::And(a, b) | Expr::Compare(_, a, b) | Expr::Arith(_, a, b) | Expr::Union(a, b) => {
            uses_position(a) || uses_position(b)
        }
        Expr::Neg(a) => uses_position(a),
        Expr::Filter(primary, _, _) => uses_position(primary),
        Expr::Number(_) | Expr::Literal(_) | Expr::Path(_) => false,
    }
}

/// Rewrites `descendant-or-self::node()/child::x[p]` to `descendant::x[p]` when the predicates do not depend on
/// the position, which turns `//x` into one linear walk over the subtree.
fn optimize(expr: &mut Expr) {
    match expr {
        Expr::Or(a, b) | Expr::And(a, b) | Expr::Compare(_, a, b) | Expr::Arith(_, a, b) | Expr::Union(a, b) => {
            optimize(a);
            optimize(b);
        }
        Expr::Neg(a) => optimize(a),
        Expr::Call(_, args) => args.iter_mut().for_each(optimize),
        Expr::Path(path) => optimize_steps(&mut path.steps),
        Expr::Filter(primary, predicates, steps) => {
            optimize(primary);
            predicates.iter_mut().for_each(optimize);
            optimize_steps(steps);
        }
        Expr::Number(_) | Expr::Literal(_) => {}
    }
}

fn optimize_steps(steps: &mut Vec<Step>) {
    for step in steps.iter_mut() {
        step.predicates.iter_mut().for_each(optimize);
    }
    let mut i = 0;
    while i + 1 < steps.len() {
        let first = &steps[i];
        let second = &steps[i + 1];
        let fusable = first.axis == Axis::DescendantOrSelf
            && first.test == NodeTest::Node
            && first.predicates.is_empty()
            && second.axis == Axis::Child
            && second.predicates.iter().all(|p| static_kind(p) != Kind::Num && !uses_position(p));
        if fusable {
            steps.remove(i);
            steps[i].axis = Axis::Descendant;
        }
        i += 1;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Lexer

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    LParen,
    RParen,
    LBracket,
    RBracket,
    Dot,
    DotDot,
    At,
    Comma,
    ColonColon,
    Slash,
    DoubleSlash,
    Pipe,
    Plus,
    Minus,
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    /// `*` as a name test.
    Star,
    Multiply,
    And,
    Or,
    Mod,
    Div,
    Number(f64),
    Literal(String),
    /// A QName or `prefix:*`.
    NameTest(String),
    FunctionName(String),
    NodeType(String),
    AxisName(String),
}

impl Tok {
    fn describe(&self) -> String {
        match self {
            Tok::Number(n) => format!("number {}", number_to_string(*n)),
            Tok::Literal(s) => format!("string '{s}'"),
            Tok::NameTest(s) | Tok::FunctionName(s) | Tok::NodeType(s) | Tok::AxisName(s) => format!("'{s}'"),
            other => format!("'{}'", other.symbol()),
        }
    }

    fn symbol(&self) -> &'static str {
        match self {
            Tok::LParen => "(",
            Tok::RParen => ")",
            Tok::LBracket => "[",
            Tok::RBracket => "]",
            Tok::Dot => ".",
            Tok::DotDot => "..",
            Tok::At => "@",
            Tok::Comma => ",",
            Tok::ColonColon => "::",
            Tok::Slash => "/",
            Tok::DoubleSlash => "//",
            Tok::Pipe => "|",
            Tok::Plus => "+",
            Tok::Minus => "-",
            Tok::Eq => "=",
            Tok::Neq => "!=",
            Tok::Lt => "<",
            Tok::Le => "<=",
            Tok::Gt => ">",
            Tok::Ge => ">=",
            Tok::Star | Tok::Multiply => "*",
            Tok::And => "and",
            Tok::Or => "or",
            Tok::Mod => "mod",
            Tok::Div => "div",
            _ => "",
        }
    }
}

/// Whether, after `prev`, a `*` is the multiplication operator and an NCName an operator name.
fn operator_expected(prev: Option<&Tok>) -> bool {
    match prev {
        None => false,
        Some(tok) => !matches!(
            tok,
            Tok::At
                | Tok::ColonColon
                | Tok::LParen
                | Tok::LBracket
                | Tok::Comma
                | Tok::And
                | Tok::Or
                | Tok::Mod
                | Tok::Div
                | Tok::Multiply
                | Tok::Slash
                | Tok::DoubleSlash
                | Tok::Pipe
                | Tok::Plus
                | Tok::Minus
                | Tok::Eq
                | Tok::Neq
                | Tok::Lt
                | Tok::Le
                | Tok::Gt
                | Tok::Ge
        ),
    }
}

fn is_name_start(c: char) -> bool {
    c.is_alphabetic() || c == '_' || (!c.is_ascii() && !c.is_whitespace())
}

fn is_name_char(c: char) -> bool {
    is_name_start(c) || c.is_ascii_digit() || c == '-' || c == '.' || c.is_numeric()
}

fn lex(input: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = input.chars().collect();
    let mut tokens: Vec<Tok> = Vec::new();
    let mut i = 0;
    let at = |i: usize| chars.get(i).copied();
    while i < chars.len() {
        let c = chars[i];
        if is_xml_space(c) {
            i += 1;
            continue;
        }
        let next = at(i + 1);
        let token = match c {
            '(' => Tok::LParen,
            ')' => Tok::RParen,
            '[' => Tok::LBracket,
            ']' => Tok::RBracket,
            ',' => Tok::Comma,
            '@' => Tok::At,
            '|' => Tok::Pipe,
            '+' => Tok::Plus,
            '-' => Tok::Minus,
            '=' => Tok::Eq,
            '!' if next == Some('=') => {
                i += 1;
                Tok::Neq
            }
            '<' | '>' => {
                let or_equal = next == Some('=');
                if or_equal {
                    i += 1;
                }
                match (c, or_equal) {
                    ('<', false) => Tok::Lt,
                    ('<', true) => Tok::Le,
                    ('>', false) => Tok::Gt,
                    _ => Tok::Ge,
                }
            }
            '/' => {
                if next == Some('/') {
                    i += 1;
                    Tok::DoubleSlash
                } else {
                    Tok::Slash
                }
            }
            ':' if next == Some(':') => {
                i += 1;
                Tok::ColonColon
            }
            '*' => {
                if operator_expected(tokens.last()) {
                    Tok::Multiply
                } else {
                    Tok::Star
                }
            }
            '.' if next == Some('.') => {
                i += 1;
                Tok::DotDot
            }
            '.' if !next.is_some_and(|n| n.is_ascii_digit()) => Tok::Dot,
            '0'..='9' | '.' => {
                let start = i;
                while at(i).is_some_and(|d| d.is_ascii_digit()) {
                    i += 1;
                }
                if at(i) == Some('.') {
                    i += 1;
                    while at(i).is_some_and(|d| d.is_ascii_digit()) {
                        i += 1;
                    }
                }
                let text: String = chars[start..i].iter().collect();
                tokens.push(Tok::Number(text.parse().map_err(|_| format!("invalid number '{text}'"))?));
                continue;
            }
            '"' | '\'' => {
                let start = i + 1;
                let Some(len) = chars[start..].iter().position(|&q| q == c) else {
                    return Err("unterminated string literal in XPath expression".to_string());
                };
                i = start + len + 1;
                tokens.push(Tok::Literal(chars[start..start + len].iter().collect()));
                continue;
            }
            '$' => return Err("XPath variables are not supported".to_string()),
            c if is_name_start(c) => {
                let start = i;
                while at(i).is_some_and(is_name_char) {
                    i += 1;
                }
                let mut name: String = chars[start..i].iter().collect();
                let mut qualified = false;
                if at(i) == Some(':') && at(i + 1) != Some(':') {
                    if at(i + 1) == Some('*') {
                        name.push_str(":*");
                        i += 2;
                        qualified = true;
                    } else if at(i + 1).is_some_and(is_name_start) {
                        let local_start = i + 1;
                        i = local_start;
                        while at(i).is_some_and(is_name_char) {
                            i += 1;
                        }
                        name.push(':');
                        name.extend(&chars[local_start..i]);
                        qualified = true;
                    } else {
                        return Err(format!("invalid name '{name}:' in XPath expression"));
                    }
                }
                if !qualified && operator_expected(tokens.last()) {
                    tokens.push(match name.as_str() {
                        "and" => Tok::And,
                        "or" => Tok::Or,
                        "mod" => Tok::Mod,
                        "div" => Tok::Div,
                        _ => return Err(format!("expected an operator instead of '{name}' in XPath expression")),
                    });
                    continue;
                }
                let mut j = i;
                while at(j).is_some_and(is_xml_space) {
                    j += 1;
                }
                let token = if at(j) == Some('(') && !name.ends_with(":*") {
                    if !qualified && matches!(name.as_str(), "comment" | "text" | "node" | "processing-instruction") {
                        Tok::NodeType(name)
                    } else {
                        Tok::FunctionName(name)
                    }
                } else if !qualified && at(j) == Some(':') && at(j + 1) == Some(':') {
                    Tok::AxisName(name)
                } else {
                    Tok::NameTest(name)
                };
                tokens.push(token);
                continue;
            }
            other => return Err(format!("unexpected character '{other}' in XPath expression")),
        };
        tokens.push(token);
        i += 1;
    }
    Ok(tokens)
}

// ---------------------------------------------------------------------------------------------------------------
// Parser

const MAX_TOKENS: usize = 4096;
const MAX_NESTING: usize = 128;

struct Parser {
    tokens: Vec<Tok>,
    pos: usize,
    /// Nesting of the subexpression being parsed.
    depth: usize,
}

fn descendant_or_self_step() -> Step {
    Step { axis: Axis::DescendantOrSelf, test: NodeTest::Node, predicates: Vec::new() }
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.pos)
    }

    fn eat(&mut self, token: &Tok) -> bool {
        if self.peek() == Some(token) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, token: &Tok) -> Result<(), String> {
        if self.eat(token) {
            Ok(())
        } else {
            Err(match self.peek() {
                Some(found) => {
                    format!("expected '{}' but found {} in XPath expression", token.symbol(), found.describe())
                }
                None => format!("expected '{}' at the end of the XPath expression", token.symbol()),
            })
        }
    }

    fn unexpected(&self) -> String {
        match self.peek() {
            Some(found) => format!("unexpected {} in XPath expression", found.describe()),
            None => "unexpected end of the XPath expression".to_string(),
        }
    }

    /// Runs `parse` one level deeper, failing past [`MAX_NESTING`].
    fn nested(&mut self, parse: impl FnOnce(&mut Self) -> Result<Expr, String>) -> Result<Expr, String> {
        if self.depth >= MAX_NESTING {
            return Err(format!("the XPath expression nests more than {MAX_NESTING} deep"));
        }
        self.depth += 1;
        let result = parse(self);
        self.depth -= 1;
        result
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.nested(Self::parse_or)
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_and()?;
        while self.eat(&Tok::Or) {
            left = Expr::Or(Box::new(left), Box::new(self.parse_and()?));
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_equality()?;
        while self.eat(&Tok::And) {
            left = Expr::And(Box::new(left), Box::new(self.parse_equality()?));
        }
        Ok(left)
    }

    fn parse_equality(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_relational()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Eq) => CmpOp::Eq,
                Some(Tok::Neq) => CmpOp::Neq,
                _ => return Ok(left),
            };
            self.pos += 1;
            left = Expr::Compare(op, Box::new(left), Box::new(self.parse_relational()?));
        }
    }

    fn parse_relational(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_additive()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Lt) => CmpOp::Lt,
                Some(Tok::Le) => CmpOp::Le,
                Some(Tok::Gt) => CmpOp::Gt,
                Some(Tok::Ge) => CmpOp::Ge,
                _ => return Ok(left),
            };
            self.pos += 1;
            left = Expr::Compare(op, Box::new(left), Box::new(self.parse_additive()?));
        }
    }

    fn parse_additive(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_multiplicative()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Plus) => ArithOp::Add,
                Some(Tok::Minus) => ArithOp::Sub,
                _ => return Ok(left),
            };
            self.pos += 1;
            left = Expr::Arith(op, Box::new(left), Box::new(self.parse_multiplicative()?));
        }
    }

    fn parse_multiplicative(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Multiply) => ArithOp::Mul,
                Some(Tok::Div) => ArithOp::Div,
                Some(Tok::Mod) => ArithOp::Mod,
                _ => return Ok(left),
            };
            self.pos += 1;
            left = Expr::Arith(op, Box::new(left), Box::new(self.parse_unary()?));
        }
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        if self.eat(&Tok::Minus) {
            return Ok(Expr::Neg(Box::new(self.nested(Self::parse_unary)?)));
        }
        let mut left = self.parse_path_expr()?;
        while self.eat(&Tok::Pipe) {
            left = Expr::Union(Box::new(left), Box::new(self.parse_path_expr()?));
        }
        Ok(left)
    }

    fn parse_path_expr(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(Tok::Literal(_) | Tok::Number(_) | Tok::LParen | Tok::FunctionName(_)) => {
                let primary = self.parse_primary()?;
                let predicates = self.parse_predicates()?;
                let mut steps = Vec::new();
                if self.eat(&Tok::Slash) {
                    self.parse_relative(&mut steps)?;
                } else if self.eat(&Tok::DoubleSlash) {
                    steps.push(descendant_or_self_step());
                    self.parse_relative(&mut steps)?;
                }
                if predicates.is_empty() && steps.is_empty() {
                    Ok(primary)
                } else {
                    Ok(Expr::Filter(Box::new(primary), predicates, steps))
                }
            }
            _ => self.parse_location_path(),
        }
    }

    fn starts_step(&self) -> bool {
        matches!(
            self.peek(),
            Some(Tok::Dot | Tok::DotDot | Tok::At | Tok::AxisName(_) | Tok::Star | Tok::NameTest(_) | Tok::NodeType(_))
        )
    }

    fn parse_location_path(&mut self) -> Result<Expr, String> {
        let mut steps = Vec::new();
        let absolute = if self.eat(&Tok::Slash) {
            if self.starts_step() {
                self.parse_relative(&mut steps)?;
            }
            true
        } else if self.eat(&Tok::DoubleSlash) {
            steps.push(descendant_or_self_step());
            self.parse_relative(&mut steps)?;
            true
        } else {
            self.parse_relative(&mut steps)?;
            false
        };
        Ok(Expr::Path(LocationPath { absolute, steps }))
    }

    fn parse_relative(&mut self, steps: &mut Vec<Step>) -> Result<(), String> {
        loop {
            steps.push(self.parse_step()?);
            if self.eat(&Tok::Slash) {
                continue;
            }
            if self.eat(&Tok::DoubleSlash) {
                steps.push(descendant_or_self_step());
                continue;
            }
            return Ok(());
        }
    }

    fn parse_step(&mut self) -> Result<Step, String> {
        if self.eat(&Tok::Dot) {
            return Ok(Step { axis: Axis::SelfNode, test: NodeTest::Node, predicates: Vec::new() });
        }
        if self.eat(&Tok::DotDot) {
            return Ok(Step { axis: Axis::Parent, test: NodeTest::Node, predicates: Vec::new() });
        }
        let axis = if self.eat(&Tok::At) {
            Axis::Attribute
        } else if let Some(Tok::AxisName(name)) = self.peek() {
            let axis = Axis::from_name(name).ok_or_else(|| format!("unknown XPath axis '{name}'"))?;
            self.pos += 1;
            self.expect(&Tok::ColonColon)?;
            axis
        } else {
            Axis::Child
        };
        let test = self.parse_node_test()?;
        let predicates = self.parse_predicates()?;
        Ok(Step { axis, test, predicates })
    }

    fn parse_node_test(&mut self) -> Result<NodeTest, String> {
        let test = match self.peek().cloned() {
            Some(Tok::Star) => NodeTest::Any,
            Some(Tok::NameTest(name)) => match name.strip_suffix(":*") {
                Some(prefix) => NodeTest::Prefix(prefix.to_string()),
                None => {
                    let local_start = name.find(':').map_or(0, |colon| colon + 1);
                    NodeTest::Name { qname: name, local_start }
                }
            },
            Some(Tok::NodeType(kind)) => {
                self.pos += 1;
                self.expect(&Tok::LParen)?;
                let test = match kind.as_str() {
                    "comment" => NodeTest::Comment,
                    "text" => NodeTest::Text,
                    "node" => NodeTest::Node,
                    _ => match self.peek().cloned() {
                        Some(Tok::Literal(target)) => {
                            self.pos += 1;
                            NodeTest::ProcessingInstruction(Some(target))
                        }
                        _ => NodeTest::ProcessingInstruction(None),
                    },
                };
                self.expect(&Tok::RParen)?;
                return Ok(test);
            }
            _ => return Err(self.unexpected()),
        };
        self.pos += 1;
        Ok(test)
    }

    fn parse_predicates(&mut self) -> Result<Vec<Expr>, String> {
        let mut predicates = Vec::new();
        while self.eat(&Tok::LBracket) {
            predicates.push(self.parse_expr()?);
            self.expect(&Tok::RBracket)?;
        }
        Ok(predicates)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.peek().cloned() {
            Some(Tok::LParen) => {
                self.pos += 1;
                let expr = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(expr)
            }
            Some(Tok::Literal(s)) => {
                self.pos += 1;
                Ok(Expr::Literal(s))
            }
            Some(Tok::Number(n)) => {
                self.pos += 1;
                Ok(Expr::Number(n))
            }
            Some(Tok::FunctionName(name)) => {
                self.pos += 1;
                let (func, min, max) =
                    Func::lookup(&name).ok_or_else(|| format!("unknown XPath function '{name}()'"))?;
                self.expect(&Tok::LParen)?;
                let mut args = Vec::new();
                if !self.eat(&Tok::RParen) {
                    loop {
                        args.push(self.parse_expr()?);
                        if self.eat(&Tok::Comma) {
                            continue;
                        }
                        self.expect(&Tok::RParen)?;
                        break;
                    }
                }
                if args.len() < min || args.len() > max {
                    return Err(format!("wrong number of arguments for XPath function '{name}()'"));
                }
                Ok(Expr::Call(func, args))
            }
            _ => Err(self.unexpected()),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Evaluation

#[derive(Debug, Clone, Copy)]
struct Ctx {
    node: XNode,
    pos: usize,
    size: usize,
}

/// A value during evaluation, borrowing strings from the expression or the document where possible.
enum Val<'a> {
    Nodes(Vec<XNode>),
    Num(f64),
    Str(Cow<'a, str>),
    Bool(bool),
}

/// A non-node-set comparison operand: a number, or a string with its numeric value.
enum Scalar<'v> {
    Num(f64),
    Str(&'v str, f64),
}

fn cmp_num(op: CmpOp, a: f64, b: f64) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Neq => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

fn cmp_bool(op: CmpOp, a: bool, b: bool) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Neq => a != b,
        _ => cmp_num(op, bool_to_number(a), bool_to_number(b)),
    }
}

/// Whether a node-set is in document order without duplicates.
fn is_normalized(nodes: &[XNode]) -> bool {
    nodes.windows(2).all(|w| w[0] < w[1])
}

fn normalize(nodes: &mut Vec<XNode>) {
    if !is_normalized(nodes) {
        nodes.sort_unstable();
        nodes.dedup();
    }
}

fn merge(a: Vec<XNode>, b: Vec<XNode>) -> Vec<XNode> {
    if a.is_empty() {
        return b;
    }
    if b.is_empty() {
        return a;
    }
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

struct Eval<'a> {
    doc: &'a Document,
    /// The nodes of absolute paths evaluated so far: they do not depend on the context, which a predicate varies.
    absolute: RefCell<HashMap<*const LocationPath, Rc<Vec<XNode>>>>,
}

impl<'a> Eval<'a> {
    fn new(doc: &'a Document) -> Self {
        Eval { doc, absolute: RefCell::default() }
    }

    fn absolute_path(&self, path: &'a LocationPath) -> Result<Rc<Vec<XNode>>, String> {
        let key = path as *const LocationPath;
        if let Some(nodes) = self.absolute.borrow().get(&key) {
            return Ok(Rc::clone(nodes));
        }
        let root = XNode::Node(self.doc.root());
        let nodes = Rc::new(if path.steps.is_empty() { vec![root] } else { self.eval_steps(vec![root], &path.steps)? });
        self.absolute.borrow_mut().insert(key, Rc::clone(&nodes));
        Ok(nodes)
    }

    fn to_str(&self, value: Val<'a>) -> Cow<'a, str> {
        match value {
            Val::Nodes(nodes) => nodes.first().map_or(Cow::Borrowed(""), |n| node_str(self.doc, *n)),
            Val::Num(n) => Cow::Owned(number_to_string(n)),
            Val::Str(s) => s,
            Val::Bool(b) => Cow::Borrowed(if b { "true" } else { "false" }),
        }
    }

    fn to_num(&self, value: Val<'a>) -> f64 {
        match value {
            Val::Nodes(nodes) => nodes.first().map_or(f64::NAN, |n| string_to_number(&node_str(self.doc, *n))),
            Val::Num(n) => n,
            Val::Str(s) => string_to_number(&s),
            Val::Bool(b) => bool_to_number(b),
        }
    }

    fn to_bool(value: &Val<'a>) -> bool {
        match value {
            Val::Nodes(nodes) => !nodes.is_empty(),
            Val::Num(n) => *n != 0.0 && !n.is_nan(),
            Val::Str(s) => !s.is_empty(),
            Val::Bool(b) => *b,
        }
    }

    fn eval_string(&self, expr: &'a Expr, ctx: Ctx) -> Result<Cow<'a, str>, String> {
        Ok(self.to_str(self.eval(expr, ctx)?))
    }

    fn eval_number(&self, expr: &'a Expr, ctx: Ctx) -> Result<f64, String> {
        Ok(self.to_num(self.eval(expr, ctx)?))
    }

    fn eval_nodes(&self, expr: &'a Expr, ctx: Ctx, what: &str) -> Result<Vec<XNode>, String> {
        match self.eval(expr, ctx)? {
            Val::Nodes(nodes) => Ok(nodes),
            _ => Err(format!("{what} requires a node-set")),
        }
    }

    /// The string argument of a function, defaulting to the string-value of the context node.
    fn string_arg(&self, args: &'a [Expr], ctx: Ctx) -> Result<Cow<'a, str>, String> {
        match args.first() {
            Some(arg) => self.eval_string(arg, ctx),
            None => Ok(node_str(self.doc, ctx.node)),
        }
    }

    /// The node argument of a name function: the first node of the node-set, defaulting to the context node.
    fn node_arg(&self, args: &'a [Expr], ctx: Ctx, name: &str) -> Result<Option<XNode>, String> {
        match args.first() {
            Some(arg) => Ok(self.eval_nodes(arg, ctx, name)?.first().copied()),
            None => Ok(Some(ctx.node)),
        }
    }

    fn eval(&self, expr: &'a Expr, ctx: Ctx) -> Result<Val<'a>, String> {
        Ok(match expr {
            Expr::Or(..) | Expr::And(..) | Expr::Compare(..) => Val::Bool(self.eval_bool(expr, ctx)?),
            Expr::Arith(op, a, b) => {
                let a = self.eval_number(a, ctx)?;
                let b = self.eval_number(b, ctx)?;
                Val::Num(match op {
                    ArithOp::Add => a + b,
                    ArithOp::Sub => a - b,
                    ArithOp::Mul => a * b,
                    ArithOp::Div => a / b,
                    ArithOp::Mod => a % b,
                })
            }
            Expr::Neg(a) => Val::Num(-self.eval_number(a, ctx)?),
            Expr::Union(a, b) => {
                let a = self.eval_nodes(a, ctx, "the union operator '|'")?;
                let b = self.eval_nodes(b, ctx, "the union operator '|'")?;
                Val::Nodes(merge(a, b))
            }
            Expr::Number(n) => Val::Num(*n),
            Expr::Literal(s) => Val::Str(Cow::Borrowed(s)),
            Expr::Path(path) => Val::Nodes(self.eval_path(path, ctx)?),
            Expr::Filter(primary, predicates, steps) => {
                let mut nodes = self.eval_nodes(primary, ctx, "a predicate or path step after an expression")?;
                for predicate in predicates {
                    if nodes.is_empty() {
                        break;
                    }
                    self.filter(predicate, &mut nodes)?;
                }
                if !steps.is_empty() {
                    nodes = self.eval_steps(nodes, steps)?;
                }
                Val::Nodes(nodes)
            }
            Expr::Call(func, args) => self.call(*func, args, ctx)?,
        })
    }

    fn eval_bool(&self, expr: &'a Expr, ctx: Ctx) -> Result<bool, String> {
        match expr {
            Expr::Or(a, b) => Ok(self.eval_bool(a, ctx)? || self.eval_bool(b, ctx)?),
            Expr::And(a, b) => Ok(self.eval_bool(a, ctx)? && self.eval_bool(b, ctx)?),
            Expr::Compare(op, a, b) => self.eval_compare(*op, a, b, ctx),
            Expr::Path(path) => self.path_any(path, ctx, &mut |_| true),
            Expr::Call(Func::Not, args) => Ok(!self.eval_bool(&args[0], ctx)?),
            Expr::Call(Func::Boolean, args) => self.eval_bool(&args[0], ctx),
            _ => Ok(Self::to_bool(&self.eval(expr, ctx)?)),
        }
    }

    fn eval_path(&self, path: &'a LocationPath, ctx: Ctx) -> Result<Vec<XNode>, String> {
        if path.absolute {
            return Ok(self.absolute_path(path)?.as_ref().clone());
        }
        let start = ctx.node;
        if path.steps.is_empty() {
            return Ok(vec![start]);
        }
        self.eval_steps(vec![start], &path.steps)
    }

    /// Whether `f` returns true for some node of the path, without materializing the last step.
    fn path_any<F: FnMut(XNode) -> bool>(&self, path: &'a LocationPath, ctx: Ctx, f: &mut F) -> Result<bool, String> {
        if path.absolute {
            return Ok(self.absolute_path(path)?.iter().any(|&n| f(n)));
        }
        let start = ctx.node;
        let Some((last, init)) = path.steps.split_last() else { return Ok(f(start)) };
        if !last.predicates.is_empty() {
            return Ok(self.eval_steps(vec![start], &path.steps)?.into_iter().any(f));
        }
        if init.is_empty() {
            return Ok(self.visit_axis(start, last.axis, &last.test, f));
        }
        for node in self.eval_steps(vec![start], init)? {
            if self.visit_axis(node, last.axis, &last.test, f) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The first node of the following axis.
    fn following_start(&self, node: XNode) -> u32 {
        match node {
            XNode::Node(id) => self.doc.subtree_end(id),
            // The owner's children follow its attributes
            XNode::Attribute(owner, _) => owner.0 + 1,
        }
    }

    fn eval_steps(&self, start: Vec<XNode>, steps: &'a [Step]) -> Result<Vec<XNode>, String> {
        let mut current = start;
        let mut next = Vec::new();
        let mut scratch = Vec::new();
        for step in steps {
            next.clear();
            self.eval_step(step, &current, &mut next, &mut scratch)?;
            std::mem::swap(&mut current, &mut next);
            if current.is_empty() {
                break;
            }
        }
        Ok(current)
    }

    fn eval_step(
        &self,
        step: &'a Step,
        input: &[XNode],
        out: &mut Vec<XNode>,
        scratch: &mut Vec<XNode>,
    ) -> Result<(), String> {
        if step.predicates.is_empty() {
            // Descendants of a context inside an earlier context's subtree were already visited
            let skip_nested = matches!(step.axis, Axis::Descendant | Axis::DescendantOrSelf);
            let mut covered = 0u32;
            let mut push = |node: XNode| {
                out.push(node);
                false
            };
            // The following (preceding) nodes of the earliest (latest) context include those of all the others
            let input = match step.axis {
                Axis::Following => match input.iter().min_by_key(|&&n| self.following_start(n)) {
                    Some(n) => std::slice::from_ref(n),
                    None => input,
                },
                Axis::Preceding => match input.iter().max_by_key(|&&n| preceding_anchor(n)) {
                    Some(n) => std::slice::from_ref(n),
                    None => input,
                },
                _ => input,
            };
            for &node in input {
                if skip_nested {
                    if let XNode::Node(id) = node {
                        if id.0 < covered {
                            continue;
                        }
                        covered = self.doc.subtree_end(id);
                    }
                }
                self.visit_axis(node, step.axis, &step.test, &mut push);
            }
        } else {
            // `axis::x[k]` stops the axis walk at the k-th node
            let (nth, rest) = match step.predicates.split_first() {
                Some((Expr::Number(k), rest)) => (Some(*k), rest),
                _ => (None, &step.predicates[..]),
            };
            for &node in input {
                scratch.clear();
                match nth {
                    Some(k) => {
                        if k >= 1.0 && k.fract() == 0.0 {
                            let mut remaining = k;
                            self.visit_axis(node, step.axis, &step.test, &mut |n| {
                                remaining -= 1.0;
                                if remaining == 0.0 {
                                    scratch.push(n);
                                    return true;
                                }
                                false
                            });
                        }
                    }
                    None => {
                        self.visit_axis(node, step.axis, &step.test, &mut |n| {
                            scratch.push(n);
                            false
                        });
                    }
                }
                for predicate in rest {
                    if scratch.is_empty() {
                        break;
                    }
                    self.filter(predicate, scratch)?;
                }
                out.extend_from_slice(scratch);
            }
        }
        normalize(out);
        Ok(())
    }

    /// Applies a predicate to nodes in axis order (proximity positions).
    fn filter(&self, predicate: &'a Expr, nodes: &mut Vec<XNode>) -> Result<(), String> {
        match predicate {
            Expr::Number(n) => {
                let n = *n;
                if n >= 1.0 && n.fract() == 0.0 && n <= nodes.len() as f64 {
                    let node = nodes[n as usize - 1];
                    nodes.clear();
                    nodes.push(node);
                } else {
                    nodes.clear();
                }
                return Ok(());
            }
            Expr::Call(Func::Last, _) => {
                let last = nodes.len() - 1;
                nodes.swap(0, last);
                nodes.truncate(1);
                return Ok(());
            }
            _ => {}
        }
        let boolean = static_kind(predicate) == Kind::Bool;
        let size = nodes.len();
        let mut kept = 0;
        for i in 0..size {
            let ctx = Ctx { node: nodes[i], pos: i + 1, size };
            let keep = if boolean {
                self.eval_bool(predicate, ctx)?
            } else {
                match self.eval(predicate, ctx)? {
                    Val::Num(n) => n == (i + 1) as f64,
                    other => Self::to_bool(&other),
                }
            };
            if keep {
                nodes[kept] = nodes[i];
                kept += 1;
            }
        }
        nodes.truncate(kept);
        Ok(())
    }

    #[inline]
    fn name_matches(&self, qname: &str, test_qname: &str, local_start: usize) -> bool {
        if self.doc.ignores_namespaces() {
            // Stored names have no prefix
            qname == &test_qname[local_start..]
        } else {
            qname == test_qname
        }
    }

    #[inline]
    fn matches_node(&self, test: &NodeTest, id: NodeId) -> bool {
        let kind = self.doc.kind(id);
        match test {
            NodeTest::Node => true,
            NodeTest::Text => kind == NodeKind::Text,
            NodeTest::Comment => kind == NodeKind::Comment,
            NodeTest::ProcessingInstruction(target) => {
                kind == NodeKind::ProcessingInstruction && target.as_ref().is_none_or(|t| self.doc.name(id) == t)
            }
            NodeTest::Any => kind == NodeKind::Element,
            NodeTest::Name { qname, local_start } => {
                kind == NodeKind::Element && self.name_matches(self.doc.name(id), qname, *local_start)
            }
            NodeTest::Prefix(prefix) => {
                kind == NodeKind::Element
                    && (self.doc.ignores_namespaces() || prefix_part(self.doc.name(id)) == Some(prefix))
            }
        }
    }

    #[inline]
    fn matches_attribute(&self, test: &NodeTest, index: u32) -> bool {
        match test {
            NodeTest::Node | NodeTest::Any => true,
            NodeTest::Name { qname, local_start } => {
                self.name_matches(self.doc.attribute_name(index), qname, *local_start)
            }
            NodeTest::Prefix(prefix) => {
                self.doc.ignores_namespaces() || prefix_part(self.doc.attribute_name(index)) == Some(prefix)
            }
            _ => false,
        }
    }

    /// Calls `f` for the nodes of an axis that pass the node test, in axis order (reverse document order for
    /// reverse axes). Returns true as soon as `f` does.
    fn visit_axis<F: FnMut(XNode) -> bool>(&self, node: XNode, axis: Axis, test: &NodeTest, f: &mut F) -> bool {
        let doc = self.doc;
        macro_rules! visit {
            ($id:expr) => {{
                let id = $id;
                if self.matches_node(test, id) && f(XNode::Node(id)) {
                    return true;
                }
            }};
        }
        match axis {
            Axis::SelfNode => match node {
                XNode::Node(id) => visit!(id),
                XNode::Attribute(_, index) => {
                    if self.matches_attribute(test, index) && f(node) {
                        return true;
                    }
                }
            },
            Axis::Child => {
                if let XNode::Node(id) = node {
                    let mut child = doc.first_child(id);
                    while let Some(c) = child {
                        visit!(c);
                        child = doc.next_sibling(c);
                    }
                }
            }
            Axis::Descendant | Axis::DescendantOrSelf => {
                if axis == Axis::DescendantOrSelf && self.visit_axis(node, Axis::SelfNode, test, f) {
                    return true;
                }
                if let XNode::Node(id) = node {
                    for i in id.0 + 1..doc.subtree_end(id) {
                        visit!(NodeId(i));
                    }
                }
            }
            Axis::Parent => match node {
                XNode::Node(id) => {
                    if let Some(parent) = doc.parent(id) {
                        visit!(parent);
                    }
                }
                XNode::Attribute(owner, _) => visit!(owner),
            },
            Axis::Ancestor | Axis::AncestorOrSelf => {
                if axis == Axis::AncestorOrSelf && self.visit_axis(node, Axis::SelfNode, test, f) {
                    return true;
                }
                let mut current = match node {
                    XNode::Node(id) => doc.parent(id),
                    XNode::Attribute(owner, _) => Some(owner),
                };
                while let Some(id) = current {
                    visit!(id);
                    current = doc.parent(id);
                }
            }
            Axis::FollowingSibling => {
                if let XNode::Node(id) = node {
                    let mut sibling = doc.next_sibling(id);
                    while let Some(s) = sibling {
                        visit!(s);
                        sibling = doc.next_sibling(s);
                    }
                }
            }
            Axis::PrecedingSibling => {
                if let XNode::Node(id) = node {
                    let mut sibling = doc.previous_sibling(id);
                    while let Some(s) = sibling {
                        visit!(s);
                        sibling = doc.previous_sibling(s);
                    }
                }
            }
            Axis::Following => {
                for i in self.following_start(node)..doc.node_count() as u32 {
                    visit!(NodeId(i));
                }
            }
            Axis::Preceding => {
                let anchor = preceding_anchor(node);
                // Nodes before the anchor whose subtree ends before it; the others are ancestors
                for i in (1..anchor).rev() {
                    if doc.subtree_end(NodeId(i)) <= anchor {
                        visit!(NodeId(i));
                    }
                }
            }
            Axis::Attribute => {
                if let XNode::Node(id) = node {
                    if doc.kind(id) == NodeKind::Element {
                        for index in doc.attribute_indices(id) {
                            if self.matches_attribute(test, index) && f(XNode::Attribute(id, index)) {
                                return true;
                            }
                        }
                    }
                }
            }
            Axis::Namespace => {}
        }
        false
    }

    fn eval_compare(&self, op: CmpOp, a: &'a Expr, b: &'a Expr, ctx: Ctx) -> Result<bool, String> {
        // Stream a path against a non-node-set operand instead of materializing it
        if let Expr::Path(path) = a {
            if static_kind(b) != Kind::Nodes {
                let other = self.eval(b, ctx)?;
                return self.compare_path(op, path, other, ctx);
            }
        }
        if let Expr::Path(path) = b {
            if static_kind(a) != Kind::Nodes {
                let other = self.eval(a, ctx)?;
                return self.compare_path(op.flip(), path, other, ctx);
            }
        }
        let a = self.eval(a, ctx)?;
        let b = self.eval(b, ctx)?;
        Ok(self.compare_values(op, a, b))
    }

    /// `path op other`.
    fn compare_path(&self, op: CmpOp, path: &'a LocationPath, other: Val<'a>, ctx: Ctx) -> Result<bool, String> {
        match other {
            Val::Bool(b) => Ok(cmp_bool(op, self.path_any(path, ctx, &mut |_| true)?, b)),
            Val::Nodes(nodes) => Ok(self.compare_values(op, Val::Nodes(self.eval_path(path, ctx)?), Val::Nodes(nodes))),
            Val::Num(n) => self.path_any(path, ctx, &mut |node| self.compare_node(op, node, &Scalar::Num(n))),
            Val::Str(s) => {
                let scalar = Scalar::Str(&s, string_to_number(&s));
                self.path_any(path, ctx, &mut |node| self.compare_node(op, node, &scalar))
            }
        }
    }

    /// `node op scalar`.
    fn compare_node(&self, op: CmpOp, node: XNode, scalar: &Scalar<'_>) -> bool {
        let value = node_str(self.doc, node);
        match (scalar, op) {
            (Scalar::Num(n), _) => cmp_num(op, string_to_number(&value), *n),
            (Scalar::Str(s, _), CmpOp::Eq) => value == *s,
            (Scalar::Str(s, _), CmpOp::Neq) => value != *s,
            (Scalar::Str(_, n), _) => cmp_num(op, string_to_number(&value), *n),
        }
    }

    fn compare_values(&self, op: CmpOp, a: Val<'a>, b: Val<'a>) -> bool {
        match (a, b) {
            (Val::Nodes(a), Val::Nodes(b)) => self.compare_sets(op, &a, &b),
            (Val::Nodes(a), Val::Bool(b)) => cmp_bool(op, !a.is_empty(), b),
            (Val::Bool(a), Val::Nodes(b)) => cmp_bool(op, a, !b.is_empty()),
            (Val::Nodes(nodes), other) => self.compare_set_scalar(op, &nodes, &other),
            (other, Val::Nodes(nodes)) => self.compare_set_scalar(op.flip(), &nodes, &other),
            (a, b) => {
                let equality = matches!(op, CmpOp::Eq | CmpOp::Neq);
                if equality && (matches!(a, Val::Bool(_)) || matches!(b, Val::Bool(_))) {
                    cmp_bool(op, Self::to_bool(&a), Self::to_bool(&b))
                } else if equality && !matches!(a, Val::Num(_)) && !matches!(b, Val::Num(_)) {
                    let (a, b) = (self.to_str(a), self.to_str(b));
                    (a == b) == (op == CmpOp::Eq)
                } else {
                    cmp_num(op, self.to_num(a), self.to_num(b))
                }
            }
        }
    }

    fn compare_set_scalar(&self, op: CmpOp, nodes: &[XNode], other: &Val<'a>) -> bool {
        let scalar = match other {
            Val::Num(n) => Scalar::Num(*n),
            Val::Str(s) => Scalar::Str(s, string_to_number(s)),
            _ => unreachable!("booleans and node-sets are compared separately"),
        };
        nodes.iter().any(|&node| self.compare_node(op, node, &scalar))
    }

    fn compare_sets(&self, op: CmpOp, a: &[XNode], b: &[XNode]) -> bool {
        if a.is_empty() || b.is_empty() {
            return false;
        }
        match op {
            CmpOp::Eq => {
                let b_values: Vec<Cow<'_, str>> = b.iter().map(|&n| node_str(self.doc, n)).collect();
                if b_values.len() > 16 {
                    let set: HashSet<&str> = b_values.iter().map(|s| s.as_ref()).collect();
                    a.iter().any(|&n| set.contains(node_str(self.doc, n).as_ref()))
                } else {
                    a.iter().any(|&n| b_values.contains(&node_str(self.doc, n)))
                }
            }
            CmpOp::Neq => {
                // Some pair differs unless every value of both sets is the same string
                let first = node_str(self.doc, a[0]);
                a.iter().chain(b).any(|&n| node_str(self.doc, n) != first)
            }
            _ => {
                let range = |nodes: &[XNode]| {
                    let mut min = f64::INFINITY;
                    let mut max = f64::NEG_INFINITY;
                    let mut any = false;
                    for &n in nodes {
                        let v = string_to_number(&node_str(self.doc, n));
                        if !v.is_nan() {
                            any = true;
                            min = min.min(v);
                            max = max.max(v);
                        }
                    }
                    any.then_some((min, max))
                };
                let (Some((a_min, a_max)), Some((b_min, b_max))) = (range(a), range(b)) else { return false };
                match op {
                    CmpOp::Lt | CmpOp::Le => cmp_num(op, a_min, b_max),
                    _ => cmp_num(op, a_max, b_min),
                }
            }
        }
    }

    fn call(&self, func: Func, args: &'a [Expr], ctx: Ctx) -> Result<Val<'a>, String> {
        let doc = self.doc;
        Ok(match func {
            Func::Last => Val::Num(ctx.size as f64),
            Func::Position => Val::Num(ctx.pos as f64),
            Func::Count => match &args[0] {
                Expr::Path(path) if path.absolute => Val::Num(self.absolute_path(path)?.len() as f64),
                arg => Val::Num(self.eval_nodes(arg, ctx, "count()")?.len() as f64),
            },
            Func::Id => {
                self.eval(&args[0], ctx)?;
                Val::Nodes(Vec::new())
            }
            Func::LocalName | Func::Name | Func::NamespaceUri => {
                let name = match func {
                    Func::LocalName => "local-name()",
                    Func::Name => "name()",
                    _ => "namespace-uri()",
                };
                let Some(node) = self.node_arg(args, ctx, name)? else { return Ok(Val::Str(Cow::Borrowed(""))) };
                let value: &'a str = match (func, node) {
                    (Func::NamespaceUri, XNode::Node(id)) => doc.namespace_uri(id).unwrap_or(""),
                    (Func::NamespaceUri, XNode::Attribute(_, index)) => {
                        doc.attribute_namespace_uri(index).unwrap_or("")
                    }
                    (Func::LocalName, XNode::Node(id)) => doc.local_name(id),
                    (Func::LocalName, XNode::Attribute(_, index)) => local_part(doc.attribute_name(index)),
                    (_, XNode::Node(id)) => doc.name(id),
                    (_, XNode::Attribute(_, index)) => doc.attribute_name(index),
                };
                Val::Str(Cow::Borrowed(value))
            }
            Func::String => Val::Str(self.string_arg(args, ctx)?),
            Func::Concat => {
                let mut out = String::new();
                for arg in args {
                    out.push_str(&self.eval_string(arg, ctx)?);
                }
                Val::Str(Cow::Owned(out))
            }
            Func::StartsWith | Func::EndsWith | Func::Contains => {
                let s = self.eval_string(&args[0], ctx)?;
                let t = self.eval_string(&args[1], ctx)?;
                Val::Bool(match func {
                    Func::StartsWith => s.starts_with(t.as_ref()),
                    Func::EndsWith => s.ends_with(t.as_ref()),
                    _ => s.contains(t.as_ref()),
                })
            }
            Func::SubstringBefore | Func::SubstringAfter => {
                let s = self.eval_string(&args[0], ctx)?;
                let t = self.eval_string(&args[1], ctx)?;
                let result = match s.find(t.as_ref()) {
                    None => Cow::Borrowed(""),
                    Some(at) => {
                        let range = if func == Func::SubstringBefore { 0..at } else { at + t.len()..s.len() };
                        match s {
                            Cow::Borrowed(b) => Cow::Borrowed(&b[range]),
                            Cow::Owned(o) => Cow::Owned(o[range].to_string()),
                        }
                    }
                };
                Val::Str(result)
            }
            Func::Substring => {
                let s = self.eval_string(&args[0], ctx)?;
                let start = xpath_round(self.eval_number(&args[1], ctx)?);
                let end = match args.get(2) {
                    Some(len) => start + xpath_round(self.eval_number(len, ctx)?),
                    None => f64::INFINITY,
                };
                let mut out = String::new();
                for (i, c) in s.chars().enumerate() {
                    let position = (i + 1) as f64;
                    // Comparisons with NaN are false, so a NaN bound selects nothing
                    if position < end {
                        if position >= start {
                            out.push(c);
                        }
                    } else {
                        break;
                    }
                }
                Val::Str(Cow::Owned(out))
            }
            Func::StringLength => Val::Num(self.string_arg(args, ctx)?.chars().count() as f64),
            Func::NormalizeSpace => {
                let s = self.string_arg(args, ctx)?;
                let mut out = String::with_capacity(s.len());
                for word in s.split(is_xml_space).filter(|w| !w.is_empty()) {
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(word);
                }
                Val::Str(Cow::Owned(out))
            }
            Func::Translate => {
                let s = self.eval_string(&args[0], ctx)?;
                let from: Vec<char> = self.eval_string(&args[1], ctx)?.chars().collect();
                let to: Vec<char> = self.eval_string(&args[2], ctx)?.chars().collect();
                let out: String = s
                    .chars()
                    .filter_map(|c| match from.iter().position(|&f| f == c) {
                        Some(k) => to.get(k).copied(),
                        None => Some(c),
                    })
                    .collect();
                Val::Str(Cow::Owned(out))
            }
            Func::LowerCase => Val::Str(Cow::Owned(self.eval_string(&args[0], ctx)?.to_lowercase())),
            Func::UpperCase => Val::Str(Cow::Owned(self.eval_string(&args[0], ctx)?.to_uppercase())),
            Func::Boolean => Val::Bool(self.eval_bool(&args[0], ctx)?),
            Func::Not => Val::Bool(!self.eval_bool(&args[0], ctx)?),
            Func::True => Val::Bool(true),
            Func::False => Val::Bool(false),
            Func::Lang => {
                let wanted = self.eval_string(&args[0], ctx)?;
                Val::Bool(self.lang_matches(ctx.node, &wanted))
            }
            Func::Number => match args.first() {
                Some(arg) => Val::Num(self.eval_number(arg, ctx)?),
                None => Val::Num(string_to_number(&node_str(doc, ctx.node))),
            },
            Func::Sum => {
                let nodes = self.eval_nodes(&args[0], ctx, "sum()")?;
                Val::Num(nodes.iter().map(|&n| string_to_number(&node_str(doc, n))).sum())
            }
            Func::Floor => Val::Num(self.eval_number(&args[0], ctx)?.floor()),
            Func::Ceiling => Val::Num(self.eval_number(&args[0], ctx)?.ceil()),
            Func::Round => Val::Num(xpath_round(self.eval_number(&args[0], ctx)?)),
        })
    }

    fn lang_matches(&self, node: XNode, wanted: &str) -> bool {
        let doc = self.doc;
        let mut current = Some(match node {
            XNode::Node(id) => id,
            XNode::Attribute(owner, _) => owner,
        });
        while let Some(id) = current {
            if doc.kind(id) == NodeKind::Element {
                let lang = doc
                    .attributes(id)
                    .find(|(name, _)| *name == "xml:lang" || (doc.ignores_namespaces() && *name == "lang"));
                if let Some((_, value)) = lang {
                    let (value, wanted) = (value.as_bytes(), wanted.as_bytes());
                    return value.len() >= wanted.len()
                        && value[..wanted.len()].eq_ignore_ascii_case(wanted)
                        && (value.len() == wanted.len() || value[wanted.len()] == b'-');
                }
            }
            current = doc.parent(id);
        }
        false
    }
}

/// The node the preceding axis looks back from.
fn preceding_anchor(node: XNode) -> u32 {
    match node {
        XNode::Node(id) => id.0,
        XNode::Attribute(owner, _) => owner.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dom::ParseOptions;

    const DOC: &str = r#"<?xml version="1.0"?>
<library xml:lang="en-GB">
  <!-- the shelf -->
  <book id="b1" year="1990" price="10">
    <title>Alpha</title>
    <author>Ann</author>
    <author>Bob</author>
  </book>
  <book id="b2" year="2005" price="25.5">
    <title lang="fr">Beta</title>
    <author>Cid</author>
  </book>
  <?render fast?>
  <magazine id="m1"><title>Gamma</title></magazine>
  <book id="b3" year="2020" price="7"><title>Delta</title></book>
</library>"#;

    fn doc() -> Document {
        Document::parse(DOC.as_bytes(), &ParseOptions::default()).unwrap()
    }

    fn parse(xml: &str) -> Document {
        Document::parse(xml.as_bytes(), &ParseOptions::default()).unwrap()
    }

    fn eval(doc: &Document, expr: &str) -> XValue {
        XPath::compile(expr)
            .unwrap_or_else(|e| panic!("{expr}: {e}"))
            .evaluate(doc, doc.root())
            .unwrap_or_else(|e| panic!("{expr}: {e}"))
    }

    fn s(doc: &Document, expr: &str) -> String {
        to_string(&eval(doc, expr), doc)
    }

    fn n(doc: &Document, expr: &str) -> f64 {
        to_number(&eval(doc, expr), doc)
    }

    fn b(doc: &Document, expr: &str) -> bool {
        let value = to_boolean(&eval(doc, expr));
        let compiled = XPath::compile(expr).unwrap();
        assert_eq!(compiled.evaluate_boolean(doc, doc.root()).unwrap(), value, "{expr}");
        value
    }

    fn node_set(doc: &Document, expr: &str) -> Vec<XNode> {
        match eval(doc, expr) {
            XValue::NodeSet(nodes) => {
                let mut sorted = nodes.clone();
                sorted.sort();
                sorted.dedup();
                assert_eq!(sorted, nodes, "{expr} is not in document order");
                nodes
            }
            other => panic!("{expr} returned {other:?}"),
        }
    }

    /// The string-values of a node-set, joined with `|`.
    fn strings(doc: &Document, expr: &str) -> String {
        node_set(doc, expr).iter().map(|n| string_of(doc, n)).collect::<Vec<_>>().join("|")
    }

    /// The names (elements, PIs, attributes as `@name`) or kinds of a node-set.
    fn names(doc: &Document, expr: &str) -> String {
        node_set(doc, expr)
            .iter()
            .map(|node| match *node {
                XNode::Attribute(_, index) => format!("@{}", doc.attribute_name(index)),
                XNode::Node(id) => match doc.kind(id) {
                    NodeKind::Document => "/".to_string(),
                    NodeKind::Element | NodeKind::ProcessingInstruction => doc.name(id).to_string(),
                    NodeKind::Text => format!("'{}'", doc.text(id)),
                    NodeKind::Comment => "#comment".to_string(),
                },
            })
            .collect::<Vec<_>>()
            .join(",")
    }

    fn runtime_error(doc: &Document, expr: &str) -> bool {
        XPath::compile(expr).unwrap().evaluate(doc, doc.root()).is_err()
    }

    #[test]
    fn location_paths() {
        let d = doc();
        assert_eq!(names(&d, "/"), "/");
        assert_eq!(names(&d, "/library"), "library");
        assert_eq!(names(&d, "/*"), "library");
        assert_eq!(names(&d, "library/book"), "book,book,book");
        assert_eq!(strings(&d, "/library/book/title"), "Alpha|Beta|Delta");
        assert_eq!(strings(&d, "//title"), "Alpha|Beta|Gamma|Delta");
        assert_eq!(strings(&d, "//book//text()"), "Alpha|Ann|Bob|Beta|Cid|Delta");
        assert_eq!(strings(&d, "/library/*/title/.."), strings(&d, "/library/*"));
        assert_eq!(names(&d, "//title/../.."), "library");
        assert_eq!(strings(&d, "/library/book[1]/./author"), "Ann|Bob");
        assert_eq!(names(&d, "/library/node()"), "#comment,book,book,render,magazine,book");
        assert_eq!(names(&d, "//comment()"), "#comment");
        assert_eq!(names(&d, "//processing-instruction()"), "render");
        assert_eq!(names(&d, "//processing-instruction('render')"), "render");
        assert_eq!(names(&d, "//processing-instruction(\"other\")"), "");
        assert_eq!(names(&d, "//nothing"), "");
        assert_eq!(names(&d, "/library/book/@id"), "@id,@id,@id");
        assert_eq!(strings(&d, "//@id"), "b1|b2|m1|b3");
        assert_eq!(names(&d, "//book[1]/@*"), "@id,@year,@price");
        assert_eq!(names(&d, "/descendant::title[@lang]/attribute::node()"), "@lang");
        assert_eq!(names(&d, "//@id/.."), "book,book,magazine,book");
        // Relative to an element context
        let books = XPath::compile("book").unwrap();
        let XValue::NodeSet(found) = books.evaluate(&d, d.document_element()).unwrap() else { panic!() };
        assert_eq!(found.len(), 3);
        let XNode::Node(second) = found[1] else { panic!() };
        let title = XPath::compile("string(title)").unwrap();
        assert_eq!(title.evaluate(&d, second).unwrap(), XValue::String("Beta".into()));
        // Relative to an attribute context
        let XValue::NodeSet(ids) = XPath::compile("@id").unwrap().evaluate(&d, second).unwrap() else { panic!() };
        let from_attribute = XPath::compile("../title | /library/@xml:lang").unwrap();
        let XValue::NodeSet(found) = from_attribute.evaluate_node(&d, ids[0]).unwrap() else { panic!() };
        assert_eq!(found.len(), 2);
        assert_eq!(string_of(&d, &found[0]), "en-GB");
        assert_eq!(string_of(&d, &found[1]), "Beta");
        assert_eq!(XPath::compile(".").unwrap().evaluate_node(&d, ids[0]).unwrap(), XValue::NodeSet(ids));
    }

    #[test]
    fn axes() {
        let d = parse("<r><a><a1/><a2><x/></a2></a><b><b1/><b2/><b3/></b><c><c1 k='v'/></c></r>");
        assert_eq!(names(&d, "//b/child::*"), "b1,b2,b3");
        assert_eq!(names(&d, "//a/descendant::*"), "a1,a2,x");
        assert_eq!(names(&d, "//a/descendant-or-self::*"), "a,a1,a2,x");
        assert_eq!(names(&d, "//x/parent::*"), "a2");
        assert_eq!(names(&d, "/parent::node()"), "");
        assert_eq!(names(&d, "//x/ancestor::*"), "r,a,a2");
        assert_eq!(names(&d, "//x/ancestor::node()"), "/,r,a,a2");
        assert_eq!(names(&d, "//x/ancestor-or-self::*"), "r,a,a2,x");
        assert_eq!(names(&d, "//b2/following-sibling::*"), "b3");
        assert_eq!(names(&d, "//b2/preceding-sibling::*"), "b1");
        assert_eq!(names(&d, "//b2/following::*"), "b3,c,c1");
        assert_eq!(names(&d, "//b2/preceding::*"), "a,a1,a2,x,b1");
        assert_eq!(names(&d, "//b/self::b"), "b");
        assert_eq!(names(&d, "//b/self::c"), "");
        assert_eq!(names(&d, "//c1/attribute::k"), "@k");
        assert_eq!(names(&d, "//c1/namespace::*"), "");
        // From an attribute
        assert_eq!(names(&d, "//@k/parent::*"), "c1");
        assert_eq!(names(&d, "//@k/ancestor::*"), "r,c,c1");
        assert_eq!(names(&d, "//@k/ancestor-or-self::node()"), "/,r,c,c1,@k");
        assert_eq!(names(&d, "//@k/self::node()"), "@k");
        assert_eq!(names(&d, "//@k/self::*"), "@k");
        assert_eq!(names(&d, "//@k/self::k"), "@k");
        assert_eq!(names(&d, "//@k/self::text()"), "");
        assert_eq!(names(&d, "//@k/child::node()"), "");
        assert_eq!(names(&d, "//@k/@*"), "");
        assert_eq!(names(&d, "//@k/following-sibling::node()"), "");
        assert_eq!(names(&d, "//@k/preceding::*"), "a,a1,a2,x,b,b1,b2,b3");
        assert_eq!(names(&d, "//a2/following::*"), "b,b1,b2,b3,c,c1");
        assert_eq!(names(&d, "//b/@*/following::*"), "");
        assert_eq!(names(&d, "//c1/@k/following::node()"), "");
        assert_eq!(names(&d, "//c/@*"), "");
        assert_eq!(names(&d, "//@k/descendant-or-self::node()"), "@k");
        assert_eq!(names(&d, "//@k/descendant::node()"), "");
        // The principal node type of the attribute axis is attribute, of the others element
        assert_eq!(names(&d, "//c1/@*"), "@k");
        assert_eq!(names(&d, "//c/node()"), "c1");
        // Axis results are deduplicated and in document order
        assert_eq!(names(&d, "//*/parent::*"), "r,a,a2,b,c");
        assert_eq!(names(&d, "//*/ancestor::*"), "r,a,a2,b,c");
        assert_eq!(names(&d, "//b/*/following-sibling::*"), "b2,b3");
        assert_eq!(names(&d, "//b/*/preceding::*"), "a,a1,a2,x,b1,b2");
        assert_eq!(names(&d, "//b/*/preceding-sibling::*"), "b1,b2");
        assert_eq!(names(&d, "//a//*"), "a1,a2,x");
        assert_eq!(names(&d, "//*//*"), "a,a1,a2,x,b,b1,b2,b3,c,c1");
        assert_eq!(names(&d, "//a/descendant-or-self::node()/descendant-or-self::*"), "a,a1,a2,x");
        assert_eq!(names(&d, "//a2/following::* | //a2/preceding::*"), "a1,b,b1,b2,b3,c,c1");
    }

    #[test]
    fn following_and_preceding_of_many() {
        let d = parse("<r><a x='1'><b/><c/></a><d><e/></d><f/></r>");
        assert_eq!(names(&d, "(//b|//e)/following::*"), "c,d,e,f");
        assert_eq!(names(&d, "//*/following::*"), "c,d,e,f");
        assert_eq!(names(&d, "//@x/following::*"), "b,c,d,e,f");
        assert_eq!(names(&d, "(//b|//c|//e)/preceding::*"), "a,b,c");
        assert_eq!(names(&d, "(//e|//@x)/preceding::*"), "a,b,c");
        assert_eq!(names(&d, "(//b|//e)/following::*[1]"), "c,f");
    }

    #[test]
    fn absolute_paths_in_predicates() {
        let d = parse("<r><a>1</a><a>2</a><b>2</b><c><a>2</a></c></r>");
        assert_eq!(names(&d, "//a[. = /r/b]"), "a,a");
        assert_eq!(names(&d, "//*[count(/r/a) = 2][not(self::r)][. = /r/a[2]]"), "a,b,c,a");
        assert_eq!(names(&d, "/r/*[/r/c/a = .]"), "a,b,c");
    }

    #[test]
    fn positional_predicates() {
        let d = parse("<r><s><a>1</a><a>2</a><a>3</a></s><s><a>4</a><a>5</a></s><t><a>6</a></t></r>");
        // `//a[2]` is the second a child of each parent, `(//a)[2]` the second a in the document
        assert_eq!(strings(&d, "//a[2]"), "2|5");
        assert_eq!(strings(&d, "(//a)[2]"), "2");
        assert_eq!(strings(&d, "(//a)[last()]"), "6");
        assert_eq!(strings(&d, "//a[last()]"), "3|5|6");
        assert_eq!(strings(&d, "//a[position() = last() - 1]"), "2|4");
        assert_eq!(strings(&d, "//a[position() > 1]"), "2|3|5");
        assert_eq!(strings(&d, "//s/a[1]"), "1|4");
        assert_eq!(strings(&d, "//s[2]/a"), "4|5");
        assert_eq!(strings(&d, "/r/*[a = 6]/a"), "6");
        assert_eq!(strings(&d, "//a[. > 2][1]"), "3|4|6");
        assert_eq!(strings(&d, "(//a[. > 2])[1]"), "3");
        assert_eq!(strings(&d, "//a[2.5]"), "");
        assert_eq!(strings(&d, "//a[0]"), "");
        assert_eq!(strings(&d, "//a[-1]"), "");
        assert_eq!(strings(&d, "//a[1 + 1]"), "2|5");
        assert_eq!(strings(&d, "//a[number('2')]"), "2|5");
        assert_eq!(strings(&d, "//a['non-empty string']"), "1|2|3|4|5|6");
        assert_eq!(strings(&d, "//a['']"), "");
        assert_eq!(strings(&d, "//a[true()][2]"), "2|5");
        assert_eq!(strings(&d, "/descendant::a[2]"), "2");
        assert_eq!(strings(&d, "/descendant::a[last()]"), "6");
        assert_eq!(strings(&d, "/descendant::a[position() mod 2 = 0]"), "2|4|6");
        // Reverse axes count proximity positions from the context node outward
        assert_eq!(strings(&d, "//a[. = 3]/preceding-sibling::a[1]"), "2");
        assert_eq!(strings(&d, "//a[. = 3]/preceding-sibling::a[last()]"), "1");
        assert_eq!(strings(&d, "//a[. = 3]/preceding-sibling::a[position() = 2]"), "1");
        assert_eq!(strings(&d, "//a[. = 5]/preceding::a[1]"), "4");
        assert_eq!(strings(&d, "//a[. = 5]/preceding::a[2]"), "3");
        assert_eq!(names(&d, "//a[. = 5]/ancestor::*[1]"), "s");
        assert_eq!(names(&d, "//a[. = 5]/ancestor::*[2]"), "r");
        assert_eq!(names(&d, "//a[. = 5]/ancestor-or-self::*[1]"), "a");
        assert_eq!(strings(&d, "//a[. = 5]/preceding::a[position() < 3]"), "3|4");
        assert_eq!(strings(&d, "//a[. = 5]/preceding::a[1][. = 4]"), "4");
        assert_eq!(strings(&d, "//a[. = 5]/preceding::a[. < 4][1]"), "3");
        // Forward axes
        assert_eq!(strings(&d, "//a[. = 1]/following::a[2]"), "3");
        assert_eq!(strings(&d, "//a[. = 1]/following-sibling::a[last()]"), "3");
        // A filter predicate counts in document order, even after a reverse axis
        assert_eq!(strings(&d, "(//a[. = 5]/preceding::a)[1]"), "1");
        assert_eq!(n(&d, "count(//a[. = 5]/preceding::a)"), 4.0);
        // Predicates with nested paths and their own positions
        assert_eq!(names(&d, "//*[a[2]]"), "s,s");
        assert_eq!(names(&d, "//*[count(a) = 1]"), "t");
        assert_eq!(names(&d, "/r/*[last()]"), "t");
        assert_eq!(strings(&d, "//s[a[last()] = 5]/a[1]"), "4");
    }

    #[test]
    fn comparisons() {
        let d = parse("<r><x>1</x><x>2</x><x>3</x><y>3</y><y>4</y><z>a</z><z>b</z><e/></r>");
        // node-set vs node-set: some pair satisfies the comparison
        assert!(b(&d, "//x = //y"));
        assert!(b(&d, "//x != //y"));
        assert!(b(&d, "//x < //y"));
        assert!(!b(&d, "//x > //y"));
        assert!(b(&d, "//x >= //y"));
        assert!(!b(&d, "//y <= //x[1]"));
        assert!(!b(&d, "//x = //z"));
        assert!(b(&d, "//x != //z"));
        assert!(!b(&d, "//x = //nothing"));
        assert!(!b(&d, "//x != //nothing"));
        assert!(!b(&d, "//y[1] != //x[3]"));
        assert!(!b(&d, "//z < //z"));
        // node-set vs number and string
        assert!(b(&d, "//x = 2"));
        assert!(b(&d, "2 = //x"));
        assert!(b(&d, "//x != 2"));
        assert!(!b(&d, "//x > 3"));
        assert!(b(&d, "3 > //x"));
        assert!(b(&d, "//x < 2"));
        assert!(!b(&d, "2 < //x[1]"));
        assert!(b(&d, "//z = 'b'"));
        assert!(b(&d, "'a' = //z"));
        assert!(!b(&d, "//z = 'c'"));
        assert!(b(&d, "//x <= '1'"));
        assert!(!b(&d, "//nothing = 'x'"));
        assert!(!b(&d, "//nothing != 'x'"));
        assert!(b(&d, "//e = ''"));
        // node-set vs boolean converts the node-set
        assert!(b(&d, "//x = true()"));
        assert!(b(&d, "//nothing = false()"));
        assert!(b(&d, "true() = //z"));
        assert!(b(&d, "//nothing < true()"));
        // Materialized node-sets (from filters and unions) behave the same
        assert!(b(&d, "(//x)[2] = 2"));
        assert!(b(&d, "2 = (//x)[2]"));
        assert!(b(&d, "3 > (//x)[2]"));
        assert!(!b(&d, "(//x)[2] > 3"));
        assert!(b(&d, "(//x | //y) = 4"));
        assert!(b(&d, "(//z) = true()"));
        assert!(b(&d, "(//z)[1] = //z"));
        // Scalars
        assert!(b(&d, "1 = 1.0"));
        assert!(b(&d, "'1' = 1"));
        assert!(!b(&d, "'1.0' = '1'"));
        assert!(b(&d, "'1.0' = 1"));
        assert!(b(&d, "true() = 'x'"));
        assert!(b(&d, "false() = ''"));
        assert!(b(&d, "true() = 2"));
        assert!(b(&d, "true() > false()"));
        assert!(!b(&d, "'2' > '10'"));
        assert!(b(&d, "'abc' != 'abd'"));
        assert!(!b(&d, "'abc' < 'abd'"));
        assert!(!b(&d, "number('x') = number('x')"));
        assert!(b(&d, "number('x') != number('x')"));
        assert!(b(&d, "1 < 2 = true()"));
        // Comparison is left-associative: (3 > 2) > 1 is true() > 1, false
        assert!(!b(&d, "3 > 2 > 1"));
    }

    #[test]
    fn boolean_operators() {
        let d = doc();
        assert!(b(&d, "true() and not(false())"));
        assert!(b(&d, "false() or 1"));
        assert!(!b(&d, "0 or ''"));
        assert!(b(&d, "//book and //magazine"));
        assert!(!b(&d, "//book and //newspaper"));
        assert!(b(&d, "boolean(//book[@year > 2000])"));
        assert!(!b(&d, "boolean(0 div 0)"));
        assert!(b(&d, "boolean(-1)"));
        assert!(b(&d, "not(//newspaper)"));
        assert!(!b(&d, "not(/library)"));
        assert_eq!(strings(&d, "//book[@year > 2000 and @price < 20]/title"), "Delta");
        assert_eq!(strings(&d, "//book[@year < 2000 or @price < 8]/title"), "Alpha|Delta");
        assert_eq!(strings(&d, "//book[not(@year = 2005)]/@id"), "b1|b3");
        assert_eq!(strings(&d, "//*[@id = 'm1']/title"), "Gamma");
        assert_eq!(strings(&d, "//book[author = 'Bob']/title"), "Alpha");
        assert_eq!(strings(&d, "//book[author != 'Bob']/title"), "Alpha|Beta");
        assert_eq!(strings(&d, "//book[@missing]/title"), "");
        let compiled = XPath::compile("//book[@id = 'b2']").unwrap();
        assert!(compiled.evaluate_boolean(&d, d.root()).unwrap());
        assert!(compiled.returns_node_set());
        assert!(!XPath::compile("count(//book)").unwrap().returns_node_set());
    }

    #[test]
    fn arithmetic_and_numbers() {
        let d = doc();
        assert_eq!(n(&d, "1 + 2 * 3"), 7.0);
        assert_eq!(n(&d, "(1 + 2) * 3"), 9.0);
        assert_eq!(n(&d, "7 mod 3"), 1.0);
        assert_eq!(n(&d, "-7 mod 3"), -1.0);
        assert_eq!(n(&d, "7 mod -3"), 1.0);
        assert_eq!(n(&d, "7 div 2"), 3.5);
        assert_eq!(n(&d, "--3"), 3.0);
        assert_eq!(n(&d, "1 - -1"), 2.0);
        assert_eq!(n(&d, "3-1"), 2.0);
        assert_eq!(n(&d, ".5 + 1."), 1.5);
        assert_eq!(n(&d, "- count(//book) + 1"), -2.0);
        assert_eq!(n(&d, "count(//book) * 2"), 6.0);
        assert_eq!(n(&d, "sum(//book/@price)"), 42.5);
        assert_eq!(n(&d, "sum(//nothing)"), 0.0);
        assert!(n(&d, "sum(//title)").is_nan());
        assert_eq!(n(&d, "//book[2]/@year - //book[1]/@year"), 15.0);
        assert_eq!(n(&d, "number(//book/@year)"), 1990.0);
        assert_eq!(n(&d, "number(' 12.5 ')"), 12.5);
        assert_eq!(n(&d, "number('-3')"), -3.0);
        for nan in ["number('')", "number('1e3')", "number('+1')", "number('1 2')", "number('-')", "number('.')"] {
            assert!(n(&d, nan).is_nan(), "{nan}");
        }
        assert!(n(&d, "number(//nothing)").is_nan());
        assert_eq!(n(&d, "number(true())"), 1.0);
        assert_eq!(n(&d, "floor(2.7)"), 2.0);
        assert_eq!(n(&d, "floor(-2.5)"), -3.0);
        assert_eq!(n(&d, "ceiling(2.1)"), 3.0);
        assert_eq!(n(&d, "ceiling(-2.5)"), -2.0);
        assert_eq!(n(&d, "round(2.5)"), 3.0);
        assert_eq!(n(&d, "round(-2.5)"), -2.0);
        assert_eq!(n(&d, "round(2.4999)"), 2.0);
        assert!(n(&d, "round(-0.4)").is_sign_negative());
        assert!(n(&d, "round(0 div 0)").is_nan());
        assert_eq!(n(&d, "round(1 div 0)"), f64::INFINITY);
        assert_eq!(n(&d, "string-length(//book[1]/title)"), 5.0);
        // Number to string
        assert_eq!(s(&d, "1 div 0"), "Infinity");
        assert_eq!(s(&d, "-1 div 0"), "-Infinity");
        assert_eq!(s(&d, "0 div 0"), "NaN");
        assert_eq!(s(&d, "2 * 3"), "6");
        assert_eq!(s(&d, "-0"), "0");
        assert_eq!(s(&d, "round(-0.4)"), "0");
        assert_eq!(s(&d, "0.5"), "0.5");
        assert_eq!(s(&d, "-1.25"), "-1.25");
        assert_eq!(s(&d, "1 div 3"), "0.3333333333333333");
        assert_eq!(s(&d, "1000000 * 1000000 * 1000000 * 1000000"), "1000000000000000000000000");
        assert_eq!(s(&d, "1 div 1000000000"), "0.000000001");
        assert_eq!(s(&d, "string(12)"), "12");
        assert_eq!(s(&d, "concat(1.50, '')"), "1.5");
        assert_eq!(number_to_string(1e21), "1000000000000000000000");
        assert_eq!(number_to_string(123456789.0), "123456789");
        assert_eq!(number_to_string(-0.0), "0");
        assert_eq!(string_to_number("\n 42\t"), 42.0);
    }

    #[test]
    fn string_functions() {
        let d = doc();
        assert_eq!(s(&d, "string(//book/title)"), "Alpha");
        assert_eq!(s(&d, "string(//nothing)"), "");
        assert_eq!(s(&d, "string(true())"), "true");
        assert_eq!(s(&d, "concat('a', 1, true(), //title)"), "a1trueAlpha");
        assert!(b(&d, "starts-with('hello', 'he')"));
        assert!(b(&d, "starts-with('hello', '')"));
        assert!(!b(&d, "starts-with('he', 'hello')"));
        assert!(b(&d, "ends-with('hello', 'llo')"));
        assert!(!b(&d, "ends-with('hello', 'hel')"));
        assert!(b(&d, "contains('hello', 'ell')"));
        assert!(b(&d, "contains('hello', '')"));
        assert!(!b(&d, "contains('hello', 'x')"));
        assert!(b(&d, "contains(//book[2], 'Cid')"));
        assert_eq!(s(&d, "substring-before('1999/04/01', '/')"), "1999");
        assert_eq!(s(&d, "substring-after('1999/04/01', '/')"), "04/01");
        assert_eq!(s(&d, "substring-after('1999/04/01', '19')"), "99/04/01");
        assert_eq!(s(&d, "substring-before('abc', 'x')"), "");
        assert_eq!(s(&d, "substring-after('abc', 'x')"), "");
        assert_eq!(s(&d, "substring-before('abc', '')"), "");
        assert_eq!(s(&d, "substring-after('abc', '')"), "abc");
        assert_eq!(s(&d, "substring-after(concat('a', '=b'), '=')"), "b");
        // The examples of the specification
        assert_eq!(s(&d, "substring('12345', 2, 3)"), "234");
        assert_eq!(s(&d, "substring('12345', 2)"), "2345");
        assert_eq!(s(&d, "substring('12345', 1.5, 2.6)"), "234");
        assert_eq!(s(&d, "substring('12345', 0, 3)"), "12");
        assert_eq!(s(&d, "substring('12345', 0 div 0, 3)"), "");
        assert_eq!(s(&d, "substring('12345', 1, 0 div 0)"), "");
        assert_eq!(s(&d, "substring('12345', -42, 1 div 0)"), "12345");
        assert_eq!(s(&d, "substring('12345', -1 div 0, 1 div 0)"), "");
        assert_eq!(s(&d, "substring('12345', 5, 10)"), "5");
        assert_eq!(s(&d, "substring('12345', 6)"), "");
        assert_eq!(s(&d, "substring('12345', 3, -1)"), "");
        assert_eq!(s(&d, "substring('ünïcödé', 2, 3)"), "nïc");
        assert_eq!(n(&d, "string-length('ünïcödé')"), 7.0);
        assert_eq!(n(&d, "string-length('')"), 0.0);
        assert_eq!(s(&d, "normalize-space('  a \t\n b  c ')"), "a b c");
        assert_eq!(s(&d, "normalize-space('   ')"), "");
        assert_eq!(s(&d, "translate('bar', 'abc', 'ABC')"), "BAr");
        assert_eq!(s(&d, "translate('--aaa--', 'abc-', 'ABC')"), "AAA");
        assert_eq!(s(&d, "translate('abc', 'aa', 'xy')"), "xbc");
        assert_eq!(s(&d, "translate('ünï', 'ï', 'i')"), "üni");
        assert_eq!(s(&d, "lower-case('ÀbC')"), "àbc");
        assert_eq!(s(&d, "upper-case('straße')"), "STRASSE");
        assert_eq!(s(&d, "\"it's\""), "it's");
        assert_eq!(s(&d, "'say \"hi\"'"), "say \"hi\"");
        // Context-node defaults
        let defaults =
            XPath::compile("concat(string-length(), ':', normalize-space(), ':', string(), ':', number())").unwrap();
        let XNode::Node(first) = node_set(&d, "//title")[0] else { panic!() };
        assert_eq!(defaults.evaluate_string(&d, first).unwrap(), "5:Alpha:Alpha:NaN");
        assert_eq!(s(&d, "string(/)"), s(&d, "string(/library)"));
    }

    #[test]
    fn name_functions_and_lang() {
        let d = doc();
        assert_eq!(s(&d, "name(/*)"), "library");
        assert_eq!(s(&d, "local-name(//@xml:lang)"), "lang");
        assert_eq!(s(&d, "name(//@xml:lang)"), "xml:lang");
        assert_eq!(s(&d, "namespace-uri(//@xml:lang)"), crate::dom::XML_NAMESPACE);
        assert_eq!(s(&d, "name(//processing-instruction())"), "render");
        assert_eq!(s(&d, "local-name(//processing-instruction())"), "render");
        assert_eq!(s(&d, "name(//comment())"), "");
        assert_eq!(s(&d, "name(//nothing)"), "");
        assert_eq!(s(&d, "name()"), "");
        assert_eq!(s(&d, "name(//book/@*)"), "id");
        assert_eq!(s(&d, "local-name(//book[2]/*[1])"), "title");
        assert_eq!(strings(&d, "//*[local-name() = 'magazine']/@id"), "m1");
        // A plain `lang` attribute is not `xml:lang`
        assert_eq!(names(&d, "//*[name() = 'title'][lang('en')]/.."), "book,book,magazine,book");
        assert_eq!(names(&d, "//title[lang('EN-gb')]/.."), "book,book,magazine,book");
        assert_eq!(names(&d, "//title[lang('fr')]"), "");
        assert_eq!(names(&d, "//title[lang('e')]"), "");
        assert_eq!(names(&d, "//@id[lang('en')]"), "@id,@id,@id,@id");
        assert_eq!(names(&d, "id('b1')"), "");
        assert!(runtime_error(&d, "name(1)"));
        assert_eq!(n(&d, "count(//*)"), 12.0);
        assert_eq!(n(&d, "count(//node())"), 21.0);
        assert_eq!(n(&d, "count(//@*)"), 12.0);
        assert_eq!(n(&d, "count(/library/*/@*)"), 10.0);
    }

    #[test]
    fn namespaces() {
        let input =
            r#"<r xmlns="urn:default" xmlns:p="urn:p"><p:a p:k="1" k="2"><b/></p:a><p:c/><d xmlns="urn:d"/></r>"#;
        let d = parse(input);
        assert_eq!(names(&d, "//p:a"), "p:a");
        assert_eq!(names(&d, "//a"), "");
        assert_eq!(names(&d, "//p:*"), "p:a,p:c");
        assert_eq!(names(&d, "//*[local-name() = 'a']"), "p:a");
        assert_eq!(names(&d, "//p:a/@*"), "@p:k,@k");
        assert_eq!(names(&d, "//p:a/@p:k"), "@p:k");
        assert_eq!(names(&d, "//p:a/@p:*"), "@p:k");
        assert_eq!(names(&d, "//b"), "b");
        assert_eq!(s(&d, "namespace-uri(/*)"), "urn:default");
        assert_eq!(s(&d, "namespace-uri(//p:a)"), "urn:p");
        assert_eq!(s(&d, "namespace-uri(//p:a/@p:k)"), "urn:p");
        assert_eq!(s(&d, "namespace-uri(//p:a/@k)"), "");
        assert_eq!(s(&d, "namespace-uri(//d)"), "urn:d");
        assert_eq!(s(&d, "namespace-uri(//text())"), "");
        assert_eq!(s(&d, "local-name(//p:c)"), "c");
        assert_eq!(s(&d, "name(//p:c)"), "p:c");
        // Namespace declarations are not attributes
        assert_eq!(n(&d, "count(/r/@*)"), 0.0);

        let options = ParseOptions { ignore_namespaces: true, ..Default::default() };
        let d = Document::parse(input.as_bytes(), &options).unwrap();
        assert_eq!(names(&d, "//a"), "a");
        assert_eq!(names(&d, "//p:a"), "a");
        assert_eq!(names(&d, "//other:a"), "a");
        assert_eq!(names(&d, "/r/p:*"), "a,c,d");
        assert_eq!(names(&d, "//a/@k"), "@k");
        assert_eq!(names(&d, "//a/@*"), "@k");
        assert_eq!(s(&d, "//a/@k"), "1");
        assert_eq!(s(&d, "namespace-uri(//a)"), "");
    }

    #[test]
    fn unions() {
        let d = doc();
        assert_eq!(strings(&d, "//magazine/title | //book/title"), "Alpha|Beta|Gamma|Delta");
        assert_eq!(strings(&d, "//title | //title[1] | //book[2]/title"), "Alpha|Beta|Gamma|Delta");
        assert_eq!(names(&d, "/library/book[3] | //book[1]/@id | /library/book[1]"), "book,@id,book");
        assert_eq!(names(&d, "(//book | //magazine)[last()]"), "book");
        assert_eq!(strings(&d, "(//book | //magazine)[3]/@id"), "m1");
        assert_eq!(strings(&d, "(//book | //magazine)/@id"), "b1|b2|m1|b3");
        assert_eq!(strings(&d, "//@year | //@id"), "b1|1990|b2|2005|m1|b3|2020");
        assert_eq!(n(&d, "count(//title | //book/title)"), 4.0);
        assert!(runtime_error(&d, "1 | //a"));
    }

    #[test]
    fn filter_expressions() {
        let d = doc();
        assert_eq!(strings(&d, "(//book)[2]/title"), "Beta");
        assert_eq!(strings(&d, "(//book)[@year > 2000]//title"), "Beta|Delta");
        assert_eq!(strings(&d, "(/library/book/author)[position() != 2]"), "Ann|Cid");
        assert_eq!(strings(&d, "id('x') | //magazine/title"), "Gamma");
        assert_eq!(n(&d, "count((//title)[1]/following::title)"), 3.0);
        assert_eq!(strings(&d, "(//book)[2]//text()"), "Beta|Cid");
        assert!(runtime_error(&d, "(1)[1]"));
        assert!(runtime_error(&d, "'a'/b"));
        assert!(runtime_error(&d, "count(1)"));
        assert!(runtime_error(&d, "sum('1')"));
    }

    #[test]
    fn syntax() {
        let d = doc();
        // Disambiguation of `*` and operator names
        assert_eq!(n(&d, "count(//*) * 2"), 24.0);
        assert_eq!(n(&d, "count(//*)*2"), 24.0);
        assert_eq!(n(&d, "count(child::*)"), 1.0);
        assert_eq!(names(&d, "/library/div"), "");
        assert_eq!(names(&d, "//and | //or | //mod"), "");
        assert_eq!(n(&d, "count(//book[@year mod 4 = 0])"), 1.0);
        assert_eq!(names(&d, "/ library / book [ 1 ] / title"), "title");
        assert_eq!(names(&d, "child :: library"), "library");
        assert_eq!(names(&d, "//book/title[. = 'Alpha']/following-sibling::author[2]"), "author");
        assert_eq!(names(&d, "/child::node()[self::library]"), "library");
        assert_eq!(names(&d, "//text ()"), names(&d, "//text()"));
        assert_eq!(names(&d, "//book-shelf | //x.y | //_z"), "");
        for bad in [
            "",
            "/library/",
            "//",
            "book[",
            "book[1",
            "book]",
            "@",
            "foo(",
            "unknown()",
            "concat('a')",
            "count()",
            "not(1, 2)",
            "true(1)",
            "$var",
            "'unterminated",
            "a b",
            "1 +",
            "child::",
            "bogus::a",
            "a:",
            "#",
            "processing-instruction(1)",
            "()",
            "a//",
            "1 2",
            "a/(b)",
            "a!b",
        ] {
            assert!(XPath::compile(bad).is_err(), "{bad:?} should not compile");
        }
        assert!(XPath::compile("$x").unwrap_err().contains("variables"));
        assert!(XPath::compile("nope()").unwrap_err().contains("nope"));
    }

    #[test]
    fn rewrite_keeps_semantics() {
        let d = parse("<r><a><b>1</b><b>2</b></a><a><b>3</b><c><b>4</b><b>5</b></c></a></r>");
        // Rewritten to the descendant axis
        assert_eq!(strings(&d, "//b"), "1|2|3|4|5");
        assert_eq!(strings(&d, "//b[. > 2]"), "3|4|5");
        assert_eq!(strings(&d, "//a//b"), "1|2|3|4|5");
        assert_eq!(strings(&d, "/r/a[2]//b"), "3|4|5");
        assert_eq!(strings(&d, "//b[../b[2]]"), "1|2|4|5");
        assert_eq!(strings(&d, "//*[b]//b"), "1|2|3|4|5");
        // Kept as child steps because the predicates are positional
        assert_eq!(strings(&d, "//b[1]"), "1|3|4");
        assert_eq!(strings(&d, "//b[position() = 2]"), "2|5");
        assert_eq!(strings(&d, "//b[last()]"), "2|3|5");
        assert_eq!(strings(&d, "//b[count(../b) - 1]"), "1|4");
        assert_eq!(strings(&d, "//b[true()][1]"), "1|3|4");
        assert_eq!(strings(&d, "//b[position() = 1 and . > 2]"), "3|4");
        assert_eq!(strings(&d, "/descendant-or-self::node()/b[2]"), "2|5");
        assert_eq!(strings(&d, "(//a)[2]//b[2]"), "5");
    }

    #[test]
    fn serialization_round_trip() {
        let input = r#"<r a="x&amp;y"><item id="1">one &lt;1&gt;</item><item id="2"><sub/>two<!--c--></item></r>"#;
        let d = parse(input);
        let nodes = node_set(&d, "//item | //@a");
        let serialized: Vec<String> = nodes
            .iter()
            .map(|node| {
                let mut out = String::new();
                write_xml(&d, node, &mut out);
                out
            })
            .collect();
        assert_eq!(
            serialized,
            ["x&amp;y", r#"<item id="1">one &lt;1&gt;</item>"#, r#"<item id="2"><sub/>two<!--c--></item>"#]
        );
        // Re-parsing a serialized node gives back the same tree
        let again = parse(&serialized[2]);
        assert_eq!(s(&again, "/item/@id"), "2");
        assert_eq!(s(&again, "string(/item)"), "two");
        let mut out = String::new();
        again.outer_xml(again.root(), &mut out);
        assert_eq!(out, serialized[2]);
        assert_eq!(string_of(&d, &nodes[1]), "one <1>");
        assert_eq!(string_of(&d, &nodes[0]), "x&y");
    }

    #[test]
    fn evaluation_helpers() {
        let d = doc();
        let path = XPath::compile("//book/title").unwrap();
        assert_eq!(path.evaluate_string(&d, d.root()).unwrap(), "Alpha");
        assert!(path.evaluate_boolean(&d, d.root()).unwrap());
        let value = path.evaluate(&d, d.root()).unwrap();
        assert!(to_boolean(&value));
        assert!(to_number(&value, &d).is_nan());
        assert!(!to_boolean(&XValue::NodeSet(Vec::new())));
        assert!(!to_boolean(&XValue::Number(f64::NAN)));
        assert!(!to_boolean(&XValue::Number(0.0)));
        assert!(to_boolean(&XValue::String("false".into())));
        assert_eq!(to_string(&XValue::Number(-2.0), &d), "-2");
        assert_eq!(to_string(&XValue::Boolean(false), &d), "false");
        assert_eq!(to_string(&XValue::NodeSet(Vec::new()), &d), "");
        assert_eq!(to_number(&XValue::String(" 7 ".into()), &d), 7.0);
        assert_eq!(to_number(&XValue::Boolean(true), &d), 1.0);
        assert_eq!(eval(&d, "1 = 1"), XValue::Boolean(true));
        assert_eq!(eval(&d, "'x'"), XValue::String("x".into()));
        assert_eq!(eval(&d, "count(//book)"), XValue::Number(3.0));
        // One compiled expression over many documents
        let count = XPath::compile("count(//v)").unwrap();
        let mut document = Document::default();
        for i in 0..5 {
            let xml = format!("<r>{}</r>", "<v/>".repeat(i));
            document.reparse(xml.as_bytes(), &ParseOptions::default()).unwrap();
            assert_eq!(count.evaluate(&document, document.root()).unwrap(), XValue::Number(i as f64));
        }
    }

    #[test]
    fn large_document() {
        let mut xml = String::from("<r>");
        for i in 0..20_000 {
            xml.push_str(&format!("<g><v k='{i}'>{i}</v></g>"));
        }
        xml.push_str("</r>");
        let d = parse(&xml);
        assert_eq!(n(&d, "count(//v)"), 20_000.0);
        assert_eq!(n(&d, "sum(//v/@k)"), (0..20_000).sum::<i64>() as f64);
        assert_eq!(s(&d, "//v[@k = '19999']"), "19999");
        assert_eq!(s(&d, "(//v)[last()]/@k"), "19999");
        assert_eq!(n(&d, "count(//g[v > 19990])"), 9.0);
        assert!(b(&d, "//v = 12345"));
        assert_eq!(n(&d, "count(//g/following-sibling::g[1])"), 19_999.0);
    }
}
