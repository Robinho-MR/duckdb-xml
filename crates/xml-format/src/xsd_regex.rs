//! XML Schema regular expressions, for `pattern` facets: matched against the whole value, by simulating the NFA
//! (no backtracking, so linear in the text for a given pattern).
//!
//! Supported: literals and escapes (`\n`, `\t`, `\.`, ...), `.`, character classes with ranges, negation and
//! subtraction (`[a-z-[aeiou]]`), the class escapes `\d \D \s \S \w \W \i \I \c \C`, `\p{..}`/`\P{..}` with the
//! general categories (`L`, `Lu`, `Nd`, `P`, ...) and a few blocks (`IsBasicLatin`, ...), approximated with Rust's
//! character properties, alternation, groups and the quantifiers `? * + {n} {n,} {n,m}`.

/// Bounds the size of the compiled program (quantifiers are expanded).
const MAX_PROGRAM: usize = 20_000;
const MAX_NESTING: usize = 64;

#[derive(Debug, Clone)]
enum ClassItem {
    Range(char, char),
    /// A class escape or property, possibly negated.
    Property(Property, bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Property {
    Digit,
    Space,
    Word,
    NameStart,
    NameChar,
    Letter,
    Upper,
    Lower,
    Number,
    Punctuation,
    Separator,
    Symbol,
    Control,
    Mark,
    /// `\p{IsBasicLatin}` and the like: a range of code points.
    Block(u32, u32),
}

impl Property {
    fn from_name(name: &str) -> Option<Property> {
        use Property::*;
        Some(match name {
            "L" | "Lt" | "Lm" | "Lo" => Letter,
            "Lu" => Upper,
            "Ll" => Lower,
            "M" | "Mn" | "Mc" | "Me" => Mark,
            "N" | "Nd" | "Nl" | "No" => Number,
            "P" | "Pc" | "Pd" | "Ps" | "Pe" | "Pi" | "Pf" | "Po" => Punctuation,
            "Z" | "Zs" | "Zl" | "Zp" => Separator,
            "S" | "Sm" | "Sc" | "Sk" | "So" => Symbol,
            "C" | "Cc" | "Cf" | "Co" | "Cn" => Control,
            "IsBasicLatin" => Block(0, 0x7f),
            "IsLatin-1Supplement" => Block(0x80, 0xff),
            "IsLatinExtended-A" => Block(0x100, 0x17f),
            "IsLatinExtended-B" => Block(0x180, 0x24f),
            "IsGreek" | "IsGreekandCoptic" => Block(0x370, 0x3ff),
            "IsCyrillic" => Block(0x400, 0x4ff),
            "IsHebrew" => Block(0x590, 0x5ff),
            "IsArabic" => Block(0x600, 0x6ff),
            "IsCJKUnifiedIdeographs" => Block(0x4e00, 0x9fff),
            "IsHiragana" => Block(0x3040, 0x309f),
            "IsKatakana" => Block(0x30a0, 0x30ff),
            _ => return None,
        })
    }

    fn matches(self, c: char) -> bool {
        use Property::*;
        let symbol = |c: char| {
            matches!(c, '$' | '+' | '<' | '=' | '>' | '^' | '`' | '|' | '~' | '¢'..='©' | '¬' | '®'..='±' | '´' | '¸' | '×' | '÷')
                || ('\u{2190}'..='\u{2bff}').contains(&c)
                || ('\u{20a0}'..='\u{20cf}').contains(&c)
        };
        let punctuation = |c: char| {
            (c.is_ascii_punctuation() && !symbol(c)) || ('\u{2010}'..='\u{2027}').contains(&c) || "¡§«¶·»¿".contains(c)
        };
        match self {
            Digit => c.is_ascii_digit() || (c.is_numeric() && !c.is_ascii()),
            Space => matches!(c, ' ' | '\t' | '\n' | '\r'),
            Word => !(punctuation(c) || c.is_whitespace() || c.is_control()),
            NameStart => c.is_alphabetic() || c == '_' || c == ':',
            NameChar => c.is_alphanumeric() || matches!(c, '_' | ':' | '.' | '-' | '·'),
            Letter => c.is_alphabetic(),
            Upper => c.is_uppercase(),
            Lower => c.is_lowercase(),
            Number => c.is_numeric(),
            Punctuation => punctuation(c),
            Separator => c.is_whitespace() && !c.is_control(),
            Symbol => symbol(c),
            Control => c.is_control(),
            Mark => ('\u{300}'..='\u{36f}').contains(&c),
            Block(low, high) => (low..=high).contains(&(c as u32)),
        }
    }
}

#[derive(Debug, Clone)]
struct Class {
    items: Vec<ClassItem>,
    negated: bool,
    subtract: Option<Box<Class>>,
}

impl Class {
    fn single(item: ClassItem) -> Class {
        Class { items: vec![item], negated: false, subtract: None }
    }

    fn matches(&self, c: char) -> bool {
        let found = self.items.iter().any(|item| match *item {
            ClassItem::Range(low, high) => (low..=high).contains(&c),
            ClassItem::Property(property, negated) => property.matches(c) != negated,
        });
        found != self.negated && !self.subtract.as_ref().is_some_and(|s| s.matches(c))
    }
}

#[derive(Debug, Clone)]
enum Node {
    Class(usize),
    Sequence(Vec<Node>),
    Alternation(Vec<Node>),
    Repeat(Box<Node>, u32, Option<u32>),
}

#[derive(Debug, Clone, Copy)]
enum Instruction {
    Class(usize),
    Split(usize, usize),
    Jump(usize),
    Match,
}

/// A compiled pattern.
#[derive(Debug, Clone)]
pub struct Regex {
    classes: Vec<Class>,
    program: Vec<Instruction>,
}

struct Parser<'a> {
    chars: std::iter::Peekable<std::str::Chars<'a>>,
    classes: Vec<Class>,
    depth: usize,
}

type ParseResult<T> = Result<T, String>;

impl Parser<'_> {
    fn class(&mut self, class: Class) -> Node {
        self.classes.push(class);
        Node::Class(self.classes.len() - 1)
    }

    fn alternation(&mut self) -> ParseResult<Node> {
        self.depth += 1;
        if self.depth > MAX_NESTING {
            return Err("the pattern nests groups too deeply".into());
        }
        let mut branches = vec![self.sequence()?];
        while self.chars.peek() == Some(&'|') {
            self.chars.next();
            branches.push(self.sequence()?);
        }
        self.depth -= 1;
        Ok(if branches.len() == 1 {
            branches.pop().unwrap_or(Node::Sequence(Vec::new()))
        } else {
            Node::Alternation(branches)
        })
    }

    fn sequence(&mut self) -> ParseResult<Node> {
        let mut pieces = Vec::new();
        while let Some(&c) = self.chars.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let atom = self.atom()?;
            pieces.push(self.quantified(atom)?);
        }
        Ok(Node::Sequence(pieces))
    }

    fn number(&mut self) -> Option<u32> {
        let mut value: Option<u32> = None;
        while let Some(digit) = self.chars.peek().and_then(|c| c.to_digit(10)) {
            self.chars.next();
            value = Some(value.unwrap_or(0).saturating_mul(10).saturating_add(digit));
        }
        value
    }

    fn quantified(&mut self, atom: Node) -> ParseResult<Node> {
        let (min, max) = match self.chars.peek() {
            Some('?') => (0, Some(1)),
            Some('*') => (0, None),
            Some('+') => (1, None),
            Some('{') => {
                self.chars.next();
                let min = self.number().ok_or("a quantifier needs a number")?;
                let max = if self.chars.peek() == Some(&',') {
                    self.chars.next();
                    self.number()
                } else {
                    Some(min)
                };
                if self.chars.next() != Some('}') || max.is_some_and(|m| m < min) {
                    return Err("invalid quantifier".into());
                }
                return Ok(Node::Repeat(Box::new(atom), min, max));
            }
            _ => return Ok(atom),
        };
        self.chars.next();
        Ok(Node::Repeat(Box::new(atom), min, max))
    }

    fn atom(&mut self) -> ParseResult<Node> {
        let c = self.chars.next().ok_or("unexpected end of the pattern")?;
        Ok(match c {
            '(' => {
                let inner = self.alternation()?;
                if self.chars.next() != Some(')') {
                    return Err("unclosed group".into());
                }
                inner
            }
            '[' => {
                let class = self.class_expression()?;
                self.class(class)
            }
            '.' => self.class(Class {
                items: vec![ClassItem::Range('\n', '\n'), ClassItem::Range('\r', '\r')],
                negated: true,
                subtract: None,
            }),
            '\\' => {
                let item = self.escape()?;
                self.class(Class::single(item))
            }
            '?' | '*' | '+' | '{' | '}' | ']' | ')' => return Err(format!("unexpected {c}")),
            c => self.class(Class::single(ClassItem::Range(c, c))),
        })
    }

    /// After a `\`: a character, or a class escape.
    fn escape(&mut self) -> ParseResult<ClassItem> {
        let c = self.chars.next().ok_or("a pattern ends in \\")?;
        let property = |p| Ok(ClassItem::Property(p, false));
        let negated = |p| Ok(ClassItem::Property(p, true));
        let literal = |c| Ok(ClassItem::Range(c, c));
        match c {
            'n' => literal('\n'),
            'r' => literal('\r'),
            't' => literal('\t'),
            '\\' | '|' | '.' | '?' | '*' | '+' | '(' | ')' | '{' | '}' | '-' | '[' | ']' | '^' => literal(c),
            'd' => property(Property::Digit),
            'D' => negated(Property::Digit),
            's' => property(Property::Space),
            'S' => negated(Property::Space),
            'w' => property(Property::Word),
            'W' => negated(Property::Word),
            'i' => property(Property::NameStart),
            'I' => negated(Property::NameStart),
            'c' => property(Property::NameChar),
            'C' => negated(Property::NameChar),
            'p' | 'P' => {
                if self.chars.next() != Some('{') {
                    return Err("\\p needs {".into());
                }
                let mut name = String::new();
                loop {
                    match self.chars.next() {
                        Some('}') => break,
                        Some(c) => name.push(c),
                        None => return Err("unclosed \\p{".into()),
                    }
                }
                let p = Property::from_name(&name).ok_or_else(|| format!("unsupported property {name}"))?;
                Ok(ClassItem::Property(p, c == 'P'))
            }
            c => Err(format!("unsupported escape \\{c}")),
        }
    }

    /// After a `[`, up to and including its `]`.
    fn class_expression(&mut self) -> ParseResult<Class> {
        self.depth += 1;
        if self.depth > MAX_NESTING {
            return Err("the pattern nests classes too deeply".into());
        }
        let negated = self.chars.peek() == Some(&'^');
        if negated {
            self.chars.next();
        }
        let mut class = Class { items: Vec::new(), negated, subtract: None };
        loop {
            let c = self.chars.next().ok_or("unclosed character class")?;
            match c {
                ']' if !class.items.is_empty() => break,
                '-' if self.chars.peek() == Some(&'[') => {
                    self.chars.next();
                    class.subtract = Some(Box::new(self.class_expression()?));
                    if self.chars.next() != Some(']') {
                        return Err("a subtraction must end its class".into());
                    }
                    break;
                }
                '\\' => {
                    let item = self.escape()?;
                    class.items.push(self.range_from(item)?);
                }
                '[' => return Err("unescaped [ in a character class".into()),
                c => {
                    let item = self.range_from(ClassItem::Range(c, c))?;
                    class.items.push(item);
                }
            }
        }
        self.depth -= 1;
        Ok(class)
    }

    /// A range `a-z` when a `-` and an end follow a single character.
    fn range_from(&mut self, item: ClassItem) -> ParseResult<ClassItem> {
        let ClassItem::Range(low, _) = item else { return Ok(item) };
        if self.chars.peek() != Some(&'-') {
            return Ok(item);
        }
        let mut ahead = self.chars.clone();
        ahead.next();
        match ahead.peek() {
            Some(']') | Some('[') | None => Ok(item),
            Some(_) => {
                self.chars.next();
                let high = match self.chars.next() {
                    Some('\\') => match self.escape()? {
                        ClassItem::Range(high, _) => high,
                        ClassItem::Property(..) => return Err("a range cannot end in a class escape".into()),
                    },
                    Some(c) => c,
                    None => return Err("unclosed character class".into()),
                };
                if high < low {
                    return Err("a range ends before it starts".into());
                }
                Ok(ClassItem::Range(low, high))
            }
        }
    }
}

fn emit(node: &Node, program: &mut Vec<Instruction>) -> Result<(), String> {
    if program.len() > MAX_PROGRAM {
        return Err("the pattern is too large".into());
    }
    match node {
        Node::Class(class) => program.push(Instruction::Class(*class)),
        Node::Sequence(nodes) => {
            for node in nodes {
                emit(node, program)?;
            }
        }
        Node::Alternation(branches) => {
            let mut jumps = Vec::new();
            for (i, branch) in branches.iter().enumerate() {
                if i + 1 < branches.len() {
                    let split = program.len();
                    program.push(Instruction::Split(split + 1, 0));
                    emit(branch, program)?;
                    jumps.push(program.len());
                    program.push(Instruction::Jump(0));
                    let next = program.len();
                    program[split] = Instruction::Split(split + 1, next);
                } else {
                    emit(branch, program)?;
                }
            }
            let end = program.len();
            for jump in jumps {
                program[jump] = Instruction::Jump(end);
            }
        }
        Node::Repeat(inner, min, max) => {
            for _ in 0..*min {
                emit(inner, program)?;
                if program.len() > MAX_PROGRAM {
                    return Err("the pattern is too large".into());
                }
            }
            match max {
                None => {
                    let split = program.len();
                    program.push(Instruction::Split(split + 1, 0));
                    emit(inner, program)?;
                    program.push(Instruction::Jump(split));
                    let end = program.len();
                    program[split] = Instruction::Split(split + 1, end);
                }
                Some(max) => {
                    let mut splits = Vec::new();
                    for _ in *min..*max {
                        splits.push(program.len());
                        program.push(Instruction::Split(0, 0));
                        emit(inner, program)?;
                        if program.len() > MAX_PROGRAM {
                            return Err("the pattern is too large".into());
                        }
                    }
                    let end = program.len();
                    for split in splits {
                        program[split] = Instruction::Split(split + 1, end);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Whether an error of `Regex::new` is a limit of this engine (an unsupported property, a pattern too large or
/// too deeply nested) rather than a pattern that is not a regular expression.
pub fn is_unsupported(error: &str) -> bool {
    error.starts_with("unsupported property") || error.ends_with("too large") || error.ends_with("too deeply")
}

impl Regex {
    pub fn new(pattern: &str) -> Result<Regex, String> {
        let mut parser = Parser { chars: pattern.chars().peekable(), classes: Vec::new(), depth: 0 };
        let node = parser.alternation()?;
        if parser.chars.next().is_some() {
            return Err("unbalanced )".into());
        }
        let mut program = Vec::new();
        emit(&node, &mut program)?;
        program.push(Instruction::Match);
        if program.len() > MAX_PROGRAM {
            return Err("the pattern is too large".into());
        }
        Ok(Regex { classes: parser.classes, program })
    }

    /// Adds the threads reachable from `pc` without consuming a character.
    fn add(&self, pc: usize, list: &mut Vec<usize>, on: &mut [bool], stack: &mut Vec<usize>) {
        stack.push(pc);
        while let Some(pc) = stack.pop() {
            if on[pc] {
                continue;
            }
            on[pc] = true;
            match self.program[pc] {
                Instruction::Split(a, b) => {
                    stack.push(b);
                    stack.push(a);
                }
                Instruction::Jump(target) => stack.push(target),
                Instruction::Class(_) | Instruction::Match => list.push(pc),
            }
        }
    }

    /// Whether the whole of `text` matches.
    pub fn is_match(&self, text: &str) -> bool {
        let size = self.program.len();
        let (mut current, mut next) = (Vec::new(), Vec::new());
        let mut on = vec![false; size];
        let mut stack = Vec::new();
        self.add(0, &mut current, &mut on, &mut stack);
        for c in text.chars() {
            on.iter_mut().for_each(|b| *b = false);
            next.clear();
            for &pc in &current {
                if let Instruction::Class(class) = self.program[pc] {
                    if self.classes[class].matches(c) {
                        self.add(pc + 1, &mut next, &mut on, &mut stack);
                    }
                }
            }
            std::mem::swap(&mut current, &mut next);
            if current.is_empty() {
                return false;
            }
        }
        current.iter().any(|&pc| matches!(self.program[pc], Instruction::Match))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(pattern: &str, text: &str) -> bool {
        Regex::new(pattern).unwrap().is_match(text)
    }

    #[test]
    fn patterns() {
        assert!(m("[A-Z]{2}[0-9]{3}", "AB123") && !m("[A-Z]{2}[0-9]{3}", "AB1234") && !m("[A-Z]{2}[0-9]{3}", "ab123"));
        assert!(m(r"\d{3}-\d{4}", "555-1234") && !m(r"\d{3}-\d{4}", "5551234"));
        assert!(m("a|bc|", "") && m("a|bc|", "bc") && !m("a|bc|", "b"));
        assert!(m("(ab)+c?", "ababc") && !m("(ab)+c?", "c"));
        assert!(m("[^aeiou]*", "xyz") && !m("[^aeiou]*", "xaz"));
        assert!(m("[a-z-[aeiou]]+", "bcd") && !m("[a-z-[aeiou]]+", "bad"));
        assert!(m(r"[\-+]?\d+(\.\d+)?", "-1.50") && m(r"[\-+]?\d+(\.\d+)?", "+7") && !m(r"[\-+]?\d+(\.\d+)?", "1."));
        assert!(m(r"\p{Lu}\p{Ll}*", "Élan") && !m(r"\p{Lu}\p{Ll}*", "élan"));
        assert!(m(r"\i\c*", "xs:name-1") && !m(r"\i\c*", "1abc"));
        assert!(m(".+", "anything at all") && !m(".", "\n"));
        assert!(m("[a-c-]x", "-x") && m("[-a]", "-"));
        assert!(m(r"\P{IsBasicLatin}+", "日本") && !m(r"\P{IsBasicLatin}", "a"));
        assert!(m("a{2,}", "aaaa") && !m("a{2,}", "a") && m("a{0,2}b", "b"));
        // Linear even for patterns that backtracking makes exponential
        assert!(!m("(a*)*b", &"a".repeat(10_000)));
        for bad in ["(", "a)", "[", "[]", "a{2,1}", "*", r"\q", r"\p{Nope}", "[z-a]", "a{1000000}"] {
            assert!(Regex::new(bad).is_err(), "{bad}");
        }
    }
}
