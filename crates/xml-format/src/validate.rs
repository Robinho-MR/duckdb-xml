//! Validation of elements against an XML Schema (XSD), as Spark's `rowValidationXSDPath` does for records.
//!
//! Supported: element and attribute declarations (by name, `type`, inline or `ref`), `minOccurs`/`maxOccurs`,
//! `sequence`, `choice`, `all`, `group` and `any`, `attributeGroup`, `anyAttribute`, required and fixed attributes,
//! `nillable`, `xsi:type`, substitution groups, mixed, empty and simple content, extensions and restrictions, the
//! built-in simple types and the facets
//! `enumeration`, `length`, `minLength`, `maxLength`, `minInclusive`, `maxInclusive`, `minExclusive`, `maxExclusive`,
//! `totalDigits`, `fractionDigits` and `pattern`, lists and unions. Names are matched by their local part; identity
//! constraints and `processContents` of wildcards (whose content is not checked) are not.
use std::borrow::Cow;
use std::collections::HashMap;

use crate::dom::{Document, NodeId, NodeKind, ParseOptions};
use crate::xsd_regex::Regex;

/// Bounds the nesting of declarations, which are compiled recursively, and of validated elements.
const MAX_NESTING: usize = 128;
/// Bounds `minOccurs` and finite `maxOccurs`, which matching repeats up to.
const MAX_OCCURS: u32 = 1 << 20;
/// Children beyond which content that the greedy match rejects is not matched exactly.
const MAX_EXACT_MATCH: usize = 2048;
const XSI_NAMESPACE: &str = "http://www.w3.org/2001/XMLSchema-instance";
/// The names of the built-in types, as `Builtin::from_name` takes them.
const BUILTIN_NAMES: &[&str] = &[
    "anySimpleType",
    "anyAtomicType",
    "anyURI",
    "QName",
    "NOTATION",
    "string",
    "normalizedString",
    "token",
    "NMTOKENS",
    "IDREFS",
    "ENTITIES",
    "Name",
    "NCName",
    "ID",
    "IDREF",
    "ENTITY",
    "NMTOKEN",
    "language",
    "boolean",
    "decimal",
    "integer",
    "nonNegativeInteger",
    "positiveInteger",
    "nonPositiveInteger",
    "negativeInteger",
    "byte",
    "short",
    "int",
    "long",
    "unsignedByte",
    "unsignedShort",
    "unsignedInt",
    "unsignedLong",
    "float",
    "double",
    "date",
    "dateTime",
    "dateTimeStamp",
    "time",
    "duration",
    "dayTimeDuration",
    "yearMonthDuration",
    "gYear",
    "gYearMonth",
    "gMonth",
    "gMonthDay",
    "gDay",
    "hexBinary",
    "base64Binary",
];

fn local(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Builtin {
    AnySimple,
    String,
    NormalizedString,
    Token,
    /// An XML name: `Name`, or with `colon` false, `NCName` (`ID`, `IDREF`, `ENTITY`).
    Name {
        colon: bool,
    },
    /// Name characters only.
    NmToken,
    /// NMTOKENS: one or more NMTOKENs.
    NmTokens,
    /// IDREFS, ENTITIES: one or more NCNames.
    NcNames,
    /// A language tag: `[a-zA-Z]{1,8}(-[a-zA-Z0-9]{1,8})*`.
    Language,
    Boolean,
    Decimal,
    /// An integer within `[min, max]`, `None` unbounded.
    Integer(Option<i128>, Option<i128>),
    Float,
    Date,
    DateTime,
    Time,
    Duration,
    GYear,
    GYearMonth,
    GMonth,
    GMonthDay,
    GDay,
    HexBinary,
    Base64Binary,
}

impl Builtin {
    fn from_name(name: &str) -> Option<Builtin> {
        use Builtin::*;
        let int = |min: i128, max: i128| Integer(Some(min), Some(max));
        Some(match name {
            "anySimpleType" | "anyAtomicType" => AnySimple,
            // Any text, whitespace-collapsed
            "anyURI" | "QName" | "NOTATION" => Token,
            "string" => String,
            "normalizedString" => NormalizedString,
            "token" => Token,
            "NMTOKENS" => NmTokens,
            "IDREFS" | "ENTITIES" => NcNames,
            "Name" => Name { colon: true },
            "NCName" | "ID" | "IDREF" | "ENTITY" => Name { colon: false },
            "NMTOKEN" => NmToken,
            "language" => Language,
            "boolean" => Boolean,
            "decimal" => Decimal,
            "integer" => Integer(None, None),
            "nonNegativeInteger" => Integer(Some(0), None),
            "positiveInteger" => Integer(Some(1), None),
            "nonPositiveInteger" => Integer(None, Some(0)),
            "negativeInteger" => Integer(None, Some(-1)),
            "byte" => int(i8::MIN.into(), i8::MAX.into()),
            "short" => int(i16::MIN.into(), i16::MAX.into()),
            "int" => int(i32::MIN.into(), i32::MAX.into()),
            "long" => int(i64::MIN.into(), i64::MAX.into()),
            "unsignedByte" => int(0, u8::MAX.into()),
            "unsignedShort" => int(0, u16::MAX.into()),
            "unsignedInt" => int(0, u32::MAX.into()),
            "unsignedLong" => int(0, u64::MAX.into()),
            "float" | "double" => Float,
            "date" => Date,
            "dateTime" | "dateTimeStamp" => DateTime,
            "time" => Time,
            "duration" | "dayTimeDuration" | "yearMonthDuration" => Duration,
            "gYear" => GYear,
            "gYearMonth" => GYearMonth,
            "gMonth" => GMonth,
            "gMonthDay" => GMonthDay,
            "gDay" => GDay,
            "hexBinary" => HexBinary,
            "base64Binary" => Base64Binary,
            _ => return None,
        })
    }

    fn is_numeric(self) -> bool {
        matches!(self, Builtin::Decimal | Builtin::Integer(..) | Builtin::Float)
    }

    /// Whether (whitespace-normalized) `value` is in the lexical space of the type.
    fn accepts(self, value: &str) -> bool {
        use Builtin::*;
        match self {
            AnySimple | String | NormalizedString | Token => true,
            Name { colon } => {
                let mut chars = value.chars();
                chars.next().is_some_and(|c| is_name_start(c) && (colon || c != ':'))
                    && chars.all(|c| is_name_char(c) && (colon || c != ':'))
            }
            NmToken => !value.is_empty() && value.chars().all(is_name_char),
            NmTokens => !value.is_empty() && value.split(' ').all(|item| NmToken.accepts(item)),
            NcNames => !value.is_empty() && value.split(' ').all(|item| (Name { colon: false }).accepts(item)),
            Language => {
                let mut parts = value.split('-');
                let part = |p: &str, alpha: bool| {
                    (1..=8).contains(&p.len())
                        && p.bytes().all(|b| if alpha { b.is_ascii_alphabetic() } else { b.is_ascii_alphanumeric() })
                };
                parts.next().is_some_and(|p| part(p, true)) && parts.all(|p| part(p, false))
            }
            Boolean => matches!(value, "true" | "false" | "1" | "0"),
            Decimal => is_decimal(value),
            Integer(min, max) => {
                let digits = value.strip_prefix(['+', '-']).unwrap_or(value);
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return false;
                }
                match value.parse::<i128>() {
                    Ok(v) => min.is_none_or(|m| v >= m) && max.is_none_or(|m| v <= m),
                    // Beyond 128 bits: only the unbounded sides
                    Err(_) => {
                        let negative = value.starts_with('-') && digits.bytes().any(|b| b != b'0');
                        if negative {
                            min.is_none()
                        } else {
                            max.is_none()
                        }
                    }
                }
            }
            Float => matches!(value, "INF" | "+INF" | "-INF" | "NaN") || is_float(value),
            Date => date_part(value).is_some_and(timezone),
            DateTime => {
                date_part(value).and_then(|rest| rest.strip_prefix('T')).and_then(time_part).is_some_and(timezone)
            }
            Time => time_part(value).is_some_and(timezone),
            Duration => is_duration(value),
            GYear => year(value).is_some_and(timezone),
            GYearMonth => {
                year(value).and_then(|r| r.strip_prefix('-')).and_then(|r| two(r, 1, 12)).is_some_and(timezone)
            }
            GMonth => value.strip_prefix("--").and_then(|r| two(r, 1, 12)).is_some_and(timezone),
            GMonthDay => value
                .strip_prefix("--")
                .and_then(|r| {
                    let month: u32 = r.get(..2)?.parse().ok()?;
                    two(two(r, 1, 12)?.strip_prefix('-')?, 1, days_in_month(None, month))
                })
                .is_some_and(timezone),
            GDay => value.strip_prefix("---").and_then(|r| two(r, 1, 31)).is_some_and(timezone),
            HexBinary => value.len().is_multiple_of(2) && value.bytes().all(|b| b.is_ascii_hexdigit()),
            Base64Binary => is_base64(value),
        }
    }
}

/// XML's NameStartChar, with the characters beyond ASCII taken as letters.
fn is_name_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_' || c == ':' || (c as u32 >= 0xC0 && !matches!(c, '\u{D7}' | '\u{F7}'))
}

fn is_name_char(c: char) -> bool {
    is_name_start(c) || c.is_ascii_digit() || matches!(c, '-' | '.' | '\u{B7}')
}

fn is_decimal(value: &str) -> bool {
    let digits = value.strip_prefix(['+', '-']).unwrap_or(value);
    let (integer, fraction) = digits.split_once('.').unwrap_or((digits, ""));
    (!integer.is_empty() || !fraction.is_empty())
        && integer.bytes().all(|b| b.is_ascii_digit())
        && fraction.bytes().all(|b| b.is_ascii_digit())
}

fn is_float(value: &str) -> bool {
    let (mantissa, exponent) = match value.find(['e', 'E']) {
        Some(e) => (&value[..e], Some(&value[e + 1..])),
        None => (value, None),
    };
    is_decimal(mantissa)
        && exponent.is_none_or(|e| {
            let digits = e.strip_prefix(['+', '-']).unwrap_or(e);
            !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
        })
}

/// Two digits in `[min, max]`, then the rest.
fn two(text: &str, min: u32, max: u32) -> Option<&str> {
    let digits = text.get(..2)?;
    let value: u32 = digits.bytes().all(|b| b.is_ascii_digit()).then(|| digits.parse().ok())??;
    (min..=max).contains(&value).then(|| &text[2..])
}

/// A year: an optional `-`, then four or more digits (no leading zero beyond four).
fn year(text: &str) -> Option<&str> {
    let unsigned = text.strip_prefix('-').unwrap_or(text);
    let length = unsigned.bytes().take_while(|b| b.is_ascii_digit()).count();
    (length >= 4 && (length == 4 || !unsigned.starts_with('0'))).then(|| &unsigned[length..])
}

fn date_part(text: &str) -> Option<&str> {
    let after_year = year(text)?;
    let digits = &text[..text.len() - after_year.len()];
    let rest = after_year.strip_prefix('-')?;
    let month: u32 = rest.get(..2)?.parse().ok()?;
    let rest = two(rest, 1, 12)?.strip_prefix('-')?;
    two(rest, 1, days_in_month(Some(digits), month))
}

/// Orders decimals exactly, beyond the precision of a double.
fn compare_decimals(a: &str, b: &str) -> std::cmp::Ordering {
    fn parts(text: &str) -> (bool, &str, &str) {
        let negative = text.starts_with('-');
        let digits = text.trim_start_matches(['+', '-']);
        let (integer, fraction) = digits.split_once('.').unwrap_or((digits, ""));
        let (integer, fraction) = (integer.trim_start_matches('0'), fraction.trim_end_matches('0'));
        let zero = integer.is_empty() && fraction.is_empty();
        (negative && !zero, integer, fraction)
    }
    let ((a_negative, a_integer, a_fraction), (b_negative, b_integer, b_fraction)) = (parts(a), parts(b));
    let magnitude = a_integer
        .len()
        .cmp(&b_integer.len())
        .then_with(|| a_integer.cmp(b_integer))
        .then_with(|| a_fraction.cmp(b_fraction));
    match (a_negative, b_negative) {
        (false, true) => std::cmp::Ordering::Greater,
        (true, false) => std::cmp::Ordering::Less,
        (false, false) => magnitude,
        (true, true) => magnitude.reverse(),
    }
}

/// Orders values that start with a year by the year's value (longer years are later, negative ones earlier), then by
/// the text after it.
fn compare_dated(a: &str, b: &str) -> std::cmp::Ordering {
    fn parts(text: &str) -> (bool, &str, &str) {
        let negative = text.starts_with('-');
        let unsigned = text.strip_prefix('-').unwrap_or(text);
        let length = unsigned.bytes().take_while(|b| b.is_ascii_digit()).count();
        (negative, &unsigned[..length], &unsigned[length..])
    }
    let ((a_negative, a_year, a_rest), (b_negative, b_year, b_rest)) = (parts(a), parts(b));
    let year = a_year.len().cmp(&b_year.len()).then_with(|| a_year.cmp(b_year));
    match (a_negative, b_negative) {
        (false, true) => std::cmp::Ordering::Greater,
        (true, false) => std::cmp::Ordering::Less,
        (false, false) => year.then_with(|| a_rest.cmp(b_rest)),
        (true, true) => year.reverse().then_with(|| a_rest.cmp(b_rest)),
    }
}

/// A date, dateTime or time with a timezone as minutes since an epoch in UTC, then its seconds as `ss.fff` (without
/// trailing zeros); `None` without a timezone.
fn instant(text: &str, builtin: Builtin) -> Option<(i128, String)> {
    let number = |text: &str| text.parse::<i128>().ok();
    let (days, rest) = if builtin == Builtin::Time {
        (0, text)
    } else {
        let negative = text.starts_with('-');
        let unsigned = text.strip_prefix('-').unwrap_or(text);
        let length = unsigned.bytes().take_while(|b| b.is_ascii_digit()).count();
        if length > 30 {
            return None;
        }
        let year = number(&unsigned[..length])?;
        let year = if negative { -year } else { year };
        let rest = unsigned[length..].strip_prefix('-')?;
        let month = number(rest.get(..2)?)?;
        let day = number(rest.get(3..5)?)?;
        // Days from 1970-01-01 of the proleptic Gregorian calendar
        let y = if month <= 2 { year - 1 } else { year };
        let era = y.div_euclid(400);
        let year_of_era = y - era * 400;
        let day_of_year = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
        let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
        let days = era * 146097 + day_of_era - 719468;
        let rest = &rest[5..];
        if builtin == Builtin::DateTime {
            (days, rest.strip_prefix('T')?)
        } else {
            (days, rest)
        }
    };
    let (minutes, seconds, zone) = if builtin == Builtin::Date {
        (0, String::new(), rest)
    } else {
        let hours = number(rest.get(..2)?)?;
        let minutes = number(rest.get(3..5)?)?;
        let rest = rest.get(6..)?;
        let length = rest.bytes().take_while(|b| b.is_ascii_digit() || *b == b'.').count();
        let (whole, fraction) = rest[..length].split_once('.').unwrap_or((&rest[..length], ""));
        let seconds = format!("{whole}.{}", fraction.trim_end_matches('0'));
        (hours * 60 + minutes, seconds, &rest[length..])
    };
    let offset = match zone.as_bytes().first()? {
        b'Z' => 0,
        sign @ (b'+' | b'-') => {
            let value = number(zone.get(1..3)?)? * 60 + number(zone.get(4..6)?)?;
            if *sign == b'-' {
                -value
            } else {
                value
            }
        }
        _ => return None,
    };
    // Whole seconds are two digits, so the text orders as the value
    Some((days * 1440 + minutes - offset, seconds))
}

/// The days of a month, in a year given by its digits (`None`: any year, as for `gMonthDay`).
fn days_in_month(year: Option<&str>, month: u32) -> u32 {
    match month {
        4 | 6 | 9 | 11 => 30,
        2 => {
            // Leap years by the last digits: divisible by 4, and by 400 when a century
            let leap = year.is_none_or(|y| {
                let y = y.trim_start_matches('-');
                let last = |n: usize| y[y.len().saturating_sub(n)..].parse::<u32>().unwrap_or(0);
                last(2) % 4 == 0 && (last(2) != 0 || last(4) % 400 == 0)
            });
            if leap {
                29
            } else {
                28
            }
        }
        _ => 31,
    }
}

fn time_part(text: &str) -> Option<&str> {
    let rest = two(text, 0, 24)?.strip_prefix(':')?;
    let rest = two(rest, 0, 59)?.strip_prefix(':')?;
    let rest = two(rest, 0, 59)?;
    let (rest, zero_fraction) = match rest.strip_prefix('.') {
        Some(fraction) => {
            let length = fraction.bytes().take_while(|b| b.is_ascii_digit()).count();
            if length == 0 {
                return None;
            }
            (&fraction[length..], fraction[..length].bytes().all(|b| b == b'0'))
        }
        None => (rest, true),
    };
    // 24:00:00 is the end of a day; no other time in hour 24
    if text.starts_with("24") && !(text.starts_with("24:00:00") && zero_fraction) {
        return None;
    }
    Some(rest)
}

/// Nothing, `Z`, or `±hh:mm`.
fn timezone(text: &str) -> bool {
    match text.as_bytes().first() {
        None => true,
        Some(b'Z') => text.len() == 1,
        Some(b'+' | b'-') => {
            two(&text[1..], 0, 14)
                .and_then(|r| r.strip_prefix(':'))
                .and_then(|r| two(r, 0, 59))
                .is_some_and(str::is_empty)
                && (text[1..3] != *"14" || &text[4..] == "00")
        }
        _ => false,
    }
}

/// `-?P(nY)?(nM)?(nD)?(T(nH)?(nM)?(n(.n)?S)?)?`, with at least one part.
fn is_duration(value: &str) -> bool {
    let Some(rest) = value.strip_prefix('-').unwrap_or(value).strip_prefix('P') else { return false };
    let (date, time) = match rest.split_once('T') {
        Some((date, time)) => (date, Some(time)),
        None => (rest, None),
    };
    let parts = |mut text: &str, units: &[u8], seconds: bool| -> Option<usize> {
        let mut count = 0;
        let mut next_unit = 0;
        while !text.is_empty() {
            let length = text.bytes().take_while(|b| b.is_ascii_digit() || (seconds && *b == b'.')).count();
            let unit = *text.as_bytes().get(length)?;
            let position = units[next_unit..].iter().position(|&u| u == unit)? + next_unit;
            let number = &text[..length];
            if number.is_empty() || (number.contains('.') && unit != b'S') || !is_decimal(number) {
                return None;
            }
            next_unit = position + 1;
            count += 1;
            text = &text[length + 1..];
        }
        Some(count)
    };
    let Some(date_parts) = parts(date, b"YMD", false) else { return false };
    match time {
        Some(time) => parts(time, b"HMS", true).is_some_and(|n| n > 0),
        None => date_parts > 0,
    }
}

/// A Gregorian value with a UTC timezone written `Z`, as it also may be written `+00:00` or `-00:00`.
fn utc_as_z(value: &str) -> Cow<'_, str> {
    match value.strip_suffix("+00:00").or_else(|| value.strip_suffix("-00:00")) {
        Some(rest) => Cow::Owned(format!("{rest}Z")),
        None => Cow::Borrowed(value),
    }
}

/// A duration as signed months and seconds, from text `is_duration` accepts.
fn duration_value(value: &str) -> Option<(i128, f64)> {
    let negative = value.starts_with('-');
    let rest = value.strip_prefix('-').unwrap_or(value).strip_prefix('P')?;
    let (mut months, mut seconds) = (0i128, 0f64);
    let mut in_time = false;
    let mut number = String::new();
    for c in rest.chars() {
        match c {
            'T' => in_time = true,
            '0'..='9' | '.' => number.push(c),
            unit => {
                let n: f64 = number.parse().ok()?;
                match (in_time, unit) {
                    (false, 'Y') => months += number.parse::<i128>().ok()? * 12,
                    (false, 'M') => months += number.parse::<i128>().ok()?,
                    (false, 'D') => seconds += n * 86400.0,
                    (true, 'H') => seconds += n * 3600.0,
                    (true, 'M') => seconds += n * 60.0,
                    (true, 'S') => seconds += n,
                    _ => return None,
                }
                number.clear();
            }
        }
    }
    Some(if negative { (-months, -seconds) } else { (months, seconds) })
}

/// Orders durations as XSD does, by adding them to four dateTimes; None when they do not agree (P1M and P30D).
fn compare_durations(a: &str, b: &str) -> Option<std::cmp::Ordering> {
    let (a, b) = (duration_value(a)?, duration_value(b)?);
    // Seconds from 1970 of the first of a month, months counted from year 0
    let first_of = |months: i128| {
        let (year, month) = (months.div_euclid(12), months.rem_euclid(12) + 1);
        let y = if month <= 2 { year - 1 } else { year };
        let era = y.div_euclid(400);
        let year_of_era = y - era * 400;
        let day_of_year = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5;
        let days = era * 146097 + year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year - 719468;
        days as f64 * 86400.0
    };
    let mut order = None;
    for start in [1696 * 12 + 8, 1697 * 12 + 1, 1903 * 12 + 2, 1903 * 12 + 6] {
        let x = first_of(start + a.0) + a.1;
        let y = first_of(start + b.0) + b.1;
        let this = x.partial_cmp(&y)?;
        if order.is_some_and(|o| o != this) {
            return None;
        }
        order = Some(this);
    }
    order
}

fn is_base64(value: &str) -> bool {
    let bytes: Vec<u8> = value.bytes().filter(|b| *b != b' ').collect();
    let data = bytes.iter().rposition(|&b| b != b'=').map_or(0, |p| p + 1);
    bytes.len().is_multiple_of(4)
        && bytes.len() - data <= 2
        && bytes[..data].iter().all(|b| b.is_ascii_alphanumeric() || *b == b'+' || *b == b'/')
}

/// The facets of one restriction step.
#[derive(Debug, Clone, Default)]
struct Facets {
    enumeration: Vec<String>,
    length: Option<usize>,
    min_length: Option<usize>,
    max_length: Option<usize>,
    min_inclusive: Option<String>,
    max_inclusive: Option<String>,
    min_exclusive: Option<String>,
    max_exclusive: Option<String>,
    total_digits: Option<usize>,
    fraction_digits: Option<usize>,
    /// The `pattern`s of the step, one of which the value must match.
    patterns: Vec<Regex>,
}

#[derive(Debug, Clone)]
enum SimpleKind {
    Atomic(Builtin),
    List(Box<SimpleType>),
    Union(Vec<SimpleType>),
}

#[derive(Debug, Clone)]
struct SimpleType {
    kind: SimpleKind,
    /// The `whiteSpace` facet of a restriction, over that of the type.
    white_space: Option<WhiteSpace>,
    /// The facets of every restriction, from the base down; a value must satisfy all.
    facets: Vec<Facets>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WhiteSpace {
    Preserve,
    Replace,
    Collapse,
}

impl SimpleType {
    fn any() -> SimpleType {
        SimpleType { kind: SimpleKind::Atomic(Builtin::AnySimple), facets: Vec::new(), white_space: None }
    }

    fn primitive(&self) -> Option<Builtin> {
        match &self.kind {
            SimpleKind::Atomic(builtin) => Some(*builtin),
            _ => None,
        }
    }

    /// The value of text after the whitespace handling of the type: kept, replaced by spaces, or collapsed.
    fn normalized<'t>(&self, raw: &'t str) -> Cow<'t, str> {
        let is_space = |c: char| matches!(c, ' ' | '\t' | '\n' | '\r');
        let white_space = self.white_space.unwrap_or(match self.primitive() {
            Some(Builtin::String) | Some(Builtin::AnySimple) => WhiteSpace::Preserve,
            Some(Builtin::NormalizedString) => WhiteSpace::Replace,
            _ => WhiteSpace::Collapse,
        });
        match white_space {
            WhiteSpace::Preserve => Cow::Borrowed(raw),
            WhiteSpace::Replace if raw.contains(['\t', '\n', '\r']) => Cow::Owned(raw.replace(['\t', '\n', '\r'], " ")),
            WhiteSpace::Replace => Cow::Borrowed(raw),
            WhiteSpace::Collapse => {
                let trimmed = raw.trim_matches(is_space);
                if trimmed.contains(['\t', '\n', '\r']) || trimmed.contains("  ") {
                    Cow::Owned(trimmed.split(is_space).filter(|p| !p.is_empty()).collect::<Vec<_>>().join(" "))
                } else {
                    Cow::Borrowed(trimmed)
                }
            }
        }
    }

    /// Checks `raw` text; the error says why it does not fit.
    fn check(&self, raw: &str) -> Result<(), String> {
        let value = self.normalized(raw);
        let value = value.as_ref();
        match &self.kind {
            SimpleKind::Atomic(builtin) => {
                if !builtin.accepts(value) {
                    return Err("is not a valid value of its type".into());
                }
            }
            SimpleKind::List(item) => {
                for part in value.split(' ').filter(|p| !p.is_empty()) {
                    item.check(part)?;
                }
            }
            SimpleKind::Union(members) => {
                if !members.iter().any(|m| m.check(value).is_ok()) {
                    return Err("is not a valid value of any type of its union".into());
                }
            }
        }
        for facets in &self.facets {
            self.check_facets(facets, value)?;
        }
        Ok(())
    }

    fn check_facets(&self, facets: &Facets, value: &str) -> Result<(), String> {
        if !facets.patterns.is_empty() && !facets.patterns.iter().any(|p| p.is_match(value)) {
            return Err("does not match the pattern of its type".into());
        }
        if !facets.enumeration.is_empty() && !facets.enumeration.iter().any(|e| self.equal(e, value)) {
            return Err("is not one of the values its type enumerates".into());
        }
        let length = match &self.kind {
            SimpleKind::List(_) | SimpleKind::Atomic(Builtin::NmTokens | Builtin::NcNames) => {
                value.split(' ').filter(|p| !p.is_empty()).count()
            }
            SimpleKind::Atomic(Builtin::HexBinary) => value.len() / 2,
            SimpleKind::Atomic(Builtin::Base64Binary) => {
                let data: Vec<u8> = value.bytes().filter(|b| *b != b' ').collect();
                data.len() / 4 * 3 - data.iter().rev().take_while(|b| **b == b'=').count()
            }
            _ => value.chars().count(),
        };
        if facets.length.is_some_and(|l| length != l) {
            return Err(format!("does not have length {}", facets.length.unwrap_or_default()));
        }
        if facets.min_length.is_some_and(|l| length < l) {
            return Err(format!("is shorter than {}", facets.min_length.unwrap_or_default()));
        }
        if facets.max_length.is_some_and(|l| length > l) {
            return Err(format!("is longer than {}", facets.max_length.unwrap_or_default()));
        }
        use std::cmp::Ordering::*;
        let bounds = [
            (&facets.min_inclusive, [Greater, Equal], "is below the minimum"),
            (&facets.max_inclusive, [Less, Equal], "is above the maximum"),
            (&facets.min_exclusive, [Greater, Greater], "is not above the exclusive minimum"),
            (&facets.max_exclusive, [Less, Less], "is not below the exclusive maximum"),
        ];
        for (bound, allowed, message) in bounds {
            if let Some(bound) = bound {
                match self.compare(value, bound) {
                    Some(order) if allowed.contains(&order) => {}
                    _ => return Err(format!("{message} {bound}")),
                }
            }
        }
        if facets.total_digits.is_some() || facets.fraction_digits.is_some() {
            let digits = value.trim_start_matches(['+', '-']);
            let (integer, fraction) = digits.split_once('.').unwrap_or((digits, ""));
            let integer = integer.trim_start_matches('0');
            let fraction = fraction.trim_end_matches('0');
            if facets.total_digits.is_some_and(|t| integer.len() + fraction.len() > t) {
                return Err(format!("has more than {} digits", facets.total_digits.unwrap_or_default()));
            }
            if facets.fraction_digits.is_some_and(|f| fraction.len() > f) {
                return Err(format!("has more than {} fraction digits", facets.fraction_digits.unwrap_or_default()));
            }
        }
        Ok(())
    }

    fn equal(&self, a: &str, b: &str) -> bool {
        let boolean = |v: &str| match v.trim() {
            "true" | "1" => Some(true),
            "false" | "0" => Some(false),
            _ => None,
        };
        a == b
            || match self.primitive() {
                Some(builtin) if builtin.is_numeric() => self.compare(a, b) == Some(std::cmp::Ordering::Equal),
                Some(Builtin::Duration | Builtin::Date | Builtin::DateTime | Builtin::Time) => {
                    self.compare(a, b) == Some(std::cmp::Ordering::Equal)
                }
                Some(Builtin::Boolean) => boolean(a).is_some() && boolean(a) == boolean(b),
                Some(Builtin::HexBinary) => a.eq_ignore_ascii_case(b),
                Some(Builtin::Base64Binary) => a.bytes().filter(|&c| c != b' ').eq(b.bytes().filter(|&c| c != b' ')),
                Some(Builtin::GYear | Builtin::GYearMonth | Builtin::GMonth | Builtin::GMonthDay | Builtin::GDay) => {
                    utc_as_z(a) == utc_as_z(b)
                }
                _ => false,
            }
    }

    /// Whether two texts are the same value of the type, as a fixed value must be.
    fn same_value(&self, a: &str, b: &str) -> bool {
        self.equal(&self.normalized(a), &self.normalized(b))
    }

    /// Orders values: numbers by value, dates and times with timezones as instants, else dates by year and then
    /// their text, times by their text, and durations partially (None when not ordered).
    fn compare(&self, a: &str, b: &str) -> Option<std::cmp::Ordering> {
        match self.primitive() {
            Some(builtin) if builtin.is_numeric() => {
                let parse = |text: &str| match text {
                    "INF" | "+INF" => Some(f64::INFINITY),
                    "-INF" => Some(f64::NEG_INFINITY),
                    _ => text.parse::<f64>().ok(),
                };
                if let (Builtin::Integer(..), Ok(x), Ok(y)) = (builtin, a.parse::<i128>(), b.trim().parse::<i128>()) {
                    return Some(x.cmp(&y));
                }
                if builtin != Builtin::Float && is_decimal(a) && is_decimal(b.trim()) {
                    return Some(compare_decimals(a, b.trim()));
                }
                parse(a)?.partial_cmp(&parse(b.trim())?)
            }
            Some(builtin @ (Builtin::Date | Builtin::DateTime | Builtin::Time)) => {
                let b = b.trim();
                // A value without a timezone is read as UTC, and is in fact up to 14 hours either side of it
                let at = |text: &str| match instant(text, builtin) {
                    Some(at) => Some((at, true)),
                    None => instant(&format!("{text}Z"), builtin).map(|at| (at, false)),
                };
                match (at(a), at(b)) {
                    (Some((x, zoned_x)), Some((y, zoned_y))) if zoned_x == zoned_y => Some(x.cmp(&y)),
                    (Some((x, zoned_x)), Some((y, _))) => {
                        let (local, zoned) = if zoned_x { (&y, &x) } else { (&x, &y) };
                        let order = if (local.0 + 840, &local.1) < (zoned.0, &zoned.1) {
                            std::cmp::Ordering::Less
                        } else if (local.0 - 840, &local.1) > (zoned.0, &zoned.1) {
                            std::cmp::Ordering::Greater
                        } else {
                            return None;
                        };
                        Some(if zoned_x { order.reverse() } else { order })
                    }
                    _ => Some(if builtin == Builtin::Time { a.cmp(b) } else { compare_dated(a, b) }),
                }
            }
            Some(Builtin::GYear | Builtin::GYearMonth) => Some(compare_dated(&utc_as_z(a), &utc_as_z(b.trim()))),
            Some(Builtin::GMonth | Builtin::GMonthDay | Builtin::GDay) => Some(utc_as_z(a).cmp(&utc_as_z(b.trim()))),
            Some(Builtin::Duration) => compare_durations(a, b.trim()),
            _ => Some(a.cmp(b.trim())),
        }
    }
}

#[derive(Debug, Clone)]
struct AttributeDecl {
    name: String,
    ty: SimpleType,
    required: bool,
    fixed: Option<String>,
}

#[derive(Debug, Clone)]
enum Content {
    Empty,
    Simple(SimpleType),
    Elements(Particle),
}

#[derive(Debug, Clone)]
struct ComplexType {
    attributes: Vec<AttributeDecl>,
    any_attribute: bool,
    content: Content,
    mixed: bool,
}

#[derive(Debug, Clone)]
enum TypeDef {
    /// `anyType`, or no type: any content.
    Any,
    Simple(SimpleType),
    Complex(ComplexType),
}

type TypeId = usize;

#[derive(Debug, Clone)]
struct ElementDecl {
    name: String,
    ty: TypeId,
    nillable: bool,
    fixed: Option<String>,
    /// The value an empty element takes.
    default: Option<String>,
}

#[derive(Debug, Clone)]
enum Term {
    Element(Box<ElementDecl>),
    Sequence(Vec<Particle>),
    Choice(Vec<Particle>),
    All(Vec<Particle>),
    Any(Namespaces),
}

/// The namespaces a wildcard allows its elements in (`None` is no namespace).
#[derive(Debug, Clone)]
enum Namespaces {
    Any,
    /// `##other`: in a namespace, but not this one, the target namespace.
    Not(Option<String>),
    Only(Vec<Option<String>>),
}

impl Namespaces {
    fn allows(&self, namespace: Option<&str>) -> bool {
        match self {
            Namespaces::Any => true,
            Namespaces::Not(target) => namespace.is_some() && namespace != target.as_deref(),
            Namespaces::Only(list) => list.iter().any(|n| n.as_deref() == namespace),
        }
    }
}

#[derive(Debug, Clone)]
struct Particle {
    term: Term,
    min: u32,
    max: u32,
}

/// A compiled schema, for validating elements.
#[derive(Debug, Clone)]
pub struct Validator {
    types: Vec<TypeDef>,
    /// The declarations elements are validated against, by local name.
    roots: HashMap<String, ElementDecl>,
    /// The declaration of the row tag, which records are validated against.
    row: Option<ElementDecl>,
    /// The named types, built-in ones too, that `xsi:type` can name.
    named: HashMap<String, TypeId>,
}

/// The schema document, while it is compiled.
struct Compiler<'d> {
    doc: &'d Document,
    elements: HashMap<&'d str, NodeId>,
    complex_types: HashMap<&'d str, NodeId>,
    simple_types: HashMap<&'d str, NodeId>,
    groups: HashMap<&'d str, NodeId>,
    attribute_groups: HashMap<&'d str, NodeId>,
    attributes: HashMap<&'d str, NodeId>,
    types: Vec<TypeDef>,
    /// Compiled complex types (and element declarations with inline ones), by their node.
    compiled: HashMap<NodeId, TypeId>,
    /// The types still being compiled: a base that is one of them is a circular definition.
    pending: Vec<NodeId>,
    depth: usize,
    target_namespace: Option<String>,
    /// The global elements of each substitution group, by the head's name.
    substitutes: HashMap<&'d str, Vec<NodeId>>,
}

fn occurs(doc: &Document, id: NodeId) -> (u32, u32) {
    let parse =
        |name: &str| doc.attribute(id, name).map(|v| v.trim().parse::<u64>().map(|n| n.min(MAX_OCCURS.into()) as u32));
    let min = match parse("minOccurs") {
        Some(Ok(n)) => n,
        _ => 1,
    };
    let max = match doc.attribute(id, "maxOccurs").map(str::trim) {
        Some("unbounded") => u32::MAX,
        _ => match parse("maxOccurs") {
            Some(Ok(n)) => n,
            _ => 1,
        },
    };
    (min, max.max(min))
}

impl<'d> Compiler<'d> {
    fn elements_of(&self, id: NodeId) -> impl Iterator<Item = NodeId> + 'd {
        let doc = self.doc;
        doc.children(id).filter(move |&c| doc.kind(c) == NodeKind::Element)
    }

    fn child(&self, id: NodeId, name: &str) -> Option<NodeId> {
        self.elements_of(id).find(|&c| self.doc.local_name(c) == name)
    }

    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_NESTING {
            return Err(format!("the XSD nests declarations more than {MAX_NESTING} deep"));
        }
        Ok(())
    }

    fn add(&mut self, ty: TypeDef) -> TypeId {
        self.types.push(ty);
        self.types.len() - 1
    }

    fn element_decl(&mut self, id: NodeId) -> Result<ElementDecl, String> {
        let doc = self.doc;
        let declaration = match doc.attribute(id, "ref").and_then(|r| self.elements.get(local(r))) {
            Some(&target) => target,
            None => id,
        };
        let name = doc.attribute(declaration, "name").or(doc.attribute(id, "ref").map(local)).unwrap_or("");
        let ty = self.element_type(declaration)?;
        Ok(ElementDecl {
            name: local(name).to_string(),
            ty,
            nillable: doc.attribute(declaration, "nillable").map(str::trim) == Some("true"),
            fixed: doc.attribute(declaration, "fixed").map(str::to_string),
            default: doc.attribute(declaration, "default").map(str::to_string),
        })
    }

    /// An element particle: its declaration, or for the head of a substitution group, a choice of the head (unless
    /// abstract) and the members of the group.
    fn element_term(&mut self, id: NodeId) -> Result<Term, String> {
        let doc = self.doc;
        let head = doc.attribute(id, "ref").map(local).filter(|r| self.substitutes.contains_key(r));
        let Some(head) = head else { return Ok(Term::Element(Box::new(self.element_decl(id)?))) };
        let abstract_ = |node: NodeId| doc.attribute(node, "abstract").map(str::trim) == Some("true");
        let one = |term| Particle { term, min: 1, max: 1 };
        let mut choices = Vec::new();
        if !self.elements.get(head).is_some_and(|&h| abstract_(h)) {
            choices.push(one(Term::Element(Box::new(self.element_decl(id)?))));
        }
        // A member without a type of its own has the type of its head
        let untyped = |node: NodeId| {
            doc.attribute(node, "type").is_none()
                && !doc.children(node).any(|c| {
                    doc.kind(c) == NodeKind::Element && matches!(doc.local_name(c), "complexType" | "simpleType")
                })
        };
        let head_type = self.element_decl(id)?.ty;
        let (mut queue, mut seen) = (vec![(head, head_type)], vec![head]);
        while let Some((name, name_type)) = queue.pop() {
            for member in self.substitutes.get(name).cloned().unwrap_or_default() {
                let Some(member_name) = doc.attribute(member, "name") else { continue };
                if seen.contains(&member_name) {
                    continue;
                }
                seen.push(member_name);
                let mut decl = self.element_decl(member)?;
                if untyped(member) {
                    decl.ty = name_type;
                }
                queue.push((member_name, decl.ty));
                if !abstract_(member) {
                    choices.push(one(Term::Element(Box::new(decl))));
                }
            }
        }
        Ok(Term::Choice(choices))
    }

    fn element_type(&mut self, id: NodeId) -> Result<TypeId, String> {
        if let Some(&ty) = self.compiled.get(&id) {
            return Ok(ty);
        }
        let doc = self.doc;
        if let Some(type_name) = doc.attribute(id, "type") {
            return self.named_type(type_name);
        }
        if let Some(complex) = self.child(id, "complexType") {
            let ty = self.complex_type(complex)?;
            self.compiled.insert(id, ty);
            return Ok(ty);
        }
        if let Some(simple) = self.child(id, "simpleType") {
            let simple = self.simple_type(simple)?;
            let ty = self.add(TypeDef::Simple(simple));
            self.compiled.insert(id, ty);
            return Ok(ty);
        }
        let ty = self.add(TypeDef::Any);
        self.compiled.insert(id, ty);
        Ok(ty)
    }

    fn named_type(&mut self, type_name: &str) -> Result<TypeId, String> {
        let name = local(type_name);
        if let Some(&complex) = self.complex_types.get(name) {
            return self.complex_type(complex);
        }
        if let Some(&simple) = self.simple_types.get(name) {
            if let Some(&ty) = self.compiled.get(&simple) {
                return Ok(ty);
            }
            let simple_type = self.simple_type(simple)?;
            let ty = self.add(TypeDef::Simple(simple_type));
            self.compiled.insert(simple, ty);
            return Ok(ty);
        }
        if name == "anyType" {
            return Ok(self.add(TypeDef::Any));
        }
        let builtin =
            Builtin::from_name(name).ok_or_else(|| format!("the XSD refers to an unknown type {type_name}"))?;
        Ok(self.add(TypeDef::Simple(SimpleType {
            kind: SimpleKind::Atomic(builtin),
            facets: Vec::new(),
            white_space: None,
        })))
    }

    /// The simple type a `type` or `base` names; complex types with simple content give that content's type.
    fn named_simple_type(&mut self, type_name: &str) -> Result<SimpleType, String> {
        let ty = self.named_type(type_name)?;
        Ok(match &self.types[ty] {
            TypeDef::Simple(simple) => simple.clone(),
            TypeDef::Complex(ComplexType { content: Content::Simple(simple), .. }) => simple.clone(),
            _ => SimpleType::any(),
        })
    }

    fn simple_type(&mut self, id: NodeId) -> Result<SimpleType, String> {
        self.enter()?;
        let result = self.simple_type_of(id);
        self.depth -= 1;
        result
    }

    fn simple_type_of(&mut self, id: NodeId) -> Result<SimpleType, String> {
        let doc = self.doc;
        if self.pending.contains(&id) {
            return Err("the XSD defines a simple type in terms of itself".into());
        }
        self.pending.push(id);
        let result = (|| {
            for child in self.elements_of(id) {
                match doc.local_name(child) {
                    "restriction" => return self.restriction(child),
                    "list" => {
                        let item = match doc.attribute(child, "itemType") {
                            Some(item) => self.named_simple_type(item)?,
                            None => match self.child(child, "simpleType") {
                                Some(inline) => self.simple_type(inline)?,
                                None => SimpleType::any(),
                            },
                        };
                        return Ok(SimpleType {
                            kind: SimpleKind::List(Box::new(item)),
                            facets: Vec::new(),
                            white_space: None,
                        });
                    }
                    "union" => {
                        let mut members = Vec::new();
                        for name in doc.attribute(child, "memberTypes").unwrap_or("").split_ascii_whitespace() {
                            members.push(self.named_simple_type(name)?);
                        }
                        for inline in self.elements_of(child).filter(|&c| doc.local_name(c) == "simpleType") {
                            members.push(self.simple_type(inline)?);
                        }
                        return Ok(SimpleType {
                            kind: SimpleKind::Union(members),
                            facets: Vec::new(),
                            white_space: None,
                        });
                    }
                    _ => {}
                }
            }
            Ok(SimpleType::any())
        })();
        self.pending.pop();
        result
    }

    /// A restriction of a simple type: its base, with the facets of the restriction.
    fn restriction(&mut self, id: NodeId) -> Result<SimpleType, String> {
        let doc = self.doc;
        let mut base = match doc.attribute(id, "base") {
            Some(base) => self.named_simple_type(base)?,
            None => match self.child(id, "simpleType") {
                Some(inline) => self.simple_type(inline)?,
                None => SimpleType::any(),
            },
        };
        let base_type = base.clone();
        let mut facets = Facets::default();
        let mut any = false;
        // The patterns of a step are alternatives: one this engine does not support leaves them all unchecked
        let mut unsupported_pattern = false;
        for facet in self.elements_of(id) {
            let Some(value) = doc.attribute(facet, "value") else { continue };
            let number = || value.trim().parse::<usize>().ok();
            let text = || Some(value.trim().to_string());
            any = true;
            match doc.local_name(facet) {
                "enumeration" => facets.enumeration.push(value.to_string()),
                "length" => facets.length = number(),
                "minLength" => facets.min_length = number(),
                "maxLength" => facets.max_length = number(),
                "minInclusive" => facets.min_inclusive = text(),
                "maxInclusive" => facets.max_inclusive = text(),
                "minExclusive" => facets.min_exclusive = text(),
                "maxExclusive" => facets.max_exclusive = text(),
                "totalDigits" => facets.total_digits = number(),
                "fractionDigits" => facets.fraction_digits = number(),
                "whiteSpace" => {
                    base.white_space = match value.trim() {
                        "preserve" => Some(WhiteSpace::Preserve),
                        "replace" => Some(WhiteSpace::Replace),
                        "collapse" => Some(WhiteSpace::Collapse),
                        _ => base.white_space,
                    }
                }
                "pattern" => match Regex::new(value) {
                    Ok(regex) => facets.patterns.push(regex),
                    Err(e) if crate::xsd_regex::is_unsupported(&e) => unsupported_pattern = true,
                    Err(e) => return Err(format!("the XSD has an invalid pattern \"{value}\": {e}")),
                },
                _ => {}
            }
        }
        if unsupported_pattern {
            facets.patterns.clear();
        }
        // Enumerated values are values of the base type, whitespace-normalized as it is
        for value in &mut facets.enumeration {
            *value = base_type.normalized(value).into_owned();
        }
        if any {
            base.facets.push(facets);
        }
        Ok(base)
    }

    fn complex_type(&mut self, id: NodeId) -> Result<TypeId, String> {
        if let Some(&ty) = self.compiled.get(&id) {
            return Ok(ty);
        }
        self.enter()?;
        // Registered before its content is compiled, so that elements of their own type refer to it
        let ty = self.add(TypeDef::Any);
        self.compiled.insert(id, ty);
        self.pending.push(id);
        let result = self.complex_type_of(id);
        self.pending.pop();
        self.depth -= 1;
        self.types[ty] = TypeDef::Complex(result?);
        Ok(ty)
    }

    /// The complex type a `base` names, when it is one that is fully compiled.
    fn complex_base(&mut self, base: &str) -> Result<Option<ComplexType>, String> {
        if let Some(&node) = self.complex_types.get(local(base)) {
            if self.pending.contains(&node) {
                return Err("the XSD derives a complex type from itself".into());
            }
        }
        let ty = self.named_type(base)?;
        Ok(match &self.types[ty] {
            TypeDef::Complex(complex) => Some(complex.clone()),
            _ => None,
        })
    }

    fn complex_type_of(&mut self, id: NodeId) -> Result<ComplexType, String> {
        let doc = self.doc;
        let is_true = |node: NodeId| doc.attribute(node, "mixed").map(str::trim) == Some("true");
        let mut complex =
            ComplexType { attributes: Vec::new(), any_attribute: false, content: Content::Empty, mixed: is_true(id) };
        let mut particle = None;
        for child in self.elements_of(id) {
            match doc.local_name(child) {
                "simpleContent" => {
                    for derivation in self.elements_of(child) {
                        let kind = doc.local_name(derivation);
                        if kind != "extension" && kind != "restriction" {
                            continue;
                        }
                        let base = doc.attribute(derivation, "base").unwrap_or("anySimpleType");
                        if let Some(base_type) = self.complex_base(base)? {
                            complex.attributes = base_type.attributes;
                            complex.any_attribute = base_type.any_attribute;
                        }
                        let simple = if kind == "restriction" {
                            self.restriction(derivation)?
                        } else {
                            self.named_simple_type(base)?
                        };
                        complex.content = Content::Simple(simple);
                        self.attributes_of(derivation, &mut complex)?;
                    }
                }
                "complexContent" => {
                    complex.mixed |= is_true(child);
                    for derivation in self.elements_of(child) {
                        let kind = doc.local_name(derivation);
                        if kind != "extension" && kind != "restriction" {
                            continue;
                        }
                        let base = doc.attribute(derivation, "base").unwrap_or("anyType");
                        let base_type = self.complex_base(base)?;
                        if let Some(base_type) = &base_type {
                            complex.attributes = base_type.attributes.clone();
                            complex.any_attribute = base_type.any_attribute;
                        }
                        self.attributes_of(derivation, &mut complex)?;
                        let own = self.particle_of(derivation)?;
                        particle = match (kind, base_type.map(|b| b.content)) {
                            ("extension", Some(Content::Elements(base))) => Some(match own {
                                Some(own) => Particle { term: Term::Sequence(vec![base, own]), min: 1, max: 1 },
                                None => base,
                            }),
                            ("extension", None) if local(base) == "anyType" && own.is_none() => {
                                return Ok(ComplexType {
                                    content: Content::Elements(any_content()),
                                    mixed: true,
                                    any_attribute: true,
                                    ..complex
                                });
                            }
                            _ => own,
                        };
                    }
                }
                _ => {}
            }
        }
        self.attributes_of(id, &mut complex)?;
        if let Some(own) = self.particle_of(id)? {
            particle = Some(own);
        }
        if let Some(particle) = particle {
            complex.content = Content::Elements(particle);
        }
        Ok(complex)
    }

    /// The model group of a complex type or derivation, if it has one.
    fn particle_of(&mut self, id: NodeId) -> Result<Option<Particle>, String> {
        let groups: Vec<NodeId> = self
            .elements_of(id)
            .filter(|&c| matches!(self.doc.local_name(c), "sequence" | "choice" | "all" | "group"))
            .collect();
        match groups.first() {
            Some(&group) => Ok(Some(self.particle(group)?)),
            None => Ok(None),
        }
    }

    fn particle(&mut self, id: NodeId) -> Result<Particle, String> {
        self.enter()?;
        let result = self.particle_inner(id);
        self.depth -= 1;
        result
    }

    fn wildcard_namespaces(&self, id: NodeId) -> Namespaces {
        let target = &self.target_namespace;
        match self.doc.attribute(id, "namespace").map(str::trim) {
            None | Some("##any") => Namespaces::Any,
            Some("##other") => Namespaces::Not(target.clone()),
            Some(list) => Namespaces::Only(
                list.split_ascii_whitespace()
                    .map(|n| match n {
                        "##targetNamespace" => target.clone(),
                        "##local" => None,
                        uri => Some(uri.to_string()),
                    })
                    .collect(),
            ),
        }
    }

    fn particle_inner(&mut self, id: NodeId) -> Result<Particle, String> {
        let doc = self.doc;
        let (min, max) = occurs(doc, id);
        let term = match doc.local_name(id) {
            "element" => self.element_term(id)?,
            "any" => Term::Any(self.wildcard_namespaces(id)),
            "group" => {
                let group = match doc.attribute(id, "ref") {
                    Some(r) => {
                        *self.groups.get(local(r)).ok_or_else(|| format!("the XSD refers to an unknown group {r}"))?
                    }
                    None => id,
                };
                if self.pending.contains(&group) {
                    return Err("the XSD defines a group in terms of itself".into());
                }
                self.pending.push(group);
                let inner = self.particle_of(group);
                self.pending.pop();
                let Some(inner) = inner? else { return Ok(Particle { term: Term::Sequence(Vec::new()), min, max }) };
                return Ok(Particle { term: Term::Sequence(vec![inner]), min, max });
            }
            kind => {
                let mut particles = Vec::new();
                for child in self.elements_of(id) {
                    if matches!(doc.local_name(child), "element" | "any" | "group" | "sequence" | "choice" | "all") {
                        // A particle that may not occur is not part of the content model, not even an empty choice
                        let particle = self.particle(child)?;
                        if particle.max > 0 {
                            particles.push(particle);
                        }
                    }
                }
                match kind {
                    // A choice left with no particles matches empty content, as in Xerces
                    "choice" if particles.is_empty() => Term::Sequence(particles),
                    "choice" => Term::Choice(particles),
                    "all" => Term::All(particles),
                    _ => Term::Sequence(particles),
                }
            }
        };
        Ok(Particle { term, min, max })
    }

    fn attributes_of(&mut self, id: NodeId, complex: &mut ComplexType) -> Result<(), String> {
        let doc = self.doc;
        for child in self.elements_of(id) {
            match doc.local_name(child) {
                "attribute" => {
                    let declaration = match doc.attribute(child, "ref") {
                        Some(r) => self.attributes.get(local(r)).copied().unwrap_or(child),
                        None => child,
                    };
                    let Some(name) = doc.attribute(declaration, "name").or(doc.attribute(child, "ref").map(local))
                    else {
                        continue;
                    };
                    let name = local(name).to_string();
                    complex.attributes.retain(|a| a.name != name);
                    let usage = doc.attribute(child, "use").map(str::trim);
                    if usage == Some("prohibited") {
                        continue;
                    }
                    let ty = match doc.attribute(declaration, "type") {
                        Some(t) => self.named_simple_type(t)?,
                        None => match self.child(declaration, "simpleType") {
                            Some(simple) => self.simple_type(simple)?,
                            None => SimpleType::any(),
                        },
                    };
                    let fixed =
                        doc.attribute(child, "fixed").or(doc.attribute(declaration, "fixed")).map(str::to_string);
                    complex.attributes.push(AttributeDecl { name, ty, required: usage == Some("required"), fixed });
                }
                "attributeGroup" => {
                    let Some(&group) = doc.attribute(child, "ref").and_then(|r| self.attribute_groups.get(local(r)))
                    else {
                        continue;
                    };
                    if self.pending.contains(&group) {
                        return Err("the XSD defines an attribute group in terms of itself".into());
                    }
                    self.pending.push(group);
                    self.enter()?;
                    let result = self.attributes_of(group, complex);
                    self.depth -= 1;
                    self.pending.pop();
                    result?;
                }
                "anyAttribute" => complex.any_attribute = true,
                _ => {}
            }
        }
        Ok(())
    }
}

/// Any number of any elements.
fn any_content() -> Particle {
    Particle { term: Term::Any(Namespaces::Any), min: 0, max: u32::MAX }
}

/// A child element being matched against a content model.
#[derive(Clone, Copy)]
struct Child<'a> {
    node: NodeId,
    name: &'a str,
    /// The declaration it matched, once it did; `None` after matching for a wildcard.
    decl: Option<&'a ElementDecl>,
}

/// Matches child elements against a content model, as sets of the positions a particle may end at.
struct Matcher<'a, 'c> {
    doc: &'c Document,
    /// Whether the document is a record without its ancestors' namespace declarations.
    fragment: bool,
    children: &'c mut [Child<'a>],
    /// The furthest position some element matched to, for the error.
    furthest: usize,
}

impl<'a> Matcher<'a, '_> {
    /// Matches as many children as possible at every step, the end position if that consumes some children and
    /// satisfies the model. Content models are deterministic, so this mostly is the match; when it fails, the
    /// position sets decide.
    fn greedy(&mut self, particle: &'a Particle, mut position: usize) -> Option<usize> {
        let mut count = 0;
        while count < particle.max {
            match self.greedy_term(&particle.term, position) {
                Some(end) if end > position => {
                    position = end;
                    count += 1;
                }
                // Matching nothing satisfies any number of further occurrences
                Some(_) => return Some(position),
                None => break,
            }
        }
        (count >= particle.min).then_some(position)
    }

    fn greedy_term(&mut self, term: &'a Term, position: usize) -> Option<usize> {
        match term {
            Term::Element(decl) => {
                let child = self.children.get_mut(position)?;
                if child.name != decl.name {
                    return None;
                }
                child.decl = Some(decl);
                self.furthest = self.furthest.max(position + 1);
                Some(position + 1)
            }
            Term::Any(namespaces) => {
                let child = self.children.get(position)?;
                self.allows(namespaces, child.node).then_some(position + 1)
            }
            Term::Sequence(particles) => {
                particles.iter().try_fold(position, |position, particle| self.greedy(particle, position))
            }
            Term::Choice(particles) => {
                let mut empty = None;
                for particle in particles {
                    match self.greedy(particle, position) {
                        Some(end) if end > position => return Some(end),
                        Some(end) => empty = Some(end),
                        None => {}
                    }
                }
                empty
            }
            Term::All(particles) => {
                // Each child to the first member that takes it and has occurrences left
                let mut counts = vec![0u32; particles.len()];
                let by_name: Option<HashMap<&str, usize>> =
                    (particles.len() > 16 && particles.iter().all(|p| matches!(p.term, Term::Element(_)))).then(|| {
                        let mut names = HashMap::new();
                        for (i, p) in particles.iter().enumerate().rev() {
                            if let Term::Element(decl) = &p.term {
                                names.insert(decl.name.as_str(), i);
                            }
                        }
                        names
                    });
                let mut position = position;
                loop {
                    let found = match &by_name {
                        Some(names) => self
                            .children
                            .get(position)
                            .and_then(|child| names.get(child.name).copied())
                            .filter(|&i| counts[i] < particles[i].max)
                            .and_then(|i| self.greedy_term(&particles[i].term, position).map(|end| (i, end))),
                        None => particles.iter().enumerate().find_map(|(i, p)| {
                            if counts[i] >= p.max {
                                return None;
                            }
                            self.greedy_term(&p.term, position).filter(|&end| end > position).map(|end| (i, end))
                        }),
                    };
                    let Some((member, end)) = found.filter(|&(_, end)| end > position) else { break };
                    counts[member] += 1;
                    position = end;
                }
                particles.iter().zip(&counts).all(|(p, &c)| c >= p.min).then_some(position)
            }
        }
    }

    /// Whether a wildcard takes an element; in a record, one whose namespace is not declared in it.
    fn allows(&self, namespaces: &Namespaces, node: NodeId) -> bool {
        let doc = self.doc;
        let prefix = doc.prefix(node);
        match doc.lookup_namespace(node, prefix.unwrap_or("")) {
            Some(uri) => namespaces.allows(Some(uri)),
            None if self.fragment && !declares(doc, node, prefix.unwrap_or("")) => true,
            None => namespaces.allows(None),
        }
    }

    fn particle(&mut self, particle: &'a Particle, from: &[bool]) -> Vec<bool> {
        let n = from.len();
        let mut result = vec![false; n];
        if particle.min == 0 {
            result.copy_from_slice(from);
        }
        let mut current = from.to_vec();
        let mut count = 0u32;
        while count < particle.max {
            let next = self.term(&particle.term, &current);
            count += 1;
            if next.iter().all(|b| !b) {
                break;
            }
            let fixpoint = next == current;
            let mut grew = false;
            if count >= particle.min || fixpoint {
                for (r, &x) in result.iter_mut().zip(&next) {
                    grew |= x && !*r;
                    *r |= x;
                }
                if !grew || fixpoint {
                    break;
                }
            }
            current = next;
        }
        result
    }

    fn term(&mut self, term: &'a Term, from: &[bool]) -> Vec<bool> {
        let n = from.len();
        let mut result = vec![false; n];
        match term {
            Term::Element(decl) => {
                for position in (0..n - 1).filter(|&p| from[p]) {
                    if self.children[position].name == decl.name {
                        result[position + 1] = true;
                        self.furthest = self.furthest.max(position + 1);
                        self.children[position].decl.get_or_insert(decl);
                    }
                }
            }
            Term::Any(namespaces) => {
                for position in (0..n - 1).filter(|&p| from[p]) {
                    if !self.allows(namespaces, self.children[position].node) {
                        continue;
                    }
                    result[position + 1] = true;
                    self.furthest = self.furthest.max(position + 1);
                }
            }
            Term::Sequence(particles) => {
                result.copy_from_slice(from);
                for particle in particles {
                    result = self.particle(particle, &result);
                }
            }
            Term::Choice(particles) => {
                for particle in particles {
                    for (r, x) in result.iter_mut().zip(self.particle(particle, from)) {
                        *r |= x;
                    }
                }
            }
            Term::All(particles) => {
                // Every member once at most (or its maxOccurs), in any order, each its minOccurs at least
                let start_mins = particles.iter().all(|p| p.min == 0);
                for start in (0..n).filter(|&p| from[p]) {
                    let mut counts = vec![0u32; particles.len()];
                    if start_mins {
                        result[start] = true;
                    }
                    let mut position = start;
                    while position < n - 1 {
                        let single = vec_at(n, position);
                        let found = particles.iter().enumerate().find_map(|(i, p)| {
                            if counts[i] >= p.max {
                                return None;
                            }
                            let ends = self.term(&p.term, &single);
                            ends.iter().rposition(|&b| b).map(|end| (i, end))
                        });
                        let Some((member, end)) = found else { break };
                        if end == position {
                            break;
                        }
                        counts[member] += 1;
                        position = end;
                        if particles.iter().zip(&counts).all(|(p, &c)| c >= p.min) {
                            result[position] = true;
                        }
                    }
                }
            }
        }
        result
    }
}

/// Whether an element or an ancestor declares a prefix (`""` the default namespace), as `xmlns=""` does too.
fn declares(doc: &Document, node: NodeId, prefix: &str) -> bool {
    let mut current = Some(node);
    while let Some(element) = current.filter(|&e| doc.kind(e) == NodeKind::Element) {
        if doc.namespace_declarations(element).any(|(p, _)| p == prefix) {
            return true;
        }
        current = doc.parent(element);
    }
    false
}

fn vec_at(n: usize, position: usize) -> Vec<bool> {
    let mut v = vec![false; n];
    v[position] = true;
    v
}

impl Validator {
    /// Compiles an XSD. Elements are validated against the declaration of their name, or with a `row_tag`, of that
    /// name: a global one, else the first local one.
    pub fn new(xsd: &[u8], row_tag: Option<&str>) -> Result<Validator, String> {
        let doc = Document::parse(xsd, &ParseOptions { ignore_namespaces: false, keep_whitespace_text: false })
            .map_err(|e| format!("the XSD is not well-formed: {e}"))?;
        let root = doc.document_element();
        if doc.local_name(root) != "schema" {
            return Err(format!("the document element is <{}>, not <xs:schema>", doc.name(root)));
        }
        let mut compiler = Compiler {
            doc: &doc,
            elements: HashMap::new(),
            complex_types: HashMap::new(),
            simple_types: HashMap::new(),
            groups: HashMap::new(),
            attribute_groups: HashMap::new(),
            attributes: HashMap::new(),
            types: Vec::new(),
            compiled: HashMap::new(),
            pending: Vec::new(),
            depth: 0,
            target_namespace: doc.attribute(root, "targetNamespace").map(str::to_string),
            substitutes: HashMap::new(),
        };
        for child in compiler.elements_of(root).collect::<Vec<_>>() {
            let Some(name) = doc.attribute(child, "name") else { continue };
            let map = match doc.local_name(child) {
                "element" => &mut compiler.elements,
                "complexType" => &mut compiler.complex_types,
                "simpleType" => &mut compiler.simple_types,
                "group" => &mut compiler.groups,
                "attributeGroup" => &mut compiler.attribute_groups,
                "attribute" => &mut compiler.attributes,
                _ => continue,
            };
            map.entry(name).or_insert(child);
            if doc.local_name(child) == "element" {
                if let Some(head) = doc.attribute(child, "substitutionGroup") {
                    // XSD 1.1 allows several heads
                    for head in head.split_ascii_whitespace() {
                        compiler.substitutes.entry(local(head)).or_default().push(child);
                    }
                }
            }
        }
        let mut roots = HashMap::new();
        let mut row = None;
        match row_tag.map(local) {
            Some(tag) => {
                let element = compiler.elements.get(tag).copied().or_else(|| {
                    (root.0..doc.subtree_end(root)).map(NodeId).find(|&id| {
                        doc.kind(id) == NodeKind::Element
                            && doc.local_name(id) == "element"
                            && doc.attribute(id, "name") == Some(tag)
                    })
                });
                let element = element.ok_or_else(|| format!("the XSD declares no element <{tag}>"))?;
                row = Some(compiler.element_decl(element)?);
            }
            None => {
                let mut globals: Vec<(&str, NodeId)> = compiler.elements.iter().map(|(n, id)| (*n, *id)).collect();
                globals.sort_by_key(|(_, id)| *id);
                for (name, id) in globals {
                    let decl = compiler.element_decl(id)?;
                    roots.insert(name.to_string(), decl);
                }
                // Records are usually local elements, of the document element: the first declaration of each name
                for id in (root.0..doc.subtree_end(root)).map(NodeId) {
                    if doc.kind(id) != NodeKind::Element || doc.local_name(id) != "element" {
                        continue;
                    }
                    let Some(name) = doc.attribute(id, "name") else { continue };
                    if !roots.contains_key(name) {
                        let decl = compiler.element_decl(id)?;
                        roots.insert(name.to_string(), decl);
                    }
                }
            }
        }
        let mut named = HashMap::new();
        let names: Vec<&str> = compiler.complex_types.keys().chain(compiler.simple_types.keys()).copied().collect();
        for name in names.into_iter().chain(BUILTIN_NAMES.iter().copied()).chain(["anyType"]) {
            if let Ok(ty) = compiler.named_type(name) {
                named.entry(name.to_string()).or_insert(ty);
            }
        }
        Ok(Validator { types: compiler.types, roots, row, named })
    }

    /// Validates an XML document (a record): its document element against the declaration of its name.
    pub fn validate(&self, xml: &[u8], scratch: &mut Document) -> Result<(), String> {
        scratch
            .reparse(xml, &ParseOptions { ignore_namespaces: false, keep_whitespace_text: true })
            .map_err(|e| format!("not well-formed: {e}"))?;
        self.check(scratch, false)
    }

    /// Validates a record cut from a larger document, whose ancestors' namespace declarations it lacks: a wildcard
    /// takes an element whose namespace the record does not declare.
    pub fn validate_record(&self, xml: &[u8], scratch: &mut Document) -> Result<(), String> {
        scratch
            .reparse(xml, &ParseOptions { ignore_namespaces: false, keep_whitespace_text: true })
            .map_err(|e| format!("not well-formed: {e}"))?;
        self.check(scratch, true)
    }

    pub fn validate_document(&self, doc: &Document) -> Result<(), String> {
        self.check(doc, false)
    }

    fn check(&self, doc: &Document, fragment: bool) -> Result<(), String> {
        let element = doc.document_element();
        let name = doc.local_name(element);
        let decl = match (&self.row, self.roots.get(name)) {
            // With a row tag, the record is that element whatever its name
            (Some(decl), _) | (None, Some(decl)) => decl,
            (None, None) => return Err(format!("the XSD declares no element <{name}>")),
        };
        self.element(doc, element, decl, 0, fragment, &mut Vec::new())
    }

    /// Validates an element; `stack` holds the children of its ancestors (and is where its own go).
    fn element<'a>(
        &'a self,
        doc: &'a Document,
        id: NodeId,
        decl: &'a ElementDecl,
        depth: usize,
        fragment: bool,
        stack: &mut Vec<Child<'a>>,
    ) -> Result<(), String> {
        let name = doc.name(id);
        if depth > MAX_NESTING {
            return Err(format!("<{name}> nests elements more than {MAX_NESTING} deep"));
        }
        let mut nil = false;
        let mut ty = decl.ty;
        for index in doc.attribute_indices(id) {
            let attribute = doc.attribute_name(index);
            if is_xsi(doc, index) && local(attribute) == "nil" {
                nil = doc.attribute_value(index).trim() == "true";
                if nil && !decl.nillable {
                    return Err(format!("<{name}> is nil, but not nillable"));
                }
            }
            if is_xsi(doc, index) && local(attribute) == "type" {
                let type_name = doc.attribute_value(index).trim();
                ty = *self
                    .named
                    .get(local(type_name))
                    .ok_or_else(|| format!("<{name}> has an xsi:type {type_name} the XSD does not define"))?;
            }
        }
        let ty = &self.types[ty];
        let children = || doc.children(id).filter(|&c| doc.kind(c) == NodeKind::Element);
        if nil && (children().next().is_some() || !doc.string_value(id).trim().is_empty()) {
            return Err(format!("<{name}> is nil, but has content"));
        }
        let attributes = |declared: &[AttributeDecl], any: bool| -> Result<(), String> {
            for index in doc.attribute_indices(id) {
                let attribute = doc.attribute_name(index);
                if is_xsi(doc, index) || attribute.starts_with("xml:") {
                    continue;
                }
                match declared.iter().find(|a| a.name == local(attribute)) {
                    Some(a) => {
                        let value = doc.attribute_value(index);
                        a.ty.check(value).map_err(|e| format!("attribute {attribute} of <{name}>: \"{value}\" {e}"))?;
                        if a.fixed.as_deref().is_some_and(|f| !a.ty.same_value(f, value)) {
                            return Err(format!("attribute {attribute} of <{name}> is not its fixed value"));
                        }
                    }
                    None if any => {}
                    None => return Err(format!("<{name}> has an undeclared attribute {attribute}")),
                }
            }
            for a in declared.iter().filter(|a| a.required) {
                if !doc.attribute_indices(id).any(|i| local(doc.attribute_name(i)) == a.name) {
                    return Err(format!("<{name}> lacks the required attribute {}", a.name));
                }
            }
            Ok(())
        };
        let simple = |simple: &SimpleType| -> Result<(), String> {
            if let Some(child) = children().next() {
                return Err(format!("<{name}> has simple content, but a child element <{}>", doc.name(child)));
            }
            if nil {
                return Ok(());
            }
            let mut text = doc.string_value(id);
            if text.is_empty() {
                // An empty element takes the default or fixed value of its declaration
                if let Some(value) = decl.fixed.as_ref().or(decl.default.as_ref()) {
                    text = value.clone().into();
                }
            }
            simple.check(&text).map_err(|e| format!("the text of <{name}> \"{}\" {e}", shorten(&text)))?;
            if decl.fixed.as_deref().is_some_and(|f| !simple.same_value(f, &text)) {
                return Err(format!("<{name}> does not have its fixed value"));
            }
            Ok(())
        };
        match ty {
            TypeDef::Any => Ok(()),
            TypeDef::Simple(simple_type) => {
                attributes(&[], false)?;
                simple(simple_type)
            }
            TypeDef::Complex(complex) => {
                attributes(&complex.attributes, complex.any_attribute)?;
                match &complex.content {
                    Content::Simple(simple_type) => simple(simple_type),
                    Content::Empty => {
                        if let Some(child) = children().next() {
                            return Err(format!(
                                "<{name}> must be empty, but has a child element <{}>",
                                doc.name(child)
                            ));
                        }
                        if !complex.mixed && !doc.string_value(id).trim().is_empty() {
                            return Err(format!("<{name}> must be empty, but has text"));
                        }
                        Ok(())
                    }
                    Content::Elements(particle) => {
                        if !complex.mixed && !nil {
                            let text = doc.children(id).find(|&c| {
                                doc.kind(c) == NodeKind::Text
                                    && !doc.text(c).trim_matches([' ', '\t', '\n', '\r']).is_empty()
                            });
                            if text.is_some() {
                                return Err(format!("<{name}> has element-only content, but text"));
                            }
                        }
                        if nil {
                            return Ok(());
                        }
                        let base = stack.len();
                        stack.extend(children().map(|c| Child { node: c, name: doc.local_name(c), decl: None }));
                        let n = stack.len() - base + 1;
                        let mut matcher = Matcher { doc, fragment, children: &mut stack[base..], furthest: 0 };
                        if matcher.greedy(particle, 0) != Some(n - 1) {
                            let ends = if n > MAX_EXACT_MATCH {
                                // Matching position sets is quadratic in the children: the greedy match decides
                                vec![false; n]
                            } else {
                                matcher.children.iter_mut().for_each(|c| c.decl = None);
                                matcher.particle(particle, &vec_at(n, 0))
                            };
                            let furthest = matcher.furthest;
                            if !ends[n - 1] {
                                let unexpected = stack.get(base + furthest).map(|c| c.node);
                                stack.truncate(base);
                                return Err(match unexpected {
                                    Some(child) if !ends[furthest] || furthest < n - 1 => {
                                        format!("<{name}> has an unexpected child element <{}>", doc.name(child))
                                    }
                                    _ => format!("<{name}> lacks a required child element"),
                                });
                            }
                        }
                        let end = stack.len();
                        for index in base..end {
                            let child = stack[index];
                            if let Some(decl) = child.decl {
                                if let Err(e) = self.element(doc, child.node, decl, depth + 1, fragment, stack) {
                                    stack.truncate(base);
                                    return Err(e);
                                }
                            }
                        }
                        stack.truncate(base);
                        Ok(())
                    }
                }
            }
        }
    }
}

fn is_xsi(doc: &Document, index: u32) -> bool {
    let name = doc.attribute_name(index);
    doc.attribute_namespace_uri(index) == Some(XSI_NAMESPACE) || name.starts_with("xsi:")
}

fn shorten(text: &str) -> String {
    if text.len() <= 60 {
        return text.to_string();
    }
    let mut cut = 60;
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    format!("{}...", &text[..cut])
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOOKS: &str = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
      <xs:simpleType name="genre"><xs:restriction base="xs:string">
        <xs:enumeration value="Fiction"/><xs:enumeration value="Computer"/></xs:restriction></xs:simpleType>
      <xs:simpleType name="price"><xs:restriction base="xs:decimal">
        <xs:minInclusive value="0"/><xs:fractionDigits value="2"/></xs:restriction></xs:simpleType>
      <xs:element name="book">
        <xs:complexType>
          <xs:sequence>
            <xs:element name="author" type="xs:string" maxOccurs="unbounded"/>
            <xs:element name="title"><xs:complexType><xs:simpleContent><xs:extension base="xs:string">
              <xs:attribute name="lang" type="xs:language"/></xs:extension></xs:simpleContent></xs:complexType></xs:element>
            <xs:element name="genre" type="genre" minOccurs="0"/>
            <xs:choice><xs:element name="price" type="price"/><xs:element name="free" type="xs:boolean"/></xs:choice>
            <xs:element name="published" type="xs:date" minOccurs="0" nillable="true"/>
            <xs:element name="tags" minOccurs="0"><xs:simpleType><xs:list itemType="xs:int"/></xs:simpleType></xs:element>
            <xs:any minOccurs="0" maxOccurs="unbounded" processContents="skip"/>
          </xs:sequence>
          <xs:attribute name="id" use="required"><xs:simpleType><xs:restriction base="xs:ID">
            <xs:pattern value="b\d+"/><xs:pattern value="isbn-[0-9X]{10}"/></xs:restriction></xs:simpleType></xs:attribute>
          <xs:attribute name="pages" type="xs:positiveInteger"/>
        </xs:complexType>
      </xs:element>
    </xs:schema>"#;

    fn check(xsd: &str, xml: &str) -> Result<(), String> {
        let validator = Validator::new(xsd.as_bytes(), None)?;
        validator.validate(xml.as_bytes(), &mut Document::default())
    }

    #[test]
    fn date_time_order() {
        let xsd = |base: &str, facet: &str, value: &str| {
            format!(
                r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:simpleType>
                <xs:restriction base="{base}"><xs:{facet} value="{value}"/></xs:restriction></xs:simpleType>
                </xs:element></xs:schema>"#
            )
        };
        assert!(check(&xsd("xs:time", "maxInclusive", "10:00:00.5"), "<r>10:00:00.50</r>").is_ok());
        assert!(check(&xsd("xs:time", "maxInclusive", "10:00:00.5"), "<r>10:00:00.51</r>").is_err());
        let max = xsd("xs:dateTime", "maxInclusive", "2020-01-01T10:00:00.5");
        assert!(check(&max, "<r>2020-01-01T10:00:00.500</r>").is_ok());
        assert!(check(&max, "<r>2020-01-01T09:00:00Z</r>").is_err());
        assert!(check(&max, "<r>2019-12-31T09:00:00Z</r>").is_ok());
        let one = xsd("xs:dateTime", "enumeration", "2020-01-01T10:00:00+01:00");
        assert!(check(&one, "<r>2020-01-01T09:00:00Z</r>").is_ok());
        assert!(check(&one, "<r>2020-01-01T09:00:00</r>").is_err());
        assert!(check(&xsd("xs:time", "enumeration", "10:00:00.0"), "<r>10:00:00</r>").is_ok());
        assert!(check(&xsd("xs:date", "enumeration", "2020-01-01Z"), "<r>2020-01-01+00:00</r>").is_ok());
        assert!(check(&xsd("xs:gMonthDay", "enumeration", "--12-25+00:00"), "<r>--12-25Z</r>").is_ok());
        assert!(check(&xsd("xs:gYear", "enumeration", "2020"), "<r>2020Z</r>").is_err());
        assert!(check(&xsd("xs:gMonthDay", "maxInclusive", "--12-25+00:00"), "<r>--12-25Z</r>").is_ok());
        assert!(check(&xsd("xs:gYear", "minInclusive", "2020-00:00"), "<r>2020Z</r>").is_ok());
        assert!(check(&xsd("xs:hexBinary", "enumeration", "0F"), "<r>0f</r>").is_ok());
        assert!(check(&xsd("xs:base64Binary", "enumeration", "Zm 9v"), "<r>Zm9v</r>").is_ok());
        assert!(check(&xsd("xs:base64Binary", "enumeration", "Zm9v"), "<r>Zm9w</r>").is_err());
    }

    #[test]
    fn absent_particle_is_no_choice() {
        let xsd = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType>
            <xs:choice><xs:element name="a" minOccurs="0" maxOccurs="0"/><xs:element name="b"/></xs:choice>
            </xs:complexType></xs:element></xs:schema>"#;
        assert!(check(xsd, "<r/>").is_err());
        assert!(check(xsd, "<r><b/></r>").is_ok());
        assert!(check(xsd, "<r><a/></r>").is_err());
        let none = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType>
            <xs:choice minOccurs="2" maxOccurs="2"><xs:element name="a" minOccurs="0" maxOccurs="0"/></xs:choice>
            </xs:complexType></xs:element></xs:schema>"#;
        assert!(check(none, "<r/>").is_ok());
    }

    #[test]
    fn duration_order() {
        use std::cmp::Ordering::*;
        assert_eq!(compare_durations("P1D", "PT23H"), Some(Greater));
        assert_eq!(compare_durations("PT10H", "PT9H"), Some(Greater));
        assert_eq!(compare_durations("P1Y", "P12M"), Some(Equal));
        assert_eq!(compare_durations("P1M", "P27D"), Some(Greater));
        assert_eq!(compare_durations("P1M", "P30D"), None);
        assert_eq!(compare_durations("-P1D", "PT0S"), Some(Less));
        assert_eq!(compare_durations("PT1.5S", "PT1.25S"), Some(Greater));
        let xsd = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:simpleType>
            <xs:restriction base="xs:duration"><xs:maxInclusive value="PT23H"/></xs:restriction></xs:simpleType>
            </xs:element></xs:schema>"#;
        assert!(check(xsd, "<r>PT9H</r>").is_ok());
        assert!(check(xsd, "<r>P1D</r>").is_err());
        assert!(check(xsd, "<r>PT100H</r>").is_err());
        let fixed = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
            <xs:element name="r" type="xs:duration" fixed="PT1H"/></xs:schema>"#;
        assert!(check(fixed, "<r>PT60M</r>").is_ok());
        assert!(check(fixed, "<r>PT61M</r>").is_err());
    }

    #[test]
    fn enumeration_whitespace() {
        let xsd = |base: &str, value: &str| {
            format!(
                r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:simpleType>
                <xs:restriction base="{base}"><xs:enumeration value="{value}"/></xs:restriction></xs:simpleType>
                </xs:element></xs:schema>"#
            )
        };
        // A string keeps its whitespace, in the enumerated value too
        assert!(check(&xsd("xs:string", "New  York"), "<r>New  York</r>").is_ok());
        assert!(check(&xsd("xs:string", "New  York"), "<r>New York</r>").is_err());
        assert!(check(&xsd("xs:string", "5 "), "<r>5</r>").is_err());
        // A token collapses it in both
        assert!(check(&xsd("xs:token", " New  York"), "<r>New York </r>").is_ok());
        assert!(check(&xsd("xs:anyURI", "http://x"), "<r> http://x </r>").is_ok());
        // The value is one of the base type's: a whiteSpace facet beside it does not apply to it
        let collapsed = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:simpleType>
            <xs:restriction base="xs:normalizedString"><xs:enumeration value="a  b"/><xs:whiteSpace value="collapse"/>
            </xs:restriction></xs:simpleType></xs:element></xs:schema>"#;
        assert!(check(collapsed, "<r>a  b</r>").is_err());
    }

    #[test]
    fn invalid_and_unsupported_patterns() {
        let schema = |p: &str| {
            format!(
                r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:simpleType>
                <xs:restriction base="xs:string"><xs:pattern value="{p}"/></xs:restriction></xs:simpleType></xs:element></xs:schema>"#
            )
        };
        for bad in ["[a", "(a", "*", "a**", "a??", "[z-a]"] {
            let error = Validator::new(schema(bad).as_bytes(), None).unwrap_err();
            assert!(error.contains("invalid pattern"), "{bad}: {error}");
        }
        // A property this engine does not know leaves the pattern unchecked
        assert!(check(&schema(r"\p{IsThai}+"), "<r>abc</r>").is_ok());
        assert!(check(&schema("[a-c]+"), "<r>abd</r>").is_err());
    }

    #[test]
    fn substitution_groups_and_xsi_type() {
        let xsd = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
  <xs:element name="h" type="xs:string" abstract="true"/>
  <xs:element name="s" substitutionGroup="h" type="xs:int"/>
  <xs:element name="t" substitutionGroup="s"/>
  <xs:element name="u" substitutionGroup="u"/>
  <xs:complexType name="B"><xs:sequence><xs:element name="a"/></xs:sequence></xs:complexType>
  <xs:complexType name="D"><xs:complexContent><xs:extension base="B"><xs:sequence><xs:element name="b"/></xs:sequence></xs:extension></xs:complexContent></xs:complexType>
  <xs:element name="r"><xs:complexType><xs:sequence>
    <xs:element ref="h" maxOccurs="2"/><xs:element name="v" type="B" minOccurs="0"/>
  </xs:sequence></xs:complexType></xs:element>
</xs:schema>"#;
        let xsi = r#"xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance""#;
        assert!(check(xsd, "<r><s>1</s><t>2</t></r>").is_ok());
        assert!(check(xsd, "<r><h>x</h></r>").is_err(), "an abstract head is not an element");
        assert!(check(xsd, "<r><t>x</t></r>").is_err(), "t has the type of s");
        assert!(check(xsd, "<r><s>1</s><s>2</s><s>3</s></r>").is_err());
        assert!(check(xsd, &format!("<r><s {xsi} xsi:type='xs:string'>x</s></r>")).is_ok());
        assert!(check(xsd, &format!("<r><s>1</s><v {xsi} xsi:type='D'><a/><b/></v></r>")).is_ok());
        assert!(check(xsd, "<r><s>1</s><v><a/><b/></v></r>").is_err());
        assert!(check(xsd, &format!("<r><s>1</s><v {xsi} xsi:type='Nope'><a/></v></r>")).is_err());
    }

    #[test]
    fn books() {
        let ok = |xml: &str| assert_eq!(check(BOOKS, xml), Ok(()), "{xml}");
        let bad = |xml: &str, message: &str| {
            let error = check(BOOKS, xml).expect_err(xml);
            assert!(error.contains(message), "{xml}: {error}");
        };
        ok(r#"<book id="b1"><author>A</author><title lang="en">T</title><price>5.95</price></book>"#);
        ok(r#"<book id="b1" pages=" 12 "><author>A</author><author>B</author><title>T</title><genre>Fiction</genre>
              <free>true</free><published xsi:nil="true" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"/>
              <tags>1 2  3</tags><extra><x/></extra><more/></book>"#);
        bad(r#"<book><author>A</author><title>T</title><price>1</price></book>"#, "required attribute id");
        bad(r#"<book id="b2"><title>T</title><price>1</price></book>"#, "unexpected child element <title>");
        bad(r#"<book id="b2"><author>A</author><title>T</title></book>"#, "lacks a required child");
        bad(r#"<book id="b2"><author>A</author><title>T</title><price>-1</price></book>"#, "below the minimum");
        bad(r#"<book id="b2"><author>A</author><title>T</title><price>1.005</price></book>"#, "fraction digits");
        bad(
            r#"<book id="b2"><author>A</author><title>T</title><genre>Poetry</genre><free>1</free></book>"#,
            "enumerates",
        );
        bad(r#"<book id="b2" pages="0"><author>A</author><title>T</title><free>1</free></book>"#, "attribute pages");
        bad(r#"<book id="b2" x="1"><author>A</author><title>T</title><free>1</free></book>"#, "undeclared attribute x");
        bad(r#"<book id="b2"><author>A</author><title>T<b/></title><free>1</free></book>"#, "simple content");
        bad(
            r#"<book id="b2"><author>A</author><title>T</title><free>1</free><published>2024-13-01</published></book>"#,
            "<published>",
        );
        bad(r#"<book id="b2"><author>A</author><title>T</title><free>1</free><tags>1 x</tags></book>"#, "<tags>");
        bad(r#"<book id="b2">text<author>A</author><title>T</title><free>1</free></book>"#, "element-only");
        ok(r#"<book id="isbn-012345678X"><author>A</author><title>T</title><free>1</free></book>"#);
        bad(r#"<book id="x1"><author>A</author><title>T</title><free>1</free></book>"#, "pattern");
        bad(r#"<magazine/>"#, "no element <magazine>");
    }

    #[test]
    fn models() {
        let xsd = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
          <xs:complexType name="base"><xs:sequence><xs:element name="a" type="xs:int"/></xs:sequence>
            <xs:attribute name="k"/></xs:complexType>
          <xs:complexType name="node"><xs:complexContent><xs:extension base="base">
            <xs:sequence><xs:element name="node" type="node" minOccurs="0" maxOccurs="2"/></xs:sequence>
          </xs:extension></xs:complexContent></xs:complexType>
          <xs:element name="node" type="node"/>
          <xs:element name="all"><xs:complexType><xs:all>
            <xs:element name="x" type="xs:int"/><xs:element name="y" type="xs:int" minOccurs="0"/>
          </xs:all></xs:complexType></xs:element>
          <xs:element name="rep"><xs:complexType><xs:sequence minOccurs="2" maxOccurs="3">
            <xs:element name="p"/><xs:element name="q" minOccurs="0"/></xs:sequence></xs:complexType></xs:element>
          <xs:element name="empty"><xs:complexType><xs:attribute name="v" type="xs:time" fixed="10:00:00"/></xs:complexType></xs:element>
        </xs:schema>"#;
        assert_eq!(
            check(xsd, "<node k='1'><a>1</a><node><a>2</a></node><node><a>3</a><node><a>4</a></node></node></node>"),
            Ok(())
        );
        assert!(check(xsd, "<node><a>1</a><node><a>x</a></node></node>").unwrap_err().contains("<a>"));
        assert!(
            check(xsd, "<node><a>1</a><node><a>1</a></node><node><a>1</a></node><node><a>1</a></node></node>").is_err()
        );
        assert_eq!(check(xsd, "<all><y>1</y><x>2</x></all>"), Ok(()));
        assert_eq!(check(xsd, "<all><x>2</x></all>"), Ok(()));
        assert!(check(xsd, "<all><y>1</y></all>").is_err());
        assert!(check(xsd, "<all><x>1</x><x>2</x></all>").is_err());
        assert_eq!(check(xsd, "<rep><p/><p/><q/></rep>"), Ok(()));
        assert!(check(xsd, "<rep><p/></rep>").is_err());
        assert!(check(xsd, "<rep><p/><p/><p/><p/></rep>").is_err());
        assert_eq!(check(xsd, "<empty v='10:00:00'/>"), Ok(()));
        assert!(check(xsd, "<empty v='11:00:00'/>").unwrap_err().contains("fixed"));
        let defaults = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType><xs:sequence>
            <xs:element name="d" type="xs:int" default="3"/><xs:element name="f" type="xs:int" fixed="5"/>
            </xs:sequence></xs:complexType></xs:element></xs:schema>"#;
        assert!(check(defaults, "<r><d/><f></f></r>").is_ok());
        assert!(check(defaults, "<r><d>x</d><f/></r>").is_err() && check(defaults, "<r><d/><f>6</f></r>").is_err());
        assert!(check(xsd, "<empty>t</empty>").unwrap_err().contains("must be empty"));
        // A fixed value is compared as a value of its type
        let fixed = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType><xs:sequence>
            <xs:element name="n" type="xs:decimal" fixed="1.0"/><xs:element name="s" type="xs:string" fixed="a"/>
            </xs:sequence><xs:attribute name="b" type="xs:boolean" fixed="true"/></xs:complexType></xs:element></xs:schema>"#;
        assert!(check(fixed, "<r b='1'><n> 1 </n><s>a</s></r>").is_ok());
        assert!(check(fixed, "<r b='0'><n>1</n><s>a</s></r>").is_err());
        assert!(check(fixed, "<r><n>1</n><s> a </s></r>").unwrap_err().contains("fixed"));
    }

    #[test]
    fn orders() {
        use std::cmp::Ordering::*;
        assert_eq!(compare_decimals("100000000000000000000", "99999999999999999999.9"), Greater);
        assert_eq!(compare_decimals("-1.50", "-1.5"), Equal);
        assert_eq!(compare_decimals("-0.0", "+0"), Equal);
        assert_eq!(compare_decimals("-2", "-1.9"), Less);
        assert_eq!(compare_decimals("0.01", ".1"), Less);
        assert_eq!(compare_dated("10000-01-01", "9999-12-31"), Greater);
        assert_eq!(compare_dated("-0010-01-01", "-0009-01-01"), Less);
        assert_eq!(compare_dated("-0001-01-01", "0001-01-01"), Less);
        assert_eq!(compare_dated("2020-01-02", "2020-01-01"), Greater);
        let at = |text, builtin| instant(text, builtin).unwrap();
        assert!(at("2020-01-01T01:00:00+02:00", Builtin::DateTime) < at("2020-01-01T00:00:00Z", Builtin::DateTime));
        assert_eq!(at("2020-03-01T00:30:00+01:00", Builtin::DateTime), at("2020-02-29T23:30:00Z", Builtin::DateTime));
        assert_eq!(at("2020-01-01T10:00:05.50Z", Builtin::DateTime), at("2020-01-01T10:00:05.5Z", Builtin::DateTime));
        assert!(at("2020-01-01T10:00:05Z", Builtin::DateTime) < at("2020-01-01T10:00:05.1Z", Builtin::DateTime));
        assert!(at("2020-01-01T10:00:09Z", Builtin::DateTime) < at("2020-01-01T10:00:10Z", Builtin::DateTime));
        assert!(at("1969-12-31T23:59:59Z", Builtin::DateTime) < at("1970-01-01T00:00:00Z", Builtin::DateTime));
        assert!(at("-0001-12-31T00:00:00Z", Builtin::DateTime) < at("0001-01-01T00:00:00Z", Builtin::DateTime));
        assert!(at("2020-01-02+14:00", Builtin::Date) < at("2020-01-01-11:00", Builtin::Date));
        assert!(at("23:00:00-02:00", Builtin::Time) > at("00:30:00Z", Builtin::Time));
        assert_eq!(at("24:00:00Z", Builtin::Time), at("00:00:00-24:00", Builtin::Time));
        assert!(instant("2020-01-01T00:00:00", Builtin::DateTime).is_none());
    }

    #[test]
    fn builtins() {
        use Builtin::*;
        let int = Builtin::from_name("int").unwrap();
        assert!(int.accepts("+2147483647") && !int.accepts("2147483648") && !int.accepts("1.0"));
        assert!(Integer(None, None).accepts("123456789012345678901234567890123456789012"));
        assert!(!Builtin::from_name("positiveInteger").unwrap().accepts("-0"));
        assert!(Decimal.accepts("-.5") && Decimal.accepts("5.") && !Decimal.accepts(".") && !Decimal.accepts("1e3"));
        assert!(Float.accepts("1e3") && Float.accepts("-INF") && !Float.accepts("inf"));
        assert!(Date.accepts("2024-02-29") && Date.accepts("2024-02-29Z") && Date.accepts("-0044-03-15+01:00"));
        assert!(!Date.accepts("2024-2-29") && !Date.accepts("24-02-29"));
        assert!(!Date.accepts("2024-02-30") && !Date.accepts("2023-02-29") && !Date.accepts("2024-04-31"));
        assert!(Date.accepts("2000-02-29") && !Date.accepts("1900-02-29") && Date.accepts("12000-02-29"));
        assert!(!Date.accepts("2100-02-29") && Date.accepts("-0004-02-29") && Date.accepts("2024-12-31"));
        assert!(GMonthDay.accepts("--02-29") && !GMonthDay.accepts("--02-30") && !GMonthDay.accepts("--06-31"));
        assert!(Time.accepts("24:00:00") && Time.accepts("24:00:00.000") && !Time.accepts("24:00:01"));
        assert!(!Time.accepts("24:30:00") && !Time.accepts("12:00:60") && Time.accepts("23:59:59.999"));
        assert!(Name { colon: false }.accepts("a_b-1.c") && !Name { colon: false }.accepts("a:b"));
        assert!(
            Name { colon: true }.accepts("a:b")
                && !Name { colon: true }.accepts("1a")
                && !Name { colon: true }.accepts("a b")
        );
        assert!(NmToken.accepts("1a-b") && !NmToken.accepts("a b") && !NmToken.accepts(""));
        assert!(NmTokens.accepts("1a b") && !NmTokens.accepts("") && !NmTokens.accepts("a,b"));
        assert!(NcNames.accepts("a b") && !NcNames.accepts("a 1b") && !NcNames.accepts("p:a") && !NcNames.accepts(""));
        assert!(
            Language.accepts("en-US")
                && Language.accepts("x-1")
                && !Language.accepts("english12")
                && !Language.accepts("en_US")
        );
        assert!(Time.accepts("12:00:00+14:00") && !Time.accepts("12:00:00+14:30") && Time.accepts("12:00:00-13:59"));
        assert!(DateTime.accepts("2024-01-02T03:04:05.123-05:00") && !DateTime.accepts("2024-01-02 03:04:05"));
        assert!(
            Duration.accepts("P1Y2M3DT4H5M6.5S")
                && Duration.accepts("-PT1H")
                && !Duration.accepts("P")
                && !Duration.accepts("PT")
        );
        assert!(!Duration.accepts("P1H") && !Duration.accepts("P1M1Y"));
        assert!(GYearMonth.accepts("2024-05") && GMonthDay.accepts("--12-25") && GDay.accepts("---01"));
        assert!(HexBinary.accepts("0FaB") && !HexBinary.accepts("0FA"));
        assert!(Base64Binary.accepts("SGVsbG8=") && !Base64Binary.accepts("SGVsbG8"));
        assert!(Boolean.accepts("1") && !Boolean.accepts("TRUE"));
    }

    #[test]
    fn bounds() {
        let nested = format!(
            r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r">{}{}</xs:element></xs:schema>"#,
            "<xs:complexType><xs:sequence><xs:element name='e'>".repeat(200),
            "</xs:element></xs:sequence></xs:complexType>".repeat(200)
        );
        assert!(Validator::new(nested.as_bytes(), None).unwrap_err().contains("deep"));
        let circular = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
          <xs:simpleType name="a"><xs:restriction base="b"/></xs:simpleType>
          <xs:simpleType name="b"><xs:restriction base="a"/></xs:simpleType>
          <xs:element name="r" type="a"/></xs:schema>"#;
        assert!(Validator::new(circular.as_bytes(), None).is_err());
        let any = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"/></xs:schema>"#;
        let deep = format!("{}{}", "<r>".repeat(1000), "</r>".repeat(1000));
        assert_eq!(check(any, &deep), Ok(()));
        // Many children that do not match
        let xsd = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType>
          <xs:sequence maxOccurs="unbounded"><xs:element name="a" minOccurs="0" maxOccurs="unbounded"/>
          <xs:element name="b" minOccurs="0"/></xs:sequence></xs:complexType></xs:element></xs:schema>"#;
        let wide = format!("<r>{}<c/></r>", "<a/><b/>".repeat(50_000));
        assert!(check(xsd, &wide).unwrap_err().contains("unexpected child element <c>"));
        let wide = format!("<r>{}<c/></r>", "<a/><b/>".repeat(1000));
        assert!(check(xsd, &wide).unwrap_err().contains("unexpected child element <c>"));
    }
}
