//! Parsing of text into typed values, shared by schema inference and the scan.
//!
//! Temporal values are parsed as ISO 8601 (`2024-01-31`, `2024-01-31T12:00:00.5`, `...+01:00`, `...Z`), or with a
//! user-supplied `strptime` format (see [`StrpFormat`]). Days are counted from 1970-01-01 and timestamps are in
//! microseconds, as DuckDB stores them.

/// The kinds of primitive the inference distinguishes, from most to least specific within each family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Primitive {
    Boolean,
    BigInt,
    HugeInt,
    /// Only inferred with `prefer_decimal`.
    Decimal {
        width: u8,
        scale: u8,
    },
    Double,
    Date,
    Time,
    Timestamp,
    TimestampTz,
    Varchar,
}

impl Primitive {
    /// The narrowest kind both values fit, which is VARCHAR when they are unrelated.
    pub fn merge(self, other: Primitive) -> Primitive {
        use Primitive::*;
        if self == other {
            return self;
        }
        let decimal = |integer: u8, scale: u8| {
            if integer as usize + scale as usize <= 38 {
                Decimal { width: integer + scale, scale }
            } else {
                Double
            }
        };
        match (self.min(other), self.max(other)) {
            (Decimal { width: w1, scale: s1 }, Decimal { width: w2, scale: s2 }) => {
                decimal((w1 - s1).max(w2 - s2), s1.max(s2))
            }
            (BigInt, Decimal { width, scale }) => decimal((width - scale).max(19), scale),
            (HugeInt | Decimal { .. }, Double) | (HugeInt, Decimal { .. }) => Double,
            (BigInt, HugeInt) => HugeInt,
            (BigInt, Double) => Double,
            (Date, Timestamp) => Timestamp,
            (Date | Timestamp, TimestampTz) => TimestampTz,
            _ => Varchar,
        }
    }
}

/// How text is classified while inferring a schema.
#[derive(Debug, Clone, Default)]
pub struct InferTypes {
    /// Classify everything as VARCHAR.
    pub all_varchar: bool,
    /// A `strptime` format dates are recognised by, instead of ISO 8601.
    pub date_format: Option<StrpFormat>,
    /// A `strptime` format timestamps are recognised by, instead of ISO 8601.
    pub timestamp_format: Option<StrpFormat>,
    /// Classify numbers with a fractional part and no exponent as DECIMAL rather than DOUBLE.
    pub prefer_decimal: bool,
}

impl InferTypes {
    /// The narrowest kind of a (non-empty, trimmed) piece of text.
    pub fn classify(&self, text: &[u8]) -> Primitive {
        if self.all_varchar || text.is_empty() {
            return Primitive::Varchar;
        }
        if parse_bool(text).is_some() {
            return Primitive::Boolean;
        }
        let first = text[0];
        if first.is_ascii_digit() || matches!(first, b'-' | b'+' | b'.') || matches!(first, b'N' | b'I' | b'n' | b'i') {
            if is_integer(text) {
                if parse_i64(text).is_some() {
                    return Primitive::BigInt;
                }
                if parse_i128(text).is_some() {
                    return Primitive::HugeInt;
                }
                return Primitive::Double;
            }
            if is_float(text) {
                if self.prefer_decimal {
                    if let Some(decimal) = decimal_shape(text) {
                        return decimal;
                    }
                }
                return Primitive::Double;
            }
        }
        match &self.date_format {
            Some(format) => {
                if format.parse(text).is_some_and(|p| p.has_date && !p.has_time) {
                    return Primitive::Date;
                }
            }
            None => {
                if parse_date(text).is_some() {
                    return Primitive::Date;
                }
            }
        }
        match &self.timestamp_format {
            Some(format) => {
                if let Some(parsed) = format.parse(text) {
                    return if parsed.offset_seconds.is_some() { Primitive::TimestampTz } else { Primitive::Timestamp };
                }
            }
            None => {
                if let Some((_, has_offset)) = parse_timestamp(text) {
                    return if has_offset { Primitive::TimestampTz } else { Primitive::Timestamp };
                }
            }
        }
        if parse_time(text).is_some() {
            return Primitive::Time;
        }
        Primitive::Varchar
    }
}

/// `true`/`false`, in any case. `1`/`0` are integers, not booleans, when inferring; see [`parse_bool_lenient`].
#[inline]
pub fn parse_bool(text: &[u8]) -> Option<bool> {
    if text.eq_ignore_ascii_case(b"true") {
        Some(true)
    } else if text.eq_ignore_ascii_case(b"false") {
        Some(false)
    } else {
        None
    }
}

/// Booleans as a column declared BOOLEAN accepts them: also `1`/`0`, `t`/`f`, `yes`/`no`, `y`/`n`, `on`/`off`.
pub fn parse_bool_lenient(text: &[u8]) -> Option<bool> {
    if let Some(value) = parse_bool(text) {
        return Some(value);
    }
    let lower = |s: &[u8]| text.eq_ignore_ascii_case(s);
    if lower(b"1") || lower(b"t") || lower(b"yes") || lower(b"y") || lower(b"on") {
        Some(true)
    } else if lower(b"0") || lower(b"f") || lower(b"no") || lower(b"n") || lower(b"off") {
        Some(false)
    } else {
        None
    }
}

/// An optionally signed run of digits without superfluous leading zeros. `007` is not an integer here, because a
/// value written with leading zeros is an identifier (a zip code, an account number) more often than a number.
pub fn is_integer(text: &[u8]) -> bool {
    let digits = match text[0] {
        b'-' | b'+' => &text[1..],
        _ => text,
    };
    !digits.is_empty() && digits.iter().all(u8::is_ascii_digit) && (digits.len() == 1 || digits[0] != b'0')
}

/// A decimal or scientific number, or NaN/Infinity, again without superfluous leading zeros.
/// The DECIMAL of a plain decimal number (`-12.50`), if it has at most 38 digits: its scale, with room for at least 18
/// digits in all, as a sample does not tell how large the values get.
fn decimal_shape(text: &[u8]) -> Option<Primitive> {
    let body = if matches!(text[0], b'-' | b'+') { &text[1..] } else { text };
    let dot = memchr::memchr(b'.', body)?;
    let (integer, fraction) = (&body[..dot], &body[dot + 1..]);
    if !integer.iter().chain(fraction).all(u8::is_ascii_digit) {
        return None;
    }
    let integer = integer.len().max(1);
    if integer + fraction.len() > 38 {
        return None;
    }
    Some(Primitive::Decimal { width: (integer + fraction.len()).max(18) as u8, scale: fraction.len() as u8 })
}

pub fn is_float(text: &[u8]) -> bool {
    let body = match text[0] {
        b'-' | b'+' => &text[1..],
        _ => text,
    };
    // XML Schema's spellings, Spark's, and DuckDB's, which COPY writes
    if matches!(body, b"NaN" | b"Infinity" | b"INF" | b"inf" | b"nan") {
        return true;
    }
    let mut pos = 0;
    let int_start = pos;
    while pos < body.len() && body[pos].is_ascii_digit() {
        pos += 1;
    }
    let int_digits = pos - int_start;
    if int_digits > 1 && body[int_start] == b'0' {
        return false;
    }
    let mut frac_digits = 0;
    if pos < body.len() && body[pos] == b'.' {
        pos += 1;
        let frac_start = pos;
        while pos < body.len() && body[pos].is_ascii_digit() {
            pos += 1;
        }
        frac_digits = pos - frac_start;
    }
    if int_digits + frac_digits == 0 {
        return false;
    }
    if pos < body.len() && (body[pos] == b'e' || body[pos] == b'E') {
        pos += 1;
        if pos < body.len() && (body[pos] == b'-' || body[pos] == b'+') {
            pos += 1;
        }
        let exp_start = pos;
        while pos < body.len() && body[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos == exp_start {
            return false;
        }
    }
    pos == body.len()
}

/// Parses a signed 64-bit integer. Accepts a leading `+`.
#[inline]
pub fn parse_i64(text: &[u8]) -> Option<i64> {
    let (negative, digits) = match text.first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text),
    };
    if digits.is_empty() || digits.len() > 19 {
        return None;
    }
    let mut value: u64 = 0;
    for &digit in digits {
        let d = digit.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(d as u64)?;
    }
    if negative {
        if value > i64::MAX as u64 + 1 {
            return None;
        }
        Some((value as i64).wrapping_neg())
    } else {
        i64::try_from(value).ok()
    }
}

/// Parses an unsigned 64-bit integer.
pub fn parse_u64(text: &[u8]) -> Option<u64> {
    let digits = text.strip_prefix(b"+").unwrap_or(text);
    if digits.is_empty() {
        return None;
    }
    let mut value: u64 = 0;
    for &digit in digits {
        let d = digit.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(d as u64)?;
    }
    Some(value)
}

/// Parses a signed 128-bit integer.
pub fn parse_i128(text: &[u8]) -> Option<i128> {
    let (negative, digits) = match text.first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text),
    };
    if digits.is_empty() {
        return None;
    }
    let mut value: i128 = 0;
    for &digit in digits {
        let d = digit.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        value = value.checked_mul(10)?;
        value = if negative { value.checked_sub(d as i128)? } else { value.checked_add(d as i128)? };
    }
    Some(value)
}

/// Parses an unsigned 128-bit integer.
pub fn parse_u128(text: &[u8]) -> Option<u128> {
    let digits = text.strip_prefix(b"+").unwrap_or(text);
    if digits.is_empty() {
        return None;
    }
    let mut value: u128 = 0;
    for &digit in digits {
        let d = digit.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(d as u128)?;
    }
    Some(value)
}

/// Parses a double: decimal or scientific notation, `NaN`, `Infinity`/`INF`, optionally signed.
#[inline]
pub fn parse_f64(text: &[u8]) -> Option<f64> {
    let body = match text.first()? {
        b'-' | b'+' => &text[1..],
        _ => text,
    };
    let negative = text[0] == b'-';
    if let Some(v) = parse_f64_exact(body) {
        return Some(if negative { -v } else { v });
    }
    if body == b"NaN" || body.eq_ignore_ascii_case(b"nan") {
        return Some(f64::NAN);
    }
    if body == b"Infinity" || body.eq_ignore_ascii_case(b"inf") || body.eq_ignore_ascii_case(b"infinity") {
        return Some(if negative { f64::NEG_INFINITY } else { f64::INFINITY });
    }
    // Rust's parser rejects nothing XML numbers allow, but accepts "inf"/"nan" spellings handled above, and needs a
    // str; the text is ASCII digits at this point or it fails anyway
    let s = std::str::from_utf8(text).ok()?;
    if s.bytes().any(|b| !(b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E'))) {
        return None;
    }
    s.parse::<f64>().ok()
}

/// A plain decimal (`12.375`) whose digits fit a double exactly: then dividing by a power of ten that a double holds
/// exactly rounds correctly (Clinger's fast path). `None` for anything else.
#[inline]
fn parse_f64_exact(body: &[u8]) -> Option<f64> {
    const POWERS: [f64; 23] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19,
        1e20, 1e21, 1e22,
    ];
    if body.is_empty() || body.len() > 20 {
        return None;
    }
    let mut mantissa: u64 = 0;
    let mut digits = 0;
    let mut fraction: Option<usize> = None;
    for &b in body {
        match b {
            b'0'..=b'9' => {
                mantissa = mantissa * 10 + (b - b'0') as u64;
                digits += 1;
                if let Some(f) = fraction.as_mut() {
                    *f += 1;
                }
            }
            b'.' if fraction.is_none() => fraction = Some(0),
            _ => return None,
        }
    }
    let fraction = fraction.unwrap_or(0);
    if digits == 0 || mantissa >= 1 << 53 || fraction >= POWERS.len() {
        return None;
    }
    Some(mantissa as f64 / POWERS[fraction])
}

/// Parses a decimal into its unscaled value at `scale`, rounding half away from zero. Fails when the value needs
/// more than `width` digits.
pub fn parse_decimal(text: &[u8], width: u32, scale: u32) -> Option<i128> {
    let (negative, body) = match text.first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text),
    };
    let (mantissa, exponent) = match body.iter().position(|b| *b == b'e' || *b == b'E') {
        Some(e) => (&body[..e], parse_i64(&body[e + 1..])?),
        None => (body, 0),
    };
    let (int_part, frac_part) = match mantissa.iter().position(|b| *b == b'.') {
        Some(dot) => (&mantissa[..dot], &mantissa[dot + 1..]),
        None => (mantissa, &mantissa[mantissa.len()..]),
    };
    if int_part.is_empty() && frac_part.is_empty() {
        return None;
    }
    if !int_part.iter().chain(frac_part).all(u8::is_ascii_digit) {
        return None;
    }
    // digits * 10^(exponent - frac_len), rescaled to `scale`
    let shift = exponent.checked_sub(frac_part.len() as i64)?.checked_add(scale as i64)?;
    let mut value: i128 = 0;
    let digits = int_part.iter().chain(frac_part);
    let total = int_part.len() + frac_part.len();
    let keep = if shift < 0 { total as i64 + shift } else { total as i64 };
    let mut round_up = false;
    for (i, &digit) in digits.enumerate() {
        let d = (digit - b'0') as i128;
        if (i as i64) < keep {
            value = value.checked_mul(10)?.checked_add(d)?;
        } else if i as i64 == keep {
            round_up = d >= 5;
        }
    }
    if shift > 0 {
        for _ in 0..shift {
            value = value.checked_mul(10)?;
        }
    }
    if round_up {
        value += 1;
    }
    let limit = 10i128.checked_pow(width)?;
    if value >= limit {
        return None;
    }
    Some(if negative { -value } else { value })
}

/// Days from 1970-01-01 of a proleptic Gregorian date.
pub fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = month as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ => {
            if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 {
                29
            } else {
                28
            }
        }
    }
}

fn digits(text: &[u8], pos: usize, count: usize) -> Option<u32> {
    let slice = text.get(pos..pos + count)?;
    let mut value = 0u32;
    for &b in slice {
        if !b.is_ascii_digit() {
            return None;
        }
        value = value * 10 + (b - b'0') as u32;
    }
    Some(value)
}

/// `YYYY-MM-DD` (with an optional sign and more year digits). Returns the date and the position after it.
fn parse_date_prefix(text: &[u8]) -> Option<(i32, usize)> {
    let (negative, start) = match text.first()? {
        b'-' => (true, 1),
        b'+' => (false, 1),
        _ => (false, 0),
    };
    let mut pos = start;
    while pos < text.len() && text[pos].is_ascii_digit() {
        pos += 1;
    }
    if pos - start < 4 || pos - start > 6 || text.get(pos) != Some(&b'-') {
        return None;
    }
    let mut year = digits(text, start, pos - start)? as i64;
    if negative {
        year = -year;
    }
    let month = digits(text, pos + 1, 2)?;
    if text.get(pos + 3) != Some(&b'-') {
        return None;
    }
    let day = digits(text, pos + 4, 2)?;
    if !(1..=12).contains(&month) || day == 0 || day > days_in_month(year, month) {
        return None;
    }
    Some((i32::try_from(days_from_civil(year, month, day)).ok()?, pos + 6))
}

/// An ISO 8601 date, `YYYY-MM-DD`, with the timezone an XML Schema date may have (`Z`, `+05:00`) ignored.
pub fn parse_date(text: &[u8]) -> Option<i32> {
    match parse_date_prefix(text)? {
        (days, end) if end == text.len() => Some(days),
        (days, end) if parse_offset(&text[end..]).is_some() => Some(days),
        _ => None,
    }
}

/// `HH:MM[:SS[.ffffff]]`, returning microseconds since midnight and the position after it.
fn parse_time_prefix(text: &[u8]) -> Option<(i64, usize)> {
    let hour = digits(text, 0, 2)?;
    if text.get(2) != Some(&b':') {
        return None;
    }
    let minute = digits(text, 3, 2)?;
    let mut pos = 5;
    let mut second = 0;
    let mut micros = 0i64;
    if text.get(pos) == Some(&b':') {
        second = digits(text, pos + 1, 2)?;
        pos += 3;
        if text.get(pos) == Some(&b'.') || text.get(pos) == Some(&b',') {
            pos += 1;
            let start = pos;
            let mut scale = 100_000i64;
            while pos < text.len() && text[pos].is_ascii_digit() {
                if scale > 0 {
                    micros += (text[pos] - b'0') as i64 * scale;
                } else if pos - start == 6 && text[pos] >= b'5' {
                    // Rounded to microseconds by the 7th digit, as DuckDB casts
                    micros += 1;
                }
                scale /= 10;
                pos += 1;
            }
            if pos == start {
                return None;
            }
        }
    }
    // 24:00:00 is midnight at the end of the day
    if hour > 24 || minute > 59 || second > 59 || (hour == 24 && (minute != 0 || second != 0 || micros != 0)) {
        return None;
    }
    Some((((hour as i64 * 60 + minute as i64) * 60 + second as i64) * 1_000_000 + micros, pos))
}

/// A time of day, `HH:MM[:SS[.ffffff]]`, in microseconds since midnight.
pub fn parse_time(text: &[u8]) -> Option<i64> {
    match parse_time_prefix(text)? {
        (micros, end) if end == text.len() => Some(micros),
        _ => None,
    }
}

/// `Z`, `+HH`, `+HHMM` or `+HH:MM` at the end of a timestamp, in seconds east of UTC.
fn parse_offset(text: &[u8]) -> Option<i64> {
    match text {
        b"Z" | b"z" | b"UTC" | b"GMT" => Some(0),
        [sign @ (b'+' | b'-'), rest @ ..] => {
            let hours = digits(rest, 0, 2)? as i64;
            let minutes = match rest.len() {
                2 => 0,
                4 => digits(rest, 2, 2)? as i64,
                5 if rest[2] == b':' => digits(rest, 3, 2)? as i64,
                _ => return None,
            };
            if hours > 18 || minutes > 59 {
                return None;
            }
            let seconds = (hours * 60 + minutes) * 60;
            Some(if *sign == b'-' { -seconds } else { seconds })
        }
        _ => None,
    }
}

/// An ISO 8601 timestamp, `YYYY-MM-DD[T ]HH:MM[:SS[.ffffff]][offset]`: microseconds since the epoch in UTC (when
/// there is an offset) or in local time (when there is none), and whether there was an offset.
pub fn parse_timestamp(text: &[u8]) -> Option<(i64, bool)> {
    let (days, mut pos) = parse_date_prefix(text)?;
    if pos == text.len() {
        return None;
    }
    if !matches!(text[pos], b'T' | b't' | b' ') {
        return None;
    }
    pos += 1;
    let (time, used) = parse_time_prefix(&text[pos..])?;
    pos += used;
    let micros = (days as i64).checked_mul(86_400_000_000)?.checked_add(time)?;
    let rest = &text[pos..];
    let rest = rest.strip_prefix(b" ").unwrap_or(rest);
    if rest.is_empty() {
        return finite_timestamp(micros).map(|micros| (micros, false));
    }
    let offset = parse_offset(rest)?;
    finite_timestamp(micros.checked_sub(offset * 1_000_000)?).map(|micros| (micros, true))
}

/// A timestamp DuckDB can hold: the extremes of the range mean infinity and -infinity.
fn finite_timestamp(micros: i64) -> Option<i64> {
    (micros > -i64::MAX && micros < i64::MAX).then_some(micros)
}

/// The date of an ISO 8601 timestamp, as written (an offset does not move it), for columns declared DATE.
pub fn parse_timestamp_date(text: &[u8]) -> Option<i32> {
    parse_timestamp(text)?;
    parse_date_prefix(text).map(|(days, _)| days)
}

/// A date or a timestamp as a timestamp, for columns declared TIMESTAMP that receive dates.
pub fn parse_timestamp_or_date(text: &[u8]) -> Option<(i64, bool)> {
    parse_timestamp(text).or_else(|| parse_date(text).map(|days| (days as i64 * 86_400_000_000, false)))
}

/// What a [`StrpFormat`] read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Parsed {
    /// Microseconds since the epoch (UTC when there was an offset).
    pub micros: i64,
    pub has_date: bool,
    pub has_time: bool,
    pub offset_seconds: Option<i64>,
}

impl Parsed {
    pub fn days(&self) -> i32 {
        self.micros.div_euclid(86_400_000_000) as i32
    }
}

/// A `strptime`-style format, as DuckDB's `strptime` takes it: `%Y-%m-%d %H:%M:%S`, and so on.
///
/// Supports `%Y %y %m %d %e %H %I %M %S %f %g %p %j %b %h %B %z %Z %T %D %F %%` and literal characters; a space
/// in the format matches any amount of whitespace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrpFormat {
    items: Vec<FormatItem>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FormatItem {
    Literal(u8),
    Space,
    Year4,
    Year2,
    Month,
    Day,
    Hour24,
    Hour12,
    Minute,
    Second,
    Micros,
    Millis,
    AmPm,
    DayOfYear,
    MonthAbbrev,
    MonthName,
    Offset,
    ZoneName,
}

const MONTHS: [&str; 12] = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];

impl StrpFormat {
    pub fn parse_format(format: &str) -> Result<StrpFormat, String> {
        let mut items = Vec::new();
        let bytes = format.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'%' {
                let Some(&spec) = bytes.get(i + 1) else {
                    return Err(format!("format '{format}' ends with '%'"));
                };
                i += 2;
                use FormatItem::*;
                match spec {
                    b'Y' => items.push(Year4),
                    b'y' => items.push(Year2),
                    b'm' => items.push(Month),
                    b'd' | b'e' => items.push(Day),
                    b'H' => items.push(Hour24),
                    b'I' => items.push(Hour12),
                    b'M' => items.push(Minute),
                    b'S' => items.push(Second),
                    b'f' => items.push(Micros),
                    b'g' => items.push(Millis),
                    b'p' => items.push(AmPm),
                    b'j' => items.push(DayOfYear),
                    b'b' | b'h' => items.push(MonthAbbrev),
                    b'B' => items.push(MonthName),
                    b'z' => items.push(Offset),
                    b'Z' => items.push(ZoneName),
                    b'T' => items.extend([Hour24, Literal(b':'), Minute, Literal(b':'), Second]),
                    b'D' => items.extend([Month, Literal(b'/'), Day, Literal(b'/'), Year2]),
                    b'F' => items.extend([Year4, Literal(b'-'), Month, Literal(b'-'), Day]),
                    b'%' => items.push(Literal(b'%')),
                    other => return Err(format!("format '{format}': unsupported specifier '%{}'", other as char)),
                }
            } else if b == b' ' {
                items.push(FormatItem::Space);
                i += 1;
            } else {
                items.push(FormatItem::Literal(b));
                i += 1;
            }
        }
        Ok(StrpFormat { items })
    }

    pub fn parse(&self, text: &[u8]) -> Option<Parsed> {
        let (mut year, mut month, mut day) = (1970i64, 1u32, 1u32);
        let (mut hour, mut minute, mut second, mut micros) = (0u32, 0u32, 0u32, 0i64);
        let mut pm: Option<bool> = None;
        let mut day_of_year: Option<u32> = None;
        let mut offset: Option<i64> = None;
        let (mut has_date, mut has_time) = (false, false);
        let mut pos = 0;
        let number = |pos: &mut usize, max: usize| -> Option<u32> {
            let start = *pos;
            while *pos < text.len() && *pos - start < max && text[*pos].is_ascii_digit() {
                *pos += 1;
            }
            if *pos == start {
                return None;
            }
            digits(text, start, *pos - start)
        };
        for item in &self.items {
            use FormatItem::*;
            match *item {
                Literal(b) => {
                    if text.get(pos) != Some(&b) {
                        return None;
                    }
                    pos += 1;
                }
                Space => {
                    while pos < text.len() && text[pos].is_ascii_whitespace() {
                        pos += 1;
                    }
                }
                Year4 => {
                    let negative = text.get(pos) == Some(&b'-');
                    if negative {
                        pos += 1;
                    }
                    year = number(&mut pos, 6)? as i64;
                    if negative {
                        year = -year;
                    }
                    has_date = true;
                }
                Year2 => {
                    let y = number(&mut pos, 2)? as i64;
                    year = if y < 69 { 2000 + y } else { 1900 + y };
                    has_date = true;
                }
                Month => {
                    month = number(&mut pos, 2)?;
                    has_date = true;
                }
                Day => {
                    while text.get(pos) == Some(&b' ') {
                        pos += 1;
                    }
                    day = number(&mut pos, 2)?;
                    has_date = true;
                }
                Hour24 | Hour12 => {
                    hour = number(&mut pos, 2)?;
                    has_time = true;
                }
                Minute => {
                    minute = number(&mut pos, 2)?;
                    has_time = true;
                }
                Second => {
                    second = number(&mut pos, 2)?;
                    has_time = true;
                }
                Micros | Millis => {
                    let start = pos;
                    let max = if *item == Micros { 9 } else { 3 };
                    let mut scale = 100_000i64;
                    while pos < text.len() && pos - start < max && text[pos].is_ascii_digit() {
                        micros += (text[pos] - b'0') as i64 * scale;
                        scale /= 10;
                        pos += 1;
                    }
                    if pos == start {
                        return None;
                    }
                }
                AmPm => {
                    let word = text.get(pos..pos + 2)?;
                    pm = Some(if word.eq_ignore_ascii_case(b"pm") {
                        true
                    } else if word.eq_ignore_ascii_case(b"am") {
                        false
                    } else {
                        return None;
                    });
                    pos += 2;
                }
                DayOfYear => {
                    day_of_year = Some(number(&mut pos, 3)?);
                    has_date = true;
                }
                MonthAbbrev | MonthName => {
                    let rest = &text[pos..];
                    let (index, length) = MONTHS.iter().enumerate().find_map(|(i, name)| {
                        let name = name.as_bytes();
                        if *item == MonthName
                            && rest.len() >= name.len()
                            && rest[..name.len()].eq_ignore_ascii_case(name)
                        {
                            Some((i, name.len()))
                        } else if rest.len() >= 3 && rest[..3].eq_ignore_ascii_case(&name[..3]) {
                            Some((i, 3))
                        } else {
                            None
                        }
                    })?;
                    month = index as u32 + 1;
                    pos += length;
                    has_date = true;
                }
                Offset => {
                    let end = text[pos..]
                        .iter()
                        .position(|b| !(b.is_ascii_digit() || matches!(b, b'+' | b'-' | b':' | b'Z' | b'z')))
                        .map_or(text.len(), |n| pos + n);
                    offset = Some(parse_offset(&text[pos..end])?);
                    pos = end;
                }
                ZoneName => {
                    let end = text[pos..].iter().position(|b| b.is_ascii_whitespace()).map_or(text.len(), |n| pos + n);
                    let zone = &text[pos..end];
                    offset = Some(parse_offset(zone).or_else(|| (zone.eq_ignore_ascii_case(b"utc")).then_some(0))?);
                    pos = end;
                }
            }
        }
        if pos != text.len() {
            return None;
        }
        if let Some(pm) = pm {
            if hour == 0 || hour > 12 {
                return None;
            }
            hour = match (pm, hour) {
                (false, 12) => 0,
                (false, h) => h,
                (true, 12) => 12,
                (true, h) => h + 12,
            };
        }
        if hour > 23 || minute > 59 || second > 59 {
            return None;
        }
        let days = match day_of_year {
            Some(doy) => {
                let leap = days_in_month(year, 2) == 29;
                if doy == 0 || doy > if leap { 366 } else { 365 } {
                    return None;
                }
                days_from_civil(year, 1, 1) + doy as i64 - 1
            }
            None => {
                if !(1..=12).contains(&month) || day == 0 || day > days_in_month(year, month) {
                    return None;
                }
                days_from_civil(year, month, day)
            }
        };
        let time = ((hour as i64 * 60 + minute as i64) * 60 + second as i64) * 1_000_000 + micros;
        let mut total = days.checked_mul(86_400_000_000)?.checked_add(time)?;
        if let Some(offset) = offset {
            total = total.checked_sub(offset * 1_000_000)?;
        }
        let total = finite_timestamp(total)?;
        Some(Parsed { micros: total, has_date, has_time, offset_seconds: offset })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_doubles() {
        // The fast path must agree with the correctly rounding parser
        let mut x: u64 = 0x2545F4914F6CDD1D;
        for _ in 0..200_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let digits = (x % 17) as usize + 1;
            let text = format!("{:0width$}", x % 10u64.pow(digits as u32), width = digits);
            let dot = (x >> 40) as usize % (digits + 1);
            let text = format!("{}.{}", &text[..dot], &text[dot..]);
            for t in [text.clone(), format!("-{text}"), text.trim_end_matches('.').to_string()] {
                if t.trim_start_matches('-').trim_matches('.').is_empty() {
                    continue;
                }
                assert_eq!(parse_f64(t.as_bytes()).map(f64::to_bits), t.parse::<f64>().ok().map(f64::to_bits), "{t}");
            }
        }
        assert_eq!(parse_f64(b"."), None);
        assert_eq!(parse_f64(b"1.2.3"), None);
        assert_eq!(parse_f64(b"0.1"), Some(0.1));
    }

    #[test]
    fn classification() {
        let types = InferTypes::default();
        let c = |s: &str| types.classify(s.as_bytes());
        assert_eq!(c("42"), Primitive::BigInt);
        assert_eq!(c("-0"), Primitive::BigInt);
        assert_eq!(c("007"), Primitive::Varchar);
        assert_eq!(c("99999999999999999999"), Primitive::HugeInt);
        assert_eq!(c("1.5e10"), Primitive::Double);
        assert_eq!(c("0.5"), Primitive::Double);
        assert_eq!(c(".5"), Primitive::Double);
        assert_eq!(c("1."), Primitive::Double);
        assert_eq!(c("NaN"), Primitive::Double);
        assert_eq!(c("e5"), Primitive::Varchar);
        assert_eq!(c("TRUE"), Primitive::Boolean);
        assert_eq!(c("2024-02-29"), Primitive::Date);
        assert_eq!(c("2023-02-29"), Primitive::Varchar);
        assert_eq!(c("2024-01-01T10:00:00"), Primitive::Timestamp);
        assert_eq!(c("2024-01-01 10:00:00.123+02:00"), Primitive::TimestampTz);
        assert_eq!(c("2024-01-01T10:00:00Z"), Primitive::TimestampTz);
        assert_eq!(c("10:30:00"), Primitive::Time);
        assert_eq!(c("hello"), Primitive::Varchar);
        assert_eq!(c("Infinity"), Primitive::Double);
        for text in ["inf", "-inf", "nan", "-nan", "+INF"] {
            assert_eq!(c(text), Primitive::Double, "{text}");
        }
        assert_eq!(c("info"), Primitive::Varchar);
    }

    #[test]
    fn merging() {
        use Primitive::*;
        assert_eq!(BigInt.merge(Double), Double);
        let types = InferTypes { prefer_decimal: true, ..Default::default() };
        assert_eq!(types.classify(b"-12.50"), Decimal { width: 18, scale: 2 });
        assert_eq!(types.classify(b".5"), Decimal { width: 18, scale: 1 });
        assert_eq!(types.classify(b"12345678901234567890.5"), Decimal { width: 21, scale: 1 });
        assert_eq!(types.classify(b"1.5e3"), Double);
        assert_eq!(
            Decimal { width: 4, scale: 2 }.merge(Decimal { width: 6, scale: 1 }),
            Decimal { width: 7, scale: 2 }
        );
        assert_eq!(BigInt.merge(Decimal { width: 4, scale: 2 }), Decimal { width: 21, scale: 2 });
        assert_eq!(Decimal { width: 38, scale: 2 }.merge(Decimal { width: 3, scale: 3 }), Double);
        assert_eq!(HugeInt.merge(Decimal { width: 4, scale: 2 }), Double);
        assert_eq!(Double.merge(BigInt), Double);
        assert_eq!(Date.merge(Timestamp), Timestamp);
        assert_eq!(Boolean.merge(BigInt), Varchar);
        assert_eq!(Time.merge(Date), Varchar);
    }

    #[test]
    fn numbers() {
        assert_eq!(parse_i64(b"-9223372036854775808"), Some(i64::MIN));
        assert_eq!(parse_i64(b"9223372036854775808"), None);
        assert_eq!(parse_i64(b"+12"), Some(12));
        assert_eq!(parse_f64(b"-1.5E3"), Some(-1500.0));
        assert_eq!(parse_f64(b"-INF"), Some(f64::NEG_INFINITY));
        assert_eq!(parse_f64(b"1x"), None);
        assert_eq!(parse_decimal(b"12.345", 5, 2), Some(1235));
        assert_eq!(parse_decimal(b"-0.005", 5, 2), Some(-1));
        assert_eq!(parse_decimal(b"1e2", 5, 2), Some(10000));
        assert_eq!(parse_decimal(b"1000", 5, 2), None);
        assert_eq!(parse_decimal(b"abc", 5, 2), None);
        assert_eq!(parse_i128(b"-170141183460469231731687303715884105728"), Some(i128::MIN));
    }

    #[test]
    fn temporal() {
        assert_eq!(parse_date(b"1970-01-01"), Some(0));
        assert_eq!(parse_date(b"2000-03-01"), Some(11017));
        assert_eq!(parse_date(b"1969-12-31"), Some(-1));
        assert_eq!(parse_date(b"1970-01-01Z"), Some(0));
        assert_eq!(parse_date(b"1970-01-01-05:00"), Some(0));
        assert_eq!(parse_date(b"1970-01-01x"), None);
        assert_eq!(parse_time(b"00:00:00.0000005"), Some(1));
        assert_eq!(parse_time(b"00:00:00.9999994"), Some(999_999));
        assert_eq!(parse_time(b"00:00:00.9999995"), Some(1_000_000));
        assert_eq!(parse_time(b"12:34:56.789"), Some(45_296_789_000));
        assert_eq!(parse_time(b"23:59:60"), None);
        assert_eq!(parse_timestamp(b"294247-01-10T04:00:54.775806"), Some((i64::MAX - 1, false)));
        assert_eq!(parse_timestamp(b"294247-01-10T04:00:54.775807"), None);
        assert_eq!(parse_timestamp(b"294247-01-10T04:00:54.775808"), None);
        assert_eq!(parse_timestamp(b"999999-01-01T00:00:00"), None);
        assert_eq!(parse_timestamp(b"-999999-01-01T00:00:00Z"), None);
        assert_eq!(parse_timestamp(b"2020-01-01T23:59:60Z"), None);
        assert_eq!(parse_timestamp(b"1970-01-01T00:00:01Z"), Some((1_000_000, true)));
        assert_eq!(parse_timestamp(b"1970-01-01T01:00:00+01:00"), Some((0, true)));
        assert_eq!(parse_timestamp(b"1970-01-01 00:00:00.5"), Some((500_000, false)));
        assert_eq!(parse_timestamp(b"1970-01-01"), None);
        let format = StrpFormat::parse_format("%d/%m/%Y %I:%M %p").unwrap();
        let parsed = format.parse(b"02/01/1970 12:30 AM").unwrap();
        assert_eq!(parsed.micros, 86_400_000_000 + 30 * 60 * 1_000_000);
        let format = StrpFormat::parse_format("%B %d, %Y").unwrap();
        assert_eq!(format.parse(b"January 02, 1970").unwrap().days(), 1);
        assert!(format.parse(b"Smarch 02, 1970").is_none());
    }
}
