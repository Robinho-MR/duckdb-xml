//! Bitmasks of the structural bytes of 64-byte blocks (`<`, `>` and quotes), computed with SIMD where available, so
//! that finding the end of an element visits its tags rather than its bytes.
use memchr::memmem;

use crate::tokenizer::find_tag_end;

/// The positions of `<`, `>` and quotes in one 64-byte block, bit `i` for byte `i`.
#[derive(Debug, Clone, Copy, Default)]
struct Masks {
    lt: u64,
    gt: u64,
    quote: u64,
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn masks(block: &[u8; 64]) -> Masks {
    use std::arch::aarch64::*;
    // SAFETY: NEON is part of the aarch64 baseline, and the loads read 64 bytes of a 64-byte array
    unsafe {
        let p = block.as_ptr();
        let v = [vld1q_u8(p), vld1q_u8(p.add(16)), vld1q_u8(p.add(32)), vld1q_u8(p.add(48))];
        const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let bits = vld1q_u8(BITS.as_ptr());
        let to_mask = |m: [uint8x16_t; 4]| -> u64 {
            let s0 = vpaddq_u8(vandq_u8(m[0], bits), vandq_u8(m[1], bits));
            let s1 = vpaddq_u8(vandq_u8(m[2], bits), vandq_u8(m[3], bits));
            let s = vpaddq_u8(s0, s1);
            let s = vpaddq_u8(s, s);
            vgetq_lane_u64(vreinterpretq_u64_u8(s), 0)
        };
        let eq = |c: u8| {
            let c = vdupq_n_u8(c);
            [vceqq_u8(v[0], c), vceqq_u8(v[1], c), vceqq_u8(v[2], c), vceqq_u8(v[3], c)]
        };
        let (dq, sq) = (eq(b'"'), eq(b'\''));
        let quotes = [vorrq_u8(dq[0], sq[0]), vorrq_u8(dq[1], sq[1]), vorrq_u8(dq[2], sq[2]), vorrq_u8(dq[3], sq[3])];
        Masks { lt: to_mask(eq(b'<')), gt: to_mask(eq(b'>')), quote: to_mask(quotes) }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn masks(block: &[u8; 64]) -> Masks {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is part of the x86_64 baseline, and the loads read 64 bytes of a 64-byte array
    unsafe {
        let p = block.as_ptr() as *const __m128i;
        let v = [_mm_loadu_si128(p), _mm_loadu_si128(p.add(1)), _mm_loadu_si128(p.add(2)), _mm_loadu_si128(p.add(3))];
        let mask = |c: u8, d: u8| -> u64 {
            let (c, d) = (_mm_set1_epi8(c as i8), _mm_set1_epi8(d as i8));
            let mut out = 0u64;
            for (i, v) in v.iter().enumerate() {
                let m = _mm_or_si128(_mm_cmpeq_epi8(*v, c), _mm_cmpeq_epi8(*v, d));
                out |= (_mm_movemask_epi8(m) as u16 as u64) << (16 * i);
            }
            out
        };
        Masks { lt: mask(b'<', b'<'), gt: mask(b'>', b'>'), quote: mask(b'"', b'\'') }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn masks(block: &[u8; 64]) -> Masks {
    let mut m = Masks::default();
    for (i, &b) in block.iter().enumerate() {
        m.lt |= u64::from(b == b'<') << i;
        m.gt |= u64::from(b == b'>') << i;
        m.quote |= u64::from(b == b'"' || b == b'\'') << i;
    }
    m
}

/// Finds structural bytes at or after a position, one 64-byte block at a time.
pub struct Scanner<'a> {
    buf: &'a [u8],
    /// Start of the block `masks` describes, or `usize::MAX` before the first.
    block: usize,
    masks: Masks,
}

impl<'a> Scanner<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Scanner { buf, block: usize::MAX, masks: Masks::default() }
    }

    #[inline(always)]
    fn load(&mut self, block: usize) {
        if self.block == block {
            return;
        }
        self.block = block;
        self.masks = match self.buf.get(block..block + 64) {
            Some(bytes) => masks(bytes.try_into().unwrap()),
            None => {
                // The last, partial block: padded with bytes that are not structural
                let mut padded = [0u8; 64];
                let tail = &self.buf[block..];
                padded[..tail.len()].copy_from_slice(tail);
                masks(&padded)
            }
        };
    }

    #[inline(always)]
    fn next(&mut self, from: usize, pick: fn(&Masks) -> u64) -> Option<usize> {
        let mut block = from & !63;
        let mut bits = {
            self.load(block);
            pick(&self.masks) & (u64::MAX << (from - block))
        };
        loop {
            if bits != 0 {
                return Some(block + bits.trailing_zeros() as usize);
            }
            block += 64;
            if block >= self.buf.len() {
                return None;
            }
            self.load(block);
            bits = pick(&self.masks);
        }
    }

    /// The first `<` at or after `from`.
    #[inline]
    pub fn next_lt(&mut self, from: usize) -> Option<usize> {
        self.next(from, |m| m.lt)
    }

    /// The first `>` at or after `from`.
    #[inline]
    pub fn next_gt(&mut self, from: usize) -> Option<usize> {
        self.next(from, |m| m.gt)
    }

    /// Whether a quote lies in `from..to`, when both are in the block last loaded; `None` when they are not.
    #[inline]
    pub fn quote_between(&self, from: usize, to: usize) -> Option<bool> {
        if self.block == usize::MAX || from < self.block || to > self.block + 64 || from >= to {
            return None;
        }
        let (low, high) = (from - self.block, to - self.block);
        let range = (u64::MAX << low) & (u64::MAX >> (64 - high));
        Some(self.masks.quote & range != 0)
    }
}

/// Where an element ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementEnd {
    /// `close` is the `<` of its end tag, `end` the position after it.
    Found { close: usize, end: usize },
    /// The input ends first.
    Truncated,
    /// A `<!` that is neither a comment nor CDATA, at this position.
    Markup(usize),
}

/// Finds the end of the element whose start tag ends just before `from`, visiting its tags only: their `<` and `>`
/// come from block-wise bitmasks.
pub fn find_element_end(buf: &[u8], from: usize) -> ElementEnd {
    find_end(buf, from, &[]).0
}

/// [`find_element_end`] of an element named `name`, and whether an end tag before its own starts with `</name`.
pub fn find_named_element_end(buf: &[u8], from: usize, name: &[u8]) -> (ElementEnd, bool) {
    find_end(buf, from, name)
}

#[inline(always)]
fn find_end(buf: &[u8], from: usize, name: &[u8]) -> (ElementEnd, bool) {
    let mut named = false;
    let mut scanner = Scanner::new(buf);
    let mut depth = 1usize;
    let mut pos = from;
    while let Some(at) = scanner.next_lt(pos) {
        let Some(&next) = buf.get(at + 1) else { return (ElementEnd::Truncated, named) };
        match next {
            b'/' => {
                let Some(end) = scanner.next_gt(at) else { return (ElementEnd::Truncated, named) };
                depth -= 1;
                pos = end + 1;
                if depth == 0 {
                    return (ElementEnd::Found { close: at, end: pos }, named);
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
                    return (ElementEnd::Markup(at), named);
                };
                let Some(end) = end else { return (ElementEnd::Truncated, named) };
                pos = end;
            }
            b'?' => {
                let Some(end) = memmem::find(&buf[at + 2..], b"?>").map(|n| at + 2 + n + 2) else {
                    return (ElementEnd::Truncated, named);
                };
                pos = end;
            }
            _ => {
                let Some(gt) = scanner.next_gt(at + 1) else { return (ElementEnd::Truncated, named) };
                // A quote before the `>` may hide it in an attribute value: then the tag is read byte by byte
                let end = if scanner.quote_between(at + 1, gt) == Some(false) {
                    gt
                } else {
                    let Some(end) = find_tag_end(buf, at + 1) else { return (ElementEnd::Truncated, named) };
                    end
                };
                if buf[end - 1] != b'/' {
                    depth += 1;
                }
                pos = end + 1;
            }
        }
    }
    (ElementEnd::Truncated, named)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_bytes() {
        let mut text = vec![b'x'; 200];
        for (i, b) in [(0, b'<'), (63, b'>'), (64, b'"'), (130, b'<'), (199, b'>')] {
            text[i] = b;
        }
        let mut s = Scanner::new(&text);
        assert_eq!(s.next_lt(0), Some(0));
        assert_eq!(s.next_lt(1), Some(130));
        assert_eq!(s.next_gt(0), Some(63));
        assert_eq!(s.next_gt(64), Some(199));
        assert_eq!(s.next_lt(131), None);
        s.load(0);
        assert_eq!(s.quote_between(0, 64), Some(false));
        s.load(64);
        assert_eq!(s.quote_between(64, 65), Some(true));
        assert_eq!(s.quote_between(65, 128), Some(false));
        assert_eq!(s.quote_between(60, 65), None);
        let short = b"<a b='>'>";
        let mut s = Scanner::new(short);
        assert_eq!(s.next_gt(0), Some(6));
        assert_eq!(s.quote_between(0, 6), Some(true));
    }
}
