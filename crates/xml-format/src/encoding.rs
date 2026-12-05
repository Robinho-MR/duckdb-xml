//! Character encodings: detecting a document's encoding and transcoding it to UTF-8 as it is read.
//!
//! Everything downstream of this module works on UTF-8. A document announces its encoding with a byte order mark or
//! the `encoding` of its XML declaration (XML 1.0, appendix F); without either it is UTF-8.
use std::io::{self, Read};

use encoding_rs::{CoderResult, Decoder, Encoding, UTF_16BE, UTF_16LE, UTF_8};

/// The encoding of a document, as far as the first bytes tell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Detected {
    /// UTF-8, or an ASCII superset whose declaration says it is UTF-8 (or says nothing).
    Utf8 { bom: bool },
    /// Something else that needs transcoding. `bom` is the length of the byte order mark to skip.
    Other { encoding: &'static Encoding, bom: usize },
}

/// Looks up an encoding by its label (`"ISO-8859-1"`, `"utf-16"`, `"windows-1252"`, ...).
pub fn encoding_for_label(label: &str) -> Option<&'static Encoding> {
    let label = label.trim();
    // encoding_rs maps the "utf-16" label to UTF-16LE, which is the right default without a byte order mark
    Encoding::for_label(label.as_bytes())
}

/// Whether a document starts as UTF-32 does (a byte order mark, or `<` as four bytes), which is not read.
pub fn is_utf32(prefix: &[u8]) -> bool {
    [b"\xFF\xFE\0\0", b"\0\0\xFE\xFF", b"<\0\0\0", b"\0\0\0<"].iter().any(|start| prefix.starts_with(*start))
}

/// Detects the encoding from the first bytes of a document (a few hundred bytes are enough for the declaration).
pub fn detect(prefix: &[u8]) -> Detected {
    if prefix.starts_with(b"\xEF\xBB\xBF") {
        return Detected::Utf8 { bom: true };
    }
    if prefix.starts_with(b"\xFF\xFE") {
        return Detected::Other { encoding: UTF_16LE, bom: 2 };
    }
    if prefix.starts_with(b"\xFE\xFF") {
        return Detected::Other { encoding: UTF_16BE, bom: 2 };
    }
    // UTF-16 without a byte order mark, recognised from the "<?" of the declaration
    if prefix.starts_with(b"<\0?\0") {
        return Detected::Other { encoding: UTF_16LE, bom: 0 };
    }
    if prefix.starts_with(b"\0<\0?") {
        return Detected::Other { encoding: UTF_16BE, bom: 0 };
    }
    match declared_encoding(prefix).and_then(|label| encoding_for_label(&label)) {
        Some(encoding) if encoding != UTF_8 && encoding != UTF_16LE && encoding != UTF_16BE => {
            Detected::Other { encoding, bom: 0 }
        }
        _ => Detected::Utf8 { bom: false },
    }
}

/// The `encoding` pseudo-attribute of the XML declaration at the start of `prefix`, if there is one.
pub fn declared_encoding(prefix: &[u8]) -> Option<String> {
    if !prefix.starts_with(b"<?xml") {
        return None;
    }
    let end = memchr::memmem::find(prefix, b"?>")?;
    let declaration = &prefix[5..end];
    let at = memchr::memmem::find(declaration, b"encoding")?;
    let rest = &declaration[at + 8..];
    let rest = &rest[rest.iter().position(|b| *b == b'=')? + 1..];
    let rest = &rest[rest.iter().position(|b| *b == b'"' || *b == b'\'')?..];
    let quote = rest[0];
    let close = rest[1..].iter().position(|b| *b == quote)?;
    Some(String::from_utf8_lossy(&rest[1..1 + close]).into_owned())
}

/// Transcodes a byte stream of some encoding to UTF-8 as it is read.
pub struct TranscodingReader<R: Read> {
    inner: R,
    decoder: Decoder,
    input: Vec<u8>,
    input_start: usize,
    input_end: usize,
    eof: bool,
    finished: bool,
    /// The rest of a character decoded for a read too small to take all of it.
    pending: [u8; 4],
    pending_start: usize,
    pending_end: usize,
}

impl<R: Read> TranscodingReader<R> {
    /// `skip` bytes of `inner` (the byte order mark) are dropped.
    pub fn new(mut inner: R, encoding: &'static Encoding, skip: usize) -> io::Result<Self> {
        let mut discard = vec![0u8; skip];
        inner.read_exact(&mut discard)?;
        Ok(TranscodingReader {
            inner,
            decoder: encoding.new_decoder_without_bom_handling(),
            input: vec![0u8; 1 << 16],
            input_start: 0,
            input_end: 0,
            eof: false,
            finished: false,
            pending: [0; 4],
            pending_start: 0,
            pending_end: 0,
        })
    }
}

impl<R: Read> Read for TranscodingReader<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.pending_start < self.pending_end {
            let n = out.len().min(self.pending_end - self.pending_start);
            out[..n].copy_from_slice(&self.pending[self.pending_start..self.pending_start + n]);
            self.pending_start += n;
            return Ok(n);
        }
        // The decoder needs room for at least one character
        if out.len() < 4 {
            let mut buf = [0u8; 4];
            let n = self.read(&mut buf)?;
            let taken = n.min(out.len());
            out[..taken].copy_from_slice(&buf[..taken]);
            self.pending[..n - taken].copy_from_slice(&buf[taken..n]);
            self.pending_start = 0;
            self.pending_end = n - taken;
            return Ok(taken);
        }
        loop {
            if self.finished {
                return Ok(0);
            }
            if self.input_start == self.input_end && !self.eof {
                self.input_start = 0;
                self.input_end = 0;
                let n = self.inner.read(&mut self.input)?;
                if n == 0 {
                    self.eof = true;
                } else {
                    self.input_end = n;
                }
            }
            let (result, read, written, _) =
                self.decoder.decode_to_utf8(&self.input[self.input_start..self.input_end], out, self.eof);
            self.input_start += read;
            if self.eof && result == CoderResult::InputEmpty && self.input_start == self.input_end {
                self.finished = true;
            }
            if written > 0 {
                return Ok(written);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection() {
        assert_eq!(detect(b"<?xml version='1.0'?><a/>"), Detected::Utf8 { bom: false });
        assert_eq!(detect(b"\xEF\xBB\xBF<a/>"), Detected::Utf8 { bom: true });
        assert!(matches!(detect(b"\xFF\xFE<\0"), Detected::Other { bom: 2, .. }));
        assert!(is_utf32(b"\xFF\xFE\0\0<\0\0\0") && is_utf32(b"\0\0\0<") && !is_utf32(b"\xFF\xFE<\0"));
        let latin = detect(b"<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?>");
        assert!(matches!(latin, Detected::Other { encoding, bom: 0 } if encoding.name() == "windows-1252"));
    }

    #[test]
    fn transcoding_into_tiny_reads() {
        let text = "<a>😀é€x😀</a>".repeat(50);
        let utf16: Vec<u8> = text.encode_utf16().flat_map(u16::to_le_bytes).collect();
        for size in 1..8 {
            let mut reader = TranscodingReader::new(utf16.as_slice(), UTF_16LE, 0).unwrap();
            let mut out = Vec::new();
            let mut buf = vec![0u8; size];
            loop {
                let n = reader.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                out.extend_from_slice(&buf[..n]);
            }
            assert_eq!(String::from_utf8(out).unwrap(), text, "reads of {size}");
        }
    }

    #[test]
    fn transcoding() {
        let latin: &[u8] = b"<a>caf\xE9</a>";
        let mut reader = TranscodingReader::new(latin, encoding_for_label("latin1").unwrap(), 0).unwrap();
        let mut out = String::new();
        reader.read_to_string(&mut out).unwrap();
        assert_eq!(out, "<a>café</a>");

        let utf16: Vec<u8> =
            [0xFF, 0xFE].into_iter().chain("<a>€</a>".encode_utf16().flat_map(u16::to_le_bytes)).collect();
        let mut reader = TranscodingReader::new(utf16.as_slice(), UTF_16LE, 2).unwrap();
        let mut out = String::new();
        reader.read_to_string(&mut out).unwrap();
        assert_eq!(out, "<a>€</a>");
    }
}
