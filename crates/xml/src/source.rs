//! Reading a file as a stream of record batches: the bytes go through DuckDB's file system (so remote files work),
//! decompression and transcoding to UTF-8, and are then cut into batches of whole records by the splitter.
//!
//! Splitting is sequential and cheap; the batches are parsed by the scanning threads in parallel.
use std::io::{self, Read};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use duckdb_ext::file_system::File;
use duckdb_ext::{Error, Result};
use xml_format::encoding::{detect, encoding_for_label, Detected, TranscodingReader};
use xml_format::escape::EntityMap;
use xml_format::records::{RecordSelector, RecordSplitter, Split};

/// How a file is compressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    Auto,
    None,
    Gzip,
    Zstd,
    Bzip2,
}

impl Compression {
    pub fn parse(text: &str) -> Result<Compression> {
        Ok(match text.to_ascii_lowercase().as_str() {
            "auto" | "auto_detect" => Compression::Auto,
            "none" | "uncompressed" => Compression::None,
            "gzip" | "gz" => Compression::Gzip,
            "zstd" | "zst" => Compression::Zstd,
            "bzip2" | "bz2" => Compression::Bzip2,
            other => {
                return Err(Error::invalid_input(format!(
                    "XML: unknown compression '{other}'; use auto, none, gzip, zstd or bzip2"
                )))
            }
        })
    }

    /// Resolves `Auto` from the path and the first bytes of the file.
    fn resolve(self, path: &str, magic: &[u8]) -> Compression {
        if self != Compression::Auto {
            return self;
        }
        let lower = path.to_ascii_lowercase();
        if lower.ends_with(".gz") || lower.ends_with(".gzip") || magic.starts_with(&[0x1f, 0x8b]) {
            Compression::Gzip
        } else if lower.ends_with(".zst") || lower.ends_with(".zstd") || magic.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
            Compression::Zstd
        } else if lower.ends_with(".bz2") || magic.starts_with(b"BZh") {
            Compression::Bzip2
        } else {
            Compression::None
        }
    }
}

/// Reads a DuckDB file from start to end, counting the bytes for progress.
pub struct FileReader {
    file: Arc<File>,
    offset: u64,
    size: u64,
    consumed: Arc<AtomicU64>,
}

impl FileReader {
    pub fn new(file: Arc<File>, size: u64, consumed: Arc<AtomicU64>) -> Self {
        FileReader { file, offset: 0, size, consumed }
    }
}

impl Read for FileReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = (self.size - self.offset).min(buf.len() as u64) as usize;
        if n == 0 {
            return Ok(0);
        }
        self.file.read_at(&mut buf[..n], self.offset).map_err(|e| io::Error::other(e.raw_message))?;
        self.offset += n as u64;
        self.consumed.store(self.offset, Ordering::Relaxed);
        Ok(n)
    }
}

/// A reader with the first bytes peeked at, then replayed.
struct Peeked<R: Read> {
    head: Vec<u8>,
    position: usize,
    inner: R,
}

impl<R: Read> Read for Peeked<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.position < self.head.len() {
            let n = (self.head.len() - self.position).min(buf.len());
            buf[..n].copy_from_slice(&self.head[self.position..self.position + n]);
            self.position += n;
            return Ok(n);
        }
        self.inner.read(buf)
    }
}

fn peek<R: Read>(mut inner: R, count: usize) -> io::Result<Peeked<R>> {
    let mut head = vec![0u8; count];
    let mut filled = 0;
    while filled < count {
        let n = inner.read(&mut head[filled..])?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    head.truncate(filled);
    Ok(Peeked { head, position: 0, inner })
}

pub type Stream = Box<dyn Read + Send>;

/// Opens the decoded stream of a file: decompressed, and transcoded to UTF-8.
pub fn open_stream(raw: FileReader, path: &str, compression: Compression, encoding: Option<&str>) -> Result<Stream> {
    let io = |e: io::Error| Error::invalid_input(format!("XML: reading \"{path}\" failed: {e}"));
    let raw = peek(raw, 4).map_err(io)?;
    let decompressed: Stream = match compression.resolve(path, &raw.head) {
        Compression::Gzip => Box::new(flate2::read::MultiGzDecoder::new(io::BufReader::with_capacity(1 << 20, raw))),
        Compression::Zstd => Box::new(
            zstd::stream::read::Decoder::with_buffer(io::BufReader::with_capacity(1 << 20, raw)).map_err(io)?,
        ),
        Compression::Bzip2 => Box::new(bzip2::read::MultiBzDecoder::new(io::BufReader::with_capacity(1 << 20, raw))),
        Compression::None | Compression::Auto => Box::new(raw),
    };
    let decoded = peek(decompressed, 512).map_err(io)?;
    let detected = match encoding {
        Some(label) if !label.eq_ignore_ascii_case("auto") => {
            let encoding = encoding_for_label(label)
                .ok_or_else(|| Error::invalid_input(format!("XML: unknown encoding '{label}'")))?;
            // A byte order mark of the declared encoding is still not part of the document
            let bom = match detect(&decoded.head) {
                Detected::Other { encoding: e, bom } if e == encoding => bom,
                Detected::Utf8 { bom: true } if encoding == encoding_rs::UTF_8 => 3,
                _ => 0,
            };
            if encoding == encoding_rs::UTF_8 {
                Detected::Utf8 { bom: bom == 3 }
            } else {
                Detected::Other { encoding, bom }
            }
        }
        _ => detect(&decoded.head),
    };
    Ok(match detected {
        // The tokenizer skips a UTF-8 byte order mark itself
        Detected::Utf8 { .. } => Box::new(decoded),
        Detected::Other { encoding, bom } => Box::new(TranscodingReader::new(decoded, encoding, bom).map_err(io)?),
    })
}

/// Recycles batch buffers. Fresh allocations of a few megabytes come straight from the kernel and are page faulted
/// in again every time, which costs more than the parse when it happens per batch.
#[derive(Default)]
pub struct BufferPool {
    buffers: Mutex<Vec<Vec<u8>>>,
}

impl BufferPool {
    fn get(&self, capacity: usize) -> Vec<u8> {
        let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        match buffers.pop() {
            Some(mut buffer) => {
                buffer.clear();
                buffer.reserve(capacity);
                buffer
            }
            None => Vec::with_capacity(capacity),
        }
    }

    fn put(&self, buffer: Vec<u8>) {
        let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        if buffers.len() < 64 {
            buffers.push(buffer);
        }
    }
}

/// Whole records, in a buffer that goes back to the pool when the batch is dropped.
pub struct Batch {
    pub data: Vec<u8>,
    /// The records, as ranges of `data`.
    pub records: Vec<(u32, u32)>,
    /// Offset of `data` in the decoded document, for error messages.
    pub base_offset: u64,
    /// Index of the first record in the file, counting from 0.
    pub first_record: u64,
    /// The entities the document declares.
    pub entities: Arc<EntityMap>,
    /// Position of this batch in the file, for ordering.
    pub index: u64,
    pool: Arc<BufferPool>,
}

impl Drop for Batch {
    fn drop(&mut self) {
        self.pool.put(std::mem::take(&mut self.data));
    }
}

/// Error splitting a file: an I/O failure, or a document that is not well-formed.
#[derive(Debug)]
pub enum SourceError {
    Io(String),
    Malformed { offset: u64, message: String },
}

/// The sequential side of a scan: reads the file and cuts it into batches.
pub struct RecordSource {
    stream: Stream,
    splitter: RecordSplitter,
    buffer: Vec<u8>,
    /// Safe position in `buffer`: everything before it has been handed out or skipped.
    position: usize,
    eof: bool,
    finished: bool,
    base_offset: u64,
    records: u64,
    batches: u64,
    entities: Arc<EntityMap>,
    pool: Arc<BufferPool>,
    read_size: usize,
    /// Largest record allowed, to bound memory on documents whose selector matches nothing small.
    max_record_size: usize,
}

impl RecordSource {
    pub fn new(stream: Stream, selector: RecordSelector, ignore_namespaces: bool, read_size: usize, max_record_size: usize) -> Self {
        let pool = Arc::new(BufferPool::default());
        RecordSource {
            stream,
            splitter: RecordSplitter::new(selector, ignore_namespaces),
            buffer: pool.get(read_size * 2),
            position: 0,
            eof: false,
            finished: false,
            base_offset: 0,
            records: 0,
            batches: 0,
            entities: Arc::new(EntityMap::default()),
            pool,
            read_size,
            max_record_size,
        }
    }

    pub fn entities(&self) -> Arc<EntityMap> {
        self.entities.clone()
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    fn fill(&mut self) -> std::result::Result<(), SourceError> {
        // Keep the unfinished part only
        if self.position > 0 {
            self.buffer.drain(..self.position);
            self.base_offset += self.position as u64;
            self.position = 0;
        }
        let pending = self.buffer.len();
        if pending > self.max_record_size {
            return Err(SourceError::Malformed {
                offset: self.base_offset,
                message: format!(
                    "a record (or the markup before it) is larger than maximum_record_size ({} bytes)",
                    self.max_record_size
                ),
            });
        }
        let target = pending + self.read_size;
        self.buffer.resize(target, 0);
        let mut filled = pending;
        while filled < target {
            match self.stream.read(&mut self.buffer[filled..]) {
                Ok(0) => {
                    self.eof = true;
                    break;
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => {
                    self.buffer.truncate(filled);
                    return Err(SourceError::Io(e.to_string()));
                }
            }
        }
        self.buffer.truncate(filled);
        Ok(())
    }

    /// The next batch of records, or `None` at the end of the document. A batch holds the complete records of one
    /// buffer, at most `max_records` of them.
    pub fn next_batch(&mut self, max_records: usize) -> std::result::Result<Option<Batch>, SourceError> {
        loop {
            if self.finished {
                return Ok(None);
            }
            let mut records: Vec<(u32, u32)> = Vec::new();
            let mut need_more = false;
            loop {
                let result = self.splitter.next_record(&self.buffer, &mut self.position, self.eof);
                match result {
                    Ok(Split::Record { start, end }) => {
                        records.push((start as u32, end as u32));
                        if records.len() >= max_records {
                            break;
                        }
                    }
                    Ok(Split::NeedMore) => {
                        need_more = true;
                        break;
                    }
                    Ok(Split::End) => {
                        self.finished = true;
                        break;
                    }
                    Err(e) => {
                        self.finished = true;
                        return Err(SourceError::Malformed { offset: self.base_offset + e.offset as u64, message: e.message });
                    }
                }
            }
            if !self.splitter.entities().is_empty() && self.entities.is_empty() {
                self.entities = Arc::new(self.splitter.entities().clone());
            }
            if !records.is_empty() {
                let mut next = self.pool.get(self.read_size * 2);
                next.extend_from_slice(&self.buffer[self.position..]);
                let data = std::mem::replace(&mut self.buffer, next);
                let batch = Batch {
                    data,
                    first_record: self.records,
                    base_offset: self.base_offset,
                    entities: self.entities.clone(),
                    index: self.batches,
                    pool: self.pool.clone(),
                    records,
                };
                self.records += batch.records.len() as u64;
                self.batches += 1;
                self.base_offset += self.position as u64;
                self.position = 0;
                return Ok(Some(batch));
            }
            if self.finished {
                return Ok(None);
            }
            if need_more || self.position >= self.buffer.len() {
                if self.eof {
                    // The splitter reports an error for a truncated document at the end of the input
                    self.finished = true;
                    return Ok(None);
                }
                self.fill()?;
            }
        }
    }
}
