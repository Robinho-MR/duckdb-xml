//! Reading a file as a stream of record batches: the bytes go through DuckDB's file system (so remote files work),
//! decompression and transcoding to UTF-8, and are then cut into batches of whole records by the splitter.
//!
//! Splitting is sequential and cheap; the batches are parsed by the scanning threads in parallel.
use std::collections::VecDeque;
use std::io::{self, Read};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use duckdb_ext::file_system::File;
use duckdb_ext::{Error, Result};
use xml_format::encoding::{detect, encoding_for_label, Detected, TranscodingReader};
use xml_format::escape::EntityMap;
use xml_format::records::{count_start_tags, find_start_tag_outside_markup, RecordSelector, RecordSplitter, Split};
use xml_format::tokenizer::is_whitespace;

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
    pub fn resolve(self, path: &str, magic: &[u8]) -> Compression {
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
        Compression::Zstd => {
            Box::new(zstd::stream::read::Decoder::with_buffer(io::BufReader::with_capacity(1 << 20, raw)).map_err(io)?)
        }
        Compression::Bzip2 => {
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
            Box::new(crate::bz2::ParallelBz2Reader::new(raw, threads))
        }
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
        _ if xml_format::encoding::is_utf32(&decoded.head) => {
            return Err(Error::invalid_input(format!(
                "XML: \"{path}\" is UTF-32, which is not supported; convert it to UTF-8 or UTF-16"
            )))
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
    /// Index of the first record in the file, counting from 0; unknown for a range split in parallel.
    pub first_record: Option<u64>,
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

/// The first read of a file, which is all of a small one.
const FIRST_READ: usize = 64 << 10;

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
    /// The size of the next read: small at first, growing to `read_size`, so that small files take little memory.
    chunk: usize,
    /// Largest record allowed, to bound memory on documents whose selector matches nothing small.
    max_record_size: usize,
    /// An error found after the records of the last batch.
    pending_error: Option<SourceError>,
}

impl RecordSource {
    pub fn new(
        stream: Stream,
        selector: RecordSelector,
        ignore_namespaces: bool,
        read_size: usize,
        max_record_size: usize,
    ) -> Self {
        let pool = Arc::new(BufferPool::default());
        RecordSource {
            stream,
            splitter: RecordSplitter::new(selector, ignore_namespaces),
            buffer: pool.get(read_size.min(FIRST_READ) * 2),
            position: 0,
            eof: false,
            finished: false,
            base_offset: 0,
            records: 0,
            batches: 0,
            entities: Arc::new(EntityMap::default()),
            pool,
            read_size,
            chunk: read_size.min(FIRST_READ),
            max_record_size,
            pending_error: None,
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
        let target = pending + self.chunk;
        self.chunk = (self.chunk * 2).min(self.read_size);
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
        if let Some(error) = self.pending_error.take() {
            return Err(error);
        }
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
                        let error =
                            SourceError::Malformed { offset: self.base_offset + e.offset as u64, message: e.message };
                        if records.is_empty() {
                            return Err(error);
                        }
                        // The records before the error first
                        self.pending_error = Some(error);
                        break;
                    }
                }
            }
            if !self.splitter.entities().is_empty() && self.entities.is_empty() {
                self.entities = Arc::new(self.splitter.entities().clone());
            }
            if !records.is_empty() {
                let mut next = self.pool.get(self.chunk * 2);
                next.extend_from_slice(&self.buffer[self.position..]);
                let data = std::mem::replace(&mut self.buffer, next);
                let batch = Batch {
                    data,
                    first_record: Some(self.records),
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

//===--------------------------------------------------------------------===//
// Parallel splitting
//===--------------------------------------------------------------------===//

/// How a file is split into byte ranges that threads cut into records on their own: every record is an element
/// named `tag`, which is found from the bytes alone. That is only right where `<tag` cannot also appear inside a
/// comment, CDATA section or another record, which the neighbouring ranges check (see [`RangeOutcome`]).
#[derive(Debug, Clone)]
pub struct ParallelPlan {
    pub tag: Vec<u8>,
    pub ignore_namespaces: bool,
    /// Whether the records are all elements of their level (the default selector).
    pub strict_siblings: bool,
    /// Where the first record starts.
    pub first_offset: u64,
    pub entities: Arc<EntityMap>,
}

/// Whether a file can be split in place, by byte offsets of the file itself: it is not compressed, and UTF-8.
pub fn reads_in_place(file: &File, size: u64, path: &str, compression: Compression, encoding: Option<&str>) -> bool {
    let mut head = vec![0u8; size.min(512) as usize];
    if file.read_at(&mut head, 0).is_err() || compression.resolve(path, &head) != Compression::None {
        return false;
    }
    if let Some(label) = encoding {
        if !matches!(label.to_ascii_lowercase().as_str(), "auto" | "utf-8" | "utf8" | "ascii" | "us-ascii") {
            return false;
        }
    }
    matches!(detect(&head), Detected::Utf8 { .. })
}

/// Decides whether a document can be split in parallel, from its first buffer of records: its records all have one
/// name, which only appears as the start of a record.
pub fn plan_parallel(
    selector: &RecordSelector,
    ignore_namespaces: bool,
    mut source: RecordSource,
) -> Option<ParallelPlan> {
    let strict_siblings = *selector == RecordSelector::root_children();
    if !strict_siblings && !matches!(selector, RecordSelector::Tag(_)) {
        return None;
    }
    let batch = source.next_batch(usize::MAX).ok()??;
    let (first_start, _) = *batch.records.first()?;
    let (_, last_end) = *batch.records.last()?;
    let name_of = |start: u32| {
        let rest = &batch.data[start as usize + 1..];
        let len = rest.iter().position(|b| is_whitespace(*b) || *b == b'>' || *b == b'/').unwrap_or(rest.len());
        &rest[..len]
    };
    let tag = name_of(first_start).to_vec();
    if batch.records.iter().any(|&(start, _)| name_of(start) != tag.as_slice()) {
        return None;
    }
    if count_start_tags(&batch.data[first_start as usize..last_end as usize], &tag) != batch.records.len() {
        return None;
    }
    Some(ParallelPlan {
        tag,
        ignore_namespaces,
        strict_siblings,
        first_offset: batch.base_offset + first_start as u64,
        entities: source.entities(),
    })
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The bytes a parallel split reads ranges of: a file, read in place, or the decoded stream of a compressed or
/// transcoded file, which is decoded once, in order, and kept for as long as ranges may still read it.
pub enum RangeInput {
    File { file: Arc<File>, size: u64 },
    Stream(DecodedStream),
}

impl RangeInput {
    /// Appends the bytes `[offset, offset + len)` to `out`, fewer at the end of the data.
    pub fn read(&self, offset: u64, len: usize, out: &mut Vec<u8>) -> std::result::Result<(), SourceError> {
        match self {
            RangeInput::File { file, size } => {
                let end = (offset + len as u64).min(*size);
                if end > offset {
                    let old = out.len();
                    out.resize(old + (end - offset) as usize, 0);
                    file.read_at(&mut out[old..], offset).map_err(|e| SourceError::Io(e.raw_message))?;
                }
                Ok(())
            }
            RangeInput::Stream(stream) => stream.read(offset, len, out),
        }
    }

    /// Whether the data ends at `offset` (or before).
    pub fn ends_by(&self, offset: u64) -> std::result::Result<bool, SourceError> {
        match self {
            RangeInput::File { size, .. } => Ok(offset >= *size),
            RangeInput::Stream(stream) => {
                let (end, eof) = stream.ensure(offset + 1)?;
                Ok(eof && offset >= end)
            }
        }
    }

    /// The size of the data, when it is known up front.
    pub fn size(&self) -> Option<u64> {
        match self {
            RangeInput::File { size, .. } => Some(*size),
            RangeInput::Stream(_) => None,
        }
    }

    /// Lets go of the data before `offset`, which no range reads anymore.
    pub fn release(&self, offset: u64) {
        if let RangeInput::Stream(stream) = self {
            stream.release(offset);
        }
    }
}

#[derive(Default)]
struct Chunks {
    list: VecDeque<Arc<Vec<u8>>>,
    /// Offset of the first chunk.
    start: u64,
    /// Offset past the last chunk.
    end: u64,
    eof: bool,
    error: Option<String>,
    spare: Vec<Vec<u8>>,
}

/// A stream decoded into chunks, for the ranges of a parallel split to read. One thread decodes at a time, while the
/// others read what is decoded already.
pub struct DecodedStream {
    decoder: Mutex<Stream>,
    chunks: Mutex<Chunks>,
    chunk_size: usize,
}

impl DecodedStream {
    pub fn new(stream: Stream, chunk_size: usize) -> Self {
        DecodedStream { decoder: Mutex::new(stream), chunks: Mutex::new(Chunks::default()), chunk_size }
    }

    /// Decodes until the data reaches `target` or ends; returns how far it reaches, and whether it ends there.
    fn ensure(&self, target: u64) -> std::result::Result<(u64, bool), SourceError> {
        loop {
            let mut buffer = {
                let mut chunks = lock(&self.chunks);
                if let Some(error) = &chunks.error {
                    return Err(SourceError::Io(error.clone()));
                }
                if chunks.end >= target || chunks.eof {
                    return Ok((chunks.end, chunks.eof));
                }
                chunks.spare.pop().unwrap_or_default()
            };
            let mut decoder = lock(&self.decoder);
            {
                // Another thread may have decoded it in the meantime
                let mut chunks = lock(&self.chunks);
                if chunks.end >= target || chunks.eof || chunks.error.is_some() {
                    chunks.spare.push(buffer);
                    continue;
                }
            }
            buffer.clear();
            buffer.resize(self.chunk_size, 0);
            let mut filled = 0;
            let mut eof = false;
            while filled < buffer.len() {
                match decoder.read(&mut buffer[filled..]) {
                    Ok(0) => {
                        eof = true;
                        break;
                    }
                    Ok(n) => filled += n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => {
                        lock(&self.chunks).error = Some(e.to_string());
                        return Err(SourceError::Io(e.to_string()));
                    }
                }
            }
            buffer.truncate(filled);
            let mut chunks = lock(&self.chunks);
            chunks.end += filled as u64;
            chunks.eof = eof;
            if filled > 0 {
                chunks.list.push_back(Arc::new(buffer));
            }
        }
    }

    fn read(&self, offset: u64, len: usize, out: &mut Vec<u8>) -> std::result::Result<(), SourceError> {
        self.ensure(offset + len as u64)?;
        let mut pieces = Vec::new();
        {
            let chunks = lock(&self.chunks);
            if offset < chunks.start {
                return Err(SourceError::Io(format!("decoded data at byte {offset} is no longer kept")));
            }
            let end = (offset + len as u64).min(chunks.end);
            let mut chunk_start = chunks.start;
            for chunk in &chunks.list {
                let chunk_end = chunk_start + chunk.len() as u64;
                if chunk_start >= end {
                    break;
                }
                if chunk_end > offset {
                    let from = (offset.max(chunk_start) - chunk_start) as usize;
                    let to = (end.min(chunk_end) - chunk_start) as usize;
                    pieces.push((chunk.clone(), from, to));
                }
                chunk_start = chunk_end;
            }
        }
        for (chunk, from, to) in pieces {
            out.extend_from_slice(&chunk[from..to]);
        }
        Ok(())
    }

    fn release(&self, offset: u64) {
        let mut chunks = lock(&self.chunks);
        while let Some(first) = chunks.list.front() {
            let len = first.len() as u64;
            if chunks.start + len > offset {
                break;
            }
            let first = chunks.list.pop_front().expect("a first chunk");
            chunks.start += len;
            if let Ok(buffer) = Arc::try_unwrap(first) {
                if chunks.spare.len() < 4 {
                    chunks.spare.push(buffer);
                }
            }
        }
    }
}

/// Where the records of a range start, as the range sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RangeOutcome {
    /// The first record starting in the range.
    pub first: Option<u64>,
    /// The first record starting after the range, as splitting the range found it; `None` when there is none.
    /// Only known when the range has a record.
    pub next: Option<u64>,
}

/// How much a range reads before its start, to see whether its first candidate is inside markup that opens before.
const LOOKBACK: u64 = 1 << 16;

/// Reads the start of a range and finds its first record: `(base, data, first)`, with `first` relative to `base`.
fn open_range(
    input: &RangeInput,
    plan: &ParallelPlan,
    start: u64,
    end: u64,
    exact: bool,
    pool: &Arc<BufferPool>,
) -> std::result::Result<(u64, Vec<u8>, Option<usize>), SourceError> {
    let lookback = if exact { 0 } else { (start - plan.first_offset).min(LOOKBACK) };
    let base = start - lookback;
    // A little past the range, for the last record of it
    let len = (end - base + LOOKBACK) as usize;
    let mut data = pool.get(len);
    input.read(base, len, &mut data)?;
    let skip = lookback as usize;
    let range_end = ((end - base) as usize).min(data.len());
    let first = if exact {
        (!data.is_empty()).then_some(0)
    } else {
        let mut from = 0;
        loop {
            match find_start_tag_outside_markup(&data[from..], &plan.tag).map(|at| from + at) {
                Some(at) if at < skip => from = at + 1,
                other => break other.filter(|&at| at < range_end),
            }
        }
    };
    Ok((base, data, first))
}

/// Reads more of the data after `data`, which starts at `base`; false at its end.
fn grow(
    input: &RangeInput,
    base: u64,
    data: &mut Vec<u8>,
    pos: usize,
    max_record_size: usize,
) -> std::result::Result<bool, SourceError> {
    if data.len() - pos.min(data.len()) > max_record_size {
        return Err(SourceError::Malformed {
            offset: base + pos as u64,
            message: format!("a record is larger than maximum_record_size ({max_record_size} bytes)"),
        });
    }
    let old_len = data.len();
    input.read(base + old_len as u64, old_len.max(1 << 20), data)?;
    Ok(data.len() > old_len)
}

/// The records starting in `[start, end)` of the data. `exact` says that `start` is known to be the start of a
/// record; otherwise the range starts at the first `<tag` in it.
/// With `lenient`, malformed data ends the range after the records before it, instead of failing it.
#[allow(clippy::too_many_arguments)]
pub fn split_range(
    input: &RangeInput,
    plan: &ParallelPlan,
    start: u64,
    end: u64,
    exact: bool,
    lenient: bool,
    max_record_size: usize,
    pool: &Arc<BufferPool>,
    index: u64,
) -> std::result::Result<(Option<Batch>, RangeOutcome), SourceError> {
    let (base, mut data, first) = open_range(input, plan, start, end, exact, pool)?;
    let range_end = (end - base) as usize;
    let Some(first) = first else {
        pool.put(data);
        return Ok((None, RangeOutcome { first: None, next: None }));
    };
    let mut splitter = RecordSplitter::fragment(plan.tag.clone(), plan.ignore_namespaces, plan.strict_siblings);
    let mut records = Vec::new();
    let mut pos = first;
    let mut eof = input.ends_by(base + data.len() as u64)?;
    let next = loop {
        match splitter.next_record(&data, &mut pos, eof) {
            Ok(Split::Record { start: record_start, end: record_end }) => {
                if record_start >= range_end {
                    break Some(base + record_start as u64);
                }
                records.push((record_start as u32, record_end as u32));
            }
            Ok(Split::End) => break None,
            Ok(Split::NeedMore) => {
                if eof {
                    break None;
                }
                if !grow(input, base, &mut data, pos, max_record_size)? {
                    eof = true;
                    continue;
                }
                eof = input.ends_by(base + data.len() as u64)?;
            }
            Err(_) if lenient => break None,
            Err(e) => return Err(SourceError::Malformed { offset: base + e.offset as u64, message: e.message }),
        }
    };
    let outcome = RangeOutcome { first: Some(base + first as u64), next };
    if records.is_empty() {
        pool.put(data);
        return Ok((None, outcome));
    }
    let batch = Batch {
        data,
        records,
        base_offset: base,
        first_record: None,
        entities: plan.entities.clone(),
        index,
        pool: pool.clone(),
    };
    Ok((Some(batch), outcome))
}

/// A range whose first record is not where the range before it says the next record starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mismatch {
    pub range: u64,
    /// Where the record starts, as the ranges before found it.
    pub expected: u64,
    pub outcome: RangeOutcome,
}

/// Checks that the ranges of a parallel split agree on where records start, as their outcomes come in.
#[derive(Debug, Default)]
pub struct RangeValidator {
    outcomes: std::collections::BTreeMap<u64, RangeOutcome>,
    /// The next range to check.
    frontier: u64,
    /// Where the next record starts, as the ranges before the frontier found it.
    expected: Option<u64>,
}

impl RangeValidator {
    /// The first range not checked yet.
    pub fn frontier(&self) -> u64 {
        self.frontier
    }

    /// Records the outcome of range `index`, and checks the ranges that can be checked now; `ends` gives the end of
    /// a range. Stops at the first range that disagrees, which [`RangeValidator::resolve`] continues from.
    pub fn add(
        &mut self,
        index: u64,
        outcome: RangeOutcome,
        ends: impl Fn(u64) -> u64,
    ) -> std::result::Result<(), Mismatch> {
        self.outcomes.insert(index, outcome);
        self.advance(ends)
    }

    /// Continues after a mismatch, with where the next record after the mismatched range really starts.
    pub fn resolve(&mut self, next: Option<u64>, ends: impl Fn(u64) -> u64) -> std::result::Result<(), Mismatch> {
        self.outcomes.remove(&self.frontier);
        self.expected = next;
        self.frontier += 1;
        self.advance(ends)
    }

    fn advance(&mut self, ends: impl Fn(u64) -> u64) -> std::result::Result<(), Mismatch> {
        while let Some(&outcome) = self.outcomes.get(&self.frontier) {
            if self.frontier == 0 {
                self.expected = outcome.next;
            } else {
                match self.expected {
                    Some(expected) if expected < ends(self.frontier) => {
                        if outcome.first != Some(expected) {
                            return Err(Mismatch { range: self.frontier, expected, outcome });
                        }
                        self.expected = outcome.next;
                    }
                    _ => {
                        if outcome.first.is_some() {
                            // A start the ranges before skipped over: within a record, or in markup
                            let expected = self.expected.unwrap_or(u64::MAX);
                            return Err(Mismatch { range: self.frontier, expected, outcome });
                        }
                    }
                }
            }
            self.outcomes.remove(&self.frontier);
            self.frontier += 1;
        }
        Ok(())
    }
}

/// Repairs a range that started at the wrong place, given where its first record really starts. The rows of the
/// range were already produced from its own start, so this only works when that start was a real record start too:
/// then the records between the two starts are what the range missed, which this returns. `None` when the range
/// produced records it should not have.
#[allow(clippy::too_many_arguments)]
pub fn repair_range(
    input: &RangeInput,
    plan: &ParallelPlan,
    mismatch: &Mismatch,
    end: u64,
    max_record_size: usize,
    pool: &Arc<BufferPool>,
    index: u64,
) -> std::result::Result<Option<(Option<Batch>, Option<u64>)>, SourceError> {
    if mismatch.expected >= end {
        return Ok(None);
    }
    let (batch, outcome) = split_range(input, plan, mismatch.expected, end, true, false, max_record_size, pool, index)?;
    let Some(first) = mismatch.outcome.first else {
        // The range produced nothing: everything it should have is missing
        return Ok(Some((batch, outcome.next)));
    };
    let Some(mut batch) = batch else { return Ok(None) };
    if outcome.next != mismatch.outcome.next {
        return Ok(None);
    }
    let relative = first - mismatch.expected;
    let Some(split) = batch.records.iter().position(|&(start, _)| start as u64 == relative) else { return Ok(None) };
    batch.records.truncate(split);
    Ok(Some((if batch.records.is_empty() { None } else { Some(batch) }, outcome.next)))
}

/// A range of a parallel split that is cut into records as it is parsed: the splitter finds where each record
/// starts, and the parser, which reads the record anyway, where it ends. That scans every record once instead of
/// twice.
pub struct LazyRange {
    pub data: Vec<u8>,
    /// Offset of `data` in the decoded document.
    pub base: u64,
    /// The position in `data` up to which the records of the range start.
    range_end: usize,
    /// Safe position in `data`: between records.
    pub pos: usize,
    splitter: RecordSplitter,
    first: u64,
    /// Where the first record after the range starts, once the range is done.
    next: Option<Option<u64>>,
    /// Whether `data` reaches the end of the document.
    eof: bool,
    input: Arc<RangeInput>,
    max_record_size: usize,
    pool: Arc<BufferPool>,
    pub entities: Arc<EntityMap>,
}

impl Drop for LazyRange {
    fn drop(&mut self) {
        self.pool.put(std::mem::take(&mut self.data));
    }
}

impl LazyRange {
    /// Opens range `[start, end)`; `None` with the outcome when no record starts in it. `exact` says that `start` is
    /// known to be the start of a record.
    pub fn open(
        input: &Arc<RangeInput>,
        plan: &ParallelPlan,
        start: u64,
        end: u64,
        exact: bool,
        max_record_size: usize,
        pool: &Arc<BufferPool>,
    ) -> std::result::Result<std::result::Result<LazyRange, RangeOutcome>, SourceError> {
        let (base, data, first) = open_range(input, plan, start, end, exact, pool)?;
        let Some(first) = first else {
            pool.put(data);
            return Ok(Err(RangeOutcome { first: None, next: None }));
        };
        let eof = input.ends_by(base + data.len() as u64)?;
        let splitter =
            RecordSplitter::fragment(plan.tag.clone(), plan.ignore_namespaces, plan.strict_siblings).starts_only();
        Ok(Ok(LazyRange {
            data,
            base,
            range_end: (end - base) as usize,
            pos: first,
            splitter,
            first: base + first as u64,
            next: None,
            eof,
            input: input.clone(),
            max_record_size,
            pool: pool.clone(),
            entities: plan.entities.clone(),
        }))
    }

    /// Reads more of the document; false at its end.
    pub fn grow(&mut self) -> std::result::Result<bool, SourceError> {
        if self.eof {
            return Ok(false);
        }
        if !grow(&self.input, self.base, &mut self.data, self.pos, self.max_record_size)? {
            self.eof = true;
            return Ok(false);
        }
        self.eof = self.input.ends_by(self.base + self.data.len() as u64)?;
        Ok(true)
    }

    /// Where the next record of the range starts; `None` when the range is done. The caller moves `pos` past the
    /// record.
    pub fn next_start(&mut self) -> std::result::Result<Option<usize>, SourceError> {
        if self.next.is_some() {
            return Ok(None);
        }
        loop {
            match self.splitter.next_record(&self.data, &mut self.pos, self.eof) {
                Ok(Split::Record { start, .. }) => {
                    if start >= self.range_end {
                        self.next = Some(Some(self.base + start as u64));
                        return Ok(None);
                    }
                    return Ok(Some(start));
                }
                Ok(Split::End) => {
                    self.next = Some(None);
                    return Ok(None);
                }
                Ok(Split::NeedMore) => {
                    if !self.grow()? {
                        self.next = Some(None);
                        return Ok(None);
                    }
                }
                Err(e) => {
                    return Err(SourceError::Malformed { offset: self.base + e.offset as u64, message: e.message })
                }
            }
        }
    }

    /// Ends the range at its current position, as if the document ended there.
    pub fn finish(&mut self) {
        self.next.get_or_insert(None);
    }

    /// Whether the range is done: [`LazyRange::next_start`] returned `None`.
    pub fn is_done(&self) -> bool {
        self.next.is_some()
    }

    /// Where records start, as the range found it; only complete once the range is done.
    pub fn outcome(&self) -> RangeOutcome {
        RangeOutcome { first: Some(self.first), next: self.next.flatten() }
    }
}
