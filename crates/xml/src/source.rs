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
                        return Err(SourceError::Malformed {
                            offset: self.base_offset + e.offset as u64,
                            message: e.message,
                        });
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

/// Decides whether a file can be split in parallel, from its first buffer of records: an uncompressed UTF-8 file
/// whose records all have one name, which only appears as the start of a record.
pub fn plan_parallel(
    file: &File,
    size: u64,
    path: &str,
    compression: Compression,
    encoding: Option<&str>,
    selector: &RecordSelector,
    ignore_namespaces: bool,
    mut source: RecordSource,
) -> Option<ParallelPlan> {
    let strict_siblings = *selector == RecordSelector::root_children();
    if !strict_siblings && !matches!(selector, RecordSelector::Tag(_)) {
        return None;
    }
    let mut head = vec![0u8; size.min(512) as usize];
    file.read_at(&mut head, 0).ok()?;
    if compression.resolve(path, &head) != Compression::None {
        return None;
    }
    if let Some(label) = encoding {
        if !matches!(label.to_ascii_lowercase().as_str(), "auto" | "utf-8" | "utf8" | "ascii" | "us-ascii") {
            return None;
        }
    }
    if !matches!(detect(&head), Detected::Utf8 { .. }) {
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

/// Where the records of a range start, as the range sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RangeOutcome {
    /// The first record starting in the range.
    pub first: Option<u64>,
    /// The first record starting after the range, as splitting the range found it; `None` when there is none.
    /// Only known when the range has a record.
    pub next: Option<u64>,
}

/// The records starting in `[start, end)` of a file. `exact` says that `start` is known to be the start of a
/// record; otherwise the range starts at the first `<tag` in it.
pub fn split_range(
    file: &File,
    size: u64,
    plan: &ParallelPlan,
    start: u64,
    end: u64,
    exact: bool,
    max_record_size: usize,
    pool: &Arc<BufferPool>,
    index: u64,
) -> std::result::Result<(Option<Batch>, RangeOutcome), SourceError> {
    let io = |e: Error| SourceError::Io(e.raw_message);
    // A range that does not start at a known record reads a little before it too, to see whether its first
    // candidate is inside markup that opens before the range
    let lookback = if exact { 0 } else { (start - plan.first_offset).min(1 << 16) };
    let base = start - lookback;
    let read_end = |len: u64| (base + len).min(size);
    // A little past the range, for the last record of it
    let mut data = pool.get((end - base) as usize + (1 << 16));
    let mut loaded = read_end(end - base + (1 << 16));
    data.resize((loaded - base) as usize, 0);
    file.read_at(&mut data, base).map_err(io)?;
    let skip = lookback as usize;
    let range_end = (end - base) as usize;
    let first = if exact {
        Some(0)
    } else {
        let mut from = 0;
        loop {
            match find_start_tag_outside_markup(&data[from..], &plan.tag).map(|at| from + at) {
                Some(at) if at < skip => from = at + 1,
                other => break other.filter(|&at| at < range_end),
            }
        }
    };
    let Some(first) = first else {
        pool.put(data);
        return Ok((None, RangeOutcome { first: None, next: None }));
    };
    let mut splitter = RecordSplitter::fragment(plan.tag.clone(), plan.ignore_namespaces, plan.strict_siblings);
    let mut records = Vec::new();
    let mut pos = first;
    let next = loop {
        let eof = loaded == size;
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
                if data.len() - pos.min(data.len()) > max_record_size {
                    return Err(SourceError::Malformed {
                        offset: base + pos as u64,
                        message: format!("a record is larger than maximum_record_size ({max_record_size} bytes)"),
                    });
                }
                let grow = (data.len() as u64).max(1 << 20);
                let new_loaded = read_end(loaded - base + grow);
                let old_len = data.len();
                data.resize((new_loaded - base) as usize, 0);
                file.read_at(&mut data[old_len..], loaded).map_err(io)?;
                loaded = new_loaded;
            }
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
pub fn repair_range(
    file: &File,
    size: u64,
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
    let (batch, outcome) = split_range(file, size, plan, mismatch.expected, end, true, max_record_size, pool, index)?;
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
    /// Offset of `data` in the file.
    pub base: u64,
    /// The position in `data` up to which the records of the range start.
    range_end: usize,
    /// Safe position in `data`: between records.
    pub pos: usize,
    splitter: RecordSplitter,
    first: u64,
    /// Where the first record after the range starts, once the range is done.
    next: Option<Option<u64>>,
    file: Arc<File>,
    size: u64,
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
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        file: &Arc<File>,
        size: u64,
        plan: &ParallelPlan,
        start: u64,
        end: u64,
        exact: bool,
        max_record_size: usize,
        pool: &Arc<BufferPool>,
    ) -> std::result::Result<std::result::Result<LazyRange, RangeOutcome>, SourceError> {
        let io = |e: Error| SourceError::Io(e.raw_message);
        let lookback = if exact { 0 } else { (start - plan.first_offset).min(1 << 16) };
        let base = start - lookback;
        let loaded = (end + (1 << 16)).min(size);
        let mut data = pool.get((loaded - base) as usize);
        data.resize((loaded - base) as usize, 0);
        file.read_at(&mut data, base).map_err(io)?;
        let skip = lookback as usize;
        let range_end = (end - base) as usize;
        let first = if exact {
            Some(0)
        } else {
            let mut from = 0;
            loop {
                match find_start_tag_outside_markup(&data[from..], &plan.tag).map(|at| from + at) {
                    Some(at) if at < skip => from = at + 1,
                    other => break other.filter(|&at| at < range_end),
                }
            }
        };
        let Some(first) = first else {
            pool.put(data);
            return Ok(Err(RangeOutcome { first: None, next: None }));
        };
        let splitter =
            RecordSplitter::fragment(plan.tag.clone(), plan.ignore_namespaces, plan.strict_siblings).starts_only();
        Ok(Ok(LazyRange {
            data,
            base,
            range_end,
            pos: first,
            splitter,
            first: base + first as u64,
            next: None,
            file: file.clone(),
            size,
            max_record_size,
            pool: pool.clone(),
            entities: plan.entities.clone(),
        }))
    }

    fn at_eof(&self) -> bool {
        self.base + self.data.len() as u64 >= self.size
    }

    /// Reads more of the file; false at its end.
    pub fn grow(&mut self) -> std::result::Result<bool, SourceError> {
        if self.at_eof() {
            return Ok(false);
        }
        if self.data.len() - self.pos.min(self.data.len()) > self.max_record_size {
            return Err(SourceError::Malformed {
                offset: self.base + self.pos as u64,
                message: format!("a record is larger than maximum_record_size ({} bytes)", self.max_record_size),
            });
        }
        let loaded = self.base + self.data.len() as u64;
        let grow = (self.data.len() as u64).max(1 << 20).min(self.size - loaded);
        let old_len = self.data.len();
        self.data.resize(old_len + grow as usize, 0);
        self.file.read_at(&mut self.data[old_len..], loaded).map_err(|e| SourceError::Io(e.raw_message))?;
        Ok(true)
    }

    /// Where the next record of the range starts; `None` when the range is done. The caller moves `pos` past the
    /// record.
    pub fn next_start(&mut self) -> std::result::Result<Option<usize>, SourceError> {
        if self.next.is_some() {
            return Ok(None);
        }
        loop {
            let eof = self.at_eof();
            match self.splitter.next_record(&self.data, &mut self.pos, eof) {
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

    /// Whether the range is done: [`LazyRange::next_start`] returned `None`.
    pub fn is_done(&self) -> bool {
        self.next.is_some()
    }

    /// Where records start, as the range found it; only complete once the range is done.
    pub fn outcome(&self) -> RangeOutcome {
        RangeOutcome { first: Some(self.first), next: self.next.flatten() }
    }
}
