//! Parallel decoding of bzip2 files made of many streams, as pbzip2 and lbzip2 write them (and Wikipedia's
//! "multistream" dumps are): every stream starts at a byte-aligned `BZh?1AY&SY`, so the file is cut there and the
//! streams decoded by a pool of threads, then read back in order. A file of one stream is decoded by one thread.
use std::io::{self, Read};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread;

use bzip2::{Decompress, Status};
use memchr::memmem;

/// Raw bytes read at a time.
const READ_SIZE: usize = 4 << 20;
/// A piece this large without another stream starting is decoded as it is read, by the reading thread.
const MAX_PIECE: usize = 4 << 20;

/// The magic of a stream: `BZh`, the block size digit, and the magic of its first block.
fn is_stream_start(data: &[u8], at: usize) -> bool {
    data.len() >= at + 10
        && &data[at..at + 3] == b"BZh"
        && (b'1'..=b'9').contains(&data[at + 3])
        && &data[at + 4..at + 10] == b"1AY&SY"
}

/// A piece of the file that should be one stream, and what decoding it gave.
struct Decoded {
    raw: Arc<Vec<u8>>,
    /// The decoded stream; `None` when the piece is not exactly one stream.
    output: Option<io::Result<Vec<u8>>>,
    /// The rest of the file after `raw`, for a stream too large to decode as a piece.
    tail: Option<Receiver<io::Result<Vec<u8>>>>,
}

/// The raw bytes the cutting thread sends.
struct ChannelReader {
    chunks: Receiver<io::Result<Vec<u8>>>,
    chunk: Vec<u8>,
    position: usize,
}

impl Read for ChannelReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        while self.position >= self.chunk.len() {
            match self.chunks.recv() {
                Ok(chunk) => {
                    self.chunk = chunk?;
                    self.position = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let n = buf.len().min(self.chunk.len() - self.position);
        buf[..n].copy_from_slice(&self.chunk[self.position..self.position + n]);
        self.position += n;
        Ok(n)
    }
}

/// Decodes `raw` as exactly one stream.
fn decode_stream(raw: &[u8]) -> Option<io::Result<Vec<u8>>> {
    let mut decoder = Decompress::new(false);
    let mut output = Vec::with_capacity(raw.len() * 8);
    loop {
        if output.len() == output.capacity() {
            output.reserve(output.capacity().max(1 << 20));
        }
        let consumed = decoder.total_in() as usize;
        let produced = decoder.total_out();
        match decoder.decompress_vec(&raw[consumed..], &mut output) {
            Ok(Status::StreamEnd) => {
                // A piece holding more than one stream, or garbage after it, is decoded the slow way
                return (decoder.total_in() as usize == raw.len()).then_some(Ok(output));
            }
            Ok(_) => {
                if decoder.total_in() as usize == raw.len() && decoder.total_out() == produced {
                    // Cut off: the next start was not a real one
                    return None;
                }
            }
            Err(e) => return Some(Err(io::Error::new(io::ErrorKind::InvalidData, e.to_string()))),
        }
    }
}

/// Decodes any number of concatenated streams, sequentially.
fn decode_all(raw: &[u8]) -> io::Result<Vec<u8>> {
    let mut output = Vec::new();
    bzip2::read::MultiBzDecoder::new(raw).read_to_end(&mut output)?;
    Ok(output)
}

/// Reads the decoded bytes of a bzip2 file, decoding its streams in parallel.
pub struct ParallelBz2Reader {
    results: Receiver<Receiver<Decoded>>,
    /// The next piece, when the one before was cut off.
    pending: Option<Decoded>,
    output: Vec<u8>,
    position: usize,
    done: bool,
    /// Decodes the rest of the file, once it is read as one stream.
    tail: Option<Box<dyn Read + Send>>,
}

/// The CPUs of the process, as its main thread may run on. A DuckDB worker that opens a file may be pinned to one CPU,
/// which the threads it spawns would inherit, and which `available_parallelism` would count.
#[cfg(target_os = "linux")]
fn process_cpus() -> Option<libc::cpu_set_t> {
    // SAFETY: a zeroed cpu_set_t is a valid empty set, which sched_getaffinity fills in
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        let ok = libc::sched_getaffinity(libc::getpid(), std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0;
        ok.then_some(set)
    }
}

/// How many decoding threads the process's CPUs support, at most `limit`.
pub fn decoding_threads(limit: usize) -> usize {
    #[cfg(target_os = "linux")]
    if let Some(set) = process_cpus() {
        // SAFETY: `set` is a valid cpu_set_t
        let count = unsafe { libc::CPU_COUNT(&set) } as usize;
        return count.clamp(1, limit);
    }
    thread::available_parallelism().map_or(1, |n| n.get()).min(limit)
}

/// Spawns a thread that may run on any CPU of the process, not only on those of the spawning thread.
fn spawn_unpinned<F: FnOnce() + Send + 'static>(f: F) {
    #[cfg(target_os = "linux")]
    let cpus = process_cpus();
    thread::spawn(move || {
        #[cfg(target_os = "linux")]
        if let Some(set) = cpus {
            // SAFETY: sets the affinity of the calling thread to a valid cpu_set_t; failing leaves it as it was
            unsafe {
                libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
            }
        }
        f()
    });
}

impl ParallelBz2Reader {
    pub fn new<R: Read + Send + 'static>(raw: R, threads: usize) -> Self {
        let threads = threads.max(1);
        let (result_sender, results) = sync_channel::<Receiver<Decoded>>(threads + 2);
        spawn_unpinned(move || cut_streams(raw, threads, result_sender));
        ParallelBz2Reader { results, pending: None, output: Vec::new(), position: 0, done: false, tail: None }
    }

    fn next_piece(&mut self) -> Option<Decoded> {
        if let Some(piece) = self.pending.take() {
            return Some(piece);
        }
        self.results.recv().ok().and_then(|receiver| receiver.recv().ok())
    }

    /// Decodes the next piece into `output`; false at the end.
    fn advance(&mut self) -> io::Result<bool> {
        let Some(piece) = self.next_piece() else {
            self.done = true;
            return Ok(false);
        };
        let output = match piece.output {
            Some(output) => output?,
            None => {
                // Not exactly one stream: decode it with the pieces after it, until they end with a stream
                let mut raw = piece.raw.to_vec();
                let mut tail = piece.tail;
                loop {
                    if let Some(chunks) = tail.take() {
                        let rest = ChannelReader { chunks, chunk: Vec::new(), position: 0 };
                        let reader = io::Cursor::new(raw).chain(rest);
                        self.tail = Some(Box::new(bzip2::read::MultiBzDecoder::new(reader)));
                        return Ok(true);
                    }
                    match decode_all(&raw) {
                        Ok(output) => break output,
                        Err(_) => match self.next_piece() {
                            Some(next) => {
                                raw.extend_from_slice(&next.raw);
                                tail = next.tail;
                            }
                            None => break decode_all(&raw)?,
                        },
                    }
                }
            }
        };
        self.output = output;
        self.position = 0;
        Ok(true)
    }
}

impl Read for ParallelBz2Reader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.position >= self.output.len() {
            if let Some(tail) = self.tail.as_mut() {
                return tail.read(buf);
            }
        }
        while self.position >= self.output.len() {
            if self.tail.is_some() {
                return self.read(buf);
            }
            if self.done || !self.advance()? {
                return Ok(0);
            }
        }
        let n = buf.len().min(self.output.len() - self.position);
        buf[..n].copy_from_slice(&self.output[self.position..self.position + n]);
        self.position += n;
        Ok(n)
    }
}

fn spawn_decoders(threads: usize) -> SyncSender<(Arc<Vec<u8>>, SyncSender<Decoded>)> {
    let (job_sender, jobs) = sync_channel::<(Arc<Vec<u8>>, SyncSender<Decoded>)>(threads * 2);
    let jobs = Arc::new(Mutex::new(jobs));
    for _ in 0..threads {
        let jobs = jobs.clone();
        spawn_unpinned(move || loop {
            let job = jobs.lock().unwrap_or_else(|e| e.into_inner()).recv();
            let Ok((raw, sender)) = job else { return };
            let output = decode_stream(&raw);
            let _ = sender.send(Decoded { raw, output, tail: None });
        });
    }
    job_sender
}

/// Reads the raw file and hands its streams to the decoders, in order.
fn cut_streams<R: Read>(mut raw: R, threads: usize, results: SyncSender<Receiver<Decoded>>) {
    // The decoders start with the first piece: a file of one stream never needs them
    let mut jobs: Option<SyncSender<(Arc<Vec<u8>>, SyncSender<Decoded>)>> = None;
    let mut send = |piece: Vec<u8>| -> bool {
        let jobs = jobs.get_or_insert_with(|| spawn_decoders(threads));
        let (sender, receiver) = sync_channel(1);
        results.send(receiver).is_ok() && jobs.send((Arc::new(piece), sender)).is_ok()
    };
    let fail = |error: io::Error| {
        let (sender, receiver) = sync_channel(1);
        let _ = sender.send(Decoded { raw: Arc::new(Vec::new()), output: Some(Err(error)), tail: None });
        let _ = results.send(receiver);
    };
    let finder = memmem::Finder::new(b"1AY&SY");
    let mut buffer: Vec<u8> = Vec::new();
    // How far `buffer`, which starts with the stream being gathered, was searched for the next
    let mut searched = 0;
    let mut eof = false;
    // Whether a stream was handed out as a piece; until then, the file may be a single stream
    let mut sent_any = false;
    let mut read_size = 64 << 10;
    loop {
        if !eof {
            let old = buffer.len();
            buffer.resize(old + read_size, 0);
            read_size = (read_size * 2).min(READ_SIZE);
            let mut filled = old;
            while filled < buffer.len() {
                match raw.read(&mut buffer[filled..]) {
                    Ok(0) => {
                        eof = true;
                        break;
                    }
                    Ok(n) => filled += n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => return fail(e),
                }
            }
            buffer.truncate(filled);
        }
        // Cut at every stream start after the first one
        let mut start = 0;
        let mut pos = searched;
        while let Some(found) = finder.find(&buffer[pos..]) {
            let magic = pos + found;
            pos = magic + 1;
            let Some(at) = magic.checked_sub(4) else { continue };
            if at > start && is_stream_start(&buffer, at) {
                if !send(buffer[start..at].to_vec()) {
                    return;
                }
                sent_any = true;
                start = at;
            }
        }
        if eof && sent_any {
            if start < buffer.len() {
                send(buffer[start..].to_vec());
            }
            return;
        }
        if eof || buffer.len() - start > MAX_PIECE {
            // One large stream, or a file of one stream: send the rest of the file as it is read, for the reader to
            // decode as it goes
            let (chunks, rest) = sync_channel(4);
            let (sender, receiver) = sync_channel(1);
            let piece = Decoded { raw: Arc::new(Vec::new()), output: None, tail: Some(rest) };
            if sender.send(piece).is_err() || results.send(receiver).is_err() {
                return;
            }
            if chunks.send(Ok(buffer.split_off(start))).is_err() {
                return;
            }
            loop {
                let mut chunk = vec![0u8; READ_SIZE];
                let n = match raw.read(&mut chunk) {
                    Ok(0) => return,
                    Ok(n) => n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        let _ = chunks.send(Err(e));
                        return;
                    }
                };
                chunk.truncate(n);
                if chunks.send(Ok(chunk)).is_err() {
                    return;
                }
            }
        }
        buffer.drain(..start);
        // A magic may straddle the end of what was read
        searched = buffer.len().saturating_sub(5);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bzip2::write::BzEncoder;
    use bzip2::Compression;
    use std::io::Write;

    fn compress(data: &[u8]) -> Vec<u8> {
        let mut encoder = BzEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(data).unwrap();
        encoder.finish().unwrap()
    }

    #[test]
    fn multistream() {
        let parts: Vec<Vec<u8>> = (0..50).map(|i| format!("<r>{i}</r>").repeat(1000 + i * 37).into_bytes()).collect();
        let mut file = Vec::new();
        for part in &parts {
            file.extend_from_slice(&compress(part));
        }
        let mut out = Vec::new();
        ParallelBz2Reader::new(io::Cursor::new(file.clone()), 4).read_to_end(&mut out).unwrap();
        assert_eq!(out, parts.concat());
        // One stream, and a false start inside a stream's data
        let mut out = Vec::new();
        ParallelBz2Reader::new(io::Cursor::new(compress(&parts[3])), 4).read_to_end(&mut out).unwrap();
        assert_eq!(out, parts[3]);
        let fake = b"BZh91AY&SY not a stream".repeat(3);
        let mut out = Vec::new();
        ParallelBz2Reader::new(io::Cursor::new(compress(&fake)), 2).read_to_end(&mut out).unwrap();
        assert_eq!(out, fake);
        // A stream larger than a piece is decoded as it is read
        let large: Vec<u8> = (0..2_000_000u32).flat_map(|i| (i.wrapping_mul(2654435761) >> 7).to_le_bytes()).collect();
        let mut big = compress(&parts[0]);
        big.extend_from_slice(&compress(&large));
        assert!(big.len() > MAX_PIECE);
        big.extend_from_slice(&compress(&parts[1]));
        let mut out = Vec::new();
        ParallelBz2Reader::new(io::Cursor::new(big), 4).read_to_end(&mut out).unwrap();
        assert_eq!(out.len(), parts[0].len() + large.len() + parts[1].len());
        assert!(out == [parts[0].clone(), large, parts[1].clone()].concat());
        // Truncated data is an error
        let mut out = Vec::new();
        assert!(ParallelBz2Reader::new(io::Cursor::new(file[..file.len() - 20].to_vec()), 3)
            .read_to_end(&mut out)
            .is_err());
    }

    /// Threads spawned from a thread pinned to one CPU, as DuckDB's workers may be, still use all of the process's
    #[cfg(target_os = "linux")]
    #[test]
    fn unpinned_threads() {
        let all = decoding_threads(usize::MAX);
        let own_cpus = || unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            assert_eq!(libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set), 0);
            set
        };
        thread::spawn(move || {
            let mut pinned = own_cpus();
            let first = (0..libc::CPU_SETSIZE as usize).find(|&cpu| unsafe { libc::CPU_ISSET(cpu, &pinned) }).unwrap();
            unsafe {
                libc::CPU_ZERO(&mut pinned);
                libc::CPU_SET(first, &mut pinned);
                assert_eq!(libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &pinned), 0);
            }
            assert_eq!(decoding_threads(usize::MAX), all);
            let (sender, receiver) = sync_channel(1);
            spawn_unpinned(move || {
                let _ = sender.send(unsafe { libc::CPU_COUNT(&own_cpus()) } as usize);
            });
            assert_eq!(receiver.recv().unwrap(), all);
        })
        .join()
        .unwrap();
    }
}
