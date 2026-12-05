//! Vectors: reading and writing the columns of data chunks.
//!
//! A [`Vector<'a>`] is a borrowed, `Copy` handle to one column of a chunk (or one child of another vector); the
//! lifetime ties it to the chunk. Everything is layered:
//!
//! * [`VectorView`] / [`Rows`] / [`Values`] read rows whatever the vector's layout (flat, constant, dictionary),
//!   optionally through a window (`offset`) or an explicit list of source rows (`selection`), which is how the
//!   elements of a list are read without gathering them.
//! * [`FlatWriter`] and [`StringWriter`] fill the first `count` rows of an output vector in order. The validity mask is
//!   allocated lazily, only once a NULL is written ([`LazyValidity`]): a vector without one is known to hold only
//!   values, which is much cheaper for whatever reads it afterwards.
//! * [`ValidityMut`], [`Arena`] and [`Vector::data_mut`] are the primitives underneath.
//!
//! Element access is typed by [`VectorElement`]; `Vector::values`, `data_mut` and the writers check that the Rust type
//! matches the vector's physical layout ([`PhysicalType`]) before handing out memory.
use std::marker::PhantomData;
use std::os::raw::c_void;

use crate::context::Factory;
use crate::error::{call, idx, Error, Result};
use crate::logical_type::{LogicalType, LogicalTypeId, PhysicalType};
use crate::sys;
use crate::value::Value;

//===--------------------------------------------------------------------===//
// Plain element types
//===--------------------------------------------------------------------===//

/// A 128-bit signed integer in the layout of DuckDB's `hugeint_t` (8-byte aligned, unlike Rust's `i128`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Hugeint {
    pub lower: u64,
    pub upper: i64,
}

impl From<i128> for Hugeint {
    fn from(value: i128) -> Self {
        Hugeint { lower: value as u64, upper: (value >> 64) as i64 }
    }
}

impl From<Hugeint> for i128 {
    fn from(value: Hugeint) -> Self {
        ((value.upper as i128) << 64) | value.lower as i128
    }
}

impl Hugeint {
    pub(crate) fn to_sys(self) -> sys::duckdb_v2_hugeint_t {
        sys::duckdb_v2_hugeint_t { lower: self.lower, upper: self.upper }
    }
}

/// A 128-bit unsigned integer in the layout of DuckDB's `uhugeint_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct UHugeint {
    pub lower: u64,
    pub upper: u64,
}

impl From<u128> for UHugeint {
    fn from(value: u128) -> Self {
        UHugeint { lower: value as u64, upper: (value >> 64) as u64 }
    }
}

impl From<UHugeint> for u128 {
    fn from(value: UHugeint) -> Self {
        ((value.upper as u128) << 64) | value.lower as u128
    }
}

impl UHugeint {
    pub(crate) fn to_sys(self) -> sys::duckdb_v2_uhugeint_t {
        sys::duckdb_v2_uhugeint_t { lower: self.lower, upper: self.upper }
    }
}

/// An INTERVAL element (`interval_t`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Interval {
    pub months: i32,
    pub days: i32,
    pub micros: i64,
}

/// A LIST or MAP element (`list_entry_t`): where the row's elements start in the child vector, and how many.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ListEntry {
    pub offset: u64,
    pub length: u64,
}

/// The bytes of a string longer than this are stored out of line.
pub const STRING_INLINE_LENGTH: usize = 12;

/// A VARCHAR / BLOB / BIT / BIGNUM element, in the 16-byte layout of DuckDB's `string_t`:
///
/// * up to 12 bytes: a 4-byte length followed by the bytes themselves;
/// * longer: the 4-byte length, the first 4 bytes as a prefix, and an 8-byte pointer to all of them.
///
/// The pointer of a long string points into the heap (arena) of the vector the element lives in, which is why reading
/// the bytes of a copied `StringT` is `unsafe`; read through [`Values`] instead, which ties the bytes to the vector.
#[repr(C, align(8))]
#[derive(Clone, Copy, Default)]
pub struct StringT {
    length: u32,
    data: [u8; STRING_INLINE_LENGTH],
}

impl StringT {
    /// An inline string.
    ///
    /// # Panics
    /// When `bytes` is longer than [`STRING_INLINE_LENGTH`].
    pub fn inline(bytes: &[u8]) -> StringT {
        assert!(bytes.len() <= STRING_INLINE_LENGTH, "string does not fit inline");
        let mut data = [0u8; STRING_INLINE_LENGTH];
        data[..bytes.len()].copy_from_slice(bytes);
        StringT { length: bytes.len() as u32, data }
    }

    /// A string stored out of line at `ptr`.
    ///
    /// # Safety
    /// `ptr` must point to `len` bytes (more than [`STRING_INLINE_LENGTH`] of them) that outlive every read of the
    /// element, e.g. memory allocated from the arena of the vector the element is written to.
    pub unsafe fn pointer(ptr: *const u8, len: usize) -> StringT {
        debug_assert!(len > STRING_INLINE_LENGTH && len <= u32::MAX as usize);
        let mut data = [0u8; STRING_INLINE_LENGTH];
        std::ptr::copy_nonoverlapping(ptr, data.as_mut_ptr(), 4);
        data[4..].copy_from_slice(&(ptr as usize).to_ne_bytes());
        StringT { length: len as u32, data }
    }

    /// The number of bytes.
    pub fn len(&self) -> usize {
        self.length as usize
    }

    /// Whether the string is empty.
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Whether the bytes live inside the element.
    pub fn is_inline(&self) -> bool {
        self.len() <= STRING_INLINE_LENGTH
    }

    /// The first (up to) 4 bytes, zero padded.
    pub fn prefix(&self) -> [u8; 4] {
        [self.data[0], self.data[1], self.data[2], self.data[3]]
    }

    /// The bytes.
    ///
    /// # Safety
    /// For a string stored out of line, the memory it points to (the heap of the vector it was read from) must still
    /// be alive.
    pub unsafe fn as_bytes(&self) -> &[u8] {
        if self.is_inline() {
            &self.data[..self.len()]
        } else {
            let mut ptr = [0u8; std::mem::size_of::<usize>()];
            ptr.copy_from_slice(&self.data[4..]);
            std::slice::from_raw_parts(usize::from_ne_bytes(ptr) as *const u8, self.len())
        }
    }
}

impl std::fmt::Debug for StringT {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_inline() {
            // SAFETY: inline strings own their bytes.
            write!(f, "StringT({:?})", String::from_utf8_lossy(unsafe { self.as_bytes() }))
        } else {
            write!(f, "StringT(len {}, prefix {:?})", self.len(), self.prefix())
        }
    }
}

/// A Rust type that can be the element of a vector: plain data whose layout matches a [`PhysicalType`].
///
/// Implemented for `bool`, the integers up to 64 bits, `f32`, `f64`, [`Hugeint`], [`UHugeint`], [`Interval`],
/// [`ListEntry`] and [`StringT`]. (DATE and the TIME/TIMESTAMP kinds are plain `i32`/`i64`; a 128-bit integer is
/// [`Hugeint`] because its alignment is only 8 bytes. Convert with `i128::from`.)
pub trait VectorElement: Copy + Default + 'static {
    /// The layout this type reads and writes.
    const PHYSICAL: PhysicalType;
    /// What reading an element yields: the value itself, or for [`StringT`] the bytes.
    type Item<'a>;
    /// Reads the element.
    fn read(&self) -> Self::Item<'_>;
}

macro_rules! plain_elements {
    ($($ty:ty => $physical:ident,)*) => {
        $(impl VectorElement for $ty {
            const PHYSICAL: PhysicalType = PhysicalType::$physical;
            type Item<'a> = $ty;
            fn read(&self) -> $ty {
                *self
            }
        })*
    };
}

plain_elements! {
    bool => Bool,
    i8 => I8,
    i16 => I16,
    i32 => I32,
    i64 => I64,
    u8 => U8,
    u16 => U16,
    u32 => U32,
    u64 => U64,
    f32 => F32,
    f64 => F64,
    Hugeint => Hugeint,
    UHugeint => UHugeint,
    Interval => Interval,
    ListEntry => List,
}

impl VectorElement for StringT {
    const PHYSICAL: PhysicalType = PhysicalType::String;
    type Item<'a> = &'a [u8];
    fn read(&self) -> &[u8] {
        // SAFETY: `Values` only hands out elements of a live vector, whose heap holds the bytes of long strings; the
        // returned slice borrows the element, which borrows the vector.
        unsafe { self.as_bytes() }
    }
}

//===--------------------------------------------------------------------===//
// Validity
//===--------------------------------------------------------------------===//

/// Whether bit `row` of a validity mask is set.
#[inline]
fn bit_is_set(words: *const u64, row: usize) -> bool {
    // SAFETY: callers guarantee that the mask covers `row` (see `Rows`, `ValidityMut`).
    unsafe { (*words.add(row >> 6) >> (row & 63)) & 1 != 0 }
}

/// Write access to the validity mask of a FLAT vector: bit `N` of word `W` is row `W * 64 + N`, a set bit means the
/// row holds a value and a cleared bit means NULL.
///
/// A raw mask write marks only this vector's rows. A NULL STRUCT or ARRAY row must have NULL descendants too, so set
/// such rows through [`Vector::set_null`] instead of clearing the parent's bit.
pub struct ValidityMut<'a> {
    words: *mut u64,
    rows: usize,
    _marker: PhantomData<&'a mut u64>,
}

impl<'a> ValidityMut<'a> {
    /// A mask over `words`, covering `words.len() * 64` rows.
    pub fn from_slice(words: &'a mut [u64]) -> Self {
        ValidityMut { rows: words.len() * 64, words: words.as_mut_ptr(), _marker: PhantomData }
    }

    fn word_count(count: usize) -> usize {
        count.div_ceil(64)
    }

    /// Marks a row as holding a value.
    pub fn set_valid(&mut self, row: usize) {
        assert!(row < self.rows, "row {row} out of range ({} rows)", self.rows);
        // SAFETY: bounds checked above; the mask covers `rows` rows.
        unsafe { *self.words.add(row >> 6) |= 1u64 << (row & 63) };
    }

    /// Marks a row as NULL.
    pub fn set_invalid(&mut self, row: usize) {
        assert!(row < self.rows, "row {row} out of range ({} rows)", self.rows);
        // SAFETY: bounds checked above; the mask covers `rows` rows.
        unsafe { *self.words.add(row >> 6) &= !(1u64 << (row & 63)) };
    }

    /// Whether a row holds a value.
    pub fn is_valid(&self, row: usize) -> bool {
        assert!(row < self.rows, "row {row} out of range ({} rows)", self.rows);
        bit_is_set(self.words, row)
    }

    /// Marks rows `[0, count)` as holding values. Writes whole words, so the bits past `count` in the last word are
    /// set too.
    pub fn set_all_valid(&mut self, count: usize) {
        assert!(count <= self.rows, "count {count} out of range ({} rows)", self.rows);
        for i in 0..Self::word_count(count) {
            // SAFETY: `i < ceil(count / 64)`, within the mask.
            unsafe { *self.words.add(i) = !0 };
        }
    }

    /// Marks rows `[0, count)` as NULL. Writes whole words, so the bits past `count` in the last word are cleared too.
    pub fn set_all_invalid(&mut self, count: usize) {
        assert!(count <= self.rows, "count {count} out of range ({} rows)", self.rows);
        for i in 0..Self::word_count(count) {
            // SAFETY: `i < ceil(count / 64)`, within the mask.
            unsafe { *self.words.add(i) = 0 };
        }
    }
}

/// The NULLs of a vector that is being written, allocated only when the first NULL is written.
pub struct LazyValidity<'a> {
    vector: Vector<'a>,
    count: usize,
    mask_fetched: bool,
}

impl<'a> LazyValidity<'a> {
    /// Prepares the validity of the first `count` rows of `vector`, all valid. A vector that was used before may
    /// still carry the NULLs of that use, so an existing mask is reset.
    pub fn new(mut vector: Vector<'a>, count: usize) -> Result<Self> {
        if !vector.view()?.validity.is_null() {
            vector.validity_mut()?.set_all_valid(count);
        }
        Ok(LazyValidity { vector, count, mask_fetched: false })
    }

    /// Marks `row` as NULL, allocating the mask the first time.
    pub fn set_invalid(&mut self, row: usize) -> Result<()> {
        assert!(row < self.count, "row {row} out of range ({} rows)", self.count);
        let mut mask = self.vector.validity_mut()?;
        if !self.mask_fetched {
            mask.set_all_valid(self.count);
            self.mask_fetched = true;
        }
        mask.set_invalid(row);
        Ok(())
    }
}

//===--------------------------------------------------------------------===//
// Reading
//===--------------------------------------------------------------------===//

/// The rows of a vector as an iterator-friendly index space: row `i` of the view lives at source row
/// `selection[i]` (when a selection is given) or `offset + i`, which the vector's own selection (constant and
/// dictionary vectors) maps to an element index.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    validity: *const u64,
    sel: *const u32,
    count: usize,
    offset: usize,
    selection: Option<&'a [usize]>,
    _marker: PhantomData<&'a ()>,
}

impl<'a> Rows<'a> {
    /// The number of rows: the length of the selection, or what is left of the vector after `offset`.
    pub fn len(&self) -> usize {
        match self.selection {
            Some(selection) => selection.len(),
            None => self.count.saturating_sub(self.offset),
        }
    }

    /// Whether there are no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The row of the vector that row `i` of the view stands for, before the vector's own selection.
    #[inline]
    pub fn row(&self, i: usize) -> usize {
        match self.selection {
            Some(selection) => selection[i],
            None => {
                assert!(i < self.len(), "row {i} out of range ({} rows)", self.len());
                self.offset + i
            }
        }
    }

    /// Where row `i` of the view lives in the vector's own element array.
    #[inline]
    pub fn source_row(&self, i: usize) -> usize {
        let row = self.row(i);
        if self.sel.is_null() {
            row
        } else {
            assert!(row < self.count, "row {row} out of range ({} rows)", self.count);
            // SAFETY: the selection of a view covers `count` rows, bounds checked above.
            unsafe { *self.sel.add(row) as usize }
        }
    }

    /// Whether row `i` of the view holds a value.
    #[inline]
    pub fn is_valid(&self, i: usize) -> bool {
        self.validity.is_null() || bit_is_set(self.validity, self.source_row(i))
    }

    /// Whether the vector may contain NULLs at all; `false` means every row holds a value.
    pub fn can_have_null(&self) -> bool {
        !self.validity.is_null()
    }
}

/// A snapshot of how the host exposes a vector: element data, validity, selection and row count. Valid as long as the
/// vector is not flattened, reallocated or destroyed.
#[derive(Clone, Copy)]
pub struct VectorView<'a> {
    data: *const c_void,
    validity: *const u64,
    sel: *const u32,
    count: usize,
    _marker: PhantomData<&'a ()>,
}

impl<'a> VectorView<'a> {
    /// A view over raw parts (for tests and adapters).
    ///
    /// # Safety
    /// `data` must address the elements `sel` (or the identity) maps the first `count` rows to, `validity` (if not
    /// null) must cover those elements and `sel` (if not null) must hold `count` entries, all alive for `'a`.
    pub unsafe fn from_parts(data: *const c_void, validity: *const u64, sel: *const u32, count: usize) -> Self {
        VectorView { data, validity, sel, count, _marker: PhantomData }
    }

    /// The number of rows the view covers.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Whether a validity mask exists; without one every row holds a value.
    pub fn has_validity(&self) -> bool {
        !self.validity.is_null()
    }

    /// Whether every row in `[0, count)` holds a value.
    pub fn all_valid(&self) -> bool {
        if self.validity.is_null() {
            return true;
        }
        let rows = self.rows(0, None);
        if !self.sel.is_null() {
            return (0..self.count).all(|i| rows.is_valid(i));
        }
        let whole_words = self.count / 64;
        // SAFETY: the mask covers the `count` rows of a view without a selection.
        unsafe {
            for i in 0..whole_words {
                if *self.validity.add(i) != !0 {
                    return false;
                }
            }
            let tail_bits = self.count % 64;
            if tail_bits != 0 {
                let mask = (1u64 << tail_bits) - 1;
                if *self.validity.add(whole_words) & mask != mask {
                    return false;
                }
            }
        }
        true
    }

    /// The rows `[offset, count)`, or, when `selection` is given, the rows it names (which must outlive the view).
    pub fn rows(&self, offset: usize, selection: Option<&'a [usize]>) -> Rows<'a> {
        Rows { validity: self.validity, sel: self.sel, count: self.count, offset, selection, _marker: PhantomData }
    }

    /// Typed access to the rows, without checking that `T` matches the vector's type.
    ///
    /// # Safety
    /// `T` must be the element type of the vector this view was taken from.
    pub unsafe fn values_unchecked<T: VectorElement>(
        &self,
        offset: usize,
        selection: Option<&'a [usize]>,
    ) -> Values<'a, T> {
        Values { data: self.data as *const T, rows: self.rows(offset, selection), _marker: PhantomData }
    }
}

/// Typed read access to the rows of a vector, honoring its selection and validity.
#[derive(Clone, Copy)]
pub struct Values<'a, T: VectorElement> {
    data: *const T,
    rows: Rows<'a>,
    _marker: PhantomData<&'a T>,
}

impl<'a, T: VectorElement> Values<'a, T> {
    /// The number of rows.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether there are no rows.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The row mapping, for validity checks that do not need the element.
    pub fn rows(&self) -> Rows<'a> {
        self.rows
    }

    /// Whether row `i` holds a value.
    #[inline]
    pub fn is_valid(&self, i: usize) -> bool {
        self.rows.is_valid(i)
    }

    /// Whether the vector may contain NULLs at all.
    pub fn can_have_null(&self) -> bool {
        self.rows.can_have_null()
    }

    /// Where row `i` lives in the vector's own element array.
    #[inline]
    pub fn source_row(&self, i: usize) -> usize {
        self.rows.source_row(i)
    }

    /// Row `i`, `None` for NULL.
    #[inline]
    pub fn get(&self, i: usize) -> Option<T::Item<'a>> {
        let source = self.rows.source_row(i);
        if !self.rows.validity.is_null() && !bit_is_set(self.rows.validity, source) {
            return None;
        }
        // SAFETY: the view's selection maps rows to elements inside the vector's data (host contract); the element
        // type was checked against the vector when the `Values` was made.
        let element: &'a T = unsafe { &*self.data.add(source) };
        Some(element.read())
    }

    /// Row `i`, whatever the element holds when it is NULL. Cheaper than [`Values::get`] when NULLs are handled
    /// separately.
    #[inline]
    pub fn get_unchecked_validity(&self, i: usize) -> T::Item<'a> {
        let source = self.rows.source_row(i);
        // SAFETY: as for `get`.
        let element: &'a T = unsafe { &*self.data.add(source) };
        element.read()
    }

    /// Iterates over the rows, `None` for NULL.
    pub fn iter(&self) -> impl Iterator<Item = Option<T::Item<'a>>> + '_ {
        (0..self.len()).map(move |i| self.get(i))
    }
}

//===--------------------------------------------------------------------===//
// Arena
//===--------------------------------------------------------------------===//

/// The heap that holds the out-of-line bytes of the strings of a vector (borrowed from the vector; memory handed out
/// lives as long as the vector's data does).
#[derive(Clone, Copy)]
pub struct Arena<'a> {
    handle: sys::duckdb_v2_arena_handle,
    _marker: PhantomData<&'a ()>,
}

impl<'a> Arena<'a> {
    /// Allocates `len` uninitialized bytes. Allocations never overlap.
    pub fn allocate(&self, len: usize) -> Result<&'a mut [u8]> {
        if len == 0 {
            return Ok(&mut []);
        }
        let mut ptr: *mut u8 = std::ptr::null_mut();
        // SAFETY: the arena handle is borrowed from a live vector.
        call(|err| unsafe { sys::duckdb_v2_arena_allocate(self.handle, idx(len), &mut ptr, err) })?;
        if ptr.is_null() {
            return Err(Error::internal("the arena returned a null allocation"));
        }
        // SAFETY: the arena returned `len` writable bytes that nothing else references.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
    }

    /// Stores a copy of `bytes` and returns the element that refers to it: inline when it fits, else in the arena.
    pub fn add_string(&self, bytes: &[u8]) -> Result<StringT> {
        if bytes.len() <= STRING_INLINE_LENGTH {
            return Ok(StringT::inline(bytes));
        }
        if bytes.len() > u32::MAX as usize {
            return Err(Error::out_of_range(format!(
                "string length {} exceeds the maximum a string can hold",
                bytes.len()
            )));
        }
        let target = self.allocate(bytes.len())?;
        target.copy_from_slice(bytes);
        // SAFETY: the bytes were copied into arena memory that lives as long as the vector.
        Ok(unsafe { StringT::pointer(target.as_ptr(), bytes.len()) })
    }
}

//===--------------------------------------------------------------------===//
// Vector
//===--------------------------------------------------------------------===//

/// How a vector stores its rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorType {
    /// A compressed or special representation (FSST, sequence, shredded); [`Vector::flatten`] before reading.
    Other,
    /// One element per row.
    Flat,
    /// One element for every row.
    Constant,
    /// Rows index into a dictionary.
    Dictionary,
}

/// A borrowed handle to one column of a data chunk, or to one child of another vector.
///
/// The handle is `Copy` and does not own anything; the lifetime is that of the chunk. Obtaining two handles to the same
/// vector and writing through both is a logic error. Mutating operations take `&mut self`.
#[derive(Clone, Copy)]
pub struct Vector<'a> {
    handle: sys::duckdb_v2_vector_handle,
    _marker: PhantomData<&'a ()>,
}

impl<'a> Vector<'a> {
    /// Wraps a borrowed vector handle.
    pub fn from_raw(handle: sys::duckdb_v2_vector_handle) -> Self {
        Vector { handle, _marker: PhantomData }
    }

    /// The raw handle.
    pub fn raw(&self) -> sys::duckdb_v2_vector_handle {
        self.handle
    }

    /// The vector's logical type.
    pub fn logical_type(&self) -> Result<LogicalType> {
        let mut ty: sys::duckdb_v2_logical_type_handle = std::ptr::null_mut();
        // SAFETY: the vector handle is valid while its chunk is.
        call(|err| unsafe { sys::duckdb_v2_vector_get_logical_type(self.handle, &mut ty, err) })?;
        // SAFETY: the type handle is owned and was just created.
        Ok(unsafe { LogicalType::from_raw(ty) })
    }

    /// How the vector stores its rows.
    pub fn vector_type(&self) -> Result<VectorType> {
        let mut ty: sys::DUCKDB_V2_VECTOR_TYPE = 0;
        // SAFETY: the vector handle is valid while its chunk is.
        call(|err| unsafe { sys::duckdb_v2_vector_get_vector_type(self.handle, &mut ty, err) })?;
        Ok(match ty {
            sys::DUCKDB_V2_VECTOR_TYPE_FLAT => VectorType::Flat,
            sys::DUCKDB_V2_VECTOR_TYPE_CONSTANT => VectorType::Constant,
            sys::DUCKDB_V2_VECTOR_TYPE_DICTIONARY => VectorType::Dictionary,
            _ => VectorType::Other,
        })
    }

    /// The number of rows.
    pub fn size(&self) -> Result<usize> {
        let mut size: sys::idx_t = 0;
        // SAFETY: the vector handle is valid while its chunk is.
        call(|err| unsafe { sys::duckdb_v2_vector_get_size(self.handle, &mut size, err) })?;
        Ok(size as usize)
    }

    /// Declares the number of rows (and reserves room for them).
    pub fn set_size(&mut self, size: usize) -> Result<()> {
        // SAFETY: the vector handle is valid while its chunk is.
        call(|err| unsafe { sys::duckdb_v2_vector_set_size(self.handle, idx(size), err) })
    }

    /// Rewrites the vector in FLAT form. Views and pointers taken before do not survive.
    pub fn flatten(&mut self) -> Result<()> {
        // SAFETY: the vector handle is valid while its chunk is.
        call(|err| unsafe { sys::duckdb_v2_vector_flatten(self.handle, err) })
    }

    /// Flattens the vector and, recursively, its children, so that they can be read through a plain view.
    pub fn flatten_recursive(&mut self) -> Result<()> {
        self.flatten()?;
        for i in 0..self.child_count()? {
            self.child(i)?.flatten_recursive()?;
        }
        Ok(())
    }

    /// The vector as the host exposes it. Fails for a vector that is not FLAT, CONSTANT or DICTIONARY: flatten it
    /// first.
    pub fn view(&self) -> Result<VectorView<'a>> {
        let mut view = sys::duckdb_v2_vector_view {
            data: std::ptr::null(),
            validity: std::ptr::null(),
            sel: std::ptr::null(),
            count: 0,
        };
        // SAFETY: the vector handle is valid while its chunk is.
        call(|err| unsafe { sys::duckdb_v2_vector_get_view(self.handle, &mut view, err) })?;
        Ok(VectorView {
            data: view.data,
            validity: view.validity,
            sel: view.sel,
            count: view.count as usize,
            _marker: PhantomData,
        })
    }

    /// Fails unless elements of type `T` are what the vector stores.
    fn check_element<T: VectorElement>(&self) -> Result<()> {
        let ty = self.logical_type()?;
        let physical = ty.physical_type()?;
        if physical != T::PHYSICAL {
            return Err(Error::invalid_input(format!(
                "a vector of type {} stores {:?} elements, not {:?}",
                ty.to_text(),
                physical,
                T::PHYSICAL
            )));
        }
        Ok(())
    }

    /// Typed read access to all rows.
    pub fn values<T: VectorElement>(&self) -> Result<Values<'a, T>> {
        self.values_window(0, None)
    }

    /// Typed read access to the rows `[offset, size)`, or to the rows `selection` names. The selection must outlive
    /// the returned reader.
    pub fn values_window<T: VectorElement>(
        &self,
        offset: usize,
        selection: Option<&'a [usize]>,
    ) -> Result<Values<'a, T>> {
        self.check_element::<T>()?;
        let view = self.view()?;
        // SAFETY: the element type was just checked against the vector's type.
        Ok(unsafe { view.values_unchecked(offset, selection) })
    }

    /// The validity of the rows `[offset, size)` / the rows `selection` names, for vectors without elements of their
    /// own (STRUCT, ARRAY, UNION) or when only NULLs matter.
    pub fn rows(&self, offset: usize, selection: Option<&'a [usize]>) -> Result<Rows<'a>> {
        Ok(self.view()?.rows(offset, selection))
    }

    /// The elements of a FLAT or CONSTANT vector for writing (a CONSTANT vector has one). The vector must have its
    /// size set. Raw writes to VARCHAR storage must be valid UTF-8.
    pub fn data_mut<T: VectorElement>(&mut self) -> Result<&mut [T]> {
        self.check_element::<T>()?;
        let len = if self.vector_type()? == VectorType::Constant { 1 } else { self.size()? };
        let mut data: *mut c_void = std::ptr::null_mut();
        // SAFETY: the vector handle is valid while its chunk is.
        call(|err| unsafe { sys::duckdb_v2_vector_get_data_mutable(self.handle, &mut data, err) })?;
        if data.is_null() || len == 0 {
            return Ok(&mut []);
        }
        debug_assert_eq!(data as usize % std::mem::align_of::<T>(), 0);
        // SAFETY: the host returned room for `size` elements of this vector's type, which `T` matches.
        Ok(unsafe { std::slice::from_raw_parts_mut(data as *mut T, len) })
    }

    /// The validity mask of a FLAT vector for writing, allocated on first use.
    pub fn validity_mut(&mut self) -> Result<ValidityMut<'_>> {
        let rows = self.size()?;
        let mut words: *mut u64 = std::ptr::null_mut();
        // SAFETY: the vector handle is valid while its chunk is.
        call(|err| unsafe { sys::duckdb_v2_vector_flat_get_validity_mutable(self.handle, &mut words, err) })?;
        if words.is_null() {
            return Err(Error::internal("the host returned no validity mask"));
        }
        Ok(ValidityMut { words, rows, _marker: PhantomData })
    }

    /// Sets one row of a FLAT vector to NULL, children included.
    pub fn set_null(&mut self, row: usize) -> Result<()> {
        // SAFETY: the vector handle is valid while its chunk is.
        call(|err| unsafe { sys::duckdb_v2_vector_set_null(self.handle, idx(row), err) })
    }

    /// Gives the vector `count` rows, all valid, without writing any element: for nested vectors whose elements live
    /// in their children.
    pub fn reset(&mut self, count: usize) -> Result<()> {
        self.set_size(count)?;
        if self.view()?.has_validity() {
            self.validity_mut()?.set_all_valid(count);
        }
        Ok(())
    }

    /// The number of child vectors: 1 for LIST, MAP and ARRAY, one per field for STRUCT, the tag plus one per member
    /// for UNION, 0 otherwise.
    pub fn child_count(&self) -> Result<usize> {
        let mut count: sys::idx_t = 0;
        // SAFETY: the vector handle is valid while its chunk is.
        call(|err| unsafe { sys::duckdb_v2_vector_get_child_count(self.handle, &mut count, err) })?;
        Ok(count as usize)
    }

    /// A child vector: a LIST's elements, a MAP's entries (a STRUCT of keys and values), a STRUCT's field, a UNION's
    /// tag (`0`) or member (`1 + member`).
    pub fn child(&self, index: usize) -> Result<Vector<'a>> {
        let mut child: sys::duckdb_v2_vector_handle = std::ptr::null_mut();
        // SAFETY: the vector handle is valid while its chunk is.
        call(|err| unsafe { sys::duckdb_v2_vector_get_child(self.handle, idx(index), &mut child, err) })?;
        Ok(Vector::from_raw(child))
    }

    /// The heap of a string-backed vector (VARCHAR, BLOB, BIT, BIGNUM).
    pub fn arena(&mut self) -> Result<Arena<'a>> {
        let mut arena: sys::duckdb_v2_arena_handle = std::ptr::null_mut();
        // SAFETY: the vector handle is valid while its chunk is.
        call(|err| unsafe { sys::duckdb_v2_vector_get_arena(self.handle, &mut arena, err) })?;
        Ok(Arena { handle: arena, _marker: PhantomData })
    }

    /// Reads one row as an owned value (any layout; one allocation per call, so not for loops).
    pub fn value_at(&self, row: usize) -> Result<Value> {
        let mut value: sys::duckdb_v2_value_handle = std::ptr::null_mut();
        // SAFETY: the vector handle is valid while its chunk is.
        call(|err| unsafe { sys::duckdb_v2_vector_get_value(self.handle, idx(row), &mut value, err) })?;
        // SAFETY: the value is owned and was just created.
        Ok(unsafe { Value::from_raw(value) })
    }

    /// Writes one row of a FLAT vector from a value (cast to the vector's type; one call per row).
    pub fn set_value(&mut self, row: usize, value: &Value) -> Result<()> {
        // SAFETY: both handles are valid.
        call(|err| unsafe { sys::duckdb_v2_vector_set_value(self.handle, idx(row), value.raw(), err) })
    }

    /// Makes this vector point at the data of `source` (same logical type), without copying.
    pub fn reference(&mut self, source: &Vector<'_>) -> Result<()> {
        // SAFETY: both handles are valid.
        call(|err| unsafe { sys::duckdb_v2_vector_reference(self.handle, source.handle, err) })
    }

    /// Casts every row into `target` (replacing its contents); a row that does not convert is an error.
    pub fn cast(&self, factory: Factory, target: &mut Vector<'_>) -> Result<()> {
        // SAFETY: all handles are valid; the optional outputs are null.
        call(|err| unsafe {
            sys::duckdb_v2_vector_cast(
                factory.raw(),
                self.handle,
                target.handle,
                sys::DUCKDB_V2_CAST_MODE_NORMAL,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                err,
            )
        })
    }

    /// Makes the vector a CONSTANT one holding `value` for `count` rows.
    pub fn make_constant(&mut self, value: &Value, count: usize) -> Result<()> {
        // SAFETY: both handles are valid.
        call(|err| unsafe { sys::duckdb_v2_vector_make_constant(self.handle, value.raw(), idx(count), err) })
    }

    //===------------------------------------------------------------------===//
    // Writers
    //===------------------------------------------------------------------===//

    /// A writer for the first `count` rows of the vector, which gets size `count`.
    pub fn flat_writer<T: VectorElement>(&mut self, count: usize) -> Result<FlatWriter<'_, T>> {
        FlatWriter::new(self, count)
    }

    /// A writer for the first `count` strings of a VARCHAR/BLOB/BIT vector, which gets size `count`.
    pub fn string_writer(&mut self, count: usize) -> Result<StringWriter<'_>> {
        StringWriter::new(self, count)
    }
}

impl std::fmt::Debug for Vector<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Vector({:p})", self.handle)
    }
}

//===--------------------------------------------------------------------===//
// Writers
//===--------------------------------------------------------------------===//

/// Writes the first `count` rows of a vector, in order.
pub struct FlatWriter<'w, T: VectorElement> {
    data: *mut T,
    count: usize,
    row: usize,
    validity: LazyValidity<'w>,
    _marker: PhantomData<&'w mut T>,
}

impl<'w, T: VectorElement> FlatWriter<'w, T> {
    fn new<'a: 'w>(vector: &'w mut Vector<'a>, count: usize) -> Result<Self> {
        vector.check_element::<T>()?;
        vector.set_size(count)?;
        let validity = LazyValidity::new(*vector, count)?;
        let data = vector.data_mut::<T>()?;
        let ptr = if data.len() >= count {
            data.as_mut_ptr()
        } else if count == 0 {
            std::ptr::NonNull::dangling().as_ptr()
        } else {
            return Err(Error::internal("the vector has less room than the rows to write"));
        };
        Ok(FlatWriter { data: ptr, count, row: 0, validity, _marker: PhantomData })
    }

    /// Writes the next row.
    #[inline]
    pub fn write_value(&mut self, value: T) {
        assert!(self.row < self.count, "wrote past the {} rows of the vector", self.count);
        // SAFETY: `row < count` and the data holds `count` elements.
        unsafe { self.data.add(self.row).write(value) };
        self.row += 1;
    }

    /// Writes a NULL as the next row. The element holds `placeholder` (a list needs a sensible offset).
    pub fn write_null_with(&mut self, placeholder: T) -> Result<()> {
        assert!(self.row < self.count, "wrote past the {} rows of the vector", self.count);
        // SAFETY: `row < count` and the data holds `count` elements.
        unsafe { self.data.add(self.row).write(placeholder) };
        self.validity.set_invalid(self.row)?;
        self.row += 1;
        Ok(())
    }

    /// Writes a NULL as the next row.
    pub fn write_null(&mut self) -> Result<()> {
        self.write_null_with(T::default())
    }

    /// Writes the next row: the value, or NULL for `None`.
    pub fn write_option(&mut self, value: Option<T>) -> Result<()> {
        match value {
            Some(value) => {
                self.write_value(value);
                Ok(())
            }
            None => self.write_null(),
        }
    }

    /// The row the next write lands in.
    pub fn row(&self) -> usize {
        self.row
    }
}

/// Writes the strings of a vector. The bytes are copied into the vector's own heap.
pub struct StringWriter<'w> {
    values: *mut StringT,
    count: usize,
    row: usize,
    is_varchar: bool,
    validity: LazyValidity<'w>,
    arena: Arena<'w>,
    slab: *mut u8,
    slab_remaining: usize,
    _marker: PhantomData<&'w mut StringT>,
}

impl<'w> StringWriter<'w> {
    fn new<'a: 'w>(vector: &'w mut Vector<'a>, count: usize) -> Result<Self> {
        vector.check_element::<StringT>()?;
        vector.set_size(count)?;
        let validity = LazyValidity::new(*vector, count)?;
        let arena = vector.arena()?;
        let is_varchar = vector.logical_type()?.id() == LogicalTypeId::Varchar;
        let data = vector.data_mut::<StringT>()?;
        let values = if data.len() >= count {
            data.as_mut_ptr()
        } else if count == 0 {
            std::ptr::NonNull::dangling().as_ptr()
        } else {
            return Err(Error::internal("the vector has less room than the rows to write"));
        };
        Ok(StringWriter {
            values,
            count,
            row: 0,
            is_varchar,
            validity,
            arena,
            slab: std::ptr::null_mut(),
            slab_remaining: 0,
            _marker: PhantomData,
        })
    }

    /// Announces how many bytes in all the strings that do not fit inline will take up. They are then carved out of
    /// one allocation in the vector's heap, rather than costing one each.
    pub fn reserve(&mut self, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let slab = self.arena.allocate(bytes)?;
        self.slab = slab.as_mut_ptr();
        self.slab_remaining = bytes;
        Ok(())
    }

    /// Writes the next row. A VARCHAR must be valid UTF-8, which is checked (ASCII needs no check).
    pub fn write_value(&mut self, bytes: &[u8]) -> Result<()> {
        assert!(self.row < self.count, "wrote past the {} rows of the vector", self.count);
        if self.is_varchar && !bytes.is_ascii() {
            std::str::from_utf8(bytes).map_err(|e| Error::conversion(format!("invalid UTF-8 in a VARCHAR: {e}")))?;
        }
        let element = if bytes.len() > STRING_INLINE_LENGTH && bytes.len() <= self.slab_remaining {
            // SAFETY: the slab holds `slab_remaining` unused bytes from the vector's arena.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.slab, bytes.len());
                let element = StringT::pointer(self.slab, bytes.len());
                self.slab = self.slab.add(bytes.len());
                self.slab_remaining -= bytes.len();
                element
            }
        } else {
            self.arena.add_string(bytes)?
        };
        // SAFETY: `row < count` and the data holds `count` elements.
        unsafe { self.values.add(self.row).write(element) };
        self.row += 1;
        Ok(())
    }

    /// Writes the next row from a `&str`.
    pub fn write_str(&mut self, text: &str) -> Result<()> {
        self.write_value(text.as_bytes())
    }

    /// Writes a NULL as the next row.
    pub fn write_null(&mut self) -> Result<()> {
        assert!(self.row < self.count, "wrote past the {} rows of the vector", self.count);
        // SAFETY: `row < count` and the data holds `count` elements.
        unsafe { self.values.add(self.row).write(StringT::default()) };
        self.validity.set_invalid(self.row)?;
        self.row += 1;
        Ok(())
    }

    /// The row the next write lands in.
    pub fn row(&self) -> usize {
        self.row
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts() {
        assert_eq!(std::mem::size_of::<StringT>(), 16);
        assert_eq!(std::mem::align_of::<StringT>(), 8);
        assert_eq!(std::mem::size_of::<Hugeint>(), 16);
        assert_eq!(std::mem::size_of::<UHugeint>(), 16);
        assert_eq!(std::mem::size_of::<Interval>(), 16);
        assert_eq!(std::mem::size_of::<ListEntry>(), 16);
        assert_eq!(std::mem::size_of::<sys::duckdb_v2_bytes>(), 16);
        assert_eq!(std::mem::size_of::<sys::duckdb_v2_list_entry>(), 16);
        assert_eq!(std::mem::size_of::<sys::duckdb_v2_hugeint_t>(), std::mem::size_of::<Hugeint>());
        assert_eq!(std::mem::size_of::<sys::duckdb_v2_interval_t>(), std::mem::size_of::<Interval>());
    }

    #[test]
    fn string_t_inline_layout() {
        let s = StringT::inline(b"hello");
        assert!(s.is_inline());
        assert_eq!(s.len(), 5);
        // SAFETY: inline.
        assert_eq!(unsafe { s.as_bytes() }, b"hello");
        // Length first, then the bytes, as in the C layout
        let raw: [u8; 16] = unsafe { std::mem::transmute(s) };
        assert_eq!(&raw[..4], &5u32.to_ne_bytes());
        assert_eq!(&raw[4..9], b"hello");
        let twelve = StringT::inline(b"123456789012");
        assert!(twelve.is_inline());
        // SAFETY: inline.
        assert_eq!(unsafe { twelve.as_bytes() }, b"123456789012");
        assert!(StringT::inline(b"").is_empty());
    }

    #[test]
    fn string_t_pointer_layout() {
        let text = b"a string that is longer than twelve bytes";
        // SAFETY: `text` is 'static.
        let s = unsafe { StringT::pointer(text.as_ptr(), text.len()) };
        assert!(!s.is_inline());
        assert_eq!(s.len(), text.len());
        assert_eq!(&s.prefix(), b"a st");
        // SAFETY: `text` is 'static.
        assert_eq!(unsafe { s.as_bytes() }, text);
        let raw: [u8; 16] = unsafe { std::mem::transmute(s) };
        assert_eq!(&raw[..4], &(text.len() as u32).to_ne_bytes());
        assert_eq!(&raw[4..8], b"a st");
        assert_eq!(&raw[8..], &(text.as_ptr() as usize).to_ne_bytes());
    }

    #[test]
    #[should_panic]
    fn string_t_inline_rejects_long() {
        StringT::inline(b"0123456789abc");
    }

    #[test]
    fn hugeint_round_trips() {
        for v in [0i128, 1, -1, i64::MAX as i128 + 5, i64::MIN as i128 - 5, i128::MAX, i128::MIN] {
            let h = Hugeint::from(v);
            assert_eq!(i128::from(h), v);
        }
        let h = Hugeint::from(-1i128);
        assert_eq!((h.lower, h.upper), (u64::MAX, -1));
        for v in [0u128, 1, u64::MAX as u128 + 1, u128::MAX] {
            assert_eq!(u128::from(UHugeint::from(v)), v);
        }
    }

    #[test]
    fn validity_bits() {
        let mut words = [!0u64; 2];
        let mut mask = ValidityMut::from_slice(&mut words);
        assert!(mask.is_valid(0) && mask.is_valid(127));
        mask.set_invalid(0);
        mask.set_invalid(64);
        mask.set_invalid(127);
        assert!(!mask.is_valid(0) && !mask.is_valid(64) && !mask.is_valid(127));
        assert!(mask.is_valid(1) && mask.is_valid(63) && mask.is_valid(65));
        mask.set_valid(64);
        assert!(mask.is_valid(64));
        mask.set_all_invalid(70);
        assert!(!mask.is_valid(0) && !mask.is_valid(69));
        mask.set_all_valid(65);
        assert!(mask.is_valid(0) && mask.is_valid(64));
        assert_eq!(words[1] & 1, 1);
    }

    #[test]
    #[should_panic]
    fn validity_bounds() {
        let mut words = [0u64; 1];
        ValidityMut::from_slice(&mut words).set_invalid(64);
    }

    #[test]
    fn plain_values_with_window_and_selection() {
        let data = [10i64, 20, 30, 40, 50];
        // Row 2 (value 30) is NULL
        let validity = [!(1u64 << 2)];
        // SAFETY: the arrays outlive the view and cover its 5 rows.
        let view =
            unsafe { VectorView::from_parts(data.as_ptr() as *const c_void, validity.as_ptr(), std::ptr::null(), 5) };
        assert!(!view.all_valid());
        let values = unsafe { view.values_unchecked::<i64>(0, None) };
        assert_eq!(values.len(), 5);
        assert_eq!(values.get(0), Some(10));
        assert_eq!(values.get(2), None);
        assert!(values.can_have_null());
        let all: Vec<_> = values.iter().collect();
        assert_eq!(all, vec![Some(10), Some(20), None, Some(40), Some(50)]);

        let window = unsafe { view.values_unchecked::<i64>(3, None) };
        assert_eq!(window.len(), 2);
        assert_eq!(window.get(0), Some(40));
        assert_eq!(window.source_row(1), 4);

        let selection = [4usize, 2, 0];
        let selected = unsafe { view.values_unchecked::<i64>(0, Some(&selection)) };
        assert_eq!(selected.len(), 3);
        assert_eq!(selected.iter().collect::<Vec<_>>(), vec![Some(50), None, Some(10)]);
        assert!(!selected.is_valid(1));
    }

    #[test]
    fn constant_and_dictionary_selection() {
        // A constant vector: one element, every row selects element 0
        let data = [7i32];
        let sel = [0u32; 4];
        // SAFETY: the arrays outlive the view and cover its rows.
        let view = unsafe { VectorView::from_parts(data.as_ptr() as *const c_void, std::ptr::null(), sel.as_ptr(), 4) };
        assert!(view.all_valid());
        let values = unsafe { view.values_unchecked::<i32>(0, None) };
        assert_eq!((0..4).map(|i| values.get(i)).collect::<Vec<_>>(), vec![Some(7); 4]);
        assert!(!values.can_have_null());

        // A dictionary: NULL in dictionary entry 1
        let dictionary = [100i32, 0, 300];
        let validity = [0b101u64];
        let sel = [2u32, 1, 0, 2];
        let view =
            unsafe { VectorView::from_parts(dictionary.as_ptr() as *const c_void, validity.as_ptr(), sel.as_ptr(), 4) };
        let values = unsafe { view.values_unchecked::<i32>(0, None) };
        assert_eq!(values.iter().collect::<Vec<_>>(), vec![Some(300), None, Some(100), Some(300)]);
        assert!(!view.all_valid());
    }

    #[test]
    fn all_valid_masks_the_tail() {
        let data = [0u8; 70];
        // 70 rows, the last 58 bits of word 1 are garbage zeros that must not count
        let validity = [!0u64, 0b11_1111];
        // SAFETY: arrays cover the rows.
        let view =
            unsafe { VectorView::from_parts(data.as_ptr() as *const c_void, validity.as_ptr(), std::ptr::null(), 70) };
        assert!(view.all_valid());
        let validity = [!0u64, 0b01_1111];
        let view =
            unsafe { VectorView::from_parts(data.as_ptr() as *const c_void, validity.as_ptr(), std::ptr::null(), 70) };
        assert!(!view.all_valid());
    }

    #[test]
    fn string_values() {
        let long = b"this string is definitely longer than twelve bytes";
        // SAFETY: `long` is 'static.
        let strings =
            [StringT::inline(b"short"), unsafe { StringT::pointer(long.as_ptr(), long.len()) }, StringT::inline(b"")];
        // SAFETY: the array outlives the view and covers its rows.
        let view =
            unsafe { VectorView::from_parts(strings.as_ptr() as *const c_void, std::ptr::null(), std::ptr::null(), 3) };
        let values = unsafe { view.values_unchecked::<StringT>(0, None) };
        assert_eq!(values.get(0), Some(&b"short"[..]));
        assert_eq!(values.get(1), Some(&long[..]));
        assert_eq!(values.get(2), Some(&b""[..]));
    }

    #[test]
    fn rows_without_elements() {
        let validity = [0b1011u64];
        // SAFETY: the mask covers the rows.
        let view = unsafe { VectorView::from_parts(std::ptr::null(), validity.as_ptr(), std::ptr::null(), 4) };
        let rows = view.rows(1, None);
        assert_eq!(rows.len(), 3);
        assert!(rows.is_valid(0));
        assert!(!rows.is_valid(1));
        assert!(rows.is_valid(2));
    }

    #[test]
    fn element_physical_types() {
        assert_eq!(<i32 as VectorElement>::PHYSICAL, PhysicalType::I32);
        assert_eq!(<StringT as VectorElement>::PHYSICAL, PhysicalType::String);
        for physical in [
            <bool as VectorElement>::PHYSICAL,
            <Hugeint as VectorElement>::PHYSICAL,
            <ListEntry as VectorElement>::PHYSICAL,
        ] {
            assert!(physical.size() > 0);
        }
        assert_eq!(<u64 as VectorElement>::PHYSICAL.size(), std::mem::size_of::<u64>());
        assert_eq!(<Interval as VectorElement>::PHYSICAL.size(), std::mem::size_of::<Interval>());
    }
}
