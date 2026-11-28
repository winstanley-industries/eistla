//! Zero-`Drop` 16-byte arena-allocated canonical TLA+ values ([`AVal`]),
//! chunked [`Bump`] / [`FrozenArena`] allocators, flat O(1) record field
//! [`ShapeTable`], and word-oriented commutative 128-bit fingerprinting.

use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::{Arc, RwLock};

use crate::eval::{EvalError, EvalErrorKind, EvalResult};
use crate::intern::{AtomId, InternTable, Span, StrId};
use crate::value::{BuiltinSet, LazySet, Perm, Value};

pub use crate::value::ExceptPathKey;

// ---------------------------------------------------------------------------
// 1. Chunked Bump & FrozenArena Allocators
// ---------------------------------------------------------------------------

const DEFAULT_FIRST_CHUNK_WORDS: usize = 8 * 1024; // 64 KiB
const MAX_CHUNK_WORDS: usize = 1024 * 1024; // 8 MiB
const MAX_ENUM_SET_CARD: usize = 1_000_000;
const MAX_ENUM_SET_CARD_U128: u128 = 1_000_000;

#[derive(Clone, Copy)]
struct RawChunk {
    ptr: NonNull<u64>,
    words: usize,
}

fn alloc_raw_chunk(words: usize) -> RawChunk {
    let words = words.max(1);
    let layout = std::alloc::Layout::array::<u64>(words).expect("chunk layout overflow");
    // SAFETY: `words >= 1` so `layout.size() > 0`; global allocator returns 8-byte aligned zeroed memory or null.
    #[allow(clippy::cast_ptr_alignment)]
    let raw = unsafe { std::alloc::alloc_zeroed(layout).cast::<u64>() };
    let Some(ptr) = NonNull::new(raw) else {
        std::alloc::handle_alloc_error(layout);
    };
    RawChunk { ptr, words }
}

unsafe fn free_raw_chunk(chunk: RawChunk) {
    if chunk.words == 0 {
        return;
    }
    let layout = std::alloc::Layout::array::<u64>(chunk.words).expect("valid chunk layout");
    // SAFETY: `chunk` was allocated with `Layout::array::<u64>(chunk.words)` in `alloc_raw_chunk`.
    unsafe {
        std::alloc::dealloc(chunk.ptr.as_ptr().cast::<u8>(), layout);
    }
}

/// Thread-local chunked 8-byte-aligned bump allocator for [`AVal`] slices.
///
/// Retaining chunks across [`Bump::reset`] / [`Bump::into_frozen`] /
/// [`Bump::from_frozen`] eliminates `malloc`/`free` traffic across BFS levels.
pub struct Bump {
    ptr: Cell<*mut u64>,
    pos: Cell<usize>,
    cap: Cell<usize>,
    cur_idx: Cell<usize>,
    chunks: RefCell<Vec<RawChunk>>,
    next_chunk_words: Cell<usize>,
    immortal: bool,
}

impl Default for Bump {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Bump {
    fn drop(&mut self) {
        for chunk in self.chunks.get_mut().drain(..) {
            // SAFETY: Each chunk is uniquely owned until `Drop` / `into_frozen`.
            unsafe { free_raw_chunk(chunk) };
        }
    }
}

impl Bump {
    /// Creates a resettable bump allocator (64 KiB initial chunk, doubling up to 8 MiB).
    #[must_use]
    pub fn new() -> Self {
        Self::with_first_chunk_words(DEFAULT_FIRST_CHUNK_WORDS, false)
    }

    /// Creates a long-lived immortal bump allocator (for constants). Values whose entire
    /// transitive subtree lives in immortal arenas carry [`FLAG_IMMORTAL`] so
    /// [`AVal::clone_in_borrowing_immortal`] into non-immortal arenas can borrow them without copying.
    #[must_use]
    pub fn new_immortal() -> Self {
        Self::with_first_chunk_words(DEFAULT_FIRST_CHUNK_WORDS, true)
    }

    /// Creates a bump allocator with at least `initial_bytes` in its first chunk.
    #[must_use]
    pub fn with_capacity_bytes(initial_bytes: usize) -> Self {
        let words = initial_bytes.div_ceil(8).max(1024);
        Self::with_first_chunk_words(words, false)
    }

    fn with_first_chunk_words(words: usize, immortal: bool) -> Self {
        let words = words.max(256);
        let first = alloc_raw_chunk(words);
        Self {
            ptr: Cell::new(first.ptr.as_ptr()),
            pos: Cell::new(0),
            cap: Cell::new(first.words),
            cur_idx: Cell::new(0),
            chunks: RefCell::new(vec![first]),
            next_chunk_words: Cell::new((words.saturating_mul(2)).min(MAX_CHUNK_WORDS)),
            immortal,
        }
    }

    /// Returns `true` if allocations in this arena live for the entire BFS run.
    #[inline]
    #[must_use]
    pub const fn is_immortal(&self) -> bool {
        self.immortal
    }

    /// Allocates `words` initialized `u64` words with 8-byte alignment.
    #[inline]
    fn alloc_words(&self, words: usize) -> *mut u64 {
        if words == 0 {
            return NonNull::<u64>::dangling().as_ptr();
        }
        let pos = self.pos.get();
        let cap = self.cap.get();
        if words <= cap.saturating_sub(pos) {
            self.pos.set(pos + words);
            // SAFETY: `ptr` points to a chunk of `cap` `u64`s owned by `self.chunks`,
            // valid until `&mut self` (`reset` / `drop` / `into_frozen`), and `pos + words <= cap`.
            return unsafe { self.ptr.get().add(pos) };
        }
        self.alloc_words_slow(words)
    }

    #[cold]
    fn alloc_words_slow(&self, words: usize) -> *mut u64 {
        let mut chunks = self.chunks.borrow_mut();
        let mut idx = self.cur_idx.get() + 1;
        while idx < chunks.len() {
            if chunks[idx].words >= words {
                let p = chunks[idx].ptr.as_ptr();
                let c = chunks[idx].words;
                self.cur_idx.set(idx);
                self.ptr.set(p);
                self.cap.set(c);
                self.pos.set(words);
                return p;
            }
            idx += 1;
        }
        let target_words = self.next_chunk_words.get().max(words);
        let fresh = alloc_raw_chunk(target_words);
        let p = fresh.ptr.as_ptr();
        let c = fresh.words;
        chunks.push(fresh);
        let new_idx = chunks.len() - 1;
        self.cur_idx.set(new_idx);
        self.ptr.set(p);
        self.cap.set(c);
        self.pos.set(words);
        self.next_chunk_words
            .set((target_words.saturating_mul(2)).min(MAX_CHUNK_WORDS));
        p
    }

    /// Allocates a single `Copy` item inside this arena.
    #[inline]
    pub fn alloc_one<T: Copy>(&self, val: T) -> &T {
        const {
            assert!(
                align_of::<T>() <= 8,
                "Bump only guarantees 8-byte alignment"
            );
        }
        let words = size_of::<T>().div_ceil(8).max(1);
        let p = self.alloc_words(words).cast::<T>();
        // SAFETY: `p` is 8-byte aligned (>= align_of::<T>()) with space for `size_of::<T>()`
        // bytes exclusively reserved from `self`, and remains immutable after initialization.
        unsafe {
            p.write(val);
            &*p
        }
    }

    /// Allocates a single [`Cell<T>`](std::cell::Cell) initialized to `val` inside this arena.
    #[inline]
    pub fn alloc_cell<T: Copy>(&self, val: T) -> &std::cell::Cell<T> {
        const {
            assert!(
                align_of::<std::cell::Cell<T>>() <= 8,
                "Bump only guarantees 8-byte alignment"
            );
        }
        let words = size_of::<std::cell::Cell<T>>().div_ceil(8).max(1);
        let p = self.alloc_words(words).cast::<std::cell::Cell<T>>();
        // SAFETY: `p` is 8-byte aligned (>= align_of::<Cell<T>>()) with exclusive
        // arena storage for `Cell<T>`, and `T: Copy` requires no drop.
        unsafe {
            p.write(std::cell::Cell::new(val));
            &*p
        }
    }

    /// Allocates and copies a slice of `Copy` items into this arena.
    #[inline]
    pub fn alloc_slice_copy<T: Copy>(&self, items: &[T]) -> &[T] {
        const {
            assert!(
                align_of::<T>() <= 8,
                "Bump only guarantees 8-byte alignment"
            );
        }
        if items.is_empty() {
            return &[];
        }
        let bytes = size_of_val(items);
        let words = bytes.div_ceil(8);
        let p = self.alloc_words(words).cast::<T>();
        // SAFETY: `items.len() * size_of::<T>() <= words * 8`; `p` is non-overlapping,
        // 8-byte aligned, and valid for `&self`'s lifetime.
        unsafe {
            std::ptr::copy_nonoverlapping(items.as_ptr(), p, items.len());
            std::slice::from_raw_parts(p, items.len())
        }
    }

    /// Allocates a mutable slice initialized as copies of `items` so the caller
    /// can sort/dedup in place without heap allocation, then re-borrow `&[T]`.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub fn alloc_mut_slice_copy<T: Copy>(&self, items: &[T]) -> &mut [T] {
        const {
            assert!(
                align_of::<T>() <= 8,
                "Bump only guarantees 8-byte alignment"
            );
        }
        if items.is_empty() {
            return &mut [];
        }
        let bytes = size_of_val(items);
        let words = bytes.div_ceil(8);
        let p = self.alloc_words(words).cast::<T>();
        // SAFETY: Exclusively owned arena region of `words * 8` bytes, non-aliasing.
        unsafe {
            std::ptr::copy_nonoverlapping(items.as_ptr(), p, items.len());
            std::slice::from_raw_parts_mut(p, items.len())
        }
    }

    /// Allocates a mutable slice of `len` elements initialized to `fill`.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub fn alloc_mut_slice_fill<T: Copy>(&self, len: usize, fill: T) -> &mut [T] {
        const {
            assert!(
                align_of::<T>() <= 8,
                "Bump only guarantees 8-byte alignment"
            );
        }
        if len == 0 {
            return &mut [];
        }
        let bytes = size_of::<T>().saturating_mul(len);
        let words = bytes.div_ceil(8);
        let p = self.alloc_words(words).cast::<T>();
        // SAFETY: Exclusively owned arena region; every element up to `len` is written
        // before creating `&mut [T]`.
        unsafe {
            for i in 0..len {
                p.add(i).write(fill);
            }
            std::slice::from_raw_parts_mut(p, len)
        }
    }

    /// Allocates exactly `len` elements produced by `iter` into this arena.
    ///
    /// # Panics
    ///
    /// Panics if `iter` yields a different number of elements than `len`.
    #[inline]
    pub fn alloc_from_iter_len<T: Copy>(
        &self,
        len: usize,
        iter: impl IntoIterator<Item = T>,
    ) -> &[T] {
        const {
            assert!(
                align_of::<T>() <= 8,
                "Bump only guarantees 8-byte alignment"
            );
        }
        if len == 0 {
            return &[];
        }
        let bytes = size_of::<T>().saturating_mul(len);
        let words = bytes.div_ceil(8);
        let p = self.alloc_words(words).cast::<T>();
        let mut written = 0usize;
        for item in iter {
            assert!(
                written < len,
                "alloc_from_iter_len iterator yielded more elements than declared"
            );
            // SAFETY: `written < len`, `p` has room for `len` `T`s.
            unsafe { p.add(written).write(item) };
            written += 1;
        }
        assert_eq!(
            written, len,
            "alloc_from_iter_len iterator yielded fewer elements than declared"
        );
        // SAFETY: All `written` slots were initialized via `ptr::write`.
        unsafe { std::slice::from_raw_parts(p, written) }
    }

    /// Resets the write cursor to the first chunk without freeing chunk memory.
    ///
    /// # Panics
    ///
    /// Panics if called on an immortal arena (`Bump::new_immortal`).
    pub fn reset(&mut self) {
        assert!(!self.immortal, "Cannot reset an immortal Bump arena");
        let chunks = self.chunks.get_mut();
        if let Some(first) = chunks.first() {
            self.ptr.set(first.ptr.as_ptr());
            self.cap.set(first.words);
            self.pos.set(0);
            self.cur_idx.set(0);
        }
    }

    /// Converts this mutable arena into a `Send + Sync` immutable [`FrozenArena`].
    #[must_use]
    pub fn into_frozen(mut self) -> FrozenArena {
        FrozenArena {
            chunks: std::mem::take(self.chunks.get_mut()),
            immortal: self.immortal,
        }
    }

    /// Reclaims a [`FrozenArena`]'s backing chunks for reuse (resetting write cursors).
    ///
    /// # Panics
    ///
    /// Panics if called on an immortal arena (`Bump::new_immortal`).
    #[must_use]
    pub fn from_frozen(mut frozen: FrozenArena) -> Self {
        assert!(!frozen.immortal, "Cannot reclaim an immortal FrozenArena");
        let chunks = std::mem::take(&mut frozen.chunks);
        let (ptr, cap) = if let Some(first) = chunks.first() {
            (first.ptr.as_ptr(), first.words)
        } else {
            (NonNull::<u64>::dangling().as_ptr(), 0)
        };
        let next = chunks
            .last()
            .map_or(DEFAULT_FIRST_CHUNK_WORDS, |c| c.words)
            .saturating_mul(2)
            .min(MAX_CHUNK_WORDS);
        Self {
            ptr: Cell::new(ptr),
            pos: Cell::new(0),
            cap: Cell::new(cap),
            cur_idx: Cell::new(0),
            chunks: RefCell::new(chunks),
            next_chunk_words: Cell::new(next),
            immortal: frozen.immortal,
        }
    }

    /// Returns total bytes currently reserved by chunks in this allocator.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.chunks
            .borrow()
            .iter()
            .map(|c| c.words.saturating_mul(8))
            .sum()
    }

    /// Returns bytes actively consumed since creation or the most recent [`Bump::reset`].
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        let chunks = self.chunks.borrow();
        let cur = self.cur_idx.get();
        let prev: usize = chunks
            .iter()
            .take(cur)
            .map(|c| c.words.saturating_mul(8))
            .sum();
        prev.saturating_add(self.pos.get().saturating_mul(8))
    }
}

/// Immutable, `Send + Sync` view of arena chunks shared across worker threads.
pub struct FrozenArena {
    chunks: Vec<RawChunk>,
    immortal: bool,
}

// SAFETY: Once converted via `Bump::into_frozen`, all allocations inside the chunks are immutable
// until `FrozenArena` is uniquely consumed by `Bump::from_frozen` or `Drop`.
unsafe impl Send for FrozenArena {}
// SAFETY: Concurrent shared reads across threads into frozen arena allocations are data-race free.
unsafe impl Sync for FrozenArena {}

impl Drop for FrozenArena {
    fn drop(&mut self) {
        for chunk in self.chunks.drain(..) {
            // SAFETY: `FrozenArena` owns all remaining chunks when dropped.
            unsafe { free_raw_chunk(chunk) };
        }
    }
}

impl FrozenArena {
    /// Returns whether allocations in this frozen arena live for the whole run.
    #[must_use]
    pub const fn is_immortal(&self) -> bool {
        self.immortal
    }

    /// Returns the number of allocated bytes held in backing chunks.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.chunks.iter().map(|c| c.words.saturating_mul(8)).sum()
    }
}

/// Growable arena-backed vector for unknown-length outputs without `malloc`/`free`.
pub struct BumpVec<'a, T: Copy> {
    arena: &'a Bump,
    ptr: *mut T,
    len: usize,
    cap: usize,
}

impl<'a, T: Copy> BumpVec<'a, T> {
    /// Creates an empty [`BumpVec`]. Does not allocate until the first push.
    #[inline]
    #[must_use]
    pub const fn new(arena: &'a Bump) -> Self {
        const {
            assert!(
                align_of::<T>() <= 8,
                "BumpVec only guarantees 8-byte alignment"
            );
        }
        Self {
            arena,
            ptr: NonNull::<T>::dangling().as_ptr(),
            len: 0,
            cap: 0,
        }
    }

    /// Creates a [`BumpVec`] pre-sized for `cap` elements.
    #[inline]
    #[must_use]
    pub fn with_capacity(arena: &'a Bump, cap: usize) -> Self {
        const {
            assert!(
                align_of::<T>() <= 8,
                "BumpVec only guarantees 8-byte alignment"
            );
        }
        if cap == 0 {
            return Self::new(arena);
        }
        let words = size_of::<T>().saturating_mul(cap).div_ceil(8).max(1);
        let ptr = arena.alloc_words(words).cast::<T>();
        Self {
            arena,
            ptr,
            len: 0,
            cap,
        }
    }

    /// Appends one element inside the bump arena.
    #[inline]
    pub fn push(&mut self, item: T) {
        if self.len == self.cap {
            self.grow(1);
        }
        // SAFETY: `self.len < self.cap` and `self.ptr` owns `cap` slots in `self.arena`.
        unsafe { self.ptr.add(self.len).write(item) };
        self.len += 1;
    }

    /// Returns the current number of pushed elements.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Exposes the backing bump arena reference.
    #[inline]
    #[must_use]
    pub const fn arena(&self) -> &'a Bump {
        self.arena
    }

    /// Freezes the pushed elements into an immutable arena slice `&'a [T]`.
    #[inline]
    #[must_use]
    pub fn into_slice(self) -> &'a [T] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `self.ptr..self.ptr + self.len` are initialized and live for `'a`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Consumes the vector into a uniquely-borrowed mutable arena slice `&'a mut [T]`.
    #[inline]
    #[must_use]
    pub fn into_mut_slice(self) -> &'a mut [T] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: `self` is consumed and uniquely owns `self.ptr..self.ptr + self.len` for `'a`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Exposes the pushed elements as a mutable slice for in-place sorting/deduping.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: `self.ptr..self.ptr + self.len` are initialized and uniquely held by `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Truncates the vector length (elements are `Copy` and need no drop).
    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    #[cold]
    fn grow(&mut self, extra: usize) {
        const {
            assert!(
                align_of::<T>() <= 8,
                "BumpVec only guarantees 8-byte alignment"
            );
        }
        let new_cap = self.cap.saturating_mul(2).max(8).max(self.len + extra);
        let words = size_of::<T>().saturating_mul(new_cap).div_ceil(8).max(1);
        let new_ptr = self.arena.alloc_words(words).cast::<T>();
        if self.len > 0 {
            // SAFETY: Non-overlapping freshly allocated bump region of `new_cap >= self.len`.
            unsafe { std::ptr::copy_nonoverlapping(self.ptr, new_ptr, self.len) };
        }
        self.ptr = new_ptr;
        self.cap = new_cap;
    }
}

// ---------------------------------------------------------------------------
// 2. ShapeTable & O(1) Record Field Offsets
// ---------------------------------------------------------------------------

/// Compact record-schema identifier indexing [`ShapeTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShapeId(pub u16);

struct DynamicShapes {
    fields: Vec<Box<[StrId]>>,
    hashes: Vec<u128>,
    by_fields: std::collections::HashMap<Box<[StrId]>, ShapeId>,
}

enum ShapeFields<'s> {
    Static(&'s [StrId]),
    Inline([StrId; 16], usize),
    Heap(Vec<StrId>),
}

impl ShapeFields<'_> {
    #[inline]
    fn as_slice(&self) -> &[StrId] {
        match self {
            Self::Static(s) => s,
            Self::Inline(buf, len) => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

fn compute_shape_hash(sorted_fields: &[StrId]) -> u128 {
    let mut h = FastHasher128::new();
    h.write_u64(0x010B_0000_0000_0000 | (sorted_fields.len() as u64));
    for &fid in sorted_fields {
        h.write_u64(u64::from(fid.0));
    }
    h.finish()
}

/// Schema registry mapping sorted unique record field lists (`&[StrId]`) to
/// [`ShapeId`]s, with a lock-free O(1) byte lookup table for static shapes.
pub struct ShapeTable {
    static_fields: Vec<Box<[StrId]>>,
    static_shape_hashes: Box<[u128]>,
    static_str_set_masks: Box<[Option<u64>]>,
    static_by_fields: std::collections::HashMap<Box<[StrId]>, ShapeId>,
    static_offsets: Box<[u8]>,
    static_shape_count: usize,
    static_stride: usize,
    static_stride_shift: u32,
    dynamic: RwLock<DynamicShapes>,
}

impl ShapeTable {
    /// Builds a [`ShapeTable`] pre-seeded with `static_shapes` and `num_static_strings`.
    ///
    /// Every slice in `static_shapes` must be non-empty, strictly sorted by `StrId`,
    /// deduplicated, and have fewer than 255 fields so all offsets fit in `0..=254`.
    ///
    /// # Panics
    ///
    /// Panics if `static_shapes` exceeds `u16::MAX`, contains duplicate shapes,
    /// or any shape is empty or has >= 255 fields.
    #[must_use]
    pub fn with_static_shapes(num_static_strings: usize, static_shapes: &[&[StrId]]) -> Self {
        let static_shape_count = static_shapes.len();
        let stride = num_static_strings;
        let alloc_stride = stride.max(1).next_power_of_two();
        let static_stride_shift = alloc_stride.trailing_zeros();
        let mut offsets = vec![0xFFu8; static_shape_count.saturating_mul(alloc_stride)];
        let mut static_fields = Vec::with_capacity(static_shape_count);
        let mut static_shape_hashes = Vec::with_capacity(static_shape_count);
        let mut static_str_set_masks = Vec::with_capacity(static_shape_count);
        let mut static_by_fields = std::collections::HashMap::with_capacity(static_shape_count);

        for (sid_idx, raw) in static_shapes.iter().enumerate() {
            let sid = ShapeId(u16::try_from(sid_idx).expect("static shape count fits u16"));
            let mut sorted: Vec<StrId> = raw.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            assert!(!sorted.is_empty(), "empty record shape must use TAG_SEQ");
            assert!(
                sorted.len() < 255,
                "record shape exceeds 254-field u8 offset limit"
            );
            let mut str_mask = 0u64;
            let mut all_small_str = true;
            for (slot, fid) in sorted.iter().enumerate() {
                let f_idx = usize::from(fid.0);
                if f_idx < stride {
                    offsets[(sid_idx << static_stride_shift) | f_idx] =
                        u8::try_from(slot).expect("field slot fits u8");
                }
                if f_idx < 64 {
                    str_mask |= 1u64 << f_idx;
                } else {
                    all_small_str = false;
                }
            }
            let boxed = sorted.into_boxed_slice();
            static_shape_hashes.push(compute_shape_hash(&boxed));
            static_str_set_masks.push(if all_small_str { Some(str_mask) } else { None });
            let prev = static_by_fields.insert(boxed.clone(), sid);
            assert!(
                prev.is_none(),
                "duplicate static record shape in ShapeTable"
            );
            static_fields.push(boxed);
        }

        Self {
            static_fields,
            static_shape_hashes: static_shape_hashes.into_boxed_slice(),
            static_str_set_masks: static_str_set_masks.into_boxed_slice(),
            static_by_fields,
            static_offsets: offsets.into_boxed_slice(),
            static_shape_count,
            static_stride: stride,
            static_stride_shift,
            dynamic: RwLock::new(DynamicShapes {
                fields: Vec::new(),
                hashes: Vec::new(),
                by_fields: std::collections::HashMap::new(),
            }),
        }
    }

    /// Empty shape table with no pre-seeded static shapes (for unit tests or HIR conversions).
    #[must_use]
    pub fn empty() -> Self {
        Self::with_static_shapes(0, &[])
    }

    /// Returns the precomputed 128-bit hash of the record schema's sorted field list.
    ///
    /// # Panics
    ///
    /// Panics if the internal `RwLock` for dynamic shapes is poisoned.
    #[inline]
    #[must_use]
    pub fn shape_hash(&self, shape: ShapeId) -> u128 {
        let s_idx = usize::from(shape.0);
        if s_idx < self.static_shape_count {
            return self.static_shape_hashes[s_idx];
        }
        self.dynamic_shape_hash(s_idx - self.static_shape_count)
    }

    #[cold]
    #[inline(never)]
    fn dynamic_shape_hash(&self, dyn_idx: usize) -> u128 {
        let guard = self.dynamic.read().expect("ShapeTable RwLock poisoned");
        guard.hashes[dyn_idx]
    }

    /// Returns the sorted field slice directly if `shape` is statically registered.
    #[inline]
    #[must_use]
    pub fn static_fields(&self, shape: ShapeId) -> Option<&[StrId]> {
        let s_idx = usize::from(shape.0);
        if s_idx < self.static_shape_count {
            Some(&self.static_fields[s_idx])
        } else {
            None
        }
    }

    /// Returns the precomputed `TAG_STR_SET` bitmask if `shape` is static and all fields fit `< 64`.
    #[inline]
    #[must_use]
    pub fn static_str_set_mask(&self, shape: ShapeId) -> Option<u64> {
        let s_idx = usize::from(shape.0);
        if s_idx < self.static_shape_count {
            self.static_str_set_masks[s_idx]
        } else {
            None
        }
    }

    /// Shift-indexed O(1) lookup of a static shape's field slot.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub fn static_field_offset_fast(&self, s_idx: usize, f_idx: usize) -> Option<usize> {
        if s_idx < self.static_shape_count && f_idx < self.static_stride {
            let off = self.static_offsets[(s_idx << self.static_stride_shift) | f_idx];
            if off != 0xFF {
                return Some(usize::from(off));
            }
        }
        None
    }

    /// O(1) lock-free lookup of a field's value index within `shape`.
    #[inline]
    #[must_use]
    pub fn field_offset(&self, shape: ShapeId, field: StrId) -> Option<usize> {
        let s_idx = usize::from(shape.0);
        let f_idx = usize::from(field.0);
        if let Some(off) = self.static_field_offset_fast(s_idx, f_idx) {
            return Some(off);
        }
        self.field_offset_slow(shape, field)
    }

    #[cold]
    fn field_offset_slow(&self, shape: ShapeId, field: StrId) -> Option<usize> {
        let s_idx = usize::from(shape.0);
        if s_idx < self.static_shape_count {
            return self.static_fields[s_idx].binary_search(&field).ok();
        }
        let dyn_idx = s_idx - self.static_shape_count;
        let guard = self.dynamic.read().expect("ShapeTable RwLock poisoned");
        let flds = &guard.fields[dyn_idx];
        flds.binary_search(&field).ok()
    }

    fn fields_snapshot(&self, shape: ShapeId) -> ShapeFields<'_> {
        let s_idx = usize::from(shape.0);
        if s_idx < self.static_shape_count {
            return ShapeFields::Static(&self.static_fields[s_idx]);
        }
        let dyn_idx = s_idx - self.static_shape_count;
        let guard = self.dynamic.read().expect("ShapeTable RwLock poisoned");
        let src = &guard.fields[dyn_idx];
        if src.len() <= 16 {
            let mut buf = [StrId(0); 16];
            buf[..src.len()].copy_from_slice(src);
            ShapeFields::Inline(buf, src.len())
        } else {
            ShapeFields::Heap(src.to_vec())
        }
    }

    /// Returns the sorted field names of `shape` by copy into a stack buffer or temporary `Vec`,
    /// releasing any internal read lock before invoking `f`.
    ///
    /// # Panics
    ///
    /// Panics if the internal `RwLock` for dynamic shapes is poisoned.
    pub fn with_fields<R>(&self, shape: ShapeId, f: impl FnOnce(&[StrId]) -> R) -> R {
        let fields = self.fields_snapshot(shape);
        f(fields.as_slice())
    }

    /// Interns an already-sorted, non-empty, deduplicated slice of field names.
    ///
    /// # Panics
    ///
    /// Panics if `sorted_fields` is empty or total shapes exceed `u16::MAX`.
    pub fn intern_sorted(&self, sorted_fields: &[StrId]) -> ShapeId {
        assert!(
            !sorted_fields.is_empty(),
            "empty record must be TAG_SEQ, not ShapeId"
        );
        if let Some(&sid) = self.static_by_fields.get(sorted_fields) {
            return sid;
        }
        {
            let guard = self.dynamic.read().expect("ShapeTable RwLock poisoned");
            if let Some(&sid) = guard.by_fields.get(sorted_fields) {
                return sid;
            }
        }
        let mut guard = self.dynamic.write().expect("ShapeTable RwLock poisoned");
        if let Some(&sid) = guard.by_fields.get(sorted_fields) {
            return sid;
        }
        let total = self.static_shape_count + guard.fields.len();
        let sid = ShapeId(u16::try_from(total).expect("total record shapes fit u16"));
        let boxed: Box<[StrId]> = sorted_fields.into();
        let hash = compute_shape_hash(&boxed);
        guard.by_fields.insert(boxed.clone(), sid);
        guard.fields.push(boxed);
        guard.hashes.push(hash);
        sid
    }
}

// ---------------------------------------------------------------------------
// 3. Canonical 16-byte AVal<'a>
// ---------------------------------------------------------------------------

const TAG_BOOL: u8 = 0;
const TAG_INT: u8 = 1;
const TAG_STR: u8 = 2;
const TAG_ATOM: u8 = 3;
const TAG_ATOM_SET: u8 = 4;
const TAG_INT_SET: u8 = 5;
const TAG_STR_SET: u8 = 6;
const TAG_INT_RANGE: u8 = 7;
const TAG_INT_RANGE_BOX: u8 = 8;
const TAG_SET: u8 = 9;
const TAG_SEQ: u8 = 10;
const TAG_RECORD: u8 = 11;
const TAG_DENSE_ATOM_FUNC: u8 = 12;
const TAG_SPARSE_ATOM_FUNC: u8 = 13;
const TAG_DENSE_INT_FUNC: u8 = 14;
const TAG_FUNC: u8 = 15;
const TAG_LAZY_SET: u8 = 16;

const FIRST_PTR_TAG: u8 = TAG_INT_RANGE_BOX;

/// Flag indicating backing arena slices live in an immortal `'const` arena.
pub const FLAG_IMMORTAL: u8 = 0x01;
const FLAG_LAZY_FINITE: u8 = 0x02;
const FLAG_ALL_IMMEDIATE: u8 = 0x04;
const FLAG_NO_ATOMS: u8 = 0x08;
const FLAG_HAS_LAZY_SET: u8 = 0x10;
const HEADER_EQ_MASK: u64 = !0xFF00_u64;

#[inline]
const fn container_flags(items: &[AVal<'_>], immortal: bool, allow_no_atoms: bool) -> u8 {
    let mut all_immortal = immortal;
    let mut all_imm = true;
    let mut no_atoms = allow_no_atoms;
    let mut has_lazy = false;
    let mut i = 0;
    while i < items.len() {
        let item = items[i];
        all_immortal &= item.is_immediate() || item.is_immortal();
        all_imm &= item.is_immediate();
        no_atoms &= item.has_no_atoms();
        has_lazy |= item.has_lazy_set();
        i += 1;
    }
    let mut flags = if all_immortal { FLAG_IMMORTAL } else { 0 };
    if all_imm {
        flags |= FLAG_ALL_IMMEDIATE;
    }
    if no_atoms {
        flags |= FLAG_NO_ATOMS;
    }
    if has_lazy {
        flags |= FLAG_HAS_LAZY_SET;
    }
    flags
}

/// Arena-backed contiguous integer-domain function (`base .. base + vals.len() - 1`, `base != 1`).
#[derive(Clone, Copy, Debug)]
pub struct DenseIntFunc<'a> {
    pub base: i64,
    pub vals: &'a [AVal<'a>],
}

/// Arena-allocated lazy or infinite TLA+ set.
#[derive(Clone, Copy, Debug)]
pub enum ALazySet<'a> {
    Builtin(BuiltinSet),
    FuncSet {
        domain: AVal<'a>,
        codomain: AVal<'a>,
    },
    RecordSet {
        shape: Option<ShapeId>,
        fields: &'a [(StrId, AVal<'a>)],
    },
    Subset(AVal<'a>),
    Seq(AVal<'a>),
    Union(&'a [AVal<'a>]),
    Intersect(&'a [AVal<'a>]),
    Diff(AVal<'a>, AVal<'a>),
    Cross(&'a [AVal<'a>]),
}

/// Canonical 16-byte, `Copy`, zero-`Drop` TLA+ runtime value backed by arena `'a`.
///
/// Covariant over `'a`, allowing `'const` values to be used directly inside any
/// shorter worker evaluation scope without cloning.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AVal<'a> {
    header: u64,
    payload: u64,
    _marker: PhantomData<&'a ()>,
}

const _: () = assert!(size_of::<AVal<'static>>() == 16);

impl std::fmt::Debug for AVal<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVal")
            .field("tag", &self.tag())
            .field("aux", &self.aux())
            .field("len", &self.len())
            .field("payload", &self.payload)
            .finish()
    }
}

impl<'a> AVal<'a> {
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    const fn from_parts(tag: u8, flags: u8, aux: u16, len: u32, payload: u64) -> Self {
        let header =
            (tag as u64) | ((flags as u64) << 8) | ((aux as u64) << 16) | ((len as u64) << 32);
        Self {
            header,
            payload,
            _marker: PhantomData,
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    const fn tag(self) -> u8 {
        self.header as u8
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    const fn flags(self) -> u8 {
        (self.header >> 8) as u8
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    const fn aux(self) -> u16 {
        (self.header >> 16) as u16
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    const fn len(self) -> usize {
        (self.header >> 32) as usize
    }

    #[inline]
    const fn is_immediate(self) -> bool {
        self.tag() < FIRST_PTR_TAG
    }

    /// Returns `true` if `self` holds an inline scalar/bitset value with no arena pointers.
    #[inline]
    #[must_use]
    pub const fn is_immediate_value(self) -> bool {
        self.tag() < FIRST_PTR_TAG
    }

    /// Returns `true` if values in this [`AVal`] reside in an immortal arena (or inline immediate).
    #[inline]
    #[must_use]
    pub const fn is_immortal(self) -> bool {
        (self.flags() & FLAG_IMMORTAL) != 0
    }

    /// Returns `true` if `self` is a container whose direct child values are all immediate.
    #[inline]
    #[must_use]
    pub const fn is_all_immediate(self) -> bool {
        (self.flags() & FLAG_ALL_IMMEDIATE) != 0
    }

    /// Returns `true` if `self` recursively contains zero model values (atoms).
    #[inline]
    #[must_use]
    pub const fn has_no_atoms(self) -> bool {
        (self.flags() & FLAG_NO_ATOMS) != 0
    }

    /// Returns `true` if `self` is or recursively contains a `TAG_LAZY_SET` value.
    #[inline]
    #[must_use]
    pub const fn has_lazy_set(self) -> bool {
        (self.flags() & FLAG_HAS_LAZY_SET) != 0
    }

    /// Returns `true` if `self` is a sequence (`TAG_SEQ`).
    #[inline]
    #[must_use]
    pub const fn is_seq(self) -> bool {
        self.tag() == TAG_SEQ
    }

    /// Returns `true` if `self` is a set value (finite or lazy).
    #[inline]
    #[must_use]
    pub const fn is_set(self) -> bool {
        self.is_set_tag()
    }

    /// Returns `true` if `self` is a dense atom-keyed function (`TAG_DENSE_ATOM_FUNC`).
    #[inline]
    #[must_use]
    pub const fn is_dense_atom_func(self) -> bool {
        self.tag() == TAG_DENSE_ATOM_FUNC
    }

    /// Returns `true` if `self` is a small flat all-immediate container usable for cheap structural cache matching.
    #[inline]
    #[must_use]
    pub const fn is_flat_small_key(self) -> bool {
        self.is_all_immediate() && self.len() <= 4
    }

    /// Returns the raw `(header, payload)` representation of this [`AVal`].
    #[inline]
    #[must_use]
    pub const fn raw_parts(self) -> (u64, u64) {
        (self.header, self.payload)
    }

    /// Reconstructs an [`AVal`] from its raw `(header, payload)` representation.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that any arena pointer encoded inside `payload` remains
    /// valid and immutable for the entire lifetime `'a` (or carries `FLAG_IMMORTAL` within
    /// a live immortal arena).
    #[inline]
    #[must_use]
    pub const unsafe fn from_raw_parts(header: u64, payload: u64) -> Self {
        Self {
            header,
            payload,
            _marker: PhantomData,
        }
    }

    #[inline]
    #[must_use]
    pub const fn bool_val(b: bool) -> Self {
        Self::from_parts(TAG_BOOL, FLAG_IMMORTAL | FLAG_NO_ATOMS, 0, 0, b as u64)
    }

    #[inline]
    #[must_use]
    pub const fn int(n: i64) -> Self {
        Self::from_parts(
            TAG_INT,
            FLAG_IMMORTAL | FLAG_NO_ATOMS,
            0,
            0,
            n.cast_unsigned(),
        )
    }

    #[inline]
    #[must_use]
    pub const fn str_id(s: StrId) -> Self {
        Self::from_parts(TAG_STR, FLAG_IMMORTAL | FLAG_NO_ATOMS, s.0, 0, 0)
    }

    #[inline]
    #[must_use]
    pub const fn atom(a: AtomId) -> Self {
        Self::from_parts(TAG_ATOM, FLAG_IMMORTAL, a.0, 0, 0)
    }

    /// Canonical empty set `{}`.
    #[inline]
    #[must_use]
    pub const fn empty_set() -> Self {
        Self::from_parts(TAG_ATOM_SET, FLAG_IMMORTAL | FLAG_NO_ATOMS, 0, 0, 0)
    }

    #[inline]
    #[must_use]
    pub const fn atom_set(mask: u64) -> Self {
        if mask == 0 {
            Self::empty_set()
        } else {
            Self::from_parts(TAG_ATOM_SET, FLAG_IMMORTAL, 0, 0, mask)
        }
    }

    /// Canonical non-empty bitset over integers in `0..64` (returns `empty_set()` if `mask == 0`).
    #[inline]
    #[must_use]
    pub const fn int_set(mask: u64) -> Self {
        if mask == 0 {
            Self::empty_set()
        } else {
            Self::from_parts(TAG_INT_SET, FLAG_IMMORTAL | FLAG_NO_ATOMS, 0, 0, mask)
        }
    }

    /// Canonical non-empty bitset over `StrId` in `0..64` (returns `empty_set()` if `mask == 0`).
    #[inline]
    #[must_use]
    pub const fn str_set(mask: u64) -> Self {
        if mask == 0 {
            Self::empty_set()
        } else {
            Self::from_parts(TAG_STR_SET, FLAG_IMMORTAL | FLAG_NO_ATOMS, 0, 0, mask)
        }
    }

    /// Canonical empty sequence `<<>>` (also empty record / empty function).
    #[inline]
    #[must_use]
    pub const fn empty_seq() -> Self {
        Self::from_parts(TAG_SEQ, FLAG_IMMORTAL | FLAG_NO_ATOMS, 0, 0, 0)
    }

    /// Boolean domain `BOOLEAN = {FALSE, TRUE}`.
    #[inline]
    #[must_use]
    pub fn boolean_set(bump: &'a Bump) -> Self {
        const BOOLS: [AVal<'static>; 2] = [AVal::bool_val(false), AVal::bool_val(true)];
        let slice = bump.alloc_slice_copy(&BOOLS);
        Self::set_raw(slice, bump.is_immortal())
    }

    #[inline]
    fn set_raw(slice: &'a [AVal<'a>], immortal: bool) -> Self {
        let len = u32::try_from(slice.len()).expect("set len fits u32");
        let flags = container_flags(slice, immortal, true);
        Self::from_parts(TAG_SET, flags, 0, len, slice.as_ptr() as usize as u64)
    }

    /// Constructs a canonical `TAG_SEQ` from an already-arena-allocated slice.
    #[inline]
    #[must_use]
    fn from_seq_slice(slice: &'a [AVal<'a>], immortal: bool) -> Self {
        if slice.is_empty() {
            return Self::empty_seq();
        }
        let len = u32::try_from(slice.len()).expect("seq len fits u32");
        let flags = container_flags(slice, immortal, true);
        Self::from_parts(TAG_SEQ, flags, 0, len, slice.as_ptr() as usize as u64)
    }

    /// Consumes a [`BumpVec`] allocated in `vec.arena()` and returns a canonical `TAG_SEQ`.
    ///
    /// # Panics
    ///
    /// Panics if `vec.len()` exceeds `u32::MAX`.
    #[inline]
    #[must_use]
    pub fn from_seq_vec(vec: BumpVec<'a, Self>) -> Self {
        let immortal = vec.arena().is_immortal();
        Self::from_seq_slice(vec.into_slice(), immortal)
    }

    /// Allocates `items` into `bump` and constructs a canonical sequence `<<...>>`.
    #[inline]
    #[must_use]
    pub fn make_seq(items: &[Self], bump: &'a Bump) -> Self {
        if items.is_empty() {
            return Self::empty_seq();
        }
        let slice = bump.alloc_slice_copy(items);
        Self::from_seq_slice(slice, bump.is_immortal())
    }

    /// Constructs a record using a pre-resolved canonical `shape` and aligned values slice.
    #[inline]
    #[must_use]
    fn from_record_slice(shape: ShapeId, vals: &'a [AVal<'a>], immortal: bool) -> Self {
        if vals.is_empty() {
            return Self::empty_seq();
        }
        let len = u32::try_from(vals.len()).expect("record len fits u32");
        let flags = container_flags(vals, immortal, true);
        Self::from_parts(
            TAG_RECORD,
            flags,
            shape.0,
            len,
            vals.as_ptr() as usize as u64,
        )
    }

    /// Constructs a record with static `shape` by copying `vals` into `bump`.
    #[inline]
    #[must_use]
    pub fn make_record_with_shape(shape: ShapeId, vals: &[Self], bump: &'a Bump) -> Self {
        if vals.is_empty() {
            return Self::empty_seq();
        }
        let slice = bump.alloc_slice_copy(vals);
        Self::from_record_slice(shape, slice, bump.is_immortal())
    }

    /// Constructs a record from arbitrary `(StrId, AVal)` pairs (sorts/dedups dynamically).
    #[must_use]
    pub fn make_record_dynamic(
        pairs: &[(StrId, Self)],
        shapes: &ShapeTable,
        bump: &'a Bump,
    ) -> Self {
        if pairs.is_empty() {
            return Self::empty_seq();
        }
        let buf = bump.alloc_mut_slice_copy(pairs);
        buf.sort_unstable_by_key(|(k, _)| *k);
        let mut uniq_len = 0usize;
        for i in 0..buf.len() {
            if uniq_len == 0 || buf[uniq_len - 1].0 != buf[i].0 {
                buf[uniq_len] = buf[i];
                uniq_len += 1;
            }
        }
        let slice = &buf[..uniq_len];
        let fids: Vec<StrId> = slice.iter().map(|(k, _)| *k).collect();
        let shape = shapes.intern_sorted(&fids);
        let vals = bump.alloc_from_iter_len(slice.len(), slice.iter().map(|(_, v)| *v));
        Self::from_record_slice(shape, vals, bump.is_immortal())
    }

    #[inline]
    fn dense_atom_func(base: AtomId, vals: &'a [AVal<'a>], immortal: bool) -> Self {
        if vals.is_empty() {
            return Self::empty_seq();
        }
        let len = u32::try_from(vals.len()).expect("dense atom func len fits u32");
        let flags = container_flags(vals, immortal, false);
        Self::from_parts(
            TAG_DENSE_ATOM_FUNC,
            flags,
            base.0,
            len,
            vals.as_ptr() as usize as u64,
        )
    }

    #[inline]
    fn sparse_atom_func(entries: &'a [(AtomId, AVal<'a>)], immortal: bool) -> Self {
        if entries.is_empty() {
            return Self::empty_seq();
        }
        let len = u32::try_from(entries.len()).expect("sparse atom func len fits u32");
        let mut all_immortal = immortal;
        let mut all_imm = true;
        let mut has_lazy = false;
        let mut i = 0;
        while i < entries.len() {
            let v = entries[i].1;
            all_immortal &= v.is_immediate() || v.is_immortal();
            all_imm &= v.is_immediate();
            has_lazy |= v.has_lazy_set();
            i += 1;
        }
        let mut flags = if all_immortal { FLAG_IMMORTAL } else { 0 };
        if all_imm {
            flags |= FLAG_ALL_IMMEDIATE;
        }
        if has_lazy {
            flags |= FLAG_HAS_LAZY_SET;
        }
        Self::from_parts(
            TAG_SPARSE_ATOM_FUNC,
            flags,
            0,
            len,
            entries.as_ptr() as usize as u64,
        )
    }

    #[inline]
    fn dense_int_func(base: i64, vals: &'a [AVal<'a>], bump: &'a Bump) -> Self {
        if vals.is_empty() {
            return Self::empty_seq();
        }
        if base == 1 {
            return Self::from_seq_slice(vals, bump.is_immortal());
        }
        let boxed = bump.alloc_one(DenseIntFunc { base, vals });
        let flags = container_flags(vals, bump.is_immortal(), true);
        Self::from_parts(
            TAG_DENSE_INT_FUNC,
            flags,
            0,
            0,
            std::ptr::from_ref(boxed) as usize as u64,
        )
    }

    /// Consumes a [`BumpVec`] of values and constructs a dense contiguous integer-domain
    /// function `[k \in base..(base + vals.len() - 1) |-> vals[k - base]]` (or `TAG_SEQ`
    /// when `base == 1`).
    #[inline]
    #[must_use]
    pub fn make_dense_int_func_vec(base: i64, vals: BumpVec<'a, Self>) -> Self {
        let bump = vals.arena();
        Self::dense_int_func(base, vals.into_slice(), bump)
    }

    #[inline]
    fn general_func(entries: &'a [(AVal<'a>, AVal<'a>)], immortal: bool) -> Self {
        if entries.is_empty() {
            return Self::empty_seq();
        }
        let len = u32::try_from(entries.len()).expect("func len fits u32");
        let mut all_immortal = immortal;
        let mut no_atoms = true;
        let mut has_lazy = false;
        let mut i = 0;
        while i < entries.len() {
            let (k, v) = entries[i];
            all_immortal &=
                (k.is_immediate() || k.is_immortal()) && (v.is_immediate() || v.is_immortal());
            no_atoms &= k.has_no_atoms() && v.has_no_atoms();
            has_lazy |= k.has_lazy_set() || v.has_lazy_set();
            i += 1;
        }
        let mut flags = if all_immortal { FLAG_IMMORTAL } else { 0 };
        if no_atoms {
            flags |= FLAG_NO_ATOMS;
        }
        if has_lazy {
            flags |= FLAG_HAS_LAZY_SET;
        }
        Self::from_parts(TAG_FUNC, flags, 0, len, entries.as_ptr() as usize as u64)
    }

    #[inline]
    const fn lazy_children_immortal(lazy: &ALazySet<'_>) -> bool {
        match lazy {
            ALazySet::Builtin(_) => true,
            ALazySet::FuncSet { domain, codomain } => {
                (domain.is_immediate() || domain.is_immortal())
                    && (codomain.is_immediate() || codomain.is_immortal())
            }
            ALazySet::RecordSet { fields, .. } => {
                let mut i = 0;
                while i < fields.len() {
                    let v = fields[i].1;
                    if !(v.is_immediate() || v.is_immortal()) {
                        return false;
                    }
                    i += 1;
                }
                true
            }
            ALazySet::Subset(s) | ALazySet::Seq(s) => s.is_immediate() || s.is_immortal(),
            ALazySet::Union(parts) | ALazySet::Intersect(parts) | ALazySet::Cross(parts) => {
                let mut i = 0;
                while i < parts.len() {
                    let p = parts[i];
                    if !(p.is_immediate() || p.is_immortal()) {
                        return false;
                    }
                    i += 1;
                }
                true
            }
            ALazySet::Diff(l, r) => {
                (l.is_immediate() || l.is_immortal()) && (r.is_immediate() || r.is_immortal())
            }
        }
    }

    #[inline]
    fn lazy_set_ptr_with_finite(lazy: &'a ALazySet<'a>, finite: bool, immortal: bool) -> Self {
        let mut flags = FLAG_HAS_LAZY_SET
            | if immortal && Self::lazy_children_immortal(lazy) {
                FLAG_IMMORTAL
            } else {
                0
            };
        if finite {
            flags |= FLAG_LAZY_FINITE;
        }
        Self::from_parts(
            TAG_LAZY_SET,
            flags,
            0,
            0,
            std::ptr::from_ref(lazy) as usize as u64,
        )
    }

    #[inline]
    fn lazy_set_ptr(lazy: &'a ALazySet<'a>, immortal: bool) -> Self {
        Self::lazy_set_ptr_with_finite(lazy, lazy_is_finite_non_func(lazy), immortal)
    }

    #[inline]
    fn lazy_set_ptr_with_shapes(
        lazy: &'a ALazySet<'a>,
        shapes: &ShapeTable,
        immortal: bool,
    ) -> Self {
        Self::lazy_set_ptr_with_finite(lazy, lazy_is_finite(lazy, shapes), immortal)
    }

    // -----------------------------------------------------------------------
    // Typed payload decoders
    // -----------------------------------------------------------------------

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    const fn as_int_range_inline(self) -> (i64, i64) {
        let lo = (self.payload as i32) as i64;
        let hi = ((self.payload >> 32) as i32) as i64;
        (lo, hi)
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    const fn payload_ptr<T>(self) -> *const T {
        self.payload as usize as *const T
    }

    #[inline]
    fn as_int_range_box(self) -> (i64, i64) {
        // SAFETY: `TAG_INT_RANGE_BOX` payload stores a valid `&'a (i64, i64)`.
        unsafe { *self.payload_ptr::<(i64, i64)>() }
    }

    #[inline]
    fn as_aval_slice(self) -> &'a [AVal<'a>] {
        let len = self.len();
        if len == 0 {
            return &[];
        }
        // SAFETY: `self.payload` stores a valid `&'a [AVal<'a>]` of length `len`.
        unsafe { std::slice::from_raw_parts(self.payload_ptr::<AVal<'a>>(), len) }
    }

    #[inline]
    fn as_sparse_atom_entries(self) -> &'a [(AtomId, AVal<'a>)] {
        let len = self.len();
        if len == 0 {
            return &[];
        }
        // SAFETY: `TAG_SPARSE_ATOM_FUNC` payload stores `&'a [(AtomId, AVal<'a>)]`.
        unsafe { std::slice::from_raw_parts(self.payload_ptr::<(AtomId, AVal<'a>)>(), len) }
    }

    #[inline]
    fn as_dense_int_func(self) -> &'a DenseIntFunc<'a> {
        // SAFETY: `TAG_DENSE_INT_FUNC` payload stores `&'a DenseIntFunc<'a>`.
        unsafe { &*self.payload_ptr::<DenseIntFunc<'a>>() }
    }

    #[inline]
    fn as_func_entries(self) -> &'a [(AVal<'a>, AVal<'a>)] {
        let len = self.len();
        if len == 0 {
            return &[];
        }
        // SAFETY: `TAG_FUNC` payload stores `&'a [(AVal<'a>, AVal<'a>)]`.
        unsafe { std::slice::from_raw_parts(self.payload_ptr::<(AVal<'a>, AVal<'a>)>(), len) }
    }

    #[inline]
    fn as_lazy_set(self) -> &'a ALazySet<'a> {
        // SAFETY: `TAG_LAZY_SET` payload stores `&'a ALazySet<'a>`.
        unsafe { &*self.payload_ptr::<ALazySet<'a>>() }
    }

    // -----------------------------------------------------------------------
    // Bitwise & Semantic Equality / Total Ordering
    // -----------------------------------------------------------------------

    /// Fast 1-cycle bitwise identity check ignoring `FLAG_IMMORTAL`.
    #[inline]
    #[must_use]
    pub const fn bitwise_eq(self, other: Self) -> bool {
        ((self.header ^ other.header) & HEADER_EQ_MASK) == 0 && self.payload == other.payload
    }

    /// Extracts boolean value or raises `TypeError`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if not `Bool`.
    #[inline]
    pub fn as_bool(self, span: Span) -> EvalResult<bool> {
        if self.tag() == TAG_BOOL {
            Ok(self.payload != 0)
        } else {
            Err(err_type_static("Expected BOOLEAN value", span))
        }
    }

    /// Extracts integer value or raises `TypeError`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if not `Int`.
    #[inline]
    pub fn as_int(self, span: Span) -> EvalResult<i64> {
        if self.tag() == TAG_INT {
            Ok(self.payload.cast_signed())
        } else {
            Err(err_type_static("Expected integer value", span))
        }
    }

    /// Extracts sequence slice or raises `TypeError`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if not `Seq`.
    #[inline]
    pub fn as_seq(self, span: Span) -> EvalResult<&'a [AVal<'a>]> {
        if self.tag() == TAG_SEQ {
            Ok(self.as_aval_slice())
        } else {
            Err(err_type_static("Expected sequence value", span))
        }
    }

    /// Returns `true` if `self` is represented by an inline `TAG_ATOM_SET` bitmask (`< 64` atoms).
    #[inline]
    #[must_use]
    pub const fn is_atom_set(self) -> bool {
        self.tag() == TAG_ATOM_SET
    }

    /// Symmetry-orbit-invariant `(tier, shallow_weight)` ordering key for canonical variable scheduling.
    ///
    /// Guarantees `perm(val).sym_var_order_key(high) == val.sym_var_order_key(high)` for every
    /// model-value permutation `perm`, so cheap atom-free and small variables prune candidate
    /// permutations before hashing deep structures like message sets or logs.
    #[inline]
    #[must_use]
    pub fn sym_var_order_key(self, any_moved_high: bool) -> (u8, usize) {
        let _ = any_moved_high;
        if self.has_no_atoms() {
            return (0, 0);
        }
        match self.tag() {
            TAG_ATOM => (1, 1),
            TAG_LAZY_SET => (3, 0),
            _ => (2, self.shallow_sym_weight()),
        }
    }

    #[inline]
    fn shallow_sym_weight(self) -> usize {
        match self.tag() {
            TAG_ATOM_SET => 1usize.saturating_add(self.payload.count_ones() as usize),
            TAG_SET | TAG_SEQ | TAG_RECORD => {
                let items = self.as_aval_slice();
                let mut total = 1usize;
                for &it in items {
                    total = total.saturating_add(elem_sym_weight(it));
                }
                total
            }
            TAG_DENSE_INT_FUNC => {
                let vals = self.as_dense_int_func().vals;
                let mut total = 1usize;
                for &v in vals {
                    total = total.saturating_add(elem_sym_weight(v));
                }
                total
            }
            TAG_DENSE_ATOM_FUNC => {
                let vals = self.as_aval_slice();
                let mut total = 1usize;
                for &v in vals {
                    total = total.saturating_add(1).saturating_add(elem_sym_weight(v));
                }
                total
            }
            TAG_SPARSE_ATOM_FUNC => {
                let entries = self.as_sparse_atom_entries();
                let mut total = 1usize;
                for &(_, v) in entries {
                    total = total.saturating_add(1).saturating_add(elem_sym_weight(v));
                }
                total
            }
            TAG_FUNC => {
                let entries = self.as_func_entries();
                let mut total = 1usize;
                for &(k, v) in entries {
                    total = total
                        .saturating_add(elem_sym_weight(k))
                        .saturating_add(elem_sym_weight(v));
                }
                total
            }
            _ => 1,
        }
    }

    /// Extracts inclusive `(lo, hi)` bounds if `self` is a contiguous finite integer range
    /// (including `TAG_INT_RANGE`, `TAG_INT_RANGE_BOX`, empty set `{}`, or contiguous `TAG_INT_SET`).
    #[inline]
    #[must_use]
    pub fn try_as_int_range(self) -> Option<(i64, i64)> {
        match self.tag() {
            TAG_ATOM_SET if self.payload == 0 => Some((1, 0)),
            TAG_INT_RANGE => Some(self.as_int_range_inline()),
            TAG_INT_RANGE_BOX => Some(self.as_int_range_box()),
            TAG_INT_SET if self.payload != 0 => {
                let lo = i64::from(self.payload.trailing_zeros());
                let count = self.payload.count_ones();
                let shifted = self.payload >> u32::try_from(lo).ok()?;
                let is_contig = (shifted & shifted.wrapping_add(1)) == 0;
                if is_contig {
                    Some((lo, lo + i64::from(count) - 1))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Evaluates `UNION self` matching TLC semantics (preserving lazy union if any inner set is infinite).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is infinite, not a set of sets, or an inner element is not a set.
    pub fn big_union(self, shapes: &ShapeTable, bump: &'a Bump, span: Span) -> EvalResult<Self> {
        let parts = self.enumerate_slice(shapes, bump, span)?;
        Self::big_union_parts(parts, None, shapes, bump, span)
    }

    /// Evaluates `UNION` over an already-collected slice of set values without sorting or
    /// deduplicating the outer slice first.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if any element of `parts` is not a set.
    pub fn big_union_slices(
        parts: &[Self],
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        Self::big_union_parts(&[], Some(parts), shapes, bump, span)
    }

    fn big_union_parts(
        bump_parts: &'a [Self],
        temp_parts: Option<&[Self]>,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        let parts = temp_parts.unwrap_or(bump_parts);
        match parts.len() {
            0 => return Ok(Self::empty_set()),
            1 => {
                parts[0].ensure_is_set(span)?;
                return Ok(parts[0]);
            }
            2 => return parts[0].union(parts[1], shapes, bump, span),
            _ => {}
        }
        let mut any_infinite = false;
        for &p in parts {
            p.ensure_is_set(span)?;
            if !p.is_finite() {
                any_infinite = true;
            }
        }
        if any_infinite {
            let stored = if temp_parts.is_some() || bump.is_immortal() {
                bump.alloc_slice_copy(parts)
            } else {
                bump_parts
            };
            let lazy = bump.alloc_one(ALazySet::Union(stored));
            return Ok(Self::lazy_set_ptr_with_shapes(
                lazy,
                shapes,
                bump.is_immortal(),
            ));
        }
        let mut out = BumpVec::new(bump);
        for &p in parts {
            p.for_each_elem(shapes, bump, span, |e| {
                out.push(e);
                Ok(true)
            })?;
        }
        Self::normalize_set_in_place(out.into_mut_slice(), shapes, bump, span)
    }

    /// Returns `true` if `self` equals `other` under canonical TLA+ equality.
    #[inline]
    #[must_use]
    pub fn eq_val(self, other: Self, shapes: &ShapeTable) -> bool {
        if self.bitwise_eq(other) {
            return true;
        }
        let ta = self.tag();
        let tb = other.tag();
        if ta < FIRST_PTR_TAG && tb < FIRST_PTR_TAG {
            return false;
        }
        if ((self.header ^ other.header) & HEADER_EQ_MASK) == 0
            && matches!(ta, TAG_SEQ | TAG_RECORD)
            && self.len() == 2
        {
            let a = self.as_aval_slice();
            let b = other.as_aval_slice();
            if a[0].bitwise_eq(b[0]) && a[1].bitwise_eq(b[1]) {
                return true;
            }
        }
        self.eq_val_slow(other, shapes)
    }

    fn eq_val_slow(self, other: Self, shapes: &ShapeTable) -> bool {
        let ta = self.tag();
        let tb = other.tag();
        if ta == TAG_LAZY_SET || tb == TAG_LAZY_SET {
            if ta == TAG_LAZY_SET && tb == TAG_LAZY_SET {
                match (self.as_lazy_set(), other.as_lazy_set()) {
                    (ALazySet::Builtin(x), ALazySet::Builtin(y)) => return x == y,
                    (ALazySet::Subset(x), ALazySet::Subset(y))
                    | (ALazySet::Seq(x), ALazySet::Seq(y)) => return x.eq_val(*y, shapes),
                    (
                        ALazySet::FuncSet {
                            domain: d1,
                            codomain: r1,
                        },
                        ALazySet::FuncSet {
                            domain: d2,
                            codomain: r2,
                        },
                    ) => return d1.eq_val(*d2, shapes) && r1.eq_val(*r2, shapes),
                    _ => {}
                }
            }
            if self.is_finite() && other.is_finite() {
                let bump = Bump::with_capacity_bytes(4096);
                if let (Ok(ca), Ok(cb)) = (
                    self.to_canonical(&bump, shapes, Span::default()),
                    other.to_canonical(&bump, shapes, Span::default()),
                ) {
                    if ca.tag() == TAG_LAZY_SET || cb.tag() == TAG_LAZY_SET {
                        return false;
                    }
                    return ca.eq_val(cb, shapes);
                }
            }
            return false;
        }
        if ta != tb {
            return false;
        }
        match ta {
            TAG_INT_RANGE_BOX => self.as_int_range_box() == other.as_int_range_box(),
            TAG_SET | TAG_SEQ => {
                let a = self.as_aval_slice();
                let b = other.as_aval_slice();
                if a.len() != b.len() {
                    return false;
                }
                if self.is_all_immediate() && other.is_all_immediate() {
                    return a.iter().zip(b.iter()).all(|(x, y)| x.bitwise_eq(*y));
                }
                slice_eq(a, b, shapes)
            }
            TAG_RECORD | TAG_DENSE_ATOM_FUNC => {
                if ((self.header ^ other.header) & HEADER_EQ_MASK) != 0 {
                    return false;
                }
                let a = self.as_aval_slice();
                let b = other.as_aval_slice();
                if self.is_all_immediate() && other.is_all_immediate() {
                    a.iter().zip(b.iter()).all(|(x, y)| x.bitwise_eq(*y))
                } else {
                    slice_eq(a, b, shapes)
                }
            }
            TAG_SPARSE_ATOM_FUNC => {
                let a = self.as_sparse_atom_entries();
                let b = other.as_sparse_atom_entries();
                a.len() == b.len()
                    && a.iter()
                        .zip(b.iter())
                        .all(|((ka, va), (kb, vb))| ka == kb && va.eq_val(*vb, shapes))
            }
            TAG_DENSE_INT_FUNC => {
                let da = self.as_dense_int_func();
                let db = other.as_dense_int_func();
                if da.base != db.base || da.vals.len() != db.vals.len() {
                    return false;
                }
                if self.is_all_immediate() && other.is_all_immediate() {
                    da.vals
                        .iter()
                        .zip(db.vals.iter())
                        .all(|(x, y)| x.bitwise_eq(*y))
                } else {
                    slice_eq(da.vals, db.vals, shapes)
                }
            }
            TAG_FUNC => {
                let a = self.as_func_entries();
                let b = other.as_func_entries();
                a.len() == b.len()
                    && a.iter().zip(b.iter()).all(|((ka, va), (kb, vb))| {
                        ka.eq_val(*kb, shapes) && va.eq_val(*vb, shapes)
                    })
            }
            _ => false,
        }
    }

    /// Evaluates TLA+ semantic equality `self = other` with TLC error strictness
    /// on lazy/infinite sets (e.g., `[Nat -> {}] = {}` fails with `InfiniteSet`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if comparing an infinite/unenumerable lazy set
    /// where TLC raises an evaluation error.
    #[inline]
    pub fn tla_eq(self, other: Self, shapes: &ShapeTable, span: Span) -> EvalResult<bool> {
        if !self.has_lazy_set() && !other.has_lazy_set() {
            return Ok(self.eq_val(other, shapes));
        }
        self.tla_eq_slow(other, shapes, span)
    }

    /// Fast TLA+ equality against an immediate scalar (`Int`, `Bool`, `Str`, `Atom`),
    /// falling back to `tla_eq_slow` only when `self` carries a lazy/infinite set.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] when `self` is an infinite/unenumerable lazy set
    /// whose comparison with a scalar raises an evaluation error in TLC.
    #[inline]
    pub fn eq_scalar(self, scalar: Self, shapes: &ShapeTable, span: Span) -> EvalResult<bool> {
        if !self.has_lazy_set() {
            return Ok(self.bitwise_eq(scalar));
        }
        self.tla_eq_slow(scalar, shapes, span)
    }

    #[cold]
    fn tla_eq_slow(self, other: Self, shapes: &ShapeTable, span: Span) -> EvalResult<bool> {
        let ta = self.tag();
        let tb = other.tag();
        if ta == TAG_LAZY_SET || tb == TAG_LAZY_SET {
            return self.tla_eq_lazy(other, shapes, span);
        }
        if ta != tb {
            let both_sets = self.is_set_tag() && other.is_set_tag();
            let same_size_sets = both_sets && self.set_len_hint() == other.set_len_hint();
            if (!both_sets || same_size_sets)
                && (self.contains_infinite_lazy_set(shapes)
                    || other.contains_infinite_lazy_set(shapes))
            {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to compare infinite set".to_owned(),
                    },
                    span,
                ));
            }
            return Ok(false);
        }
        match ta {
            TAG_SET | TAG_SEQ => {
                Self::slice_tla_eq(self.as_aval_slice(), other.as_aval_slice(), shapes, span)
            }
            TAG_RECORD | TAG_DENSE_ATOM_FUNC => {
                if ((self.header ^ other.header) & HEADER_EQ_MASK) != 0 {
                    return Ok(false);
                }
                Self::slice_tla_eq(self.as_aval_slice(), other.as_aval_slice(), shapes, span)
            }
            TAG_SPARSE_ATOM_FUNC => {
                let a = self.as_sparse_atom_entries();
                let b = other.as_sparse_atom_entries();
                if a.len() != b.len() {
                    return Ok(false);
                }
                for ((ka, va), (kb, vb)) in a.iter().zip(b.iter()) {
                    if ka != kb || !va.tla_eq(*vb, shapes, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            TAG_DENSE_INT_FUNC => {
                let da = self.as_dense_int_func();
                let db = other.as_dense_int_func();
                if da.base != db.base {
                    return Ok(false);
                }
                Self::slice_tla_eq(da.vals, db.vals, shapes, span)
            }
            TAG_FUNC => {
                let a = self.as_func_entries();
                let b = other.as_func_entries();
                if a.len() != b.len() {
                    return Ok(false);
                }
                for ((ka, va), (kb, vb)) in a.iter().zip(b.iter()) {
                    if !ka.tla_eq(*kb, shapes, span)? || !va.tla_eq(*vb, shapes, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn slice_tla_eq(a: &[Self], b: &[Self], shapes: &ShapeTable, span: Span) -> EvalResult<bool> {
        if a.len() != b.len() {
            return Ok(false);
        }
        for (&x, &y) in a.iter().zip(b.iter()) {
            if !x.tla_eq(y, shapes, span)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn tla_eq_lazy(self, other: Self, shapes: &ShapeTable, span: Span) -> EvalResult<bool> {
        if self.tag() == TAG_LAZY_SET
            && other.tag() == TAG_LAZY_SET
            && let (ALazySet::Builtin(x), ALazySet::Builtin(y)) =
                (self.as_lazy_set(), other.as_lazy_set())
        {
            return match (x, y) {
                (a, b) if a == b => Ok(true),
                (BuiltinSet::Nat, BuiltinSet::Int) | (BuiltinSet::Int, BuiltinSet::Nat) => {
                    Ok(false)
                }
                _ => Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to compare infinite set".to_owned(),
                    },
                    span,
                )),
            };
        }
        if !self.is_set_tag() || !other.is_set_tag() {
            let is_infinite = |v: Self| {
                (v.tag() == TAG_LAZY_SET && !lazy_is_finite(v.as_lazy_set(), shapes))
                    || v.contains_infinite_lazy_set(shapes)
            };
            if is_infinite(self) || is_infinite(other) {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to compare infinite set".to_owned(),
                    },
                    span,
                ));
            }
            return Ok(false);
        }
        if self.tag() == TAG_LAZY_SET && other.tag() == TAG_LAZY_SET {
            match (self.as_lazy_set(), other.as_lazy_set()) {
                (ALazySet::Subset(a), ALazySet::Subset(b))
                | (ALazySet::Seq(a), ALazySet::Seq(b)) => return a.tla_eq(*b, shapes, span),
                (
                    ALazySet::FuncSet {
                        domain: d1,
                        codomain: r1,
                    },
                    ALazySet::FuncSet {
                        domain: d2,
                        codomain: r2,
                    },
                ) => return Ok(d1.tla_eq(*d2, shapes, span)? && r1.tla_eq(*r2, shapes, span)?),
                _ => {}
            }
        }
        let scratch = Bump::with_capacity_bytes(4096);
        if self.tag() == TAG_LAZY_SET
            && let ALazySet::Subset(base) = *self.as_lazy_set()
            && subset_base_exceeds_enum_limit(base, shapes, &scratch, span)?
        {
            return subset_gt24_eq_non_subset(base, other, shapes, &scratch, span);
        }
        if other.tag() == TAG_LAZY_SET
            && let ALazySet::Subset(base) = *other.as_lazy_set()
            && subset_base_exceeds_enum_limit(base, shapes, &scratch, span)?
        {
            return subset_gt24_eq_non_subset(base, self, shapes, &scratch, span);
        }
        let ca = self.to_canonical(&scratch, shapes, span)?;
        let cb = other.to_canonical(&scratch, shapes, span)?;
        if ca.has_lazy_set() || cb.has_lazy_set() {
            return ca.tla_eq_slow(cb, shapes, span);
        }
        Ok(ca.eq_val(cb, shapes))
    }

    /// Deterministic total ordering across all canonical [`AVal`]s.
    #[inline]
    #[must_use]
    pub fn cmp_val(self, other: Self, shapes: &ShapeTable) -> Ordering {
        if self.bitwise_eq(other) {
            return Ordering::Equal;
        }
        if self.is_immediate() && other.is_immediate() {
            return cmp_imm_val(self, other);
        }
        let ra = self.tag();
        let rb = other.tag();
        if ra != rb {
            return ra.cmp(&rb);
        }
        self.cmp_val_same_tag(other, shapes)
    }

    fn cmp_val_same_tag(self, other: Self, shapes: &ShapeTable) -> Ordering {
        match self.tag() {
            TAG_BOOL => (self.payload != 0).cmp(&(other.payload != 0)),
            TAG_INT => self.payload.cast_signed().cmp(&other.payload.cast_signed()),
            TAG_STR | TAG_ATOM => self.aux().cmp(&other.aux()),
            TAG_ATOM_SET | TAG_INT_SET | TAG_STR_SET => self.payload.cmp(&other.payload),
            TAG_INT_RANGE => self.as_int_range_inline().cmp(&other.as_int_range_inline()),
            TAG_INT_RANGE_BOX => self.as_int_range_box().cmp(&other.as_int_range_box()),
            TAG_SET | TAG_SEQ => slice_cmp(self.as_aval_slice(), other.as_aval_slice(), shapes),
            TAG_RECORD => {
                if self.aux() == other.aux() {
                    let a = self.as_aval_slice();
                    let b = other.as_aval_slice();
                    if self.is_all_immediate() && other.is_all_immediate() {
                        for (&x, &y) in a.iter().zip(b.iter()) {
                            let c = cmp_imm_val(x, y);
                            if c != Ordering::Equal {
                                return c;
                            }
                        }
                        return a.len().cmp(&b.len());
                    }
                    slice_cmp(a, b, shapes)
                } else {
                    shapes.with_fields(ShapeId(self.aux()), |fa| {
                        shapes.with_fields(ShapeId(other.aux()), |fb| {
                            let va = self.as_aval_slice();
                            let vb = other.as_aval_slice();
                            for ((ka, x), (kb, y)) in fa.iter().zip(va).zip(fb.iter().zip(vb)) {
                                let kc = ka.cmp(kb);
                                if kc != Ordering::Equal {
                                    return kc;
                                }
                                let vc = x.cmp_val(*y, shapes);
                                if vc != Ordering::Equal {
                                    return vc;
                                }
                            }
                            va.len().cmp(&vb.len())
                        })
                    })
                }
            }
            TAG_DENSE_ATOM_FUNC => self
                .aux()
                .cmp(&other.aux())
                .then_with(|| slice_cmp(self.as_aval_slice(), other.as_aval_slice(), shapes)),
            TAG_SPARSE_ATOM_FUNC => {
                let a = self.as_sparse_atom_entries();
                let b = other.as_sparse_atom_entries();
                for ((ka, va), (kb, vb)) in a.iter().zip(b.iter()) {
                    let c = ka.cmp(kb).then_with(|| va.cmp_val(*vb, shapes));
                    if c != Ordering::Equal {
                        return c;
                    }
                }
                a.len().cmp(&b.len())
            }
            TAG_DENSE_INT_FUNC => {
                let da = self.as_dense_int_func();
                let db = other.as_dense_int_func();
                da.base
                    .cmp(&db.base)
                    .then_with(|| slice_cmp(da.vals, db.vals, shapes))
            }
            TAG_FUNC => {
                let a = self.as_func_entries();
                let b = other.as_func_entries();
                for ((ka, va), (kb, vb)) in a.iter().zip(b.iter()) {
                    let c = ka
                        .cmp_val(*kb, shapes)
                        .then_with(|| va.cmp_val(*vb, shapes));
                    if c != Ordering::Equal {
                        return c;
                    }
                }
                a.len().cmp(&b.len())
            }
            TAG_LAZY_SET => lazy_cmp(self.as_lazy_set(), other.as_lazy_set(), shapes),
            _ => unreachable!("unknown AVal tag"),
        }
    }

    // -----------------------------------------------------------------------
    // Field access, function application, membership & set queries
    // -----------------------------------------------------------------------

    /// O(1) non-erroring record field lookup returning `None` if `self` is not a record or lacks `field`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub fn try_field_fast(self, field: StrId, shapes: &ShapeTable) -> Option<Self> {
        if self.tag() == TAG_RECORD {
            if let Some(off) =
                shapes.static_field_offset_fast(usize::from(self.aux()), usize::from(field.0))
            {
                return Some(self.as_aval_slice()[off]);
            }
            if let Some(off) = shapes.field_offset(ShapeId(self.aux()), field) {
                return Some(self.as_aval_slice()[off]);
            }
        }
        None
    }

    /// O(1) record field lookup `self.field`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a record or lacks `field`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn field_fast(self, field: StrId, shapes: &ShapeTable, span: Span) -> EvalResult<Self> {
        if let Some(v) = self.try_field_fast(field, shapes) {
            return Ok(v);
        }
        self.field_slow(field, shapes, span)
    }

    #[cold]
    #[inline(never)]
    fn field_slow(self, field: StrId, shapes: &ShapeTable, span: Span) -> EvalResult<Self> {
        match self.tag() {
            TAG_RECORD => {
                if let Some(off) = shapes.field_offset(ShapeId(self.aux()), field) {
                    Ok(self.as_aval_slice()[off])
                } else {
                    Err(err_eval_failure("Field not present in record", span))
                }
            }
            TAG_SEQ if self.len() == 0 => {
                Err(err_eval_failure("Field not present in empty record", span))
            }
            _ => Err(err_type_static(
                "Attempted field access on non-record value",
                span,
            )),
        }
    }

    /// Function/sequence/record application `self[key]`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a function or `key \notin DOMAIN self`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn apply_fast(self, key: Self, shapes: &ShapeTable, span: Span) -> EvalResult<Self> {
        match self.tag() {
            TAG_DENSE_ATOM_FUNC => {
                let vals = self.as_aval_slice();
                if key.tag() != TAG_ATOM {
                    Self::check_mismatched_lazy_key(key, !vals.is_empty(), shapes, span)?;
                    return Err(err_eval_failure("Key not in function domain", span));
                }
                let off = key.aux().wrapping_sub(self.aux());
                if usize::from(off) < vals.len() {
                    Ok(vals[usize::from(off)])
                } else {
                    Err(err_eval_failure("Atom key not in function domain", span))
                }
            }
            TAG_SEQ => {
                if key.tag() != TAG_INT {
                    return Err(err_type_static("Sequence index must be an integer", span));
                }
                let idx = key.payload.cast_signed();
                let items = self.as_aval_slice();
                if let Some(pos) = idx.checked_sub(1).and_then(|v| usize::try_from(v).ok())
                    && let Some(&v) = items.get(pos)
                {
                    return Ok(v);
                }
                Err(err_oob(idx, items.len(), span))
            }
            TAG_DENSE_INT_FUNC => {
                let df = self.as_dense_int_func();
                if key.tag() != TAG_INT {
                    Self::check_mismatched_lazy_key(key, !df.vals.is_empty(), shapes, span)?;
                    return Err(err_eval_failure("Key not in function domain", span));
                }
                let k = key.payload.cast_signed();
                if let Some(off) = k.checked_sub(df.base).and_then(|d| usize::try_from(d).ok())
                    && off < df.vals.len()
                {
                    return Ok(df.vals[off]);
                }
                Err(err_eval_failure("Integer key not in function domain", span))
            }
            _ => self.apply_other(key, shapes, span),
        }
    }

    /// Function/sequence application `self[idx]` for an unboxed integer key.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` cannot be indexed by `idx` or `idx \notin DOMAIN self`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn apply_int_fast(self, idx: i64, shapes: &ShapeTable, span: Span) -> EvalResult<Self> {
        match self.tag() {
            TAG_SEQ => {
                let items = self.as_aval_slice();
                if let Some(pos) = idx.checked_sub(1).and_then(|v| usize::try_from(v).ok())
                    && let Some(&v) = items.get(pos)
                {
                    return Ok(v);
                }
                Err(err_oob(idx, items.len(), span))
            }
            TAG_DENSE_INT_FUNC => {
                let df = self.as_dense_int_func();
                if let Some(off) = idx
                    .checked_sub(df.base)
                    .and_then(|d| usize::try_from(d).ok())
                    && off < df.vals.len()
                {
                    return Ok(df.vals[off]);
                }
                Err(err_eval_failure("Integer key not in function domain", span))
            }
            TAG_DENSE_ATOM_FUNC => Err(err_eval_failure("Key not in function domain", span)),
            _ => self.apply_other(Self::int(idx), shapes, span),
        }
    }

    /// Combined `key \in DOMAIN self` + `self[key]` lookup without double hashing or searching.
    ///
    /// Returns `Ok(Some(self[key]))` if `key \in DOMAIN self`, `Ok(None)` if `self` is a valid
    /// function/record/sequence without `key`, and `Err` if `self` is not a function value.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if `self` is not a function, record, or sequence.
    #[inline]
    pub fn get_opt(self, key: Self, shapes: &ShapeTable, span: Span) -> EvalResult<Option<Self>> {
        match self.tag() {
            TAG_SEQ => {
                let items = self.as_aval_slice();
                if key.tag() != TAG_INT {
                    Self::check_mismatched_lazy_key(key, !items.is_empty(), shapes, span)?;
                    return Ok(None);
                }
                let idx = key.payload.cast_signed();
                Ok(idx
                    .checked_sub(1)
                    .and_then(|v| usize::try_from(v).ok())
                    .and_then(|pos| items.get(pos).copied()))
            }
            TAG_DENSE_ATOM_FUNC => {
                let slice = self.as_aval_slice();
                if key.tag() != TAG_ATOM {
                    Self::check_mismatched_lazy_key(key, !slice.is_empty(), shapes, span)?;
                    return Ok(None);
                }
                let off = usize::from(key.aux().wrapping_sub(self.aux()));
                Ok(slice.get(off).copied())
            }
            TAG_SPARSE_ATOM_FUNC => {
                let entries = self.as_sparse_atom_entries();
                if key.tag() != TAG_ATOM {
                    Self::check_mismatched_lazy_key(key, !entries.is_empty(), shapes, span)?;
                    return Ok(None);
                }
                let aid = AtomId(key.aux());
                if entries.len() <= 8 {
                    Ok(entries.iter().find_map(|&(k, v)| (k == aid).then_some(v)))
                } else {
                    Ok(entries
                        .binary_search_by_key(&aid, |(k, _)| *k)
                        .ok()
                        .map(|pos| entries[pos].1))
                }
            }
            TAG_DENSE_INT_FUNC => {
                let df = self.as_dense_int_func();
                if key.tag() != TAG_INT {
                    Self::check_mismatched_lazy_key(key, !df.vals.is_empty(), shapes, span)?;
                    return Ok(None);
                }
                let k = key.payload.cast_signed();
                Ok(k.checked_sub(df.base)
                    .and_then(|d| usize::try_from(d).ok())
                    .and_then(|off| df.vals.get(off).copied()))
            }
            TAG_RECORD => {
                if key.tag() != TAG_STR {
                    Self::check_mismatched_lazy_key(
                        key,
                        !self.as_aval_slice().is_empty(),
                        shapes,
                        span,
                    )?;
                    return Ok(None);
                }
                Ok(self.try_field_fast(StrId(key.aux()), shapes))
            }
            TAG_FUNC => {
                let entries = self.as_func_entries();
                if !key.has_lazy_set() && !self.has_lazy_set() {
                    if entries.len() <= 6 {
                        Ok(func_linear_find(entries, key, shapes))
                    } else {
                        Ok(entries
                            .binary_search_by(|(k, _)| k.cmp_val(key, shapes))
                            .ok()
                            .map(|pos| entries[pos].1))
                    }
                } else {
                    Ok(func_find_lazy_idx(entries, key, shapes, span)?.map(|pos| entries[pos].1))
                }
            }
            _ => Err(err_type_static(
                "DOMAIN applied to non-function value",
                span,
            )),
        }
    }

    #[inline]
    #[allow(clippy::too_many_lines)]
    fn apply_other(self, key: Self, shapes: &ShapeTable, span: Span) -> EvalResult<Self> {
        match self.tag() {
            TAG_RECORD => {
                if key.tag() != TAG_STR {
                    Self::check_mismatched_lazy_key(
                        key,
                        !self.as_aval_slice().is_empty(),
                        shapes,
                        span,
                    )?;
                    return Err(err_eval_failure("Key not in record domain", span));
                }
                self.field_fast(StrId(key.aux()), shapes, span)
            }
            TAG_FUNC => {
                let entries = self.as_func_entries();
                if !key.has_lazy_set() && !self.has_lazy_set() {
                    if entries.len() <= 6 {
                        func_linear_find(entries, key, shapes)
                            .ok_or_else(|| err_eval_failure("Key not in function domain", span))
                    } else if let Ok(pos) =
                        entries.binary_search_by(|(k, _)| k.cmp_val(key, shapes))
                    {
                        Ok(entries[pos].1)
                    } else {
                        Err(err_eval_failure("Key not in function domain", span))
                    }
                } else if let Some(pos) = func_find_lazy_idx(entries, key, shapes, span)? {
                    Ok(entries[pos].1)
                } else {
                    Err(err_eval_failure("Key not in function domain", span))
                }
            }
            TAG_SPARSE_ATOM_FUNC => {
                let entries = self.as_sparse_atom_entries();
                if key.tag() != TAG_ATOM {
                    Self::check_mismatched_lazy_key(key, !entries.is_empty(), shapes, span)?;
                    return Err(err_eval_failure("Key not in function domain", span));
                }
                let aid = AtomId(key.aux());
                match entries.binary_search_by_key(&aid, |(k, _)| *k) {
                    Ok(pos) => Ok(entries[pos].1),
                    Err(_) => Err(err_eval_failure("Atom key not in function domain", span)),
                }
            }
            _ => Err(err_type_static(
                "Attempted to index a non-function value",
                span,
            )),
        }
    }

    /// 1-instruction check for `elem \in {str_0, ...}` where all `StrId.0 < 64`.
    #[inline]
    #[must_use]
    pub const fn in_str_set_mask(self, mask: u64) -> bool {
        self.tag() == TAG_STR && self.aux() < 64 && ((mask & (1u64 << self.aux())) != 0)
    }

    /// 1-instruction check for `elem \in {int_0, ...}` where all integers are in `0..64`.
    #[inline]
    #[must_use]
    pub const fn in_int_set_mask(self, mask: u64) -> bool {
        self.tag() == TAG_INT && self.payload < 64 && ((mask & (1u64 << self.payload)) != 0)
    }

    /// 1-instruction check for `elem \in {atom_0, ...}` where all `AtomId.0 < 64`.
    #[inline]
    #[must_use]
    pub const fn in_atom_set_mask(self, mask: u64) -> bool {
        self.tag() == TAG_ATOM && self.aux() < 64 && ((mask & (1u64 << self.aux())) != 0)
    }

    #[inline]
    fn contains_infinite_lazy_set(self, shapes: &ShapeTable) -> bool {
        if !self.has_lazy_set() {
            return false;
        }
        self.contains_infinite_lazy_set_slow(shapes)
    }

    #[cold]
    fn contains_infinite_lazy_set_slow(self, shapes: &ShapeTable) -> bool {
        match self.tag() {
            TAG_LAZY_SET => {
                let l = self.as_lazy_set();
                !lazy_is_finite(l, shapes) && !lazy_is_empty_cross(l, shapes)
            }
            TAG_SET | TAG_SEQ | TAG_RECORD | TAG_DENSE_ATOM_FUNC => self
                .as_aval_slice()
                .iter()
                .any(|v| v.contains_infinite_lazy_set(shapes)),
            TAG_SPARSE_ATOM_FUNC => self
                .as_sparse_atom_entries()
                .iter()
                .any(|(_, v)| v.contains_infinite_lazy_set(shapes)),
            TAG_DENSE_INT_FUNC => self
                .as_dense_int_func()
                .vals
                .iter()
                .any(|v| v.contains_infinite_lazy_set(shapes)),
            TAG_FUNC => self.as_func_entries().iter().any(|(k, v)| {
                k.contains_infinite_lazy_set(shapes) || v.contains_infinite_lazy_set(shapes)
            }),
            _ => false,
        }
    }

    #[cold]
    fn reject_infinite_lazy_elem(self, shapes: &ShapeTable, span: Span) -> EvalResult<bool> {
        if self.contains_infinite_lazy_set(shapes) {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to compare infinite set".to_owned(),
                },
                span,
            ));
        }
        Ok(false)
    }

    #[cold]
    fn validate_lazy_key(self, shapes: &ShapeTable, span: Span) -> EvalResult<()> {
        if self.contains_infinite_lazy_set(shapes) {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to compare infinite set".to_owned(),
                },
                span,
            ));
        }
        let _ = self.tla_eq(self, shapes, span)?;
        Ok(())
    }

    #[inline]
    fn check_mismatched_lazy_key(
        key: Self,
        non_empty: bool,
        shapes: &ShapeTable,
        span: Span,
    ) -> EvalResult<()> {
        if key.has_lazy_set() && non_empty {
            key.validate_lazy_key(shapes, span)?;
        }
        Ok(())
    }

    /// Fast `self \in {str_0, ...}` check with infinite lazy-set validation.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] if the set is non-empty and `self`
    /// is an infinite/unenumerable lazy set.
    #[inline]
    pub fn in_str_set_mask_checked(
        self,
        mask: u64,
        shapes: &ShapeTable,
        span: Span,
    ) -> EvalResult<bool> {
        if !self.has_lazy_set() {
            return Ok(self.in_str_set_mask(mask));
        }
        if mask != 0 {
            self.reject_infinite_lazy_elem(shapes, span)
        } else {
            Ok(false)
        }
    }

    /// Fast `self \in {int_0, ...}` check with infinite lazy-set validation.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] if the set is non-empty and `self`
    /// is an infinite/unenumerable lazy set.
    #[inline]
    pub fn in_int_set_mask_checked(
        self,
        mask: u64,
        shapes: &ShapeTable,
        span: Span,
    ) -> EvalResult<bool> {
        if !self.has_lazy_set() {
            return Ok(self.in_int_set_mask(mask));
        }
        if mask != 0 {
            self.reject_infinite_lazy_elem(shapes, span)
        } else {
            Ok(false)
        }
    }

    /// Fast `self \in {atom_0, ...}` check with infinite lazy-set validation.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] if the set is non-empty and `self`
    /// is an infinite/unenumerable lazy set.
    #[inline]
    pub fn in_atom_set_mask_checked(
        self,
        mask: u64,
        shapes: &ShapeTable,
        span: Span,
    ) -> EvalResult<bool> {
        if !self.has_lazy_set() {
            return Ok(self.in_atom_set_mask(mask));
        }
        if mask != 0 {
            self.reject_infinite_lazy_elem(shapes, span)
        } else {
            Ok(false)
        }
    }

    /// Direct `self \in Nat` check without allocating an [`ALazySet`].
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if `self` is not an integer.
    #[inline]
    pub fn in_nat_fast(self, span: Span) -> EvalResult<bool> {
        if self.tag() == TAG_INT {
            Ok(self.payload.cast_signed() >= 0)
        } else {
            Err(err_type_static(
                "Attempted to check if a non-integer value is an element of Nat.",
                span,
            ))
        }
    }

    /// Direct `self \in Int` check without allocating an [`ALazySet`].
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if `self` is not an integer.
    #[inline]
    pub fn in_int_fast(self, span: Span) -> EvalResult<bool> {
        if self.tag() == TAG_INT {
            Ok(true)
        } else {
            Err(err_type_static(
                "Attempted to check if a non-integer value is an element of Int.",
                span,
            ))
        }
    }

    /// Direct `self \in STRING` check without allocating an [`ALazySet`].
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if `self` is not a string.
    #[inline]
    pub fn in_str_fast(self, span: Span) -> EvalResult<bool> {
        if self.tag() == TAG_STR {
            Ok(true)
        } else {
            Err(err_type_static(
                "Attempted to check if a non-string value is an element of STRING.",
                span,
            ))
        }
    }

    /// Direct `self \in [domain -> codomain]` check without allocating an [`ALazySet`].
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `domain`/`codomain` are not sets or membership checks fail.
    #[inline]
    pub fn in_func_set_fast(
        self,
        domain: Self,
        codomain: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<bool> {
        domain.ensure_is_set(span)?;
        codomain.ensure_is_set(span)?;
        func_set_contains(domain, codomain, self, shapes, bump, span)
    }

    /// Direct `self \in [f1 : S1, ...]` check with pre-resolved `ShapeId` and sorted `field_sets`.
    ///
    /// Validates `ensure_is_set` on every field set before checking `self`'s tag/shape
    /// so TLA+ evaluation strictness matches explicit record-set construction.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if any field set is not a set or element checks fail.
    #[inline]
    pub fn in_record_set_shape(
        self,
        shape: ShapeId,
        field_sets: &[Self],
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<bool> {
        for &fs in field_sets {
            fs.ensure_is_set(span)?;
        }
        if field_sets.is_empty() {
            return if self.tag() == TAG_SEQ && self.len() == 0 {
                Ok(true)
            } else if self.tag() == TAG_RECORD {
                Ok(self.as_aval_slice().is_empty())
            } else {
                Err(err_type_static(
                    "Attempted to check if non-record is in set of records",
                    span,
                ))
            };
        }
        if self.tag() == TAG_SEQ && self.len() == 0 {
            return Ok(false);
        }
        if self.tag() != TAG_RECORD {
            return Err(err_type_static(
                "Attempted to check if non-record is in set of records",
                span,
            ));
        }
        if self.aux() != shape.0 {
            return Ok(false);
        }
        let vals = self.as_aval_slice();
        if vals.len() != field_sets.len() {
            return Ok(false);
        }
        for (&fv, &fs) in vals.iter().zip(field_sets.iter()) {
            if !fs.contains_fast(fv, shapes, bump, span)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Evaluates `elem \in self`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a set or if `Nat`/`Int`/`STRING`
    /// type checks fail on `elem`.
    #[inline]
    pub fn contains_fast(
        self,
        elem: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<bool> {
        match self.tag() {
            TAG_ATOM_SET => elem.in_atom_set_mask_checked(self.payload, shapes, span),
            TAG_INT_SET => elem.in_int_set_mask_checked(self.payload, shapes, span),
            TAG_STR_SET => elem.in_str_set_mask_checked(self.payload, shapes, span),
            TAG_INT_RANGE => {
                let (lo, hi) = self.as_int_range_inline();
                if elem.tag() != TAG_INT {
                    if lo <= hi && elem.has_lazy_set() {
                        return elem.reject_infinite_lazy_elem(shapes, span);
                    }
                    return Ok(false);
                }
                let n = elem.payload.cast_signed();
                Ok(n >= lo && n <= hi)
            }
            TAG_INT_RANGE_BOX => {
                let (lo, hi) = self.as_int_range_box();
                if elem.tag() != TAG_INT {
                    if lo <= hi && elem.has_lazy_set() {
                        return elem.reject_infinite_lazy_elem(shapes, span);
                    }
                    return Ok(false);
                }
                let n = elem.payload.cast_signed();
                Ok(n >= lo && n <= hi)
            }
            TAG_SET => {
                let items = self.as_aval_slice();
                if elem.has_lazy_set() || self.has_lazy_set() {
                    for &it in items {
                        if it.tla_eq(elem, shapes, span)? {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                } else if items.len() <= 8 {
                    for &it in items {
                        if it.eq_val(elem, shapes) {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                } else {
                    Ok(items
                        .binary_search_by(|it| it.cmp_val(elem, shapes))
                        .is_ok())
                }
            }
            TAG_LAZY_SET => self.lazy_contains(elem, shapes, bump, span),
            _ => Err(err_type_static(
                "Right-hand side of \\in must be a set",
                span,
            )),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lazy_contains(
        self,
        elem: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<bool> {
        match *self.as_lazy_set() {
            ALazySet::Builtin(BuiltinSet::Nat) => elem.in_nat_fast(span),
            ALazySet::Builtin(BuiltinSet::Int) => elem.in_int_fast(span),
            ALazySet::Builtin(BuiltinSet::Str) => elem.in_str_fast(span),
            ALazySet::FuncSet { domain, codomain } => {
                func_set_contains(domain, codomain, elem, shapes, bump, span)
            }
            ALazySet::RecordSet { shape, fields } => {
                record_set_contains(shape, fields, elem, shapes, bump, span)
            }
            ALazySet::Subset(base) => elem.is_subset_of(base, shapes, bump, span),
            ALazySet::Seq(base) => {
                if elem.tag() != TAG_SEQ {
                    return Err(err_type_static(
                        "Attempted to check if non-sequence is in Seq(...)",
                        span,
                    ));
                }
                for &x in elem.as_aval_slice() {
                    if !base.contains_fast(x, shapes, bump, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            ALazySet::Union(parts) => {
                let mut first_err: Option<EvalError> = None;
                for &p in parts {
                    match p.contains_fast(elem, shapes, bump, span) {
                        Ok(true) => return Ok(true),
                        Ok(false) => {}
                        Err(err) => {
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                        }
                    }
                }
                if let Some(err) = first_err {
                    Err(err)
                } else {
                    Ok(false)
                }
            }
            ALazySet::Intersect(parts) => {
                for &p in parts {
                    if !p.contains_fast(elem, shapes, bump, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            ALazySet::Diff(lhs, rhs) => Ok(lhs.contains_fast(elem, shapes, bump, span)?
                && !rhs.contains_fast(elem, shapes, bump, span)?),
            ALazySet::Cross(sets) => {
                if matches!(
                    elem.tag(),
                    TAG_DENSE_ATOM_FUNC | TAG_SPARSE_ATOM_FUNC | TAG_DENSE_INT_FUNC | TAG_FUNC
                ) {
                    return Ok(false);
                }
                if elem.tag() != TAG_SEQ {
                    return Err(err_type_static(
                        "Attempted to check if non-tuple is in Cartesian product",
                        span,
                    ));
                }
                let items = elem.as_aval_slice();
                if items.len() != sets.len() {
                    return Ok(false);
                }
                for (&it, &s) in items.iter().zip(sets.iter()) {
                    if !s.contains_fast(it, shapes, bump, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
    }

    // -----------------------------------------------------------------------
    // Set / Sequence / Function Queries & Constructors
    // -----------------------------------------------------------------------

    /// Ensures `self` is a set value.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if not a set.
    #[inline]
    pub fn ensure_is_set(self, span: Span) -> EvalResult<()> {
        if self.is_set_tag() {
            Ok(())
        } else {
            Err(err_type_static("Expected a set value", span))
        }
    }

    /// Ensures `self` is a function, record, or sequence value.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if `self` has no function domain.
    #[inline]
    pub fn ensure_is_func(self, span: Span) -> EvalResult<()> {
        if matches!(
            self.tag(),
            TAG_SEQ
                | TAG_RECORD
                | TAG_DENSE_ATOM_FUNC
                | TAG_SPARSE_ATOM_FUNC
                | TAG_DENSE_INT_FUNC
                | TAG_FUNC
        ) {
            Ok(())
        } else {
            Err(err_type_static(
                "DOMAIN applied to non-function value",
                span,
            ))
        }
    }

    #[inline]
    const fn is_set_tag(self) -> bool {
        matches!(
            self.tag(),
            TAG_ATOM_SET
                | TAG_INT_SET
                | TAG_STR_SET
                | TAG_INT_RANGE
                | TAG_INT_RANGE_BOX
                | TAG_SET
                | TAG_LAZY_SET
        )
    }

    /// Returns `true` if this value is a finite set (including finite `LazySet`s).
    #[inline]
    #[must_use]
    pub const fn is_finite(self) -> bool {
        match self.tag() {
            TAG_ATOM_SET | TAG_INT_SET | TAG_STR_SET | TAG_INT_RANGE | TAG_INT_RANGE_BOX
            | TAG_SET => true,
            TAG_LAZY_SET => (self.flags() & FLAG_LAZY_FINITE) != 0,
            _ => false,
        }
    }

    /// Evaluates `IsFiniteSet(self)` with TLC error strictness on undecidable
    /// infinite intersections/differences (e.g. `Nat \cap STRING`, `Nat \ Int`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a set or is an infinite intersection/difference
    /// whose finiteness TLC refuses to decide.
    pub fn is_finite_set(self, shapes: &ShapeTable, span: Span) -> EvalResult<bool> {
        self.ensure_is_set(span)?;
        if self.tag() == TAG_LAZY_SET {
            match *self.as_lazy_set() {
                ALazySet::Intersect(parts)
                    if !parts.iter().any(|p| {
                        p.is_finite()
                            || (p.tag() == TAG_LAZY_SET
                                && lazy_is_empty_cross(p.as_lazy_set(), shapes))
                    }) =>
                {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message:
                                "Attempted to check if intersection of infinite sets is finite"
                                    .to_owned(),
                        },
                        span,
                    ));
                }
                ALazySet::Diff(lhs, rhs) if !lhs.is_finite() && !rhs.is_finite() => {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Attempted to check if difference of infinite sets is finite"
                                .to_owned(),
                        },
                        span,
                    ));
                }
                _ => {}
            }
        }
        Ok(self.is_finite())
    }

    /// Returns `true` if `self` represents the empty set `{}`.
    #[inline]
    #[must_use]
    pub fn is_empty_set(self, shapes: &ShapeTable) -> bool {
        match self.tag() {
            TAG_ATOM_SET => self.payload == 0,
            TAG_LAZY_SET if self.is_finite() => match self.as_lazy_set() {
                ALazySet::RecordSet { fields, .. } => {
                    fields.iter().any(|(_, s)| s.is_empty_set(shapes))
                }
                ALazySet::FuncSet { domain, codomain } => {
                    !domain.is_empty_set(shapes) && codomain.is_empty_set(shapes)
                }
                ALazySet::Union(parts) => parts.iter().all(|p| p.is_empty_set(shapes)),
                ALazySet::Cross(parts) => parts.iter().any(|p| p.is_empty_set(shapes)),
                ALazySet::Intersect(_) | ALazySet::Diff(_, _) => {
                    let bump = Bump::with_capacity_bytes(2048);
                    let mut empty = true;
                    match self.for_each_elem(shapes, &bump, Span::default(), |_| {
                        empty = false;
                        Ok(false)
                    }) {
                        Ok(_) => empty,
                        Err(_) => false,
                    }
                }
                ALazySet::Subset(_) | ALazySet::Seq(_) | ALazySet::Builtin(_) => false,
            },
            _ => false,
        }
    }

    /// Returns an exact element count when available in O(1), or `None` for lazy sets.
    #[inline]
    #[must_use]
    pub fn set_len_hint(self) -> Option<usize> {
        match self.tag() {
            TAG_ATOM_SET | TAG_INT_SET | TAG_STR_SET => Some(self.payload.count_ones() as usize),
            TAG_INT_RANGE => {
                let (lo, hi) = self.as_int_range_inline();
                usize::try_from(hi - lo + 1).ok()
            }
            TAG_INT_RANGE_BOX => {
                let (lo, hi) = self.as_int_range_box();
                hi.checked_sub(lo)
                    .and_then(|d| d.checked_add(1))
                    .and_then(|n| usize::try_from(n).ok())
            }
            TAG_SET => Some(self.len()),
            _ => None,
        }
    }

    /// Canonical `lo..hi` integer range constructor.
    ///
    /// # Panics
    ///
    /// Never panics for validated small ranges (`0 <= lo <= hi < 64`).
    #[inline]
    #[must_use]
    pub fn make_int_range(lo: i64, hi: i64, bump: &'a Bump) -> Self {
        if lo > hi {
            return Self::empty_set();
        }
        if lo >= 0 && hi < 64 {
            let count = u32::try_from(hi - lo + 1).expect("0..64 count <= 64");
            let unshifted = if count == 64 {
                u64::MAX
            } else {
                (1u64 << count) - 1
            };
            let mask = unshifted << u32::try_from(lo).expect("lo in 0..64");
            return Self::int_set(mask);
        }
        if lo == hi {
            let slice = bump.alloc_slice_copy(&[Self::int(lo)]);
            return Self::set_raw(slice, bump.is_immortal());
        }
        if let (Ok(lo32), Ok(hi32)) = (i32::try_from(lo), i32::try_from(hi)) {
            let packed = (u64::from(hi32.cast_unsigned()) << 32) | u64::from(lo32.cast_unsigned());
            return Self::from_parts(TAG_INT_RANGE, FLAG_IMMORTAL | FLAG_NO_ATOMS, 0, 0, packed);
        }
        let boxed = bump.alloc_one((lo, hi));
        let flags = (if bump.is_immortal() { FLAG_IMMORTAL } else { 0 }) | FLAG_NO_ATOMS;
        Self::from_parts(
            TAG_INT_RANGE_BOX,
            flags,
            0,
            0,
            std::ptr::from_ref(boxed) as usize as u64,
        )
    }

    /// Normalizes a slice of elements into the canonical finite set representation.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] if an element is an infinite lazy set.
    pub fn make_set(
        items: &[Self],
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        if items.is_empty() {
            return Ok(Self::empty_set());
        }
        let work = bump.alloc_mut_slice_copy(items);
        Self::normalize_set_in_place(work, shapes, bump, span)
    }

    /// Normalizes an already bump-allocated mutable slice into the canonical set `AVal`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] if any element contains an infinite `LazySet`.
    fn normalize_set_in_place(
        work: &'a mut [Self],
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        if work.is_empty() {
            return Ok(Self::empty_set());
        }
        for item in work.iter_mut() {
            if item.has_lazy_set() {
                *item = item.canonicalize_finite_lazy_sets(bump, shapes, span)?;
            }
        }
        if work.len() >= 2 && work.iter().any(|it| it.has_lazy_set()) {
            return Self::normalize_set_lazy_in_place(work, shapes, bump, span);
        }
        if work.len() == 1 {
            return Ok(Self::canonicalize_sorted_unique_set(work, bump));
        }
        match work[0].tag() {
            TAG_ATOM if work[0].aux() < 64 => {
                let mut mask = 0u64;
                let mut ok = true;
                for &it in work.iter() {
                    if it.tag() == TAG_ATOM && it.aux() < 64 {
                        mask |= 1u64 << it.aux();
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return Ok(Self::atom_set(mask));
                }
            }
            TAG_INT if work[0].payload < 64 => {
                let mut mask = 0u64;
                let mut ok = true;
                for &it in work.iter() {
                    if it.tag() == TAG_INT && it.payload < 64 {
                        mask |= 1u64 << it.payload;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return Ok(Self::int_set(mask));
                }
            }
            TAG_STR if work[0].aux() < 64 => {
                let mut mask = 0u64;
                let mut ok = true;
                for &it in work.iter() {
                    if it.tag() == TAG_STR && it.aux() < 64 {
                        mask |= 1u64 << it.aux();
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return Ok(Self::str_set(mask));
                }
            }
            _ => {}
        }

        if work
            .windows(2)
            .all(|w| w[0].cmp_val(w[1], shapes) == Ordering::Less)
        {
            return Ok(Self::canonicalize_sorted_unique_set(work, bump));
        }
        if work.len() <= 12 {
            for i in 1..work.len() {
                let mut j = i;
                while j > 0 && work[j - 1].cmp_val(work[j], shapes) == Ordering::Greater {
                    work.swap(j - 1, j);
                    j -= 1;
                }
            }
        } else {
            work.sort_unstable_by(|a, b| a.cmp_val(*b, shapes));
        }
        let mut uniq = 0usize;
        for i in 0..work.len() {
            if uniq == 0 || !work[uniq - 1].eq_val(work[i], shapes) {
                work[uniq] = work[i];
                uniq += 1;
            }
        }
        let slice = &work[..uniq];
        Ok(Self::canonicalize_sorted_unique_set(slice, bump))
    }

    #[cold]
    fn normalize_set_lazy_in_place(
        work: &'a mut [Self],
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        let mut unique: BumpVec<'a, Self> = BumpVec::with_capacity(bump, work.len());
        for &item in work.iter() {
            let mut dup = false;
            for &prev in &*unique.as_mut_slice() {
                if prev.tla_eq(item, shapes, span)? {
                    dup = true;
                    break;
                }
            }
            if !dup {
                unique.push(item);
            }
        }
        let slice = unique.into_mut_slice();
        if slice.len() > 1 {
            slice.sort_unstable_by(|a, b| a.cmp_val(*b, shapes));
        }
        Ok(Self::canonicalize_sorted_unique_set(slice, bump))
    }

    /// Consumes a [`BumpVec`] allocated in `work.arena()`, normalizing its elements
    /// in place into the canonical set `AVal`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] if any element contains an infinite `LazySet`.
    #[inline]
    pub fn normalize_set_vec(
        work: BumpVec<'a, Self>,
        shapes: &ShapeTable,
        span: Span,
    ) -> EvalResult<Self> {
        let bump = work.arena();
        Self::normalize_set_in_place(work.into_mut_slice(), shapes, bump, span)
    }

    /// Canonicalizes a pre-sorted, deduplicated slice of elements into the most compact set representation.
    #[must_use]
    fn canonicalize_sorted_unique_set(slice: &'a [Self], bump: &'a Bump) -> Self {
        if slice.is_empty() {
            return Self::empty_set();
        }
        let t0 = slice[0].tag();
        let t_last = slice[slice.len() - 1].tag();
        if t0 != t_last || t0 >= TAG_SET {
            return Self::set_raw(slice, bump.is_immortal());
        }
        match t0 {
            TAG_ATOM if slice[slice.len() - 1].aux() < 64 => {
                let mut mask = 0u64;
                for &it in slice {
                    mask |= 1u64 << it.aux();
                }
                Self::atom_set(mask)
            }
            TAG_STR if slice[slice.len() - 1].aux() < 64 => {
                let mut mask = 0u64;
                for &it in slice {
                    mask |= 1u64 << it.aux();
                }
                Self::str_set(mask)
            }
            TAG_INT => {
                let first = slice[0].payload.cast_signed();
                let last = slice[slice.len() - 1].payload.cast_signed();
                if first >= 0 && last < 64 {
                    let mut mask = 0u64;
                    for &it in slice {
                        mask |= 1u64 << it.payload;
                    }
                    return Self::int_set(mask);
                }
                if slice.len() >= 2
                    && let Some(span_len) = last.checked_sub(first).and_then(|d| d.checked_add(1))
                    && usize::try_from(span_len).ok() == Some(slice.len())
                {
                    return Self::make_int_range(first, last, bump);
                }
                Self::set_raw(slice, bump.is_immortal())
            }
            _ => Self::set_raw(slice, bump.is_immortal()),
        }
    }

    /// Consumes a pre-sorted, deduplicated [`BumpVec`] of elements allocated in
    /// `slice.arena()` and returns the most compact canonical set representation.
    #[inline]
    #[must_use]
    pub fn canonicalize_sorted_unique_set_vec(slice: BumpVec<'a, Self>) -> Self {
        let bump = slice.arena();
        Self::canonicalize_sorted_unique_set(slice.into_slice(), bump)
    }

    /// Constructs a canonical function (`Seq`, `Record`, `DenseAtomFunc`, `SparseAtomFunc`,
    /// `DenseIntFunc`, or general `Func`) from `(key, val)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] if any key contains an infinite lazy set.
    pub fn make_func(
        pairs: &[(Self, Self)],
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        if pairs.is_empty() {
            return Ok(Self::empty_seq());
        }
        let work = bump.alloc_mut_slice_copy(pairs);
        Self::normalize_func_in_place(work, shapes, bump, span)
    }

    fn canonicalize_sorted_unique_func(
        pairs: &'a [(Self, Self)],
        shapes: &ShapeTable,
        bump: &'a Bump,
    ) -> Self {
        if pairs.is_empty() {
            return Self::empty_seq();
        }
        let k0 = pairs[0].0.tag();
        let k_last = pairs[pairs.len() - 1].0.tag();
        if k0 != k_last || k0 >= TAG_SET {
            return Self::general_func(pairs, bump.is_immortal());
        }
        match k0 {
            TAG_INT => {
                let first = pairs[0].0.payload.cast_signed();
                let last = pairs[pairs.len() - 1].0.payload.cast_signed();
                if let Some(span_len) = last.checked_sub(first).and_then(|d| d.checked_add(1))
                    && usize::try_from(span_len).ok() == Some(pairs.len())
                {
                    let vals = bump.alloc_from_iter_len(pairs.len(), pairs.iter().map(|(_, v)| *v));
                    return Self::dense_int_func(first, vals, bump);
                }
                Self::general_func(pairs, bump.is_immortal())
            }
            TAG_STR => {
                let mut fids_stack = [StrId(0); 32];
                let shape = if pairs.len() <= 32 {
                    for (slot, (k, _)) in fids_stack.iter_mut().zip(pairs.iter()) {
                        *slot = StrId(k.aux());
                    }
                    shapes.intern_sorted(&fids_stack[..pairs.len()])
                } else {
                    let fids: Vec<StrId> = pairs.iter().map(|(k, _)| StrId(k.aux())).collect();
                    shapes.intern_sorted(&fids)
                };
                let vals = bump.alloc_from_iter_len(pairs.len(), pairs.iter().map(|(_, v)| *v));
                Self::from_record_slice(shape, vals, bump.is_immortal())
            }
            TAG_ATOM => {
                let first = pairs[0].0.aux();
                let last = pairs[pairs.len() - 1].0.aux();
                if usize::from(last - first) + 1 == pairs.len() {
                    let vals = bump.alloc_from_iter_len(pairs.len(), pairs.iter().map(|(_, v)| *v));
                    return Self::dense_atom_func(AtomId(first), vals, bump.is_immortal());
                }
                let atom_pairs = bump.alloc_from_iter_len(
                    pairs.len(),
                    pairs.iter().map(|(k, v)| (AtomId(k.aux()), *v)),
                );
                Self::sparse_atom_func(atom_pairs, bump.is_immortal())
            }
            _ => Self::general_func(pairs, bump.is_immortal()),
        }
    }

    /// Normalizes a mutable bump-allocated pair slice into the canonical function `AVal`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] if any key contains an infinite lazy set.
    fn normalize_func_in_place(
        work: &'a mut [(Self, Self)],
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        if work.is_empty() {
            return Ok(Self::empty_seq());
        }
        for (k, _) in work.iter_mut() {
            if k.has_lazy_set() {
                *k = k.canonicalize_finite_lazy_sets(bump, shapes, span)?;
            }
        }
        if work.len() >= 2 && work.iter().any(|(k, _)| k.has_lazy_set()) {
            let mut checked: BumpVec<'a, (Self, Self)> = BumpVec::with_capacity(bump, work.len());
            for &(k, v) in work.iter() {
                let mut dup = false;
                for &(ek, _) in &*checked.as_mut_slice() {
                    if ek.tla_eq(k, shapes, span)? {
                        dup = true;
                        break;
                    }
                }
                if !dup {
                    checked.push((k, v));
                }
            }
            let slice = checked.into_mut_slice();
            if slice.len() > 1 {
                slice.sort_unstable_by(|(a, _), (b, _)| a.cmp_val(*b, shapes));
            }
            return Ok(Self::canonicalize_sorted_unique_func(slice, shapes, bump));
        }
        work.sort_unstable_by(|(a, _), (b, _)| a.cmp_val(*b, shapes));
        let mut uniq = 0usize;
        for i in 0..work.len() {
            if uniq == 0 || !work[uniq - 1].0.eq_val(work[i].0, shapes) {
                work[uniq] = work[i];
                uniq += 1;
            }
        }
        Ok(Self::canonicalize_sorted_unique_func(
            &work[..uniq],
            shapes,
            bump,
        ))
    }

    /// Consumes a [`BumpVec`] allocated in `work.arena()`, normalizing its pairs
    /// in place into the canonical function `AVal`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] if any key contains an infinite lazy set.
    #[inline]
    pub fn normalize_func_vec(
        work: BumpVec<'a, (Self, Self)>,
        shapes: &ShapeTable,
        span: Span,
    ) -> EvalResult<Self> {
        let bump = work.arena();
        Self::normalize_func_in_place(work.into_mut_slice(), shapes, bump, span)
    }

    /// Fast constructor for `[x \in S |-> ...]` when `pairs` is already strictly sorted &
    /// deduplicated in canonical `cmp_val` key order with no lazy-set keys.
    #[inline]
    #[must_use]
    fn finish_func_from_sorted_unique_pairs(
        pairs: &'a [(Self, Self)],
        shapes: &ShapeTable,
        bump: &'a Bump,
    ) -> Self {
        Self::canonicalize_sorted_unique_func(pairs, shapes, bump)
    }

    /// Consumes a sorted, deduplicated [`BumpVec`] allocated in `pairs.arena()` and returns
    /// the canonical function `AVal`.
    #[inline]
    #[must_use]
    pub fn finish_func_from_sorted_unique_vec(
        pairs: BumpVec<'a, (Self, Self)>,
        shapes: &ShapeTable,
    ) -> Self {
        let bump = pairs.arena();
        Self::finish_func_from_sorted_unique_pairs(pairs.into_slice(), shapes, bump)
    }

    /// Fast constructor for `[x \in domain |-> val(x)]` when enumerating `domain` directly.
    ///
    /// Handles contiguous `AtomSet`, `IntRange(1, n)`, `IntSet`, `StrSet`, and canonical
    /// `TAG_SET` directly without re-sorting, falling back cleanly otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if normalizing general keys fails.
    fn finish_func_from_ordered_pairs(
        work: &'a mut [(Self, Self)],
        domain_hint: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        if work.is_empty() {
            return Ok(Self::empty_seq());
        }
        match domain_hint.tag() {
            TAG_ATOM_SET => {
                let mask = domain_hint.payload;
                let base = u16::try_from(mask.trailing_zeros()).unwrap_or(0);
                let shifted = mask >> base;
                let is_contig = mask != 0 && (shifted & shifted.wrapping_add(1)) == 0;
                if is_contig && usize::try_from(mask.count_ones()).ok() == Some(work.len()) {
                    let vals = bump.alloc_from_iter_len(work.len(), work.iter().map(|(_, v)| *v));
                    return Ok(Self::dense_atom_func(
                        AtomId(base),
                        vals,
                        bump.is_immortal(),
                    ));
                }
                let atom_pairs = bump.alloc_from_iter_len(
                    work.len(),
                    work.iter().map(|(k, v)| (AtomId(k.aux()), *v)),
                );
                return Ok(Self::sparse_atom_func(atom_pairs, bump.is_immortal()));
            }
            TAG_INT_SET => {
                let mask = domain_hint.payload;
                let base = i64::from(mask.trailing_zeros());
                let shifted = mask >> u32::try_from(base).unwrap_or(0);
                let is_contig = mask != 0 && (shifted & shifted.wrapping_add(1)) == 0;
                if is_contig && usize::try_from(mask.count_ones()).ok() == Some(work.len()) {
                    let vals = bump.alloc_from_iter_len(work.len(), work.iter().map(|(_, v)| *v));
                    return Ok(Self::dense_int_func(base, vals, bump));
                }
                return Ok(Self::general_func(work, bump.is_immortal()));
            }
            TAG_INT_RANGE | TAG_INT_RANGE_BOX => {
                let (lo, _) = if domain_hint.tag() == TAG_INT_RANGE {
                    domain_hint.as_int_range_inline()
                } else {
                    domain_hint.as_int_range_box()
                };
                let vals = bump.alloc_from_iter_len(work.len(), work.iter().map(|(_, v)| *v));
                return Ok(Self::dense_int_func(lo, vals, bump));
            }
            TAG_STR_SET | TAG_SET => {
                return Ok(Self::canonicalize_sorted_unique_func(work, shapes, bump));
            }
            _ => {}
        }
        Self::normalize_func_in_place(work, shapes, bump, span)
    }

    /// Consumes a [`BumpVec`] allocated in `work.arena()`, finishing `[x \in domain |-> val(x)]`
    /// using `domain_hint` to skip sorting/dedup when domain enumeration order is already canonical.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if normalizing general keys fails.
    #[inline]
    pub fn finish_func_from_ordered_vec(
        work: BumpVec<'a, (Self, Self)>,
        domain_hint: Self,
        shapes: &ShapeTable,
        span: Span,
    ) -> EvalResult<Self> {
        let bump = work.arena();
        Self::finish_func_from_ordered_pairs(work.into_mut_slice(), domain_hint, shapes, bump, span)
    }

    /// Lazy `[domain -> codomain]` constructor.
    #[inline]
    #[must_use]
    pub fn make_func_set(
        domain: Self,
        codomain: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
    ) -> Self {
        let lazy = bump.alloc_one(ALazySet::FuncSet { domain, codomain });
        Self::lazy_set_ptr_with_shapes(lazy, shapes, bump.is_immortal())
    }

    /// Lazy record set `[f1 : S1, ...]` constructor with a pre-interned [`ShapeId`].
    ///
    /// Caller must ensure `fields` is non-empty, deduplicated, in source declaration
    /// order, and its sorted `StrId` key set matches `shape`.
    #[inline]
    #[must_use]
    pub fn make_record_set_with_shape(
        shape: ShapeId,
        fields: &[(StrId, Self)],
        bump: &'a Bump,
    ) -> Self {
        let buf = bump.alloc_mut_slice_copy(fields);
        if !record_fields_sorted(buf) && all_non_lazy_finite(buf) {
            buf.sort_unstable_by_key(|(k, _)| *k);
        }
        let lazy = bump.alloc_one(ALazySet::RecordSet {
            shape: Some(shape),
            fields: buf,
        });
        Self::lazy_set_ptr(lazy, bump.is_immortal())
    }

    /// Lazy record set `[f1 : S1, ...]` constructor preserving source declaration
    /// order while deduplicating repeated field names (canonicalizing all-concrete
    /// finite field sets so `for_each_elem` streams canonically).
    #[must_use]
    pub fn make_record_set(fields: &[(StrId, Self)], bump: &'a Bump) -> Self {
        let buf = bump.alloc_mut_slice_copy(fields);
        let mut uniq = 0usize;
        for i in 0..buf.len() {
            let k = buf[i].0;
            if !buf[..uniq].iter().any(|(ek, _)| *ek == k) {
                buf[uniq] = buf[i];
                uniq += 1;
            }
        }
        let slice = &mut buf[..uniq];
        if !record_fields_sorted(slice) && all_non_lazy_finite(slice) {
            slice.sort_unstable_by_key(|(k, _)| *k);
        }
        let lazy = bump.alloc_one(ALazySet::RecordSet {
            shape: None,
            fields: slice,
        });
        Self::lazy_set_ptr(lazy, bump.is_immortal())
    }

    /// Lazy `SUBSET set` constructor.
    #[inline]
    #[must_use]
    pub fn make_subset(set: Self, bump: &'a Bump) -> Self {
        let lazy = bump.alloc_one(ALazySet::Subset(set));
        Self::lazy_set_ptr(lazy, bump.is_immortal())
    }

    /// Lazy `Seq(set)` constructor.
    #[inline]
    #[must_use]
    pub fn make_seq_set(set: Self, bump: &'a Bump) -> Self {
        let lazy = bump.alloc_one(ALazySet::Seq(set));
        Self::lazy_set_ptr(lazy, bump.is_immortal())
    }

    /// Built-in infinite set (`Nat`, `Int`, `STRING`) constructor.
    #[inline]
    #[must_use]
    pub fn make_builtin_set(bs: BuiltinSet, bump: &'a Bump) -> Self {
        let lazy = bump.alloc_one(ALazySet::Builtin(bs));
        Self::lazy_set_ptr(lazy, bump.is_immortal())
    }

    /// Lazy Cartesian product `sets[0] \X sets[1] \X ...`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if any factor is not a set.
    pub fn make_cross(sets: &[Self], bump: &'a Bump, span: Span) -> EvalResult<Self> {
        for &s in sets {
            s.ensure_is_set(span)?;
        }
        let slice = bump.alloc_slice_copy(sets);
        let lazy = bump.alloc_one(ALazySet::Cross(slice));
        Ok(Self::lazy_set_ptr(lazy, bump.is_immortal()))
    }

    /// Set union `self \cup other`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not sets.
    #[inline]
    pub fn union(
        self,
        other: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        self.ensure_is_set(span)?;
        other.ensure_is_set(span)?;
        if self.tag() == TAG_ATOM_SET && self.payload == 0 {
            return Ok(other);
        }
        if other.tag() == TAG_ATOM_SET && other.payload == 0 {
            return Ok(self);
        }
        if self.bitwise_eq(other) && !self.has_lazy_set() {
            return Ok(self);
        }
        let ta = self.tag();
        let tb = other.tag();
        if ta == TAG_ATOM_SET && tb == TAG_ATOM_SET {
            return Ok(Self::atom_set(self.payload | other.payload));
        }
        if ta == TAG_INT_SET && tb == TAG_INT_SET {
            return Ok(Self::int_set(self.payload | other.payload));
        }
        if ta == TAG_STR_SET && tb == TAG_STR_SET {
            return Ok(Self::str_set(self.payload | other.payload));
        }
        if matches!(ta, TAG_INT_RANGE | TAG_INT_RANGE_BOX)
            && matches!(tb, TAG_INT_RANGE | TAG_INT_RANGE_BOX)
        {
            let (a0, a1) = if ta == TAG_INT_RANGE {
                self.as_int_range_inline()
            } else {
                self.as_int_range_box()
            };
            let (b0, b1) = if tb == TAG_INT_RANGE {
                other.as_int_range_inline()
            } else {
                other.as_int_range_box()
            };
            if a1.saturating_add(1) >= b0 && b1.saturating_add(1) >= a0 {
                return Ok(Self::make_int_range(a0.min(b0), a1.max(b1), bump));
            }
        }
        if ta == TAG_SET && tb == TAG_SET && !self.has_lazy_set() && !other.has_lazy_set() {
            return Ok(self.union_sorted_sets(other, shapes, bump));
        }
        if !self.is_finite() || !other.is_finite() {
            let parts = bump.alloc_slice_copy(&[self, other]);
            let lazy = bump.alloc_one(ALazySet::Union(parts));
            return Ok(Self::lazy_set_ptr_with_shapes(
                lazy,
                shapes,
                bump.is_immortal(),
            ));
        }
        let mut items = BumpVec::with_capacity(
            bump,
            self.set_len_hint()
                .unwrap_or(8)
                .saturating_add(other.set_len_hint().unwrap_or(8)),
        );
        self.for_each_elem(shapes, bump, span, |e| {
            items.push(e);
            Ok(true)
        })?;
        other.for_each_elem(shapes, bump, span, |e| {
            items.push(e);
            Ok(true)
        })?;
        let slice = items.into_slice();
        Self::make_set(slice, shapes, bump, span)
    }

    /// Evaluates `self \cup {elem}` with O(1) bitset/range paths and O(log N) insertion for `TAG_SET`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a set or if `elem` contains an infinite `LazySet`.
    #[inline]
    pub fn union_singleton(
        self,
        elem: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        self.ensure_is_set(span)?;
        if elem.has_lazy_set() {
            let singleton = Self::make_set(&[elem], shapes, bump, span)?;
            return self.union(singleton, shapes, bump, span);
        }
        match self.tag() {
            TAG_ATOM_SET if self.payload == 0 => Self::make_set(&[elem], shapes, bump, span),
            TAG_ATOM_SET if elem.tag() == TAG_ATOM && elem.aux() < 64 => {
                Ok(Self::atom_set(self.payload | (1u64 << elem.aux())))
            }
            TAG_INT_SET if elem.tag() == TAG_INT && elem.payload < 64 => {
                Ok(Self::int_set(self.payload | (1u64 << elem.payload)))
            }
            TAG_STR_SET if elem.tag() == TAG_STR && elem.aux() < 64 => {
                Ok(Self::str_set(self.payload | (1u64 << elem.aux())))
            }
            TAG_INT_RANGE | TAG_INT_RANGE_BOX if elem.tag() == TAG_INT => {
                let n = elem.payload.cast_signed();
                let (lo, hi) = if self.tag() == TAG_INT_RANGE {
                    self.as_int_range_inline()
                } else {
                    self.as_int_range_box()
                };
                if n >= lo && n <= hi {
                    Ok(self)
                } else if lo.checked_sub(1) == Some(n) {
                    Ok(Self::make_int_range(n, hi, bump))
                } else if hi.checked_add(1) == Some(n) {
                    Ok(Self::make_int_range(lo, n, bump))
                } else {
                    let singleton = Self::make_set(&[elem], shapes, bump, span)?;
                    self.union(singleton, shapes, bump, span)
                }
            }
            TAG_SET => {
                let items = self.as_aval_slice();
                if self.has_lazy_set() {
                    let singleton = Self::make_set(&[elem], shapes, bump, span)?;
                    return self.union(singleton, shapes, bump, span);
                }
                let Err(pos) = items.binary_search_by(|it| it.cmp_val(elem, shapes)) else {
                    return Ok(self);
                };
                let merged = bump.alloc_from_iter_len(
                    items.len() + 1,
                    items[..pos]
                        .iter()
                        .copied()
                        .chain(std::iter::once(elem))
                        .chain(items[pos..].iter().copied()),
                );
                Ok(Self::canonicalize_sorted_unique_set(merged, bump))
            }
            _ => {
                let singleton = Self::make_set(&[elem], shapes, bump, span)?;
                self.union(singleton, shapes, bump, span)
            }
        }
    }

    fn union_sorted_sets(self, other: Self, shapes: &ShapeTable, bump: &'a Bump) -> Self {
        let a = self.as_aval_slice();
        let b = other.as_aval_slice();
        if a.len() == 1 || b.len() == 1 {
            let (big_val, big, single) = if a.len() >= b.len() {
                (self, a, b[0])
            } else {
                (other, b, a[0])
            };
            let Err(pos) = big.binary_search_by(|it| it.cmp_val(single, shapes)) else {
                return big_val;
            };
            let merged = bump.alloc_from_iter_len(
                big.len() + 1,
                big[..pos]
                    .iter()
                    .copied()
                    .chain(std::iter::once(single))
                    .chain(big[pos..].iter().copied()),
            );
            return Self::canonicalize_sorted_unique_set(merged, bump);
        }
        let mut out = BumpVec::with_capacity(bump, a.len() + b.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.len() && j < b.len() {
            match a[i].cmp_val(b[j], shapes) {
                Ordering::Less => {
                    out.push(a[i]);
                    i += 1;
                }
                Ordering::Greater => {
                    out.push(b[j]);
                    j += 1;
                }
                Ordering::Equal => {
                    out.push(a[i]);
                    i += 1;
                    j += 1;
                }
            }
        }
        while i < a.len() {
            out.push(a[i]);
            i += 1;
        }
        while j < b.len() {
            out.push(b[j]);
            j += 1;
        }
        let slice = out.into_slice();
        if slice.len() == a.len() {
            return self;
        }
        if slice.len() == b.len() {
            return other;
        }
        Self::canonicalize_sorted_unique_set(slice, bump)
    }

    /// Set intersection `self \cap other`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not sets.
    #[inline]
    pub fn intersect(
        self,
        other: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        self.ensure_is_set(span)?;
        other.ensure_is_set(span)?;
        let ta = self.tag();
        let tb = other.tag();
        if (ta == TAG_ATOM_SET && self.payload == 0) || (tb == TAG_ATOM_SET && other.payload == 0) {
            return Ok(Self::empty_set());
        }
        if self.bitwise_eq(other) && !self.has_lazy_set() {
            return Ok(self);
        }
        if ta == TAG_ATOM_SET && tb == TAG_ATOM_SET {
            return Ok(Self::atom_set(self.payload & other.payload));
        }
        if ta == TAG_INT_SET && tb == TAG_INT_SET {
            return Ok(Self::int_set(self.payload & other.payload));
        }
        if ta == TAG_STR_SET && tb == TAG_STR_SET {
            return Ok(Self::str_set(self.payload & other.payload));
        }
        if matches!(ta, TAG_INT_RANGE | TAG_INT_RANGE_BOX)
            && matches!(tb, TAG_INT_RANGE | TAG_INT_RANGE_BOX)
        {
            let (a0, a1) = if ta == TAG_INT_RANGE {
                self.as_int_range_inline()
            } else {
                self.as_int_range_box()
            };
            let (b0, b1) = if tb == TAG_INT_RANGE {
                other.as_int_range_inline()
            } else {
                other.as_int_range_box()
            };
            return Ok(Self::make_int_range(a0.max(b0), a1.min(b1), bump));
        }
        if (ta == TAG_LAZY_SET && lazy_is_empty_cross(self.as_lazy_set(), shapes))
            || (tb == TAG_LAZY_SET && lazy_is_empty_cross(other.as_lazy_set(), shapes))
        {
            return Ok(Self::empty_set());
        }
        if !self.is_finite() && !other.is_finite() {
            let parts = bump.alloc_slice_copy(&[self, other]);
            let lazy = bump.alloc_one(ALazySet::Intersect(parts));
            return Ok(Self::lazy_set_ptr_with_shapes(
                lazy,
                shapes,
                bump.is_immortal(),
            ));
        }
        if ta == TAG_SET && tb == TAG_SET && !self.has_lazy_set() && !other.has_lazy_set() {
            let a = self.as_aval_slice();
            let b = other.as_aval_slice();
            let mut out = BumpVec::with_capacity(bump, a.len().min(b.len()));
            let (mut i, mut j) = (0usize, 0usize);
            while i < a.len() && j < b.len() {
                match a[i].cmp_val(b[j], shapes) {
                    Ordering::Less => i += 1,
                    Ordering::Greater => j += 1,
                    Ordering::Equal => {
                        out.push(a[i]);
                        i += 1;
                        j += 1;
                    }
                }
            }
            let slice = out.into_slice();
            if slice.len() == a.len() {
                return Ok(self);
            }
            if slice.len() == b.len() {
                return Ok(other);
            }
            return Ok(Self::canonicalize_sorted_unique_set(slice, bump));
        }
        let (finite_side, check_side) = if self.is_finite() {
            (self, other)
        } else {
            (other, self)
        };
        let mut out = BumpVec::with_capacity(bump, finite_side.set_len_hint().unwrap_or(8));
        finite_side.for_each_elem(shapes, bump, span, |e| {
            if check_side.contains_fast(e, shapes, bump, span)? {
                out.push(e);
            }
            Ok(true)
        })?;
        let slice = out.into_slice();
        if finite_side.tag() == TAG_SET {
            if slice.len() == finite_side.len() {
                return Ok(finite_side);
            }
            return Ok(Self::canonicalize_sorted_unique_set(slice, bump));
        }
        Self::make_set(slice, shapes, bump, span)
    }

    /// Set difference `self \ other`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not sets.
    #[inline]
    pub fn set_diff(
        self,
        other: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        self.ensure_is_set(span)?;
        other.ensure_is_set(span)?;
        let ta = self.tag();
        let tb = other.tag();
        if ta == TAG_ATOM_SET && self.payload == 0 {
            return Ok(Self::empty_set());
        }
        if tb == TAG_ATOM_SET && other.payload == 0 {
            return Ok(self);
        }
        if self.bitwise_eq(other) && !self.has_lazy_set() {
            return Ok(Self::empty_set());
        }
        if ta == TAG_ATOM_SET && tb == TAG_ATOM_SET {
            return Ok(Self::atom_set(self.payload & !other.payload));
        }
        if ta == TAG_INT_SET && tb == TAG_INT_SET {
            return Ok(Self::int_set(self.payload & !other.payload));
        }
        if ta == TAG_STR_SET && tb == TAG_STR_SET {
            return Ok(Self::str_set(self.payload & !other.payload));
        }
        if !self.is_finite() {
            let lazy = bump.alloc_one(ALazySet::Diff(self, other));
            return Ok(Self::lazy_set_ptr_with_shapes(
                lazy,
                shapes,
                bump.is_immortal(),
            ));
        }
        if ta == TAG_SET && tb == TAG_SET && !self.has_lazy_set() && !other.has_lazy_set() {
            let a = self.as_aval_slice();
            let b = other.as_aval_slice();
            let mut out = BumpVec::with_capacity(bump, a.len());
            let (mut i, mut j) = (0usize, 0usize);
            while i < a.len() && j < b.len() {
                match a[i].cmp_val(b[j], shapes) {
                    Ordering::Less => {
                        out.push(a[i]);
                        i += 1;
                    }
                    Ordering::Greater => {
                        j += 1;
                    }
                    Ordering::Equal => {
                        i += 1;
                        j += 1;
                    }
                }
            }
            while i < a.len() {
                out.push(a[i]);
                i += 1;
            }
            let slice = out.into_slice();
            if slice.len() == a.len() {
                return Ok(self);
            }
            return Ok(Self::canonicalize_sorted_unique_set(slice, bump));
        }
        let mut out = BumpVec::with_capacity(bump, self.set_len_hint().unwrap_or(8));
        self.for_each_elem(shapes, bump, span, |e| {
            if !other.contains_fast(e, shapes, bump, span)? {
                out.push(e);
            }
            Ok(true)
        })?;
        let slice = out.into_slice();
        if ta == TAG_SET {
            if slice.len() == self.len() {
                return Ok(self);
            }
            return Ok(Self::canonicalize_sorted_unique_set(slice, bump));
        }
        Self::make_set(slice, shapes, bump, span)
    }

    /// Evaluates `self \subseteq other`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not sets or `self` is infinite.
    #[inline]
    pub fn is_subset_of(
        self,
        other: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<bool> {
        self.ensure_is_set(span)?;
        other.ensure_is_set(span)?;
        let ta = self.tag();
        let tb = other.tag();
        if ta == TAG_ATOM_SET && self.payload == 0 {
            return Ok(true);
        }
        if self.bitwise_eq(other) && !self.has_lazy_set() {
            return Ok(true);
        }
        if (ta == TAG_ATOM_SET && tb == TAG_ATOM_SET)
            || (ta == TAG_INT_SET && tb == TAG_INT_SET)
            || (ta == TAG_STR_SET && tb == TAG_STR_SET)
        {
            return Ok((self.payload & !other.payload) == 0);
        }
        if let (Some((a0, a1)), Some((b0, b1))) =
            (self.try_as_int_range(), other.try_as_int_range())
        {
            return Ok(a0 > a1 || (a0 >= b0 && a1 <= b1));
        }
        if ta == TAG_SET && tb == TAG_SET && !self.has_lazy_set() && !other.has_lazy_set() {
            let a = self.as_aval_slice();
            let b = other.as_aval_slice();
            if a.len() > b.len() {
                return Ok(false);
            }
            let (mut i, mut j) = (0usize, 0usize);
            while i < a.len() && j < b.len() {
                match a[i].cmp_val(b[j], shapes) {
                    Ordering::Less => return Ok(false),
                    Ordering::Greater => j += 1,
                    Ordering::Equal => {
                        i += 1;
                        j += 1;
                    }
                }
            }
            return Ok(i == a.len());
        }
        if (ta == TAG_LAZY_SET || tb == TAG_LAZY_SET)
            && let Some(decided) = self.try_lazy_is_subset_of(other, shapes, bump, span)?
        {
            return Ok(decided);
        }
        let has_lazy = self.has_lazy_set();
        let mut ok = true;
        self.for_each_elem(shapes, bump, span, |elem| {
            if !other.contains_fast(elem, shapes, bump, span)? {
                ok = false;
                if !has_lazy {
                    return Ok(false);
                }
            }
            Ok(true)
        })?;
        Ok(ok)
    }

    fn try_lazy_is_subset_of(
        self,
        other: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Option<bool>> {
        let ta = self.tag();
        let tb = other.tag();
        if ta == TAG_LAZY_SET
            && tb == TAG_LAZY_SET
            && let (ALazySet::Subset(a), ALazySet::Subset(b)) =
                (self.as_lazy_set(), other.as_lazy_set())
        {
            if !a.is_finite() {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to enumerate SUBSET of infinite set".to_owned(),
                    },
                    span,
                ));
            }
            return Ok(Some(a.is_subset_of(*b, shapes, bump, span)?));
        }
        if ta == TAG_LAZY_SET
            && tb == TAG_LAZY_SET
            && let (
                ALazySet::FuncSet {
                    domain: d1,
                    codomain: r1,
                },
                ALazySet::FuncSet {
                    domain: d2,
                    codomain: r2,
                },
            ) = (self.as_lazy_set(), other.as_lazy_set())
            && d1.is_finite()
            && r1.is_finite()
            && d2.is_finite()
            && r2.is_finite()
        {
            if !d1.is_empty_set(shapes) && r1.is_empty_set(shapes) {
                return Ok(Some(true));
            }
            let res = if d1.tla_eq(*d2, shapes, span)? {
                if d1.is_empty_set(shapes) {
                    true
                } else {
                    r1.is_subset_of(*r2, shapes, bump, span)?
                }
            } else {
                false
            };
            return Ok(Some(res));
        }
        if ta == TAG_LAZY_SET
            && let ALazySet::Subset(base) = *self.as_lazy_set()
            && subset_base_exceeds_enum_limit(base, shapes, bump, span)?
        {
            if !other.contains_fast(Self::empty_set(), shapes, bump, span)? {
                return Ok(Some(false));
            }
            if other.is_finite() {
                let base_len = base.cardinality(shapes, bump, span)?;
                if let Ok(other_len) = other.cardinality(shapes, bump, span)
                    && (!(0..63).contains(&base_len) || other_len < (1i64 << base_len))
                {
                    return Ok(Some(false));
                }
            }
        }
        if ta == TAG_LAZY_SET
            && let ALazySet::FuncSet { domain, codomain } = *self.as_lazy_set()
            && funcset_exceeds_enum_limit(domain, codomain, shapes, bump, span)?
            && other.is_finite()
            && let Ok(fs_len) = funcset_cardinality(domain, codomain, shapes, bump, span)
            && let Ok(other_len) = other.cardinality(shapes, bump, span)
            && other_len < fs_len
        {
            return Ok(Some(false));
        }
        Ok(None)
    }

    /// Iterates every element of `SUBSET self` without allocating intermediate lazy sets when
    /// `self` is a compact inline bitset (`TAG_ATOM_SET`, `TAG_INT_SET`, `TAG_STR_SET`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is infinite, exceeds 24 elements, or callback errors.
    #[inline]
    pub fn for_each_subset_fast(
        self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
        mut f: impl FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        match self.tag() {
            TAG_ATOM_SET => {
                let mask = self.payload;
                if mask.count_ones() > 24 {
                    return self.for_each_subset_slow(shapes, bump, span, f);
                }
                let mut sub = mask;
                loop {
                    if !f(Self::atom_set(sub))? {
                        return Ok(false);
                    }
                    if sub == 0 {
                        break;
                    }
                    sub = (sub - 1) & mask;
                }
                Ok(true)
            }
            TAG_INT_SET => {
                let mask = self.payload;
                if mask.count_ones() > 24 {
                    return self.for_each_subset_slow(shapes, bump, span, f);
                }
                let mut sub = mask;
                loop {
                    if !f(Self::int_set(sub))? {
                        return Ok(false);
                    }
                    if sub == 0 {
                        break;
                    }
                    sub = (sub - 1) & mask;
                }
                Ok(true)
            }
            TAG_STR_SET => {
                let mask = self.payload;
                if mask.count_ones() > 24 {
                    return self.for_each_subset_slow(shapes, bump, span, f);
                }
                let mut sub = mask;
                loop {
                    if !f(Self::str_set(sub))? {
                        return Ok(false);
                    }
                    if sub == 0 {
                        break;
                    }
                    sub = (sub - 1) & mask;
                }
                Ok(true)
            }
            _ => self.for_each_subset_slow(shapes, bump, span, f),
        }
    }

    #[cold]
    fn for_each_subset_slow(
        self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
        f: impl FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        self.ensure_is_set(span)?;
        Self::make_subset(self, bump).for_each_elem(shapes, bump, span, f)
    }

    /// Returns finite set cardinality.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is infinite or not a set.
    #[inline]
    pub fn cardinality(self, shapes: &ShapeTable, bump: &'a Bump, span: Span) -> EvalResult<i64> {
        let len: usize = match self.tag() {
            TAG_ATOM_SET | TAG_INT_SET | TAG_STR_SET => self.payload.count_ones() as usize,
            TAG_INT_RANGE => {
                let (lo, hi) = self.as_int_range_inline();
                return Ok(hi - lo + 1);
            }
            TAG_INT_RANGE_BOX => {
                let (lo, hi) = self.as_int_range_box();
                return hi
                    .checked_sub(lo)
                    .and_then(|d| d.checked_add(1))
                    .ok_or_else(|| {
                        EvalError::new(
                            EvalErrorKind::EvalFailure {
                                message: "Integer range cardinality overflow".to_owned(),
                            },
                            span,
                        )
                    });
            }
            TAG_SET => self.len(),
            TAG_LAZY_SET => {
                if let ALazySet::Subset(base) = *self.as_lazy_set() {
                    return subset_cardinality(base, shapes, bump, span);
                }
                if let ALazySet::FuncSet { domain, codomain } = *self.as_lazy_set() {
                    return funcset_cardinality(domain, codomain, shapes, bump, span);
                }
                let is_infinite_func_set = matches!(
                    *self.as_lazy_set(),
                    ALazySet::FuncSet { domain, codomain }
                        if !domain.is_finite() || !codomain.is_finite()
                );
                if !self.is_finite() || is_infinite_func_set {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Attempted to compute Cardinality of infinite set".to_owned(),
                        },
                        span,
                    ));
                }
                let mut cnt = 0usize;
                self.for_each_elem(shapes, bump, span, |_| {
                    cnt += 1;
                    Ok(true)
                })?;
                cnt
            }
            _ => {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Cardinality requires a set".to_owned(),
                    },
                    span,
                ));
            }
        };
        i64::try_from(len).map_err(|_| {
            EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Set cardinality overflow".to_owned(),
                },
                span,
            )
        })
    }

    /// Materializes a finite `LazySet` into its canonical set tag.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] if `self` is infinite.
    /// Materializes any nested finite `TAG_LAZY_SET` sub-values into canonical sets/containers,
    /// leaving infinite lazy sets intact.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] only if a nested finite lazy set fails enumeration.
    #[allow(clippy::too_many_lines)]
    pub fn canonicalize_finite_lazy_sets(
        self,
        bump: &'a Bump,
        shapes: &ShapeTable,
        span: Span,
    ) -> EvalResult<Self> {
        if !self.has_lazy_set() {
            return Ok(self);
        }
        match self.tag() {
            TAG_LAZY_SET => {
                if let ALazySet::Subset(base) = *self.as_lazy_set()
                    && subset_base_exceeds_enum_limit(base, shapes, bump, span)?
                {
                    let canon_base = base.canonicalize_finite_lazy_sets(bump, shapes, span)?;
                    return Ok(if canon_base.bitwise_eq(base) {
                        self
                    } else {
                        Self::make_subset(canon_base, bump)
                    });
                }
                if let ALazySet::FuncSet { domain, codomain } = *self.as_lazy_set()
                    && funcset_exceeds_enum_limit(domain, codomain, shapes, bump, span)?
                {
                    let canon_dom = domain.canonicalize_finite_lazy_sets(bump, shapes, span)?;
                    let canon_cod = codomain.canonicalize_finite_lazy_sets(bump, shapes, span)?;
                    return Ok(
                        if canon_dom.bitwise_eq(domain) && canon_cod.bitwise_eq(codomain) {
                            self
                        } else {
                            Self::make_func_set(canon_dom, canon_cod, shapes, bump)
                        },
                    );
                }
                if self.is_finite() || lazy_is_empty_cross(self.as_lazy_set(), shapes) {
                    self.to_canonical(bump, shapes, span)
                } else {
                    Ok(self)
                }
            }
            TAG_SET => {
                let items = self.as_aval_slice();
                let mut buf = BumpVec::with_capacity(bump, items.len());
                for &it in items {
                    buf.push(it.canonicalize_finite_lazy_sets(bump, shapes, span)?);
                }
                Self::normalize_set_in_place(buf.into_mut_slice(), shapes, bump, span)
            }
            TAG_SEQ => {
                let items = self.as_aval_slice();
                let mut buf = BumpVec::with_capacity(bump, items.len());
                for &it in items {
                    buf.push(it.canonicalize_finite_lazy_sets(bump, shapes, span)?);
                }
                Ok(Self::from_seq_slice(buf.into_slice(), bump.is_immortal()))
            }
            TAG_RECORD => {
                let vals = self.as_aval_slice();
                let mut buf = BumpVec::with_capacity(bump, vals.len());
                for &v in vals {
                    buf.push(v.canonicalize_finite_lazy_sets(bump, shapes, span)?);
                }
                Ok(Self::from_record_slice(
                    ShapeId(self.aux()),
                    buf.into_slice(),
                    bump.is_immortal(),
                ))
            }
            TAG_DENSE_ATOM_FUNC => {
                let vals = self.as_aval_slice();
                let mut buf = BumpVec::with_capacity(bump, vals.len());
                for &v in vals {
                    buf.push(v.canonicalize_finite_lazy_sets(bump, shapes, span)?);
                }
                Ok(Self::dense_atom_func(
                    AtomId(self.aux()),
                    buf.into_slice(),
                    bump.is_immortal(),
                ))
            }
            TAG_SPARSE_ATOM_FUNC => {
                let entries = self.as_sparse_atom_entries();
                let mut buf = BumpVec::with_capacity(bump, entries.len());
                for &(k, v) in entries {
                    buf.push((k, v.canonicalize_finite_lazy_sets(bump, shapes, span)?));
                }
                Ok(Self::sparse_atom_func(buf.into_slice(), bump.is_immortal()))
            }
            TAG_DENSE_INT_FUNC => {
                let df = self.as_dense_int_func();
                let mut buf = BumpVec::with_capacity(bump, df.vals.len());
                for &v in df.vals {
                    buf.push(v.canonicalize_finite_lazy_sets(bump, shapes, span)?);
                }
                Ok(Self::dense_int_func(df.base, buf.into_slice(), bump))
            }
            TAG_FUNC => {
                let entries = self.as_func_entries();
                let mut buf = BumpVec::with_capacity(bump, entries.len());
                for &(k, v) in entries {
                    let nk = k.canonicalize_finite_lazy_sets(bump, shapes, span)?;
                    let nv = v.canonicalize_finite_lazy_sets(bump, shapes, span)?;
                    buf.push((nk, nv));
                }
                Self::normalize_func_in_place(buf.into_mut_slice(), shapes, bump, span)
            }
            _ => Ok(self),
        }
    }

    /// Materializes a finite `TAG_LAZY_SET` into its canonical set representation in `bump`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] (such as `InfiniteSet`) if enumeration fails.
    pub fn to_canonical(self, bump: &'a Bump, shapes: &ShapeTable, span: Span) -> EvalResult<Self> {
        if self.tag() != TAG_LAZY_SET {
            return Ok(self);
        }
        let mut buf = BumpVec::new(bump);
        self.for_each_elem(shapes, bump, span, |e| {
            buf.push(e);
            Ok(true)
        })?;
        let slice = buf.into_slice();
        Self::make_set(slice, shapes, bump, span)
    }

    /// Enumerates all elements of a finite set into an arena slice.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is infinite or not a set.
    pub fn enumerate_slice(
        self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<&'a [Self]> {
        if self.tag() == TAG_SET {
            return Ok(self.as_aval_slice());
        }
        let mut out = BumpVec::with_capacity(bump, self.set_len_hint().unwrap_or(8));
        self.for_each_elem(shapes, bump, span, |e| {
            out.push(e);
            Ok(true)
        })?;
        Ok(out.into_slice())
    }

    /// Zero-allocation iteration over finite set elements. Stops early if `f` returns `Ok(false)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if infinite, not a set, or callback errors.
    #[inline]
    pub fn for_each_elem(
        self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
        mut f: impl FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        if let Some(mut iter) = AValSetIter::from_non_lazy(self) {
            while let Some(item) = iter.next() {
                if !f(item)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        self.for_each_elem_slow(shapes, bump, span, &mut f)
    }

    #[cold]
    #[inline(never)]
    fn for_each_elem_slow(
        self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
        f: &mut dyn FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        if self.tag() != TAG_LAZY_SET {
            return Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Cannot enumerate non-set value".to_owned(),
                },
                span,
            ));
        }
        let lazy = self.as_lazy_set();
        match *lazy {
            ALazySet::RecordSet { shape, fields } => {
                if fields.is_empty() {
                    return f(Self::empty_seq());
                }
                if fields.len() <= 16 {
                    let mut field_sets = [Self::bool_val(false); 16];
                    let mut perm = [0u8; 16];
                    let sid = shape.unwrap_or_else(|| resolve_record_shape(fields, shapes));
                    let target = prepare_record_target_16(fields, sid, &mut field_sets, &mut perm);
                    return stream_cartesian_odometer(
                        &field_sets[..fields.len()],
                        target,
                        shapes,
                        bump,
                        span,
                        &mut *f,
                    );
                }
                let items = enumerate_lazy_slice(lazy, shapes, bump, span)?;
                for &item in items {
                    if !f(item)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            ALazySet::Cross(sets) => {
                if sets.is_empty() {
                    return f(Self::empty_seq());
                }
                if sets.len() <= 16 {
                    return stream_cartesian_odometer(
                        sets,
                        CartesianTarget::Tuple,
                        shapes,
                        bump,
                        span,
                        &mut *f,
                    );
                }
                let items = enumerate_lazy_slice(lazy, shapes, bump, span)?;
                for &item in items {
                    if !f(item)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            ALazySet::Intersect(parts) => {
                if parts.iter().any(|p| {
                    p.tag() == TAG_LAZY_SET && lazy_is_empty_cross(p.as_lazy_set(), shapes)
                }) {
                    return Ok(true);
                }
                let Some(idx) = parts.iter().position(|p| p.is_finite()) else {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Cannot enumerate intersection of infinite sets".to_owned(),
                        },
                        span,
                    ));
                };
                parts[idx].for_each_elem(shapes, bump, span, |cand| {
                    for (j, &p) in parts.iter().enumerate() {
                        if j != idx && !p.contains_fast(cand, shapes, bump, span)? {
                            return Ok(true);
                        }
                    }
                    f(cand)
                })
            }
            ALazySet::Diff(lhs, rhs) => lhs.for_each_elem(shapes, bump, span, |cand| {
                if rhs.contains_fast(cand, shapes, bump, span)? {
                    Ok(true)
                } else {
                    f(cand)
                }
            }),
            _ => {
                let items = enumerate_lazy_slice(lazy, shapes, bump, span)?;
                for &item in items {
                    if !f(item)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
    }

    /// Evaluates `DOMAIN self` without extra sorting where already canonical.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if not a function, record, or sequence.
    ///
    /// # Panics
    ///
    /// Panics if atom indices exceed `u16::MAX`.
    #[inline]
    pub fn domain(self, shapes: &ShapeTable, bump: &'a Bump, span: Span) -> EvalResult<Self> {
        match self.tag() {
            TAG_SEQ => {
                let len = i64::try_from(self.len()).unwrap_or(i64::MAX);
                Ok(Self::make_int_range(1, len, bump))
            }
            TAG_DENSE_ATOM_FUNC => {
                let base = self.aux();
                let len = self.len();
                if usize::from(base) + len <= 64 {
                    let unshifted = if len == 64 {
                        u64::MAX
                    } else {
                        (1u64 << len) - 1
                    };
                    return Ok(Self::atom_set(unshifted << base));
                }
                let atoms = bump.alloc_from_iter_len(
                    len,
                    (0..len).map(|i| {
                        Self::atom(AtomId(
                            base + u16::try_from(i).expect("atom index fits u16"),
                        ))
                    }),
                );
                Ok(Self::set_raw(atoms, bump.is_immortal()))
            }
            TAG_SPARSE_ATOM_FUNC => {
                let entries = self.as_sparse_atom_entries();
                if entries.iter().all(|(a, _)| a.0 < 64) {
                    let mut mask = 0u64;
                    for &(a, _) in entries {
                        mask |= 1u64 << a.0;
                    }
                    return Ok(Self::atom_set(mask));
                }
                let items = bump.alloc_from_iter_len(
                    entries.len(),
                    entries.iter().map(|(a, _)| Self::atom(*a)),
                );
                Ok(Self::set_raw(items, bump.is_immortal()))
            }
            TAG_DENSE_INT_FUNC => {
                let df = self.as_dense_int_func();
                let span_m1 = df.vals.len().saturating_sub(1);
                let hi = df
                    .base
                    .saturating_add(i64::try_from(span_m1).unwrap_or(i64::MAX));
                Ok(Self::make_int_range(df.base, hi, bump))
            }
            TAG_RECORD => {
                let sid = ShapeId(self.aux());
                if let Some(mask) = shapes.static_str_set_mask(sid) {
                    return Ok(Self::str_set(mask));
                }
                if let Some(fields) = shapes.static_fields(sid) {
                    let items = bump
                        .alloc_from_iter_len(fields.len(), fields.iter().map(|&f| Self::str_id(f)));
                    return Ok(Self::set_raw(items, bump.is_immortal()));
                }
                shapes.with_fields(sid, |fields| {
                    if fields.iter().all(|f| f.0 < 64) {
                        let mut mask = 0u64;
                        for &f in fields {
                            mask |= 1u64 << f.0;
                        }
                        return Ok(Self::str_set(mask));
                    }
                    let items = bump
                        .alloc_from_iter_len(fields.len(), fields.iter().map(|&f| Self::str_id(f)));
                    Ok(Self::set_raw(items, bump.is_immortal()))
                })
            }
            TAG_FUNC => {
                let entries = self.as_func_entries();
                let keys = bump.alloc_from_iter_len(entries.len(), entries.iter().map(|(k, _)| *k));
                Ok(Self::canonicalize_sorted_unique_set(keys, bump))
            }
            _ => Err(err_type_static(
                "DOMAIN applied to non-function value",
                span,
            )),
        }
    }

    /// Evaluates `key \in DOMAIN self` with zero bump allocations across all function representations.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if `self` is not a function, record, or sequence.
    #[inline]
    pub fn domain_contains(self, key: Self, shapes: &ShapeTable, span: Span) -> EvalResult<bool> {
        match self.tag() {
            TAG_SEQ => {
                let len = self.len();
                if key.tag() != TAG_INT {
                    Self::check_mismatched_lazy_key(key, len > 0, shapes, span)?;
                    return Ok(false);
                }
                let idx = key.payload.cast_signed();
                let len = i64::try_from(len).unwrap_or(i64::MAX);
                Ok(idx >= 1 && idx <= len)
            }
            TAG_DENSE_ATOM_FUNC => {
                let len = self.len();
                if key.tag() != TAG_ATOM {
                    Self::check_mismatched_lazy_key(key, len > 0, shapes, span)?;
                    return Ok(false);
                }
                Ok(usize::from(key.aux().wrapping_sub(self.aux())) < len)
            }
            TAG_SPARSE_ATOM_FUNC => {
                let entries = self.as_sparse_atom_entries();
                if key.tag() != TAG_ATOM {
                    Self::check_mismatched_lazy_key(key, !entries.is_empty(), shapes, span)?;
                    return Ok(false);
                }
                let aid = AtomId(key.aux());
                if entries.len() <= 8 {
                    Ok(entries.iter().any(|(k, _)| *k == aid))
                } else {
                    Ok(entries.binary_search_by_key(&aid, |(k, _)| *k).is_ok())
                }
            }
            TAG_DENSE_INT_FUNC => {
                let df = self.as_dense_int_func();
                if key.tag() != TAG_INT {
                    Self::check_mismatched_lazy_key(key, !df.vals.is_empty(), shapes, span)?;
                    return Ok(false);
                }
                let k = key.payload.cast_signed();
                Ok(k.checked_sub(df.base)
                    .and_then(|d| usize::try_from(d).ok())
                    .is_some_and(|off| off < df.vals.len()))
            }
            TAG_RECORD => {
                if key.tag() != TAG_STR {
                    Self::check_mismatched_lazy_key(
                        key,
                        !self.as_aval_slice().is_empty(),
                        shapes,
                        span,
                    )?;
                    return Ok(false);
                }
                let sid = ShapeId(self.aux());
                let fid = StrId(key.aux());
                if let Some(mask) = shapes.static_str_set_mask(sid) {
                    return Ok(fid.0 < 64 && ((mask >> fid.0) & 1) != 0);
                }
                Ok(shapes.field_offset(sid, fid).is_some())
            }
            TAG_FUNC => {
                let entries = self.as_func_entries();
                if !key.has_lazy_set() && !self.has_lazy_set() {
                    if entries.len() <= 6 {
                        Ok(func_linear_find(entries, key, shapes).is_some())
                    } else {
                        Ok(entries
                            .binary_search_by(|(k, _)| k.cmp_val(key, shapes))
                            .is_ok())
                    }
                } else {
                    Ok(func_find_lazy_idx(entries, key, shapes, span)?.is_some())
                }
            }
            _ => Err(err_type_static(
                "DOMAIN applied to non-function value",
                span,
            )),
        }
    }

    /// Checks that `self` is a function, record, or sequence (`DOMAIN`-valid).
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] otherwise.
    #[inline]
    pub fn ensure_is_function(self, span: Span) -> EvalResult<()> {
        if matches!(
            self.tag(),
            TAG_SEQ
                | TAG_RECORD
                | TAG_DENSE_ATOM_FUNC
                | TAG_SPARSE_ATOM_FUNC
                | TAG_DENSE_INT_FUNC
                | TAG_FUNC
        ) {
            Ok(())
        } else {
            Err(err_type_static(
                "DOMAIN applied to non-function value",
                span,
            ))
        }
    }

    /// Zero-allocation iteration over keys of `DOMAIN self` in canonical sorted order.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a function/record/sequence or `f` errors.
    #[inline]
    pub fn for_each_domain_key(
        self,
        shapes: &ShapeTable,
        span: Span,
        mut f: impl FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        self.for_each_entry(shapes, span, |k, _| f(k))
    }

    /// Streams deduplicated keys of `DOMAIN self \cup DOMAIN other` without materializing either set.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if either value is not a function/record/sequence or `f` errors.
    #[inline]
    pub fn for_each_domain_union_key(
        self,
        other: Self,
        shapes: &ShapeTable,
        span_self: Span,
        span_other: Span,
        mut f: impl FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        self.ensure_is_function(span_self)?;
        other.ensure_is_function(span_other)?;
        if !self.for_each_domain_key(shapes, span_self, &mut f)? {
            return Ok(false);
        }
        other.for_each_domain_key(shapes, span_other, |k| {
            if self.domain_contains(k, shapes, span_self)? {
                Ok(true)
            } else {
                f(k)
            }
        })
    }

    /// Checks `DOMAIN self \subseteq DOMAIN other` without allocating either domain set.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if either value is not a function/record/sequence.
    #[inline]
    pub fn is_domain_subset_of(
        self,
        other: Self,
        shapes: &ShapeTable,
        span_self: Span,
        span_other: Span,
    ) -> EvalResult<bool> {
        self.ensure_is_function(span_self)?;
        other.ensure_is_function(span_other)?;
        if self.bitwise_eq(other)
            || (self.tag() == TAG_RECORD && other.tag() == TAG_RECORD && self.aux() == other.aux())
        {
            return Ok(true);
        }
        self.for_each_domain_key(shapes, span_self, |k| {
            other.domain_contains(k, shapes, span_other)
        })
    }

    /// Zero-allocation iteration over `(key, val)` entries of a function, record, or sequence
    /// in canonical `cmp_val` key order. Stops early if `f` returns `Ok(false)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a function/record/sequence or `f` errors.
    ///
    /// # Panics
    ///
    /// Panics if atom indices exceed `u16::MAX`.
    #[inline]
    pub fn for_each_entry(
        self,
        shapes: &ShapeTable,
        span: Span,
        mut f: impl FnMut(Self, Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        if let Some(mut iter) = AValEntryIter::from_val(self, shapes) {
            while let Some((k, v)) = iter.next() {
                if !f(k, v)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        self.for_each_entry_slow(shapes, span, &mut f)
    }

    #[cold]
    #[inline(never)]
    fn for_each_entry_slow(
        self,
        shapes: &ShapeTable,
        span: Span,
        f: &mut dyn FnMut(Self, Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        if self.tag() == TAG_RECORD {
            let sid = ShapeId(self.aux());
            let vals = self.as_aval_slice();
            // Release any ShapeTable read lock before invoking callback `f`.
            let fields_copy: Vec<StrId> = shapes.with_fields(sid, <[StrId]>::to_vec);
            for (&fid, &v) in fields_copy.iter().zip(vals.iter()) {
                if !f(Self::str_id(fid), v)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        Err(err_type_static(
            "DOMAIN applied to non-function value",
            span,
        ))
    }

    // -----------------------------------------------------------------------
    // Sequences & EXCEPT updates
    // -----------------------------------------------------------------------

    /// Returns `Head(self)` in O(1).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if not a sequence or empty.
    #[inline]
    pub fn seq_head(self, span: Span) -> EvalResult<Self> {
        let items = self.as_seq(span)?;
        items.first().copied().ok_or_else(|| {
            EvalError::new(EvalErrorKind::IndexOutOfBounds { index: 1, len: 0 }, span)
        })
    }

    /// Returns zero-copy `Tail(self)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if not a sequence or empty.
    #[inline]
    pub fn seq_tail(self, span: Span) -> EvalResult<Self> {
        let items = self.as_seq(span)?;
        if items.is_empty() {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Tail applied to empty sequence".to_owned(),
                },
                span,
            ));
        }
        Ok(Self::from_seq_slice(&items[1..], self.is_immortal()))
    }

    /// Returns zero-copy `SubSeq(self, m, n)` (preserves `FLAG_IMMORTAL` if source was immortal!).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if not a sequence or indices are out of bounds when `m <= n`.
    #[inline]
    pub fn subseq(self, m: i64, n: i64, span: Span) -> EvalResult<Self> {
        let items = self.as_seq(span)?;
        if m > n {
            return Ok(Self::empty_seq());
        }
        if m < 1 {
            return Err(EvalError::new(
                EvalErrorKind::IndexOutOfBounds {
                    index: m,
                    len: items.len(),
                },
                span,
            ));
        }
        let Ok(end) = usize::try_from(n) else {
            return Err(EvalError::new(
                EvalErrorKind::IndexOutOfBounds {
                    index: n,
                    len: items.len(),
                },
                span,
            ));
        };
        if end > items.len() {
            return Err(EvalError::new(
                EvalErrorKind::IndexOutOfBounds {
                    index: n,
                    len: items.len(),
                },
                span,
            ));
        }
        let start = usize::try_from(m - 1).unwrap_or(0);
        Ok(Self::from_seq_slice(&items[start..end], self.is_immortal()))
    }

    /// Evaluates `Append(self, elem)` in `bump`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if `self` is not a sequence.
    #[inline]
    pub fn append(self, elem: Self, bump: &'a Bump, span: Span) -> EvalResult<Self> {
        let items = self.as_seq(span)?;
        let new_slice = bump.alloc_from_iter_len(
            items.len() + 1,
            items.iter().copied().chain(std::iter::once(elem)),
        );
        Ok(Self::from_seq_slice(new_slice, bump.is_immortal()))
    }

    /// Evaluates `self \o other` in `bump` (zero-copy when either side is empty).
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if either operand is not a sequence.
    #[inline]
    pub fn seq_concat(self, other: Self, bump: &'a Bump, span: Span) -> EvalResult<Self> {
        let a = self.as_seq(span)?;
        let b = other.as_seq(span)?;
        if a.is_empty() {
            return Ok(other);
        }
        if b.is_empty() {
            return Ok(self);
        }
        let new_slice =
            bump.alloc_from_iter_len(a.len() + b.len(), a.iter().chain(b.iter()).copied());
        Ok(Self::from_seq_slice(new_slice, bump.is_immortal()))
    }

    /// Evaluates `self @@ other` (`TLC!@@`, left-biased).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if either argument is not a function/record/sequence
    /// or comparing keys raises an evaluation error.
    pub fn func_combine(
        self,
        other: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        let p_self = self.to_func_pairs(shapes, bump, span)?;
        let p_other = other.to_func_pairs(shapes, bump, span)?;
        if !self.has_lazy_set() && !other.has_lazy_set() {
            let mut pairs = Vec::with_capacity(p_self.len() + p_other.len());
            pairs.extend_from_slice(p_self);
            pairs.extend_from_slice(p_other);
            pairs.sort_by(|(ka, _), (kb, _)| ka.cmp_val(*kb, shapes));
            pairs.dedup_by(|later, earlier| later.0.eq_val(earlier.0, shapes));
            return Self::make_func(&pairs, shapes, bump, span);
        }
        Self::func_combine_lazy(p_self, p_other, shapes, bump, span)
    }

    #[cold]
    fn func_combine_lazy(
        p_self: &[(Self, Self)],
        p_other: &[(Self, Self)],
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        let mut merged: Vec<(Self, Self)> = Vec::with_capacity(p_self.len() + p_other.len());
        for &(k, v) in p_self.iter().chain(p_other.iter()) {
            let ck = if k.has_lazy_set() {
                k.canonicalize_finite_lazy_sets(bump, shapes, span)?
            } else {
                k
            };
            let mut dup = false;
            for &(ek, _) in &merged {
                if ek.tla_eq(ck, shapes, span)? {
                    dup = true;
                }
            }
            if !dup {
                merged.push((ck, v));
            }
        }
        if merged.is_empty() {
            return Ok(Self::empty_seq());
        }
        merged.sort_unstable_by(|(ka, _), (kb, _)| ka.cmp_val(*kb, shapes));
        let slice = bump.alloc_slice_copy(&merged);
        Ok(Self::canonicalize_sorted_unique_func(slice, shapes, bump))
    }

    /// Extracts `(key, val)` pairs from any function, record, or sequence.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if not a function, record, or sequence.
    ///
    /// # Panics
    ///
    /// Panics if atom indices exceed `u16::MAX`.
    pub fn to_func_pairs(
        self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<&'a [(Self, Self)]> {
        match self.tag() {
            TAG_SEQ => {
                let items = self.as_aval_slice();
                Ok(bump.alloc_from_iter_len(
                    items.len(),
                    items
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| (Self::int(i64::try_from(i + 1).unwrap_or(i64::MAX)), v)),
                ))
            }
            TAG_RECORD => shapes.with_fields(ShapeId(self.aux()), |fields| {
                let vals = self.as_aval_slice();
                Ok(bump.alloc_from_iter_len(
                    vals.len(),
                    fields
                        .iter()
                        .zip(vals.iter())
                        .map(|(&fid, &v)| (Self::str_id(fid), v)),
                ))
            }),
            TAG_DENSE_ATOM_FUNC => {
                let base = self.aux();
                let vals = self.as_aval_slice();
                Ok(bump.alloc_from_iter_len(
                    vals.len(),
                    vals.iter().enumerate().map(|(i, &v)| {
                        let aid = AtomId(base + u16::try_from(i).expect("atom fits u16"));
                        (Self::atom(aid), v)
                    }),
                ))
            }
            TAG_SPARSE_ATOM_FUNC => {
                let entries = self.as_sparse_atom_entries();
                Ok(bump.alloc_from_iter_len(
                    entries.len(),
                    entries.iter().map(|&(a, v)| (Self::atom(a), v)),
                ))
            }
            TAG_DENSE_INT_FUNC => {
                let df = self.as_dense_int_func();
                Ok(bump.alloc_from_iter_len(
                    df.vals.len(),
                    df.vals
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| (Self::int(df.base + i64::try_from(i).unwrap_or(0)), v)),
                ))
            }
            TAG_FUNC => Ok(self.as_func_entries()),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Expected a function, record, or sequence".to_owned(),
                },
                span,
            )),
        }
    }

    /// Evaluates `[self EXCEPT !.field = f(@)]` directly in `bump`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a function/record/sequence or `new_val_fn` errors.
    #[inline]
    pub fn except_single_field(
        self,
        field: StrId,
        new_val_fn: impl FnOnce(Self) -> EvalResult<Self>,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        match self.tag() {
            TAG_RECORD => {
                let Some(pos) = shapes.field_offset(ShapeId(self.aux()), field) else {
                    return Ok(self);
                };
                let old_slice = self.as_aval_slice();
                let old_val = old_slice[pos];
                let new_val = new_val_fn(old_val)?;
                if new_val.bitwise_eq(old_val) {
                    return Ok(self);
                }
                let copy = bump.alloc_mut_slice_copy(old_slice);
                copy[pos] = new_val;
                Ok(Self::from_record_slice(
                    ShapeId(self.aux()),
                    copy,
                    bump.is_immortal(),
                ))
            }
            TAG_FUNC => {
                self.except_key_in_func(Self::str_id(field), new_val_fn, shapes, bump, span)
            }
            TAG_SEQ => Err(err_type_static(
                "Attempted to apply tuple to a non-integer argument.",
                span,
            )),
            TAG_DENSE_ATOM_FUNC | TAG_SPARSE_ATOM_FUNC | TAG_DENSE_INT_FUNC => Ok(self),
            _ => Err(err_type_static(
                "EXCEPT applied to non-function value",
                span,
            )),
        }
    }

    /// Evaluates `[self EXCEPT ![key] = f(@)]` directly in `bump`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a function/record/sequence or `new_val_fn` errors.
    #[inline]
    #[allow(clippy::too_many_lines)]
    pub fn except_single_index(
        self,
        key: Self,
        new_val_fn: impl FnOnce(Self) -> EvalResult<Self>,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        match self.tag() {
            TAG_DENSE_ATOM_FUNC => {
                let old_slice = self.as_aval_slice();
                if key.tag() != TAG_ATOM {
                    Self::check_mismatched_lazy_key(key, !old_slice.is_empty(), shapes, span)?;
                    return Ok(self);
                }
                let off = usize::from(key.aux().wrapping_sub(self.aux()));
                if off >= old_slice.len() {
                    return Ok(self);
                }
                let old_val = old_slice[off];
                let new_val = new_val_fn(old_val)?;
                if new_val.bitwise_eq(old_val) {
                    return Ok(self);
                }
                let copy = bump.alloc_mut_slice_copy(old_slice);
                copy[off] = new_val;
                Ok(Self::dense_atom_func(
                    AtomId(self.aux()),
                    copy,
                    bump.is_immortal(),
                ))
            }
            TAG_SEQ => {
                if key.tag() != TAG_INT {
                    return Err(err_type_static(
                        "Attempted to apply tuple to a non-integer argument.",
                        span,
                    ));
                }
                let idx = key.payload.cast_signed();
                let old_slice = self.as_aval_slice();
                let Some(pos) = idx.checked_sub(1).and_then(|v| usize::try_from(v).ok()) else {
                    return Ok(self);
                };
                if pos >= old_slice.len() {
                    return Ok(self);
                }
                let old_val = old_slice[pos];
                let new_val = new_val_fn(old_val)?;
                if new_val.bitwise_eq(old_val) {
                    return Ok(self);
                }
                let copy = bump.alloc_mut_slice_copy(old_slice);
                copy[pos] = new_val;
                Ok(Self::from_seq_slice(copy, bump.is_immortal()))
            }
            TAG_RECORD => {
                if key.tag() != TAG_STR {
                    return Err(err_type_static(
                        "Attempted to apply record to a non-string argument.",
                        span,
                    ));
                }
                self.except_single_field(StrId(key.aux()), new_val_fn, shapes, bump, span)
            }
            TAG_DENSE_INT_FUNC => {
                let df = self.as_dense_int_func();
                if key.tag() != TAG_INT {
                    Self::check_mismatched_lazy_key(key, !df.vals.is_empty(), shapes, span)?;
                    return Ok(self);
                }
                let Some(pos) = key
                    .payload
                    .cast_signed()
                    .checked_sub(df.base)
                    .and_then(|v| usize::try_from(v).ok())
                else {
                    return Ok(self);
                };
                if pos >= df.vals.len() {
                    return Ok(self);
                }
                let old_val = df.vals[pos];
                let new_val = new_val_fn(old_val)?;
                if new_val.bitwise_eq(old_val) {
                    return Ok(self);
                }
                let copy = bump.alloc_mut_slice_copy(df.vals);
                copy[pos] = new_val;
                Ok(Self::dense_int_func(df.base, copy, bump))
            }
            TAG_SPARSE_ATOM_FUNC => {
                let entries = self.as_sparse_atom_entries();
                if key.tag() != TAG_ATOM {
                    Self::check_mismatched_lazy_key(key, !entries.is_empty(), shapes, span)?;
                    return Ok(self);
                }
                let Ok(pos) = entries.binary_search_by_key(&AtomId(key.aux()), |(k, _)| *k) else {
                    return Ok(self);
                };
                let old_val = entries[pos].1;
                let new_val = new_val_fn(old_val)?;
                if new_val.bitwise_eq(old_val) {
                    return Ok(self);
                }
                let copy = bump.alloc_mut_slice_copy(entries);
                copy[pos].1 = new_val;
                Ok(Self::sparse_atom_func(copy, bump.is_immortal()))
            }
            TAG_FUNC => self.except_key_in_func(key, new_val_fn, shapes, bump, span),
            _ => Err(err_type_static(
                "EXCEPT applied to non-function value",
                span,
            )),
        }
    }

    fn except_key_in_func(
        self,
        key: Self,
        new_val_fn: impl FnOnce(Self) -> EvalResult<Self>,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        let entries = self.as_func_entries();
        let pos_opt = if !key.has_lazy_set() && !self.has_lazy_set() {
            if entries.len() <= 6 {
                entries.iter().position(|(k, _)| k.eq_val(key, shapes))
            } else {
                entries
                    .binary_search_by(|(k, _)| k.cmp_val(key, shapes))
                    .ok()
            }
        } else {
            func_find_lazy_idx(entries, key, shapes, span)?
        };
        let Some(pos) = pos_opt else {
            Self::check_mismatched_lazy_key(key, !entries.is_empty(), shapes, span)?;
            return Ok(self);
        };
        let old_val = entries[pos].1;
        let new_val = new_val_fn(old_val)?;
        if new_val.bitwise_eq(old_val) {
            return Ok(self);
        }
        let copy = bump.alloc_mut_slice_copy(entries);
        copy[pos].1 = new_val;
        Ok(Self::general_func(copy, bump.is_immortal()))
    }

    /// Evaluates `[x \in DOMAIN self \cup {key} |-> IF x = key THEN val ELSE self[x]]`
    /// (`With(f, k, v)`) without allocating intermediate `DOMAIN` sets or re-sorting.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a function/record/sequence or `key` is
    /// incomparable with an existing key in `DOMAIN self`.
    pub fn func_with(
        self,
        key: Self,
        val: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        let key = self.validate_func_with_key(key, shapes, bump, span)?;
        self.func_with_validated(key, val, shapes, bump, span)
    }

    /// Validates that `self` is a function/record/sequence and that `key` (after
    /// canonicalizing any nested finite lazy sets) is comparable with every existing
    /// key in `DOMAIN self`, matching TLC's eager domain construction checks before
    /// evaluating the updated value `val`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not function-like or comparing `key`
    /// against `DOMAIN self` fails (e.g. infinite/unenumerable lazy set).
    pub fn validate_func_with_key(
        self,
        mut key: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        self.ensure_is_func(span)?;
        if key.has_lazy_set() {
            key = key.canonicalize_finite_lazy_sets(bump, shapes, span)?;
        }
        if key.has_lazy_set() || self.has_lazy_set() {
            self.for_each_entry(shapes, span, |k, _| {
                let _ = k.tla_eq(key, shapes, span)?;
                Ok(true)
            })?;
        }
        Ok(key)
    }

    /// Completes `With(self, key, val)` using a `key` already returned by
    /// [`Self::validate_func_with_key`].
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if updating `self` fails.
    #[allow(clippy::too_many_lines)]
    pub fn func_with_validated(
        self,
        key: Self,
        val: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        self.ensure_is_func(span)?;
        match self.tag() {
            TAG_SEQ if self.len() == 0 => {
                let pair = bump.alloc_slice_copy(&[(key, val)]);
                Ok(Self::canonicalize_sorted_unique_func(pair, shapes, bump))
            }
            TAG_FUNC => {
                let entries = self.as_func_entries();
                let search = if key.has_lazy_set() || self.has_lazy_set() {
                    if let Some(idx) = func_find_lazy_idx(entries, key, shapes, span)? {
                        Ok(idx)
                    } else {
                        let ins = entries
                            .binary_search_by(|(k, _)| k.cmp_val(key, shapes))
                            .unwrap_or_else(|i| i);
                        Err(ins)
                    }
                } else if entries.len() <= 6 {
                    let mut found = Err(entries.len());
                    for (idx, &(k, _)) in entries.iter().enumerate() {
                        match k.cmp_val(key, shapes) {
                            Ordering::Equal => {
                                found = Ok(idx);
                                break;
                            }
                            Ordering::Greater => {
                                found = Err(idx);
                                break;
                            }
                            Ordering::Less => {}
                        }
                    }
                    found
                } else {
                    entries.binary_search_by(|(k, _)| k.cmp_val(key, shapes))
                };
                match search {
                    Ok(pos) => {
                        if entries[pos].1.bitwise_eq(val) {
                            return Ok(self);
                        }
                        let copy = bump.alloc_mut_slice_copy(entries);
                        copy[pos].1 = val;
                        Ok(Self::general_func(copy, bump.is_immortal()))
                    }
                    Err(pos) => {
                        let merged = bump.alloc_from_iter_len(
                            entries.len() + 1,
                            entries[..pos]
                                .iter()
                                .copied()
                                .chain(std::iter::once((key, val)))
                                .chain(entries[pos..].iter().copied()),
                        );
                        Ok(Self::canonicalize_sorted_unique_func(merged, shapes, bump))
                    }
                }
            }
            TAG_SEQ | TAG_DENSE_INT_FUNC if key.tag() == TAG_INT => {
                let (base, vals) = if self.tag() == TAG_SEQ {
                    (1i64, self.as_aval_slice())
                } else {
                    let df = self.as_dense_int_func();
                    (df.base, df.vals)
                };
                let k = key.payload.cast_signed();
                let len_i64 = i64::try_from(vals.len()).unwrap_or(i64::MAX);
                if let Some(off) = k.checked_sub(base).and_then(|d| usize::try_from(d).ok()) {
                    if off < vals.len() {
                        if vals[off].bitwise_eq(val) {
                            return Ok(self);
                        }
                        let copy = bump.alloc_mut_slice_copy(vals);
                        copy[off] = val;
                        return Ok(Self::dense_int_func(base, copy, bump));
                    }
                    if off == vals.len() {
                        let extended = bump.alloc_from_iter_len(
                            vals.len() + 1,
                            vals.iter().copied().chain(std::iter::once(val)),
                        );
                        return Ok(Self::dense_int_func(base, extended, bump));
                    }
                }
                if k.checked_add(1) == Some(base) {
                    let extended = bump.alloc_from_iter_len(
                        vals.len() + 1,
                        std::iter::once(val).chain(vals.iter().copied()),
                    );
                    return Ok(Self::dense_int_func(k, extended, bump));
                }
                let mut pairs = BumpVec::with_capacity(bump, vals.len() + 1);
                if k < base {
                    pairs.push((key, val));
                }
                for (i, &v) in vals.iter().enumerate() {
                    pairs.push((Self::int(base + i64::try_from(i).unwrap_or(0)), v));
                }
                if k >= base.saturating_add(len_i64) {
                    pairs.push((key, val));
                }
                Ok(Self::general_func(pairs.into_slice(), bump.is_immortal()))
            }
            _ => {
                if self.domain_contains(key, shapes, span)? {
                    return self.except_single_index(key, |_| Ok(val), shapes, bump, span);
                }
                let mut inserted = false;
                let mut out = BumpVec::new(bump);
                self.for_each_entry(shapes, span, |k, v| {
                    if !inserted && key.cmp_val(k, shapes) == Ordering::Less {
                        out.push((key, val));
                        inserted = true;
                    }
                    out.push((k, v));
                    Ok(true)
                })?;
                if !inserted {
                    out.push((key, val));
                }
                Ok(Self::canonicalize_sorted_unique_func(
                    out.into_slice(),
                    shapes,
                    bump,
                ))
            }
        }
    }

    /// Evaluates `[x \in DOMAIN self \ keys_set |-> self[x]]` (`Without(f, K)`)
    /// without allocating intermediate sets or sorting.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a function or `keys_set` is not a set.
    pub fn func_without(
        self,
        keys_set: Self,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        self.ensure_is_func(span)?;
        keys_set.ensure_is_set(span)?;
        if keys_set.tag() == TAG_ATOM_SET && keys_set.payload == 0 {
            return Ok(self);
        }
        if self.tag() == TAG_SEQ && self.len() == 0 {
            return Ok(self);
        }
        if self.tag() == TAG_FUNC {
            let entries = self.as_func_entries();
            let mut kept = BumpVec::with_capacity(bump, entries.len());
            if keys_set.tag() == TAG_SET
                && keys_set.len() == 1
                && !self.has_lazy_set()
                && !keys_set.has_lazy_set()
            {
                let rem = keys_set.as_aval_slice()[0];
                if rem.tag() == TAG_RECORD && rem.is_all_immediate() && rem.len() == 2 {
                    let rem_hdr = rem.header & HEADER_EQ_MASK;
                    let &[r0, r1] = rem.as_aval_slice() else {
                        unreachable!("len checked == 2");
                    };
                    for &(k, v) in entries {
                        let same = k.bitwise_eq(rem)
                            || ((k.header & HEADER_EQ_MASK) == rem_hdr
                                && if k.is_all_immediate() {
                                    let &[b0, b1] = k.as_aval_slice() else {
                                        unreachable!("len checked == 2");
                                    };
                                    b0.bitwise_eq(r0) && b1.bitwise_eq(r1)
                                } else {
                                    k.eq_val_slow(rem, shapes)
                                });
                        if !same {
                            kept.push((k, v));
                        }
                    }
                } else {
                    for &(k, v) in entries {
                        if !k.eq_val(rem, shapes) {
                            kept.push((k, v));
                        }
                    }
                }
            } else {
                for &(k, v) in entries {
                    if !keys_set.contains_fast(k, shapes, bump, span)? {
                        kept.push((k, v));
                    }
                }
            }
            let slice = kept.into_slice();
            if slice.len() == entries.len() {
                return Ok(self);
            }
            return Ok(Self::canonicalize_sorted_unique_func(slice, shapes, bump));
        }
        let mut orig_len = 0usize;
        let mut kept = BumpVec::new(bump);
        self.for_each_entry(shapes, span, |k, v| {
            orig_len += 1;
            if !keys_set.contains_fast(k, shapes, bump, span)? {
                kept.push((k, v));
            }
            Ok(true)
        })?;
        let slice = kept.into_slice();
        if slice.len() == orig_len {
            return Ok(self);
        }
        Ok(Self::canonicalize_sorted_unique_func(slice, shapes, bump))
    }

    /// Evaluates a multi-step `EXCEPT` path update `[self EXCEPT ![p0]...[pk] = f(@)]`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if container is not a function or `new_val_fn` fails.
    pub fn except_path(
        self,
        path: &[ExceptStepVal<'a>],
        new_val_fn: impl FnOnce(Self) -> EvalResult<Self>,
        shapes: &ShapeTable,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<Self> {
        let Some((head, tail)) = path.split_first() else {
            return new_val_fn(self);
        };
        let apply_tail = |old_child: Self| -> EvalResult<Self> {
            old_child.except_path(tail, new_val_fn, shapes, bump, span)
        };
        match *head {
            ExceptStepVal::Field(fid) => {
                self.except_single_field(fid, apply_tail, shapes, bump, span)
            }
            ExceptStepVal::Key(k) => self.except_single_index(k, apply_tail, shapes, bump, span),
        }
    }

    // -----------------------------------------------------------------------
    // Arena promotion & Value <-> AVal conversion
    // -----------------------------------------------------------------------

    /// Deeply clones this value into `dst`, allocating independent copies of every
    /// non-immediate subtree so `dst` never retains pointers into `src`'s arena.
    #[inline]
    #[must_use]
    pub fn clone_in(self, dst: &Bump) -> AVal<'_> {
        self.clone_in_impl(dst, false)
    }

    /// Clones this value into `dst`, zero-copy borrowing [`FLAG_IMMORTAL`] subtrees
    /// when `dst` is non-immortal.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that every [`FLAG_IMMORTAL`] allocation reachable
    /// from `self` outlives `dst` and any [`AVal::raw_parts`] derived from the
    /// returned value.
    #[inline]
    #[must_use]
    pub unsafe fn clone_in_borrowing_immortal(self, dst: &Bump) -> AVal<'_> {
        self.clone_in_impl(dst, !dst.is_immortal())
    }

    #[inline]
    fn clone_in_impl(self, dst: &Bump, skip_imm: bool) -> AVal<'_> {
        if self.is_immediate() || (skip_imm && self.is_immortal()) {
            // SAFETY: Immediate tags carry zero pointers; when `skip_imm` is set, the
            // caller of `clone_in_borrowing_immortal` guarantees `FLAG_IMMORTAL` allocations
            // outlive the destination lifetime `'b`.
            return AVal {
                header: self.header,
                payload: self.payload,
                _marker: PhantomData,
            };
        }
        self.clone_in_slow(dst, skip_imm)
    }

    #[allow(clippy::too_many_lines)]
    fn clone_in_slow(self, dst: &Bump, skip_imm: bool) -> AVal<'_> {
        let imm = dst.is_immortal();
        let copy_flags = (self.flags() & !FLAG_IMMORTAL) | if imm { FLAG_IMMORTAL } else { 0 };
        match self.tag() {
            TAG_INT_RANGE_BOX => {
                let (lo, hi) = self.as_int_range_box();
                let boxed = dst.alloc_one((lo, hi));
                AVal::from_parts(
                    TAG_INT_RANGE_BOX,
                    copy_flags,
                    0,
                    0,
                    std::ptr::from_ref(boxed) as usize as u64,
                )
            }
            TAG_SET | TAG_SEQ | TAG_RECORD | TAG_DENSE_ATOM_FUNC => {
                let src = self.as_aval_slice();
                if src.is_empty() && self.tag() == TAG_SEQ {
                    return AVal::empty_seq();
                }
                let cloned = if self.is_all_immediate() {
                    // SAFETY: All elements of `src` are immediate values carrying zero arena pointers.
                    unsafe { clone_raw_slice::<AVal<'_>, AVal<'_>>(src, dst) }
                } else {
                    clone_aval_slice_mut(src, dst, skip_imm)
                };
                AVal::from_parts(
                    self.tag(),
                    copy_flags,
                    self.aux(),
                    u32::try_from(cloned.len()).expect("len fits u32"),
                    cloned.as_ptr() as usize as u64,
                )
            }
            TAG_SPARSE_ATOM_FUNC => {
                let src = self.as_sparse_atom_entries();
                // SAFETY: `clone_raw_slice` copies `Copy` entries; non-immediate values are cloned below.
                let cloned =
                    unsafe { clone_raw_slice::<(AtomId, AVal<'_>), (AtomId, AVal<'_>)>(src, dst) };
                if !self.is_all_immediate() {
                    for slot in cloned.iter_mut() {
                        if slot.1.tag() >= FIRST_PTR_TAG && !(skip_imm && slot.1.is_immortal()) {
                            slot.1 = slot.1.clone_in_slow(dst, skip_imm);
                        }
                    }
                }
                AVal::from_parts(
                    TAG_SPARSE_ATOM_FUNC,
                    copy_flags,
                    0,
                    u32::try_from(cloned.len()).expect("sparse atom func len fits u32"),
                    cloned.as_ptr() as usize as u64,
                )
            }
            TAG_DENSE_INT_FUNC => {
                let df = self.as_dense_int_func();
                let vals: &[AVal<'_>] = if self.is_all_immediate() {
                    // SAFETY: All elements of `df.vals` are immediate values carrying zero arena pointers.
                    unsafe { clone_raw_slice::<AVal<'_>, AVal<'_>>(df.vals, dst) }
                } else {
                    clone_aval_slice_mut(df.vals, dst, skip_imm)
                };
                let boxed = dst.alloc_one(DenseIntFunc {
                    base: df.base,
                    vals,
                });
                AVal::from_parts(
                    TAG_DENSE_INT_FUNC,
                    copy_flags,
                    0,
                    0,
                    std::ptr::from_ref(boxed) as usize as u64,
                )
            }
            TAG_FUNC => {
                let src = self.as_func_entries();
                // SAFETY: Every non-immediate slot is cloned into `dst` below unless skipping immortal -> worker.
                let cloned = unsafe {
                    clone_raw_slice::<(AVal<'_>, AVal<'_>), (AVal<'_>, AVal<'_>)>(src, dst)
                };
                for slot in cloned.iter_mut() {
                    if slot.0.tag() >= FIRST_PTR_TAG && !(skip_imm && slot.0.is_immortal()) {
                        slot.0 = slot.0.clone_in_slow(dst, skip_imm);
                    }
                    if slot.1.tag() >= FIRST_PTR_TAG && !(skip_imm && slot.1.is_immortal()) {
                        slot.1 = slot.1.clone_in_slow(dst, skip_imm);
                    }
                }
                AVal::from_parts(
                    TAG_FUNC,
                    copy_flags,
                    0,
                    u32::try_from(cloned.len()).expect("func len fits u32"),
                    cloned.as_ptr() as usize as u64,
                )
            }
            TAG_LAZY_SET => {
                let cloned = match *self.as_lazy_set() {
                    ALazySet::Builtin(b) => ALazySet::Builtin(b),
                    ALazySet::FuncSet { domain, codomain } => ALazySet::FuncSet {
                        domain: domain.clone_in_impl(dst, skip_imm),
                        codomain: codomain.clone_in_impl(dst, skip_imm),
                    },
                    ALazySet::RecordSet { shape, fields } => ALazySet::RecordSet {
                        shape,
                        fields: dst.alloc_from_iter_len(
                            fields.len(),
                            fields
                                .iter()
                                .map(|&(k, v)| (k, v.clone_in_impl(dst, skip_imm))),
                        ),
                    },
                    ALazySet::Subset(s) => ALazySet::Subset(s.clone_in_impl(dst, skip_imm)),
                    ALazySet::Seq(s) => ALazySet::Seq(s.clone_in_impl(dst, skip_imm)),
                    ALazySet::Union(parts) => ALazySet::Union(dst.alloc_from_iter_len(
                        parts.len(),
                        parts.iter().map(|p| p.clone_in_impl(dst, skip_imm)),
                    )),
                    ALazySet::Intersect(parts) => ALazySet::Intersect(dst.alloc_from_iter_len(
                        parts.len(),
                        parts.iter().map(|p| p.clone_in_impl(dst, skip_imm)),
                    )),
                    ALazySet::Diff(l, r) => ALazySet::Diff(
                        l.clone_in_impl(dst, skip_imm),
                        r.clone_in_impl(dst, skip_imm),
                    ),
                    ALazySet::Cross(parts) => ALazySet::Cross(dst.alloc_from_iter_len(
                        parts.len(),
                        parts.iter().map(|p| p.clone_in_impl(dst, skip_imm)),
                    )),
                };
                AVal::from_parts(
                    TAG_LAZY_SET,
                    copy_flags,
                    0,
                    0,
                    std::ptr::from_ref(dst.alloc_one(cloned)) as usize as u64,
                )
            }
            _ => unreachable!("non-immediate tag unhandled in clone_in_slow"),
        }
    }

    /// Converts an owned [`Value`] into a canonical [`AVal`] inside `bump`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] only if `Value` is malformed (never for well-formed values).
    #[allow(clippy::too_many_lines)]
    pub fn from_value(val: &Value, shapes: &ShapeTable, bump: &'a Bump) -> EvalResult<Self> {
        match val {
            Value::Bool(b) => Ok(Self::bool_val(*b)),
            Value::Int(n) => Ok(Self::int(*n)),
            Value::Str(s) => Ok(Self::str_id(*s)),
            Value::Atom(a) => Ok(Self::atom(*a)),
            Value::AtomSet(m) => Ok(Self::atom_set(*m)),
            Value::IntRange(lo, hi) => Ok(Self::make_int_range(*lo, *hi, bump)),
            Value::Set(items) => {
                let mut conv = Vec::with_capacity(items.len());
                for it in items.iter() {
                    conv.push(Self::from_value(it, shapes, bump)?);
                }
                Self::make_set(&conv, shapes, bump, Span::default())
            }
            Value::Seq(items) => {
                if items.is_empty() {
                    return Ok(Self::empty_seq());
                }
                let mut conv = Vec::with_capacity(items.len());
                for it in items.iter() {
                    conv.push(Self::from_value(it, shapes, bump)?);
                }
                Ok(Self::make_seq(&conv, bump))
            }
            Value::Record(fields) => {
                if fields.is_empty() {
                    return Ok(Self::empty_seq());
                }
                let mut sorted: Vec<(StrId, Self)> = Vec::with_capacity(fields.len());
                for (k, v) in fields.iter() {
                    sorted.push((*k, Self::from_value(v, shapes, bump)?));
                }
                sorted.sort_unstable_by_key(|(k, _)| *k);
                let fids: Vec<StrId> = sorted.iter().map(|(k, _)| *k).collect();
                let shape = shapes.intern_sorted(&fids);
                let vals =
                    bump.alloc_from_iter_len(sorted.len(), sorted.into_iter().map(|(_, v)| v));
                Ok(Self::from_record_slice(shape, vals, bump.is_immortal()))
            }
            Value::AtomFunc(entries) => {
                if entries.is_empty() {
                    return Ok(Self::empty_seq());
                }
                let mut conv = Vec::with_capacity(entries.len());
                for (k, v) in entries.iter() {
                    conv.push((Self::atom(*k), Self::from_value(v, shapes, bump)?));
                }
                Self::make_func(&conv, shapes, bump, Span::default())
            }
            Value::Func(entries) => {
                if entries.is_empty() {
                    return Ok(Self::empty_seq());
                }
                let mut conv = Vec::with_capacity(entries.len());
                for (k, v) in entries.iter() {
                    conv.push((
                        Self::from_value(k, shapes, bump)?,
                        Self::from_value(v, shapes, bump)?,
                    ));
                }
                Self::make_func(&conv, shapes, bump, Span::default())
            }
            Value::LazySet(lazy) => {
                let alazy = match lazy.as_ref() {
                    LazySet::Builtin(b) => ALazySet::Builtin(*b),
                    LazySet::FuncSet { domain, codomain } => ALazySet::FuncSet {
                        domain: Self::from_value(domain, shapes, bump)?,
                        codomain: Self::from_value(codomain, shapes, bump)?,
                    },
                    LazySet::RecordSet(fields) => {
                        let mut conv = Vec::with_capacity(fields.len());
                        for (k, v) in fields.iter() {
                            if !conv.iter().any(|(ek, _)| ek == k) {
                                conv.push((*k, Self::from_value(v, shapes, bump)?));
                            }
                        }
                        if !record_fields_sorted(&conv) && all_non_lazy_finite(&conv) {
                            conv.sort_unstable_by_key(|(k, _)| *k);
                        }
                        let shape = if conv.is_empty() {
                            None
                        } else {
                            let mut fids: Vec<StrId> = conv.iter().map(|(k, _)| *k).collect();
                            fids.sort_unstable();
                            Some(shapes.intern_sorted(&fids))
                        };
                        ALazySet::RecordSet {
                            shape,
                            fields: bump.alloc_slice_copy(&conv),
                        }
                    }
                    LazySet::Subset(s) => ALazySet::Subset(Self::from_value(s, shapes, bump)?),
                    LazySet::Seq(s) => ALazySet::Seq(Self::from_value(s, shapes, bump)?),
                    LazySet::Union(parts) => {
                        let mut conv = Vec::with_capacity(parts.len());
                        for p in parts.iter() {
                            conv.push(Self::from_value(p, shapes, bump)?);
                        }
                        ALazySet::Union(bump.alloc_slice_copy(&conv))
                    }
                    LazySet::Intersect(parts) => {
                        let mut conv = Vec::with_capacity(parts.len());
                        for p in parts.iter() {
                            conv.push(Self::from_value(p, shapes, bump)?);
                        }
                        ALazySet::Intersect(bump.alloc_slice_copy(&conv))
                    }
                    LazySet::Diff(l, r) => ALazySet::Diff(
                        Self::from_value(l, shapes, bump)?,
                        Self::from_value(r, shapes, bump)?,
                    ),
                    LazySet::Cross(parts) => {
                        let mut conv = Vec::with_capacity(parts.len());
                        for p in parts.iter() {
                            conv.push(Self::from_value(p, shapes, bump)?);
                        }
                        ALazySet::Cross(bump.alloc_slice_copy(&conv))
                    }
                };
                Ok(Self::lazy_set_ptr_with_shapes(
                    bump.alloc_one(alazy),
                    shapes,
                    bump.is_immortal(),
                ))
            }
        }
    }

    /// Converts this arena [`AVal`] back into a canonical heap [`Value`] (for traces/diagnostics).
    ///
    /// # Panics
    ///
    /// Panics if a concrete value invariant is violated (e.g. non-concrete set element).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn to_value(self, shapes: &ShapeTable) -> Value {
        match self.tag() {
            TAG_BOOL => Value::Bool(self.payload != 0),
            TAG_INT => Value::Int(self.payload.cast_signed()),
            TAG_STR => Value::Str(StrId(self.aux())),
            TAG_ATOM => Value::Atom(AtomId(self.aux())),
            TAG_ATOM_SET => Value::AtomSet(self.payload),
            TAG_INT_SET => {
                let mut bits = self.payload;
                let mut items = Vec::with_capacity(bits.count_ones() as usize);
                while bits != 0 {
                    let b = bits.trailing_zeros();
                    bits &= bits - 1;
                    items.push(Value::Int(i64::from(b)));
                }
                Value::make_set(items, Span::default()).expect("IntSet elements are concrete")
            }
            TAG_STR_SET => {
                let mut bits = self.payload;
                let mut items = Vec::with_capacity(bits.count_ones() as usize);
                while bits != 0 {
                    let b = bits.trailing_zeros();
                    bits &= bits - 1;
                    items.push(Value::Str(StrId(u16::try_from(b).expect("bit < 64"))));
                }
                Value::make_set(items, Span::default()).expect("StrSet elements are concrete")
            }
            TAG_INT_RANGE => {
                let (lo, hi) = self.as_int_range_inline();
                Value::make_int_range(lo, hi)
            }
            TAG_INT_RANGE_BOX => {
                let (lo, hi) = self.as_int_range_box();
                Value::make_int_range(lo, hi)
            }
            TAG_SET => {
                let items: Vec<Value> = self
                    .as_aval_slice()
                    .iter()
                    .map(|v| v.to_value(shapes))
                    .collect();
                Value::make_set(items, Span::default()).expect("AVal::Set elements are finite")
            }
            TAG_SEQ => {
                let items: Vec<Value> = self
                    .as_aval_slice()
                    .iter()
                    .map(|v| v.to_value(shapes))
                    .collect();
                Value::Seq(Arc::from(items))
            }
            TAG_RECORD => shapes.with_fields(ShapeId(self.aux()), |fields| {
                let vals = self.as_aval_slice();
                let pairs: Vec<(StrId, Value)> = fields
                    .iter()
                    .zip(vals.iter())
                    .map(|(&fid, v)| (fid, v.to_value(shapes)))
                    .collect();
                Value::make_record(pairs)
            }),
            TAG_DENSE_ATOM_FUNC => {
                let base = self.aux();
                let entries: Vec<(AtomId, Value)> = self
                    .as_aval_slice()
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        (
                            AtomId(base + u16::try_from(i).expect("atom fits u16")),
                            v.to_value(shapes),
                        )
                    })
                    .collect();
                Value::AtomFunc(Arc::from(entries))
            }
            TAG_SPARSE_ATOM_FUNC => {
                let entries: Vec<(AtomId, Value)> = self
                    .as_sparse_atom_entries()
                    .iter()
                    .map(|(k, v)| (*k, v.to_value(shapes)))
                    .collect();
                Value::AtomFunc(Arc::from(entries))
            }
            TAG_DENSE_INT_FUNC => {
                let df = self.as_dense_int_func();
                let pairs: Vec<(Value, Value)> = df
                    .vals
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        (
                            Value::Int(df.base + i64::try_from(i).unwrap_or(0)),
                            v.to_value(shapes),
                        )
                    })
                    .collect();
                Value::make_func(pairs, Span::default()).expect("DenseIntFunc keys are concrete")
            }
            TAG_FUNC => {
                let pairs: Vec<(Value, Value)> = self
                    .as_func_entries()
                    .iter()
                    .map(|(k, v)| (k.to_value(shapes), v.to_value(shapes)))
                    .collect();
                Value::make_func(pairs, Span::default()).expect("Func keys are canonical")
            }
            TAG_LAZY_SET => {
                let l = match *self.as_lazy_set() {
                    ALazySet::Builtin(b) => LazySet::Builtin(b),
                    ALazySet::FuncSet { domain, codomain } => LazySet::FuncSet {
                        domain: domain.to_value(shapes),
                        codomain: codomain.to_value(shapes),
                    },
                    ALazySet::RecordSet { fields, .. } => {
                        let rec: Vec<(StrId, Value)> = fields
                            .iter()
                            .map(|(k, v)| (*k, v.to_value(shapes)))
                            .collect();
                        LazySet::RecordSet(Arc::from(rec))
                    }
                    ALazySet::Subset(s) => LazySet::Subset(s.to_value(shapes)),
                    ALazySet::Seq(s) => LazySet::Seq(s.to_value(shapes)),
                    ALazySet::Union(parts) => LazySet::Union(Arc::from(
                        parts.iter().map(|p| p.to_value(shapes)).collect::<Vec<_>>(),
                    )),
                    ALazySet::Intersect(parts) => LazySet::Intersect(Arc::from(
                        parts.iter().map(|p| p.to_value(shapes)).collect::<Vec<_>>(),
                    )),
                    ALazySet::Diff(l, r) => LazySet::Diff(l.to_value(shapes), r.to_value(shapes)),
                    ALazySet::Cross(parts) => LazySet::Cross(Arc::from(
                        parts.iter().map(|p| p.to_value(shapes)).collect::<Vec<_>>(),
                    )),
                };
                Value::LazySet(Arc::new(l))
            }
            _ => unreachable!("unknown AVal tag"),
        }
    }

    /// Formats this [`AVal`] in standard TLA+ syntax.
    #[must_use]
    pub fn format_tla(self, intern: &InternTable, shapes: &ShapeTable) -> String {
        self.to_value(shapes).format_tla(intern)
    }
}

/// One step in a resolved `EXCEPT` path for [`AVal::except_path`].
#[derive(Clone, Copy, Debug)]
pub enum ExceptStepVal<'a> {
    Field(StrId),
    Key(AVal<'a>),
}

#[inline]
#[allow(clippy::mut_from_ref)]
unsafe fn clone_raw_slice<'b, T: Copy, U: Copy>(src: &[T], dst: &'b Bump) -> &'b mut [U] {
    const {
        assert!(size_of::<T>() == size_of::<U>());
        assert!(align_of::<T>() <= 8 && align_of::<U>() <= 8);
    }
    if src.is_empty() {
        return &mut [];
    }
    let words = size_of_val(src).div_ceil(8);
    let ptr = dst.alloc_words(words).cast::<U>();
    // SAFETY: Caller ensures `src` contains no shorter-lived pointers not overwritten before `'b` escape.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr().cast::<U>(), ptr, src.len());
        std::slice::from_raw_parts_mut(ptr, src.len())
    }
}

#[allow(clippy::mut_from_ref)]
fn clone_aval_slice_mut<'b>(src: &[AVal<'_>], dst: &'b Bump, skip_imm: bool) -> &'b mut [AVal<'b>] {
    // SAFETY: Non-immediate slots are cloned into `dst` below (unless `skip_imm` borrows immortal).
    let out = unsafe { clone_raw_slice::<AVal<'_>, AVal<'b>>(src, dst) };
    for slot in out.iter_mut() {
        if slot.tag() >= FIRST_PTR_TAG && !(skip_imm && (slot.flags() & FLAG_IMMORTAL) != 0) {
            *slot = slot.clone_in_slow(dst, skip_imm);
        }
    }
    out
}

#[derive(Clone, Copy)]
enum SetIterKind<'a> {
    AtomBits(u64),
    IntBits(u64),
    StrBits(u64),
    Range { cur: i64, last: i64, done: bool },
    Slice(&'a [AVal<'a>]),
}

#[derive(Clone, Copy)]
struct AValSetIter<'a>(SetIterKind<'a>);

impl<'a> AValSetIter<'a> {
    #[inline]
    const fn empty() -> Self {
        Self(SetIterKind::Slice(&[]))
    }

    #[inline]
    const fn from_slice(slice: &'a [AVal<'a>]) -> Self {
        Self(SetIterKind::Slice(slice))
    }

    #[inline]
    fn from_non_lazy(val: AVal<'a>) -> Option<Self> {
        let kind = match val.tag() {
            TAG_ATOM_SET => SetIterKind::AtomBits(val.payload),
            TAG_INT_SET => SetIterKind::IntBits(val.payload),
            TAG_STR_SET => SetIterKind::StrBits(val.payload),
            TAG_INT_RANGE => {
                let (lo, hi) = val.as_int_range_inline();
                if lo > hi {
                    SetIterKind::Slice(&[])
                } else {
                    SetIterKind::Range {
                        cur: lo,
                        last: hi,
                        done: false,
                    }
                }
            }
            TAG_INT_RANGE_BOX => {
                let (lo, hi) = val.as_int_range_box();
                if lo > hi {
                    SetIterKind::Slice(&[])
                } else {
                    SetIterKind::Range {
                        cur: lo,
                        last: hi,
                        done: false,
                    }
                }
            }
            TAG_SET => SetIterKind::Slice(val.as_aval_slice()),
            _ => return None,
        };
        Some(Self(kind))
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn next(&mut self) -> Option<AVal<'a>> {
        match &mut self.0 {
            SetIterKind::AtomBits(bits) => {
                if *bits == 0 {
                    return None;
                }
                let b = bits.trailing_zeros() as u16;
                *bits &= *bits - 1;
                Some(AVal::atom(AtomId(b)))
            }
            SetIterKind::IntBits(bits) => {
                if *bits == 0 {
                    return None;
                }
                let b = bits.trailing_zeros();
                *bits &= *bits - 1;
                Some(AVal::int(i64::from(b)))
            }
            SetIterKind::StrBits(bits) => {
                if *bits == 0 {
                    return None;
                }
                let b = bits.trailing_zeros() as u16;
                *bits &= *bits - 1;
                Some(AVal::str_id(StrId(b)))
            }
            SetIterKind::Range { cur, last, done } => {
                if *done {
                    return None;
                }
                let out = AVal::int(*cur);
                if *cur == *last {
                    *done = true;
                } else {
                    *cur += 1;
                }
                Some(out)
            }
            SetIterKind::Slice(slice) => {
                let (&first, rest) = slice.split_first()?;
                *slice = rest;
                Some(first)
            }
        }
    }
}

#[derive(Clone, Copy)]
enum EntryIterKind<'a, 's> {
    IntSeq {
        base: i64,
        vals: &'a [AVal<'a>],
    },
    DenseAtom {
        base: u16,
        vals: &'a [AVal<'a>],
    },
    SparseAtom {
        entries: &'a [(AtomId, AVal<'a>)],
    },
    StaticRecord {
        fields: &'s [StrId],
        vals: &'a [AVal<'a>],
    },
    Func {
        entries: &'a [(AVal<'a>, AVal<'a>)],
    },
}

#[derive(Clone, Copy)]
struct AValEntryIter<'a, 's>(EntryIterKind<'a, 's>);

impl<'a, 's> AValEntryIter<'a, 's> {
    #[inline]
    fn from_val(val: AVal<'a>, shapes: &'s ShapeTable) -> Option<Self> {
        let kind = match val.tag() {
            TAG_SEQ => EntryIterKind::IntSeq {
                base: 1,
                vals: val.as_aval_slice(),
            },
            TAG_DENSE_INT_FUNC => {
                let df = val.as_dense_int_func();
                EntryIterKind::IntSeq {
                    base: df.base,
                    vals: df.vals,
                }
            }
            TAG_DENSE_ATOM_FUNC => EntryIterKind::DenseAtom {
                base: val.aux(),
                vals: val.as_aval_slice(),
            },
            TAG_SPARSE_ATOM_FUNC => EntryIterKind::SparseAtom {
                entries: val.as_sparse_atom_entries(),
            },
            TAG_RECORD => {
                let fields = shapes.static_fields(ShapeId(val.aux()))?;
                EntryIterKind::StaticRecord {
                    fields,
                    vals: val.as_aval_slice(),
                }
            }
            TAG_FUNC => EntryIterKind::Func {
                entries: val.as_func_entries(),
            },
            _ => return None,
        };
        Some(Self(kind))
    }

    #[inline]
    fn next(&mut self) -> Option<(AVal<'a>, AVal<'a>)> {
        match &mut self.0 {
            EntryIterKind::IntSeq { base, vals } => {
                let (&v, rest) = vals.split_first()?;
                let k = AVal::int(*base);
                *base = base.wrapping_add(1);
                *vals = rest;
                Some((k, v))
            }
            EntryIterKind::DenseAtom { base, vals } => {
                let (&v, rest) = vals.split_first()?;
                let k = AVal::atom(AtomId(*base));
                *base = base.wrapping_add(1);
                *vals = rest;
                Some((k, v))
            }
            EntryIterKind::SparseAtom { entries } => {
                let (&(a, v), rest) = entries.split_first()?;
                *entries = rest;
                Some((AVal::atom(a), v))
            }
            EntryIterKind::StaticRecord { fields, vals } => {
                let (&fid, frest) = fields.split_first()?;
                let (&v, vrest) = vals.split_first()?;
                *fields = frest;
                *vals = vrest;
                Some((AVal::str_id(fid), v))
            }
            EntryIterKind::Func { entries } => {
                let (&(k, v), rest) = entries.split_first()?;
                *entries = rest;
                Some((k, v))
            }
        }
    }
}

#[inline]
fn func_linear_find<'a>(
    entries: &'a [(AVal<'a>, AVal<'a>)],
    key: AVal<'a>,
    shapes: &ShapeTable,
) -> Option<AVal<'a>> {
    if key.tag() <= TAG_ATOM {
        for &(k, v) in entries {
            if k.bitwise_eq(key) {
                return Some(v);
            }
        }
        return None;
    }
    if key.is_immediate_value() {
        for &(k, v) in entries {
            if k.bitwise_eq(key) {
                return Some(v);
            }
            if k.tag() >= FIRST_PTR_TAG && k.eq_val_slow(key, shapes) {
                return Some(v);
            }
        }
        return None;
    }
    if key.tag() == TAG_RECORD && key.is_all_immediate() {
        let khdr = key.header & HEADER_EQ_MASK;
        let ka = key.as_aval_slice();
        if ka.len() == 2 {
            let &[k0, k1] = ka else {
                unreachable!("len checked == 2");
            };
            for &(k, v) in entries {
                if k.bitwise_eq(key) {
                    return Some(v);
                }
                if (k.header & HEADER_EQ_MASK) == khdr {
                    let &[b0, b1] = k.as_aval_slice() else {
                        unreachable!("header matches len == 2");
                    };
                    if k.is_all_immediate() {
                        if b0.bitwise_eq(k0) && b1.bitwise_eq(k1) {
                            return Some(v);
                        }
                    } else if k.eq_val_slow(key, shapes) {
                        return Some(v);
                    }
                }
            }
            return None;
        }
        for &(k, v) in entries {
            if k.bitwise_eq(key) {
                return Some(v);
            }
            if (k.header & HEADER_EQ_MASK) == khdr {
                if k.is_all_immediate() {
                    let kb = k.as_aval_slice();
                    if ka.iter().zip(kb.iter()).all(|(x, y)| x.bitwise_eq(*y)) {
                        return Some(v);
                    }
                } else if k.eq_val_slow(key, shapes) {
                    return Some(v);
                }
            }
        }
        return None;
    }
    if key.tag() == TAG_SEQ {
        let ks = key.as_aval_slice();
        for &(k, v) in entries {
            if k.bitwise_eq(key) || (k.tag() == TAG_SEQ && slice_eq(k.as_aval_slice(), ks, shapes))
            {
                return Some(v);
            }
        }
        return None;
    }
    for &(k, v) in entries {
        if k.eq_val(key, shapes) {
            return Some(v);
        }
    }
    None
}

#[inline]
fn slice_eq<'a>(a: &'a [AVal<'a>], b: &'a [AVal<'a>], shapes: &ShapeTable) -> bool {
    if a.len() != b.len() {
        return false;
    }
    if std::ptr::eq(a.as_ptr(), b.as_ptr()) {
        return true;
    }
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.eq_val(y, shapes) {
            return false;
        }
    }
    true
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn cmp_imm_val(a: AVal<'_>, b: AVal<'_>) -> Ordering {
    if a.bitwise_eq(b) {
        return Ordering::Equal;
    }
    let ra = a.tag();
    let rb = b.tag();
    if ra != rb {
        return ra.cmp(&rb);
    }
    match ra {
        TAG_BOOL => (a.payload != 0).cmp(&(b.payload != 0)),
        TAG_INT => a.payload.cast_signed().cmp(&b.payload.cast_signed()),
        TAG_STR | TAG_ATOM => a.aux().cmp(&b.aux()),
        TAG_ATOM_SET | TAG_INT_SET | TAG_STR_SET => a.payload.cmp(&b.payload),
        TAG_INT_RANGE => a.as_int_range_inline().cmp(&b.as_int_range_inline()),
        _ => unreachable!("non-immediate tag passed to cmp_imm_val"),
    }
}

#[inline]
fn slice_cmp<'a>(a: &'a [AVal<'a>], b: &'a [AVal<'a>], shapes: &ShapeTable) -> Ordering {
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.bitwise_eq(y) {
            continue;
        }
        let c = if x.is_immediate() && y.is_immediate() {
            cmp_imm_val(x, y)
        } else {
            x.cmp_val(y, shapes)
        };
        if c != Ordering::Equal {
            return c;
        }
    }
    a.len().cmp(&b.len())
}

fn lazy_is_finite_non_func(lazy: &ALazySet<'_>) -> bool {
    match lazy {
        ALazySet::Builtin(_) | ALazySet::Seq(_) => false,
        ALazySet::FuncSet { domain, codomain } => domain.is_finite() && codomain.is_finite(),
        ALazySet::RecordSet { fields, .. } => fields.iter().all(|(_, s)| s.is_finite()),
        ALazySet::Subset(s) => s.is_finite(),
        ALazySet::Union(parts) | ALazySet::Cross(parts) => parts.iter().all(|p| p.is_finite()),
        ALazySet::Intersect(parts) => parts.iter().any(|p| p.is_finite()),
        ALazySet::Diff(lhs, _) => lhs.is_finite(),
    }
}

fn lazy_is_finite(lazy: &ALazySet<'_>, _shapes: &ShapeTable) -> bool {
    lazy_is_finite_non_func(lazy)
}

fn lazy_is_empty_cross(lazy: &ALazySet<'_>, shapes: &ShapeTable) -> bool {
    matches!(
        lazy,
        ALazySet::Cross(parts) if parts.iter().any(|p| p.is_empty_set(shapes))
    )
}

fn subset_base_exceeds_enum_limit<'b>(
    base: AVal<'b>,
    shapes: &ShapeTable,
    bump: &'b Bump,
    span: Span,
) -> EvalResult<bool> {
    if !base.is_finite() {
        return Ok(false);
    }
    Ok(base.cardinality(shapes, bump, span)? > 24)
}

fn subset_cardinality<'b>(
    base: AVal<'b>,
    shapes: &ShapeTable,
    bump: &'b Bump,
    span: Span,
) -> EvalResult<i64> {
    if !base.is_finite() {
        return Err(EvalError::new(
            EvalErrorKind::InfiniteSet {
                message: "Attempted to compute Cardinality of infinite set".to_owned(),
            },
            span,
        ));
    }
    let base_len = base.cardinality(shapes, bump, span)?;
    if (0..63).contains(&base_len) {
        Ok(1i64 << base_len)
    } else {
        Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "Cardinality of SUBSET overflows i64".to_owned(),
            },
            span,
        ))
    }
}

fn funcset_cardinality<'b>(
    domain: AVal<'b>,
    codomain: AVal<'b>,
    shapes: &ShapeTable,
    bump: &'b Bump,
    span: Span,
) -> EvalResult<i64> {
    if !domain.is_finite() || !codomain.is_finite() {
        return Err(EvalError::new(
            EvalErrorKind::InfiniteSet {
                message: "Attempted to compute Cardinality of infinite set".to_owned(),
            },
            span,
        ));
    }
    let d = domain.cardinality(shapes, bump, span)?;
    let c = codomain.cardinality(shapes, bump, span)?;
    if d == 0 || c == 1 {
        return Ok(1);
    }
    if c == 0 {
        return Ok(0);
    }
    u32::try_from(d)
        .ok()
        .and_then(|exp| c.checked_pow(exp))
        .ok_or_else(|| {
            EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Cardinality of function set overflows i64".to_owned(),
                },
                span,
            )
        })
}

fn funcset_exceeds_enum_limit<'b>(
    domain: AVal<'b>,
    codomain: AVal<'b>,
    shapes: &ShapeTable,
    bump: &'b Bump,
    span: Span,
) -> EvalResult<bool> {
    if !domain.is_finite() || !codomain.is_finite() {
        return Ok(false);
    }
    let d = domain.cardinality(shapes, bump, span)?;
    let c = codomain.cardinality(shapes, bump, span)?;
    if d == 0 || c <= 1 {
        return Ok(false);
    }
    Ok(u128::try_from(c)
        .ok()
        .zip(u32::try_from(d).ok())
        .and_then(|(cb, de)| cb.checked_pow(de))
        .is_none_or(|n| n > MAX_ENUM_SET_CARD_U128))
}

fn subset_gt24_eq_non_subset<'b>(
    base: AVal<'b>,
    other: AVal<'b>,
    shapes: &ShapeTable,
    bump: &'b Bump,
    span: Span,
) -> EvalResult<bool> {
    let canon_other = if other.tag() == TAG_LAZY_SET {
        let c = other.to_canonical(bump, shapes, span)?;
        if c.tag() == TAG_LAZY_SET {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "SUBSET of set with > 24 elements exceeds enumeration limit"
                        .to_owned(),
                },
                span,
            ));
        }
        c
    } else {
        other
    };
    let base_len = base.cardinality(shapes, bump, span)?;
    let other_len = canon_other.cardinality(shapes, bump, span)?;
    if !(0..63).contains(&base_len) || (1i64 << base_len) != other_len {
        return Ok(false);
    }
    if !canon_other.contains_fast(AVal::empty_set(), shapes, bump, span)? {
        return Ok(false);
    }
    AVal::make_subset(base, bump)
        .enumerate_slice(shapes, bump, span)
        .map(|_| unreachable!("base_len > 24 always errors"))
}

#[cold]
fn func_find_lazy_idx<'a>(
    entries: &'a [(AVal<'a>, AVal<'a>)],
    key: AVal<'a>,
    shapes: &ShapeTable,
    span: Span,
) -> EvalResult<Option<usize>> {
    let scratch = Bump::with_capacity_bytes(1024);
    let canon_key = if key.has_lazy_set() {
        key.canonicalize_finite_lazy_sets(&scratch, shapes, span)?
    } else {
        key
    };
    for (idx, &(k, _)) in entries.iter().enumerate() {
        if k.tla_eq(canon_key, shapes, span)? {
            return Ok(Some(idx));
        }
    }
    Ok(None)
}

fn lazy_cmp(a: &ALazySet<'_>, b: &ALazySet<'_>, shapes: &ShapeTable) -> Ordering {
    let rank = |l: &ALazySet<'_>| -> u8 {
        match l {
            ALazySet::Builtin(_) => 0,
            ALazySet::FuncSet { .. } => 1,
            ALazySet::RecordSet { .. } => 2,
            ALazySet::Subset(_) => 3,
            ALazySet::Seq(_) => 4,
            ALazySet::Union(_) => 5,
            ALazySet::Intersect(_) => 6,
            ALazySet::Diff(_, _) => 7,
            ALazySet::Cross(_) => 8,
        }
    };
    let ra = rank(a);
    let rb = rank(b);
    if ra != rb {
        return ra.cmp(&rb);
    }
    match (a, b) {
        (ALazySet::Builtin(x), ALazySet::Builtin(y)) => x.cmp(y),
        (
            ALazySet::FuncSet {
                domain: da,
                codomain: ca,
            },
            ALazySet::FuncSet {
                domain: db,
                codomain: cb,
            },
        ) => da
            .cmp_val(*db, shapes)
            .then_with(|| ca.cmp_val(*cb, shapes)),
        (ALazySet::RecordSet { fields: fa, .. }, ALazySet::RecordSet { fields: fb, .. }) => {
            if record_fields_sorted(fa) && record_fields_sorted(fb) {
                for ((ka, va), (kb, vb)) in fa.iter().zip(fb.iter()) {
                    let c = ka.cmp(kb).then_with(|| va.cmp_val(*vb, shapes));
                    if c != Ordering::Equal {
                        return c;
                    }
                }
                return fa.len().cmp(&fb.len());
            }
            let mut sa = fa.to_vec();
            let mut sb = fb.to_vec();
            sa.sort_unstable_by_key(|(k, _)| *k);
            sb.sort_unstable_by_key(|(k, _)| *k);
            for ((ka, va), (kb, vb)) in sa.iter().zip(sb.iter()) {
                let c = ka.cmp(kb).then_with(|| va.cmp_val(*vb, shapes));
                if c != Ordering::Equal {
                    return c;
                }
            }
            sa.len().cmp(&sb.len())
        }
        (ALazySet::Subset(x), ALazySet::Subset(y)) | (ALazySet::Seq(x), ALazySet::Seq(y)) => {
            x.cmp_val(*y, shapes)
        }
        (ALazySet::Union(pa), ALazySet::Union(pb))
        | (ALazySet::Intersect(pa), ALazySet::Intersect(pb))
        | (ALazySet::Cross(pa), ALazySet::Cross(pb)) => slice_cmp(pa, pb, shapes),
        (ALazySet::Diff(la, ra), ALazySet::Diff(lb, rb)) => la
            .cmp_val(*lb, shapes)
            .then_with(|| ra.cmp_val(*rb, shapes)),
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_lines)]
fn func_set_contains<'a>(
    domain: AVal<'a>,
    codomain: AVal<'a>,
    elem: AVal<'a>,
    shapes: &ShapeTable,
    bump: &'a Bump,
    span: Span,
) -> EvalResult<bool> {
    match elem.tag() {
        TAG_SEQ => {
            let items = elem.as_aval_slice();
            if domain.tag() == TAG_INT_SET {
                let len = items.len();
                let expected_mask = if len == 0 {
                    0
                } else if len < 64 {
                    ((1u64 << len) - 1) << 1
                } else {
                    return Ok(false);
                };
                if domain.payload != expected_mask {
                    return Ok(false);
                }
                for &v in items {
                    if !codomain.contains_fast(v, shapes, bump, span)? {
                        return Ok(false);
                    }
                }
                return Ok(true);
            }
            if matches!(domain.tag(), TAG_INT_RANGE | TAG_INT_RANGE_BOX) {
                let (lo, hi) = if domain.tag() == TAG_INT_RANGE {
                    domain.as_int_range_inline()
                } else {
                    domain.as_int_range_box()
                };
                if lo != 1 || usize::try_from(hi).ok() != Some(items.len()) {
                    return Ok(false);
                }
                for &v in items {
                    if !codomain.contains_fast(v, shapes, bump, span)? {
                        return Ok(false);
                    }
                }
                return Ok(true);
            }
            let dom_items = domain.enumerate_slice(shapes, bump, span)?;
            if dom_items.len() != items.len() {
                return Ok(false);
            }
            for (idx, &d) in dom_items.iter().enumerate() {
                let expected = i64::try_from(idx + 1).unwrap_or(i64::MAX);
                if d.tag() != TAG_INT || d.payload.cast_signed() != expected {
                    return Ok(false);
                }
            }
            for &v in items {
                if !codomain.contains_fast(v, shapes, bump, span)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        TAG_DENSE_ATOM_FUNC => {
            let base = elem.aux();
            let vals = elem.as_aval_slice();
            if domain.tag() == TAG_ATOM_SET {
                let len = vals.len();
                let expected_mask = if usize::from(base) + len <= 64 {
                    let unshifted = if len == 64 {
                        u64::MAX
                    } else {
                        (1u64 << len) - 1
                    };
                    unshifted << base
                } else {
                    return Ok(false);
                };
                if domain.payload != expected_mask {
                    return Ok(false);
                }
                for &v in vals {
                    if !codomain.contains_fast(v, shapes, bump, span)? {
                        return Ok(false);
                    }
                }
                return Ok(true);
            }
            let dom_items = domain.enumerate_slice(shapes, bump, span)?;
            if dom_items.len() != vals.len() {
                return Ok(false);
            }
            for &d in dom_items {
                if d.tag() != TAG_ATOM || usize::from(d.aux().wrapping_sub(base)) >= vals.len() {
                    return Ok(false);
                }
            }
            for &v in vals {
                if !codomain.contains_fast(v, shapes, bump, span)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        TAG_SPARSE_ATOM_FUNC => {
            let entries = elem.as_sparse_atom_entries();
            let dom_items = domain.enumerate_slice(shapes, bump, span)?;
            if dom_items.len() != entries.len() {
                return Ok(false);
            }
            for &d in dom_items {
                if d.tag() != TAG_ATOM
                    || entries
                        .binary_search_by_key(&AtomId(d.aux()), |(k, _)| *k)
                        .is_err()
                {
                    return Ok(false);
                }
            }
            for &(_, v) in entries {
                if !codomain.contains_fast(v, shapes, bump, span)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        TAG_RECORD => {
            let vals = elem.as_aval_slice();
            let shape = ShapeId(elem.aux());
            let dom_items = domain.enumerate_slice(shapes, bump, span)?;
            if dom_items.len() != vals.len() {
                return Ok(false);
            }
            for &d in dom_items {
                if d.tag() != TAG_STR || shapes.field_offset(shape, StrId(d.aux())).is_none() {
                    return Ok(false);
                }
            }
            for &v in vals {
                if !codomain.contains_fast(v, shapes, bump, span)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        TAG_DENSE_INT_FUNC => {
            let df = elem.as_dense_int_func();
            let dom_items = domain.enumerate_slice(shapes, bump, span)?;
            if dom_items.len() != df.vals.len() {
                return Ok(false);
            }
            let span_m1 = i64::try_from(df.vals.len().saturating_sub(1)).unwrap_or(i64::MAX);
            let hi = df.base.saturating_add(span_m1);
            for &d in dom_items {
                if d.tag() != TAG_INT {
                    return Ok(false);
                }
                let n = d.payload.cast_signed();
                if n < df.base || n > hi {
                    return Ok(false);
                }
            }
            for &v in df.vals {
                if !codomain.contains_fast(v, shapes, bump, span)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        TAG_FUNC => {
            let entries = elem.as_func_entries();
            let dom_items = domain.enumerate_slice(shapes, bump, span)?;
            if dom_items.len() != entries.len() {
                return Ok(false);
            }
            let keys_have_lazy =
                elem.has_lazy_set() && entries.iter().any(|(k, _)| k.has_lazy_set());
            for &d in dom_items {
                let found = if keys_have_lazy || d.has_lazy_set() {
                    let mut matched = false;
                    for &(k, _) in entries {
                        if k.tla_eq(d, shapes, span)? {
                            matched = true;
                            break;
                        }
                    }
                    matched
                } else {
                    entries
                        .binary_search_by(|(k, _)| k.cmp_val(d, shapes))
                        .is_ok()
                };
                if !found {
                    return Ok(false);
                }
            }
            for &(_, v) in entries {
                if !codomain.contains_fast(v, shapes, bump, span)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        _ => Err(err_type_static(
            "Attempted to check if non-function is in function set",
            span,
        )),
    }
}

#[inline]
fn record_fields_sorted(fields: &[(StrId, AVal<'_>)]) -> bool {
    fields.windows(2).all(|w| w[0].0 < w[1].0)
}

#[inline]
fn all_non_lazy_finite(fields: &[(StrId, AVal<'_>)]) -> bool {
    fields
        .iter()
        .all(|(_, s)| s.tag() != TAG_LAZY_SET && s.is_finite())
}

fn record_set_contains<'a>(
    shape: Option<ShapeId>,
    fields_spec: &[(StrId, AVal<'a>)],
    elem: AVal<'a>,
    shapes: &ShapeTable,
    bump: &'a Bump,
    span: Span,
) -> EvalResult<bool> {
    if fields_spec.is_empty() {
        return if elem.tag() == TAG_SEQ && elem.len() == 0 {
            Ok(true)
        } else if elem.tag() == TAG_RECORD {
            Ok(elem.as_aval_slice().is_empty())
        } else {
            Err(err_type_static(
                "Attempted to check if non-record is in set of records",
                span,
            ))
        };
    }
    if elem.tag() == TAG_SEQ && elem.len() == 0 {
        return Ok(false);
    }
    if elem.tag() != TAG_RECORD {
        return Err(err_type_static(
            "Attempted to check if non-record is in set of records",
            span,
        ));
    }
    let vals = elem.as_aval_slice();
    if vals.len() != fields_spec.len() {
        return Ok(false);
    }
    if let Some(expected_shape) = shape
        && ShapeId(elem.aux()) != expected_shape
    {
        return Ok(false);
    }
    if record_fields_sorted(fields_spec) {
        if shape.is_none()
            && !shapes.with_fields(ShapeId(elem.aux()), |fids| {
                fids.len() == fields_spec.len()
                    && fids
                        .iter()
                        .zip(fields_spec.iter())
                        .all(|(a, (b, _))| a == b)
            })
        {
            return Ok(false);
        }
        for (&fv, &(_, sset)) in vals.iter().zip(fields_spec.iter()) {
            if !sset.contains_fast(fv, shapes, bump, span)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if fields_spec.len() <= 16 {
        let mut slots = [0usize; 16];
        let ok = shapes.with_fields(ShapeId(elem.aux()), |fids| {
            if fids.len() != fields_spec.len() {
                return false;
            }
            for (dst, &(sk, _)) in slots.iter_mut().zip(fields_spec.iter()) {
                let Ok(pos) = fids.binary_search(&sk) else {
                    return false;
                };
                *dst = pos;
            }
            true
        });
        if !ok {
            return Ok(false);
        }
        for (&slot, &(_, sset)) in slots[..fields_spec.len()].iter().zip(fields_spec.iter()) {
            if !sset.contains_fast(vals[slot], shapes, bump, span)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    let mut slots = Vec::with_capacity(fields_spec.len());
    let ok = shapes.with_fields(ShapeId(elem.aux()), |fids| {
        if fids.len() != fields_spec.len() {
            return false;
        }
        for &(sk, _) in fields_spec {
            let Ok(pos) = fids.binary_search(&sk) else {
                return false;
            };
            slots.push(pos);
        }
        true
    });
    if !ok {
        return Ok(false);
    }
    for (slot, &(_, sset)) in slots.into_iter().zip(fields_spec.iter()) {
        if !sset.contains_fast(vals[slot], shapes, bump, span)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[derive(Clone, Copy)]
enum CartesianTarget<'p> {
    Record(ShapeId),
    RecordPermuted(ShapeId, &'p [u8]),
    Tuple,
}

fn prepare_record_target_16<'a, 'p>(
    fields: &[(StrId, AVal<'a>)],
    sid: ShapeId,
    field_sets: &mut [AVal<'a>; 16],
    perm_buf: &'p mut [u8; 16],
) -> CartesianTarget<'p> {
    let k = fields.len();
    let mut sorted = true;
    for i in 0..k {
        field_sets[i] = fields[i].1;
        if i > 0 && fields[i - 1].0 >= fields[i].0 {
            sorted = false;
        }
    }
    if sorted {
        return CartesianTarget::Record(sid);
    }
    let mut indices = [0u8; 16];
    for (i, slot) in indices.iter_mut().take(k).enumerate() {
        *slot = u8::try_from(i).expect("k <= 16");
    }
    indices[..k].sort_unstable_by_key(|&idx| fields[usize::from(idx)].0);
    for (sorted_pos, &src_idx) in indices[..k].iter().enumerate() {
        perm_buf[usize::from(src_idx)] = u8::try_from(sorted_pos).expect("k <= 16");
    }
    CartesianTarget::RecordPermuted(sid, &perm_buf[..k])
}

fn record_field_perm_vec(fields: &[(StrId, AVal<'_>)]) -> Option<Vec<usize>> {
    if record_fields_sorted(fields) {
        return None;
    }
    let mut indices: Vec<usize> = (0..fields.len()).collect();
    indices.sort_unstable_by_key(|&idx| fields[idx].0);
    let mut perm = vec![0usize; fields.len()];
    for (sorted_pos, src_idx) in indices.into_iter().enumerate() {
        perm[src_idx] = sorted_pos;
    }
    Some(perm)
}

fn resolve_record_shape(fields: &[(StrId, AVal<'_>)], shapes: &ShapeTable) -> ShapeId {
    if fields.len() <= 16 {
        let mut buf = [StrId(0); 16];
        for (dst, &(fid, _)) in buf.iter_mut().zip(fields.iter()) {
            *dst = fid;
        }
        buf[..fields.len()].sort_unstable();
        return shapes.intern_sorted(&buf[..fields.len()]);
    }
    let mut fids: Vec<StrId> = fields.iter().map(|&(fid, _)| fid).collect();
    fids.sort_unstable();
    shapes.intern_sorted(&fids)
}

fn stream_cartesian_odometer<'a>(
    sets: &[AVal<'a>],
    target: CartesianTarget<'_>,
    shapes: &ShapeTable,
    bump: &'a Bump,
    span: Span,
    mut emit: impl FnMut(AVal<'a>) -> EvalResult<bool>,
) -> EvalResult<bool> {
    let k = sets.len();
    debug_assert!(k > 0 && k <= 16);
    let mut bases = [AValSetIter::empty(); 16];
    let mut iters = [AValSetIter::empty(); 16];
    let mut row = [AVal::bool_val(false); 16];
    for i in 0..k {
        let base = if let Some(it) = AValSetIter::from_non_lazy(sets[i]) {
            it
        } else {
            let slice = sets[i].enumerate_slice(shapes, bump, span)?;
            AValSetIter::from_slice(slice)
        };
        let mut cur = base;
        let Some(first) = cur.next() else {
            return Ok(true);
        };
        bases[i] = base;
        iters[i] = cur;
        row[i] = first;
    }
    if let CartesianTarget::RecordPermuted(_, perm) = target {
        // Reorder iterators from declaration order into ShapeId (`StrId`) order
        // after finite/non-empty validation so odometer output matches `cmp_val`.
        let mut s_bases = [AValSetIter::empty(); 16];
        let mut s_iters = [AValSetIter::empty(); 16];
        let mut s_row = [AVal::bool_val(false); 16];
        for i in 0..k {
            let dst = usize::from(perm[i]);
            s_bases[dst] = bases[i];
            s_iters[dst] = iters[i];
            s_row[dst] = row[i];
        }
        bases[..k].copy_from_slice(&s_bases[..k]);
        iters[..k].copy_from_slice(&s_iters[..k]);
        row[..k].copy_from_slice(&s_row[..k]);
    }
    loop {
        let item = match target {
            CartesianTarget::Record(sid) | CartesianTarget::RecordPermuted(sid, _) => {
                AVal::make_record_with_shape(sid, &row[..k], bump)
            }
            CartesianTarget::Tuple => AVal::make_seq(&row[..k], bump),
        };
        if !emit(item)? {
            return Ok(false);
        }
        let mut d = k - 1;
        loop {
            if let Some(nxt) = iters[d].next() {
                row[d] = nxt;
                break;
            }
            if d == 0 {
                return Ok(true);
            }
            iters[d] = bases[d];
            row[d] = iters[d].next().expect("non-empty component set");
            d -= 1;
        }
    }
}

#[cold]
fn enumerate_cartesian_large<'a>(
    sets: &[AVal<'a>],
    target: CartesianTarget<'_>,
    record_perm: Option<&[usize]>,
    shapes: &ShapeTable,
    bump: &'a Bump,
    span: Span,
) -> EvalResult<&'a [AVal<'a>]> {
    let mut acc: Vec<Vec<AVal<'a>>> = vec![Vec::with_capacity(sets.len())];
    for &s in sets {
        let elems = s.enumerate_slice(shapes, bump, span)?;
        if elems.is_empty() {
            return Ok(&[]);
        }
        let mut next = Vec::with_capacity(acc.len().saturating_mul(elems.len()));
        for prefix in &acc {
            for &elem in elems {
                let mut row = prefix.clone();
                row.push(elem);
                next.push(row);
            }
        }
        acc = next;
    }
    let mut out = BumpVec::with_capacity(bump, acc.len());
    let mut reordered = if record_perm.is_some() {
        vec![AVal::bool_val(false); sets.len()]
    } else {
        Vec::new()
    };
    for row in acc {
        let item = match target {
            CartesianTarget::Record(sid) | CartesianTarget::RecordPermuted(sid, _) => {
                if let Some(perm) = record_perm {
                    for (src_idx, &v) in row.iter().enumerate() {
                        reordered[perm[src_idx]] = v;
                    }
                    AVal::make_record_with_shape(sid, &reordered, bump)
                } else {
                    AVal::make_record_with_shape(sid, &row, bump)
                }
            }
            CartesianTarget::Tuple => AVal::make_seq(&row, bump),
        };
        out.push(item);
    }
    sort_dedup_bump_vec(&mut out, shapes);
    Ok(out.into_slice())
}

fn enumerate_cartesian_slice<'a>(
    sets: &[AVal<'a>],
    target: CartesianTarget<'_>,
    shapes: &ShapeTable,
    bump: &'a Bump,
    span: Span,
) -> EvalResult<&'a [AVal<'a>]> {
    if sets.len() <= 16 {
        let cap = sets
            .iter()
            .fold(1usize, |acc, s| {
                acc.saturating_mul(s.set_len_hint().unwrap_or(2))
            })
            .min(65_536);
        let mut out = BumpVec::with_capacity(bump, cap);
        stream_cartesian_odometer(sets, target, shapes, bump, span, |item| {
            out.push(item);
            Ok(true)
        })?;
        return Ok(out.into_slice());
    }
    enumerate_cartesian_large(sets, target, None, shapes, bump, span)
}

#[allow(clippy::too_many_lines)]
fn enumerate_lazy_slice<'a>(
    lazy: &ALazySet<'a>,
    shapes: &ShapeTable,
    bump: &'a Bump,
    span: Span,
) -> EvalResult<&'a [AVal<'a>]> {
    match *lazy {
        ALazySet::Builtin(b) => {
            let name = match b {
                BuiltinSet::Nat => "Nat",
                BuiltinSet::Int => "Int",
                BuiltinSet::Str => "STRING",
            };
            Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: format!("Attempted to enumerate infinite set {name}"),
                },
                span,
            ))
        }
        ALazySet::Seq(_) => Err(EvalError::new(
            EvalErrorKind::InfiniteSet {
                message: "Attempted to enumerate infinite set Seq(...)".to_owned(),
            },
            span,
        )),
        ALazySet::FuncSet { domain, codomain } => {
            let dom = domain.enumerate_slice(shapes, bump, span)?;
            let cod = codomain.enumerate_slice(shapes, bump, span)?;
            if dom.is_empty() {
                return Ok(bump.alloc_slice_copy(&[AVal::empty_seq()]));
            }
            if cod.is_empty() {
                return Ok(&[]);
            }
            if cod.len() >= 2
                && u32::try_from(dom.len())
                    .ok()
                    .and_then(|exp| cod.len().checked_pow(exp))
                    .is_none_or(|n| n > MAX_ENUM_SET_CARD)
            {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to construct a set with too many elements (>1000000)."
                            .to_owned(),
                    },
                    span,
                ));
            }
            let mut acc: Vec<Vec<(AVal<'a>, AVal<'a>)>> = vec![Vec::with_capacity(dom.len())];
            for &k in dom {
                let mut next = Vec::with_capacity(acc.len().saturating_mul(cod.len()));
                for prefix in &acc {
                    for &v in cod {
                        let mut row = prefix.clone();
                        row.push((k, v));
                        next.push(row);
                    }
                }
                acc = next;
            }
            let mut out = BumpVec::with_capacity(bump, acc.len());
            for row in acc {
                out.push(AVal::make_func(&row, shapes, bump, span)?);
            }
            sort_dedup_bump_vec(&mut out, shapes);
            Ok(out.into_slice())
        }
        ALazySet::RecordSet { shape, fields } => {
            if fields.is_empty() {
                return Ok(bump.alloc_slice_copy(&[AVal::empty_seq()]));
            }
            let sid = shape.unwrap_or_else(|| resolve_record_shape(fields, shapes));
            if fields.len() <= 16 {
                let mut fsets = [AVal::bool_val(false); 16];
                let mut perm = [0u8; 16];
                let target = prepare_record_target_16(fields, sid, &mut fsets, &mut perm);
                enumerate_cartesian_slice(&fsets[..fields.len()], target, shapes, bump, span)
            } else {
                let fsets: Vec<AVal<'_>> = fields.iter().map(|&(_, s)| s).collect();
                let perm = record_field_perm_vec(fields);
                enumerate_cartesian_large(
                    &fsets,
                    CartesianTarget::Record(sid),
                    perm.as_deref(),
                    shapes,
                    bump,
                    span,
                )
            }
        }
        ALazySet::Subset(base) => {
            if !base.is_finite() {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to enumerate SUBSET of infinite set".to_owned(),
                    },
                    span,
                ));
            }
            let elems = base.enumerate_slice(shapes, bump, span)?;
            if elems.len() > 24 {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "SUBSET of set with > 24 elements exceeds enumeration limit"
                            .to_owned(),
                    },
                    span,
                ));
            }
            let count = 1usize << elems.len();
            let mut out = BumpVec::with_capacity(bump, count);
            let mut sub = Vec::with_capacity(elems.len());
            for mask in 0..count {
                sub.clear();
                for (bit, &el) in elems.iter().enumerate() {
                    if (mask & (1usize << bit)) != 0 {
                        sub.push(el);
                    }
                }
                out.push(AVal::make_set(&sub, shapes, bump, span)?);
            }
            sort_dedup_bump_vec(&mut out, shapes);
            Ok(out.into_slice())
        }
        ALazySet::Union(parts) => {
            let mut all = BumpVec::new(bump);
            for &p in parts {
                p.for_each_elem(shapes, bump, span, |e| {
                    all.push(e);
                    Ok(true)
                })?;
            }
            let normalized = AVal::make_set(all.into_slice(), shapes, bump, span)?;
            normalized.enumerate_slice(shapes, bump, span)
        }
        ALazySet::Intersect(parts) => {
            if parts
                .iter()
                .any(|p| p.tag() == TAG_LAZY_SET && lazy_is_empty_cross(p.as_lazy_set(), shapes))
            {
                return Ok(&[]);
            }
            let Some(idx) = parts.iter().position(|p| p.is_finite()) else {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Cannot enumerate intersection of infinite sets".to_owned(),
                    },
                    span,
                ));
            };
            let candidates = parts[idx].enumerate_slice(shapes, bump, span)?;
            let mut out = BumpVec::with_capacity(bump, candidates.len());
            for &cand in candidates {
                let mut keep = true;
                for (j, &p) in parts.iter().enumerate() {
                    if j != idx && !p.contains_fast(cand, shapes, bump, span)? {
                        keep = false;
                        break;
                    }
                }
                if keep {
                    out.push(cand);
                }
            }
            Ok(out.into_slice())
        }
        ALazySet::Diff(lhs, rhs) => {
            let candidates = lhs.enumerate_slice(shapes, bump, span)?;
            let mut out = BumpVec::with_capacity(bump, candidates.len());
            for &cand in candidates {
                if !rhs.contains_fast(cand, shapes, bump, span)? {
                    out.push(cand);
                }
            }
            Ok(out.into_slice())
        }
        ALazySet::Cross(sets) => {
            if sets.is_empty() {
                return Ok(bump.alloc_slice_copy(&[AVal::empty_seq()]));
            }
            enumerate_cartesian_slice(sets, CartesianTarget::Tuple, shapes, bump, span)
        }
    }
}

fn sort_dedup_bump_vec<'a>(out: &mut BumpVec<'a, AVal<'a>>, shapes: &ShapeTable) {
    let slice = out.as_mut_slice();
    slice.sort_unstable_by(|a, b| a.cmp_val(*b, shapes));
    let mut uniq = 0usize;
    for i in 0..slice.len() {
        if uniq == 0 || !slice[uniq - 1].eq_val(slice[i], shapes) {
            slice[uniq] = slice[i];
            uniq += 1;
        }
    }
    out.truncate(uniq);
}

#[cold]
#[inline(never)]
fn err_type_static(msg: &str, span: Span) -> EvalError {
    EvalError::new(
        EvalErrorKind::TypeError {
            message: msg.to_owned(),
        },
        span,
    )
}

#[cold]
#[inline(never)]
fn err_eval_failure(msg: &str, span: Span) -> EvalError {
    EvalError::new(
        EvalErrorKind::EvalFailure {
            message: msg.to_owned(),
        },
        span,
    )
}

#[cold]
#[inline(never)]
fn err_oob(index: i64, len: usize, span: Span) -> EvalError {
    EvalError::new(EvalErrorKind::IndexOutOfBounds { index, len }, span)
}

#[inline]
fn elem_sym_weight(val: AVal<'_>) -> usize {
    match val.tag() {
        TAG_BOOL | TAG_INT | TAG_STR | TAG_ATOM | TAG_INT_SET | TAG_STR_SET | TAG_INT_RANGE
        | TAG_INT_RANGE_BOX => 1,
        TAG_ATOM_SET => 1usize.saturating_add(val.payload.count_ones() as usize),
        TAG_SET | TAG_SEQ | TAG_RECORD => 1usize.saturating_add(val.len()),
        TAG_DENSE_INT_FUNC => 1usize.saturating_add(val.as_dense_int_func().vals.len()),
        TAG_DENSE_ATOM_FUNC | TAG_SPARSE_ATOM_FUNC | TAG_FUNC => {
            1usize.saturating_add(val.len().saturating_mul(2))
        }
        _ => 16,
    }
}

// ---------------------------------------------------------------------------
// 4. Word-Oriented 128-bit Fingerprinting & Zero-Alloc Commutative Symmetry
// ---------------------------------------------------------------------------

const K1: u64 = 0x9e37_79b9_7f4a_7c15;
const K2: u64 = 0xbf58_476d_1ce4_e5b9;
const K3: u64 = 0x94d0_49bb_1331_11eb;
const K4: u64 = 0xd6e8_feb8_6659_fd93;

#[inline(always)]
#[allow(clippy::cast_lossless, clippy::inline_always)]
const fn mul64_128(a: u64, b: u64) -> u128 {
    (a as u128).wrapping_mul(b as u128)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn mix128_pair(a: u64, b: u64) -> u128 {
    let p0 = mul64_128(a ^ K1, b ^ K2);
    let p1 = mul64_128(b.rotate_left(17) ^ K3, a.rotate_left(31) ^ K4);
    let lo = (p0 as u64) ^ ((p1 >> 64) as u64);
    let hi = (p1 as u64) ^ ((p0 >> 64) as u64);
    ((hi as u128) << 64) | (lo as u128)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn avalanche128(v: u128) -> u128 {
    let lo = v as u64;
    let hi = (v >> 64) as u64;
    mix128_pair(lo ^ hi.rotate_left(19), hi ^ lo.rotate_left(37))
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn pair_hash_128(kfp: u128, vfp: u128) -> u128 {
    let klo = kfp as u64;
    let khi = (kfp >> 64) as u64;
    let vlo = vfp as u64;
    let vhi = (vfp >> 64) as u64;
    let p0 = mul64_128(klo ^ K1, vhi ^ K2);
    let p1 = mul64_128(khi ^ K3, vlo ^ K4);
    avalanche128(p0 ^ p1.rotate_left(37))
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn qsum_term(eh: u128) -> u128 {
    let lo = (eh as u64) | 1;
    let hi = ((eh >> 64) as u64) ^ K3;
    mul64_128(lo, hi)
}

#[derive(Clone, Copy)]
struct FastHasher128 {
    h0: u64,
    h1: u64,
}

impl FastHasher128 {
    #[inline]
    const fn new() -> Self {
        Self {
            h0: 0x243f_6a88_85a3_08d3,
            h1: 0x1319_8a2e_0370_7344,
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    const fn write_u64(&mut self, w: u64) {
        let p = mul64_128(self.h0 ^ w, self.h1 ^ K1);
        self.h0 = (p as u64) ^ self.h1.rotate_left(29);
        self.h1 = ((p >> 64) as u64).wrapping_add(w.wrapping_mul(K2));
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    const fn write_tagged_u64(&mut self, tag: u16, data: u64) {
        let p = mul64_128(
            self.h0 ^ data,
            self.h1 ^ K1 ^ ((tag as u64).wrapping_mul(K3)),
        );
        self.h0 = (p as u64) ^ self.h1.rotate_left(29);
        self.h1 = ((p >> 64) as u64).wrapping_add(data.wrapping_mul(K2) ^ (tag as u64));
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    const fn write_pair(&mut self, a: u64, b: u64) {
        let p = mul64_128(self.h0 ^ a ^ K1, self.h1 ^ b ^ K2);
        self.h0 = (p as u64) ^ self.h1.rotate_left(29);
        self.h1 = ((p >> 64) as u64).wrapping_add(a.wrapping_mul(K2) ^ b.wrapping_mul(K3));
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    const fn write_u128_fast(&mut self, w: u128) {
        self.write_pair(w as u64, (w >> 64) as u64);
    }

    #[inline]
    const fn finish(self) -> u128 {
        mix128_pair(self.h0, self.h1)
    }
}

/// Computes a strongly mixed 128-bit XOR contribution for state variable `var_idx` with hash `var_fp`.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn plain_var_contrib(var_idx: usize, var_fp: u128) -> u128 {
    let salt = (var_idx as u64).wrapping_mul(K1) ^ K3;
    let lo = (var_fp as u64) ^ salt;
    let hi = ((var_fp >> 64) as u64) ^ salt.rotate_left(29).wrapping_add(K4);
    mix128_pair(lo, hi)
}

const fn compute_atom_fp128_uncached(aid: u16) -> u128 {
    let mut h = FastHasher128::new();
    h.write_u64(0x0104_0000_0000_0000 | (aid as u64));
    h.finish()
}

const fn build_atom_fp128_table() -> [u128; 64] {
    let mut out = [0u128; 64];
    let mut i = 0;
    while i < 64 {
        #[allow(clippy::cast_possible_truncation)]
        let aid = i as u16;
        out[i] = compute_atom_fp128_uncached(aid);
        i += 1;
    }
    out
}

const ATOM_FP128: [u128; 64] = build_atom_fp128_table();

#[inline]
fn atom_fp128(aid: AtomId) -> u128 {
    if aid.0 < 64 {
        ATOM_FP128[usize::from(aid.0)]
    } else {
        compute_atom_fp128_uncached(aid.0)
    }
}

/// Computes a 128-bit state fingerprint from pre-hashed variable values in `O(N_VARS)`.
#[inline]
#[must_use]
pub fn fingerprint128_state_from_vars(var_fps: &[u128]) -> u128 {
    let mut h = FastHasher128::new();
    h.write_u64(var_fps.len() as u64);
    for &fp in var_fps {
        h.write_u128_fast(fp);
    }
    h.finish()
}

/// Computes a 128-bit fingerprint of a slice of [`AVal`] variables, optionally
/// applying `perm` without allocating or mutating.
///
/// # Errors
///
/// Returns [`EvalErrorKind::InfiniteSet`] if any value holds an infinite `LazySet`.
#[inline]
pub fn fingerprint128_aval_slice(
    values: &[AVal<'_>],
    shapes: &ShapeTable,
    perm: Option<&Perm>,
) -> EvalResult<u128> {
    let mut h = FastHasher128::new();
    h.write_u64(values.len() as u64);
    match perm {
        None => {
            for &v in values {
                let mut vh = FastHasher128::new();
                feed_fp_id(v, shapes, &mut vh)?;
                h.write_u128_fast(vh.finish());
            }
        }
        Some(p) => {
            let has_high = p.len() > 64;
            for &v in values {
                let mut vh = FastHasher128::new();
                feed_fp_perm(v, shapes, p, has_high, &mut vh)?;
                h.write_u128_fast(vh.finish());
            }
        }
    }
    Ok(h.finish())
}

/// Computes a 128-bit canonical fingerprint of a single [`AVal`], applying optional `perm`
/// with zero heap allocations and order-invariant commutative set/function hashing.
///
/// # Errors
///
/// Returns [`EvalErrorKind::InfiniteSet`] if `val` holds an infinite `LazySet`.
#[inline]
pub fn fingerprint128_aval(
    val: AVal<'_>,
    shapes: &ShapeTable,
    perm: Option<&Perm>,
) -> EvalResult<u128> {
    let mut h = FastHasher128::new();
    match perm {
        None => feed_fp_id(val, shapes, &mut h)?,
        Some(p) => feed_fp_perm(val, shapes, p, p.len() > 64, &mut h)?,
    }
    Ok(h.finish())
}

/// Fast 128-bit identity fingerprint entrypoint that avoids hashing setup for immediate values.
///
/// # Errors
///
/// Returns [`EvalErrorKind::InfiniteSet`] if `val` holds an infinite `LazySet`.
#[inline]
pub fn fingerprint128_aval_id_fast(val: AVal<'_>, shapes: &ShapeTable) -> EvalResult<u128> {
    if val.is_immediate() {
        return Ok(imm_fp128_sym::<false>(val, &[], 0, false));
    }
    let mut h = FastHasher128::new();
    feed_fp_sym_checked::<false>(val, shapes, &[], 0, false, &mut h)?;
    Ok(h.finish())
}

/// Fast 128-bit permuted fingerprint entrypoint that avoids redundant wrapper work for immediates.
///
/// # Errors
///
/// Returns [`EvalErrorKind::InfiniteSet`] if `val` holds an infinite `LazySet`.
#[inline]
pub fn fingerprint128_aval_sym_fast(
    val: AVal<'_>,
    shapes: &ShapeTable,
    perm: &Perm,
    has_high: bool,
) -> EvalResult<u128> {
    let perm_map = perm.as_slice();
    let perm_moved = perm.moved_mask();
    if val.is_immediate() {
        return Ok(imm_fp128_sym::<true>(val, perm_map, perm_moved, has_high));
    }
    let mut h = FastHasher128::new();
    feed_fp_sym_checked::<true>(val, shapes, perm_map, perm_moved, has_high, &mut h)?;
    Ok(h.finish())
}

/// Evaluates bit-exact symmetric 128-bit fingerprints of a small (`len <= 16`)
/// `TAG_DENSE_ATOM_FUNC` across all candidate permutations in `active`, pre-hashing
/// atom-free range values once.
///
/// Returns `Ok(false)` when `val` is not a small dense atom function or `active.len() < 2`.
///
/// # Errors
///
/// Returns [`EvalErrorKind::InfiniteSet`] if any range element holds an infinite `LazySet`.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub fn fingerprint128_dense_atom_func_multi_perm(
    val: AVal<'_>,
    shapes: &ShapeTable,
    perms: &[Perm],
    active: &[u16],
    id_uses_none: bool,
    any_moved_high: bool,
    out_fps: &mut [u128],
) -> EvalResult<bool> {
    if val.tag() != TAG_DENSE_ATOM_FUNC || active.len() < 2 || out_fps.len() < active.len() {
        return Ok(false);
    }
    let vals = val.as_aval_slice();
    if vals.len() > 16 {
        return Ok(false);
    }
    let base = val.aux();
    let mut static_vfps = [0u128; 16];
    let mut no_atoms_mask = 0u16;
    for (i, &v) in vals.iter().enumerate() {
        if v.has_no_atoms() {
            static_vfps[i] = if v.is_immediate() {
                imm_fp128_sym::<false>(v, &[], 0, false)
            } else {
                let mut vh = FastHasher128::new();
                feed_fp_sym_checked::<false>(v, shapes, &[], 0, false, &mut vh)?;
                vh.finish()
            };
            no_atoms_mask |= 1u16 << i;
        }
    }

    for (ai, &p_idx) in active.iter().enumerate() {
        let perm = &perms[usize::from(p_idx)];
        let use_id = p_idx == 0 && id_uses_none;
        let perm_map = perm.as_slice();
        let perm_moved = perm.moved_mask();
        let has_high = any_moved_high || perm.len() > 64;
        let mut sum: u128 = 0;
        let mut qsum: u128 = 0;
        for (i, &v) in vals.iter().enumerate() {
            let raw_a = AtomId(base + (i as u16));
            let mapped_a = if use_id {
                raw_a
            } else {
                map_atom_slice(perm_map, raw_a)
            };
            let kfp = atom_fp128(mapped_a);
            let vfp = if ((no_atoms_mask >> i) & 1) != 0 {
                static_vfps[i]
            } else if v.is_immediate() {
                if use_id {
                    imm_fp128_sym::<false>(v, &[], 0, false)
                } else {
                    imm_fp128_sym::<true>(v, perm_map, perm_moved, has_high)
                }
            } else {
                let mut vh = FastHasher128::new();
                if use_id {
                    feed_fp_sym_checked::<false>(v, shapes, &[], 0, false, &mut vh)?;
                } else {
                    feed_fp_sym_checked::<true>(
                        v, shapes, perm_map, perm_moved, has_high, &mut vh,
                    )?;
                }
                vh.finish()
            };
            let ph = pair_hash_128(kfp, vfp);
            sum = sum.wrapping_add(ph);
            qsum = qsum.wrapping_add(qsum_term(ph));
        }
        let mut h = FastHasher128::new();
        h.write_tagged_u64(0x10D, vals.len() as u64);
        h.write_u128_fast(sum);
        h.write_u128_fast(qsum);
        out_fps[ai] = h.finish();
    }
    Ok(true)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn map_atom_slice(perm_map: &[AtomId], a: AtomId) -> AtomId {
    perm_map.get(usize::from(a.0)).copied().unwrap_or(a)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn map_atom_set_slice(perm_map: &[AtomId], perm_moved: u64, mask: u64) -> u64 {
    if (mask & perm_moved) == 0 {
        return mask;
    }
    let mut out = 0u64;
    let mut bits = mask;
    while bits != 0 {
        let bit = bits.trailing_zeros();
        bits &= bits - 1;
        let mapped = map_atom_slice(perm_map, AtomId(u16::from(u8::try_from(bit).unwrap_or(0))));
        debug_assert!(mapped.0 < 64, "atom permutation escaped 64-bit AtomSet");
        out |= 1u64 << mapped.0;
    }
    out
}

#[cold]
#[inline(never)]
fn feed_atom_set_high(mut bits: u64, perm_map: &[AtomId], h: &mut FastHasher128) {
    // Emit TAG_ATOM_SET hash (0x105) when all mapped atoms fit < 64; otherwise decompose into
    // canonical TAG_SET hash (0x109) so high atoms match non-compact sets identically.
    let mut lo_mask = 0u64;
    let mut any_high = false;
    let mut sum: u128 = 0;
    let mut qsum: u128 = 0;
    let count = bits.count_ones();
    while bits != 0 {
        let b = bits.trailing_zeros();
        bits &= bits - 1;
        let raw = AtomId(u16::try_from(b).expect("bit < 64"));
        let mapped = map_atom_slice(perm_map, raw);
        if mapped.0 < 64 {
            lo_mask |= 1u64 << mapped.0;
        } else {
            any_high = true;
        }
        let eh = avalanche128(atom_fp128(mapped));
        sum = sum.wrapping_add(eh);
        qsum = qsum.wrapping_add(qsum_term(eh));
    }
    if !any_high {
        h.write_tagged_u64(0x105, lo_mask);
        return;
    }
    h.write_tagged_u64(0x109, u64::from(count));
    h.write_u128_fast(sum);
    h.write_u128_fast(qsum);
}

#[inline]
fn try_atom_set_mask_sym(items: &[AVal<'_>], perm_map: &[AtomId]) -> Option<u64> {
    if items.is_empty() || items.len() > 64 {
        return None;
    }
    let mut mask = 0u64;
    for &it in items {
        if it.tag() != TAG_ATOM {
            return None;
        }
        let mapped = map_atom_slice(perm_map, AtomId(it.aux()));
        if mapped.0 >= 64 {
            return None;
        }
        mask |= 1u64 << mapped.0;
    }
    Some(mask)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn feed_imm_sym<const USE_PERM: bool>(
    val: AVal<'_>,
    perm_map: &[AtomId],
    perm_moved: u64,
    has_high: bool,
    h: &mut FastHasher128,
) {
    match val.tag() {
        TAG_BOOL => h.write_u64(0x0101_0000_0000_0000 | (val.payload & 1)),
        TAG_INT => h.write_tagged_u64(0x102, val.payload),
        TAG_STR => h.write_u64(0x0103_0000_0000_0000 | u64::from(val.aux())),
        TAG_ATOM => {
            let aid = if USE_PERM {
                map_atom_slice(perm_map, AtomId(val.aux()))
            } else {
                AtomId(val.aux())
            };
            h.write_u64(0x0104_0000_0000_0000 | u64::from(aid.0));
        }
        TAG_ATOM_SET => {
            if USE_PERM && val.payload != 0 && has_high {
                feed_atom_set_high(val.payload, perm_map, h);
            } else {
                let mask = if USE_PERM {
                    map_atom_set_slice(perm_map, perm_moved, val.payload)
                } else {
                    val.payload
                };
                h.write_tagged_u64(0x105, mask);
            }
        }
        TAG_INT_SET => h.write_tagged_u64(0x106, val.payload),
        TAG_STR_SET => h.write_tagged_u64(0x107, val.payload),
        TAG_INT_RANGE => {
            let (lo, hi) = val.as_int_range_inline();
            h.write_tagged_u64(0x108, lo.cast_unsigned());
            h.write_u64(hi.cast_unsigned());
        }
        _ => unreachable!("non-immediate tag passed to feed_imm_sym"),
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn imm_fp128_sym<const USE_PERM: bool>(
    val: AVal<'_>,
    perm_map: &[AtomId],
    perm_moved: u64,
    has_high: bool,
) -> u128 {
    let mut h = FastHasher128::new();
    feed_imm_sym::<USE_PERM>(val, perm_map, perm_moved, has_high, &mut h);
    h.finish()
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn feed_fp_sym_fast<const USE_PERM: bool>(
    val: AVal<'_>,
    shapes: &ShapeTable,
    perm_map: &[AtomId],
    perm_moved: u64,
    has_high: bool,
    h: &mut FastHasher128,
) -> bool {
    if val.is_immediate() {
        feed_imm_sym::<USE_PERM>(val, perm_map, perm_moved, has_high, h);
        return true;
    }
    if USE_PERM && val.has_no_atoms() {
        return feed_fp_sym_fast::<false>(val, shapes, &[], 0, false, h);
    }
    match val.tag() {
        TAG_INT_RANGE_BOX => {
            let (lo, hi) = val.as_int_range_box();
            h.write_tagged_u64(0x108, lo.cast_unsigned());
            h.write_u64(hi.cast_unsigned());
        }
        TAG_SET => {
            let items = val.as_aval_slice();
            if val.is_all_immediate() {
                if USE_PERM
                    && has_high
                    && let Some(mask) = try_atom_set_mask_sym(items, perm_map)
                {
                    h.write_tagged_u64(0x105, mask);
                    return true;
                }
                let mut sum: u128 = 0;
                let mut qsum: u128 = 0;
                for &it in items {
                    let eh = avalanche128(imm_fp128_sym::<USE_PERM>(
                        it, perm_map, perm_moved, has_high,
                    ));
                    sum = sum.wrapping_add(eh);
                    qsum = qsum.wrapping_add(qsum_term(eh));
                }
                h.write_tagged_u64(0x109, items.len() as u64);
                h.write_u128_fast(sum);
                h.write_u128_fast(qsum);
                return true;
            }
            let mut sum: u128 = 0;
            let mut qsum: u128 = 0;
            for &it in items {
                let hval = if it.is_immediate() {
                    imm_fp128_sym::<USE_PERM>(it, perm_map, perm_moved, has_high)
                } else if it.tag() == TAG_RECORD {
                    let mut sub = FastHasher128::new();
                    let vals = it.as_aval_slice();
                    sub.write_u128_fast(shapes.shape_hash(ShapeId(it.aux())));
                    if it.is_all_immediate() {
                        for &fv in vals {
                            feed_imm_sym::<USE_PERM>(fv, perm_map, perm_moved, has_high, &mut sub);
                        }
                    } else {
                        for &fv in vals {
                            if fv.is_immediate() {
                                feed_imm_sym::<USE_PERM>(
                                    fv, perm_map, perm_moved, has_high, &mut sub,
                                );
                            } else if !feed_fp_sym_fast::<USE_PERM>(
                                fv, shapes, perm_map, perm_moved, has_high, &mut sub,
                            ) {
                                return false;
                            }
                        }
                    }
                    sub.finish()
                } else {
                    let mut sub = FastHasher128::new();
                    if !feed_fp_sym_fast::<USE_PERM>(
                        it, shapes, perm_map, perm_moved, has_high, &mut sub,
                    ) {
                        return false;
                    }
                    sub.finish()
                };
                let eh = avalanche128(hval);
                sum = sum.wrapping_add(eh);
                qsum = qsum.wrapping_add(qsum_term(eh));
            }
            h.write_tagged_u64(0x109, items.len() as u64);
            h.write_u128_fast(sum);
            h.write_u128_fast(qsum);
        }
        TAG_SEQ => {
            let items = val.as_aval_slice();
            h.write_tagged_u64(0x10A, items.len() as u64);
            if val.is_all_immediate() {
                for &it in items {
                    feed_imm_sym::<USE_PERM>(it, perm_map, perm_moved, has_high, h);
                }
            } else {
                for &it in items {
                    if it.is_immediate() {
                        feed_imm_sym::<USE_PERM>(it, perm_map, perm_moved, has_high, h);
                    } else if !feed_fp_sym_fast::<USE_PERM>(
                        it, shapes, perm_map, perm_moved, has_high, h,
                    ) {
                        return false;
                    }
                }
            }
        }
        TAG_RECORD => {
            let vals = val.as_aval_slice();
            h.write_u128_fast(shapes.shape_hash(ShapeId(val.aux())));
            if val.is_all_immediate() {
                for &v in vals {
                    feed_imm_sym::<USE_PERM>(v, perm_map, perm_moved, has_high, h);
                }
            } else {
                for &v in vals {
                    if v.is_immediate() {
                        feed_imm_sym::<USE_PERM>(v, perm_map, perm_moved, has_high, h);
                    } else if !feed_fp_sym_fast::<USE_PERM>(
                        v, shapes, perm_map, perm_moved, has_high, h,
                    ) {
                        return false;
                    }
                }
            }
        }
        TAG_DENSE_INT_FUNC => {
            let df = val.as_dense_int_func();
            h.write_tagged_u64(0x10C, df.vals.len() as u64);
            h.write_u64(df.base.cast_unsigned());
            if val.is_all_immediate() {
                for &v in df.vals {
                    feed_imm_sym::<USE_PERM>(v, perm_map, perm_moved, has_high, h);
                }
            } else {
                for &v in df.vals {
                    if v.is_immediate() {
                        feed_imm_sym::<USE_PERM>(v, perm_map, perm_moved, has_high, h);
                    } else if !feed_fp_sym_fast::<USE_PERM>(
                        v, shapes, perm_map, perm_moved, has_high, h,
                    ) {
                        return false;
                    }
                }
            }
        }
        TAG_DENSE_ATOM_FUNC => {
            let base = val.aux();
            let vals = val.as_aval_slice();
            let mut sum: u128 = 0;
            let mut qsum: u128 = 0;
            for (i, &v) in vals.iter().enumerate() {
                let raw_a = AtomId(base + u16::try_from(i).expect("atom index fits u16"));
                let mapped_a = if USE_PERM {
                    map_atom_slice(perm_map, raw_a)
                } else {
                    raw_a
                };
                let kfp = atom_fp128(mapped_a);
                let vfp = if v.is_immediate() {
                    imm_fp128_sym::<USE_PERM>(v, perm_map, perm_moved, has_high)
                } else {
                    let mut vh = FastHasher128::new();
                    if !feed_fp_sym_fast::<USE_PERM>(
                        v, shapes, perm_map, perm_moved, has_high, &mut vh,
                    ) {
                        return false;
                    }
                    vh.finish()
                };
                let ph = pair_hash_128(kfp, vfp);
                sum = sum.wrapping_add(ph);
                qsum = qsum.wrapping_add(qsum_term(ph));
            }
            h.write_tagged_u64(0x10D, vals.len() as u64);
            h.write_u128_fast(sum);
            h.write_u128_fast(qsum);
        }
        TAG_SPARSE_ATOM_FUNC => {
            let entries = val.as_sparse_atom_entries();
            let mut sum: u128 = 0;
            let mut qsum: u128 = 0;
            for &(k, v) in entries {
                let mapped_k = if USE_PERM {
                    map_atom_slice(perm_map, k)
                } else {
                    k
                };
                let kfp = atom_fp128(mapped_k);
                let vfp = if v.is_immediate() {
                    imm_fp128_sym::<USE_PERM>(v, perm_map, perm_moved, has_high)
                } else {
                    let mut vh = FastHasher128::new();
                    if !feed_fp_sym_fast::<USE_PERM>(
                        v, shapes, perm_map, perm_moved, has_high, &mut vh,
                    ) {
                        return false;
                    }
                    vh.finish()
                };
                let ph = pair_hash_128(kfp, vfp);
                sum = sum.wrapping_add(ph);
                qsum = qsum.wrapping_add(qsum_term(ph));
            }
            h.write_tagged_u64(0x10D, entries.len() as u64);
            h.write_u128_fast(sum);
            h.write_u128_fast(qsum);
        }
        TAG_FUNC => {
            let entries = val.as_func_entries();
            let mut sum: u128 = 0;
            let mut qsum: u128 = 0;
            for &(k, v) in entries {
                let kfp = if k.is_immediate() {
                    imm_fp128_sym::<USE_PERM>(k, perm_map, perm_moved, has_high)
                } else {
                    let mut kh = FastHasher128::new();
                    if !feed_fp_sym_fast::<USE_PERM>(
                        k, shapes, perm_map, perm_moved, has_high, &mut kh,
                    ) {
                        return false;
                    }
                    kh.finish()
                };
                let vfp = if v.is_immediate() {
                    imm_fp128_sym::<USE_PERM>(v, perm_map, perm_moved, has_high)
                } else {
                    let mut vh = FastHasher128::new();
                    if !feed_fp_sym_fast::<USE_PERM>(
                        v, shapes, perm_map, perm_moved, has_high, &mut vh,
                    ) {
                        return false;
                    }
                    vh.finish()
                };
                let ph = pair_hash_128(kfp, vfp);
                sum = sum.wrapping_add(ph);
                qsum = qsum.wrapping_add(qsum_term(ph));
            }
            h.write_tagged_u64(0x10E, entries.len() as u64);
            h.write_u128_fast(sum);
            h.write_u128_fast(qsum);
        }
        TAG_LAZY_SET => return false,
        _ => unreachable!("unknown AVal tag"),
    }
    true
}

#[cold]
#[inline(never)]
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn feed_fp_sym_cold<const USE_PERM: bool>(
    val: AVal<'_>,
    shapes: &ShapeTable,
    perm_map: &[AtomId],
    perm_moved: u64,
    has_high: bool,
    h: &mut FastHasher128,
) -> EvalResult<()> {
    match val.tag() {
        TAG_SET => {
            let items = val.as_aval_slice();
            if USE_PERM
                && has_high
                && let Some(mask) = try_atom_set_mask_sym(items, perm_map)
            {
                h.write_tagged_u64(0x105, mask);
                return Ok(());
            }
            let mut sum: u128 = 0;
            let mut qsum: u128 = 0;
            for &it in items {
                let mut sub = FastHasher128::new();
                feed_fp_sym_checked::<USE_PERM>(
                    it, shapes, perm_map, perm_moved, has_high, &mut sub,
                )?;
                let eh = avalanche128(sub.finish());
                sum = sum.wrapping_add(eh);
                qsum = qsum.wrapping_add(qsum_term(eh));
            }
            h.write_tagged_u64(0x109, items.len() as u64);
            h.write_u128_fast(sum);
            h.write_u128_fast(qsum);
        }
        TAG_SEQ => {
            let items = val.as_aval_slice();
            h.write_tagged_u64(0x10A, items.len() as u64);
            for &it in items {
                feed_fp_sym_checked::<USE_PERM>(it, shapes, perm_map, perm_moved, has_high, h)?;
            }
        }
        TAG_RECORD => {
            h.write_u128_fast(shapes.shape_hash(ShapeId(val.aux())));
            for &v in val.as_aval_slice() {
                feed_fp_sym_checked::<USE_PERM>(v, shapes, perm_map, perm_moved, has_high, h)?;
            }
        }
        TAG_DENSE_INT_FUNC => {
            let df = val.as_dense_int_func();
            h.write_tagged_u64(0x10C, df.vals.len() as u64);
            h.write_u64(df.base.cast_unsigned());
            for &v in df.vals {
                feed_fp_sym_checked::<USE_PERM>(v, shapes, perm_map, perm_moved, has_high, h)?;
            }
        }
        TAG_DENSE_ATOM_FUNC => {
            let base = val.aux();
            let vals = val.as_aval_slice();
            let mut sum: u128 = 0;
            let mut qsum: u128 = 0;
            for (i, &v) in vals.iter().enumerate() {
                let raw_a = AtomId(base + u16::try_from(i).expect("atom index fits u16"));
                let mapped_a = if USE_PERM {
                    map_atom_slice(perm_map, raw_a)
                } else {
                    raw_a
                };
                let kfp = atom_fp128(mapped_a);
                let mut vh = FastHasher128::new();
                feed_fp_sym_checked::<USE_PERM>(
                    v, shapes, perm_map, perm_moved, has_high, &mut vh,
                )?;
                let ph = pair_hash_128(kfp, vh.finish());
                sum = sum.wrapping_add(ph);
                qsum = qsum.wrapping_add(qsum_term(ph));
            }
            h.write_tagged_u64(0x10D, vals.len() as u64);
            h.write_u128_fast(sum);
            h.write_u128_fast(qsum);
        }
        TAG_SPARSE_ATOM_FUNC => {
            let entries = val.as_sparse_atom_entries();
            let mut sum: u128 = 0;
            let mut qsum: u128 = 0;
            for &(k, v) in entries {
                let mapped_k = if USE_PERM {
                    map_atom_slice(perm_map, k)
                } else {
                    k
                };
                let kfp = atom_fp128(mapped_k);
                let mut vh = FastHasher128::new();
                feed_fp_sym_checked::<USE_PERM>(
                    v, shapes, perm_map, perm_moved, has_high, &mut vh,
                )?;
                let ph = pair_hash_128(kfp, vh.finish());
                sum = sum.wrapping_add(ph);
                qsum = qsum.wrapping_add(qsum_term(ph));
            }
            h.write_tagged_u64(0x10D, entries.len() as u64);
            h.write_u128_fast(sum);
            h.write_u128_fast(qsum);
        }
        TAG_FUNC => {
            let entries = val.as_func_entries();
            let mut sum: u128 = 0;
            let mut qsum: u128 = 0;
            for &(k, v) in entries {
                let mut kh = FastHasher128::new();
                feed_fp_sym_checked::<USE_PERM>(
                    k, shapes, perm_map, perm_moved, has_high, &mut kh,
                )?;
                let mut vh = FastHasher128::new();
                feed_fp_sym_checked::<USE_PERM>(
                    v, shapes, perm_map, perm_moved, has_high, &mut vh,
                )?;
                let ph = pair_hash_128(kh.finish(), vh.finish());
                sum = sum.wrapping_add(ph);
                qsum = qsum.wrapping_add(qsum_term(ph));
            }
            h.write_tagged_u64(0x10E, entries.len() as u64);
            h.write_u128_fast(sum);
            h.write_u128_fast(qsum);
        }
        TAG_LAZY_SET => {
            let bump = Bump::with_capacity_bytes(2048);
            let canon = val.to_canonical(&bump, shapes, Span::default())?;
            feed_fp_sym_checked::<USE_PERM>(canon, shapes, perm_map, perm_moved, has_high, h)?;
        }
        _ => {
            let _ = feed_fp_sym_fast::<USE_PERM>(val, shapes, perm_map, perm_moved, has_high, h);
        }
    }
    Ok(())
}

#[inline]
fn feed_fp_sym_checked<const USE_PERM: bool>(
    val: AVal<'_>,
    shapes: &ShapeTable,
    perm_map: &[AtomId],
    perm_moved: u64,
    has_high: bool,
    h: &mut FastHasher128,
) -> EvalResult<()> {
    let snap = *h;
    if !feed_fp_sym_fast::<USE_PERM>(val, shapes, perm_map, perm_moved, has_high, h) {
        *h = snap;
        feed_fp_sym_cold::<USE_PERM>(val, shapes, perm_map, perm_moved, has_high, h)?;
    }
    Ok(())
}

#[inline]
fn feed_fp_id(val: AVal<'_>, shapes: &ShapeTable, h: &mut FastHasher128) -> EvalResult<()> {
    feed_fp_sym_checked::<false>(val, shapes, &[], 0, false, h)
}

#[inline]
fn feed_fp_perm(
    val: AVal<'_>,
    shapes: &ShapeTable,
    perm: &Perm,
    has_high: bool,
    h: &mut FastHasher128,
) -> EvalResult<()> {
    feed_fp_sym_checked::<true>(val, shapes, perm.as_slice(), perm.moved_mask(), has_high, h)
}

/// Computes a fast 128-bit canonical fingerprint for non-symmetry states by streaming
/// already-sorted canonical `TAG_SET`, atom-function, and `TAG_FUNC` entries linearly.
///
/// # Errors
///
/// Returns [`EvalErrorKind::InfiniteSet`] if `val` holds an infinite `LazySet`.
#[inline]
pub fn fingerprint128_aval_nosym(val: AVal<'_>, shapes: &ShapeTable) -> EvalResult<u128> {
    let mut h = FastHasher128::new();
    if !feed_fp_nosym_fast(val, shapes, &mut h) {
        h = FastHasher128::new();
        feed_fp_nosym_cold(val, shapes, &mut h)?;
    }
    Ok(h.finish())
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn feed_imm_nosym(val: AVal<'_>, h: &mut FastHasher128) {
    if val.tag() < TAG_INT_RANGE {
        h.write_pair(val.header & HEADER_EQ_MASK, val.payload);
    } else {
        let (lo, hi) = val.as_int_range_inline();
        h.write_tagged_u64(0x108, lo.cast_unsigned());
        h.write_u64(hi.cast_unsigned());
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn feed_fp_nosym_fast(val: AVal<'_>, shapes: &ShapeTable, h: &mut FastHasher128) -> bool {
    if val.is_immediate() {
        feed_imm_nosym(val, h);
        return true;
    }
    match val.tag() {
        TAG_INT_RANGE_BOX => {
            let (lo, hi) = val.as_int_range_box();
            h.write_tagged_u64(0x108, lo.cast_unsigned());
            h.write_u64(hi.cast_unsigned());
        }
        TAG_SET => {
            let items = val.as_aval_slice();
            h.write_tagged_u64(0x109, items.len() as u64);
            if val.is_all_immediate() {
                for &it in items {
                    feed_imm_nosym(it, h);
                }
            } else {
                for &it in items {
                    if it.is_immediate() {
                        feed_imm_nosym(it, h);
                    } else if !feed_fp_nosym_fast(it, shapes, h) {
                        return false;
                    }
                }
            }
        }
        TAG_SEQ => {
            let items = val.as_aval_slice();
            h.write_tagged_u64(0x10A, items.len() as u64);
            if val.is_all_immediate() {
                for &it in items {
                    feed_imm_nosym(it, h);
                }
            } else {
                for &it in items {
                    if it.is_immediate() {
                        feed_imm_nosym(it, h);
                    } else if !feed_fp_nosym_fast(it, shapes, h) {
                        return false;
                    }
                }
            }
        }
        TAG_RECORD => {
            let vals = val.as_aval_slice();
            h.write_u128_fast(shapes.shape_hash(ShapeId(val.aux())));
            if val.is_all_immediate() {
                for &v in vals {
                    feed_imm_nosym(v, h);
                }
            } else {
                for &v in vals {
                    if v.is_immediate() {
                        feed_imm_nosym(v, h);
                    } else if !feed_fp_nosym_fast(v, shapes, h) {
                        return false;
                    }
                }
            }
        }
        TAG_DENSE_INT_FUNC => {
            let df = val.as_dense_int_func();
            h.write_tagged_u64(0x10C, df.vals.len() as u64);
            h.write_u64(df.base.cast_unsigned());
            if val.is_all_immediate() {
                for &v in df.vals {
                    feed_imm_nosym(v, h);
                }
            } else {
                for &v in df.vals {
                    if v.is_immediate() {
                        feed_imm_nosym(v, h);
                    } else if !feed_fp_nosym_fast(v, shapes, h) {
                        return false;
                    }
                }
            }
        }
        TAG_DENSE_ATOM_FUNC => {
            let base = val.aux();
            let vals = val.as_aval_slice();
            h.write_tagged_u64(0x10D, vals.len() as u64);
            if val.is_all_immediate() {
                for (i, &v) in vals.iter().enumerate() {
                    let raw_a = base + u16::try_from(i).expect("atom index fits u16");
                    h.write_u64(u64::from(raw_a));
                    feed_imm_nosym(v, h);
                }
            } else {
                for (i, &v) in vals.iter().enumerate() {
                    let raw_a = base + u16::try_from(i).expect("atom index fits u16");
                    h.write_u64(u64::from(raw_a));
                    if v.is_immediate() {
                        feed_imm_nosym(v, h);
                    } else if !feed_fp_nosym_fast(v, shapes, h) {
                        return false;
                    }
                }
            }
        }
        TAG_SPARSE_ATOM_FUNC => {
            let entries = val.as_sparse_atom_entries();
            h.write_tagged_u64(0x10D, entries.len() as u64);
            if val.is_all_immediate() {
                for &(k, v) in entries {
                    h.write_u64(u64::from(k.0));
                    feed_imm_nosym(v, h);
                }
            } else {
                for &(k, v) in entries {
                    h.write_u64(u64::from(k.0));
                    if v.is_immediate() {
                        feed_imm_nosym(v, h);
                    } else if !feed_fp_nosym_fast(v, shapes, h) {
                        return false;
                    }
                }
            }
        }
        TAG_FUNC => {
            let entries = val.as_func_entries();
            h.write_tagged_u64(0x10E, entries.len() as u64);
            for &(k, v) in entries {
                if k.is_immediate() {
                    feed_imm_nosym(k, h);
                } else if k.tag() == TAG_RECORD && k.is_all_immediate() {
                    h.write_u128_fast(shapes.shape_hash(ShapeId(k.aux())));
                    for &fv in k.as_aval_slice() {
                        feed_imm_nosym(fv, h);
                    }
                } else if !feed_fp_nosym_fast(k, shapes, h) {
                    return false;
                }
                if v.is_immediate() {
                    feed_imm_nosym(v, h);
                } else if !feed_fp_nosym_fast(v, shapes, h) {
                    return false;
                }
            }
        }
        TAG_LAZY_SET => return false,
        _ => unreachable!("unknown AVal tag"),
    }
    true
}

#[cold]
#[inline(never)]
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn feed_fp_nosym_cold(val: AVal<'_>, shapes: &ShapeTable, h: &mut FastHasher128) -> EvalResult<()> {
    match val.tag() {
        TAG_SET => {
            let items = val.as_aval_slice();
            h.write_tagged_u64(0x109, items.len() as u64);
            for &it in items {
                feed_fp_nosym_checked(it, shapes, h)?;
            }
        }
        TAG_SEQ => {
            let items = val.as_aval_slice();
            h.write_tagged_u64(0x10A, items.len() as u64);
            for &it in items {
                feed_fp_nosym_checked(it, shapes, h)?;
            }
        }
        TAG_RECORD => {
            h.write_u128_fast(shapes.shape_hash(ShapeId(val.aux())));
            for &v in val.as_aval_slice() {
                feed_fp_nosym_checked(v, shapes, h)?;
            }
        }
        TAG_DENSE_INT_FUNC => {
            let df = val.as_dense_int_func();
            h.write_tagged_u64(0x10C, df.vals.len() as u64);
            h.write_u64(df.base.cast_unsigned());
            for &v in df.vals {
                feed_fp_nosym_checked(v, shapes, h)?;
            }
        }
        TAG_DENSE_ATOM_FUNC => {
            let base = val.aux();
            let vals = val.as_aval_slice();
            h.write_tagged_u64(0x10D, vals.len() as u64);
            for (i, &v) in vals.iter().enumerate() {
                let raw_a = base + u16::try_from(i).expect("atom index fits u16");
                h.write_u64(u64::from(raw_a));
                feed_fp_nosym_checked(v, shapes, h)?;
            }
        }
        TAG_SPARSE_ATOM_FUNC => {
            let entries = val.as_sparse_atom_entries();
            h.write_tagged_u64(0x10D, entries.len() as u64);
            for &(k, v) in entries {
                h.write_u64(u64::from(k.0));
                feed_fp_nosym_checked(v, shapes, h)?;
            }
        }
        TAG_FUNC => {
            let entries = val.as_func_entries();
            h.write_tagged_u64(0x10E, entries.len() as u64);
            for &(k, v) in entries {
                feed_fp_nosym_checked(k, shapes, h)?;
                feed_fp_nosym_checked(v, shapes, h)?;
            }
        }
        TAG_LAZY_SET => {
            let bump = Bump::with_capacity_bytes(2048);
            let canon = val.to_canonical(&bump, shapes, Span::default())?;
            feed_fp_nosym_checked(canon, shapes, h)?;
        }
        _ => {
            let _ = feed_fp_nosym_fast(val, shapes, h);
        }
    }
    Ok(())
}

#[inline]
fn feed_fp_nosym_checked(
    val: AVal<'_>,
    shapes: &ShapeTable,
    h: &mut FastHasher128,
) -> EvalResult<()> {
    let snap = *h;
    if !feed_fp_nosym_fast(val, shapes, h) {
        *h = snap;
        feed_fp_nosym_cold(val, shapes, h)?;
    }
    Ok(())
}

/// Scans `val` without allocations to collect its `< 64` atom bitmask and whether
/// any atom has `id >= 64`.
#[inline]
#[must_use]
pub fn collect_atoms_mask_aval(val: AVal<'_>) -> (u64, bool) {
    collect_atoms_mask_until(val, u64::MAX, true)
}

/// Scans `val` without allocations, stopping early as soon as `(lo & stop_lo) == stop_lo`
/// and `(!need_high || high)`.
#[inline]
#[must_use]
pub fn collect_atoms_mask_until(val: AVal<'_>, stop_lo: u64, need_high: bool) -> (u64, bool) {
    let mut lo = 0u64;
    let mut high = false;
    collect_atoms_rec_until(val, &mut lo, &mut high, stop_lo, need_high);
    (lo, high)
}

#[inline]
const fn atoms_covered(lo: u64, high: bool, stop_lo: u64, need_high: bool) -> bool {
    (lo & stop_lo) == stop_lo && (!need_high || high)
}

#[allow(clippy::too_many_lines)]
fn collect_atoms_rec_until(
    val: AVal<'_>,
    lo: &mut u64,
    high: &mut bool,
    stop_lo: u64,
    need_high: bool,
) {
    if atoms_covered(*lo, *high, stop_lo, need_high) {
        return;
    }
    match val.tag() {
        TAG_BOOL | TAG_INT | TAG_STR | TAG_INT_SET | TAG_STR_SET | TAG_INT_RANGE
        | TAG_INT_RANGE_BOX => {}
        TAG_ATOM => {
            let id = val.aux();
            if id < 64 {
                *lo |= 1u64 << id;
            } else {
                *high = true;
            }
        }
        TAG_ATOM_SET => *lo |= val.payload,
        TAG_SET | TAG_SEQ | TAG_RECORD => {
            for &v in val.as_aval_slice() {
                collect_atoms_rec_until(v, lo, high, stop_lo, need_high);
                if atoms_covered(*lo, *high, stop_lo, need_high) {
                    return;
                }
            }
        }
        TAG_DENSE_ATOM_FUNC => {
            let base = val.aux();
            let vals = val.as_aval_slice();
            if usize::from(base) + vals.len() <= 64 && !vals.is_empty() {
                let len = vals.len();
                let unshifted = if len == 64 {
                    u64::MAX
                } else {
                    (1u64 << len) - 1
                };
                *lo |= unshifted << base;
            } else {
                for i in 0..vals.len() {
                    let id = usize::from(base) + i;
                    if id < 64 {
                        *lo |= 1u64 << id;
                    } else {
                        *high = true;
                    }
                }
            }
            if atoms_covered(*lo, *high, stop_lo, need_high) {
                return;
            }
            for &v in vals {
                collect_atoms_rec_until(v, lo, high, stop_lo, need_high);
                if atoms_covered(*lo, *high, stop_lo, need_high) {
                    return;
                }
            }
        }
        TAG_SPARSE_ATOM_FUNC => {
            for &(k, v) in val.as_sparse_atom_entries() {
                if k.0 < 64 {
                    *lo |= 1u64 << k.0;
                } else {
                    *high = true;
                }
                if atoms_covered(*lo, *high, stop_lo, need_high) {
                    return;
                }
                collect_atoms_rec_until(v, lo, high, stop_lo, need_high);
                if atoms_covered(*lo, *high, stop_lo, need_high) {
                    return;
                }
            }
        }
        TAG_DENSE_INT_FUNC => {
            for &v in val.as_dense_int_func().vals {
                collect_atoms_rec_until(v, lo, high, stop_lo, need_high);
                if atoms_covered(*lo, *high, stop_lo, need_high) {
                    return;
                }
            }
        }
        TAG_FUNC => {
            for &(k, v) in val.as_func_entries() {
                collect_atoms_rec_until(k, lo, high, stop_lo, need_high);
                if atoms_covered(*lo, *high, stop_lo, need_high) {
                    return;
                }
                collect_atoms_rec_until(v, lo, high, stop_lo, need_high);
                if atoms_covered(*lo, *high, stop_lo, need_high) {
                    return;
                }
            }
        }
        TAG_LAZY_SET => match *val.as_lazy_set() {
            ALazySet::Builtin(_) => {}
            ALazySet::FuncSet { domain, codomain } => {
                collect_atoms_rec_until(domain, lo, high, stop_lo, need_high);
                collect_atoms_rec_until(codomain, lo, high, stop_lo, need_high);
            }
            ALazySet::RecordSet { fields, .. } => {
                for &(_, v) in fields {
                    collect_atoms_rec_until(v, lo, high, stop_lo, need_high);
                    if atoms_covered(*lo, *high, stop_lo, need_high) {
                        return;
                    }
                }
            }
            ALazySet::Subset(s) | ALazySet::Seq(s) => {
                collect_atoms_rec_until(s, lo, high, stop_lo, need_high);
            }
            ALazySet::Union(parts) | ALazySet::Intersect(parts) | ALazySet::Cross(parts) => {
                for &p in parts {
                    collect_atoms_rec_until(p, lo, high, stop_lo, need_high);
                    if atoms_covered(*lo, *high, stop_lo, need_high) {
                        return;
                    }
                }
            }
            ALazySet::Diff(l, r) => {
                collect_atoms_rec_until(l, lo, high, stop_lo, need_high);
                collect_atoms_rec_until(r, lo, high, stop_lo, need_high);
            }
        },
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aval_size_and_round_trip_canonical_parity() {
        assert_eq!(size_of::<AVal<'static>>(), 16);
        let intern = InternTable::new();
        let r1 = intern.intern_atom("r1");
        let r2 = intern.intern_atom("r2");
        let r3 = intern.intern_atom("r3");
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");

        let bump = Bump::new();
        let shapes = ShapeTable::with_static_shapes(4, &[&[fa, fb]]);

        let values = vec![
            Value::Bool(false),
            Value::Bool(true),
            Value::Int(-5),
            Value::Int(0),
            Value::Int(63),
            Value::Int(64),
            Value::Str(fa),
            Value::Atom(r1),
            Value::empty_set(),
            Value::make_set(vec![Value::Atom(r1), Value::Atom(r3)], Span::default()).unwrap(),
            Value::make_int_range(0, 63),
            Value::make_int_range(1, 3),
            Value::make_int_range(-2, 5),
            Value::make_int_range(60, 65),
            Value::make_set(vec![Value::Int(100)], Span::default()).unwrap(),
            Value::make_set(vec![Value::Str(fa), Value::Str(fb)], Span::default()).unwrap(),
            Value::empty_seq(),
            Value::Seq(Arc::from([Value::Int(10), Value::Int(20)])),
            Value::make_record(vec![(fb, Value::Bool(true)), (fa, Value::Int(7))]),
            Value::make_func(
                vec![
                    (Value::Atom(r1), Value::Int(1)),
                    (Value::Atom(r2), Value::Int(2)),
                    (Value::Atom(r3), Value::Int(3)),
                ],
                Span::default(),
            )
            .unwrap(),
            Value::make_func(
                vec![
                    (Value::Atom(r1), Value::Int(1)),
                    (Value::Atom(r3), Value::Int(3)),
                ],
                Span::default(),
            )
            .unwrap(),
            Value::make_func(
                vec![
                    (Value::Int(0), Value::Bool(false)),
                    (Value::Int(1), Value::Bool(true)),
                ],
                Span::default(),
            )
            .unwrap(),
            Value::make_func(
                vec![
                    (Value::Int(0), Value::Bool(false)),
                    (Value::Int(2), Value::Bool(true)),
                ],
                Span::default(),
            )
            .unwrap(),
        ];

        for v in &values {
            let av = AVal::from_value(v, &shapes, &bump).unwrap();
            let back = av.to_value(&shapes);
            assert_eq!(&back, v, "round-trip mismatch for {v:?}");
        }

        // Canonical IntSet == make_int_range(0, 63) boundary check
        let s_set = Value::make_set((0..=63).map(Value::Int).collect(), Span::default()).unwrap();
        let av_from_set = AVal::from_value(&s_set, &shapes, &bump).unwrap();
        let av_from_rng = AVal::make_int_range(0, 63, &bump);
        assert!(av_from_set.bitwise_eq(av_from_rng));

        let av_64 = AVal::make_int_range(1, 64, &bump);
        assert_eq!(av_64.tag(), TAG_INT_RANGE);

        // DenseIntFunc base == 1 MUST become TAG_SEQ
        let df_seq = Value::make_func(
            vec![
                (Value::Int(1), Value::Int(9)),
                (Value::Int(2), Value::Int(8)),
            ],
            Span::default(),
        )
        .unwrap();
        let av_seq = AVal::from_value(&df_seq, &shapes, &bump).unwrap();
        assert_eq!(av_seq.tag(), TAG_SEQ);
    }

    #[test]
    fn fast_fp128_halves_commutative_and_incremental() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let r1 = intern.intern_atom("r1");
        let r2 = intern.intern_atom("r2");
        let r3 = intern.intern_atom("r3");
        let shapes = ShapeTable::with_static_shapes(4, &[&[fa, fb]]);
        let bump = Bump::new();

        // Both 64-bit halves vary and are non-zero (M1 equivalent on FastFp128).
        let samples = [
            AVal::int(0),
            AVal::int(1),
            AVal::int(42),
            AVal::str_id(fa),
            AVal::atom(r1),
            AVal::make_record_with_shape(ShapeId(0), &[AVal::int(7), AVal::bool_val(true)], &bump),
            AVal::make_int_range(1, 5, &bump),
            AVal::make_seq(&[AVal::int(3), AVal::int(4)], &bump),
        ];
        let mut his = std::collections::BTreeSet::new();
        let mut los = std::collections::BTreeSet::new();
        for &s in &samples {
            let fp = fingerprint128_aval(s, &shapes, None).unwrap();
            let hi = u64::try_from(fp >> 64).unwrap();
            let lo = u64::try_from(fp & u128::from(u64::MAX)).unwrap();
            assert_ne!(hi, 0);
            assert_ne!(lo, 0);
            his.insert(hi);
            los.insert(lo);
        }
        assert_eq!(his.len(), samples.len());
        assert_eq!(los.len(), samples.len());

        // Commutative permuted hashing: dense atom func under swap(r1, r2) == explicitly permuted func.
        let swap12 = Perm::from_mapping(vec![r2, r1, r3]);
        let f_orig = AVal::from_value(
            &Value::make_func(
                vec![
                    (Value::Atom(r1), Value::Int(10)),
                    (Value::Atom(r2), Value::Int(20)),
                    (Value::Atom(r3), Value::Int(30)),
                ],
                Span::default(),
            )
            .unwrap(),
            &shapes,
            &bump,
        )
        .unwrap();
        let f_perm = AVal::from_value(
            &Value::make_func(
                vec![
                    (Value::Atom(r2), Value::Int(10)),
                    (Value::Atom(r1), Value::Int(20)),
                    (Value::Atom(r3), Value::Int(30)),
                ],
                Span::default(),
            )
            .unwrap(),
            &shapes,
            &bump,
        )
        .unwrap();
        assert_eq!(
            fingerprint128_aval(f_orig, &shapes, Some(&swap12)).unwrap(),
            fingerprint128_aval(f_perm, &shapes, None).unwrap()
        );

        // Incremental var fp == full state slice fp.
        let state = [samples[0], samples[5], f_orig];
        let var_fps: Vec<u128> = state
            .iter()
            .map(|&v| fingerprint128_aval(v, &shapes, None).unwrap())
            .collect();
        assert_eq!(
            fingerprint128_state_from_vars(&var_fps),
            fingerprint128_aval_slice(&state, &shapes, None).unwrap()
        );
    }

    #[test]
    fn shape_table_lookup_bump_reset_and_clone_into() {
        let intern = InternTable::new();
        let f_k = intern.intern_str("k");
        let f_v = intern.intern_str("v");
        let f_extra = intern.intern_str("extra");
        let shapes = ShapeTable::with_static_shapes(4, &[&[f_k, f_v]]);
        assert_eq!(shapes.field_offset(ShapeId(0), f_k), Some(0));
        assert_eq!(shapes.field_offset(ShapeId(0), f_v), Some(1));
        assert_eq!(shapes.field_offset(ShapeId(0), f_extra), None);

        let const_bump = Bump::new_immortal();
        let c_rec =
            AVal::make_record_with_shape(ShapeId(0), &[AVal::int(1), AVal::int(2)], &const_bump);
        assert!(c_rec.is_immortal());

        let mut scratch = Bump::new();
        let s_seq = AVal::make_seq(&[c_rec, AVal::int(9)], &scratch);
        assert!(!s_seq.is_immortal());

        let dst = Bump::new();
        let promoted = s_seq.clone_in(&dst);
        assert!(promoted.eq_val(s_seq, &shapes));
        scratch.reset();
        assert_eq!(
            promoted
                .apply_fast(AVal::int(2), &shapes, Span::default())
                .unwrap()
                .as_int(Span::default())
                .unwrap(),
            9
        );
    }

    #[test]
    fn shape_hash_and_feed_fp_id_vs_perm_parity() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let r1 = intern.intern_atom("r1");
        let r2 = intern.intern_atom("r2");

        let static_shapes = ShapeTable::with_static_shapes(4, &[&[fa, fb]]);
        let dynamic_shapes = ShapeTable::empty();
        let dyn_sid = dynamic_shapes.intern_sorted(&[fa, fb]);
        assert_eq!(
            static_shapes.shape_hash(ShapeId(0)),
            dynamic_shapes.shape_hash(dyn_sid)
        );
        assert_eq!(
            static_shapes.static_str_set_mask(ShapeId(0)),
            Some((1u64 << fa.0) | (1u64 << fb.0))
        );
        assert_eq!(dynamic_shapes.static_str_set_mask(dyn_sid), None);

        let bump = Bump::new();
        let id_perm = Perm::identity(4);
        let rec = AVal::make_record_with_shape(ShapeId(0), &[AVal::atom(r1), AVal::int(7)], &bump);
        let dyn_rec = AVal::make_record_with_shape(dyn_sid, &[AVal::atom(r1), AVal::int(7)], &bump);
        assert_eq!(
            fingerprint128_aval(rec, &static_shapes, None).unwrap(),
            fingerprint128_aval(dyn_rec, &dynamic_shapes, None).unwrap()
        );

        let df = AVal::make_func(
            &[
                (AVal::atom(r1), AVal::int(1)),
                (AVal::atom(r2), AVal::int(2)),
            ],
            &static_shapes,
            &bump,
            Span::default(),
        )
        .unwrap();
        let samples = [
            AVal::bool_val(true),
            AVal::int(42),
            AVal::str_id(fa),
            AVal::atom(r2),
            AVal::atom_set((1u64 << r1.0) | (1u64 << r2.0)),
            AVal::int_set(0b1010),
            AVal::str_set((1u64 << fa.0) | (1u64 << fb.0)),
            AVal::make_int_range(-3, 5, &bump),
            rec,
            AVal::make_seq(&[rec, df], &bump),
            df,
        ];
        for &v in &samples {
            assert_eq!(
                fingerprint128_aval(v, &static_shapes, None).unwrap(),
                fingerprint128_aval(v, &static_shapes, Some(&id_perm)).unwrap()
            );
        }
    }

    #[test]
    fn fast_set_algebra_and_subset_bitmasks() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let shapes = ShapeTable::with_static_shapes(4, &[&[fa, fb]]);
        let bump = Bump::new();
        let sp = Span::default();

        // {-10, -8} \cup {-9} compacts to IntRange(-10, -8).
        let s_m10_m8 =
            AVal::make_set(&[AVal::int(-10), AVal::int(-8)], &shapes, &bump, sp).unwrap();
        let s_m9 = AVal::make_set(&[AVal::int(-9)], &shapes, &bump, sp).unwrap();
        let u = s_m10_m8.union(s_m9, &shapes, &bump, sp).unwrap();
        assert_eq!(u.tag(), TAG_INT_RANGE);
        assert!(u.eq_val(AVal::make_int_range(-10, -8, &bump), &shapes));

        // {-1, 0, 2} \ {-1} compacts to TAG_INT_SET.
        let s_mixed = AVal::make_set(
            &[AVal::int(-1), AVal::int(0), AVal::int(2)],
            &shapes,
            &bump,
            sp,
        )
        .unwrap();
        let s_m1 = AVal::make_set(&[AVal::int(-1)], &shapes, &bump, sp).unwrap();
        let diff = s_mixed.set_diff(s_m1, &shapes, &bump, sp).unwrap();
        assert_eq!(diff.tag(), TAG_INT_SET);
        assert!(diff.eq_val(AVal::int_set(0b101), &shapes));

        // for_each_subset_fast on IntSet/StrSet must emit canonical AVal::empty_set() for 0.
        let mut seen_empty = false;
        let mut cnt = 0usize;
        AVal::int_set(0b101)
            .for_each_subset_fast(&shapes, &bump, sp, |sub| {
                cnt += 1;
                if sub.is_empty_set(&shapes) {
                    assert!(sub.bitwise_eq(AVal::empty_set()));
                    seen_empty = true;
                }
                Ok(true)
            })
            .unwrap();
        assert_eq!(cnt, 4);
        assert!(seen_empty);
    }

    #[test]
    fn fast_func_with_without_domain_and_record_strictness() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let r1 = intern.intern_atom("r1");
        let r2 = intern.intern_atom("r2");
        let shapes = ShapeTable::with_static_shapes(4, &[&[fa, fb]]);
        let bump = Bump::new();
        let sp = Span::default();

        // func_with: empty -> single; {1, 3} + 2 -> contiguous TAG_SEQ; bitwise_eq short-circuit.
        let empty = AVal::empty_seq();
        let f1 = empty
            .func_with(AVal::int(1), AVal::str_id(fa), &shapes, &bump, sp)
            .unwrap();
        assert_eq!(f1.tag(), TAG_SEQ);
        let f_two = f1
            .func_with(AVal::int(3), AVal::str_id(fb), &shapes, &bump, sp)
            .unwrap();
        assert_eq!(f_two.tag(), TAG_FUNC);
        let seq123 = f_two
            .func_with(AVal::int(2), AVal::bool_val(true), &shapes, &bump, sp)
            .unwrap();
        assert_eq!(seq123.tag(), TAG_SEQ);
        let f_same = f_two
            .func_with(AVal::int(3), AVal::str_id(fb), &shapes, &bump, sp)
            .unwrap();
        assert!(f_same.bitwise_eq(f_two));

        // func_without: bitwise_eq when disjoint; compacts {0, 1, 2} \ {0} -> TAG_SEQ.
        let s_m1 = AVal::make_set(&[AVal::int(-1)], &shapes, &bump, sp).unwrap();
        assert!(
            f_two
                .func_without(s_m1, &shapes, &bump, sp)
                .unwrap()
                .bitwise_eq(f_two)
        );
        let f012 = AVal::make_func(
            &[
                (AVal::int(0), AVal::int(10)),
                (AVal::int(1), AVal::int(20)),
                (AVal::int(2), AVal::int(30)),
            ],
            &shapes,
            &bump,
            sp,
        )
        .unwrap();
        let trimmed = f012
            .func_without(AVal::int_set(1), &shapes, &bump, sp)
            .unwrap();
        assert_eq!(trimmed.tag(), TAG_SEQ);
        assert_eq!(trimmed.len(), 2);

        // domain_contains & for_each_entry parity across function forms.
        let sparse = AVal::empty_seq()
            .func_with(AVal::atom(r1), AVal::int(1), &shapes, &bump, sp)
            .unwrap()
            .func_with(AVal::atom(r2), AVal::int(2), &shapes, &bump, sp)
            .unwrap();
        assert!(sparse.domain_contains(AVal::atom(r1), &shapes, sp).unwrap());
        assert!(!sparse.domain_contains(AVal::int(1), &shapes, sp).unwrap());
        let mut keys = Vec::new();
        sparse
            .for_each_entry(&shapes, sp, |k, _| {
                keys.push(k.aux());
                Ok(true)
            })
            .unwrap();
        assert_eq!(keys, vec![r1.0, r2.0]);

        // in_record_set_shape strictness: non-set field range errors even when LHS is Int!
        let err = AVal::int(5)
            .in_record_set_shape(
                ShapeId(0),
                &[AVal::int(1), AVal::int_set(1)],
                &shapes,
                &bump,
                sp,
            )
            .unwrap_err();
        assert!(matches!(err.kind, EvalErrorKind::TypeError { .. }));
    }

    #[test]
    fn round3_eval_error_size_apply_int_nosym_and_atoms_until_mutations() {
        assert_eq!(size_of::<EvalError>(), size_of::<usize>());
        assert_eq!(size_of::<EvalResult<()>>(), size_of::<usize>());
        assert_eq!(size_of::<EvalResult<AVal<'static>>>(), 24);

        let intern = InternTable::new();
        let r1 = intern.intern_atom("r1");
        let r2 = intern.intern_atom("r2");
        let r3 = intern.intern_atom("r3");
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let bump = Bump::new();
        let shapes = ShapeTable::with_static_shapes(4, &[&[fa, fb]]);
        let sp = Span::default();

        // apply_int_fast parity vs apply_fast on seq, dense negative int func, OOB, and dense atom error.
        let seq = AVal::from_seq_slice(
            bump.alloc_slice_copy(&[AVal::int(10), AVal::int(20)]),
            false,
        );
        assert!(
            seq.apply_int_fast(2, &shapes, sp)
                .unwrap()
                .eq_val(seq.apply_fast(AVal::int(2), &shapes, sp).unwrap(), &shapes)
        );
        assert!(matches!(
            seq.apply_int_fast(3, &shapes, sp).unwrap_err().kind,
            EvalErrorKind::IndexOutOfBounds { index: 3, len: 2 }
        ));
        let dense_neg = AVal::dense_int_func(
            -2,
            bump.alloc_slice_copy(&[AVal::str_id(fa), AVal::str_id(fb)]),
            &bump,
        );
        assert!(dense_neg.apply_int_fast(-1, &shapes, sp).unwrap().eq_val(
            dense_neg.apply_fast(AVal::int(-1), &shapes, sp).unwrap(),
            &shapes
        ));
        assert!(matches!(
            dense_neg.apply_int_fast(5, &shapes, sp).unwrap_err().kind,
            EvalErrorKind::EvalFailure { .. }
        ));
        let dense_atom = AVal::dense_atom_func(
            r1,
            bump.alloc_slice_copy(&[AVal::int(1), AVal::int(2)]),
            false,
        );
        assert_eq!(
            dense_atom
                .apply_int_fast(1, &shapes, sp)
                .unwrap_err()
                .message(),
            dense_atom
                .apply_fast(AVal::int(1), &shapes, sp)
                .unwrap_err()
                .message()
        );

        // fingerprint128_aval_nosym invariance across representations and sensitivity to diffs.
        let inline_rng = AVal::make_int_range(-5, 10, &bump);
        assert_eq!(inline_rng.tag(), TAG_INT_RANGE);
        let boxed_rng = AVal::from_parts(
            TAG_INT_RANGE_BOX,
            0,
            0,
            0,
            std::ptr::from_ref(bump.alloc_one((-5i64, 10i64))) as usize as u64,
        );
        assert_eq!(
            fingerprint128_aval_nosym(inline_rng, &shapes).unwrap(),
            fingerprint128_aval_nosym(boxed_rng, &shapes).unwrap()
        );
        let sparse_atom = AVal::sparse_atom_func(
            bump.alloc_slice_copy(&[(r1, AVal::int(1)), (AtomId(r1.0 + 1), AVal::int(2))]),
            false,
        );
        assert_eq!(
            fingerprint128_aval_nosym(dense_atom, &shapes).unwrap(),
            fingerprint128_aval_nosym(sparse_atom, &shapes).unwrap()
        );
        let set_a = AVal::make_set(&[AVal::int(1), AVal::str_id(fa)], &shapes, &bump, sp).unwrap();
        let set_b = AVal::make_set(&[AVal::int(2), AVal::str_id(fa)], &shapes, &bump, sp).unwrap();
        assert_ne!(
            fingerprint128_aval_nosym(set_a, &shapes).unwrap(),
            fingerprint128_aval_nosym(set_b, &shapes).unwrap()
        );

        // collect_atoms_mask_until early-stop mutation guard and full parity.
        let nested = AVal::from_seq_slice(
            bump.alloc_slice_copy(&[AVal::atom(r1), AVal::atom(r2), AVal::atom(r3)]),
            false,
        );
        assert_eq!(
            collect_atoms_mask_until(nested, u64::MAX, true),
            collect_atoms_mask_aval(nested)
        );
        let (early_lo, early_high) = collect_atoms_mask_until(nested, 1u64 << r1.0, false);
        assert_ne!(early_lo & (1u64 << r1.0), 0);
        assert!(!early_high);
        assert_eq!(early_lo & (1u64 << r3.0), 0);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn round4_lazy_finite_zero_heap_record_cross_iters_norm_and_plain_contrib() {
        let bump = Bump::new();
        let sp = Span::default();
        let f_a = StrId(0);
        let f_b = StrId(1);
        let f_c = StrId(2);
        let shapes = ShapeTable::with_static_shapes(4, &[&[f_a, f_b], &[f_a, f_c]]);
        let shape_ab = ShapeId(0);
        let shape_other = ShapeId(1);
        let a1 = AtomId(1);
        let a2 = AtomId(2);

        // 1. FLAG_LAZY_FINITE O(1) bit check across finite & infinite lazy sets.
        let nat = AVal::make_builtin_set(BuiltinSet::Nat, &bump);
        let int_all = AVal::make_builtin_set(BuiltinSet::Int, &bump);
        let small = AVal::make_int_range(1, 2, &bump);
        assert!(!nat.is_finite());
        assert!(small.is_finite());
        let rs_fin =
            AVal::make_record_set_with_shape(shape_ab, &[(f_a, small), (f_b, small)], &bump);
        let rs_inf = AVal::make_record_set_with_shape(shape_ab, &[(f_a, small), (f_b, nat)], &bump);
        assert!(rs_fin.is_finite());
        assert!(!rs_inf.is_finite());
        let fs_empty_dom = AVal::make_func_set(AVal::empty_set(), nat, &shapes, &bump);
        assert!(!fs_empty_dom.is_finite());
        assert!(
            fs_empty_dom
                .contains_fast(AVal::empty_seq(), &shapes, &bump, sp)
                .unwrap()
        );
        assert!(matches!(
            fs_empty_dom
                .enumerate_slice(&shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let fs_empty_fin =
            AVal::make_func_set(AVal::empty_set(), AVal::empty_set(), &shapes, &bump);
        assert!(fs_empty_fin.is_finite());
        assert_eq!(fs_empty_fin.cardinality(&shapes, &bump, sp).unwrap(), 1);
        assert!(!small.union(nat, &shapes, &bump, sp).unwrap().is_finite());
        let lazy_finite_inter = AVal::lazy_set_ptr(
            bump.alloc_one(ALazySet::Intersect(bump.alloc_slice_copy(&[small, nat]))),
            false,
        );
        assert!(lazy_finite_inter.is_finite());
        assert!(
            !nat.intersect(int_all, &shapes, &bump, sp)
                .unwrap()
                .is_finite()
        );
        let lazy_finite_diff =
            AVal::lazy_set_ptr(bump.alloc_one(ALazySet::Diff(small, nat)), false);
        assert!(lazy_finite_diff.is_finite());
        assert!(!nat.set_diff(small, &shapes, &bump, sp).unwrap().is_finite());

        // 2. Zero-heap RecordSet & Cross streaming vs Value::enumerate_at parity + early stop + shape guard.
        let rs_unsorted_no_shape = AVal::make_record_set(
            &[(f_b, AVal::int_set(0b110)), (f_a, AVal::int_set(0b11))],
            &bump,
        );
        let val_rs = rs_unsorted_no_shape
            .to_value(&shapes)
            .enumerate_at(sp)
            .unwrap();
        let mut streamed_rs = Vec::new();
        assert!(
            rs_unsorted_no_shape
                .for_each_elem(&shapes, &bump, sp, |el| {
                    streamed_rs.push(el.to_value(&shapes));
                    Ok(true)
                })
                .unwrap()
        );
        streamed_rs.sort();
        streamed_rs.dedup();
        assert_eq!(streamed_rs, val_rs);
        let enum_rs: Vec<Value> = rs_unsorted_no_shape
            .enumerate_slice(&shapes, &bump, sp)
            .unwrap()
            .iter()
            .map(|el| el.to_value(&shapes))
            .collect();
        assert_eq!(enum_rs, val_rs);
        let rs_sorted_no_shape = AVal::make_record_set(
            &[(f_a, AVal::int_set(0b11)), (f_b, AVal::int_set(0b110))],
            &bump,
        );
        let rs_same_with_shape = AVal::make_record_set_with_shape(
            shape_ab,
            &[(f_a, AVal::int_set(0b11)), (f_b, AVal::int_set(0b110))],
            &bump,
        );
        assert!(rs_sorted_no_shape.eq_val(rs_same_with_shape, &shapes));
        assert_eq!(
            rs_sorted_no_shape.cmp_val(rs_same_with_shape, &shapes),
            Ordering::Equal
        );
        let mut stopped = 0usize;
        assert!(
            !rs_unsorted_no_shape
                .for_each_elem(&shapes, &bump, sp, |_| {
                    stopped += 1;
                    Ok(stopped < 2)
                })
                .unwrap()
        );
        assert_eq!(stopped, 2);
        // Empty factor, 0-field RecordSet, 0-arity Cross, and RecordSet ShapeId mismatch guard.
        let rs_empty_factor = AVal::make_record_set_with_shape(
            shape_ab,
            &[(f_a, small), (f_b, AVal::empty_set())],
            &bump,
        );
        assert!(
            rs_empty_factor
                .enumerate_slice(&shapes, &bump, sp)
                .unwrap()
                .is_empty()
        );
        let empty_rs_enum = AVal::make_record_set(&[], &bump)
            .enumerate_slice(&shapes, &bump, sp)
            .unwrap();
        assert_eq!(empty_rs_enum.len(), 1);
        assert!(empty_rs_enum[0].eq_val(AVal::empty_seq(), &shapes));
        let empty_cross_enum = AVal::make_cross(&[], &bump, sp)
            .unwrap()
            .enumerate_slice(&shapes, &bump, sp)
            .unwrap();
        assert_eq!(empty_cross_enum.len(), 1);
        assert!(empty_cross_enum[0].eq_val(AVal::empty_seq(), &shapes));
        let cross = AVal::make_cross(&[small, rs_fin], &bump, sp).unwrap();
        let val_cross = cross.to_value(&shapes).enumerate_at(sp).unwrap();
        let mut streamed_cross = Vec::new();
        assert!(
            cross
                .for_each_elem(&shapes, &bump, sp, |el| {
                    streamed_cross.push(el.to_value(&shapes));
                    Ok(true)
                })
                .unwrap()
        );
        assert_eq!(streamed_cross, val_cross);
        let rec_one = AVal::make_record_with_shape(shape_ab, &[AVal::int(1), AVal::int(2)], &bump);
        let rec_two =
            AVal::make_record_with_shape(shape_other, &[AVal::int(1), AVal::int(2)], &bump);
        assert!(rs_fin.contains_fast(rec_one, &shapes, &bump, sp).unwrap());
        assert!(!rs_fin.contains_fast(rec_two, &shapes, &bump, sp).unwrap());

        // 3. AValSetIter & AValEntryIter across all tags including i64::MAX boundary & dynamic record.
        let max_rng = AVal::make_int_range(i64::MAX - 1, i64::MAX, &bump);
        let mut got_max = Vec::new();
        max_rng
            .for_each_elem(&shapes, &bump, sp, |x| {
                got_max.push(x.as_int(sp).unwrap());
                Ok(true)
            })
            .unwrap();
        assert_eq!(got_max, vec![i64::MAX - 1, i64::MAX]);
        let inv_rng = AVal::make_int_range(5, 3, &bump);
        let mut it_inv = AValSetIter::from_non_lazy(inv_rng).unwrap();
        assert!(it_inv.next().is_none());

        let dyn_rec = AVal::make_record_dynamic(
            &[(StrId(3), AVal::int(99)), (f_a, AVal::int(7))],
            &shapes,
            &bump,
        );
        let mut dyn_entries = Vec::new();
        assert!(
            dyn_rec
                .for_each_entry(&shapes, sp, |k, v| {
                    dyn_entries.push((k.to_value(&shapes), v.as_int(sp).unwrap()));
                    Ok(true)
                })
                .unwrap()
        );
        assert_eq!(
            dyn_entries,
            vec![(Value::Str(f_a), 7), (Value::Str(StrId(3)), 99)]
        );
        let di_vals = bump.alloc_slice_copy(&[AVal::int(30), AVal::int(40)]);
        let dense_int = AVal::dense_int_func(3, di_vals, &bump);
        let mut di_entries = Vec::new();
        dense_int
            .for_each_entry(&shapes, sp, |k, v| {
                di_entries.push((k.as_int(sp).unwrap(), v.as_int(sp).unwrap()));
                Ok(true)
            })
            .unwrap();
        assert_eq!(di_entries, vec![(3, 30), (4, 40)]);

        // 4. normalize_set_in_place len-1, strictly-sorted, <=12 dup, >12 unsorted.
        let mut one = [AVal::int(100)];
        let norm_one = AVal::normalize_set_in_place(&mut one, &shapes, &bump, sp).unwrap();
        assert_eq!(norm_one.set_len_hint(), Some(1));
        let mut presorted = [AVal::int(70), AVal::int(80), AVal::int(90)];
        let norm_pre = AVal::normalize_set_in_place(&mut presorted, &shapes, &bump, sp).unwrap();
        assert_eq!(
            norm_pre
                .enumerate_slice(&shapes, &bump, sp)
                .unwrap()
                .iter()
                .map(|v| v.as_int(sp).unwrap())
                .collect::<Vec<_>>(),
            vec![70, 80, 90]
        );
        let mut small_dup = [AVal::int(90), AVal::int(70), AVal::int(90), AVal::int(75)];
        let norm_sd = AVal::normalize_set_in_place(&mut small_dup, &shapes, &bump, sp).unwrap();
        assert_eq!(
            norm_sd
                .enumerate_slice(&shapes, &bump, sp)
                .unwrap()
                .iter()
                .map(|v| v.as_int(sp).unwrap())
                .collect::<Vec<_>>(),
            vec![70, 75, 90]
        );
        let mut big_unsorted: Vec<AVal<'_>> = (70..90).rev().map(AVal::int).collect();
        big_unsorted.push(AVal::int(75));
        let norm_big = AVal::normalize_set_in_place(&mut big_unsorted, &shapes, &bump, sp).unwrap();
        assert_eq!(norm_big.set_len_hint(), Some(20));
        assert_eq!(
            norm_big.enumerate_slice(&shapes, &bump, sp).unwrap().len(),
            20
        );
        let mut big_sparse: Vec<AVal<'_>> = (0..15).rev().map(|n| AVal::int(100 + n * 3)).collect();
        big_sparse.push(AVal::int(112));
        let norm_sparse =
            AVal::normalize_set_in_place(&mut big_sparse, &shapes, &bump, sp).unwrap();
        assert_eq!(norm_sparse.len(), 15);

        // 5. func_linear_find, for_each_domain_union_key, is_domain_subset_of, and big_union len==2.
        let seq_key_1 = AVal::make_seq(&[AVal::int(1), AVal::atom(a1)], &bump);
        let seq_key_2 = AVal::make_seq(&[AVal::int(2), AVal::atom(a2)], &bump);
        let f_tup = AVal::make_func(
            &[(seq_key_1, AVal::int(11)), (seq_key_2, AVal::int(22))],
            &shapes,
            &bump,
            sp,
        )
        .unwrap();
        assert!(
            f_tup
                .apply_fast(seq_key_2, &shapes, sp)
                .unwrap()
                .bitwise_eq(AVal::int(22))
        );
        assert!(f_tup.domain_contains(seq_key_1, &shapes, sp).unwrap());
        assert!(!f_tup.domain_contains(AVal::int(1), &shapes, sp).unwrap());

        let f1 = AVal::sparse_atom_func(bump.alloc_slice_copy(&[(a1, AVal::int(1))]), false);
        let f2 = AVal::sparse_atom_func(
            bump.alloc_slice_copy(&[(a1, AVal::int(9)), (a2, AVal::int(2))]),
            false,
        );
        let mut ukeys = Vec::new();
        assert!(
            f1.for_each_domain_union_key(f2, &shapes, sp, sp, |k| {
                ukeys.push(k.to_value(&shapes));
                Ok(true)
            })
            .unwrap()
        );
        assert_eq!(ukeys, vec![Value::Atom(a1), Value::Atom(a2)]);
        assert!(
            f1.for_each_domain_union_key(AVal::int(0), &shapes, sp, sp, |_| Ok(true))
                .is_err()
        );
        assert!(f1.is_domain_subset_of(f2, &shapes, sp, sp).unwrap());
        assert!(!f2.is_domain_subset_of(f1, &shapes, sp, sp).unwrap());
        assert!(
            rec_one
                .is_domain_subset_of(rec_one, &shapes, sp, sp)
                .unwrap()
        );
        assert!(
            !rec_one
                .is_domain_subset_of(rec_two, &shapes, sp, sp)
                .unwrap()
        );
        assert!(
            AVal::empty_seq()
                .is_domain_subset_of(AVal::int(0), &shapes, sp, sp)
                .is_err()
        );
        assert!(
            AVal::int(0)
                .is_domain_subset_of(f1, &shapes, sp, sp)
                .is_err()
        );
        let pair_set = AVal::make_set(
            &[AVal::int_set(0b01), AVal::int_set(0b10)],
            &shapes,
            &bump,
            sp,
        )
        .unwrap();
        assert!(
            pair_set
                .big_union(&shapes, &bump, sp)
                .unwrap()
                .bitwise_eq(AVal::int_set(0b11))
        );

        // 6. plain_var_contrib sensitivity & fingerprint128_aval_nosym parity/distinguishability.
        let rec_fp1 = fingerprint128_aval_nosym(rec_one, &shapes).unwrap();
        let rec_other_val =
            AVal::make_record_with_shape(shape_ab, &[AVal::int(1), AVal::int(3)], &bump);
        let rec_fp2 = fingerprint128_aval_nosym(rec_other_val, &shapes).unwrap();
        assert_ne!(rec_fp1, rec_fp2);
        let c0 = plain_var_contrib(0, rec_fp1);
        let c1 = plain_var_contrib(1, rec_fp1);
        assert_ne!(c0, c1);
        assert_ne!(c0 ^ plain_var_contrib(0, rec_fp2), 0);
        assert_eq!(c0 ^ c0, 0);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn round5_aval_flags_fast_hash_get_opt_union_singleton_and_mutations() {
        let shapes = ShapeTable::empty();
        let bump = Bump::new();
        let imm_bump = Bump::new_immortal();
        let sp = Span::default();
        let a0 = AtomId(0);
        let a1 = AtomId(1);
        let a2 = AtomId(2);
        let f_id = shapes.intern_sorted(&[StrId(10), StrId(11)]);

        // 1. Header flags: FLAG_NO_ATOMS & FLAG_ALL_IMMEDIATE positive + negative mutations.
        assert!(AVal::bool_val(true).has_no_atoms());
        assert!(AVal::int(42).has_no_atoms());
        assert!(AVal::str_id(StrId(1)).has_no_atoms());
        assert!(AVal::empty_set().has_no_atoms());
        assert!(AVal::atom_set(0).has_no_atoms());
        assert!(AVal::int_set(0b11).has_no_atoms());
        assert!(AVal::str_set(0b10).has_no_atoms());
        assert!(AVal::make_int_range(100, 120, &bump).has_no_atoms());
        assert!(AVal::make_int_range(i64::MIN + 1, i64::MIN + 5, &bump).has_no_atoms());
        assert!(!AVal::atom(a0).has_no_atoms());
        assert!(!AVal::atom_set(0b01).has_no_atoms());

        let flat_rec =
            AVal::make_record_with_shape(f_id, &[AVal::int(1), AVal::str_id(StrId(2))], &bump);
        assert!(flat_rec.is_all_immediate());
        assert!(flat_rec.is_flat_small_key());
        assert!(flat_rec.has_no_atoms());
        assert_eq!(flat_rec.sym_var_order_key(false), (0, 0));

        let atom_rec = AVal::make_record_with_shape(f_id, &[AVal::int(1), AVal::atom(a0)], &bump);
        assert!(atom_rec.is_all_immediate());
        assert!(!atom_rec.has_no_atoms());
        assert_eq!(atom_rec.sym_var_order_key(false).0, 2);

        let nested_rec = AVal::make_record_with_shape(f_id, &[flat_rec, AVal::int(7)], &bump);
        assert!(!nested_rec.is_all_immediate());
        assert!(!nested_rec.is_flat_small_key());
        assert!(nested_rec.has_no_atoms());
        assert_eq!(nested_rec.sym_var_order_key(false), (0, 0));

        // 2. func_linear_find record fast path (including immortal vs scratch) & get_opt + try_field_fast.
        let r_k1 = AVal::make_record_with_shape(f_id, &[AVal::int(0), AVal::int(1)], &bump);
        let r_k1_imm = AVal::make_record_with_shape(f_id, &[AVal::int(0), AVal::int(1)], &imm_bump);
        let r_k2 = AVal::make_record_with_shape(f_id, &[AVal::int(0), AVal::int(2)], &bump);
        let f_rec =
            AVal::make_func(&[(r_k1, AVal::str_id(StrId(20)))], &shapes, &bump, sp).unwrap();
        assert!(
            f_rec
                .get_opt(r_k1_imm, &shapes, sp)
                .unwrap()
                .unwrap()
                .bitwise_eq(AVal::str_id(StrId(20)))
        );
        assert!(f_rec.get_opt(r_k2, &shapes, sp).unwrap().is_none());
        assert!(f_rec.get_opt(AVal::int(5), &shapes, sp).unwrap().is_none());
        assert!(AVal::int(5).get_opt(r_k1, &shapes, sp).is_err());

        let seq = AVal::make_seq(&[AVal::int(10), AVal::int(20)], &bump);
        assert!(
            seq.get_opt(AVal::int(2), &shapes, sp)
                .unwrap()
                .unwrap()
                .bitwise_eq(AVal::int(20))
        );
        assert!(seq.get_opt(AVal::int(3), &shapes, sp).unwrap().is_none());
        assert!(
            seq.get_opt(AVal::str_id(StrId(1)), &shapes, sp)
                .unwrap()
                .is_none()
        );
        assert!(
            flat_rec
                .try_field_fast(StrId(11), &shapes)
                .unwrap()
                .bitwise_eq(AVal::str_id(StrId(2)))
        );
        assert!(flat_rec.try_field_fast(StrId(99), &shapes).is_none());
        assert!(seq.try_field_fast(StrId(10), &shapes).is_none());

        // 3. eq_val_slow & clone_in preserve flags + deep equality/cloning.
        let cloned_flat = flat_rec.clone_in(&imm_bump);
        assert!(cloned_flat.is_all_immediate() && cloned_flat.has_no_atoms());
        assert!(cloned_flat.eq_val(flat_rec, &shapes));
        let cloned_func = f_rec.clone_in(&imm_bump);
        assert!(cloned_func.has_no_atoms() && cloned_func.eq_val(f_rec, &shapes));
        let df_atom =
            AVal::make_func(&[(AVal::atom(a0), AVal::int(1))], &shapes, &bump, sp).unwrap();
        assert!(!df_atom.has_no_atoms());
        let cloned_df = df_atom.clone_in(&imm_bump);
        assert!(!cloned_df.has_no_atoms());
        assert!(cloned_df.eq_val(df_atom, &shapes));

        // 4. union_singleton & big_union_slices.
        let aset = AVal::atom_set(0b01);
        assert!(
            aset.union_singleton(AVal::atom(a2), &shapes, &bump, sp)
                .unwrap()
                .bitwise_eq(AVal::atom_set(0b101))
        );
        let rng = AVal::make_int_range(100, 102, &bump);
        assert!(
            rng.union_singleton(AVal::int(103), &shapes, &bump, sp)
                .unwrap()
                .eq_val(AVal::make_int_range(100, 103, &bump), &shapes)
        );
        let gset = AVal::make_set(&[r_k1], &shapes, &bump, sp).unwrap();
        let gset2 = gset.union_singleton(r_k2, &shapes, &bump, sp).unwrap();
        assert_eq!(gset2.len(), 2);
        assert!(
            gset2
                .union_singleton(r_k1_imm, &shapes, &bump, sp)
                .unwrap()
                .bitwise_eq(gset2)
        );
        assert!(
            AVal::int(0)
                .union_singleton(AVal::int(1), &shapes, &bump, sp)
                .is_err()
        );

        let bu = AVal::big_union_slices(
            &[
                AVal::int_set(0b01),
                AVal::int_set(0b10),
                AVal::make_set(&[AVal::int(90)], &shapes, &bump, sp).unwrap(),
            ],
            &shapes,
            &bump,
            sp,
        )
        .unwrap();
        assert_eq!(bu.enumerate_slice(&shapes, &bump, sp).unwrap().len(), 3);
        assert!(AVal::big_union_slices(&[AVal::int(1)], &shapes, &bump, sp).is_err());

        // 5. feed_fp_perm(id) == feed_fp_id parity + lazy fallback parity + nosym distinctness.
        let id_perm = Perm::identity(4);
        let swap_perm = Perm::from_mapping(vec![a1, a0, a2, AtomId(3)]);
        let lazy_finite = AVal::lazy_set_ptr(
            bump.alloc_one(ALazySet::Subset(AVal::atom_set(0b11))),
            false,
        );
        let complex = AVal::make_func(
            &[
                (AVal::atom(a0), nested_rec),
                (
                    AVal::atom(a1),
                    AVal::make_seq(&[lazy_finite, df_atom], &bump),
                ),
            ],
            &shapes,
            &bump,
            sp,
        )
        .unwrap();
        let fp_none = fingerprint128_aval(complex, &shapes, None).unwrap();
        let fp_perm_id = fingerprint128_aval(complex, &shapes, Some(&id_perm)).unwrap();
        assert_eq!(fp_none, fp_perm_id);
        let fp_swap = fingerprint128_aval(complex, &shapes, Some(&swap_perm)).unwrap();
        assert_ne!(fp_perm_id, fp_swap);

        let n1 = fingerprint128_aval_nosym(complex, &shapes).unwrap();
        let flat_other =
            AVal::make_record_with_shape(f_id, &[AVal::int(1), AVal::str_id(StrId(3))], &bump);
        assert_ne!(
            fingerprint128_aval_nosym(flat_rec, &shapes).unwrap(),
            fingerprint128_aval_nosym(flat_other, &shapes).unwrap()
        );
        assert_eq!(
            fingerprint128_aval_nosym(r_k1, &shapes).unwrap(),
            fingerprint128_aval_nosym(r_k1_imm, &shapes).unwrap()
        );
        assert_ne!(n1, 0);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn round6_aval_no_atoms_perm_short_circuit_and_record_cmp_fast_path() {
        let shapes = ShapeTable::empty();
        let bump = Bump::new();
        let sp = Span::default();
        let f2 = shapes.intern_sorted(&[StrId(10), StrId(11)]);
        let f2_alt = shapes.intern_sorted(&[StrId(10), StrId(12)]);
        let f7 = shapes.intern_sorted(&[
            StrId(10),
            StrId(11),
            StrId(12),
            StrId(13),
            StrId(14),
            StrId(15),
            StrId(16),
        ]);

        // 1. USE_PERM short-circuit when has_no_atoms() (including has_high = true + empty atom set).
        let mut high_map: Vec<AtomId> =
            (0..70).map(|i| AtomId(u16::try_from(i).unwrap())).collect();
        high_map.swap(0, 1);
        high_map.swap(65, 66);
        let swap_high = Perm::from_mapping(high_map);

        let no_atom_rec =
            AVal::make_record_with_shape(f2, &[AVal::int(7), AVal::empty_set()], &bump);
        let tuple_val = AVal::make_seq(&[AVal::str_id(StrId(3)), AVal::bool_val(true)], &bump);
        let rec_set = AVal::make_set(
            &[AVal::make_record_with_shape(
                f2,
                &[AVal::int(1), AVal::empty_set()],
                &bump,
            )],
            &shapes,
            &bump,
            sp,
        )
        .unwrap();
        let no_atom_dense =
            AVal::dense_int_func(2, bump.alloc_slice_copy(&[AVal::int(10), tuple_val]), &bump);
        let no_atom_func = AVal::make_func(&[(no_atom_rec, rec_set)], &shapes, &bump, sp).unwrap();

        for container in [no_atom_rec, tuple_val, rec_set, no_atom_dense, no_atom_func] {
            assert!(container.has_no_atoms());
            let fp_none = fingerprint128_aval(container, &shapes, None).unwrap();
            let fp_perm = fingerprint128_aval(container, &shapes, Some(&swap_high)).unwrap();
            assert_eq!(fp_none, fp_perm);
        }

        // Mutation guard: injecting a moved atom into a container MUST clear has_no_atoms() and alter perm fp.
        let with_atom_set = AVal::make_set(
            &[AVal::make_record_with_shape(
                f2,
                &[AVal::int(1), AVal::atom(AtomId(0))],
                &bump,
            )],
            &shapes,
            &bump,
            sp,
        )
        .unwrap();
        assert!(!with_atom_set.has_no_atoms());
        assert_ne!(
            fingerprint128_aval(with_atom_set, &shapes, None).unwrap(),
            fingerprint128_aval(with_atom_set, &shapes, Some(&swap_high)).unwrap()
        );

        // Non-empty atom_set with has_high = true decomposes via feed_atom_set_high identically
        // whether atom 65 moves or atom 0 moves.
        let low_atom_set = AVal::atom_set(0b01);
        assert!(!low_atom_set.has_no_atoms());
        let expected_swapped_atom = AVal::atom_set(0b10);
        let high_id =
            Perm::from_mapping((0..70).map(|i| AtomId(u16::try_from(i).unwrap())).collect());
        assert_eq!(
            fingerprint128_aval(low_atom_set, &shapes, Some(&swap_high)).unwrap(),
            fingerprint128_aval(expected_swapped_atom, &shapes, Some(&high_id)).unwrap()
        );
        assert_ne!(
            fingerprint128_aval(low_atom_set, &shapes, Some(&swap_high)).unwrap(),
            fingerprint128_aval(low_atom_set, &shapes, Some(&high_id)).unwrap()
        );

        // 2. cmp_val fast paths: immediate-all records (2..7 fields), mixed records, alt-shape records.
        let r7_a = AVal::make_record_with_shape(
            f7,
            &[
                AVal::str_id(StrId(1)),
                AVal::atom(AtomId(0)),
                AVal::int(10),
                AVal::bool_val(true),
                AVal::int(20),
                AVal::int_set(0b11),
                AVal::int(5),
            ],
            &bump,
        );
        let r7_b = AVal::make_record_with_shape(
            f7,
            &[
                AVal::str_id(StrId(1)),
                AVal::atom(AtomId(0)),
                AVal::int(10),
                AVal::bool_val(true),
                AVal::int(20),
                AVal::int_set(0b11),
                AVal::int(6),
            ],
            &bump,
        );
        let r7_mixed_smaller = AVal::make_record_with_shape(
            f7,
            &[
                AVal::str_id(StrId(1)),
                AVal::atom(AtomId(0)),
                AVal::int(10),
                AVal::bool_val(false),
                AVal::int(20),
                tuple_val,
                AVal::int(0),
            ],
            &bump,
        );
        let r_alt = AVal::make_record_with_shape(f2_alt, &[AVal::int(1), AVal::int(2)], &bump);
        let samples = [
            no_atom_rec,
            r7_mixed_smaller,
            r7_a,
            r7_b,
            r_alt,
            AVal::bool_val(false),
            AVal::int(-5),
            AVal::str_id(StrId(2)),
            AVal::atom(AtomId(1)),
        ];
        assert_eq!(r7_a.cmp_val(r7_b, &shapes), Ordering::Less);
        assert_eq!(r7_b.cmp_val(r7_a, &shapes), Ordering::Greater);
        assert_eq!(r7_mixed_smaller.cmp_val(r7_a, &shapes), Ordering::Less);
        assert_ne!(no_atom_rec.cmp_val(r_alt, &shapes), Ordering::Equal);

        // Bump::used_bytes drops to 0 on reset without freeing warm chunks.
        let mut reset_bump = Bump::with_capacity_bytes(64 * 1024);
        assert_eq!(reset_bump.used_bytes(), 0);
        let _ = reset_bump.alloc_slice_copy(&[1u64; 1024]);
        assert!(reset_bump.used_bytes() >= 8192);
        reset_bump.reset();
        assert_eq!(reset_bump.used_bytes(), 0);
        assert!(reset_bump.allocated_bytes() >= 64 * 1024);
        for &a in &samples {
            assert_eq!(a.cmp_val(a, &shapes), Ordering::Equal);
            for &b in &samples {
                assert_eq!(a.cmp_val(b, &shapes), b.cmp_val(a, &shapes).reverse());
                for &c in &samples {
                    if a.cmp_val(b, &shapes) == Ordering::Less
                        && b.cmp_val(c, &shapes) == Ordering::Less
                    {
                        assert_eq!(a.cmp_val(c, &shapes), Ordering::Less);
                    }
                }
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn round7_func_linear_find_func_without_and_dense_atom_multi_perm_parity() {
        let intern = InternTable::new();
        let f_gen = intern.intern_str("gen");
        let f_first = intern.intern_str("first");
        let a0 = AtomId(0);
        let a1 = AtomId(1);
        let a2 = AtomId(2);
        let shapes = ShapeTable::with_static_shapes(4, &[&[f_first, f_gen]]);
        let rec_shape = ShapeId(0);
        let bump = Bump::new();
        let span = Span::default();

        // 1. func_linear_find: scalar immediates (tag <= TAG_ATOM), bitset/LazySet (immediate >= TAG_ATOM_SET),
        // and 2-field all-immediate records (pointer-equal vs structurally-equal).
        let lazy_union = {
            let parts =
                bump.alloc_slice_copy(&[AVal::int_set(1u64 << 1), AVal::int_set(1u64 << 2)]);
            let lz = bump.alloc_one(ALazySet::Union(parts));
            AVal::lazy_set_ptr(lz, false)
        };
        let r0_a = AVal::make_record_with_shape(rec_shape, &[AVal::int(1), AVal::int(0)], &bump);
        let r0_b = AVal::make_record_with_shape(rec_shape, &[AVal::int(1), AVal::int(0)], &bump);
        let r1 = AVal::make_record_with_shape(rec_shape, &[AVal::int(3), AVal::int(0)], &bump);
        let f_small = AVal::make_func(
            &[
                (AVal::int(7), AVal::str_id(f_gen)),
                (AVal::str_id(f_first), AVal::int(11)),
                (AVal::atom(a1), AVal::int(22)),
                (r0_a, AVal::int(33)),
                (lazy_union, AVal::int(44)),
            ],
            &shapes,
            &bump,
            span,
        )
        .unwrap();
        assert!(
            f_small
                .apply_fast(AVal::int(7), &shapes, span)
                .unwrap()
                .eq_val(AVal::str_id(f_gen), &shapes)
        );
        assert!(
            f_small
                .get_opt(AVal::int(8), &shapes, span)
                .unwrap()
                .is_none()
        );
        assert!(
            f_small
                .apply_fast(AVal::str_id(f_first), &shapes, span)
                .unwrap()
                .eq_val(AVal::int(11), &shapes)
        );
        assert!(
            f_small
                .apply_fast(AVal::atom(a1), &shapes, span)
                .unwrap()
                .eq_val(AVal::int(22), &shapes)
        );
        // Negative mutation check: bitset {1, 2} must still match pointer-tagged LazySet key {1, 2}.
        assert!(
            f_small
                .apply_fast(AVal::int_set((1u64 << 1) | (1u64 << 2)), &shapes, span)
                .unwrap()
                .eq_val(AVal::int(44), &shapes)
        );
        // Pointer-equal AND distinct-allocation 2-field immediate record lookup.
        assert!(
            f_small
                .apply_fast(r0_a, &shapes, span)
                .unwrap()
                .eq_val(AVal::int(33), &shapes)
        );
        assert!(
            f_small
                .apply_fast(r0_b, &shapes, span)
                .unwrap()
                .eq_val(AVal::int(33), &shapes)
        );
        assert!(f_small.get_opt(r1, &shapes, span).unwrap().is_none());

        // 2. func_without singleton TAG_SET fast path (hit, miss -> same pointer, and non-singleton).
        let f_recs = AVal::make_func(
            &[
                (r0_a, AVal::int(100)),
                (r1, AVal::int(200)),
                (AVal::int(9), AVal::int(300)),
            ],
            &shapes,
            &bump,
            span,
        )
        .unwrap();
        let rem_hit = AVal::canonicalize_sorted_unique_set(bump.alloc_slice_copy(&[r0_b]), &bump);
        let without_hit = f_recs.func_without(rem_hit, &shapes, &bump, span).unwrap();
        assert!(without_hit.get_opt(r0_a, &shapes, span).unwrap().is_none());
        assert!(
            without_hit
                .apply_fast(r1, &shapes, span)
                .unwrap()
                .eq_val(AVal::int(200), &shapes)
        );
        let r_miss = AVal::make_record_with_shape(rec_shape, &[AVal::int(99), AVal::int(1)], &bump);
        let rem_miss =
            AVal::canonicalize_sorted_unique_set(bump.alloc_slice_copy(&[r_miss]), &bump);
        let without_miss = f_recs.func_without(rem_miss, &shapes, &bump, span).unwrap();
        assert!(without_miss.bitwise_eq(f_recs));
        let rem_multi =
            AVal::canonicalize_sorted_unique_set(bump.alloc_slice_copy(&[r0_a, r1]), &bump);
        let without_multi = f_recs
            .func_without(rem_multi, &shapes, &bump, span)
            .unwrap();
        assert!(
            without_multi
                .get_opt(r0_a, &shapes, span)
                .unwrap()
                .is_none()
        );
        assert!(
            without_multi
                .apply_fast(AVal::int(9), &shapes, span)
                .unwrap()
                .eq_val(AVal::int(300), &shapes)
        );

        // 3. fingerprint128_aval_nosym parity vs cold path on nested TAG_FUNC with record keys and LazySet.
        let mut h_cold = FastHasher128::new();
        feed_fp_nosym_cold(f_recs, &shapes, &mut h_cold).unwrap();
        assert_eq!(
            fingerprint128_aval_nosym(f_recs, &shapes).unwrap(),
            h_cold.finish()
        );
        let f_with_lazy_val = AVal::make_func(
            &[(r0_a, lazy_union), (r1, AVal::int(5))],
            &shapes,
            &bump,
            span,
        )
        .unwrap();
        let mut h_lazy_cold = FastHasher128::new();
        feed_fp_nosym_cold(f_with_lazy_val, &shapes, &mut h_lazy_cold).unwrap();
        assert_eq!(
            fingerprint128_aval_nosym(f_with_lazy_val, &shapes).unwrap(),
            h_lazy_cold.finish()
        );

        // 4. fingerprint128_aval_id_fast / sym_fast / dense_atom_func_multi_perm bit-exact parity.
        let id_perm = Perm::identity(4);
        let swap01 = Perm::from_mapping(vec![a1, a0, a2, AtomId(3)]);
        let rot012 = Perm::from_mapping(vec![a1, a2, a0, AtomId(3)]);
        let perms = [id_perm.clone(), swap01.clone(), rot012.clone()];
        let msg_set = AVal::make_set(
            &[
                AVal::make_record_with_shape(rec_shape, &[AVal::atom(a0), AVal::int(1)], &bump),
                AVal::make_record_with_shape(rec_shape, &[AVal::atom(a2), AVal::int(2)], &bump),
            ],
            &shapes,
            &bump,
            span,
        )
        .unwrap();
        let mixed_dense_atom = AVal::make_func(
            &[
                (
                    AVal::atom(a0),
                    AVal::make_seq(&[AVal::int(1), AVal::int(2)], &bump),
                ), // has_no_atoms
                (AVal::atom(a1), AVal::atom(a2)), // immediate atom
                (AVal::atom(a2), msg_set),        // nested record set with atoms
            ],
            &shapes,
            &bump,
            span,
        )
        .unwrap();
        assert!(mixed_dense_atom.is_dense_atom_func());
        for probe in [
            AVal::int(5),
            AVal::atom(a1),
            msg_set,
            mixed_dense_atom,
            f_with_lazy_val,
        ] {
            assert_eq!(
                fingerprint128_aval_id_fast(probe, &shapes).unwrap(),
                fingerprint128_aval(probe, &shapes, None).unwrap()
            );
            for p in &perms {
                assert_eq!(
                    fingerprint128_aval_sym_fast(probe, &shapes, p, p.len() > 64).unwrap(),
                    fingerprint128_aval(probe, &shapes, Some(p)).unwrap()
                );
            }
        }
        let active = [0u16, 1u16, 2u16];
        let mut out_fps = [0u128; 3];
        assert!(
            fingerprint128_dense_atom_func_multi_perm(
                mixed_dense_atom,
                &shapes,
                &perms,
                &active,
                true,
                false,
                &mut out_fps,
            )
            .unwrap()
        );
        for (ai, &p_idx) in active.iter().enumerate() {
            assert_eq!(
                out_fps[ai],
                fingerprint128_aval(mixed_dense_atom, &shapes, Some(&perms[usize::from(p_idx)]))
                    .unwrap()
            );
        }
        // Also verify fallback when active.len() < 2 or value is not TAG_DENSE_ATOM_FUNC.
        assert!(
            !fingerprint128_dense_atom_func_multi_perm(
                mixed_dense_atom,
                &shapes,
                &perms,
                &[0u16],
                true,
                false,
                &mut out_fps[..1],
            )
            .unwrap()
        );
        assert!(
            !fingerprint128_dense_atom_func_multi_perm(
                f_recs,
                &shapes,
                &perms,
                &active,
                true,
                false,
                &mut out_fps,
            )
            .unwrap()
        );
        // Verify LazySet element inside dense_atom_func handles finite (canon) & infinite (error) identically.
        let dense_with_lazy = AVal::make_func(
            &[(AVal::atom(a0), lazy_union), (AVal::atom(a1), AVal::int(2))],
            &shapes,
            &bump,
            span,
        )
        .unwrap();
        assert!(
            fingerprint128_dense_atom_func_multi_perm(
                dense_with_lazy,
                &shapes,
                &perms,
                &active,
                true,
                false,
                &mut out_fps,
            )
            .unwrap()
        );
        for (ai, &p_idx) in active.iter().enumerate() {
            assert_eq!(
                out_fps[ai],
                fingerprint128_aval(dense_with_lazy, &shapes, Some(&perms[usize::from(p_idx)]))
                    .unwrap()
            );
        }
        let inf_lazy = {
            let lz = bump.alloc_one(ALazySet::Builtin(BuiltinSet::Nat));
            AVal::lazy_set_ptr(lz, false)
        };
        let dense_with_inf = AVal::make_func(
            &[(AVal::atom(a0), inf_lazy), (AVal::atom(a1), AVal::int(1))],
            &shapes,
            &bump,
            span,
        )
        .unwrap();
        assert!(
            fingerprint128_dense_atom_func_multi_perm(
                dense_with_inf,
                &shapes,
                &perms,
                &active,
                true,
                false,
                &mut out_fps,
            )
            .is_err()
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn package1_bump_lazy_set_func_set_and_perm_edge_cases() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let shapes = ShapeTable::with_static_shapes(4, &[&[fa], &[fa, fb]]);
        let sp = Span::default();

        // 1. Bump::used_bytes(), FrozenArena multi-chunk drop + Send/Sync handoff, BumpVec alignment.
        let bump_alloc = Bump::new();
        let expected_alloc_bytes = {
            assert_eq!(bump_alloc.used_bytes(), 0);
            assert!(bump_alloc.allocated_bytes() >= 64 * 1024);
            let first_slice = bump_alloc.alloc_slice_copy(&[1u64, 2, 3, 4]);
            assert_eq!(first_slice.len(), 4);
            assert_eq!(bump_alloc.used_bytes(), 32);
            let _big_slice = bump_alloc.alloc_mut_slice_fill(20_000, AVal::int(7));
            assert!(bump_alloc.used_bytes() > 64 * 1024);
            assert!(bump_alloc.allocated_bytes() >= bump_alloc.used_bytes());

            // Trigger BumpVec reallocation across multiple growth steps with 8-byte aligned elements.
            let mut bvec: BumpVec<'_, u64> = BumpVec::new(&bump_alloc);
            for i in 0u64..128 {
                bvec.push(i);
            }
            let bslice = bvec.into_slice();
            assert_eq!(bslice.len(), 128);
            assert_eq!(bslice.as_ptr().cast::<u64>().align_offset(8), 0);
            for (idx, &v) in bslice.iter().enumerate() {
                assert_eq!(v, idx as u64);
            }
            bump_alloc.allocated_bytes()
        };

        // Send FrozenArena across a thread boundary and round-trip + drop safely.
        let frozen_bump = bump_alloc.into_frozen();
        assert_eq!(frozen_bump.allocated_bytes(), expected_alloc_bytes);
        let handle = std::thread::spawn(move || {
            let round_tripped = Bump::from_frozen(frozen_bump);
            assert_eq!(round_tripped.allocated_bytes(), expected_alloc_bytes);
            let s = round_tripped.alloc_slice_copy(&[11i64, 22]);
            s[0] + s[1]
        });
        assert_eq!(handle.join().unwrap(), 33);

        // 2. Immortal-to-immortal & safe clone_in must allocate independent copies in dst arena,
        // and non-immortal child inside imm must NOT set FLAG_IMMORTAL even for clone_in_borrowing_immortal.
        let imm1 = Bump::new_immortal();
        let imm2 = Bump::new_immortal();
        let used2_before = imm2.used_bytes();
        let in_imm1 =
            AVal::from_seq_slice(imm1.alloc_slice_copy(&[AVal::int(5), AVal::int(9)]), true);
        let in_imm2 = in_imm1.clone_in(&imm2);
        assert!(
            imm2.used_bytes() > used2_before,
            "immortal dst must clone rather than aliasing imm1"
        );
        assert_ne!(
            in_imm2.as_aval_slice().as_ptr(),
            in_imm1.as_aval_slice().as_ptr()
        );
        let safe_non_imm = Bump::new();
        let safe_clone = in_imm1.clone_in(&safe_non_imm);
        assert_ne!(
            safe_clone.as_aval_slice().as_ptr(),
            in_imm1.as_aval_slice().as_ptr(),
            "safe clone_in must copy even from immortal src to non-immortal dst"
        );
        let imm_ref_arena = Bump::new_immortal();
        let short_tmp = Bump::new();
        let child_in_tmp =
            AVal::from_seq_slice(short_tmp.alloc_slice_copy(&[AVal::int(77)]), false);
        let nested_in_imm = AVal::make_seq(&[child_in_tmp], &imm_ref_arena);
        assert!(
            !nested_in_imm.is_immortal(),
            "outer container in immortal arena holding non-immortal child must NOT carry FLAG_IMMORTAL"
        );
        // SAFETY: safe_non_imm and short_tmp outlive borrowed_clone here; verify non-immortal child WAS cloned.
        let borrowed_clone = unsafe { nested_in_imm.clone_in_borrowing_immortal(&safe_non_imm) };
        let val_imm2 = in_imm2.to_value(&shapes);
        drop(imm1);
        drop(short_tmp);
        assert_eq!(
            val_imm2,
            Value::Seq(Arc::from([Value::Int(5), Value::Int(9)]))
        );
        assert_eq!(
            safe_clone.to_value(&shapes),
            Value::Seq(Arc::from([Value::Int(5), Value::Int(9)]))
        );
        assert_eq!(
            borrowed_clone.to_value(&shapes),
            Value::Seq(Arc::from([Value::Seq(Arc::from([Value::Int(77)]))]))
        );

        let bump = Bump::new();
        // 3. 64-element contiguous atom func and 0..=63 int range (u64::MAX mask / 64 count).
        let pairs_64: Vec<(AVal<'_>, AVal<'_>)> = (0u16..64)
            .map(|i| (AVal::atom(AtomId(i)), AVal::int(i64::from(i) * 2)))
            .collect();
        let dense64 = AVal::make_func(&pairs_64, &shapes, &bump, sp).unwrap();
        assert_eq!(dense64.tag(), TAG_DENSE_ATOM_FUNC);
        assert_eq!(dense64.aux(), 0);
        assert!(
            dense64
                .apply_fast(AVal::atom(AtomId(63)), &shapes, sp)
                .unwrap()
                .eq_val(AVal::int(126), &shapes)
        );
        // Non-contiguous gap at 64 must not collapse to TAG_DENSE_ATOM_FUNC.
        let mut pairs_gap = pairs_64.clone();
        pairs_gap.pop();
        pairs_gap.push((AVal::atom(AtomId(65)), AVal::int(999)));
        let non_dense = AVal::make_func(&pairs_gap, &shapes, &bump, sp).unwrap();
        assert_ne!(non_dense.tag(), TAG_DENSE_ATOM_FUNC);

        let ints_64: Vec<AVal<'_>> = (0i64..64).map(AVal::int).collect();
        let set_64 = AVal::make_set(&ints_64, &shapes, &bump, sp).unwrap();
        assert_eq!(set_64.tag(), TAG_INT_SET);
        assert_eq!(set_64.payload, u64::MAX);
        assert_eq!(
            set_64.try_as_int_range(),
            Some((0, 63)),
            "all-ones 64-bit mask must still form contiguous 0..63 range"
        );
        let ints_gap: Vec<AVal<'_>> = (0i64..63)
            .chain(std::iter::once(64))
            .map(AVal::int)
            .collect();
        let set_gap = AVal::make_set(&ints_gap, &shapes, &bump, sp).unwrap();
        assert_eq!(set_gap.try_as_int_range(), None);

        // 4. Nested FLAG_HAS_LAZY_SET propagation, finite canonicalization, EXCEPT, and FuncSet lookup.
        let subset_one = AVal::lazy_set_ptr(
            bump.alloc_one(ALazySet::Subset(AVal::int_set(0b10))), // {1} -> {{}, {1}}
            true,
        );
        let tup_with_lazy = AVal::from_seq_slice(bump.alloc_slice_copy(&[subset_one]), false);
        assert!(tup_with_lazy.has_lazy_set());
        let tup_explicit = AVal::from_seq_slice(
            bump.alloc_slice_copy(&[AVal::make_set(
                &[AVal::empty_set(), AVal::int_set(0b10)],
                &shapes,
                &bump,
                sp,
            )
            .unwrap()]),
            false,
        );
        assert!(!tup_explicit.has_lazy_set());
        assert!(tup_with_lazy.eq_val(tup_explicit, &shapes));
        assert_eq!(
            fingerprint128_aval_nosym(tup_with_lazy, &shapes).unwrap(),
            fingerprint128_aval_nosym(tup_explicit, &shapes).unwrap(),
            "nested finite LazySet must hash identically to its canonical expansion"
        );

        let f_lazy =
            AVal::make_func(&[(tup_with_lazy, AVal::int(10))], &shapes, &bump, sp).unwrap();
        assert!(
            f_lazy
                .apply_fast(tup_explicit, &shapes, sp)
                .unwrap()
                .eq_val(AVal::int(10), &shapes)
        );
        let f_lazy_upd = f_lazy
            .except_path(
                &[ExceptStepVal::Key(tup_explicit)],
                |_| Ok(AVal::int(20)),
                &shapes,
                &bump,
                sp,
            )
            .unwrap();
        assert!(
            f_lazy_upd
                .apply_fast(tup_with_lazy, &shapes, sp)
                .unwrap()
                .eq_val(AVal::int(20), &shapes)
        );

        // Nested infinite LazySet keys (e.g. <<Nat>>) with distinct allocations must match via eq_val.
        let nat1 = AVal::make_builtin_set(BuiltinSet::Nat, &bump);
        let nat2 = AVal::make_builtin_set(BuiltinSet::Nat, &bump);
        let int_set_all = AVal::make_builtin_set(BuiltinSet::Int, &bump);
        let k_nat1 = AVal::from_seq_slice(bump.alloc_slice_copy(&[nat1]), false);
        let k_nat2 = AVal::from_seq_slice(bump.alloc_slice_copy(&[nat2]), false);
        let k_int = AVal::from_seq_slice(bump.alloc_slice_copy(&[int_set_all]), false);
        let k_pair =
            AVal::from_seq_slice(bump.alloc_slice_copy(&[AVal::int(0), AVal::int(0)]), false);
        assert!(matches!(
            AVal::make_set(&[k_nat2, AVal::int(0)], &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let f_nat_key = AVal::make_func(
            &[(k_nat1, AVal::int(1)), (k_pair, AVal::int(2))],
            &shapes,
            &bump,
            sp,
        )
        .unwrap();
        assert!(f_nat_key.has_lazy_set());
        let dom_with_nat = AVal::make_set(&[k_nat2, k_pair], &shapes, &bump, sp).unwrap();
        let fset_nat = AVal::make_func_set(dom_with_nat, AVal::int_set(0b111), &shapes, &bump);
        assert!(
            fset_nat
                .contains_fast(f_nat_key, &shapes, &bump, sp)
                .unwrap()
        );
        let dom_with_int = AVal::make_set(&[k_int, k_pair], &shapes, &bump, sp).unwrap();
        let fset_int = AVal::make_func_set(dom_with_int, AVal::int_set(0b111), &shapes, &bump);
        assert!(
            !fset_int
                .contains_fast(f_nat_key, &shapes, &bump, sp)
                .unwrap()
        );

        // 5. is_empty_set / make_func_set with Subset, Seq, and multi-shape Diff/RecordSet.
        let subset_empty =
            AVal::lazy_set_ptr(bump.alloc_one(ALazySet::Subset(AVal::empty_set())), true);
        let seq_empty = AVal::lazy_set_ptr(bump.alloc_one(ALazySet::Seq(AVal::empty_set())), false);
        assert!(!subset_empty.is_empty_set(&shapes));
        assert!(!seq_empty.is_empty_set(&shapes));
        let fs_nonempty = AVal::make_func_set(subset_empty, AVal::int_set(0b1), &shapes, &bump);
        assert!(!fs_nonempty.is_empty_set(&shapes));
        let fs_empty = AVal::make_func_set(subset_empty, AVal::empty_set(), &shapes, &bump);
        assert!(fs_empty.is_empty_set(&shapes));

        let rec_a = AVal::make_record_with_shape(ShapeId(0), &[AVal::int(1)], &bump);
        let rec_ab = AVal::make_record_with_shape(ShapeId(1), &[AVal::int(1), AVal::int(2)], &bump);
        let multi_rec_set = AVal::make_set(&[rec_a, rec_ab], &shapes, &bump, sp).unwrap();
        let diff_nonempty = AVal::lazy_set_ptr(
            bump.alloc_one(ALazySet::Diff(
                multi_rec_set,
                AVal::make_set(&[rec_a], &shapes, &bump, sp).unwrap(),
            )),
            true,
        );
        let diff_empty = AVal::lazy_set_ptr(
            bump.alloc_one(ALazySet::Diff(multi_rec_set, multi_rec_set)),
            true,
        );
        assert!(!diff_nonempty.is_empty_set(&shapes));
        assert!(diff_empty.is_empty_set(&shapes));
        assert!(
            !AVal::make_func_set(diff_empty, AVal::empty_set(), &shapes, &bump)
                .is_empty_set(&shapes)
        );
        assert!(
            AVal::make_func_set(diff_nonempty, AVal::empty_set(), &shapes, &bump)
                .is_empty_set(&shapes)
        );

        // 6. atom_set(1) hash parity between None and Perm::identity(65), plus high-atom mapping.
        let as_zero = AVal::atom_set(1);
        let id_65 = Perm::identity(65);
        assert_eq!(
            fingerprint128_aval(as_zero, &shapes, None).unwrap(),
            fingerprint128_aval(as_zero, &shapes, Some(&id_65)).unwrap(),
            "identity perm of len > 64 must preserve compact 0x105 atom set hash"
        );
        let mut swap_65 = (0u16..65).map(AtomId).collect::<Vec<_>>();
        swap_65.swap(0, 64);
        let perm_swap_65 = Perm::from_mapping(swap_65);
        let expected_64 = AVal::make_set(&[AVal::atom(AtomId(64))], &shapes, &bump, sp).unwrap();
        assert_eq!(
            fingerprint128_aval(as_zero, &shapes, Some(&perm_swap_65)).unwrap(),
            fingerprint128_aval(expected_64, &shapes, None).unwrap(),
        );
        assert_eq!(
            fingerprint128_aval(expected_64, &shapes, Some(&perm_swap_65)).unwrap(),
            fingerprint128_aval(as_zero, &shapes, None).unwrap(),
            "reverse swap(64 -> 0) must collapse TAG_SET into TAG_ATOM_SET hash (0x105)"
        );

        // 7. DenseIntFunc anchored at i64::MAX must not overflow domain() or func_set_contains().
        let df_max = AVal::dense_int_func(i64::MAX, bump.alloc_slice_copy(&[AVal::int(42)]), &bump);
        assert!(df_max.domain(&shapes, &bump, sp).unwrap().eq_val(
            AVal::make_set(&[AVal::int(i64::MAX)], &shapes, &bump, sp).unwrap(),
            &shapes
        ));
        let dom_max = AVal::make_set(&[AVal::int(i64::MAX)], &shapes, &bump, sp).unwrap();
        let fs_max = AVal::make_func_set(
            dom_max,
            AVal::make_set(&[AVal::int(42)], &shapes, &bump, sp).unwrap(),
            &shapes,
            &bump,
        );
        assert!(fs_max.contains_fast(df_max, &shapes, &bump, sp).unwrap());
        let fs_max_miss = AVal::make_func_set(
            dom_max,
            AVal::make_set(&[AVal::int(99)], &shapes, &bump, sp).unwrap(),
            &shapes,
            &bump,
        );
        assert!(
            !fs_max_miss
                .contains_fast(df_max, &shapes, &bump, sp)
                .unwrap()
        );

        // 8. contains_fast (>8 elems), union_singleton, eq_val, and nosym fp128 with nested LazySet.
        let mut nine_items: Vec<AVal<'_>> = (0..8)
            .map(|i| AVal::make_record_with_shape(ShapeId(0), &[AVal::int(i)], &bump))
            .collect();
        let exp_rec = AVal::make_record_with_shape(
            ShapeId(0),
            &[AVal::make_set(
                &[AVal::empty_set(), AVal::int_set(0b10)],
                &shapes,
                &bump,
                sp,
            )
            .unwrap()],
            &bump,
        );
        nine_items.push(exp_rec);
        let large_rec_set = AVal::make_set(&nine_items, &shapes, &bump, sp).unwrap();
        let lazy_rec = AVal::make_record_with_shape(ShapeId(0), &[subset_one], &bump);
        assert!(
            large_rec_set
                .contains_fast(lazy_rec, &shapes, &bump, sp)
                .unwrap(),
            "contains_fast >8 elements must match record containing nested finite LazySet"
        );
        let singleton_exp = AVal::make_set(&[exp_rec], &shapes, &bump, sp).unwrap();
        let unioned_lazy = singleton_exp
            .union_singleton(lazy_rec, &shapes, &bump, sp)
            .unwrap();
        assert_eq!(unioned_lazy.cardinality(&shapes, &bump, sp).unwrap(), 1);

        let rec_seq = AVal::make_record_with_shape(ShapeId(0), &[AVal::empty_seq()], &bump);
        let lhs_u = AVal::make_set(&[rec_seq], &shapes, &bump, sp)
            .unwrap()
            .union_singleton(lazy_rec, &shapes, &bump, sp)
            .unwrap();
        let rhs_u = AVal::make_set(&[rec_seq, exp_rec], &shapes, &bump, sp).unwrap();
        assert!(lhs_u.eq_val(rhs_u, &shapes));
        assert_eq!(
            fingerprint128_aval_nosym(lhs_u, &shapes).unwrap(),
            fingerprint128_aval_nosym(rhs_u, &shapes).unwrap(),
        );

        // 9. is_empty_set on over-cap SUBSET diff must NOT return true or mark FuncSet finite.
        let big_subset = AVal::lazy_set_ptr(
            bump.alloc_one(ALazySet::Subset(AVal::make_int_range(1, 25, &bump))),
            true,
        );
        let non_empty_diff = AVal::lazy_set_ptr(
            bump.alloc_one(ALazySet::Diff(big_subset, AVal::empty_set())),
            true,
        );
        assert!(!non_empty_diff.is_empty_set(&shapes));
        let fs_big = AVal::make_func_set(
            non_empty_diff,
            AVal::make_builtin_set(BuiltinSet::Nat, &bump),
            &shapes,
            &bump,
        );
        assert!(!fs_big.is_finite());
    }

    #[test]
    #[should_panic(expected = "Cannot reset an immortal Bump arena")]
    fn resetting_immortal_bump_panics() {
        let mut imm = Bump::new_immortal();
        imm.reset();
    }

    #[test]
    #[should_panic(expected = "alloc_from_iter_len iterator yielded fewer elements than declared")]
    fn alloc_from_iter_len_underflow_panics() {
        let bump = Bump::new();
        let _ = bump.alloc_from_iter_len(3, [1u64, 2u64]);
    }

    #[test]
    #[should_panic(expected = "Cannot reclaim an immortal FrozenArena")]
    fn from_frozen_immortal_panics() {
        let imm = Bump::new_immortal().into_frozen();
        let _ = Bump::from_frozen(imm);
    }

    #[test]
    #[should_panic(expected = "duplicate static record shape in ShapeTable")]
    fn duplicate_static_shape_panics() {
        let f = [StrId(0), StrId(1)];
        let _ = ShapeTable::with_static_shapes(2, &[&f, &f]);
    }

    #[test]
    fn aval_lazy_set_tlc_parity_semantics() {
        let shapes = ShapeTable::with_static_shapes(1, &[]);
        let bump = Bump::new();
        let sp = Span::default();
        let sa = AVal::str_id(StrId(0));
        let nat = AVal::make_builtin_set(BuiltinSet::Nat, &bump);
        let int_s = AVal::make_builtin_set(BuiltinSet::Int, &bump);
        let empty = AVal::empty_set();
        let sub_int = AVal::make_subset(int_s, &bump);

        assert!(matches!(
            sub_int
                .contains_fast(nat, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            sub_int
                .contains_fast(AVal::int(42), &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));

        let nat_or_a = nat
            .union(
                AVal::make_set(&[sa], &shapes, &bump, sp).unwrap(),
                &shapes,
                &bump,
                sp,
            )
            .unwrap();
        assert!(nat_or_a.contains_fast(sa, &shapes, &bump, sp).unwrap());

        let nat_or_one = nat.union(AVal::int_set(0b10), &shapes, &bump, sp).unwrap();
        assert!(matches!(
            nat_or_one
                .contains_fast(sa, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));

        let empty_cross_nat = AVal::make_cross(&[empty, nat], &bump, sp).unwrap();
        let nat_cross_empty = AVal::make_cross(&[nat, empty], &bump, sp).unwrap();
        assert!(matches!(
            empty_cross_nat
                .cardinality(&shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            nat_cross_empty
                .cardinality(&shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        let fs_nat_empty = AVal::make_func_set(nat, empty, &shapes, &bump);
        let fs_empty_nat = AVal::make_func_set(empty, nat, &shapes, &bump);
        let single_empty_seq = AVal::make_set(&[AVal::empty_seq()], &shapes, &bump, sp).unwrap();
        assert!(matches!(
            fs_nat_empty.tla_eq(empty, &shapes, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            fs_empty_nat
                .tla_eq(single_empty_seq, &shapes, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            nat.tla_eq(empty, &shapes, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(!nat.tla_eq(int_s, &shapes, sp).unwrap());
        assert!(nat.tla_eq(nat, &shapes, sp).unwrap());
        assert!(empty_cross_nat.tla_eq(empty, &shapes, sp).unwrap());
        assert!(matches!(
            nat_cross_empty.tla_eq(empty, &shapes, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn aval_nested_lazy_set_tlc_parity() {
        let shapes = ShapeTable::with_static_shapes(1, &[]);
        let bump = Bump::new();
        let sp = Span::default();
        let nat = AVal::make_builtin_set(BuiltinSet::Nat, &bump);
        let empty = AVal::empty_set();
        let fs_nat_empty = AVal::make_func_set(nat, empty, &shapes, &bump);

        // Nested finite & infinite LazySet membership, cardinality, Func domain/apply, and equality.
        let one = AVal::make_set(&[AVal::int(1)], &shapes, &bump, sp).unwrap();
        let lazy_subset_one = AVal::lazy_set_ptr(bump.alloc_one(ALazySet::Subset(one)), true);
        let explicit_subset_one =
            AVal::make_set(&[AVal::empty_set(), one], &shapes, &bump, sp).unwrap();
        let outer_explicit = AVal::make_set(&[explicit_subset_one], &shapes, &bump, sp).unwrap();
        assert!(
            outer_explicit
                .contains_fast(lazy_subset_one, &shapes, &bump, sp)
                .unwrap(),
            "SUBSET one must match explicit subset in set"
        );

        let tuple_lazy = AVal::make_seq(&[lazy_subset_one], &bump);
        let tuple_explicit = AVal::make_seq(&[explicit_subset_one], &bump);
        let outer_tuple_set = AVal::make_set(&[tuple_explicit], &shapes, &bump, sp).unwrap();
        assert!(
            outer_tuple_set
                .contains_fast(tuple_lazy, &shapes, &bump, sp)
                .unwrap(),
            "tuple carrying SUBSET one must match explicit tuple in set"
        );

        let tuple_range = AVal::make_seq(
            &[AVal::make_set(&[AVal::make_int_range(1, 2, &bump)], &shapes, &bump, sp).unwrap()],
            &bump,
        );
        let deduped = AVal::make_set(
            &[tuple_explicit, tuple_range, tuple_lazy],
            &shapes,
            &bump,
            sp,
        )
        .unwrap();
        assert_eq!(deduped.cardinality(&shapes, &bump, sp).unwrap(), 2);

        let func_key_lazy = AVal::make_seq(&[one, lazy_subset_one], &bump);
        let func_key_exp = AVal::make_seq(&[one, explicit_subset_one], &bump);
        let func_val =
            AVal::make_func(&[(func_key_lazy, AVal::int(1))], &shapes, &bump, sp).unwrap();
        let func_dom = func_val.domain(&shapes, &bump, sp).unwrap();
        assert!(
            func_dom
                .contains_fast(func_key_exp, &shapes, &bump, sp)
                .unwrap()
        );
        assert!(
            func_dom
                .contains_fast(func_key_lazy, &shapes, &bump, sp)
                .unwrap()
        );
        assert!(
            func_val
                .apply_fast(func_key_exp, &shapes, sp)
                .unwrap()
                .eq_val(AVal::int(1), &shapes)
        );

        let finite_with_empty = AVal::make_set(
            &[AVal::make_int_range(1, 9, &bump), AVal::empty_set()],
            &shapes,
            &bump,
            sp,
        )
        .unwrap();
        assert!(matches!(
            finite_with_empty
                .contains_fast(fs_nat_empty, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn aval_alloc_cell_multiword_and_infinite_eq_parity() {
        #[derive(Copy, Clone, Debug, PartialEq, Eq)]
        struct TwoWords(u64, u64);

        let bump = Bump::new();
        let c1 = bump.alloc_cell(TwoWords(11, 22));
        let c2 = bump.alloc_cell(TwoWords(33, 44));
        c2.set(TwoWords(55, 66));
        assert_eq!(
            c1.get(),
            TwoWords(11, 22),
            "M9: consecutive multi-word alloc_cell must not alias"
        );
        assert_eq!(c2.get(), TwoWords(55, 66));

        let shapes = ShapeTable::with_static_shapes(1, &[]);
        let sp = Span::default();
        let nat = AVal::make_builtin_set(BuiltinSet::Nat, &bump);
        let int_s = AVal::make_builtin_set(BuiltinSet::Int, &bump);
        assert!(matches!(
            nat.tla_eq(AVal::int(1), &shapes, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            AVal::int(1).tla_eq(nat, &shapes, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(nat.tla_eq(nat, &shapes, sp).unwrap());
        assert!(!nat.tla_eq(int_s, &shapes, sp).unwrap());

        assert!(matches!(
            nat.eq_scalar(AVal::int(1), &shapes, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(AVal::int(1).eq_scalar(AVal::int(1), &shapes, sp).unwrap());
        assert!(!AVal::int(2).eq_scalar(AVal::int(1), &shapes, sp).unwrap());
        let fin_sub = AVal::make_subset(AVal::int_set(2), &bump);
        assert!(!fin_sub.eq_scalar(AVal::int(1), &shapes, sp).unwrap());
    }

    #[test]
    fn aval_lazy_set_eq_and_contains_parity() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let s0 = intern.intern_str("s0");
        let shapes = ShapeTable::with_static_shapes(1, &[&[fa]]);
        let bump = Bump::new();
        let sp = Span::default();

        let nat = AVal::make_builtin_set(BuiltinSet::Nat, &bump);
        let int_s = AVal::make_builtin_set(BuiltinSet::Int, &bump);
        let empty = AVal::empty_set();
        let one_set = AVal::int_set(1u64 << 1);

        let nat_union_one = AVal::lazy_set_ptr(
            bump.alloc_one(ALazySet::Union(bump.alloc_slice_copy(&[nat, one_set]))),
            false,
        );
        // Same-pointer LET S == Nat \cup {1} IN S = S must reject infinite set like TLC.
        assert!(matches!(
            nat_union_one
                .tla_eq(nat_union_one, &shapes, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        let nat_x_int = AVal::make_cross(&[nat, int_s], &bump, sp).unwrap();
        assert!(matches!(
            nat_x_int
                .tla_eq(AVal::int(42), &shapes, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        let empty_x_nat = AVal::make_cross(&[empty, nat], &bump, sp).unwrap();
        assert!(matches!(
            empty_x_nat
                .tla_eq(AVal::int(42), &shapes, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(empty_x_nat.tla_eq(empty, &shapes, sp).unwrap());

        let sub_one = AVal::make_subset(one_set, &bump);
        assert!(!sub_one.tla_eq(AVal::int(42), &shapes, sp).unwrap());

        let big_sub = AVal::make_subset(AVal::make_int_range(1, 25, &bump), &bump);
        assert!(big_sub.tla_eq(big_sub, &shapes, sp).unwrap());
        assert!(matches!(
            big_sub
                .enumerate_slice(&shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // Checked mask helpers and contains_fast on IntRange, IntSet, AtomSet, StrSet.
        assert!(!nat.in_int_set_mask_checked(0, &shapes, sp).unwrap());
        assert!(matches!(
            nat.in_int_set_mask_checked(0b11, &shapes, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            nat.in_str_set_mask_checked(1u64 << s0.0, &shapes, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            nat.in_atom_set_mask_checked(1, &shapes, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            AVal::make_int_range(0, 1, &bump)
                .contains_fast(nat, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(
            !AVal::int_set(0)
                .contains_fast(nat, &shapes, &bump, sp)
                .unwrap()
        );
        assert!(matches!(
            AVal::str_set(1u64 << s0.0)
                .contains_fast(nat, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn aval_lazy_set_except_and_large_func_parity() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let shapes = ShapeTable::with_static_shapes(1, &[&[fa]]);
        let bump = Bump::new();
        let sp = Span::default();
        let nat = AVal::make_builtin_set(BuiltinSet::Nat, &bump);
        let empty = AVal::empty_set();
        let sub_one = AVal::make_subset(AVal::int_set(1u64 << 1), &bump);

        // Sequence EXCEPT with non-integer key raises TypeError on empty & non-empty sequences.
        let seq1 = AVal::from_seq_slice(bump.alloc_slice_copy(&[AVal::int(1)]), false);
        assert!(matches!(
            seq1.except_single_index(AVal::str_id(fa), |_| Ok(AVal::int(2)), &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            AVal::empty_seq()
                .except_single_index(AVal::str_id(fa), |_| Ok(AVal::int(1)), &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));

        // >6-entry TAG_FUNC: lookup, domain_contains, and EXCEPT with lazy keys.
        let set_of_empty = AVal::make_set(&[empty], &shapes, &bump, sp).unwrap();
        let pairs: Vec<(AVal<'_>, AVal<'_>)> = (0..7)
            .map(|i| {
                let k = if i == 0 {
                    set_of_empty
                } else {
                    AVal::int_set(1u64 << i)
                };
                (k, AVal::int(i))
            })
            .collect();
        let big_fn = AVal::make_func(&pairs, &shapes, &bump, sp).unwrap();
        let lazy_sub_empty = AVal::make_subset(empty, &bump);
        assert!(big_fn.domain_contains(lazy_sub_empty, &shapes, sp).unwrap());
        assert!(
            !big_fn.domain_contains(sub_one, &shapes, sp).unwrap(),
            "SUBSET {{1}} has 2 elements and must not match {{1}}"
        );
        assert_eq!(
            big_fn
                .get_opt(lazy_sub_empty, &shapes, sp)
                .unwrap()
                .unwrap()
                .as_int(sp)
                .unwrap(),
            0
        );
        let big_fn_upd = big_fn
            .except_single_index(lazy_sub_empty, |_| Ok(AVal::int(9)), &shapes, &bump, sp)
            .unwrap();
        assert_eq!(
            big_fn_upd
                .apply_fast(set_of_empty, &shapes, sp)
                .unwrap()
                .as_int(sp)
                .unwrap(),
            9
        );
        assert!(matches!(
            big_fn
                .except_single_index(nat, |_| Ok(AVal::int(9)), &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // Mismatched-tag lazy infinite key on specialized function representations.
        let dense_int = AVal::dense_int_func(0, bump.alloc_slice_copy(&[AVal::int(1)]), &bump);
        let dense_atom =
            AVal::dense_atom_func(AtomId(0), bump.alloc_slice_copy(&[AVal::int(1)]), false);
        let sparse_atom =
            AVal::sparse_atom_func(bump.alloc_slice_copy(&[(AtomId(0), AVal::int(1))]), false);
        let rec = AVal::make_record_with_shape(ShapeId(0), &[AVal::int(1)], &bump);
        for specialized in [dense_int, dense_atom, sparse_atom] {
            assert!(matches!(
                specialized
                    .domain_contains(nat, &shapes, sp)
                    .unwrap_err()
                    .kind,
                EvalErrorKind::InfiniteSet { .. }
            ));
            assert!(matches!(
                specialized
                    .except_single_index(nat, |_| Ok(AVal::int(9)), &shapes, &bump, sp)
                    .unwrap_err()
                    .kind,
                EvalErrorKind::InfiniteSet { .. }
            ));
        }
        assert!(matches!(
            rec.domain_contains(nat, &shapes, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            rec.except_single_index(nat, |_| Ok(AVal::int(9)), &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
    }

    #[test]
    fn aval_phase3_empty_cross_builtin_and_tuple_membership() {
        let shapes = ShapeTable::empty();
        let bump = Bump::with_capacity_bytes(64 * 1024);
        let sp = Span::default();
        let empty = AVal::empty_set();
        let nat = AVal::lazy_set_ptr_with_shapes(
            bump.alloc_one(ALazySet::Builtin(BuiltinSet::Nat)),
            &shapes,
            false,
        );
        let int_set = AVal::lazy_set_ptr_with_shapes(
            bump.alloc_one(ALazySet::Builtin(BuiltinSet::Int)),
            &shapes,
            false,
        );
        let str_set = AVal::lazy_set_ptr_with_shapes(
            bump.alloc_one(ALazySet::Builtin(BuiltinSet::Str)),
            &shapes,
            false,
        );
        let empty_x_nat = AVal::lazy_set_ptr_with_shapes(
            bump.alloc_one(ALazySet::Cross(bump.alloc_slice_copy(&[empty, nat]))),
            &shapes,
            false,
        );
        let nested_empty_cross = AVal::from_seq_slice(bump.alloc_slice_copy(&[empty_x_nat]), false);
        let nested_empty = AVal::from_seq_slice(bump.alloc_slice_copy(&[empty]), false);
        let deduped =
            AVal::make_set(&[nested_empty_cross, nested_empty], &shapes, &bump, sp).unwrap();
        assert_eq!(deduped.cardinality(&shapes, &bump, sp).unwrap(), 1);
        assert!(matches!(
            empty_x_nat
                .cardinality(&shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            empty_x_nat
                .tla_eq(AVal::int(42), &shapes, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        assert!(!nat.tla_eq(int_set, &shapes, sp).unwrap());
        assert!(nat.tla_eq(nat, &shapes, sp).unwrap());
        assert!(matches!(
            nat.tla_eq(str_set, &shapes, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        let tup_nat = AVal::from_seq_slice(bump.alloc_slice_copy(&[AVal::int(1), nat]), false);
        assert!(matches!(
            AVal::int_set(0b11)
                .contains_fast(tup_nat, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            AVal::make_int_range(1, 5, &bump)
                .contains_fast(tup_nat, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn aval_phase3_set_ops_func_set_and_mixed_except_tlc_parity() {
        let fa = StrId(0);
        let shapes = ShapeTable::with_static_shapes(1, &[&[fa]]);
        let bump = Bump::with_capacity_bytes(64 * 1024);
        let sp = Span::default();
        let empty = AVal::empty_set();
        let nat = AVal::lazy_set_ptr_with_shapes(
            bump.alloc_one(ALazySet::Builtin(BuiltinSet::Nat)),
            &shapes,
            false,
        );
        let seq_nat = AVal::from_seq_slice(bump.alloc_slice_copy(&[nat]), false);
        let seq1 = AVal::from_seq_slice(bump.alloc_slice_copy(&[AVal::int(1)]), false);
        let seq2 = AVal::from_seq_slice(bump.alloc_slice_copy(&[AVal::int(2)]), false);
        let fn_seq = AVal::make_func(&[(seq1, seq1), (seq2, seq2)], &shapes, &bump, sp).unwrap();
        let set_nat_2 = AVal::set_raw(bump.alloc_slice_copy(&[seq2, seq_nat]), false);
        let singleton_nat = AVal::set_raw(bump.alloc_slice_copy(&[seq_nat]), false);
        let set_1 = AVal::set_raw(bump.alloc_slice_copy(&[seq1]), false);
        let set_12 = AVal::make_set(&[seq1, seq2], &shapes, &bump, sp).unwrap();
        let func_set = AVal::lazy_set_ptr_with_shapes(
            bump.alloc_one(ALazySet::FuncSet {
                domain: set_nat_2,
                codomain: set_12,
            }),
            &shapes,
            false,
        );
        assert!(matches!(
            func_set
                .contains_fast(fn_seq, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            set_nat_2.union(set_1, &shapes, &bump, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            set_nat_2
                .intersect(set_1, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            set_nat_2
                .set_diff(set_1, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            set_nat_2
                .is_subset_of(set_1, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(
            !singleton_nat
                .is_subset_of(empty, &shapes, &bump, sp)
                .unwrap()
        );

        let nat_union = AVal::lazy_set_ptr_with_shapes(
            bump.alloc_one(ALazySet::Union(
                bump.alloc_slice_copy(&[nat, AVal::int_set(0b10)]),
            )),
            &shapes,
            false,
        );
        let seq_nat_u = AVal::from_seq_slice(bump.alloc_slice_copy(&[nat_union]), false);
        let singleton_nat_u = AVal::set_raw(bump.alloc_slice_copy(&[seq_nat_u]), false);
        assert!(matches!(
            singleton_nat_u
                .is_subset_of(singleton_nat_u, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            singleton_nat_u
                .intersect(singleton_nat_u, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            singleton_nat_u
                .set_diff(singleton_nat_u, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn aval_phase3_func_without_and_mixed_except_tlc_parity() {
        let fa = StrId(0);
        let shapes = ShapeTable::with_static_shapes(1, &[&[fa]]);
        let bump = Bump::with_capacity_bytes(64 * 1024);
        let sp = Span::default();
        let nat = AVal::lazy_set_ptr_with_shapes(
            bump.alloc_one(ALazySet::Builtin(BuiltinSet::Nat)),
            &shapes,
            false,
        );
        let seq_nat = AVal::from_seq_slice(bump.alloc_slice_copy(&[nat]), false);
        let singleton_nat = AVal::set_raw(bump.alloc_slice_copy(&[seq_nat]), false);

        let big_pairs: Vec<(AVal<'_>, AVal<'_>)> = (1..=7)
            .map(|i| {
                let s = AVal::from_seq_slice(bump.alloc_slice_copy(&[AVal::int(i)]), false);
                (s, s)
            })
            .collect();
        let big_fn = AVal::make_func(&big_pairs, &shapes, &bump, sp).unwrap();
        assert!(matches!(
            big_fn
                .func_without(singleton_nat, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let rec = AVal::make_record_with_shape(ShapeId(0), &[AVal::int(1)], &bump);
        for bad_rec_key in [
            AVal::int(42),
            nat,
            AVal::from_seq_slice(bump.alloc_slice_copy(&[nat]), false),
        ] {
            assert!(matches!(
                rec.except_single_index(bad_rec_key, |_| Ok(AVal::int(9)), &shapes, &bump, sp)
                    .unwrap_err()
                    .kind,
                EvalErrorKind::TypeError { .. }
            ));
        }

        let mixed_fn = AVal::make_func(
            &[
                (AVal::int(1), AVal::int(10)),
                (AVal::str_id(fa), AVal::int(20)),
            ],
            &shapes,
            &bump,
            sp,
        )
        .unwrap();
        assert!(matches!(
            mixed_fn
                .except_single_index(seq_nat, |_| Ok(AVal::int(2)), &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn aval_remediation_seq_except_nested_lazy_and_empty_cross_parity() {
        let fa = StrId(0);
        let shapes = ShapeTable::with_static_shapes(1, &[&[fa]]);
        let bump = Bump::new();
        let sp = Span::default();
        let nat = AVal::make_builtin_set(BuiltinSet::Nat, &bump);
        let empty = AVal::empty_set();

        // HIGH-1: except_single_field on TAG_SEQ errors instead of returning Ok(self) or skipping closure.
        let seq1 = AVal::from_seq_slice(bump.alloc_slice_copy(&[AVal::int(1)]), false);
        assert!(matches!(
            seq1.except_single_field(
                fa,
                |_| unreachable!("must not eval RHS"),
                &shapes,
                &bump,
                sp
            )
            .unwrap_err()
            .kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            AVal::empty_seq()
                .except_single_field(fa, |_| Ok(AVal::int(2)), &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));

        // HIGH-2: nested Nat inside tuple/record/set comparisons & memberships.
        let tup_1_nat = AVal::from_seq_slice(bump.alloc_slice_copy(&[AVal::int(1), nat]), false);
        let tup_2_nat = AVal::from_seq_slice(bump.alloc_slice_copy(&[AVal::int(2), nat]), false);
        let rec_a_nat = AVal::make_record_with_shape(ShapeId(0), &[nat], &bump);
        assert!(matches!(
            tup_1_nat
                .eq_scalar(AVal::int(42), &shapes, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            rec_a_nat
                .eq_scalar(AVal::int(42), &shapes, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(!tup_1_nat.tla_eq(tup_2_nat, &shapes, sp).unwrap());

        let set_single_tup_nat = AVal::set_raw(
            bump.alloc_slice_copy(&[AVal::from_seq_slice(bump.alloc_slice_copy(&[nat]), false)]),
            false,
        );
        let set_01 = AVal::int_set(0b11);
        let set_0 = AVal::int_set(0b1);
        assert!(!set_single_tup_nat.tla_eq(set_01, &shapes, sp).unwrap());
        assert!(matches!(
            set_single_tup_nat
                .tla_eq(set_0, &shapes, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // M_ir_4: empty cross ({} \X Nat) inside container must NOT be treated as infinite.
        let empty_x_nat = AVal::make_cross(&[empty, nat], &bump, sp).unwrap();
        let tup_empty_cross = AVal::from_seq_slice(bump.alloc_slice_copy(&[empty_x_nat]), false);
        assert!(!tup_empty_cross.contains_infinite_lazy_set(&shapes));
        assert!(
            !tup_empty_cross
                .in_int_set_mask_checked(0b11, &shapes, sp)
                .unwrap()
        );

        // MEDIUM-2: ({} \X Nat) \cap ({} \X Nat) = {} succeeds, while SUBSET ({} \X Nat) errors.
        let cap = empty_x_nat
            .intersect(empty_x_nat, &shapes, &bump, sp)
            .unwrap();
        assert!(cap.tla_eq(empty, &shapes, sp).unwrap());
        let sub_empty_x = AVal::make_subset(empty_x_nat, &bump);
        assert!(matches!(
            sub_empty_x
                .enumerate_slice(&shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn aval_isfiniteset_and_set_of_nat_parity() {
        let shapes = ShapeTable::empty();
        let bump = Bump::new();
        let sp = Span::default();
        let nat1 = AVal::make_builtin_set(BuiltinSet::Nat, &bump);
        let nat2 = AVal::make_builtin_set(BuiltinSet::Nat, &bump);
        let int_set = AVal::make_builtin_set(BuiltinSet::Int, &bump);
        let str_set = AVal::make_builtin_set(BuiltinSet::Str, &bump);
        let one = AVal::int_set(0b10);

        let nat_cap_str = nat1.intersect(str_set, &shapes, &bump, sp).unwrap();
        let nat_cap_int = nat1.intersect(int_set, &shapes, &bump, sp).unwrap();
        let nat_diff_int = nat1.set_diff(int_set, &shapes, &bump, sp).unwrap();
        let nat_diff_one = nat1.set_diff(one, &shapes, &bump, sp).unwrap();
        let one_diff_nat = one.set_diff(nat1, &shapes, &bump, sp).unwrap();
        let nat_cap_one = nat1.intersect(one, &shapes, &bump, sp).unwrap();
        assert!(matches!(
            nat_cap_str.is_finite_set(&shapes, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            nat_cap_int.is_finite_set(&shapes, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            nat_diff_int.is_finite_set(&shapes, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(!nat_diff_one.is_finite_set(&shapes, sp).unwrap());
        assert!(one_diff_nat.is_finite_set(&shapes, sp).unwrap());
        assert!(nat_cap_one.is_finite_set(&shapes, sp).unwrap());

        let set_nat1 = AVal::make_set(&[nat1], &shapes, &bump, sp).unwrap();
        let set_nat2 = AVal::make_set(&[nat2], &shapes, &bump, sp).unwrap();
        let set_int = AVal::make_set(&[int_set], &shapes, &bump, sp).unwrap();
        assert!(set_nat1.tla_eq(set_nat2, &shapes, sp).unwrap());
        assert!(!set_nat1.tla_eq(set_int, &shapes, sp).unwrap());
        assert_eq!(set_nat1.cardinality(&shapes, &bump, sp).unwrap(), 1);
        assert!(set_nat1.contains_fast(nat2, &shapes, &bump, sp).unwrap());
        let union_nat = set_nat1.big_union(&shapes, &bump, sp).unwrap();
        assert!(
            union_nat
                .contains_fast(AVal::int(1), &shapes, &bump, sp)
                .unwrap()
        );
        let fn_nat = AVal::make_func(&[(nat1, AVal::int(1))], &shapes, &bump, sp).unwrap();
        assert_eq!(
            fn_nat
                .apply_fast(nat2, &shapes, sp)
                .unwrap()
                .as_int(sp)
                .unwrap(),
            1
        );
        assert!(matches!(
            AVal::make_set(&[nat1, AVal::int(1)], &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let nat_u1 = nat1.union(one, &shapes, &bump, sp).unwrap();
        let set_nat_u1 = AVal::make_set(&[nat_u1], &shapes, &bump, sp).unwrap();
        assert!(matches!(
            set_nat_u1.tla_eq(set_nat_u1, &shapes, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn shapetable_concurrent_intern_and_nested_record_cmp_to_value_no_deadlock() {
        let shapes = std::sync::Arc::new(ShapeTable::empty());
        let bump = Bump::new();
        let r1_inner = AVal::make_record_dynamic(&[(StrId(10), AVal::int(1))], &shapes, &bump);
        let r2_inner = AVal::make_record_dynamic(&[(StrId(11), AVal::int(2))], &shapes, &bump);
        let r1 = AVal::make_record_dynamic(
            &[(StrId(1), r1_inner), (StrId(2), AVal::int(10))],
            &shapes,
            &bump,
        );
        let r2 = AVal::make_record_dynamic(
            &[(StrId(3), r2_inner), (StrId(4), AVal::int(20))],
            &shapes,
            &bump,
        );
        let big_fields_a: Vec<_> = (0..18u16)
            .map(|k| (StrId(200 + k), AVal::int(i64::from(k))))
            .collect();
        let big_fields_b: Vec<_> = (0..18u16)
            .map(|k| (StrId(300 + k), AVal::int(i64::from(k))))
            .collect();
        let big_a = AVal::make_record_dynamic(&big_fields_a, &shapes, &bump);
        let big_b = AVal::make_record_dynamic(&big_fields_b, &shapes, &bump);

        let writer_shapes = std::sync::Arc::clone(&shapes);
        let writer = std::thread::spawn(move || {
            for i in 0..2000u16 {
                let _ = writer_shapes.intern_sorted(&[StrId(1000 + i), StrId(5000 + i)]);
            }
        });

        for _ in 0..2000 {
            assert_eq!(r1.cmp_val(r2, &shapes), Ordering::Less);
            assert_eq!(big_a.cmp_val(big_b, &shapes), Ordering::Less);
            assert!(matches!(r1.to_value(&shapes), Value::Record(_)));
            assert!(matches!(big_a.to_value(&shapes), Value::Record(_)));
        }
        writer.join().expect("writer thread panicked");
    }

    #[test]
    fn round10_func_with_and_combine_lazy_key_comparability() {
        let shapes = ShapeTable::empty();
        let bump = Bump::new();
        let sp = Span::default();
        let nat = AVal::make_builtin_set(BuiltinSet::Nat, &bump);
        let tuple_nat = AVal::from_seq_slice(bump.alloc_slice_copy(&[nat]), false);

        // 1. Empty sequence extended with Nat key succeeds cleanly.
        let empty = AVal::empty_seq();
        let fn_nat_only = empty
            .func_with(nat, AVal::int(9), &shapes, &bump, sp)
            .unwrap();
        assert!(
            fn_nat_only
                .apply_fast(nat, &shapes, sp)
                .unwrap()
                .bitwise_eq(AVal::int(9))
        );

        // 2. Updating [k \in {Nat} |-> 1] with scalar key 1 raises InfiniteSet.
        let fn_k_nat = AVal::make_func(&[(nat, AVal::int(1))], &shapes, &bump, sp).unwrap();
        assert!(matches!(
            fn_k_nat
                .func_with(AVal::int(1), AVal::int(2), &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // 3. Validating key <<Nat>> against [a \in {1} |-> 0] raises InfiniteSet BEFORE val eval.
        let f_one = AVal::make_func(&[(AVal::int(1), AVal::int(0))], &shapes, &bump, sp).unwrap();
        assert!(matches!(
            f_one
                .validate_func_with_key(tuple_nat, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // 4. func_combine on (<<Nat>> :> 10) @@ (1 :> 20) raises InfiniteSet.
        let f_seq_nat = AVal::make_func(&[(tuple_nat, AVal::int(10))], &shapes, &bump, sp).unwrap();
        let f_one_20 =
            AVal::make_func(&[(AVal::int(1), AVal::int(20))], &shapes, &bump, sp).unwrap();
        assert!(matches!(
            f_seq_nat
                .func_combine(f_one_20, &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn round13_aval_record_set_source_field_order_and_large() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        assert!(fa < fb);
        let bump = Bump::new();
        let shapes = ShapeTable::with_static_shapes(4, &[&[fa, fb]]);
        let sid_ab = ShapeId(0);
        let sp = Span::default();
        let nat = AVal::make_builtin_set(BuiltinSet::Nat, &bump);

        // Source order `[b : {}, a : Nat]` stops on `b : {}` before `a : Nat`.
        let rs_empty_first_shaped =
            AVal::make_record_set_with_shape(sid_ab, &[(fb, AVal::empty_set()), (fa, nat)], &bump);
        assert!(
            rs_empty_first_shaped
                .tla_eq(AVal::empty_set(), &shapes, sp)
                .unwrap()
        );
        let rs_empty_first = AVal::make_record_set(&[(fb, AVal::empty_set()), (fa, nat)], &bump);
        assert!(
            rs_empty_first
                .tla_eq(AVal::empty_set(), &shapes, sp)
                .unwrap()
        );

        // Source order `[a : Nat, b : {}]` hits `a : Nat` first and errors with InfiniteSet.
        let rs_inf_first_shaped =
            AVal::make_record_set_with_shape(sid_ab, &[(fa, nat), (fb, AVal::empty_set())], &bump);
        assert!(matches!(
            rs_inf_first_shaped
                .tla_eq(AVal::empty_set(), &shapes, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // Concrete finite unsorted RecordSet canonicalizes so `for_each_elem` streams canonically.
        let rs_ba = AVal::make_record_set_with_shape(
            sid_ab,
            &[(fb, AVal::int_set(0b110)), (fa, AVal::int_set(0b10))],
            &bump,
        );
        let rs_ab = AVal::make_record_set_with_shape(
            sid_ab,
            &[(fa, AVal::int_set(0b10)), (fb, AVal::int_set(0b110))],
            &bump,
        );
        assert_eq!(rs_ba.cmp_val(rs_ab, &shapes), Ordering::Equal);
        let rec_in = AVal::make_record_with_shape(sid_ab, &[AVal::int(1), AVal::int(2)], &bump);
        assert!(rs_ba.contains_fast(rec_in, &shapes, &bump, sp).unwrap());
        let mut streamed_ba = Vec::new();
        rs_ba
            .for_each_elem(&shapes, &bump, sp, |e| {
                streamed_ba.push(e.to_value(&shapes));
                Ok(true)
            })
            .unwrap();
        let enum_ba: Vec<Value> = rs_ba
            .enumerate_slice(&shapes, &bump, sp)
            .unwrap()
            .iter()
            .map(|v| v.to_value(&shapes))
            .collect();
        assert_eq!(streamed_ba, enum_ba);
        assert_eq!(enum_ba, rs_ba.to_value(&shapes).enumerate_at(sp).unwrap());
    }

    #[test]
    fn round13_aval_lazy_unsorted_record_set() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let bump = Bump::new();
        let shapes = ShapeTable::with_static_shapes(4, &[&[fa, fb]]);
        let sid_ab = ShapeId(0);
        let sp = Span::default();

        // Lazy finite field keeps source order so unsorted `lazy_cmp`, `record_set_contains`,
        // `RecordPermuted`, `record_field_perm_vec`, and `enumerate_cartesian_large` all exercise.
        let sub1 = AVal::make_subset(AVal::int_set(0b10), &bump);
        let lazy_ba = AVal::make_record_set_with_shape(
            sid_ab,
            &[(fb, sub1), (fa, AVal::int_set(0b110))],
            &bump,
        );
        let lazy_ab = AVal::make_record_set_with_shape(
            sid_ab,
            &[(fa, AVal::int_set(0b110)), (fb, sub1)],
            &bump,
        );
        assert_eq!(lazy_ba.cmp_val(lazy_ab, &shapes), Ordering::Equal);
        let rec_in =
            AVal::make_record_with_shape(sid_ab, &[AVal::int(1), AVal::int_set(0b10)], &bump);
        assert!(lazy_ba.contains_fast(rec_in, &shapes, &bump, sp).unwrap());
        let enum_lazy: Vec<Value> = lazy_ba
            .enumerate_slice(&shapes, &bump, sp)
            .unwrap()
            .iter()
            .map(|v| v.to_value(&shapes))
            .collect();
        assert_eq!(
            enum_lazy,
            lazy_ba.to_value(&shapes).enumerate_at(sp).unwrap()
        );

        // Large (>16 fields) reversed RecordSet with a lazy finite field.
        let rev_fields: Vec<(StrId, AVal<'_>)> = (0..18u16)
            .rev()
            .map(|k| {
                let s = if k == 17 {
                    sub1
                } else if k == 0 {
                    AVal::int_set(0b11)
                } else {
                    AVal::int_set(0b1)
                };
                (intern.intern_str(&format!("f_{k:02}")), s)
            })
            .collect();
        let big_rs = AVal::make_record_set(&rev_fields, &bump);
        let big_enum: Vec<Value> = big_rs
            .enumerate_slice(&shapes, &bump, sp)
            .unwrap()
            .iter()
            .map(|v| v.to_value(&shapes))
            .collect();
        assert_eq!(big_enum, big_rs.to_value(&shapes).enumerate_at(sp).unwrap());
        assert!(
            big_rs
                .contains_fast(
                    AVal::from_value(&big_enum[0], &shapes, &bump).unwrap(),
                    &shapes,
                    &bump,
                    sp
                )
                .unwrap()
        );
    }

    #[test]
    fn round14_aval_lazyset_type_errors_func_and_rec() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let bump = Bump::new();
        let shapes = ShapeTable::with_static_shapes(4, &[&[fa], &[fb], &[fa, fb]]);
        let sid_a = ShapeId(0);
        let sid_b = ShapeId(1);
        let sp = Span::default();

        let one = AVal::int_set(0b10);
        let nat = AVal::make_builtin_set(BuiltinSet::Nat, &bump);
        let empty = AVal::empty_set();
        let empty_sub = AVal::make_subset(empty, &bump);
        assert_eq!(empty_sub.cardinality(&shapes, &bump, sp).unwrap(), 1);
        let empty_seq = AVal::empty_seq();
        let seq1 = AVal::from_seq_slice(bump.alloc_slice_copy(&[AVal::int(1)]), false);
        let rec_b = AVal::make_record_with_shape(sid_b, &[AVal::int(1)], &bump);
        let func2 = AVal::make_func(&[(AVal::int(2), AVal::int(1))], &shapes, &bump, sp).unwrap();

        let func_set = AVal::make_func_set(nat, one, &shapes, &bump);
        assert!(matches!(
            func_set
                .contains_fast(AVal::int(42), &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        let rec_set = AVal::make_record_set_with_shape(sid_a, &[(fa, one)], &bump);
        for bad in [AVal::int(1), seq1, func2] {
            assert!(matches!(
                rec_set
                    .contains_fast(bad, &shapes, &bump, sp)
                    .unwrap_err()
                    .kind,
                EvalErrorKind::TypeError { .. }
            ));
            assert!(matches!(
                bad.in_record_set_shape(sid_a, &[one], &shapes, &bump, sp)
                    .unwrap_err()
                    .kind,
                EvalErrorKind::TypeError { .. }
            ));
        }
        assert!(
            !rec_set
                .contains_fast(empty_seq, &shapes, &bump, sp)
                .unwrap()
        );
        assert!(
            !empty_seq
                .in_record_set_shape(sid_a, &[one], &shapes, &bump, sp)
                .unwrap()
        );
        assert!(!rec_set.contains_fast(rec_b, &shapes, &bump, sp).unwrap());
        assert!(
            !rec_b
                .in_record_set_shape(sid_a, &[one], &shapes, &bump, sp)
                .unwrap()
        );
        let empty_rs = AVal::make_record_set(&[], &bump);
        assert!(
            empty_rs
                .contains_fast(empty_seq, &shapes, &bump, sp)
                .unwrap()
        );
        assert!(
            empty_seq
                .in_record_set_shape(sid_a, &[], &shapes, &bump, sp)
                .unwrap()
        );
        assert!(matches!(
            empty_rs
                .contains_fast(AVal::int(1), &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
    }

    #[test]
    fn round14_aval_lazyset_type_errors_seq_and_cross() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let bump = Bump::new();
        let shapes = ShapeTable::with_static_shapes(2, &[&[fa]]);
        let sid_a = ShapeId(0);
        let sp = Span::default();

        let one = AVal::int_set(0b10);
        let two = AVal::int_set(0b100);
        let empty_seq = AVal::empty_seq();
        let rec_a = AVal::make_record_with_shape(sid_a, &[AVal::int(1)], &bump);
        let func2 = AVal::make_func(&[(AVal::int(2), AVal::int(1))], &shapes, &bump, sp).unwrap();

        let seq_set = AVal::lazy_set_ptr(bump.alloc_one(ALazySet::Seq(one)), false);
        for bad in [AVal::int(1), rec_a, func2] {
            assert!(matches!(
                seq_set
                    .contains_fast(bad, &shapes, &bump, sp)
                    .unwrap_err()
                    .kind,
                EvalErrorKind::TypeError { .. }
            ));
        }
        assert!(
            seq_set
                .contains_fast(empty_seq, &shapes, &bump, sp)
                .unwrap()
        );

        let cross_set = AVal::make_cross(&[one, two], &bump, sp).unwrap();
        for bad in [AVal::int(1), rec_a] {
            assert!(matches!(
                cross_set
                    .contains_fast(bad, &shapes, &bump, sp)
                    .unwrap_err()
                    .kind,
                EvalErrorKind::TypeError { .. }
            ));
        }
        assert!(
            !cross_set
                .contains_fast(empty_seq, &shapes, &bump, sp)
                .unwrap()
        );
        assert!(!cross_set.contains_fast(func2, &shapes, &bump, sp).unwrap());
    }

    #[test]
    fn round14_aval_large_subset_and_func_lazy_key_m25b() {
        let shapes = ShapeTable::empty();
        let bump = Bump::new();
        let sp = Span::default();
        let one = AVal::int_set(0b10);
        let sub25 = AVal::make_subset(AVal::make_int_range(1, 25, &bump), &bump);
        let sub26 = AVal::make_subset(AVal::make_int_range(1, 26, &bump), &bump);
        assert_eq!(sub25.cardinality(&shapes, &bump, sp).unwrap(), 1 << 25);
        assert!(sub25.tla_eq(sub25, &shapes, sp).unwrap());
        assert!(!sub25.tla_eq(sub26, &shapes, sp).unwrap());
        assert!(!sub25.tla_eq(one, &shapes, sp).unwrap());
        assert!(sub25.contains_fast(one, &shapes, &bump, sp).unwrap());
        assert!(matches!(
            sub25
                .contains_fast(AVal::int(1), &shapes, &bump, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(sub25.is_subset_of(sub26, &shapes, &bump, sp).unwrap());
        assert!(!sub26.is_subset_of(sub25, &shapes, &bump, sp).unwrap());
        assert!(!sub25.is_subset_of(one, &shapes, &bump, sp).unwrap());
        let set_sub25 = AVal::make_set(&[sub25], &shapes, &bump, sp).unwrap();
        let set_sub26 = AVal::make_set(&[sub26], &shapes, &bump, sp).unwrap();
        assert!(set_sub25.tla_eq(set_sub25, &shapes, sp).unwrap());
        assert!(!set_sub25.tla_eq(set_sub26, &shapes, sp).unwrap());
        assert!(!sub25.tla_eq(set_sub25, &shapes, sp).unwrap());
        assert!(sub25.eq_val(sub25, &shapes));
        assert!(!sub25.eq_val(sub26, &shapes));
        assert!(!sub25.eq_val(one, &shapes));
        assert!(!sub25.eq_val(set_sub25, &shapes));
        assert!(matches!(
            fingerprint128_aval(sub25, &shapes, None).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            fingerprint128_aval_nosym(sub25, &shapes).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // Kills M25/b: normalize_func_in_place must canonicalize finite ALazySet keys before sorting/deduping.
        let k_lazy = AVal::make_subset(AVal::int_set(0b10), &bump);
        let k_canon = k_lazy.to_canonical(&bump, &shapes, sp).unwrap();
        let mid_func =
            AVal::make_func(&[(AVal::int(2), AVal::int(7))], &shapes, &bump, sp).unwrap();
        let f_lazy = AVal::make_func(
            &[
                (k_lazy, AVal::int(11)),
                (mid_func, AVal::int(22)),
                (k_canon, AVal::int(33)),
            ],
            &shapes,
            &bump,
            sp,
        )
        .unwrap();
        assert!(!f_lazy.has_lazy_set());
        assert_eq!(f_lazy.as_func_entries().len(), 2);
        assert!(
            f_lazy
                .apply_fast(k_canon, &shapes, sp)
                .unwrap()
                .eq_val(AVal::int(11), &shapes)
        );
    }

    #[test]
    fn round15_aval_funcset_seq_symbolic_and_mutation_killers() {
        let shapes = ShapeTable::empty();
        let bump = Bump::new();
        let sp = Span::default();

        // Large FuncSet [1..25 -> {0, 1}].
        let dom25 = AVal::make_int_range(1, 25, &bump);
        let r01 = AVal::int_set(0b11);
        let r02 = AVal::int_set(0b101);
        let r0 = AVal::int_set(0b1);
        let fs25 = AVal::make_func_set(dom25, r01, &shapes, &bump);
        let fs25_diff = AVal::make_func_set(dom25, r02, &shapes, &bump);
        let fs25_sub = AVal::make_func_set(dom25, r0, &shapes, &bump);
        assert!(fs25.tla_eq(fs25, &shapes, sp).unwrap());
        assert!(!fs25.tla_eq(fs25_diff, &shapes, sp).unwrap());
        assert_eq!(fs25.cardinality(&shapes, &bump, sp).unwrap(), 33_554_432);
        assert!(fs25.is_finite_set(&shapes, sp).unwrap());
        assert!(fs25_sub.is_subset_of(fs25, &shapes, &bump, sp).unwrap());
        assert!(!fs25.is_subset_of(fs25_sub, &shapes, &bump, sp).unwrap());
        assert!(
            !fs25
                .is_subset_of(AVal::empty_set(), &shapes, &bump, sp)
                .unwrap()
        );
        let singleton_emp =
            AVal::make_func_set(AVal::empty_set(), AVal::int_set(0b10), &shapes, &bump);
        let emp_emp = AVal::make_func_set(AVal::empty_set(), AVal::empty_set(), &shapes, &bump);
        assert!(
            singleton_emp
                .is_subset_of(emp_emp, &shapes, &bump, sp)
                .unwrap()
        );
        assert!(matches!(
            fs25.tla_eq(AVal::empty_set(), &shapes, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            fs25.tla_eq(
                AVal::make_set(&[AVal::empty_seq()], &shapes, &bump, sp).unwrap(),
                &shapes,
                sp
            )
            .unwrap_err()
            .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            fingerprint128_aval(fs25, &shapes, None).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // Seq(S) and infinite FuncSet.
    }

    #[test]
    fn round15_aval_seq_infinite_funcset_and_mutation_killers() {
        let shapes = ShapeTable::empty();
        let bump = Bump::new();
        let sp = Span::default();
        let nat = AVal::make_builtin_set(BuiltinSet::Nat, &bump);
        let int_set = AVal::make_builtin_set(BuiltinSet::Int, &bump);
        let str_set = AVal::make_builtin_set(BuiltinSet::Str, &bump);
        let sub25 = AVal::make_subset(AVal::make_int_range(1, 25, &bump), &bump);
        let sub26 = AVal::make_subset(AVal::make_int_range(1, 26, &bump), &bump);
        let dom25 = AVal::make_int_range(1, 25, &bump);
        let fs25 = AVal::make_func_set(dom25, AVal::int_set(0b11), &shapes, &bump);
        let fs25_diff = AVal::make_func_set(dom25, AVal::int_set(0b101), &shapes, &bump);
        let seq_nat = AVal::make_seq_set(nat, &bump);
        let seq_int = AVal::make_seq_set(int_set, &bump);
        assert!(seq_nat.tla_eq(seq_nat, &shapes, sp).unwrap());
        assert!(!seq_nat.tla_eq(seq_int, &shapes, sp).unwrap());
        assert!(matches!(
            seq_nat
                .tla_eq(AVal::empty_set(), &shapes, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let seq_set_dedup = AVal::make_set(&[seq_nat, seq_nat], &shapes, &bump, sp).unwrap();
        assert_eq!(seq_set_dedup.cardinality(&shapes, &bump, sp).unwrap(), 1);
        assert!(matches!(
            fingerprint128_aval(seq_nat, &shapes, None)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        let fs_nat = AVal::make_func_set(nat, AVal::int_set(0b10), &shapes, &bump);
        let fs_int = AVal::make_func_set(int_set, AVal::int_set(0b10), &shapes, &bump);
        assert!(fs_nat.tla_eq(fs_nat, &shapes, sp).unwrap());
        assert!(!fs_nat.tla_eq(fs_int, &shapes, sp).unwrap());

        // Kills R2 aval.rs:1782 (Builtin in eq_val_slow) and aval.rs:1787 (Subset in eq_val_slow).
        assert!(nat.eq_val(nat, &shapes));
        assert!(!nat.eq_val(int_set, &shapes));
        assert!(sub25.eq_val(sub25, &shapes));
        assert!(!sub25.eq_val(sub26, &shapes));
        assert!(seq_nat.eq_val(seq_nat, &shapes));
        assert!(!seq_nat.eq_val(seq_int, &shapes));
        assert!(fs25.eq_val(fs25, &shapes));
        assert!(!fs25.eq_val(fs25_diff, &shapes));

        // Kills R2 MEDIUM-2 (normalize_func_in_place lazy-key dedup & comparability).
        let rec_fs_nat = AVal::make_record_dynamic(&[(StrId(0), fs_nat)], &shapes, &bump);
        let f_rec_dup = AVal::make_func(
            &[(rec_fs_nat, AVal::int(1)), (rec_fs_nat, AVal::int(2))],
            &shapes,
            &bump,
            sp,
        )
        .unwrap();
        assert_eq!(
            f_rec_dup
                .domain(&shapes, &bump, sp)
                .unwrap()
                .cardinality(&shapes, &bump, sp)
                .unwrap(),
            1
        );
        assert!(
            f_rec_dup
                .apply_fast(rec_fs_nat, &shapes, sp)
                .unwrap()
                .eq_val(AVal::int(1), &shapes)
        );
        assert!(matches!(
            AVal::make_func(
                &[(nat, AVal::int(1)), (str_set, AVal::int(2))],
                &shapes,
                &bump,
                sp,
            )
            .unwrap_err()
            .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // Direct lookup of large FuncSet key via apply_fast -> func_find_lazy_idx.
        let f_fs25 = AVal::make_func(&[(fs25, AVal::int(99))], &shapes, &bump, sp).unwrap();
        assert!(
            f_fs25
                .apply_fast(fs25, &shapes, sp)
                .unwrap()
                .eq_val(AVal::int(99), &shapes)
        );
    }

    #[test]
    fn round16_aval_record_permuted_for_each_sorted() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        assert!(fa < fb);
        let bump = Bump::new();
        let shapes = ShapeTable::with_static_shapes(4, &[&[fa, fb]]);
        let sid_ab = ShapeId(0);
        let sp = Span::default();

        let base_elems = AVal::make_set(
            &[AVal::int(10), AVal::int(20), AVal::int(30)],
            &shapes,
            &bump,
            sp,
        )
        .unwrap();
        let sub_a = AVal::make_subset(base_elems, &bump);
        let b_set = AVal::int_set(0b110); // {1, 2}
        let rs_ba = AVal::make_record_set_with_shape(sid_ab, &[(fb, b_set), (fa, sub_a)], &bump);
        let rs_ab = AVal::make_record_set_with_shape(sid_ab, &[(fa, sub_a), (fb, b_set)], &bump);

        let mut acc = BumpVec::new(&bump);
        rs_ba
            .for_each_elem(&shapes, &bump, sp, |rec| {
                acc.push(rec);
                Ok(true)
            })
            .unwrap();
        let streamed: Vec<AVal<'_>> = acc.as_mut_slice().to_vec();
        assert_eq!(streamed.len(), 16);
        assert!(
            streamed
                .windows(2)
                .all(|w| w[0].cmp_val(w[1], &shapes) == Ordering::Less),
            "RecordPermuted for_each_elem must stream strictly ascending cmp_val order"
        );

        let s_filtered = AVal::canonicalize_sorted_unique_set_vec(acc);
        let exp_elems = rs_ab.enumerate_slice(&shapes, &bump, sp).unwrap();
        let expected_ab = AVal::make_set(exp_elems, &shapes, &bump, sp).unwrap();
        assert!(s_filtered.tla_eq(expected_ab, &shapes, sp).unwrap());
        for &rec in &streamed {
            assert!(s_filtered.contains_fast(rec, &shapes, &bump, sp).unwrap());
        }

        let mut f_pairs = BumpVec::with_capacity(&bump, streamed.len());
        s_filtered
            .for_each_elem(&shapes, &bump, sp, |k| {
                let b_val = k.try_field_fast(fb, &shapes).expect("field b");
                f_pairs.push((k, b_val));
                Ok(true)
            })
            .unwrap();
        let func = AVal::finish_func_from_ordered_vec(f_pairs, s_filtered, &shapes, sp).unwrap();
        for &rec in &streamed {
            let want_b = rec.try_field_fast(fb, &shapes).expect("field b");
            let got = func.apply_fast(rec, &shapes, sp).unwrap();
            assert!(got.eq_val(want_b, &shapes));
        }
    }

    #[test]
    fn round16_aval_record_permuted_wrappers_and_funcset_m13() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let bump = Bump::new();
        let shapes = ShapeTable::with_static_shapes(4, &[&[fa, fb]]);
        let sid_ab = ShapeId(0);
        let sp = Span::default();

        let base_elems =
            AVal::make_set(&[AVal::int(10), AVal::int(20)], &shapes, &bump, sp).unwrap();
        let rs_ba = AVal::make_record_set_with_shape(
            sid_ab,
            &[
                (fb, AVal::int_set(0b110)),
                (fa, AVal::make_subset(base_elems, &bump)),
            ],
            &bump,
        );

        let inter = AVal::lazy_set_ptr(
            bump.alloc_one(ALazySet::Intersect(bump.alloc_slice_copy(&[rs_ba, rs_ba]))),
            false,
        );
        let mut inter_vec = Vec::new();
        inter
            .for_each_elem(&shapes, &bump, sp, |r| {
                inter_vec.push(r);
                Ok(true)
            })
            .unwrap();
        assert_eq!(inter_vec.len(), 8);
        assert!(
            inter_vec
                .windows(2)
                .all(|w| w[0].cmp_val(w[1], &shapes) == Ordering::Less)
        );

        let drop_one = AVal::make_set(&[inter_vec[0]], &shapes, &bump, sp).unwrap();
        let diff = AVal::lazy_set_ptr(bump.alloc_one(ALazySet::Diff(rs_ba, drop_one)), false);
        let mut diff_vec = Vec::new();
        diff.for_each_elem(&shapes, &bump, sp, |r| {
            diff_vec.push(r);
            Ok(true)
        })
        .unwrap();
        assert_eq!(diff_vec.len(), 7);
        assert!(
            diff_vec
                .windows(2)
                .all(|w| w[0].cmp_val(w[1], &shapes) == Ordering::Less)
        );

        // Kills M12 & M13 equivalents in aval.rs.
        let big_dom = AVal::make_int_range(1, 5_000_000_000, &bump);
        assert!(
            !funcset_exceeds_enum_limit(big_dom, AVal::empty_set(), &shapes, &bump, sp).unwrap()
        );
        assert!(
            !funcset_exceeds_enum_limit(big_dom, AVal::int_set(0b1), &shapes, &bump, sp).unwrap()
        );
        assert_eq!(
            funcset_cardinality(AVal::empty_set(), AVal::empty_set(), &shapes, &bump, sp).unwrap(),
            1
        );
    }
}
