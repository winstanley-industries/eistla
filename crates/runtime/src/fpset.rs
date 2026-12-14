//! Sharded 128-bit fingerprint set (`FpSet128`).
//!
//! Uses 2048 cache-line-padded shards holding compact 16-byte open-addressing
//! `u128` tables (`0` = empty sentinel, `AtomicBool` for `fp == 0`) with
//! independent cache-line TTAS spinlocks so multi-worker `insert` avoids global
//! atomic contention and OS mutex syscalls.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, Ordering};

const NUM_SHARDS: usize = 2048;
const DEFAULT_SHARD_CAPACITY: usize = 64;

struct FlatTable {
    slots: Box<[u128]>,
    count: usize,
    cap: usize,
    mask: usize,
}

impl FlatTable {
    fn new(cap: usize) -> Self {
        debug_assert!(cap.is_power_of_two() && cap >= 4);
        Self {
            slots: vec![0u128; cap].into_boxed_slice(),
            count: 0,
            cap,
            mask: cap - 1,
        }
    }

    #[inline]
    fn insert(&mut self, fp: u128, lo: u64, hi: u64) -> bool {
        if self.count * 10 >= self.cap * 7 {
            self.resize();
        }
        let mut idx = slot_index(lo, hi) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot == 0 {
                self.slots[idx] = fp;
                self.count += 1;
                return true;
            }
            if slot == fp {
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn contains(&self, fp: u128, lo: u64, hi: u64) -> bool {
        let mut idx = slot_index(lo, hi) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot == 0 {
                return false;
            }
            if slot == fp {
                return true;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    fn resize(&mut self) {
        let new_cap = if self.cap <= 1024 {
            self.cap.checked_mul(4)
        } else {
            self.cap.checked_mul(2)
        }
        .expect("FpSet128 shard overflow");
        let new_mask = new_cap - 1;
        let mut new_slots = vec![0u128; new_cap].into_boxed_slice();
        for &fp in &self.slots {
            if fp != 0 {
                let (lo, hi) = split_u128(fp);
                let mut idx = slot_index(lo, hi) & new_mask;
                while new_slots[idx] != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = fp;
            }
        }
        self.slots = new_slots;
        self.cap = new_cap;
        self.mask = new_mask;
    }
}

#[repr(align(64))]
struct Shard {
    locked: AtomicBool,
    table: UnsafeCell<FlatTable>,
}

// SAFETY: Every mutable or shared access to `table` occurs exclusively while
// `ShardGuard` holds `locked == true` via `Acquire`/`Release` ordering.
unsafe impl Sync for Shard {}

struct ShardGuard<'a> {
    shard: &'a Shard,
}

impl ShardGuard<'_> {
    #[inline]
    fn table(&self) -> &FlatTable {
        // SAFETY: `ShardGuard` exclusively owns access to `self.shard.table`.
        unsafe { &*self.shard.table.get() }
    }

    #[inline]
    fn table_mut(&mut self) -> &mut FlatTable {
        // SAFETY: `ShardGuard` exclusively owns access to `self.shard.table`.
        unsafe { &mut *self.shard.table.get() }
    }
}

impl Drop for ShardGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.shard.locked.store(false, Ordering::Release);
    }
}

impl Shard {
    fn new(initial_cap: usize) -> Self {
        Self {
            locked: AtomicBool::new(false),
            table: UnsafeCell::new(FlatTable::new(initial_cap)),
        }
    }

    #[inline]
    fn lock(&self) -> ShardGuard<'_> {
        if !self.locked.swap(true, Ordering::Acquire) {
            return ShardGuard { shard: self };
        }
        self.lock_contended()
    }

    #[cold]
    #[inline(never)]
    fn lock_contended(&self) -> ShardGuard<'_> {
        let mut spins = 0u32;
        loop {
            if !self.locked.load(Ordering::Relaxed)
                && self
                    .locked
                    .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
            {
                return ShardGuard { shard: self };
            }
            spins = spins.wrapping_add(1);
            if spins.trailing_zeros() >= 6 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

/// Sharded 128-bit fingerprint set.
pub struct FpSet128 {
    shards: Box<[Shard]>,
    has_zero: AtomicBool,
}

impl Default for FpSet128 {
    fn default() -> Self {
        Self::new()
    }
}

impl FpSet128 {
    /// Creates an empty `FpSet128` with 2048 shards and default initial per-shard capacity.
    #[must_use]
    pub fn new() -> Self {
        Self::with_shard_capacity(DEFAULT_SHARD_CAPACITY)
    }

    /// Creates an empty `FpSet128` with 2048 shards and the specified power-of-two
    /// initial capacity per shard (clamped up to at least 4).
    #[must_use]
    pub fn with_shard_capacity(initial_shard_cap: usize) -> Self {
        let cap = initial_shard_cap.max(4).next_power_of_two();
        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for _ in 0..NUM_SHARDS {
            shards.push(Shard::new(cap));
        }
        Self {
            shards: shards.into_boxed_slice(),
            has_zero: AtomicBool::new(false),
        }
    }

    /// Inserts `fp` into the set, returning `true` if `fp` was not previously present.
    ///
    /// # Panics
    ///
    /// Panics if a shard exceeds address space on resize.
    #[inline]
    pub fn insert(&self, fp: u128) -> bool {
        if fp == 0 {
            return !self.has_zero.swap(true, Ordering::AcqRel);
        }
        let (lo, hi) = split_u128(fp);
        let shard = &self.shards[shard_index(lo, hi)];
        shard.lock().table_mut().insert(fp, lo, hi)
    }

    /// Returns `true` if `fp` is currently present in the set.
    #[inline]
    #[must_use]
    pub fn contains(&self, fp: u128) -> bool {
        if fp == 0 {
            return self.has_zero.load(Ordering::Acquire);
        }
        let (lo, hi) = split_u128(fp);
        let shard = &self.shards[shard_index(lo, hi)];
        shard.lock().table().contains(fp, lo, hi)
    }

    /// Returns the total number of distinct fingerprints inserted into the set.
    #[must_use]
    pub fn len(&self) -> u64 {
        let mut total = u64::from(self.has_zero.load(Ordering::Acquire));
        for shard in &self.shards {
            let count = shard.lock().table().count;
            total += u64::try_from(count).unwrap_or(u64::MAX);
        }
        total
    }

    /// Returns `true` if the set contains no fingerprints.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        if self.has_zero.load(Ordering::Acquire) {
            return false;
        }
        for shard in &self.shards {
            if shard.lock().table().count > 0 {
                return false;
            }
        }
        true
    }

    /// Exports all inserted fingerprints (used for `-checkpoint`).
    #[must_use]
    pub fn export_all(&self) -> Vec<u128> {
        let mut out = Vec::new();
        if self.has_zero.load(Ordering::Acquire) {
            out.push(0);
        }
        for shard in &self.shards {
            let guard = shard.lock();
            for &fp in &guard.table().slots {
                if fp != 0 {
                    out.push(fp);
                }
            }
        }
        out
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn split_u128(fp: u128) -> (u64, u64) {
    (fp as u64, (fp >> 64) as u64)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn shard_index(lo: u64, hi: u64) -> usize {
    let h = lo.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ hi.rotate_left(17);
    ((h >> 53) as usize) & (NUM_SHARDS - 1)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn slot_index(lo: u64, hi: u64) -> usize {
    let h = hi.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ lo.rotate_left(29);
    (h ^ (h >> 32)) as usize
}
