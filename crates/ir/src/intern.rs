//! Identifier types, source spans, and deterministic string/model-value interning.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, RwLock};

/// Interned TLA+ model value identifier (for example `r1`, `Nil`, `None`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AtomId(pub u16);

/// Interned TLA+ string literal or record field name identifier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StrId(pub u16);

/// State variable index in a [`crate::State`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VarId(pub u16);

/// Declared `CONSTANT` identifier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConstId(pub u16);

/// Module-level or instantiated operator identifier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpId(pub u16);

/// Lexical local binding slot identifier (parameters, quantifiers, `LET`, `@`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalId(pub u16);

/// Module identifier within a root specification's module graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModuleId(pub u16);

/// External module symbol identifier (for example `TraceData` symbols).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExternId(pub u16);

/// 1-indexed TLA+ source span matching TLC's diagnostic location formatting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Span {
    pub module: ModuleId,
    pub start_line: u32,
    pub start_col: u32,
    pub end_line: u32,
    pub end_col: u32,
}

impl Span {
    /// Constructs a new 1-indexed source span.
    #[must_use]
    pub const fn new(
        module: ModuleId,
        start_line: u32,
        start_col: u32,
        end_line: u32,
        end_col: u32,
    ) -> Self {
        Self {
            module,
            start_line,
            start_col,
            end_line,
            end_col,
        }
    }

    /// Formats the span in TLC's diagnostic format:
    /// `line L, col C to line L2, col C2 of module M`.
    #[must_use]
    pub fn format_tlc(self, module_names: &[String]) -> String {
        let mod_name = module_names
            .get(usize::from(self.module.0))
            .map_or("<unknown>", String::as_str);
        format!(
            "line {}, col {} to line {}, col {} of module {mod_name}",
            self.start_line, self.start_col, self.end_line, self.end_col
        )
    }
}

#[derive(Debug, Default)]
struct InternInner {
    strings: Vec<String>,
    str_map: HashMap<String, StrId>,
    utf16_raw: HashMap<StrId, Vec<u16>>,
    utf16_raw_rev: HashMap<Vec<u16>, StrId>,
    atoms: Vec<String>,
    atom_map: HashMap<String, AtomId>,
}

/// Thread-safe interning table for strings/record keys and TLA+ model values.
#[derive(Clone, Debug, Default)]
pub struct InternTable {
    inner: Arc<RwLock<InternInner>>,
}

impl InternTable {
    /// Creates an empty interning table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if `self` and `other` share the exact same underlying intern storage.
    #[must_use]
    pub fn same_backing(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Creates an interning table pre-populated with deterministic string and
    /// model-value lists in index order.
    #[must_use]
    pub fn from_seeded(strings: &[&str], atoms: &[&str]) -> Self {
        let table = Self::new();
        for s in strings {
            let _ = table.intern_str(s);
        }
        for a in atoms {
            let _ = table.intern_atom(a);
        }
        table
    }

    /// Interns a string or record field name, returning its canonical [`StrId`].
    ///
    /// # Panics
    ///
    /// Panics if more than `u16::MAX` distinct strings are interned or if the
    /// internal lock is poisoned.
    #[must_use]
    pub fn intern_str(&self, s: &str) -> StrId {
        {
            let guard = self.inner.read().expect("intern table lock poisoned");
            if let Some(&id) = guard.str_map.get(s) {
                return id;
            }
        }
        let mut guard = self.inner.write().expect("intern table lock poisoned");
        if let Some(&id) = guard.str_map.get(s) {
            return id;
        }
        let idx = u16::try_from(guard.strings.len()).expect("string table overflow");
        let id = StrId(idx);
        guard.strings.push(s.to_owned());
        guard.str_map.insert(s.to_owned(), id);
        id
    }

    /// Interns a model value name, returning its canonical [`AtomId`].
    ///
    /// # Panics
    ///
    /// Panics if more than `u16::MAX` distinct model values are interned or if
    /// the internal lock is poisoned.
    #[must_use]
    pub fn intern_atom(&self, name: &str) -> AtomId {
        {
            let guard = self.inner.read().expect("intern table lock poisoned");
            if let Some(&id) = guard.atom_map.get(name) {
                return id;
            }
        }
        let mut guard = self.inner.write().expect("intern table lock poisoned");
        if let Some(&id) = guard.atom_map.get(name) {
            return id;
        }
        let idx = u16::try_from(guard.atoms.len()).expect("atom table overflow");
        let id = AtomId(idx);
        guard.atoms.push(name.to_owned());
        guard.atom_map.insert(name.to_owned(), id);
        id
    }

    /// Looks up a previously interned string ID without inserting.
    ///
    /// # Panics
    ///
    /// Panics if the internal lock is poisoned.
    #[must_use]
    pub fn lookup_str(&self, s: &str) -> Option<StrId> {
        let guard = self.inner.read().expect("intern table lock poisoned");
        guard.str_map.get(s).copied()
    }

    /// Looks up a previously interned model value ID without inserting.
    ///
    /// # Panics
    ///
    /// Panics if the internal lock is poisoned.
    #[must_use]
    pub fn lookup_atom(&self, name: &str) -> Option<AtomId> {
        let guard = self.inner.read().expect("intern table lock poisoned");
        guard.atom_map.get(name).copied()
    }

    /// Returns the string text for `id`.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range or if the internal lock is poisoned.
    #[must_use]
    pub fn get_str(&self, id: StrId) -> String {
        let guard = self.inner.read().expect("intern table lock poisoned");
        guard.strings[usize::from(id.0)].clone()
    }

    /// Returns the model value name for `id`.
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range or if the internal lock is poisoned.
    #[must_use]
    pub fn get_atom(&self, id: AtomId) -> String {
        let guard = self.inner.read().expect("intern table lock poisoned");
        guard.atoms[usize::from(id.0)].clone()
    }

    /// Snapshots all interned strings in ID order.
    ///
    /// # Panics
    ///
    /// Panics if the internal lock is poisoned.
    #[must_use]
    pub fn all_strings(&self) -> Vec<String> {
        let guard = self.inner.read().expect("intern table lock poisoned");
        guard.strings.clone()
    }

    /// Returns the number of currently interned strings.
    ///
    /// # Panics
    ///
    /// Panics if the internal lock is poisoned.
    #[must_use]
    pub fn str_count(&self) -> usize {
        let guard = self.inner.read().expect("intern table lock poisoned");
        guard.strings.len()
    }

    /// Returns the number of currently interned model value atoms.
    ///
    /// # Panics
    ///
    /// Panics if the internal lock is poisoned.
    #[must_use]
    pub fn atom_count(&self) -> usize {
        let guard = self.inner.read().expect("intern table lock poisoned");
        guard.atoms.len()
    }

    /// Interns a raw sequence of UTF-16 code units, preserving unpaired surrogates
    /// without polluting the standard UTF-8 string map.
    ///
    /// Valid UTF-16 sequences are normalized directly via [`Self::intern_str`] with
    /// zero extra overhead.
    ///
    /// # Panics
    ///
    /// Panics if more than `u16::MAX` distinct strings are interned or if the
    /// internal lock is poisoned.
    #[must_use]
    pub fn intern_utf16_raw(&self, units: &[u16]) -> StrId {
        if let Ok(valid) = String::from_utf16(units) {
            return self.intern_str(&valid);
        }
        {
            let guard = self.inner.read().expect("intern table lock poisoned");
            if let Some(&id) = guard.utf16_raw_rev.get(units) {
                return id;
            }
        }
        let mut guard = self.inner.write().expect("intern table lock poisoned");
        if let Some(&id) = guard.utf16_raw_rev.get(units) {
            return id;
        }
        let idx = u16::try_from(guard.strings.len()).expect("string table overflow");
        let id = StrId(idx);
        let lossy = String::from_utf16_lossy(units);
        let key = units.to_vec();
        guard.strings.push(lossy);
        guard.utf16_raw.insert(id, key.clone());
        guard.utf16_raw_rev.insert(key, id);
        id
    }

    /// Returns the UTF-16 code-unit length of `id` (including unpaired surrogates).
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range or if the internal lock is poisoned.
    #[must_use]
    pub fn str_utf16_len(&self, id: StrId) -> usize {
        let guard = self.inner.read().expect("intern table lock poisoned");
        if let Some(raw) = guard.utf16_raw.get(&id) {
            raw.len()
        } else {
            guard.strings[usize::from(id.0)].encode_utf16().count()
        }
    }

    /// Returns the UTF-16 code units of `id` (preserving any unpaired surrogates).
    ///
    /// # Panics
    ///
    /// Panics if `id` is out of range or if the internal lock is poisoned.
    #[must_use]
    pub fn get_str_utf16(&self, id: StrId) -> Vec<u16> {
        let guard = self.inner.read().expect("intern table lock poisoned");
        if let Some(raw) = guard.utf16_raw.get(&id) {
            raw.clone()
        } else {
            guard.strings[usize::from(id.0)].encode_utf16().collect()
        }
    }

    /// Returns `true` if `id` contains an unpaired UTF-16 surrogate code unit.
    ///
    /// # Panics
    ///
    /// Panics if the internal lock is poisoned.
    #[must_use]
    pub fn has_unpaired_surrogate(&self, id: StrId) -> bool {
        let guard = self.inner.read().expect("intern table lock poisoned");
        guard.utf16_raw.contains_key(&id)
    }

    /// Snapshots all interned model value names in ID order.
    ///
    /// # Panics
    ///
    /// Panics if the internal lock is poisoned.
    #[must_use]
    pub fn all_atoms(&self) -> Vec<String> {
        let guard = self.inner.read().expect("intern table lock poisoned");
        guard.atoms.clone()
    }

    /// Computes a deterministic 64-bit hash over all interned strings and model
    /// values in ID order so distributed cluster nodes can verify identical vocabularies.
    ///
    /// # Panics
    ///
    /// Panics if the internal lock is poisoned.
    #[must_use]
    pub fn vocab_hash(&self) -> u64 {
        let guard = self.inner.read().expect("intern table lock poisoned");
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |acc: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *acc ^= u64::from(b);
                *acc = acc.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&mut h, &(guard.strings.len() as u64).to_le_bytes());
        for s in &guard.strings {
            mix(&mut h, &(s.len() as u64).to_le_bytes());
            mix(&mut h, s.as_bytes());
        }
        mix(&mut h, &(guard.atoms.len() as u64).to_le_bytes());
        for a in &guard.atoms {
            mix(&mut h, &(a.len() as u64).to_le_bytes());
            mix(&mut h, a.as_bytes());
        }
        h
    }
}

impl fmt::Display for AtomId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "atom#{}", self.0)
    }
}

impl fmt::Display for StrId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "str#{}", self.0)
    }
}

thread_local! {
    static ACTIVE_INTERN_TABLE: RefCell<Option<InternTable>> = const { RefCell::new(None) };
}

/// Invokes `f` with the active thread-local [`InternTable`], if one is installed.
pub fn with_active_intern<R>(f: impl FnOnce(&InternTable) -> R) -> Option<R> {
    ACTIVE_INTERN_TABLE.with(|cell| {
        let opt = cell.borrow().clone();
        opt.as_ref().map(f)
    })
}

/// RAII guard installing an [`InternTable`] on the current thread for `Str` character
/// decomposition in `LazySet::Cross` membership checks, restoring the prior binding on drop.
pub struct InternTableGuard {
    prev: Option<InternTable>,
}

impl InternTableGuard {
    /// Installs `intern` on the current thread, restoring the previous table on drop.
    #[must_use]
    pub fn push(intern: &InternTable) -> Self {
        let prev = ACTIVE_INTERN_TABLE.with(|cell| cell.borrow_mut().replace(intern.clone()));
        Self { prev }
    }

    /// Installs `intern` only if the current thread does not already share its backing storage.
    #[must_use]
    pub fn ensure(intern: &InternTable) -> Option<Self> {
        let already = ACTIVE_INTERN_TABLE.with(|cell| {
            cell.borrow()
                .as_ref()
                .is_some_and(|cur| cur.same_backing(intern))
        });
        if already {
            None
        } else {
            Some(Self::push(intern))
        }
    }
}

impl Drop for InternTableGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_INTERN_TABLE.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}
