//! Canonical TLA+ runtime values, lazy/infinite sets, symmetry permutations,
//! and collision-resistant 128-bit state fingerprinting.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::eval::{EvalError, EvalErrorKind, EvalResult};
use crate::intern::{AtomId, InternTable, Span, StrId};

const MAX_ENUM_SET_CARD: usize = 1_000_000;
const MAX_ENUM_SET_CARD_U128: u128 = 1_000_000;

/// Built-in infinite or standard TLA+ sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BuiltinSet {
    Nat,
    Int,
    Str,
}

/// Unevaluated lazy or infinite set supporting O(1)/structural membership checks
/// and on-demand enumeration when finite.
#[derive(Clone, Debug)]
pub enum LazySet {
    Builtin(BuiltinSet),
    FuncSet { domain: Value, codomain: Value },
    RecordSet(Arc<[(StrId, Value)]>),
    Subset(Value),
    Seq(Value),
    Union(Arc<[Value]>),
    Intersect(Arc<[Value]>),
    Diff(Value, Value),
    Cross(Arc<[Value]>),
}

impl LazySet {
    const fn cmp_rank(&self) -> u8 {
        match self {
            Self::Builtin(_) => 0,
            Self::FuncSet { .. } => 1,
            Self::RecordSet(_) => 2,
            Self::Subset(_) => 3,
            Self::Seq(_) => 4,
            Self::Union(_) => 5,
            Self::Intersect(_) => 6,
            Self::Diff(_, _) => 7,
            Self::Cross(_) => 8,
        }
    }
}

fn canonical_record_set_fields(
    fields: &[(StrId, Value)],
) -> std::borrow::Cow<'_, [(StrId, Value)]> {
    if fields.windows(2).all(|w| w[0].0 < w[1].0) {
        return std::borrow::Cow::Borrowed(fields);
    }
    let mut sorted = fields.to_vec();
    sorted.sort_by_key(|(k, _)| *k);
    std::borrow::Cow::Owned(sorted)
}

impl PartialEq for LazySet {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Builtin(a), Self::Builtin(b)) => a == b,
            (
                Self::FuncSet {
                    domain: da,
                    codomain: ca,
                },
                Self::FuncSet {
                    domain: db,
                    codomain: cb,
                },
            ) => da == db && ca == cb,
            (Self::RecordSet(a), Self::RecordSet(b)) => {
                canonical_record_set_fields(a).as_ref() == canonical_record_set_fields(b).as_ref()
            }
            (Self::Subset(a), Self::Subset(b)) | (Self::Seq(a), Self::Seq(b)) => a == b,
            (Self::Union(a), Self::Union(b))
            | (Self::Intersect(a), Self::Intersect(b))
            | (Self::Cross(a), Self::Cross(b)) => a == b,
            (Self::Diff(la, ra), Self::Diff(lb, rb)) => la == lb && ra == rb,
            _ => false,
        }
    }
}

impl Eq for LazySet {}

impl PartialOrd for LazySet {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for LazySet {
    fn cmp(&self, other: &Self) -> Ordering {
        let ra = self.cmp_rank();
        let rb = other.cmp_rank();
        if ra != rb {
            return ra.cmp(&rb);
        }
        match (self, other) {
            (Self::Builtin(a), Self::Builtin(b)) => a.cmp(b),
            (
                Self::FuncSet {
                    domain: da,
                    codomain: ca,
                },
                Self::FuncSet {
                    domain: db,
                    codomain: cb,
                },
            ) => da.cmp(db).then_with(|| ca.cmp(cb)),
            (Self::RecordSet(a), Self::RecordSet(b)) => {
                canonical_record_set_fields(a).cmp(&canonical_record_set_fields(b))
            }
            (Self::Subset(a), Self::Subset(b)) | (Self::Seq(a), Self::Seq(b)) => a.cmp(b),
            (Self::Union(a), Self::Union(b))
            | (Self::Intersect(a), Self::Intersect(b))
            | (Self::Cross(a), Self::Cross(b)) => a.cmp(b),
            (Self::Diff(la, ra), Self::Diff(lb, rb)) => la.cmp(lb).then_with(|| ra.cmp(rb)),
            _ => unreachable!("rank matched"),
        }
    }
}

impl std::hash::Hash for LazySet {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.cmp_rank().hash(state);
        match self {
            Self::Builtin(b) => b.hash(state),
            Self::FuncSet { domain, codomain } => {
                domain.hash(state);
                codomain.hash(state);
            }
            Self::RecordSet(fields) => {
                canonical_record_set_fields(fields).hash(state);
            }
            Self::Subset(s) | Self::Seq(s) => s.hash(state),
            Self::Union(parts) | Self::Intersect(parts) | Self::Cross(parts) => parts.hash(state),
            Self::Diff(l, r) => {
                l.hash(state);
                r.hash(state);
            }
        }
    }
}

/// One step in a value-level `EXCEPT` update path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExceptPathKey {
    Field(StrId),
    Index(Vec<Value>),
}

/// Canonical TLA+ value.
///
/// Every mathematical TLA+ value has a single canonical variant:
/// - Empty set `{}` is always `AtomSet(0)`.
/// - Sets whose elements are exclusively `Atom(id)` with `id.0 < 64` are `AtomSet(mask)`.
/// - Contiguous integer ranges `lo..hi` with `lo < hi` are `IntRange(lo, hi)`.
/// - All other finite non-empty sets are strictly sorted, deduplicated `Set`.
/// - Empty function and 1-indexed sequences are `Seq`.
/// - Non-empty functions with all-`Str` keys are `Record`, sorted by `StrId`.
/// - Non-empty functions with all-`Atom` keys are `AtomFunc`, sorted by `AtomId`.
/// - All other non-empty functions are `Func`, sorted by key `Value`.
#[derive(Clone, Debug)]
pub enum Value {
    Bool(bool),
    Int(i64),
    Str(StrId),
    Atom(AtomId),
    AtomSet(u64),
    IntRange(i64, i64),
    Set(Arc<[Value]>),
    Seq(Arc<[Value]>),
    Record(Arc<[(StrId, Value)]>),
    AtomFunc(Arc<[(AtomId, Value)]>),
    Func(Arc<[(Value, Value)]>),
    LazySet(Arc<LazySet>),
}

/// Complete state vector indexed by [`crate::VarId`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct State(pub Box<[Value]>);

/// Partial state vector used while solving `Init` and `Next` actions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartialState(pub Box<[Option<Value>]>);

impl PartialState {
    /// Creates an unassigned partial state of `num_vars` variables.
    #[must_use]
    pub fn new(num_vars: usize) -> Self {
        Self(vec![None; num_vars].into_boxed_slice())
    }

    /// Converts a fully assigned partial state into a [`State`].
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::UnboundVar`] if any variable slot is `None`.
    pub fn into_state(self, var_names: &[String], span: Span) -> EvalResult<State> {
        let mut out = Vec::with_capacity(self.0.len());
        for (idx, slot) in self.0.into_vec().into_iter().enumerate() {
            if let Some(v) = slot {
                out.push(v);
            } else {
                let name = var_names
                    .get(idx)
                    .cloned()
                    .unwrap_or_else(|| format!("var#{idx}"));
                return Err(EvalError::new(
                    EvalErrorKind::UnboundVar { var: name },
                    span,
                ));
            }
        }
        Ok(State(out.into_boxed_slice()))
    }
}

/// Model-value permutation used for `SYMMETRY` canonicalization.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Perm {
    map: Box<[AtomId]>,
    moved_mask: u64,
    is_id: bool,
}

impl Perm {
    /// Constructs the identity permutation over `num_atoms` model values.
    ///
    /// # Panics
    ///
    /// Panics if `num_atoms > u16::MAX as usize`.
    #[must_use]
    pub fn identity(num_atoms: usize) -> Self {
        let map: Vec<AtomId> = (0..num_atoms)
            .map(|i| AtomId(u16::try_from(i).expect("atom index fits u16")))
            .collect();
        Self {
            map: map.into_boxed_slice(),
            moved_mask: 0,
            is_id: true,
        }
    }

    /// Constructs a permutation from an explicit atom mapping table.
    #[must_use]
    pub fn from_mapping(map: Vec<AtomId>) -> Self {
        let mut moved_mask = 0u64;
        let mut is_id = true;
        for (idx, &target) in map.iter().enumerate() {
            if usize::from(target.0) != idx {
                is_id = false;
                if idx < 64 {
                    moved_mask |= 1u64 << idx;
                }
            }
        }
        Self {
            map: map.into_boxed_slice(),
            moved_mask,
            is_id,
        }
    }

    /// Composes two permutations (`self(other(x))`).
    ///
    /// # Panics
    ///
    /// Panics if `self` and `other` have different atom table sizes.
    #[must_use]
    pub fn compose(&self, other: &Self) -> Self {
        assert_eq!(self.map.len(), other.map.len());
        let composed: Vec<AtomId> = other.map.iter().map(|&a| self.map_atom(a)).collect();
        Self::from_mapping(composed)
    }

    /// Returns `true` if this is the identity permutation.
    #[must_use]
    pub const fn is_identity(&self) -> bool {
        self.is_id
    }

    /// Maps a single [`AtomId`] through the permutation.
    #[inline]
    #[must_use]
    pub fn map_atom(&self, a: AtomId) -> AtomId {
        self.map.get(usize::from(a.0)).copied().unwrap_or(a)
    }

    /// Tries to map an `AtomSet(u64)` bitmask through the permutation,
    /// returning `None` if any atom in `mask` maps to an index `>= 64`.
    #[inline]
    #[must_use]
    pub fn try_map_atom_set(&self, mask: u64) -> Option<u64> {
        if self.is_id || (mask & self.moved_mask) == 0 {
            return Some(mask);
        }
        let mut out = 0u64;
        let mut bits = mask;
        while bits != 0 {
            let bit = bits.trailing_zeros();
            bits &= bits - 1;
            let mapped = self.map_atom(AtomId(u16::from(u8::try_from(bit).unwrap_or(0))));
            if mapped.0 >= 64 {
                return None;
            }
            out |= 1u64 << mapped.0;
        }
        Some(out)
    }

    /// Maps an `AtomSet(u64)` bitmask through the permutation.
    ///
    /// # Panics
    ///
    /// Panics if any atom in `mask` maps to an index `>= 64`.
    #[inline]
    #[must_use]
    pub fn map_atom_set(&self, mask: u64) -> u64 {
        self.try_map_atom_set(mask)
            .expect("atom permutation escaped 64-bit AtomSet")
    }

    /// Bitmask of low atom indices (`< 64`) moved by this permutation.
    #[inline]
    #[must_use]
    pub const fn moved_mask(&self) -> u64 {
        self.moved_mask
    }

    /// Number of atoms covered by this permutation table.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether the atom table is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Exposes the underlying mapping slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[AtomId] {
        &self.map
    }
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::Atom(a), Self::Atom(b)) => a == b,
            (Self::AtomSet(a), Self::AtomSet(b)) => a == b,
            (Self::IntRange(a0, a1), Self::IntRange(b0, b1)) => a0 == b0 && a1 == b1,
            (Self::Set(a), Self::Set(b)) | (Self::Seq(a), Self::Seq(b)) => a == b,
            (Self::Record(a), Self::Record(b)) => a == b,
            (Self::AtomFunc(a), Self::AtomFunc(b)) => a == b,
            (Self::Func(a), Self::Func(b)) => a == b,
            (Self::LazySet(a), Self::LazySet(b)) => {
                if a == b {
                    return true;
                }
                if a.is_finite()
                    && b.is_finite()
                    && let (Ok(ca), Ok(cb)) = (self.to_canonical(), other.to_canonical())
                {
                    return ca == cb;
                }
                false
            }
            (Self::LazySet(l), rhs) if l.is_finite() => {
                self.to_canonical().is_ok_and(|ca| &ca == rhs)
            }
            (lhs, Self::LazySet(r)) if r.is_finite() => {
                other.to_canonical().is_ok_and(|cb| lhs == &cb)
            }
            _ => false,
        }
    }
}

impl Eq for Value {}

impl PartialOrd for Value {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Value {
    fn cmp(&self, other: &Self) -> Ordering {
        if matches!(self, Self::LazySet(l) if l.is_finite())
            && let Ok(ca) = self.to_canonical()
        {
            return ca.cmp(other);
        }
        if matches!(other, Self::LazySet(l) if l.is_finite())
            && let Ok(cb) = other.to_canonical()
        {
            return self.cmp(&cb);
        }
        let rank = |v: &Self| -> u8 {
            match v {
                Self::Bool(_) => 0,
                Self::Int(_) => 1,
                Self::Str(_) => 2,
                Self::Atom(_) => 3,
                Self::AtomSet(_) => 4,
                Self::IntRange(_, _) => 5,
                Self::Set(_) => 6,
                Self::Seq(_) => 7,
                Self::Record(_) => 8,
                Self::AtomFunc(_) => 9,
                Self::Func(_) => 10,
                Self::LazySet(_) => 11,
            }
        };
        let ra = rank(self);
        let rb = rank(other);
        if ra != rb {
            return ra.cmp(&rb);
        }
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => a.cmp(b),
            (Self::Int(a), Self::Int(b)) => a.cmp(b),
            (Self::Str(a), Self::Str(b)) => a.cmp(b),
            (Self::Atom(a), Self::Atom(b)) => a.cmp(b),
            (Self::AtomSet(a), Self::AtomSet(b)) => a.cmp(b),
            (Self::IntRange(a0, a1), Self::IntRange(b0, b1)) => a0.cmp(b0).then_with(|| a1.cmp(b1)),
            (Self::Set(a), Self::Set(b)) | (Self::Seq(a), Self::Seq(b)) => a.cmp(b),
            (Self::Record(a), Self::Record(b)) => a.cmp(b),
            (Self::AtomFunc(a), Self::AtomFunc(b)) => a.cmp(b),
            (Self::Func(a), Self::Func(b)) => a.cmp(b),
            (Self::LazySet(a), Self::LazySet(b)) => a.cmp(b),
            _ => unreachable!("rank matched"),
        }
    }
}

impl std::hash::Hash for Value {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        if let Self::LazySet(l) = self
            && l.is_finite()
            && let Ok(ca) = self.to_canonical()
        {
            ca.hash(state);
            return;
        }
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Bool(b) => b.hash(state),
            Self::Int(n) => n.hash(state),
            Self::Str(s) => s.hash(state),
            Self::Atom(a) => a.hash(state),
            Self::AtomSet(m) => m.hash(state),
            Self::IntRange(lo, hi) => {
                lo.hash(state);
                hi.hash(state);
            }
            Self::Set(s) | Self::Seq(s) => s.hash(state),
            Self::Record(r) => r.hash(state),
            Self::AtomFunc(f) => f.hash(state),
            Self::Func(f) => f.hash(state),
            Self::LazySet(l) => l.hash(state),
        }
    }
}

impl LazySet {
    /// Returns `true` if this lazy set has finitely many elements and can be enumerated.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        match self {
            Self::Builtin(_) | Self::Seq(_) => false,
            Self::FuncSet { domain, codomain } => domain.is_finite() && codomain.is_finite(),
            Self::RecordSet(fields) => fields.iter().all(|(_, s)| s.is_finite()),
            Self::Subset(s) => s.is_finite(),
            Self::Union(parts) | Self::Cross(parts) => parts.iter().all(Value::is_finite),
            Self::Intersect(parts) => parts.iter().any(Value::is_finite),
            Self::Diff(lhs, _) => lhs.is_finite(),
        }
    }

    /// Returns `true` if `self` is a Cartesian product with at least one empty factor.
    #[must_use]
    pub fn is_empty_cross(&self) -> bool {
        matches!(self, Self::Cross(parts) if parts.iter().any(Value::is_empty_set))
    }
}

impl Value {
    /// Canonical empty set `{}`.
    #[must_use]
    pub const fn empty_set() -> Self {
        Self::AtomSet(0)
    }

    /// Canonical empty sequence `<<>>` (also the empty function).
    #[must_use]
    pub fn empty_seq() -> Self {
        Self::Seq(Arc::from([]))
    }

    /// Canonical boolean domain `BOOLEAN = {FALSE, TRUE}`.
    #[must_use]
    pub fn boolean_set() -> Self {
        Self::Set(Arc::from([Self::Bool(false), Self::Bool(true)]))
    }

    /// Returns `true` if `self` is a set value (finite or lazy).
    #[must_use]
    pub const fn is_set(&self) -> bool {
        matches!(
            self,
            Self::AtomSet(_) | Self::IntRange(_, _) | Self::Set(_) | Self::LazySet(_)
        )
    }

    /// Returns `true` if `self` is or recursively contains a `LazySet`.
    #[must_use]
    pub fn has_lazy_set(&self) -> bool {
        match self {
            Self::LazySet(_) => true,
            Self::Set(items) | Self::Seq(items) => items.iter().any(Self::has_lazy_set),
            Self::Record(fields) => fields.iter().any(|(_, v)| v.has_lazy_set()),
            Self::AtomFunc(entries) => entries.iter().any(|(_, v)| v.has_lazy_set()),
            Self::Func(entries) => entries
                .iter()
                .any(|(k, v)| k.has_lazy_set() || v.has_lazy_set()),
            _ => false,
        }
    }

    /// Returns `true` if `self` is or recursively contains a non-finite, non-empty-cross `LazySet`.
    #[must_use]
    pub fn contains_infinite_lazy_set(&self) -> bool {
        if !self.has_lazy_set() {
            return false;
        }
        self.contains_infinite_lazy_set_slow()
    }

    #[cold]
    fn contains_infinite_lazy_set_slow(&self) -> bool {
        match self {
            Self::LazySet(l) => !l.is_finite() && !l.is_empty_cross(),
            Self::Set(items) | Self::Seq(items) => {
                items.iter().any(Self::contains_infinite_lazy_set)
            }
            Self::Record(fields) => fields.iter().any(|(_, v)| v.contains_infinite_lazy_set()),
            Self::AtomFunc(entries) => entries.iter().any(|(_, v)| v.contains_infinite_lazy_set()),
            Self::Func(entries) => entries
                .iter()
                .any(|(k, v)| k.contains_infinite_lazy_set() || v.contains_infinite_lazy_set()),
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
    pub fn tla_eq(&self, other: &Self, span: Span) -> EvalResult<bool> {
        if !self.has_lazy_set() && !other.has_lazy_set() {
            return Ok(self == other);
        }
        self.tla_eq_slow(other, span)
    }

    fn tla_eq_slow(&self, other: &Self, span: Span) -> EvalResult<bool> {
        if matches!(self, Self::LazySet(_)) || matches!(other, Self::LazySet(_)) {
            return self.tla_eq_lazy(other, span);
        }
        match (self, other) {
            (Self::Set(a), Self::Set(b)) | (Self::Seq(a), Self::Seq(b)) => {
                if a.len() != b.len() {
                    return Ok(false);
                }
                for (x, y) in a.iter().zip(b.iter()) {
                    if !x.tla_eq(y, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (Self::Record(a), Self::Record(b)) => {
                if a.len() != b.len() {
                    return Ok(false);
                }
                for ((ka, va), (kb, vb)) in a.iter().zip(b.iter()) {
                    if ka != kb || !va.tla_eq(vb, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (Self::AtomFunc(a), Self::AtomFunc(b)) => {
                if a.len() != b.len() {
                    return Ok(false);
                }
                for ((ka, va), (kb, vb)) in a.iter().zip(b.iter()) {
                    if ka != kb || !va.tla_eq(vb, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (Self::Func(a), Self::Func(b)) => {
                if a.len() != b.len() {
                    return Ok(false);
                }
                for ((ka, va), (kb, vb)) in a.iter().zip(b.iter()) {
                    if !ka.tla_eq(kb, span)? || !va.tla_eq(vb, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => {
                let both_sets = self.is_set() && other.is_set();
                let same_size_sets =
                    both_sets && self.cardinality(span).ok() == other.cardinality(span).ok();
                if (!both_sets || same_size_sets)
                    && (self.contains_infinite_lazy_set() || other.contains_infinite_lazy_set())
                {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Attempted to compare infinite set".to_owned(),
                        },
                        span,
                    ));
                }
                Ok(false)
            }
        }
    }

    fn tla_eq_lazy(&self, other: &Self, span: Span) -> EvalResult<bool> {
        if let (Self::LazySet(a), Self::LazySet(b)) = (self, other)
            && let (LazySet::Builtin(x), LazySet::Builtin(y)) = (a.as_ref(), b.as_ref())
        {
            return match (x, y) {
                (x, y) if x == y => Ok(true),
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
        if !self.is_set() || !other.is_set() {
            if matches!(self, Self::LazySet(l) if !l.is_finite())
                || matches!(other, Self::LazySet(l) if !l.is_finite())
                || self.contains_infinite_lazy_set()
                || other.contains_infinite_lazy_set()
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
        if let (Self::LazySet(la), Self::LazySet(lb)) = (self, other) {
            match (la.as_ref(), lb.as_ref()) {
                (LazySet::Subset(a), LazySet::Subset(b)) | (LazySet::Seq(a), LazySet::Seq(b)) => {
                    return a.tla_eq(b, span);
                }
                (
                    LazySet::FuncSet {
                        domain: d1,
                        codomain: r1,
                    },
                    LazySet::FuncSet {
                        domain: d2,
                        codomain: r2,
                    },
                ) => return Ok(d1.tla_eq(d2, span)? && r1.tla_eq(r2, span)?),
                _ => {}
            }
        }
        if let Self::LazySet(la) = self
            && let LazySet::Subset(base) = la.as_ref()
            && Self::subset_base_exceeds_enum_limit(base, span)?
        {
            return Self::subset_gt24_eq_non_subset(base, other, span);
        }
        if let Self::LazySet(lb) = other
            && let LazySet::Subset(base) = lb.as_ref()
            && Self::subset_base_exceeds_enum_limit(base, span)?
        {
            return Self::subset_gt24_eq_non_subset(base, self, span);
        }
        let ca = self.to_canonical_with_span(span)?;
        let cb = other.to_canonical_with_span(span)?;
        if ca.has_lazy_set() || cb.has_lazy_set() {
            return ca.tla_eq_slow(&cb, span);
        }
        Ok(ca == cb)
    }

    /// Returns `true` if this value is the empty set `{}`.
    #[must_use]
    pub fn is_empty_set(&self) -> bool {
        match self {
            Self::AtomSet(0) => true,
            Self::LazySet(l) if l.is_finite() => match l.as_ref() {
                LazySet::FuncSet { domain, codomain } => {
                    !domain.is_empty_set() && codomain.is_empty_set()
                }
                LazySet::Subset(_) | LazySet::Builtin(_) | LazySet::Seq(_) => false,
                LazySet::RecordSet(fields) => fields.iter().any(|(_, s)| s.is_empty_set()),
                LazySet::Cross(parts) => parts.iter().any(Self::is_empty_set),
                LazySet::Union(parts) => parts.iter().all(Self::is_empty_set),
                LazySet::Intersect(_) | LazySet::Diff(_, _) => {
                    self.enumerate().is_ok_and(|items| items.is_empty())
                }
            },
            _ => false,
        }
    }

    /// Returns `true` if this value is a finite set (or finite lazy set).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        match self {
            Self::AtomSet(_) | Self::IntRange(_, _) | Self::Set(_) => true,
            Self::LazySet(l) => l.is_finite(),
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
    pub fn is_finite_set(&self, span: Span) -> EvalResult<bool> {
        self.ensure_is_set(span)?;
        if let Self::LazySet(lazy) = self {
            match lazy.as_ref() {
                LazySet::Intersect(parts)
                    if !parts.iter().any(|p| {
                        p.is_finite() || matches!(p, Self::LazySet(l) if l.is_empty_cross())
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
                LazySet::Diff(lhs, rhs) if !lhs.is_finite() && !rhs.is_finite() => {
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

    /// Constructs the canonical representation of `lo..hi`.
    #[must_use]
    pub fn make_int_range(lo: i64, hi: i64) -> Self {
        match hi.cmp(&lo) {
            Ordering::Less => Self::AtomSet(0),
            Ordering::Equal => Self::Set(Arc::from([Self::Int(lo)])),
            Ordering::Greater => Self::IntRange(lo, hi),
        }
    }

    /// Normalizes a vector of set elements into the canonical finite set variant.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] if an element is an infinite `LazySet`.
    pub fn make_set(mut items: Vec<Self>, span: Span) -> EvalResult<Self> {
        if items.is_empty() {
            return Ok(Self::AtomSet(0));
        }
        for item in &mut items {
            if item.has_lazy_set() {
                *item = item.canonicalize_finite_lazy_sets(span)?;
            }
        }
        if items.len() >= 2 && items.iter().any(Self::has_lazy_set) {
            return Self::make_set_lazy(items, span);
        }
        let mut atom_mask = 0u64;
        let mut all_small_atoms = true;
        for item in &items {
            if let Self::Atom(a) = item
                && a.0 < 64
            {
                atom_mask |= 1u64 << a.0;
                continue;
            }
            all_small_atoms = false;
            break;
        }
        if all_small_atoms {
            return Ok(Self::AtomSet(atom_mask));
        }

        items.sort();
        items.dedup();
        if items.len() >= 2
            && let (Some(Self::Int(first)), Some(Self::Int(last))) = (items.first(), items.last())
            && items.iter().all(|v| matches!(v, Self::Int(_)))
            && let Some(span_len) = last.checked_sub(*first).and_then(|d| d.checked_add(1))
            && usize::try_from(span_len).ok() == Some(items.len())
        {
            return Ok(Self::IntRange(*first, *last));
        }
        Ok(Self::Set(Arc::from(items)))
    }

    #[cold]
    fn make_set_lazy(items: Vec<Self>, span: Span) -> EvalResult<Self> {
        let mut unique: Vec<Self> = Vec::with_capacity(items.len());
        for item in items {
            let mut dup = false;
            for prev in &unique {
                if prev.tla_eq(&item, span)? {
                    dup = true;
                    break;
                }
            }
            if !dup {
                unique.push(item);
            }
        }
        unique.sort();
        Ok(Self::Set(Arc::from(unique)))
    }

    /// Constructs a canonical record or empty sequence from `(field, value)` pairs.
    #[must_use]
    pub fn make_record(mut fields: Vec<(StrId, Self)>) -> Self {
        if fields.is_empty() {
            return Self::empty_seq();
        }
        fields.sort_by_key(|(k, _)| *k);
        fields.dedup_by_key(|(k, _)| *k);
        Self::Record(Arc::from(fields))
    }

    /// Constructs a canonical function from `(key, value)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] if any key is an infinite `LazySet`.
    pub fn make_func(mut pairs: Vec<(Self, Self)>, span: Span) -> EvalResult<Self> {
        if pairs.is_empty() {
            return Ok(Self::empty_seq());
        }
        for (k, _) in &mut pairs {
            if k.has_lazy_set() {
                *k = k.canonicalize_finite_lazy_sets(span)?;
            }
        }
        if pairs.iter().any(|(k, _)| k.has_lazy_set()) {
            let mut checked: Vec<(Self, Self)> = Vec::with_capacity(pairs.len());
            for (k, v) in pairs {
                let mut dup = false;
                for (ek, _) in &checked {
                    if ek.tla_eq(&k, span)? {
                        dup = true;
                    }
                }
                if !dup {
                    checked.push((k, v));
                }
            }
            pairs = checked;
        }
        pairs.sort_by(|(a, _), (b, _)| a.cmp(b));
        pairs.dedup_by(|(a, _), (b, _)| a == b);

        // Check 1..=n sequence.
        let mut is_seq = true;
        for (idx, (k, _)) in pairs.iter().enumerate() {
            let expected = i64::try_from(idx + 1).unwrap_or(i64::MAX);
            if *k != Self::Int(expected) {
                is_seq = false;
                break;
            }
        }
        if is_seq {
            let vals: Vec<Self> = pairs.into_iter().map(|(_, v)| v).collect();
            return Ok(Self::Seq(Arc::from(vals)));
        }

        // Check all Str keys -> Record.
        if pairs.iter().all(|(k, _)| matches!(k, Self::Str(_))) {
            let mut rec: Vec<(StrId, Self)> = pairs
                .into_iter()
                .map(|(k, v)| match k {
                    Self::Str(s) => (s, v),
                    _ => unreachable!(),
                })
                .collect();
            rec.sort_by_key(|(s, _)| *s);
            return Ok(Self::Record(Arc::from(rec)));
        }

        // Check all Atom keys -> AtomFunc.
        if pairs.iter().all(|(k, _)| matches!(k, Self::Atom(_))) {
            let mut af: Vec<(AtomId, Self)> = pairs
                .into_iter()
                .map(|(k, v)| match k {
                    Self::Atom(a) => (a, v),
                    _ => unreachable!(),
                })
                .collect();
            af.sort_by_key(|(a, _)| *a);
            return Ok(Self::AtomFunc(Arc::from(af)));
        }

        Ok(Self::Func(Arc::from(pairs)))
    }

    /// Constructs a canonical set `[domain -> codomain]` lazily.
    #[must_use]
    pub fn make_func_set(domain: Self, codomain: Self) -> Self {
        Self::LazySet(Arc::new(LazySet::FuncSet { domain, codomain }))
    }

    /// Constructs a record set `[f1 : S1, ...]` lazily, preserving source field
    /// declaration order while deduplicating repeated field names.
    #[must_use]
    pub fn make_record_set(fields: Vec<(StrId, Self)>) -> Self {
        let mut deduped: Vec<(StrId, Self)> = Vec::with_capacity(fields.len());
        for (k, v) in fields {
            if !deduped.iter().any(|(ek, _)| *ek == k) {
                deduped.push((k, v));
            }
        }
        Self::LazySet(Arc::new(LazySet::RecordSet(Arc::from(deduped))))
    }

    /// Constructs `SUBSET S` lazily.
    #[must_use]
    pub fn make_subset(set: Self) -> Self {
        Self::LazySet(Arc::new(LazySet::Subset(set)))
    }

    /// Constructs `Seq(S)` lazily.
    #[must_use]
    pub fn make_seq_set(set: Self) -> Self {
        Self::LazySet(Arc::new(LazySet::Seq(set)))
    }

    /// Constructs `S \cup T`, evaluating eagerly when both are finite non-lazy sets.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not sets.
    pub fn union(&self, other: &Self, span: Span) -> EvalResult<Self> {
        self.ensure_is_set(span)?;
        other.ensure_is_set(span)?;
        match (self, other) {
            (Self::AtomSet(a), Self::AtomSet(b)) => Ok(Self::AtomSet(a | b)),
            (Self::LazySet(_), _) | (_, Self::LazySet(_))
                if !self.is_finite() || !other.is_finite() =>
            {
                Ok(Self::LazySet(Arc::new(LazySet::Union(Arc::from([
                    self.clone(),
                    other.clone(),
                ])))))
            }
            _ => {
                let mut items = self.enumerate_at(span)?;
                items.extend(other.enumerate_at(span)?);
                Self::make_set(items, span)
            }
        }
    }

    /// Constructs `S \cap T`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not sets.
    pub fn intersect(&self, other: &Self, span: Span) -> EvalResult<Self> {
        self.ensure_is_set(span)?;
        other.ensure_is_set(span)?;
        match (self, other) {
            (Self::AtomSet(a), Self::AtomSet(b)) => Ok(Self::AtomSet(a & b)),
            (Self::IntRange(a0, a1), Self::IntRange(b0, b1)) => {
                Ok(Self::make_int_range((*a0).max(*b0), (*a1).min(*b1)))
            }
            _ if matches!(self, Self::LazySet(l) if l.is_empty_cross())
                || matches!(other, Self::LazySet(l) if l.is_empty_cross()) =>
            {
                Ok(Self::AtomSet(0))
            }
            _ if !self.is_finite() && !other.is_finite() => {
                Ok(Self::LazySet(Arc::new(LazySet::Intersect(Arc::from([
                    self.clone(),
                    other.clone(),
                ])))))
            }
            _ => {
                let (finite_side, check_side) = if self.is_finite() {
                    (self, other)
                } else {
                    (other, self)
                };
                let mut out = Vec::new();
                for elem in finite_side.enumerate_at(span)? {
                    if check_side.contains(&elem, span)? {
                        out.push(elem);
                    }
                }
                Self::make_set(out, span)
            }
        }
    }

    /// Constructs `S \ T`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not sets.
    pub fn set_diff(&self, other: &Self, span: Span) -> EvalResult<Self> {
        self.ensure_is_set(span)?;
        other.ensure_is_set(span)?;
        match (self, other) {
            (Self::AtomSet(a), Self::AtomSet(b)) => Ok(Self::AtomSet(a & !b)),
            _ if !self.is_finite() => Ok(Self::LazySet(Arc::new(LazySet::Diff(
                self.clone(),
                other.clone(),
            )))),
            _ => {
                let mut out = Vec::new();
                for elem in self.enumerate_at(span)? {
                    if !other.contains(&elem, span)? {
                        out.push(elem);
                    }
                }
                Self::make_set(out, span)
            }
        }
    }

    /// Constructs Cartesian product `sets[0] \X sets[1] \X ...`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if any operand is not a set.
    pub fn cross(sets: Vec<Self>, span: Span) -> EvalResult<Self> {
        for s in &sets {
            s.ensure_is_set(span)?;
        }
        Ok(Self::LazySet(Arc::new(LazySet::Cross(Arc::from(sets)))))
    }

    /// Ensures this value is a set variant.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if not a set.
    pub fn ensure_is_set(&self, span: Span) -> EvalResult<()> {
        if matches!(
            self,
            Self::AtomSet(_) | Self::IntRange(_, _) | Self::Set(_) | Self::LazySet(_)
        ) {
            Ok(())
        } else {
            Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Expected a set value".to_owned(),
                },
                span,
            ))
        }
    }

    /// Materializes a finite `LazySet` into its canonical finite `Set`/`AtomSet`/`IntRange`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] if `self` is infinite.
    pub fn to_canonical(&self) -> EvalResult<Self> {
        self.to_canonical_with_span(Span::default())
    }

    fn subset_base_exceeds_enum_limit(base: &Self, span: Span) -> EvalResult<bool> {
        if !base.is_finite() {
            return Ok(false);
        }
        Ok(base.cardinality(span)? > 24)
    }

    fn funcset_cardinality(domain: &Self, codomain: &Self, span: Span) -> EvalResult<i64> {
        if !domain.is_finite() || !codomain.is_finite() {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to compute Cardinality of infinite set".to_owned(),
                },
                span,
            ));
        }
        let d = domain.cardinality(span)?;
        let c = codomain.cardinality(span)?;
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

    fn funcset_exceeds_enum_limit(domain: &Self, codomain: &Self, span: Span) -> EvalResult<bool> {
        if !domain.is_finite() || !codomain.is_finite() {
            return Ok(false);
        }
        let d = domain.cardinality(span)?;
        let c = codomain.cardinality(span)?;
        if d == 0 || c <= 1 {
            return Ok(false);
        }
        Ok(u128::try_from(c)
            .ok()
            .zip(u32::try_from(d).ok())
            .and_then(|(cb, de)| cb.checked_pow(de))
            .is_none_or(|n| n > MAX_ENUM_SET_CARD_U128))
    }

    fn subset_gt24_eq_non_subset(base: &Self, other: &Self, span: Span) -> EvalResult<bool> {
        // `(Subset, Subset)` is handled before calling this helper, so if canonicalizing
        // `other` still yields a `LazySet`, reject rather than recursing into `tla_eq_lazy`.
        let canon_other = if matches!(other, Self::LazySet(_)) {
            let c = other.to_canonical_with_span(span)?;
            if matches!(c, Self::LazySet(_)) {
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
            other.clone()
        };
        let base_len = base.cardinality(span)?;
        let other_len = canon_other.cardinality(span)?;
        if !(0..63).contains(&base_len) || (1i64 << base_len) != other_len {
            return Ok(false);
        }
        if !canon_other.contains(&Self::empty_set(), span)? {
            return Ok(false);
        }
        Self::enumerate_subset(base, span).map(|_| unreachable!("base_len > 24 always errors"))
    }

    /// Materializes a finite `LazySet` using `span` for error attribution.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if infinite or invalid.
    pub fn to_canonical_with_span(&self, span: Span) -> EvalResult<Self> {
        match self {
            Self::LazySet(_) => {
                let items = self.enumerate_at(span)?;
                Self::make_set(items, span)
            }
            _ => Ok(self.clone()),
        }
    }

    /// Materializes any nested finite [`LazySet`] values inside tuples, records,
    /// sets, or functions while leaving infinite [`LazySet`] values intact.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if a finite lazy set fails to canonicalize.
    pub fn canonicalize_finite_lazy_sets(&self, span: Span) -> EvalResult<Self> {
        if !self.has_lazy_set() {
            return Ok(self.clone());
        }
        match self {
            Self::LazySet(l) => {
                if let LazySet::Subset(base) = l.as_ref()
                    && Self::subset_base_exceeds_enum_limit(base, span)?
                {
                    let canon_base = base.canonicalize_finite_lazy_sets(span)?;
                    return Ok(Self::LazySet(Arc::new(LazySet::Subset(canon_base))));
                }
                if let LazySet::FuncSet { domain, codomain } = l.as_ref()
                    && Self::funcset_exceeds_enum_limit(domain, codomain, span)?
                {
                    let canon_dom = domain.canonicalize_finite_lazy_sets(span)?;
                    let canon_cod = codomain.canonicalize_finite_lazy_sets(span)?;
                    return Ok(Self::LazySet(Arc::new(LazySet::FuncSet {
                        domain: canon_dom,
                        codomain: canon_cod,
                    })));
                }
                if l.is_finite() || l.is_empty_cross() {
                    self.to_canonical_with_span(span)
                } else {
                    Ok(self.clone())
                }
            }
            Self::Set(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items.iter() {
                    out.push(it.canonicalize_finite_lazy_sets(span)?);
                }
                Self::make_set(out, span)
            }
            Self::Seq(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items.iter() {
                    out.push(it.canonicalize_finite_lazy_sets(span)?);
                }
                Ok(Self::Seq(Arc::from(out)))
            }
            Self::Record(fields) => {
                let mut out = Vec::with_capacity(fields.len());
                for (k, v) in fields.iter() {
                    out.push((*k, v.canonicalize_finite_lazy_sets(span)?));
                }
                Ok(Self::Record(Arc::from(out)))
            }
            Self::AtomFunc(entries) => {
                let mut out = Vec::with_capacity(entries.len());
                for (k, v) in entries.iter() {
                    out.push((*k, v.canonicalize_finite_lazy_sets(span)?));
                }
                Ok(Self::AtomFunc(Arc::from(out)))
            }
            Self::Func(entries) => {
                let mut out = Vec::with_capacity(entries.len());
                for (k, v) in entries.iter() {
                    out.push((
                        k.canonicalize_finite_lazy_sets(span)?,
                        v.canonicalize_finite_lazy_sets(span)?,
                    ));
                }
                Self::make_func(out, span)
            }
            _ => Ok(self.clone()),
        }
    }

    /// Evaluates `elem \in self`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a set or if checking `elem \in Nat`/`Int`/`STRING`
    /// fails TLC's type check (e.g. `"five" \in Nat`).
    pub fn contains(&self, elem: &Self, span: Span) -> EvalResult<bool> {
        match self {
            Self::AtomSet(mask) => match elem {
                Self::Atom(a) if a.0 < 64 => Ok((mask & (1u64 << a.0)) != 0),
                _ if *mask != 0 && elem.contains_infinite_lazy_set() => Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to check membership of infinite set".to_owned(),
                    },
                    span,
                )),
                _ => Ok(false),
            },
            Self::IntRange(lo, hi) => match elem {
                Self::Int(n) => Ok(*n >= *lo && *n <= *hi),
                _ if *lo <= *hi && elem.contains_infinite_lazy_set() => Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to check membership of infinite set".to_owned(),
                    },
                    span,
                )),
                _ => Ok(false),
            },
            Self::Set(items) => {
                if elem.has_lazy_set() || items.iter().any(Self::has_lazy_set) {
                    for it in items.iter() {
                        if it.tla_eq(elem, span)? {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                } else {
                    Ok(items.binary_search(elem).is_ok())
                }
            }
            Self::LazySet(lazy) => Self::lazy_contains(lazy, elem, span),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Right-hand side of \\in must be a set".to_owned(),
                },
                span,
            )),
        }
    }

    fn lazy_contains(lazy: &LazySet, elem: &Self, span: Span) -> EvalResult<bool> {
        match lazy {
            LazySet::Builtin(BuiltinSet::Nat) => match elem {
                Self::Int(n) => Ok(*n >= 0),
                _ => Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Attempted to check if a non-integer value is an element of Nat."
                            .to_owned(),
                    },
                    span,
                )),
            },
            LazySet::Builtin(BuiltinSet::Int) => match elem {
                Self::Int(_) => Ok(true),
                _ => Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Attempted to check if a non-integer value is an element of Int."
                            .to_owned(),
                    },
                    span,
                )),
            },
            LazySet::Builtin(BuiltinSet::Str) => match elem {
                Self::Str(_) => Ok(true),
                _ => Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message:
                            "Attempted to check if a non-string value is an element of STRING."
                                .to_owned(),
                    },
                    span,
                )),
            },
            LazySet::FuncSet { domain, codomain } => {
                Self::func_set_contains(domain, codomain, elem, span)
            }
            LazySet::RecordSet(fields) => Self::record_set_contains(fields, elem, span),
            LazySet::Subset(base) => elem.is_subset_of(base, span),
            LazySet::Seq(base) => match elem {
                Self::Seq(items) => {
                    for x in items.iter() {
                        if !base.contains(x, span)? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                }
                _ => Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Attempted to check if non-sequence is in Seq(...)".to_owned(),
                    },
                    span,
                )),
            },
            LazySet::Union(parts) => {
                let mut first_err: Option<EvalError> = None;
                for p in parts.iter() {
                    match p.contains(elem, span) {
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
            LazySet::Intersect(parts) => {
                for p in parts.iter() {
                    if !p.contains(elem, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            LazySet::Diff(lhs, rhs) => Ok(lhs.contains(elem, span)? && !rhs.contains(elem, span)?),
            LazySet::Cross(sets) => match elem {
                Self::Seq(items) if items.len() == sets.len() => {
                    for (item, set) in items.iter().zip(sets.iter()) {
                        if !set.contains(item, span)? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                }
                Self::Seq(_) | Self::AtomFunc(_) | Self::Func(_) => Ok(false),
                _ => Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Attempted to check if non-tuple is in Cartesian product"
                            .to_owned(),
                    },
                    span,
                )),
            },
        }
    }

    fn func_set_contains(
        domain: &Self,
        codomain: &Self,
        elem: &Self,
        span: Span,
    ) -> EvalResult<bool> {
        match elem {
            Self::Seq(items) => {
                let dom_items = domain.enumerate_at(span)?;
                if dom_items.len() != items.len() {
                    return Ok(false);
                }
                for (idx, d) in dom_items.iter().enumerate() {
                    let expected = i64::try_from(idx + 1).unwrap_or(i64::MAX);
                    if *d != Self::Int(expected) {
                        return Ok(false);
                    }
                }
                for v in items.iter() {
                    if !codomain.contains(v, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Self::Record(fields) => {
                let dom_items = domain.enumerate_at(span)?;
                if dom_items.len() != fields.len() {
                    return Ok(false);
                }
                for d in &dom_items {
                    let Self::Str(sid) = d else {
                        return Ok(false);
                    };
                    if fields.binary_search_by_key(sid, |(k, _)| *k).is_err() {
                        return Ok(false);
                    }
                }
                for (_, v) in fields.iter() {
                    if !codomain.contains(v, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Self::AtomFunc(entries) => {
                let dom_items = domain.enumerate_at(span)?;
                if dom_items.len() != entries.len() {
                    return Ok(false);
                }
                for d in &dom_items {
                    let Self::Atom(aid) = d else {
                        return Ok(false);
                    };
                    if entries.binary_search_by_key(aid, |(k, _)| *k).is_err() {
                        return Ok(false);
                    }
                }
                for (_, v) in entries.iter() {
                    if !codomain.contains(v, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Self::Func(entries) => {
                let dom_items = domain.enumerate_at(span)?;
                if dom_items.len() != entries.len() {
                    return Ok(false);
                }
                let lazy_keys = entries.iter().any(|(k, _)| k.has_lazy_set());
                for d in &dom_items {
                    if lazy_keys || d.has_lazy_set() {
                        let mut matched = false;
                        for (k, _) in entries.iter() {
                            if k.tla_eq(d, span)? {
                                matched = true;
                                break;
                            }
                        }
                        if !matched {
                            return Ok(false);
                        }
                    } else if entries.binary_search_by(|(k, _)| k.cmp(d)).is_err() {
                        return Ok(false);
                    }
                }
                for (_, v) in entries.iter() {
                    if !codomain.contains(v, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Attempted to check if non-function is in function set".to_owned(),
                },
                span,
            )),
        }
    }

    fn record_set_contains(
        fields_spec: &[(StrId, Self)],
        elem: &Self,
        span: Span,
    ) -> EvalResult<bool> {
        if fields_spec.is_empty() {
            return match elem {
                Self::Record(rec) => Ok(rec.is_empty()),
                Self::Seq(items) if items.is_empty() => Ok(true),
                _ => Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Attempted to check if non-record is in set of records".to_owned(),
                    },
                    span,
                )),
            };
        }
        match elem {
            Self::Record(rec) => {
                if rec.len() != fields_spec.len() {
                    return Ok(false);
                }
                if fields_spec.windows(2).all(|w| w[0].0 < w[1].0) {
                    for ((fk, fv), (sk, sset)) in rec.iter().zip(fields_spec.iter()) {
                        if fk != sk || !sset.contains(fv, span)? {
                            return Ok(false);
                        }
                    }
                    return Ok(true);
                }
                for (sk, sset) in fields_spec {
                    let Ok(pos) = rec.binary_search_by_key(sk, |(fk, _)| *fk) else {
                        return Ok(false);
                    };
                    if !sset.contains(&rec[pos].1, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Self::Seq(items) if items.is_empty() => Ok(false),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Attempted to check if non-record is in set of records".to_owned(),
                },
                span,
            )),
        }
    }

    /// Evaluates `self \subseteq other`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not sets or `self` is infinite.
    pub fn is_subset_of(&self, other: &Self, span: Span) -> EvalResult<bool> {
        self.ensure_is_set(span)?;
        other.ensure_is_set(span)?;
        if let (Self::AtomSet(a), Self::AtomSet(b)) = (self, other) {
            return Ok((a & !b) == 0);
        }
        if let (Self::LazySet(la), Self::LazySet(lb)) = (self, other)
            && let (LazySet::Subset(a), LazySet::Subset(b)) = (la.as_ref(), lb.as_ref())
        {
            if !a.is_finite() {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to enumerate SUBSET of infinite set".to_owned(),
                    },
                    span,
                ));
            }
            return a.is_subset_of(b, span);
        }
        if let (Self::LazySet(la), Self::LazySet(lb)) = (self, other)
            && let (
                LazySet::FuncSet {
                    domain: d1,
                    codomain: r1,
                },
                LazySet::FuncSet {
                    domain: d2,
                    codomain: r2,
                },
            ) = (la.as_ref(), lb.as_ref())
            && d1.is_finite()
            && r1.is_finite()
            && d2.is_finite()
            && r2.is_finite()
        {
            if !d1.is_empty_set() && r1.is_empty_set() {
                return Ok(true);
            }
            return if d1.tla_eq(d2, span)? {
                if d1.is_empty_set() {
                    Ok(true)
                } else {
                    r1.is_subset_of(r2, span)
                }
            } else {
                Ok(false)
            };
        }
        if let Self::LazySet(la) = self
            && let LazySet::Subset(base) = la.as_ref()
            && Self::subset_base_exceeds_enum_limit(base, span)?
        {
            if !other.contains(&Self::empty_set(), span)? {
                return Ok(false);
            }
            if other.is_finite() {
                let base_len = base.cardinality(span)?;
                if let Ok(other_len) = other.cardinality(span)
                    && (!(0..63).contains(&base_len) || other_len < (1i64 << base_len))
                {
                    return Ok(false);
                }
            }
        }
        if let Self::LazySet(la) = self
            && let LazySet::FuncSet { domain, codomain } = la.as_ref()
            && Self::funcset_exceeds_enum_limit(domain, codomain, span)?
            && other.is_finite()
            && let Ok(fs_len) = Self::funcset_cardinality(domain, codomain, span)
            && let Ok(other_len) = other.cardinality(span)
            && other_len < fs_len
        {
            return Ok(false);
        }
        let has_lazy = self.has_lazy_set();
        let mut all_in = true;
        for elem in self.enumerate_at(span)? {
            if !other.contains(&elem, span)? {
                all_in = false;
                if !has_lazy {
                    return Ok(false);
                }
            }
        }
        Ok(all_in)
    }

    /// Returns the cardinality of a finite set.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if not a finite set.
    pub fn cardinality(&self, span: Span) -> EvalResult<i64> {
        let len = match self {
            Self::AtomSet(mask) => usize::try_from(mask.count_ones()).unwrap_or(0),
            Self::IntRange(lo, hi) => {
                let d = hi
                    .checked_sub(*lo)
                    .and_then(|v| v.checked_add(1))
                    .ok_or_else(|| {
                        EvalError::new(
                            EvalErrorKind::EvalFailure {
                                message: "Integer range cardinality overflow".to_owned(),
                            },
                            span,
                        )
                    })?;
                return Ok(d);
            }
            Self::Set(items) => items.len(),
            Self::LazySet(lazy) => {
                if let LazySet::Subset(base) = lazy.as_ref() {
                    if !base.is_finite() {
                        return Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: "Attempted to compute Cardinality of infinite set"
                                    .to_owned(),
                            },
                            span,
                        ));
                    }
                    let base_len = base.cardinality(span)?;
                    return if (0..63).contains(&base_len) {
                        Ok(1i64 << base_len)
                    } else {
                        Err(EvalError::new(
                            EvalErrorKind::EvalFailure {
                                message: "Cardinality of SUBSET overflows i64".to_owned(),
                            },
                            span,
                        ))
                    };
                }
                if let LazySet::FuncSet { domain, codomain } = lazy.as_ref() {
                    return Self::funcset_cardinality(domain, codomain, span);
                }
                let strictly_finite = lazy.is_finite()
                    && !matches!(
                        lazy.as_ref(),
                        LazySet::FuncSet { domain, codomain }
                            if !domain.is_finite() || !codomain.is_finite()
                    );
                if !strictly_finite {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Attempted to compute Cardinality of infinite set".to_owned(),
                        },
                        span,
                    ));
                }
                self.enumerate_at(span)?.len()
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

    /// Enumerates all elements of a finite set in deterministic order.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] if `self` is infinite, or `TypeError`
    /// if not a set.
    pub fn enumerate(&self) -> EvalResult<Vec<Self>> {
        self.enumerate_at(Span::default())
    }

    /// Enumerates all elements of a finite set with explicit error `span`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if infinite or not a set.
    pub fn enumerate_at(&self, span: Span) -> EvalResult<Vec<Self>> {
        match self {
            Self::AtomSet(raw_mask) => {
                let mut mask = *raw_mask;
                let mut out = Vec::with_capacity(mask.count_ones() as usize);
                while mask != 0 {
                    let bit = mask.trailing_zeros();
                    mask &= mask - 1;
                    out.push(Self::Atom(AtomId(u16::from(
                        u8::try_from(bit).unwrap_or(0),
                    ))));
                }
                Ok(out)
            }
            Self::IntRange(lo, hi) => Ok((*lo..=*hi).map(Self::Int).collect()),
            Self::Set(items) => Ok(items.iter().cloned().collect()),
            Self::LazySet(lazy) => Self::enumerate_lazy(lazy, span),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Cannot enumerate non-set value".to_owned(),
                },
                span,
            )),
        }
    }

    fn enumerate_lazy(lazy: &LazySet, span: Span) -> EvalResult<Vec<Self>> {
        match lazy {
            LazySet::Builtin(b) => {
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
            LazySet::Seq(_) => Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate infinite set Seq(...)".to_owned(),
                },
                span,
            )),
            LazySet::FuncSet { domain, codomain } => {
                Self::enumerate_func_set(domain, codomain, span)
            }
            LazySet::RecordSet(fields) => Self::enumerate_record_set(fields, span),
            LazySet::Subset(base) => Self::enumerate_subset(base, span),
            LazySet::Union(parts) => {
                let mut all = Vec::new();
                for p in parts.iter() {
                    all.extend(p.enumerate_at(span)?);
                }
                all.sort();
                all.dedup();
                Ok(all)
            }
            LazySet::Intersect(parts) => Self::enumerate_intersect(parts, span),
            LazySet::Diff(lhs, rhs) => {
                let candidates = lhs.enumerate_at(span)?;
                let mut out = Vec::new();
                for cand in candidates {
                    if !rhs.contains(&cand, span)? {
                        out.push(cand);
                    }
                }
                Ok(out)
            }
            LazySet::Cross(sets) => Self::enumerate_cross(sets, span),
        }
    }

    fn enumerate_func_set(domain: &Self, codomain: &Self, span: Span) -> EvalResult<Vec<Self>> {
        let dom = domain.enumerate_at(span)?;
        let cod = codomain.enumerate_at(span)?;
        if dom.is_empty() {
            return Ok(vec![Self::empty_seq()]);
        }
        if cod.is_empty() {
            return Ok(Vec::new());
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
        let mut acc: Vec<Vec<(Self, Self)>> = vec![Vec::with_capacity(dom.len())];
        for key in dom {
            let mut next = Vec::with_capacity(acc.len().saturating_mul(cod.len()));
            for prefix in &acc {
                for val in &cod {
                    let mut row = prefix.clone();
                    row.push((key.clone(), val.clone()));
                    next.push(row);
                }
            }
            acc = next;
        }
        let mut out = Vec::with_capacity(acc.len());
        for row in acc {
            out.push(Self::make_func(row, span)?);
        }
        out.sort();
        out.dedup();
        Ok(out)
    }

    fn enumerate_record_set(fields: &[(StrId, Self)], span: Span) -> EvalResult<Vec<Self>> {
        if fields.is_empty() {
            return Ok(vec![Self::empty_seq()]);
        }
        let mut acc: Vec<Vec<(StrId, Self)>> = vec![Vec::with_capacity(fields.len())];
        for (field_id, set_val) in fields {
            let elems = set_val.enumerate_at(span)?;
            if elems.is_empty() {
                return Ok(Vec::new());
            }
            let mut next = Vec::with_capacity(acc.len().saturating_mul(elems.len()));
            for prefix in &acc {
                for val in &elems {
                    let mut row = prefix.clone();
                    row.push((*field_id, val.clone()));
                    next.push(row);
                }
            }
            acc = next;
        }
        let mut out: Vec<Self> = acc.into_iter().map(Self::make_record).collect();
        out.sort();
        out.dedup();
        Ok(out)
    }

    fn enumerate_subset(base: &Self, span: Span) -> EvalResult<Vec<Self>> {
        if !base.is_finite() {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate SUBSET of infinite set".to_owned(),
                },
                span,
            ));
        }
        let elems = base.enumerate_at(span)?;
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
        let mut out = Vec::with_capacity(count);
        for mask in 0..count {
            let mut subset = Vec::new();
            for (bit, elem) in elems.iter().enumerate() {
                if (mask & (1usize << bit)) != 0 {
                    subset.push(elem.clone());
                }
            }
            out.push(Self::make_set(subset, span)?);
        }
        out.sort();
        out.dedup();
        Ok(out)
    }

    fn enumerate_intersect(parts: &[Self], span: Span) -> EvalResult<Vec<Self>> {
        if parts
            .iter()
            .any(|p| matches!(p, Self::LazySet(l) if l.is_empty_cross()))
        {
            return Ok(Vec::new());
        }
        let Some(idx) = parts.iter().position(Self::is_finite) else {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Cannot enumerate intersection of infinite sets".to_owned(),
                },
                span,
            ));
        };
        let candidates = parts[idx].enumerate_at(span)?;
        let mut out = Vec::new();
        for cand in candidates {
            let mut keep = true;
            for (j, p) in parts.iter().enumerate() {
                if j != idx && !p.contains(&cand, span)? {
                    keep = false;
                    break;
                }
            }
            if keep {
                out.push(cand);
            }
        }
        Ok(out)
    }

    fn enumerate_cross(sets: &[Self], span: Span) -> EvalResult<Vec<Self>> {
        let mut acc: Vec<Vec<Self>> = vec![Vec::with_capacity(sets.len())];
        for s in sets {
            let elems = s.enumerate_at(span)?;
            if elems.is_empty() {
                return Ok(Vec::new());
            }
            let mut next = Vec::with_capacity(acc.len().saturating_mul(elems.len()));
            for prefix in &acc {
                for elem in &elems {
                    let mut row = prefix.clone();
                    row.push(elem.clone());
                    next.push(row);
                }
            }
            acc = next;
        }
        let mut out: Vec<Self> = acc.into_iter().map(|r| Self::Seq(Arc::from(r))).collect();
        out.sort();
        out.dedup();
        Ok(out)
    }

    /// Evaluates function application `self[key]`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a function or `key \notin DOMAIN self`.
    #[inline]
    pub fn apply(&self, key: &Self, span: Span) -> EvalResult<Self> {
        match self {
            Self::Seq(items) => {
                let Self::Int(idx) = key else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Sequence index must be an integer".to_owned(),
                        },
                        span,
                    ));
                };
                let Some(pos) = idx.checked_sub(1).and_then(|v| usize::try_from(v).ok()) else {
                    return Err(EvalError::new(
                        EvalErrorKind::IndexOutOfBounds {
                            index: *idx,
                            len: items.len(),
                        },
                        span,
                    ));
                };
                let Some(val) = items.get(pos) else {
                    return Err(EvalError::new(
                        EvalErrorKind::IndexOutOfBounds {
                            index: *idx,
                            len: items.len(),
                        },
                        span,
                    ));
                };
                Ok(val.clone())
            }
            Self::Record(_) => {
                let Self::Str(sid) = key else {
                    return Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Key not in record domain".to_owned(),
                        },
                        span,
                    ));
                };
                self.field(*sid, span)
            }
            Self::AtomFunc(entries) => {
                let Self::Atom(aid) = key else {
                    return Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Key not in function domain".to_owned(),
                        },
                        span,
                    ));
                };
                match entries.binary_search_by_key(aid, |(k, _)| *k) {
                    Ok(idx) => Ok(entries[idx].1.clone()),
                    Err(_) => Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Atom key not in function domain".to_owned(),
                        },
                        span,
                    )),
                }
            }
            Self::Func(entries) => {
                if key.has_lazy_set() || entries.iter().any(|(k, _)| k.has_lazy_set()) {
                    let mut found: Option<Self> = None;
                    for (k, v) in entries.iter() {
                        if k.tla_eq(key, span)? && found.is_none() {
                            found = Some(v.clone());
                        }
                    }
                    return found.ok_or_else(|| {
                        EvalError::new(
                            EvalErrorKind::EvalFailure {
                                message: "Key not in function domain".to_owned(),
                            },
                            span,
                        )
                    });
                }
                match entries.binary_search_by(|(k, _)| k.cmp(key)) {
                    Ok(idx) => Ok(entries[idx].1.clone()),
                    Err(_) => Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Key not in function domain".to_owned(),
                        },
                        span,
                    )),
                }
            }
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Attempted to index a non-function value".to_owned(),
                },
                span,
            )),
        }
    }

    /// Evaluates record field access `self.field`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a record or lacks `field`.
    #[inline]
    pub fn field(&self, field: StrId, span: Span) -> EvalResult<Self> {
        match self {
            Self::Record(fields) => match fields.binary_search_by_key(&field, |(k, _)| *k) {
                Ok(idx) => Ok(fields[idx].1.clone()),
                Err(_) => Err(EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "Field not present in record".to_owned(),
                    },
                    span,
                )),
            },
            Self::Seq(items) if items.is_empty() => Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Field not present in empty record".to_owned(),
                },
                span,
            )),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Attempted field access on non-record value".to_owned(),
                },
                span,
            )),
        }
    }

    /// Evaluates `DOMAIN self`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a function, record, or sequence.
    pub fn domain(&self, span: Span) -> EvalResult<Self> {
        match self {
            Self::Seq(items) => Ok(Self::make_int_range(
                1,
                i64::try_from(items.len()).unwrap_or(i64::MAX),
            )),
            Self::Record(fields) => {
                let keys = fields.iter().map(|(k, _)| Self::Str(*k)).collect();
                Self::make_set(keys, span)
            }
            Self::AtomFunc(entries) => {
                let keys = entries.iter().map(|(k, _)| Self::Atom(*k)).collect();
                Self::make_set(keys, span)
            }
            Self::Func(entries) => {
                let keys = entries.iter().map(|(k, _)| k.clone()).collect();
                Self::make_set(keys, span)
            }
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "DOMAIN applied to non-function value".to_owned(),
                },
                span,
            )),
        }
    }

    #[cold]
    fn reject_infinite_except_key(key_val: &Self, non_empty: bool, span: Span) -> EvalResult<()> {
        if non_empty && key_val.contains_infinite_lazy_set() {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to compare infinite set".to_owned(),
                },
                span,
            ));
        }
        Ok(())
    }

    /// Evaluates a single `EXCEPT` path update `[self EXCEPT ![path] = f(@)]`.
    ///
    /// Matching TLC semantics, if any key along `path` is outside the target's
    /// domain, `self` is returned unchanged without error.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating `new_val_fn(@)` fails or a non-function
    /// container is indexed.
    pub fn except_at<F>(
        &self,
        path: &[ExceptPathKey],
        new_val_fn: F,
        span: Span,
    ) -> EvalResult<Self>
    where
        F: FnOnce(&Self) -> EvalResult<Self>,
    {
        let Some((head, tail)) = path.split_first() else {
            return new_val_fn(self);
        };
        let key_val = match head {
            ExceptPathKey::Field(fid) => Self::Str(*fid),
            ExceptPathKey::Index(args) => {
                if args.len() == 1 {
                    args[0].clone()
                } else {
                    Self::Seq(Arc::from(args.clone()))
                }
            }
        };
        match self {
            Self::Seq(items) => {
                let Self::Int(idx) = key_val else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Attempted to apply tuple to a non-integer argument."
                                .to_owned(),
                        },
                        span,
                    ));
                };
                let Some(pos) = idx.checked_sub(1).and_then(|v| usize::try_from(v).ok()) else {
                    return Ok(self.clone());
                };
                if pos >= items.len() {
                    return Ok(self.clone());
                }
                let updated = items[pos].except_at(tail, new_val_fn, span)?;
                let mut vec = items.to_vec();
                vec[pos] = updated;
                Ok(Self::Seq(Arc::from(vec)))
            }
            Self::Record(fields) => {
                let Self::Str(sid) = key_val else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Attempted to apply record to a non-string argument."
                                .to_owned(),
                        },
                        span,
                    ));
                };
                let Ok(pos) = fields.binary_search_by_key(&sid, |(k, _)| *k) else {
                    return Ok(self.clone());
                };
                let updated = fields[pos].1.except_at(tail, new_val_fn, span)?;
                let mut vec = fields.to_vec();
                vec[pos].1 = updated;
                Ok(Self::Record(Arc::from(vec)))
            }
            Self::AtomFunc(entries) => {
                let Self::Atom(aid) = key_val else {
                    Self::reject_infinite_except_key(&key_val, !entries.is_empty(), span)?;
                    return Ok(self.clone());
                };
                let Ok(pos) = entries.binary_search_by_key(&aid, |(k, _)| *k) else {
                    return Ok(self.clone());
                };
                let updated = entries[pos].1.except_at(tail, new_val_fn, span)?;
                let mut vec = entries.to_vec();
                vec[pos].1 = updated;
                Ok(Self::AtomFunc(Arc::from(vec)))
            }
            Self::Func(entries) => {
                let canon_key = key_val.canonicalize_finite_lazy_sets(span)?;
                let pos = if let Ok(p) = entries.binary_search_by(|(k, _)| k.cmp(&canon_key)) {
                    Some(p)
                } else {
                    let mut found = None;
                    for (idx, (k, _)) in entries.iter().enumerate() {
                        if k.tla_eq(&canon_key, span)? {
                            found = Some(idx);
                            break;
                        }
                    }
                    found
                };
                let Some(pos) = pos else {
                    Self::reject_infinite_except_key(&canon_key, !entries.is_empty(), span)?;
                    return Ok(self.clone());
                };
                let updated = entries[pos].1.except_at(tail, new_val_fn, span)?;
                let mut vec = entries.to_vec();
                vec[pos].1 = updated;
                Ok(Self::Func(Arc::from(vec)))
            }
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "EXCEPT applied to non-function value".to_owned(),
                },
                span,
            )),
        }
    }

    /// Combines two functions with `self @@ other` (`TLC!@@`, left-biased).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if either argument is not a function/record/sequence
    /// or comparing keys raises an evaluation error.
    pub fn func_combine(&self, other: &Self, span: Span) -> EvalResult<Self> {
        if !self.has_lazy_set() && !other.has_lazy_set() {
            let mut map = BTreeMap::new();
            for (k, v) in other.to_func_pairs(span)? {
                map.insert(k, v);
            }
            for (k, v) in self.to_func_pairs(span)? {
                map.insert(k, v);
            }
            return Self::make_func(map.into_iter().collect(), span);
        }
        let mut merged: Vec<(Self, Self)> = Vec::new();
        for (k, v) in self
            .to_func_pairs(span)?
            .into_iter()
            .chain(other.to_func_pairs(span)?)
        {
            let ck = if k.has_lazy_set() {
                k.canonicalize_finite_lazy_sets(span)?
            } else {
                k
            };
            let mut dup = false;
            for (ek, _) in &merged {
                if ek.tla_eq(&ck, span)? {
                    dup = true;
                }
            }
            if !dup {
                merged.push((ck, v));
            }
        }
        Self::make_func(merged, span)
    }

    /// Extracts `(key, value)` pairs from any function-like value.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if not a function, record, or sequence.
    pub fn to_func_pairs(&self, span: Span) -> EvalResult<Vec<(Self, Self)>> {
        match self {
            Self::Seq(items) => Ok(items
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    (
                        Self::Int(i64::try_from(i + 1).unwrap_or(i64::MAX)),
                        v.clone(),
                    )
                })
                .collect()),
            Self::Record(fields) => Ok(fields
                .iter()
                .map(|(k, v)| (Self::Str(*k), v.clone()))
                .collect()),
            Self::AtomFunc(entries) => Ok(entries
                .iter()
                .map(|(k, v)| (Self::Atom(*k), v.clone()))
                .collect()),
            Self::Func(entries) => Ok(entries.to_vec()),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Expected a function, record, or sequence".to_owned(),
                },
                span,
            )),
        }
    }

    fn permute_atom_set(mask: u64, perm: &Perm) -> Self {
        if let Some(out) = perm.try_map_atom_set(mask) {
            return Self::AtomSet(out);
        }
        let mut out = Vec::with_capacity(mask.count_ones() as usize);
        let mut bits = mask;
        while bits != 0 {
            let bit = bits.trailing_zeros();
            bits &= bits - 1;
            let mapped = perm.map_atom(AtomId(u16::from(u8::try_from(bit).unwrap_or(0))));
            out.push(Self::Atom(mapped));
        }
        out.sort();
        out.dedup();
        Self::Set(Arc::from(out))
    }

    fn permute_set(items: &[Self], perm: &Perm) -> Self {
        if items.is_empty() {
            return Self::AtomSet(0);
        }
        let mut permuted: Vec<Self> = items.iter().map(|v| v.permute(perm)).collect();
        let mut atom_mask = 0u64;
        let mut all_small_atoms = true;
        for item in &permuted {
            if let Self::Atom(a) = item
                && a.0 < 64
            {
                atom_mask |= 1u64 << a.0;
                continue;
            }
            all_small_atoms = false;
            break;
        }
        if all_small_atoms {
            return Self::AtomSet(atom_mask);
        }
        permuted.sort();
        permuted.dedup();
        Self::Set(Arc::from(permuted))
    }

    /// Applies model-value permutation `perm` recursively, keeping canonical ordering.
    #[must_use]
    pub fn permute(&self, perm: &Perm) -> Self {
        if perm.is_identity() {
            return self.clone();
        }
        match self {
            Self::Bool(_) | Self::Int(_) | Self::Str(_) | Self::IntRange(_, _) => self.clone(),
            Self::Atom(a) => Self::Atom(perm.map_atom(*a)),
            Self::AtomSet(mask) => Self::permute_atom_set(*mask, perm),
            Self::Set(items) => Self::permute_set(items, perm),
            Self::Seq(items) => {
                if items.is_empty() {
                    return self.clone();
                }
                let permuted: Vec<Self> = items.iter().map(|v| v.permute(perm)).collect();
                Self::Seq(Arc::from(permuted))
            }
            Self::Record(fields) => {
                let permuted: Vec<(StrId, Self)> =
                    fields.iter().map(|(k, v)| (*k, v.permute(perm))).collect();
                Self::Record(Arc::from(permuted))
            }
            Self::AtomFunc(entries) => {
                let mut permuted: Vec<(AtomId, Self)> = entries
                    .iter()
                    .map(|(k, v)| (perm.map_atom(*k), v.permute(perm)))
                    .collect();
                permuted.sort_by_key(|(k, _)| *k);
                Self::AtomFunc(Arc::from(permuted))
            }
            Self::Func(entries) => {
                let mut permuted: Vec<(Self, Self)> = entries
                    .iter()
                    .map(|(k, v)| (k.permute(perm), v.permute(perm)))
                    .collect();
                permuted.sort_by(|(a, _), (b, _)| a.cmp(b));
                Self::Func(Arc::from(permuted))
            }
            Self::LazySet(lazy) => {
                let mapped = match lazy.as_ref() {
                    LazySet::Builtin(b) => LazySet::Builtin(*b),
                    LazySet::FuncSet { domain, codomain } => LazySet::FuncSet {
                        domain: domain.permute(perm),
                        codomain: codomain.permute(perm),
                    },
                    LazySet::RecordSet(fields) => LazySet::RecordSet(Arc::from(
                        fields
                            .iter()
                            .map(|(k, v)| (*k, v.permute(perm)))
                            .collect::<Vec<_>>(),
                    )),
                    LazySet::Subset(s) => LazySet::Subset(s.permute(perm)),
                    LazySet::Seq(s) => LazySet::Seq(s.permute(perm)),
                    LazySet::Union(parts) => LazySet::Union(Arc::from(
                        parts.iter().map(|v| v.permute(perm)).collect::<Vec<_>>(),
                    )),
                    LazySet::Intersect(parts) => LazySet::Intersect(Arc::from(
                        parts.iter().map(|v| v.permute(perm)).collect::<Vec<_>>(),
                    )),
                    LazySet::Diff(l, r) => LazySet::Diff(l.permute(perm), r.permute(perm)),
                    LazySet::Cross(parts) => LazySet::Cross(Arc::from(
                        parts.iter().map(|v| v.permute(perm)).collect::<Vec<_>>(),
                    )),
                };
                Self::LazySet(Arc::new(mapped))
            }
        }
    }

    /// Formats the value in standard TLA+ / TLC syntax.
    #[must_use]
    pub fn format_tla(&self, intern: &InternTable) -> String {
        match self {
            Self::Bool(b) => if *b { "TRUE" } else { "FALSE" }.to_owned(),
            Self::Int(n) => n.to_string(),
            Self::Str(id) => format!("\"{}\"", escape_tla_str(&intern.get_str(*id))),
            Self::Atom(id) => intern.get_atom(*id),
            Self::AtomSet(mask) => {
                let mut parts = Vec::new();
                let mut bits = *mask;
                while bits != 0 {
                    let bit = bits.trailing_zeros();
                    bits &= bits - 1;
                    parts.push(intern.get_atom(AtomId(u16::from(u8::try_from(bit).unwrap_or(0)))));
                }
                format!("{{{}}}", parts.join(", "))
            }
            Self::IntRange(lo, hi) => format!("{lo}..{hi}"),
            Self::Set(items) => {
                let parts: Vec<String> = items.iter().map(|v| v.format_tla(intern)).collect();
                format!("{{{}}}", parts.join(", "))
            }
            Self::Seq(items) => {
                let parts: Vec<String> = items.iter().map(|v| v.format_tla(intern)).collect();
                format!("<<{}>>", parts.join(", "))
            }
            Self::Record(fields) => {
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(k, v)| format!("{} |-> {}", intern.get_str(*k), v.format_tla(intern)))
                    .collect();
                format!("[{}]", parts.join(", "))
            }
            Self::AtomFunc(entries) => {
                let parts: Vec<String> = entries
                    .iter()
                    .map(|(k, v)| format!("({} :> {})", intern.get_atom(*k), v.format_tla(intern)))
                    .collect();
                parts.join(" @@ ")
            }
            Self::Func(entries) => {
                let parts: Vec<String> = entries
                    .iter()
                    .map(|(k, v)| format!("({} :> {})", k.format_tla(intern), v.format_tla(intern)))
                    .collect();
                parts.join(" @@ ")
            }
            Self::LazySet(lazy) => format!("{lazy:?}"),
        }
    }

    /// Computes a canonical 128-bit fingerprint of this value.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] if `self` contains an infinite `LazySet`.
    pub fn fingerprint128(&self) -> EvalResult<u128> {
        let mut h = Sip128::new();
        self.feed_fingerprint(&mut h)?;
        Ok(h.finish())
    }

    fn feed_fingerprint(&self, h: &mut Sip128) -> EvalResult<()> {
        match self {
            Self::Bool(b) => {
                h.write_u8(0x01);
                h.write_u8(u8::from(*b));
            }
            Self::Int(n) => {
                h.write_u8(0x02);
                h.write_bytes(&n.to_le_bytes());
            }
            Self::Str(s) => {
                h.write_u8(0x03);
                h.write_bytes(&s.0.to_le_bytes());
            }
            Self::Atom(a) => {
                h.write_u8(0x04);
                h.write_bytes(&a.0.to_le_bytes());
            }
            Self::AtomSet(mask) => {
                h.write_u8(0x05);
                h.write_bytes(&mask.to_le_bytes());
            }
            Self::IntRange(lo, hi) => {
                h.write_u8(0x06);
                h.write_bytes(&lo.to_le_bytes());
                h.write_bytes(&hi.to_le_bytes());
            }
            Self::Set(items) => {
                h.write_u8(0x07);
                h.write_bytes(&(items.len() as u64).to_le_bytes());
                for item in items.iter() {
                    item.feed_fingerprint(h)?;
                }
            }
            Self::Seq(items) => {
                h.write_u8(0x08);
                h.write_bytes(&(items.len() as u64).to_le_bytes());
                for item in items.iter() {
                    item.feed_fingerprint(h)?;
                }
            }
            Self::Record(fields) => {
                h.write_u8(0x09);
                h.write_bytes(&(fields.len() as u64).to_le_bytes());
                for (k, v) in fields.iter() {
                    h.write_bytes(&k.0.to_le_bytes());
                    v.feed_fingerprint(h)?;
                }
            }
            Self::AtomFunc(entries) => {
                h.write_u8(0x0A);
                h.write_bytes(&(entries.len() as u64).to_le_bytes());
                for (k, v) in entries.iter() {
                    h.write_bytes(&k.0.to_le_bytes());
                    v.feed_fingerprint(h)?;
                }
            }
            Self::Func(entries) => {
                h.write_u8(0x0B);
                h.write_bytes(&(entries.len() as u64).to_le_bytes());
                for (k, v) in entries.iter() {
                    k.feed_fingerprint(h)?;
                    v.feed_fingerprint(h)?;
                }
            }
            Self::LazySet(_) => {
                let canonical = self.to_canonical()?;
                canonical.feed_fingerprint(h)?;
            }
        }
        Ok(())
    }
}

/// Computes a deterministic 128-bit fingerprint over a slice of state variable values.
///
/// # Errors
///
/// Returns [`EvalErrorKind::InfiniteSet`] if any variable holds an infinite `LazySet`.
pub fn fingerprint128_values(values: &[Value]) -> EvalResult<u128> {
    let mut h = Sip128::new();
    h.write_bytes(&(values.len() as u64).to_le_bytes());
    for v in values {
        v.feed_fingerprint(&mut h)?;
    }
    Ok(h.finish())
}

impl State {
    /// Computes the 128-bit fingerprint of this un-permuted state.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if any variable contains an infinite lazy set.
    pub fn fingerprint128(&self) -> EvalResult<u128> {
        fingerprint128_values(&self.0)
    }
}

fn escape_tla_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Dual-keyed SipHash-2-4 generating a 128-bit digest without external crates.
struct Sip128 {
    a: SipHasher24,
    b: SipHasher24,
}

impl Sip128 {
    const fn new() -> Self {
        Self {
            a: SipHasher24::new(0x0706_0504_0302_0100, 0x0f0e_0d0c_0b0a_0908),
            b: SipHasher24::new(0x1f1e_1d1c_1b1a_1918, 0x2f2e_2d2c_2b2a_2928),
        }
    }

    fn write_u8(&mut self, byte: u8) {
        self.a.write(&[byte]);
        self.b.write(&[byte]);
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        self.a.write(bytes);
        self.b.write(bytes);
    }

    const fn finish(self) -> u128 {
        let lo = self.a.finish();
        let hi = self.b.finish();
        ((hi as u128) << 64) | (lo as u128)
    }
}

#[derive(Clone, Copy)]
struct SipHasher24 {
    v0: u64,
    v1: u64,
    v2: u64,
    v3: u64,
    buf: u64,
    buf_len: usize,
    total_len: usize,
}

impl SipHasher24 {
    const fn new(k0: u64, k1: u64) -> Self {
        Self {
            v0: 0x736f_6d65_7073_6575 ^ k0,
            v1: 0x646f_7261_6e64_6f6d ^ k1,
            v2: 0x6c79_6765_6e65_7261 ^ k0,
            v3: 0x7465_6462_7974_6573 ^ k1,
            buf: 0,
            buf_len: 0,
            total_len: 0,
        }
    }

    #[inline]
    const fn sipround(&mut self) {
        self.v0 = self.v0.wrapping_add(self.v1);
        self.v1 = self.v1.rotate_left(13);
        self.v1 ^= self.v0;
        self.v0 = self.v0.rotate_left(32);
        self.v2 = self.v2.wrapping_add(self.v3);
        self.v3 = self.v3.rotate_left(16);
        self.v3 ^= self.v2;
        self.v0 = self.v0.wrapping_add(self.v3);
        self.v3 = self.v3.rotate_left(21);
        self.v3 ^= self.v0;
        self.v2 = self.v2.wrapping_add(self.v1);
        self.v1 = self.v1.rotate_left(17);
        self.v1 ^= self.v2;
        self.v2 = self.v2.rotate_left(32);
    }

    #[inline]
    const fn compress_block(&mut self, m: u64) {
        self.v3 ^= m;
        self.sipround();
        self.sipround();
        self.v0 ^= m;
    }

    fn write(&mut self, bytes: &[u8]) {
        self.total_len = self.total_len.wrapping_add(bytes.len());
        let mut idx = 0;
        if self.buf_len > 0 {
            while idx < bytes.len() && self.buf_len < 8 {
                self.buf |= u64::from(bytes[idx]) << (self.buf_len * 8);
                self.buf_len += 1;
                idx += 1;
            }
            if self.buf_len == 8 {
                self.compress_block(self.buf);
                self.buf = 0;
                self.buf_len = 0;
            }
        }
        while idx + 8 <= bytes.len() {
            let m = u64::from_le_bytes([
                bytes[idx],
                bytes[idx + 1],
                bytes[idx + 2],
                bytes[idx + 3],
                bytes[idx + 4],
                bytes[idx + 5],
                bytes[idx + 6],
                bytes[idx + 7],
            ]);
            self.compress_block(m);
            idx += 8;
        }
        while idx < bytes.len() {
            self.buf |= u64::from(bytes[idx]) << (self.buf_len * 8);
            self.buf_len += 1;
            idx += 1;
        }
    }

    const fn finish(mut self) -> u64 {
        let b = ((self.total_len as u64) & 0xff) << 56;
        let last = b | self.buf;
        self.compress_block(last);
        self.v2 ^= 0xff;
        self.sipround();
        self.sipround();
        self.sipround();
        self.sipround();
        self.v0 ^ self.v1 ^ self.v2 ^ self.v3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_set_forms_match() {
        let intern = InternTable::new();
        let r1 = intern.intern_atom("r1");
        let r2 = intern.intern_atom("r2");

        let empty_a = Value::make_set(vec![], Span::default()).unwrap();
        let empty_b = Value::make_int_range(5, 2);
        assert_eq!(empty_a, Value::empty_set());
        assert_eq!(empty_a, empty_b);
        assert_eq!(
            empty_a.fingerprint128().unwrap(),
            empty_b.fingerprint128().unwrap()
        );

        let range_a = Value::make_int_range(1, 3);
        let range_b = Value::make_set(
            vec![Value::Int(3), Value::Int(1), Value::Int(2)],
            Span::default(),
        )
        .unwrap();
        assert_eq!(range_a, range_b);
        assert_eq!(
            range_a.fingerprint128().unwrap(),
            range_b.fingerprint128().unwrap()
        );

        let atoms_a = Value::make_set(
            vec![Value::Atom(r2), Value::Atom(r1), Value::Atom(r2)],
            Span::default(),
        )
        .unwrap();
        assert!(matches!(atoms_a, Value::AtomSet(3)));
        assert!(atoms_a.contains(&Value::Atom(r1), Span::default()).unwrap());
        assert!(!atoms_a.contains(&Value::Int(0), Span::default()).unwrap());
    }

    #[test]
    fn canonical_func_forms_match() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let r1 = intern.intern_atom("r1");

        let empty_fn = Value::make_func(vec![], Span::default()).unwrap();
        assert_eq!(empty_fn, Value::empty_seq());
        assert_eq!(
            empty_fn.fingerprint128().unwrap(),
            Value::empty_seq().fingerprint128().unwrap()
        );

        let seq_fn = Value::make_func(
            vec![
                (Value::Int(2), Value::Int(20)),
                (Value::Int(1), Value::Int(10)),
            ],
            Span::default(),
        )
        .unwrap();
        assert_eq!(
            seq_fn,
            Value::Seq(Arc::from([Value::Int(10), Value::Int(20)]))
        );

        let rec_fn = Value::make_func(
            vec![
                (Value::Str(fb), Value::Bool(true)),
                (Value::Str(fa), Value::Int(7)),
            ],
            Span::default(),
        )
        .unwrap();
        let rec_direct = Value::make_record(vec![(fa, Value::Int(7)), (fb, Value::Bool(true))]);
        assert_eq!(rec_fn, rec_direct);
        assert_eq!(
            rec_fn.fingerprint128().unwrap(),
            rec_direct.fingerprint128().unwrap()
        );

        let atom_fn =
            Value::make_func(vec![(Value::Atom(r1), Value::Int(4))], Span::default()).unwrap();
        assert!(matches!(atom_fn, Value::AtomFunc(_)));
    }

    #[test]
    fn lazy_nat_type_error_on_non_int() {
        let intern = InternTable::new();
        let s = intern.intern_str("five");
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        assert!(nat.contains(&Value::Int(0), Span::default()).unwrap());
        assert!(!nat.contains(&Value::Int(-1), Span::default()).unwrap());
        let err = nat.contains(&Value::Str(s), Span::default()).unwrap_err();
        assert!(matches!(err.kind, EvalErrorKind::TypeError { .. }));
    }

    #[test]
    fn except_nested_and_out_of_domain_noop() {
        let intern = InternTable::new();
        let outer_k = intern.intern_str("forks");
        let child_k = intern.intern_atom("k1");
        let pinned_k = intern.intern_str("pinned");

        let child_rec = Value::make_record(vec![(pinned_k, Value::Bool(true))]);
        let forks_fn =
            Value::make_func(vec![(Value::Atom(child_k), child_rec)], Span::default()).unwrap();
        let state_rec = Value::make_record(vec![(outer_k, forks_fn)]);

        let path = vec![
            ExceptPathKey::Field(outer_k),
            ExceptPathKey::Index(vec![Value::Atom(child_k)]),
            ExceptPathKey::Field(pinned_k),
        ];
        let updated = state_rec
            .except_at(
                &path,
                |old| {
                    assert_eq!(*old, Value::Bool(true));
                    Ok(Value::Bool(false))
                },
                Span::default(),
            )
            .unwrap();
        let pinned = updated
            .field(outer_k, Span::default())
            .unwrap()
            .apply(&Value::Atom(child_k), Span::default())
            .unwrap()
            .field(pinned_k, Span::default())
            .unwrap();
        assert_eq!(pinned, Value::Bool(false));

        // Out-of-domain key is a no-op matching TLC.
        let missing_k = intern.intern_atom("k2");
        let missing_path = vec![
            ExceptPathKey::Field(outer_k),
            ExceptPathKey::Index(vec![Value::Atom(missing_k)]),
        ];
        let unchanged = state_rec
            .except_at(
                &missing_path,
                |_| panic!("must not be called"),
                Span::default(),
            )
            .unwrap();
        assert_eq!(unchanged, state_rec);
    }

    #[test]
    fn perm_compose_and_value_permute() {
        let intern = InternTable::new();
        let r1 = intern.intern_atom("r1");
        let r2 = intern.intern_atom("r2");
        let r3 = intern.intern_atom("r3");
        let swap12 = Perm::from_mapping(vec![r2, r1, r3]);
        let cycle = Perm::from_mapping(vec![r2, r3, r1]);
        let comp = swap12.compose(&cycle);
        assert_eq!(comp.map_atom(r1), r1);
        assert_eq!(comp.map_atom(r2), r3);
        assert_eq!(comp.map_atom(r3), r2);

        let af = Value::make_func(
            vec![
                (Value::Atom(r1), Value::Int(10)),
                (Value::Atom(r2), Value::Int(20)),
                (Value::Atom(r3), Value::Int(30)),
            ],
            Span::default(),
        )
        .unwrap();
        let permuted = af.permute(&swap12);
        assert_eq!(
            permuted.apply(&Value::Atom(r1), Span::default()).unwrap(),
            Value::Int(20)
        );
        assert_eq!(
            permuted.apply(&Value::Atom(r2), Span::default()).unwrap(),
            Value::Int(10)
        );
    }

    #[test]
    fn value_fingerprint128_uses_both_64bit_halves() {
        let intern = InternTable::new();
        let f_k = intern.intern_str("k");
        let a1 = intern.intern_atom("a1");
        let samples = [
            Value::Int(0),
            Value::Int(1),
            Value::Int(42),
            Value::Str(f_k),
            Value::Atom(a1),
            Value::make_record(vec![(f_k, Value::Int(7))]),
            Value::make_set(vec![Value::Int(1), Value::Int(2)], Span::default()).unwrap(),
            Value::Seq(Arc::from([Value::Int(3), Value::Int(4)])),
        ];
        let fps: Vec<u128> = samples
            .iter()
            .map(|v| v.fingerprint128().unwrap())
            .collect();
        let his: std::collections::BTreeSet<u64> = fps
            .iter()
            .map(|fp| u64::try_from(*fp >> 64).unwrap())
            .collect();
        let los: std::collections::BTreeSet<u64> = fps
            .iter()
            .map(|fp| u64::try_from(*fp & u128::from(u64::MAX)).unwrap())
            .collect();
        assert_eq!(his.len(), samples.len(), "upper 64 bits must vary");
        assert_eq!(los.len(), samples.len(), "lower 64 bits must vary");
        assert!(!his.contains(&0), "upper 64 bits must not be zeroed out");
        assert!(!los.contains(&0), "lower 64 bits must not be zeroed out");
    }

    #[test]
    fn value_permute_64_atom_boundary_roundtrip() {
        let mut mapping: Vec<AtomId> = (0u16..65).map(AtomId).collect();
        mapping.swap(0, 64);
        let perm = Perm::from_mapping(mapping);
        assert_eq!(perm.try_map_atom_set(1), None);

        let set_low = Value::AtomSet(1);
        let set_high = Value::Set(Arc::from([Value::Atom(AtomId(64))]));
        assert_eq!(set_low.permute(&perm), set_high);
        assert_eq!(set_high.permute(&perm), set_low);
        assert_eq!(
            set_low.permute(&perm).fingerprint128().unwrap(),
            set_high.fingerprint128().unwrap()
        );
        assert_eq!(
            set_high.permute(&perm).fingerprint128().unwrap(),
            set_low.fingerprint128().unwrap()
        );
    }

    #[test]
    fn value_lazy_set_tlc_parity_semantics() {
        let intern = InternTable::new();
        let sa = intern.intern_str("a");
        let sp = Span::default();
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let int_s = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Int)));
        let empty = Value::empty_set();
        let sub_int = Value::make_subset(int_s.clone());

        assert!(matches!(
            sub_int.contains(&nat, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            sub_int.contains(&Value::Int(42), sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        let nat_or_a = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            nat.clone(),
            Value::make_set(vec![Value::Str(sa)], sp).unwrap(),
        ]))));
        assert!(nat_or_a.contains(&Value::Str(sa), sp).unwrap());

        let nat_or_one = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            nat.clone(),
            Value::make_set(vec![Value::Int(1)], sp).unwrap(),
        ]))));
        assert!(matches!(
            nat_or_one.contains(&Value::Str(sa), sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        let empty_cross_nat = Value::cross(vec![empty.clone(), nat.clone()], sp).unwrap();
        let nat_cross_empty = Value::cross(vec![nat.clone(), empty.clone()], sp).unwrap();
        assert!(matches!(
            empty_cross_nat.cardinality(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            nat_cross_empty.cardinality(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        let fs_nat_empty = Value::make_func_set(nat.clone(), empty.clone());
        let fs_empty_nat = Value::make_func_set(empty.clone(), nat.clone());
        let single_empty_seq = Value::make_set(vec![Value::empty_seq()], sp).unwrap();
        assert!(matches!(
            fs_nat_empty.tla_eq(&empty, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            fs_empty_nat.tla_eq(&single_empty_seq, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            nat.tla_eq(&empty, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(!nat.tla_eq(&int_s, sp).unwrap());
        assert!(nat.tla_eq(&nat, sp).unwrap());
        assert!(empty_cross_nat.tla_eq(&empty, sp).unwrap());
        assert!(matches!(
            nat_cross_empty.tla_eq(&empty, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn value_nested_lazy_set_tlc_parity() {
        let sp = Span::default();
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));

        // Nested finite & infinite LazySet membership, cardinality, Func domain/apply, and equality.
        let one = Value::make_set(vec![Value::Int(1)], sp).unwrap();
        let lazy_subset_one = Value::LazySet(Arc::new(LazySet::Subset(one.clone())));
        let explicit_subset_one =
            Value::make_set(vec![Value::AtomSet(0), one.clone()], sp).unwrap();
        let outer_explicit = Value::make_set(vec![explicit_subset_one.clone()], sp).unwrap();
        assert!(
            outer_explicit.contains(&lazy_subset_one, sp).unwrap(),
            "SUBSET one must match explicit subset in set"
        );

        let tuple_lazy = Value::Seq(Arc::from([lazy_subset_one.clone()]));
        let tuple_explicit = Value::Seq(Arc::from([explicit_subset_one.clone()]));
        let outer_tuple_set = Value::make_set(vec![tuple_explicit.clone()], sp).unwrap();
        assert!(
            outer_tuple_set.contains(&tuple_lazy, sp).unwrap(),
            "tuple carrying SUBSET one must match explicit tuple in set"
        );

        let tuple_range = Value::Seq(Arc::from([Value::make_set(
            vec![Value::IntRange(1, 2)],
            sp,
        )
        .unwrap()]));
        let deduped =
            Value::make_set(vec![tuple_explicit, tuple_range, tuple_lazy.clone()], sp).unwrap();
        assert_eq!(deduped.cardinality(sp).unwrap(), 2);

        let func_key_lazy = Value::Seq(Arc::from([one.clone(), lazy_subset_one]));
        let func_key_exp = Value::Seq(Arc::from([one, explicit_subset_one]));
        let func_val = Value::make_func(vec![(func_key_lazy.clone(), Value::Int(1))], sp).unwrap();
        let func_dom = func_val.domain(sp).unwrap();
        assert!(func_dom.contains(&func_key_exp, sp).unwrap());
        assert!(func_dom.contains(&func_key_lazy, sp).unwrap());
        assert_eq!(func_val.apply(&func_key_exp, sp).unwrap(), Value::Int(1));

        let lazy_fn_nat_empty = Value::LazySet(Arc::new(LazySet::FuncSet {
            domain: nat,
            codomain: Value::AtomSet(0),
        }));
        let finite_with_empty =
            Value::make_set(vec![Value::IntRange(1, 9), Value::AtomSet(0)], sp).unwrap();
        assert!(matches!(
            finite_with_empty
                .contains(&lazy_fn_nat_empty, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn value_ord_hash_eq_except_lazy_set_and_infinite_parity() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let sp = Span::default();
        let intern = InternTable::new();
        let f_a = intern.intern_str("a");
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let int_s = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Int)));
        let empty = Value::empty_set();

        // M5: PartialEq / Ord / Hash agreement across finite LazySet and canonical Value::Set.
        let one = Value::make_set(vec![Value::Int(1)], sp).unwrap();
        let two = Value::make_set(vec![Value::Int(2)], sp).unwrap();
        let lazy_sub1 = Value::LazySet(Arc::new(LazySet::Subset(one)));
        let lazy_sub2 = Value::LazySet(Arc::new(LazySet::Subset(two)));
        let canon_sub1 = lazy_sub1.to_canonical().unwrap();
        assert_eq!(lazy_sub1, canon_sub1);
        assert_eq!(canon_sub1, lazy_sub1);
        assert_eq!(lazy_sub1.cmp(&canon_sub1), Ordering::Equal);
        assert_eq!(canon_sub1.cmp(&lazy_sub1), Ordering::Equal);
        let hash_val = |v: &Value| -> u64 {
            let mut h = DefaultHasher::new();
            v.hash(&mut h);
            h.finish()
        };
        assert_eq!(hash_val(&lazy_sub1), hash_val(&canon_sub1));

        // M7: Directly constructed Value::Set holding Seq([LazySet(SUBSET {1})]) canonicalizes cleanly.
        let uncanon_nested_set =
            Value::Set(Arc::from([Value::Seq(Arc::from([lazy_sub1.clone()]))]));
        let canon_nested = uncanon_nested_set
            .canonicalize_finite_lazy_sets(sp)
            .unwrap();
        assert!(!canon_nested.has_lazy_set());

        // Value::except_at on Value::Func with finite LazySet, tuple, record, and nested keys.
        let f_simple = Value::make_func(vec![(lazy_sub1.clone(), Value::Int(10))], sp).unwrap();
        let f_simple_upd = f_simple
            .except_at(
                &[ExceptPathKey::Index(vec![lazy_sub1.clone()])],
                |_| Ok(Value::Int(20)),
                sp,
            )
            .unwrap();
        assert_eq!(f_simple_upd.apply(&canon_sub1, sp).unwrap(), Value::Int(20));

        let tup_key = Value::Seq(Arc::from([lazy_sub1.clone()]));
        let f_tup = Value::make_func(vec![(tup_key.clone(), Value::Int(10))], sp).unwrap();
        let f_tup_upd = f_tup
            .except_at(
                &[ExceptPathKey::Index(vec![tup_key.clone()])],
                |_| Ok(Value::Int(20)),
                sp,
            )
            .unwrap();
        assert_eq!(f_tup_upd.apply(&tup_key, sp).unwrap(), Value::Int(20));

        let rec_key = Value::make_record(vec![(f_a, lazy_sub1.clone())]);
        let f_rec = Value::make_func(vec![(rec_key.clone(), Value::Int(10))], sp).unwrap();
        let f_rec_upd = f_rec
            .except_at(
                &[ExceptPathKey::Index(vec![rec_key.clone()])],
                |_| Ok(Value::Int(20)),
                sp,
            )
            .unwrap();
        assert_eq!(f_rec_upd.apply(&rec_key, sp).unwrap(), Value::Int(20));

        let inner_f = Value::make_func(vec![(lazy_sub2.clone(), Value::Int(5))], sp).unwrap();
        let outer_f = Value::make_func(vec![(lazy_sub1.clone(), inner_f)], sp).unwrap();
        let outer_upd = outer_f
            .except_at(
                &[
                    ExceptPathKey::Index(vec![lazy_sub1.clone()]),
                    ExceptPathKey::Index(vec![lazy_sub2.clone()]),
                ],
                |_| Ok(Value::Int(99)),
                sp,
            )
            .unwrap();
        assert_eq!(
            outer_upd
                .apply(&lazy_sub1, sp)
                .unwrap()
                .apply(&lazy_sub2, sp)
                .unwrap(),
            Value::Int(99)
        );

        // Infinite set equality and [{} -> Nat] semantics match TLC.
        assert!(matches!(
            nat.tla_eq(&Value::Int(1), sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            Value::Int(1).tla_eq(&nat, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(nat.tla_eq(&nat, sp).unwrap());
        assert!(!nat.tla_eq(&int_s, sp).unwrap());

        let fs_empty_nat = Value::make_func_set(empty.clone(), nat);
        assert!(!fs_empty_nat.is_finite());
        assert!(fs_empty_nat.contains(&Value::empty_seq(), sp).unwrap());
        assert!(matches!(
            fs_empty_nat.enumerate_at(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let fs_empty_empty = Value::make_func_set(empty.clone(), empty.clone());
        assert!(fs_empty_empty.is_finite());
        assert_eq!(
            fs_empty_empty.enumerate_at(sp).unwrap(),
            vec![Value::empty_seq()]
        );
    }

    #[test]
    fn value_lazy_set_eq_contains_and_except_tlc_semantics() {
        let intern = InternTable::new();
        let sp = Span::default();
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let int_s = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Int)));
        let empty = Value::empty_set();
        let one = Value::make_set(vec![Value::Int(1)], sp).unwrap();

        let nat_union_one = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            nat.clone(),
            one.clone(),
        ]))));
        assert!(matches!(
            nat_union_one.tla_eq(&nat_union_one, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        let nat_x_int = Value::LazySet(Arc::new(LazySet::Cross(Arc::from([
            nat.clone(),
            int_s.clone(),
        ]))));
        assert!(matches!(
            nat_x_int.tla_eq(&Value::Int(42), sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        let empty_x_nat = Value::LazySet(Arc::new(LazySet::Cross(Arc::from([
            empty.clone(),
            nat.clone(),
        ]))));
        assert!(matches!(
            empty_x_nat.tla_eq(&Value::Int(42), sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(empty_x_nat.tla_eq(&empty, sp).unwrap());

        let sub_one = Value::LazySet(Arc::new(LazySet::Subset(one)));
        assert!(!sub_one.tla_eq(&Value::Int(42), sp).unwrap());

        let big_sub = Value::LazySet(Arc::new(LazySet::Subset(Value::IntRange(1, 25))));
        assert!(big_sub.tla_eq(&big_sub, sp).unwrap());
        assert!(matches!(
            big_sub.enumerate_at(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // Membership against IntRange and AtomSet rejects infinite lazy sets, while {} returns false.
        assert!(matches!(
            Value::IntRange(0, 1).contains(&nat, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let r1 = intern.intern_atom("r1");
        assert!(matches!(
            Value::AtomSet(1u64 << r1.0)
                .contains(&nat, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(!empty.contains(&nat, sp).unwrap());

        // Sequence EXCEPT with non-integer key raises TypeError.
        let non_empty_seq = Value::Seq(Arc::from([Value::Int(1)]));
        let str_key = Value::Str(intern.intern_str("a"));
        assert!(matches!(
            non_empty_seq
                .except_at(
                    &[ExceptPathKey::Index(vec![str_key.clone()])],
                    |_| Ok(Value::Int(2)),
                    sp,
                )
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            Value::empty_seq()
                .except_at(
                    &[ExceptPathKey::Index(vec![str_key])],
                    |_| Ok(Value::Int(1)),
                    sp,
                )
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));

        let fa = intern.intern_str("a");
        let rec = Value::make_record(vec![(fa, Value::Int(1))]);
        assert!(matches!(
            rec.except_at(
                &[ExceptPathKey::Index(vec![nat.clone()])],
                |_| Ok(Value::Int(2)),
                sp,
            )
            .unwrap_err()
            .kind,
            EvalErrorKind::TypeError { .. }
        ));
        let af = Value::AtomFunc(Arc::from([(r1, Value::Int(1))]));
        assert!(matches!(
            af.except_at(
                &[ExceptPathKey::Index(vec![nat])],
                |_| Ok(Value::Int(2)),
                sp
            )
            .unwrap_err()
            .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn value_phase3_lazy_set_and_except_tlc_parity() {
        let intern = InternTable::new();
        let r1 = intern.intern_atom("r1");
        let fa = intern.intern_str("a");
        let sp = Span::default();
        let empty = Value::empty_set();
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let empty_x_nat = Value::cross(vec![empty.clone(), nat.clone()], sp).unwrap();

        let rec = Value::make_record(vec![(fa, Value::Int(1))]);
        for bad_key in [
            Value::Int(42),
            nat.clone(),
            Value::Seq(Arc::from([nat.clone()])),
        ] {
            assert!(matches!(
                rec.except_at(
                    &[ExceptPathKey::Index(vec![bad_key])],
                    |_| Ok(Value::Int(2)),
                    sp,
                )
                .unwrap_err()
                .kind,
                EvalErrorKind::TypeError { .. }
            ));
        }

        let nested_empty_cross = Value::Seq(Arc::from([empty_x_nat.clone()]));
        let nested_empty = Value::Seq(Arc::from([empty.clone()]));
        let deduped = Value::make_set(vec![nested_empty_cross, nested_empty.clone()], sp).unwrap();
        assert_eq!(deduped, Value::make_set(vec![nested_empty], sp).unwrap());
        assert_eq!(deduped.cardinality(sp).unwrap(), 1);
        assert!(matches!(
            empty_x_nat.cardinality(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            empty_x_nat.tla_eq(&Value::Int(42), sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        let int_set = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Int)));
        let str_set = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Str)));
        assert!(!nat.tla_eq(&int_set, sp).unwrap());
        assert!(nat.tla_eq(&nat, sp).unwrap());
        assert!(matches!(
            nat.tla_eq(&str_set, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        let tup_nat = Value::Seq(Arc::from([Value::Int(1), nat.clone()]));
        assert!(matches!(
            Value::AtomSet(1u64 << r1.0)
                .contains(&tup_nat, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            Value::IntRange(0, 1)
                .contains(&tup_nat, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn value_phase3_set_union_subset_and_mixed_func_except() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let sp = Span::default();
        let empty = Value::empty_set();
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));

        let seq_nat = Value::Seq(Arc::from([nat]));
        let seq1 = Value::Seq(Arc::from([Value::Int(1)]));
        let seq2 = Value::Seq(Arc::from([Value::Int(2)]));
        let s_nat_2 = Value::make_set(vec![seq2, seq_nat.clone()], sp);
        assert!(matches!(
            s_nat_2.unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let single_nat = Value::make_set(vec![seq_nat.clone()], sp).unwrap();
        let single_1 = Value::make_set(vec![seq1], sp).unwrap();
        assert!(matches!(
            single_nat.union(&single_1, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let seq2_only = Value::make_set(vec![Value::Seq(Arc::from([Value::Int(2)]))], sp).unwrap();
        let mixed_set = Value::Set(Arc::from([
            Value::Seq(Arc::from([Value::Int(2)])),
            seq_nat.clone(),
        ]));
        assert!(matches!(
            mixed_set.is_subset_of(&single_1, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(!single_nat.is_subset_of(&empty, sp).unwrap());
        assert!(!seq2_only.is_subset_of(&single_1, sp).unwrap());

        let mixed_fn = Value::make_func(
            vec![
                (Value::Int(1), Value::Int(10)),
                (Value::Str(fa), Value::Int(20)),
            ],
            sp,
        )
        .unwrap();
        assert!(matches!(
            mixed_fn
                .except_at(
                    &[ExceptPathKey::Index(vec![seq_nat])],
                    |_| Ok(Value::Int(2)),
                    sp
                )
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn value_remediation_nested_lazy_and_empty_cross_parity() {
        let sp = Span::default();
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let empty = Value::empty_set();
        let tup_2_nat = Value::Seq(Arc::from([Value::Int(2), nat.clone()]));
        let rec_a_nat = Value::Record(Arc::from([(StrId(0), nat.clone())]));

        assert!(matches!(
            tup_2_nat.tla_eq(&Value::Int(42), sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            rec_a_nat.tla_eq(&Value::Int(42), sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let set_02 = Value::Set(Arc::from([Value::Int(0), Value::Int(2)]));
        let set_0_a = Value::Set(Arc::from([Value::Int(0), Value::Str(StrId(0))]));
        assert!(matches!(
            set_02.contains(&tup_2_nat, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            set_0_a.contains(&tup_2_nat, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        let set_single_tup_nat = Value::Set(Arc::from([Value::Seq(Arc::from([nat.clone()]))]));
        let set_01 = Value::Set(Arc::from([Value::Int(0), Value::Int(1)]));
        let set_0 = Value::Set(Arc::from([Value::Int(0)]));
        assert!(!set_single_tup_nat.tla_eq(&set_01, sp).unwrap());
        assert!(matches!(
            set_single_tup_nat.tla_eq(&set_0, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        let empty_x_nat = Value::LazySet(Arc::new(LazySet::Cross(Arc::from([empty.clone(), nat]))));
        let cap = empty_x_nat.intersect(&empty_x_nat, sp).unwrap();
        assert!(cap.tla_eq(&empty, sp).unwrap());
        let sub_empty_x = Value::LazySet(Arc::new(LazySet::Subset(empty_x_nat)));
        assert!(matches!(
            sub_empty_x.enumerate_at(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn value_isfiniteset_and_set_of_nat_parity() {
        let sp = Span::default();
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let int_set = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Int)));
        let str_set = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Str)));
        let one = Value::Set(Arc::from([Value::Int(1)]));

        let nat_cap_str = nat.intersect(&str_set, sp).unwrap();
        let nat_cap_int = nat.intersect(&int_set, sp).unwrap();
        let nat_diff_int = nat.set_diff(&int_set, sp).unwrap();
        let nat_diff_one = nat.set_diff(&one, sp).unwrap();
        let one_diff_nat = one.set_diff(&nat, sp).unwrap();
        let nat_cap_one = nat.intersect(&one, sp).unwrap();
        assert!(matches!(
            nat_cap_str.is_finite_set(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            nat_cap_int.is_finite_set(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            nat_diff_int.is_finite_set(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(!nat_diff_one.is_finite_set(sp).unwrap());
        assert!(one_diff_nat.is_finite_set(sp).unwrap());
        assert!(nat_cap_one.is_finite_set(sp).unwrap());

        let set_nat = Value::make_set(vec![nat.clone()], sp).unwrap();
        let set_int = Value::make_set(vec![int_set], sp).unwrap();
        assert!(set_nat.tla_eq(&set_nat, sp).unwrap());
        assert!(!set_nat.tla_eq(&set_int, sp).unwrap());
        assert_eq!(set_nat.cardinality(sp).unwrap(), 1);
        assert!(set_nat.contains(&nat, sp).unwrap());
        let fn_nat = Value::make_func(vec![(nat.clone(), Value::Int(1))], sp).unwrap();
        assert_eq!(fn_nat.apply(&nat, sp).unwrap(), Value::Int(1));
        assert!(matches!(
            Value::make_set(vec![nat.clone(), Value::Int(1)], sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let nat_u1 = nat.union(&one, sp).unwrap();
        let set_nat_u1 = Value::make_set(vec![nat_u1], sp).unwrap();
        assert!(matches!(
            set_nat_u1.tla_eq(&set_nat_u1, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        let tuple_nat = Value::Seq(Arc::from([nat]));
        let f_seq_nat = Value::make_func(vec![(tuple_nat, Value::Int(10))], sp).unwrap();
        let f_one_20 = Value::make_func(vec![(Value::Int(1), Value::Int(20))], sp).unwrap();
        assert!(matches!(
            f_seq_nat.func_combine(&f_one_20, sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn round13_record_set_source_field_order_independence() {
        let intern = InternTable::new();
        // Force fa < fb regardless of external callers by interning "a" before "b".
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        assert!(fa < fb);
        let sp = Span::default();
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let empty = Value::empty_set();

        // Source order `[b : {}, a : Nat]` stops on `b : {}` before enumerating `a : Nat`.
        let rs_empty_first = Value::make_record_set(vec![(fb, empty.clone()), (fa, nat.clone())]);
        assert!(rs_empty_first.tla_eq(&empty, sp).unwrap());

        // Source order `[a : Nat, b : {}]` hits `a : Nat` first and fails with InfiniteSet.
        let rs_inf_first = Value::make_record_set(vec![(fa, nat.clone()), (fb, empty)]);
        assert!(matches!(
            rs_inf_first
                .tla_eq(&Value::empty_set(), sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // Direct RecordSet equality/hashing ignores declaration order while emitted records remain sorted.
        let fin_ba = Value::make_record_set(vec![
            (fb, Value::IntRange(1, 2)),
            (fa, Value::Set(Arc::from([Value::Int(10)]))),
        ]);
        let fin_ab = Value::make_record_set(vec![
            (fa, Value::Set(Arc::from([Value::Int(10)]))),
            (fb, Value::IntRange(1, 2)),
        ]);
        assert_eq!(fin_ba, fin_ab);
        let enum_ba = fin_ba.enumerate_at(sp).unwrap();
        assert_eq!(
            enum_ba,
            vec![
                Value::make_record(vec![(fa, Value::Int(10)), (fb, Value::Int(1))]),
                Value::make_record(vec![(fa, Value::Int(10)), (fb, Value::Int(2))]),
            ]
        );
        assert!(fin_ba.contains(&enum_ba[0], sp).unwrap());

        // Structural Eq/Hash on infinite RecordSets is independent of declaration order.
        let inf_ba = Value::make_record_set(vec![(fb, nat.clone()), (fa, Value::IntRange(1, 2))]);
        let inf_ab = Value::make_record_set(vec![(fa, Value::IntRange(1, 2)), (fb, nat)]);
        assert_eq!(inf_ba, inf_ab);
        assert_eq!(inf_ba.cmp(&inf_ab), Ordering::Equal);
    }

    #[test]
    fn round14_lazyset_type_errors_and_large_subset() {
        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let sp = Span::default();
        let one = Value::Set(Arc::from([Value::Int(1)]));
        let two = Value::Set(Arc::from([Value::Int(2)]));
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let empty = Value::empty_set();
        let empty_seq = Value::empty_seq();
        let seq1 = Value::Seq(Arc::from([Value::Int(1)]));
        let rec_a = Value::make_record(vec![(fa, Value::Int(1))]);
        let rec_b = Value::make_record(vec![(fb, Value::Int(1))]);
        let func2 = Value::make_func(vec![(Value::Int(2), Value::Int(1))], sp).unwrap();

        let func_set = Value::LazySet(Arc::new(LazySet::FuncSet {
            domain: nat,
            codomain: one.clone(),
        }));
        assert!(matches!(
            func_set.contains(&Value::Int(42), sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        let fs_1 = Value::LazySet(Arc::new(LazySet::FuncSet {
            domain: one.clone(),
            codomain: one.clone(),
        }));
        assert!(!fs_1.contains(&empty_seq, sp).unwrap());

        let rec_set = Value::make_record_set(vec![(fa, one.clone())]);
        for bad in [&Value::Int(1), &seq1, &func2] {
            assert!(matches!(
                rec_set.contains(bad, sp).unwrap_err().kind,
                EvalErrorKind::TypeError { .. }
            ));
        }
        assert!(!rec_set.contains(&empty_seq, sp).unwrap());
        assert!(!rec_set.contains(&rec_b, sp).unwrap());
        let empty_rs = Value::make_record_set(vec![]);
        assert!(empty_rs.contains(&empty_seq, sp).unwrap());
        assert!(matches!(
            empty_rs.contains(&Value::Int(1), sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        let seq_set = Value::LazySet(Arc::new(LazySet::Seq(one.clone())));
        for bad in [&Value::Int(1), &rec_a, &func2] {
            assert!(matches!(
                seq_set.contains(bad, sp).unwrap_err().kind,
                EvalErrorKind::TypeError { .. }
            ));
        }
        assert!(seq_set.contains(&empty_seq, sp).unwrap());

        let cross_set = Value::LazySet(Arc::new(LazySet::Cross(Arc::from([one.clone(), two]))));
        for bad in [&Value::Int(1), &rec_a] {
            assert!(matches!(
                cross_set.contains(bad, sp).unwrap_err().kind,
                EvalErrorKind::TypeError { .. }
            ));
        }
        assert!(!cross_set.contains(&empty_seq, sp).unwrap());
        assert!(!cross_set.contains(&func2, sp).unwrap());

        let sub25 = Value::LazySet(Arc::new(LazySet::Subset(Value::IntRange(1, 25))));
        let sub26 = Value::LazySet(Arc::new(LazySet::Subset(Value::IntRange(1, 26))));
        assert_eq!(sub25.cardinality(sp).unwrap(), 1 << 25);
        assert!(sub25.tla_eq(&sub25, sp).unwrap());
        assert!(!sub25.tla_eq(&sub26, sp).unwrap());
        assert!(!sub25.tla_eq(&one, sp).unwrap());
        assert_eq!(sub25, sub25);
        assert_ne!(sub25, sub26);
        assert_eq!(sub25.cmp(&sub26), Ordering::Less);
        assert!(matches!(
            fingerprint128_values(std::slice::from_ref(&sub25))
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(sub25.contains(&one, sp).unwrap());
        assert!(matches!(
            sub25.contains(&Value::Int(1), sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(sub25.is_subset_of(&sub26, sp).unwrap());
        assert!(!sub26.is_subset_of(&sub25, sp).unwrap());
        assert!(!sub25.is_subset_of(&one, sp).unwrap());
        let set_sub25 = Value::make_set(vec![sub25.clone()], sp).unwrap();
        let set_sub26 = Value::make_set(vec![sub26], sp).unwrap();
        assert!(set_sub25.tla_eq(&set_sub25, sp).unwrap());
        assert!(!set_sub25.tla_eq(&set_sub26, sp).unwrap());
        assert!(!sub25.tla_eq(&set_sub25, sp).unwrap());
        let empty_sub = Value::LazySet(Arc::new(LazySet::Subset(empty)));
        assert_eq!(empty_sub.cardinality(sp).unwrap(), 1);
    }

    #[test]
    fn round15_funcset_seq_symbolic_parity_and_mutation_killers() {
        let sp = Span::default();
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let str_set = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Str)));

        // R2 value.rs:885 killer: incomparable infinite keys inside Value::make_func must error.
        assert!(matches!(
            Value::make_func(
                vec![(nat.clone(), Value::Int(1)), (str_set, Value::Int(2))],
                sp,
            )
            .unwrap_err()
            .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // R2 value.rs:751 killer: Intersection with empty Cross is decidably finite.
        let empty_cross = Value::cross(vec![Value::empty_set(), nat.clone()], sp).unwrap();
        let inf_empty_inter = Value::LazySet(Arc::new(LazySet::Intersect(Arc::from([
            nat.clone(),
            empty_cross,
        ]))));
        assert!(inf_empty_inter.is_finite_set(sp).is_ok());

        // Large FuncSet [1..25 -> {0, 1}] (33,554,432 > MAX_ENUM_SET_CARD).
        let dom25 = Value::IntRange(1, 25);
        let r01 = Value::make_set(vec![Value::Int(0), Value::Int(1)], sp).unwrap();
        let r02 = Value::make_set(vec![Value::Int(0), Value::Int(2)], sp).unwrap();
        let r0 = Value::make_set(vec![Value::Int(0)], sp).unwrap();
        let fs25 = Value::LazySet(Arc::new(LazySet::FuncSet {
            domain: dom25.clone(),
            codomain: r01.clone(),
        }));
        let fs25_diff = Value::LazySet(Arc::new(LazySet::FuncSet {
            domain: dom25.clone(),
            codomain: r02,
        }));
        let fs25_sub = Value::LazySet(Arc::new(LazySet::FuncSet {
            domain: dom25.clone(),
            codomain: r0,
        }));
        assert!(fs25.tla_eq(&fs25, sp).unwrap());
        assert!(!fs25.tla_eq(&fs25_diff, sp).unwrap());
        assert_eq!(fs25.cardinality(sp).unwrap(), 33_554_432);
        assert!(fs25.is_finite_set(sp).unwrap());
        assert!(fs25_sub.is_subset_of(&fs25, sp).unwrap());
        assert!(!fs25.is_subset_of(&fs25_sub, sp).unwrap());
        assert!(!fs25.is_subset_of(&Value::empty_set(), sp).unwrap());
        let singleton_emp = Value::LazySet(Arc::new(LazySet::FuncSet {
            domain: Value::empty_set(),
            codomain: Value::Set(Arc::from([Value::Int(1)])),
        }));
        let emp_emp = Value::LazySet(Arc::new(LazySet::FuncSet {
            domain: Value::empty_set(),
            codomain: Value::empty_set(),
        }));
        assert!(singleton_emp.is_subset_of(&emp_emp, sp).unwrap());
        assert!(matches!(
            fs25.tla_eq(&Value::empty_set(), sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            fs25.tla_eq(&Value::Set(Arc::from([Value::empty_seq()])), sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            fingerprint128_values(std::slice::from_ref(&fs25))
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // [i \in 1..25 |-> 0] \in [1..25 -> {0, 1}] succeeds without enumerating fs25.
        let zero_25 = Value::Seq(Arc::from(vec![Value::Int(0); 25]));
        assert!(fs25.contains(&zero_25, sp).unwrap());
    }

    #[test]
    fn round15_seq_and_infinite_funcset_symbolic_parity() {
        let sp = Span::default();
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let int_set = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Int)));
        let seq_nat = Value::LazySet(Arc::new(LazySet::Seq(nat.clone())));
        let seq_int = Value::LazySet(Arc::new(LazySet::Seq(int_set.clone())));
        let seq_1 = Value::LazySet(Arc::new(LazySet::Seq(Value::Set(Arc::from([Value::Int(
            1,
        )])))));
        let seq_2 = Value::LazySet(Arc::new(LazySet::Seq(Value::Set(Arc::from([Value::Int(
            2,
        )])))));
        assert!(seq_nat.tla_eq(&seq_nat, sp).unwrap());
        assert!(!seq_nat.tla_eq(&seq_int, sp).unwrap());
        assert!(seq_1.tla_eq(&seq_1, sp).unwrap());
        assert!(!seq_1.tla_eq(&seq_2, sp).unwrap());
        assert!(matches!(
            seq_nat.tla_eq(&Value::empty_set(), sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let seq_empty = Value::LazySet(Arc::new(LazySet::Seq(Value::empty_set())));
        assert!(matches!(
            seq_empty
                .tla_eq(&Value::Set(Arc::from([Value::empty_seq()])), sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let seq_set_dedup = Value::make_set(vec![seq_nat.clone(), seq_nat.clone()], sp).unwrap();
        assert_eq!(seq_set_dedup.cardinality(sp).unwrap(), 1);
        let f_seq_comb = Value::make_func(
            vec![(seq_nat.clone(), Value::Int(1)), (seq_nat, Value::Int(2))],
            sp,
        )
        .unwrap();
        assert_eq!(f_seq_comb.domain(sp).unwrap().cardinality(sp).unwrap(), 1);

        let fs_nat = Value::LazySet(Arc::new(LazySet::FuncSet {
            domain: nat,
            codomain: Value::Set(Arc::from([Value::Int(1)])),
        }));
        let fs_int = Value::LazySet(Arc::new(LazySet::FuncSet {
            domain: int_set,
            codomain: Value::Set(Arc::from([Value::Int(1)])),
        }));
        assert!(fs_nat.tla_eq(&fs_nat, sp).unwrap());
        assert!(!fs_nat.tla_eq(&fs_int, sp).unwrap());
        let f_fs_comb = Value::make_func(
            vec![(fs_nat.clone(), Value::Int(1)), (fs_nat, Value::Int(2))],
            sp,
        )
        .unwrap();
        assert_eq!(f_fs_comb.domain(sp).unwrap().cardinality(sp).unwrap(), 1);
    }

    #[test]
    fn round16_value_funcset_m12_and_m13_killers() {
        let sp = Span::default();
        let empty = Value::empty_set();
        let singleton_zero = Value::Set(Arc::from([Value::Int(0)]));

        // Kills M12 (value.rs:1151 `d == 0 ||`).
        assert_eq!(
            Value::make_func_set(empty.clone(), empty.clone())
                .cardinality(sp)
                .unwrap(),
            1
        );

        // Kills M13 (value.rs:1176 `|| c <= 1`) when `d > u32::MAX`.
        let big_dom = Value::IntRange(1, 5_000_000_000);
        assert!(!Value::funcset_exceeds_enum_limit(&big_dom, &empty, sp).unwrap());
        assert!(!Value::funcset_exceeds_enum_limit(&big_dom, &singleton_zero, sp).unwrap());
    }

    #[test]
    fn round18_infinite_subset_structural_eq() {
        let sp = Span::default();
        let sub_nat = Value::LazySet(Arc::new(LazySet::Subset(Value::LazySet(Arc::new(
            LazySet::Builtin(BuiltinSet::Nat),
        )))));
        let sub_int = Value::LazySet(Arc::new(LazySet::Subset(Value::LazySet(Arc::new(
            LazySet::Builtin(BuiltinSet::Int),
        )))));
        assert!(sub_nat.tla_eq(&sub_nat, sp).unwrap());
        assert!(!sub_nat.tla_eq(&sub_int, sp).unwrap());
    }
}
