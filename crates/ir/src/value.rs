//! Canonical TLA+ runtime values, lazy/infinite sets, symmetry permutations,
//! and collision-resistant 128-bit state fingerprinting.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use crate::eval::{
    EvalError, EvalErrorKind, EvalResult, check_max_set_size_tlc, current_max_set_size,
};
use crate::intern::{AtomId, InternTable, Span, StrId, with_active_intern};

const MAX_LAZY_ENUM_GUARD: u128 = 1_000_000;

/// Built-in infinite or standard TLA+ sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BuiltinSet {
    Nat,
    Int,
    Str,
    Real,
    Any,
}

/// Serializable state view captured by a [`LazySet::SetPred`].
#[derive(Clone, Debug)]
pub enum SetPredWireView {
    Complete {
        cur: Box<[Option<Value>]>,
        next: Option<Box<[Option<Value>]>>,
        enabled_next: Option<(u32, Box<[Option<Value>]>)>,
        enabled_cur: Box<[(u32, Box<[Value]>)]>,
    },
    PartialInit(Box<[Option<Value>]>),
}

/// Serializable callable binding captured by a [`LazySet::SetPred`].
#[derive(Clone, Debug)]
pub enum SetPredWireCallable {
    OpRef(crate::intern::OpId),
    Lambda {
        params: Vec<crate::intern::LocalId>,
        body: crate::hir::HirExpr,
        captured: Vec<(crate::intern::LocalId, SetPredWireBinding)>,
    },
    LocalOp {
        def: crate::hir::LocalOpDef,
        siblings: Vec<crate::hir::LocalOpDef>,
        captured: Vec<(crate::intern::LocalId, SetPredWireBinding)>,
    },
}

/// Serializable local binding captured by a [`LazySet::SetPred`].
#[derive(Clone, Debug)]
pub enum SetPredWireBinding {
    Val(Value),
    Call(SetPredWireCallable),
    Lazy {
        expr: crate::hir::HirExpr,
        captured: Vec<(crate::intern::LocalId, SetPredWireBinding)>,
        siblings: Vec<crate::hir::LocalOpDef>,
        in_prime: bool,
        memoize: bool,
        enabled_scope_id: Option<u32>,
        cached: Option<Value>,
    },
}

/// Serializable representation of a [`LazySet::SetPred`] predicate and its captured environment.
#[derive(Clone, Debug)]
pub struct SetPredWireRepr {
    pub pattern: crate::hir::BinderPattern,
    pub pred: crate::hir::HirExpr,
    pub view: SetPredWireView,
    pub in_prime: bool,
    pub captured_locals: Vec<(crate::intern::LocalId, SetPredWireBinding)>,
    pub solver_let_seqs: Vec<u32>,
    pub atom_perm: Vec<(AtomId, AtomId)>,
}

/// Runtime predicate handle stored inside [`LazySet::SetPred`] for unenumerable set filters.
pub trait SetPredEval: Send + Sync + std::fmt::Debug {
    /// Evaluates whether `elem` satisfies the filter predicate.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if predicate evaluation fails or does not produce a boolean.
    fn pred_holds(&self, elem: &Value, span: Span) -> EvalResult<bool>;

    /// Identity tag for structural equality/hashing of unevaluated [`LazySet::SetPred`] values.
    fn identity_tag(&self) -> usize;

    /// Collects model-value atoms referenced by the captured environment.
    fn collect_atoms(&self, _out: &mut Vec<AtomId>) {}

    /// Permutes captured model values if possible.
    fn permute(&self, _perm: &Perm) -> Option<Arc<dyn SetPredEval>> {
        None
    }

    /// Extracts a serializable structural representation for distributed wire transport.
    fn to_wire_repr(&self) -> Option<SetPredWireRepr> {
        None
    }

    /// Returns `Some(res)` when the predicate does not depend on the bound element
    /// and has no observable side effects (so evaluating it once suffices when the base
    /// set is finite and non-empty).
    fn const_pred_result(&self, _span: Span) -> Option<EvalResult<bool>> {
        None
    }
}

/// Unevaluated lazy or infinite set supporting O(1)/structural membership checks
/// and on-demand enumeration when finite.
#[derive(Clone, Debug)]
pub enum LazySet {
    Builtin(BuiltinSet),
    FuncSet {
        domain: Value,
        codomain: Value,
    },
    RecordSet(Arc<[(StrId, Value)]>),
    Subset(Value),
    Seq(Value),
    Union(Arc<[Value]>),
    Intersect(Arc<[Value]>),
    Diff(Value, Value),
    Cross(Arc<[Value]>),
    SetPred {
        base: Value,
        pred: Arc<dyn SetPredEval>,
    },
    Unnorm {
        items: Arc<[Value]>,
        normalized: Arc<dyn UnnormFlag>,
    },
}

/// Opaque interior-mutable flag tracking whether a [`LazySet::Unnorm`] literal
/// has been normalized, keeping [`Value`] free of visible interior mutability.
pub trait UnnormFlag: Send + Sync + std::fmt::Debug {
    /// Returns `true` if the set has already been normalized.
    fn is_normalized(&self) -> bool;
    /// Marks the set as normalized.
    fn mark_normalized(&self);
}

#[derive(Debug, Default)]
struct AtomicUnnormFlag(AtomicBool);

impl UnnormFlag for AtomicUnnormFlag {
    fn is_normalized(&self) -> bool {
        self.0.load(AtomicOrdering::Acquire)
    }

    fn mark_normalized(&self) {
        self.0.store(true, AtomicOrdering::Release);
    }
}

/// Allocates a fresh unnormalized flag for [`LazySet::Unnorm`] / [`crate::aval::ALazySet::Unnorm`].
#[must_use]
pub fn new_unnorm_flag() -> Arc<dyn UnnormFlag> {
    Arc::new(AtomicUnnormFlag(AtomicBool::new(false)))
}

impl LazySet {
    /// Constructs an unnormalized [`LazySet::Unnorm`] literal with `normalized = false`.
    #[must_use]
    pub fn unnorm(items: impl Into<Arc<[Value]>>) -> Self {
        Self::Unnorm {
            items: items.into(),
            normalized: new_unnorm_flag(),
        }
    }

    /// Constructs a [`LazySet::Unnorm`] sharing an existing `normalized` flag.
    #[must_use]
    pub fn unnorm_with_flag(
        items: impl Into<Arc<[Value]>>,
        normalized: Arc<dyn UnnormFlag>,
    ) -> Self {
        Self::Unnorm {
            items: items.into(),
            normalized,
        }
    }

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
            Self::SetPred { .. } => 9,
            Self::Unnorm { .. } => 10,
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
            | (Self::Cross(a), Self::Cross(b))
            | (Self::Unnorm { items: a, .. }, Self::Unnorm { items: b, .. }) => a == b,
            (Self::Diff(la, ra), Self::Diff(lb, rb)) => la == lb && ra == rb,
            (Self::SetPred { base: ba, pred: pa }, Self::SetPred { base: bb, pred: pb }) => {
                if ba != bb {
                    return false;
                }
                if pa.identity_tag() == pb.identity_tag() {
                    return true;
                }
                match (pa.to_wire_repr(), pb.to_wire_repr()) {
                    (Some(ra), Some(rb)) => set_pred_wire_repr_eq(&ra, &rb),
                    _ => false,
                }
            }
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
            | (Self::Cross(a), Self::Cross(b))
            | (Self::Unnorm { items: a, .. }, Self::Unnorm { items: b, .. }) => a.cmp(b),
            (Self::Diff(la, ra), Self::Diff(lb, rb)) => la.cmp(lb).then_with(|| ra.cmp(rb)),
            (Self::SetPred { base: ba, pred: pa }, Self::SetPred { base: bb, pred: pb }) => {
                ba.cmp(bb).then_with(|| {
                    if pa.identity_tag() == pb.identity_tag() {
                        Ordering::Equal
                    } else {
                        match (pa.to_wire_repr(), pb.to_wire_repr()) {
                            (Some(ra), Some(rb)) => set_pred_wire_repr_cmp(&ra, &rb),
                            (Some(_), None) => Ordering::Less,
                            (None, Some(_)) => Ordering::Greater,
                            (None, None) => pa.identity_tag().cmp(&pb.identity_tag()),
                        }
                    }
                })
            }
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
            Self::Union(parts)
            | Self::Intersect(parts)
            | Self::Cross(parts)
            | Self::Unnorm { items: parts, .. } => parts.hash(state),
            Self::Diff(l, r) => {
                l.hash(state);
                r.hash(state);
            }
            Self::SetPred { base, pred } => {
                base.hash(state);
                if let Some(repr) = pred.to_wire_repr() {
                    let mut sip = Sip128::new();
                    if feed_set_pred_wire_repr_fp(&repr, &mut sip).is_ok() {
                        1u8.hash(state);
                        sip.finish().hash(state);
                    } else {
                        0u8.hash(state);
                        pred.identity_tag().hash(state);
                    }
                } else {
                    0u8.hash(state);
                    pred.identity_tag().hash(state);
                }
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

/// Runtime evaluator handle stored inside [`Value::LazyFunc`].
pub trait LazyFuncEval: Send + Sync + std::fmt::Debug {
    /// Returns the domain set of this function (may be infinite [`LazySet`]).
    fn domain(&self) -> &Value;

    /// Evaluates the un-overridden function body at `key`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluation fails or encounters a recursion cycle.
    fn eval_at(&self, key: &Value, span: Span) -> EvalResult<Value>;

    /// Structural identity pointer/tag for fast equality short-circuiting.
    fn identity_tag(&self) -> usize;

    /// Returns `true` if this lazy function should remain lazy when cached as a
    /// module-level zero-arg constant operator (e.g. single-binder `Cross` `[<<a, b>> \in S \X T |-> ...]`).
    fn keep_lazy_in_const_op(&self) -> bool {
        false
    }

    /// Collects model-value atoms referenced by captured environment/domain.
    fn collect_atoms(&self, _out: &mut Vec<AtomId>) {}

    /// Permutes captured model values if possible.
    fn permute(&self, _perm: &Perm) -> Option<Arc<dyn LazyFuncEval>> {
        None
    }

    /// Binds a weak self-reference on recursive lazy functions after cloning/permutation.
    fn bind_self_func(&self, _lf: &Arc<LazyFunc>) {}

    /// If the un-overridden body is constant (independent of the binder key and free of
    /// nondeterminism/side-effects), evaluates and returns that constant value.
    fn try_eval_constant(&self, _sample_key: &Value, _span: Span) -> Option<EvalResult<Value>> {
        None
    }

    /// Extracts a serializable structural representation of the evaluator body/environment.
    fn to_wire_repr(&self) -> Option<LazyFuncEvalWireRepr> {
        None
    }

    /// Returns `true` if `eval_at` is pure and deterministic (free of RNG/IO/side effects),
    /// so `EXCEPT` updates that equal the un-overridden base value can be safely pruned.
    fn is_pure_deterministic(&self) -> bool {
        false
    }

    /// Returns `true` if `eval_at` might return a value containing a `SetPred`
    /// (or if `domain` yields elements containing `SetPred`).
    fn may_contain_set_pred(&self, _span: Span) -> bool {
        false
    }

    /// Evaluates any `SetPred`s reachable in the un-overridden function body.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating the body or a reachable `SetPred` fails.
    fn check_body_set_preds(&self, _span: Span) -> EvalResult<()> {
        Ok(())
    }
}

/// Serializable representation of a [`LazyFunc`] evaluator (without `overrides`).
#[derive(Clone, Debug)]
pub enum LazyFuncEvalWireRepr {
    Const {
        domain: Value,
        val: Value,
    },
    Lambda {
        domain: Value,
        entries: Vec<(Value, Value)>,
    },
    Runtime {
        domain: Value,
        self_local: Option<crate::intern::LocalId>,
        binders: Vec<crate::hir::Binder>,
        body: Box<crate::hir::HirExpr>,
        view: SetPredWireView,
        in_prime: bool,
        captured_locals: Vec<(crate::intern::LocalId, SetPredWireBinding)>,
        solver_let_seqs: Vec<u32>,
        atom_perm: Vec<(AtomId, AtomId)>,
    },
}

/// Serializable representation of a [`LazyFunc`] (evaluator + overrides).
#[derive(Clone, Debug)]
pub struct LazyFuncWireRepr {
    pub eval: LazyFuncEvalWireRepr,
    pub overrides: Vec<(Value, Value)>,
}

/// Constant-valued lazy function `[x \in domain |-> val]` over an unenumerable finite domain.
#[derive(Debug)]
struct ConstLazyFuncEval {
    domain: Value,
    val: Value,
}

impl LazyFuncEval for ConstLazyFuncEval {
    fn domain(&self) -> &Value {
        &self.domain
    }

    fn eval_at(&self, _key: &Value, _span: Span) -> EvalResult<Value> {
        Ok(self.val.clone())
    }

    fn identity_tag(&self) -> usize {
        std::ptr::from_ref(self) as usize
    }

    fn collect_atoms(&self, out: &mut Vec<AtomId>) {
        self.domain.collect_atoms(out);
        self.val.collect_atoms(out);
    }

    fn permute(&self, perm: &Perm) -> Option<Arc<dyn LazyFuncEval>> {
        Some(Arc::new(Self {
            domain: self.domain.permute(perm),
            val: self.val.permute(perm),
        }))
    }

    fn try_eval_constant(&self, _sample_key: &Value, _span: Span) -> Option<EvalResult<Value>> {
        Some(Ok(self.val.clone()))
    }

    fn to_wire_repr(&self) -> Option<LazyFuncEvalWireRepr> {
        Some(LazyFuncEvalWireRepr::Const {
            domain: self.domain.clone(),
            val: self.val.clone(),
        })
    }

    fn is_pure_deterministic(&self) -> bool {
        true
    }

    fn may_contain_set_pred(&self, span: Span) -> bool {
        self.domain.domain_elems_may_have_set_pred(span) || self.val.has_unenum_set_pred(span)
    }

    fn check_body_set_preds(&self, span: Span) -> EvalResult<()> {
        if !self.may_contain_set_pred(span) {
            return Ok(());
        }
        Value::check_subset_tlc_int_limit(&self.domain, span)?;
        if Value::set_is_empty_stream(&self.domain, span)? {
            return Ok(());
        }
        self.val.check_set_preds_in_val(span)
    }
}

/// Eagerly evaluated function body retaining TLC `FcnLambdaValue` identity/domain semantics
/// (e.g. permitting `EXCEPT` updates that replace `Seq` keys with equivalent `Str` keys until
/// normalized into a `FcnRcdValue` via state storage, `TLCEval`, or `@@`).
#[derive(Debug)]
pub struct LambdaFuncEval {
    domain: Value,
    entries: Arc<[(Value, Value)]>,
}

impl LambdaFuncEval {
    /// Constructs a [`LambdaFuncEval`] from its domain and canonicalized `(key, value)` entries.
    #[must_use]
    pub fn new(domain: Value, entries: Arc<[(Value, Value)]>) -> Self {
        Self { domain, entries }
    }

    /// Returns the underlying `(key, value)` slice.
    #[must_use]
    pub fn entries(&self) -> &Arc<[(Value, Value)]> {
        &self.entries
    }
}

impl LazyFuncEval for LambdaFuncEval {
    fn domain(&self) -> &Value {
        &self.domain
    }

    fn eval_at(&self, key: &Value, span: Span) -> EvalResult<Value> {
        if let Ok(idx) = self.entries.binary_search_by(|(k, _)| k.cmp(key)) {
            return Ok(self.entries[idx].1.clone());
        }
        for (k, v) in self.entries.iter() {
            if k.tla_expr_eq(key, span)
                .map_err(EvalError::with_next_spec_eval)?
            {
                return Ok(v.clone());
            }
        }
        Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "Key not in function domain".to_owned(),
            },
            span,
        )
        .with_next_spec_eval())
    }

    fn identity_tag(&self) -> usize {
        std::ptr::from_ref(self.entries.as_ref()).cast::<()>() as usize
    }

    fn collect_atoms(&self, out: &mut Vec<AtomId>) {
        self.domain.collect_atoms(out);
        for (k, v) in self.entries.iter() {
            k.collect_atoms(out);
            v.collect_atoms(out);
        }
    }

    fn permute(&self, perm: &Perm) -> Option<Arc<dyn LazyFuncEval>> {
        let mut entries: Vec<(Value, Value)> = self
            .entries
            .iter()
            .map(|(k, v)| (k.permute(perm), v.permute(perm)))
            .collect();
        entries.sort_by(|(a, _), (b, _)| a.cmp(b));
        Some(Arc::new(Self {
            domain: self.domain.permute(perm),
            entries: Arc::from(entries),
        }))
    }

    fn to_wire_repr(&self) -> Option<LazyFuncEvalWireRepr> {
        Some(LazyFuncEvalWireRepr::Lambda {
            domain: self.domain.clone(),
            entries: self.entries.to_vec(),
        })
    }

    fn is_pure_deterministic(&self) -> bool {
        true
    }

    fn may_contain_set_pred(&self, span: Span) -> bool {
        self.domain.domain_elems_may_have_set_pred(span)
            || self
                .entries
                .iter()
                .any(|(k, v)| k.has_unenum_set_pred(span) || v.has_unenum_set_pred(span))
    }

    fn check_body_set_preds(&self, span: Span) -> EvalResult<()> {
        if !self.may_contain_set_pred(span) {
            return Ok(());
        }
        for (k, v) in self.entries.iter() {
            k.check_set_preds_in_val(span)?;
            v.check_set_preds_in_val(span)?;
        }
        Ok(())
    }
}

/// Opaque memoization cache for [`LazyFunc`] so `Value` itself has no
/// visible interior mutability in its type signature.
pub trait LazyFuncCache: Send + Sync + std::fmt::Debug {
    /// Returns `true` if `insert_cached` has been called at least once.
    fn has_cached(&self) -> bool {
        true
    }
    /// Looks up a previously computed value for `key`.
    fn get_cached(&self, key: &Value) -> Option<Value>;
    /// Stores `(key, val)` if not already cached.
    fn insert_cached(&self, key: Value, val: Value);
    /// Returns a snapshot of cached `(key, value)` pairs.
    fn snapshot_cached(&self) -> Vec<(Value, Value)>;
    /// Returns a cached materialized function value when `DOMAIN` forced conversion.
    fn get_materialized(&self) -> Option<&Value> {
        None
    }
    /// Caches a materialized function value after `DOMAIN` forced conversion.
    fn set_materialized(&self, _val: Value) {}
    /// Returns `Some(cached_opt)` if `lazy_func_as_canonical_for_cmp` was already resolved.
    fn get_canonical_cmp(&self) -> Option<Option<&Value>> {
        None
    }
    /// Caches the result (`Some(canon)` or `None`) of `lazy_func_as_canonical_for_cmp`.
    fn set_canonical_cmp(&self, _val: Option<Value>) {}
}

#[derive(Debug, Default)]
struct MutexLazyCache {
    #[allow(clippy::mutable_key_type)]
    inner: std::sync::Mutex<BTreeMap<Value, Value>>,
    has_entries: AtomicBool,
    materialized: std::sync::OnceLock<Value>,
    canonical_cmp: std::sync::OnceLock<Option<Value>>,
}

impl LazyFuncCache for MutexLazyCache {
    fn has_cached(&self) -> bool {
        self.has_entries.load(AtomicOrdering::Acquire)
    }

    fn get_cached(&self, key: &Value) -> Option<Value> {
        if !self.has_cached() {
            return None;
        }
        self.inner
            .lock()
            .expect("LazyFunc cache mutex poisoned")
            .get(key)
            .cloned()
    }

    fn insert_cached(&self, key: Value, val: Value) {
        let mut guard = self.inner.lock().expect("LazyFunc cache mutex poisoned");
        guard.entry(key).or_insert(val);
        self.has_entries.store(true, AtomicOrdering::Release);
    }

    fn snapshot_cached(&self) -> Vec<(Value, Value)> {
        self.inner.lock().map_or_else(
            |_| Vec::new(),
            |g| g.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        )
    }

    fn get_materialized(&self) -> Option<&Value> {
        self.materialized.get()
    }

    fn set_materialized(&self, val: Value) {
        let _ = self.materialized.set(val);
    }

    fn get_canonical_cmp(&self) -> Option<Option<&Value>> {
        self.canonical_cmp.get().map(Option::as_ref)
    }

    fn set_canonical_cmp(&self, val: Option<Value>) {
        let _ = self.canonical_cmp.set(val);
    }
}

/// On-demand (potentially recursive or infinite-domain) TLA+ function value.
#[derive(Clone, Debug)]
pub struct LazyFunc {
    pub eval: Arc<dyn LazyFuncEval>,
    pub overrides: Arc<Vec<(Value, Value)>>,
    pub cache: Arc<dyn LazyFuncCache>,
}

impl LazyFunc {
    /// Constructs a new [`LazyFunc`] with empty overrides and a fresh memo cache.
    #[must_use]
    pub fn new(eval: Arc<dyn LazyFuncEval>) -> Self {
        Self {
            eval,
            overrides: Arc::new(Vec::new()),
            cache: Arc::new(MutexLazyCache::default()),
        }
    }

    /// Constructs a new [`LazyFunc`] with explicit overrides and a fresh memo cache.
    #[must_use]
    pub fn with_overrides(eval: Arc<dyn LazyFuncEval>, mut overrides: Vec<(Value, Value)>) -> Self {
        overrides.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
        Self {
            eval,
            overrides: Arc::new(overrides),
            cache: Arc::new(MutexLazyCache::default()),
        }
    }

    /// Extracts a serializable structural representation if supported by `self.eval`.
    #[must_use]
    pub fn to_wire_repr(&self) -> Option<LazyFuncWireRepr> {
        Some(normalize_lazy_func_wire_repr(LazyFuncWireRepr {
            eval: self.eval.to_wire_repr()?,
            overrides: self.overrides.as_ref().clone(),
        }))
    }
}

struct LazyActiveGuard;

impl Drop for LazyActiveGuard {
    fn drop(&mut self) {
        ACTIVE_LAZY_FUNC_KEYS.with(|cell| {
            let _ = cell.borrow_mut().pop();
        });
    }
}

std::thread_local! {
    static ACTIVE_LAZY_FUNC_KEYS: std::cell::RefCell<Vec<(usize, Value)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Returns `true` when the current thread is actively evaluating the body of a [`LazyFunc`].
#[must_use]
pub fn has_active_lazy_func() -> bool {
    ACTIVE_LAZY_FUNC_KEYS.with(|cell| !cell.borrow().is_empty())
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
    Real(i64, i64),
    Infinity(bool),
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
    LazyFunc(Arc<LazyFunc>),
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
                let v = if v.has_lazy_set() {
                    v.canonicalize_finite_lazy_sets(span)?
                } else {
                    v
                };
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
            (Self::Bool(a), Self::Bool(b)) | (Self::Infinity(a), Self::Infinity(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Real(an, ad), Self::Real(bn, bd)) => an == bn && ad == bd,
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::Atom(a), Self::Atom(b)) => a == b,
            (Self::AtomSet(a), Self::AtomSet(b)) => a == b,
            (Self::IntRange(a0, a1), Self::IntRange(b0, b1)) => a0 == b0 && a1 == b1,
            (Self::IntRange(lo, hi), Self::Set(items))
            | (Self::Set(items), Self::IntRange(lo, hi)) => {
                Self::contiguous_int_range(items) == Some((*lo, *hi))
            }
            (Self::Set(a), Self::Set(b)) | (Self::Seq(a), Self::Seq(b)) => a == b,
            (Self::Seq(a), Self::Func(b)) | (Self::Func(b), Self::Seq(a)) => {
                a.is_empty() && b.is_empty()
            }
            (Self::Record(a), Self::Record(b)) => a == b,
            (Self::AtomFunc(a), Self::AtomFunc(b)) => a == b,
            (Self::Func(a), Self::Func(b)) => a == b,
            (Self::LazySet(a), Self::LazySet(b)) => {
                if a == b {
                    return true;
                }
                let sp = Span::default();
                if self.allows_empty_cross_enum(sp)
                    && other.allows_empty_cross_enum(sp)
                    && !self.exceeds_enum_limit(sp).unwrap_or(true)
                    && !other.exceeds_enum_limit(sp).unwrap_or(true)
                    && let (Ok(ca), Ok(cb)) = (self.to_canonical(), other.to_canonical())
                {
                    return ca == cb;
                }
                false
            }
            (Self::LazySet(_), rhs)
                if self.allows_empty_cross_enum(Span::default())
                    && !self.exceeds_enum_limit(Span::default()).unwrap_or(true) =>
            {
                self.to_canonical().is_ok_and(|ca| &ca == rhs)
            }
            (lhs, Self::LazySet(_))
                if other.allows_empty_cross_enum(Span::default())
                    && !other.exceeds_enum_limit(Span::default()).unwrap_or(true) =>
            {
                other.to_canonical().is_ok_and(|cb| lhs == &cb)
            }
            (Self::LazyFunc(_), Self::LazyFunc(_)) => Self::eq_lazy_func_pair(self, other),
            (Self::LazyFunc(_), _) => Self::eq_lazy_func_left(self, other),
            (_, Self::LazyFunc(_)) => Self::eq_lazy_func_left(other, self),
            _ => false,
        }
    }
}

impl Value {
    #[cold]
    #[inline(never)]
    fn eq_lazy_func_pair(&self, other: &Self) -> bool {
        let (Self::LazyFunc(a), Self::LazyFunc(b)) = (self, other) else {
            return false;
        };
        if let (Some(ca), Some(cb)) = (
            self.lazy_func_as_canonical_for_cmp(),
            other.lazy_func_as_canonical_for_cmp(),
        ) {
            return ca == cb;
        }
        match (
            self.as_unenum_const_lazy_func(),
            other.as_unenum_const_lazy_func(),
        ) {
            (Some((da, va, ova)), Some((db, vb, ovb))) => da == db && va == vb && ova == ovb,
            (Some(_), None) | (None, Some(_)) => false,
            (None, None) => match (a.to_wire_repr(), b.to_wire_repr()) {
                (Some(ra), Some(rb)) => {
                    lazy_func_eval_wire_eq(&ra.eval, &rb.eval) && ra.overrides == rb.overrides
                }
                _ => {
                    a.eval.identity_tag() == b.eval.identity_tag()
                        && sorted_overrides_cow(&a.overrides).as_ref()
                            == sorted_overrides_cow(&b.overrides).as_ref()
                }
            },
        }
    }

    #[cold]
    #[inline(never)]
    fn eq_lazy_func_left(&self, rhs: &Self) -> bool {
        self.lazy_func_as_canonical_for_cmp()
            .is_some_and(|ca| &ca == rhs)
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
        if matches!(self, Self::LazySet(_))
            && self.allows_empty_cross_enum(Span::default())
            && !self.exceeds_enum_limit(Span::default()).unwrap_or(true)
            && let Ok(ca) = self.to_canonical()
        {
            return ca.cmp(other);
        }
        if matches!(other, Self::LazySet(_))
            && other.allows_empty_cross_enum(Span::default())
            && !other.exceeds_enum_limit(Span::default()).unwrap_or(true)
            && let Ok(cb) = other.to_canonical()
        {
            return self.cmp(&cb);
        }
        if let Some(ca) = self.lazy_func_as_canonical_for_cmp() {
            return ca.cmp(other);
        }
        if let Some(cb) = other.lazy_func_as_canonical_for_cmp() {
            return self.cmp(&cb);
        }
        let rank = |v: &Self| -> u8 {
            match v {
                Self::Bool(_) => 0,
                Self::Int(_) => 1,
                Self::Str(_) => 2,
                Self::Atom(_) => 3,
                Self::AtomSet(_) => 4,
                Self::IntRange(_, _) | Self::Set(_) => 5,
                Self::Seq(_) => 7,
                Self::Record(_) => 8,
                Self::AtomFunc(_) => 9,
                Self::Func(e) if e.is_empty() => 7,
                Self::Func(_) => 10,
                Self::LazySet(_) => 11,
                Self::LazyFunc(_) => 12,
                Self::Infinity(_) => 13,
                Self::Real(_, _) => 14,
            }
        };
        let ra = rank(self);
        let rb = rank(other);
        if ra != rb {
            return ra.cmp(&rb);
        }
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) | (Self::Infinity(a), Self::Infinity(b)) => a.cmp(b),
            (Self::Int(a), Self::Int(b)) => a.cmp(b),
            (Self::Real(an, ad), Self::Real(bn, bd)) => {
                (i128::from(*an) * i128::from(*bd)).cmp(&(i128::from(*bn) * i128::from(*ad)))
            }
            (Self::Str(a), Self::Str(b)) => a.cmp(b),
            (Self::Atom(a), Self::Atom(b)) => a.cmp(b),
            (Self::AtomSet(a), Self::AtomSet(b)) => a.cmp(b),
            (Self::IntRange(a0, a1), Self::IntRange(b0, b1)) => a0.cmp(b0).then_with(|| a1.cmp(b1)),
            (Self::IntRange(lo, hi), Self::Set(items)) => {
                Self::cmp_int_range_vs_slice(*lo, *hi, items)
            }
            (Self::Set(items), Self::IntRange(lo, hi)) => {
                Self::cmp_int_range_vs_slice(*lo, *hi, items).reverse()
            }
            (Self::Set(a), Self::Set(b)) | (Self::Seq(a), Self::Seq(b)) => a.cmp(b),
            (Self::Seq(a), Self::Func(b)) if b.is_empty() => a.len().cmp(&0),
            (Self::Func(a), Self::Seq(b)) if a.is_empty() => 0usize.cmp(&b.len()),
            (Self::Record(a), Self::Record(b)) => a.cmp(b),
            (Self::AtomFunc(a), Self::AtomFunc(b)) => a.cmp(b),
            (Self::Func(a), Self::Func(b)) => a.cmp(b),
            (Self::LazySet(a), Self::LazySet(b)) => a.cmp(b),
            (Self::LazyFunc(_), Self::LazyFunc(_)) => Self::cmp_lazy_func_pair(self, other),
            _ => unreachable!("rank matched"),
        }
    }
}

impl Value {
    #[cold]
    #[inline(never)]
    fn cmp_lazy_func_pair(&self, other: &Self) -> Ordering {
        let (Self::LazyFunc(a), Self::LazyFunc(b)) = (self, other) else {
            unreachable!("rank matched");
        };
        match (
            self.as_unenum_const_lazy_func(),
            other.as_unenum_const_lazy_func(),
        ) {
            (Some((da, va, ova)), Some((db, vb, ovb))) => da
                .cmp(db)
                .then_with(|| va.cmp(&vb))
                .then_with(|| ova.cmp(&ovb)),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => match (a.to_wire_repr(), b.to_wire_repr()) {
                (Some(ra), Some(rb)) => lazy_func_eval_wire_cmp(&ra.eval, &rb.eval)
                    .then_with(|| ra.overrides.cmp(&rb.overrides)),
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => a
                    .eval
                    .identity_tag()
                    .cmp(&b.eval.identity_tag())
                    .then_with(|| {
                        sorted_overrides_cow(&a.overrides)
                            .as_ref()
                            .cmp(sorted_overrides_cow(&b.overrides).as_ref())
                    }),
            },
        }
    }
}

impl std::hash::Hash for Value {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        if matches!(self, Self::LazySet(_))
            && self.allows_empty_cross_enum(Span::default())
            && !self.exceeds_enum_limit(Span::default()).unwrap_or(true)
            && let Ok(ca) = self.to_canonical()
        {
            ca.hash(state);
            return;
        }
        if let Some(ca) = self.lazy_func_as_canonical_for_cmp() {
            ca.hash(state);
            return;
        }
        if let Self::Set(s) = self
            && let Some((lo, hi)) = Self::contiguous_int_range(s)
        {
            Self::IntRange(lo, hi).hash(state);
            return;
        }
        if let Self::Func(f) = self
            && f.is_empty()
        {
            Self::empty_seq().hash(state);
            return;
        }
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Bool(b) => b.hash(state),
            Self::Int(n) => n.hash(state),
            Self::Real(n, d) => {
                n.hash(state);
                d.hash(state);
            }
            Self::Infinity(pos) => pos.hash(state),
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
            Self::LazyFunc(_) => self.hash_lazy_func(state),
        }
    }
}

impl Value {
    #[cold]
    #[inline(never)]
    fn hash_lazy_func<H: std::hash::Hasher>(&self, state: &mut H) {
        use std::hash::Hash as _;
        let Self::LazyFunc(lf) = self else {
            return;
        };
        if let Some((dom, val, ov)) = self.as_unenum_const_lazy_func() {
            0u8.hash(state);
            dom.hash(state);
            val.hash(state);
            ov.hash(state);
        } else if let Some(repr) = lf.to_wire_repr() {
            if let LazyFuncEvalWireRepr::Const { domain, val } = &repr.eval {
                0u8.hash(state);
                domain.hash(state);
                val.hash(state);
                repr.overrides.hash(state);
            } else {
                let mut sip = Sip128::new();
                if feed_lazy_func_eval_wire_fp(&repr.eval, &mut sip).is_ok() {
                    2u8.hash(state);
                    sip.finish().hash(state);
                } else {
                    1u8.hash(state);
                    lf.eval.identity_tag().hash(state);
                }
                repr.overrides.hash(state);
            }
        } else {
            1u8.hash(state);
            lf.eval.identity_tag().hash(state);
            sorted_overrides_cow(&lf.overrides).as_ref().hash(state);
        }
    }
}

impl LazySet {
    /// Returns `true` if this lazy set has finitely many elements and can be enumerated.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        match self {
            Self::Builtin(_) | Self::Seq(_) => false,
            Self::SetPred { base, .. } => base.is_finite(),
            Self::FuncSet { domain, codomain } => domain.is_finite() && codomain.is_finite(),
            Self::RecordSet(fields) => fields.iter().all(|(_, s)| s.is_finite()),
            Self::Subset(s) => s.is_finite(),
            Self::Union(parts) | Self::Cross(parts) => parts.iter().all(Value::is_finite),
            Self::Intersect(parts) => parts.iter().any(Value::is_finite),
            Self::Diff(lhs, _) => lhs.is_finite(),
            Self::Unnorm { .. } => true,
        }
    }

    /// Returns `true` if `self` is a Cartesian product or record set with an empty factor
    /// appearing in declaration order before any non-finite factor.
    #[must_use]
    pub fn is_empty_cross(&self) -> bool {
        match self {
            Self::Cross(parts) => {
                for p in parts.iter() {
                    if p.is_empty_set() {
                        return true;
                    }
                    if !p.is_finite() {
                        return false;
                    }
                }
                false
            }
            Self::RecordSet(fields) => {
                for (_, s) in fields.iter() {
                    if s.is_empty_set() {
                        return true;
                    }
                    if !s.is_finite() {
                        return false;
                    }
                }
                false
            }
            _ => false,
        }
    }
}

pub type UnenumConstLazyFunc<'a> = (&'a Value, Value, Vec<(Value, Value)>);

enum FuncSetDomCod {
    Empty,
    EmptyDom,
    ConstSingleton(Value),
    Pair(Vec<Value>, Vec<Value>),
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

    /// Canonical empty function `[x \in {} |-> ...]` (distinct from `<<>>` so `EXCEPT` succeeds).
    #[must_use]
    pub fn empty_func() -> Self {
        Self::Func(Arc::from([]))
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
            Self::LazySet(_) | Self::LazyFunc(_) => true,
            Self::Set(items) | Self::Seq(items) => items.iter().any(Self::has_lazy_set),
            Self::Record(fields) => fields.iter().any(|(_, v)| v.has_lazy_set()),
            Self::AtomFunc(entries) => entries.iter().any(|(_, v)| v.has_lazy_set()),
            Self::Func(entries) => entries
                .iter()
                .any(|(k, v)| k.has_lazy_set() || v.has_lazy_set()),
            _ => false,
        }
    }

    /// Returns `true` if `self` is or recursively contains a [`LazyFunc`].
    #[must_use]
    pub fn has_lazy_func(&self) -> bool {
        match self {
            Self::LazyFunc(_) => true,
            Self::Set(items) | Self::Seq(items) => items.iter().any(Self::has_lazy_func),
            Self::Record(fields) => fields.iter().any(|(_, v)| v.has_lazy_func()),
            Self::AtomFunc(entries) => entries.iter().any(|(_, v)| v.has_lazy_func()),
            Self::Func(entries) => entries
                .iter()
                .any(|(k, v)| k.has_lazy_func() || v.has_lazy_func()),
            _ => false,
        }
    }

    /// Returns `true` if `self` is or recursively contains a [`LazySet::Unnorm`].
    #[must_use]
    pub fn has_unnorm(&self) -> bool {
        match self {
            Self::LazySet(l) => match l.as_ref() {
                LazySet::Unnorm { .. } => true,
                LazySet::Subset(s) | LazySet::Seq(s) | LazySet::SetPred { base: s, .. } => {
                    s.has_unnorm()
                }
                LazySet::FuncSet { domain, codomain } | LazySet::Diff(domain, codomain) => {
                    domain.has_unnorm() || codomain.has_unnorm()
                }
                LazySet::RecordSet(fields) => fields.iter().any(|(_, v)| v.has_unnorm()),
                LazySet::Union(parts) | LazySet::Intersect(parts) | LazySet::Cross(parts) => {
                    parts.iter().any(Self::has_unnorm)
                }
                LazySet::Builtin(_) => false,
            },
            Self::Set(items) | Self::Seq(items) => items.iter().any(Self::has_unnorm),
            Self::Record(fields) => fields.iter().any(|(_, v)| v.has_unnorm()),
            Self::AtomFunc(entries) => entries.iter().any(|(_, v)| v.has_unnorm()),
            Self::Func(entries) => entries
                .iter()
                .any(|(k, v)| k.has_unnorm() || v.has_unnorm()),
            _ => false,
        }
    }

    /// Returns `true` if `self` is or recursively contains a [`LazyFunc`] or [`LazySet::Unnorm`].
    #[must_use]
    pub fn has_lazy_func_or_unnorm(&self) -> bool {
        match self {
            Self::LazyFunc(_) => true,
            Self::LazySet(l) => match l.as_ref() {
                LazySet::Unnorm { .. } => true,
                LazySet::Subset(s) | LazySet::Seq(s) | LazySet::SetPred { base: s, .. } => {
                    s.has_lazy_func_or_unnorm()
                }
                LazySet::FuncSet { domain, codomain } | LazySet::Diff(domain, codomain) => {
                    domain.has_lazy_func_or_unnorm() || codomain.has_lazy_func_or_unnorm()
                }
                LazySet::RecordSet(fields) => {
                    fields.iter().any(|(_, v)| v.has_lazy_func_or_unnorm())
                }
                LazySet::Union(parts) | LazySet::Intersect(parts) | LazySet::Cross(parts) => {
                    parts.iter().any(Self::has_lazy_func_or_unnorm)
                }
                LazySet::Builtin(_) => false,
            },
            Self::Set(items) | Self::Seq(items) => items.iter().any(Self::has_lazy_func_or_unnorm),
            Self::Record(fields) => fields.iter().any(|(_, v)| v.has_lazy_func_or_unnorm()),
            Self::AtomFunc(entries) => entries.iter().any(|(_, v)| v.has_lazy_func_or_unnorm()),
            Self::Func(entries) => entries
                .iter()
                .any(|(k, v)| k.has_lazy_func_or_unnorm() || v.has_lazy_func_or_unnorm()),
            _ => false,
        }
    }

    /// Materializes a finite [`LazyFunc`] into a canonical function value (`Seq`, `Record`,
    /// `AtomFunc`, or `Func`), or returns [`EvalErrorKind::InfiniteSet`] if its domain is infinite.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if the domain is infinite or evaluating any key fails.
    pub fn to_canonical_func(&self, span: Span) -> EvalResult<Self> {
        let Self::LazyFunc(lf) = self else {
            return Ok(self.clone());
        };
        if lf.overrides.is_empty()
            && let Some(mat) = lf.cache.get_materialized()
        {
            return Ok(mat.clone());
        }
        let dom = lf.eval.domain();
        if !dom.allows_empty_cross_enum(span) {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate function with infinite domain".to_owned(),
                },
                span,
            ));
        }
        if dom.is_empty_set() {
            return Ok(Self::empty_func());
        }
        let max_set = current_max_set_size().max(10);
        if dom.definitely_exceeds_limit(max_set) {
            check_max_set_size_tlc(max_set.saturating_add(1), span)?;
        }
        let keys = if let Self::LazySet(l) = dom
            && let LazySet::Union(parts) = l.as_ref()
        {
            Self::enumerate_union_readonly(parts, span)?
        } else {
            dom.enumerate_at(span)?
        };
        let mut pairs = Vec::with_capacity(keys.len());
        for k in keys {
            let v = Self::apply_lazy_func_inner(lf, &k, span, false)?;
            pairs.push((k, v));
        }
        Self::make_func(pairs, span)
    }

    fn enumerate_union_readonly(parts: &[Self], span: Span) -> EvalResult<Vec<Self>> {
        let mut acc = Self::empty_set();
        for p in parts {
            let items = match p {
                Self::LazySet(l) => match l.as_ref() {
                    LazySet::Unnorm { items, .. } => Self::normalize_unnorm_slice(items, span)?,
                    LazySet::Union(sub) => Self::enumerate_union_readonly(sub, span)?,
                    _ => p.enumerate_at(span)?,
                },
                _ => p.enumerate_at(span)?,
            };
            let pc = Self::make_set(items, span)?;
            acc = acc.union_expr_eager(&pc, span)?;
        }
        acc.enumerate_at(span)
    }

    /// Constructs a constant-valued [`Self::LazyFunc`] over `domain` mapping every element to `val`.
    #[must_use]
    pub fn make_const_lazy_func(domain: Self, val: Self) -> Self {
        Self::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFuncEval {
            domain,
            val,
        }))))
    }

    /// Constructs a [`Self::LazyFunc`] from a serialized [`LazyFuncEvalWireRepr`] (`Const` or `Lambda`)
    /// and override pairs.
    #[must_use]
    pub fn make_lazy_func_from_static_wire(
        domain: Self,
        val: Self,
        overrides: Vec<(Self, Self)>,
    ) -> Self {
        Self::LazyFunc(Arc::new(LazyFunc::with_overrides(
            Arc::new(ConstLazyFuncEval { domain, val }),
            overrides,
        )))
    }

    /// Materializes a [`LazyFunc`] whose domain fits within `MAX_LAZY_ENUM_GUARD` elements
    /// (or a tiny bounded `SetPred` over a flat range), returning `None` if the domain exceeds
    /// the guard, wraps an unenumerable composite base, or is not enumerable.
    #[must_use]
    pub fn lazy_func_as_canonical_for_cmp(&self) -> Option<Self> {
        const LAZY_CMP_CANON_LIMIT: usize = 64;
        let Self::LazyFunc(lf) = self else {
            return None;
        };
        if lf.overrides.is_empty()
            && let Some(mat) = lf.cache.get_materialized()
        {
            return Some(mat.clone());
        }
        if let Some(cached) = lf.cache.get_canonical_cmp() {
            return cached.cloned();
        }
        let dom = lf.eval.domain();
        let sp = Span::default();
        if !dom.allows_empty_cross_enum(sp) {
            lf.cache.set_canonical_cmp(None);
            return None;
        }
        if !dom.exceeds_enum_limit(sp).unwrap_or(true) {
            let res = self.to_canonical_func(sp).ok();
            lf.cache.set_canonical_cmp(res.clone());
            return res;
        }
        if Self::setpred_base_is_unenum_composite(dom, sp)
            || dom.definitely_exceeds_limit(LAZY_CMP_CANON_LIMIT)
        {
            lf.cache.set_canonical_cmp(None);
            return None;
        }
        let res = if let Ok(Some(keys)) =
            Self::try_collect_bounded_elems(dom, LAZY_CMP_CANON_LIMIT, sp)
        {
            let mut pairs = Vec::with_capacity(keys.len());
            let mut ok = true;
            for k in keys {
                if let Ok(v) = Self::apply_lazy_func_inner(lf, &k, sp, false) {
                    pairs.push((k, v));
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                Self::make_func(pairs, sp).ok()
            } else {
                None
            }
        } else {
            None
        };
        lf.cache.set_canonical_cmp(res.clone());
        res
    }

    fn setpred_base_is_unenum_composite(dom: &Self, sp: Span) -> bool {
        match dom {
            Self::LazySet(l) => match l.as_ref() {
                LazySet::SetPred { base, .. } => {
                    matches!(base, Self::LazySet(_)) && base.exceeds_enum_limit(sp).unwrap_or(true)
                }
                LazySet::Cross(parts) => parts
                    .iter()
                    .any(|p| p.exceeds_enum_limit(sp).unwrap_or(true)),
                LazySet::RecordSet(fields) => fields
                    .iter()
                    .any(|(_, v)| v.exceeds_enum_limit(sp).unwrap_or(true)),
                _ => false,
            },
            _ => false,
        }
    }

    /// Returns `(domain, const_val, effective_overrides)` if `self` is an unenumerable
    /// finite constant [`LazyFunc`] whose overrides have been filtered against `const_val`.
    #[must_use]
    pub fn unenum_const_lazy_func_parts(&self) -> Option<UnenumConstLazyFunc<'_>> {
        self.as_unenum_const_lazy_func()
    }

    fn contains_str_or_seq(&self) -> bool {
        match self {
            Self::Str(_) | Self::Seq(_) => true,
            Self::Set(items) => items.iter().any(Self::contains_str_or_seq),
            Self::Record(fields) => fields.iter().any(|(_, v)| v.contains_str_or_seq()),
            Self::AtomFunc(entries) => entries.iter().any(|(_, v)| v.contains_str_or_seq()),
            Self::Func(entries) => entries
                .iter()
                .any(|(k, v)| k.contains_str_or_seq() || v.contains_str_or_seq()),
            Self::LazySet(l) => match l.as_ref() {
                LazySet::Builtin(BuiltinSet::Str) | LazySet::Seq(_) => true,
                LazySet::Unnorm { items, .. } => items.iter().any(Self::contains_str_or_seq),
                LazySet::Union(parts) | LazySet::Intersect(parts) | LazySet::Cross(parts) => {
                    parts.iter().any(Self::contains_str_or_seq)
                }
                LazySet::Diff(l, _) | LazySet::Subset(l) | LazySet::SetPred { base: l, .. } => {
                    l.contains_str_or_seq()
                }
                LazySet::FuncSet { domain, codomain } => {
                    domain.contains_str_or_seq() || codomain.contains_str_or_seq()
                }
                LazySet::RecordSet(fields) => !fields.is_empty(),
                LazySet::Builtin(_) => false,
            },
            Self::LazyFunc(lf) => {
                lf.eval.domain().contains_str_or_seq()
                    || lf
                        .overrides
                        .iter()
                        .any(|(k, v)| k.contains_str_or_seq() || v.contains_str_or_seq())
            }
            _ => false,
        }
    }

    /// Checks whether `self` is an empty finite set without materializing large lazy domains.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a set or is an unenumerable infinite set.
    pub fn is_empty_set_stream_checked(&self, span: Span) -> EvalResult<bool> {
        self.ensure_is_set(span)?;
        if !self.allows_empty_cross_enum(span) {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate infinite set".to_owned(),
                },
                span,
            ));
        }
        Self::set_is_empty_stream(self, span)
    }

    fn as_unenum_const_lazy_func(&self) -> Option<UnenumConstLazyFunc<'_>> {
        let Self::LazyFunc(lf) = self else {
            return None;
        };
        let dom = lf.eval.domain();
        let sp = Span::default();
        if !dom.allows_empty_cross_enum(sp) || !dom.exceeds_enum_limit(sp).unwrap_or(false) {
            return None;
        }
        if let Some(sample) = Self::first_elem_stream(dom, sp).ok().flatten()
            && let Some(Ok(val)) = lf.eval.try_eval_constant(&sample, sp)
        {
            let mut eff_ov: Vec<(Self, Self)> = lf
                .overrides
                .iter()
                .filter(|(_, v)| v != &val)
                .cloned()
                .collect();
            eff_ov.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
            return Some((dom, val, eff_ov));
        }
        let repr = lf.to_wire_repr()?;
        if let LazyFuncEvalWireRepr::Const { val, .. } = repr.eval {
            return Some((dom, val, repr.overrides));
        }
        None
    }

    /// Returns `true` if `self` is finite or allows enumeration despite empty Cartesian
    /// factors such as `{} \X Nat` inside a `SetPred` or a `Union` with a non-empty finite branch.
    #[must_use]
    fn count_empty_cross_parts(&self) -> usize {
        match self {
            Self::LazySet(l) => match l.as_ref() {
                LazySet::Union(parts) => parts.iter().map(Self::count_empty_cross_parts).sum(),
                _ if l.is_empty_cross() => 1,
                _ => 0,
            },
            _ => 0,
        }
    }

    pub fn allows_empty_cross_enum(&self, span: Span) -> bool {
        if self.is_finite() {
            return true;
        }
        match self {
            Self::LazySet(l) => match l.as_ref() {
                LazySet::SetPred { base, .. } => base.is_finite_or_empty_cross(),
                LazySet::Union(parts) => {
                    parts.iter().all(Self::is_finite_or_empty_cross)
                        && (self.count_empty_cross_parts() >= 2
                            || parts.iter().any(|p| {
                                p.allows_empty_cross_enum(span)
                                    && !Self::set_is_empty_stream(p, span).unwrap_or(false)
                            }))
                }
                LazySet::Intersect(parts) => parts.iter().any(|p| p.allows_empty_cross_enum(span)),
                LazySet::Diff(lhs, _) => lhs.allows_empty_cross_enum(span),
                LazySet::Subset(base) => base.allows_empty_cross_enum(span),
                LazySet::FuncSet { domain, codomain } => {
                    domain.allows_empty_cross_enum(span) && codomain.allows_empty_cross_enum(span)
                }
                LazySet::RecordSet(fields) => {
                    fields.iter().all(|(_, s)| s.allows_empty_cross_enum(span))
                }
                LazySet::Cross(sets) => sets.iter().all(|s| s.allows_empty_cross_enum(span)),
                _ => false,
            },
            _ => false,
        }
    }

    pub(crate) fn is_finite_or_empty_cross(&self) -> bool {
        if self.is_finite() || self.is_empty_set_or_empty_cross() {
            return true;
        }
        match self {
            Self::LazySet(l) => match l.as_ref() {
                LazySet::Union(parts) => parts.iter().all(Self::is_finite_or_empty_cross),
                LazySet::Intersect(parts) => parts.iter().any(Self::is_finite_or_empty_cross),
                LazySet::Diff(lhs, _) | LazySet::SetPred { base: lhs, .. } => {
                    lhs.is_finite_or_empty_cross()
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn is_empty_set_or_empty_cross(&self) -> bool {
        self.is_empty_set() || matches!(self, Self::LazySet(l) if l.is_empty_cross())
    }

    fn max_dom_for_cod_len(cod_len: usize, max_card: u128) -> usize {
        if cod_len <= 1 {
            return usize::MAX;
        }
        let c = cod_len as u128;
        let mut d = 0usize;
        let mut prod = 1u128;
        while let Some(next) = prod.checked_mul(c) {
            if next > max_card {
                break;
            }
            prod = next;
            d += 1;
        }
        d
    }

    fn max_cod_for_dom_len(dom_len: usize, max_card: u128) -> usize {
        if dom_len == 0 {
            return usize::MAX;
        }
        if dom_len == 1 {
            return usize::try_from(max_card).unwrap_or(usize::MAX);
        }
        let exp = u32::try_from(dom_len).unwrap_or(u32::MAX);
        let mut lo = 0u128;
        let mut hi = max_card.min(1024);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if mid.checked_pow(exp).is_some_and(|p| p <= max_card) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        usize::try_from(lo).unwrap_or(usize::MAX)
    }

    fn is_known_nonempty_fast(&self) -> bool {
        match self {
            Self::AtomSet(m) => *m != 0,
            Self::IntRange(lo, hi) => hi >= lo,
            Self::Set(items) => !items.is_empty(),
            Self::LazySet(l) => match l.as_ref() {
                LazySet::Builtin(_) | LazySet::Seq(_) | LazySet::Subset(_) => true,
                LazySet::Union(parts) => parts.iter().any(Self::is_known_nonempty_fast),
                LazySet::Cross(parts) => parts.iter().all(Self::is_known_nonempty_fast),
                LazySet::RecordSet(fields) => {
                    fields.iter().all(|(_, s)| s.is_known_nonempty_fast())
                }
                LazySet::FuncSet { domain, codomain } => {
                    domain.is_empty_set() || codomain.is_known_nonempty_fast()
                }
                LazySet::Unnorm { items, .. } => !items.is_empty(),
                LazySet::SetPred { .. } | LazySet::Diff(_, _) | LazySet::Intersect(_) => false,
            },
            _ => false,
        }
    }

    fn definitely_exceeds_limit(&self, limit: usize) -> bool {
        match self {
            Self::AtomSet(m) => (m.count_ones() as usize) > limit,
            Self::IntRange(lo, hi) => {
                *hi >= *lo
                    && (i128::from(*hi) - i128::from(*lo) + 1)
                        > i128::try_from(limit).unwrap_or(i128::MAX)
            }
            Self::Set(items) => items.len() > limit,
            Self::LazySet(lazy) => match lazy.as_ref() {
                LazySet::Builtin(_) | LazySet::Seq(_) => true,
                LazySet::Subset(base) => {
                    if !base.is_finite() {
                        return false;
                    }
                    if limit == 0 {
                        return true;
                    }
                    let max_b = (limit as u128).ilog2() as usize;
                    base.definitely_exceeds_limit(max_b)
                }
                LazySet::Union(parts) => parts.iter().any(|p| p.definitely_exceeds_limit(limit)),
                LazySet::Cross(parts) => {
                    parts.iter().all(Self::is_known_nonempty_fast)
                        && parts.iter().any(|p| p.definitely_exceeds_limit(limit))
                }
                LazySet::RecordSet(fields) => {
                    fields.iter().all(|(_, s)| s.is_known_nonempty_fast())
                        && fields
                            .iter()
                            .any(|(_, s)| s.definitely_exceeds_limit(limit))
                }
                LazySet::SetPred { .. }
                | LazySet::Diff(_, _)
                | LazySet::Intersect(_)
                | LazySet::FuncSet { .. }
                | LazySet::Unnorm { .. } => false,
            },
            _ => false,
        }
    }

    /// Collects up to `max_elems` elements of `set`, returning `Ok(None)` if `set` contains more.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `set` is infinite or not a set.
    #[allow(clippy::too_many_lines)]
    pub fn try_collect_bounded_elems(
        set: &Self,
        max_elems: usize,
        span: Span,
    ) -> EvalResult<Option<Vec<Self>>> {
        set.ensure_is_set(span)?;
        if set.is_empty_set_or_empty_cross() {
            return Ok(Some(Vec::new()));
        }
        if !set.is_finite_or_empty_cross() {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate infinite set".to_owned(),
                },
                span,
            ));
        }
        if set.definitely_exceeds_limit(max_elems) {
            return Ok(None);
        }
        if !set.exceeds_enum_limit(span)? {
            let elems = set.enumerate_at(span)?;
            return Ok((elems.len() <= max_elems).then_some(elems));
        }
        if let Self::LazySet(lazy) = set {
            match lazy.as_ref() {
                LazySet::Cross(sets) => {
                    if sets.is_empty() {
                        return Ok(if max_elems >= 1 {
                            Some(vec![Self::empty_seq()])
                        } else {
                            None
                        });
                    }
                    let mut comp_elems: Vec<Vec<Self>> = Vec::with_capacity(sets.len());
                    for (idx, s) in sets.iter().enumerate() {
                        let Some(elems) = Self::try_collect_bounded_elems(s, max_elems, span)?
                        else {
                            for rem in &sets[idx + 1..] {
                                if Self::set_is_empty_stream(rem, span)? {
                                    return Ok(Some(Vec::new()));
                                }
                            }
                            return Ok(None);
                        };
                        if elems.is_empty() {
                            return Ok(Some(Vec::new()));
                        }
                        comp_elems.push(elems);
                    }
                    let mut prod = 1usize;
                    for ce in &comp_elems {
                        let Some(next) = prod.checked_mul(ce.len()) else {
                            return Ok(None);
                        };
                        if next > max_elems {
                            return Ok(None);
                        }
                        prod = next;
                    }
                    let mut acc: Vec<Vec<Self>> = vec![Vec::with_capacity(sets.len())];
                    for elems in comp_elems {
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
                    let mut out: Vec<Self> =
                        acc.into_iter().map(|r| Self::Seq(Arc::from(r))).collect();
                    out.sort();
                    out.dedup();
                    return Ok((out.len() <= max_elems).then_some(out));
                }
                LazySet::RecordSet(fields) => {
                    if fields.is_empty() {
                        return Ok(if max_elems >= 1 {
                            Some(vec![Self::empty_seq()])
                        } else {
                            None
                        });
                    }
                    let mut decl_fields: Vec<(StrId, &Self)> = Vec::with_capacity(fields.len());
                    for (k, v) in fields.iter() {
                        if !decl_fields.iter().any(|(ek, _)| ek == k) {
                            decl_fields.push((*k, v));
                        }
                    }
                    let mut comp_elems: Vec<Vec<Self>> = Vec::with_capacity(decl_fields.len());
                    for (idx, (_, s)) in decl_fields.iter().enumerate() {
                        let Some(elems) = Self::try_collect_bounded_elems(s, max_elems, span)?
                        else {
                            for (_, rem) in &decl_fields[idx + 1..] {
                                if Self::set_is_empty_stream(rem, span)? {
                                    return Ok(Some(Vec::new()));
                                }
                            }
                            return Ok(None);
                        };
                        if elems.is_empty() {
                            return Ok(Some(Vec::new()));
                        }
                        comp_elems.push(elems);
                    }
                    let mut prod = 1usize;
                    for ce in &comp_elems {
                        let Some(next) = prod.checked_mul(ce.len()) else {
                            return Ok(None);
                        };
                        if next > max_elems {
                            return Ok(None);
                        }
                        prod = next;
                    }
                    let mut acc: Vec<Vec<(StrId, Self)>> =
                        vec![Vec::with_capacity(decl_fields.len())];
                    for ((fid, _), elems) in decl_fields.iter().zip(comp_elems.iter()) {
                        let mut next = Vec::with_capacity(acc.len().saturating_mul(elems.len()));
                        for prefix in &acc {
                            for elem in elems {
                                let mut row = prefix.clone();
                                row.push((*fid, elem.clone()));
                                next.push(row);
                            }
                        }
                        acc = next;
                    }
                    let mut out: Vec<Self> = acc.into_iter().map(Self::make_record).collect();
                    out.sort();
                    out.dedup();
                    return Ok((out.len() <= max_elems).then_some(out));
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        let mut exceeded = false;
        Self::for_each_set_pred_base_elem(set, span, &mut |elem| {
            if out.len() >= max_elems {
                exceeded = true;
                return Ok(false);
            }
            out.push(elem);
            Ok(true)
        })?;
        if exceeded { Ok(None) } else { Ok(Some(out)) }
    }

    /// Returns `true` if `set` is empty by streaming at most one element.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `set` is infinite or not a set.
    pub fn set_is_empty_stream(set: &Self, span: Span) -> EvalResult<bool> {
        Self::first_elem_stream(set, span).map(|opt| opt.is_none())
    }

    /// Streams and returns the first element of `set`, or `None` if empty.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `set` is infinite or not a set.
    #[allow(clippy::too_many_lines)]
    pub fn first_elem_stream(set: &Self, span: Span) -> EvalResult<Option<Self>> {
        set.ensure_is_set(span)?;
        if !set.is_finite_or_empty_cross() {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate infinite set".to_owned(),
                },
                span,
            ));
        }
        match set {
            Self::AtomSet(mask) => {
                if *mask == 0 {
                    Ok(None)
                } else {
                    let bit = mask.trailing_zeros();
                    Ok(Some(Self::Atom(AtomId(u16::try_from(bit).unwrap_or(0)))))
                }
            }
            Self::IntRange(lo, hi) => Ok((*lo <= *hi).then_some(Self::Int(*lo))),
            Self::Set(items) => Ok(items.first().cloned()),
            Self::LazySet(l) => match l.as_ref() {
                LazySet::Subset(base) => {
                    base.ensure_is_set(span)?;
                    if !base.allows_empty_cross_enum(span) {
                        return Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: "Attempted to enumerate SUBSET of infinite set".to_owned(),
                            },
                            span,
                        ));
                    }
                    Ok(Some(Self::empty_set()))
                }
                LazySet::FuncSet { domain, codomain } => {
                    domain.ensure_is_set(span)?;
                    codomain.ensure_is_set(span)?;
                    if !domain.is_finite_or_empty_cross() || !codomain.is_finite_or_empty_cross() {
                        return Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: "Attempted to enumerate function set over infinite set"
                                    .to_owned(),
                            },
                            span,
                        ));
                    }
                    if Self::set_is_empty_stream(domain, span)? {
                        return Ok(Some(Self::empty_func()));
                    }
                    let Some(c0) = Self::first_elem_stream(codomain, span)? else {
                        return Ok(None);
                    };
                    if domain.exceeds_enum_limit(span)? {
                        return Ok(Some(Self::make_const_lazy_func(domain.clone(), c0)));
                    }
                    let dom = domain.enumerate_at(span)?;
                    let pairs = dom.into_iter().map(|k| (k, c0.clone())).collect();
                    Ok(Some(Self::make_func(pairs, span)?))
                }
                LazySet::RecordSet(fields) => {
                    for (_, fset) in fields.iter() {
                        fset.ensure_is_set(span)?;
                        if !fset.is_finite() {
                            return Err(EvalError::new(
                                EvalErrorKind::InfiniteSet {
                                    message: "Attempted to enumerate infinite set".to_owned(),
                                },
                                span,
                            ));
                        }
                    }
                    if fields.is_empty() {
                        return Ok(Some(Self::empty_seq()));
                    }
                    let mut pairs = Vec::with_capacity(fields.len());
                    let mut any_empty = false;
                    for (fid, fset) in fields.iter() {
                        if let Some(v) = Self::first_elem_stream(fset, span)? {
                            pairs.push((*fid, v));
                        } else {
                            any_empty = true;
                        }
                    }
                    if any_empty {
                        Ok(None)
                    } else {
                        Ok(Some(Self::make_record(pairs)))
                    }
                }
                LazySet::Cross(sets) => {
                    if l.is_empty_cross() {
                        return Ok(None);
                    }
                    for s in sets.iter() {
                        s.ensure_is_set(span)?;
                        if !s.is_finite() {
                            return Err(EvalError::new(
                                EvalErrorKind::InfiniteSet {
                                    message: "Attempted to enumerate infinite set".to_owned(),
                                },
                                span,
                            ));
                        }
                    }
                    if sets.is_empty() {
                        return Ok(Some(Self::empty_seq()));
                    }
                    let mut row = Vec::with_capacity(sets.len());
                    let mut any_empty = false;
                    for s in sets.iter() {
                        if let Some(v) = Self::first_elem_stream(s, span)? {
                            row.push(v);
                        } else {
                            any_empty = true;
                        }
                    }
                    if any_empty {
                        Ok(None)
                    } else {
                        Ok(Some(Self::Seq(Arc::from(row))))
                    }
                }
                _ => {
                    let mut first = None;
                    Self::for_each_set_pred_base_elem(set, span, &mut |elem| {
                        first = Some(elem);
                        Ok(false)
                    })?;
                    Ok(first)
                }
            },
            _ => unreachable!("ensure_is_set verified set"),
        }
    }

    /// Returns `true` if constructing a `[x \in self |-> ...]` function comprehension
    /// over `self` should build a lazy [`LazyFunc`] rather than eagerly materializing
    /// an array-backed function, matching TLC's `FcnLambdaValue` evaluation semantics.
    #[must_use]
    pub fn should_build_lazy_func(&self) -> bool {
        matches!(self, Self::LazySet(_))
            || matches!(
                self,
                Self::IntRange(lo, hi)
                    if (i128::from(*hi) - i128::from(*lo) + 1)
                        > i128::try_from(MAX_LAZY_ENUM_GUARD).unwrap_or(i128::MAX)
            )
            || matches!(
                self,
                Self::Set(items)
                    if items
                        .iter()
                        .any(|it| matches!(it, Self::Str(_) | Self::Seq(_)) || it.has_lazy_set())
            )
    }

    /// Materializes finite non-single-`Cross` [`LazyFunc`] values inside a constant operator
    /// value, matching TLC 2.19 constant-operator pre-evaluation.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if materializing a constant lazy function fails.
    pub fn canonicalize_const_op_funcs(&self, span: Span) -> EvalResult<Self> {
        if !self.has_lazy_func_or_unnorm() {
            return Ok(self.clone());
        }
        match self {
            Self::LazyFunc(lf) => {
                if lf.eval.domain().allows_empty_cross_enum(span)
                    && !lf.eval.keep_lazy_in_const_op()
                    && !lf.eval.domain().exceeds_enum_limit(span).unwrap_or(true)
                {
                    let canon = self.to_canonical_func(span)?;
                    canon.canonicalize_const_op_funcs(span)
                } else {
                    Ok(self.clone())
                }
            }
            Self::LazySet(l) => self.canonicalize_const_op_lazy_set(l, span),
            Self::Set(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items.iter() {
                    out.push(it.canonicalize_const_op_funcs(span)?);
                }
                if out.iter().any(Self::has_lazy_set) {
                    if out.len() == 1 {
                        Ok(Self::Set(Arc::from(out)))
                    } else {
                        Self::make_set_lazy(out, span)
                    }
                } else {
                    Self::make_set(out, span)
                }
            }
            Self::Seq(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items.iter() {
                    out.push(it.canonicalize_const_op_funcs(span)?);
                }
                Ok(Self::Seq(Arc::from(out)))
            }
            Self::Record(fields) => {
                let mut out = Vec::with_capacity(fields.len());
                for (k, v) in fields.iter() {
                    out.push((*k, v.canonicalize_const_op_funcs(span)?));
                }
                Ok(Self::Record(Arc::from(out)))
            }
            Self::AtomFunc(entries) => {
                let mut out = Vec::with_capacity(entries.len());
                for (k, v) in entries.iter() {
                    out.push((*k, v.canonicalize_const_op_funcs(span)?));
                }
                Ok(Self::AtomFunc(Arc::from(out)))
            }
            Self::Func(entries) => {
                let mut out = Vec::with_capacity(entries.len());
                for (k, v) in entries.iter() {
                    out.push((
                        k.canonicalize_const_op_funcs(span)?,
                        v.canonicalize_const_op_funcs(span)?,
                    ));
                }
                if out.iter().any(|(k, _)| k.has_unnorm()) {
                    Ok(Self::Func(Arc::from(out)))
                } else {
                    Self::make_func(out, span)
                }
            }
            _ => Ok(self.clone()),
        }
    }

    fn canonicalize_const_op_lazy_set(&self, l: &LazySet, span: Span) -> EvalResult<Self> {
        match l {
            LazySet::Unnorm { items, normalized } => {
                let mut rec_items = Vec::with_capacity(items.len());
                for it in items.iter() {
                    rec_items.push(it.canonicalize_const_op_funcs(span)?);
                }
                match Self::normalize_unnorm_slice(&rec_items, span) {
                    Ok(canon) => {
                        normalized.mark_normalized();
                        Self::make_set(canon, span)
                    }
                    Err(err) if matches!(err.kind, EvalErrorKind::TypeError { .. }) => {
                        Ok(Self::LazySet(Arc::new(LazySet::unnorm(rec_items))))
                    }
                    Err(err) => Err(err),
                }
            }
            LazySet::Builtin(_) => Ok(self.clone()),
            LazySet::Subset(base) => Ok(Self::LazySet(Arc::new(LazySet::Subset(
                base.canonicalize_const_op_funcs(span)?,
            )))),
            LazySet::Seq(base) => Ok(Self::LazySet(Arc::new(LazySet::Seq(
                base.canonicalize_const_op_funcs(span)?,
            )))),
            LazySet::FuncSet { domain, codomain } => {
                Ok(Self::LazySet(Arc::new(LazySet::FuncSet {
                    domain: domain.canonicalize_const_op_funcs(span)?,
                    codomain: codomain.canonicalize_const_op_funcs(span)?,
                })))
            }
            LazySet::RecordSet(fields) => {
                let mut out = Vec::with_capacity(fields.len());
                for (k, v) in fields.iter() {
                    out.push((*k, v.canonicalize_const_op_funcs(span)?));
                }
                Ok(Self::LazySet(Arc::new(LazySet::RecordSet(Arc::from(out)))))
            }
            LazySet::Union(parts) => {
                let mut out = Vec::with_capacity(parts.len());
                for p in parts.iter() {
                    out.push(p.canonicalize_const_op_funcs(span)?);
                }
                Ok(Self::LazySet(Arc::new(LazySet::Union(Arc::from(out)))))
            }
            LazySet::Intersect(parts) => {
                let mut out = Vec::with_capacity(parts.len());
                for p in parts.iter() {
                    out.push(p.canonicalize_const_op_funcs(span)?);
                }
                Ok(Self::LazySet(Arc::new(LazySet::Intersect(Arc::from(out)))))
            }
            LazySet::Diff(lhs, rhs) => Ok(Self::LazySet(Arc::new(LazySet::Diff(
                lhs.canonicalize_const_op_funcs(span)?,
                rhs.canonicalize_const_op_funcs(span)?,
            )))),
            LazySet::Cross(parts) => {
                let mut out = Vec::with_capacity(parts.len());
                for p in parts.iter() {
                    out.push(p.canonicalize_const_op_funcs(span)?);
                }
                Ok(Self::LazySet(Arc::new(LazySet::Cross(Arc::from(out)))))
            }
            LazySet::SetPred { base, pred } => Ok(Self::LazySet(Arc::new(LazySet::SetPred {
                base: base.canonicalize_const_op_funcs(span)?,
                pred: Arc::clone(pred),
            }))),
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
            Self::LazySet(l) => match l.as_ref() {
                LazySet::Unnorm { items, .. } => items.iter().any(Self::contains_infinite_lazy_set),
                _ => !self.allows_empty_cross_enum(Span::default()) && !l.is_empty_cross(),
            },
            Self::LazyFunc(lf) => !lf.eval.domain().allows_empty_cross_enum(Span::default()),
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

    /// Evaluates TLA+ expression equality `self = other` with TLC type-comparability
    /// enforcement (`TypeError` on incompatible non-`Atom` types) and `ModelValue`
    /// (`Atom`) compatibility (`Atom = x` returns `Ok(false)` without `TypeError`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] on incompatible operand types or infinite/unenumerable sets.
    #[allow(clippy::too_many_lines)]
    pub fn tla_expr_eq(&self, other: &Self, span: Span) -> EvalResult<bool> {
        if matches!(self, Self::Atom(_)) || matches!(other, Self::Atom(_)) {
            if self.has_lazy_set() {
                self.check_atom_eq_lazy(span)?;
            }
            if other.has_lazy_set() {
                other.check_atom_eq_lazy(span)?;
            }
            return Ok(self == other);
        }
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => Ok(a == b),
            (Self::Str(a), Self::Str(b)) => Ok(a == b),
            (
                Self::Int(_) | Self::Real(_, _) | Self::Infinity(_),
                Self::Int(_) | Self::Real(_, _) | Self::Infinity(_),
            ) => Ok(self == other),
            _ if self.is_set() && other.is_set() => self.set_tla_expr_eq(other, span),
            _ if self.is_func_like() && other.is_func_like() => self.func_tla_expr_eq(other, span),
            (Self::Seq(items), Self::Str(sid)) => {
                if let Some(res) = with_active_intern(|intern| {
                    let units = intern.get_str_utf16(*sid);
                    if items.len() != units.len() {
                        for item in items.iter() {
                            item.check_set_preds_in_val(span)?;
                        }
                        return Ok(false);
                    }
                    for (item, unit) in items.iter().zip(units) {
                        let ch = Self::Str(intern.intern_utf16_raw(&[unit]));
                        if !item.tla_expr_eq(&ch, span)? {
                            for rest in items.iter() {
                                rest.check_set_preds_in_val(span)?;
                            }
                            return Ok(false);
                        }
                    }
                    Ok(true)
                }) {
                    res
                } else {
                    Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Attempted to compare values of incompatible types."
                                .to_owned(),
                        },
                        span,
                    ))
                }
            }
            _ => {
                if self.contains_infinite_lazy_set() || other.contains_infinite_lazy_set() {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Attempted to compare infinite set".to_owned(),
                        },
                        span,
                    ));
                }
                let message = if self.is_set() || other.is_set() {
                    "Attempted to check equality of a set with a non-set value."
                } else {
                    "Attempted to compare values of incompatible types."
                };
                Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: message.to_owned(),
                    },
                    span,
                ))
            }
        }
    }

    #[inline]
    fn is_func_like(&self) -> bool {
        matches!(
            self,
            Self::Seq(_) | Self::Record(_) | Self::AtomFunc(_) | Self::Func(_) | Self::LazyFunc(_)
        )
    }

    #[allow(clippy::too_many_lines)]
    fn set_tla_expr_eq(&self, other: &Self, span: Span) -> EvalResult<bool> {
        if let (Self::AtomSet(a), Self::AtomSet(b)) = (self, other) {
            return Ok(a == b);
        }
        if let (Self::IntRange(l1, h1), Self::IntRange(l2, h2)) = (self, other) {
            if l1 > h1 && l2 > h2 {
                return Ok(true);
            }
            return Ok(l1 == l2 && h1 == h2);
        }
        if let (Self::LazySet(la), Self::LazySet(lb)) = (self, other) {
            match (la.as_ref(), lb.as_ref()) {
                (LazySet::Builtin(x), LazySet::Builtin(y)) => {
                    return match (x, y) {
                        (BuiltinSet::Any, _) | (_, BuiltinSet::Any) => Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: "Attempted to compare ANY with another value".to_owned(),
                            },
                            span,
                        )),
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
                (LazySet::Subset(a), LazySet::Subset(b)) | (LazySet::Seq(a), LazySet::Seq(b)) => {
                    return a.tla_expr_eq(b, span);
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
                ) => {
                    if !d1.tla_expr_eq(d2, span)? {
                        if !r1.pair_needs_defer(r2, span) {
                            r1.check_set_preds_in_val(span)?;
                            r2.check_set_preds_in_val(span)?;
                        }
                        return Ok(false);
                    }
                    return r1.tla_expr_eq(r2, span);
                }
                (LazySet::Cross(pa), LazySet::Cross(pb))
                    if self.is_finite_or_empty_cross() && other.is_finite_or_empty_cross() =>
                {
                    return self.cross_sets_eq(other, pa, pb, true, span);
                }
                (LazySet::RecordSet(fa), LazySet::RecordSet(fb))
                    if self.is_finite_or_empty_cross() && other.is_finite_or_empty_cross() =>
                {
                    return self.record_sets_eq(other, fa, fb, true, span);
                }
                (
                    LazySet::SetPred { base: ba, pred: pa },
                    LazySet::SetPred { base: bb, pred: pb },
                ) if !ba.is_finite()
                    || !bb.is_finite()
                    || ba.exceeds_enum_limit(span).unwrap_or(true)
                    || bb.exceeds_enum_limit(span).unwrap_or(true) =>
                {
                    let struct_eq = pa.identity_tag() == pb.identity_tag()
                        || matches!(
                            (pa.to_wire_repr(), pb.to_wire_repr()),
                            (Some(ra), Some(rb)) if set_pred_wire_repr_eq(&ra, &rb)
                        );
                    if struct_eq && ba.tla_expr_eq(bb, span)? {
                        return Ok(true);
                    }
                }
                _ => {}
            }
        }
        if let Self::LazySet(la) = self
            && let LazySet::Subset(base) = la.as_ref()
            && Self::subset_base_exceeds_enum_limit(base, span)?
        {
            return Self::subset_gt24_eq_non_subset_expr(base, other, span);
        }
        if let Self::LazySet(lb) = other
            && let LazySet::Subset(base) = lb.as_ref()
            && Self::subset_base_exceeds_enum_limit(base, span)?
        {
            return Self::subset_gt24_eq_non_subset_expr(base, self, span);
        }
        if matches!(self, Self::LazySet(_)) || matches!(other, Self::LazySet(_)) {
            let ca = self.to_canonical_with_span(span)?;
            let cb = other.to_canonical_with_span(span)?;
            self.check_dropped_set_preds_after_canon(span)?;
            other.check_dropped_set_preds_after_canon(span)?;
            return ca.set_tla_expr_eq(&cb, span);
        }
        let len_a = self.cardinality(span)?;
        let len_b = other.cardinality(span)?;
        if len_a != len_b {
            if (self.has_lazy_set() || other.has_lazy_set())
                && !Self::compatible_shapes_for_defer(self, other, span)
            {
                self.check_set_preds_in_val(span)?;
                other.check_set_preds_in_val(span)?;
            }
            return Ok(false);
        }
        if len_a == 0 {
            return Ok(true);
        }
        match (self, other) {
            (Self::Set(va), Self::Set(vb)) => {
                if let (Some(a0), Some(al), Some(b0), Some(bl)) =
                    (va.first(), va.last(), vb.first(), vb.last())
                {
                    let same_scalar_tag = |x: &Self, y: &Self| -> Option<bool> {
                        match (x, y) {
                            (Self::Int(_), Self::Int(_))
                            | (Self::Str(_), Self::Str(_))
                            | (Self::Bool(_), Self::Bool(_))
                            | (Self::Atom(_), Self::Atom(_)) => Some(true),
                            _ => None,
                        }
                    };
                    if same_scalar_tag(a0, al) == Some(true)
                        && same_scalar_tag(b0, bl) == Some(true)
                    {
                        if matches!(a0, Self::Atom(_)) || matches!(b0, Self::Atom(_)) {
                            return Ok(
                                matches!((a0, b0), (Self::Atom(_), Self::Atom(_))) && va == vb
                            );
                        }
                        if std::mem::discriminant(a0) == std::mem::discriminant(b0) {
                            return Ok(va == vb);
                        }
                        return Err(EvalError::new(
                            EvalErrorKind::TypeError {
                                message: "Attempted to compare sets of incompatible types."
                                    .to_owned(),
                            },
                            span,
                        ));
                    }
                }
                if va.len() == vb.len()
                    && !va.iter().any(Self::has_lazy_set)
                    && !vb.iter().any(Self::has_lazy_set)
                    && va == vb
                {
                    return Ok(true);
                }
                let rhs_has_str = vb.iter().any(|it| matches!(it, Self::Str(_)));
                let has_lazy = self.has_lazy_set() || other.has_lazy_set();
                for (i, x) in va.iter().enumerate() {
                    let found = if matches!(x, Self::Seq(_)) && rhs_has_str {
                        match other.contains_expr(x, span) {
                            Ok(true) => true,
                            Ok(false) => {
                                if let Some(str_equiv) = x.seq_as_utf16_str() {
                                    other.contains_expr(&str_equiv, span)?
                                } else {
                                    false
                                }
                            }
                            Err(e) if matches!(e.kind, EvalErrorKind::TypeError { .. }) => {
                                if let Some(str_equiv) = x.seq_as_utf16_str() {
                                    other.contains_expr(&str_equiv, span)?
                                } else {
                                    return Err(e);
                                }
                            }
                            Err(e) => return Err(e),
                        }
                    } else {
                        other.contains_expr(x, span)?
                    };
                    if !found {
                        if has_lazy {
                            for xj in &va[i + 1..] {
                                if !vb
                                    .iter()
                                    .any(|y| Self::compatible_shapes_for_defer(xj, y, span))
                                {
                                    xj.check_set_preds_in_val(span)?;
                                }
                            }
                            for yj in vb.iter() {
                                if !va
                                    .iter()
                                    .any(|x| Self::compatible_shapes_for_defer(x, yj, span))
                                {
                                    yj.check_set_preds_in_val(span)?;
                                }
                            }
                        }
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (Self::Set(va), Self::IntRange(lo, hi)) | (Self::IntRange(lo, hi), Self::Set(va)) => {
                if Self::contiguous_int_range(va) == Some((*lo, *hi)) {
                    return Ok(true);
                }
                for (i, x) in va.iter().enumerate() {
                    if !Self::IntRange(*lo, *hi).contains_expr(x, span)? {
                        for xj in &va[i + 1..] {
                            xj.check_set_preds_in_val(span)?;
                        }
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (Self::AtomSet(mask), other_set) | (other_set, Self::AtomSet(mask)) => {
                for bit in 0..64u16 {
                    if (mask & (1u64 << bit)) != 0
                        && !other_set.contains_expr(&Self::Atom(AtomId(bit)), span)?
                    {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (Self::IntRange(lo, hi), Self::IntRange(l2, h2)) => Ok(lo == l2 && hi == h2),
            _ => unreachable!("all finite canonical set combinations handled"),
        }
    }

    fn subset_gt24_eq_non_subset_expr(base: &Self, other: &Self, span: Span) -> EvalResult<bool> {
        let canon_other = if matches!(other, Self::LazySet(_)) {
            let c = other.to_canonical_with_span(span)?;
            other.check_dropped_set_preds_after_canon(span)?;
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
            base.check_set_preds_in_val(span)?;
            canon_other.check_set_preds_in_val(span)?;
            return Ok(false);
        }
        if !canon_other.contains_expr(&Self::empty_set(), span)? {
            base.check_set_preds_in_val(span)?;
            canon_other.check_set_preds_in_val(span)?;
            return Ok(false);
        }
        if base_len <= 24 {
            let sub = Self::make_set(Self::enumerate_subset(base, span)?, span)?;
            return sub.tla_expr_eq(&canon_other, span);
        }
        Self::enumerate_subset(base, span).map(|_| unreachable!("base_len > 24 always errors"))
    }

    fn all_domain_elems_covered_by_overrides(
        da: &Self,
        la: &LazyFunc,
        lb: &LazyFunc,
        expr_eq: bool,
        span: Span,
    ) -> EvalResult<bool> {
        let max_ov = la.overrides.len().saturating_add(lb.overrides.len());
        let Some(dom_elems) = Self::try_collect_bounded_elems(da, max_ov, span)? else {
            return Ok(false);
        };
        for k in &dom_elems {
            let mut overridden = false;
            for (ok, _) in la.overrides.iter() {
                let eq = if expr_eq {
                    ok.tla_expr_eq(k, span)?
                } else {
                    ok.tla_eq(k, span)?
                };
                if eq {
                    overridden = true;
                    break;
                }
            }
            if !overridden {
                for (ok, _) in lb.overrides.iter() {
                    let eq = if expr_eq {
                        ok.tla_expr_eq(k, span)?
                    } else {
                        ok.tla_eq(k, span)?
                    };
                    if eq {
                        overridden = true;
                        break;
                    }
                }
            }
            if !overridden {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn lazy_func_domain_check_finite(&self, span: Span) -> EvalResult<()> {
        if let Self::LazyFunc(lf) = self
            && !lf.eval.domain().allows_empty_cross_enum(span)
        {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate function with infinite domain".to_owned(),
                },
                span,
            ));
        }
        Ok(())
    }

    fn func_eq_unenum_wire_structural_lf(
        la: &LazyFunc,
        lb: &LazyFunc,
        span: Span,
        expr_eq: bool,
    ) -> EvalResult<bool> {
        if !la.eval.domain().exceeds_enum_limit(span).unwrap_or(true)
            && !lb.eval.domain().exceeds_enum_limit(span).unwrap_or(true)
        {
            return Ok(false);
        }
        let Some((ra, rb)) = la.to_wire_repr().zip(lb.to_wire_repr()) else {
            return Ok(false);
        };
        if !lazy_func_eval_wire_eq(&ra.eval, &rb.eval) || ra.overrides.len() != rb.overrides.len() {
            return Ok(false);
        }
        for ((ka, va), (kb, vb)) in ra.overrides.iter().zip(rb.overrides.iter()) {
            let eq = if expr_eq {
                ka.tla_expr_eq(kb, span)? && va.tla_expr_eq(vb, span)?
            } else {
                ka.tla_eq(kb, span)? && va.tla_eq(vb, span)?
            };
            if !eq {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn func_eq_unenum_wire_structural(
        lhs: &Self,
        rhs: &Self,
        span: Span,
        expr_eq: bool,
    ) -> EvalResult<bool> {
        let (Self::LazyFunc(la), Self::LazyFunc(lb)) = (lhs, rhs) else {
            return Ok(false);
        };
        Self::func_eq_unenum_wire_structural_lf(la, lb, span, expr_eq)
    }

    /// Enforces TLC's 30-element integer-overflow limit on `SUBSET(base)` domains.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] when `set` is `SUBSET(base)` with infinite
    /// `base` or `|base| > 30`.
    pub fn check_subset_tlc_int_limit(set: &Self, span: Span) -> EvalResult<()> {
        if let Self::LazySet(l) = set
            && let LazySet::Subset(base) = l.as_ref()
        {
            if !base.allows_empty_cross_enum(span) {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to enumerate SUBSET of infinite set".to_owned(),
                    },
                    span,
                ));
            }
            if base.exceeds_enum_limit(span)? {
                if Self::try_collect_bounded_elems(base, 30, span)?.is_none() {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Subset cardinality exceeds TLC integer limit".to_owned(),
                        },
                        span,
                    ));
                }
            } else if base.cardinality(span)? > 30 {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Subset cardinality exceeds TLC integer limit".to_owned(),
                    },
                    span,
                ));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn func_eq_unenum_lazy(
        &self,
        other: &Self,
        span: Span,
        expr_eq: bool,
    ) -> EvalResult<Option<bool>> {
        const MAX_DEFERRED_KEYS: usize = 1024;
        if let Self::LazyFunc(la) = self {
            Self::check_subset_tlc_int_limit(la.eval.domain(), span)?;
        }
        if let Self::LazyFunc(lb) = other {
            Self::check_subset_tlc_int_limit(lb.eval.domain(), span)?;
        }
        if Self::func_eq_unenum_wire_structural(self, other, span, expr_eq)? {
            return Ok(Some(true));
        }
        let a_unenum = matches!(
            self,
            Self::LazyFunc(lf)
                if lf.eval.domain().allows_empty_cross_enum(span)
                    && lf.eval.domain().exceeds_enum_limit(span)?
        );
        let b_unenum = matches!(
            other,
            Self::LazyFunc(lf)
                if lf.eval.domain().allows_empty_cross_enum(span)
                    && lf.eval.domain().exceeds_enum_limit(span)?
        );
        if !a_unenum && !b_unenum {
            return Ok(None);
        }
        self.lazy_func_domain_check_finite(span)?;
        other.lazy_func_domain_check_finite(span)?;
        let da = self.domain(span)?;
        let db = other.domain(span)?;
        let dom_eq = if expr_eq {
            da.tla_expr_eq(&db, span)?
        } else {
            da.tla_eq(&db, span)?
        };
        if !dom_eq {
            if expr_eq && !Self::compatible_shapes_for_defer(self, other, span) {
                self.check_set_preds_in_val(span)?;
                other.check_set_preds_in_val(span)?;
            }
            return Ok(Some(false));
        }
        if Self::set_is_empty_stream(&da, span)? {
            return Ok(Some(true));
        }
        if let (Self::LazyFunc(la), Self::LazyFunc(lb)) = (self, other) {
            let sample = Self::first_elem_stream(&da, span)?.expect("non-empty domain");
            if let (Some(va_res), Some(vb_res)) = (
                la.eval.try_eval_constant(&sample, span),
                lb.eval.try_eval_constant(&sample, span),
            ) {
                let va = va_res?;
                let vb = vb_res?;
                let check_remaining_lf = || -> EvalResult<()> {
                    for (k, v) in la.overrides.iter().chain(lb.overrides.iter()) {
                        k.check_set_preds_in_val(span)?;
                        match (
                            Self::apply_lazy_func_for_eq(la, self, k, span),
                            Self::apply_lazy_func_for_eq(lb, other, k, span),
                        ) {
                            (Ok(lv), Ok(rv)) => {
                                if !lv.pair_needs_defer(&rv, span) {
                                    lv.check_set_preds_in_val(span)?;
                                    rv.check_set_preds_in_val(span)?;
                                }
                            }
                            _ => v.check_set_preds_in_val(span)?,
                        }
                    }
                    if !va.pair_needs_defer(&vb, span) {
                        va.check_set_preds_in_val(span)?;
                        vb.check_set_preds_in_val(span)?;
                    }
                    Ok(())
                };
                let mut deferred_ov: Vec<(Self, Self)> = Vec::new();
                for (k, _) in la.overrides.iter().chain(lb.overrides.iter()) {
                    if expr_eq {
                        k.check_set_preds_in_val(span)?;
                    }
                    let lhs_v = Self::apply_lazy_func_for_eq(la, self, k, span)?;
                    let rhs_v = Self::apply_lazy_func_for_eq(lb, other, k, span)?;
                    if expr_eq && lhs_v.pair_needs_defer(&rhs_v, span) {
                        deferred_ov.push((lhs_v, rhs_v));
                        continue;
                    }
                    if !Self::pair_tla_eq(&lhs_v, &rhs_v, expr_eq, span)? {
                        if expr_eq {
                            check_remaining_lf()?;
                        }
                        return Ok(Some(false));
                    }
                }
                if (!la.overrides.is_empty() || !lb.overrides.is_empty())
                    && Self::all_domain_elems_covered_by_overrides(&da, la, lb, expr_eq, span)?
                {
                    for (lv, rv) in deferred_ov {
                        if !Self::pair_tla_eq(&lv, &rv, expr_eq, span)? {
                            return Ok(Some(false));
                        }
                    }
                    return Ok(Some(true));
                }
                if expr_eq && va.pair_needs_defer(&vb, span) {
                    for (lv, rv) in deferred_ov {
                        if !Self::pair_tla_eq(&lv, &rv, expr_eq, span)? {
                            return Ok(Some(false));
                        }
                    }
                    return Ok(Some(Self::pair_tla_eq(&va, &vb, expr_eq, span)?));
                }
                if !Self::pair_tla_eq(&va, &vb, expr_eq, span)? {
                    return Ok(Some(false));
                }
                for (lv, rv) in deferred_ov {
                    if !Self::pair_tla_eq(&lv, &rv, expr_eq, span)? {
                        return Ok(Some(false));
                    }
                }
                return Ok(Some(true));
            }

            let need_body_sp_sweep = expr_eq
                && (la.eval.may_contain_set_pred(span) || lb.eval.may_contain_set_pred(span));
            let mut deferred_ov: Vec<(Self, Self)> = Vec::new();
            for (k, _) in la.overrides.iter().chain(lb.overrides.iter()) {
                if expr_eq {
                    k.check_set_preds_in_val(span)?;
                }
                let lhs_v = Self::apply_lazy_func_for_eq(la, self, k, span)?;
                let rhs_v = Self::apply_lazy_func_for_eq(lb, other, k, span)?;
                if expr_eq && lhs_v.pair_needs_defer(&rhs_v, span) {
                    deferred_ov.push((lhs_v, rhs_v));
                    continue;
                }
                if !Self::pair_tla_eq(&lhs_v, &rhs_v, expr_eq, span)? {
                    if expr_eq {
                        for (ok, ov) in la.overrides.iter().chain(lb.overrides.iter()) {
                            ok.check_set_preds_in_val(span)?;
                            match (
                                Self::apply_lazy_func_for_eq(la, self, ok, span),
                                Self::apply_lazy_func_for_eq(lb, other, ok, span),
                            ) {
                                (Ok(lv), Ok(rv)) => {
                                    if !lv.pair_needs_defer(&rv, span) {
                                        lv.check_set_preds_in_val(span)?;
                                        rv.check_set_preds_in_val(span)?;
                                    }
                                }
                                _ => ov.check_set_preds_in_val(span)?,
                            }
                        }
                        if need_body_sp_sweep {
                            let mut seen_preds: HashSet<u128> = HashSet::new();
                            da.for_each_elem(span, |dk| {
                                let lv = Self::apply_lazy_func_for_eq(la, self, &dk, span)?;
                                let rv = Self::apply_lazy_func_for_eq(lb, other, &dk, span)?;
                                if !lv.pair_needs_defer(&rv, span) {
                                    lv.check_set_preds_in_val_dedup(span, &mut seen_preds)?;
                                    rv.check_set_preds_in_val_dedup(span, &mut seen_preds)?;
                                }
                                Ok(true)
                            })?;
                        }
                    }
                    return Ok(Some(false));
                }
            }
            if (!la.overrides.is_empty() || !lb.overrides.is_empty())
                && Self::all_domain_elems_covered_by_overrides(&da, la, lb, expr_eq, span)?
            {
                for (lv, rv) in deferred_ov {
                    if !Self::pair_tla_eq(&lv, &rv, expr_eq, span)? {
                        return Ok(Some(false));
                    }
                }
                return Ok(Some(true));
            }
            let mut mismatch_seen = false;
            let mut seen_preds: HashSet<u128> = HashSet::new();
            let mut deferred_keys: Vec<Self> = Vec::new();
            let mut deferred_overflow = false;
            da.for_each_elem(span, |k| {
                let lhs_v = Self::apply_lazy_func_for_eq(la, self, &k, span)?;
                let rhs_v = Self::apply_lazy_func_for_eq(lb, other, &k, span)?;
                if mismatch_seen {
                    if !lhs_v.pair_needs_defer(&rhs_v, span) {
                        lhs_v.check_set_preds_in_val_dedup(span, &mut seen_preds)?;
                        rhs_v.check_set_preds_in_val_dedup(span, &mut seen_preds)?;
                    }
                    return Ok(true);
                }
                if expr_eq && lhs_v.pair_needs_defer(&rhs_v, span) {
                    if deferred_keys.len() < MAX_DEFERRED_KEYS {
                        deferred_keys.push(k);
                    } else {
                        deferred_overflow = true;
                    }
                    return Ok(true);
                }
                if !Self::pair_tla_eq(&lhs_v, &rhs_v, expr_eq, span)? {
                    mismatch_seen = true;
                    if !need_body_sp_sweep {
                        return Ok(false);
                    }
                }
                Ok(true)
            })?;
            if mismatch_seen {
                return Ok(Some(false));
            }
            for (lv, rv) in deferred_ov {
                if !Self::pair_tla_eq(&lv, &rv, expr_eq, span)? {
                    return Ok(Some(false));
                }
            }
            if !deferred_keys.is_empty() {
                if deferred_overflow {
                    let mut all_ok = true;
                    da.for_each_elem(span, |k| {
                        let lhs_v = Self::apply_lazy_func_for_eq(la, self, &k, span)?;
                        let rhs_v = Self::apply_lazy_func_for_eq(lb, other, &k, span)?;
                        if lhs_v.pair_needs_defer(&rhs_v, span)
                            && !Self::pair_tla_eq(&lhs_v, &rhs_v, expr_eq, span)?
                        {
                            all_ok = false;
                            return Ok(false);
                        }
                        Ok(true)
                    })?;
                    if !all_ok {
                        return Ok(Some(false));
                    }
                } else {
                    for k in deferred_keys {
                        let lhs_v = Self::apply_lazy_func_for_eq(la, self, &k, span)?;
                        let rhs_v = Self::apply_lazy_func_for_eq(lb, other, &k, span)?;
                        if !Self::pair_tla_eq(&lhs_v, &rhs_v, expr_eq, span)? {
                            return Ok(Some(false));
                        }
                    }
                }
            }
            return Ok(Some(true));
        }
        Ok(None)
    }

    pub(crate) fn has_unenum_lazy(&self, span: Span) -> bool {
        if !self.has_lazy_set() {
            return false;
        }
        match self {
            Self::LazySet(ls) => match ls.as_ref() {
                LazySet::SetPred { base, .. } => {
                    !base.is_finite() || base.exceeds_enum_limit(span).unwrap_or(true)
                }
                _ => !ls.is_finite() || self.exceeds_enum_limit(span).unwrap_or(true),
            },
            Self::LazyFunc(lf) => {
                !lf.eval.domain().is_finite()
                    || lf.eval.domain().exceeds_enum_limit(span).unwrap_or(true)
                    || lf.eval.may_contain_set_pred(span)
                    || lf
                        .overrides
                        .iter()
                        .any(|(k, v)| k.has_unenum_lazy(span) || v.has_unenum_lazy(span))
            }
            Self::Set(items) | Self::Seq(items) => items.iter().any(|v| v.has_unenum_lazy(span)),
            Self::Record(fields) => fields.iter().any(|(_, v)| v.has_unenum_lazy(span)),
            Self::AtomFunc(entries) => entries.iter().any(|(_, v)| v.has_unenum_lazy(span)),
            Self::Func(entries) => entries
                .iter()
                .any(|(k, v)| k.has_unenum_lazy(span) || v.has_unenum_lazy(span)),
            _ => false,
        }
    }
}

#[derive(Clone, Copy)]
enum DeferSetElem<'a> {
    Value(&'a Value),
    Int,
    Atom,
    Cross(&'a [Value]),
    RecordSet(&'a [(StrId, Value)]),
    Subset(&'a Value),
}

impl Value {
    fn is_empty_concrete_set(&self) -> bool {
        match self {
            Self::Set(items) => items.is_empty(),
            Self::IntRange(lo, hi) => lo > hi,
            Self::AtomSet(mask) => *mask == 0,
            Self::LazySet(ls) => match ls.as_ref() {
                LazySet::Unnorm { items, .. } => items.is_empty(),
                _ => false,
            },
            _ => false,
        }
    }

    fn is_empty_concrete_func(&self) -> bool {
        match self {
            Self::Seq(s) => s.is_empty(),
            Self::Record(r) => r.is_empty(),
            Self::AtomFunc(f) => f.is_empty(),
            Self::Func(f) => f.is_empty(),
            _ => false,
        }
    }

    fn set_defer_elem_shape(&self, span: Span) -> Option<DeferSetElem<'_>> {
        match self {
            Self::IntRange(lo, hi) => (lo <= hi).then_some(DeferSetElem::Int),
            Self::AtomSet(mask) => (*mask != 0).then_some(DeferSetElem::Atom),
            Self::Set(items) => {
                let first = items.first()?;
                if items
                    .iter()
                    .skip(1)
                    .all(|e| Self::compatible_shapes_for_defer(first, e, span))
                {
                    Some(DeferSetElem::Value(first))
                } else {
                    None
                }
            }
            Self::LazySet(ls) => match ls.as_ref() {
                LazySet::Unnorm { items, .. } => {
                    let first = items.first()?;
                    if items
                        .iter()
                        .skip(1)
                        .all(|e| Self::compatible_shapes_for_defer(first, e, span))
                    {
                        Some(DeferSetElem::Value(first))
                    } else {
                        None
                    }
                }
                LazySet::SetPred { base, .. } => {
                    if !base.is_finite() {
                        return None;
                    }
                    base.set_defer_elem_shape(span)
                }
                LazySet::Cross(parts) => {
                    if parts.iter().all(|p| p.set_defer_elem_shape(span).is_some()) {
                        Some(DeferSetElem::Cross(parts))
                    } else {
                        None
                    }
                }
                LazySet::RecordSet(fields) => {
                    if fields
                        .iter()
                        .all(|(_, s)| s.set_defer_elem_shape(span).is_some())
                    {
                        Some(DeferSetElem::RecordSet(fields))
                    } else {
                        None
                    }
                }
                LazySet::Subset(base) => {
                    if base.is_finite() && !base.contains_infinite_lazy_set() {
                        Some(DeferSetElem::Subset(base))
                    } else {
                        None
                    }
                }
                LazySet::Union(parts) => {
                    let mut first_elem: Option<DeferSetElem<'_>> = None;
                    for p in parts.iter() {
                        if p.is_empty_concrete_set() {
                            continue;
                        }
                        let elem = p.set_defer_elem_shape(span)?;
                        if let Some(ref fe) = first_elem {
                            if !Self::defer_set_elems_compatible(*fe, elem, span) {
                                return None;
                            }
                        } else {
                            first_elem = Some(elem);
                        }
                    }
                    first_elem
                }
                LazySet::Builtin(_)
                | LazySet::Seq(_)
                | LazySet::Intersect(_)
                | LazySet::Diff(_, _)
                | LazySet::FuncSet { .. } => None,
            },
            _ => None,
        }
    }

    fn defer_set_elems_compatible(a: DeferSetElem<'_>, b: DeferSetElem<'_>, span: Span) -> bool {
        match (a, b) {
            (DeferSetElem::Value(va), DeferSetElem::Value(vb)) => {
                Self::compatible_shapes_for_defer(va, vb, span)
            }
            (DeferSetElem::Int, DeferSetElem::Int)
            | (DeferSetElem::Atom, _)
            | (_, DeferSetElem::Atom) => true,
            (DeferSetElem::Value(v), DeferSetElem::Int)
            | (DeferSetElem::Int, DeferSetElem::Value(v)) => {
                matches!(
                    v,
                    Self::Int(_) | Self::Real(_, _) | Self::Infinity(_) | Self::Atom(_)
                )
            }
            (DeferSetElem::Cross(pa), DeferSetElem::Cross(pb)) => {
                pa.len() != pb.len()
                    || pa
                        .iter()
                        .zip(pb.iter())
                        .all(|(x, y)| Self::compatible_sets_for_defer(x, y, span))
            }
            (DeferSetElem::Value(Self::Seq(s)), DeferSetElem::Cross(p))
            | (DeferSetElem::Cross(p), DeferSetElem::Value(Self::Seq(s))) => {
                s.len() != p.len()
                    || s.iter().zip(p.iter()).all(|(x, y)| {
                        y.set_defer_elem_shape(span).is_some_and(|ey| {
                            Self::defer_set_elems_compatible(DeferSetElem::Value(x), ey, span)
                        })
                    })
            }
            (DeferSetElem::RecordSet(fa), DeferSetElem::RecordSet(fb)) => {
                fa.len() != fb.len()
                    || fa.iter().zip(fb.iter()).any(|((ka, _), (kb, _))| ka != kb)
                    || fa
                        .iter()
                        .zip(fb.iter())
                        .all(|((_, sa), (_, sb))| Self::compatible_sets_for_defer(sa, sb, span))
            }
            (DeferSetElem::Value(Self::Record(r)), DeferSetElem::RecordSet(f))
            | (DeferSetElem::RecordSet(f), DeferSetElem::Value(Self::Record(r))) => {
                r.len() != f.len()
                    || r.iter().zip(f.iter()).any(|((ka, _), (kb, _))| ka != kb)
                    || r.iter().zip(f.iter()).all(|((_, vr), (_, sf))| {
                        sf.set_defer_elem_shape(span).is_some_and(|ef| {
                            Self::defer_set_elems_compatible(DeferSetElem::Value(vr), ef, span)
                        })
                    })
            }
            (DeferSetElem::Subset(ba), DeferSetElem::Subset(bb)) => {
                Self::compatible_shapes_for_defer(ba, bb, span)
            }
            (DeferSetElem::Value(s), DeferSetElem::Subset(b))
            | (DeferSetElem::Subset(b), DeferSetElem::Value(s)) => {
                s.is_set() && Self::compatible_shapes_for_defer(s, b, span)
            }
            _ => false,
        }
    }

    fn compatible_sets_for_defer(a: &Self, b: &Self, span: Span) -> bool {
        if a.contains_infinite_lazy_set() || b.contains_infinite_lazy_set() {
            return false;
        }
        if a.has_unenum_lazy(span) != b.has_unenum_lazy(span) {
            return false;
        }
        if let (Self::LazySet(la), Self::LazySet(lb)) = (a, b) {
            match (la.as_ref(), lb.as_ref()) {
                (
                    LazySet::FuncSet {
                        domain: d1,
                        codomain: c1,
                    },
                    LazySet::FuncSet {
                        domain: d2,
                        codomain: c2,
                    },
                ) => {
                    return Self::compatible_shapes_for_defer(d1, d2, span)
                        && Self::compatible_shapes_for_defer(c1, c2, span);
                }
                (LazySet::Subset(ba), LazySet::Subset(bb)) => {
                    return Self::compatible_shapes_for_defer(ba, bb, span);
                }
                (LazySet::FuncSet { .. } | LazySet::Subset(_), _)
                | (_, LazySet::FuncSet { .. } | LazySet::Subset(_)) => return false,
                _ => {}
            }
        }
        if matches!(a, Self::LazySet(l) if matches!(l.as_ref(), LazySet::FuncSet { .. } | LazySet::Subset(_)))
            || matches!(b, Self::LazySet(l) if matches!(l.as_ref(), LazySet::FuncSet { .. } | LazySet::Subset(_)))
        {
            return false;
        }
        match (a.set_defer_elem_shape(span), b.set_defer_elem_shape(span)) {
            (None, None) => a.is_empty_concrete_set() && b.is_empty_concrete_set(),
            (Some(ea), Some(eb)) => Self::defer_set_elems_compatible(ea, eb, span),
            _ => false,
        }
    }

    pub(super) fn compatible_lazy_funcs_for_defer(
        la: &LazyFunc,
        lb: &LazyFunc,
        span: Span,
    ) -> bool {
        let da = la.eval.domain();
        let db = lb.eval.domain();
        if !da.is_finite()
            || !db.is_finite()
            || da.contains_infinite_lazy_set()
            || db.contains_infinite_lazy_set()
            || Self::check_subset_tlc_int_limit(da, span).is_err()
            || Self::check_subset_tlc_int_limit(db, span).is_err()
        {
            return false;
        }
        match da.tla_eq(db, span) {
            Ok(true) => {}
            Ok(false) => {
                let lhs_has_sp = da.has_unenum_set_pred(span)
                    || la.eval.may_contain_set_pred(span)
                    || la
                        .overrides
                        .iter()
                        .any(|(k, v)| k.has_unenum_set_pred(span) || v.has_unenum_set_pred(span));
                let rhs_has_sp = db.has_unenum_set_pred(span)
                    || lb.eval.may_contain_set_pred(span)
                    || lb
                        .overrides
                        .iter()
                        .any(|(k, v)| k.has_unenum_set_pred(span) || v.has_unenum_set_pred(span));
                return !lhs_has_sp && !rhs_has_sp;
            }
            Err(_) => return false,
        }
        if Self::set_is_empty_stream(da, span) == Ok(true) {
            return true;
        }
        if Self::func_eq_unenum_wire_structural_lf(la, lb, span, true) == Ok(true) {
            return true;
        }
        let Ok(Some(sample)) = Self::first_elem_stream(da, span) else {
            return false;
        };
        match (
            la.eval.try_eval_constant(&sample, span),
            lb.eval.try_eval_constant(&sample, span),
        ) {
            (Some(Ok(va)), Some(Ok(vb))) => {
                if !Self::compatible_shapes_for_defer(&va, &vb, span) {
                    return false;
                }
                la.overrides.iter().all(|(k, v)| {
                    Self::compatible_shapes_for_defer(k, &sample, span)
                        && Self::compatible_shapes_for_defer(v, &va, span)
                }) && lb.overrides.iter().all(|(k, v)| {
                    Self::compatible_shapes_for_defer(k, &sample, span)
                        && Self::compatible_shapes_for_defer(v, &vb, span)
                })
            }
            (Some(Err(_)), _) | (_, Some(Err(_))) => false,
            _ => {
                let same_base = la.eval.identity_tag() == lb.eval.identity_tag()
                    || matches!(
                        (la.eval.to_wire_repr(), lb.eval.to_wire_repr()),
                        (Some(ra), Some(rb)) if lazy_func_eval_wire_eq(&ra, &rb)
                    );
                if !same_base {
                    return false;
                }
                let a_ok = la.overrides.iter().all(|(k, v)| {
                    Self::compatible_shapes_for_defer(k, &sample, span)
                        && lb
                            .eval
                            .eval_at(k, span)
                            .is_ok_and(|bv| Self::compatible_shapes_for_defer(v, &bv, span))
                });
                let b_ok = lb.overrides.iter().all(|(k, v)| {
                    Self::compatible_shapes_for_defer(k, &sample, span)
                        && la
                            .eval
                            .eval_at(k, span)
                            .is_ok_and(|av| Self::compatible_shapes_for_defer(v, &av, span))
                });
                a_ok && b_ok
            }
        }
    }

    /// Returns `true` if `self` contains an unenumerable `SetPred` or a `LazyFunc` whose
    /// domain/body/overrides may contain one.
    #[must_use]
    pub fn has_unenum_set_pred(&self, span: Span) -> bool {
        if !self.has_lazy_set() {
            return false;
        }
        match self {
            Self::LazySet(ls) => match ls.as_ref() {
                LazySet::SetPred { base, .. } => {
                    !base.is_finite() || base.exceeds_enum_limit(span).unwrap_or(true)
                }
                LazySet::Union(parts)
                | LazySet::Intersect(parts)
                | LazySet::Cross(parts)
                | LazySet::Unnorm { items: parts, .. } => {
                    parts.iter().any(|p| p.has_unenum_set_pred(span))
                }
                LazySet::RecordSet(fields) => {
                    fields.iter().any(|(_, s)| s.has_unenum_set_pred(span))
                }
                LazySet::Diff(l, r) => l.has_unenum_set_pred(span) || r.has_unenum_set_pred(span),
                LazySet::Subset(b) | LazySet::Seq(b) => b.has_unenum_set_pred(span),
                LazySet::FuncSet { domain, codomain } => {
                    domain.has_unenum_set_pred(span) || codomain.has_unenum_set_pred(span)
                }
                LazySet::Builtin(_) => false,
            },
            Self::LazyFunc(lf) => {
                lf.eval.domain().has_unenum_set_pred(span)
                    || lf.eval.may_contain_set_pred(span)
                    || lf
                        .overrides
                        .iter()
                        .any(|(k, v)| k.has_unenum_set_pred(span) || v.has_unenum_set_pred(span))
            }
            Self::Set(items) | Self::Seq(items) => {
                items.iter().any(|v| v.has_unenum_set_pred(span))
            }
            Self::Record(fields) => fields.iter().any(|(_, v)| v.has_unenum_set_pred(span)),
            Self::AtomFunc(entries) => entries.iter().any(|(_, v)| v.has_unenum_set_pred(span)),
            Self::Func(entries) => entries
                .iter()
                .any(|(k, v)| k.has_unenum_set_pred(span) || v.has_unenum_set_pred(span)),
            _ => false,
        }
    }

    /// Evaluates all reachable `SetPred`s inside `self`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if any reachable `SetPred` or `LazyFunc` body fails or exceeds the
    /// enumeration limit.
    pub fn check_set_preds_in_val(&self, span: Span) -> EvalResult<()> {
        if !self.has_lazy_set() {
            return Ok(());
        }
        match self {
            Self::LazySet(ls) => match ls.as_ref() {
                LazySet::SetPred { base, .. } => {
                    let _ = self.to_canonical_with_span(span)?;
                    base.check_dropped_set_preds_after_canon(span)
                }
                LazySet::Union(parts)
                | LazySet::Intersect(parts)
                | LazySet::Cross(parts)
                | LazySet::Unnorm { items: parts, .. } => {
                    for p in parts.iter() {
                        p.check_set_preds_in_val(span)?;
                    }
                    Ok(())
                }
                LazySet::RecordSet(fields) => {
                    for (_, s) in fields.iter() {
                        s.check_set_preds_in_val(span)?;
                    }
                    Ok(())
                }
                LazySet::Diff(l, r) => {
                    l.check_set_preds_in_val(span)?;
                    r.check_set_preds_in_val(span)
                }
                LazySet::Subset(b) | LazySet::Seq(b) => b.check_set_preds_in_val(span),
                LazySet::FuncSet { domain, codomain } => {
                    domain.check_set_preds_in_val(span)?;
                    codomain.check_set_preds_in_val(span)
                }
                LazySet::Builtin(_) => Ok(()),
            },
            Self::LazyFunc(lf) => {
                lf.eval.domain().check_set_preds_in_val(span)?;
                lf.eval.check_body_set_preds(span)?;
                for (k, v) in lf.overrides.iter() {
                    k.check_set_preds_in_val(span)?;
                    v.check_set_preds_in_val(span)?;
                }
                Ok(())
            }
            Self::Set(items) | Self::Seq(items) => {
                for it in items.iter() {
                    it.check_set_preds_in_val(span)?;
                }
                Ok(())
            }
            Self::Record(fields) => {
                for (_, v) in fields.iter() {
                    v.check_set_preds_in_val(span)?;
                }
                Ok(())
            }
            Self::AtomFunc(entries) => {
                for (_, v) in entries.iter() {
                    v.check_set_preds_in_val(span)?;
                }
                Ok(())
            }
            Self::Func(entries) => {
                for (k, v) in entries.iter() {
                    k.check_set_preds_in_val(span)?;
                    v.check_set_preds_in_val(span)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Returns `true` if elements drawn from `self` as a function domain may contain a `SetPred`.
    #[must_use]
    pub fn domain_elems_may_have_set_pred(&self, span: Span) -> bool {
        if !self.has_lazy_set() {
            return false;
        }
        match self {
            Self::LazySet(ls) => match ls.as_ref() {
                LazySet::SetPred { base, .. }
                | LazySet::Subset(base)
                | LazySet::Seq(base)
                | LazySet::Diff(base, _) => base.domain_elems_may_have_set_pred(span),
                LazySet::Cross(parts) | LazySet::Union(parts) | LazySet::Intersect(parts) => {
                    parts.iter().any(|p| p.domain_elems_may_have_set_pred(span))
                }
                LazySet::Unnorm { items, .. } => items.iter().any(|x| x.has_unenum_set_pred(span)),
                LazySet::RecordSet(fields) => fields
                    .iter()
                    .any(|(_, s)| s.domain_elems_may_have_set_pred(span)),
                LazySet::FuncSet { domain, codomain } => {
                    domain.domain_elems_may_have_set_pred(span)
                        || codomain.domain_elems_may_have_set_pred(span)
                }
                LazySet::Builtin(_) => false,
            },
            Self::Set(items) => items.iter().any(|x| x.has_unenum_set_pred(span)),
            _ => false,
        }
    }

    /// Checks all `SetPred`s inside `self`, deduplicating structurally identical `SetPred`s
    /// via `seen_preds` so constant empty `SetPred`s across large domains are checked once.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if any reachable `SetPred` fails or exceeds the enumeration limit.
    pub fn check_set_preds_in_val_dedup(
        &self,
        span: Span,
        seen_preds: &mut HashSet<u128>,
    ) -> EvalResult<()> {
        if !self.has_lazy_set() {
            return Ok(());
        }
        match self {
            Self::LazySet(ls) => match ls.as_ref() {
                LazySet::SetPred { base, .. } => {
                    let mut h = Sip128::new();
                    self.feed_structural_set_fp(&mut h)?;
                    let fp = h.finish();
                    if seen_preds.contains(&fp) {
                        return base.check_dropped_set_preds_after_canon_dedup(span, seen_preds);
                    }
                    let _ = self.to_canonical_with_span(span)?;
                    if seen_preds.len() < 4096 {
                        seen_preds.insert(fp);
                    }
                    base.check_dropped_set_preds_after_canon_dedup(span, seen_preds)
                }
                LazySet::Union(parts)
                | LazySet::Intersect(parts)
                | LazySet::Cross(parts)
                | LazySet::Unnorm { items: parts, .. } => {
                    for p in parts.iter() {
                        p.check_set_preds_in_val_dedup(span, seen_preds)?;
                    }
                    Ok(())
                }
                LazySet::RecordSet(fields) => {
                    for (_, s) in fields.iter() {
                        s.check_set_preds_in_val_dedup(span, seen_preds)?;
                    }
                    Ok(())
                }
                LazySet::Diff(l, r) => {
                    l.check_set_preds_in_val_dedup(span, seen_preds)?;
                    r.check_set_preds_in_val_dedup(span, seen_preds)
                }
                LazySet::Subset(b) | LazySet::Seq(b) => {
                    b.check_set_preds_in_val_dedup(span, seen_preds)
                }
                LazySet::FuncSet { domain, codomain } => {
                    domain.check_set_preds_in_val_dedup(span, seen_preds)?;
                    codomain.check_set_preds_in_val_dedup(span, seen_preds)
                }
                LazySet::Builtin(_) => Ok(()),
            },
            Self::LazyFunc(lf) => {
                lf.eval
                    .domain()
                    .check_set_preds_in_val_dedup(span, seen_preds)?;
                lf.eval.check_body_set_preds(span)?;
                for (k, v) in lf.overrides.iter() {
                    k.check_set_preds_in_val_dedup(span, seen_preds)?;
                    v.check_set_preds_in_val_dedup(span, seen_preds)?;
                }
                Ok(())
            }
            Self::Set(items) | Self::Seq(items) => {
                for it in items.iter() {
                    it.check_set_preds_in_val_dedup(span, seen_preds)?;
                }
                Ok(())
            }
            Self::Record(fields) => {
                for (_, v) in fields.iter() {
                    v.check_set_preds_in_val_dedup(span, seen_preds)?;
                }
                Ok(())
            }
            Self::AtomFunc(entries) => {
                for (_, v) in entries.iter() {
                    v.check_set_preds_in_val_dedup(span, seen_preds)?;
                }
                Ok(())
            }
            Self::Func(entries) => {
                for (k, v) in entries.iter() {
                    k.check_set_preds_in_val_dedup(span, seen_preds)?;
                    v.check_set_preds_in_val_dedup(span, seen_preds)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub(crate) fn check_dropped_set_preds_after_canon(&self, span: Span) -> EvalResult<()> {
        let mut dummy = None;
        self.check_dropped_set_preds_after_canon_inner(span, &mut dummy)
    }

    fn check_dropped_set_preds_after_canon_dedup(
        &self,
        span: Span,
        seen_preds: &mut HashSet<u128>,
    ) -> EvalResult<()> {
        let mut opt = Some(seen_preds);
        self.check_dropped_set_preds_after_canon_inner(span, &mut opt)
    }

    fn check_dropped_set_preds_after_canon_inner(
        &self,
        span: Span,
        seen_preds: &mut Option<&mut HashSet<u128>>,
    ) -> EvalResult<()> {
        if !self.has_lazy_set() {
            return Ok(());
        }
        let Self::LazySet(ls) = self else {
            return Ok(());
        };
        let check_val = |v: &Self, seen: &mut Option<&mut HashSet<u128>>| -> EvalResult<()> {
            if let Some(sp) = seen.as_deref_mut() {
                v.check_set_preds_in_val_dedup(span, sp)
            } else {
                v.check_set_preds_in_val(span)
            }
        };
        match ls.as_ref() {
            LazySet::Cross(parts) => {
                if self.is_empty_set_or_empty_cross()
                    || Self::set_is_empty_stream(self, span).unwrap_or(false)
                {
                    for p in parts.iter() {
                        check_val(p, seen_preds)?;
                    }
                } else {
                    for p in parts.iter() {
                        p.check_dropped_set_preds_after_canon_inner(span, seen_preds)?;
                    }
                }
                Ok(())
            }
            LazySet::RecordSet(fields) => {
                if self.is_empty_set_or_empty_cross()
                    || Self::set_is_empty_stream(self, span).unwrap_or(false)
                {
                    for (_, s) in fields.iter() {
                        check_val(s, seen_preds)?;
                    }
                } else {
                    for (_, s) in fields.iter() {
                        s.check_dropped_set_preds_after_canon_inner(span, seen_preds)?;
                    }
                }
                Ok(())
            }
            LazySet::FuncSet { domain, codomain } => {
                if Self::set_is_empty_stream(domain, span).unwrap_or(false)
                    || Self::set_is_empty_stream(codomain, span).unwrap_or(false)
                {
                    check_val(domain, seen_preds)?;
                    check_val(codomain, seen_preds)?;
                } else {
                    domain.check_dropped_set_preds_after_canon_inner(span, seen_preds)?;
                    codomain.check_dropped_set_preds_after_canon_inner(span, seen_preds)?;
                }
                Ok(())
            }
            LazySet::Subset(base) | LazySet::SetPred { base, .. } => {
                base.check_dropped_set_preds_after_canon_inner(span, seen_preds)
            }
            LazySet::Union(parts) => {
                for p in parts.iter() {
                    p.check_dropped_set_preds_after_canon_inner(span, seen_preds)?;
                }
                Ok(())
            }
            LazySet::Intersect(parts) => {
                if parts.iter().any(Self::is_empty_set_or_empty_cross) {
                    for p in parts.iter() {
                        check_val(p, seen_preds)?;
                    }
                } else {
                    for p in parts.iter() {
                        p.check_dropped_set_preds_after_canon_inner(span, seen_preds)?;
                    }
                }
                Ok(())
            }
            LazySet::Diff(lhs, rhs) => {
                if lhs.is_empty_set_or_empty_cross()
                    || Self::is_known_empty_diff(lhs, rhs, span, true).unwrap_or(false)
                {
                    check_val(lhs, seen_preds)?;
                    check_val(rhs, seen_preds)?;
                } else {
                    lhs.check_dropped_set_preds_after_canon_inner(span, seen_preds)?;
                    rhs.check_dropped_set_preds_after_canon_inner(span, seen_preds)?;
                }
                Ok(())
            }
            LazySet::Builtin(_) | LazySet::Seq(_) | LazySet::Unnorm { .. } => Ok(()),
        }
    }

    pub(crate) fn check_atom_eq_domain_set(&self, span: Span) -> EvalResult<()> {
        if !self.has_lazy_set() {
            return Ok(());
        }
        match self {
            Self::LazySet(ls) => match ls.as_ref() {
                LazySet::Builtin(_) => Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to compare function with infinite domain".to_owned(),
                    },
                    span,
                )),
                LazySet::SetPred { .. } => {
                    let _ = self.to_canonical_with_span(span)?;
                    Ok(())
                }
                LazySet::Subset(b) => {
                    Self::check_subset_tlc_int_limit(self, span)?;
                    b.check_atom_eq_domain_set(span)
                }
                LazySet::Seq(b) => b.check_atom_eq_domain_set(span),
                LazySet::FuncSet { domain, codomain } => {
                    domain.check_atom_eq_domain_set(span)?;
                    codomain.check_atom_eq_domain_set(span)
                }
                LazySet::Cross(parts)
                | LazySet::Union(parts)
                | LazySet::Intersect(parts)
                | LazySet::Unnorm { items: parts, .. } => {
                    for p in parts.iter() {
                        p.check_atom_eq_domain_set(span)?;
                    }
                    Ok(())
                }
                LazySet::RecordSet(fields) => {
                    for (_, s) in fields.iter() {
                        s.check_atom_eq_domain_set(span)?;
                    }
                    Ok(())
                }
                LazySet::Diff(l, r) => {
                    l.check_atom_eq_domain_set(span)?;
                    r.check_atom_eq_domain_set(span)
                }
            },
            _ => Ok(()),
        }
    }

    pub(crate) fn check_atom_eq_lazy(&self, span: Span) -> EvalResult<()> {
        if !self.has_lazy_set() {
            return Ok(());
        }
        match self {
            Self::LazySet(ls) => match ls.as_ref() {
                LazySet::Builtin(_) => Ok(()),
                LazySet::Subset(base) => {
                    if !base.is_finite() {
                        return Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: "Attempted to compare infinite set".to_owned(),
                            },
                            span,
                        ));
                    }
                    base.check_atom_eq_lazy(span)?;
                    if base.exceeds_enum_limit(span)? || base.exact_cardinality_u128(span)? > 30 {
                        return Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: "Subset cardinality exceeds TLC integer limit".to_owned(),
                            },
                            span,
                        ));
                    }
                    Ok(())
                }
                LazySet::Seq(base) => base.check_atom_eq_lazy(span),
                LazySet::FuncSet { domain, codomain } => {
                    domain.check_atom_eq_lazy(span)?;
                    codomain.check_atom_eq_lazy(span)
                }
                LazySet::SetPred { .. } => {
                    let _ = self.to_canonical_with_span(span)?;
                    Ok(())
                }
                LazySet::Cross(parts)
                | LazySet::Union(parts)
                | LazySet::Intersect(parts)
                | LazySet::Unnorm { items: parts, .. } => {
                    for p in parts.iter() {
                        p.check_atom_eq_lazy(span)?;
                    }
                    let _ = self.to_canonical_with_span(span)?;
                    Ok(())
                }
                LazySet::RecordSet(fields) => {
                    for (_, f) in fields.iter() {
                        f.check_atom_eq_lazy(span)?;
                    }
                    let _ = self.to_canonical_with_span(span)?;
                    Ok(())
                }
                LazySet::Diff(lhs, rhs) => {
                    lhs.check_atom_eq_lazy(span)?;
                    rhs.check_atom_eq_lazy(span)?;
                    let _ = self.to_canonical_with_span(span)?;
                    Ok(())
                }
            },
            Self::LazyFunc(lf) => {
                lf.eval.domain().check_atom_eq_domain_set(span)?;
                lf.eval.check_body_set_preds(span)?;
                for (k, v) in lf.overrides.iter() {
                    k.check_atom_eq_lazy(span)?;
                    v.check_atom_eq_lazy(span)?;
                }
                Ok(())
            }
            Self::Set(items) | Self::Seq(items) => {
                for it in items.iter() {
                    it.check_atom_eq_lazy(span)?;
                }
                Ok(())
            }
            Self::Record(fields) => {
                for (_, v) in fields.iter() {
                    v.check_atom_eq_lazy(span)?;
                }
                Ok(())
            }
            Self::AtomFunc(entries) => {
                for (_, v) in entries.iter() {
                    v.check_atom_eq_lazy(span)?;
                }
                Ok(())
            }
            Self::Func(entries) => {
                for (k, v) in entries.iter() {
                    k.check_atom_eq_lazy(span)?;
                    v.check_atom_eq_lazy(span)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub(crate) fn atom_defer_forbidden(&self, span: Span) -> bool {
        if !self.has_lazy_set() {
            return false;
        }
        match self {
            Self::LazySet(ls) => match ls.as_ref() {
                LazySet::Builtin(_) => false,
                LazySet::Subset(base) => {
                    !base.is_finite()
                        || base.atom_defer_forbidden(span)
                        || base.exceeds_enum_limit(span).unwrap_or(true)
                        || base.exact_cardinality_u128(span).unwrap_or(u128::MAX) > 30
                }
                LazySet::Seq(base) => base.atom_defer_forbidden(span),
                LazySet::FuncSet { domain, codomain } => {
                    domain.atom_defer_forbidden(span) || codomain.atom_defer_forbidden(span)
                }
                LazySet::SetPred { base, .. } => {
                    !base.is_finite() || base.exceeds_enum_limit(span).unwrap_or(true)
                }
                LazySet::Cross(parts)
                | LazySet::Union(parts)
                | LazySet::Intersect(parts)
                | LazySet::Unnorm { items: parts, .. } => {
                    !self.is_finite()
                        || self.exceeds_enum_limit(span).unwrap_or(true)
                        || parts.iter().any(|p| p.atom_defer_forbidden(span))
                }
                LazySet::RecordSet(fields) => {
                    !self.is_finite()
                        || self.exceeds_enum_limit(span).unwrap_or(true)
                        || fields.iter().any(|(_, s)| s.atom_defer_forbidden(span))
                }
                LazySet::Diff(l, r) => {
                    !self.is_finite()
                        || self.exceeds_enum_limit(span).unwrap_or(true)
                        || l.atom_defer_forbidden(span)
                        || r.atom_defer_forbidden(span)
                }
            },
            Self::LazyFunc(lf) => {
                !lf.eval.domain().is_finite()
                    || lf.eval.domain().has_unenum_set_pred(span)
                    || lf.eval.may_contain_set_pred(span)
                    || lf
                        .overrides
                        .iter()
                        .any(|(k, v)| k.atom_defer_forbidden(span) || v.atom_defer_forbidden(span))
            }
            Self::Set(items) | Self::Seq(items) => {
                items.iter().any(|x| x.atom_defer_forbidden(span))
            }
            Self::Record(fields) => fields.iter().any(|(_, v)| v.atom_defer_forbidden(span)),
            Self::AtomFunc(entries) => entries.iter().any(|(_, v)| v.atom_defer_forbidden(span)),
            Self::Func(entries) => entries
                .iter()
                .any(|(k, v)| k.atom_defer_forbidden(span) || v.atom_defer_forbidden(span)),
            _ => false,
        }
    }

    fn concrete_func_entries_tlc_order(&self) -> Vec<(Self, Self)> {
        match self {
            Self::Seq(s) => s
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    (
                        Self::Int(i64::try_from(i + 1).unwrap_or(i64::MAX)),
                        v.clone(),
                    )
                })
                .collect(),
            Self::Record(r) => r.iter().map(|(k, v)| (Self::Str(*k), v.clone())).collect(),
            Self::AtomFunc(f) => f.iter().map(|(k, v)| (Self::Atom(*k), v.clone())).collect(),
            Self::Func(f) => {
                let mut out = Vec::with_capacity(f.len());
                for (k, v) in f.iter() {
                    if matches!(k, Self::Atom(_)) {
                        out.push((k.clone(), v.clone()));
                    }
                }
                if out.len() < f.len() {
                    for (k, v) in f.iter() {
                        if !matches!(k, Self::Atom(_)) {
                            out.push((k.clone(), v.clone()));
                        }
                    }
                }
                out
            }
            _ => Vec::new(),
        }
    }

    fn func_entries_atom_first(entries: &[(Self, Self)]) -> impl Iterator<Item = &(Self, Self)> {
        entries
            .iter()
            .filter(|(k, _)| matches!(k, Self::Atom(_)))
            .chain(entries.iter().filter(|(k, _)| !matches!(k, Self::Atom(_))))
    }

    fn compatible_shapes_for_defer(a: &Self, b: &Self, span: Span) -> bool {
        if matches!(a, Self::Atom(_)) || matches!(b, Self::Atom(_)) {
            return !a.atom_defer_forbidden(span) && !b.atom_defer_forbidden(span);
        }
        if matches!(
            (a, b),
            (Self::Bool(_), Self::Bool(_)) | (Self::Str(_), Self::Str(_))
        ) {
            return true;
        }
        if matches!(
            (a, b),
            (
                Self::Int(_) | Self::Real(_, _) | Self::Infinity(_),
                Self::Int(_) | Self::Real(_, _) | Self::Infinity(_)
            )
        ) {
            return true;
        }
        if a.is_set() && b.is_set() {
            return Self::compatible_sets_for_defer(a, b, span);
        }
        match (a, b) {
            (Self::Seq(sa), Self::Seq(sb)) => {
                if sa.len() != sb.len() {
                    return !a.has_unenum_set_pred(span) && !b.has_unenum_set_pred(span);
                }
                sa.iter()
                    .zip(sb.iter())
                    .all(|(x, y)| Self::compatible_shapes_for_defer(x, y, span))
            }
            (Self::Record(ra), Self::Record(rb)) => {
                if ra.len() != rb.len() {
                    return !a.has_unenum_set_pred(span) && !b.has_unenum_set_pred(span);
                }
                for ((ka, va), (kb, vb)) in ra.iter().zip(rb.iter()) {
                    if ka != kb {
                        return !a.has_unenum_set_pred(span) && !b.has_unenum_set_pred(span);
                    }
                    if !Self::compatible_shapes_for_defer(va, vb, span) {
                        return false;
                    }
                }
                true
            }
            (Self::AtomFunc(fa), Self::AtomFunc(fb)) => {
                if fa.len() != fb.len() {
                    return !a.has_unenum_set_pred(span) && !b.has_unenum_set_pred(span);
                }
                for ((ka, va), (kb, vb)) in fa.iter().zip(fb.iter()) {
                    if ka != kb {
                        return !a.has_unenum_set_pred(span) && !b.has_unenum_set_pred(span);
                    }
                    if !Self::compatible_shapes_for_defer(va, vb, span) {
                        return false;
                    }
                }
                true
            }
            (Self::Func(fa), Self::Func(fb)) => {
                if fa.len() != fb.len() {
                    return !a.has_unenum_set_pred(span) && !b.has_unenum_set_pred(span);
                }
                for ((ka, va), (kb, vb)) in
                    Self::func_entries_atom_first(fa).zip(Self::func_entries_atom_first(fb))
                {
                    if !Self::compatible_shapes_for_defer(ka, kb, span) {
                        return false;
                    }
                    if ka.has_unenum_lazy(span) || kb.has_unenum_lazy(span) {
                        if !Self::compatible_shapes_for_defer(va, vb, span) {
                            return false;
                        }
                        continue;
                    }
                    match ka.tla_eq(kb, span) {
                        Ok(false) => {
                            return !a.has_unenum_set_pred(span) && !b.has_unenum_set_pred(span);
                        }
                        Ok(true) => {
                            if !Self::compatible_shapes_for_defer(va, vb, span) {
                                return false;
                            }
                        }
                        Err(_) => return false,
                    }
                }
                true
            }
            (Self::LazyFunc(la), Self::LazyFunc(lb)) => {
                Self::compatible_lazy_funcs_for_defer(la, lb, span)
            }
            _ if a.is_func_like() && b.is_func_like() => {
                a.is_empty_concrete_func() && b.is_empty_concrete_func()
            }
            _ => false,
        }
    }

    #[inline]
    fn pair_needs_defer(&self, other: &Self, span: Span) -> bool {
        (self.has_unenum_lazy(span) || other.has_unenum_lazy(span))
            && Self::compatible_shapes_for_defer(self, other, span)
    }

    #[inline]
    fn pair_tla_eq(x: &Self, y: &Self, expr_eq: bool, span: Span) -> EvalResult<bool> {
        if expr_eq {
            x.tla_expr_eq(y, span)
        } else {
            x.tla_eq(y, span)
        }
    }

    fn slice_tla_eq_with_defer(
        a: &[Self],
        b: &[Self],
        expr_eq: bool,
        span: Span,
    ) -> EvalResult<bool> {
        if a.len() != b.len() {
            if expr_eq {
                for x in a {
                    x.check_set_preds_in_val(span)?;
                }
                for y in b {
                    y.check_set_preds_in_val(span)?;
                }
            }
            return Ok(false);
        }
        let has_lazy = a.iter().any(Self::has_lazy_set) || b.iter().any(Self::has_lazy_set);
        if !has_lazy {
            for (x, y) in a.iter().zip(b.iter()) {
                if !Self::pair_tla_eq(x, y, expr_eq, span)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        let mut deferred: Vec<usize> = Vec::new();
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            if x.pair_needs_defer(y, span) {
                deferred.push(i);
                continue;
            }
            if !Self::pair_tla_eq(x, y, expr_eq, span)? {
                if expr_eq {
                    for (xj, yj) in a[i + 1..].iter().zip(&b[i + 1..]) {
                        if !xj.pair_needs_defer(yj, span) {
                            xj.check_set_preds_in_val(span)?;
                            yj.check_set_preds_in_val(span)?;
                        }
                    }
                }
                return Ok(false);
            }
        }
        for i in deferred {
            if !Self::pair_tla_eq(&a[i], &b[i], expr_eq, span)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn keyed_slice_tla_eq_with_defer<K: Eq>(
        a: &[(K, Self)],
        b: &[(K, Self)],
        expr_eq: bool,
        span: Span,
    ) -> EvalResult<bool> {
        if a.len() != b.len() {
            if expr_eq {
                for (_, va) in a {
                    va.check_set_preds_in_val(span)?;
                }
                for (_, vb) in b {
                    vb.check_set_preds_in_val(span)?;
                }
            }
            return Ok(false);
        }
        let has_lazy =
            a.iter().any(|(_, v)| v.has_lazy_set()) || b.iter().any(|(_, v)| v.has_lazy_set());
        if !has_lazy {
            for ((ka, va), (kb, vb)) in a.iter().zip(b.iter()) {
                if ka != kb || !Self::pair_tla_eq(va, vb, expr_eq, span)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        let mut deferred: Vec<usize> = Vec::new();
        for (i, ((ka, va), (kb, vb))) in a.iter().zip(b.iter()).enumerate() {
            if ka != kb {
                if expr_eq {
                    for (_, v) in a {
                        v.check_set_preds_in_val(span)?;
                    }
                    for (_, v) in b {
                        v.check_set_preds_in_val(span)?;
                    }
                }
                return Ok(false);
            }
            if va.pair_needs_defer(vb, span) {
                deferred.push(i);
                continue;
            }
            if !Self::pair_tla_eq(va, vb, expr_eq, span)? {
                if expr_eq {
                    for (offset, ((kaj, vaj), (kbj, vbj))) in
                        a[i + 1..].iter().zip(&b[i + 1..]).enumerate()
                    {
                        if kaj != kbj {
                            for (_, v) in &a[i + 1 + offset..] {
                                v.check_set_preds_in_val(span)?;
                            }
                            for (_, v) in &b[i + 1 + offset..] {
                                v.check_set_preds_in_val(span)?;
                            }
                            break;
                        }
                        if !vaj.pair_needs_defer(vbj, span) {
                            vaj.check_set_preds_in_val(span)?;
                            vbj.check_set_preds_in_val(span)?;
                        }
                    }
                }
                return Ok(false);
            }
        }
        for i in deferred {
            if !Self::pair_tla_eq(&a[i].1, &b[i].1, expr_eq, span)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_lines)]
    fn func_tla_expr_eq(&self, other: &Self, span: Span) -> EvalResult<bool> {
        if let Some(res) = self.func_eq_unenum_lazy(other, span, true)? {
            return Ok(res);
        }
        let a = if matches!(self, Self::LazyFunc(_)) {
            self.to_canonical_func(span)?
        } else {
            self.clone()
        };
        let b = if matches!(other, Self::LazyFunc(_)) {
            other.to_canonical_func(span)?
        } else {
            other.clone()
        };
        match (&a, &b) {
            (Self::Seq(sa), Self::Seq(sb)) => Self::slice_tla_eq_with_defer(sa, sb, true, span),
            (Self::Seq(sa), Self::Func(fb)) | (Self::Func(fb), Self::Seq(sa)) if fb.is_empty() => {
                for x in sa.iter() {
                    x.check_set_preds_in_val(span)?;
                }
                Ok(sa.is_empty())
            }
            (Self::Record(ra), Self::Record(rb)) => {
                Self::keyed_slice_tla_eq_with_defer(ra, rb, true, span)
            }
            (Self::AtomFunc(fa), Self::AtomFunc(fb)) => {
                Self::keyed_slice_tla_eq_with_defer(fa, fb, true, span)
            }
            _ => {
                if matches!(&a, Self::Func(e) if Self::func_entries_have_str_and_seq(e))
                    || matches!(&b, Self::Func(e) if Self::func_entries_have_str_and_seq(e))
                {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Attempted to check equality of string with non-string."
                                .to_owned(),
                        },
                        span,
                    ));
                }
                let ea = a.concrete_func_entries_tlc_order();
                let eb = b.concrete_func_entries_tlc_order();
                let check_all_set_preds = || -> EvalResult<()> {
                    for (k, v) in &ea {
                        k.check_set_preds_in_val(span)?;
                        v.check_set_preds_in_val(span)?;
                    }
                    for (k, v) in &eb {
                        k.check_set_preds_in_val(span)?;
                        v.check_set_preds_in_val(span)?;
                    }
                    Ok(())
                };
                if ea.len() != eb.len() {
                    check_all_set_preds()?;
                    return Ok(false);
                }
                let mut deferred_pairs: Vec<usize> = Vec::new();
                let mut deferred_vals: Vec<usize> = Vec::new();
                for (i, ((ka, va), (kb, vb))) in ea.iter().zip(eb.iter()).enumerate() {
                    if (ka.has_unenum_lazy(span) || kb.has_unenum_lazy(span))
                        && Self::compatible_shapes_for_defer(ka, kb, span)
                    {
                        deferred_pairs.push(i);
                        continue;
                    }
                    if !ka.tla_expr_eq(kb, span)? {
                        check_all_set_preds()?;
                        return Ok(false);
                    }
                    if (va.has_unenum_lazy(span) || vb.has_unenum_lazy(span))
                        && Self::compatible_shapes_for_defer(va, vb, span)
                    {
                        deferred_vals.push(i);
                        continue;
                    }
                    if !va.tla_expr_eq(vb, span)? {
                        for (offset, ((kaj, vaj), (kbj, vbj))) in
                            ea[i + 1..].iter().zip(&eb[i + 1..]).enumerate()
                        {
                            let k_defer = kaj.pair_needs_defer(kbj, span);
                            if !k_defer {
                                kaj.check_set_preds_in_val(span)?;
                                kbj.check_set_preds_in_val(span)?;
                                let keys_match = if kaj.has_lazy_set() || kbj.has_lazy_set() {
                                    kaj.tla_eq(kbj, span).unwrap_or(false)
                                } else {
                                    kaj == kbj
                                };
                                if !keys_match {
                                    for (k, v) in &ea[i + 1 + offset..] {
                                        k.check_set_preds_in_val(span)?;
                                        v.check_set_preds_in_val(span)?;
                                    }
                                    for (k, v) in &eb[i + 1 + offset..] {
                                        k.check_set_preds_in_val(span)?;
                                        v.check_set_preds_in_val(span)?;
                                    }
                                    break;
                                }
                            }
                            if !vaj.pair_needs_defer(vbj, span) {
                                vaj.check_set_preds_in_val(span)?;
                                vbj.check_set_preds_in_val(span)?;
                            }
                        }
                        return Ok(false);
                    }
                }
                for i in deferred_vals {
                    if !ea[i].1.tla_expr_eq(&eb[i].1, span)? {
                        return Ok(false);
                    }
                }
                for i in deferred_pairs {
                    if !ea[i].0.tla_expr_eq(&eb[i].0, span)? {
                        check_all_set_preds()?;
                        return Ok(false);
                    }
                    if !ea[i].1.tla_expr_eq(&eb[i].1, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
    }

    fn seq_as_utf16_str(&self) -> Option<Self> {
        let Self::Seq(items) = self else {
            return None;
        };
        with_active_intern(|intern| {
            let mut units = Vec::with_capacity(items.len());
            for item in items.iter() {
                let Self::Str(sid) = item else {
                    return None;
                };
                let slice = intern.get_str_utf16(*sid);
                if slice.len() != 1 {
                    return None;
                }
                units.push(slice[0]);
            }
            Some(Self::Str(intern.intern_utf16_raw(&units)))
        })?
    }

    #[inline]
    fn is_uniform_flat_scalar_slice(items: &[Self]) -> bool {
        let (Some(first), Some(last)) = (items.first(), items.last()) else {
            return true;
        };
        matches!(
            (first, last),
            (Self::Bool(_), Self::Bool(_))
                | (Self::Int(_), Self::Int(_))
                | (Self::Str(_), Self::Str(_))
                | (Self::Atom(_), Self::Atom(_))
                | (Self::Real(_, _), Self::Real(_, _))
                | (Self::Infinity(_), Self::Infinity(_))
        )
    }

    #[inline]
    fn is_uniform_flat_scalar_func_keys(entries: &[(Self, Self)]) -> bool {
        let (Some((first, _)), Some((last, _))) = (entries.first(), entries.last()) else {
            return true;
        };
        matches!(
            (first, last),
            (Self::Bool(_), Self::Bool(_))
                | (Self::Int(_), Self::Int(_))
                | (Self::Str(_), Self::Str(_))
                | (Self::Atom(_), Self::Atom(_))
                | (Self::Real(_, _), Self::Real(_, _))
                | (Self::Infinity(_), Self::Infinity(_))
        )
    }

    #[inline]
    fn slice_has_str_and_seq(items: &[Self]) -> bool {
        if items.len() < 2 || Self::is_uniform_flat_scalar_slice(items) {
            return false;
        }
        items.iter().any(|x| matches!(x, Self::Str(_)))
            && items.iter().any(|x| matches!(x, Self::Seq(_)))
    }

    #[inline]
    fn func_entries_have_str_and_seq(entries: &[(Self, Self)]) -> bool {
        if entries.len() < 2 || Self::is_uniform_flat_scalar_func_keys(entries) {
            return false;
        }
        entries.iter().any(|(k, _)| matches!(k, Self::Str(_)))
            && entries.iter().any(|(k, _)| matches!(k, Self::Seq(_)))
    }

    fn ensure_sorted_slice_expr_comparable(items: &[Self], span: Span) -> EvalResult<()> {
        if items.len() <= 1 || Self::is_uniform_flat_scalar_slice(items) {
            return Ok(());
        }
        let mut prev: Option<&Self> = None;
        for item in items {
            if matches!(item, Self::Atom(_)) {
                continue;
            }
            if let Some(p) = prev {
                if matches!((p, item), (Self::Str(_), Self::Seq(_))) {
                    let _ = item.tla_expr_cmp(p, span)?;
                } else {
                    let _ = p.tla_expr_cmp(item, span)?;
                }
            }
            prev = Some(item);
        }
        Ok(())
    }

    fn ensure_sorted_func_keys_expr_comparable(
        entries: &[(Self, Self)],
        span: Span,
    ) -> EvalResult<()> {
        if entries.len() <= 1 || Self::is_uniform_flat_scalar_func_keys(entries) {
            return Ok(());
        }
        let mut prev: Option<&Self> = None;
        for (key, _) in entries {
            if matches!(key, Self::Atom(_)) {
                continue;
            }
            if let Some(p) = prev {
                if matches!((p, key), (Self::Str(_), Self::Seq(_))) {
                    let _ = key.tla_expr_cmp(p, span)?;
                } else {
                    let _ = p.tla_expr_cmp(key, span)?;
                }
            }
            prev = Some(key);
        }
        Ok(())
    }

    /// Partial-order TLA+ expression comparison enforcing TLC type comparability.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] on incompatible operand types or infinite/unenumerable sets.
    #[allow(clippy::too_many_lines)]
    pub fn tla_expr_cmp(&self, other: &Self, span: Span) -> EvalResult<Ordering> {
        if matches!(self, Self::Atom(_)) || matches!(other, Self::Atom(_)) {
            return Ok(self.cmp(other));
        }
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => Ok(a.cmp(b)),
            (Self::Str(a), Self::Str(b)) => Ok(a.cmp(b)),
            (
                Self::Int(_) | Self::Real(_, _) | Self::Infinity(_),
                Self::Int(_) | Self::Real(_, _) | Self::Infinity(_),
            ) => Ok(self.cmp(other)),
            _ if self.is_set() && other.is_set() => self.set_tla_expr_cmp(other, span),
            _ if self.is_func_like() && other.is_func_like() => self.func_tla_expr_cmp(other, span),
            (Self::Seq(items), Self::Str(sid)) => {
                if let Some(res) = with_active_intern(|intern| {
                    let units = intern.get_str_utf16(*sid);
                    let len_ord = items.len().cmp(&units.len());
                    if len_ord != Ordering::Equal {
                        return Ok(len_ord);
                    }
                    for (item, unit) in items.iter().zip(units) {
                        let ch = Self::Str(intern.intern_utf16_raw(&[unit]));
                        let ord = item.tla_expr_cmp(&ch, span)?;
                        if ord != Ordering::Equal {
                            return Ok(ord);
                        }
                    }
                    Ok(Ordering::Equal)
                }) {
                    res
                } else {
                    Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Attempted to compare values of incompatible types."
                                .to_owned(),
                        },
                        span,
                    ))
                }
            }
            _ => {
                if self.contains_infinite_lazy_set() || other.contains_infinite_lazy_set() {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Attempted to compare infinite set".to_owned(),
                        },
                        span,
                    ));
                }
                let message = if self.is_set() || other.is_set() {
                    "Attempted to check equality of a set with a non-set value."
                } else {
                    "Attempted to compare values of incompatible types."
                };
                Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: message.to_owned(),
                    },
                    span,
                ))
            }
        }
    }

    fn set_tla_expr_cmp(&self, other: &Self, span: Span) -> EvalResult<Ordering> {
        if self.exceeds_enum_limit(span).unwrap_or(false)
            || other.exceeds_enum_limit(span).unwrap_or(false)
        {
            if let (Ok(la), Ok(lb)) = (self.cardinality(span), other.cardinality(span))
                && la != lb
            {
                return Ok(la.cmp(&lb));
            }
            if self.set_tla_expr_eq(other, span)? {
                return Ok(Ordering::Equal);
            }
            return Ok(self.cmp(other));
        }
        let ca = if matches!(self, Self::LazySet(_)) {
            self.to_canonical_with_span(span)?
        } else {
            self.clone()
        };
        let cb = if matches!(other, Self::LazySet(_)) {
            other.to_canonical_with_span(span)?
        } else {
            other.clone()
        };
        if matches!(ca, Self::LazySet(_)) || matches!(cb, Self::LazySet(_)) {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to compare infinite set".to_owned(),
                },
                span,
            ));
        }
        if let Self::Set(va) = &ca {
            Self::ensure_sorted_slice_expr_comparable(va, span)?;
        }
        if let Self::Set(vb) = &cb {
            Self::ensure_sorted_slice_expr_comparable(vb, span)?;
        }
        let len_a = ca.cardinality(span)?;
        let len_b = cb.cardinality(span)?;
        if len_a != len_b {
            return Ok(len_a.cmp(&len_b));
        }
        if len_a == 0 {
            return Ok(Ordering::Equal);
        }
        if ca.set_tla_expr_eq(&cb, span)? {
            Ok(Ordering::Equal)
        } else {
            Ok(ca.cmp(&cb))
        }
    }

    #[allow(clippy::too_many_lines)]
    fn func_tla_expr_cmp(&self, other: &Self, span: Span) -> EvalResult<Ordering> {
        let a_unenum = matches!(
            self,
            Self::LazyFunc(lf)
                if lf.eval.domain().allows_empty_cross_enum(span)
                    && lf.eval.domain().exceeds_enum_limit(span)?
        );
        let b_unenum = matches!(
            other,
            Self::LazyFunc(lf)
                if lf.eval.domain().allows_empty_cross_enum(span)
                    && lf.eval.domain().exceeds_enum_limit(span)?
        );
        if a_unenum || b_unenum {
            self.lazy_func_domain_check_finite(span)?;
            other.lazy_func_domain_check_finite(span)?;
            let da = self.domain(span)?;
            let db = other.domain(span)?;
            let dc = da.tla_expr_cmp(&db, span)?;
            if dc != Ordering::Equal {
                return Ok(dc);
            }
            if Self::set_is_empty_stream(&da, span)? {
                return Ok(Ordering::Equal);
            }
            if self.func_eq_unenum_lazy(other, span, true)? == Some(true) {
                return Ok(Ordering::Equal);
            }
            if let (Self::LazyFunc(la), Self::LazyFunc(lb)) = (self, other)
                && let Some(sample) = Self::first_elem_stream(&da, span)?
                && let (Some(va_res), Some(vb_res)) = (
                    la.eval.try_eval_constant(&sample, span),
                    lb.eval.try_eval_constant(&sample, span),
                )
            {
                let va = va_res?;
                let vb = vb_res?;
                let max_card = usize::try_from(MAX_LAZY_ENUM_GUARD).unwrap_or(usize::MAX);
                if da.definitely_exceeds_limit(max_card)
                    || Self::try_collect_bounded_elems(&da, max_card, span)?.is_none()
                {
                    let vc = va.tla_expr_cmp(&vb, span)?;
                    if vc != Ordering::Equal {
                        return Ok(vc);
                    }
                    let mut keys: Vec<Self> = la
                        .overrides
                        .iter()
                        .chain(lb.overrides.iter())
                        .map(|(k, _)| k.clone())
                        .collect();
                    keys.sort();
                    keys.dedup();
                    for k in keys {
                        let lhs_v = self.apply(&k, span)?;
                        let rhs_v = other.apply(&k, span)?;
                        let kc = lhs_v.tla_expr_cmp(&rhs_v, span)?;
                        if kc != Ordering::Equal {
                            return Ok(kc);
                        }
                    }
                    return Ok(Ordering::Equal);
                }
            }
        }
        let a = if matches!(self, Self::LazyFunc(_)) {
            self.to_canonical_func(span)?
        } else {
            self.clone()
        };
        let b = if matches!(other, Self::LazyFunc(_)) {
            other.to_canonical_func(span)?
        } else {
            other.clone()
        };
        match (&a, &b) {
            (Self::Seq(sa), Self::Seq(sb)) => {
                if sa.len() != sb.len() {
                    return Ok(sa.len().cmp(&sb.len()));
                }
                for (x, y) in sa.iter().zip(sb.iter()) {
                    let c = x.tla_expr_cmp(y, span)?;
                    if c != Ordering::Equal {
                        return Ok(c);
                    }
                }
                Ok(Ordering::Equal)
            }
            (Self::Seq(sa), Self::Func(fb)) if fb.is_empty() => Ok(sa.len().cmp(&0)),
            (Self::Func(fa), Self::Seq(sb)) if fa.is_empty() => Ok(0usize.cmp(&sb.len())),
            (Self::Record(ra), Self::Record(rb)) => {
                if ra.len() != rb.len() {
                    return Ok(ra.len().cmp(&rb.len()));
                }
                for ((ka, va), (kb, vb)) in ra.iter().zip(rb.iter()) {
                    let kc = ka.cmp(kb);
                    if kc != Ordering::Equal {
                        return Ok(kc);
                    }
                    let vc = va.tla_expr_cmp(vb, span)?;
                    if vc != Ordering::Equal {
                        return Ok(vc);
                    }
                }
                Ok(Ordering::Equal)
            }
            (Self::AtomFunc(fa), Self::AtomFunc(fb)) => {
                if fa.len() != fb.len() {
                    return Ok(fa.len().cmp(&fb.len()));
                }
                for ((ka, va), (kb, vb)) in fa.iter().zip(fb.iter()) {
                    let kc = ka.cmp(kb);
                    if kc != Ordering::Equal {
                        return Ok(kc);
                    }
                    let vc = va.tla_expr_cmp(vb, span)?;
                    if vc != Ordering::Equal {
                        return Ok(vc);
                    }
                }
                Ok(Ordering::Equal)
            }
            _ => {
                let da = a.domain(span)?;
                let db = b.domain(span)?;
                let dc = da.tla_expr_cmp(&db, span)?;
                if dc != Ordering::Equal {
                    return Ok(dc);
                }
                if matches!(&a, Self::Func(e) if Self::func_entries_have_str_and_seq(e))
                    || matches!(&b, Self::Func(e) if Self::func_entries_have_str_and_seq(e))
                {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Attempted to check equality of string with non-string."
                                .to_owned(),
                        },
                        span,
                    ));
                }
                for k in da.enumerate_at(span)? {
                    let va = a.apply(&k, span)?;
                    let vb = b.apply(&k, span)?;
                    let vc = va.tla_expr_cmp(&vb, span)?;
                    if vc != Ordering::Equal {
                        return Ok(vc);
                    }
                }
                Ok(Ordering::Equal)
            }
        }
    }

    fn tla_eq_slow(&self, other: &Self, span: Span) -> EvalResult<bool> {
        if matches!(self, Self::Atom(_)) || matches!(other, Self::Atom(_)) {
            if self.has_lazy_set() {
                self.check_atom_eq_lazy(span)?;
            }
            if other.has_lazy_set() {
                other.check_atom_eq_lazy(span)?;
            }
            return Ok(self == other);
        }
        if matches!(self, Self::LazyFunc(_)) || matches!(other, Self::LazyFunc(_)) {
            if self.is_func_like()
                && other.is_func_like()
                && let Some(res) = self.func_eq_unenum_lazy(other, span, false)?
            {
                return Ok(res);
            }
            if !self.is_func_like() || !other.is_func_like() {
                if self.contains_infinite_lazy_set() || other.contains_infinite_lazy_set() {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Attempted to compare infinite set".to_owned(),
                        },
                        span,
                    ));
                }
                self.lazy_func_domain_check_finite(span)?;
                other.lazy_func_domain_check_finite(span)?;
                return Ok(false);
            }
            let ca = if matches!(self, Self::LazyFunc(_)) {
                self.to_canonical_func(span)?
            } else {
                self.canonicalize_finite_lazy_sets_preserving_unenum_funcs(span)?
            };
            let cb = if matches!(other, Self::LazyFunc(_)) {
                other.to_canonical_func(span)?
            } else {
                other.canonicalize_finite_lazy_sets_preserving_unenum_funcs(span)?
            };
            return ca.tla_eq(&cb, span);
        }
        if matches!(self, Self::LazySet(_)) || matches!(other, Self::LazySet(_)) {
            return self.tla_eq_lazy(other, span);
        }
        match (self, other) {
            (Self::Set(a), Self::Set(b)) | (Self::Seq(a), Self::Seq(b)) => {
                Self::slice_tla_eq_with_defer(a, b, false, span)
            }
            (Self::Seq(a), Self::Func(b)) | (Self::Func(b), Self::Seq(a)) => {
                Ok(a.is_empty() && b.is_empty())
            }
            (Self::Record(a), Self::Record(b)) => {
                Self::keyed_slice_tla_eq_with_defer(a, b, false, span)
            }
            (Self::AtomFunc(a), Self::AtomFunc(b)) => {
                Self::keyed_slice_tla_eq_with_defer(a, b, false, span)
            }
            (Self::Func(a), Self::Func(b)) => Self::func_entries_tla_eq(a, b, span),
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

    fn func_entries_tla_eq(a: &[(Self, Self)], b: &[(Self, Self)], span: Span) -> EvalResult<bool> {
        if a.len() != b.len() {
            return Ok(false);
        }
        let mut deferred_pairs: Vec<(&Self, &Self, &Self, &Self)> = Vec::new();
        let mut deferred_vals: Vec<(&Self, &Self)> = Vec::new();
        for ((ka, va), (kb, vb)) in
            Self::func_entries_atom_first(a).zip(Self::func_entries_atom_first(b))
        {
            if (ka.has_unenum_lazy(span) || kb.has_unenum_lazy(span))
                && Self::compatible_shapes_for_defer(ka, kb, span)
            {
                deferred_pairs.push((ka, kb, va, vb));
                continue;
            }
            if !ka.tla_eq(kb, span)? {
                return Ok(false);
            }
            if (va.has_unenum_lazy(span) || vb.has_unenum_lazy(span))
                && Self::compatible_shapes_for_defer(va, vb, span)
            {
                deferred_vals.push((va, vb));
                continue;
            }
            if !va.tla_eq(vb, span)? {
                return Ok(false);
            }
        }
        for (va, vb) in deferred_vals {
            if !va.tla_eq(vb, span)? {
                return Ok(false);
            }
        }
        for (ka, kb, va, vb) in deferred_pairs {
            if !ka.tla_eq(kb, span)? || !va.tla_eq(vb, span)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn cross_sets_eq(
        &self,
        other: &Self,
        pa: &[Self],
        pb: &[Self],
        use_expr_eq: bool,
        span: Span,
    ) -> EvalResult<bool> {
        let empty_a = Self::set_is_empty_stream(self, span)?;
        let empty_b = Self::set_is_empty_stream(other, span)?;
        if empty_a || empty_b {
            if use_expr_eq {
                for a in pa {
                    a.check_set_preds_in_val(span)?;
                }
                for b in pb {
                    b.check_set_preds_in_val(span)?;
                }
            }
            return Ok(empty_a == empty_b);
        }
        if pa.len() != pb.len() {
            if use_expr_eq {
                for a in pa {
                    a.check_set_preds_in_val(span)?;
                }
                for b in pb {
                    b.check_set_preds_in_val(span)?;
                }
            }
            return Ok(false);
        }
        for (i, (a, b)) in pa.iter().zip(pb.iter()).enumerate() {
            let eq = if use_expr_eq {
                a.tla_expr_eq(b, span)?
            } else {
                a.tla_eq(b, span)?
            };
            if !eq {
                if use_expr_eq {
                    for (aj, bj) in pa[i + 1..].iter().zip(&pb[i + 1..]) {
                        if !aj.pair_needs_defer(bj, span) {
                            aj.check_set_preds_in_val(span)?;
                            bj.check_set_preds_in_val(span)?;
                        }
                    }
                }
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn record_sets_eq(
        &self,
        other: &Self,
        fa: &[(StrId, Self)],
        fb: &[(StrId, Self)],
        use_expr_eq: bool,
        span: Span,
    ) -> EvalResult<bool> {
        fn norm_fields(fields: &[(StrId, Value)]) -> Vec<(StrId, &Value)> {
            let mut out: Vec<(StrId, &Value)> = Vec::with_capacity(fields.len());
            for (k, v) in fields {
                if !out.iter().any(|(ek, _)| ek == k) {
                    out.push((*k, v));
                }
            }
            out.sort_unstable_by_key(|(k, _)| *k);
            out
        }
        let empty_a = Self::set_is_empty_stream(self, span)?;
        let empty_b = Self::set_is_empty_stream(other, span)?;
        if empty_a || empty_b {
            if use_expr_eq {
                for (_, va) in fa {
                    va.check_set_preds_in_val(span)?;
                }
                for (_, vb) in fb {
                    vb.check_set_preds_in_val(span)?;
                }
            }
            return Ok(empty_a == empty_b);
        }
        let na = norm_fields(fa);
        let nb = norm_fields(fb);
        if na.len() != nb.len() {
            if use_expr_eq {
                for (_, va) in &na {
                    va.check_set_preds_in_val(span)?;
                }
                for (_, vb) in &nb {
                    vb.check_set_preds_in_val(span)?;
                }
            }
            return Ok(false);
        }
        for (i, ((ka, va), (kb, vb))) in na.iter().zip(nb.iter()).enumerate() {
            if ka != kb {
                if use_expr_eq {
                    for (_, v) in &na[i..] {
                        v.check_set_preds_in_val(span)?;
                    }
                    for (_, v) in &nb[i..] {
                        v.check_set_preds_in_val(span)?;
                    }
                }
                return Ok(false);
            }
            let eq = if use_expr_eq {
                va.tla_expr_eq(vb, span)?
            } else {
                va.tla_eq(vb, span)?
            };
            if !eq {
                if use_expr_eq {
                    for (offset, ((kaj, vaj), (kbj, vbj))) in
                        na[i + 1..].iter().zip(&nb[i + 1..]).enumerate()
                    {
                        if kaj != kbj {
                            for (_, v) in &na[i + 1 + offset..] {
                                v.check_set_preds_in_val(span)?;
                            }
                            for (_, v) in &nb[i + 1 + offset..] {
                                v.check_set_preds_in_val(span)?;
                            }
                            break;
                        }
                        if !vaj.pair_needs_defer(vbj, span) {
                            vaj.check_set_preds_in_val(span)?;
                            vbj.check_set_preds_in_val(span)?;
                        }
                    }
                }
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn tla_eq_lazy(&self, other: &Self, span: Span) -> EvalResult<bool> {
        if let (Self::LazySet(a), Self::LazySet(b)) = (self, other)
            && let (LazySet::Builtin(x), LazySet::Builtin(y)) = (a.as_ref(), b.as_ref())
        {
            return match (x, y) {
                (BuiltinSet::Any, _) | (_, BuiltinSet::Any) => Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to compare ANY with another value".to_owned(),
                    },
                    span,
                )),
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
                (LazySet::Cross(pa), LazySet::Cross(pb))
                    if self.is_finite_or_empty_cross() && other.is_finite_or_empty_cross() =>
                {
                    return self.cross_sets_eq(other, pa, pb, false, span);
                }
                (LazySet::RecordSet(fa), LazySet::RecordSet(fb))
                    if self.is_finite_or_empty_cross() && other.is_finite_or_empty_cross() =>
                {
                    return self.record_sets_eq(other, fa, fb, false, span);
                }
                (
                    LazySet::SetPred { base: ba, pred: pa },
                    LazySet::SetPred { base: bb, pred: pb },
                ) if !ba.is_finite()
                    || !bb.is_finite()
                    || ba.exceeds_enum_limit(span).unwrap_or(true)
                    || bb.exceeds_enum_limit(span).unwrap_or(true) =>
                {
                    let struct_eq = pa.identity_tag() == pb.identity_tag()
                        || matches!(
                            (pa.to_wire_repr(), pb.to_wire_repr()),
                            (Some(ra), Some(rb)) if set_pred_wire_repr_eq(&ra, &rb)
                        );
                    if struct_eq && ba.tla_eq(bb, span)? {
                        return Ok(true);
                    }
                }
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

    /// Collects all model-value [`AtomId`]s reachable inside `self`.
    pub fn collect_atoms(&self, out: &mut Vec<AtomId>) {
        match self {
            Self::Bool(_)
            | Self::Int(_)
            | Self::Real(_, _)
            | Self::Infinity(_)
            | Self::Str(_)
            | Self::IntRange(_, _) => {}
            Self::Atom(aid) => out.push(*aid),
            Self::AtomSet(mask) => {
                let mut m = *mask;
                while m != 0 {
                    let b = m.trailing_zeros();
                    m &= m - 1;
                    if let Ok(bit) = u16::try_from(b) {
                        out.push(AtomId(bit));
                    }
                }
            }
            Self::Set(items) | Self::Seq(items) => {
                for it in items.iter() {
                    it.collect_atoms(out);
                }
            }
            Self::Record(fields) => {
                for (_, v) in fields.iter() {
                    v.collect_atoms(out);
                }
            }
            Self::AtomFunc(entries) => {
                for (aid, v) in entries.iter() {
                    out.push(*aid);
                    v.collect_atoms(out);
                }
            }
            Self::Func(entries) => {
                for (k, v) in entries.iter() {
                    k.collect_atoms(out);
                    v.collect_atoms(out);
                }
            }
            Self::LazySet(ls) => Self::collect_atoms_lazy_set(ls, out),
            Self::LazyFunc(lf) => {
                lf.eval.domain().collect_atoms(out);
                lf.eval.collect_atoms(out);
                for (k, v) in lf.overrides.iter() {
                    k.collect_atoms(out);
                    v.collect_atoms(out);
                }
            }
        }
    }

    fn collect_atoms_lazy_set(ls: &LazySet, out: &mut Vec<AtomId>) {
        match ls {
            LazySet::Builtin(_) => {}
            LazySet::FuncSet { domain, codomain } => {
                domain.collect_atoms(out);
                codomain.collect_atoms(out);
            }
            LazySet::RecordSet(fields) => {
                for (_, v) in fields.iter() {
                    v.collect_atoms(out);
                }
            }
            LazySet::Subset(s) | LazySet::Seq(s) => s.collect_atoms(out),
            LazySet::Union(parts)
            | LazySet::Intersect(parts)
            | LazySet::Cross(parts)
            | LazySet::Unnorm { items: parts, .. } => {
                for p in parts.iter() {
                    p.collect_atoms(out);
                }
            }
            LazySet::Diff(l, r) => {
                l.collect_atoms(out);
                r.collect_atoms(out);
            }
            LazySet::SetPred { base, pred } => {
                base.collect_atoms(out);
                pred.collect_atoms(out);
            }
        }
    }

    pub(crate) fn has_any_set_pred(&self) -> bool {
        if !self.has_lazy_set() {
            return false;
        }
        match self {
            Self::LazySet(ls) => match ls.as_ref() {
                LazySet::SetPred { .. } => true,
                LazySet::Union(parts)
                | LazySet::Intersect(parts)
                | LazySet::Cross(parts)
                | LazySet::Unnorm { items: parts, .. } => parts.iter().any(Self::has_any_set_pred),
                LazySet::RecordSet(fields) => fields.iter().any(|(_, s)| s.has_any_set_pred()),
                LazySet::Diff(l, r) => l.has_any_set_pred() || r.has_any_set_pred(),
                LazySet::Subset(b) | LazySet::Seq(b) => b.has_any_set_pred(),
                LazySet::FuncSet { domain, codomain } => {
                    domain.has_any_set_pred() || codomain.has_any_set_pred()
                }
                LazySet::Builtin(_) => false,
            },
            Self::LazyFunc(lf) => {
                lf.eval.domain().has_any_set_pred()
                    || lf
                        .overrides
                        .iter()
                        .any(|(k, v)| k.has_any_set_pred() || v.has_any_set_pred())
            }
            Self::Set(items) | Self::Seq(items) => items.iter().any(Self::has_any_set_pred),
            Self::Record(fields) => fields.iter().any(|(_, v)| v.has_any_set_pred()),
            Self::AtomFunc(entries) => entries.iter().any(|(_, v)| v.has_any_set_pred()),
            Self::Func(entries) => entries
                .iter()
                .any(|(k, v)| k.has_any_set_pred() || v.has_any_set_pred()),
            _ => false,
        }
    }

    fn is_nonempty_for_funcset_empty_check(&self) -> bool {
        if self.is_known_nonempty_fast() {
            return true;
        }
        !self.has_any_set_pred()
            && !self.exceeds_enum_limit(Span::default()).unwrap_or(true)
            && !self.is_empty_set()
    }

    /// Returns `true` if this value is the empty set `{}`.
    #[must_use]
    pub fn is_empty_set(&self) -> bool {
        match self {
            Self::AtomSet(0) => true,
            Self::IntRange(lo, hi) => hi < lo,
            Self::Set(items) => items.is_empty(),
            Self::LazySet(l) => match l.as_ref() {
                LazySet::FuncSet { domain, codomain } => {
                    domain.is_finite()
                        && codomain.is_empty_set()
                        && domain.is_nonempty_for_funcset_empty_check()
                }
                LazySet::Subset(_)
                | LazySet::Builtin(_)
                | LazySet::Seq(_)
                | LazySet::SetPred { .. } => false,
                LazySet::RecordSet(fields) => {
                    for (_, s) in fields.iter() {
                        if s.is_empty_set() {
                            return true;
                        }
                        if !s.is_finite() {
                            return false;
                        }
                    }
                    false
                }
                LazySet::Cross(parts) => {
                    for p in parts.iter() {
                        if p.is_empty_set() {
                            return true;
                        }
                        if !p.is_finite() {
                            return false;
                        }
                    }
                    false
                }
                LazySet::Union(parts) => parts.iter().all(Self::is_empty_set),
                LazySet::Unnorm { items, .. } => items.is_empty(),
                LazySet::Intersect(parts) => {
                    parts.iter().any(Self::is_empty_set)
                        || (l.is_finite() && self.enumerate().is_ok_and(|items| items.is_empty()))
                }
                LazySet::Diff(lhs, rhs) => {
                    lhs.is_empty_set()
                        || (l.is_finite()
                            && (Self::is_known_empty_diff_fast(lhs, rhs)
                                || self.enumerate().is_ok_and(|items| items.is_empty())))
                }
            },
            _ => false,
        }
    }

    fn is_known_empty_diff(lhs: &Self, rhs: &Self, span: Span, expr_eq: bool) -> EvalResult<bool> {
        if lhs.is_empty_set() {
            return Ok(true);
        }
        if !matches!(
            lhs,
            Self::LazySet(ll) if matches!(ll.as_ref(), LazySet::Subset(_) | LazySet::FuncSet { .. })
        ) || !lhs.is_finite()
        {
            return Ok(false);
        }
        if expr_eq {
            lhs.is_subset_of_expr(rhs, span)
        } else {
            lhs.is_subset_of(rhs, span)
        }
    }

    fn is_known_empty_diff_fast(lhs: &Self, rhs: &Self) -> bool {
        if !matches!(
            lhs,
            Self::LazySet(ll) if matches!(ll.as_ref(), LazySet::Subset(_) | LazySet::FuncSet { .. })
        ) || !lhs.is_finite()
        {
            return false;
        }
        let rhs_fast = matches!(
            rhs,
            Self::LazySet(rl)
                if matches!(
                    rl.as_ref(),
                    LazySet::Subset(_) | LazySet::FuncSet { .. } | LazySet::Builtin(BuiltinSet::Any)
                )
        );
        if rhs_fast || !lhs.exceeds_enum_limit(Span::default()).unwrap_or(true) {
            Self::is_known_empty_diff(lhs, rhs, Span::default(), true).unwrap_or(false)
        } else {
            false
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
                LazySet::SetPred { base, .. } => {
                    if base.is_finite_set(span)? {
                        return Ok(true);
                    }
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Attempted to check if infinite set filter is finite"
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
                *item = item.canonicalize_finite_lazy_sets_preserving_unenum_funcs(span)?;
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
        Self::dedup_seq_matching_str(&mut items);
        Ok(Self::finish_sorted_unique_set(items))
    }

    /// Constructs a set from literal `{e1, e2, ...}` elements, deferring normalization
    /// errors (`Str`-after-`Seq` or incomparable pairs) into `LazySet::Unnorm` to match
    /// TLC's lazy `SetEnumValue` semantics for `\in`, `\subseteq`, `\cap`, etc.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] only on non-`TypeError` failures (e.g. infinite sets or eval failure).
    pub fn make_set_enum(items: Vec<Self>, span: Span) -> EvalResult<Self> {
        if items.is_empty() {
            return Ok(Self::AtomSet(0));
        }
        if items.len() == 1 {
            if matches!(&items[0], Self::LazySet(l) if matches!(l.as_ref(), LazySet::Unnorm { .. }))
            {
                return Ok(Self::Set(Arc::from(items)));
            }
            if matches!(&items[0], Self::Str(_) | Self::Seq(_)) {
                return Ok(Self::LazySet(Arc::new(LazySet::unnorm(items))));
            }
            return Self::make_set(items, span);
        }
        let mut seen_seq = false;
        let mut any_str_or_seq = false;
        for item in &items {
            match item {
                Self::Seq(_) => {
                    seen_seq = true;
                    any_str_or_seq = true;
                }
                Self::Str(_) => {
                    any_str_or_seq = true;
                    if seen_seq {
                        return Ok(Self::LazySet(Arc::new(LazySet::unnorm(items))));
                    }
                }
                _ => {}
            }
        }
        if Self::is_uniform_flat_scalar_slice(&items) && !any_str_or_seq {
            return Self::make_set(items, span);
        }
        if any_str_or_seq {
            return Ok(Self::LazySet(Arc::new(LazySet::unnorm(items))));
        }
        match Self::make_set(items.clone(), span) {
            Ok(Self::Set(sorted)) => match Self::ensure_sorted_slice_expr_comparable(&sorted, span)
            {
                Ok(()) => Ok(Self::Set(sorted)),
                Err(err) if matches!(err.kind, EvalErrorKind::TypeError { .. }) => {
                    Ok(Self::LazySet(Arc::new(LazySet::unnorm(items))))
                }
                Err(err) => Err(err),
            },
            Ok(other) => Ok(other),
            Err(err) if matches!(err.kind, EvalErrorKind::TypeError { .. }) => {
                Ok(Self::LazySet(Arc::new(LazySet::unnorm(items))))
            }
            Err(err) => Err(err),
        }
    }

    fn normalize_unnorm_slice(items: &[Self], span: Span) -> EvalResult<Vec<Self>> {
        let mut seen_seq = false;
        for item in items {
            match item {
                Self::Seq(_) => seen_seq = true,
                Self::Str(_) if seen_seq => {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Attempted to compare string with non-string.".to_owned(),
                        },
                        span,
                    ));
                }
                _ => {}
            }
        }
        let canon = Self::make_set(items.to_vec(), span)?;
        if let Self::Set(ref sorted) = canon {
            Self::ensure_sorted_slice_expr_comparable(sorted, span)?;
        }
        canon.enumerate_at(span)
    }

    /// Normalizes a `LazySet::Unnorm` value if needed, raising `TypeError` if it contains
    /// incomparable elements or `Str`-after-`Seq`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if the set cannot be normalized.
    pub fn ensure_set_normalized(&self, span: Span) -> EvalResult<()> {
        if let Self::LazySet(l) = self
            && let LazySet::Unnorm { items, normalized } = l.as_ref()
        {
            let _ = Self::normalize_unnorm_slice(items, span)?;
            normalized.mark_normalized();
        }
        Ok(())
    }

    fn ensure_union_rhs_unnorm_normalized(&self, span: Span) -> EvalResult<()> {
        if let Self::LazySet(l) = self {
            match l.as_ref() {
                LazySet::Unnorm { items, normalized } => {
                    if !items.iter().all(|it| matches!(it, Self::Seq(_))) {
                        let _ = Self::normalize_unnorm_slice(items, span)?;
                        normalized.mark_normalized();
                    }
                }
                LazySet::Union(parts) => {
                    for part in parts.iter() {
                        part.ensure_union_rhs_unnorm_normalized(span)?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn dedup_seq_matching_str(items: &mut Vec<Self>) {
        if !Self::slice_has_str_and_seq(items) {
            return;
        }
        let str_end = items
            .iter()
            .rposition(|it| matches!(it, Self::Str(_)))
            .map_or(0, |i| i + 1);
        let str_start = items
            .iter()
            .position(|it| matches!(it, Self::Str(_)))
            .unwrap_or(str_end);
        let str_slice: Vec<Self> = items[str_start..str_end].to_vec();
        items.retain(|it| {
            if matches!(it, Self::Seq(_))
                && let Some(str_equiv) = it.seq_as_utf16_str()
                && str_slice.binary_search(&str_equiv).is_ok()
            {
                return false;
            }
            true
        });
    }

    pub(crate) fn make_set_unchecked(mut items: Vec<Self>) -> Self {
        if items.is_empty() {
            return Self::AtomSet(0);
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
            return Self::AtomSet(atom_mask);
        }
        items.sort();
        items.dedup();
        Self::finish_sorted_unique_set(items)
    }

    fn contiguous_int_range(items: &[Self]) -> Option<(i64, i64)> {
        if items.len() >= 2
            && let (Some(Self::Int(first)), Some(Self::Int(last))) = (items.first(), items.last())
            && items.iter().all(|v| matches!(v, Self::Int(_)))
            && let Some(span_len) = last.checked_sub(*first).and_then(|d| d.checked_add(1))
            && usize::try_from(span_len).ok() == Some(items.len())
        {
            return Some((*first, *last));
        }
        None
    }

    fn cmp_int_range_vs_slice(lo: i64, hi: i64, items: &[Self]) -> Ordering {
        let mut range = lo..=hi;
        let mut slice = items.iter();
        loop {
            match (range.next(), slice.next()) {
                (Some(a), Some(b)) => {
                    let ord = Self::Int(a).cmp(b);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                (None, None) => return Ordering::Equal,
                (None, Some(_)) => return Ordering::Less,
                (Some(_), None) => return Ordering::Greater,
            }
        }
    }

    fn finish_sorted_unique_set(items: Vec<Self>) -> Self {
        Self::Set(Arc::from(items))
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
            return Ok(Self::empty_func());
        }
        for (k, _) in &mut pairs {
            if k.has_lazy_set() {
                *k = k.canonicalize_finite_lazy_sets_preserving_unenum_funcs(span)?;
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

    /// Constructs a finite function from a `[x \in S |-> e]` (`FcnLambdaValue`) comprehension,
    /// retaining `LazyFunc(LambdaFuncEval)` when keys include `Seq` so `EXCEPT` replacing `Seq`
    /// with equivalent `Str` preserves TLC `FcnLambdaValue` semantics while state materialization
    /// / `TLCEval` / `@@` convert it to `FcnRcdValue` (`Value::Func`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if key canonicalization fails.
    pub fn make_lambda_func(
        domain: Self,
        pairs: Vec<(Self, Self)>,
        span: Span,
    ) -> EvalResult<Self> {
        if !pairs.iter().any(|(k, _)| matches!(k, Self::Seq(_))) {
            return Self::make_func(pairs, span);
        }
        let materialized = Self::make_func(pairs, span)?;
        match materialized {
            Self::Func(entries) => Ok(Self::LazyFunc(Arc::new(LazyFunc {
                eval: Arc::new(LambdaFuncEval::new(domain, entries)),
                overrides: Arc::new(Vec::new()),
                cache: Arc::new(MutexLazyCache::default()),
            }))),
            other => Ok(other),
        }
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

    /// Constructs `{x \in S : P(x)}` lazily.
    #[must_use]
    pub fn make_set_pred(base: Self, pred: Arc<dyn SetPredEval>) -> Self {
        Self::LazySet(Arc::new(LazySet::SetPred { base, pred }))
    }

    /// Returns `true` if `self` is infinite or exceeds the fixed finite lazy-set OOM guard
    /// (`1_000_000`), while returning `Ok(false)` for empty sets / empty crosses.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a set.
    #[allow(clippy::too_many_lines)]
    pub fn exceeds_enum_limit(&self, span: Span) -> EvalResult<bool> {
        self.ensure_is_set(span)?;
        if self.is_empty_set() || matches!(self, Self::LazySet(l) if l.is_empty_cross()) {
            return Ok(false);
        }
        if !self.is_finite_or_empty_cross()
            && !matches!(
                self,
                Self::LazySet(l)
                    if matches!(l.as_ref(), LazySet::Subset(b) if b.allows_empty_cross_enum(span))
                        || matches!(
                            l.as_ref(),
                            LazySet::FuncSet { domain, codomain }
                                if domain.is_finite_or_empty_cross()
                                    && codomain.is_finite_or_empty_cross()
                        )
            )
        {
            return Ok(true);
        }
        let max_card = MAX_LAZY_ENUM_GUARD;
        match self {
            Self::IntRange(lo, hi) => Ok((i128::from(*hi) - i128::from(*lo) + 1)
                > i128::try_from(max_card).unwrap_or(i128::MAX)),
            Self::LazySet(l) => match l.as_ref() {
                LazySet::Subset(base) => Self::subset_base_exceeds_enum_limit(base, span),
                LazySet::FuncSet { domain, codomain } => {
                    Self::funcset_exceeds_enum_limit(domain, codomain, span)
                }
                LazySet::RecordSet(fields) => {
                    for (_, fset) in fields.iter() {
                        if fset.is_empty_set_or_empty_cross() {
                            return Ok(false);
                        }
                        if !fset.is_finite_or_empty_cross() {
                            return Ok(true);
                        }
                        if !fset.exceeds_enum_limit(span)?
                            && fset.exact_cardinality_u128(span)? == 0
                        {
                            return Ok(false);
                        }
                    }
                    let max_card_usize = usize::try_from(max_card).unwrap_or(usize::MAX);
                    let mut acc = 1u128;
                    for (_, fset) in fields.iter() {
                        if fset.definitely_exceeds_limit(max_card_usize)
                            || fset.exceeds_enum_limit(span)?
                        {
                            return Ok(true);
                        }
                        let fc = fset.exact_cardinality_u128(span)?;
                        let Some(next) = acc.checked_mul(fc) else {
                            return Ok(true);
                        };
                        if next > max_card {
                            return Ok(true);
                        }
                        acc = next;
                    }
                    Ok(false)
                }
                LazySet::Cross(parts) => {
                    for p in parts.iter() {
                        if p.is_empty_set_or_empty_cross() {
                            return Ok(false);
                        }
                        if !p.is_finite_or_empty_cross() {
                            return Ok(true);
                        }
                        if !p.exceeds_enum_limit(span)? && p.exact_cardinality_u128(span)? == 0 {
                            return Ok(false);
                        }
                    }
                    let max_card_usize = usize::try_from(max_card).unwrap_or(usize::MAX);
                    let mut acc = 1u128;
                    for p in parts.iter() {
                        if p.definitely_exceeds_limit(max_card_usize)
                            || p.exceeds_enum_limit(span)?
                        {
                            return Ok(true);
                        }
                        let pc = p.exact_cardinality_u128(span)?;
                        let Some(next) = acc.checked_mul(pc) else {
                            return Ok(true);
                        };
                        if next > max_card {
                            return Ok(true);
                        }
                        acc = next;
                    }
                    Ok(false)
                }
                LazySet::Union(parts) => {
                    for p in parts.iter() {
                        if p.exceeds_enum_limit(span)? {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                }
                LazySet::Intersect(parts) => {
                    if parts.iter().any(Self::is_empty_set_or_empty_cross) {
                        return Ok(false);
                    }
                    for p in parts.iter() {
                        if p.is_finite() && !p.exceeds_enum_limit(span)? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                }
                LazySet::Diff(lhs, rhs) => {
                    if lhs.is_empty_set_or_empty_cross() || Self::is_known_empty_diff_fast(lhs, rhs)
                    {
                        Ok(false)
                    } else {
                        lhs.exceeds_enum_limit(span)
                    }
                }
                LazySet::SetPred { base, .. } => base.exceeds_enum_limit(span),
                LazySet::Unnorm { items, .. } => {
                    Ok(items.len() > usize::try_from(max_card).unwrap_or(usize::MAX))
                }
                LazySet::Builtin(_) | LazySet::Seq(_) => Ok(true),
            },
            _ => Ok(false),
        }
    }

    #[inline]
    #[must_use]
    pub fn set_materialized_len(&self) -> usize {
        match self {
            Self::AtomSet(m) => m.count_ones() as usize,
            Self::Set(items) => items.len(),
            Self::IntRange(lo, hi) if hi >= lo => {
                usize::try_from(i128::from(*hi) - i128::from(*lo) + 1).unwrap_or(usize::MAX)
            }
            _ => 0,
        }
    }

    /// Constructs `S \cup T`, evaluating eagerly when both are finite non-lazy sets.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not sets or exceed `-maxSetSize`.
    pub fn union(&self, other: &Self, span: Span) -> EvalResult<Self> {
        self.ensure_is_set(span)?;
        other.ensure_is_set(span)?;
        if matches!(self, Self::LazySet(_)) || matches!(other, Self::LazySet(_)) {
            if self.is_empty_set() {
                return Ok(other.clone());
            }
            if other.is_empty_set() {
                return Ok(self.clone());
            }
            return Ok(Self::LazySet(Arc::new(LazySet::Union(Arc::from([
                self.clone(),
                other.clone(),
            ])))));
        }
        if let (Self::AtomSet(a), Self::AtomSet(b)) = (self, other) {
            let mask = a | b;
            check_max_set_size_tlc(mask.count_ones() as usize, span)?;
            Ok(Self::AtomSet(mask))
        } else {
            check_max_set_size_tlc(self.set_materialized_len(), span)?;
            check_max_set_size_tlc(other.set_materialized_len(), span)?;
            let mut items = self.enumerate_at(span)?;
            items.extend(other.enumerate_at(span)?);
            let res = Self::make_set(items, span)?;
            check_max_set_size_tlc(res.set_materialized_len(), span)?;
            Ok(res)
        }
    }

    /// Expression-level `S \cup T` enforcing TLC asymmetric comparability and literal-order
    /// `(Str, Seq)` semantics.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not sets, exceed `-maxSetSize`, or fail TLC's
    /// asymmetric `existing = new` comparability check.
    pub fn union_expr(&self, other: &Self, span: Span) -> EvalResult<Self> {
        self.ensure_is_set(span)?;
        other.ensure_is_set(span)?;
        let self_lazy =
            matches!(self, Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. }));
        let other_lazy =
            matches!(other, Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. }));
        let has_top_str = |v: &Self| match v {
            Self::LazySet(l) => matches!(
                l.as_ref(),
                LazySet::Unnorm { items, .. } if items.iter().any(|it| matches!(it, Self::Str(_)))
            ),
            Self::Set(items) => items.iter().any(|it| matches!(it, Self::Str(_))),
            _ => false,
        };
        let has_top_seq = |v: &Self| match v {
            Self::LazySet(l) => matches!(
                l.as_ref(),
                LazySet::Unnorm { items, .. } if items.iter().any(|it| matches!(it, Self::Seq(_)))
            ),
            Self::Set(items) => items.iter().any(|it| matches!(it, Self::Seq(_))),
            _ => false,
        };
        let cross_str_seq = has_top_seq(self) && has_top_str(other);
        let both_str_unnorm = matches!(
            self,
            Self::LazySet(l) if matches!(l.as_ref(), LazySet::Unnorm { .. })
        ) && matches!(
            other,
            Self::LazySet(l) if matches!(l.as_ref(), LazySet::Unnorm { .. })
        ) && (has_top_str(self) || has_top_str(other))
            && !has_top_seq(other);
        if self_lazy
            || other_lazy
            || (!self.is_empty_set() && !other.is_empty_set() && (cross_str_seq || both_str_unnorm))
        {
            return Ok(Self::LazySet(Arc::new(LazySet::Union(Arc::from([
                self.clone(),
                other.clone(),
            ])))));
        }
        self.union_expr_eager(other, span)
    }

    fn union_expr_eager(&self, other: &Self, span: Span) -> EvalResult<Self> {
        self.ensure_is_set(span)?;
        other.ensure_is_set(span)?;
        let self_lazy =
            matches!(self, Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. }));
        let other_lazy =
            matches!(other, Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. }));
        if self_lazy || other_lazy {
            return Ok(Self::LazySet(Arc::new(LazySet::Union(Arc::from([
                self.clone(),
                other.clone(),
            ])))));
        }
        if let (Self::AtomSet(a), Self::AtomSet(b)) = (self, other) {
            let mask = a | b;
            check_max_set_size_tlc(mask.count_ones() as usize, span)?;
            return Ok(Self::AtomSet(mask));
        }
        if self.is_empty_set() {
            return Ok(other.clone());
        }
        if other.is_empty_set() {
            return Ok(self.clone());
        }
        if !self.has_lazy_set()
            && !other.has_lazy_set()
            && matches!(
                (self.first_flat_scalar_tag(), other.first_flat_scalar_tag()),
                (Some(ta), Some(tb)) if ta == tb && ta != 2
            )
        {
            return self.union(other, span);
        }
        let s_items = match self {
            Self::LazySet(l) => match l.as_ref() {
                LazySet::Unnorm { items, .. } => items.to_vec(),
                _ => unreachable!(),
            },
            _ => self.enumerate_at(span)?,
        };
        let t_items = match other {
            Self::LazySet(l) => match l.as_ref() {
                LazySet::Unnorm { items, .. } => items.to_vec(),
                _ => unreachable!(),
            },
            _ => other.enumerate_at(span)?,
        };
        check_max_set_size_tlc(s_items.len(), span)?;
        check_max_set_size_tlc(t_items.len(), span)?;
        let mut merged = s_items;
        for elem in t_items {
            let mut dup = false;
            for existing in &merged {
                if existing.tla_expr_eq(&elem, span)? {
                    dup = true;
                    break;
                }
            }
            if !dup {
                merged.push(elem);
                check_max_set_size_tlc(merged.len(), span)?;
            }
        }
        Self::make_set_enum(merged, span)
    }

    fn first_flat_scalar_tag(&self) -> Option<u8> {
        match self {
            Self::AtomSet(m) if *m != 0 => Some(0),
            Self::IntRange(lo, hi) if lo <= hi => Some(1),
            Self::Set(items) if Self::is_uniform_flat_scalar_slice(items) => match items.first() {
                Some(Self::Atom(_)) => Some(0),
                Some(Self::Int(_)) => Some(1),
                Some(Self::Str(_)) => Some(2),
                Some(Self::Bool(_)) => Some(3),
                _ => None,
            },
            _ => None,
        }
    }

    /// Evaluates `UNION parts` using TLC's expression-level comparability and union order.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if any element is not a set or raises a union comparability error.
    pub fn big_union(parts: Vec<Self>, span: Span) -> EvalResult<Self> {
        match parts.len() {
            0 => return Ok(Self::empty_set()),
            1 => {
                parts[0].ensure_is_set(span)?;
                return Ok(parts[0].clone());
            }
            2 => return parts[0].union_expr_eager(&parts[1], span),
            _ => {}
        }
        let mut any_lazy = false;
        let mut all_atom_sets = true;
        for p in &parts {
            p.ensure_is_set(span)?;
            if matches!(p, Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. }))
                || !p.is_finite()
            {
                any_lazy = true;
            }
            if !matches!(p, Self::AtomSet(_)) {
                all_atom_sets = false;
            }
        }
        if any_lazy {
            return Ok(Self::LazySet(Arc::new(LazySet::Union(Arc::from(parts)))));
        }
        if all_atom_sets {
            let mut mask = 0u64;
            for p in &parts {
                if let Self::AtomSet(m) = p {
                    mask |= *m;
                }
            }
            check_max_set_size_tlc(mask.count_ones() as usize, span)?;
            return Ok(Self::AtomSet(mask));
        }
        let mut acc = parts[0].clone();
        for p in &parts[1..] {
            acc = acc.union_expr(p, span)?;
        }
        Ok(acc)
    }

    /// Constructs `S \cap T`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not sets or result exceeds `-maxSetSize`.
    pub fn intersect(&self, other: &Self, span: Span) -> EvalResult<Self> {
        if self.is_empty_set() || other.is_empty_set() {
            return Ok(Self::empty_set());
        }
        if matches!(
            self,
            Self::LazySet(l) if matches!(l.as_ref(), LazySet::Builtin(BuiltinSet::Any))
        ) {
            other.ensure_is_set(span)?;
            return Ok(other.clone());
        }
        if matches!(
            other,
            Self::LazySet(l) if matches!(l.as_ref(), LazySet::Builtin(BuiltinSet::Any))
        ) {
            self.ensure_is_set(span)?;
            return Ok(self.clone());
        }
        match (self, other) {
            (Self::AtomSet(a), Self::AtomSet(b)) => {
                let mask = a & b;
                check_max_set_size_tlc(mask.count_ones() as usize, span)?;
                Ok(Self::AtomSet(mask))
            }
            (Self::IntRange(a0, a1), Self::IntRange(b0, b1)) => {
                let lo = (*a0).max(*b0);
                let hi = (*a1).min(*b1);
                if hi < lo {
                    return Ok(Self::AtomSet(0));
                }
                let len =
                    usize::try_from(i128::from(hi) - i128::from(lo) + 1).unwrap_or(usize::MAX);
                check_max_set_size_tlc(len, span)?;
                Ok(Self::Set(Arc::from(
                    (lo..=hi).map(Self::Int).collect::<Vec<_>>(),
                )))
            }
            _ if (matches!(self, Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. }))
                && matches!(other, Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. })))
                || (!self.is_finite() && !other.is_finite()) =>
            {
                self.ensure_is_set(span)?;
                other.ensure_is_set(span)?;
                Ok(Self::LazySet(Arc::new(LazySet::Intersect(Arc::from([
                    self.clone(),
                    other.clone(),
                ])))))
            }
            _ => {
                if matches!(self, Self::LazySet(l) if matches!(l.as_ref(), LazySet::Unnorm { .. }))
                {
                    self.ensure_set_normalized(span)?;
                }
                let self_non_unnorm_lazy = matches!(
                    self,
                    Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. })
                );
                let (finite_side, check_side) =
                    if self.is_finite() && (!self_non_unnorm_lazy || !other.is_finite()) {
                        (self, other)
                    } else {
                        (other, self)
                    };
                finite_side.ensure_is_set(span)?;
                if let Self::LazySet(l) = finite_side
                    && let LazySet::Diff(lhs, rhs) = l.as_ref()
                    && Self::is_known_empty_diff(lhs, rhs, span, false)?
                {
                    return Ok(Self::empty_set());
                }
                let mut checked_other = false;
                let mut out = Vec::new();
                finite_side.for_each_elem(span, |elem| {
                    if !checked_other {
                        check_side.ensure_is_set(span)?;
                        checked_other = true;
                    }
                    if check_side.contains(&elem, span)? {
                        out.push(elem);
                        check_max_set_size_tlc(out.len(), span)?;
                    }
                    Ok(true)
                })?;
                Self::make_set(out, span)
            }
        }
    }

    /// Expression-level `S \cap T` enforcing TLC element comparability.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not sets, exceed `-maxSetSize`, or contain
    /// incomparable elements.
    pub fn intersect_expr(&self, other: &Self, span: Span) -> EvalResult<Self> {
        if self.is_empty_set() || other.is_empty_set() {
            self.check_dropped_set_preds_after_canon(span)?;
            other.check_dropped_set_preds_after_canon(span)?;
            return Ok(Self::empty_set());
        }
        if matches!(
            self,
            Self::LazySet(l) if matches!(l.as_ref(), LazySet::Builtin(BuiltinSet::Any))
        ) {
            other.ensure_is_set(span)?;
            return Ok(other.clone());
        }
        if matches!(
            other,
            Self::LazySet(l) if matches!(l.as_ref(), LazySet::Builtin(BuiltinSet::Any))
        ) {
            self.ensure_is_set(span)?;
            return Ok(self.clone());
        }
        match (self, other) {
            (Self::AtomSet(a), Self::AtomSet(b)) => {
                let mask = a & b;
                check_max_set_size_tlc(mask.count_ones() as usize, span)?;
                Ok(Self::AtomSet(mask))
            }
            (Self::IntRange(a0, a1), Self::IntRange(b0, b1)) => {
                let lo = (*a0).max(*b0);
                let hi = (*a1).min(*b1);
                if hi < lo {
                    return Ok(Self::AtomSet(0));
                }
                let len =
                    usize::try_from(i128::from(hi) - i128::from(lo) + 1).unwrap_or(usize::MAX);
                check_max_set_size_tlc(len, span)?;
                Ok(Self::Set(Arc::from(
                    (lo..=hi).map(Self::Int).collect::<Vec<_>>(),
                )))
            }
            _ if (matches!(self, Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. }))
                && matches!(other, Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. })))
                || (!self.is_finite() && !other.is_finite()) =>
            {
                self.ensure_is_set(span)?;
                other.ensure_is_set(span)?;
                Ok(Self::LazySet(Arc::new(LazySet::Intersect(Arc::from([
                    self.clone(),
                    other.clone(),
                ])))))
            }
            _ => {
                if matches!(self, Self::LazySet(l) if matches!(l.as_ref(), LazySet::Unnorm { .. }))
                {
                    self.ensure_set_normalized(span)?;
                }
                let self_non_unnorm_lazy = matches!(
                    self,
                    Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. })
                );
                let (finite_side, check_side) =
                    if self.is_finite() && (!self_non_unnorm_lazy || !other.is_finite()) {
                        (self, other)
                    } else {
                        (other, self)
                    };
                finite_side.ensure_is_set(span)?;
                if let Self::LazySet(l) = finite_side
                    && let LazySet::Diff(lhs, rhs) = l.as_ref()
                    && Self::is_known_empty_diff(lhs, rhs, span, true)?
                {
                    finite_side.check_dropped_set_preds_after_canon(span)?;
                    check_side.check_dropped_set_preds_after_canon(span)?;
                    return Ok(Self::empty_set());
                }
                let mut checked_other = false;
                let mut out = Vec::new();
                finite_side.for_each_elem(span, |elem| {
                    if !checked_other {
                        check_side.ensure_is_set(span)?;
                        checked_other = true;
                    }
                    if check_side.contains_expr(&elem, span)? {
                        out.push(elem);
                        check_max_set_size_tlc(out.len(), span)?;
                    }
                    Ok(true)
                })?;
                let res = Self::make_set(out, span)?;
                if let Self::Set(ref out_items) = res {
                    Self::ensure_sorted_slice_expr_comparable(out_items, span)?;
                }
                Ok(res)
            }
        }
    }

    /// Constructs `S \ T`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not sets or result exceeds `-maxSetSize`.
    pub fn set_diff(&self, other: &Self, span: Span) -> EvalResult<Self> {
        self.ensure_is_set(span)?;
        if self.is_empty_set() {
            return Ok(Self::empty_set());
        }
        if matches!(
            other,
            Self::LazySet(l) if matches!(l.as_ref(), LazySet::Builtin(BuiltinSet::Any))
        ) {
            return Ok(Self::empty_set());
        }
        if !self.is_finite() {
            other.ensure_is_set(span)?;
            return Ok(Self::LazySet(Arc::new(LazySet::Diff(
                self.clone(),
                other.clone(),
            ))));
        }
        if matches!(self, Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. })) {
            return Ok(Self::LazySet(Arc::new(LazySet::Diff(
                self.clone(),
                other.clone(),
            ))));
        }
        other.ensure_is_set(span)?;
        if let (Self::AtomSet(a), Self::AtomSet(b)) = (self, other) {
            let mask = a & !b;
            check_max_set_size_tlc(mask.count_ones() as usize, span)?;
            Ok(Self::AtomSet(mask))
        } else {
            let mut out = Vec::new();
            for elem in self.enumerate_at(span)? {
                if !other.contains(&elem, span)? {
                    out.push(elem);
                    check_max_set_size_tlc(out.len(), span)?;
                }
            }
            Self::make_set(out, span)
        }
    }

    /// Expression-level `S \ T` enforcing TLC element comparability.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not sets, exceed `-maxSetSize`, or contain
    /// incomparable elements.
    pub fn set_diff_expr(&self, other: &Self, span: Span) -> EvalResult<Self> {
        self.ensure_is_set(span)?;
        if self.is_empty_set() {
            self.check_dropped_set_preds_after_canon(span)?;
            other.check_dropped_set_preds_after_canon(span)?;
            return Ok(Self::empty_set());
        }
        if matches!(
            other,
            Self::LazySet(l) if matches!(l.as_ref(), LazySet::Builtin(BuiltinSet::Any))
        ) {
            self.check_dropped_set_preds_after_canon(span)?;
            return Ok(Self::empty_set());
        }
        if !self.is_finite() {
            other.ensure_is_set(span)?;
            return Ok(Self::LazySet(Arc::new(LazySet::Diff(
                self.clone(),
                other.clone(),
            ))));
        }
        if matches!(self, Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. })) {
            return Ok(Self::LazySet(Arc::new(LazySet::Diff(
                self.clone(),
                other.clone(),
            ))));
        }
        other.ensure_is_set(span)?;
        if let (Self::AtomSet(a), Self::AtomSet(b)) = (self, other) {
            let mask = a & !b;
            check_max_set_size_tlc(mask.count_ones() as usize, span)?;
            Ok(Self::AtomSet(mask))
        } else {
            let mut out = Vec::new();
            for elem in self.enumerate_at(span)? {
                if !other.contains_expr(&elem, span)? {
                    out.push(elem);
                    check_max_set_size_tlc(out.len(), span)?;
                }
            }
            let res = Self::make_set(out, span)?;
            if let Self::Set(ref out_items) = res {
                Self::ensure_sorted_slice_expr_comparable(out_items, span)?;
            }
            Ok(res)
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
        if !base.allows_empty_cross_enum(span) {
            return Ok(false);
        }
        let max_card = MAX_LAZY_ENUM_GUARD;
        let n = if base.exceeds_enum_limit(span)? {
            let max_b = usize::try_from(max_card.ilog2()).unwrap_or(24).min(24);
            let Some(elems) = Self::try_collect_bounded_elems(base, max_b, span)? else {
                return Ok(true);
            };
            i64::try_from(elems.len()).unwrap_or(i64::MAX)
        } else {
            base.cardinality(span)?
        };
        if !(0..=24).contains(&n) {
            return Ok(n > 24);
        }
        Ok((1u128 << u32::try_from(n).unwrap_or(0)) > max_card)
    }

    fn funcset_cardinality(domain: &Self, codomain: &Self, span: Span) -> EvalResult<i64> {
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
        if !domain.is_finite_or_empty_cross() || !codomain.is_finite_or_empty_cross() {
            return Ok(false);
        }
        if domain.is_empty_set_or_empty_cross() || codomain.is_empty_set_or_empty_cross() {
            return Ok(false);
        }
        if Self::set_is_empty_stream(domain, span)? {
            return Ok(false);
        }
        let c: usize = if codomain.exceeds_enum_limit(span)? {
            let mut cod_head: Vec<Self> = Vec::with_capacity(2);
            Self::for_each_set_pred_base_elem(codomain, span, &mut |v| {
                cod_head.push(v);
                Ok(cod_head.len() < 2)
            })?;
            if cod_head.len() <= 1 {
                return Ok(false);
            }
            let max_card = MAX_LAZY_ENUM_GUARD;
            let max_d = Self::max_dom_for_cod_len(2, max_card);
            let d = if domain.exceeds_enum_limit(span)? {
                let Some(dom_elems) = Self::try_collect_bounded_elems(domain, max_d, span)? else {
                    return Ok(true);
                };
                dom_elems.len()
            } else {
                let d_raw = domain.cardinality(span)?;
                let Ok(du) = usize::try_from(d_raw) else {
                    return Ok(true);
                };
                if du > max_d {
                    return Ok(true);
                }
                du
            };
            if d == 0 {
                return Ok(false);
            }
            let max_c = Self::max_cod_for_dom_len(d, max_card);
            return Ok(Self::try_collect_bounded_elems(codomain, max_c, span)?.is_none());
        } else {
            let c_raw = codomain.cardinality(span)?;
            if c_raw <= 1 {
                return Ok(false);
            }
            usize::try_from(c_raw).unwrap_or(usize::MAX)
        };
        let max_card = MAX_LAZY_ENUM_GUARD;
        let max_d = Self::max_dom_for_cod_len(c, max_card);
        let d = if domain.exceeds_enum_limit(span)? {
            let Some(dom_elems) = Self::try_collect_bounded_elems(domain, max_d, span)? else {
                return Ok(true);
            };
            dom_elems.len()
        } else {
            let d_raw = domain.cardinality(span)?;
            let Ok(du) = usize::try_from(d_raw) else {
                return Ok(true);
            };
            if du > max_d {
                return Ok(true);
            }
            du
        };
        Ok(u128::try_from(c)
            .ok()
            .zip(u32::try_from(d).ok())
            .and_then(|(cb, de)| cb.checked_pow(de))
            .is_none_or(|n| n > max_card))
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
        if base_len <= 24 {
            let sub = Self::make_set(Self::enumerate_subset(base, span)?, span)?;
            return sub.tla_eq(&canon_other, span);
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
        self.canonicalize_finite_lazy_sets_inner(false, span)
    }

    fn canonicalize_finite_lazy_sets_preserving_unenum_funcs(
        &self,
        span: Span,
    ) -> EvalResult<Self> {
        self.canonicalize_finite_lazy_sets_inner(true, span)
    }

    #[allow(clippy::too_many_lines)]
    fn canonicalize_finite_lazy_sets_inner(
        &self,
        preserve_unenum_funcs: bool,
        span: Span,
    ) -> EvalResult<Self> {
        if !self.has_lazy_set() {
            return Ok(self.clone());
        }
        match self {
            Self::LazySet(l) => {
                if l.is_empty_cross() {
                    return self.to_canonical_with_span(span);
                }
                if self.exceeds_enum_limit(span)? {
                    return match l.as_ref() {
                        LazySet::Builtin(_) => Ok(self.clone()),
                        LazySet::Subset(base) => {
                            let canon_base = base
                                .canonicalize_finite_lazy_sets_inner(preserve_unenum_funcs, span)?;
                            Ok(Self::LazySet(Arc::new(LazySet::Subset(canon_base))))
                        }
                        LazySet::Seq(base) => {
                            let canon_base = base
                                .canonicalize_finite_lazy_sets_inner(preserve_unenum_funcs, span)?;
                            Ok(Self::LazySet(Arc::new(LazySet::Seq(canon_base))))
                        }
                        LazySet::FuncSet { domain, codomain } => {
                            let canon_dom = domain
                                .canonicalize_finite_lazy_sets_inner(preserve_unenum_funcs, span)?;
                            let canon_cod = codomain
                                .canonicalize_finite_lazy_sets_inner(preserve_unenum_funcs, span)?;
                            Ok(Self::LazySet(Arc::new(LazySet::FuncSet {
                                domain: canon_dom,
                                codomain: canon_cod,
                            })))
                        }
                        LazySet::RecordSet(fields) => {
                            let mut out = Vec::with_capacity(fields.len());
                            for (k, v) in fields.iter() {
                                out.push((
                                    *k,
                                    v.canonicalize_finite_lazy_sets_inner(
                                        preserve_unenum_funcs,
                                        span,
                                    )?,
                                ));
                            }
                            Ok(Self::LazySet(Arc::new(LazySet::RecordSet(Arc::from(out)))))
                        }
                        LazySet::Cross(parts) => {
                            let mut out = Vec::with_capacity(parts.len());
                            for p in parts.iter() {
                                out.push(p.canonicalize_finite_lazy_sets_inner(
                                    preserve_unenum_funcs,
                                    span,
                                )?);
                            }
                            Self::cross(out, span)
                        }
                        LazySet::Union(parts) => {
                            let mut out = Vec::with_capacity(parts.len());
                            for p in parts.iter() {
                                out.push(p.canonicalize_finite_lazy_sets_inner(
                                    preserve_unenum_funcs,
                                    span,
                                )?);
                            }
                            Ok(Self::LazySet(Arc::new(LazySet::Union(Arc::from(out)))))
                        }
                        LazySet::Intersect(parts) => {
                            let mut out = Vec::with_capacity(parts.len());
                            for p in parts.iter() {
                                out.push(p.canonicalize_finite_lazy_sets_inner(
                                    preserve_unenum_funcs,
                                    span,
                                )?);
                            }
                            Ok(Self::LazySet(Arc::new(LazySet::Intersect(Arc::from(out)))))
                        }
                        LazySet::Diff(lhs, rhs) => {
                            let cl = lhs
                                .canonicalize_finite_lazy_sets_inner(preserve_unenum_funcs, span)?;
                            let cr = rhs
                                .canonicalize_finite_lazy_sets_inner(preserve_unenum_funcs, span)?;
                            Ok(Self::LazySet(Arc::new(LazySet::Diff(cl, cr))))
                        }
                        LazySet::SetPred { base, pred } => {
                            let canon_base = base
                                .canonicalize_finite_lazy_sets_inner(preserve_unenum_funcs, span)?;
                            Ok(Self::LazySet(Arc::new(LazySet::SetPred {
                                base: canon_base,
                                pred: Arc::clone(pred),
                            })))
                        }
                        LazySet::Unnorm { items, .. } => {
                            let mut out = Vec::with_capacity(items.len());
                            for it in items.iter() {
                                out.push(it.canonicalize_finite_lazy_sets_inner(
                                    preserve_unenum_funcs,
                                    span,
                                )?);
                            }
                            Self::make_set(out, span)
                        }
                    };
                }
                if self.allows_empty_cross_enum(span) || l.is_empty_cross() {
                    self.to_canonical_with_span(span)
                } else {
                    Ok(self.clone())
                }
            }
            Self::LazyFunc(lf) => {
                let dom = lf.eval.domain();
                if dom.allows_empty_cross_enum(span) {
                    if !dom.exceeds_enum_limit(span)? {
                        self.to_canonical_func(span)
                    } else if let Some(canon) = self.lazy_func_as_canonical_for_cmp() {
                        Ok(canon)
                    } else {
                        let _ = preserve_unenum_funcs;
                        Ok(self.clone())
                    }
                } else {
                    let _ = preserve_unenum_funcs;
                    Ok(self.clone())
                }
            }
            Self::Set(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items.iter() {
                    out.push(it.canonicalize_finite_lazy_sets_inner(preserve_unenum_funcs, span)?);
                }
                Self::make_set(out, span)
            }
            Self::Seq(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items.iter() {
                    out.push(it.canonicalize_finite_lazy_sets_inner(preserve_unenum_funcs, span)?);
                }
                Ok(Self::Seq(Arc::from(out)))
            }
            Self::Record(fields) => {
                let mut out = Vec::with_capacity(fields.len());
                for (k, v) in fields.iter() {
                    out.push((
                        *k,
                        v.canonicalize_finite_lazy_sets_inner(preserve_unenum_funcs, span)?,
                    ));
                }
                Ok(Self::Record(Arc::from(out)))
            }
            Self::AtomFunc(entries) => {
                let mut out = Vec::with_capacity(entries.len());
                for (k, v) in entries.iter() {
                    out.push((
                        *k,
                        v.canonicalize_finite_lazy_sets_inner(preserve_unenum_funcs, span)?,
                    ));
                }
                Ok(Self::AtomFunc(Arc::from(out)))
            }
            Self::Func(entries) => {
                let mut out = Vec::with_capacity(entries.len());
                for (k, v) in entries.iter() {
                    out.push((
                        k.canonicalize_finite_lazy_sets_inner(preserve_unenum_funcs, span)?,
                        v.canonicalize_finite_lazy_sets_inner(preserve_unenum_funcs, span)?,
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

    #[allow(clippy::too_many_lines)]
    fn lazy_contains(lazy: &LazySet, elem: &Self, span: Span) -> EvalResult<bool> {
        match lazy {
            LazySet::Builtin(BuiltinSet::Nat) => match elem {
                Self::Int(n) => Ok(*n >= 0),
                Self::Atom(_) => Ok(false),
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
                Self::Atom(_) => Ok(false),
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
                Self::Atom(_) => Ok(false),
                _ => Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message:
                            "Attempted to check if a non-string value is an element of STRING."
                                .to_owned(),
                    },
                    span,
                )),
            },
            LazySet::Builtin(BuiltinSet::Real) => match elem {
                Self::Int(_) | Self::Real(_, _) => Ok(true),
                Self::Infinity(_) | Self::Atom(_) => Ok(false),
                _ => Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Attempted to check if a non-number value is an element of Real."
                            .to_owned(),
                    },
                    span,
                )),
            },
            LazySet::Builtin(BuiltinSet::Any) => Ok(true),
            LazySet::FuncSet { domain, codomain } => {
                Self::func_set_contains(domain, codomain, elem, span)
            }
            LazySet::RecordSet(fields) => Self::record_set_contains(fields, elem, span),
            LazySet::Subset(base) => elem.is_subset_of(base, span),
            LazySet::Seq(base) => match elem {
                Self::Func(entries) if entries.is_empty() => Ok(true),
                Self::Seq(items) => {
                    for x in items.iter() {
                        if !base.contains(x, span)? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                }
                Self::Str(sid) => {
                    if let Some(res) = with_active_intern(|intern| {
                        let units = intern.get_str_utf16(*sid);
                        for unit in units {
                            let ch = Self::Str(intern.intern_utf16_raw(&[unit]));
                            if !base.contains(&ch, span)? {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    }) {
                        res
                    } else {
                        Err(EvalError::new(
                            EvalErrorKind::TypeError {
                                message: "Attempted to check if non-sequence is in Seq(...)"
                                    .to_owned(),
                            },
                            span,
                        ))
                    }
                }
                Self::Atom(_) => Ok(false),
                _ => Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Attempted to check if non-sequence is in Seq(...)".to_owned(),
                    },
                    span,
                )),
            },
            LazySet::Union(parts) => {
                for p in parts.iter().filter(|p| {
                    !matches!(
                        p,
                        Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. })
                    )
                }) {
                    if p.contains(elem, span)? {
                        return Ok(true);
                    }
                }
                for p in parts.iter().filter(|p| {
                    matches!(
                        p,
                        Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. })
                    )
                }) {
                    if p.contains(elem, span)? {
                        return Ok(true);
                    }
                }
                Ok(false)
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
                Self::Func(entries) if entries.is_empty() => Ok(sets.is_empty()),
                Self::Seq(items) if items.len() == sets.len() => {
                    for (item, set) in items.iter().zip(sets.iter()) {
                        if !set.contains(item, span)? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                }
                Self::Str(sid) => {
                    if let Some(res) = with_active_intern(|intern| {
                        let units = intern.get_str_utf16(*sid);
                        if units.len() != sets.len() {
                            return Ok(false);
                        }
                        for (unit, set) in units.into_iter().zip(sets.iter()) {
                            let ch = Self::Str(intern.intern_utf16_raw(&[unit]));
                            if !set.contains(&ch, span)? {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    }) {
                        res
                    } else {
                        Err(EvalError::new(
                            EvalErrorKind::TypeError {
                                message: "Attempted to check if non-tuple is in Cartesian product"
                                    .to_owned(),
                            },
                            span,
                        ))
                    }
                }
                Self::Seq(_) | Self::AtomFunc(_) | Self::Func(_) | Self::Atom(_) => Ok(false),
                _ => Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Attempted to check if non-tuple is in Cartesian product"
                            .to_owned(),
                    },
                    span,
                )),
            },
            LazySet::SetPred { base, pred } => {
                if !base.contains(elem, span)? {
                    return Ok(false);
                }
                pred.pred_holds(elem, span)
            }
            LazySet::Unnorm { items, .. } => {
                for it in items.iter() {
                    if it.tla_eq(elem, span)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn func_set_contains_lazy_func(
        domain: &Self,
        codomain: &Self,
        elem: &Self,
        lf: &LazyFunc,
        span: Span,
        expr_eq: bool,
    ) -> EvalResult<bool> {
        let elem_dom = lf.eval.domain();
        if !domain.is_finite_or_empty_cross() || !elem_dom.allows_empty_cross_enum(span) {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate function with infinite domain".to_owned(),
                },
                span,
            ));
        }
        if !domain.exceeds_enum_limit(span)? && !elem_dom.exceeds_enum_limit(span)? {
            let canon = elem.to_canonical_func(span)?;
            return if expr_eq {
                Self::func_set_contains_expr(domain, codomain, &canon, span)
            } else {
                Self::func_set_contains(domain, codomain, &canon, span)
            };
        }
        let dom_eq = if expr_eq {
            domain.tla_expr_eq(elem_dom, span)?
        } else {
            domain.tla_eq(elem_dom, span)?
        };
        if !dom_eq {
            if expr_eq {
                elem.check_set_preds_in_val(span)?;
                Self::check_dropped_func_set_preds(domain, codomain, span)?;
            }
            return Ok(false);
        }
        codomain.ensure_is_set(span)?;
        if Self::set_is_empty_stream(domain, span)? {
            if expr_eq {
                Self::check_dropped_func_set_preds(domain, codomain, span)?;
            }
            return Ok(true);
        }
        if lf.overrides.is_empty() {
            let sample = Self::first_elem_stream(domain, span)?.expect("non-empty domain");
            if let Some(const_res) = lf.eval.try_eval_constant(&sample, span) {
                let const_val = const_res?;
                if expr_eq {
                    let ok = codomain.contains_expr(&const_val, span)?;
                    if !ok {
                        Self::check_dropped_func_set_preds(domain, codomain, span)?;
                    }
                    return Ok(ok);
                }
                return codomain.contains(&const_val, span);
            }
        } else {
            let mut unoverridden_sample: Option<Self> = None;
            Self::for_each_set_pred_base_elem(domain, span, &mut |k| {
                let mut overridden = false;
                for (ok, _) in lf.overrides.iter() {
                    let eq = if expr_eq {
                        ok.tla_expr_eq(&k, span)?
                    } else {
                        ok.tla_eq(&k, span)?
                    };
                    if eq {
                        overridden = true;
                        break;
                    }
                }
                if !overridden {
                    unoverridden_sample = Some(k);
                    return Ok(false);
                }
                Ok(true)
            })?;
            let probe_key = unoverridden_sample
                .clone()
                .unwrap_or_else(|| lf.overrides[0].0.clone());
            if let Some(const_res) = lf.eval.try_eval_constant(&probe_key, span) {
                let const_val = const_res?;
                for (idx, (_, ov)) in lf.overrides.iter().enumerate() {
                    let ok = if expr_eq {
                        codomain.contains_expr(ov, span)?
                    } else {
                        codomain.contains(ov, span)?
                    };
                    if !ok {
                        if expr_eq {
                            for (ok_rem, ov_rem) in &lf.overrides[idx + 1..] {
                                ok_rem.check_set_preds_in_val(span)?;
                                ov_rem.check_set_preds_in_val(span)?;
                            }
                            if unoverridden_sample.is_some() {
                                const_val.check_set_preds_in_val(span)?;
                            }
                            Self::check_dropped_func_set_preds(domain, codomain, span)?;
                        }
                        return Ok(false);
                    }
                }
                if unoverridden_sample.is_none() {
                    return Ok(true);
                }
                let ok = if expr_eq {
                    codomain.contains_expr(&const_val, span)?
                } else {
                    codomain.contains(&const_val, span)?
                };
                if !ok && expr_eq {
                    Self::check_dropped_func_set_preds(domain, codomain, span)?;
                }
                return Ok(ok);
            }
        }
        let mut all_in = true;
        let need_body_sweep = expr_eq && lf.eval.may_contain_set_pred(span);
        let mut seen_preds: HashSet<u128> = HashSet::new();
        domain.for_each_elem(span, |k| {
            let v = Self::apply_lazy_func_for_eq(lf, elem, &k, span)?;
            if !all_in {
                v.check_set_preds_in_val_dedup(span, &mut seen_preds)?;
                return Ok(true);
            }
            let ok = if expr_eq {
                codomain.contains_expr(&v, span)?
            } else {
                codomain.contains(&v, span)?
            };
            if !ok {
                all_in = false;
                if !need_body_sweep {
                    return Ok(false);
                }
            }
            Ok(true)
        })?;
        if !all_in && expr_eq {
            for (ok_k, ok_v) in lf.overrides.iter() {
                ok_k.check_set_preds_in_val(span)?;
                ok_v.check_set_preds_in_val(span)?;
            }
            Self::check_dropped_func_set_preds(domain, codomain, span)?;
        }
        Ok(all_in)
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn func_set_contains(
        domain: &Self,
        codomain: &Self,
        elem: &Self,
        span: Span,
    ) -> EvalResult<bool> {
        if let Self::LazyFunc(lf) = elem {
            return Self::func_set_contains_lazy_func(domain, codomain, elem, lf, span, false);
        }
        if !matches!(
            elem,
            Self::Seq(_) | Self::Record(_) | Self::AtomFunc(_) | Self::Func(_)
        ) {
            return if matches!(elem, Self::Atom(_)) {
                Ok(false)
            } else {
                Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Attempted to check if non-function is in function set".to_owned(),
                    },
                    span,
                ))
            };
        }
        if domain.is_finite() && domain.exceeds_enum_limit(span)? {
            let elem_dom = elem.domain(span)?;
            if !domain.tla_eq(&elem_dom, span)? {
                return Ok(false);
            }
            codomain.ensure_is_set(span)?;
            match elem {
                Self::Seq(items) => {
                    for v in items.iter() {
                        if !codomain.contains(v, span)? {
                            return Ok(false);
                        }
                    }
                }
                Self::Record(fields) => {
                    for (_, v) in fields.iter() {
                        if !codomain.contains(v, span)? {
                            return Ok(false);
                        }
                    }
                }
                Self::Func(entries) => {
                    for (_, v) in entries.iter() {
                        if !codomain.contains(v, span)? {
                            return Ok(false);
                        }
                    }
                }
                Self::AtomFunc(entries) => {
                    for (_, v) in entries.iter() {
                        if !codomain.contains(v, span)? {
                            return Ok(false);
                        }
                    }
                }
                _ => unreachable!(),
            }
            return Ok(true);
        }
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
            _ => unreachable!(),
        }
    }

    fn record_set_contains(
        fields_spec: &[(StrId, Self)],
        elem: &Self,
        span: Span,
    ) -> EvalResult<bool> {
        for (_, s) in fields_spec {
            s.ensure_is_set(span)?;
        }
        if matches!(elem, Self::Atom(_)) {
            return Ok(false);
        }
        if let Self::LazyFunc(lf) = elem {
            let lf_dom = lf.eval.domain();
            if lf_dom.is_finite() && lf_dom.exceeds_enum_limit(span)? {
                let rec_dom = Self::make_set_enum(
                    fields_spec.iter().map(|(k, _)| Self::Str(*k)).collect(),
                    span,
                )?;
                if !lf_dom.tla_eq(&rec_dom, span)? {
                    return Ok(false);
                }
            }
            let canon = elem.to_canonical_func(span)?;
            return Self::record_set_contains(fields_spec, &canon, span);
        }
        if fields_spec.is_empty() {
            return match elem {
                Self::Record(rec) => Ok(rec.is_empty()),
                Self::Seq(items) if items.is_empty() => Ok(true),
                Self::Func(entries) if entries.is_empty() => Ok(true),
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
            Self::Func(entries) if entries.is_empty() => Ok(false),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Attempted to check if non-record is in set of records".to_owned(),
                },
                span,
            )),
        }
    }

    /// Evaluates TLA+ membership `elem \in self` with TLC type-comparability enforcement
    /// (`TypeError` on incompatible non-`Atom` types) and `ModelValue` (`Atom`) compatibility.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a set, operands have incompatible types,
    /// or evaluating membership requires enumerating an infinite set.
    #[allow(clippy::too_many_lines)]
    pub fn contains_expr(&self, elem: &Self, span: Span) -> EvalResult<bool> {
        match self {
            Self::AtomSet(mask) => match elem {
                Self::Atom(a) if a.0 < 64 => Ok((mask & (1u64 << a.0)) != 0),
                _ if *mask == 0 => {
                    elem.check_set_preds_in_val(span)?;
                    Ok(false)
                }
                _ => {
                    if elem.contains_infinite_lazy_set() {
                        return Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: "Attempted to check membership of infinite set".to_owned(),
                            },
                            span,
                        ));
                    }
                    elem.check_atom_eq_lazy(span)?;
                    Ok(false)
                }
            },
            Self::IntRange(lo, hi) => match elem {
                Self::Int(n) => Ok(*n >= *lo && *n <= *hi),
                Self::Atom(_) | Self::Real(_, _) | Self::Infinity(_) => Ok(false),
                _ if *lo > *hi => {
                    elem.check_set_preds_in_val(span)?;
                    Ok(false)
                }
                _ if elem.contains_infinite_lazy_set() => Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to check membership of infinite set".to_owned(),
                    },
                    span,
                )),
                _ => Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Attempted to compare values of incompatible types in \\in."
                            .to_owned(),
                    },
                    span,
                )),
            },
            Self::Set(items) => {
                if items.is_empty() {
                    elem.check_set_preds_in_val(span)?;
                    return Ok(false);
                }
                if elem.has_lazy_set() || items.iter().any(Self::has_lazy_set) {
                    for (i, it) in items.iter().enumerate() {
                        if it.tla_expr_eq(elem, span)? {
                            for it_j in &items[i + 1..] {
                                if !it_j.pair_needs_defer(elem, span) {
                                    it_j.check_set_preds_in_val(span)?;
                                }
                            }
                            return Ok(true);
                        }
                    }
                    return Ok(false);
                }
                if matches!(elem, Self::Atom(_)) {
                    return Ok(items.binary_search(elem).is_ok());
                }
                if Self::is_uniform_flat_scalar_slice(items)
                    && !items.first().is_some_and(|it| matches!(it, Self::Str(_)))
                {
                    if items.binary_search(elem).is_ok() {
                        return Ok(true);
                    }
                    let _ = items[0].tla_expr_eq(elem, span)?;
                    return Ok(false);
                }
                if !matches!(elem, Self::Str(_) | Self::Seq(_)) && items.binary_search(elem).is_ok()
                {
                    return Ok(true);
                }
                if items
                    .iter()
                    .any(|it| matches!(it, Self::Str(_) | Self::Seq(_)))
                {
                    let has_seq_items = items.iter().any(|it| matches!(it, Self::Seq(_)));
                    let mut lo = 0usize;
                    let mut hi = items.len();
                    while lo < hi {
                        let mid = lo + (hi - lo) / 2;
                        let mid_item = &items[mid];
                        let ord = match (elem, mid_item) {
                            (Self::Str(_), Self::Str(_)) => elem.cmp(mid_item),
                            (Self::Seq(_), Self::Str(_)) => {
                                if has_seq_items {
                                    let ord = elem.tla_expr_cmp(mid_item, span)?;
                                    if ord == Ordering::Equal {
                                        Ordering::Equal
                                    } else {
                                        elem.cmp(mid_item)
                                    }
                                } else if let Some(elem_str) = elem.seq_as_utf16_str() {
                                    elem_str.cmp(mid_item)
                                } else {
                                    mid_item.tla_expr_cmp(elem, span)?
                                }
                            }
                            _ => {
                                let ord = elem.tla_expr_cmp(mid_item, span)?;
                                if ord == Ordering::Equal {
                                    Ordering::Equal
                                } else {
                                    elem.cmp(mid_item)
                                }
                            }
                        };
                        match ord {
                            Ordering::Equal => return Ok(true),
                            Ordering::Less => hi = mid,
                            Ordering::Greater => lo = mid + 1,
                        }
                    }
                    if has_seq_items
                        && matches!(elem, Self::Seq(_))
                        && let Some(str_equiv) = elem.seq_as_utf16_str()
                    {
                        return Ok(items.binary_search(&str_equiv).is_ok());
                    }
                    return Ok(false);
                }
                if items.len() <= 16 {
                    for it in items.iter() {
                        if it.tla_expr_eq(elem, span)? {
                            return Ok(true);
                        }
                    }
                    return Ok(false);
                }
                for (i, it) in items.iter().enumerate() {
                    if it.tla_expr_eq(elem, span)? {
                        for it_j in &items[i + 1..] {
                            if !it_j.pair_needs_defer(elem, span) {
                                it_j.check_set_preds_in_val(span)?;
                            }
                        }
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Self::LazySet(lazy) => Self::lazy_contains_expr(lazy, elem, span),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Right-hand side of \\in must be a set".to_owned(),
                },
                span,
            )),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lazy_contains_expr(lazy: &LazySet, elem: &Self, span: Span) -> EvalResult<bool> {
        match lazy {
            LazySet::Builtin(
                BuiltinSet::Nat
                | BuiltinSet::Int
                | BuiltinSet::Str
                | BuiltinSet::Real
                | BuiltinSet::Any,
            ) => Self::lazy_contains(lazy, elem, span),
            LazySet::FuncSet { domain, codomain } => {
                Self::func_set_contains_expr(domain, codomain, elem, span)
            }
            LazySet::RecordSet(fields) => Self::record_set_contains_expr(fields, elem, span),
            LazySet::Subset(base) => elem.is_subset_of_expr(base, span),
            LazySet::Seq(base) => match elem {
                Self::Func(entries) if entries.is_empty() => Ok(true),
                Self::Seq(items) => {
                    for x in items.iter() {
                        if !base.contains_expr(x, span)? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                }
                Self::Str(sid) => {
                    if let Some(res) = with_active_intern(|intern| {
                        let units = intern.get_str_utf16(*sid);
                        for unit in units {
                            let ch = Self::Str(intern.intern_utf16_raw(&[unit]));
                            if !base.contains_expr(&ch, span)? {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    }) {
                        res
                    } else {
                        Err(EvalError::new(
                            EvalErrorKind::TypeError {
                                message: "Attempted to check if non-sequence is in Seq(...)"
                                    .to_owned(),
                            },
                            span,
                        ))
                    }
                }
                Self::Atom(_) => Ok(false),
                _ => Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Attempted to check if non-sequence is in Seq(...)".to_owned(),
                    },
                    span,
                )),
            },
            LazySet::Union(parts) => {
                for p in parts.iter().filter(|p| {
                    !matches!(
                        p,
                        Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. })
                    )
                }) {
                    if p.contains_expr(elem, span)? {
                        return Ok(true);
                    }
                }
                for p in parts.iter().filter(|p| {
                    matches!(
                        p,
                        Self::LazySet(l) if !matches!(l.as_ref(), LazySet::Unnorm { .. })
                    )
                }) {
                    if p.contains_expr(elem, span)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            LazySet::Intersect(parts) => {
                for p in parts.iter() {
                    if !p.contains_expr(elem, span)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            LazySet::Diff(lhs, rhs) => {
                Ok(lhs.contains_expr(elem, span)? && !rhs.contains_expr(elem, span)?)
            }
            LazySet::Cross(sets) => match elem {
                Self::Func(entries) if entries.is_empty() => {
                    Self::check_dropped_cross_set_preds(sets, span)?;
                    Ok(sets.is_empty())
                }
                Self::Seq(items) if items.len() == sets.len() => {
                    for (i, (item, set)) in items.iter().zip(sets.iter()).enumerate() {
                        if !set.contains_expr(item, span)? {
                            for rem in &items[i + 1..] {
                                rem.check_set_preds_in_val(span)?;
                            }
                            Self::check_dropped_cross_set_preds(sets, span)?;
                            return Ok(false);
                        }
                    }
                    Ok(true)
                }
                Self::Str(sid) => {
                    if let Some(res) = with_active_intern(|intern| {
                        let units = intern.get_str_utf16(*sid);
                        if units.len() != sets.len() {
                            Self::check_dropped_cross_set_preds(sets, span)?;
                            return Ok(false);
                        }
                        for (unit, set) in units.into_iter().zip(sets.iter()) {
                            let ch = Self::Str(intern.intern_utf16_raw(&[unit]));
                            if !set.contains_expr(&ch, span)? {
                                Self::check_dropped_cross_set_preds(sets, span)?;
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    }) {
                        res
                    } else {
                        Err(EvalError::new(
                            EvalErrorKind::TypeError {
                                message: "Attempted to check if non-tuple is in Cartesian product"
                                    .to_owned(),
                            },
                            span,
                        ))
                    }
                }
                Self::Seq(_) | Self::AtomFunc(_) | Self::Func(_) | Self::Atom(_) => {
                    elem.check_set_preds_in_val(span)?;
                    Self::check_dropped_cross_set_preds(sets, span)?;
                    Ok(false)
                }
                _ => Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Attempted to check if non-tuple is in Cartesian product"
                            .to_owned(),
                    },
                    span,
                )),
            },
            LazySet::SetPred { base, pred } => {
                if !base.contains_expr(elem, span)? {
                    return Ok(false);
                }
                pred.pred_holds(elem, span)
            }
            LazySet::Unnorm { items, normalized } => {
                if normalized.is_normalized() {
                    let canon = Self::normalize_unnorm_slice(items, span)?;
                    return Self::Set(Arc::from(canon)).contains_expr(elem, span);
                }
                for (i, it) in items.iter().enumerate() {
                    if it.tla_expr_eq(elem, span)? {
                        for it_j in &items[i + 1..] {
                            if !it_j.pair_needs_defer(elem, span) {
                                it_j.check_set_preds_in_val(span)?;
                            }
                        }
                        return Ok(true);
                    }
                }
                Ok(false)
            }
        }
    }

    fn check_dropped_cross_set_preds(parts: &[Self], span: Span) -> EvalResult<()> {
        let is_empty = parts.iter().any(Self::is_empty_set_or_empty_cross)
            || (parts.iter().all(Self::is_finite_or_empty_cross)
                && parts
                    .iter()
                    .any(|p| Self::set_is_empty_stream(p, span).unwrap_or(false)));
        if is_empty {
            for p in parts {
                p.check_set_preds_in_val(span)?;
            }
        } else {
            for p in parts {
                p.check_dropped_set_preds_after_canon(span)?;
            }
        }
        Ok(())
    }

    fn check_dropped_record_set_preds(fields: &[(StrId, Self)], span: Span) -> EvalResult<()> {
        let is_empty = fields.iter().any(|(_, s)| s.is_empty_set_or_empty_cross())
            || (fields.iter().all(|(_, s)| s.is_finite_or_empty_cross())
                && fields
                    .iter()
                    .any(|(_, s)| Self::set_is_empty_stream(s, span).unwrap_or(false)));
        if is_empty {
            for (_, s) in fields {
                s.check_set_preds_in_val(span)?;
            }
        } else {
            for (_, s) in fields {
                s.check_dropped_set_preds_after_canon(span)?;
            }
        }
        Ok(())
    }

    fn check_dropped_func_set_preds(domain: &Self, codomain: &Self, span: Span) -> EvalResult<()> {
        if Self::set_is_empty_stream(domain, span).unwrap_or(false)
            || Self::set_is_empty_stream(codomain, span).unwrap_or(false)
        {
            domain.check_set_preds_in_val(span)?;
            codomain.check_set_preds_in_val(span)?;
        } else {
            domain.check_dropped_set_preds_after_canon(span)?;
            codomain.check_dropped_set_preds_after_canon(span)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn func_set_contains_expr(
        domain: &Self,
        codomain: &Self,
        elem: &Self,
        span: Span,
    ) -> EvalResult<bool> {
        if let Self::LazyFunc(lf) = elem {
            return Self::func_set_contains_lazy_func(domain, codomain, elem, lf, span, true);
        }
        if !matches!(
            elem,
            Self::Seq(_) | Self::Record(_) | Self::AtomFunc(_) | Self::Func(_)
        ) {
            return if matches!(elem, Self::Atom(_)) {
                Self::check_dropped_func_set_preds(domain, codomain, span)?;
                Ok(false)
            } else {
                Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Attempted to check if non-function is in function set".to_owned(),
                    },
                    span,
                ))
            };
        }
        if domain.is_finite() && domain.exceeds_enum_limit(span)? {
            let elem_dom = elem.domain(span)?;
            if !domain.tla_expr_eq(&elem_dom, span)? {
                elem.check_set_preds_in_val(span)?;
                Self::check_dropped_func_set_preds(domain, codomain, span)?;
                return Ok(false);
            }
            codomain.ensure_is_set(span)?;
            match elem {
                Self::Seq(items) => {
                    for (i, v) in items.iter().enumerate() {
                        if !codomain.contains_expr(v, span)? {
                            for rem in &items[i + 1..] {
                                rem.check_set_preds_in_val(span)?;
                            }
                            Self::check_dropped_func_set_preds(domain, codomain, span)?;
                            return Ok(false);
                        }
                    }
                }
                Self::Record(fields) => {
                    for (i, (_, v)) in fields.iter().enumerate() {
                        if !codomain.contains_expr(v, span)? {
                            for (_, rem) in &fields[i + 1..] {
                                rem.check_set_preds_in_val(span)?;
                            }
                            Self::check_dropped_func_set_preds(domain, codomain, span)?;
                            return Ok(false);
                        }
                    }
                }
                Self::AtomFunc(entries) => {
                    for (i, (_, v)) in entries.iter().enumerate() {
                        if !codomain.contains_expr(v, span)? {
                            for (_, rem) in &entries[i + 1..] {
                                rem.check_set_preds_in_val(span)?;
                            }
                            Self::check_dropped_func_set_preds(domain, codomain, span)?;
                            return Ok(false);
                        }
                    }
                }
                Self::Func(entries) => {
                    for (i, (k, v)) in entries.iter().enumerate() {
                        if !codomain.contains_expr(v, span)? {
                            k.check_set_preds_in_val(span)?;
                            for (rk, rv) in &entries[i + 1..] {
                                rk.check_set_preds_in_val(span)?;
                                rv.check_set_preds_in_val(span)?;
                            }
                            Self::check_dropped_func_set_preds(domain, codomain, span)?;
                            return Ok(false);
                        }
                    }
                }
                _ => unreachable!(),
            }
            Self::check_dropped_func_set_preds(domain, codomain, span)?;
            return Ok(true);
        }
        match elem {
            Self::Seq(items) => {
                let dom_items = domain.enumerate_at(span)?;
                if dom_items.len() != items.len() {
                    elem.check_set_preds_in_val(span)?;
                    Self::check_dropped_func_set_preds(domain, codomain, span)?;
                    return Ok(false);
                }
                if !dom_items.is_empty() {
                    let elem_dom =
                        Self::IntRange(1, i64::try_from(items.len()).unwrap_or(i64::MAX));
                    if !domain.tla_expr_eq(&elem_dom, span)? {
                        elem.check_set_preds_in_val(span)?;
                        Self::check_dropped_func_set_preds(domain, codomain, span)?;
                        return Ok(false);
                    }
                }
                for (i, v) in items.iter().enumerate() {
                    if !codomain.contains_expr(v, span)? {
                        for rem in &items[i + 1..] {
                            rem.check_set_preds_in_val(span)?;
                        }
                        Self::check_dropped_func_set_preds(domain, codomain, span)?;
                        return Ok(false);
                    }
                }
                Self::check_dropped_func_set_preds(domain, codomain, span)?;
                Ok(true)
            }
            Self::Record(fields) => {
                let dom_items = domain.enumerate_at(span)?;
                if dom_items.len() != fields.len() {
                    elem.check_set_preds_in_val(span)?;
                    Self::check_dropped_func_set_preds(domain, codomain, span)?;
                    return Ok(false);
                }
                if !dom_items.is_empty() {
                    let dom_set = Self::Set(Arc::from(
                        fields
                            .iter()
                            .map(|(k, _)| Self::Str(*k))
                            .collect::<Vec<_>>(),
                    ));
                    if !domain.tla_expr_eq(&dom_set, span)? {
                        elem.check_set_preds_in_val(span)?;
                        Self::check_dropped_func_set_preds(domain, codomain, span)?;
                        return Ok(false);
                    }
                }
                for (i, (_, v)) in fields.iter().enumerate() {
                    if !codomain.contains_expr(v, span)? {
                        for (_, rem) in &fields[i + 1..] {
                            rem.check_set_preds_in_val(span)?;
                        }
                        Self::check_dropped_func_set_preds(domain, codomain, span)?;
                        return Ok(false);
                    }
                }
                Self::check_dropped_func_set_preds(domain, codomain, span)?;
                Ok(true)
            }
            Self::AtomFunc(entries) => {
                let dom_items = domain.enumerate_at(span)?;
                if dom_items.len() != entries.len() {
                    elem.check_set_preds_in_val(span)?;
                    Self::check_dropped_func_set_preds(domain, codomain, span)?;
                    return Ok(false);
                }
                for d in &dom_items {
                    let Self::Atom(aid) = d else {
                        elem.check_set_preds_in_val(span)?;
                        Self::check_dropped_func_set_preds(domain, codomain, span)?;
                        return Ok(false);
                    };
                    if entries.binary_search_by_key(aid, |(k, _)| *k).is_err() {
                        elem.check_set_preds_in_val(span)?;
                        Self::check_dropped_func_set_preds(domain, codomain, span)?;
                        return Ok(false);
                    }
                }
                for (i, (_, v)) in entries.iter().enumerate() {
                    if !codomain.contains_expr(v, span)? {
                        for (_, rem) in &entries[i + 1..] {
                            rem.check_set_preds_in_val(span)?;
                        }
                        Self::check_dropped_func_set_preds(domain, codomain, span)?;
                        return Ok(false);
                    }
                }
                Self::check_dropped_func_set_preds(domain, codomain, span)?;
                Ok(true)
            }
            Self::Func(entries) => {
                let dom_items = domain.enumerate_at(span)?;
                if dom_items.len() != entries.len() {
                    elem.check_set_preds_in_val(span)?;
                    Self::check_dropped_func_set_preds(domain, codomain, span)?;
                    return Ok(false);
                }
                if !dom_items.is_empty() {
                    let key_set =
                        Self::make_set(entries.iter().map(|(k, _)| k.clone()).collect(), span)?;
                    if !domain.tla_expr_eq(&key_set, span)? {
                        elem.check_set_preds_in_val(span)?;
                        Self::check_dropped_func_set_preds(domain, codomain, span)?;
                        return Ok(false);
                    }
                }
                for (i, (k, v)) in entries.iter().enumerate() {
                    if !codomain.contains_expr(v, span)? {
                        k.check_set_preds_in_val(span)?;
                        for (rk, rv) in &entries[i + 1..] {
                            rk.check_set_preds_in_val(span)?;
                            rv.check_set_preds_in_val(span)?;
                        }
                        Self::check_dropped_func_set_preds(domain, codomain, span)?;
                        return Ok(false);
                    }
                }
                Self::check_dropped_func_set_preds(domain, codomain, span)?;
                Ok(true)
            }
            _ => unreachable!(),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn record_set_contains_expr(
        fields_spec: &[(StrId, Self)],
        elem: &Self,
        span: Span,
    ) -> EvalResult<bool> {
        for (_, s) in fields_spec {
            s.ensure_is_set(span)?;
        }
        if matches!(elem, Self::Atom(_)) {
            Self::check_dropped_record_set_preds(fields_spec, span)?;
            return Ok(false);
        }
        if let Self::LazyFunc(lf) = elem {
            let lf_dom = lf.eval.domain();
            if lf_dom.is_finite() && lf_dom.exceeds_enum_limit(span)? {
                let rec_dom = Self::make_set_enum(
                    fields_spec.iter().map(|(k, _)| Self::Str(*k)).collect(),
                    span,
                )?;
                if !lf_dom.tla_expr_eq(&rec_dom, span)? {
                    elem.check_set_preds_in_val(span)?;
                    Self::check_dropped_record_set_preds(fields_spec, span)?;
                    return Ok(false);
                }
            }
            let canon = elem.to_canonical_func(span)?;
            return Self::record_set_contains_expr(fields_spec, &canon, span);
        }
        if fields_spec.is_empty() {
            return match elem {
                Self::Record(rec) => {
                    if !rec.is_empty() {
                        elem.check_set_preds_in_val(span)?;
                    }
                    Ok(rec.is_empty())
                }
                Self::Seq(items) if items.is_empty() => Ok(true),
                Self::Func(entries) if entries.is_empty() => Ok(true),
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
                    elem.check_set_preds_in_val(span)?;
                    Self::check_dropped_record_set_preds(fields_spec, span)?;
                    return Ok(false);
                }
                if fields_spec.windows(2).all(|w| w[0].0 < w[1].0) {
                    for (i, ((fk, fv), (sk, sset))) in
                        rec.iter().zip(fields_spec.iter()).enumerate()
                    {
                        if fk != sk || !sset.contains_expr(fv, span)? {
                            if fk == sk {
                                for (_, rem_v) in &rec[i + 1..] {
                                    rem_v.check_set_preds_in_val(span)?;
                                }
                            } else {
                                elem.check_set_preds_in_val(span)?;
                            }
                            Self::check_dropped_record_set_preds(fields_spec, span)?;
                            return Ok(false);
                        }
                    }
                    return Ok(true);
                }
                let mut slots = Vec::with_capacity(fields_spec.len());
                for (sk, _) in fields_spec {
                    let Ok(pos) = rec.binary_search_by_key(sk, |(fk, _)| *fk) else {
                        elem.check_set_preds_in_val(span)?;
                        Self::check_dropped_record_set_preds(fields_spec, span)?;
                        return Ok(false);
                    };
                    slots.push(pos);
                }
                for (i, (pos, (_, sset))) in slots.iter().zip(fields_spec.iter()).enumerate() {
                    if !sset.contains_expr(&rec[*pos].1, span)? {
                        for rem_pos in &slots[i + 1..] {
                            rec[*rem_pos].1.check_set_preds_in_val(span)?;
                        }
                        Self::check_dropped_record_set_preds(fields_spec, span)?;
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Self::Seq(items) if items.is_empty() => {
                Self::check_dropped_record_set_preds(fields_spec, span)?;
                Ok(false)
            }
            Self::Func(entries) if entries.is_empty() => {
                Self::check_dropped_record_set_preds(fields_spec, span)?;
                Ok(false)
            }
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Attempted to check if non-record is in set of records".to_owned(),
                },
                span,
            )),
        }
    }

    /// Evaluates TLA+ `self \subseteq other` with expression comparability (`contains_expr`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] on type mismatches or infinite sets.
    #[allow(clippy::too_many_lines)]
    pub fn is_subset_of_expr(&self, other: &Self, span: Span) -> EvalResult<bool> {
        self.ensure_is_set(span)?;
        if self.is_empty_set() {
            self.check_dropped_set_preds_after_canon(span)?;
            if let Self::LazySet(lb) = other
                && let LazySet::FuncSet { domain, codomain } = lb.as_ref()
            {
                domain.check_set_preds_in_val(span)?;
                codomain.check_set_preds_in_val(span)?;
            } else {
                other.check_dropped_set_preds_after_canon(span)?;
            }
            return Ok(true);
        }
        if matches!(
            self,
            Self::LazySet(l) if matches!(l.as_ref(), LazySet::Builtin(BuiltinSet::Any))
        ) {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate ANY".to_owned(),
                },
                span,
            ));
        }
        if let (Self::LazySet(la), Self::LazySet(lb)) = (self, other)
            && let (LazySet::Subset(a), LazySet::Subset(b)) = (la.as_ref(), lb.as_ref())
        {
            if !a.allows_empty_cross_enum(span) && !a.is_empty_set() {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to enumerate SUBSET of infinite set".to_owned(),
                    },
                    span,
                ));
            }
            return a.is_subset_of_expr(b, span);
        }
        if let Self::LazySet(la) = self
            && let LazySet::Subset(a) = la.as_ref()
            && !a.allows_empty_cross_enum(span)
        {
            if a.is_empty_set() {
                return other.contains_expr(&Self::empty_set(), span);
            }
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate SUBSET of infinite set".to_owned(),
                },
                span,
            ));
        }
        if !self.allows_empty_cross_enum(span) {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate infinite set in \\subseteq".to_owned(),
                },
                span,
            ));
        }
        if matches!(
            other,
            Self::LazySet(l) if matches!(l.as_ref(), LazySet::Builtin(BuiltinSet::Any))
        ) {
            return Ok(true);
        }
        if let (Self::AtomSet(a), Self::AtomSet(b)) = (self, other) {
            return Ok((a & !b) == 0);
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
            && d1.allows_empty_cross_enum(span)
            && r1.allows_empty_cross_enum(span)
            && d2.allows_empty_cross_enum(span)
            && r2.allows_empty_cross_enum(span)
        {
            if !d1.is_empty_set() && r1.is_empty_set() && !Self::set_is_empty_stream(d1, span)? {
                d1.check_set_preds_in_val(span)?;
                r1.check_set_preds_in_val(span)?;
                d2.check_set_preds_in_val(span)?;
                r2.check_set_preds_in_val(span)?;
                return Ok(true);
            }
            return if d1.tla_expr_eq(d2, span)? {
                if d1.is_empty_set() || d1.cardinality(span).is_ok_and(|c| c == 0) {
                    r1.check_set_preds_in_val(span)?;
                    r2.check_set_preds_in_val(span)?;
                    Ok(true)
                } else {
                    r1.is_subset_of_expr(r2, span)
                }
            } else {
                r1.check_set_preds_in_val(span)?;
                r2.check_set_preds_in_val(span)?;
                Ok(false)
            };
        }
        if let Self::LazySet(la) = self
            && let LazySet::Subset(base) = la.as_ref()
            && Self::subset_base_exceeds_enum_limit(base, span)?
        {
            if !other.contains_expr(&Self::empty_set(), span)? {
                base.check_set_preds_in_val(span)?;
                other.check_set_preds_in_val(span)?;
                return Ok(false);
            }
            if other.is_finite() {
                let base_len = base.cardinality(span)?;
                if let Ok(other_len) = other.cardinality(span)
                    && (!(0..63).contains(&base_len) || other_len < (1i64 << base_len))
                {
                    base.check_set_preds_in_val(span)?;
                    other.check_set_preds_in_val(span)?;
                    return Ok(false);
                }
            }
        }
        if let Self::LazySet(la) = self
            && let LazySet::FuncSet { domain, codomain } = la.as_ref()
            && Self::funcset_exceeds_enum_limit(domain, codomain, span)?
        {
            other.ensure_is_set(span)?;
            if other.is_finite()
                && let Ok(fs_len) = Self::funcset_cardinality(domain, codomain, span)
                && let Ok(other_len) = other.cardinality(span)
                && other_len < fs_len
            {
                domain.check_set_preds_in_val(span)?;
                codomain.check_set_preds_in_val(span)?;
                other.check_set_preds_in_val(span)?;
                return Ok(false);
            }
        }
        if let Self::LazySet(la) = self
            && let LazySet::Diff(lhs, rhs) = la.as_ref()
            && Self::is_known_empty_diff(lhs, rhs, span, true)?
        {
            return Ok(true);
        }
        if let Self::LazySet(la) = self
            && let LazySet::SetPred { base, pred } = la.as_ref()
        {
            if !base.is_finite_or_empty_cross() {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to enumerate infinite set in \\subseteq".to_owned(),
                    },
                    span,
                ));
            }
            if base.is_empty_set_or_empty_cross() {
                return Ok(true);
            }
            if let Some(res) = pred.const_pred_result(span) {
                if !res? {
                    return Ok(true);
                }
                return base.is_subset_of_expr(other, span);
            }
        }
        let has_lazy = self.has_lazy_set();
        let mut checked_other = false;
        let mut all_in = true;
        self.for_each_elem(span, |elem| {
            if !checked_other {
                other.ensure_is_set(span)?;
                checked_other = true;
            }
            if !other.contains_expr(&elem, span)? {
                all_in = false;
                if !has_lazy {
                    return Ok(false);
                }
            }
            Ok(true)
        })?;
        Ok(all_in)
    }

    /// Evaluates `self \subseteq other`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not sets or `self` is infinite.
    #[allow(clippy::too_many_lines)]
    pub fn is_subset_of(&self, other: &Self, span: Span) -> EvalResult<bool> {
        self.ensure_is_set(span)?;
        if self.is_empty_set() {
            return Ok(true);
        }
        if matches!(
            self,
            Self::LazySet(l) if matches!(l.as_ref(), LazySet::Builtin(BuiltinSet::Any))
        ) {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate ANY".to_owned(),
                },
                span,
            ));
        }
        if let (Self::LazySet(la), Self::LazySet(lb)) = (self, other)
            && let (LazySet::Subset(a), LazySet::Subset(b)) = (la.as_ref(), lb.as_ref())
        {
            if !a.allows_empty_cross_enum(span) && !a.is_empty_set() {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to enumerate SUBSET of infinite set".to_owned(),
                    },
                    span,
                ));
            }
            return a.is_subset_of(b, span);
        }
        if let Self::LazySet(la) = self
            && let LazySet::Subset(a) = la.as_ref()
            && !a.allows_empty_cross_enum(span)
        {
            if a.is_empty_set() {
                return other.contains(&Self::empty_set(), span);
            }
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate SUBSET of infinite set".to_owned(),
                },
                span,
            ));
        }
        if !self.allows_empty_cross_enum(span) {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate infinite set in \\subseteq".to_owned(),
                },
                span,
            ));
        }
        if matches!(
            other,
            Self::LazySet(l) if matches!(l.as_ref(), LazySet::Builtin(BuiltinSet::Any))
        ) {
            return Ok(true);
        }
        if let (Self::AtomSet(a), Self::AtomSet(b)) = (self, other) {
            return Ok((a & !b) == 0);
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
            && d1.allows_empty_cross_enum(span)
            && r1.allows_empty_cross_enum(span)
            && d2.allows_empty_cross_enum(span)
            && r2.allows_empty_cross_enum(span)
        {
            if !d1.is_empty_set() && r1.is_empty_set() {
                return Ok(true);
            }
            return if d1.tla_eq(d2, span)? {
                if d1.is_empty_set() || d1.cardinality(span).is_ok_and(|c| c == 0) {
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
        {
            other.ensure_is_set(span)?;
            if other.is_finite()
                && let Ok(fs_len) = Self::funcset_cardinality(domain, codomain, span)
                && let Ok(other_len) = other.cardinality(span)
                && other_len < fs_len
            {
                return Ok(false);
            }
        }
        if let Self::LazySet(la) = self
            && let LazySet::Diff(lhs, rhs) = la.as_ref()
            && Self::is_known_empty_diff(lhs, rhs, span, false)?
        {
            return Ok(true);
        }
        if let Self::LazySet(la) = self
            && let LazySet::SetPred { base, pred } = la.as_ref()
        {
            if !base.is_finite_or_empty_cross() {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to enumerate infinite set in \\subseteq".to_owned(),
                    },
                    span,
                ));
            }
            if base.is_empty_set_or_empty_cross() {
                return Ok(true);
            }
            if let Some(res) = pred.const_pred_result(span) {
                if !res? {
                    return Ok(true);
                }
                return base.is_subset_of(other, span);
            }
        }
        let has_lazy = self.has_lazy_set();
        let mut checked_other = false;
        let mut all_in = true;
        self.for_each_elem(span, |elem| {
            if !checked_other {
                other.ensure_is_set(span)?;
                checked_other = true;
            }
            if !other.contains(&elem, span)? {
                all_in = false;
                if !has_lazy {
                    return Ok(false);
                }
            }
            Ok(true)
        })?;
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
                    if !base.allows_empty_cross_enum(span) {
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
                if !self.allows_empty_cross_enum(span) {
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

    /// Computes TLA+ `Cardinality(self)` with TLC's 32-bit signed integer range check.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a finite set or its cardinality
    /// exceeds `i32::MAX`.
    pub fn cardinality_tla(&self, span: Span) -> EvalResult<i64> {
        let n = self.cardinality(span)?;
        if i32::try_from(n).is_err() {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: format!("Cardinality overflow: {n} exceeds 32-bit integer range"),
                },
                span,
            ));
        }
        Ok(n)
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
                    BuiltinSet::Real => "Real",
                    BuiltinSet::Any => "ANY",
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
                if parts.is_empty() {
                    return Ok(Vec::new());
                }
                let mut acc = parts[0].to_canonical_with_span(span)?;
                for p in &parts[1..] {
                    let pc = p.to_canonical_with_span(span)?;
                    acc = acc.union_expr_eager(&pc, span)?;
                }
                acc.enumerate_at(span)
            }
            LazySet::Intersect(parts) => Self::enumerate_intersect(parts, span),
            LazySet::Diff(lhs, rhs) => {
                if Self::is_known_empty_diff(lhs, rhs, span, true)? {
                    return Ok(Vec::new());
                }
                let candidates = lhs.enumerate_at(span)?;
                let mut out = Vec::new();
                for cand in candidates {
                    if !rhs.contains_expr(&cand, span)? {
                        out.push(cand);
                    }
                }
                Ok(out)
            }
            LazySet::Cross(sets) => Self::enumerate_cross(sets, span),
            LazySet::SetPred { base, pred } => {
                if !base.is_finite_or_empty_cross() {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Attempted to enumerate infinite set filter".to_owned(),
                        },
                        span,
                    ));
                }
                if base.is_empty_set_or_empty_cross() {
                    return Ok(Vec::new());
                }
                if let Some(res) = pred.const_pred_result(span)
                    && !res?
                {
                    return Ok(Vec::new());
                }
                let mut out = Vec::new();
                Self::for_each_set_pred_base_elem(base, span, &mut |cand| {
                    if pred.pred_holds(&cand, span)? {
                        out.push(cand);
                        check_max_set_size_tlc(out.len(), span)?;
                    }
                    Ok(true)
                })?;
                Ok(out)
            }
            LazySet::Unnorm { items, normalized } => {
                let res = Self::normalize_unnorm_slice(items, span)?;
                normalized.mark_normalized();
                Ok(res)
            }
        }
    }

    /// Streams elements of a finite set without requiring the full base set
    /// (e.g. a large `RecordSet` or `Cross` feeding a `SetPred`) to be materialized
    /// upfront before filtering. Stops early if `f` returns `Ok(false)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is infinite, not a set, or `f` returns an error.
    pub fn for_each_elem(
        &self,
        span: Span,
        mut f: impl FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        self.for_each_elem_dyn(span, &mut f)
    }

    fn for_each_elem_dyn(
        &self,
        span: Span,
        f: &mut dyn FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        match self {
            Self::AtomSet(raw_mask) => {
                let mut mask = *raw_mask;
                while mask != 0 {
                    let bit = mask.trailing_zeros();
                    mask &= mask - 1;
                    let atom = Self::Atom(AtomId(u16::from(u8::try_from(bit).unwrap_or(0))));
                    if !f(atom)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Self::IntRange(lo, hi) => {
                for n in *lo..=*hi {
                    if !f(Self::Int(n))? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Self::Set(items) => {
                for item in items.iter() {
                    if !f(item.clone())? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Self::LazySet(lazy) => Self::for_each_lazy_elem(lazy, span, f),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Cannot enumerate non-set value".to_owned(),
                },
                span,
            )),
        }
    }

    /// Streams elements of a set for `CHOOSE x \in S : P(x)` following TLC's domain rules:
    /// `IntRange`, `AtomSet`, `Set`, and `Subset` (over enumerable/range bases) stream directly;
    /// `SetPred` streams up to `MAX_LAZY_ENUM_GUARD` matching elements; all other lazy sets
    /// enforce `<= MAX_LAZY_ENUM_GUARD` elements (`> 1_000_000` fails).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is not a set, exceeds TLC's `CHOOSE` domain limit, or `f` errors.
    pub fn for_each_choose_elem(
        &self,
        span: Span,
        mut f: impl FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        self.ensure_is_set(span)?;
        match self {
            Self::AtomSet(_) | Self::Set(_) | Self::IntRange(_, _) => {
                self.for_each_elem_dyn(span, &mut f)
            }
            Self::LazySet(lazy) => match lazy.as_ref() {
                LazySet::Subset(base) => {
                    base.ensure_is_set(span)?;
                    if !base.allows_empty_cross_enum(span) {
                        return Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: "Attempted to enumerate SUBSET of infinite set".to_owned(),
                            },
                            span,
                        ));
                    }
                    let base_streamable =
                        matches!(base, Self::AtomSet(_) | Self::Set(_) | Self::IntRange(_, _))
                            || !base.exceeds_enum_limit(span)?;
                    if !base_streamable {
                        return Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: format!(
                                    "Attempted to construct a set with too many elements (>{MAX_LAZY_ENUM_GUARD})."
                                ),
                            },
                            span,
                        ));
                    }
                    Self::for_each_subset_elems(base, usize::MAX, span, &mut f)
                }
                LazySet::SetPred { .. } => {
                    let elems = self.enumerate_at(span)?;
                    for el in elems {
                        if !f(el)? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                }
                _ => {
                    if self.is_empty_set_or_empty_cross() {
                        return Ok(true);
                    }
                    if !self.allows_empty_cross_enum(span) {
                        return Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: "Attempted to enumerate infinite set in CHOOSE".to_owned(),
                            },
                            span,
                        ));
                    }
                    if self.exceeds_enum_limit(span)? {
                        return Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: format!(
                                    "Attempted to construct a set with too many elements (>{MAX_LAZY_ENUM_GUARD})."
                                ),
                            },
                            span,
                        ));
                    }
                    self.for_each_elem_dyn(span, &mut f)
                }
            },
            _ => unreachable!("ensure_is_set verified set"),
        }
    }

    fn stream_record_set_rec(
        decl_fields: &[(StrId, &Self)],
        inv_perm: &[usize],
        idx: usize,
        row: &mut [(StrId, Self)],
        span: Span,
        f: &mut dyn FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        if idx == decl_fields.len() {
            return f(Self::Record(Arc::from(row)));
        }
        let dst = inv_perm[idx];
        decl_fields[idx].1.for_each_elem_dyn(span, &mut |elem| {
            row[dst].1 = elem;
            Self::stream_record_set_rec(decl_fields, inv_perm, idx + 1, row, span, f)
        })
    }

    fn stream_cross_rec(
        sets: &[Self],
        idx: usize,
        row: &mut Vec<Self>,
        span: Span,
        f: &mut dyn FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        if idx == sets.len() {
            return f(Self::Seq(Arc::from(row.as_slice())));
        }
        sets[idx].for_each_elem_dyn(span, &mut |elem| {
            row.push(elem);
            let res = Self::stream_cross_rec(sets, idx + 1, row, span, f);
            row.pop();
            res
        })
    }

    #[allow(clippy::too_many_lines)]
    fn for_each_lazy_elem(
        lazy: &LazySet,
        span: Span,
        f: &mut dyn FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        match lazy {
            LazySet::RecordSet(fields) => {
                for (_, set_val) in fields.iter() {
                    set_val.ensure_is_set(span)?;
                }
                if fields.is_empty() {
                    return f(Self::empty_seq());
                }
                let mut decl_fields: Vec<(StrId, &Self)> = Vec::with_capacity(fields.len());
                for (k, v) in fields.iter() {
                    if !decl_fields.iter().any(|(ek, _)| ek == k) {
                        decl_fields.push((*k, v));
                    }
                }
                for (_, set_val) in &decl_fields {
                    if set_val.is_empty_set_or_empty_cross() {
                        return Ok(true);
                    }
                    if !set_val.is_finite_or_empty_cross() {
                        break;
                    }
                }
                if decl_fields
                    .iter()
                    .all(|(_, s)| s.is_finite_or_empty_cross())
                    && decl_fields
                        .iter()
                        .any(|(_, s)| s.is_empty_set_or_empty_cross())
                {
                    return Ok(true);
                }
                let k = decl_fields.len();
                let mut sorted_indices: Vec<usize> = (0..k).collect();
                sorted_indices.sort_by_key(|&i| decl_fields[i].0);
                let mut row: Vec<(StrId, Self)> = sorted_indices
                    .iter()
                    .map(|&src| (decl_fields[src].0, Self::Bool(false)))
                    .collect();
                let mut inv_perm = vec![0usize; k];
                for (dst, &src) in sorted_indices.iter().enumerate() {
                    inv_perm[src] = dst;
                }
                Self::stream_record_set_rec(&decl_fields, &inv_perm, 0, &mut row, span, f)
            }
            LazySet::Cross(sets) => {
                for s in sets.iter() {
                    s.ensure_is_set(span)?;
                }
                if sets.is_empty() {
                    return f(Self::empty_seq());
                }
                for s in sets.iter() {
                    if s.is_empty_set_or_empty_cross() {
                        return Ok(true);
                    }
                    if !s.is_finite_or_empty_cross() {
                        break;
                    }
                }
                if sets.iter().all(Self::is_finite_or_empty_cross)
                    && sets.iter().any(Self::is_empty_set_or_empty_cross)
                {
                    return Ok(true);
                }
                let mut row = Vec::with_capacity(sets.len());
                Self::stream_cross_rec(sets, 0, &mut row, span, f)
            }
            LazySet::Intersect(parts) => {
                if parts
                    .iter()
                    .any(|p| matches!(p, Self::LazySet(l) if l.is_empty_cross()))
                {
                    return Ok(true);
                }
                let Some(idx) = parts
                    .iter()
                    .position(|p| p.is_finite() && !p.exceeds_enum_limit(span).unwrap_or(true))
                    .or_else(|| parts.iter().position(Self::is_finite))
                else {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Cannot enumerate intersection of infinite sets".to_owned(),
                        },
                        span,
                    ));
                };
                parts[idx].for_each_elem_dyn(span, &mut |cand| {
                    for (j, p) in parts.iter().enumerate() {
                        if j != idx && !p.contains_expr(&cand, span)? {
                            return Ok(true);
                        }
                    }
                    f(cand)
                })
            }
            LazySet::Diff(lhs, rhs) => {
                if Self::is_known_empty_diff(lhs, rhs, span, true)? {
                    return Ok(true);
                }
                lhs.for_each_elem_dyn(span, &mut |cand| {
                    if rhs.contains_expr(&cand, span)? {
                        Ok(true)
                    } else {
                        f(cand)
                    }
                })
            }
            LazySet::SetPred { base, pred } => {
                if !base.is_finite_or_empty_cross() {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Attempted to enumerate infinite set filter".to_owned(),
                        },
                        span,
                    ));
                }
                if base.is_empty_set_or_empty_cross() {
                    return Ok(true);
                }
                if let Some(res) = pred.const_pred_result(span) {
                    if !res? {
                        return Ok(true);
                    }
                    return Self::for_each_set_pred_base_elem(base, span, f);
                }
                Self::for_each_set_pred_base_elem(base, span, &mut |cand| {
                    if pred.pred_holds(&cand, span)? {
                        f(cand)
                    } else {
                        Ok(true)
                    }
                })
            }
            LazySet::FuncSet { domain, codomain } => {
                domain.ensure_is_set(span)?;
                codomain.ensure_is_set(span)?;
                if !domain.is_finite_or_empty_cross() || !codomain.is_finite_or_empty_cross() {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Attempted to enumerate function set over infinite set"
                                .to_owned(),
                        },
                        span,
                    ));
                }
                if domain.is_empty_set_or_empty_cross() {
                    return f(Self::empty_func());
                }
                if codomain.is_empty_set() {
                    return if Self::set_is_empty_stream(domain, span)? {
                        f(Self::empty_func())
                    } else {
                        Ok(true)
                    };
                }
                if domain.exceeds_enum_limit(span)? || codomain.exceeds_enum_limit(span)? {
                    let (dom, cod) = match Self::collect_funcset_dom_cod(domain, codomain, span)? {
                        FuncSetDomCod::Empty => return Ok(true),
                        FuncSetDomCod::EmptyDom => return f(Self::empty_func()),
                        FuncSetDomCod::ConstSingleton(c0) => {
                            return f(Self::make_const_lazy_func(domain.clone(), c0));
                        }
                        FuncSetDomCod::Pair(dom, cod) => (dom, cod),
                    };
                    return Self::emit_funcset_from_slices(&dom, &cod, span, f);
                }
                let dom = domain.enumerate_at(span)?;
                let cod = codomain.enumerate_at(span)?;
                if dom.is_empty() {
                    return f(Self::empty_func());
                }
                if cod.is_empty() {
                    return Ok(true);
                }
                Self::emit_funcset_from_slices(&dom, &cod, span, f)
            }
            LazySet::Subset(base) => Self::for_each_subset_elems(base, usize::MAX, span, f),
            LazySet::Union(parts) => {
                for p in parts.iter() {
                    p.ensure_is_set(span)?;
                }
                if !Self::union_allows_empty_cross_enum(parts, span) {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Attempted to enumerate infinite set".to_owned(),
                        },
                        span,
                    ));
                }
                let small_str_seq = parts.iter().any(Self::contains_str_or_seq)
                    && !parts
                        .iter()
                        .any(|p| p.exceeds_enum_limit(span).unwrap_or(true));
                if small_str_seq {
                    for elem in Self::enumerate_lazy(lazy, span)? {
                        if !f(elem)? {
                            return Ok(false);
                        }
                    }
                    return Ok(true);
                }
                Self::for_each_union_parts(parts, span, f)
            }
            _ => {
                for elem in Self::enumerate_lazy(lazy, span)? {
                    if !f(elem)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
    }

    fn union_allows_empty_cross_enum(parts: &[Self], span: Span) -> bool {
        parts.iter().all(Self::is_finite_or_empty_cross)
            && (parts
                .iter()
                .map(Self::count_empty_cross_parts)
                .sum::<usize>()
                >= 2
                || parts.iter().any(|p| {
                    p.allows_empty_cross_enum(span)
                        && !Self::set_is_empty_stream(p, span).unwrap_or(false)
                }))
    }

    fn for_each_union_parts(
        parts: &[Self],
        span: Span,
        f: &mut dyn FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        for (i, part) in parts.iter().enumerate() {
            if part.is_empty_set_or_empty_cross() {
                continue;
            }
            let has_non_empty_prev = parts[..i]
                .iter()
                .any(|prev| !prev.is_empty_set_or_empty_cross());
            let cont = if has_non_empty_prev {
                Self::for_each_union_part(part, span, &mut |cand| {
                    for prev in &parts[..i] {
                        if !prev.is_empty_set_or_empty_cross() && prev.contains_expr(&cand, span)? {
                            return Ok(true);
                        }
                    }
                    f(cand)
                })?
            } else {
                Self::for_each_union_part(part, span, f)?
            };
            if !cont {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn for_each_union_part(
        part: &Self,
        span: Span,
        f: &mut dyn FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        if let Self::LazySet(l) = part
            && let LazySet::Union(inner) = l.as_ref()
        {
            for p in inner.iter() {
                p.ensure_is_set(span)?;
            }
            if !inner.iter().all(Self::is_finite_or_empty_cross) {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Attempted to enumerate infinite set".to_owned(),
                    },
                    span,
                ));
            }
            return Self::for_each_union_parts(inner, span, f);
        }
        part.for_each_elem_dyn(span, f)
    }

    #[allow(clippy::too_many_lines)]
    fn for_each_set_pred_base_elem(
        base: &Self,
        span: Span,
        f: &mut dyn FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        if let Self::LazySet(l) = base {
            match l.as_ref() {
                LazySet::Subset(sub_base) => {
                    return Self::for_each_subset_elems(sub_base, usize::MAX, span, f);
                }
                LazySet::Union(parts) => {
                    for p in parts.iter() {
                        p.ensure_is_set(span)?;
                    }
                    if !parts.iter().all(Self::is_finite_or_empty_cross) {
                        return Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: "Attempted to enumerate infinite set".to_owned(),
                            },
                            span,
                        ));
                    }
                    for (i, part) in parts.iter().enumerate() {
                        if part.is_empty_set_or_empty_cross() {
                            continue;
                        }
                        let has_non_empty_prev = parts[..i]
                            .iter()
                            .any(|prev| !prev.is_empty_set_or_empty_cross());
                        let cont = if has_non_empty_prev {
                            Self::for_each_set_pred_base_elem(part, span, &mut |cand| {
                                for prev in &parts[..i] {
                                    if !prev.is_empty_set_or_empty_cross()
                                        && prev.contains_expr(&cand, span)?
                                    {
                                        return Ok(true);
                                    }
                                }
                                f(cand)
                            })?
                        } else {
                            Self::for_each_set_pred_base_elem(part, span, f)?
                        };
                        if !cont {
                            return Ok(false);
                        }
                    }
                    return Ok(true);
                }
                LazySet::Diff(lhs, rhs) => {
                    if Self::is_known_empty_diff(lhs, rhs, span, true)? {
                        return Ok(true);
                    }
                    if !lhs.is_finite() {
                        return Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: "Attempted to enumerate infinite set".to_owned(),
                            },
                            span,
                        ));
                    }
                    return Self::for_each_set_pred_base_elem(lhs, span, &mut |cand| {
                        if rhs.contains_expr(&cand, span)? {
                            Ok(true)
                        } else {
                            f(cand)
                        }
                    });
                }
                LazySet::Intersect(parts) => {
                    if parts
                        .iter()
                        .any(|p| matches!(p, Self::LazySet(l) if l.is_empty_cross()))
                    {
                        return Ok(true);
                    }
                    let Some(idx) = parts
                        .iter()
                        .position(|p| p.is_finite() && !p.exceeds_enum_limit(span).unwrap_or(true))
                        .or_else(|| parts.iter().position(Self::is_finite))
                    else {
                        return Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: "Cannot enumerate intersection of infinite sets"
                                    .to_owned(),
                            },
                            span,
                        ));
                    };
                    return Self::for_each_set_pred_base_elem(&parts[idx], span, &mut |cand| {
                        for (j, p) in parts.iter().enumerate() {
                            if j != idx && !p.contains_expr(&cand, span)? {
                                return Ok(true);
                            }
                        }
                        f(cand)
                    });
                }
                LazySet::SetPred { base: inner, pred } => {
                    if !inner.is_finite_or_empty_cross() {
                        return Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: "Attempted to enumerate infinite set filter".to_owned(),
                            },
                            span,
                        ));
                    }
                    if inner.is_empty_set_or_empty_cross() {
                        return Ok(true);
                    }
                    if let Some(res) = pred.const_pred_result(span) {
                        if !res? {
                            return Ok(true);
                        }
                        return Self::for_each_set_pred_base_elem(inner, span, f);
                    }
                    return Self::for_each_set_pred_base_elem(inner, span, &mut |cand| {
                        if pred.pred_holds(&cand, span)? {
                            f(cand)
                        } else {
                            Ok(true)
                        }
                    });
                }
                _ => {}
            }
        }
        base.for_each_elem_dyn(span, f)
    }

    fn stream_subset_k_rec(
        elems: &[Self],
        start: usize,
        remaining: usize,
        cur: &mut Vec<Self>,
        fast_sorted: bool,
        span: Span,
        f: &mut dyn FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        if remaining == 0 {
            let s = if cur.is_empty() {
                Self::AtomSet(0)
            } else if fast_sorted {
                Self::finish_sorted_unique_set(cur.clone())
            } else {
                Self::make_set(cur.clone(), span)?
            };
            return f(s);
        }
        let end = elems.len().saturating_sub(remaining);
        for i in start..=end {
            cur.push(elems[i].clone());
            let cont =
                Self::stream_subset_k_rec(elems, i + 1, remaining - 1, cur, fast_sorted, span, f)?;
            cur.pop();
            if !cont {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn emit_subset_from_sorted_elems(
        elems: &[Self],
        span: Span,
        f: &mut dyn FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        if elems.len() <= 20 {
            let count = 1u64 << elems.len();
            if elems.iter().all(|e| matches!(e, Self::Atom(a) if a.0 < 64)) {
                let mut bit_masks = [0u64; 64];
                for (bit, elem) in elems.iter().enumerate() {
                    if let Self::Atom(a) = elem {
                        bit_masks[bit] = 1u64 << a.0;
                    }
                }
                for mask in 0..count {
                    let mut atom_mask = 0u64;
                    for (bit, bmask) in bit_masks.iter().enumerate().take(elems.len()) {
                        if (mask & (1u64 << bit)) != 0 {
                            atom_mask |= *bmask;
                        }
                    }
                    if !f(Self::AtomSet(atom_mask))? {
                        return Ok(false);
                    }
                }
                return Ok(true);
            }
            let fast_sorted = !elems
                .iter()
                .any(|e| matches!(e, Self::Str(_) | Self::Seq(_)) || e.has_lazy_set());
            let mut subset = Vec::with_capacity(elems.len());
            for mask in 0..count {
                subset.clear();
                for (bit, elem) in elems.iter().enumerate() {
                    if (mask & (1u64 << bit)) != 0 {
                        subset.push(elem.clone());
                    }
                }
                let s = if subset.is_empty() {
                    Self::AtomSet(0)
                } else if fast_sorted {
                    Self::finish_sorted_unique_set(subset.clone())
                } else {
                    Self::make_set(subset.clone(), span)?
                };
                if !f(s)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        let fast_sorted = !elems
            .iter()
            .any(|e| matches!(e, Self::Str(_) | Self::Seq(_)) || e.has_lazy_set());
        let mut cur = Vec::with_capacity(elems.len());
        for k in 0..=elems.len() {
            if !Self::stream_subset_k_rec(elems, 0, k, &mut cur, fast_sorted, span, f)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn for_each_subset_elems(
        base: &Self,
        max_elems: usize,
        span: Span,
        f: &mut dyn FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        if !base.allows_empty_cross_enum(span) {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate SUBSET of infinite set".to_owned(),
                },
                span,
            ));
        }
        if base.exceeds_enum_limit(span)? {
            if !f(Self::empty_set())? {
                return Ok(false);
            }
            let mut cont = true;
            base.for_each_elem_dyn(span, &mut |el| {
                if !f(Self::make_set(vec![el], span)?)? {
                    cont = false;
                    return Ok(false);
                }
                Ok(true)
            })?;
            if !cont {
                return Ok(false);
            }
            let max_card = usize::try_from(MAX_LAZY_ENUM_GUARD).unwrap_or(usize::MAX);
            let Some(mut elems) = Self::try_collect_bounded_elems(base, max_card, span)? else {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: format!(
                            "Attempted to construct a set with too many elements (>{MAX_LAZY_ENUM_GUARD})."
                        ),
                    },
                    span,
                ));
            };
            elems.sort();
            elems.dedup();
            if elems.len() > max_elems {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: format!(
                            "SUBSET of set with > {max_elems} elements exceeds enumeration limit"
                        ),
                    },
                    span,
                ));
            }
            let fast_sorted = !elems
                .iter()
                .any(|e| matches!(e, Self::Str(_) | Self::Seq(_)) || e.has_lazy_set());
            let mut cur = Vec::with_capacity(elems.len());
            for k in 2..=elems.len() {
                if !Self::stream_subset_k_rec(&elems, 0, k, &mut cur, fast_sorted, span, f)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        let mut elems = base.enumerate_at(span)?;
        elems.sort();
        elems.dedup();
        if elems.len() > max_elems {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: format!(
                        "SUBSET of set with > {max_elems} elements exceeds enumeration limit"
                    ),
                },
                span,
            ));
        }
        Self::emit_subset_from_sorted_elems(&elems, span, f)
    }

    fn enumerate_func_set(domain: &Self, codomain: &Self, span: Span) -> EvalResult<Vec<Self>> {
        domain.ensure_is_set(span)?;
        codomain.ensure_is_set(span)?;
        if !domain.is_finite_or_empty_cross() || !codomain.is_finite_or_empty_cross() {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: "Attempted to enumerate function set over infinite set".to_owned(),
                },
                span,
            ));
        }
        if domain.is_empty_set_or_empty_cross() {
            return Ok(vec![Self::empty_func()]);
        }
        if codomain.is_empty_set() {
            return Ok(if Self::set_is_empty_stream(domain, span)? {
                vec![Self::empty_func()]
            } else {
                Vec::new()
            });
        }
        let max_card = usize::try_from(MAX_LAZY_ENUM_GUARD).unwrap_or(usize::MAX);
        let (dom, cod) = if domain.exceeds_enum_limit(span)? || codomain.exceeds_enum_limit(span)? {
            match Self::collect_funcset_dom_cod(domain, codomain, span)? {
                FuncSetDomCod::Empty => return Ok(Vec::new()),
                FuncSetDomCod::EmptyDom => return Ok(vec![Self::empty_func()]),
                FuncSetDomCod::ConstSingleton(c0) => {
                    return Ok(vec![Self::make_const_lazy_func(domain.clone(), c0)]);
                }
                FuncSetDomCod::Pair(dom, cod) => (dom, cod),
            }
        } else {
            let dom = domain.enumerate_at(span)?;
            let cod = codomain.enumerate_at(span)?;
            if dom.is_empty() {
                return Ok(vec![Self::empty_func()]);
            }
            if cod.is_empty() {
                return Ok(Vec::new());
            }
            if cod.len() >= 2
                && u32::try_from(dom.len())
                    .ok()
                    .and_then(|exp| cod.len().checked_pow(exp))
                    .is_none_or(|n| n > max_card)
            {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: format!(
                            "Attempted to construct a set with too many elements (>{max_card})."
                        ),
                    },
                    span,
                ));
            }
            (dom, cod)
        };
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

    fn emit_funcset_from_slices(
        dom: &[Self],
        cod: &[Self],
        span: Span,
        f: &mut dyn FnMut(Self) -> EvalResult<bool>,
    ) -> EvalResult<bool> {
        let is_seq_dom = dom
            .iter()
            .enumerate()
            .all(|(i, k)| *k == Self::Int(i64::try_from(i + 1).unwrap_or(i64::MAX)));
        let k = dom.len();
        let mut idxs = vec![0usize; k];
        if is_seq_dom {
            let mut vals = vec![cod[0].clone(); k];
            loop {
                if !f(Self::Seq(Arc::from(vals.as_slice())))? {
                    return Ok(false);
                }
                let mut d = k - 1;
                loop {
                    idxs[d] += 1;
                    if idxs[d] < cod.len() {
                        vals[d] = cod[idxs[d]].clone();
                        break;
                    }
                    if d == 0 {
                        return Ok(true);
                    }
                    idxs[d] = 0;
                    vals[d] = cod[0].clone();
                    d -= 1;
                }
            }
        }
        let mut pairs: Vec<(Self, Self)> = dom
            .iter()
            .map(|key| (key.clone(), cod[0].clone()))
            .collect();
        loop {
            if !f(Self::make_func(pairs.clone(), span)?)? {
                return Ok(false);
            }
            let mut d = k - 1;
            loop {
                idxs[d] += 1;
                if idxs[d] < cod.len() {
                    pairs[d].1 = cod[idxs[d]].clone();
                    break;
                }
                if d == 0 {
                    return Ok(true);
                }
                idxs[d] = 0;
                pairs[d].1 = cod[0].clone();
                d -= 1;
            }
        }
    }

    fn collect_funcset_dom_cod(
        domain: &Self,
        codomain: &Self,
        span: Span,
    ) -> EvalResult<FuncSetDomCod> {
        if Self::set_is_empty_stream(domain, span)? {
            return Ok(FuncSetDomCod::EmptyDom);
        }
        let mut cod_head: Vec<Self> = Vec::with_capacity(2);
        Self::for_each_set_pred_base_elem(codomain, span, &mut |v| {
            cod_head.push(v);
            Ok(cod_head.len() < 2)
        })?;
        if cod_head.is_empty() {
            return Ok(FuncSetDomCod::Empty);
        }
        if cod_head.len() == 1 {
            let c0 = cod_head.into_iter().next().expect("len == 1");
            if domain.exceeds_enum_limit(span)? {
                return Ok(FuncSetDomCod::ConstSingleton(c0));
            }
            let dom = domain.enumerate_at(span)?;
            if dom.is_empty() {
                return Ok(FuncSetDomCod::EmptyDom);
            }
            return Ok(FuncSetDomCod::Pair(dom, vec![c0]));
        }
        let max_card_u128 = MAX_LAZY_ENUM_GUARD;
        let max_card = usize::try_from(max_card_u128).unwrap_or(usize::MAX);
        let max_d = Self::max_dom_for_cod_len(2, max_card_u128);
        let too_many = || {
            EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: format!(
                        "Attempted to construct a set with too many elements (>{max_card})."
                    ),
                },
                span,
            )
        };
        let dom = if domain.exceeds_enum_limit(span)? {
            let Some(dom_vec) = Self::try_collect_bounded_elems(domain, max_d, span)? else {
                return Err(too_many());
            };
            dom_vec
        } else {
            let dom_vec = domain.enumerate_at(span)?;
            if dom_vec.len() > max_d {
                return Err(too_many());
            }
            dom_vec
        };
        if dom.is_empty() {
            return Ok(FuncSetDomCod::EmptyDom);
        }
        let max_c = Self::max_cod_for_dom_len(dom.len(), max_card_u128);
        let cod = if codomain.exceeds_enum_limit(span)? {
            let Some(cod_vec) = Self::try_collect_bounded_elems(codomain, max_c, span)? else {
                return Err(too_many());
            };
            cod_vec
        } else {
            let cod_vec = codomain.enumerate_at(span)?;
            if cod_vec.len() > max_c {
                return Err(too_many());
            }
            cod_vec
        };
        if cod.is_empty() {
            return Ok(FuncSetDomCod::Empty);
        }
        Ok(FuncSetDomCod::Pair(dom, cod))
    }

    fn enumerate_record_set(fields: &[(StrId, Self)], span: Span) -> EvalResult<Vec<Self>> {
        for (_, set_val) in fields {
            set_val.ensure_is_set(span)?;
        }
        if fields.is_empty() {
            return Ok(vec![Self::empty_seq()]);
        }
        let max_card = usize::try_from(MAX_LAZY_ENUM_GUARD).unwrap_or(usize::MAX);
        let known_field_len = |v: &Self| -> Option<usize> {
            match v {
                Self::AtomSet(m) => Some(m.count_ones() as usize),
                Self::IntRange(lo, hi) if hi >= lo => Some(
                    usize::try_from(i128::from(*hi) - i128::from(*lo) + 1).unwrap_or(usize::MAX),
                ),
                Self::IntRange(_, _) => Some(0),
                Self::Set(items) => Some(items.len()),
                _ => None,
            }
        };
        let mut acc: Vec<Vec<(StrId, Self)>> = vec![Vec::with_capacity(fields.len())];
        for (idx, (field_id, set_val)) in fields.iter().enumerate() {
            if let Some(len) = known_field_len(set_val) {
                if len == 0 {
                    return Ok(Vec::new());
                }
                let prod = acc.len().saturating_mul(len);
                if prod > max_card
                    && !fields[idx + 1..]
                        .iter()
                        .any(|(_, s)| s.is_empty_set_or_empty_cross())
                {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: format!(
                                "Attempted to construct a set with too many elements (>{max_card})."
                            ),
                        },
                        span,
                    ));
                }
            }
            let elems = set_val.enumerate_at(span)?;
            if elems.is_empty() {
                return Ok(Vec::new());
            }
            let prod = acc.len().saturating_mul(elems.len());
            if prod > max_card {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: format!(
                            "Attempted to construct a set with too many elements (>{max_card})."
                        ),
                    },
                    span,
                ));
            }
            let mut next = Vec::with_capacity(prod);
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
        if !base.allows_empty_cross_enum(span) {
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
            out.push(Self::make_set_unchecked(subset));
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
        let Some(idx) = parts
            .iter()
            .position(|p| p.is_finite() && !p.exceeds_enum_limit(span).unwrap_or(true))
            .or_else(|| parts.iter().position(Self::is_finite))
        else {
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
                if j != idx && !p.contains_expr(&cand, span)? {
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
        let max_card = usize::try_from(MAX_LAZY_ENUM_GUARD).unwrap_or(usize::MAX);
        let known_set_len = |v: &Self| -> Option<usize> {
            match v {
                Self::AtomSet(m) => Some(m.count_ones() as usize),
                Self::IntRange(lo, hi) if hi >= lo => Some(
                    usize::try_from(i128::from(*hi) - i128::from(*lo) + 1).unwrap_or(usize::MAX),
                ),
                Self::IntRange(_, _) => Some(0),
                Self::Set(items) => Some(items.len()),
                _ => None,
            }
        };
        let mut acc: Vec<Vec<Self>> = vec![Vec::with_capacity(sets.len())];
        for (idx, s) in sets.iter().enumerate() {
            if let Some(len) = known_set_len(s) {
                if len == 0 {
                    return Ok(Vec::new());
                }
                let prod = acc.len().saturating_mul(len);
                if prod > max_card
                    && !sets[idx + 1..]
                        .iter()
                        .any(Self::is_empty_set_or_empty_cross)
                {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: format!(
                                "Attempted to construct a set with too many elements (>{max_card})."
                            ),
                        },
                        span,
                    ));
                }
            }
            let elems = s.enumerate_at(span)?;
            if elems.is_empty() {
                return Ok(Vec::new());
            }
            let prod = acc.len().saturating_mul(elems.len());
            if prod > max_card {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: format!(
                            "Attempted to construct a set with too many elements (>{max_card})."
                        ),
                    },
                    span,
                ));
            }
            let mut next = Vec::with_capacity(prod);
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
    #[allow(clippy::too_many_lines)]
    pub fn apply(&self, key: &Self, span: Span) -> EvalResult<Self> {
        match self {
            Self::Seq(items) => {
                let Self::Int(idx) = key else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Sequence index must be an integer".to_owned(),
                        },
                        span,
                    )
                    .with_next_spec_eval());
                };
                let Some(pos) = idx.checked_sub(1).and_then(|v| usize::try_from(v).ok()) else {
                    return Err(EvalError::new(
                        EvalErrorKind::IndexOutOfBounds {
                            index: *idx,
                            len: items.len(),
                        },
                        span,
                    )
                    .with_next_spec_eval());
                };
                let Some(val) = items.get(pos) else {
                    return Err(EvalError::new(
                        EvalErrorKind::IndexOutOfBounds {
                            index: *idx,
                            len: items.len(),
                        },
                        span,
                    )
                    .with_next_spec_eval());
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
                    )
                    .with_next_spec_eval());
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
                    )
                    .with_next_spec_eval());
                };
                match entries.binary_search_by_key(aid, |(k, _)| *k) {
                    Ok(idx) => Ok(entries[idx].1.clone()),
                    Err(_) => Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Atom key not in function domain".to_owned(),
                        },
                        span,
                    )
                    .with_next_spec_eval()),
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
                    if found.is_none() && matches!(key, Self::Str(_)) {
                        for (k, v) in entries.iter() {
                            if matches!(k, Self::Seq(_))
                                && k.tla_expr_eq(key, span)
                                    .map_err(EvalError::with_next_spec_eval)?
                            {
                                found = Some(v.clone());
                                break;
                            }
                        }
                    }
                    if found.is_none()
                        && matches!(key, Self::Seq(_))
                        && entries.iter().any(|(k, _)| matches!(k, Self::Str(_)))
                    {
                        return Err(EvalError::new(
                            EvalErrorKind::TypeError {
                                message: "Attempted to check equality of string with non-string."
                                    .to_owned(),
                            },
                            span,
                        )
                        .with_next_spec_eval());
                    }
                    return found.ok_or_else(|| {
                        EvalError::new(
                            EvalErrorKind::EvalFailure {
                                message: "Key not in function domain".to_owned(),
                            },
                            span,
                        )
                        .with_next_spec_eval()
                    });
                }
                if matches!(key, Self::Seq(_))
                    && entries.iter().any(|(k, _)| matches!(k, Self::Str(_)))
                {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Attempted to check equality of string with non-string."
                                .to_owned(),
                        },
                        span,
                    )
                    .with_next_spec_eval());
                }
                if let Ok(idx) = entries.binary_search_by(|(k, _)| k.cmp(key)) {
                    Ok(entries[idx].1.clone())
                } else {
                    if matches!(key, Self::Str(_)) {
                        for (k, v) in entries.iter() {
                            if matches!(k, Self::Seq(_))
                                && k.tla_expr_eq(key, span)
                                    .map_err(EvalError::with_next_spec_eval)?
                            {
                                return Ok(v.clone());
                            }
                        }
                    }
                    Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Key not in function domain".to_owned(),
                        },
                        span,
                    )
                    .with_next_spec_eval())
                }
            }
            Self::LazyFunc(lf) => Self::apply_lazy_func(lf, key, span),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Attempted to index a non-function value".to_owned(),
                },
                span,
            )
            .with_next_spec_eval()),
        }
    }

    fn apply_lazy_func(lf: &LazyFunc, key: &Self, span: Span) -> EvalResult<Self> {
        Self::apply_lazy_func_inner(lf, key, span, true)
    }

    fn apply_lazy_func_for_eq(
        lf: &LazyFunc,
        whole: &Self,
        key: &Self,
        span: Span,
    ) -> EvalResult<Self> {
        if lf.overrides.is_empty()
            && let Some(mat) = lf.cache.get_materialized()
        {
            return mat.apply(key, span);
        }
        let canon_key = if key.has_lazy_set() {
            key.canonicalize_finite_lazy_sets_preserving_unenum_funcs(span)?
        } else {
            key.clone()
        };
        if !lf.overrides.is_empty() {
            for (k, v) in lf.overrides.iter().rev() {
                if k.tla_expr_eq(&canon_key, span)
                    .map_err(EvalError::with_next_spec_eval)?
                {
                    return Ok(v.clone());
                }
            }
        }
        if lf.cache.has_cached()
            && let Some(val) = lf.cache.get_cached(&canon_key)
        {
            return Ok(val);
        }
        let tag = lf.eval.identity_tag();
        let is_cycle = ACTIVE_LAZY_FUNC_KEYS.with(|cell| {
            cell.borrow()
                .iter()
                .any(|(t, k)| *t == tag && k == &canon_key)
        });
        if is_cycle {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Recursive function evaluation encountered a cycle".to_owned(),
                },
                span,
            )
            .with_next_spec_eval());
        }
        ACTIVE_LAZY_FUNC_KEYS.with(|cell| {
            cell.borrow_mut().push((tag, canon_key.clone()));
        });
        let _guard = LazyActiveGuard;
        let _ = whole;
        lf.eval.eval_at(&canon_key, span)
    }

    fn apply_lazy_func_inner(
        lf: &LazyFunc,
        key: &Self,
        span: Span,
        check_dom_and_norm_union: bool,
    ) -> EvalResult<Self> {
        if lf.overrides.is_empty()
            && let Some(mat) = lf.cache.get_materialized()
        {
            return mat.apply(key, span);
        }
        let canon_key = if key.has_lazy_set() {
            key.canonicalize_finite_lazy_sets_preserving_unenum_funcs(span)?
        } else {
            key.clone()
        };
        for (k, v) in lf.overrides.iter().rev() {
            if k.tla_expr_eq(&canon_key, span)
                .map_err(EvalError::with_next_spec_eval)?
            {
                return Ok(v.clone());
            }
        }
        if check_dom_and_norm_union {
            let dom = lf.eval.domain();
            let in_dom = dom
                .contains_expr(&canon_key, span)
                .map_err(EvalError::with_next_spec_eval)?;
            if !in_dom {
                return Err(EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "Key not in function domain".to_owned(),
                    },
                    span,
                )
                .with_next_spec_eval());
            }
            if let Self::LazySet(l) = dom
                && let LazySet::Union(parts) = l.as_ref()
            {
                for part in parts.iter().skip(1) {
                    part.ensure_union_rhs_unnorm_normalized(span)
                        .map_err(EvalError::with_next_spec_eval)?;
                }
            }
        }
        if let Some(val) = lf.cache.get_cached(&canon_key) {
            return Ok(val);
        }
        let tag = lf.eval.identity_tag();
        let is_cycle = ACTIVE_LAZY_FUNC_KEYS.with(|cell| {
            cell.borrow()
                .iter()
                .any(|(t, k)| *t == tag && k == &canon_key)
        });
        if is_cycle {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Recursive function evaluation encountered a cycle".to_owned(),
                },
                span,
            )
            .with_next_spec_eval());
        }
        ACTIVE_LAZY_FUNC_KEYS.with(|cell| {
            cell.borrow_mut().push((tag, canon_key.clone()));
        });
        let _guard = LazyActiveGuard;
        let val = lf.eval.eval_at(&canon_key, span)?;
        lf.cache.insert_cached(canon_key, val.clone());
        Ok(val)
    }

    fn eval_lazy_base_for_except(lf: &LazyFunc, canon_key: &Self, span: Span) -> Option<Self> {
        if let Some(cached) = lf.cache.get_cached(canon_key) {
            return Some(cached);
        }
        let tag = lf.eval.identity_tag();
        let is_cycle = ACTIVE_LAZY_FUNC_KEYS.with(|cell| {
            cell.borrow()
                .iter()
                .any(|(t, k)| *t == tag && k == canon_key)
        });
        if is_cycle {
            return None;
        }
        ACTIVE_LAZY_FUNC_KEYS.with(|cell| {
            cell.borrow_mut().push((tag, canon_key.clone()));
        });
        let _guard = LazyActiveGuard;
        let val = lf.eval.eval_at(canon_key, span).ok()?;
        lf.cache.insert_cached(canon_key.clone(), val.clone());
        Some(val)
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
                )
                .with_next_spec_eval()),
            },
            Self::Seq(items) if items.is_empty() => Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Field not present in empty record".to_owned(),
                },
                span,
            )
            .with_next_spec_eval()),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Attempted field access on non-record value".to_owned(),
                },
                span,
            )
            .with_next_spec_eval()),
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
                Self::make_set_enum(keys, span)
            }
            Self::AtomFunc(entries) => {
                let keys = entries.iter().map(|(k, _)| Self::Atom(*k)).collect();
                Self::make_set(keys, span)
            }
            Self::Func(entries) => {
                if Self::func_entries_have_str_and_seq(entries) {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Attempted to compare string with non-string.".to_owned(),
                        },
                        span,
                    ));
                }
                Self::ensure_sorted_func_keys_expr_comparable(entries, span)?;
                let keys = entries.iter().map(|(k, _)| k.clone()).collect();
                Self::make_set_enum(keys, span)
            }
            Self::LazyFunc(lf) => {
                if lf.overrides.is_empty() {
                    if let Some(mat) = lf.cache.get_materialized() {
                        return mat.domain(span);
                    }
                    let dom = lf.eval.domain();
                    let should_mat = dom.allows_empty_cross_enum(span)
                        && !dom.exceeds_enum_limit(span)?
                        && match dom {
                            Self::LazySet(l) => match l.as_ref() {
                                LazySet::Union(_) => true,
                                LazySet::Unnorm { items, .. } => {
                                    items.len() <= 4096
                                        && items.iter().any(|it| matches!(it, Self::Seq(_)))
                                }
                                _ => false,
                            },
                            Self::Set(items) => {
                                items.len() <= 4096
                                    && items.iter().any(|it| matches!(it, Self::Seq(_)))
                            }
                            _ => false,
                        };
                    if should_mat {
                        let mat = self.to_canonical_func(span)?;
                        lf.cache.set_materialized(mat.clone());
                        return mat.domain(span);
                    }
                }
                Ok(lf.eval.domain().clone())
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
    #[allow(clippy::too_many_lines)]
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
                let canon_key =
                    key_val.canonicalize_finite_lazy_sets_preserving_unenum_funcs(span)?;
                if matches!(canon_key, Self::Seq(_))
                    && entries.iter().any(|(k, _)| matches!(k, Self::Str(_)))
                {
                    Self::reject_infinite_except_key(&canon_key, !entries.is_empty(), span)?;
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Attempted to check equality of string with non-string."
                                .to_owned(),
                        },
                        span,
                    ));
                }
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
                    if found.is_none() && matches!(canon_key, Self::Str(_)) {
                        for (k, _) in entries.iter() {
                            if matches!(k, Self::Seq(_)) && k.tla_expr_eq(&canon_key, span)? {
                                return Err(EvalError::new(
                                    EvalErrorKind::TypeError {
                                        message: "Attempted to apply EXCEPT with string key to non-lambda function over sequence keys.".to_owned(),
                                    },
                                    span,
                                )
                                .with_next_spec_eval());
                            }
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
            Self::LazyFunc(lf) => {
                if lf.overrides.is_empty()
                    && let Some(mat) = lf.cache.get_materialized()
                {
                    return mat.except_at(path, new_val_fn, span);
                }
                for (k, _) in lf.overrides.iter() {
                    let _ = k.tla_expr_eq(&key_val, span)?;
                }
                let dom = lf.eval.domain();
                let in_dom = dom.contains_expr(&key_val, span)?;
                if !in_dom {
                    Self::reject_infinite_except_key(&key_val, !dom.is_empty_set(), span)?;
                    return Ok(self.clone());
                }
                let canon_key =
                    key_val.canonicalize_finite_lazy_sets_preserving_unenum_funcs(span)?;
                let old_val = self.apply(&canon_key, span)?;
                let updated = old_val.except_at(tail, new_val_fn, span)?;
                let mut new_ov = Vec::with_capacity(lf.overrides.len() + 1);
                let mut had_prev_override = false;
                for (k, v) in lf.overrides.iter() {
                    if k.tla_expr_eq(&canon_key, span)? {
                        had_prev_override = true;
                    } else {
                        new_ov.push((k.clone(), v.clone()));
                    }
                }
                let is_noop = if lf.eval.is_pure_deterministic() {
                    let base_val = if had_prev_override {
                        Self::eval_lazy_base_for_except(lf, &canon_key, span)
                    } else {
                        Some(old_val)
                    };
                    base_val.is_some_and(|bv| updated == bv)
                } else {
                    false
                };
                if !is_noop {
                    new_ov.push((canon_key, updated));
                }
                new_ov.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
                Ok(Self::LazyFunc(Arc::new(LazyFunc {
                    eval: Arc::clone(&lf.eval),
                    overrides: Arc::new(new_ov),
                    cache: Arc::clone(&lf.cache),
                })))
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
        match (self, other) {
            (Self::AtomFunc(a), Self::AtomFunc(b)) => {
                let mut map: BTreeMap<AtomId, Self> = BTreeMap::new();
                for (k, v) in b.iter() {
                    map.insert(*k, v.clone());
                }
                for (k, v) in a.iter() {
                    map.insert(*k, v.clone());
                }
                let entries: Vec<(AtomId, Self)> = map.into_iter().collect();
                return Ok(Self::AtomFunc(Arc::from(entries)));
            }
            (Self::Record(a), Self::Record(b)) => {
                let mut map: BTreeMap<StrId, Self> = BTreeMap::new();
                for (k, v) in b.iter() {
                    map.insert(*k, v.clone());
                }
                for (k, v) in a.iter() {
                    map.insert(*k, v.clone());
                }
                let fields: Vec<(StrId, Self)> = map.into_iter().collect();
                return Ok(Self::Record(Arc::from(fields)));
            }
            _ => {}
        }
        let mut self_pairs = self.to_func_pairs(span)?;
        let mut other_pairs = other.to_func_pairs(span)?;
        for (k, _) in &mut self_pairs {
            if k.has_lazy_set() {
                *k = k.canonicalize_finite_lazy_sets_preserving_unenum_funcs(span)?;
            }
        }
        for (k, _) in &mut other_pairs {
            if k.has_lazy_set() {
                *k = k.canonicalize_finite_lazy_sets_preserving_unenum_funcs(span)?;
            }
        }
        let mut merged = Vec::with_capacity(self_pairs.len() + other_pairs.len());
        for (ko, vo) in other_pairs {
            let mut dup = false;
            for (ks, _) in &self_pairs {
                if ko.tla_expr_eq(ks, span)? {
                    dup = true;
                    break;
                }
            }
            if !dup {
                merged.push((ko, vo));
            }
        }
        merged.extend(self_pairs);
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
            Self::LazyFunc(_) => self.to_canonical_func(span)?.to_func_pairs(span),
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
    #[allow(clippy::too_many_lines)]
    pub fn permute(&self, perm: &Perm) -> Self {
        if perm.is_identity() {
            return self.clone();
        }
        match self {
            Self::Bool(_)
            | Self::Int(_)
            | Self::Real(_, _)
            | Self::Infinity(_)
            | Self::Str(_)
            | Self::IntRange(_, _) => self.clone(),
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
                    LazySet::SetPred { base, pred } => LazySet::SetPred {
                        base: base.permute(perm),
                        pred: pred.permute(perm).unwrap_or_else(|| Arc::clone(pred)),
                    },
                    LazySet::Unnorm { items, normalized } => {
                        let flag = new_unnorm_flag();
                        if normalized.is_normalized() {
                            flag.mark_normalized();
                        }
                        LazySet::unnorm_with_flag(
                            items.iter().map(|v| v.permute(perm)).collect::<Vec<_>>(),
                            flag,
                        )
                    }
                };
                Self::LazySet(Arc::new(mapped))
            }
            Self::LazyFunc(lf) => {
                if !lf
                    .eval
                    .domain()
                    .exceeds_enum_limit(Span::default())
                    .unwrap_or(true)
                    && let Ok(canon) = self.to_canonical_func(Span::default())
                {
                    return canon.permute(perm);
                }
                let mapped_eval = lf
                    .eval
                    .permute(perm)
                    .unwrap_or_else(|| Arc::clone(&lf.eval));
                let mut mapped_ov: Vec<(Self, Self)> = lf
                    .overrides
                    .iter()
                    .map(|(k, v)| (k.permute(perm), v.permute(perm)))
                    .collect();
                mapped_ov.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
                let new_lf = Arc::new(LazyFunc {
                    eval: mapped_eval,
                    overrides: Arc::new(mapped_ov),
                    cache: Arc::new(MutexLazyCache::default()),
                });
                new_lf.eval.bind_self_func(&new_lf);
                Self::LazyFunc(new_lf)
            }
        }
    }

    /// Formats the value in standard TLA+ / TLC syntax (defaulting to expanded small sets).
    #[must_use]
    pub fn format_tla(&self, intern: &InternTable) -> String {
        self.format_tla_with_terse(intern, false)
    }

    /// Formats the value in standard TLA+ / TLC syntax, respecting `-terse` when `terse == true`.
    #[must_use]
    pub fn format_tla_with_terse(&self, intern: &InternTable, terse: bool) -> String {
        match self {
            Self::Bool(b) => if *b { "TRUE" } else { "FALSE" }.to_owned(),
            Self::Int(n) => n.to_string(),
            Self::Real(n, d) => format!("{n}/{d}"),
            Self::Infinity(neg) => if *neg { "-Infinity" } else { "Infinity" }.to_owned(),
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
                let parts: Vec<String> = items
                    .iter()
                    .map(|v| v.format_tla_with_terse(intern, terse))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
            Self::Seq(items) => {
                let parts: Vec<String> = items
                    .iter()
                    .map(|v| v.format_tla_with_terse(intern, terse))
                    .collect();
                format!("<<{}>>", parts.join(", "))
            }
            Self::Record(fields) => {
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(k, v)| {
                        format!(
                            "{} |-> {}",
                            intern.get_str(*k),
                            v.format_tla_with_terse(intern, terse)
                        )
                    })
                    .collect();
                format!("[{}]", parts.join(", "))
            }
            Self::AtomFunc(entries) => {
                let parts: Vec<String> = entries
                    .iter()
                    .map(|(k, v)| {
                        format!(
                            "({} :> {})",
                            intern.get_atom(*k),
                            v.format_tla_with_terse(intern, terse)
                        )
                    })
                    .collect();
                parts.join(" @@ ")
            }
            Self::Func(entries) => {
                if entries.is_empty() {
                    return "<<>>".to_owned();
                }
                let parts: Vec<String> = entries
                    .iter()
                    .map(|(k, v)| {
                        format!(
                            "({} :> {})",
                            k.format_tla_with_terse(intern, terse),
                            v.format_tla_with_terse(intern, terse)
                        )
                    })
                    .collect();
                parts.join(" @@ ")
            }
            Self::LazySet(lazy) => Self::format_lazy_set_tla(lazy, intern, terse),
            Self::LazyFunc(lf) => self.to_canonical_func(Span::default()).map_or_else(
                |_| {
                    format!(
                        "[<lazy function over {}>]",
                        lf.eval.domain().format_tla_with_terse(intern, terse)
                    )
                },
                |c| c.format_tla_with_terse(intern, terse),
            ),
        }
    }

    /// Formats the value in standard TLA+ / TLC syntax, respecting `-terse` when `terse == true`
    /// and failing with [`EvalErrorKind::InfiniteSet`] when `!terse` requires enumerating an
    /// infinite/unenumerable composite lazy set (such as `[Nat -> {1, 2}]`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] when `!terse` and a non-builtin lazy set cannot
    /// be enumerated.
    pub fn try_format_tla_with_terse(
        &self,
        intern: &InternTable,
        terse: bool,
        span: Span,
    ) -> EvalResult<String> {
        match self {
            Self::Bool(_)
            | Self::Int(_)
            | Self::Real(_, _)
            | Self::Infinity(_)
            | Self::Str(_)
            | Self::Atom(_)
            | Self::AtomSet(_)
            | Self::IntRange(_, _) => Ok(self.format_tla_with_terse(intern, terse)),
            Self::Set(items) => {
                let mut parts = Vec::with_capacity(items.len());
                for v in items.iter() {
                    parts.push(v.try_format_tla_with_terse(intern, terse, span)?);
                }
                Ok(format!("{{{}}}", parts.join(", ")))
            }
            Self::Seq(items) => {
                let mut parts = Vec::with_capacity(items.len());
                for v in items.iter() {
                    parts.push(v.try_format_tla_with_terse(intern, terse, span)?);
                }
                Ok(format!("<<{}>>", parts.join(", ")))
            }
            Self::Record(fields) => {
                let mut parts = Vec::with_capacity(fields.len());
                for (k, v) in fields.iter() {
                    parts.push(format!(
                        "{} |-> {}",
                        intern.get_str(*k),
                        v.try_format_tla_with_terse(intern, terse, span)?
                    ));
                }
                Ok(format!("[{}]", parts.join(", ")))
            }
            Self::AtomFunc(entries) => {
                let mut parts = Vec::with_capacity(entries.len());
                for (k, v) in entries.iter() {
                    parts.push(format!(
                        "({} :> {})",
                        intern.get_atom(*k),
                        v.try_format_tla_with_terse(intern, terse, span)?
                    ));
                }
                Ok(parts.join(" @@ "))
            }
            Self::Func(entries) => {
                if entries.is_empty() {
                    return Ok("<<>>".to_owned());
                }
                let mut parts = Vec::with_capacity(entries.len());
                for (k, v) in entries.iter() {
                    parts.push(format!(
                        "({} :> {})",
                        k.try_format_tla_with_terse(intern, terse, span)?,
                        v.try_format_tla_with_terse(intern, terse, span)?
                    ));
                }
                Ok(parts.join(" @@ "))
            }
            Self::LazySet(lazy) => {
                self.try_format_lazy_set_tla_with_terse(lazy, intern, terse, span)
            }
            Self::LazyFunc(lf) => match self.to_canonical_func(span) {
                Ok(canon) => canon.try_format_tla_with_terse(intern, terse, span),
                Err(err) if matches!(err.kind, EvalErrorKind::TypeError { .. }) => Err(err),
                Err(_) => Ok(format!(
                    "[<lazy function over {}>]",
                    lf.eval
                        .domain()
                        .try_format_tla_with_terse(intern, terse, span)?
                )),
            },
        }
    }

    fn try_format_lazy_set_tla_with_terse(
        &self,
        lazy: &LazySet,
        intern: &InternTable,
        terse: bool,
        span: Span,
    ) -> EvalResult<String> {
        match lazy {
            LazySet::Builtin(BuiltinSet::Nat) => Ok("Nat".to_owned()),
            LazySet::Builtin(BuiltinSet::Int) => Ok("Int".to_owned()),
            LazySet::Builtin(BuiltinSet::Str) => Ok("STRING".to_owned()),
            LazySet::Builtin(BuiltinSet::Real) => Ok("Real".to_owned()),
            LazySet::Builtin(BuiltinSet::Any) => Ok("ANY".to_owned()),
            LazySet::Unnorm { items, normalized } => {
                let canon = Self::normalize_unnorm_slice(items, span)?;
                normalized.mark_normalized();
                Self::Set(Arc::from(canon)).try_format_tla_with_terse(intern, terse, span)
            }
            _ if terse => match lazy {
                LazySet::Seq(s) => Ok(format!(
                    "Seq({})",
                    s.try_format_tla_with_terse(intern, true, span)?
                )),
                LazySet::SetPred { .. } => Ok("<set filter>".to_owned()),
                LazySet::Subset(base) => Ok(format!(
                    "SUBSET {}",
                    base.try_format_tla_with_terse(intern, true, span)?
                )),
                LazySet::FuncSet { domain, codomain } => Ok(format!(
                    "[{} -> {}]",
                    domain.try_format_tla_with_terse(intern, true, span)?,
                    codomain.try_format_tla_with_terse(intern, true, span)?
                )),
                LazySet::RecordSet(fields) => {
                    let mut parts = Vec::with_capacity(fields.len());
                    for (k, v) in fields.iter() {
                        parts.push(format!(
                            "{} : {}",
                            intern.get_str(*k),
                            v.try_format_tla_with_terse(intern, true, span)?
                        ));
                    }
                    Ok(format!("[{}]", parts.join(", ")))
                }
                LazySet::Cross(parts) => {
                    let mut out = Vec::with_capacity(parts.len());
                    for p in parts.iter() {
                        out.push(p.try_format_tla_with_terse(intern, true, span)?);
                    }
                    Ok(out.join(" \\X "))
                }
                LazySet::Union(parts) => {
                    let mut out = Vec::with_capacity(parts.len());
                    for p in parts.iter() {
                        out.push(p.try_format_tla_with_terse(intern, true, span)?);
                    }
                    Ok(out.join(" \\cup "))
                }
                LazySet::Intersect(parts) => {
                    let mut out = Vec::with_capacity(parts.len());
                    for p in parts.iter() {
                        out.push(p.try_format_tla_with_terse(intern, true, span)?);
                    }
                    Ok(out.join(" \\cap "))
                }
                LazySet::Diff(lhs, rhs) => Ok(format!(
                    "{} \\ {}",
                    lhs.try_format_tla_with_terse(intern, true, span)?,
                    rhs.try_format_tla_with_terse(intern, true, span)?
                )),
                LazySet::Builtin(_) | LazySet::Unnorm { .. } => unreachable!(),
            },
            _ => {
                let canon = self.to_canonical_with_span(span)?;
                if matches!(canon, Self::LazySet(_)) {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Attempted to enumerate infinite set".to_owned(),
                        },
                        span,
                    ));
                }
                canon.try_format_tla_with_terse(intern, false, span)
            }
        }
    }

    fn format_lazy_set_tla(lazy: &LazySet, intern: &InternTable, terse: bool) -> String {
        if !terse {
            match lazy {
                LazySet::Subset(base)
                    if base.is_finite()
                        && base.cardinality(Span::default()).is_ok_and(|c| c < 7) =>
                {
                    if let Ok(canon) = Self::LazySet(Arc::new(lazy.clone()))
                        .to_canonical_with_span(Span::default())
                        && !matches!(canon, Self::LazySet(_))
                    {
                        return canon.format_tla_with_terse(intern, terse);
                    }
                }
                LazySet::FuncSet { .. }
                | LazySet::RecordSet(_)
                | LazySet::Cross(_)
                | LazySet::Union(_)
                | LazySet::Intersect(_)
                | LazySet::Diff(_, _)
                    if lazy.is_finite()
                        && Self::LazySet(Arc::new(lazy.clone()))
                            .exact_cardinality_u128(Span::default())
                            .is_ok_and(|n| n <= 64) =>
                {
                    if let Ok(canon) = Self::LazySet(Arc::new(lazy.clone()))
                        .to_canonical_with_span(Span::default())
                        && !matches!(canon, Self::LazySet(_))
                    {
                        return canon.format_tla_with_terse(intern, terse);
                    }
                }
                _ => {}
            }
        }
        match lazy {
            LazySet::Builtin(BuiltinSet::Nat) => "Nat".to_owned(),
            LazySet::Builtin(BuiltinSet::Int) => "Int".to_owned(),
            LazySet::Builtin(BuiltinSet::Str) => "STRING".to_owned(),
            LazySet::Builtin(BuiltinSet::Real) => "Real".to_owned(),
            LazySet::Builtin(BuiltinSet::Any) => "ANY".to_owned(),
            LazySet::Seq(s) => format!("Seq({})", s.format_tla_with_terse(intern, terse)),
            LazySet::SetPred { .. } => "<set filter>".to_owned(),
            LazySet::Subset(base) => {
                format!("SUBSET {}", base.format_tla_with_terse(intern, terse))
            }
            LazySet::FuncSet { domain, codomain } => format!(
                "[{} -> {}]",
                domain.format_tla_with_terse(intern, terse),
                codomain.format_tla_with_terse(intern, terse)
            ),
            LazySet::RecordSet(fields) => {
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(k, v)| {
                        format!(
                            "{} : {}",
                            intern.get_str(*k),
                            v.format_tla_with_terse(intern, terse)
                        )
                    })
                    .collect();
                format!("[{}]", parts.join(", "))
            }
            LazySet::Cross(parts) => parts
                .iter()
                .map(|p| p.format_tla_with_terse(intern, terse))
                .collect::<Vec<_>>()
                .join(" \\X "),
            LazySet::Union(parts) => parts
                .iter()
                .map(|p| p.format_tla_with_terse(intern, terse))
                .collect::<Vec<_>>()
                .join(" \\cup "),
            LazySet::Intersect(parts) => parts
                .iter()
                .map(|p| p.format_tla_with_terse(intern, terse))
                .collect::<Vec<_>>()
                .join(" \\cap "),
            LazySet::Diff(lhs, rhs) => format!(
                "{} \\ {}",
                lhs.format_tla_with_terse(intern, terse),
                rhs.format_tla_with_terse(intern, terse)
            ),
            LazySet::Unnorm { items, .. } => {
                let parts: Vec<String> = items
                    .iter()
                    .map(|p| p.format_tla_with_terse(intern, terse))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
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

    #[allow(clippy::too_many_lines)]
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
            Self::Real(n, d) => {
                h.write_u8(0x0C);
                h.write_bytes(&n.to_le_bytes());
                h.write_bytes(&d.to_le_bytes());
            }
            Self::Infinity(pos) => {
                h.write_u8(0x0D);
                h.write_u8(u8::from(*pos));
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
                if let Some((lo, hi)) = Self::contiguous_int_range(items) {
                    h.write_u8(0x06);
                    h.write_bytes(&lo.to_le_bytes());
                    h.write_bytes(&hi.to_le_bytes());
                } else {
                    h.write_u8(0x07);
                    h.write_bytes(&(items.len() as u64).to_le_bytes());
                    for item in items.iter() {
                        item.feed_fingerprint(h)?;
                    }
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
                if entries.is_empty() {
                    h.write_u8(0x08);
                    h.write_bytes(&0u64.to_le_bytes());
                } else {
                    h.write_u8(0x0B);
                    h.write_bytes(&(entries.len() as u64).to_le_bytes());
                    for (k, v) in entries.iter() {
                        k.feed_fingerprint(h)?;
                        v.feed_fingerprint(h)?;
                    }
                }
            }
            Self::LazySet(_) => {
                if !self.exceeds_enum_limit(Span::default()).unwrap_or(true)
                    && let Ok(canonical) = self.to_canonical()
                {
                    canonical.feed_fingerprint(h)?;
                } else if self.has_set_pred_leaf() && self.allows_empty_cross_enum(Span::default())
                {
                    self.feed_structural_set_fp(h)?;
                } else {
                    let canonical = self.to_canonical()?;
                    canonical.feed_fingerprint(h)?;
                }
            }
            Self::LazyFunc(lf) => {
                let sp = Span::default();
                let dom = lf.eval.domain();
                if !dom.allows_empty_cross_enum(sp) {
                    let canonical = self.to_canonical_func(sp)?;
                    return canonical.feed_fingerprint(h);
                }
                if let Some(canon) = self.lazy_func_as_canonical_for_cmp() {
                    return canon.feed_fingerprint(h);
                }
                if let Some((dom, val, eff_ov)) = self.as_unenum_const_lazy_func() {
                    h.write_u8(0x0E);
                    dom.feed_structural_set_fp(h)?;
                    val.feed_fingerprint(h)?;
                    h.write_bytes(&(eff_ov.len() as u64).to_le_bytes());
                    for (k, v) in &eff_ov {
                        k.feed_fingerprint(h)?;
                        v.feed_fingerprint(h)?;
                    }
                } else if let Some(repr) = lf.to_wire_repr() {
                    h.write_u8(0x0F);
                    feed_lazy_func_eval_wire_fp(&repr.eval, h)?;
                    h.write_bytes(&(repr.overrides.len() as u64).to_le_bytes());
                    for (k, v) in &repr.overrides {
                        k.feed_fingerprint(h)?;
                        v.feed_fingerprint(h)?;
                    }
                } else {
                    h.write_u8(0x0F);
                    dom.feed_structural_set_fp(h)?;
                    h.write_bytes(&(lf.eval.identity_tag() as u64).to_le_bytes());
                    let sorted_ov = sorted_overrides_cow(&lf.overrides);
                    h.write_bytes(&(sorted_ov.len() as u64).to_le_bytes());
                    for (k, v) in sorted_ov.iter() {
                        k.feed_fingerprint(h)?;
                        v.feed_fingerprint(h)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn has_set_pred_leaf(&self) -> bool {
        match self {
            Self::LazySet(l) => match l.as_ref() {
                LazySet::SetPred { .. } => true,
                LazySet::RecordSet(fields) => fields.iter().any(|(_, v)| v.has_set_pred_leaf()),
                LazySet::Cross(parts)
                | LazySet::Union(parts)
                | LazySet::Intersect(parts)
                | LazySet::Unnorm { items: parts, .. } => parts.iter().any(Self::has_set_pred_leaf),
                LazySet::Diff(lhs, rhs) => lhs.has_set_pred_leaf() || rhs.has_set_pred_leaf(),
                LazySet::Subset(_)
                | LazySet::FuncSet { .. }
                | LazySet::Seq(_)
                | LazySet::Builtin(_) => false,
            },
            _ => false,
        }
    }

    fn feed_structural_set_fp(&self, h: &mut Sip128) -> EvalResult<()> {
        match self {
            Self::LazySet(l) => {
                if !self.exceeds_enum_limit(Span::default()).unwrap_or(true)
                    && let Ok(canonical) = self.to_canonical()
                {
                    return canonical.feed_fingerprint(h);
                }
                h.write_u8(0x10);
                match l.as_ref() {
                    LazySet::Builtin(b) => {
                        h.write_u8(0);
                        let btag = match b {
                            BuiltinSet::Nat => 0u8,
                            BuiltinSet::Int => 1,
                            BuiltinSet::Str => 2,
                            BuiltinSet::Real => 3,
                            BuiltinSet::Any => 4,
                        };
                        h.write_u8(btag);
                    }
                    LazySet::Subset(base) => {
                        h.write_u8(1);
                        base.feed_structural_set_fp(h)?;
                    }
                    LazySet::FuncSet { domain, codomain } => {
                        h.write_u8(2);
                        domain.feed_structural_set_fp(h)?;
                        codomain.feed_structural_set_fp(h)?;
                    }
                    LazySet::Seq(base) => {
                        h.write_u8(3);
                        base.feed_structural_set_fp(h)?;
                    }
                    LazySet::RecordSet(fields) => {
                        h.write_u8(4);
                        let sorted = canonical_record_set_fields(fields);
                        h.write_bytes(&(sorted.len() as u64).to_le_bytes());
                        for (k, v) in sorted.iter() {
                            h.write_bytes(&k.0.to_le_bytes());
                            v.feed_structural_set_fp(h)?;
                        }
                    }
                    LazySet::Cross(parts) => {
                        h.write_u8(5);
                        h.write_bytes(&(parts.len() as u64).to_le_bytes());
                        for p in parts.iter() {
                            p.feed_structural_set_fp(h)?;
                        }
                    }
                    LazySet::Union(parts) => {
                        h.write_u8(6);
                        h.write_bytes(&(parts.len() as u64).to_le_bytes());
                        for p in parts.iter() {
                            p.feed_structural_set_fp(h)?;
                        }
                    }
                    LazySet::Intersect(parts) => {
                        h.write_u8(7);
                        h.write_bytes(&(parts.len() as u64).to_le_bytes());
                        for p in parts.iter() {
                            p.feed_structural_set_fp(h)?;
                        }
                    }
                    LazySet::Diff(lhs, rhs) => {
                        h.write_u8(8);
                        lhs.feed_structural_set_fp(h)?;
                        rhs.feed_structural_set_fp(h)?;
                    }
                    LazySet::SetPred { base, pred } => {
                        h.write_u8(9);
                        base.feed_structural_set_fp(h)?;
                        if let Some(repr) = pred.to_wire_repr() {
                            h.write_u8(1);
                            feed_set_pred_wire_repr_fp(&repr, h)?;
                        } else {
                            h.write_u8(0);
                            h.write_bytes(&(pred.identity_tag() as u64).to_le_bytes());
                        }
                    }
                    LazySet::Unnorm { items, .. } => {
                        h.write_u8(10);
                        h.write_bytes(&(items.len() as u64).to_le_bytes());
                        for it in items.iter() {
                            it.feed_structural_set_fp(h)?;
                        }
                    }
                }
                Ok(())
            }
            _ => self.feed_fingerprint(h),
        }
    }

    /// Normalizes a rational `num / den` into `Value::Int` (when reduced denominator is `1`)
    /// or reduced `Value::Real(num, den)` (`den > 1`, `gcd(|num|, den) == 1`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::DivisionByZero`] if `den == 0` or [`EvalErrorKind::EvalFailure`]
    /// if the reduced numerator or denominator overflows `i64`.
    pub fn make_rational(num: i128, den: i128, span: Span) -> EvalResult<Self> {
        if den == 0 {
            return Err(EvalError::new(EvalErrorKind::DivisionByZero, span));
        }
        if num == 0 {
            return Ok(Self::Int(0));
        }
        let (mut n, mut d) = if den < 0 {
            let nn = num.checked_neg().ok_or_else(|| {
                EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "Rational numerator overflow".to_owned(),
                    },
                    span,
                )
            })?;
            let dd = den.checked_neg().ok_or_else(|| {
                EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "Rational denominator overflow".to_owned(),
                    },
                    span,
                )
            })?;
            (nn, dd)
        } else {
            (num, den)
        };
        let g = gcd_u128(n.unsigned_abs(), d.unsigned_abs()).cast_signed();
        n /= g;
        d /= g;
        if d == 1 {
            let ni = i64::try_from(n).map_err(|_| {
                EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "Rational value overflow".to_owned(),
                    },
                    span,
                )
            })?;
            Ok(Self::Int(ni))
        } else {
            let ni = i64::try_from(n).map_err(|_| {
                EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "Rational numerator overflow".to_owned(),
                    },
                    span,
                )
            })?;
            let di = i64::try_from(d).map_err(|_| {
                EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "Rational denominator overflow".to_owned(),
                    },
                    span,
                )
            })?;
            Ok(Self::Real(ni, di))
        }
    }

    /// Parses a decimal real literal string (e.g. `"1.5"`, `"0.25"`, `"2.0"`) into an exact
    /// normalized rational `Value::Int` or `Value::Real`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::EvalFailure`] on malformed syntax or `i64` overflow.
    pub fn parse_real_literal(s: &str, span: Span) -> EvalResult<Self> {
        let trimmed = s.trim();
        let (int_part, frac_part) = match trimmed.split_once('.') {
            Some((a, b)) => (a, b),
            None => (trimmed, ""),
        };
        if (int_part.is_empty() && frac_part.is_empty())
            || !int_part.bytes().all(|b| b.is_ascii_digit())
            || !frac_part.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: format!("Invalid real literal '{s}'"),
                },
                span,
            ));
        }
        let frac_trimmed = frac_part.trim_end_matches('0');
        let mut num: i128 = 0;
        for b in int_part.bytes().chain(frac_trimmed.bytes()) {
            num = num
                .checked_mul(10)
                .and_then(|v| v.checked_add(i128::from(b - b'0')))
                .ok_or_else(|| {
                    EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: format!("Real literal '{s}' overflows integer range"),
                        },
                        span,
                    )
                })?;
        }
        let exp = u32::try_from(frac_trimmed.len()).map_err(|_| {
            EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: format!("Real literal '{s}' has too many fractional digits"),
                },
                span,
            )
        })?;
        let den = 10i128.checked_pow(exp).ok_or_else(|| {
            EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: format!("Real literal '{s}' denominator overflows integer range"),
                },
                span,
            )
        })?;
        Self::make_rational(num, den, span)
    }

    #[must_use]
    pub const fn as_rational(&self) -> Option<(i128, i128)> {
        match *self {
            Self::Int(n) => Some((n as i128, 1)),
            Self::Real(n, d) => Some((n as i128, d as i128)),
            _ => None,
        }
    }

    /// Evaluates unary negation `-self` for integers, rationals, and `Infinity`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] on type mismatch or `i64::MIN` overflow.
    pub fn arith_neg(&self, span: Span) -> EvalResult<Self> {
        match *self {
            Self::Int(n) => n.checked_neg().map(Self::Int).ok_or_else(|| {
                EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "Integer negation overflow".to_owned(),
                    },
                    span,
                )
            }),
            Self::Real(n, d) => n.checked_neg().map(|nn| Self::Real(nn, d)).ok_or_else(|| {
                EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "Rational negation overflow".to_owned(),
                    },
                    span,
                )
            }),
            Self::Infinity(neg) => Ok(Self::Infinity(!neg)),
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Unary '-' requires integer or real operand".to_owned(),
                },
                span,
            )),
        }
    }

    /// Evaluates arithmetic (`+`, `-`, `*`, `/`, `^`) when operands include `Real` or `Infinity`
    /// or when `op == BinOp::RealDiv`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] on type mismatch, division by zero, indeterminate infinity
    /// operations, or overflow.
    #[allow(clippy::too_many_lines)]
    pub fn arith_binop(
        op: crate::hir::BinOp,
        lhs: &Self,
        rhs: &Self,
        span: Span,
    ) -> EvalResult<Self> {
        use crate::hir::BinOp;

        match (lhs, rhs) {
            (Self::Infinity(ln), Self::Infinity(rn)) => match op {
                BinOp::Add if ln == rn => Ok(Self::Infinity(*ln)),
                BinOp::Sub if ln != rn => Ok(Self::Infinity(*ln)),
                BinOp::Mul => Ok(Self::Infinity(ln ^ rn)),
                BinOp::Pow if !*rn => Ok(Self::Infinity(*ln)),
                _ => Err(EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "Indeterminate operation with Infinity".to_owned(),
                    },
                    span,
                )),
            },
            (Self::Infinity(ln), other) => {
                let Some((rn, _)) = other.as_rational() else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Arithmetic operation requires numeric operand".to_owned(),
                        },
                        span,
                    ));
                };
                match op {
                    BinOp::Add | BinOp::Sub => Ok(Self::Infinity(*ln)),
                    BinOp::Mul => {
                        if rn == 0 {
                            Err(EvalError::new(
                                EvalErrorKind::EvalFailure {
                                    message: "Indeterminate Infinity * 0".to_owned(),
                                },
                                span,
                            ))
                        } else {
                            Ok(Self::Infinity(ln ^ (rn < 0)))
                        }
                    }
                    BinOp::RealDiv => {
                        if rn == 0 {
                            Err(EvalError::new(EvalErrorKind::DivisionByZero, span)
                                .with_next_spec_eval())
                        } else {
                            Ok(Self::Infinity(ln ^ (rn < 0)))
                        }
                    }
                    _ => Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Unsupported operation with Infinity".to_owned(),
                        },
                        span,
                    )),
                }
            }
            (other, Self::Infinity(rn)) => {
                let Some((ln, _)) = other.as_rational() else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Arithmetic operation requires numeric operand".to_owned(),
                        },
                        span,
                    ));
                };
                match op {
                    BinOp::Add => Ok(Self::Infinity(*rn)),
                    BinOp::Sub => Ok(Self::Infinity(!rn)),
                    BinOp::Mul => {
                        if ln == 0 {
                            Err(EvalError::new(
                                EvalErrorKind::EvalFailure {
                                    message: "Indeterminate 0 * Infinity".to_owned(),
                                },
                                span,
                            ))
                        } else {
                            Ok(Self::Infinity((ln < 0) ^ rn))
                        }
                    }
                    BinOp::RealDiv => Ok(Self::Int(0)),
                    _ => Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Unsupported operation with Infinity".to_owned(),
                        },
                        span,
                    )),
                }
            }
            _ => {
                let (Some((n1, d1)), Some((n2, d2))) = (lhs.as_rational(), rhs.as_rational())
                else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Arithmetic operation requires numeric operands".to_owned(),
                        },
                        span,
                    ));
                };
                let overflow = || {
                    EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Rational arithmetic overflow".to_owned(),
                        },
                        span,
                    )
                };
                match op {
                    BinOp::Add => {
                        let g = gcd_u128(d1.unsigned_abs(), d2.unsigned_abs()).cast_signed();
                        let s1 = d2 / g;
                        let s2 = d1 / g;
                        let num = n1
                            .checked_mul(s1)
                            .and_then(|a| n2.checked_mul(s2).and_then(|b| a.checked_add(b)))
                            .ok_or_else(overflow)?;
                        let den = s2.checked_mul(d2).ok_or_else(overflow)?;
                        Self::make_rational(num, den, span)
                    }
                    BinOp::Sub => {
                        let g = gcd_u128(d1.unsigned_abs(), d2.unsigned_abs()).cast_signed();
                        let s1 = d2 / g;
                        let s2 = d1 / g;
                        let num = n1
                            .checked_mul(s1)
                            .and_then(|a| n2.checked_mul(s2).and_then(|b| a.checked_sub(b)))
                            .ok_or_else(overflow)?;
                        let den = s2.checked_mul(d2).ok_or_else(overflow)?;
                        Self::make_rational(num, den, span)
                    }
                    BinOp::Mul => {
                        let g1 = gcd_u128(n1.unsigned_abs(), d2.unsigned_abs()).cast_signed();
                        let g2 = gcd_u128(n2.unsigned_abs(), d1.unsigned_abs()).cast_signed();
                        let num = (n1 / g1).checked_mul(n2 / g2).ok_or_else(overflow)?;
                        let den = (d1 / g2).checked_mul(d2 / g1).ok_or_else(overflow)?;
                        Self::make_rational(num, den, span)
                    }
                    BinOp::RealDiv => {
                        if n2 == 0 {
                            return Err(EvalError::new(EvalErrorKind::DivisionByZero, span)
                                .with_next_spec_eval());
                        }
                        let g1 = gcd_u128(n1.unsigned_abs(), n2.unsigned_abs()).cast_signed();
                        let g2 = gcd_u128(d2.unsigned_abs(), d1.unsigned_abs()).cast_signed();
                        let num = (n1 / g1).checked_mul(d2 / g2).ok_or_else(overflow)?;
                        let den = (d1 / g2).checked_mul(n2 / g1).ok_or_else(overflow)?;
                        Self::make_rational(num, den, span)
                    }
                    BinOp::Pow => {
                        if d2 != 1 {
                            return Err(EvalError::new(
                                EvalErrorKind::TypeError {
                                    message: "Exponentiation requires an integer exponent"
                                        .to_owned(),
                                },
                                span,
                            ));
                        }
                        if n2 == 0 {
                            if n1 == 0 {
                                return Err(EvalError::new(
                                    EvalErrorKind::EvalFailure {
                                        message: "0^0 is undefined.".to_owned(),
                                    },
                                    span,
                                ));
                            }
                            return Ok(Self::Int(1));
                        }
                        let (base_n, base_d, exp_abs) = if n2 < 0 {
                            if n1 == 0 {
                                return Err(EvalError::new(EvalErrorKind::DivisionByZero, span));
                            }
                            let ea = u32::try_from(n2.unsigned_abs()).map_err(|_| overflow())?;
                            (d1, n1, ea)
                        } else {
                            let ea = u32::try_from(n2).map_err(|_| overflow())?;
                            (n1, d1, ea)
                        };
                        let num = base_n.checked_pow(exp_abs).ok_or_else(overflow)?;
                        let den = base_d.checked_pow(exp_abs).ok_or_else(overflow)?;
                        Self::make_rational(num, den, span)
                    }
                    _ => Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Real operands are only valid with +, -, *, /, ^".to_owned(),
                        },
                        span,
                    )),
                }
            }
        }
    }

    /// Evaluates numeric comparison (`<`, `<=`, `>`, `>=`) over `Int`, `Real`, and `Infinity`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if either operand is non-numeric.
    pub fn arith_cmp(
        op: crate::hir::BinOp,
        lhs: &Self,
        rhs: &Self,
        span: Span,
    ) -> EvalResult<bool> {
        use crate::hir::BinOp;

        let ord = match (lhs, rhs) {
            (Self::Infinity(a), Self::Infinity(b)) => match (*a, *b) {
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                _ => Ordering::Equal,
            },
            (Self::Infinity(neg), other) => {
                if other.as_rational().is_none() {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Comparison requires numeric operands".to_owned(),
                        },
                        span,
                    ));
                }
                if *neg {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            }
            (other, Self::Infinity(neg)) => {
                if other.as_rational().is_none() {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Comparison requires numeric operands".to_owned(),
                        },
                        span,
                    ));
                }
                if *neg {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            }
            _ => {
                let (Some((n1, d1)), Some((n2, d2))) = (lhs.as_rational(), rhs.as_rational())
                else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "Comparison requires numeric operands".to_owned(),
                        },
                        span,
                    ));
                };
                // d1 > 0, d2 > 0 and inputs originate from i64, so products never overflow i128.
                (n1 * d2).cmp(&(n2 * d1))
            }
        };
        Ok(match op {
            BinOp::Lt => ord == Ordering::Less,
            BinOp::Le => ord != Ordering::Greater,
            BinOp::Gt => ord == Ordering::Greater,
            BinOp::Ge => ord != Ordering::Less,
            _ => unreachable!("non-comparison op in arith_cmp"),
        })
    }

    /// Computes the exact cardinality of a finite set as `u128` without full enumeration
    /// for structured sets (`IntRange`, `AtomSet`, `Set`, `FuncSet`, `RecordSet`, `Cross`,
    /// `Subset`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::TypeError`] if not a set, [`EvalErrorKind::InfiniteSet`] if
    /// infinite, or [`EvalErrorKind::EvalFailure`] on `u128` overflow.
    #[allow(clippy::too_many_lines)]
    pub fn exact_cardinality_u128(&self, span: Span) -> EvalResult<u128> {
        let overflow = || {
            EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Set cardinality overflows u128".to_owned(),
                },
                span,
            )
        };
        match self {
            Self::AtomSet(mask) => Ok(u128::from(mask.count_ones())),
            Self::IntRange(lo, hi) => {
                if hi < lo {
                    Ok(0)
                } else {
                    Ok((i128::from(*hi) - i128::from(*lo) + 1).cast_unsigned())
                }
            }
            Self::Set(items) => Ok(items.len() as u128),
            Self::LazySet(lazy) => match lazy.as_ref() {
                LazySet::Builtin(_) | LazySet::Seq(_) => Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Cannot compute cardinality of infinite set".to_owned(),
                    },
                    span,
                )),
                LazySet::FuncSet { domain, codomain } => {
                    let cd = domain.exact_cardinality_u128(span)?;
                    if cd == 0 {
                        return Ok(1);
                    }
                    let cc = codomain.exact_cardinality_u128(span)?;
                    if cc == 0 {
                        return Ok(0);
                    }
                    if cc == 1 {
                        return Ok(1);
                    }
                    let exp = u32::try_from(cd).map_err(|_| overflow())?;
                    cc.checked_pow(exp).ok_or_else(overflow)
                }
                LazySet::RecordSet(fields) => {
                    for (_, fset) in fields.iter() {
                        fset.ensure_is_set(span)?;
                        if !fset.is_finite() {
                            return Err(EvalError::new(
                                EvalErrorKind::InfiniteSet {
                                    message: "Cannot compute cardinality of infinite set"
                                        .to_owned(),
                                },
                                span,
                            ));
                        }
                    }
                    for (_, fset) in fields.iter() {
                        if fset.is_empty_set()
                            || (!fset.exceeds_enum_limit(span)?
                                && fset.exact_cardinality_u128(span)? == 0)
                        {
                            return Ok(0);
                        }
                    }
                    let mut acc = 1u128;
                    for (_, fset) in fields.iter() {
                        let fc = fset.exact_cardinality_u128(span)?;
                        acc = acc.checked_mul(fc).ok_or_else(overflow)?;
                    }
                    Ok(acc)
                }
                LazySet::Cross(parts) => {
                    for p in parts.iter() {
                        p.ensure_is_set(span)?;
                        if !p.is_finite() {
                            return Err(EvalError::new(
                                EvalErrorKind::InfiniteSet {
                                    message: "Cannot compute cardinality of infinite set"
                                        .to_owned(),
                                },
                                span,
                            ));
                        }
                    }
                    for p in parts.iter() {
                        if p.is_empty_set()
                            || (!p.exceeds_enum_limit(span)?
                                && p.exact_cardinality_u128(span)? == 0)
                        {
                            return Ok(0);
                        }
                    }
                    let mut acc = 1u128;
                    for p in parts.iter() {
                        let pc = p.exact_cardinality_u128(span)?;
                        acc = acc.checked_mul(pc).ok_or_else(overflow)?;
                    }
                    Ok(acc)
                }
                LazySet::Subset(base) => {
                    let bn = base.exact_cardinality_u128(span)?;
                    let shift = u32::try_from(bn)
                        .ok()
                        .filter(|&n| n < 128)
                        .ok_or_else(overflow)?;
                    Ok(1u128 << shift)
                }
                LazySet::Union(_)
                | LazySet::Intersect(_)
                | LazySet::Diff(_, _)
                | LazySet::SetPred { .. }
                | LazySet::Unnorm { .. } => Ok(Self::enumerate_lazy(lazy, span)?.len() as u128),
            },
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Expected a set".to_owned(),
                },
                span,
            )),
        }
    }

    /// Returns the `idx`-th element (`0`-indexed) of a finite set without enumerating the full
    /// Cartesian/function/subset space.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if not a finite set or `idx >= Cardinality(self)`.
    #[allow(clippy::too_many_lines)]
    pub fn ith_element(&self, idx: u128, span: Span) -> EvalResult<Self> {
        let oob = || {
            EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Set element index out of bounds".to_owned(),
                },
                span,
            )
        };
        match self {
            Self::AtomSet(mask) => {
                let mut seen = 0u128;
                for bit in 0..64u16 {
                    if (*mask & (1u64 << bit)) != 0 {
                        if seen == idx {
                            return Ok(Self::Atom(AtomId(bit)));
                        }
                        seen += 1;
                    }
                }
                Err(oob())
            }
            Self::IntRange(lo, hi) => {
                if hi < lo {
                    return Err(oob());
                }
                let card = (i128::from(*hi) - i128::from(*lo) + 1).cast_unsigned();
                if idx >= card {
                    return Err(oob());
                }
                let val = i128::from(*lo) + idx.cast_signed();
                let val_i64 = i64::try_from(val).map_err(|_| oob())?;
                Ok(Self::Int(val_i64))
            }
            Self::Set(items) => {
                let i = usize::try_from(idx).map_err(|_| oob())?;
                items.get(i).cloned().ok_or_else(oob)
            }
            Self::LazySet(lazy) => match lazy.as_ref() {
                LazySet::Builtin(_) | LazySet::Seq(_) => Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: "Cannot index into infinite set".to_owned(),
                    },
                    span,
                )),
                LazySet::FuncSet { domain, codomain } => {
                    let dom = domain.enumerate_at(span)?;
                    if dom.is_empty() {
                        return if idx == 0 {
                            Ok(Self::empty_func())
                        } else {
                            Err(oob())
                        };
                    }
                    let cc = codomain.exact_cardinality_u128(span)?;
                    if cc == 0 {
                        return Err(oob());
                    }
                    let mut cur = idx;
                    let mut pairs = Vec::with_capacity(dom.len());
                    for k in dom {
                        let rem = cur % cc;
                        cur /= cc;
                        let v = codomain.ith_element(rem, span)?;
                        pairs.push((k, v));
                    }
                    if cur != 0 {
                        return Err(oob());
                    }
                    Self::make_func(pairs, span)
                }
                LazySet::RecordSet(fields) => {
                    let ordered = canonical_record_set_fields(fields);
                    let mut cur = idx;
                    let mut rec_fields = Vec::with_capacity(ordered.len());
                    for (k, fset) in ordered.iter() {
                        let fc = fset.exact_cardinality_u128(span)?;
                        if fc == 0 {
                            return Err(oob());
                        }
                        let rem = cur % fc;
                        cur /= fc;
                        rec_fields.push((*k, fset.ith_element(rem, span)?));
                    }
                    if cur != 0 {
                        return Err(oob());
                    }
                    Ok(Self::make_record(rec_fields))
                }
                LazySet::Cross(parts) => {
                    let mut cur = idx;
                    let mut elems = Vec::with_capacity(parts.len());
                    for p in parts.iter() {
                        let pc = p.exact_cardinality_u128(span)?;
                        if pc == 0 {
                            return Err(oob());
                        }
                        let rem = cur % pc;
                        cur /= pc;
                        elems.push(p.ith_element(rem, span)?);
                    }
                    if cur != 0 {
                        return Err(oob());
                    }
                    Ok(Self::Seq(Arc::from(elems)))
                }
                LazySet::Subset(base) => {
                    let elems = base.enumerate_at(span)?;
                    if elems.len() < 128 && idx >= (1u128 << elems.len()) {
                        return Err(oob());
                    }
                    let mut chosen = Vec::new();
                    for (bit, elem) in elems.iter().enumerate() {
                        if bit < 128 && ((idx >> bit) & 1) != 0 {
                            chosen.push(elem.clone());
                        }
                    }
                    Self::make_set(chosen, span)
                }
                LazySet::Union(_)
                | LazySet::Intersect(_)
                | LazySet::Diff(_, _)
                | LazySet::SetPred { .. }
                | LazySet::Unnorm { .. } => {
                    let elems = Self::enumerate_lazy(lazy, span)?;
                    let i = usize::try_from(idx).map_err(|_| oob())?;
                    elems.get(i).cloned().ok_or_else(oob)
                }
            },
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "Expected a set".to_owned(),
                },
                span,
            )),
        }
    }

    /// Selects a uniformly distributed random element from `self` using `rng`, without
    /// enumerating structured sets (`IntRange`, `FuncSet`, `RecordSet`, `Cross`, `Subset`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `self` is empty, infinite, or not a set.
    pub fn random_element_with<R: FnMut() -> u64>(
        &self,
        rng: &mut R,
        span: Span,
    ) -> EvalResult<Self> {
        let empty_err = || {
            EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "Cannot select random element from empty set".to_owned(),
                },
                span,
            )
        };
        if let Self::LazySet(lazy) = self {
            match lazy.as_ref() {
                LazySet::FuncSet { domain, codomain } => {
                    let dom = domain.enumerate_at(span)?;
                    if dom.is_empty() {
                        return Ok(Self::empty_func());
                    }
                    let mut pairs = Vec::with_capacity(dom.len());
                    for k in dom {
                        pairs.push((k, codomain.random_element_with(rng, span)?));
                    }
                    return Self::make_func(pairs, span);
                }
                LazySet::RecordSet(fields) => {
                    let ordered = canonical_record_set_fields(fields);
                    let mut rec_fields = Vec::with_capacity(ordered.len());
                    for (k, fset) in ordered.iter() {
                        rec_fields.push((*k, fset.random_element_with(rng, span)?));
                    }
                    return Ok(Self::make_record(rec_fields));
                }
                LazySet::Cross(parts) => {
                    let mut elems = Vec::with_capacity(parts.len());
                    for p in parts.iter() {
                        elems.push(p.random_element_with(rng, span)?);
                    }
                    return Ok(Self::Seq(Arc::from(elems)));
                }
                LazySet::Subset(base) => {
                    if !base.is_finite() {
                        return Err(EvalError::new(
                            EvalErrorKind::InfiniteSet {
                                message: "Cannot select random element from SUBSET of infinite set"
                                    .to_owned(),
                            },
                            span,
                        ));
                    }
                    let elems = base.enumerate_at(span)?;
                    let mut chosen = Vec::new();
                    let mut bits = 0u64;
                    let mut rem = 0u32;
                    for elem in elems {
                        if rem == 0 {
                            bits = rng();
                            rem = 64;
                        }
                        if (bits & 1) != 0 {
                            chosen.push(elem);
                        }
                        bits >>= 1;
                        rem -= 1;
                    }
                    return Self::make_set(chosen, span);
                }
                _ => {}
            }
        }
        let card = self.exact_cardinality_u128(span)?;
        if card == 0 {
            return Err(empty_err());
        }
        let idx = rand_u128_below(rng, card);
        self.ith_element(idx, span)
    }
}

const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Returns a uniform random `u128` in `0..bound` (`bound > 0`).
pub fn rand_u128_below<R: FnMut() -> u64>(rng: &mut R, bound: u128) -> u128 {
    if bound <= 1 {
        return 0;
    }
    if let Ok(b) = u64::try_from(bound) {
        let threshold = 0u64.wrapping_sub(b) % b;
        loop {
            let x = rng();
            if x >= threshold {
                return u128::from(x % b);
            }
        }
    }
    let threshold = 0u128.wrapping_sub(bound) % bound;
    loop {
        let hi = u128::from(rng());
        let lo = u128::from(rng());
        let x = (hi << 64) | lo;
        if x >= threshold {
            return x % bound;
        }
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

const fn make_fp64_table(p_low: u64) -> [u64; 256] {
    let mut table = [0u64; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut v = b as u64;
        let mut bit = 0;
        while bit < 8 {
            if (v & 1) != 0 {
                v = ((v ^ p_low) >> 1) | (1u64 << 63);
            } else {
                v >>= 1;
            }
            bit += 1;
        }
        table[b] = v;
        b += 1;
    }
    table
}

const FP64_P0_LOW: u64 = 0x2229_315c_1ccd_75ad;
const FP64_P0_INIT: u64 = (FP64_P0_LOW >> 1) | (1u64 << 63);
const FP64_P0_TABLE: [u64; 256] = make_fp64_table(FP64_P0_LOW);

const FP64_P1_LOW: u64 = 0xb514_174c_db5c_0303;
const FP64_P1_INIT: u64 = (FP64_P1_LOW >> 1) | (1u64 << 63);
const FP64_P1_TABLE: [u64; 256] = make_fp64_table(FP64_P1_LOW);

struct RabinFp64<'a> {
    fp: u64,
    table: &'a [u64; 256],
}

impl RabinFp64<'_> {
    const fn for_index(fp_index: usize) -> Self {
        if fp_index == 0 {
            Self {
                fp: FP64_P0_INIT,
                table: &FP64_P0_TABLE,
            }
        } else {
            Self {
                fp: FP64_P1_INIT,
                table: &FP64_P1_TABLE,
            }
        }
    }

    #[inline]
    const fn feed_byte(&mut self, b: u8) {
        #[allow(clippy::cast_possible_truncation)]
        let idx = ((self.fp as u8) ^ b) as usize;
        self.fp = (self.fp >> 8) ^ self.table[idx];
    }

    #[inline]
    fn feed_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.feed_byte(b);
        }
    }

    #[inline]
    fn feed_i32_le(&mut self, n: i32) {
        self.feed_bytes(&n.to_le_bytes());
    }

    #[inline]
    fn feed_len(&mut self, len: usize) {
        let n = i32::try_from(len).unwrap_or(i32::MAX);
        self.feed_i32_le(n);
    }

    fn feed_utf16_text(&mut self, tag: u8, units: &[u16]) {
        self.feed_byte(tag);
        self.feed_len(units.len());
        for &u in units {
            if u <= 0x7f {
                #[allow(clippy::cast_possible_truncation)]
                self.feed_byte(u as u8);
            } else {
                self.feed_bytes(&u.to_le_bytes());
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn cmp_value_text_canonical(a: &Value, b: &Value, intern: &InternTable) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let rank = |v: &Value| -> u8 {
        match v {
            Value::Bool(_) => 0,
            Value::Int(_) => 1,
            Value::Str(_) => 2,
            Value::Atom(_) => 3,
            Value::AtomSet(_) => 4,
            Value::IntRange(_, _) | Value::Set(_) => 5,
            Value::Seq(_) => 7,
            Value::Record(_) => 8,
            Value::AtomFunc(_) => 9,
            Value::Func(_) => 10,
            Value::LazySet(_) => 11,
            Value::LazyFunc(_) => 12,
            Value::Real(_, _) => 13,
            Value::Infinity(_) => 14,
        }
    };
    let ra = rank(a);
    let rb = rank(b);
    if ra != rb {
        return ra.cmp(&rb);
    }
    match (a, b) {
        (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
        (Value::Int(x), Value::Int(y)) => x.cmp(y),
        (Value::Str(x), Value::Str(y)) => intern.get_str_utf16(*x).cmp(&intern.get_str_utf16(*y)),
        (Value::Atom(x), Value::Atom(y)) => intern.get_atom(*x).cmp(&intern.get_atom(*y)),
        (Value::IntRange(x0, x1), Value::IntRange(y0, y1)) => x0.cmp(y0).then_with(|| x1.cmp(y1)),
        (Value::IntRange(lo, hi), Value::Set(ys)) => {
            let mut sy: Vec<&Value> = ys.iter().collect();
            sy.sort_by(|x, y| cmp_value_text_canonical(x, y, intern));
            for (a, b) in (*lo..=*hi).zip(sy.iter()) {
                let o = cmp_value_text_canonical(&Value::Int(a), b, intern);
                if o != Ordering::Equal {
                    return o;
                }
            }
            let rlen = if hi >= lo {
                usize::try_from(i128::from(*hi) - i128::from(*lo) + 1).unwrap_or(usize::MAX)
            } else {
                0
            };
            rlen.cmp(&sy.len())
        }
        (Value::Set(xs), Value::IntRange(lo, hi)) => {
            let mut sx: Vec<&Value> = xs.iter().collect();
            sx.sort_by(|x, y| cmp_value_text_canonical(x, y, intern));
            for (a, b) in sx.iter().zip(*lo..=*hi) {
                let o = cmp_value_text_canonical(a, &Value::Int(b), intern);
                if o != Ordering::Equal {
                    return o;
                }
            }
            let rlen = if hi >= lo {
                usize::try_from(i128::from(*hi) - i128::from(*lo) + 1).unwrap_or(usize::MAX)
            } else {
                0
            };
            sx.len().cmp(&rlen)
        }
        (Value::Seq(xs), Value::Seq(ys)) => {
            for (x, y) in xs.iter().zip(ys.iter()) {
                let o = cmp_value_text_canonical(x, y, intern);
                if o != Ordering::Equal {
                    return o;
                }
            }
            xs.len().cmp(&ys.len())
        }
        (Value::Set(xs), Value::Set(ys)) => {
            let mut sx: Vec<&Value> = xs.iter().collect();
            let mut sy: Vec<&Value> = ys.iter().collect();
            sx.sort_by(|x, y| cmp_value_text_canonical(x, y, intern));
            sy.sort_by(|x, y| cmp_value_text_canonical(x, y, intern));
            for (x, y) in sx.iter().zip(sy.iter()) {
                let o = cmp_value_text_canonical(x, y, intern);
                if o != Ordering::Equal {
                    return o;
                }
            }
            sx.len().cmp(&sy.len())
        }
        (Value::Record(xs), Value::Record(ys)) => {
            let mut sx: Vec<(StrId, &Value)> = xs.iter().map(|(k, v)| (*k, v)).collect();
            let mut sy: Vec<(StrId, &Value)> = ys.iter().map(|(k, v)| (*k, v)).collect();
            sx.sort_by_key(|x| intern.get_str_utf16(x.0));
            sy.sort_by_key(|x| intern.get_str_utf16(x.0));
            for ((kx, vx), (ky, vy)) in sx.iter().zip(sy.iter()) {
                let o = intern
                    .get_str_utf16(*kx)
                    .cmp(&intern.get_str_utf16(*ky))
                    .then_with(|| cmp_value_text_canonical(vx, vy, intern));
                if o != Ordering::Equal {
                    return o;
                }
            }
            sx.len().cmp(&sy.len())
        }
        (Value::AtomFunc(xs), Value::AtomFunc(ys)) => {
            let mut sx: Vec<(AtomId, &Value)> = xs.iter().map(|(k, v)| (*k, v)).collect();
            let mut sy: Vec<(AtomId, &Value)> = ys.iter().map(|(k, v)| (*k, v)).collect();
            sx.sort_by_key(|x| intern.get_atom(x.0));
            sy.sort_by_key(|x| intern.get_atom(x.0));
            for ((kx, vx), (ky, vy)) in sx.iter().zip(sy.iter()) {
                let o = intern
                    .get_atom(*kx)
                    .cmp(&intern.get_atom(*ky))
                    .then_with(|| cmp_value_text_canonical(vx, vy, intern));
                if o != Ordering::Equal {
                    return o;
                }
            }
            sx.len().cmp(&sy.len())
        }
        (Value::Func(xs), Value::Func(ys)) => {
            let mut sx: Vec<(&Value, &Value)> = xs.iter().map(|(k, v)| (k, v)).collect();
            let mut sy: Vec<(&Value, &Value)> = ys.iter().map(|(k, v)| (k, v)).collect();
            sx.sort_by(|x, y| cmp_value_text_canonical(x.0, y.0, intern));
            sy.sort_by(|x, y| cmp_value_text_canonical(x.0, y.0, intern));
            for ((kx, vx), (ky, vy)) in sx.iter().zip(sy.iter()) {
                let o = cmp_value_text_canonical(kx, ky, intern)
                    .then_with(|| cmp_value_text_canonical(vx, vy, intern));
                if o != Ordering::Equal {
                    return o;
                }
            }
            sx.len().cmp(&sy.len())
        }
        _ => a.cmp(b),
    }
}

fn feed_tlc_fp64_val(
    fp: &mut RabinFp64<'_>,
    val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<()> {
    match val {
        Value::Bool(b) => {
            fp.feed_byte(0x00);
            fp.feed_byte(if *b { b't' } else { b'f' });
        }
        Value::Int(n) => {
            fp.feed_byte(0x01);
            if let Ok(n32) = i32::try_from(*n) {
                fp.feed_i32_le(n32);
            } else {
                fp.feed_bytes(&n.to_le_bytes());
            }
        }
        Value::Str(sid) => {
            let units = intern.get_str_utf16(*sid);
            fp.feed_utf16_text(0x03, &units);
        }
        Value::Atom(aid) => {
            let name = intern.get_atom(*aid);
            let units: Vec<u16> = name.encode_utf16().collect();
            fp.feed_utf16_text(0x15, &units);
        }
        Value::AtomSet(_) | Value::IntRange(_, _) | Value::LazySet(_) => {
            let mut elems = val.enumerate_at(span)?;
            elems.sort_by(|x, y| cmp_value_text_canonical(x, y, intern));
            elems.dedup();
            fp.feed_byte(0x05);
            fp.feed_len(elems.len());
            for item in &elems {
                feed_tlc_fp64_val(fp, item, intern, span)?;
            }
        }
        Value::Set(items) => {
            fp.feed_byte(0x05);
            fp.feed_len(items.len());
            let mut sorted: Vec<&Value> = items.iter().collect();
            sorted.sort_by(|x, y| cmp_value_text_canonical(x, y, intern));
            for item in sorted {
                feed_tlc_fp64_val(fp, item, intern, span)?;
            }
        }
        Value::Seq(items) => {
            fp.feed_byte(0x09);
            fp.feed_len(items.len());
            for (idx, item) in items.iter().enumerate() {
                let one_based = i64::try_from(idx + 1).unwrap_or(i64::MAX);
                feed_tlc_fp64_val(fp, &Value::Int(one_based), intern, span)?;
                feed_tlc_fp64_val(fp, item, intern, span)?;
            }
        }
        Value::Record(fields) => {
            fp.feed_byte(0x09);
            fp.feed_len(fields.len());
            let mut sorted: Vec<(StrId, &Value)> = fields.iter().map(|(k, v)| (*k, v)).collect();
            sorted.sort_by_key(|x| intern.get_str_utf16(x.0));
            for (k, v) in sorted {
                let units = intern.get_str_utf16(k);
                fp.feed_utf16_text(0x03, &units);
                feed_tlc_fp64_val(fp, v, intern, span)?;
            }
        }
        Value::AtomFunc(entries) => {
            fp.feed_byte(0x09);
            fp.feed_len(entries.len());
            let mut sorted: Vec<(AtomId, &Value)> = entries.iter().map(|(k, v)| (*k, v)).collect();
            sorted.sort_by_key(|x| intern.get_atom(x.0));
            for (k, v) in sorted {
                let name = intern.get_atom(k);
                let units: Vec<u16> = name.encode_utf16().collect();
                fp.feed_utf16_text(0x15, &units);
                feed_tlc_fp64_val(fp, v, intern, span)?;
            }
        }
        Value::Func(entries) => {
            fp.feed_byte(0x09);
            fp.feed_len(entries.len());
            let mut sorted: Vec<(&Value, &Value)> = entries.iter().map(|(k, v)| (k, v)).collect();
            sorted.sort_by(|x, y| cmp_value_text_canonical(x.0, y.0, intern));
            for (k, v) in sorted {
                feed_tlc_fp64_val(fp, k, intern, span)?;
                feed_tlc_fp64_val(fp, v, intern, span)?;
            }
        }
        Value::LazyFunc(_) => {
            let canon = val.to_canonical_func(span)?;
            feed_tlc_fp64_val(fp, &canon, intern, span)?;
        }
        Value::Real(num, den) => {
            fp.feed_byte(0x16);
            fp.feed_bytes(&num.to_le_bytes());
            fp.feed_bytes(&den.to_le_bytes());
        }
        Value::Infinity(neg) => {
            fp.feed_byte(0x17);
            fp.feed_byte(u8::from(*neg));
        }
    }
    Ok(())
}

/// Computes a deterministic GF(2^64) Rabin fingerprint matching TLC's `FP64`
/// for `TLCExt!TLCFP` and `GraphViz!DotDiGraph`.
///
/// # Errors
///
/// Returns [`EvalError`] if `val` contains an unenumerable infinite set or lazy function.
pub fn tlc_fp64(val: &Value, intern: &InternTable, fp_index: usize, span: Span) -> EvalResult<i64> {
    let mut fp = RabinFp64::for_index(fp_index);
    feed_tlc_fp64_val(&mut fp, val, intern, span)?;
    Ok(fp.fp.cast_signed())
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

fn set_pred_wire_view_eq(a: &SetPredWireView, b: &SetPredWireView) -> bool {
    match (a, b) {
        (
            SetPredWireView::Complete {
                cur: ca,
                next: na,
                enabled_next: ena,
                enabled_cur: eca,
            },
            SetPredWireView::Complete {
                cur: cb,
                next: nb,
                enabled_next: enb,
                enabled_cur: ecb,
            },
        ) => ca == cb && na == nb && ena == enb && eca == ecb,
        (SetPredWireView::PartialInit(sa), SetPredWireView::PartialInit(sb)) => sa == sb,
        _ => false,
    }
}

fn set_pred_wire_view_cmp(a: &SetPredWireView, b: &SetPredWireView) -> Ordering {
    match (a, b) {
        (
            SetPredWireView::Complete {
                cur: ca,
                next: na,
                enabled_next: ena,
                enabled_cur: eca,
            },
            SetPredWireView::Complete {
                cur: cb,
                next: nb,
                enabled_next: enb,
                enabled_cur: ecb,
            },
        ) => ca
            .cmp(cb)
            .then_with(|| na.cmp(nb))
            .then_with(|| ena.cmp(enb))
            .then_with(|| eca.cmp(ecb)),
        (SetPredWireView::Complete { .. }, SetPredWireView::PartialInit(_)) => Ordering::Less,
        (SetPredWireView::PartialInit(_), SetPredWireView::Complete { .. }) => Ordering::Greater,
        (SetPredWireView::PartialInit(sa), SetPredWireView::PartialInit(sb)) => sa.cmp(sb),
    }
}

fn set_pred_wire_callable_eq(a: &SetPredWireCallable, b: &SetPredWireCallable) -> bool {
    match (a, b) {
        (SetPredWireCallable::OpRef(oa), SetPredWireCallable::OpRef(ob)) => oa == ob,
        (
            SetPredWireCallable::Lambda {
                params: pa,
                body: ba,
                captured: ca,
            },
            SetPredWireCallable::Lambda {
                params: pb,
                body: bb,
                captured: cb,
            },
        ) => {
            pa == pb
                && ba.to_semantic_bytes() == bb.to_semantic_bytes()
                && set_pred_wire_bindings_eq(ca, cb)
        }
        (
            SetPredWireCallable::LocalOp {
                def: da,
                siblings: sa,
                captured: ca,
            },
            SetPredWireCallable::LocalOp {
                def: db,
                siblings: sb,
                captured: cb,
            },
        ) => {
            da.to_semantic_bytes() == db.to_semantic_bytes()
                && sa.len() == sb.len()
                && sa
                    .iter()
                    .zip(sb.iter())
                    .all(|(x, y)| x.to_semantic_bytes() == y.to_semantic_bytes())
                && set_pred_wire_bindings_eq(ca, cb)
        }
        _ => false,
    }
}

fn set_pred_wire_callable_cmp(a: &SetPredWireCallable, b: &SetPredWireCallable) -> Ordering {
    let rank = |c: &SetPredWireCallable| -> u8 {
        match c {
            SetPredWireCallable::OpRef(_) => 0,
            SetPredWireCallable::Lambda { .. } => 1,
            SetPredWireCallable::LocalOp { .. } => 2,
        }
    };
    let ra = rank(a);
    let rb = rank(b);
    if ra != rb {
        return ra.cmp(&rb);
    }
    match (a, b) {
        (SetPredWireCallable::OpRef(oa), SetPredWireCallable::OpRef(ob)) => oa.0.cmp(&ob.0),
        (
            SetPredWireCallable::Lambda {
                params: pa,
                body: ba,
                captured: ca,
            },
            SetPredWireCallable::Lambda {
                params: pb,
                body: bb,
                captured: cb,
            },
        ) => pa
            .iter()
            .map(|p| p.0)
            .cmp(pb.iter().map(|p| p.0))
            .then_with(|| ba.to_semantic_bytes().cmp(&bb.to_semantic_bytes()))
            .then_with(|| set_pred_wire_bindings_cmp(ca, cb)),
        (
            SetPredWireCallable::LocalOp {
                def: da,
                siblings: sa,
                captured: ca,
            },
            SetPredWireCallable::LocalOp {
                def: db,
                siblings: sb,
                captured: cb,
            },
        ) => da
            .to_semantic_bytes()
            .cmp(&db.to_semantic_bytes())
            .then_with(|| sa.len().cmp(&sb.len()))
            .then_with(|| {
                for (x, y) in sa.iter().zip(sb.iter()) {
                    let o = x.to_semantic_bytes().cmp(&y.to_semantic_bytes());
                    if o != Ordering::Equal {
                        return o;
                    }
                }
                Ordering::Equal
            })
            .then_with(|| set_pred_wire_bindings_cmp(ca, cb)),
        _ => unreachable!("rank matched"),
    }
}

fn set_pred_wire_binding_eq(a: &SetPredWireBinding, b: &SetPredWireBinding) -> bool {
    match (a, b) {
        (SetPredWireBinding::Val(va), SetPredWireBinding::Val(vb)) => va == vb,
        (SetPredWireBinding::Call(ca), SetPredWireBinding::Call(cb)) => {
            set_pred_wire_callable_eq(ca, cb)
        }
        (
            SetPredWireBinding::Lazy {
                expr: ea,
                captured: ca,
                siblings: sa,
                in_prime: ipa,
                memoize: _,
                enabled_scope_id: esa,
                cached: _,
            },
            SetPredWireBinding::Lazy {
                expr: eb,
                captured: cb,
                siblings: sb,
                in_prime: ipb,
                memoize: _,
                enabled_scope_id: esb,
                cached: _,
            },
        ) => {
            ea.to_semantic_bytes() == eb.to_semantic_bytes()
                && ipa == ipb
                && esa == esb
                && sa.len() == sb.len()
                && sa
                    .iter()
                    .zip(sb.iter())
                    .all(|(x, y)| x.to_semantic_bytes() == y.to_semantic_bytes())
                && set_pred_wire_bindings_eq(ca, cb)
        }
        _ => false,
    }
}

fn set_pred_wire_binding_cmp(a: &SetPredWireBinding, b: &SetPredWireBinding) -> Ordering {
    let rank = |x: &SetPredWireBinding| -> u8 {
        match x {
            SetPredWireBinding::Val(_) => 0,
            SetPredWireBinding::Call(_) => 1,
            SetPredWireBinding::Lazy { .. } => 2,
        }
    };
    let ra = rank(a);
    let rb = rank(b);
    if ra != rb {
        return ra.cmp(&rb);
    }
    match (a, b) {
        (SetPredWireBinding::Val(va), SetPredWireBinding::Val(vb)) => va.cmp(vb),
        (SetPredWireBinding::Call(ca), SetPredWireBinding::Call(cb)) => {
            set_pred_wire_callable_cmp(ca, cb)
        }
        (
            SetPredWireBinding::Lazy {
                expr: ea,
                captured: ca,
                siblings: sa,
                in_prime: ipa,
                memoize: _,
                enabled_scope_id: esa,
                cached: _,
            },
            SetPredWireBinding::Lazy {
                expr: eb,
                captured: cb,
                siblings: sb,
                in_prime: ipb,
                memoize: _,
                enabled_scope_id: esb,
                cached: _,
            },
        ) => ipa
            .cmp(ipb)
            .then_with(|| esa.cmp(esb))
            .then_with(|| ea.to_semantic_bytes().cmp(&eb.to_semantic_bytes()))
            .then_with(|| sa.len().cmp(&sb.len()))
            .then_with(|| {
                for (x, y) in sa.iter().zip(sb.iter()) {
                    let o = x.to_semantic_bytes().cmp(&y.to_semantic_bytes());
                    if o != Ordering::Equal {
                        return o;
                    }
                }
                Ordering::Equal
            })
            .then_with(|| set_pred_wire_bindings_cmp(ca, cb)),
        _ => unreachable!("rank matched"),
    }
}

fn set_pred_wire_bindings_eq(
    a: &[(crate::intern::LocalId, SetPredWireBinding)],
    b: &[(crate::intern::LocalId, SetPredWireBinding)],
) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|((ia, ba), (ib, bb))| ia == ib && set_pred_wire_binding_eq(ba, bb))
}

fn set_pred_wire_bindings_cmp(
    a: &[(crate::intern::LocalId, SetPredWireBinding)],
    b: &[(crate::intern::LocalId, SetPredWireBinding)],
) -> Ordering {
    for ((ia, ba), (ib, bb)) in a.iter().zip(b.iter()) {
        let o =
            ia.0.cmp(&ib.0)
                .then_with(|| set_pred_wire_binding_cmp(ba, bb));
        if o != Ordering::Equal {
            return o;
        }
    }
    a.len().cmp(&b.len())
}

struct ClosureAlphaMapper {
    bound: Vec<(crate::intern::LocalId, crate::intern::LocalId)>,
    free: Vec<(crate::intern::LocalId, crate::intern::LocalId)>,
    next_id: u16,
}

impl ClosureAlphaMapper {
    const fn new() -> Self {
        Self {
            bound: Vec::new(),
            free: Vec::new(),
            next_id: 0,
        }
    }

    fn alloc_id(&mut self) -> crate::intern::LocalId {
        let id = crate::intern::LocalId(self.next_id);
        self.next_id = self.next_id.checked_add(1).expect("LocalId overflow");
        id
    }

    fn bind_local(&mut self, orig: crate::intern::LocalId) -> crate::intern::LocalId {
        let canon = self.alloc_id();
        self.bound.push((orig, canon));
        canon
    }

    fn bind_local_at(
        &mut self,
        idx: usize,
        orig: crate::intern::LocalId,
    ) -> crate::intern::LocalId {
        let canon = self.alloc_id();
        self.bound.insert(idx, (orig, canon));
        canon
    }

    fn bind_pattern(&mut self, pat: &crate::hir::BinderPattern) -> crate::hir::BinderPattern {
        use crate::hir::BinderPattern;
        match pat {
            BinderPattern::Single(id) => BinderPattern::Single(self.bind_local(*id)),
            BinderPattern::Tuple(ids) => {
                BinderPattern::Tuple(ids.iter().map(|id| self.bind_local(*id)).collect())
            }
            BinderPattern::NestedTuple(pats) => {
                BinderPattern::NestedTuple(pats.iter().map(|p| self.bind_pattern(p)).collect())
            }
        }
    }

    fn map_local_ref(&mut self, orig: crate::intern::LocalId) -> crate::intern::LocalId {
        if let Some((_, canon)) = self.bound.iter().rev().find(|(o, _)| *o == orig) {
            return *canon;
        }
        if let Some((_, canon)) = self.free.iter().find(|(o, _)| *o == orig) {
            return *canon;
        }
        let canon = self.alloc_id();
        self.free.push((orig, canon));
        canon
    }

    fn map_local_op_body(
        &mut self,
        d: &crate::hir::LocalOpDef,
        canon_local: crate::intern::LocalId,
    ) -> crate::hir::LocalOpDef {
        let saved = self.bound.len();
        let params = d
            .params
            .iter()
            .map(|p| crate::hir::OpParam {
                local: self.bind_local(p.local),
                name: p.name.clone(),
                arity: p.arity,
            })
            .collect();
        let body = self.map_expr(&d.body);
        self.bound.truncate(saved);
        crate::hir::LocalOpDef {
            local: canon_local,
            name: d.name.clone(),
            params,
            body,
            span: d.span,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn map_expr(&mut self, expr: &crate::hir::HirExpr) -> crate::hir::HirExpr {
        use crate::hir::{Binder, ExceptStep, ExceptUpdate, HirExpr, LocalOpDef};
        match expr {
            HirExpr::Bool(_)
            | HirExpr::Int(_)
            | HirExpr::Real(_, _)
            | HirExpr::Str(_)
            | HirExpr::BuiltinSet(_)
            | HirExpr::StateVar { .. }
            | HirExpr::Const { .. }
            | HirExpr::OpRef { .. }
            | HirExpr::Unbounded(_) => expr.clone(),
            HirExpr::LocalVar { local, span } => HirExpr::LocalVar {
                local: self.map_local_ref(*local),
                span: *span,
            },
            HirExpr::LocalCall { local, args, span } => HirExpr::LocalCall {
                local: self.map_local_ref(*local),
                args: args.iter().map(|a| self.map_expr(a)).collect(),
                span: *span,
            },
            HirExpr::OpCall { op, args, span } => HirExpr::OpCall {
                op: *op,
                args: args.iter().map(|a| self.map_expr(a)).collect(),
                span: *span,
            },
            HirExpr::Lambda { params, body, span } => {
                let saved = self.bound.len();
                let mapped_params = params.iter().map(|p| self.bind_local(*p)).collect();
                let mapped_body = self.map_expr(body);
                self.bound.truncate(saved);
                HirExpr::Lambda {
                    params: mapped_params,
                    body: Box::new(mapped_body),
                    span: *span,
                }
            }
            HirExpr::Not(e, span) => HirExpr::Not(Box::new(self.map_expr(e)), *span),
            HirExpr::And(items, span) => {
                HirExpr::And(items.iter().map(|e| self.map_expr(e)).collect(), *span)
            }
            HirExpr::Or(items, span) => {
                HirExpr::Or(items.iter().map(|e| self.map_expr(e)).collect(), *span)
            }
            HirExpr::Implies(a, b, span) => HirExpr::Implies(
                Box::new(self.map_expr(a)),
                Box::new(self.map_expr(b)),
                *span,
            ),
            HirExpr::Iff(a, b, span) => HirExpr::Iff(
                Box::new(self.map_expr(a)),
                Box::new(self.map_expr(b)),
                *span,
            ),
            HirExpr::If {
                cond,
                then_br,
                else_br,
                span,
            } => HirExpr::If {
                cond: Box::new(self.map_expr(cond)),
                then_br: Box::new(self.map_expr(then_br)),
                else_br: Box::new(self.map_expr(else_br)),
                span: *span,
            },
            HirExpr::Case { arms, other, span } => HirExpr::Case {
                arms: arms
                    .iter()
                    .map(|(c, b)| (self.map_expr(c), self.map_expr(b)))
                    .collect(),
                other: other.as_ref().map(|o| Box::new(self.map_expr(o))),
                span: *span,
            },
            HirExpr::Let {
                defs,
                body,
                inst_seqs,
                span,
            } => {
                let saved = self.bound.len();
                let mut mapped_defs = Vec::with_capacity(defs.len());
                let mut i = 0usize;
                while i < defs.len() {
                    let self_or_forward_ref =
                        defs[i..].iter().any(|d| defs[i].body.uses_local(d.local));
                    if defs[i].params.is_empty() && !self_or_forward_ref {
                        let mapped_body = self.map_expr(&defs[i].body);
                        let canon_local = self.bind_local(defs[i].local);
                        mapped_defs.push(LocalOpDef {
                            local: canon_local,
                            name: defs[i].name.clone(),
                            params: Vec::new(),
                            body: mapped_body,
                            span: defs[i].span,
                        });
                        i += 1;
                    } else {
                        let end = LocalOpDef::mutual_group_end(defs, i);
                        let mut canon_locals = Vec::with_capacity(end - i);
                        for d in &defs[i..end] {
                            canon_locals.push(self.bind_local(d.local));
                        }
                        for (d, &canon_local) in defs[i..end].iter().zip(canon_locals.iter()) {
                            mapped_defs.push(self.map_local_op_body(d, canon_local));
                        }
                        i = end;
                    }
                }
                let mapped_body = self.map_expr(body);
                self.bound.truncate(saved);
                HirExpr::Let {
                    defs: mapped_defs,
                    body: Box::new(mapped_body),
                    inst_seqs: inst_seqs.clone(),
                    span: *span,
                }
            }
            HirExpr::Forall {
                binders,
                body,
                span,
            } => {
                let saved = self.bound.len();
                let mapped_binders = binders
                    .iter()
                    .map(|b| Binder {
                        set: Box::new(self.map_expr(&b.set)),
                        pattern: self.bind_pattern(&b.pattern),
                        span: b.span,
                    })
                    .collect();
                let mapped_body = self.map_expr(body);
                self.bound.truncate(saved);
                HirExpr::Forall {
                    binders: mapped_binders,
                    body: Box::new(mapped_body),
                    span: *span,
                }
            }
            HirExpr::Exists {
                binders,
                body,
                span,
            } => {
                let saved = self.bound.len();
                let mapped_binders = binders
                    .iter()
                    .map(|b| Binder {
                        set: Box::new(self.map_expr(&b.set)),
                        pattern: self.bind_pattern(&b.pattern),
                        span: b.span,
                    })
                    .collect();
                let mapped_body = self.map_expr(body);
                self.bound.truncate(saved);
                HirExpr::Exists {
                    binders: mapped_binders,
                    body: Box::new(mapped_body),
                    span: *span,
                }
            }
            HirExpr::Choose { binder, body, span } => {
                let saved = self.bound.len();
                let mapped_set = self.map_expr(&binder.set);
                let mapped_pat = self.bind_pattern(&binder.pattern);
                let mapped_body = self.map_expr(body);
                self.bound.truncate(saved);
                HirExpr::Choose {
                    binder: Binder {
                        pattern: mapped_pat,
                        set: Box::new(mapped_set),
                        span: binder.span,
                    },
                    body: Box::new(mapped_body),
                    span: *span,
                }
            }
            HirExpr::UnaryOp { op, expr, span } => HirExpr::UnaryOp {
                op: *op,
                expr: Box::new(self.map_expr(expr)),
                span: *span,
            },
            HirExpr::BinOp { op, lhs, rhs, span } => HirExpr::BinOp {
                op: *op,
                lhs: Box::new(self.map_expr(lhs)),
                rhs: Box::new(self.map_expr(rhs)),
                span: *span,
            },
            HirExpr::SetEnum(items, span) => {
                HirExpr::SetEnum(items.iter().map(|e| self.map_expr(e)).collect(), *span)
            }
            HirExpr::SetFilter { binder, pred, span } => {
                let saved = self.bound.len();
                let mapped_set = self.map_expr(&binder.set);
                let mapped_pat = self.bind_pattern(&binder.pattern);
                let mapped_pred = self.map_expr(pred);
                self.bound.truncate(saved);
                HirExpr::SetFilter {
                    binder: Binder {
                        pattern: mapped_pat,
                        set: Box::new(mapped_set),
                        span: binder.span,
                    },
                    pred: Box::new(mapped_pred),
                    span: *span,
                }
            }
            HirExpr::SetMap {
                expr,
                binders,
                span,
            } => {
                let saved = self.bound.len();
                let mapped_binders = binders
                    .iter()
                    .map(|b| Binder {
                        set: Box::new(self.map_expr(&b.set)),
                        pattern: self.bind_pattern(&b.pattern),
                        span: b.span,
                    })
                    .collect();
                let mapped_expr = self.map_expr(expr);
                self.bound.truncate(saved);
                HirExpr::SetMap {
                    expr: Box::new(mapped_expr),
                    binders: mapped_binders,
                    span: *span,
                }
            }
            HirExpr::Subset(s, span) => HirExpr::Subset(Box::new(self.map_expr(s)), *span),
            HirExpr::BigUnion(s, span) => HirExpr::BigUnion(Box::new(self.map_expr(s)), *span),
            HirExpr::Cross(items, span) => {
                HirExpr::Cross(items.iter().map(|e| self.map_expr(e)).collect(), *span)
            }
            HirExpr::FuncCtor {
                binders,
                body,
                span,
            } => {
                let saved = self.bound.len();
                let mapped_binders = binders
                    .iter()
                    .map(|b| Binder {
                        set: Box::new(self.map_expr(&b.set)),
                        pattern: self.bind_pattern(&b.pattern),
                        span: b.span,
                    })
                    .collect();
                let mapped_body = self.map_expr(body);
                self.bound.truncate(saved);
                HirExpr::FuncCtor {
                    binders: mapped_binders,
                    body: Box::new(mapped_body),
                    span: *span,
                }
            }
            HirExpr::RecFunc {
                self_local,
                binders,
                body,
                span,
            } => {
                let saved = self.bound.len();
                let mapped_binders = binders
                    .iter()
                    .map(|b| Binder {
                        set: Box::new(self.map_expr(&b.set)),
                        pattern: self.bind_pattern(&b.pattern),
                        span: b.span,
                    })
                    .collect();
                let canon_self = self.bind_local_at(saved, *self_local);
                let mapped_body = self.map_expr(body);
                self.bound.truncate(saved);
                HirExpr::RecFunc {
                    self_local: canon_self,
                    binders: mapped_binders,
                    body: Box::new(mapped_body),
                    span: *span,
                }
            }
            HirExpr::FuncSet {
                domain,
                codomain,
                span,
            } => HirExpr::FuncSet {
                domain: Box::new(self.map_expr(domain)),
                codomain: Box::new(self.map_expr(codomain)),
                span: *span,
            },
            HirExpr::FuncApp { func, args, span } => HirExpr::FuncApp {
                func: Box::new(self.map_expr(func)),
                args: args.iter().map(|a| self.map_expr(a)).collect(),
                span: *span,
            },
            HirExpr::Domain(e, span) => HirExpr::Domain(Box::new(self.map_expr(e)), *span),
            HirExpr::RecordCtor(fields, span) => HirExpr::RecordCtor(
                fields.iter().map(|(k, v)| (*k, self.map_expr(v))).collect(),
                *span,
            ),
            HirExpr::RecordSet(fields, span) => HirExpr::RecordSet(
                fields.iter().map(|(k, v)| (*k, self.map_expr(v))).collect(),
                *span,
            ),
            HirExpr::FieldAccess {
                record,
                field,
                span,
            } => HirExpr::FieldAccess {
                record: Box::new(self.map_expr(record)),
                field: *field,
                span: *span,
            },
            HirExpr::Except {
                base,
                updates,
                span,
            } => {
                let mapped_base = self.map_expr(base);
                let mapped_updates = updates
                    .iter()
                    .map(|u| {
                        let mapped_path = u
                            .path
                            .iter()
                            .map(|step| match step {
                                ExceptStep::Field(f) => ExceptStep::Field(*f),
                                ExceptStep::Index(es) => {
                                    ExceptStep::Index(es.iter().map(|e| self.map_expr(e)).collect())
                                }
                            })
                            .collect();
                        let saved = self.bound.len();
                        let canon_at = self.bind_local(u.at_local);
                        let mapped_val = self.map_expr(&u.value);
                        self.bound.truncate(saved);
                        ExceptUpdate {
                            path: mapped_path,
                            at_local: canon_at,
                            value: mapped_val,
                            span: u.span,
                        }
                    })
                    .collect();
                HirExpr::Except {
                    base: Box::new(mapped_base),
                    updates: mapped_updates,
                    span: *span,
                }
            }
            HirExpr::Tuple(items, span) => {
                HirExpr::Tuple(items.iter().map(|e| self.map_expr(e)).collect(), *span)
            }
            HirExpr::Prime(e, span) => HirExpr::Prime(Box::new(self.map_expr(e)), *span),
            HirExpr::Unchanged(e, span) => HirExpr::Unchanged(Box::new(self.map_expr(e)), *span),
            HirExpr::Enabled(e, span) => HirExpr::Enabled(Box::new(self.map_expr(e)), *span),
            HirExpr::Builtin { op, args, span } => HirExpr::Builtin {
                op: *op,
                args: args.iter().map(|a| self.map_expr(a)).collect(),
                span: *span,
            },
            HirExpr::Always(e, span) => HirExpr::Always(Box::new(self.map_expr(e)), *span),
            HirExpr::Eventually(e, span) => HirExpr::Eventually(Box::new(self.map_expr(e)), *span),
            HirExpr::LeadsTo(a, b, span) => HirExpr::LeadsTo(
                Box::new(self.map_expr(a)),
                Box::new(self.map_expr(b)),
                *span,
            ),
            HirExpr::BoxAction { action, vars, span } => HirExpr::BoxAction {
                action: Box::new(self.map_expr(action)),
                vars: Box::new(self.map_expr(vars)),
                span: *span,
            },
            HirExpr::AngleAction { action, vars, span } => HirExpr::AngleAction {
                action: Box::new(self.map_expr(action)),
                vars: Box::new(self.map_expr(vars)),
                span: *span,
            },
            HirExpr::WeakFairness { vars, action, span } => HirExpr::WeakFairness {
                vars: Box::new(self.map_expr(vars)),
                action: Box::new(self.map_expr(action)),
                span: *span,
            },
            HirExpr::StrongFairness { vars, action, span } => HirExpr::StrongFairness {
                vars: Box::new(self.map_expr(vars)),
                action: Box::new(self.map_expr(action)),
                span: *span,
            },
            HirExpr::ActionCompose(a, b, span) => HirExpr::ActionCompose(
                Box::new(self.map_expr(a)),
                Box::new(self.map_expr(b)),
                *span,
            ),
            HirExpr::WhilePlus(a, b, span) => HirExpr::WhilePlus(
                Box::new(self.map_expr(a)),
                Box::new(self.map_expr(b)),
                *span,
            ),
            HirExpr::TempForall { vars, body, span } => {
                let saved = self.bound.len();
                let mapped_vars = vars.iter().map(|v| self.bind_local(*v)).collect();
                let mapped_body = self.map_expr(body);
                self.bound.truncate(saved);
                HirExpr::TempForall {
                    vars: mapped_vars,
                    body: Box::new(mapped_body),
                    span: *span,
                }
            }
            HirExpr::TempExists { vars, body, span } => {
                let saved = self.bound.len();
                let mapped_vars = vars.iter().map(|v| self.bind_local(*v)).collect();
                let mapped_body = self.map_expr(body);
                self.bound.truncate(saved);
                HirExpr::TempExists {
                    vars: mapped_vars,
                    body: Box::new(mapped_body),
                    span: *span,
                }
            }
            HirExpr::EnabledVar {
                scope_id,
                slot,
                unprimed,
                span,
            } => HirExpr::EnabledVar {
                scope_id: *scope_id,
                slot: *slot,
                unprimed: Box::new(self.map_expr(unprimed)),
                span: *span,
            },
            HirExpr::EnabledScope {
                scope_id,
                body,
                num_vars,
                span,
            } => HirExpr::EnabledScope {
                scope_id: *scope_id,
                body: Box::new(self.map_expr(body)),
                num_vars: *num_vars,
                span: *span,
            },
        }
    }
}

fn normalize_wire_binding(b: &SetPredWireBinding) -> SetPredWireBinding {
    match b {
        SetPredWireBinding::Val(v) => SetPredWireBinding::Val(v.clone()),
        SetPredWireBinding::Call(c) => SetPredWireBinding::Call(match c {
            SetPredWireCallable::OpRef(op) => SetPredWireCallable::OpRef(*op),
            SetPredWireCallable::Lambda {
                params,
                body,
                captured,
            } => {
                let mut inner = ClosureAlphaMapper::new();
                let norm_params = params.iter().map(|p| inner.bind_local(*p)).collect();
                let norm_body = inner.map_expr(body);
                let norm_cap = normalize_wire_bindings(&mut inner, captured);
                SetPredWireCallable::Lambda {
                    params: norm_params,
                    body: norm_body,
                    captured: norm_cap,
                }
            }
            SetPredWireCallable::LocalOp {
                def,
                siblings,
                captured,
            } => {
                let mut inner = ClosureAlphaMapper::new();
                let mut sib_canon = Vec::with_capacity(siblings.len());
                if siblings.is_empty() {
                    let canon_def = inner.bind_local(def.local);
                    let norm_def = inner.map_local_op_body(def, canon_def);
                    let norm_cap = normalize_wire_bindings(&mut inner, captured);
                    SetPredWireCallable::LocalOp {
                        def: norm_def,
                        siblings: Vec::new(),
                        captured: norm_cap,
                    }
                } else {
                    for s in siblings {
                        sib_canon.push(inner.bind_local(s.local));
                    }
                    let canon_def = siblings
                        .iter()
                        .zip(sib_canon.iter())
                        .find(|(s, _)| s.local == def.local)
                        .map_or_else(|| inner.bind_local(def.local), |(_, &c)| c);
                    let norm_def = inner.map_local_op_body(def, canon_def);
                    let norm_sibs = siblings
                        .iter()
                        .zip(sib_canon.iter())
                        .map(|(s, &c)| inner.map_local_op_body(s, c))
                        .collect();
                    let norm_cap = normalize_wire_bindings(&mut inner, captured);
                    SetPredWireCallable::LocalOp {
                        def: norm_def,
                        siblings: norm_sibs,
                        captured: norm_cap,
                    }
                }
            }
        }),
        SetPredWireBinding::Lazy {
            expr,
            captured,
            siblings,
            in_prime,
            memoize,
            enabled_scope_id,
            cached,
        } => {
            let mut inner = ClosureAlphaMapper::new();
            let sib_canon: Vec<_> = siblings.iter().map(|s| inner.bind_local(s.local)).collect();
            let norm_expr = inner.map_expr(expr);
            let norm_sibs = siblings
                .iter()
                .zip(sib_canon.iter())
                .map(|(s, &c)| inner.map_local_op_body(s, c))
                .collect();
            let norm_cap = normalize_wire_bindings(&mut inner, captured);
            SetPredWireBinding::Lazy {
                expr: norm_expr,
                captured: norm_cap,
                siblings: norm_sibs,
                in_prime: *in_prime,
                memoize: *memoize,
                enabled_scope_id: *enabled_scope_id,
                cached: cached.clone(),
            }
        }
    }
}

fn normalize_wire_bindings(
    mapper: &mut ClosureAlphaMapper,
    bindings: &[(crate::intern::LocalId, SetPredWireBinding)],
) -> Vec<(crate::intern::LocalId, SetPredWireBinding)> {
    let mut latest: Vec<(crate::intern::LocalId, &SetPredWireBinding)> = Vec::new();
    for (id, b) in bindings.iter().rev() {
        if !latest.iter().any(|(seen, _)| *seen == *id) {
            latest.push((*id, b));
        }
    }
    latest.reverse();

    let mut out = Vec::with_capacity(latest.len());
    for &(orig_id, canon_id) in &mapper.free {
        if let Some((_, b)) = latest.iter().find(|(id, _)| *id == orig_id) {
            out.push((canon_id, normalize_wire_binding(b)));
        }
    }
    for (orig_id, b) in latest {
        if !mapper.free.iter().any(|(id, _)| *id == orig_id) {
            let canon_id = mapper.alloc_id();
            out.push((canon_id, normalize_wire_binding(b)));
        }
    }
    out.sort_by_key(|(id, _)| id.0);
    out
}

/// Alpha-normalizes all bound and captured [`LocalId`]s inside a [`SetPredWireRepr`]
/// deterministically in binder/traversal order.
#[must_use]
pub fn alpha_normalize_set_pred_wire_repr(repr: &SetPredWireRepr) -> SetPredWireRepr {
    let mut mapper = ClosureAlphaMapper::new();
    let pattern = mapper.bind_pattern(&repr.pattern);
    let pred = mapper.map_expr(&repr.pred);
    let captured_locals = normalize_wire_bindings(&mut mapper, &repr.captured_locals);
    SetPredWireRepr {
        pattern,
        pred,
        view: repr.view.clone(),
        in_prime: repr.in_prime,
        captured_locals,
        solver_let_seqs: repr.solver_let_seqs.clone(),
        atom_perm: repr.atom_perm.clone(),
    }
}

#[allow(clippy::too_many_lines)]
fn eval_simple_wire_expr(
    expr: &crate::hir::HirExpr,
    env: &[(crate::intern::LocalId, Value)],
) -> Option<Value> {
    use crate::hir::{BinOp, HirExpr, UnaryOp};
    let sp = Span::default();
    match expr {
        HirExpr::Bool(b) => Some(Value::Bool(*b)),
        HirExpr::Int(n) => Some(Value::Int(*n)),
        HirExpr::Str(s) => Some(Value::Str(*s)),
        HirExpr::LocalVar { local, .. } => env
            .iter()
            .rev()
            .find(|(lid, _)| lid == local)
            .map(|(_, v)| v.clone()),
        HirExpr::Tuple(items, _) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(eval_simple_wire_expr(item, env)?);
            }
            Some(Value::Seq(Arc::from(out)))
        }
        HirExpr::SetEnum(items, _) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(eval_simple_wire_expr(item, env)?);
            }
            Value::make_set_enum(out, sp).ok()
        }
        HirExpr::RecordCtor(fields, _) => {
            let mut out = Vec::with_capacity(fields.len());
            for (k, v) in fields {
                out.push((*k, eval_simple_wire_expr(v, env)?));
            }
            Some(Value::make_record(out))
        }
        HirExpr::Not(inner, _) => {
            let Value::Bool(b) = eval_simple_wire_expr(inner, env)? else {
                return None;
            };
            Some(Value::Bool(!b))
        }
        HirExpr::And(items, _) => {
            for it in items {
                let Value::Bool(b) = eval_simple_wire_expr(it, env)? else {
                    return None;
                };
                if !b {
                    return Some(Value::Bool(false));
                }
            }
            Some(Value::Bool(true))
        }
        HirExpr::Or(items, _) => {
            for it in items {
                let Value::Bool(b) = eval_simple_wire_expr(it, env)? else {
                    return None;
                };
                if b {
                    return Some(Value::Bool(true));
                }
            }
            Some(Value::Bool(false))
        }
        HirExpr::Implies(lhs, rhs, _) => {
            let Value::Bool(l) = eval_simple_wire_expr(lhs, env)? else {
                return None;
            };
            if !l {
                return Some(Value::Bool(true));
            }
            let Value::Bool(r) = eval_simple_wire_expr(rhs, env)? else {
                return None;
            };
            Some(Value::Bool(r))
        }
        HirExpr::Iff(lhs, rhs, _) => {
            let Value::Bool(l) = eval_simple_wire_expr(lhs, env)? else {
                return None;
            };
            let Value::Bool(r) = eval_simple_wire_expr(rhs, env)? else {
                return None;
            };
            Some(Value::Bool(l == r))
        }
        HirExpr::UnaryOp {
            op, expr: inner, ..
        } => {
            let v = eval_simple_wire_expr(inner, env)?;
            match op {
                UnaryOp::Neg => {
                    if let Value::Int(n) = v {
                        n.checked_neg().map(Value::Int)
                    } else {
                        v.arith_neg(sp).ok()
                    }
                }
            }
        }
        HirExpr::BinOp { op, lhs, rhs, .. } => match op {
            BinOp::Eq => {
                let l = eval_simple_wire_expr(lhs, env)?;
                let r = eval_simple_wire_expr(rhs, env)?;
                l.tla_expr_eq(&r, sp).ok().map(Value::Bool)
            }
            BinOp::Neq => {
                let l = eval_simple_wire_expr(lhs, env)?;
                let r = eval_simple_wire_expr(rhs, env)?;
                l.tla_expr_eq(&r, sp).ok().map(|b| Value::Bool(!b))
            }
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::IntDiv | BinOp::Mod | BinOp::Pow => {
                let l = eval_simple_wire_expr(lhs, env)?;
                let r = eval_simple_wire_expr(rhs, env)?;
                Value::arith_binop(*op, &l, &r, sp).ok()
            }
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let (Value::Int(l), Value::Int(r)) = (
                    eval_simple_wire_expr(lhs, env)?,
                    eval_simple_wire_expr(rhs, env)?,
                ) else {
                    return None;
                };
                let ord = l.cmp(&r);
                Some(Value::Bool(match op {
                    BinOp::Lt => ord.is_lt(),
                    BinOp::Le => ord.is_le(),
                    BinOp::Gt => ord.is_gt(),
                    BinOp::Ge => ord.is_ge(),
                    _ => unreachable!(),
                }))
            }
            BinOp::Range => {
                let (Value::Int(l), Value::Int(r)) = (
                    eval_simple_wire_expr(lhs, env)?,
                    eval_simple_wire_expr(rhs, env)?,
                ) else {
                    return None;
                };
                Some(Value::make_int_range(l, r))
            }
            BinOp::In | BinOp::NotIn => {
                let l = eval_simple_wire_expr(lhs, env)?;
                let r = eval_simple_wire_expr(rhs, env)?;
                let has = r.contains_expr(&l, sp).ok()?;
                Some(Value::Bool(if *op == BinOp::In { has } else { !has }))
            }
            _ => None,
        },
        HirExpr::If {
            cond,
            then_br,
            else_br,
            ..
        } => {
            let Value::Bool(c) = eval_simple_wire_expr(cond, env)? else {
                return None;
            };
            if c {
                eval_simple_wire_expr(then_br, env)
            } else {
                eval_simple_wire_expr(else_br, env)
            }
        }
        HirExpr::Let { defs, body, .. } => {
            let mut keep = vec![false; defs.len()];
            let mut changed = true;
            while changed {
                changed = false;
                for (i, d) in defs.iter().enumerate() {
                    if keep[i] {
                        continue;
                    }
                    let used = body.uses_local(d.local)
                        || defs
                            .iter()
                            .enumerate()
                            .any(|(j, d2)| j != i && keep[j] && d2.body.uses_local(d.local));
                    if used {
                        keep[i] = true;
                        changed = true;
                    }
                }
            }
            let mut sub_env = env.to_vec();
            for (d, needed) in defs.iter().zip(keep) {
                if !needed {
                    continue;
                }
                if !d.params.is_empty() {
                    return None;
                }
                let v = eval_simple_wire_expr(&d.body, &sub_env)?;
                sub_env.push((d.local, v));
            }
            eval_simple_wire_expr(body, &sub_env)
        }
        _ => None,
    }
}

fn extract_binder_eq_vals(
    cond: &crate::hir::HirExpr,
    binder_lids: &[crate::intern::LocalId],
    val_env: &[(crate::intern::LocalId, Value)],
    out: &mut [Option<Value>],
) -> bool {
    use crate::hir::{BinOp, HirExpr};
    match cond {
        HirExpr::And(items, _) => items
            .iter()
            .all(|it| extract_binder_eq_vals(it, binder_lids, val_env, out)),
        HirExpr::BinOp {
            op: BinOp::Eq,
            lhs,
            rhs,
            ..
        } => {
            let (lid, val_expr) = match (lhs.as_ref(), rhs.as_ref()) {
                (HirExpr::LocalVar { local, .. }, other) if binder_lids.contains(local) => {
                    (*local, other)
                }
                (other, HirExpr::LocalVar { local, .. }) if binder_lids.contains(local) => {
                    (*local, other)
                }
                _ => return false,
            };
            if binder_lids.iter().any(|b| val_expr.uses_local(*b)) {
                return false;
            }
            let Some(pos) = binder_lids.iter().position(|b| *b == lid) else {
                return false;
            };
            let Some(v) = eval_simple_wire_expr(val_expr, val_env) else {
                return false;
            };
            if let Some(existing) = &out[pos] {
                return existing.tla_expr_eq(&v, Span::default()).unwrap_or(false);
            }
            out[pos] = Some(v);
            true
        }
        _ => false,
    }
}

#[allow(clippy::too_many_lines)]
fn normalize_lazy_func_wire_repr(repr: LazyFuncWireRepr) -> LazyFuncWireRepr {
    use crate::hir::{BinderPattern, HirExpr};
    use crate::intern::LocalId;
    let sp = Span::default();
    match repr.eval {
        LazyFuncEvalWireRepr::Const { domain, val } => {
            let mut overrides: Vec<(Value, Value)> = repr
                .overrides
                .into_iter()
                .filter(|(_, v)| v != &val)
                .collect();
            overrides.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
            LazyFuncWireRepr {
                eval: LazyFuncEvalWireRepr::Const { domain, val },
                overrides,
            }
        }
        LazyFuncEvalWireRepr::Lambda { domain, entries } => {
            let mut overrides = repr.overrides;
            overrides.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
            LazyFuncWireRepr {
                eval: LazyFuncEvalWireRepr::Lambda { domain, entries },
                overrides,
            }
        }
        LazyFuncEvalWireRepr::Runtime {
            domain,
            self_local,
            binders,
            mut body,
            view,
            in_prime,
            mut captured_locals,
            solver_let_seqs,
            atom_perm,
        } => {
            let can_norm = self_local.is_none()
                && !in_prime
                && !binders.is_empty()
                && binders
                    .iter()
                    .all(|b| matches!(b.pattern, BinderPattern::Single(_)));
            if !can_norm {
                let mut overrides = repr.overrides;
                overrides.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
                return LazyFuncWireRepr {
                    eval: LazyFuncEvalWireRepr::Runtime {
                        domain,
                        self_local,
                        binders,
                        body,
                        view,
                        in_prime,
                        captured_locals,
                        solver_let_seqs,
                        atom_perm,
                    },
                    overrides,
                };
            }
            let binder_lids: Vec<LocalId> = binders
                .iter()
                .filter_map(|b| match b.pattern {
                    BinderPattern::Single(lid) => Some(lid),
                    _ => None,
                })
                .collect();
            let val_env: Vec<(LocalId, Value)> = captured_locals
                .iter()
                .filter_map(|(lid, wb)| match wb {
                    SetPredWireBinding::Val(v) => Some((*lid, v.clone())),
                    _ => None,
                })
                .collect();
            let mut peeled: Vec<(Value, Value)> = Vec::new();
            let wrap_used_let_frames =
                |frames: &[(Vec<crate::hir::LocalOpDef>, Vec<u32>, Span)],
                 mut inner: HirExpr|
                 -> HirExpr {
                    for (defs, inst_seqs, span) in frames.iter().rev() {
                        let mut keep = vec![false; defs.len()];
                        let mut changed = true;
                        while changed {
                            changed = false;
                            for (i, d) in defs.iter().enumerate() {
                                if keep[i] {
                                    continue;
                                }
                                let used = inner.uses_local(d.local)
                                    || defs.iter().enumerate().any(|(j, d2)| {
                                        j != i && keep[j] && d2.body.uses_local(d.local)
                                    });
                                if used {
                                    keep[i] = true;
                                    changed = true;
                                }
                            }
                        }
                        let kept_defs: Vec<crate::hir::LocalOpDef> = defs
                            .iter()
                            .zip(keep)
                            .filter(|&(_, k)| k)
                            .map(|(d, _)| d.clone())
                            .collect();
                        if !kept_defs.is_empty() {
                            inner = HirExpr::Let {
                                defs: kept_defs,
                                body: Box::new(inner),
                                inst_seqs: inst_seqs.clone(),
                                span: *span,
                            };
                        }
                    }
                    inner
                };
            #[allow(clippy::while_let_loop)]
            loop {
                let mut let_frames: Vec<(Vec<crate::hir::LocalOpDef>, Vec<u32>, Span)> = Vec::new();
                let mut cur_expr: &HirExpr = body.as_ref();
                let mut valid_frames = true;
                while let HirExpr::Let {
                    defs,
                    body: inner,
                    inst_seqs,
                    span,
                } = cur_expr
                {
                    if defs
                        .iter()
                        .any(|d| !d.params.is_empty() || binder_lids.contains(&d.local))
                    {
                        valid_frames = false;
                        break;
                    }
                    let_frames.push((defs.clone(), inst_seqs.clone(), *span));
                    cur_expr = inner.as_ref();
                }
                if !valid_frames {
                    break;
                }
                let HirExpr::If {
                    cond,
                    then_br,
                    else_br,
                    ..
                } = cur_expr
                else {
                    break;
                };
                if let_frames
                    .iter()
                    .any(|(defs, _, _)| defs.iter().any(|d| cond.uses_local(d.local)))
                {
                    break;
                }
                let mut matched = vec![None; binder_lids.len()];
                if !extract_binder_eq_vals(cond, &binder_lids, &val_env, &mut matched)
                    || matched.iter().any(Option::is_none)
                {
                    break;
                }
                let raw_vals: Vec<Value> = matched.into_iter().flatten().collect();
                let raw_key = if raw_vals.len() == 1 {
                    raw_vals[0].clone()
                } else {
                    Value::Seq(Arc::from(raw_vals.clone()))
                };
                let Ok(canon_key) =
                    raw_key.canonicalize_finite_lazy_sets_preserving_unenum_funcs(sp)
                else {
                    break;
                };
                match domain.contains_expr(&canon_key, sp) {
                    Ok(true) => {
                        let mut branch_env = val_env.clone();
                        for (lid, v) in binder_lids.iter().zip(raw_vals) {
                            branch_env.push((*lid, v));
                        }
                        let then_expr = wrap_used_let_frames(&let_frames, (**then_br).clone());
                        let Some(tv) = eval_simple_wire_expr(&then_expr, &branch_env) else {
                            break;
                        };
                        if !peeled
                            .iter()
                            .any(|(ek, _)| ek.tla_expr_eq(&canon_key, sp).unwrap_or(false))
                        {
                            peeled.push((canon_key, tv));
                        }
                        body = Box::new(wrap_used_let_frames(&let_frames, (**else_br).clone()));
                    }
                    Ok(false) => {
                        body = Box::new(wrap_used_let_frames(&let_frames, (**else_br).clone()));
                    }
                    Err(_) => break,
                }
            }
            let mut merged_ov = repr.overrides;
            for (pk, pv) in peeled {
                if !merged_ov
                    .iter()
                    .any(|(ek, _)| ek.tla_expr_eq(&pk, sp).unwrap_or(false))
                {
                    merged_ov.push((pk, pv));
                }
            }
            if !binder_lids.iter().any(|lid| body.uses_local(*lid))
                && let Some(cval) = eval_simple_wire_expr(&body, &val_env)
            {
                merged_ov.retain(|(_, v)| v != &cval);
                merged_ov.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
                return LazyFuncWireRepr {
                    eval: LazyFuncEvalWireRepr::Const { domain, val: cval },
                    overrides: merged_ov,
                };
            }
            merged_ov.retain(|(k, v)| {
                let mut branch_env = val_env.clone();
                if binder_lids.len() == 1 {
                    branch_env.push((binder_lids[0], k.clone()));
                } else if let Value::Seq(items) = k
                    && items.len() == binder_lids.len()
                {
                    for (lid, item) in binder_lids.iter().zip(items.iter()) {
                        branch_env.push((*lid, item.clone()));
                    }
                } else {
                    return true;
                }
                eval_simple_wire_expr(&body, &branch_env).is_none_or(|bv| bv != *v)
            });
            merged_ov.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
            captured_locals.retain(|(lid, _)| !binder_lids.contains(lid) && body.uses_local(*lid));
            let norm_eval =
                alpha_normalize_lazy_func_eval_wire_repr(&LazyFuncEvalWireRepr::Runtime {
                    domain,
                    self_local,
                    binders,
                    body,
                    view,
                    in_prime,
                    captured_locals,
                    solver_let_seqs,
                    atom_perm,
                });
            LazyFuncWireRepr {
                eval: norm_eval,
                overrides: merged_ov,
            }
        }
    }
}

/// Alpha-normalizes all bound and captured [`LocalId`]s inside a [`LazyFuncEvalWireRepr`]
/// deterministically in binder/traversal order.
#[must_use]
pub fn alpha_normalize_lazy_func_eval_wire_repr(
    repr: &LazyFuncEvalWireRepr,
) -> LazyFuncEvalWireRepr {
    match repr {
        LazyFuncEvalWireRepr::Const { domain, val } => LazyFuncEvalWireRepr::Const {
            domain: domain.clone(),
            val: val.clone(),
        },
        LazyFuncEvalWireRepr::Lambda { domain, entries } => LazyFuncEvalWireRepr::Lambda {
            domain: domain.clone(),
            entries: entries.clone(),
        },
        LazyFuncEvalWireRepr::Runtime {
            domain,
            self_local,
            binders,
            body,
            view,
            in_prime,
            captured_locals,
            solver_let_seqs,
            atom_perm,
        } => {
            let mut mapper = ClosureAlphaMapper::new();
            let norm_binders = binders
                .iter()
                .map(|b| crate::hir::Binder {
                    set: Box::new(mapper.map_expr(&b.set)),
                    pattern: mapper.bind_pattern(&b.pattern),
                    span: b.span,
                })
                .collect();
            let norm_self = self_local.map(|sl| mapper.bind_local_at(0, sl));
            let norm_body = Box::new(mapper.map_expr(body));
            let norm_caps = normalize_wire_bindings(&mut mapper, captured_locals);
            LazyFuncEvalWireRepr::Runtime {
                domain: domain.clone(),
                self_local: norm_self,
                binders: norm_binders,
                body: norm_body,
                view: view.clone(),
                in_prime: *in_prime,
                captured_locals: norm_caps,
                solver_let_seqs: solver_let_seqs.clone(),
                atom_perm: atom_perm.clone(),
            }
        }
    }
}

fn lazy_func_eval_wire_eq(a: &LazyFuncEvalWireRepr, b: &LazyFuncEvalWireRepr) -> bool {
    let a_norm;
    let b_norm;
    let (ra, rb) = match (a, b) {
        (LazyFuncEvalWireRepr::Runtime { .. }, LazyFuncEvalWireRepr::Runtime { .. }) => {
            a_norm = alpha_normalize_lazy_func_eval_wire_repr(a);
            b_norm = alpha_normalize_lazy_func_eval_wire_repr(b);
            (&a_norm, &b_norm)
        }
        _ => (a, b),
    };
    match (ra, rb) {
        (
            LazyFuncEvalWireRepr::Const {
                domain: da,
                val: va,
            },
            LazyFuncEvalWireRepr::Const {
                domain: db,
                val: vb,
            },
        ) => da == db && va == vb,
        (
            LazyFuncEvalWireRepr::Lambda {
                domain: da,
                entries: ea,
            },
            LazyFuncEvalWireRepr::Lambda {
                domain: db,
                entries: eb,
            },
        ) => da == db && ea == eb,
        (
            LazyFuncEvalWireRepr::Runtime {
                domain: da,
                self_local: sla,
                binders: bia,
                body: boa,
                view: va,
                in_prime: ipa,
                captured_locals: ca,
                solver_let_seqs: sqa,
                atom_perm: apa,
            },
            LazyFuncEvalWireRepr::Runtime {
                domain: db,
                self_local: slb,
                binders: bib,
                body: bob,
                view: vb,
                in_prime: ipb,
                captured_locals: cb,
                solver_let_seqs: sqb,
                atom_perm: apb,
            },
        ) => {
            da == db
                && sla == slb
                && bia.len() == bib.len()
                && bia
                    .iter()
                    .zip(bib.iter())
                    .all(|(x, y)| x.pattern.to_semantic_bytes() == y.pattern.to_semantic_bytes())
                && boa.to_semantic_bytes() == bob.to_semantic_bytes()
                && ipa == ipb
                && sqa == sqb
                && apa == apb
                && set_pred_wire_view_eq(va, vb)
                && set_pred_wire_bindings_eq(ca, cb)
        }
        _ => false,
    }
}

fn lazy_func_eval_wire_cmp(a: &LazyFuncEvalWireRepr, b: &LazyFuncEvalWireRepr) -> Ordering {
    let rank = |r: &LazyFuncEvalWireRepr| -> u8 {
        match r {
            LazyFuncEvalWireRepr::Const { .. } => 0,
            LazyFuncEvalWireRepr::Lambda { .. } => 1,
            LazyFuncEvalWireRepr::Runtime { .. } => 2,
        }
    };
    let ra = rank(a);
    let rb = rank(b);
    if ra != rb {
        return ra.cmp(&rb);
    }
    let a_norm;
    let b_norm;
    let (ea, eb) = match (a, b) {
        (LazyFuncEvalWireRepr::Runtime { .. }, LazyFuncEvalWireRepr::Runtime { .. }) => {
            a_norm = alpha_normalize_lazy_func_eval_wire_repr(a);
            b_norm = alpha_normalize_lazy_func_eval_wire_repr(b);
            (&a_norm, &b_norm)
        }
        _ => (a, b),
    };
    match (ea, eb) {
        (
            LazyFuncEvalWireRepr::Const {
                domain: da,
                val: va,
            },
            LazyFuncEvalWireRepr::Const {
                domain: db,
                val: vb,
            },
        ) => da.cmp(db).then_with(|| va.cmp(vb)),
        (
            LazyFuncEvalWireRepr::Lambda {
                domain: da,
                entries: ea,
            },
            LazyFuncEvalWireRepr::Lambda {
                domain: db,
                entries: eb,
            },
        ) => da.cmp(db).then_with(|| ea.cmp(eb)),
        (
            LazyFuncEvalWireRepr::Runtime {
                domain: da,
                self_local: sla,
                binders: bia,
                body: boa,
                view: va,
                in_prime: ipa,
                captured_locals: ca,
                solver_let_seqs: sqa,
                atom_perm: apa,
            },
            LazyFuncEvalWireRepr::Runtime {
                domain: db,
                self_local: slb,
                binders: bib,
                body: bob,
                view: vb,
                in_prime: ipb,
                captured_locals: cb,
                solver_let_seqs: sqb,
                atom_perm: apb,
            },
        ) => da
            .cmp(db)
            .then_with(|| sla.map(|x| x.0).cmp(&slb.map(|x| x.0)))
            .then_with(|| ipa.cmp(ipb))
            .then_with(|| sqa.cmp(sqb))
            .then_with(|| apa.cmp(apb))
            .then_with(|| bia.len().cmp(&bib.len()))
            .then_with(|| {
                for (x, y) in bia.iter().zip(bib.iter()) {
                    let o = x
                        .pattern
                        .to_semantic_bytes()
                        .cmp(&y.pattern.to_semantic_bytes());
                    if o != Ordering::Equal {
                        return o;
                    }
                }
                Ordering::Equal
            })
            .then_with(|| boa.to_semantic_bytes().cmp(&bob.to_semantic_bytes()))
            .then_with(|| set_pred_wire_view_cmp(va, vb))
            .then_with(|| set_pred_wire_bindings_cmp(ca, cb)),
        _ => unreachable!("rank matched"),
    }
}

pub(crate) fn set_pred_wire_repr_eq(a: &SetPredWireRepr, b: &SetPredWireRepr) -> bool {
    let a = alpha_normalize_set_pred_wire_repr(a);
    let b = alpha_normalize_set_pred_wire_repr(b);
    a.pattern.to_semantic_bytes() == b.pattern.to_semantic_bytes()
        && a.pred.to_semantic_bytes() == b.pred.to_semantic_bytes()
        && a.in_prime == b.in_prime
        && a.solver_let_seqs == b.solver_let_seqs
        && a.atom_perm == b.atom_perm
        && set_pred_wire_view_eq(&a.view, &b.view)
        && set_pred_wire_bindings_eq(&a.captured_locals, &b.captured_locals)
}

pub(crate) fn set_pred_wire_repr_cmp(a: &SetPredWireRepr, b: &SetPredWireRepr) -> Ordering {
    let a = alpha_normalize_set_pred_wire_repr(a);
    let b = alpha_normalize_set_pred_wire_repr(b);
    a.in_prime
        .cmp(&b.in_prime)
        .then_with(|| a.solver_let_seqs.cmp(&b.solver_let_seqs))
        .then_with(|| a.atom_perm.cmp(&b.atom_perm))
        .then_with(|| {
            a.pattern
                .to_semantic_bytes()
                .cmp(&b.pattern.to_semantic_bytes())
        })
        .then_with(|| a.pred.to_semantic_bytes().cmp(&b.pred.to_semantic_bytes()))
        .then_with(|| set_pred_wire_view_cmp(&a.view, &b.view))
        .then_with(|| set_pred_wire_bindings_cmp(&a.captured_locals, &b.captured_locals))
}

fn feed_set_pred_wire_repr_fp(repr: &SetPredWireRepr, h: &mut Sip128) -> EvalResult<()> {
    let repr = alpha_normalize_set_pred_wire_repr(repr);
    let pat_bytes = repr.pattern.to_semantic_bytes();
    h.write_bytes(&(pat_bytes.len() as u64).to_le_bytes());
    h.write_bytes(&pat_bytes);
    let pred_bytes = repr.pred.to_semantic_bytes();
    h.write_bytes(&(pred_bytes.len() as u64).to_le_bytes());
    h.write_bytes(&pred_bytes);
    h.write_u8(u8::from(repr.in_prime));
    feed_set_pred_wire_view_fp(&repr.view, h)?;
    feed_set_pred_wire_bindings_fp(&repr.captured_locals, h)?;
    h.write_bytes(&(repr.solver_let_seqs.len() as u64).to_le_bytes());
    for &seq in &repr.solver_let_seqs {
        h.write_bytes(&seq.to_le_bytes());
    }
    if !repr.atom_perm.is_empty() {
        h.write_bytes(&(repr.atom_perm.len() as u64).to_le_bytes());
        for &(orig, mapped) in &repr.atom_perm {
            h.write_bytes(&orig.0.to_le_bytes());
            h.write_bytes(&mapped.0.to_le_bytes());
        }
    }
    Ok(())
}

fn feed_set_pred_wire_view_fp(view: &SetPredWireView, h: &mut Sip128) -> EvalResult<()> {
    match view {
        SetPredWireView::Complete {
            cur,
            next,
            enabled_next,
            enabled_cur,
        } => {
            h.write_u8(0);
            h.write_bytes(&(cur.len() as u64).to_le_bytes());
            for slot in cur {
                match slot {
                    None => h.write_u8(0),
                    Some(v) => {
                        h.write_u8(1);
                        v.feed_fingerprint(h)?;
                    }
                }
            }
            match next {
                None => h.write_u8(0),
                Some(ns) => {
                    h.write_u8(1);
                    h.write_bytes(&(ns.len() as u64).to_le_bytes());
                    for slot in ns {
                        match slot {
                            None => h.write_u8(0),
                            Some(v) => {
                                h.write_u8(1);
                                v.feed_fingerprint(h)?;
                            }
                        }
                    }
                }
            }
            match enabled_next {
                None => h.write_u8(0),
                Some((sid, slots)) => {
                    h.write_u8(1);
                    h.write_bytes(&sid.to_le_bytes());
                    h.write_bytes(&(slots.len() as u64).to_le_bytes());
                    for slot in slots {
                        match slot {
                            None => h.write_u8(0),
                            Some(v) => {
                                h.write_u8(1);
                                v.feed_fingerprint(h)?;
                            }
                        }
                    }
                }
            }
            h.write_bytes(&(enabled_cur.len() as u64).to_le_bytes());
            for (sid, vals) in enabled_cur {
                h.write_bytes(&sid.to_le_bytes());
                h.write_bytes(&(vals.len() as u64).to_le_bytes());
                for v in vals {
                    v.feed_fingerprint(h)?;
                }
            }
        }
        SetPredWireView::PartialInit(slots) => {
            h.write_u8(1);
            h.write_bytes(&(slots.len() as u64).to_le_bytes());
            for slot in slots {
                match slot {
                    None => h.write_u8(0),
                    Some(v) => {
                        h.write_u8(1);
                        v.feed_fingerprint(h)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn feed_set_pred_wire_bindings_fp(
    locals: &[(crate::intern::LocalId, SetPredWireBinding)],
    h: &mut Sip128,
) -> EvalResult<()> {
    h.write_bytes(&(locals.len() as u64).to_le_bytes());
    for (lid, b) in locals {
        h.write_bytes(&lid.0.to_le_bytes());
        match b {
            SetPredWireBinding::Val(v) => {
                h.write_u8(0);
                v.feed_structural_set_fp(h)?;
            }
            SetPredWireBinding::Call(c) => {
                h.write_u8(1);
                match c {
                    SetPredWireCallable::OpRef(op) => {
                        h.write_u8(0);
                        h.write_bytes(&op.0.to_le_bytes());
                    }
                    SetPredWireCallable::Lambda {
                        params,
                        body,
                        captured,
                    } => {
                        h.write_u8(1);
                        h.write_bytes(&(params.len() as u64).to_le_bytes());
                        for p in params {
                            h.write_bytes(&p.0.to_le_bytes());
                        }
                        let bbytes = body.to_semantic_bytes();
                        h.write_bytes(&(bbytes.len() as u64).to_le_bytes());
                        h.write_bytes(&bbytes);
                        feed_set_pred_wire_bindings_fp(captured, h)?;
                    }
                    SetPredWireCallable::LocalOp {
                        def,
                        siblings,
                        captured,
                    } => {
                        h.write_u8(2);
                        let dbytes = def.to_semantic_bytes();
                        h.write_bytes(&(dbytes.len() as u64).to_le_bytes());
                        h.write_bytes(&dbytes);
                        h.write_bytes(&(siblings.len() as u64).to_le_bytes());
                        for s in siblings {
                            let sbytes = s.to_semantic_bytes();
                            h.write_bytes(&(sbytes.len() as u64).to_le_bytes());
                            h.write_bytes(&sbytes);
                        }
                        feed_set_pred_wire_bindings_fp(captured, h)?;
                    }
                }
            }
            SetPredWireBinding::Lazy {
                expr,
                captured,
                siblings,
                in_prime,
                memoize: _,
                enabled_scope_id,
                cached: _,
            } => {
                h.write_u8(2);
                let ebytes = expr.to_semantic_bytes();
                h.write_bytes(&(ebytes.len() as u64).to_le_bytes());
                h.write_bytes(&ebytes);
                feed_set_pred_wire_bindings_fp(captured, h)?;
                h.write_bytes(&(siblings.len() as u64).to_le_bytes());
                for s in siblings {
                    let sbytes = s.to_semantic_bytes();
                    h.write_bytes(&(sbytes.len() as u64).to_le_bytes());
                    h.write_bytes(&sbytes);
                }
                h.write_u8(u8::from(*in_prime));
                match enabled_scope_id {
                    None => h.write_u8(0),
                    Some(sid) => {
                        h.write_u8(1);
                        h.write_bytes(&sid.to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(())
}

fn sorted_overrides_cow(ov: &[(Value, Value)]) -> std::borrow::Cow<'_, [(Value, Value)]> {
    if ov.windows(2).all(|w| w[0].0 <= w[1].0) {
        std::borrow::Cow::Borrowed(ov)
    } else {
        let mut sorted = ov.to_vec();
        sorted.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
        std::borrow::Cow::Owned(sorted)
    }
}

fn feed_lazy_func_eval_wire_fp(repr: &LazyFuncEvalWireRepr, h: &mut Sip128) -> EvalResult<()> {
    let norm;
    let repr = if matches!(repr, LazyFuncEvalWireRepr::Runtime { .. }) {
        norm = alpha_normalize_lazy_func_eval_wire_repr(repr);
        &norm
    } else {
        repr
    };
    match repr {
        LazyFuncEvalWireRepr::Const { domain, val } => {
            h.write_u8(0);
            domain.feed_structural_set_fp(h)?;
            val.feed_fingerprint(h)?;
        }
        LazyFuncEvalWireRepr::Lambda { domain, entries } => {
            h.write_u8(1);
            domain.feed_structural_set_fp(h)?;
            h.write_bytes(&(entries.len() as u64).to_le_bytes());
            for (k, v) in entries {
                k.feed_fingerprint(h)?;
                v.feed_fingerprint(h)?;
            }
        }
        LazyFuncEvalWireRepr::Runtime {
            domain,
            self_local,
            binders,
            body,
            view,
            in_prime,
            captured_locals,
            solver_let_seqs,
            atom_perm,
        } => {
            h.write_u8(2);
            domain.feed_structural_set_fp(h)?;
            match self_local {
                None => h.write_u8(0),
                Some(id) => {
                    h.write_u8(1);
                    h.write_bytes(&id.0.to_le_bytes());
                }
            }
            h.write_bytes(&(binders.len() as u64).to_le_bytes());
            for b in binders {
                let bbytes = b.pattern.to_semantic_bytes();
                h.write_bytes(&(bbytes.len() as u64).to_le_bytes());
                h.write_bytes(&bbytes);
            }
            let body_bytes = body.to_semantic_bytes();
            h.write_bytes(&(body_bytes.len() as u64).to_le_bytes());
            h.write_bytes(&body_bytes);
            h.write_u8(u8::from(*in_prime));
            feed_set_pred_wire_view_fp(view, h)?;
            feed_set_pred_wire_bindings_fp(captured_locals, h)?;
            h.write_bytes(&(solver_let_seqs.len() as u64).to_le_bytes());
            for s in solver_let_seqs {
                h.write_bytes(&s.to_le_bytes());
            }
            if !atom_perm.is_empty() {
                h.write_bytes(&(atom_perm.len() as u64).to_le_bytes());
                for &(orig, mapped) in atom_perm {
                    h.write_bytes(&orig.0.to_le_bytes());
                    h.write_bytes(&mapped.0.to_le_bytes());
                }
            }
        }
    }
    Ok(())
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

    #[test]
    #[allow(clippy::too_many_lines)]
    fn m1_2_lazy_func_memoization_except_cycle_and_canonicalization() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct TestLazyEval {
            domain: Value,
            calls: AtomicUsize,
            cycle_at_one: bool,
            self_ref: std::sync::OnceLock<std::sync::Weak<LazyFunc>>,
        }

        impl LazyFuncEval for TestLazyEval {
            fn domain(&self) -> &Value {
                &self.domain
            }

            fn eval_at(&self, key: &Value, span: Span) -> EvalResult<Value> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                let Value::Int(n) = *key else {
                    unreachable!("int domain");
                };
                if self.cycle_at_one && n == 1 {
                    let me = self.self_ref.get().unwrap().upgrade().unwrap();
                    return Value::LazyFunc(me).apply(&Value::Int(1), span);
                }
                if n == 0 {
                    Ok(Value::Int(1))
                } else {
                    let me = self.self_ref.get().unwrap().upgrade().unwrap();
                    let prev = Value::LazyFunc(me).apply(&Value::Int(n - 1), span)?;
                    let Value::Int(pv) = prev else {
                        unreachable!("int val");
                    };
                    Ok(Value::Int(n * pv))
                }
            }

            fn identity_tag(&self) -> usize {
                std::ptr::from_ref(self) as usize
            }
        }

        let sp = Span::default();
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let ev_inf = Arc::new(TestLazyEval {
            domain: nat.clone(),
            calls: AtomicUsize::new(0),
            cycle_at_one: false,
            self_ref: std::sync::OnceLock::new(),
        });
        let lf_inf = Arc::new(LazyFunc::new(ev_inf.clone()));
        let _ = ev_inf.self_ref.set(Arc::downgrade(&lf_inf));
        let v_inf = Value::LazyFunc(lf_inf);

        assert!(v_inf.has_lazy_func());
        assert_eq!(v_inf.apply(&Value::Int(5), sp).unwrap(), Value::Int(120));
        assert_eq!(ev_inf.calls.load(Ordering::Relaxed), 6);
        // Memoized cache hit on repeated call
        assert_eq!(v_inf.apply(&Value::Int(5), sp).unwrap(), Value::Int(120));
        assert_eq!(ev_inf.calls.load(Ordering::Relaxed), 6);
        assert!(v_inf.domain(sp).unwrap().tla_eq(&nat, sp).unwrap());

        // EXCEPT overlay preserves original and overrides only targeted key
        let v_exc = v_inf
            .except_at(
                &[ExceptPathKey::Index(vec![Value::Int(5)])],
                |_| Ok(Value::Int(999)),
                sp,
            )
            .unwrap();
        assert_eq!(v_exc.apply(&Value::Int(5), sp).unwrap(), Value::Int(999));
        assert_eq!(v_exc.apply(&Value::Int(4), sp).unwrap(), Value::Int(24));
        assert_eq!(v_inf.apply(&Value::Int(5), sp).unwrap(), Value::Int(120));

        // Infinite LazyFunc errors InfiniteSet on canonicalization
        assert!(matches!(
            v_inf.to_canonical_func(sp),
            Err(e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // Finite LazyFunc canonicalizes & compares equal to eager Seq
        let ev_fin = Arc::new(TestLazyEval {
            domain: Value::IntRange(1, 3),
            calls: AtomicUsize::new(0),
            cycle_at_one: false,
            self_ref: std::sync::OnceLock::new(),
        });
        let lf_fin = Arc::new(LazyFunc::new(ev_fin.clone()));
        let _ = ev_fin.self_ref.set(Arc::downgrade(&lf_fin));
        let v_fin = Value::LazyFunc(lf_fin);
        let eager = Value::Seq(Arc::from([Value::Int(1), Value::Int(2), Value::Int(6)]));
        // Note: TestLazyEval computes 0! = 1 if domain includes 0, for 1..3: let's inject base 0 in ev_inf; here 1 calls 0 which isn't in 1..3 -> domain error unless 0..2:
        assert!(v_fin.apply(&Value::Int(1), sp).is_err());

        let ev_fin0 = Arc::new(TestLazyEval {
            domain: Value::IntRange(0, 2),
            calls: AtomicUsize::new(0),
            cycle_at_one: false,
            self_ref: std::sync::OnceLock::new(),
        });
        let lf_fin0 = Arc::new(LazyFunc::new(ev_fin0.clone()));
        let _ = ev_fin0.self_ref.set(Arc::downgrade(&lf_fin0));
        let v_fin0 = Value::LazyFunc(lf_fin0);
        let canon0 = v_fin0.to_canonical_func(sp).unwrap();
        let expected0 = Value::make_func(
            vec![
                (Value::Int(0), Value::Int(1)),
                (Value::Int(1), Value::Int(1)),
                (Value::Int(2), Value::Int(2)),
            ],
            sp,
        )
        .unwrap();
        assert!(v_fin0.tla_eq(&expected0, sp).unwrap());
        assert!(canon0.tla_eq(&expected0, sp).unwrap());
        let _ = eager;

        // Cycle detection
        let ev_cyc = Arc::new(TestLazyEval {
            domain: Value::IntRange(1, 2),
            calls: AtomicUsize::new(0),
            cycle_at_one: true,
            self_ref: std::sync::OnceLock::new(),
        });
        let lf_cyc = Arc::new(LazyFunc::new(ev_cyc.clone()));
        let _ = ev_cyc.self_ref.set(Arc::downgrade(&lf_cyc));
        assert!(Value::LazyFunc(lf_cyc).apply(&Value::Int(1), sp).is_err());
    }

    #[test]
    fn m2_1_any_real_infinity_and_ith_element() {
        use crate::hir::BinOp;

        let sp = Span::default();
        let any = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Any)));
        let real_set = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Real)));

        // Any semantics
        assert!(any.contains(&Value::Int(42), sp).unwrap());
        assert!(any.contains(&any, sp).unwrap());
        assert!(!any.is_finite_set(sp).unwrap());
        assert!(Value::IntRange(1, 3).is_subset_of(&any, sp).unwrap());
        assert!(any.is_subset_of(&any, sp).is_err());
        assert!(any.tla_eq(&any, sp).is_err());
        assert!(any.tla_eq(&Value::Int(1), sp).is_err());
        assert!(
            any.intersect(&Value::IntRange(1, 3), sp)
                .unwrap()
                .tla_eq(&Value::IntRange(1, 3), sp)
                .unwrap()
        );
        assert!(
            Value::IntRange(1, 3)
                .set_diff(&any, sp)
                .unwrap()
                .is_empty_set()
        );

        // Real / Infinity semantics
        let half = Value::make_rational(2, 4, sp).unwrap();
        assert_eq!(half, Value::Real(1, 2));
        assert_eq!(Value::make_rational(6, 3, sp).unwrap(), Value::Int(2));
        assert_eq!(
            Value::parse_real_literal("1.25", sp).unwrap(),
            Value::Real(5, 4)
        );
        assert_eq!(
            Value::parse_real_literal("2.00", sp).unwrap(),
            Value::Int(2)
        );
        assert!(Value::make_rational(1, 0, sp).is_err());

        let sum = Value::arith_binop(BinOp::Add, &half, &Value::Real(1, 3), sp).unwrap();
        assert_eq!(sum, Value::Real(5, 6));
        let div = Value::arith_binop(BinOp::RealDiv, &Value::Int(3), &Value::Int(4), sp).unwrap();
        assert_eq!(div, Value::Real(3, 4));
        assert!(Value::arith_cmp(BinOp::Lt, &half, &Value::Int(1), sp).unwrap());
        assert!(
            Value::arith_cmp(BinOp::Gt, &Value::Infinity(false), &Value::Int(999), sp).unwrap()
        );
        assert!(Value::arith_cmp(BinOp::Lt, &Value::Infinity(true), &half, sp).unwrap());
        let intern = InternTable::new();
        assert_eq!(Value::Infinity(false).format_tla(&intern), "Infinity");
        assert_eq!(Value::Infinity(true).format_tla(&intern), "-Infinity");
        assert_eq!(any.format_tla(&intern), "ANY");
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        assert!(nat.is_subset_of(&any, sp).is_err());

        assert!(real_set.contains(&Value::Int(5), sp).unwrap());
        assert!(real_set.contains(&half, sp).unwrap());
        assert!(!real_set.contains(&Value::Infinity(false), sp).unwrap());
        assert!(real_set.contains(&Value::Bool(true), sp).is_err());

        // Non-enumerating FuncSet ith_element & exact_cardinality_u128
        let fs = Value::make_func_set(Value::IntRange(1, 3), Value::IntRange(1, 4));
        assert_eq!(fs.exact_cardinality_u128(sp).unwrap(), 64);
        let e0 = fs.ith_element(0, sp).unwrap();
        let e63 = fs.ith_element(63, sp).unwrap();
        assert!(fs.contains(&e0, sp).unwrap());
        assert!(fs.contains(&e63, sp).unwrap());
        assert_ne!(e0, e63);
    }

    #[test]
    fn m2_2_2_utf16_intern_and_tlc_fp64() {
        let sp = Span::default();
        let intern = InternTable::new();
        assert_eq!(intern.atom_count(), 0);
        let a1 = intern.intern_atom("n1");
        let a2 = intern.intern_atom("n2");
        assert_eq!(intern.atom_count(), 2);
        assert_ne!(a1, a2);

        // Surrogate-pair UTF-8 string "😀" has 2 UTF-16 code units, valid UTF-8.
        let s_emoji = intern.intern_str("😀");
        assert_eq!(intern.str_utf16_len(s_emoji), 2);
        assert!(!intern.has_unpaired_surrogate(s_emoji));
        assert_eq!(intern.get_str_utf16(s_emoji), vec![0xD83D, 0xDE00]);

        // 1-based UTF-16 slicing produces an unpaired surrogate without panicking.
        let units = intern.get_str_utf16(s_emoji);
        let half = intern.intern_utf16_raw(&units[..1]);
        assert_eq!(intern.str_utf16_len(half), 1);
        assert!(intern.has_unpaired_surrogate(half));
        assert_eq!(intern.get_str_utf16(half), vec![0xD83D]);

        // Rejoining high + low surrogates via intern_utf16_raw yields a paired UTF-8 string.
        let mut combined = intern.get_str_utf16(half);
        combined.extend_from_slice(&units[1..2]);
        let rejoined = intern.intern_utf16_raw(&combined);
        assert_eq!(rejoined, s_emoji);
        assert!(!intern.has_unpaired_surrogate(rejoined));

        // Canonical Rabin GF(2^64) FP64 at index 1 matches GraphVizTests.tla golden node IDs.
        assert_eq!(
            super::tlc_fp64(&Value::Int(1), &intern, 1, sp).unwrap(),
            -5_002_151_522_364_771_816
        );
        assert_eq!(
            super::tlc_fp64(&Value::Int(2), &intern, 1, sp).unwrap(),
            -2_714_544_764_469_681_861
        );
        assert_eq!(
            super::tlc_fp64(&Value::Int(3), &intern, 1, sp).unwrap(),
            -427_540_549_684_285_478
        );

        // Equivalent sets across IntRange / Set / LazySet must hash identically.
        let r = Value::IntRange(1, 3);
        let s = Value::Set(Arc::from([Value::Int(1), Value::Int(2), Value::Int(3)]));
        assert_eq!(
            super::tlc_fp64(&r, &intern, 1, sp).unwrap(),
            super::tlc_fp64(&s, &intern, 1, sp).unwrap()
        );
        // Equivalent Seq / 1..N Func must hash identically.
        let seq = Value::Seq(Arc::from([Value::Str(s_emoji), Value::Atom(a1)]));
        let func = Value::make_func(
            vec![
                (Value::Int(1), Value::Str(s_emoji)),
                (Value::Int(2), Value::Atom(a1)),
            ],
            sp,
        )
        .unwrap();
        assert_eq!(
            super::tlc_fp64(&seq, &intern, 0, sp).unwrap(),
            super::tlc_fp64(&func, &intern, 0, sp).unwrap()
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn m3_2_expr_comparability_atom_membership_cardinality_and_set_pred() {
        #[derive(Debug)]
        struct Gt3Pred;
        impl SetPredEval for Gt3Pred {
            fn pred_holds(&self, elem: &Value, _span: Span) -> EvalResult<bool> {
                match elem {
                    Value::Int(n) => Ok(*n > 3),
                    _ => unreachable!("base membership should reject non-ints"),
                }
            }
            fn identity_tag(&self) -> usize {
                1
            }
        }
        let intern = InternTable::new();
        let a_atom = Value::Atom(intern.intern_atom("mv_a"));
        let b_atom = Value::Atom(intern.intern_atom("mv_b"));
        let f_a = intern.intern_str("a");
        let f_b = intern.intern_str("b");
        let sp = Span::default();

        // ModelValue (`Atom`) equality and membership never raise TypeError.
        assert!(!a_atom.tla_expr_eq(&Value::Int(1), sp).unwrap());
        assert!(!a_atom.tla_expr_eq(&Value::Str(f_a), sp).unwrap());
        assert!(!a_atom.tla_expr_eq(&Value::empty_set(), sp).unwrap());
        assert!(a_atom.tla_expr_eq(&a_atom, sp).unwrap());
        assert!(!a_atom.tla_expr_eq(&b_atom, sp).unwrap());

        for bs in [
            BuiltinSet::Nat,
            BuiltinSet::Int,
            BuiltinSet::Str,
            BuiltinSet::Real,
        ] {
            let s = Value::LazySet(Arc::new(LazySet::Builtin(bs)));
            assert!(!s.contains_expr(&a_atom, sp).unwrap());
        }
        assert!(matches!(
            Value::make_subset(Value::IntRange(1, 2))
                .contains_expr(&a_atom, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(
            !Value::make_seq_set(Value::IntRange(1, 2))
                .contains_expr(&a_atom, sp)
                .unwrap()
        );
        assert!(
            !Value::cross(vec![Value::IntRange(1, 2)], sp)
                .unwrap()
                .contains_expr(&a_atom, sp)
                .unwrap()
        );
        assert!(
            !Value::make_func_set(Value::IntRange(1, 1), Value::IntRange(1, 2))
                .contains_expr(&a_atom, sp)
                .unwrap()
        );
        assert!(
            !Value::make_record_set(vec![(f_a, Value::IntRange(1, 2))])
                .contains_expr(&a_atom, sp)
                .unwrap()
        );

        // Incompatible non-Atom comparisons raise TypeError in tla_expr_eq & contains_expr.
        assert!(matches!(
            Value::Int(1)
                .tla_expr_eq(&Value::Str(f_a), sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        let s_int = Value::make_set(vec![Value::Int(1)], sp).unwrap();
        let s_str = Value::make_set(vec![Value::Str(f_a)], sp).unwrap();
        let s_two = Value::make_set(vec![Value::Int(1), Value::Int(2)], sp).unwrap();
        assert!(matches!(
            s_int.tla_expr_eq(&s_str, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(!s_two.tla_expr_eq(&s_str, sp).unwrap());

        let rec_a = Value::Record(Arc::from([(f_a, Value::Int(1))]));
        let rec_b = Value::Record(Arc::from([(f_b, Value::Str(f_a))]));
        let rec_a_str = Value::Record(Arc::from([(f_a, Value::Str(f_b))]));
        assert!(!rec_a.tla_expr_eq(&rec_b, sp).unwrap());
        assert!(matches!(
            rec_a.tla_expr_eq(&rec_a_str, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            Value::IntRange(1, 3)
                .contains_expr(&Value::Str(f_a), sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(
            !Value::empty_set()
                .contains_expr(&Value::Str(f_a), sp)
                .unwrap()
        );

        // Cardinality 32-bit overflow check.
        let huge = Value::IntRange(1, i64::from(i32::MAX) + 1);
        assert!(matches!(
            huge.cardinality_tla(sp).unwrap_err().kind,
            EvalErrorKind::EvalFailure { .. }
        ));

        // Lazy SetPred over infinite base checks base membership before running predicate.
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let spred = Value::make_set_pred(nat, Arc::new(Gt3Pred));
        assert!(spred.contains_expr(&Value::Int(5), sp).unwrap());
        assert!(!spred.contains_expr(&Value::Int(2), sp).unwrap());
        assert!(!spred.contains_expr(&a_atom, sp).unwrap());
        assert!(matches!(
            spred.contains_expr(&Value::Str(f_a), sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            spred.enumerate_at(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
    }

    #[test]
    fn m3_3_terse_symbolic_sets_and_max_set_size_enforcement() {
        use crate::eval::{RunConfig, TlcRunMeta, TlcRunMetaGuard};

        let intern = InternTable::new();
        let sp = Span::default();
        let f_a = intern.intern_str("a");

        // Symbolic LazySet formatting under terse = true and terse = false.
        let sub_range = Value::make_subset(Value::IntRange(1, 2));
        assert_eq!(
            sub_range.format_tla_with_terse(&intern, true),
            "SUBSET 1..2"
        );
        assert_eq!(
            sub_range.format_tla_with_terse(&intern, false),
            "{{}, {1}, {1, 2}, {2}}"
        );
        let sub_set =
            Value::make_subset(Value::make_set(vec![Value::Int(1), Value::Int(2)], sp).unwrap());
        assert_eq!(
            sub_set.format_tla_with_terse(&intern, true),
            "SUBSET {1, 2}"
        );
        assert_eq!(
            sub_set.format_tla_with_terse(&intern, false),
            "{{}, {1}, {1, 2}, {2}}"
        );

        let fset = Value::make_func_set(Value::IntRange(1, 2), Value::IntRange(3, 4));
        assert_eq!(fset.format_tla_with_terse(&intern, true), "[1..2 -> 3..4]");
        let rset = Value::make_record_set(vec![(f_a, Value::IntRange(1, 5))]);
        assert_eq!(rset.format_tla_with_terse(&intern, true), "[a : 1..5]");

        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        assert_eq!(nat.format_tla_with_terse(&intern, true), "Nat");
        assert_eq!(
            Value::make_seq_set(nat.clone()).format_tla_with_terse(&intern, true),
            "Seq(Nat)"
        );
        let inf_fset = Value::make_func_set(
            nat.clone(),
            Value::make_set(vec![Value::Int(1), Value::Int(2)], sp).unwrap(),
        );
        assert!(matches!(
            inf_fset
                .try_format_tla_with_terse(&intern, false, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert_eq!(
            inf_fset
                .try_format_tla_with_terse(&intern, true, sp)
                .unwrap(),
            "[Nat -> {1, 2}]"
        );

        // Enforce -maxSetSize via TlcRunMetaGuard: literals & lazy sets are unbounded,
        // while dynamic materializers enforce max(10, -maxSetSize).
        let cfg = RunConfig {
            max_set_size: 3,
            terse: true,
            ..RunConfig::default()
        };
        let _guard = TlcRunMetaGuard::push(TlcRunMeta::from_run_config(&cfg, true));
        // IntRange enumeration remains lazy/unbounded for x \in 1..5.
        assert_eq!(Value::IntRange(1, 5).enumerate_at(sp).unwrap().len(), 5);
        // Set literal of 4 elements succeeds under max_set_size: 3.
        assert!(
            Value::make_set(
                vec![Value::Int(1), Value::Int(2), Value::Int(3), Value::Int(4)],
                sp,
            )
            .is_ok()
        );
        // Dynamic materialization > max(10, 3) = 10 fails with InfiniteSet (>3).
        let err = Value::IntRange(1, 6)
            .union(&Value::IntRange(7, 11), sp)
            .unwrap_err();
        assert!(matches!(err.kind, EvalErrorKind::InfiniteSet { .. }));
        assert!(err.message().contains("(>3)."));
        assert!(crate::eval::check_max_set_size_tlc(10, sp).is_ok());
        assert!(crate::eval::check_max_set_size_tlc(11, sp).is_err());

        // Reals division by zero tags next_is_spec_eval_err (75); negative power of 0 stays 255.
        let rdiv_err = Value::arith_binop(
            crate::hir::BinOp::RealDiv,
            &Value::Int(1),
            &Value::Int(0),
            sp,
        )
        .unwrap_err();
        assert!(matches!(rdiv_err.kind, EvalErrorKind::DivisionByZero));
        assert!(rdiv_err.next_is_spec_eval_err);

        let rpow_err =
            Value::arith_binop(crate::hir::BinOp::Pow, &Value::Int(0), &Value::Int(-1), sp)
                .unwrap_err();
        assert!(matches!(rpow_err.kind, EvalErrorKind::DivisionByZero));
        assert!(!rpow_err.next_is_spec_eval_err);

        let zero_pow_zero =
            Value::arith_binop(crate::hir::BinOp::Pow, &Value::Int(0), &Value::Int(0), sp)
                .unwrap_err();
        assert!(matches!(
            zero_pow_zero.kind,
            EvalErrorKind::EvalFailure { ref message } if message.contains("0^0 is undefined")
        ));
    }

    #[test]
    fn lazy_set_pred_streams_large_base_without_exceeding_guard() {
        #[derive(Debug)]
        struct SmallFilterPred;

        impl super::SetPredEval for SmallFilterPred {
            fn pred_holds(&self, elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(matches!(
                    elem,
                    Value::Record(r)
                        if r.iter().any(|(k, v)| *k == StrId(0) && *v == Value::Int(0))
                            && r.iter().any(|(k, v)| *k == StrId(1) && matches!(v, Value::Int(b) if *b < 5))
                ))
            }

            fn identity_tag(&self) -> usize {
                0x5a5a
            }
        }

        let sp = Span::default();
        let fields = vec![
            (StrId(0), Value::IntRange(0, 1000)),
            (StrId(1), Value::IntRange(0, 1000)),
        ];
        let large_base = Value::LazySet(Arc::new(LazySet::RecordSet(Arc::from(fields))));
        // Base cardinality is 1,002,001 > MAX_LAZY_ENUM_GUARD (1_000_000), but predicate keeps 5 elements.
        let filtered = Value::LazySet(Arc::new(LazySet::SetPred {
            base: large_base,
            pred: Arc::new(SmallFilterPred),
        }));
        let elems = filtered
            .enumerate_at(sp)
            .expect("SetPred over >1M RecordSet should stream and filter down cleanly");
        assert_eq!(elems.len(), 5);
        assert!(filtered.is_finite());
        assert_eq!(filtered.cardinality(sp).unwrap(), 5);

        // Stream FuncSet [1..21 -> {0, 1}] (2,097,152 > 1M) through SetPred down to 2 functions.
        let filtered_fs = {
            #[derive(Debug)]
            struct TailZeroSeqPred;

            impl super::SetPredEval for TailZeroSeqPred {
                fn pred_holds(&self, elem: &Value, _span: Span) -> EvalResult<bool> {
                    Ok(matches!(
                        elem,
                        Value::Seq(items) if items.len() == 21 && items[1..].iter().all(|v| *v == Value::Int(0))
                    ))
                }

                fn identity_tag(&self) -> usize {
                    0x5b5b
                }
            }

            let dom21 = Value::IntRange(1, 21);
            let cod01 = Value::make_set(vec![Value::Int(0), Value::Int(1)], sp).unwrap();
            let fs21 = Value::LazySet(Arc::new(LazySet::FuncSet {
                domain: dom21,
                codomain: cod01,
            }));
            Value::LazySet(Arc::new(LazySet::SetPred {
                base: fs21,
                pred: Arc::new(TailZeroSeqPred),
            }))
        };
        assert!(filtered_fs.is_finite());
        assert_eq!(filtered_fs.cardinality(sp).unwrap(), 2);
        let fs_elems = filtered_fs.enumerate_at(sp).unwrap();
        assert_eq!(fs_elems.len(), 2);

        // Stream Subset (1..21) (2,097,152 > 1M) through SetPred down to subsets of {1}.
        let filtered_sub = {
            #[derive(Debug)]
            struct OnlyOneSubPred;

            impl super::SetPredEval for OnlyOneSubPred {
                fn pred_holds(&self, elem: &Value, _span: Span) -> EvalResult<bool> {
                    Ok(matches!(elem, Value::AtomSet(0))
                        || matches!(
                            elem,
                            Value::Set(items) if items.iter().all(|v| *v == Value::Int(1))
                        ))
                }

                fn identity_tag(&self) -> usize {
                    0x5c5c
                }
            }

            let sub21 = Value::LazySet(Arc::new(LazySet::Subset(Value::IntRange(1, 21))));
            Value::LazySet(Arc::new(LazySet::SetPred {
                base: sub21,
                pred: Arc::new(OnlyOneSubPred),
            }))
        };
        assert!(filtered_sub.is_finite());
        assert_eq!(filtered_sub.cardinality(sp).unwrap(), 2);
    }

    #[test]
    fn f6_iter2_large_set_and_domain_nested_comparability() {
        let sp = Span::default();

        // 1. >16 Set of Tuples: miss <<10, 99>> detects interior <<10, "a">> (while <<99, 2>> is Ok(false))
        let mut tup_items: Vec<Value> = (0..20)
            .map(|j| Value::Seq(Arc::from(vec![Value::Int(j), Value::Int(2)])))
            .collect();
        tup_items.push(Value::Seq(Arc::from(vec![
            Value::Int(10),
            Value::Str(StrId(0)),
        ])));
        let tup_set = Value::make_set(tup_items, sp).unwrap();
        let miss_tup_hit_prefix = Value::Seq(Arc::from(vec![Value::Int(10), Value::Int(99)]));
        assert!(matches!(
            tup_set
                .contains_expr(&miss_tup_hit_prefix, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        let miss_tup_disjoint = Value::Seq(Arc::from(vec![Value::Int(99), Value::Int(2)]));
        assert!(!tup_set.contains_expr(&miss_tup_disjoint, sp).unwrap());

        // 2. union_expr of >16 Tuples catches <<10, 2>> vs <<10, "a">> eagerly
        let lhs_tups = Value::make_set(
            (0..20)
                .map(|j| Value::Seq(Arc::from(vec![Value::Int(j), Value::Int(2)])))
                .collect(),
            sp,
        )
        .unwrap();
        let rhs_tup = Value::make_set(
            vec![Value::Seq(Arc::from(vec![
                Value::Int(10),
                Value::Str(StrId(0)),
            ]))],
            sp,
        )
        .unwrap();
        assert!(matches!(
            lhs_tups.union_expr(&rhs_tup, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        // 3. >16 Set of Records: miss on field a still detects incompatible interior field b
        let mut rec_items: Vec<Value> = (0..20)
            .map(|j| {
                Value::Record(Arc::from([
                    (StrId(0), Value::Int(j)),
                    (StrId(1), Value::Int(2)),
                ]))
            })
            .collect();
        rec_items.push(Value::Record(Arc::from([
            (StrId(0), Value::Int(10)),
            (StrId(1), Value::Str(StrId(2))),
        ])));
        let rec_set = Value::make_set(rec_items, sp).unwrap();
        let miss_rec = Value::Record(Arc::from([
            (StrId(0), Value::Int(10)),
            (StrId(1), Value::Int(99)),
        ]));
        assert!(matches!(
            rec_set.contains_expr(&miss_rec, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        // 4. >16 Set of Sets: miss {99} still detects interior {"a"} mismatch
        let mut sos_items: Vec<Value> = (0..20)
            .map(|j| Value::make_set(vec![Value::Int(j)], sp).unwrap())
            .collect();
        sos_items.push(Value::make_set(vec![Value::Str(StrId(0))], sp).unwrap());
        let sos_set = Value::make_set(sos_items, sp).unwrap();
        let miss_sos = Value::make_set(vec![Value::Int(99)], sp).unwrap();
        assert!(matches!(
            sos_set.contains_expr(&miss_sos, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        // 5. >16 Func domain with nested mismatch returns TypeError on Value::domain
        let mut func_pairs: Vec<(Value, Value)> = (0..20)
            .map(|j| {
                (
                    Value::Seq(Arc::from(vec![Value::Int(j), Value::Int(2)])),
                    Value::Int(1),
                )
            })
            .collect();
        func_pairs.push((
            Value::Seq(Arc::from(vec![Value::Int(10), Value::Str(StrId(0))])),
            Value::Int(2),
        ));
        let hetero_func = Value::make_func(func_pairs, sp).unwrap();
        assert!(matches!(
            hetero_func.domain(sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        // 6. Homogeneous >16 scalar sets keep working cleanly (miss -> Ok(false), hit -> Ok(true))
        let int_set = Value::make_set((0..25).map(Value::Int).collect(), sp).unwrap();
        assert!(!int_set.contains_expr(&Value::Int(99), sp).unwrap());
        assert!(int_set.contains_expr(&Value::Int(12), sp).unwrap());
        let str_set = Value::make_set((0..25).map(|i| Value::Str(StrId(i))).collect(), sp).unwrap();
        assert!(!str_set.contains_expr(&Value::Str(StrId(99)), sp).unwrap());
        assert!(str_set.contains_expr(&Value::Str(StrId(5)), sp).unwrap());
    }

    #[test]
    fn f6_iter3_subset_atom_and_cross_str_and_lazy_set_ops() {
        let intern = InternTable::new();
        let _guard = crate::intern::InternTableGuard::push(&intern);
        let sp = Span::default();
        let mv = Value::Atom(intern.intern_atom("mv"));
        let s_a = intern.intern_str("a");
        let s_b = intern.intern_str("b");
        let s_joined = intern.intern_str("ab");

        // Finding 2: Atom \in SUBSET S raises TypeError, while Union still yields Ok(true) if mv is in the other branch.
        let one_set = Value::make_set(vec![Value::Int(1)], sp).unwrap();
        let sub_one = Value::LazySet(Arc::new(LazySet::Subset(one_set.clone())));
        let sub_empty = Value::LazySet(Arc::new(LazySet::Subset(Value::empty_set())));
        let sub_nat = Value::LazySet(Arc::new(LazySet::Subset(Value::LazySet(Arc::new(
            LazySet::Builtin(BuiltinSet::Nat),
        )))));
        let str_a_set = Value::make_set_enum(vec![Value::Str(s_a)], sp).unwrap();
        let mv_set = Value::make_set(vec![mv.clone()], sp).unwrap();

        for sub in [&sub_one, &sub_empty, &sub_nat] {
            assert!(matches!(
                sub.contains_expr(&mv, sp).unwrap_err().kind,
                EvalErrorKind::TypeError { .. }
            ));
        }
        let sub_union_str = sub_one.union_expr(&str_a_set, sp).unwrap();
        assert!(matches!(
            sub_union_str.contains_expr(&mv, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(
            sub_one
                .union_expr(&mv_set, sp)
                .unwrap()
                .contains_expr(&mv, sp)
                .unwrap()
        );
        assert!(
            mv_set
                .union_expr(&sub_one, sp)
                .unwrap()
                .contains_expr(&mv, sp)
                .unwrap()
        );
        assert!(
            sub_nat
                .union_expr(&mv_set, sp)
                .unwrap()
                .contains_expr(&mv, sp)
                .unwrap()
        );
        assert!(
            mv_set
                .union_expr(&sub_nat, sp)
                .unwrap()
                .contains_expr(&mv, sp)
                .unwrap()
        );

        // Finding 3a: String membership against Cross uses UTF-16 code units with InternTable active.
        let cross_12 = Value::LazySet(Arc::new(LazySet::Cross(Arc::from([
            one_set.clone(),
            Value::make_set(vec![Value::Int(2)], sp).unwrap(),
        ]))));
        assert!(!cross_12.contains_expr(&Value::Str(s_a), sp).unwrap());
        let cross_ab = Value::LazySet(Arc::new(LazySet::Cross(Arc::from([
            str_a_set.clone(),
            Value::make_set(vec![Value::Str(s_b)], sp).unwrap(),
        ]))));
        assert!(cross_ab.contains_expr(&Value::Str(s_joined), sp).unwrap());

        // Finding 3b: LazySet \cap and \ preserve lazy type checks against incompatible finite sets.
        let cross_cap_str = cross_12.intersect_expr(&str_a_set, sp).unwrap();
        assert!(!cross_cap_str.contains_expr(&mv, sp).unwrap());
        assert_eq!(cross_cap_str.cardinality(sp).unwrap(), 0);
        let cross_diff_str = cross_12.set_diff_expr(&str_a_set, sp).unwrap();
        assert!(!cross_diff_str.contains_expr(&mv, sp).unwrap());
        assert!(matches!(
            cross_diff_str.cardinality(sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        let func_set = Value::LazySet(Arc::new(LazySet::FuncSet {
            domain: one_set.clone(),
            codomain: Value::make_set(vec![Value::Int(2)], sp).unwrap(),
        }));
        let func_diff_str = func_set.set_diff_expr(&str_a_set, sp).unwrap();
        assert!(!func_diff_str.contains_expr(&mv, sp).unwrap());

        let rec_set = Value::LazySet(Arc::new(LazySet::RecordSet(Arc::from([(s_a, one_set)]))));
        let rec_diff_str = rec_set.set_diff_expr(&str_a_set, sp).unwrap();
        assert!(!rec_diff_str.contains_expr(&mv, sp).unwrap());
    }

    #[test]
    fn f6_iter4_union_ordering_error_propagation_and_empty_subset() {
        let intern = InternTable::new();
        let _guard = crate::intern::InternTableGuard::push(&intern);
        let sp = Span::default();
        let s_a = intern.intern_str("a");
        let mv = Value::Atom(intern.intern_atom("mv"));
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let one_set = Value::make_set(vec![Value::Int(1)], sp).unwrap();
        let two_set = Value::make_set(vec![Value::Int(2)], sp).unwrap();
        let str_a_set = Value::make_set_enum(vec![Value::Str(s_a)], sp).unwrap();
        let mv_set = Value::make_set(vec![mv.clone()], sp).unwrap();
        let sub_one = Value::LazySet(Arc::new(LazySet::Subset(one_set.clone())));
        let sub_nat = Value::LazySet(Arc::new(LazySet::Subset(nat.clone())));

        // Finding 1: concrete sets precede LazySets, and errors are not suppressed.
        let nat_cup_str = nat.union_expr(&str_a_set, sp).unwrap();
        let str_cup_nat = str_a_set.union_expr(&nat, sp).unwrap();
        assert!(matches!(
            nat_cup_str
                .contains_expr(&Value::Int(5), sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            str_cup_nat
                .contains_expr(&Value::Int(5), sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(nat_cup_str.contains_expr(&Value::Str(s_a), sp).unwrap());

        let cross = Value::cross(vec![one_set.clone(), two_set.clone()], sp).unwrap();
        let tup = Value::Seq(Arc::from([Value::Int(1), Value::Int(2)]));
        assert!(matches!(
            cross
                .union_expr(&str_a_set, sp)
                .unwrap()
                .contains_expr(&tup, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));

        let rec_set = Value::make_record_set(vec![(s_a, one_set.clone())]);
        let rec = Value::Record(Arc::from([(s_a, Value::Int(1))]));
        assert!(matches!(
            rec_set
                .union_expr(&str_a_set, sp)
                .unwrap()
                .contains_expr(&rec, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));

        let func_set = Value::make_func_set(one_set.clone(), two_set);
        let func = Value::make_func(vec![(Value::Int(1), Value::Int(2))], sp).unwrap();
        assert!(matches!(
            func_set
                .union_expr(&str_a_set, sp)
                .unwrap()
                .contains_expr(&func, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));

        // LazySet vs LazySet preserves left-to-right order and propagates errors.
        assert!(matches!(
            sub_one
                .union_expr(&nat, sp)
                .unwrap()
                .contains_expr(&Value::Int(5), sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(
            nat.union_expr(&sub_one, sp)
                .unwrap()
                .contains_expr(&Value::Int(5), sp)
                .unwrap()
        );
        assert!(
            sub_nat
                .union_expr(&mv_set, sp)
                .unwrap()
                .contains_expr(&mv, sp)
                .unwrap()
        );
    }

    #[test]
    fn f6_iter4_empty_subset_nonset() {
        let intern = InternTable::new();
        let _guard = crate::intern::InternTableGuard::push(&intern);
        let sp = Span::default();
        let s_a = intern.intern_str("a");
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let one_set = Value::make_set(vec![Value::Int(1)], sp).unwrap();
        let sub_one = Value::LazySet(Arc::new(LazySet::Subset(one_set.clone())));

        // Finding 2: empty LHS short-circuits before other.ensure_is_set, including SUBSET {} \subseteq SUBSET 1.
        let empty = Value::empty_set();
        assert!(empty.is_subset_of(&Value::Int(1), sp).unwrap());
        assert!(empty.is_subset_of_expr(&Value::Int(1), sp).unwrap());
        assert!(empty.is_subset_of_expr(&Value::Str(s_a), sp).unwrap());
        let sub_nonset = Value::make_subset(Value::Int(1));
        assert!(sub_nonset.contains_expr(&empty, sp).unwrap());
        assert!(sub_nonset.contains_expr(&one_set, sp).is_err());
        let sub_empty = Value::make_subset(empty.clone());
        assert!(sub_empty.is_subset_of(&sub_nonset, sp).unwrap());
        assert!(sub_empty.is_subset_of_expr(&sub_nonset, sp).unwrap());
        assert!(sub_one.is_subset_of_expr(&sub_nonset, sp).is_err());
        let empty_cross_nat = Value::cross(vec![empty, nat], sp).unwrap();
        assert!(
            empty_cross_nat
                .is_subset_of_expr(&Value::Int(1), sp)
                .unwrap()
        );
        assert!(
            Value::Int(1)
                .is_subset_of_expr(&Value::empty_set(), sp)
                .is_err()
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter5_cross_record_order_subset_intersect_diff_and_str_seq() {
        use std::sync::Arc as StdArc;

        #[derive(Debug)]
        struct FalsePred;
        impl SetPredEval for FalsePred {
            fn pred_holds(&self, _elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(false)
            }
            fn identity_tag(&self) -> usize {
                1
            }
            fn collect_atoms(&self, _out: &mut Vec<AtomId>) {}
        }

        #[derive(Debug)]
        struct OnePred;
        impl SetPredEval for OnePred {
            fn pred_holds(&self, elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(matches!(elem, Value::Int(1)))
            }
            fn identity_tag(&self) -> usize {
                2
            }
            fn collect_atoms(&self, _out: &mut Vec<AtomId>) {}
        }

        let intern = InternTable::new();
        let _guard = crate::intern::InternTableGuard::push(&intern);
        let sp = Span::default();
        let sa = intern.intern_str("a");
        let sb = intern.intern_str("b");
        let sab = intern.intern_str("ab");
        let sempty = intern.intern_str("");
        let empty = Value::empty_set();
        let one = Value::Int(1);
        let one_set = Value::make_set(vec![one.clone()], sp).unwrap();
        let nat = Value::LazySet(StdArc::new(LazySet::Builtin(BuiltinSet::Nat)));

        // Finding 1: declaration-order Cross & RecordSet is_empty_set / is_empty_cross
        let nat_x_empty = Value::cross(vec![nat.clone(), empty.clone()], sp).unwrap();
        let empty_x_nat = Value::cross(vec![empty.clone(), nat.clone()], sp).unwrap();
        let one_nat_empty =
            Value::cross(vec![one_set.clone(), nat.clone(), empty.clone()], sp).unwrap();
        let one_empty_nat =
            Value::cross(vec![one_set.clone(), empty.clone(), nat.clone()], sp).unwrap();
        assert!(!nat_x_empty.is_empty_set());
        assert!(empty_x_nat.is_empty_set());
        assert!(!one_nat_empty.is_empty_set());
        assert!(one_empty_nat.is_empty_set());
        assert!(nat_x_empty.is_subset_of_expr(&one, sp).is_err());
        assert!(empty_x_nat.is_subset_of_expr(&one, sp).unwrap());
        assert!(one_nat_empty.is_subset_of_expr(&one, sp).is_err());
        assert!(one_empty_nat.is_subset_of_expr(&one, sp).unwrap());

        let rec_nat_empty = Value::make_record_set(vec![(sa, nat.clone()), (sb, empty.clone())]);
        let rec_bnat_aempty = Value::make_record_set(vec![(sb, nat.clone()), (sa, empty.clone())]);
        let rec_bempty_anat = Value::make_record_set(vec![(sb, empty.clone()), (sa, nat.clone())]);
        assert!(!rec_nat_empty.is_empty_set());
        assert!(!rec_bnat_aempty.is_empty_set());
        assert!(rec_bempty_anat.is_empty_set());
        assert!(rec_nat_empty.is_subset_of_expr(&one, sp).is_err());
        assert!(rec_bnat_aempty.is_subset_of_expr(&one, sp).is_err());
        assert!(rec_bempty_anat.is_subset_of_expr(&one, sp).unwrap());

        let fs_empty_cross = Value::make_func_set(one_set.clone(), empty_x_nat.clone());
        assert!(fs_empty_cross.is_empty_set());
        assert!(fs_empty_cross.is_subset_of_expr(&one, sp).unwrap());

        // Finding 2: empty-resulting SetPred & large Diff in is_subset_of / is_subset_of_expr
        let sp_large_false =
            Value::make_set_pred(Value::IntRange(1, 1_000_005), StdArc::new(FalsePred));
        assert!(sp_large_false.is_subset_of_expr(&one, sp).unwrap());
        let sp_false = Value::make_set_pred(Value::IntRange(1, 10), StdArc::new(FalsePred));
        assert!(sp_false.is_subset_of(&one, sp).unwrap());
        assert!(sp_false.is_subset_of_expr(&one, sp).unwrap());
        let sp_one = Value::make_set_pred(Value::IntRange(1, 1_000_005), StdArc::new(OnePred));
        assert!(sp_one.is_subset_of_expr(&one, sp).is_err());
        let sp_nat_false = Value::make_set_pred(nat.clone(), StdArc::new(FalsePred));
        assert!(sp_nat_false.is_subset_of_expr(&one, sp).is_err());

        let sub25 = Value::make_subset(Value::IntRange(1, 25));
        let sub26 = Value::make_subset(Value::IntRange(1, 26));
        let diff_sub25 = sub25.set_diff_expr(&sub25, sp).unwrap();
        let diff_sub25_26 = sub25.set_diff_expr(&sub26, sp).unwrap();
        let diff_sub26_25 = sub26.set_diff_expr(&sub25, sp).unwrap();
        assert!(diff_sub25.is_subset_of_expr(&one, sp).unwrap());
        assert!(diff_sub25_26.is_subset_of_expr(&one, sp).unwrap());
        assert!(diff_sub26_25.is_subset_of_expr(&one, sp).is_err());

        // Finding 3: intersect / set_diff empty-operand short-circuits
        assert!(empty.intersect_expr(&one, sp).unwrap().is_empty_set());
        assert!(one.intersect_expr(&empty, sp).unwrap().is_empty_set());
        assert!(empty.set_diff_expr(&one, sp).unwrap().is_empty_set());
        assert!(one.set_diff_expr(&empty, sp).is_err());
        assert!(one.intersect_expr(&sp_false, sp).unwrap().is_empty_set());
        assert!(nat_x_empty.intersect_expr(&one, sp).is_err());
        assert!(empty_x_nat.intersect_expr(&one, sp).unwrap().is_empty_set());
        let diff_false_1 = sp_false.set_diff_expr(&one, sp).unwrap();
        assert!(diff_false_1.tla_expr_eq(&empty, sp).unwrap());

        // Finding 4: LazySet::Seq, asymmetric Seq=Str, Set membership, Func application on Str
        let seq_empty = Value::make_seq_set(empty.clone());
        let str_ab_set = Value::make_set(vec![Value::Str(sa), Value::Str(sb)], sp).unwrap();
        let seq_ab = Value::make_seq_set(str_ab_set);
        let seq_nat = Value::make_seq_set(nat);
        assert!(seq_empty.contains_expr(&Value::Str(sempty), sp).unwrap());
        assert!(seq_ab.contains_expr(&Value::Str(sab), sp).unwrap());
        assert!(seq_nat.contains_expr(&Value::Str(sempty), sp).unwrap());
        assert!(seq_nat.contains_expr(&Value::Str(sa), sp).is_err());

        let tup_a = Value::Seq(StdArc::from([Value::Str(sa)]));
        let set_tup_a = Value::make_set_enum(vec![tup_a.clone()], sp).unwrap();
        let set_str_a = Value::make_set_enum(vec![Value::Str(sa)], sp).unwrap();
        assert!(tup_a.tla_expr_eq(&Value::Str(sa), sp).unwrap());
        assert!(Value::Str(sa).tla_expr_eq(&tup_a, sp).is_err());
        assert!(set_tup_a.contains_expr(&Value::Str(sa), sp).unwrap());
        assert!(set_str_a.contains_expr(&tup_a, sp).is_err());
        assert!(set_tup_a.tla_expr_eq(&set_str_a, sp).unwrap());
        assert!(set_str_a.tla_expr_eq(&set_tup_a, sp).is_err());

        let tup_ab = Value::Seq(StdArc::from([Value::Str(sa), Value::Str(sb)]));
        let fn_ab = Value::make_func(vec![(tup_ab, Value::Int(10))], sp).unwrap();
        assert_eq!(fn_ab.apply(&Value::Str(sab), sp).unwrap(), Value::Int(10));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter5b_func_str_seq_except_eq_and_diff_empty() {
        use std::sync::Arc as StdArc;

        #[derive(Debug)]
        struct InfCrossStrFunc {
            dom: Value,
        }
        impl LazyFuncEval for InfCrossStrFunc {
            fn domain(&self) -> &Value {
                &self.dom
            }
            fn eval_at(&self, _key: &Value, _span: Span) -> EvalResult<Value> {
                Ok(Value::Int(1))
            }
            fn identity_tag(&self) -> usize {
                0xF65B
            }
            fn collect_atoms(&self, _out: &mut Vec<AtomId>) {}
        }

        let intern = InternTable::new();
        let _guard = crate::intern::InternTableGuard::push(&intern);
        let sp = Span::default();
        let sa = intern.intern_str("a");
        let sb = intern.intern_str("b");
        let sab = intern.intern_str("ab");
        let sxy = intern.intern_str("xy");
        let sc = intern.intern_str("c");
        let sd = intern.intern_str("d");
        let scd = intern.intern_str("cd");
        let sempty = intern.intern_str("");
        let str_set = Value::LazySet(StdArc::new(LazySet::Builtin(BuiltinSet::Str)));
        let empty = Value::empty_set();

        // M3, M4, E14, E16: LambdaFunc EXCEPT !["ab"] updates key to "ab", while materialized FcnRcdValue rejects it (Finding 2).
        let tup_ab = Value::Seq(StdArc::from([Value::Str(sa), Value::Str(sb)]));
        let tup_cd = Value::Seq(StdArc::from([Value::Str(sc), Value::Str(sd)]));
        let dom_ab = Value::make_set_enum(vec![tup_ab.clone()], sp).unwrap();
        let dom_cd = Value::make_set_enum(vec![tup_cd.clone()], sp).unwrap();
        let fn_ab_mat = Value::make_func(vec![(tup_ab.clone(), Value::Str(sab))], sp).unwrap();
        assert!(matches!(
            fn_ab_mat
                .except_at(
                    &[ExceptPathKey::Index(vec![Value::Str(sab)])],
                    |_| Ok(Value::Str(sxy)),
                    sp,
                )
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        let fn_ab =
            Value::make_lambda_func(dom_ab.clone(), vec![(tup_ab.clone(), Value::Str(sab))], sp)
                .unwrap();
        let exc_ab = fn_ab
            .except_at(
                &[ExceptPathKey::Index(vec![Value::Str(sab)])],
                |old| {
                    assert_eq!(old, &Value::Str(sab));
                    Ok(Value::Str(sxy))
                },
                sp,
            )
            .unwrap();
        assert_eq!(exc_ab.apply(&Value::Str(sab), sp).unwrap(), Value::Str(sxy));
        assert!(exc_ab.apply(&tup_ab, sp).is_err());

        // Multi-level EXCEPT with Str keys on nested Tuple-keyed LambdaFunc
        let inner_lam =
            Value::make_lambda_func(dom_cd, vec![(tup_cd.clone(), Value::Int(1))], sp).unwrap();
        let nested_fn =
            Value::make_lambda_func(dom_ab, vec![(tup_ab.clone(), inner_lam)], sp).unwrap();
        let nested_exc = nested_fn
            .except_at(
                &[
                    ExceptPathKey::Index(vec![Value::Str(sab)]),
                    ExceptPathKey::Index(vec![Value::Str(scd)]),
                ],
                |_| Ok(Value::Int(99)),
                sp,
            )
            .unwrap();
        assert_eq!(
            nested_exc
                .apply(&Value::Str(sab), sp)
                .unwrap()
                .apply(&Value::Str(scd), sp)
                .unwrap(),
            Value::Int(99)
        );
        assert!(
            nested_exc
                .apply(&Value::Str(sab), sp)
                .unwrap()
                .except_at(
                    &[ExceptPathKey::Index(vec![tup_cd.clone()])],
                    |_| Ok(Value::Int(2)),
                    sp,
                )
                .is_err()
        );

        // M5, E15: LazyFunc overrides use asymmetric tla_expr_eq
        let b_set = Value::make_set(vec![Value::Str(sb)], sp).unwrap();
        let inf_dom = Value::cross(vec![str_set, b_set], sp).unwrap();
        let lf = Value::LazyFunc(StdArc::new(LazyFunc::new(StdArc::new(InfCrossStrFunc {
            dom: inf_dom,
        }))));
        let lf_tup_exc = lf
            .except_at(
                &[ExceptPathKey::Index(vec![tup_ab.clone()])],
                |_| Ok(Value::Int(77)),
                sp,
            )
            .unwrap();
        assert_eq!(
            lf_tup_exc.apply(&Value::Str(sab), sp).unwrap(),
            Value::Int(77)
        );
        let lf_str_exc = lf
            .except_at(
                &[ExceptPathKey::Index(vec![Value::Str(sab)])],
                |_| Ok(Value::Int(88)),
                sp,
            )
            .unwrap();
        assert_eq!(
            lf_str_exc.apply(&Value::Str(sab), sp).unwrap(),
            Value::Int(88)
        );
        assert!(matches!(
            lf_str_exc.apply(&tup_ab, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            lf_str_exc
                .except_at(
                    &[ExceptPathKey::Index(vec![tup_ab.clone()])],
                    |_| Ok(Value::Int(99)),
                    sp,
                )
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));

        // M6, E12, asymmetric Func equality
        let fn_tup_1 = Value::make_func(vec![(tup_ab.clone(), Value::Int(1))], sp).unwrap();
        let rec_str_1 = Value::make_record(vec![(sab, Value::Int(1))]);
        assert!(fn_tup_1.tla_expr_eq(&rec_str_1, sp).unwrap());
        assert!(matches!(
            rec_str_1.tla_expr_eq(&fn_tup_1, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        let fn_empty_tup = Value::make_func(vec![(Value::empty_seq(), Value::Int(1))], sp).unwrap();
        let rec_empty_str = Value::make_record(vec![(sempty, Value::Int(1))]);
        assert!(fn_empty_tup.tla_expr_eq(&rec_empty_str, sp).unwrap());
        assert!(rec_empty_str.tla_expr_eq(&fn_empty_tup, sp).is_err());

        // M1, M2, E9, E10, Diff(SUBSET (1..25+), ...) & FuncSet Diff emptiness
        let sub25 = Value::make_subset(Value::IntRange(1, 25));
        let sub26 = Value::make_subset(Value::IntRange(1, 26));
        let diff_sub25 = sub25.set_diff_expr(&sub25, sp).unwrap();
        let diff_sub26 = sub26.set_diff_expr(&sub26, sp).unwrap();
        let diff_sub26_25 = sub26.set_diff_expr(&sub25, sp).unwrap();
        for d in [&diff_sub25, &diff_sub26] {
            assert!(d.is_empty_set());
            assert!(d.tla_expr_eq(&empty, sp).unwrap());
            assert!(d.tla_eq(&empty, sp).unwrap());
            assert_eq!(d.cardinality(sp).unwrap(), 0);
            assert_eq!(d.exact_cardinality_u128(sp).unwrap(), 0);
            let sub_d = Value::make_subset(d.clone());
            let single_empty = Value::make_set(vec![empty.clone()], sp).unwrap();
            assert!(sub_d.tla_expr_eq(&single_empty, sp).unwrap());
        }
        assert!(diff_sub25.contains_expr(&Value::Int(1), sp).is_err());
        assert!(!diff_sub26_25.is_empty_set());
        assert!(diff_sub26_25.tla_expr_eq(&empty, sp).is_err());
        assert!(diff_sub26_25.cardinality(sp).is_err());

        let fs25 = Value::make_func_set(Value::IntRange(1, 25), Value::IntRange(1, 2));
        let diff_fs25 = fs25.set_diff_expr(&fs25, sp).unwrap();
        assert!(diff_fs25.is_empty_set());
        assert!(diff_fs25.tla_expr_eq(&empty, sp).unwrap());
        assert_eq!(diff_fs25.cardinality(sp).unwrap(), 0);
    }

    #[test]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn f6_iter5c_multi_key_func_mixed_str_seq_except_domain_and_sets() {
        let intern = InternTable::new();
        let _guard = crate::intern::InternTableGuard::push(&intern);
        let sp = Span::default();
        let s_a = intern.intern_str("a");
        let s_b = intern.intern_str("b");
        let s_c = intern.intern_str("c");
        let s_ab = intern.intern_str("ab");
        let s_cb = intern.intern_str("cb");
        let s_xy = intern.intern_str("xy");
        let s_zw = intern.intern_str("zw");
        let s_zz = intern.intern_str("zz");
        let s_pq = intern.intern_str("pq");

        let s_z = intern.intern_str("z");
        let tup_ab = Value::Seq(Arc::from([Value::Str(s_a), Value::Str(s_b)]));
        let tup_cb = Value::Seq(Arc::from([Value::Str(s_c), Value::Str(s_b)]));
        let tup_zz = Value::Seq(Arc::from([Value::Str(s_z), Value::Str(s_z)]));

        let f_mat = Value::make_func(
            vec![
                (tup_ab.clone(), Value::Str(s_ab)),
                (tup_cb.clone(), Value::Str(s_cb)),
            ],
            sp,
        )
        .unwrap();
        assert!(matches!(
            f_mat
                .except_at(
                    &[ExceptPathKey::Index(vec![Value::Str(s_ab)])],
                    |_| Ok(Value::Str(s_xy)),
                    sp,
                )
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        let f_dom = Value::cross(
            vec![
                Value::make_set(vec![Value::Str(s_a), Value::Str(s_c)], sp).unwrap(),
                Value::make_set(vec![Value::Str(s_b)], sp).unwrap(),
            ],
            sp,
        )
        .unwrap();
        let f = Value::make_lambda_func(
            f_dom,
            vec![
                (tup_ab.clone(), Value::Str(s_ab)),
                (tup_cb.clone(), Value::Str(s_cb)),
            ],
            sp,
        )
        .unwrap();

        // Partial EXCEPT replacing 1st key with Str("ab") creates mixed (Str, Seq) Func entries.
        let g = f
            .except_at(
                &[ExceptPathKey::Index(vec![Value::Str(s_ab)])],
                |_| Ok(Value::Str(s_xy)),
                sp,
            )
            .unwrap();
        let dom_g = g.domain(sp).unwrap();
        let expected_dom =
            Value::make_set_enum(vec![Value::Str(s_ab), tup_cb.clone()], sp).unwrap();
        assert!(dom_g.tla_expr_eq(&expected_dom, sp).unwrap());
        assert_eq!(dom_g.cardinality(sp).unwrap(), 2);
        assert!(dom_g.contains_expr(&Value::Str(s_ab), sp).unwrap());
        assert!(dom_g.contains_expr(&tup_ab, sp).unwrap());
        assert!(dom_g.contains_expr(&Value::Str(s_cb), sp).unwrap());
        assert!(dom_g.contains_expr(&tup_cb, sp).unwrap());
        assert!(!dom_g.contains_expr(&Value::Str(s_zz), sp).unwrap());
        assert!(!dom_g.contains_expr(&tup_zz, sp).unwrap());

        assert_eq!(g.apply(&Value::Str(s_ab), sp).unwrap(), Value::Str(s_xy));
        assert_eq!(g.apply(&Value::Str(s_cb), sp).unwrap(), Value::Str(s_cb));
        assert!(matches!(
            g.apply(&tup_ab, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            g.apply(&tup_cb, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            g.tla_expr_eq(&g, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            g.tla_expr_eq(&f, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        // Partial EXCEPT replacing 2nd key with Str("cb") also behaves identically.
        let g2 = f
            .except_at(
                &[ExceptPathKey::Index(vec![Value::Str(s_cb)])],
                |_| Ok(Value::Str(s_zw)),
                sp,
            )
            .unwrap();
        let dom_g2 = g2.domain(sp).unwrap();
        assert_eq!(dom_g2.cardinality(sp).unwrap(), 2);
        assert!(dom_g2.contains_expr(&tup_ab, sp).unwrap());
        assert!(matches!(
            g2.apply(&tup_ab, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        // Replacing both keys with Str converts domain to pure {"ab", "cb"} without TypeError.
        let g_all_str = g
            .except_at(
                &[ExceptPathKey::Index(vec![Value::Str(s_cb)])],
                |_| Ok(Value::Str(s_zw)),
                sp,
            )
            .unwrap();
        let pure_str_dom =
            Value::make_set_enum(vec![Value::Str(s_ab), Value::Str(s_cb)], sp).unwrap();
        assert!(
            g_all_str
                .domain(sp)
                .unwrap()
                .tla_expr_eq(&pure_str_dom, sp)
                .unwrap()
        );
        assert_eq!(
            g_all_str.apply(&Value::Str(s_cb), sp).unwrap(),
            Value::Str(s_zw)
        );
        assert!(matches!(
            g_all_str.apply(&tup_cb, sp).unwrap_err().kind,
            EvalErrorKind::EvalFailure { .. } | EvalErrorKind::TypeError { .. }
        ));

        // Out-of-bounds Str EXCEPT on mixed g succeeds as no-op; any Seq EXCEPT on mixed g raises TypeError.
        let g_oob_str = g
            .except_at(
                &[ExceptPathKey::Index(vec![Value::Str(s_zz)])],
                |_| Ok(Value::Str(s_pq)),
                sp,
            )
            .unwrap();
        assert_eq!(
            g_oob_str.apply(&Value::Str(s_ab), sp).unwrap(),
            Value::Str(s_xy)
        );
        for bad_tup in [tup_ab.clone(), tup_cb.clone(), tup_zz.clone()] {
            assert!(matches!(
                g.except_at(
                    &[ExceptPathKey::Index(vec![bad_tup])],
                    |_| Ok(Value::Str(s_pq)),
                    sp,
                )
                .unwrap_err()
                .kind,
                EvalErrorKind::TypeError { .. }
            ));
        }

        // Mixed (Str, Seq) SetEnum order & deduplication match TLC 2.19:
        // unnormalized preserves literal scan (`TypeError` on `<<"c", "b">> \in`),
        // whereas normalizing via `cardinality()` switches to binary search (`<<"c", "b">> \in`
        // succeeds and `"ab" \in` raises `TypeError`).
        let str_then_tup_unnorm =
            Value::make_set_enum(vec![Value::Str(s_ab), tup_cb.clone()], sp).unwrap();
        assert!(matches!(
            str_then_tup_unnorm
                .contains_expr(&tup_cb, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(
            str_then_tup_unnorm
                .contains_expr(&Value::Str(s_ab), sp)
                .unwrap()
        );

        let str_then_tup =
            Value::make_set_enum(vec![Value::Str(s_ab), tup_cb.clone()], sp).unwrap();
        assert_eq!(str_then_tup.cardinality(sp).unwrap(), 2);
        assert!(str_then_tup.contains_expr(&tup_cb, sp).unwrap());
        assert!(matches!(
            str_then_tup
                .contains_expr(&Value::Str(s_ab), sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));

        let bad_unnorm = Value::make_set_enum(vec![tup_cb, Value::Str(s_ab)], sp).unwrap();
        assert!(matches!(
            bad_unnorm.cardinality(sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        let dedup = Value::make_set_enum(vec![Value::Str(s_ab), tup_ab], sp).unwrap();
        assert_eq!(dedup.cardinality(sp).unwrap(), 1);
    }

    #[test]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn f6_iter6_findings1_to_7_value_parity() {
        let intern = InternTable::new();
        let _guard = crate::intern::InternTableGuard::push(&intern);
        let sp = Span::default();
        let s_a = intern.intern_str("a");
        let s_b = intern.intern_str("b");
        let s_c = intern.intern_str("c");
        let s_ab = intern.intern_str("ab");
        let s_cb = intern.intern_str("cb");
        let s_de = intern.intern_str("de");
        let s_xy = intern.intern_str("xy");
        let s_zw = intern.intern_str("zw");

        let tup_ab = Value::Seq(Arc::from([Value::Str(s_a), Value::Str(s_b)]));
        let tup_cb = Value::Seq(Arc::from([Value::Str(s_c), Value::Str(s_b)]));

        // Finding 2: FcnLambdaValue vs FcnRcdValue & to_canonical_func state-commit boundary.
        let dom_cross = Value::cross(
            vec![
                Value::make_set(vec![Value::Str(s_a), Value::Str(s_c)], sp).unwrap(),
                Value::make_set(vec![Value::Str(s_b)], sp).unwrap(),
            ],
            sp,
        )
        .unwrap();
        let f_lam = Value::make_lambda_func(
            dom_cross,
            vec![
                (tup_ab.clone(), Value::Str(s_ab)),
                (tup_cb.clone(), Value::Str(s_cb)),
            ],
            sp,
        )
        .unwrap();
        let g_lam = f_lam
            .except_at(
                &[ExceptPathKey::Index(vec![Value::Str(s_ab)])],
                |_| Ok(Value::Str(s_xy)),
                sp,
            )
            .unwrap();
        assert_eq!(
            g_lam.apply(&Value::Str(s_ab), sp).unwrap(),
            Value::Str(s_xy)
        );
        assert_eq!(
            g_lam.apply(&Value::Str(s_cb), sp).unwrap(),
            Value::Str(s_cb)
        );
        assert!(matches!(
            g_lam.to_canonical_func(sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        let g3_lam = g_lam
            .except_at(
                &[ExceptPathKey::Index(vec![Value::Str(s_cb)])],
                |_| Ok(Value::Str(s_zw)),
                sp,
            )
            .unwrap();
        assert!(matches!(
            g3_lam.to_canonical_func(sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        let f_mat = Value::make_func(vec![(tup_ab.clone(), Value::Str(s_ab))], sp).unwrap();
        assert!(matches!(
            f_mat
                .except_at(
                    &[ExceptPathKey::Index(vec![Value::Str(s_ab)])],
                    |_| Ok(Value::Str(s_xy)),
                    sp,
                )
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));

        // Finding 3: Heterogeneous SetEnum Unnorm deferral & normalization TypeError.
        let het_a1 = Value::make_set_enum(vec![Value::Str(s_a), Value::Int(1)], sp).unwrap();
        assert!(het_a1.contains_expr(&Value::Str(s_a), sp).unwrap());
        assert!(matches!(
            het_a1.contains_expr(&Value::Int(1), sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            het_a1.cardinality(sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            het_a1.tla_expr_eq(&het_a1, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        let single_a = Value::make_set_enum(vec![Value::Str(s_a)], sp).unwrap();
        assert!(single_a.is_subset_of_expr(&het_a1, sp).unwrap());
        assert!(
            single_a
                .intersect_expr(&het_a1, sp)
                .unwrap()
                .tla_expr_eq(&single_a, sp)
                .unwrap()
        );
        let het3 = Value::make_set_enum(
            vec![
                Value::Str(s_ab),
                tup_cb.clone(),
                Value::make_set(vec![Value::Int(1)], sp).unwrap(),
            ],
            sp,
        )
        .unwrap();
        assert!(matches!(
            het3.cardinality(sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        let bu_err = Value::big_union(
            vec![
                Value::make_set(vec![Value::Str(s_ab)], sp).unwrap(),
                Value::make_set(vec![tup_ab.clone()], sp).unwrap(),
            ],
            sp,
        );
        assert!(matches!(
            bu_err.unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        // Finding 4: Union asymmetric (Str, Seq).
        let s_str_ab = Value::make_set_enum(vec![Value::Str(s_ab)], sp).unwrap();
        let s_tup_ab = Value::make_set_enum(vec![tup_ab.clone()], sp).unwrap();
        let s_tup_cb = Value::make_set_enum(vec![tup_cb.clone()], sp).unwrap();
        assert_eq!(
            s_tup_ab
                .union_expr(&s_str_ab, sp)
                .unwrap()
                .cardinality(sp)
                .unwrap(),
            1
        );
        for (lhs, rhs) in [
            (&s_str_ab, &s_tup_ab),
            (&s_str_ab, &s_tup_cb),
            (&s_tup_cb, &s_str_ab),
        ] {
            let u = lhs.union_expr(rhs, sp).and_then(|v| v.cardinality(sp));
            assert!(matches!(
                u.unwrap_err().kind,
                EvalErrorKind::TypeError { .. }
            ));
        }
        let s_ab_cb = Value::make_set_enum(vec![Value::Str(s_ab), tup_cb.clone()], sp).unwrap();
        let s_de_set = Value::make_set_enum(vec![Value::Str(s_de)], sp).unwrap();
        let u_ab_cb_de = s_ab_cb
            .union_expr(&s_de_set, sp)
            .and_then(|v| v.cardinality(sp));
        assert!(matches!(
            u_ab_cb_de.unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        // Finding 7: func_combine (@@) (Str, Seq) dedup, mixed domain TypeError, and reversed @@ TypeError.
        let f_str = Value::make_func(vec![(Value::Str(s_ab), Value::Int(1))], sp).unwrap();
        let g_tup1 = Value::make_func(vec![(tup_ab.clone(), Value::Int(2))], sp).unwrap();
        let g_tup2 =
            Value::make_func(vec![(tup_ab, Value::Int(2)), (tup_cb, Value::Int(2))], sp).unwrap();
        let fg1 = f_str.func_combine(&g_tup1, sp).unwrap();
        assert!(fg1.tla_expr_eq(&f_str, sp).unwrap());
        assert_eq!(fg1.domain(sp).unwrap().cardinality(sp).unwrap(), 1);
        let fg2 = f_str.func_combine(&g_tup2, sp).unwrap();
        assert!(matches!(
            fg2.domain(sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            g_tup1.func_combine(&f_str, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn f6_iter6b_func_with_rev_and_set_norm_value_parity() {
        #[derive(Debug)]
        struct TestLazyFn {
            domain: Value,
            tup_ab: Value,
            mode_rev_if_tup: bool,
            inner_f: Option<Value>,
        }
        impl LazyFuncEval for TestLazyFn {
            fn domain(&self) -> &Value {
                &self.domain
            }
            fn eval_at(&self, key: &Value, span: Span) -> EvalResult<Value> {
                if let Some(ref inner) = self.inner_f {
                    if self.mode_rev_if_tup && key.tla_expr_eq(&self.tup_ab, span)? {
                        Ok(Value::Int(2))
                    } else {
                        inner.apply(key, span)
                    }
                } else {
                    Ok(Value::Int(1))
                }
            }
            fn identity_tag(&self) -> usize {
                std::ptr::from_ref(self) as usize
            }
        }
        #[derive(Debug)]
        struct ElseTestFn {
            domain: Value,
            s_zz: StrId,
            inner_f: Value,
        }
        impl LazyFuncEval for ElseTestFn {
            fn domain(&self) -> &Value {
                &self.domain
            }
            fn eval_at(&self, key: &Value, span: Span) -> EvalResult<Value> {
                if key.tla_expr_eq(&Value::Str(self.s_zz), span)? {
                    Ok(Value::Int(2))
                } else {
                    self.inner_f.apply(key, span)
                }
            }
            fn identity_tag(&self) -> usize {
                std::ptr::from_ref(self) as usize
            }
        }

        let intern = InternTable::new();
        let _guard = crate::intern::InternTableGuard::push(&intern);
        let sp = Span::default();
        let s_a = intern.intern_str("a");
        let s_b = intern.intern_str("b");
        let s_ab = intern.intern_str("ab");
        let tup_ab = Value::Seq(Arc::from([Value::Str(s_a), Value::Str(s_b)]));

        // Unnorm vs normalized SetEnum (Str, Seq) membership parity (TLC 2.19 Z20/Z21):
        // unnormalized `{"ab"}` raises TypeError on `<<"a","b">> \in`, whereas once normalized
        // via `cardinality()` it accepts `<<"a","b">>` while `{<<"a","b">>}` flips the opposite way.
        let unnorm_str = Value::make_set_enum(vec![Value::Str(s_ab)], sp).unwrap();
        assert!(matches!(
            unnorm_str.contains_expr(&tup_ab, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert_eq!(unnorm_str.cardinality(sp).unwrap(), 1);
        assert!(unnorm_str.contains_expr(&tup_ab, sp).unwrap());

        let unnorm_tup = Value::make_set_enum(vec![tup_ab.clone()], sp).unwrap();
        assert!(unnorm_tup.contains_expr(&Value::Str(s_ab), sp).unwrap());
        assert_eq!(unnorm_tup.cardinality(sp).unwrap(), 1);
        assert!(matches!(
            unnorm_tup
                .contains_expr(&Value::Str(s_ab), sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));

        let rec = Value::make_record(vec![(s_ab, Value::Int(1))]);
        let rec_dom = rec.domain(sp).unwrap();
        assert!(matches!(
            rec_dom.contains_expr(&tup_ab, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        // LazyFunc: f == [s \in {"ab"} |-> 1]
        let f_dom = Value::make_set_enum(vec![Value::Str(s_ab)], sp).unwrap();
        let f_lazy = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(TestLazyFn {
            domain: f_dom,
            tup_ab: tup_ab.clone(),
            mode_rev_if_tup: false,
            inner_f: None,
        }))));
        // Direct f[<<"a", "b">>] raises TypeError (unnormalized {"ab"}).
        assert!(matches!(
            f_lazy.apply(&tup_ab, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        // F6Iter6FuncWithRevPass: h["ab"] triggers TypeError on IF k = <<"a", "b">>.
        let h_dom_err = Value::make_set_enum(vec![tup_ab.clone()], sp)
            .unwrap()
            .union_expr(&f_lazy.domain(sp).unwrap(), sp)
            .unwrap();
        let h_err = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(TestLazyFn {
            domain: h_dom_err,
            tup_ab: tup_ab.clone(),
            mode_rev_if_tup: true,
            inner_f: Some(f_lazy.clone()),
        }))));
        assert!(matches!(
            h_err.apply(&Value::Str(s_ab), sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        // FW_Rev_ApplyTup_Else: h[<<"a", "b">>] normalizes DOMAIN f in Union RHS and returns 1.
        let s_zz = intern.intern_str("zz");
        let h_dom_ok = Value::make_set_enum(vec![tup_ab.clone()], sp)
            .unwrap()
            .union_expr(&f_lazy.domain(sp).unwrap(), sp)
            .unwrap();
        let h_ok = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ElseTestFn {
            domain: h_dom_ok,
            s_zz,
            inner_f: f_lazy,
        }))));
        assert_eq!(h_ok.apply(&tup_ab, sp).unwrap(), Value::Int(1));
        assert_eq!(h_ok.apply(&Value::Str(s_ab), sp).unwrap(), Value::Int(1));
    }

    #[test]
    fn f6_iter7_findings_unit_tests() {
        let intern = InternTable::new();
        let _guard = crate::intern::InternTableGuard::push(&intern);
        let sp = Span::default();
        let s_a = intern.intern_str("a");
        let s_b = intern.intern_str("b");
        let str_ab = intern.intern_str("ab");
        let s_field = intern.intern_str("s");
        let tup_ab = Value::Seq(Arc::from([Value::Str(s_a), Value::Str(s_b)]));

        // Finding 1: recursive normalization of normalizable LazySet::Unnorm inside const ops,
        // while keeping heterogeneous Unnorm sets unnormalized.
        let unnorm_ab = Value::make_set_enum(vec![Value::Str(str_ab)], sp).unwrap();
        let nested_set = Value::make_set_enum(vec![unnorm_ab.clone()], sp).unwrap();
        let canon_nested = nested_set.canonicalize_const_op_funcs(sp).unwrap();
        assert!(!canon_nested.has_unnorm());
        if let Value::Set(outer) = &canon_nested {
            assert!(outer[0].contains_expr(&tup_ab, sp).unwrap());
        } else {
            panic!("expected Value::Set, got {canon_nested:?}");
        }

        let rec_unnorm = Value::make_record(vec![(s_field, unnorm_ab.clone())]);
        assert!(
            !rec_unnorm
                .canonicalize_const_op_funcs(sp)
                .unwrap()
                .has_unnorm()
        );

        let seq_unnorm = Value::Seq(Arc::from([unnorm_ab]));
        assert!(
            !seq_unnorm
                .canonicalize_const_op_funcs(sp)
                .unwrap()
                .has_unnorm()
        );

        let het_unnorm = Value::make_set_enum(vec![Value::Str(s_a), Value::Int(1)], sp).unwrap();
        let het_canon = het_unnorm.canonicalize_const_op_funcs(sp).unwrap();
        assert!(het_canon.has_unnorm());
        assert!(het_canon.contains_expr(&Value::Str(s_a), sp).unwrap());
        assert!(matches!(
            het_canon
                .contains_expr(&Value::Int(1), sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));

        // Finding 2 & 4: Value::contains_expr checks Unnorm ahead of Nat in Union, and
        // try_format_tla_with_terse normalizes Unnorm under -terse.
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let unnorm_a = Value::make_set_enum(vec![Value::Str(s_a)], sp).unwrap();
        let nat_cup_a = nat.union_expr(&unnorm_a, sp).unwrap();
        assert!(matches!(
            nat_cup_a
                .contains_expr(&Value::Int(5), sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            het_unnorm
                .try_format_tla_with_terse(&intern, true, sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        let dedup_set = Value::make_set_enum(vec![Value::Str(str_ab), tup_ab], sp).unwrap();
        assert_eq!(
            dedup_set
                .try_format_tla_with_terse(&intern, true, sp)
                .unwrap(),
            "{\"ab\"}"
        );
        let sub30 = Value::LazySet(Arc::new(LazySet::Subset(Value::IntRange(1, 30))));
        assert_eq!(
            sub30.try_format_tla_with_terse(&intern, true, sp).unwrap(),
            "SUBSET 1..30"
        );
    }

    #[test]
    fn f6_iter7_findings_subset_unit_tests() {
        #[derive(Debug)]
        struct ConstPred(bool);
        impl super::SetPredEval for ConstPred {
            fn pred_holds(&self, _elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(self.0)
            }
            fn identity_tag(&self) -> usize {
                0x7001 + usize::from(self.0)
            }
            fn const_pred_result(&self, _span: Span) -> Option<EvalResult<bool>> {
                Some(Ok(self.0))
            }
        }
        #[derive(Debug)]
        struct EmptySetOnlyPred;
        impl super::SetPredEval for EmptySetOnlyPred {
            fn pred_holds(&self, elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(elem.is_empty_set())
            }
            fn identity_tag(&self) -> usize {
                0x7003
            }
        }

        let sp = Span::default();
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let sub30 = Value::LazySet(Arc::new(LazySet::Subset(Value::IntRange(1, 30))));

        // Finding 5: IsFiniteSet({x \in Inf : P(x)}) raises InfiniteSet.
        let inf_pred = Value::LazySet(Arc::new(LazySet::SetPred {
            base: nat,
            pred: Arc::new(ConstPred(false)),
        }));
        assert!(matches!(
            inf_pred.is_finite_set(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            inf_pred
                .is_subset_of_expr(&Value::IntRange(1, 1), sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // Finding 6: SetPred over SUBSET (1..30) streams/evaluates without >25 enumeration error.
        let one_set = Value::make_set(vec![Value::Int(1)], sp).unwrap();
        let set_of_one_set = Value::make_set(vec![one_set.clone()], sp).unwrap();
        let sub30_false = Value::LazySet(Arc::new(LazySet::SetPred {
            base: sub30.clone(),
            pred: Arc::new(ConstPred(false)),
        }));
        assert!(sub30_false.is_subset_of_expr(&one_set, sp).unwrap());
        assert!(sub30_false.is_subset_of(&one_set, sp).unwrap());

        let sub30_true = Value::LazySet(Arc::new(LazySet::SetPred {
            base: sub30,
            pred: Arc::new(ConstPred(true)),
        }));
        assert!(!sub30_true.is_subset_of_expr(&set_of_one_set, sp).unwrap());

        let sub26 = Value::LazySet(Arc::new(LazySet::Subset(Value::IntRange(1, 26))));
        let sub26_only_empty = Value::LazySet(Arc::new(LazySet::SetPred {
            base: sub26,
            pred: Arc::new(EmptySetOnlyPred),
        }));
        let mut yielded = 0usize;
        let cont = sub26_only_empty
            .for_each_elem(sp, |elem| {
                assert!(elem.is_empty_set());
                yielded += 1;
                Ok(false)
            })
            .unwrap();
        assert!(!cont);
        assert_eq!(yielded, 1);

        // Mixed Seq([]) + >16 Funcs of differing domain sizes (LeastCircularSubstring Corpus pattern).
        let mut corpus_items = vec![Value::empty_seq()];
        for mask in 0i64..16 {
            let entries: Vec<(Value, Value)> = (0i64..5)
                .map(|idx| (Value::Int(idx), Value::Int((mask >> idx) & 1)))
                .collect();
            corpus_items.push(Value::make_func(entries, sp).unwrap());
        }
        let f6 = Value::make_func(
            (0i64..6)
                .map(|idx| (Value::Int(idx), Value::Int(0)))
                .collect(),
            sp,
        )
        .unwrap();
        corpus_items.push(f6.clone());
        let corpus = Value::make_set(corpus_items, sp).unwrap();
        assert!(corpus.contains_expr(&f6, sp).unwrap());
    }

    #[test]
    fn f6_iter10_empty_func_vs_empty_seq_semantics() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let intern = InternTable::new();
        let _guard = crate::intern::InternTableGuard::push(&intern);
        let sp = Span::default();
        let ka = intern.intern_str("a");
        let empty_fn = Value::make_func(vec![], sp).unwrap();
        let empty_lam = Value::make_lambda_func(Value::empty_set(), vec![], sp).unwrap();
        let empty_seq = Value::empty_seq();

        assert!(matches!(empty_fn, Value::Func(ref e) if e.is_empty()));
        assert!(matches!(empty_lam, Value::Func(ref e) if e.is_empty()));
        assert_eq!(empty_fn, empty_seq);
        assert!(empty_fn.tla_eq(&empty_seq, sp).unwrap());
        assert!(empty_fn.tla_expr_eq(&empty_seq, sp).unwrap());
        assert_eq!(empty_fn.cmp(&empty_seq), std::cmp::Ordering::Equal);
        assert_eq!(
            empty_fn.fingerprint128().unwrap(),
            empty_seq.fingerprint128().unwrap()
        );
        let mut hf = DefaultHasher::new();
        let mut hs = DefaultHasher::new();
        empty_fn.hash(&mut hf);
        empty_seq.hash(&mut hs);
        assert_eq!(hf.finish(), hs.finish());

        assert_eq!(empty_fn.format_tla(&intern), "<<>>");
        assert_eq!(empty_fn.domain(sp).unwrap(), Value::empty_set());

        // Out-of-domain EXCEPT on empty function succeeds cleanly (matches TLC).
        assert_eq!(
            empty_fn
                .except_at(
                    &[ExceptPathKey::Index(vec![Value::Str(ka)])],
                    |old| Ok(old.clone()),
                    sp,
                )
                .unwrap(),
            empty_fn
        );
        assert_eq!(
            empty_fn
                .except_at(&[ExceptPathKey::Field(ka)], |old| Ok(old.clone()), sp)
                .unwrap(),
            empty_fn
        );
        assert_eq!(
            empty_fn
                .except_at(
                    &[ExceptPathKey::Index(vec![Value::Int(1)])],
                    |old| Ok(old.clone()),
                    sp,
                )
                .unwrap(),
            empty_fn
        );

        // Out-of-domain EXCEPT on empty sequence rejects non-integer keys.
        assert!(matches!(
            empty_seq
                .except_at(
                    &[ExceptPathKey::Index(vec![Value::Str(ka)])],
                    |old| Ok(old.clone()),
                    sp,
                )
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            empty_seq
                .except_at(&[ExceptPathKey::Field(ka)], |old| Ok(old.clone()), sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert_eq!(
            empty_seq
                .except_at(
                    &[ExceptPathKey::Index(vec![Value::Int(1)])],
                    |old| Ok(old.clone()),
                    sp,
                )
                .unwrap(),
            empty_seq
        );

        // Function application on empty function fails.
        assert!(matches!(
            empty_fn.apply(&Value::Str(ka), sp).unwrap_err().kind,
            EvalErrorKind::EvalFailure { .. }
        ));
        assert!(matches!(
            empty_fn.apply(&Value::Int(1), sp).unwrap_err().kind,
            EvalErrorKind::EvalFailure { .. }
        ));

        // FuncSet [{} -> {1}] produces and contains empty_func.
        let fs = Value::make_func_set(Value::empty_set(), Value::Set(Arc::from([Value::Int(1)])));
        assert!(fs.contains(&empty_fn, sp).unwrap());
        let elems = fs.enumerate_at(sp).unwrap();
        assert_eq!(elems.len(), 1);
        assert!(matches!(elems[0], Value::Func(ref e) if e.is_empty()));
        let seq_set = Value::make_seq_set(Value::Set(Arc::from([Value::Int(1)])));
        assert!(seq_set.contains(&empty_fn, sp).unwrap());
    }

    #[test]
    fn f6_iter11_empty_func_vs_str_symmetric_type_error() {
        let intern = InternTable::new();
        let _guard = crate::intern::InternTableGuard::push(&intern);
        let sp = Span::default();
        let sempty = intern.intern_str("");
        let empty_str = Value::Str(sempty);
        let ef = Value::empty_func();
        let empty_seq = Value::empty_seq();

        // Scalar comparisons: empty_func vs "" must fail symmetrically (matching TLC).
        assert!(matches!(
            ef.tla_expr_eq(&empty_str, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            empty_str.tla_expr_eq(&ef, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            ef.tla_expr_cmp(&empty_str, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            empty_str.tla_expr_cmp(&ef, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        // Singleton set equality: {empty_func} = {""} and {""} = {empty_func} both fail (TypeError).
        let set_ef = Value::make_set_enum(vec![ef.clone()], sp).unwrap();
        let set_str = Value::make_set_enum(vec![empty_str.clone()], sp).unwrap();
        let set_seq = Value::make_set_enum(vec![empty_seq.clone()], sp).unwrap();
        assert!(matches!(
            set_ef.tla_expr_eq(&set_str, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            set_str.tla_expr_eq(&set_ef, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            set_str.contains_expr(&ef, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(matches!(
            set_ef.contains_expr(&empty_str, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));

        // Existing Seq vs Str & empty_func vs Seq behaviors remain intact.
        assert!(empty_seq.tla_expr_eq(&empty_str, sp).unwrap());
        assert!(empty_str.tla_expr_eq(&empty_seq, sp).is_err());
        assert!(set_seq.tla_expr_eq(&set_str, sp).unwrap());
        assert!(set_str.tla_expr_eq(&set_seq, sp).is_err());
        assert!(ef.tla_expr_eq(&empty_seq, sp).unwrap());
        assert!(empty_seq.tla_expr_eq(&ef, sp).unwrap());
    }

    #[test]
    fn f6_iter13_compound_exceeds_enum_limit_and_union_domain_lazy_func() {
        #[derive(Debug)]
        struct UnionDomLazyFunc(Value);
        impl LazyFuncEval for UnionDomLazyFunc {
            fn domain(&self) -> &Value {
                &self.0
            }
            fn eval_at(&self, _key: &Value, _span: Span) -> EvalResult<Value> {
                Ok(Value::Int(42))
            }
            fn identity_tag(&self) -> usize {
                std::ptr::from_ref(self) as usize
            }
        }

        let sp = Span::default();
        let big_sub = Value::make_subset(Value::IntRange(1, 25));
        let set_99 = Value::make_set(vec![Value::Int(99)], sp).unwrap();
        let small = Value::make_set(vec![set_99.clone()], sp).unwrap();
        let big_union = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            big_sub.clone(),
            small.clone(),
        ]))));
        let big_diff = Value::LazySet(Arc::new(LazySet::Diff(big_sub.clone(), small.clone())));
        let big_inter_unenum = Value::LazySet(Arc::new(LazySet::Intersect(Arc::from([
            big_sub.clone(),
            Value::make_subset(Value::IntRange(2, 26)),
        ]))));
        let big_inter_enum = Value::LazySet(Arc::new(LazySet::Intersect(Arc::from([
            big_sub.clone(),
            small.clone(),
        ]))));
        let sub_of_union = Value::make_subset(big_union.clone());
        let fs_of_union = Value::make_func_set(big_union.clone(), Value::IntRange(0, 1));

        assert!(big_union.exceeds_enum_limit(sp).unwrap());
        assert!(big_diff.exceeds_enum_limit(sp).unwrap());
        assert!(big_inter_unenum.exceeds_enum_limit(sp).unwrap());
        assert!(!big_inter_enum.exceeds_enum_limit(sp).unwrap());
        assert!(sub_of_union.exceeds_enum_limit(sp).unwrap());
        assert!(fs_of_union.exceeds_enum_limit(sp).unwrap());
        assert_eq!(
            big_inter_enum.enumerate_at(sp).unwrap(),
            Vec::<Value>::new()
        );

        // Value::domain must NOT attempt to materialize a LazyFunc over an unenumerable Union domain.
        let lf = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(UnionDomLazyFunc(
            big_union.clone(),
        )))));
        let dom = lf.domain(sp).expect("domain over big union must not fail");
        assert!(dom.contains_expr(&set_99, sp).unwrap());
        assert!(dom.contains_expr(&Value::empty_set(), sp).unwrap());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter14_funcset_unenum_domain_setpred_cap_and_compound() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        #[derive(Debug)]
        struct ConstLazyFn {
            domain: Value,
            val: Value,
        }
        impl LazyFuncEval for ConstLazyFn {
            fn domain(&self) -> &Value {
                &self.domain
            }
            fn eval_at(&self, _key: &Value, _span: Span) -> EvalResult<Value> {
                Ok(self.val.clone())
            }
            fn identity_tag(&self) -> usize {
                std::ptr::from_ref(self) as usize
            }
            fn try_eval_constant(
                &self,
                _sample_key: &Value,
                _span: Span,
            ) -> Option<EvalResult<Value>> {
                Some(Ok(self.val.clone()))
            }
        }

        #[derive(Debug)]
        struct NonConstConstFalsePred;
        impl SetPredEval for NonConstConstFalsePred {
            fn pred_holds(&self, _elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(false)
            }
            fn identity_tag(&self) -> usize {
                0xF614_0001
            }
        }

        #[derive(Debug)]
        struct ConstFalsePred;
        impl SetPredEval for ConstFalsePred {
            fn pred_holds(&self, _elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(false)
            }
            fn identity_tag(&self) -> usize {
                0xF614_0002
            }
            fn const_pred_result(&self, _span: Span) -> Option<EvalResult<bool>> {
                Some(Ok(false))
            }
        }

        #[derive(Debug)]
        struct EqSetPred(Value);
        impl SetPredEval for EqSetPred {
            fn pred_holds(&self, elem: &Value, span: Span) -> EvalResult<bool> {
                elem.tla_expr_eq(&self.0, span)
            }
            fn identity_tag(&self) -> usize {
                0xF614_0003
            }
        }

        let sp = Span::default();
        let sub25 = Value::make_subset(Value::IntRange(1, 25));
        let sub26 = Value::make_subset(Value::IntRange(1, 26));
        let big_rng = Value::IntRange(1, 5_000_000);
        let one_set = Value::Set(Arc::from([Value::Int(1)]));
        let two_set = Value::Set(Arc::from([Value::Int(2)]));
        let pair_set = Value::IntRange(1, 2);

        // Bug 1: should_build_lazy_func for 1..5_000_000.
        assert!(big_rng.should_build_lazy_func());
        assert!(!Value::IntRange(1, 100).should_build_lazy_func());

        // Bug 1: [D -> {}] empty codomain over unenumerable finite D.
        for dom in [&sub25, &big_rng] {
            let fs_empty = Value::make_func_set(dom.clone(), Value::empty_set());
            assert_eq!(fs_empty.enumerate_at(sp).unwrap(), [] as [Value; 0]);
            assert!(fs_empty.tla_expr_eq(&Value::empty_set(), sp).unwrap());
            assert_eq!(fs_empty.cardinality(sp).unwrap(), 0);
            let f_const = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFn {
                domain: dom.clone(),
                val: Value::Int(1),
            }))));
            assert!(!fs_empty.contains_expr(&f_const, sp).unwrap());
            assert!(!fs_empty.contains(&f_const, sp).unwrap());

            // Singleton codomain [D -> {1}] yields ConstLazyFuncEval matching RuntimeLazyFunc.
            let fs_sing = Value::make_func_set(dom.clone(), one_set.clone());
            let elems = fs_sing.enumerate_at(sp).unwrap();
            assert_eq!(elems.len(), 1);
            assert!(fs_sing.contains_expr(&f_const, sp).unwrap());
            assert!(fs_sing.contains(&f_const, sp).unwrap());
            assert!(
                !Value::make_func_set(dom.clone(), two_set.clone())
                    .contains_expr(&f_const, sp)
                    .unwrap()
            );
            assert!(f_const.tla_expr_eq(&elems[0], sp).unwrap());
            assert_eq!(f_const, elems[0]);
            let mut h1 = DefaultHasher::new();
            let mut h2 = DefaultHasher::new();
            f_const.hash(&mut h1);
            elems[0].hash(&mut h2);
            assert_eq!(h1.finish(), h2.finish());

            let set_of_f = Value::make_set(vec![f_const.clone()], sp).unwrap();
            assert!(fs_sing.tla_expr_eq(&set_of_f, sp).unwrap());
            assert!(fs_sing.is_subset_of_expr(&set_of_f, sp).unwrap());

            // G == [f \in [D -> {1}] |-> 1]: G[f_const] = 1 and G = G.
            let g_fn = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFn {
                domain: fs_sing.clone(),
                val: Value::Int(1),
            }))));
            assert_eq!(g_fn.apply(&f_const, sp).unwrap(), Value::Int(1));
            assert!(g_fn.tla_expr_eq(&g_fn, sp).unwrap());

            // EXCEPT override breaking singleton codomain.
            let sample_key = Value::first_elem_stream(dom, sp).unwrap().unwrap();
            let f_exc_bad = f_const
                .except_at(
                    &[ExceptPathKey::Index(vec![sample_key])],
                    |_| Ok(Value::Int(2)),
                    sp,
                )
                .unwrap();
            assert!(!fs_sing.contains_expr(&f_exc_bad, sp).unwrap());

            // Non-singleton codomain |cod| >= 2 still rejects unenumerable domain.
            let fs_pair = Value::make_func_set(dom.clone(), pair_set.clone());
            assert!(matches!(
                fs_pair.enumerate_at(sp).unwrap_err().kind,
                EvalErrorKind::InfiniteSet { .. }
            ));
        }

        // Infinite domain [Nat -> {}] & [Nat -> {1}] still fail with InfiniteSet.
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        assert!(matches!(
            Value::make_func_set(nat.clone(), Value::empty_set())
                .enumerate_at(sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert!(matches!(
            Value::make_func_set(nat, one_set.clone())
                .enumerate_at(sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // Bug 2: SetPred enumeration uses cap 63 (SUBSET (1..26) succeeds in enumerate_at).
        let sp_sub26_false = Value::make_set_pred(sub26.clone(), Arc::new(ConstFalsePred));
        assert_eq!(sp_sub26_false.enumerate_at(sp).unwrap(), [] as [Value; 0]);

        let mut seen = 0usize;
        let sp_sub26_empty = Value::make_set_pred(sub26, Arc::new(EqSetPred(Value::empty_set())));
        sp_sub26_empty
            .for_each_elem(sp, |el| {
                assert!(el.is_empty_set());
                seen += 1;
                Ok(false)
            })
            .unwrap();
        assert_eq!(seen, 1);

        // Bug 3: SetPred over Union, Diff, Intersect, and nested SetPred containing SUBSET(1..25) / SUBSET(1..12).
        let set_99 = Value::make_set(vec![Value::Int(99)], sp).unwrap();
        let small_99 = Value::make_set(vec![set_99.clone()], sp).unwrap();
        let union_sub12 = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            Value::make_subset(Value::IntRange(1, 12)),
            small_99.clone(),
        ]))));
        let sp_union12 = Value::make_set_pred(union_sub12, Arc::new(EqSetPred(set_99.clone())));
        assert_eq!(sp_union12.enumerate_at(sp).unwrap(), vec![set_99.clone()]);

        // Union containing SUBSET(1..25) streams past cap 24 without enumeration limit error.
        let union_sub25 = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            sub25.clone(),
            small_99.clone(),
        ]))));
        let mut first_elem = None;
        Value::make_set_pred(union_sub25.clone(), Arc::new(EqSetPred(Value::empty_set())))
            .for_each_elem(sp, |el| {
                first_elem = Some(el);
                Ok(false)
            })
            .unwrap();
        assert_eq!(first_elem, Some(Value::empty_set()));
        assert_eq!(
            Value::make_set_pred(union_sub25, Arc::new(ConstFalsePred))
                .enumerate_at(sp)
                .unwrap(),
            Vec::<Value>::new()
        );

        // Intersect, Diff, and nested SetPred over SUBSET(1..25).
        let inter_25 = Value::LazySet(Arc::new(LazySet::Intersect(Arc::from([
            sub25.clone(),
            Value::make_set(vec![Value::empty_set(), set_99], sp).unwrap(),
        ]))));
        let sp_inter25 = Value::make_set_pred(inter_25, Arc::new(EqSetPred(Value::empty_set())));
        assert_eq!(
            sp_inter25.enumerate_at(sp).unwrap(),
            vec![Value::empty_set()]
        );

        let diff_sub12 = Value::LazySet(Arc::new(LazySet::Diff(
            Value::make_subset(Value::IntRange(1, 12)),
            Value::make_set(vec![Value::Set(Arc::from([Value::Int(1)]))], sp).unwrap(),
        )));
        let sp_diff12 = Value::make_set_pred(diff_sub12, Arc::new(EqSetPred(Value::empty_set())));
        assert_eq!(
            sp_diff12.enumerate_at(sp).unwrap(),
            vec![Value::empty_set()]
        );

        let nested_sub25 = Value::make_set_pred(sub25, Arc::new(NonConstConstFalsePred));
        let nested_outer = Value::make_set_pred(nested_sub25, Arc::new(ConstFalsePred));
        assert_eq!(nested_outer.enumerate_at(sp).unwrap(), Vec::<Value>::new());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter15_value_funcset_setpred_union_empty_cross_and_cross_eq() {
        #[derive(Debug)]
        struct ConstLazyFn {
            domain: Value,
            val: Value,
        }
        impl LazyFuncEval for ConstLazyFn {
            fn domain(&self) -> &Value {
                &self.domain
            }
            fn eval_at(&self, _key: &Value, _span: Span) -> EvalResult<Value> {
                Ok(self.val.clone())
            }
            fn identity_tag(&self) -> usize {
                std::ptr::from_ref(self) as usize
            }
            fn try_eval_constant(
                &self,
                _sample_key: &Value,
                _span: Span,
            ) -> Option<EvalResult<Value>> {
                Some(Ok(self.val.clone()))
            }
        }

        #[derive(Debug)]
        struct EqPred(Value);
        impl SetPredEval for EqPred {
            fn pred_holds(&self, elem: &Value, span: Span) -> EvalResult<bool> {
                elem.tla_expr_eq(&self.0, span)
            }
            fn identity_tag(&self) -> usize {
                0xF615_0001
            }
        }

        #[derive(Debug)]
        struct LeTwoPred;
        impl SetPredEval for LeTwoPred {
            fn pred_holds(&self, elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(matches!(elem, Value::Int(n) if *n <= 2))
            }
            fn identity_tag(&self) -> usize {
                0xF615_0002
            }
        }

        #[derive(Debug)]
        struct TruePred;
        impl SetPredEval for TruePred {
            fn pred_holds(&self, _elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(true)
            }
            fn identity_tag(&self) -> usize {
                0xF615_0003
            }
        }

        let sp = Span::default();
        let big_rng = Value::IntRange(1, 5_000_000);
        let d_filt = Value::make_set_pred(big_rng.clone(), Arc::new(EqPred(Value::Int(1))));
        let c_filt = Value::make_set_pred(big_rng.clone(), Arc::new(LeTwoPred));
        let pair_set = Value::IntRange(1, 2);

        // Bug 1 (P2b, P2f): [D -> {1, 2}] and [D -> C] enumerate & compute cardinality.
        for cod in [&pair_set, &c_filt] {
            let fs = Value::make_func_set(d_filt.clone(), cod.clone());
            assert!(!Value::funcset_exceeds_enum_limit(&d_filt, cod, sp).unwrap());
            assert_eq!(fs.cardinality(sp).unwrap(), 2);
            let elems = fs.enumerate_at(sp).unwrap();
            assert_eq!(elems.len(), 2);
            let expected = Value::make_set(
                vec![
                    Value::Seq(Arc::from([Value::Int(1)])),
                    Value::Seq(Arc::from([Value::Int(2)])),
                ],
                sp,
            )
            .unwrap();
            assert!(fs.tla_expr_eq(&expected, sp).unwrap());
        }
        // SUBSET D (filtered) must not panic or fail exceeds_enum_limit.
        let sub_d = Value::make_subset(d_filt.clone());
        assert!(!Value::subset_base_exceeds_enum_limit(&d_filt, sp).unwrap());
        assert_eq!(sub_d.cardinality(sp).unwrap(), 2);
        assert_eq!(sub_d.enumerate_at(sp).unwrap().len(), 2);

        // Truly huge filtered domain with non-singleton codomain still rejects.
        let d_true = Value::make_set_pred(big_rng.clone(), Arc::new(TruePred));
        assert!(Value::funcset_exceeds_enum_limit(&d_true, &pair_set, sp).unwrap());
        assert!(matches!(
            Value::make_func_set(d_true, pair_set)
                .enumerate_at(sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // Bug 2 sibling: Cross == Cross & RecordSet == RecordSet structural equality.
        let one_set = Value::Set(Arc::from([Value::Int(1)]));
        let two_set = Value::Set(Arc::from([Value::Int(2)]));
        let big_cross_1 = Value::cross(vec![big_rng.clone(), one_set.clone()], sp).unwrap();
        let big_cross_1_b = Value::cross(vec![big_rng.clone(), one_set.clone()], sp).unwrap();
        let big_cross_2 = Value::cross(vec![big_rng.clone(), two_set], sp).unwrap();
        assert!(big_cross_1.tla_expr_eq(&big_cross_1_b, sp).unwrap());
        assert!(!big_cross_1.tla_expr_eq(&big_cross_2, sp).unwrap());

        let intern = InternTable::new();
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let rec_1 = Value::make_record_set(vec![(fa, big_rng.clone()), (fb, one_set)]);
        let rec_1_b = Value::make_record_set(vec![
            (fb, Value::Set(Arc::from([Value::Int(1)]))),
            (fa, big_rng.clone()),
        ]);
        assert!(rec_1.tla_expr_eq(&rec_1_b, sp).unwrap());

        // Bug 3 (P10): SetPred over Union containing {} \X Nat in either order.
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let empty_x_nat = Value::cross(vec![Value::empty_set(), nat.clone()], sp).unwrap();
        let u_big = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            big_rng.clone(),
            empty_x_nat.clone(),
        ]))));
        let u_small_first = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            empty_x_nat.clone(),
            Value::IntRange(1, 3),
        ]))));
        assert!(!u_big.is_finite());
        assert!(u_big.is_finite_or_empty_cross());
        assert!(!u_small_first.is_finite());
        assert!(u_small_first.is_finite_or_empty_cross());
        assert_eq!(u_small_first.cardinality(sp).unwrap(), 3);
        let u_empty_union = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            empty_x_nat.clone(),
            Value::empty_set(),
        ]))));
        assert!(!u_empty_union.is_finite());
        assert!(u_empty_union.is_finite_or_empty_cross());
        assert!(matches!(
            u_empty_union.cardinality(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let lf_ec = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFn {
            domain: empty_x_nat.clone(),
            val: Value::Int(1),
        }))));
        assert!(matches!(
            lf_ec.to_canonical_func(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let lf_empty_union = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFn {
            domain: u_empty_union,
            val: Value::Int(1),
        }))));
        assert!(matches!(
            lf_empty_union.to_canonical_func(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        assert_eq!(
            Value::make_set_pred(u_big, Arc::new(EqPred(Value::Int(1))))
                .enumerate_at(sp)
                .unwrap(),
            vec![Value::Int(1)]
        );
        assert_eq!(
            Value::make_set_pred(u_small_first, Arc::new(EqPred(Value::Int(1))))
                .enumerate_at(sp)
                .unwrap(),
            vec![Value::Int(1)]
        );
        let nat_x_empty = Value::cross(vec![nat, Value::empty_set()], sp).unwrap();
        let u_nat_empty = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            Value::IntRange(1, 3),
            nat_x_empty,
        ]))));
        assert!(!u_nat_empty.is_finite());
        assert!(matches!(
            Value::make_set_pred(u_nat_empty, Arc::new(EqPred(Value::Int(1))))
                .enumerate_at(sp)
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // Bug 4 (P14d): [D -> ({} \X Nat)] membership raises TypeError for non-tuple 1, false for <<1, 2>>.
        let fs_empty_cross = Value::make_func_set(big_rng.clone(), empty_x_nat);
        let lf_int = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFn {
            domain: big_rng.clone(),
            val: Value::Int(1),
        }))));
        let lf_tup = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFn {
            domain: big_rng,
            val: Value::Seq(Arc::from([Value::Int(1), Value::Int(2)])),
        }))));
        assert!(matches!(
            fs_empty_cross.contains_expr(&lf_int, sp).unwrap_err().kind,
            EvalErrorKind::TypeError { .. }
        ));
        assert!(!fs_empty_cross.contains_expr(&lf_tup, sp).unwrap());

        // Override covering all elements of singleton filtered domain.
        let lf_sing_filt = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFn {
            domain: d_filt.clone(),
            val: Value::Int(1),
        }))));
        let lf_sing_exc = lf_sing_filt
            .except_at(
                &[ExceptPathKey::Index(vec![Value::Int(1)])],
                |_| Ok(Value::Int(2)),
                sp,
            )
            .unwrap();
        let fs_sing_two = Value::make_func_set(d_filt, Value::Set(Arc::from([Value::Int(2)])));
        assert!(fs_sing_two.contains_expr(&lf_sing_exc, sp).unwrap());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter15_value_gate_retry_extensionality_and_empty_cross() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        #[derive(Debug)]
        struct ConstLazyFn {
            domain: Value,
            val: Value,
        }
        impl crate::LazyFuncEval for ConstLazyFn {
            fn domain(&self) -> &Value {
                &self.domain
            }
            fn eval_at(&self, _key: &Value, _span: Span) -> EvalResult<Value> {
                Ok(self.val.clone())
            }
            fn identity_tag(&self) -> usize {
                std::ptr::from_ref(self) as usize
            }
            fn try_eval_constant(
                &self,
                _sample_key: &Value,
                _span: Span,
            ) -> Option<EvalResult<Value>> {
                Some(Ok(self.val.clone()))
            }
        }

        #[derive(Debug)]
        struct IdLazyFn {
            domain: Value,
        }
        impl crate::LazyFuncEval for IdLazyFn {
            fn domain(&self) -> &Value {
                &self.domain
            }
            fn eval_at(&self, key: &Value, _span: Span) -> EvalResult<Value> {
                Ok(key.clone())
            }
            fn identity_tag(&self) -> usize {
                std::ptr::from_ref(self) as usize
            }
        }

        #[derive(Debug)]
        struct EqPred(Value);
        impl SetPredEval for EqPred {
            fn pred_holds(&self, elem: &Value, span: Span) -> EvalResult<bool> {
                elem.tla_expr_eq(&self.0, span)
            }
            fn identity_tag(&self) -> usize {
                0xF615_2001
            }
        }

        #[derive(Debug)]
        struct LeTwoPred;
        impl SetPredEval for LeTwoPred {
            fn pred_holds(&self, elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(matches!(elem, Value::Int(n) if *n >= 1 && *n <= 2))
            }
            fn identity_tag(&self) -> usize {
                0xF615_2002
            }
        }

        let sp = Span::default();
        let hash_of = |v: &Value| {
            let mut h = DefaultHasher::new();
            v.hash(&mut h);
            h.finish()
        };
        let big_rng = Value::IntRange(1, 5_000_000);
        let d1 = Value::make_set_pred(big_rng.clone(), Arc::new(EqPred(Value::Int(1))));
        let f1 = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFn {
            domain: d1.clone(),
            val: Value::Int(1),
        }))))
        .except_at(
            &[ExceptPathKey::Index(vec![Value::Int(1)])],
            |_| Ok(Value::Int(2)),
            sp,
        )
        .unwrap();
        let f2 = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFn {
            domain: d1.clone(),
            val: Value::Int(2),
        }))));
        let f3 = Value::Seq(Arc::from([Value::Int(2)]));
        assert!(f1.tla_expr_eq(&f2, sp).unwrap());
        assert!(f2.tla_expr_eq(&f1, sp).unwrap());
        assert!(f1.tla_eq(&f2, sp).unwrap());
        assert!(f1.tla_expr_eq(&f3, sp).unwrap());
        assert_eq!(f1.tla_expr_cmp(&f2, sp).unwrap(), Ordering::Equal);
        assert_eq!(f1, f2);
        assert_eq!(f1, f3);
        assert_eq!(f2, f3);
        assert_eq!(f1.cmp(&f2), Ordering::Equal);
        assert_eq!(hash_of(&f1), hash_of(&f2));
        assert_eq!(hash_of(&f1), hash_of(&f3));
        let s1 = Value::make_set(vec![f1.clone()], sp).unwrap();
        let s2 = Value::make_set(vec![f2.clone()], sp).unwrap();
        assert!(s1.tla_expr_eq(&s2, sp).unwrap());
        assert_eq!(s1, s2);
        assert_eq!(
            Value::make_set(vec![f1, f2], sp)
                .unwrap()
                .cardinality(sp)
                .unwrap(),
            1
        );

        // Multi-override coverage vs partial-override mismatch on 2-element SetPred domain.
        let d2 = Value::make_set_pred(big_rng.clone(), Arc::new(LeTwoPred));
        let g_base = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFn {
            domain: d2.clone(),
            val: Value::Int(1),
        }))));
        let g_partial = g_base
            .except_at(
                &[ExceptPathKey::Index(vec![Value::Int(1)])],
                |_| Ok(Value::Int(2)),
                sp,
            )
            .unwrap();
        let g_all_two = g_partial
            .except_at(
                &[ExceptPathKey::Index(vec![Value::Int(2)])],
                |_| Ok(Value::Int(2)),
                sp,
            )
            .unwrap();
        let g_const_two = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFn {
            domain: d2,
            val: Value::Int(2),
        }))));
        assert!(!g_partial.tla_expr_eq(&g_const_two, sp).unwrap());
        assert!(g_all_two.tla_expr_eq(&g_const_two, sp).unwrap());
        assert_eq!(g_all_two, g_const_two);

        // Finding 2 (P16c & A2c): Union({} \X Nat, 1..3) FuncCtor succeeds; Cardinality([({} \X Nat) -> {1, 2}]) fails.
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let empty_x_nat = Value::cross(vec![Value::empty_set(), nat], sp).unwrap();
        let u_nonempty = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            empty_x_nat.clone(),
            Value::IntRange(1, 3),
        ]))));
        let lf_u = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(IdLazyFn {
            domain: u_nonempty,
        }))));
        let canon_u = lf_u.to_canonical_func(sp).unwrap();
        assert_eq!(
            canon_u,
            Value::Seq(Arc::from([Value::Int(1), Value::Int(2), Value::Int(3)]))
        );
        let fs_empty_cross = Value::make_func_set(empty_x_nat, Value::IntRange(1, 2));
        assert_eq!(
            fs_empty_cross.enumerate_at(sp).unwrap(),
            vec![Value::empty_func()]
        );
        assert!(matches!(
            fs_empty_cross.cardinality(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // Auditor Caveat 1: FuncSet and SUBSET over SetPred wrapping Union(..., {} \X Nat).
        let u_big = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            big_rng,
            Value::cross(
                vec![
                    Value::empty_set(),
                    Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat))),
                ],
                sp,
            )
            .unwrap(),
        ]))));
        let d_union_sp = Value::make_set_pred(u_big, Arc::new(EqPred(Value::Int(1))));
        let fs_union_sp = Value::make_func_set(d_union_sp.clone(), Value::IntRange(1, 2));
        assert!(
            !Value::funcset_exceeds_enum_limit(&d_union_sp, &Value::IntRange(1, 2), sp).unwrap()
        );
        assert_eq!(fs_union_sp.cardinality(sp).unwrap(), 2);
        assert_eq!(fs_union_sp.enumerate_at(sp).unwrap().len(), 2);
        let sub_union_sp = Value::make_subset(d_union_sp.clone());
        assert!(!Value::subset_base_exceeds_enum_limit(&d_union_sp, sp).unwrap());
        assert_eq!(sub_union_sp.cardinality(sp).unwrap(), 2);
        assert_eq!(sub_union_sp.enumerate_at(sp).unwrap().len(), 2);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter16_streaming_choose_union_and_lazy_func_wire() {
        #[derive(Debug)]
        struct MatchSub(usize);
        impl SetPredEval for MatchSub {
            fn pred_holds(&self, elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(
                    matches!(elem, Value::Set(items) if items.len() == self.0 && items.iter().any(|v| *v == Value::Int(1))),
                )
            }
            fn identity_tag(&self) -> usize {
                0xF616_1001
            }
        }

        #[derive(Debug)]
        struct EqValPred(Value);
        impl SetPredEval for EqValPred {
            fn pred_holds(&self, elem: &Value, span: Span) -> EvalResult<bool> {
                elem.tla_expr_eq(&self.0, span)
            }
            fn identity_tag(&self) -> usize {
                0xF616_1002
            }
        }

        let sp = Span::default();
        // Bug 1: SUBSET(1..30) & SUBSET(1..100) streaming; nested Cross streaming; RecordSet streaming.
        let sub30 = Value::make_subset(Value::IntRange(1, 30));
        assert!(sub30.enumerate_at(sp).is_err());
        let mut found_empty = false;
        let mut found_30 = false;
        sub30
            .for_each_elem(sp, &mut |el| {
                if el == Value::empty_set() {
                    found_empty = true;
                }
                if let Value::Set(items) = &el
                    && items.len() == 1
                    && items[0] == Value::Int(30)
                {
                    found_30 = true;
                    return Ok(false);
                }
                Ok(true)
            })
            .unwrap();
        assert!(found_empty && found_30);

        let sub100 = Value::make_subset(Value::IntRange(1, 100));
        let mut saw_singleton = false;
        sub100
            .for_each_elem(sp, &mut |el| {
                if let Value::Set(items) = &el
                    && items.len() == 1
                    && items[0] == Value::Int(100)
                {
                    saw_singleton = true;
                    return Ok(false);
                }
                Ok(true)
            })
            .unwrap();
        assert!(saw_singleton);

        let nested_cross = Value::cross(
            vec![
                Value::cross(vec![Value::IntRange(1, 2000), Value::IntRange(1, 2000)], sp).unwrap(),
                Value::make_set(vec![Value::Int(1)], sp).unwrap(),
            ],
            sp,
        )
        .unwrap();
        let mut saw_nested = false;
        nested_cross
            .for_each_elem(sp, &mut |el| {
                if el
                    == Value::Seq(Arc::from([
                        Value::Seq(Arc::from([Value::Int(1), Value::Int(2)])),
                        Value::Int(1),
                    ]))
                {
                    saw_nested = true;
                    return Ok(false);
                }
                Ok(true)
            })
            .unwrap();
        assert!(saw_nested);

        // Bug 2: CHOOSE domain parity rules.
        let sub25 = Value::make_subset(Value::IntRange(1, 25));
        let mut chose_sub25 = None;
        sub25
            .for_each_choose_elem(sp, &mut |el| {
                if el == Value::empty_set() {
                    chose_sub25 = Some(el);
                    return Ok(false);
                }
                Ok(true)
            })
            .unwrap();
        assert_eq!(chose_sub25, Some(Value::empty_set()));

        let cross_big = Value::cross(
            vec![Value::IntRange(1, 5_000_000), Value::IntRange(1, 5_000_000)],
            sp,
        )
        .unwrap();
        assert!(matches!(
            cross_big
                .for_each_choose_elem(sp, &mut |_| Ok(false))
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));
        let cross_1m =
            Value::cross(vec![Value::IntRange(1, 1000), Value::IntRange(1, 1000)], sp).unwrap();
        assert!(
            cross_1m
                .for_each_choose_elem(sp, &mut |_| Ok(false))
                .is_ok()
        );
        let cross_over_1m =
            Value::cross(vec![Value::IntRange(1, 1001), Value::IntRange(1, 1000)], sp).unwrap();
        assert!(matches!(
            cross_over_1m
                .for_each_choose_elem(sp, &mut |_| Ok(false))
                .unwrap_err()
                .kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        let sp_big = Value::make_set_pred(
            Value::IntRange(1, 5_000_000),
            Arc::new(EqValPred(Value::Int(42))),
        );
        let mut chose_42 = None;
        sp_big
            .for_each_choose_elem(sp, &mut |el| {
                chose_42 = Some(el);
                Ok(false)
            })
            .unwrap();
        assert_eq!(chose_42, Some(Value::Int(42)));

        // Bug 4: Union of multiple empty crosses.
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let str_set = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Str)));
        let ec_nat = Value::cross(vec![Value::empty_set(), nat.clone()], sp).unwrap();
        let ec_str = Value::cross(vec![Value::empty_set(), str_set], sp).unwrap();
        let u_multi = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            ec_nat.clone(),
            ec_str,
        ]))));
        assert!(u_multi.allows_empty_cross_enum(sp));
        assert_eq!(u_multi.cardinality(sp).unwrap(), 0);
        let fs_multi = Value::make_func_set(u_multi, Value::IntRange(1, 2));
        assert_eq!(fs_multi.cardinality(sp).unwrap(), 1);
        assert_eq!(
            fs_multi.enumerate_at(sp).unwrap(),
            vec![Value::empty_func()]
        );

        let u_with_empty = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            ec_nat,
            Value::empty_set(),
        ]))));
        assert!(!u_with_empty.allows_empty_cross_enum(sp));
        assert!(matches!(
            u_with_empty.cardinality(sp).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // Bug 3 helper check: SetPred over SUBSET(1..25) streams without error.
        let sp_sub25 = Value::make_set_pred(sub25, Arc::new(MatchSub(1)));
        assert_eq!(
            sp_sub25.enumerate_at(sp).unwrap(),
            vec![Value::make_set(vec![Value::Int(1)], sp).unwrap()]
        );

        // Bug 6: LazyFunc wire round-trip + fingerprinting over unenumerable Cross.
        let cross_5m_1 = Value::cross(
            vec![
                Value::IntRange(1, 5_000_000),
                Value::make_set(vec![Value::Int(1)], sp).unwrap(),
            ],
            sp,
        )
        .unwrap();
        let lf = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFuncEval {
            domain: cross_5m_1,
            val: Value::Int(1),
        }))));
        let canon = lf.canonicalize_finite_lazy_sets(sp).unwrap();
        assert!(matches!(canon, Value::LazyFunc(_)));
        let repr = match &canon {
            Value::LazyFunc(inner) => inner.to_wire_repr().unwrap(),
            other => panic!("expected LazyFunc, got {other:?}"),
        };
        let LazyFuncEvalWireRepr::Const { domain, val } = repr.eval else {
            panic!("expected Const wire repr");
        };
        let rebuilt = Value::make_lazy_func_from_static_wire(domain, val, repr.overrides);
        assert_eq!(lf.fingerprint128(), rebuilt.fingerprint128());
    }

    #[test]
    fn f6_iter17_streaming_union_and_lazy_func_permute_eq_fp() {
        let sp = Span::default();
        // Bug 3: Union over SUBSET(1..25) \cup {{100}} streams without hitting >24 error.
        let sub25 = Value::LazySet(Arc::new(LazySet::Subset(Value::IntRange(1, 25))));
        let singleton_100 = Value::make_set(
            vec![Value::make_set(vec![Value::Int(100)], sp).unwrap()],
            sp,
        )
        .unwrap();
        let u_sub25 = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            sub25.clone(),
            singleton_100,
        ]))));
        let mut saw_empty = false;
        u_sub25
            .for_each_elem(sp, |el| {
                if el == Value::empty_set() {
                    saw_empty = true;
                    return Ok(false);
                }
                Ok(true)
            })
            .unwrap();
        assert!(saw_empty);

        // Union over ((1..5000) \X (1..5000)) \cup {<<1, 2>>} streams without hitting >1M error.
        let cross_5k =
            Value::cross(vec![Value::IntRange(1, 5000), Value::IntRange(1, 5000)], sp).unwrap();
        let tup12 = Value::Seq(Arc::from([Value::Int(1), Value::Int(2)]));
        let u_cross = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            cross_5k,
            Value::make_set(vec![tup12.clone()], sp).unwrap(),
        ]))));
        let mut saw_tup12 = false;
        u_cross
            .for_each_elem(sp, |el| {
                if el == tup12 {
                    saw_tup12 = true;
                    return Ok(false);
                }
                Ok(true)
            })
            .unwrap();
        assert!(saw_tup12);

        // Union deduplicates across branches without materializing.
        let u_dedup = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            Value::IntRange(1, 3),
            Value::IntRange(2, 4),
        ]))));
        let mut got = Vec::new();
        u_dedup
            .for_each_elem(sp, |el| {
                got.push(el);
                Ok(true)
            })
            .unwrap();
        assert_eq!(
            got,
            vec![Value::Int(1), Value::Int(2), Value::Int(3), Value::Int(4)]
        );

        // Invalid ({} \X Nat) \cup {} still rejects InfiniteSet.
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let ec_nat = Value::cross(vec![Value::empty_set(), nat], sp).unwrap();
        let u_bad = Value::LazySet(Arc::new(LazySet::Union(Arc::from([
            ec_nat,
            Value::empty_set(),
        ]))));
        assert!(matches!(
            u_bad.for_each_elem(sp, |_| Ok(true)).unwrap_err().kind,
            EvalErrorKind::InfiniteSet { .. }
        ));

        // Bug 2: Unenumerable Const LazyFunc with redundant override equals/hashes like base LazyFunc.
        let intern = InternTable::new();
        let a1 = intern.intern_atom("a1");
        let a2 = intern.intern_atom("a2");
        let perm = Perm::from_mapping(vec![a2, a1]);
        let cross_5m_1 = Value::cross(
            vec![
                Value::IntRange(1, 5_000_000),
                Value::make_set(vec![Value::Int(1)], sp).unwrap(),
            ],
            sp,
        )
        .unwrap();
        let lf_a1 = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFuncEval {
            domain: cross_5m_1.clone(),
            val: Value::Atom(a1),
        }))));
        let lf_a2 = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFuncEval {
            domain: cross_5m_1,
            val: Value::Atom(a2),
        }))));
        assert_eq!(lf_a2.permute(&perm), lf_a1);
        assert_eq!(
            lf_a2.permute(&perm).fingerprint128(),
            lf_a1.fingerprint128()
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17b_nonconst_lazy_func_except_noop_pruning_sort_and_hash() {
        use std::hash::{DefaultHasher, Hash, Hasher};

        #[derive(Debug)]
        struct NonConstCrossFn {
            domain: Value,
            fallback: Value,
        }
        impl LazyFuncEval for NonConstCrossFn {
            fn domain(&self) -> &Value {
                &self.domain
            }
            fn eval_at(&self, key: &Value, _span: Span) -> EvalResult<Value> {
                if let Value::Seq(items) = key
                    && items.first() == Some(&Value::Int(1))
                    && let Some(second) = items.get(1)
                {
                    return Ok(second.clone());
                }
                Ok(self.fallback.clone())
            }
            fn identity_tag(&self) -> usize {
                std::ptr::from_ref(self) as usize
            }
            fn collect_atoms(&self, out: &mut Vec<AtomId>) {
                self.domain.collect_atoms(out);
                self.fallback.collect_atoms(out);
            }
            fn permute(&self, perm: &Perm) -> Option<Arc<dyn LazyFuncEval>> {
                Some(Arc::new(Self {
                    domain: self.domain.permute(perm),
                    fallback: self.fallback.permute(perm),
                }))
            }
            fn to_wire_repr(&self) -> Option<LazyFuncEvalWireRepr> {
                Some(LazyFuncEvalWireRepr::Const {
                    domain: self.domain.clone(),
                    val: self.fallback.clone(),
                })
            }
            fn is_pure_deterministic(&self) -> bool {
                true
            }
        }

        #[derive(Debug)]
        struct ImpureCrossFn(Value);
        impl LazyFuncEval for ImpureCrossFn {
            fn domain(&self) -> &Value {
                &self.0
            }
            fn eval_at(&self, _key: &Value, _span: Span) -> EvalResult<Value> {
                Ok(Value::Int(1))
            }
            fn identity_tag(&self) -> usize {
                0xF617_B001
            }
        }

        let sp = Span::default();
        let hash_of = |v: &Value| {
            let mut h = DefaultHasher::new();
            v.hash(&mut h);
            h.finish()
        };

        let intern = InternTable::new();
        let a1 = intern.intern_atom("a1");
        let a2 = intern.intern_atom("a2");
        let perm = Perm::from_mapping(vec![a2, a1]);
        let atom_set = Value::AtomSet(3);
        let cross_5m_a = Value::cross(vec![Value::IntRange(1, 5_000_000), atom_set], sp).unwrap();

        let f_base = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(NonConstCrossFn {
            domain: cross_5m_a.clone(),
            fallback: Value::Atom(a1),
        }))));
        let f_sym_base = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(NonConstCrossFn {
            domain: cross_5m_a,
            fallback: Value::Atom(a2),
        }))));

        let k11 = Value::Seq(Arc::from([Value::Int(1), Value::Atom(a1)]));
        let k12 = Value::Seq(Arc::from([Value::Int(1), Value::Atom(a2)]));

        // 1. No-op EXCEPT on non-const LazyFunc strips override (identical to base).
        let f_noop = f_base
            .except_at(
                &[ExceptPathKey::Index(vec![k11.clone()])],
                |_| Ok(Value::Atom(a1)),
                sp,
            )
            .unwrap();
        assert_eq!(f_noop, f_base);
        assert_eq!(f_noop.cmp(&f_base), Ordering::Equal);
        assert_eq!(hash_of(&f_noop), hash_of(&f_base));
        assert_eq!(
            f_noop.fingerprint128().unwrap(),
            f_base.fingerprint128().unwrap()
        );

        // 2. Override then restore back to un-overridden base value also strips override.
        let f_mod = f_base
            .except_at(
                &[ExceptPathKey::Index(vec![k11.clone()])],
                |_| Ok(Value::Int(99)),
                sp,
            )
            .unwrap();
        assert_ne!(f_mod, f_base);
        let f_restored = f_mod
            .except_at(
                &[ExceptPathKey::Index(vec![k11.clone()])],
                |_| Ok(Value::Atom(a1)),
                sp,
            )
            .unwrap();
        assert_eq!(f_restored, f_base);
        assert_eq!(hash_of(&f_restored), hash_of(&f_base));
        assert_eq!(
            f_restored.fingerprint128().unwrap(),
            f_base.fingerprint128().unwrap()
        );

        // 3. Commuting two-order EXCEPTs produce identical sorted overrides, Eq, Ord, Hash, FP.
        let f_ord1 = f_base
            .except_at(
                &[ExceptPathKey::Index(vec![k11.clone()])],
                |_| Ok(Value::Atom(a2)),
                sp,
            )
            .unwrap()
            .except_at(
                &[ExceptPathKey::Index(vec![k12.clone()])],
                |_| Ok(Value::Atom(a1)),
                sp,
            )
            .unwrap();
        let f_ord2 = f_base
            .except_at(
                &[ExceptPathKey::Index(vec![k12.clone()])],
                |_| Ok(Value::Atom(a1)),
                sp,
            )
            .unwrap()
            .except_at(
                &[ExceptPathKey::Index(vec![k11.clone()])],
                |_| Ok(Value::Atom(a2)),
                sp,
            )
            .unwrap();
        assert_eq!(f_ord1, f_ord2);
        assert_eq!(f_ord1.cmp(&f_ord2), Ordering::Equal);
        assert_eq!(hash_of(&f_ord1), hash_of(&f_ord2));
        assert_eq!(
            f_ord1.fingerprint128().unwrap(),
            f_ord2.fingerprint128().unwrap()
        );

        // 4. Value::permute re-sorts mapped overrides so permuted two-EXCEPT equals target.
        let f_sym_two = f_sym_base
            .except_at(
                &[ExceptPathKey::Index(vec![k11.clone()])],
                |_| Ok(Value::Atom(a2)),
                sp,
            )
            .unwrap()
            .except_at(
                &[ExceptPathKey::Index(vec![k12.clone()])],
                |_| Ok(Value::Atom(a1)),
                sp,
            )
            .unwrap();
        let f_permuted = f_sym_two.permute(&perm);
        assert_eq!(f_permuted, f_ord1);
        assert_eq!(f_permuted.cmp(&f_ord1), Ordering::Equal);
        assert_eq!(hash_of(&f_permuted), hash_of(&f_ord1));
        assert_eq!(
            f_permuted.fingerprint128().unwrap(),
            f_ord1.fingerprint128().unwrap()
        );

        // 5. Impure/nondeterministic LazyFuncEval retains overrides conservatively.
        let cross_5m_12 = Value::cross(
            vec![Value::IntRange(1, 5_000_000), Value::IntRange(1, 2)],
            sp,
        )
        .unwrap();
        let f_impure = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ImpureCrossFn(
            cross_5m_12,
        )))));
        let f_impure_exc = f_impure
            .except_at(
                &[ExceptPathKey::Index(vec![Value::Seq(Arc::from([
                    Value::Int(1),
                    Value::Int(1),
                ]))])],
                |_| Ok(Value::Int(1)),
                sp,
            )
            .unwrap();
        let Value::LazyFunc(inner_imp) = f_impure_exc else {
            panic!("expected LazyFunc");
        };
        assert_eq!(inner_imp.overrides.len(), 1);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17c_structural_set_fp_canonicalizes_nested_finite_lazy_sets() {
        use std::hash::{DefaultHasher, Hash, Hasher};

        #[derive(Debug)]
        struct WireBackedPred {
            tag: usize,
            repr: SetPredWireRepr,
        }
        impl SetPredEval for WireBackedPred {
            fn pred_holds(&self, elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(!matches!(elem, Value::Int(1)))
            }
            fn identity_tag(&self) -> usize {
                self.tag
            }
            fn to_wire_repr(&self) -> Option<SetPredWireRepr> {
                Some(self.repr.clone())
            }
        }

        let sp = Span::default();
        let intern = InternTable::new();
        let m1 = intern.intern_atom("m1");
        let m2 = intern.intern_atom("m2");
        let m3 = intern.intern_atom("m3");
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let s_atoms =
            Value::make_set(vec![Value::Atom(m1), Value::Atom(m2), Value::Atom(m3)], sp).unwrap();
        let one_two = Value::make_int_range(1, 2);
        let big_range = Value::make_int_range(1, 5_000_000);

        let hash_of = |v: &Value| {
            let mut h = DefaultHasher::new();
            v.hash(&mut h);
            h.finish()
        };

        // 1. Cross sub-part: (1..5000000) \X (S \X {1, 2}) vs canonicalized inner Cross.
        let inner_cross = Value::cross(vec![s_atoms.clone(), one_two.clone()], sp).unwrap();
        let inner_cross_canon = inner_cross.to_canonical().unwrap();
        let dom_lazy = Value::cross(vec![big_range.clone(), inner_cross], sp).unwrap();
        let dom_canon = Value::cross(vec![big_range.clone(), inner_cross_canon], sp).unwrap();

        let lf_lazy = Value::make_const_lazy_func(dom_lazy, Value::Atom(m1));
        let lf_canon = Value::make_const_lazy_func(dom_canon, Value::Atom(m1));
        assert_eq!(lf_lazy, lf_canon);
        assert_eq!(lf_lazy.cmp(&lf_canon), Ordering::Equal);
        assert_eq!(hash_of(&lf_lazy), hash_of(&lf_canon));
        assert_eq!(
            lf_lazy.fingerprint128().unwrap(),
            lf_canon.fingerprint128().unwrap()
        );

        // 2. Union sub-part: (1..5000000) \X ((S \X {1}) \cup (S \X {2})).
        let u_lhs = Value::cross(vec![s_atoms.clone(), Value::make_int_range(1, 1)], sp).unwrap();
        let u_rhs = Value::cross(vec![s_atoms.clone(), Value::make_int_range(2, 2)], sp).unwrap();
        let inner_union = Value::LazySet(Arc::new(LazySet::Union(Arc::from([u_lhs, u_rhs]))));
        let inner_union_canon = inner_union.to_canonical().unwrap();
        let lf_union_lazy = Value::make_const_lazy_func(
            Value::cross(vec![big_range.clone(), inner_union], sp).unwrap(),
            Value::Int(0),
        );
        let lf_union_canon = Value::make_const_lazy_func(
            Value::cross(vec![big_range.clone(), inner_union_canon], sp).unwrap(),
            Value::Int(0),
        );
        assert_eq!(lf_union_lazy, lf_union_canon);
        assert_eq!(
            lf_union_lazy.fingerprint128().unwrap(),
            lf_union_canon.fingerprint128().unwrap()
        );

        // 3. RecordSet sub-part: (1..5000000) \X [a: S, b: {1, 2}].
        let inner_rec = Value::make_record_set(vec![(fa, s_atoms), (fb, one_two)]);
        let inner_rec_canon = inner_rec.to_canonical().unwrap();
        let lf_rec_lazy = Value::make_const_lazy_func(
            Value::cross(vec![big_range.clone(), inner_rec], sp).unwrap(),
            Value::Int(0),
        );
        let lf_rec_canon = Value::make_const_lazy_func(
            Value::cross(vec![big_range.clone(), inner_rec_canon], sp).unwrap(),
            Value::Int(0),
        );
        assert_eq!(lf_rec_lazy, lf_rec_canon);
        assert_eq!(
            lf_rec_lazy.fingerprint128().unwrap(),
            lf_rec_canon.fingerprint128().unwrap()
        );

        // 4. Unenumerable SetPred sub-part with distinct SetPredEval instances sharing wire repr.
        let dummy_repr = SetPredWireRepr {
            pattern: crate::hir::BinderPattern::Single(crate::intern::LocalId(0)),
            pred: crate::hir::HirExpr::Bool(true),
            view: SetPredWireView::PartialInit(Box::new([])),
            in_prime: false,
            captured_locals: Vec::new(),
            solver_let_seqs: Vec::new(),
            atom_perm: Vec::new(),
        };
        let sp_a = Value::make_set_pred(
            big_range.clone(),
            Arc::new(WireBackedPred {
                tag: 0x1001,
                repr: dummy_repr.clone(),
            }),
        );
        let sp_b = Value::make_set_pred(
            big_range,
            Arc::new(WireBackedPred {
                tag: 0x2002,
                repr: dummy_repr,
            }),
        );
        let lf_sp_a = Value::make_const_lazy_func(sp_a, Value::Int(7));
        let lf_sp_b = Value::make_const_lazy_func(sp_b, Value::Int(7));
        assert_eq!(lf_sp_a, lf_sp_b);
        assert_eq!(lf_sp_a.cmp(&lf_sp_b), Ordering::Equal);
        assert_eq!(hash_of(&lf_sp_a), hash_of(&lf_sp_b));
        assert_eq!(
            lf_sp_a.fingerprint128().unwrap(),
            lf_sp_b.fingerprint128().unwrap()
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17d_gate17c_remediation_limits_capture_and_unenum_setpred() {
        use crate::intern::{LocalId, ModuleId};
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        #[derive(Debug)]
        struct CountingRangePred {
            tag: usize,
            bound: i64,
            calls: Arc<AtomicUsize>,
            repr: Option<SetPredWireRepr>,
        }

        impl super::SetPredEval for CountingRangePred {
            fn pred_holds(&self, elem: &Value, _span: Span) -> EvalResult<bool> {
                self.calls.fetch_add(1, AtomicOrdering::Relaxed);
                Ok(matches!(elem, Value::Int(n) if *n <= self.bound)
                    || matches!(elem, Value::Seq(items) if matches!(items.first(), Some(Value::Int(n)) if *n <= self.bound)))
            }

            fn identity_tag(&self) -> usize {
                self.tag
            }

            fn to_wire_repr(&self) -> Option<SetPredWireRepr> {
                self.repr.clone()
            }
        }

        let sp = Span::default();
        let intern = InternTable::new();
        let m1 = intern.intern_atom("m1");
        let m2 = intern.intern_atom("m2");
        let s_atoms = Value::make_set(vec![Value::Atom(m1), Value::Atom(m2)], sp).unwrap();
        let big_range = Value::make_int_range(1, 5_000_000);
        let calls = Arc::new(AtomicUsize::new(0));

        // 1. Bug C + Finding 2: S \X {n \in 1..5M : n <= 2} treats Cross/RecordSet as unenumerable in O(1),
        // and short-circuits empty factors before evaluating SetPred.
        let sp_le2 = Value::make_set_pred(
            big_range.clone(),
            Arc::new(CountingRangePred {
                tag: 0x17d1,
                bound: 2,
                calls: Arc::clone(&calls),
                repr: None,
            }),
        );
        let nested_cross = Value::cross(vec![s_atoms.clone(), sp_le2.clone()], sp).unwrap();
        assert!(nested_cross.exceeds_enum_limit(sp).unwrap());

        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let nested_rec = Value::make_record_set(vec![(fa, s_atoms.clone()), (fb, sp_le2.clone())]);
        assert!(nested_rec.exceeds_enum_limit(sp).unwrap());

        let empty_cross = Value::cross(vec![Value::empty_set(), sp_le2.clone()], sp).unwrap();
        assert!(!empty_cross.exceeds_enum_limit(sp).unwrap());
        assert_eq!(empty_cross.exact_cardinality_u128(sp).unwrap(), 0);

        let empty_rec =
            Value::make_record_set(vec![(fa, Value::empty_set()), (fb, sp_le2.clone())]);
        assert!(!empty_rec.exceeds_enum_limit(sp).unwrap());
        assert_eq!(empty_rec.exact_cardinality_u128(sp).unwrap(), 0);
        assert_eq!(calls.load(AtomicOrdering::Relaxed), 0);

        assert_eq!(nested_cross.exact_cardinality_u128(sp).unwrap(), 4);
        assert_eq!(nested_rec.exact_cardinality_u128(sp).unwrap(), 4);
        let calls_after_card = calls.load(AtomicOrdering::Relaxed);
        assert!(calls_after_card > 0);

        // 2. Bug C: lazy_func_as_canonical_for_cmp skips SetPred over composite unenumerable base
        // ((1..5M) \X S) without scanning 10M elements.
        let composite_base = Value::cross(vec![big_range.clone(), s_atoms.clone()], sp).unwrap();
        let composite_sp = Value::make_set_pred(
            composite_base,
            Arc::new(CountingRangePred {
                tag: 0x17d2,
                bound: 2,
                calls: Arc::clone(&calls),
                repr: None,
            }),
        );
        let lf_comp = Value::make_const_lazy_func(composite_sp.clone(), Value::Int(1));
        let before_comp = calls.load(AtomicOrdering::Relaxed);
        assert!(lf_comp.lazy_func_as_canonical_for_cmp().is_none());
        assert!(
            lf_comp
                .canonicalize_finite_lazy_sets(sp)
                .is_ok_and(|v| matches!(v, Value::LazyFunc(_)))
        );
        assert!(
            composite_sp
                .canonicalize_finite_lazy_sets(sp)
                .is_ok_and(|v| matches!(v, Value::LazySet(_)))
        );
        assert!(composite_sp.fingerprint128().is_ok());
        assert_eq!(calls.load(AtomicOrdering::Relaxed), before_comp);

        // 3. Bug B: Value::permute on IntRange(1, 5M) LazyFunc does not materialize 5M elements.
        let lf_5m = Value::make_const_lazy_func(big_range.clone(), Value::Atom(m1));
        let perm = Perm::from_mapping(vec![m2, m1]);
        let permuted = lf_5m.permute(&perm);
        assert!(matches!(permuted, Value::LazyFunc(_)));

        // 4. Bug A / Finding 3: SetPredWireRepr comparison/fp ignores AST Spans, memoize/cached flags,
        // and unreferenced None slots in SetPredWireView::Complete::cur.
        let sp_a = Span {
            module: ModuleId(0),
            start_line: 8,
            start_col: 1,
            end_line: 8,
            end_col: 10,
        };
        let sp_b = Span {
            module: ModuleId(0),
            start_line: 20,
            start_col: 1,
            end_line: 20,
            end_col: 10,
        };
        let repr_init = SetPredWireRepr {
            pattern: crate::hir::BinderPattern::Single(LocalId(0)),
            pred: crate::hir::HirExpr::Int(1),
            view: SetPredWireView::Complete {
                cur: Box::new([Some(Value::Atom(m1)), None]),
                next: None,
                enabled_next: None,
                enabled_cur: Box::new([]),
            },
            in_prime: false,
            captured_locals: vec![(
                LocalId(1),
                SetPredWireBinding::Lazy {
                    expr: crate::hir::HirExpr::StateVar {
                        var: crate::intern::VarId(0),
                        span: sp_a,
                    },
                    captured: Vec::new(),
                    siblings: Vec::new(),
                    in_prime: false,
                    memoize: false,
                    enabled_scope_id: None,
                    cached: None,
                },
            )],
            solver_let_seqs: Vec::new(),
            atom_perm: Vec::new(),
        };
        let repr_next = SetPredWireRepr {
            pattern: crate::hir::BinderPattern::Single(LocalId(0)),
            pred: crate::hir::HirExpr::Int(1),
            view: SetPredWireView::Complete {
                cur: Box::new([Some(Value::Atom(m1)), None]),
                next: None,
                enabled_next: None,
                enabled_cur: Box::new([]),
            },
            in_prime: false,
            captured_locals: vec![(
                LocalId(1),
                SetPredWireBinding::Lazy {
                    expr: crate::hir::HirExpr::StateVar {
                        var: crate::intern::VarId(0),
                        span: sp_b,
                    },
                    captured: Vec::new(),
                    siblings: Vec::new(),
                    in_prime: false,
                    memoize: true,
                    enabled_scope_id: None,
                    cached: Some(Value::Atom(m1)),
                },
            )],
            solver_let_seqs: Vec::new(),
            atom_perm: Vec::new(),
        };
        assert!(set_pred_wire_repr_eq(&repr_init, &repr_next));
        assert_eq!(
            set_pred_wire_repr_cmp(&repr_init, &repr_next),
            Ordering::Equal
        );
        let p_init = Value::make_set_pred(
            big_range.clone(),
            Arc::new(CountingRangePred {
                tag: 0x17d3,
                bound: 2,
                calls: Arc::clone(&calls),
                repr: Some(repr_init),
            }),
        );
        let p_next = Value::make_set_pred(
            big_range,
            Arc::new(CountingRangePred {
                tag: 0x17d4,
                bound: 2,
                calls: Arc::clone(&calls),
                repr: Some(repr_next),
            }),
        );
        assert_eq!(p_init, p_next);
        assert_eq!(
            p_init.fingerprint128().unwrap(),
            p_next.fingerprint128().unwrap()
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17e_wire_repr_alpha_normalizes_bound_and_captured_locals() {
        use crate::intern::{LocalId, ModuleId};

        #[derive(Debug)]
        struct AlphaWirePred {
            tag: usize,
            repr: SetPredWireRepr,
        }
        impl SetPredEval for AlphaWirePred {
            fn pred_holds(&self, _elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(true)
            }
            fn identity_tag(&self) -> usize {
                self.tag
            }
            fn to_wire_repr(&self) -> Option<SetPredWireRepr> {
                Some(self.repr.clone())
            }
        }

        let sp_a = Span {
            module: ModuleId(0),
            start_line: 4,
            start_col: 1,
            end_line: 4,
            end_col: 10,
        };
        let sp_b = Span {
            module: ModuleId(0),
            start_line: 14,
            start_col: 1,
            end_line: 14,
            end_col: 10,
        };
        let big_range = Value::IntRange(1, 5_000_000);

        // SetPredWireRepr: LocalId(0) vs LocalId(3) + captured_locals in reversed order.
        let mk_sp_repr = |k_id: LocalId, c1: LocalId, c2: LocalId, rev: bool, sp: Span| {
            let mut caps = vec![
                (c1, SetPredWireBinding::Val(Value::Int(1))),
                (c2, SetPredWireBinding::Val(Value::Int(2))),
            ];
            if rev {
                caps.reverse();
            }
            SetPredWireRepr {
                pattern: crate::hir::BinderPattern::Single(k_id),
                pred: crate::hir::HirExpr::BinOp {
                    op: crate::hir::BinOp::Eq,
                    lhs: Box::new(crate::hir::HirExpr::LocalVar {
                        local: k_id,
                        span: sp,
                    }),
                    rhs: Box::new(crate::hir::HirExpr::BinOp {
                        op: crate::hir::BinOp::Sub,
                        lhs: Box::new(crate::hir::HirExpr::LocalVar {
                            local: c1,
                            span: sp,
                        }),
                        rhs: Box::new(crate::hir::HirExpr::LocalVar {
                            local: c2,
                            span: sp,
                        }),
                        span: sp,
                    }),
                    span: sp,
                },
                view: SetPredWireView::Complete {
                    cur: Box::new([]),
                    next: None,
                    enabled_next: None,
                    enabled_cur: Box::new([]),
                },
                in_prime: false,
                captured_locals: caps,
                solver_let_seqs: Vec::new(),
                atom_perm: Vec::new(),
            }
        };
        let sp_r1 = mk_sp_repr(LocalId(0), LocalId(1), LocalId(2), false, sp_a);
        let sp_r2 = mk_sp_repr(LocalId(3), LocalId(5), LocalId(7), true, sp_b);
        let mut sp_r_diff = mk_sp_repr(LocalId(3), LocalId(7), LocalId(5), false, sp_b);
        sp_r_diff.captured_locals = vec![
            (LocalId(7), SetPredWireBinding::Val(Value::Int(2))),
            (LocalId(5), SetPredWireBinding::Val(Value::Int(1))),
        ];
        assert!(set_pred_wire_repr_eq(&sp_r1, &sp_r2));
        assert_eq!(set_pred_wire_repr_cmp(&sp_r1, &sp_r2), Ordering::Equal);
        assert!(!set_pred_wire_repr_eq(&sp_r1, &sp_r_diff));

        let v_sp1 = Value::make_set_pred(
            big_range.clone(),
            Arc::new(AlphaWirePred {
                tag: 0x17e1,
                repr: sp_r1,
            }),
        );
        let v_sp2 = Value::make_set_pred(
            big_range.clone(),
            Arc::new(AlphaWirePred {
                tag: 0x17e2,
                repr: sp_r2,
            }),
        );
        assert_eq!(v_sp1, v_sp2);
        assert_eq!(
            v_sp1.fingerprint128().unwrap(),
            v_sp2.fingerprint128().unwrap()
        );

        // LazyFuncEvalWireRepr: LocalId(0) vs LocalId(1) (B_NoDepth / Audit17d_LocalIdBoundBig)
        // plus non-commutative capture subtraction check.
        let mk_lf_repr =
            |k_id: LocalId, c1: LocalId, c2: LocalId, sp: Span| LazyFuncEvalWireRepr::Runtime {
                domain: big_range.clone(),
                self_local: None,
                binders: vec![crate::hir::Binder {
                    pattern: crate::hir::BinderPattern::Single(k_id),
                    set: Box::new(crate::hir::HirExpr::BinOp {
                        op: crate::hir::BinOp::Range,
                        lhs: Box::new(crate::hir::HirExpr::Int(1)),
                        rhs: Box::new(crate::hir::HirExpr::Int(5_000_000)),
                        span: sp,
                    }),
                    span: sp,
                }],
                body: Box::new(crate::hir::HirExpr::BinOp {
                    op: crate::hir::BinOp::Add,
                    lhs: Box::new(crate::hir::HirExpr::LocalVar {
                        local: k_id,
                        span: sp,
                    }),
                    rhs: Box::new(crate::hir::HirExpr::BinOp {
                        op: crate::hir::BinOp::Sub,
                        lhs: Box::new(crate::hir::HirExpr::LocalVar {
                            local: c1,
                            span: sp,
                        }),
                        rhs: Box::new(crate::hir::HirExpr::LocalVar {
                            local: c2,
                            span: sp,
                        }),
                        span: sp,
                    }),
                    span: sp,
                }),
                view: SetPredWireView::Complete {
                    cur: Box::new([]),
                    next: None,
                    enabled_next: None,
                    enabled_cur: Box::new([]),
                },
                in_prime: false,
                captured_locals: vec![
                    (c1, SetPredWireBinding::Val(Value::Int(10))),
                    (c2, SetPredWireBinding::Val(Value::Int(3))),
                ],
                solver_let_seqs: Vec::new(),
                atom_perm: Vec::new(),
            };
        let lf_r1 = mk_lf_repr(LocalId(0), LocalId(2), LocalId(4), sp_a);
        let lf_r2 = mk_lf_repr(LocalId(1), LocalId(8), LocalId(3), sp_b);
        let mut lf_r_diff = mk_lf_repr(LocalId(1), LocalId(3), LocalId(8), sp_b);
        if let LazyFuncEvalWireRepr::Runtime {
            ref mut captured_locals,
            ..
        } = lf_r_diff
        {
            *captured_locals = vec![
                (LocalId(3), SetPredWireBinding::Val(Value::Int(3))),
                (LocalId(8), SetPredWireBinding::Val(Value::Int(10))),
            ];
        }
        assert!(lazy_func_eval_wire_eq(&lf_r1, &lf_r2));
        assert_eq!(lazy_func_eval_wire_cmp(&lf_r1, &lf_r2), Ordering::Equal);
        assert!(!lazy_func_eval_wire_eq(&lf_r1, &lf_r_diff));

        let mut fp1 = Sip128::new();
        let mut fp2 = Sip128::new();
        let mut fp_diff = Sip128::new();
        feed_lazy_func_eval_wire_fp(&lf_r1, &mut fp1).unwrap();
        feed_lazy_func_eval_wire_fp(&lf_r2, &mut fp2).unwrap();
        feed_lazy_func_eval_wire_fp(&lf_r_diff, &mut fp_diff).unwrap();
        let h1 = fp1.finish();
        assert_eq!(h1, fp2.finish());
        assert_ne!(h1, fp_diff.finish());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17f_lazy_func_override_runtime_const_normalization_parity() {
        use crate::hir::{BinOp, Binder, BinderPattern, HirExpr};
        use crate::intern::{LocalId, ModuleId};
        use std::hash::{Hash, Hasher};

        #[derive(Debug)]
        struct WireLazyEval {
            tag: usize,
            dom: Value,
            repr: LazyFuncEvalWireRepr,
        }
        impl LazyFuncEval for WireLazyEval {
            fn domain(&self) -> &Value {
                &self.dom
            }
            fn eval_at(&self, key: &Value, _span: Span) -> EvalResult<Value> {
                Ok(key.clone())
            }
            fn identity_tag(&self) -> usize {
                self.tag
            }
            fn to_wire_repr(&self) -> Option<LazyFuncEvalWireRepr> {
                Some(self.repr.clone())
            }
            fn is_pure_deterministic(&self) -> bool {
                true
            }
        }

        let sp = Span {
            module: ModuleId(0),
            start_line: 10,
            start_col: 1,
            end_line: 10,
            end_col: 20,
        };
        let dom = Value::IntRange(1, 5_000_000);
        let k0 = LocalId(0);
        let k1 = LocalId(3);
        let dom_expr = HirExpr::BinOp {
            op: BinOp::Range,
            lhs: Box::new(HirExpr::Int(1)),
            rhs: Box::new(HirExpr::Int(5_000_000)),
            span: sp,
        };

        // 1. Runtime `[k \in 1..5000000 |-> k]` with override `(1, 99)` matches Runtime `IF k = 1 THEN 99 ELSE k`.
        let lf_base_ov = Value::LazyFunc(Arc::new(LazyFunc::with_overrides(
            Arc::new(WireLazyEval {
                tag: 0x17f1,
                dom: dom.clone(),
                repr: LazyFuncEvalWireRepr::Runtime {
                    domain: dom.clone(),
                    self_local: None,
                    binders: vec![Binder {
                        pattern: BinderPattern::Single(k0),
                        set: Box::new(dom_expr.clone()),
                        span: sp,
                    }],
                    body: Box::new(HirExpr::LocalVar {
                        local: k0,
                        span: sp,
                    }),
                    view: SetPredWireView::Complete {
                        cur: Box::new([]),
                        next: None,
                        enabled_next: None,
                        enabled_cur: Box::new([]),
                    },
                    in_prime: false,
                    captured_locals: Vec::new(),
                    solver_let_seqs: Vec::new(),
                    atom_perm: Vec::new(),
                },
            }),
            vec![(Value::Int(1), Value::Int(99))],
        )));
        let lf_if_branch = Value::LazyFunc(Arc::new(LazyFunc::with_overrides(
            Arc::new(WireLazyEval {
                tag: 0x17f2,
                dom: dom.clone(),
                repr: LazyFuncEvalWireRepr::Runtime {
                    domain: dom.clone(),
                    self_local: None,
                    binders: vec![Binder {
                        pattern: BinderPattern::Single(k1),
                        set: Box::new(dom_expr.clone()),
                        span: sp,
                    }],
                    body: Box::new(HirExpr::If {
                        cond: Box::new(HirExpr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(HirExpr::LocalVar {
                                local: k1,
                                span: sp,
                            }),
                            rhs: Box::new(HirExpr::Int(1)),
                            span: sp,
                        }),
                        then_br: Box::new(HirExpr::Int(99)),
                        else_br: Box::new(HirExpr::LocalVar {
                            local: k1,
                            span: sp,
                        }),
                        span: sp,
                    }),
                    view: SetPredWireView::Complete {
                        cur: Box::new([]),
                        next: None,
                        enabled_next: None,
                        enabled_cur: Box::new([]),
                    },
                    in_prime: false,
                    captured_locals: Vec::new(),
                    solver_let_seqs: Vec::new(),
                    atom_perm: Vec::new(),
                },
            }),
            Vec::new(),
        )));

        assert_eq!(lf_base_ov, lf_if_branch);
        assert_eq!(lf_base_ov.cmp(&lf_if_branch), Ordering::Equal);
        assert_eq!(
            lf_base_ov.fingerprint128().unwrap(),
            lf_if_branch.fingerprint128().unwrap()
        );
        let mut h_a = std::collections::hash_map::DefaultHasher::new();
        let mut h_b = std::collections::hash_map::DefaultHasher::new();
        lf_base_ov.hash(&mut h_a);
        lf_if_branch.hash(&mut h_b);
        assert_eq!(h_a.finish(), h_b.finish());

        // 2. Redundant override on constant Runtime promotes to matching Const wire.
        let lf_const_ov = Value::LazyFunc(Arc::new(LazyFunc::with_overrides(
            Arc::new(WireLazyEval {
                tag: 0x17f3,
                dom: dom.clone(),
                repr: LazyFuncEvalWireRepr::Runtime {
                    domain: dom.clone(),
                    self_local: None,
                    binders: vec![Binder {
                        pattern: BinderPattern::Single(k0),
                        set: Box::new(dom_expr),
                        span: sp,
                    }],
                    body: Box::new(HirExpr::Int(7)),
                    view: SetPredWireView::Complete {
                        cur: Box::new([]),
                        next: None,
                        enabled_next: None,
                        enabled_cur: Box::new([]),
                    },
                    in_prime: false,
                    captured_locals: Vec::new(),
                    solver_let_seqs: Vec::new(),
                    atom_perm: Vec::new(),
                },
            }),
            vec![(Value::Int(1), Value::Int(7))],
        )));
        let lf_static_const =
            Value::make_lazy_func_from_static_wire(dom, Value::Int(7), Vec::new());
        assert_eq!(lf_const_ov, lf_static_const);
        assert_eq!(
            lf_const_ov.fingerprint128().unwrap(),
            lf_static_const.fingerprint128().unwrap()
        );
    }

    #[test]
    fn f6_iter19c_compound_equality_defers_unenum_lazy() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        #[derive(Debug)]
        struct CountingSetPred(usize, Arc<AtomicUsize>);
        impl SetPredEval for CountingSetPred {
            fn pred_holds(&self, _elem: &Value, _span: Span) -> EvalResult<bool> {
                self.1.fetch_add(1, AtomicOrdering::Relaxed);
                Ok(true)
            }
            fn identity_tag(&self) -> usize {
                self.0
            }
        }

        let sp = Span::default();
        let calls = Arc::new(AtomicUsize::new(0));
        let base = Value::IntRange(1, 5_000_000);
        let sp1 = Value::LazySet(Arc::new(LazySet::SetPred {
            base: base.clone(),
            pred: Arc::new(CountingSetPred(0x19c1, Arc::clone(&calls))),
        }));
        let sp2 = Value::LazySet(Arc::new(LazySet::SetPred {
            base,
            pred: Arc::new(CountingSetPred(0x19c2, Arc::clone(&calls))),
        }));

        // Tuple: unenumerable SetPred precedes differing scalar -> Ok(false) without enumerating 5M.
        let t1 = Value::Seq(Arc::from([sp1.clone(), Value::Int(0)]));
        let t2 = Value::Seq(Arc::from([sp2.clone(), Value::Int(1)]));
        assert!(!t1.tla_expr_eq(&t2, sp).unwrap());
        assert!(!t1.tla_eq(&t2, sp).unwrap());
        assert_eq!(calls.load(AtomicOrdering::Relaxed), 0);

        // Record: field "a" (SetPred) alphabetically precedes "z" (scalar) -> Ok(false) without enumerating 5M.
        let fa = StrId(1);
        let fz = StrId(2);
        let r1 = Value::Record(Arc::from([(fa, sp1.clone()), (fz, Value::Int(0))]));
        let r2 = Value::Record(Arc::from([(fa, sp2.clone()), (fz, Value::Int(1))]));
        assert!(!r1.tla_expr_eq(&r2, sp).unwrap());
        assert!(!r1.tla_eq(&r2, sp).unwrap());
        assert_eq!(calls.load(AtomicOrdering::Relaxed), 0);

        // Nested tuple: inner <<SetPred, 0>> vs <<SetPred2, 0>> deferred while outer 1 /= 2 -> Ok(false).
        let nt1 = Value::Seq(Arc::from([t1, Value::Int(1)]));
        let nt2 = Value::Seq(Arc::from([
            Value::Seq(Arc::from([sp2.clone(), Value::Int(0)])),
            Value::Int(2),
        ]));
        assert!(!nt1.tla_expr_eq(&nt2, sp).unwrap());
        assert!(!nt1.tla_eq(&nt2, sp).unwrap());
        assert_eq!(calls.load(AtomicOrdering::Relaxed), 0);

        // TypeError/InfiniteSet preservation: <<{1}, 1>> = <<1, 2>> still raises TypeError,
        // and <<SetPred, 1>> = <<1, 2>> still raises InfiniteSet/TypeError.
        let bad_t1 = Value::Seq(Arc::from([
            Value::make_set(vec![Value::Int(1)], sp).unwrap(),
            Value::Int(1),
        ]));
        let bad_t2 = Value::Seq(Arc::from([Value::Int(1), Value::Int(2)]));
        assert!(matches!(
            bad_t1.tla_expr_eq(&bad_t2, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::TypeError { .. })
        ));
        let bad_lazy_t1 = Value::Seq(Arc::from([sp1, Value::Int(1)]));
        assert!(bad_lazy_t1.tla_expr_eq(&bad_t2, sp).is_err());
    }

    #[test]
    fn f6_iter19d_compound_defer_preserves_type_and_enum_errors() {
        #[derive(Debug)]
        struct NoopPred(usize);
        impl SetPredEval for NoopPred {
            fn pred_holds(&self, _elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(true)
            }
            fn identity_tag(&self) -> usize {
                self.0
            }
        }

        #[derive(Debug)]
        struct ConstLazyFuncEval(usize, Value, Value);
        impl LazyFuncEval for ConstLazyFuncEval {
            fn domain(&self) -> &Value {
                &self.1
            }
            fn eval_at(&self, _key: &Value, _span: Span) -> EvalResult<Value> {
                Ok(self.2.clone())
            }
            fn identity_tag(&self) -> usize {
                self.0
            }
            fn try_eval_constant(
                &self,
                _sample_key: &Value,
                _span: Span,
            ) -> Option<EvalResult<Value>> {
                Some(Ok(self.2.clone()))
            }
        }

        let sp = Span::default();
        let dom5m = Value::IntRange(1, 5_000_000);
        let sp1 = Value::LazySet(Arc::new(LazySet::SetPred {
            base: dom5m.clone(),
            pred: Arc::new(NoopPred(0x19d0)),
        }));

        // Finding 2 (T5): <<{{SetPred}}, 1>> = <<{1}, 2>> preserves TypeError / InfiniteSet.
        let nested_set_t1 = Value::Seq(Arc::from([
            Value::make_set(vec![sp1.clone()], sp).unwrap(),
            Value::Int(1),
        ]));
        let flat_set_t2 = Value::Seq(Arc::from([
            Value::make_set(vec![Value::Int(1)], sp).unwrap(),
            Value::Int(2),
        ]));
        assert!(nested_set_t1.tla_expr_eq(&flat_set_t2, sp).is_err());
        assert!(!nested_set_t1.tla_eq(&flat_set_t2, sp).unwrap());

        // Finding 2 (T7): <<SetPred, 1>> = <<{}, 2>> preserves ExceedsEnumLimit / InfiniteSet.
        let lazy_t1 = Value::Seq(Arc::from([sp1.clone(), Value::Int(1)]));
        let empty_set_t2 = Value::Seq(Arc::from([Value::empty_set(), Value::Int(2)]));
        assert!(lazy_t1.tla_expr_eq(&empty_set_t2, sp).is_err());
        assert!(lazy_t1.tla_eq(&empty_set_t2, sp).is_err());

        // Finding 2 (A6_StateVar_Negated): <<[k \in 1..5M |-> "abc"], 1>> = <<[k \in 1..5M |-> 1], 2>>
        let lf_str = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFuncEval(
            0x19d1,
            dom5m.clone(),
            Value::Str(StrId(1)),
        )))));
        let lf_int = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFuncEval(
            0x19d2,
            dom5m,
            Value::Int(1),
        )))));
        let a6_t1 = Value::Seq(Arc::from([lf_str, Value::Int(1)]));
        let a6_t2 = Value::Seq(Arc::from([lf_int, Value::Int(2)]));
        assert!(matches!(
            a6_t1.tla_expr_eq(&a6_t2, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::TypeError { .. })
        ));
        assert!(!a6_t1.tla_eq(&a6_t2, sp).unwrap());

        // Finding 2 (A4Func01): <<[k \in {0,1} |-> SetPred], 1>> = <<[k \in {0,1} |-> "abc"], 2>>
        let func_setpred = Value::Func(Arc::from([
            (Value::Int(0), sp1.clone()),
            (Value::Int(1), sp1),
        ]));
        let func_str = Value::Func(Arc::from([
            (Value::Int(0), Value::Str(StrId(1))),
            (Value::Int(1), Value::Str(StrId(1))),
        ]));
        let a4_t1 = Value::Seq(Arc::from([func_setpred, Value::Int(1)]));
        let a4_t2 = Value::Seq(Arc::from([func_str, Value::Int(2)]));
        assert!(matches!(
            a4_t1.tla_expr_eq(&a4_t2, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::TypeError { .. })
        ));
        assert!(!a4_t1.tla_eq(&a4_t2, sp).unwrap());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter19e_atom_setpred_and_func_pair_order_parity() {
        #[derive(Debug)]
        struct ConstPred(usize, bool);
        impl SetPredEval for ConstPred {
            fn pred_holds(&self, _elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(self.1)
            }
            fn identity_tag(&self) -> usize {
                self.0
            }
        }

        #[derive(Debug)]
        struct IdLazyFuncEval(usize, Value);
        impl LazyFuncEval for IdLazyFuncEval {
            fn domain(&self) -> &Value {
                &self.1
            }
            fn eval_at(&self, key: &Value, _span: Span) -> EvalResult<Value> {
                Ok(key.clone())
            }
            fn identity_tag(&self) -> usize {
                self.0
            }
        }

        let intern = InternTable::new();
        let _guard = crate::intern::InternTableGuard::push(&intern);
        let m1 = Value::Atom(intern.intern_atom("m1"));
        let m2 = Value::Atom(intern.intern_atom("m2"));
        let m3 = Value::Atom(intern.intern_atom("m3"));
        let sa = Value::Str(intern.intern_str("a"));
        let sb = Value::Str(intern.intern_str("b"));
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let fc = intern.intern_str("c");
        let sp = Span::default();

        let dom5m = Value::IntRange(1, 5_000_000);
        let sp_pos = Value::LazySet(Arc::new(LazySet::SetPred {
            base: dom5m.clone(),
            pred: Arc::new(ConstPred(0x19e1, true)),
        }));
        let sp_empty = Value::LazySet(Arc::new(LazySet::SetPred {
            base: dom5m.clone(),
            pred: Arc::new(ConstPred(0x19e2, false)),
        }));
        let sp_small = Value::LazySet(Arc::new(LazySet::SetPred {
            base: Value::IntRange(1, 5),
            pred: Arc::new(ConstPred(0x19e3, true)),
        }));

        // Finding 1: SetPred vs Atom raises InfiniteSet directly and inside tuples (D1..D3, N7, N7b).
        assert!(matches!(
            sp_pos.tla_expr_eq(&m1, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        assert!(matches!(
            m1.tla_expr_eq(&sp_pos, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        assert!(matches!(
            sp_pos.tla_eq(&m1, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let n7_lhs = Value::Seq(Arc::from([sp_pos.clone(), Value::Int(1)]));
        let n7_rhs = Value::Seq(Arc::from([m1.clone(), Value::Int(2)]));
        assert!(matches!(
            n7_lhs.tla_expr_eq(&n7_rhs, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        assert!(matches!(
            n7_rhs.tla_expr_eq(&n7_lhs, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // Empty/small SetPred and LazyFunc vs Atom still return Ok(false) (N7c).
        assert!(!sp_empty.tla_expr_eq(&m1, sp).unwrap());
        assert!(!sp_small.tla_expr_eq(&m1, sp).unwrap());
        let lf_5m = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(IdLazyFuncEval(
            0x19e4, dom5m,
        )))));
        assert!(!lf_5m.tla_expr_eq(&m1, sp).unwrap());
        let n7c_lhs = Value::Seq(Arc::from([lf_5m, Value::Int(1)]));
        assert!(!n7c_lhs.tla_expr_eq(&n7_rhs, sp).unwrap());

        // Finding 2: AtomFunc / Func pair-by-pair (key, val) comparison & SetPred codomains.
        // D4 / A8: [m1 -> "a", m2 -> "a"] = [m1 -> 1, m3 -> 1] -> TypeError
        let d4_a =
            Value::make_func(vec![(m1.clone(), sa.clone()), (m2.clone(), sa.clone())], sp).unwrap();
        let d4_b = Value::make_func(
            vec![(m1.clone(), Value::Int(1)), (m3.clone(), Value::Int(1))],
            sp,
        )
        .unwrap();
        assert!(matches!(
            d4_a.tla_expr_eq(&d4_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::TypeError { .. })
        ));
        let a8_a = Value::Seq(Arc::from([d4_a.clone(), Value::Int(1)]));
        let a8_b = Value::Seq(Arc::from([d4_b, Value::Int(2)]));
        assert!(matches!(
            a8_a.tla_expr_eq(&a8_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::TypeError { .. })
        ));

        // D5: [m1 -> "a", m2 -> "a"] = [m1 -> "b", m3 -> "b"] -> Ok(false)
        let d5_b = Value::make_func(vec![(m1.clone(), sb.clone()), (m3.clone(), sb)], sp).unwrap();
        assert!(!d4_a.tla_expr_eq(&d5_b, sp).unwrap());

        // D6: [1 -> "a", 2 -> "a"] = [1 -> 1, 3 -> 1] -> TypeError
        let d6_a = Value::make_func(
            vec![(Value::Int(1), sa.clone()), (Value::Int(2), sa.clone())],
            sp,
        )
        .unwrap();
        let d6_b = Value::make_func(
            vec![
                (Value::Int(1), Value::Int(1)),
                (Value::Int(3), Value::Int(1)),
            ],
            sp,
        )
        .unwrap();
        assert!(matches!(
            d6_a.tla_expr_eq(&d6_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::TypeError { .. })
        ));

        // D7 & F3 & F1: mismatched earlier key returns Ok(false) without TypeError.
        let d7_a = Value::make_func(vec![(Value::Int(1), sa.clone())], sp).unwrap();
        let d7_b = Value::make_func(vec![(Value::Int(2), Value::Int(1))], sp).unwrap();
        assert!(!d7_a.tla_expr_eq(&d7_b, sp).unwrap());

        let f3_a = Value::make_func(
            vec![(Value::Int(2), sa.clone()), (Value::Int(3), sa.clone())],
            sp,
        )
        .unwrap();
        assert!(!f3_a.tla_expr_eq(&d6_b, sp).unwrap());

        let f1_a = Value::make_func(vec![(m1.clone(), sa.clone())], sp).unwrap();
        let f1_b = Value::make_func(vec![(Value::Int(1), Value::Int(1))], sp).unwrap();
        assert!(!f1_a.tla_expr_eq(&f1_b, sp).unwrap());

        // F2 & N7e: unenumerable SetPred codomain raises InfiniteSet even on domain mismatch.
        let f2_a = Value::make_func(vec![(Value::Int(1), sp_pos.clone())], sp).unwrap();
        assert!(matches!(
            f2_a.tla_expr_eq(&d7_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let n7e_func_lhs = Value::make_func(vec![(m1.clone(), sp_pos.clone())], sp).unwrap();
        let n7e_func_rhs = Value::make_func(vec![(Value::Int(1), sa.clone())], sp).unwrap();
        let n7e_a = Value::Seq(Arc::from([n7e_func_lhs, Value::Int(1)]));
        let n7e_b = Value::Seq(Arc::from([n7e_func_rhs, Value::Int(2)]));
        assert!(matches!(
            n7e_a.tla_expr_eq(&n7e_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // Mixed Atom + Int keys sort Atom before Int matching TLC.
        let mix_a = Value::make_func(
            vec![(m1.clone(), sa.clone()), (Value::Int(1), sa.clone())],
            sp,
        )
        .unwrap();
        let mix_b = Value::make_func(
            vec![(m1.clone(), Value::Int(1)), (Value::Int(2), Value::Int(1))],
            sp,
        )
        .unwrap();
        assert!(matches!(
            mix_a.tla_expr_eq(&mix_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::TypeError { .. })
        ));
        let mix_c = Value::make_func(
            vec![(Value::Int(1), Value::Int(1)), (m2, Value::Int(1))],
            sp,
        )
        .unwrap();
        assert!(!mix_a.tla_expr_eq(&mix_c, sp).unwrap());

        // Record shared first field with incompatible values raises TypeError.
        let rec_a = Value::Record(Arc::from([(fa, Value::Str(fa)), (fb, Value::Int(1))]));
        let rec_b = Value::Record(Arc::from([(fa, Value::Int(1)), (fc, Value::Int(1))]));
        assert!(matches!(
            rec_a.tla_expr_eq(&rec_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::TypeError { .. })
        ));

        // T8: << <<SetPred, 1>>, 1 >> = << "a", 2 >> raises InfiniteSet (Seq vs Str len mismatch).
        let t8_inner = Value::Seq(Arc::from([sp_pos, Value::Int(1)]));
        let t8_lhs = Value::Seq(Arc::from([t8_inner, Value::Int(1)]));
        let t8_rhs = Value::Seq(Arc::from([sa, Value::Int(2)]));
        assert!(matches!(
            t8_lhs.tla_expr_eq(&t8_rhs, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // func_entries_tla_eq checks pair-by-pair (key, val) on Func entries.
        let pair_func_a = Value::Func(Arc::from([
            (m1, Value::Int(1)),
            (Value::Int(1), Value::Int(2)),
        ]));
        let pair_func_b = Value::Func(Arc::from([
            (m3, Value::Int(1)),
            (Value::Int(1), Value::Int(2)),
        ]));
        assert!(!pair_func_a.tla_eq(&pair_func_b, sp).unwrap());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter19f_val_mismatch_before_setpred_and_controls() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        #[derive(Debug)]
        struct ConstPred(usize, bool);
        impl SetPredEval for ConstPred {
            fn pred_holds(&self, _elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(self.1)
            }
            fn identity_tag(&self) -> usize {
                self.0
            }
        }

        #[derive(Debug)]
        struct CountingPred(usize, Arc<AtomicUsize>);
        impl SetPredEval for CountingPred {
            fn pred_holds(&self, _elem: &Value, _span: Span) -> EvalResult<bool> {
                self.1.fetch_add(1, AtomicOrdering::Relaxed);
                Ok(true)
            }
            fn identity_tag(&self) -> usize {
                self.0
            }
        }

        #[derive(Debug)]
        struct ConstLazyFuncEval(usize, Value, Value);
        impl LazyFuncEval for ConstLazyFuncEval {
            fn domain(&self) -> &Value {
                &self.1
            }
            fn eval_at(&self, _key: &Value, _span: Span) -> EvalResult<Value> {
                Ok(self.2.clone())
            }
            fn identity_tag(&self) -> usize {
                self.0
            }
            fn try_eval_constant(
                &self,
                _sample_key: &Value,
                _span: Span,
            ) -> Option<EvalResult<Value>> {
                Some(Ok(self.2.clone()))
            }
        }

        let intern = InternTable::new();
        let _guard = crate::intern::InternTableGuard::push(&intern);
        let m1 = Value::Atom(intern.intern_atom("m1"));
        let m2 = Value::Atom(intern.intern_atom("m2"));
        let sa = Value::Str(intern.intern_str("a"));
        let sb = Value::Str(intern.intern_str("b"));
        let sx = Value::Str(intern.intern_str("x"));
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let fc = intern.intern_str("c");
        let sp = Span::default();

        let dom5m = Value::IntRange(1, 5_000_000);
        let sp_pos = Value::LazySet(Arc::new(LazySet::SetPred {
            base: dom5m.clone(),
            pred: Arc::new(ConstPred(0x19f1, true)),
        }));
        let sp_empty = Value::LazySet(Arc::new(LazySet::SetPred {
            base: dom5m.clone(),
            pred: Arc::new(ConstPred(0x19f2, false)),
        }));
        let calls = Arc::new(AtomicUsize::new(0));
        let sp_cnt1 = Value::LazySet(Arc::new(LazySet::SetPred {
            base: dom5m.clone(),
            pred: Arc::new(CountingPred(0x19f3, Arc::clone(&calls))),
        }));
        let sp_cnt2 = Value::LazySet(Arc::new(LazySet::SetPred {
            base: dom5m.clone(),
            pred: Arc::new(CountingPred(0x19f4, Arc::clone(&calls))),
        }));

        // P4 & N6_Func_SP2_SameType1: Func value mismatch before SetPred.
        let p4_a = Value::make_func(
            vec![
                (Value::Int(1), Value::Int(1)),
                (Value::Int(2), sp_pos.clone()),
            ],
            sp,
        )
        .unwrap();
        let p4_b = Value::make_func(
            vec![(Value::Int(1), Value::Int(2)), (Value::Int(2), sa.clone())],
            sp,
        )
        .unwrap();
        assert!(matches!(
            p4_a.tla_expr_eq(&p4_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let n6_func_a = Value::make_func(
            vec![
                (Value::Int(1), Value::Int(99)),
                (Value::Int(2), sp_pos.clone()),
            ],
            sp,
        )
        .unwrap();
        let n6_func_b = Value::make_func(
            vec![
                (Value::Int(1), Value::Int(1)),
                (Value::Int(2), Value::Int(2)),
            ],
            sp,
        )
        .unwrap();
        assert!(matches!(
            n6_func_a.tla_expr_eq(&n6_func_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // P5 & N6_AtomFunc_SP2_SameType1: AtomFunc value mismatch before SetPred.
        let p5_a = Value::make_func(
            vec![(m1.clone(), Value::Int(1)), (m2.clone(), sp_pos.clone())],
            sp,
        )
        .unwrap();
        let p5_b = Value::make_func(
            vec![(m1.clone(), Value::Int(2)), (m2.clone(), sa.clone())],
            sp,
        )
        .unwrap();
        assert!(matches!(
            p5_a.tla_expr_eq(&p5_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let n6_af_a = Value::make_func(
            vec![(m1.clone(), Value::Int(99)), (m2.clone(), sp_pos.clone())],
            sp,
        )
        .unwrap();
        let n6_af_b = Value::make_func(
            vec![(m1.clone(), Value::Int(1)), (m2.clone(), Value::Int(1))],
            sp,
        )
        .unwrap();
        assert!(matches!(
            n6_af_a.tla_expr_eq(&n6_af_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // P6 & N6_Rec_SP2_SameType1: Record value mismatch before SetPred.
        let p6_a = Value::Record(Arc::from([(fa, Value::Int(1)), (fb, sp_pos.clone())]));
        let p6_b = Value::Record(Arc::from([(fa, Value::Int(2)), (fb, sa.clone())]));
        assert!(matches!(
            p6_a.tla_expr_eq(&p6_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let n6_rec_b = Value::Record(Arc::from([(fa, Value::Int(99)), (fb, Value::Int(2))]));
        assert!(matches!(
            p6_a.tla_expr_eq(&n6_rec_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // P7: Seq value mismatch before SetPred.
        let p7_a = Value::Seq(Arc::from([Value::Int(1), sp_pos.clone()]));
        let p7_b = Value::Seq(Arc::from([Value::Int(2), sa.clone()]));
        assert!(matches!(
            p7_a.tla_expr_eq(&p7_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // P10 & K3: Differing-shape Record value mismatch before differing key SetPred.
        let p10_b = Value::Record(Arc::from([(fa, Value::Int(2)), (fc, sx)]));
        assert!(matches!(
            p6_a.tla_expr_eq(&p10_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let k3_b = Value::Record(Arc::from([(fa, Value::Int(2)), (fc, sp_cnt2.clone())]));
        assert!(matches!(
            p6_a.tla_expr_eq(&k3_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // P22: LazyFunc with Seq keys value mismatch before SetPred.
        let k1 = Value::Seq(Arc::from([Value::Int(1)]));
        let k2 = Value::Seq(Arc::from([Value::Int(2)]));
        let dom_seq = Value::Set(Arc::from([k1.clone(), k2.clone()]));
        let p22_a = Value::make_lambda_func(
            dom_seq.clone(),
            vec![(k1.clone(), Value::Int(1)), (k2.clone(), sp_pos.clone())],
            sp,
        )
        .unwrap();
        let p22_b =
            Value::make_lambda_func(dom_seq, vec![(k1, Value::Int(2)), (k2, sa.clone())], sp)
                .unwrap();
        assert!(matches!(
            p22_a.tla_expr_eq(&p22_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // P23: Tuple nested Func value mismatch before SetPred.
        let p23_a = Value::Seq(Arc::from([p4_a.clone(), Value::Int(1)]));
        let p23_b = Value::Seq(Arc::from([p4_b.clone(), Value::Int(2)]));
        assert!(matches!(
            p23_a.tla_expr_eq(&p23_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // N6_Seq_Vs_1BasedFunc_SP_Second (both orders).
        let seq_99_sp = Value::Seq(Arc::from([Value::Int(99), sp_pos.clone()]));
        let fn_1_2 = Value::Func(Arc::from([
            (Value::Int(1), Value::Int(1)),
            (Value::Int(2), Value::Int(2)),
        ]));
        assert!(matches!(
            seq_99_sp.tla_expr_eq(&fn_1_2, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        assert!(matches!(
            fn_1_2.tla_expr_eq(&seq_99_sp, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // K2: Func differing-key compatible SetPred after value mismatch.
        let k2_b = Value::Func(Arc::from([
            (Value::Int(1), Value::Int(2)),
            (Value::Int(3), sp_cnt2.clone()),
        ]));
        assert!(matches!(
            p4_a.tla_expr_eq(&k2_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // S4 & S5 & InShortCircuit_Match: Set of tuples with SetPred after mismatch.
        let s4_a = Value::Set(Arc::from([
            Value::Seq(Arc::from([Value::Int(1), Value::Int(1)])),
            Value::Seq(Arc::from([Value::Int(2), sp_pos.clone()])),
        ]));
        let s4_b = Value::Set(Arc::from([
            Value::Seq(Arc::from([Value::Int(3), sa.clone()])),
            Value::Seq(Arc::from([Value::Int(4), sb])),
        ]));
        assert!(matches!(
            s4_a.tla_expr_eq(&s4_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let s5_b = Value::Set(Arc::from([Value::Seq(Arc::from([
            Value::Int(3),
            sa.clone(),
        ]))]));
        assert!(matches!(
            s4_a.tla_expr_eq(&s5_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let needle = Value::Seq(Arc::from([Value::Int(1), Value::Int(1)]));
        assert!(matches!(
            s4_a.contains_expr(&needle, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // Cross & RecordSet SetPred after factor mismatch.
        let cross_a = Value::LazySet(Arc::new(LazySet::Cross(Arc::from([
            Value::IntRange(1, 2),
            sp_pos.clone(),
        ]))));
        let cross_b = Value::LazySet(Arc::new(LazySet::Cross(Arc::from([
            Value::IntRange(3, 4),
            Value::Set(Arc::from([sa.clone()])),
        ]))));
        assert!(matches!(
            cross_a.tla_expr_eq(&cross_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let rset_a = Value::LazySet(Arc::new(LazySet::RecordSet(Arc::from([
            (fa, Value::IntRange(1, 2)),
            (fb, sp_pos.clone()),
        ]))));
        let rset_b = Value::LazySet(Arc::new(LazySet::RecordSet(Arc::from([
            (fa, Value::IntRange(3, 4)),
            (fb, Value::Set(Arc::from([sa.clone()]))),
        ]))));
        assert!(matches!(
            rset_a.tla_expr_eq(&rset_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // Unenumerable LazyFunc with overrides mismatch before SetPred override.
        let mut lf_a = LazyFunc::new(Arc::new(ConstLazyFuncEval(
            0x19f5,
            dom5m.clone(),
            Value::Int(1),
        )));
        lf_a.overrides = Arc::new(vec![
            (Value::Int(1), Value::Int(1)),
            (Value::Int(2), sp_pos),
        ]);
        let mut lf_b = LazyFunc::new(Arc::new(ConstLazyFuncEval(0x19f6, dom5m, Value::Int(1))));
        lf_b.overrides = Arc::new(vec![
            (Value::Int(1), Value::Int(2)),
            (Value::Int(2), sa.clone()),
        ]);
        assert!(matches!(
            Value::LazyFunc(Arc::new(lf_a)).tla_expr_eq(&Value::LazyFunc(Arc::new(lf_b)), sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // Controls: TypeError after mismatch & Empty SetPred after mismatch return Ok(false).
        let ctrl_type_a = Value::make_func(
            vec![(Value::Int(1), Value::Int(1)), (Value::Int(2), sa.clone())],
            sp,
        )
        .unwrap();
        let ctrl_type_b = Value::make_func(
            vec![
                (Value::Int(1), Value::Int(2)),
                (Value::Int(2), Value::Int(1)),
            ],
            sp,
        )
        .unwrap();
        assert!(!ctrl_type_a.tla_expr_eq(&ctrl_type_b, sp).unwrap());

        let ctrl_empty_a = Value::make_func(
            vec![(Value::Int(1), Value::Int(1)), (Value::Int(2), sp_empty)],
            sp,
        )
        .unwrap();
        assert!(!ctrl_empty_a.tla_expr_eq(&p4_b, sp).unwrap());

        // Controls: compatible (SetPred, SetPred) after value mismatch stays deferred (0 pred calls).
        let compat_seq_a = Value::Seq(Arc::from([Value::Int(1), sp_cnt1.clone()]));
        let compat_seq_b = Value::Seq(Arc::from([Value::Int(2), sp_cnt2.clone()]));
        assert!(!compat_seq_a.tla_expr_eq(&compat_seq_b, sp).unwrap());
        let compat_rec_a = Value::Record(Arc::from([(fa, Value::Int(1)), (fb, sp_cnt1.clone())]));
        let compat_rec_b = Value::Record(Arc::from([(fa, Value::Int(2)), (fb, sp_cnt2.clone())]));
        assert!(!compat_rec_a.tla_expr_eq(&compat_rec_b, sp).unwrap());
        let compat_af_a = Value::make_func(
            vec![(m1.clone(), Value::Int(1)), (m2.clone(), sp_cnt1.clone())],
            sp,
        )
        .unwrap();
        let compat_af_b =
            Value::make_func(vec![(m1, Value::Int(2)), (m2, sp_cnt2.clone())], sp).unwrap();
        assert!(!compat_af_a.tla_expr_eq(&compat_af_b, sp).unwrap());
        let compat_fn_a = Value::Func(Arc::from([
            (Value::Int(1), Value::Int(1)),
            (Value::Int(3), sp_cnt1),
        ]));
        let compat_fn_b = Value::Func(Arc::from([
            (Value::Int(1), Value::Int(2)),
            (Value::Int(3), sp_cnt2),
        ]));
        assert!(!compat_fn_a.tla_expr_eq(&compat_fn_b, sp).unwrap());
        assert_eq!(calls.load(AtomicOrdering::Relaxed), 0);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter20_bug1_to_4_and_siblings_value_parity() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        #[derive(Debug)]
        struct ConstPred(usize, bool);
        impl SetPredEval for ConstPred {
            fn pred_holds(&self, _elem: &Value, _span: Span) -> EvalResult<bool> {
                Ok(self.1)
            }
            fn identity_tag(&self) -> usize {
                self.0
            }
        }

        #[derive(Debug)]
        struct CountingPred(usize, Arc<AtomicUsize>);
        impl SetPredEval for CountingPred {
            fn pred_holds(&self, _elem: &Value, _span: Span) -> EvalResult<bool> {
                self.1.fetch_add(1, AtomicOrdering::Relaxed);
                Ok(true)
            }
            fn identity_tag(&self) -> usize {
                self.0
            }
        }

        #[derive(Debug)]
        struct FnLazyEval {
            id: usize,
            dom: Value,
            may_sp: bool,
            f: fn(&Value, Span) -> EvalResult<Value>,
        }
        impl LazyFuncEval for FnLazyEval {
            fn domain(&self) -> &Value {
                &self.dom
            }
            fn eval_at(&self, key: &Value, span: Span) -> EvalResult<Value> {
                (self.f)(key, span)
            }
            fn identity_tag(&self) -> usize {
                self.id
            }
            fn may_contain_set_pred(&self, _span: Span) -> bool {
                self.may_sp
            }
            fn check_body_set_preds(&self, span: Span) -> EvalResult<()> {
                if !self.may_sp {
                    return Ok(());
                }
                Value::check_subset_tlc_int_limit(&self.dom, span)?;
                let mut seen = HashSet::new();
                self.dom.for_each_elem(span, |k| {
                    let v = (self.f)(&k, span)?;
                    v.check_set_preds_in_val_dedup(span, &mut seen)?;
                    Ok(true)
                })?;
                Ok(())
            }
        }

        #[derive(Debug)]
        struct ConstFnEval(usize, Value, Value);
        impl LazyFuncEval for ConstFnEval {
            fn domain(&self) -> &Value {
                &self.1
            }
            fn eval_at(&self, _key: &Value, _span: Span) -> EvalResult<Value> {
                Ok(self.2.clone())
            }
            fn identity_tag(&self) -> usize {
                self.0
            }
            fn try_eval_constant(&self, _k: &Value, _span: Span) -> Option<EvalResult<Value>> {
                Some(Ok(self.2.clone()))
            }
            fn may_contain_set_pred(&self, span: Span) -> bool {
                self.1.domain_elems_may_have_set_pred(span) || self.2.has_unenum_set_pred(span)
            }
            fn check_body_set_preds(&self, span: Span) -> EvalResult<()> {
                if self.may_contain_set_pred(span) {
                    self.2.check_set_preds_in_val(span)?;
                }
                Ok(())
            }
        }

        let intern = InternTable::new();
        let _guard = crate::intern::InternTableGuard::push(&intern);
        let sp = Span::default();
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let fc = intern.intern_str("c");
        let sa = Value::Str(fa);
        let m1 = Value::Atom(intern.intern_atom("m1"));
        let dom5m = Value::IntRange(1, 5_000_000);
        let dom5m_plus = Value::IntRange(1, 5_000_001);
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));

        let sp_pos = Value::LazySet(Arc::new(LazySet::SetPred {
            base: dom5m.clone(),
            pred: Arc::new(ConstPred(0x2001, true)),
        }));
        let sp_empty = Value::LazySet(Arc::new(LazySet::SetPred {
            base: dom5m.clone(),
            pred: Arc::new(ConstPred(0x2002, false)),
        }));
        let calls = Arc::new(AtomicUsize::new(0));
        let sp_cnt1 = Value::LazySet(Arc::new(LazySet::SetPred {
            base: dom5m.clone(),
            pred: Arc::new(CountingPred(0x2003, Arc::clone(&calls))),
        }));
        let sp_cnt2 = Value::LazySet(Arc::new(LazySet::SetPred {
            base: dom5m.clone(),
            pred: Arc::new(CountingPred(0x2004, Arc::clone(&calls))),
        }));

        // Bug 1A: non-constant LazyFunc over 1..5M with mismatch before body SetPred.
        let lf_nc_sp = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(FnLazyEval {
            id: 0x2010,
            dom: dom5m.clone(),
            may_sp: true,
            f: |k, _| {
                if *k == Value::Int(1) {
                    Ok(Value::Int(99))
                } else {
                    Ok(Value::LazySet(Arc::new(LazySet::SetPred {
                        base: Value::IntRange(1, 5_000_000),
                        pred: Arc::new(ConstPred(0x2001, true)),
                    })))
                }
            },
        }))));
        let lf_nc_str = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(FnLazyEval {
            id: 0x2011,
            dom: dom5m.clone(),
            may_sp: false,
            f: |k, _| {
                if *k == Value::Int(1) {
                    Ok(Value::Int(88))
                } else {
                    Ok(Value::AtomSet(0))
                }
            },
        }))));
        assert!(matches!(
            lf_nc_sp.tla_expr_eq(&lf_nc_str, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        // Mixed ConstLazyFuncEval vs non-constant LazyFunc with SetPred.
        let lf_const_1 = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstFnEval(
            0x2012,
            dom5m.clone(),
            Value::Int(1),
        )))));
        assert!(matches!(
            lf_const_1.tla_expr_eq(&lf_nc_sp, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        // Empty SetPred in non-constant LazyFunc returns Ok(false) via dedup cache.
        let lf_nc_empty_sp = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(FnLazyEval {
            id: 0x2013,
            dom: dom5m.clone(),
            may_sp: true,
            f: |k, _| {
                if *k == Value::Int(1) {
                    Ok(Value::Int(99))
                } else {
                    Ok(Value::LazySet(Arc::new(LazySet::SetPred {
                        base: Value::IntRange(1, 5_000_000),
                        pred: Arc::new(ConstPred(0x2002, false)),
                    })))
                }
            },
        }))));
        assert!(!lf_nc_empty_sp.tla_expr_eq(&lf_nc_str, sp).unwrap());

        // Bug 1A siblings: domain mismatch, tuple mismatch before LazyFunc(SetPred), Atom vs LazyFunc(SetPred).
        let lf_diff_dom = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(FnLazyEval {
            id: 0x2014,
            dom: dom5m_plus,
            may_sp: false,
            f: |k, _| Ok(k.clone()),
        }))));
        assert!(matches!(
            lf_nc_sp.tla_expr_eq(&lf_diff_dom, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let tup_lf_a = Value::Seq(Arc::from([Value::Int(1), lf_nc_sp.clone()]));
        let tup_lf_b = Value::Seq(Arc::from([Value::Int(2), sa.clone()]));
        assert!(matches!(
            tup_lf_a.tla_expr_eq(&tup_lf_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        assert!(matches!(
            lf_nc_sp.tla_expr_eq(&m1, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        // Control: non-SetPred LazyFunc vs Atom returns Ok(false).
        assert!(!lf_nc_str.tla_expr_eq(&m1, sp).unwrap());

        // Bug 1A SpecTE control: compatible (SetPred, SetPred) override deferred on body mismatch.
        let mut lf_ov_a =
            LazyFunc::new(Arc::new(ConstFnEval(0x2015, dom5m.clone(), Value::Int(1))));
        lf_ov_a.overrides = Arc::new(vec![(Value::Int(2), sp_cnt1.clone())]);
        let mut lf_ov_b =
            LazyFunc::new(Arc::new(ConstFnEval(0x2016, dom5m.clone(), Value::Int(2))));
        lf_ov_b.overrides = Arc::new(vec![(Value::Int(2), sp_cnt2.clone())]);
        assert!(
            !Value::LazyFunc(Arc::new(lf_ov_a))
                .tla_expr_eq(&Value::LazyFunc(Arc::new(lf_ov_b)), sp)
                .unwrap()
        );
        assert_eq!(calls.load(AtomicOrdering::Relaxed), 0);

        // Bug 1B: SUBSET (1..20) equal (unenum streaming), SUBSET (1..25) unequal/EXCEPT, SUBSET (1..31) > 30 error.
        let sub20 = Value::make_subset(Value::IntRange(1, 20));
        let lf_sub20_id1 = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(FnLazyEval {
            id: 0x2017,
            dom: sub20.clone(),
            may_sp: false,
            f: |k, _| Ok(k.clone()),
        }))));
        let lf_sub20_id2 = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(FnLazyEval {
            id: 0x2018,
            dom: sub20,
            may_sp: false,
            f: |k, sp| k.union_expr(&Value::empty_set(), sp),
        }))));
        assert!(lf_sub20_id1.tla_expr_eq(&lf_sub20_id2, sp).unwrap());

        let sub25 = Value::make_subset(Value::IntRange(1, 25));
        let lf_sub25_id = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(FnLazyEval {
            id: 0x2019,
            dom: sub25.clone(),
            may_sp: false,
            f: |k, _| Ok(k.clone()),
        }))));
        let lf_sub25_u1 = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(FnLazyEval {
            id: 0x201a,
            dom: sub25.clone(),
            may_sp: false,
            f: |k, sp| k.union_expr(&Value::make_set(vec![Value::Int(1)], sp)?, sp),
        }))));
        assert!(!lf_sub25_id.tla_expr_eq(&lf_sub25_u1, sp).unwrap());
        let mut lf_sub25_ov1 = LazyFunc::new(Arc::new(FnLazyEval {
            id: 0x201b,
            dom: sub25.clone(),
            may_sp: false,
            f: |k, _| Ok(k.clone()),
        }));
        let one_set = Value::make_set(vec![Value::Int(1)], sp).unwrap();
        let two_set = Value::make_set(vec![Value::Int(2)], sp).unwrap();
        let three_set = Value::make_set(vec![Value::Int(3)], sp).unwrap();
        lf_sub25_ov1.overrides = Arc::new(vec![(one_set.clone(), two_set.clone())]);
        let mut lf_sub25_ov2 = LazyFunc::new(Arc::new(FnLazyEval {
            id: 0x201c,
            dom: sub25.clone(),
            may_sp: false,
            f: |k, _| Ok(k.clone()),
        }));
        lf_sub25_ov2.overrides = Arc::new(vec![(one_set.clone(), three_set)]);
        assert!(
            !Value::LazyFunc(Arc::new(lf_sub25_ov1))
                .tla_expr_eq(&Value::LazyFunc(Arc::new(lf_sub25_ov2)), sp)
                .unwrap()
        );
        let sub31 = Value::make_subset(Value::IntRange(1, 31));
        let lf_sub31_a = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstFnEval(
            0x201d,
            sub31.clone(),
            Value::Int(1),
        )))));
        let lf_sub31_b = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstFnEval(
            0x201e,
            sub31,
            Value::Int(1),
        )))));
        assert!(matches!(
            lf_sub31_a.tla_expr_eq(&lf_sub31_b, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // Bug 2: Cross / RecordSet empty short-circuit & empty canonicalization.
        let tup_sp_set = Value::make_set(
            vec![Value::Seq(Arc::from([Value::Int(1), sp_pos.clone()]))],
            sp,
        )
        .unwrap();
        let tup_empty_sp_set = Value::make_set(
            vec![Value::Seq(Arc::from([Value::Int(1), sp_empty.clone()]))],
            sp,
        )
        .unwrap();
        let cross_empty_sp = Value::LazySet(Arc::new(LazySet::Cross(Arc::from([
            one_set.clone(),
            Value::empty_set(),
            sp_pos.clone(),
        ]))));
        let cross_2_3 = Value::LazySet(Arc::new(LazySet::Cross(Arc::from([
            two_set.clone(),
            Value::make_set(vec![Value::Int(3)], sp).unwrap(),
        ]))));
        assert!(matches!(
            cross_empty_sp.tla_expr_eq(&cross_2_3, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let cross_nested_sp_empty = Value::LazySet(Arc::new(LazySet::Cross(Arc::from([
            tup_sp_set.clone(),
            Value::empty_set(),
        ]))));
        assert!(matches!(
            cross_nested_sp_empty.tla_expr_eq(&Value::empty_set(), sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let rec_empty_sp = Value::LazySet(Arc::new(LazySet::RecordSet(Arc::from([
            (fa, Value::empty_set()),
            (fb, sp_pos.clone()),
        ]))));
        let rec_2 = Value::LazySet(Arc::new(LazySet::RecordSet(Arc::from([
            (fa, one_set.clone()),
            (fc, two_set.clone()),
        ]))));
        assert!(matches!(
            rec_empty_sp.tla_expr_eq(&rec_2, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let rec_nested_sp_empty = Value::LazySet(Arc::new(LazySet::RecordSet(Arc::from([
            (fa, tup_sp_set.clone()),
            (fb, Value::empty_set()),
        ]))));
        assert!(matches!(
            rec_nested_sp_empty.tla_expr_eq(&Value::empty_set(), sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        // Controls: {} \X Nat = {}, {} \X EmptySP = {}, [a : {}, b : EmptySP] = {}.
        let empty_x_nat = Value::LazySet(Arc::new(LazySet::Cross(Arc::from([
            Value::empty_set(),
            nat.clone(),
        ]))));
        assert!(empty_x_nat.tla_expr_eq(&Value::empty_set(), sp).unwrap());
        let empty_x_empty_sp = Value::LazySet(Arc::new(LazySet::Cross(Arc::from([
            Value::empty_set(),
            sp_empty.clone(),
        ]))));
        assert!(
            empty_x_empty_sp
                .tla_expr_eq(&Value::empty_set(), sp)
                .unwrap()
        );
        let rec_empty_sp_ctrl = Value::LazySet(Arc::new(LazySet::RecordSet(Arc::from([
            (fa, Value::empty_set()),
            (fb, sp_empty.clone()),
        ]))));
        assert!(
            rec_empty_sp_ctrl
                .tla_expr_eq(&Value::empty_set(), sp)
                .unwrap()
        );

        // Bug 3: FuncSet equality + LazyFunc domain.
        let fs_1_nat = Value::make_func_set(one_set.clone(), nat.clone());
        let fs_2_sp = Value::make_func_set(two_set.clone(), sp_pos.clone());
        assert!(matches!(
            fs_1_nat.tla_expr_eq(&fs_2_sp, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        assert!(matches!(
            fs_2_sp.tla_expr_eq(&fs_1_nat, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let fs_sp_dom_empty_cod = Value::make_func_set(tup_sp_set.clone(), Value::empty_set());
        let fs_empty_empty = Value::make_func_set(Value::empty_set(), Value::empty_set());
        assert!(matches!(
            fs_sp_dom_empty_cod.tla_expr_eq(&fs_empty_empty, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let fs_sp_sing = Value::make_func_set(sp_pos.clone(), one_set.clone());
        assert!(matches!(
            fs_sp_sing.tla_expr_eq(&Value::empty_set(), sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        // Controls: [{1} -> {}] = [{2} -> {}] -> false; [{1} -> Nat] = [{2} -> {1}] -> false; SpecTE defer.
        let fs_1_empty = Value::make_func_set(one_set.clone(), Value::empty_set());
        let fs_2_empty = Value::make_func_set(two_set.clone(), Value::empty_set());
        assert!(!fs_1_empty.tla_expr_eq(&fs_2_empty, sp).unwrap());
        let fs_2_1 = Value::make_func_set(two_set.clone(), one_set.clone());
        assert!(!fs_1_nat.tla_expr_eq(&fs_2_1, sp).unwrap());
        let fs_1_sp1 = Value::make_func_set(one_set.clone(), sp_cnt1);
        let fs_2_sp2 = Value::make_func_set(two_set.clone(), sp_cnt2);
        assert!(!fs_1_sp1.tla_expr_eq(&fs_2_sp2, sp).unwrap());
        assert_eq!(calls.load(AtomicOrdering::Relaxed), 0);

        // Bug 4: subset_gt24_eq_non_subset_expr.
        assert!(matches!(
            sub25.tla_expr_eq(&tup_sp_set, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        assert!(matches!(
            sub25.tla_expr_eq(&cross_nested_sp_empty, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        let sub_with_sp = Value::make_subset(Value::Set(Arc::from([
            Value::Seq(Arc::from([Value::Int(1), sp_pos.clone()])),
            Value::Int(2),
        ])));
        assert!(matches!(
            sub_with_sp.tla_expr_eq(&one_set, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        // Sibling short-circuits: AtomSet/IntRange/Cross/RecordSet/FuncSet contains_expr, is_subset_of_expr, intersect/diff.
        let tup_with_sp = Value::Seq(Arc::from([Value::Int(1), sp_pos.clone()]));
        assert!(matches!(
            Value::empty_set().contains_expr(&tup_with_sp, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        assert!(matches!(
            Value::make_set(vec![m1], sp)
                .unwrap()
                .contains_expr(&sp_pos, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        assert!(matches!(
            cross_empty_sp.contains_expr(&Value::Seq(Arc::from([Value::Int(1), Value::Int(2)])), sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        assert!(matches!(
            rec_empty_sp.contains_expr(
                &Value::Record(Arc::from([(fa, Value::Int(1)), (fb, Value::Int(2))])),
                sp
            ),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        assert!(matches!(
            Value::make_func_set(Value::empty_set(), sp_pos.clone())
                .contains_expr(&Value::empty_func(), sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        assert!(matches!(
            cross_empty_sp.is_subset_of_expr(&Value::empty_set(), sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        assert!(matches!(
            fs_1_empty.is_subset_of_expr(&Value::make_func_set(sp_pos, two_set.clone()), sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        assert!(matches!(
            Value::empty_set().intersect_expr(&cross_nested_sp_empty, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        assert!(matches!(
            Value::empty_set().set_diff_expr(&cross_nested_sp_empty, sp),
            Err(ref e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
        // Sibling controls.
        assert!(
            !empty_x_nat
                .contains_expr(&Value::Seq(Arc::from([Value::Int(1), Value::Int(2)])), sp)
                .unwrap()
        );
        assert!(
            fs_1_empty
                .is_subset_of_expr(&Value::make_func_set(nat, two_set.clone()), sp)
                .unwrap()
        );
        assert!(
            !Value::make_func_set(sp_empty, Value::empty_set())
                .is_subset_of_expr(&Value::make_func_set(one_set, two_set), sp)
                .unwrap()
        );
        assert!(
            Value::make_func_set(Value::empty_set(), tup_empty_sp_set)
                .contains_expr(&Value::empty_func(), sp)
                .unwrap()
        );
    }
}
