//! Fast arena evaluation context (`FastEvalCtx`), per-state memoization
//! (`StateCache` / `StateCacheStorage`), and the [`FastSpecEvaluator`] trait.

use std::io::Write as _;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use eistla_ir::{
    AVal, Bump, CfgFile, CompiledSpec, ConstId, EvalContext, EvalError, EvalErrorKind, EvalResult,
    ExternId, FrozenArena, HirExpr, InternTable, OpBody, OpId, OpLevel, ShapeTable, Span,
    SpecEvaluator, State, StrId, Transition, Value,
};

use crate::eval::{
    HirEvaluator, RuntimeContext, compute_side_effect_ops, spec_uses_random_element,
};
use crate::symmetry::SymmetryGroup;

const MAX_PERMUTATIONS_ELEMS: usize = 9;
const MEMO_WAYS: usize = 8;
/// Direct-mapped worker-local L2 zero-ary memoization table capacity (power of two).
pub const CROSS_MEMO_SLOTS: usize = 4096;
/// Maximum active L2 bump arena allocation (16 MiB) before generation-bumped reset between states.
pub const CROSS_MEMO_MAX_ARENA_BYTES: usize = 16 * 1024 * 1024;
const EMPTY_DEP_FP_SEED: u128 = 0x517c_c1b7_2722_0a95_9e37_79b9_7f4a_7c15;
static NEXT_CROSS_ARENA_ID: AtomicU64 = AtomicU64::new(1);

/// Evaluation context for [`FastSpecEvaluator`] and [`crate::fast_bfs::run_fast_bfs`].
///
/// Pre-converts `.cfg` constants, extern values, and zero-ary constant operators into
/// immortal [`AVal`]s backed by a single [`FrozenArena`], initializes lock-free
/// [`ShapeTable`] offsets from compiled static record shapes, and precomputes per-operator
/// memoization eligibility flags.
pub struct FastEvalCtx<'ctx> {
    runtime: &'ctx RuntimeContext,
    shapes: ShapeTable,
    const_values: Vec<Option<(u64, u64)>>,
    extern_values: Vec<Option<(u64, u64)>>,
    cached_const_ops: Vec<Option<(u64, u64)>>,
    op_const_avals: Box<[Option<(u64, u64)>]>,
    can_memo_0: Vec<bool>,
    can_memo_arg_state: Vec<bool>,
    is_pure_const: Vec<bool>,
    // Keep last so immortal allocations drop strictly after any derived state fields.
    _immortal_arena: FrozenArena,
}

impl<'ctx> FastEvalCtx<'ctx> {
    /// Builds a [`FastEvalCtx`] from a [`RuntimeContext`] and compiled `static_shapes`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if converting any precomputed constant/extern value into
    /// an [`AVal`] fails.
    pub fn new(runtime: &'ctx RuntimeContext, static_shapes: &[&[StrId]]) -> EvalResult<Self> {
        let spec = runtime.spec();
        let shapes = ShapeTable::with_static_shapes(spec.strings.len(), static_shapes);
        let immortal_bump = Bump::new_immortal();

        let convert_slice = |src: &[Option<Value>]| -> EvalResult<Vec<Option<(u64, u64)>>> {
            let mut dst = Vec::with_capacity(src.len());
            for item in src {
                match item {
                    Some(v) => {
                        let av = AVal::from_value(v, &shapes, &immortal_bump)?;
                        dst.push(Some(av.raw_parts()));
                    }
                    None => dst.push(None),
                }
            }
            Ok(dst)
        };

        let const_values = convert_slice(runtime.const_values_raw())?;
        let extern_values = convert_slice(runtime.extern_values_raw())?;
        let cached_const_ops = convert_slice(runtime.cached_const_ops_raw())?;
        let immortal_arena = immortal_bump.into_frozen();

        let overrides = runtime.op_overrides();
        let levels = runtime.eff_levels();
        let side_effects = compute_side_effect_ops(spec, overrides);
        let num_ops = spec.ops.len();
        let mut op_const_avals = vec![None; num_ops];
        for (idx, op) in spec.ops.iter().enumerate() {
            let Ok(oid_raw) = u16::try_from(idx) else {
                break;
            };
            let oid = OpId(oid_raw);
            let resolved = overrides[idx];
            if resolved == oid {
                if let OpBody::Constant(cid) = &op.body {
                    op_const_avals[idx] = const_values.get(usize::from(cid.0)).copied().flatten();
                } else if op.params.is_empty() {
                    op_const_avals[idx] = cached_const_ops.get(idx).copied().flatten();
                }
            } else if op.params.is_empty() {
                if let Some(av) = cached_const_ops
                    .get(usize::from(resolved.0))
                    .copied()
                    .flatten()
                {
                    op_const_avals[idx] = Some(av);
                } else if let OpBody::Constant(cid) = &spec.op(resolved).body {
                    op_const_avals[idx] = const_values.get(usize::from(cid.0)).copied().flatten();
                }
            }
        }

        let mut can_memo_0 = Vec::with_capacity(num_ops);
        let mut can_memo_arg_state = Vec::with_capacity(num_ops);
        let mut is_pure_const = Vec::with_capacity(num_ops);
        for i in 0..num_ops {
            let no_fx = !side_effects[i];
            let lvl = levels[i];
            can_memo_0.push(no_fx && lvl == OpLevel::State);
            can_memo_arg_state.push(no_fx && lvl <= OpLevel::State);
            is_pure_const.push(no_fx && lvl == OpLevel::Constant);
        }

        Ok(Self {
            runtime,
            shapes,
            _immortal_arena: immortal_arena,
            const_values,
            extern_values,
            cached_const_ops,
            op_const_avals: op_const_avals.into_boxed_slice(),
            can_memo_0,
            can_memo_arg_state,
            is_pure_const,
        })
    }

    /// Underlying runtime context.
    #[inline]
    #[must_use]
    pub const fn runtime(&self) -> &'ctx RuntimeContext {
        self.runtime
    }

    /// Compiled specification metadata and HIR.
    #[inline]
    #[must_use]
    pub fn spec(&self) -> &CompiledSpec {
        self.runtime.spec()
    }

    /// Intern table shared across state strings and model atoms.
    #[inline]
    #[must_use]
    pub fn intern(&self) -> &InternTable {
        self.runtime.intern()
    }

    /// Parsed `.cfg` directives.
    #[inline]
    #[must_use]
    pub fn cfg(&self) -> &CfgFile {
        self.runtime.cfg()
    }

    /// Static + dynamic record [`ShapeTable`].
    #[inline]
    #[must_use]
    pub const fn shapes(&self) -> &ShapeTable {
        &self.shapes
    }

    /// Loaded `SYMMETRY` permutation group, if configured.
    #[inline]
    #[must_use]
    pub fn symmetry_group(&self) -> Option<&SymmetryGroup> {
        self.runtime.symmetry_group()
    }

    /// Resolves `.cfg` `Op <- Replacement` overrides in O(1).
    #[inline]
    #[must_use]
    pub fn resolve_op(&self, op: OpId) -> OpId {
        self.runtime.resolve_op(op)
    }

    /// Returns `true` if operator `op` has constant/state effective level after `.cfg` overrides.
    #[inline]
    #[must_use]
    pub fn op_is_state_or_const(&self, op: OpId) -> bool {
        self.runtime.op_is_state_or_const(self.runtime.spec(), op)
    }

    /// Returns `true` if a zero-ary operator may safely hit/populate `StateCache::memo0`.
    #[inline]
    #[must_use]
    pub fn can_memo_0(&self, op: OpId, in_prime: bool) -> bool {
        !in_prime
            && self
                .can_memo_0
                .get(usize::from(op.0))
                .copied()
                .unwrap_or(false)
    }

    /// Returns `true` if a unary/binary operator may safely hit/populate `StateCache::memo1`/`memo2`.
    #[inline]
    #[must_use]
    pub fn can_memo_arg(&self, op: OpId, in_prime: bool) -> bool {
        let idx = usize::from(op.0);
        if self.is_pure_const.get(idx).copied().unwrap_or(false) {
            return true;
        }
        !in_prime && self.can_memo_arg_state.get(idx).copied().unwrap_or(false)
    }

    /// Returns the pre-converted immortal [`AVal`] for a `.cfg` `CONSTANT`.
    #[inline]
    #[must_use]
    pub fn const_aval(&self, cid: ConstId) -> Option<AVal<'_>> {
        let (h, p) = (*self.const_values.get(usize::from(cid.0))?)?;
        // SAFETY: All non-immediate pointers inside `const_values` reside in `self._immortal_arena`
        // with `FLAG_IMMORTAL`, and `self` outlives `'a`.
        Some(unsafe { AVal::from_raw_parts(h, p) })
    }

    /// Returns the pre-converted immortal [`AVal`] for an `EXTENDS` extern symbol.
    #[inline]
    #[must_use]
    pub fn extern_aval(&self, eid: ExternId) -> Option<AVal<'_>> {
        let (h, p) = (*self.extern_values.get(usize::from(eid.0))?)?;
        // SAFETY: All pointers reside in `self._immortal_arena` and `self` outlives `'a`.
        Some(unsafe { AVal::from_raw_parts(h, p) })
    }

    /// Returns the pre-converted immortal [`AVal`] for a zero-ary constant operator.
    #[inline]
    #[must_use]
    pub fn cached_const_op_aval(&self, op: OpId) -> Option<AVal<'_>> {
        let (h, p) = (*self.cached_const_ops.get(usize::from(op.0))?)?;
        // SAFETY: All pointers reside in `self._immortal_arena` and `self` outlives `'a`.
        Some(unsafe { AVal::from_raw_parts(h, p) })
    }

    /// Returns the O(1) resolved immortal [`AVal`] for `op` (direct `CONSTANT` or zero-ary
    /// constant operator after applying `.cfg` `<-` overrides).
    #[inline]
    #[must_use]
    pub fn fast_const_op(&self, op: OpId) -> Option<AVal<'_>> {
        let (h, p) = (*self.op_const_avals.get(usize::from(op.0))?)?;
        // SAFETY: All pointers reside in `self._immortal_arena` and `self` outlives `'a`.
        Some(unsafe { AVal::from_raw_parts(h, p) })
    }

    /// Implements `TLC!Print(out, ret)`.
    #[inline]
    #[must_use]
    pub fn eval_print<'a>(&self, out: AVal<'_>, ret: AVal<'a>) -> AVal<'a> {
        let out_s = out.to_value(&self.shapes).format_tla(self.intern());
        let ret_s = ret.to_value(&self.shapes).format_tla(self.intern());
        println!("{out_s}  {ret_s}");
        let _ = std::io::stdout().flush();
        ret
    }

    /// Implements `TLC!PrintT(out)`.
    #[inline]
    #[must_use]
    pub fn eval_print_t(&self, out: AVal<'_>) -> AVal<'static> {
        let out_s = out.to_value(&self.shapes).format_tla(self.intern());
        println!("{out_s}");
        let _ = std::io::stdout().flush();
        AVal::bool_val(true)
    }

    /// Implements `TLC!Assert(cond, msg)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::AssertFailed`] if `cond` is `false`.
    #[inline]
    pub fn eval_assert(&self, cond: bool, msg: AVal<'_>, span: Span) -> EvalResult<AVal<'static>> {
        if cond {
            return Ok(AVal::bool_val(true));
        }
        let val = msg.to_value(&self.shapes);
        let message = match val {
            Value::Str(sid) => self.intern().get_str(sid),
            other => other.format_tla(self.intern()),
        };
        Err(EvalError::new(
            EvalErrorKind::AssertFailed { message },
            span,
        ))
    }

    /// Implements `TLC!ToString(v)`.
    #[inline]
    #[must_use]
    pub fn eval_to_string(&self, val: AVal<'_>) -> AVal<'static> {
        let formatted = val.to_value(&self.shapes).format_tla(self.intern());
        AVal::str_id(self.intern().intern_str(&formatted))
    }

    /// Implements `TLC!Permutations(S)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `set` is not finite or exceeds `MAX_PERMUTATIONS_ELEMS`.
    pub fn eval_permutations<'a>(
        &self,
        set: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let val = set.to_value(&self.shapes);
        let elems = val.enumerate_at(span)?;
        if elems.is_empty() {
            let empty_p = AVal::empty_seq();
            return AVal::make_set(&[empty_p], &self.shapes, bump, span);
        }
        if elems.len() > MAX_PERMUTATIONS_ELEMS {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: format!(
                        "Permutations of {} elements exceeds limit {MAX_PERMUTATIONS_ELEMS}",
                        elems.len()
                    ),
                },
                span,
            ));
        }
        let mut perms = Vec::new();
        let mut work = elems.clone();
        generate_permutations_val(&elems, &mut work, 0, &mut perms, span)?;
        let res_val = Value::make_set(perms, span)?;
        AVal::from_value(&res_val, &self.shapes, bump)
    }

    /// Implements `TLC!RandomElement(S)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `set` is infinite, empty, or not a set.
    pub fn eval_random_element<'a>(
        &self,
        set: AVal<'a>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let items = set.enumerate_slice(&self.shapes, bump, span)?;
        if items.is_empty() {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "RandomElement applied to empty set".to_owned(),
                },
                span,
            ));
        }
        let r = self.runtime.next_rng_u64();
        let idx = usize::try_from(r % (items.len() as u64)).unwrap_or(0);
        Ok(items[idx])
    }

    /// Implements `Sequences!SortSeq(s, Op)` matching TLC's merge sort comparator order.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `seq` is not a sequence or `cmp` errors.
    pub fn sort_seq<'a>(
        &self,
        seq: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        cmp: &mut dyn FnMut(AVal<'a>, AVal<'a>) -> EvalResult<bool>,
    ) -> EvalResult<AVal<'a>> {
        let items = seq.as_seq(span)?;
        if items.len() <= 1 {
            return Ok(seq);
        }
        let sorted = merge_sort_aval(items, cmp)?;
        Ok(AVal::make_seq(&sorted, bump))
    }

    /// Evaluates `CHOOSE x \in S : P(x)` over enumerable finite sets.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if no element satisfies `pred` or `set` is unenumerable.
    pub fn choose<'a>(
        &self,
        set: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        mut pred: impl FnMut(AVal<'a>) -> EvalResult<bool>,
    ) -> EvalResult<AVal<'a>> {
        let mut chosen: Option<AVal<'a>> = None;
        set.for_each_elem(&self.shapes, bump, span, |elem| {
            if pred(elem)? {
                chosen = Some(elem);
                return Ok(false);
            }
            Ok(true)
        })?;
        if let Some(found) = chosen {
            return Ok(found);
        }
        Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "CHOOSE found no element satisfying predicate".to_owned(),
            },
            span,
        ))
    }
}

fn generate_permutations_val(
    elems: &[Value],
    work: &mut [Value],
    pos: usize,
    out: &mut Vec<Value>,
    span: Span,
) -> EvalResult<()> {
    if pos == elems.len() {
        let mut pairs = Vec::with_capacity(elems.len());
        for (i, k) in elems.iter().enumerate() {
            pairs.push((k.clone(), work[i].clone()));
        }
        out.push(Value::make_func(pairs, span)?);
        return Ok(());
    }
    for i in pos..work.len() {
        work.swap(pos, i);
        generate_permutations_val(elems, work, pos + 1, out, span)?;
        work.swap(pos, i);
    }
    Ok(())
}

fn merge_sort_aval<'a>(
    items: &[AVal<'a>],
    cmp: &mut dyn FnMut(AVal<'a>, AVal<'a>) -> EvalResult<bool>,
) -> EvalResult<Vec<AVal<'a>>> {
    if items.len() <= 1 {
        return Ok(items.to_vec());
    }
    let mid = items.len() / 2;
    let left = merge_sort_aval(&items[..mid], cmp)?;
    let right = merge_sort_aval(&items[mid..], cmp)?;
    let mut merged = Vec::with_capacity(items.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < left.len() && j < right.len() {
        if cmp(left[i], right[j])? {
            merged.push(left[i]);
            i += 1;
        } else {
            merged.push(right[j]);
            j += 1;
        }
    }
    merged.extend_from_slice(&left[i..]);
    merged.extend_from_slice(&right[j..]);
    Ok(merged)
}

#[derive(Clone, Copy)]
struct Memo1Slot {
    items: [(u64, u64, u64, u64); MEMO_WAYS],
    epoch: u32,
    len: u8,
    cursor: u8,
}

impl Memo1Slot {
    const fn empty() -> Self {
        Self {
            items: [(0, 0, 0, 0); MEMO_WAYS],
            epoch: 0,
            len: 0,
            cursor: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct Memo2Slot {
    items: [(u64, u64, u64, u64, u64, u64); MEMO_WAYS],
    epoch: u32,
    len: u8,
    cursor: u8,
}

impl Memo2Slot {
    const fn empty() -> Self {
        Self {
            items: [(0, 0, 0, 0, 0, 0); MEMO_WAYS],
            epoch: 0,
            len: 0,
            cursor: 0,
        }
    }
}

/// Generation-scoped worker arena backing [`CrossMemo0Table`] across BFS states.
pub struct CrossMemoArena {
    bump: Bump,
    epoch: u32,
    id: u64,
}

impl Default for CrossMemoArena {
    fn default() -> Self {
        Self::new()
    }
}

impl CrossMemoArena {
    /// Allocates an empty L2 memoization arena with epoch `1`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            bump: Bump::with_capacity_bytes(64 * 1024),
            epoch: 1,
            id: NEXT_CROSS_ARENA_ID.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// Unique instance identifier for verifying `CrossMemo0Table` arena ownership.
    #[inline]
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Current arena generation tag.
    #[inline]
    #[must_use]
    pub const fn epoch(&self) -> u32 {
        self.epoch
    }

    /// Underlying bump allocator.
    #[inline]
    #[must_use]
    pub const fn bump(&self) -> &Bump {
        &self.bump
    }

    /// Bytes actively consumed since the most recent reset.
    #[inline]
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.bump.used_bytes()
    }

    /// Resets the arena when active consumption exceeds `max_bytes`, bumping generation.
    ///
    /// Returns `true` ONLY if the `u32` generation wrapped back to `1` (requiring callers
    /// to clear L2 entry tables before reusing `epoch == 1`).
    pub fn maybe_reset(&mut self, max_bytes: usize) -> bool {
        if self.bump.used_bytes() <= max_bytes {
            return false;
        }
        self.bump.reset();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
            return true;
        }
        false
    }

    #[cfg(test)]
    pub(crate) const fn set_epoch_for_test(&mut self, epoch: u32) {
        self.epoch = epoch;
    }
}

#[derive(Clone, Copy)]
struct CrossMemo0Entry {
    arena_gen: u32,
    slot: u16,
    perm_id: u32,
    val_h: u64,
    val_p: u64,
    key_lo: u64,
    key_hi: u64,
}

impl CrossMemo0Entry {
    const fn empty() -> Self {
        Self {
            arena_gen: 0,
            slot: 0,
            perm_id: 0,
            val_h: 0,
            val_p: 0,
            key_lo: 0,
            key_hi: 0,
        }
    }
}

/// Dependency metadata for a zero-ary `memo0` operator slot or hoisted subexpression,
/// enabling precision cross-state L2 caching keyed by the state variables read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Memo0Dep {
    /// Slot is not eligible for cross-state L2 caching.
    None,
    /// Enclosing zero-ary `State` operator (`OpId`).
    Op(OpId),
    /// Parameter-independent pure subexpression reading `direct_vars` directly and calling `called_ops`.
    Expr {
        /// Bitmask of `VarId`s (`< 128`) directly referenced in the expression.
        direct_vars: u128,
        /// Zero-ary or parameterized `OpId`s invoked inside the expression.
        called_ops: &'static [OpId],
    },
}

/// Worker-local direct-mapped L2 cache for zero-ary constant/state operator slots and
/// parameter-independent hoists keyed by `(slot, win_perm, dep_var_fps)`.
pub struct CrossMemo0Table {
    slot_deps: Vec<(bool, u128)>,
    eligible_mask: u128,
    has_high_eligible: bool,
    arena_id: u64,
    entries: Box<[CrossMemo0Entry; CROSS_MEMO_SLOTS]>,
}

impl CrossMemo0Table {
    /// Creates an L2 table using `slot_deps` (`(eligible, read_vars_mask)` per `memo0` slot).
    #[must_use]
    pub fn new(slot_deps: Vec<(bool, u128)>) -> Self {
        let mut eligible_mask = 0u128;
        let mut has_high_eligible = false;
        for (slot, &(ok, _)) in slot_deps.iter().enumerate() {
            if ok {
                if slot < 128 {
                    eligible_mask |= 1u128 << slot;
                } else {
                    has_high_eligible = true;
                }
            }
        }
        let boxed = vec![CrossMemo0Entry::empty(); CROSS_MEMO_SLOTS]
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("CROSS_MEMO_SLOTS length mismatch"));
        Self {
            slot_deps,
            eligible_mask,
            has_high_eligible,
            arena_id: 0,
            entries: boxed,
        }
    }

    /// Invalidates every entry in O(N) (used only on rare `u32` generation wraparound).
    pub fn clear(&mut self) {
        for e in &mut *self.entries {
            e.arena_gen = 0;
        }
    }

    /// Returns `(eligible_mask_lo128, has_high_eligible)` for fast inline slot filtering.
    #[inline]
    #[must_use]
    pub const fn eligible_mask(&self) -> (u128, bool) {
        (self.eligible_mask, self.has_high_eligible)
    }

    /// Whether at least one `memo0` slot is eligible for L2 caching.
    #[must_use]
    pub const fn has_enabled_slots(&self) -> bool {
        self.eligible_mask != 0 || self.has_high_eligible
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn compute_dep_fp128(dep_vars: u128, var_fps: &[u128]) -> Option<u128> {
    if dep_vars == 0 {
        return Some(EMPTY_DEP_FP_SEED);
    }
    if dep_vars.is_power_of_two() {
        let v = dep_vars.trailing_zeros() as usize;
        return var_fps.get(v).copied();
    }
    let mut acc = EMPTY_DEP_FP_SEED;
    let mut m = dep_vars;
    while m != 0 {
        let v = m.trailing_zeros();
        m &= m - 1;
        let vfp = *var_fps.get(v as usize)?;
        let salt = u64::from(v).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x94d0_49bb_1331_11eb;
        let lo = (vfp as u64) ^ salt;
        let hi = ((vfp >> 64) as u64) ^ salt.rotate_left(29).wrapping_add(0xd6e8_feb8_6659_fd93);
        let p0 = u128::from((acc as u64) ^ lo ^ 0x9e37_79b9_7f4a_7c15).wrapping_mul(u128::from(
            ((acc >> 64) as u64) ^ hi ^ 0xbf58_476d_1ce4_e5b9,
        ));
        let p1 = u128::from(lo.rotate_left(17) ^ 0x94d0_49bb_1331_11eb)
            .wrapping_mul(u128::from(hi.rotate_left(31) ^ 0xd6e8_feb8_6659_fd93));
        let ml = (p0 as u64) ^ ((p1 >> 64) as u64);
        let mh = (p1 as u64) ^ ((p0 >> 64) as u64);
        acc = (u128::from(mh) << 64) | u128::from(ml);
    }
    Some(acc)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn cross_memo_bucket(slot: u16, perm_id: u32, key_fp: u128) -> usize {
    let lo = key_fp as usize;
    let hi = (key_fp >> 64) as usize;
    (lo ^ hi ^ (slot as usize).wrapping_mul(0x9e37_79b9) ^ (perm_id as usize))
        & (CROSS_MEMO_SLOTS - 1)
}

/// Reusable worker-local storage backing per-state [`StateCache`] instances across states.
pub struct StateCacheStorage {
    epoch: u32,
    memo0: Vec<(u32, u64, u64)>,
    memo1: Vec<Memo1Slot>,
    memo2: Vec<Memo2Slot>,
}

impl StateCacheStorage {
    /// Allocates reusable memoization buffers sized for `(n0, n1, n2)` active slots.
    #[must_use]
    pub fn new(n0: usize, n1: usize, n2: usize) -> Self {
        Self {
            epoch: 1,
            memo0: vec![(0, 0, 0); n0],
            memo1: vec![Memo1Slot::empty(); n1],
            memo2: vec![Memo2Slot::empty(); n2],
        }
    }

    #[inline]
    fn bump_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
            for e in &mut self.memo0 {
                e.0 = 0;
            }
            for e in &mut self.memo1 {
                e.epoch = 0;
            }
            for e in &mut self.memo2 {
                e.epoch = 0;
            }
        }
    }

    #[cfg(test)]
    pub(crate) const fn set_epoch_for_test(&mut self, epoch: u32) {
        self.epoch = epoch;
    }

    /// Starts a fresh generation scoped to the lifetime `'a` of `_bump` in O(1).
    #[inline]
    pub fn session<'cache, 'a>(&'cache mut self, _bump: &'a Bump) -> StateCache<'cache, 'a> {
        self.bump_epoch();
        StateCache {
            epoch: self.epoch,
            memo0: &mut self.memo0,
            memo1: &mut self.memo1,
            memo2: &mut self.memo2,
            l2_table: None,
            l2_arena: None,
            l2_gen: 0,
            l2_slot_mask: 0,
            l2_has_high: false,
            l2_var_fps: &[],
            l2_perm_id: 0,
            _arena: PhantomData,
        }
    }

    /// Starts a fresh generation with worker-local L2 cross-state `memo0` lookup/fill enabled.
    ///
    /// # Safety
    ///
    /// Every `FLAG_IMMORTAL` value stored into `l2_table` during this session must reside in
    /// an immortal arena that strictly outlives `l2_arena`.
    #[inline]
    pub unsafe fn session_l2<'cache, 'a>(
        &'cache mut self,
        _bump: &'a Bump,
        l2_table: &'cache mut CrossMemo0Table,
        l2_arena: &'a CrossMemoArena,
        var_fps: &'cache [u128],
        perm_id: u32,
    ) -> StateCache<'cache, 'a> {
        self.bump_epoch();
        if l2_table.arena_id != l2_arena.id() {
            l2_table.clear();
            l2_table.arena_id = l2_arena.id();
        }
        let (l2_slot_mask, l2_has_high) = l2_table.eligible_mask();
        StateCache {
            epoch: self.epoch,
            memo0: &mut self.memo0,
            memo1: &mut self.memo1,
            memo2: &mut self.memo2,
            l2_table: Some(l2_table),
            l2_arena: Some(l2_arena.bump()),
            l2_gen: l2_arena.epoch(),
            l2_slot_mask,
            l2_has_high,
            l2_var_fps: var_fps,
            l2_perm_id: perm_id,
            _arena: PhantomData,
        }
    }
}

/// Per-state memoization cache bound to a single bump arena lifetime `'a`.
pub struct StateCache<'cache, 'a> {
    epoch: u32,
    memo0: &'cache mut [(u32, u64, u64)],
    memo1: &'cache mut [Memo1Slot],
    memo2: &'cache mut [Memo2Slot],
    l2_table: Option<&'cache mut CrossMemo0Table>,
    l2_arena: Option<&'a Bump>,
    l2_gen: u32,
    l2_slot_mask: u128,
    l2_has_high: bool,
    l2_var_fps: &'cache [u128],
    l2_perm_id: u32,
    _arena: PhantomData<&'a Bump>,
}

impl<'a> StateCache<'_, 'a> {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    const fn l2_slot_eligible(&self, slot: usize) -> bool {
        (slot < 128 && ((self.l2_slot_mask >> slot) & 1) != 0) || (slot >= 128 && self.l2_has_high)
    }

    /// Looks up a zero-ary operator slot in L1, falling back to worker-local L2 if configured.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub fn get0(&mut self, slot: usize) -> Option<AVal<'a>> {
        let &(g, h, p) = self.memo0.get(slot)?;
        if g == self.epoch {
            // SAFETY: Values stored during `self.epoch` live inside `_arena` (`'a`), `l2_arena` (`'a`), or immortal arena.
            return Some(unsafe { AVal::from_raw_parts(h, p) });
        }
        if self.l2_slot_eligible(slot) {
            return self.get0_l2_miss(slot);
        }
        None
    }

    #[inline(never)]
    #[allow(clippy::cast_possible_truncation)]
    fn get0_l2_miss(&mut self, slot: usize) -> Option<AVal<'a>> {
        let table = self.l2_table.as_deref()?;
        let &(eligible, dep_vars) = table.slot_deps.get(slot)?;
        if !eligible {
            return None;
        }
        let slot_u16 = u16::try_from(slot).ok()?;
        let key_fp = compute_dep_fp128(dep_vars, self.l2_var_fps)?;
        let bucket = cross_memo_bucket(slot_u16, self.l2_perm_id, key_fp);
        let e = table.entries[bucket];
        if e.arena_gen == self.l2_gen
            && e.slot == slot_u16
            && e.perm_id == self.l2_perm_id
            && e.key_lo == (key_fp as u64)
            && e.key_hi == ((key_fp >> 64) as u64)
        {
            if let Some(m0) = self.memo0.get_mut(slot) {
                *m0 = (self.epoch, e.val_h, e.val_p);
            }
            // SAFETY: `l2_arena` outlives `'a` and `arena_gen == self.l2_gen` proves the arena has not been reset since insertion.
            return Some(unsafe { AVal::from_raw_parts(e.val_h, e.val_p) });
        }
        None
    }

    /// Inserts a zero-ary operator result into `slot` (L1 and L2 if enabled).
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn put0(&mut self, slot: usize, val: AVal<'a>) {
        if let Some(entry) = self.memo0.get_mut(slot) {
            let (h, p) = val.raw_parts();
            *entry = (self.epoch, h, p);
        }
        if self.l2_slot_eligible(slot) {
            self.put0_l2(slot, val);
        }
    }

    #[inline(never)]
    #[allow(clippy::cast_possible_truncation)]
    fn put0_l2(&mut self, slot: usize, val: AVal<'a>) {
        let (Some(table), Some(l2_arena)) = (self.l2_table.as_deref_mut(), self.l2_arena) else {
            return;
        };
        let Some(&(eligible, dep_vars)) = table.slot_deps.get(slot) else {
            return;
        };
        if !eligible {
            return;
        }
        let Ok(slot_u16) = u16::try_from(slot) else {
            return;
        };
        let Some(key_fp) = compute_dep_fp128(dep_vars, self.l2_var_fps) else {
            return;
        };
        // SAFETY: `FastEvalCtx._immortal_arena` outlives every worker's `SessionL2` arena
        // until all workers exit and drop their `WorkerL2` storage.
        let stored = unsafe { val.clone_in_borrowing_immortal(l2_arena) };
        let (vh, vp) = stored.raw_parts();
        let bucket = cross_memo_bucket(slot_u16, self.l2_perm_id, key_fp);
        table.entries[bucket] = CrossMemo0Entry {
            arena_gen: self.l2_gen,
            slot: slot_u16,
            perm_id: self.l2_perm_id,
            val_h: vh,
            val_p: vp,
            key_lo: key_fp as u64,
            key_hi: (key_fp >> 64) as u64,
        };
    }

    /// Looks up a 1-argument operator slot in MRU order, checking bitwise identity on the
    /// newest slot inline before scanning older ways or flat small keys.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub fn get1(&self, slot: usize, arg: AVal<'a>, shapes: &ShapeTable) -> Option<AVal<'a>> {
        let entry = self.memo1.get(slot)?;
        if entry.epoch != self.epoch || entry.len == 0 {
            return None;
        }
        let newest = (usize::from(entry.cursor).wrapping_add(MEMO_WAYS - 1)) & (MEMO_WAYS - 1);
        let (kh, kp, vh, vp) = entry.items[newest];
        // SAFETY: Entries in current generation belong to `'a`.
        let k = unsafe { AVal::from_raw_parts(kh, kp) };
        if arg.bitwise_eq(k) {
            return Some(unsafe { AVal::from_raw_parts(vh, vp) });
        }
        if entry.len > 1 || arg.is_flat_small_key() {
            return get1_scan(entry, newest, arg, shapes);
        }
        None
    }

    /// Inserts a 1-argument operator result into `slot`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn put1(&mut self, slot: usize, arg: AVal<'a>, val: AVal<'a>) {
        let Some(entry) = self.memo1.get_mut(slot) else {
            return;
        };
        if entry.epoch != self.epoch {
            entry.epoch = self.epoch;
            entry.len = 0;
            entry.cursor = 0;
        }
        let idx = usize::from(entry.cursor) % MEMO_WAYS;
        let (kh, kp) = arg.raw_parts();
        let (vh, vp) = val.raw_parts();
        entry.items[idx] = (kh, kp, vh, vp);
        entry.cursor = u8::try_from((idx + 1) % MEMO_WAYS).unwrap_or(0);
        if usize::from(entry.len) < MEMO_WAYS {
            entry.len += 1;
        }
    }

    /// Looks up a 2-argument operator slot in MRU order, checking bitwise identity on the
    /// newest slot inline before scanning older ways or flat small keys.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub fn get2(
        &self,
        slot: usize,
        a: AVal<'a>,
        b: AVal<'a>,
        shapes: &ShapeTable,
    ) -> Option<AVal<'a>> {
        let entry = self.memo2.get(slot)?;
        if entry.epoch != self.epoch || entry.len == 0 {
            return None;
        }
        let newest = (usize::from(entry.cursor).wrapping_add(MEMO_WAYS - 1)) & (MEMO_WAYS - 1);
        let (ah, ap, bh, bp, vh, vp) = entry.items[newest];
        // SAFETY: Entries in current generation belong to `'a`.
        let ka = unsafe { AVal::from_raw_parts(ah, ap) };
        let kb = unsafe { AVal::from_raw_parts(bh, bp) };
        if a.bitwise_eq(ka) && b.bitwise_eq(kb) {
            return Some(unsafe { AVal::from_raw_parts(vh, vp) });
        }
        if entry.len > 1 || a.is_flat_small_key() || b.is_flat_small_key() {
            return get2_scan(entry, newest, a, b, shapes);
        }
        None
    }

    /// Inserts a 2-argument operator result into `slot`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn put2(&mut self, slot: usize, a: AVal<'a>, b: AVal<'a>, val: AVal<'a>) {
        let Some(entry) = self.memo2.get_mut(slot) else {
            return;
        };
        if entry.epoch != self.epoch {
            entry.epoch = self.epoch;
            entry.len = 0;
            entry.cursor = 0;
        }
        let idx = usize::from(entry.cursor) % MEMO_WAYS;
        let (ah, ap) = a.raw_parts();
        let (bh, bp) = b.raw_parts();
        let (vh, vp) = val.raw_parts();
        entry.items[idx] = (ah, ap, bh, bp, vh, vp);
        entry.cursor = u8::try_from((idx + 1) % MEMO_WAYS).unwrap_or(0);
        if usize::from(entry.len) < MEMO_WAYS {
            entry.len += 1;
        }
    }
}

#[inline(never)]
fn get1_scan<'a>(
    entry: &Memo1Slot,
    newest: usize,
    arg: AVal<'a>,
    shapes: &ShapeTable,
) -> Option<AVal<'a>> {
    let len = usize::from(entry.len);
    for step in 1..len {
        let idx = (newest + MEMO_WAYS - step) & (MEMO_WAYS - 1);
        let (kh, kp, vh, vp) = entry.items[idx];
        // SAFETY: Entries in current generation belong to `'a`.
        let k = unsafe { AVal::from_raw_parts(kh, kp) };
        if arg.bitwise_eq(k) {
            return Some(unsafe { AVal::from_raw_parts(vh, vp) });
        }
    }
    if !arg.is_flat_small_key() {
        return None;
    }
    for step in 0..len {
        let idx = (newest + MEMO_WAYS - step) & (MEMO_WAYS - 1);
        let (kh, kp, vh, vp) = entry.items[idx];
        // SAFETY: Entries in current generation belong to `'a`.
        let k = unsafe { AVal::from_raw_parts(kh, kp) };
        if arg.eq_val(k, shapes) {
            return Some(unsafe { AVal::from_raw_parts(vh, vp) });
        }
    }
    None
}

#[inline(never)]
fn get2_scan<'a>(
    entry: &Memo2Slot,
    newest: usize,
    a: AVal<'a>,
    b: AVal<'a>,
    shapes: &ShapeTable,
) -> Option<AVal<'a>> {
    let len = usize::from(entry.len);
    for step in 1..len {
        let idx = (newest + MEMO_WAYS - step) & (MEMO_WAYS - 1);
        let (ah, ap, bh, bp, vh, vp) = entry.items[idx];
        // SAFETY: Entries in current generation belong to `'a`.
        let ka = unsafe { AVal::from_raw_parts(ah, ap) };
        let kb = unsafe { AVal::from_raw_parts(bh, bp) };
        if a.bitwise_eq(ka) && b.bitwise_eq(kb) {
            return Some(unsafe { AVal::from_raw_parts(vh, vp) });
        }
    }
    let a_struct = a.is_flat_small_key();
    let b_struct = b.is_flat_small_key();
    if !a_struct && !b_struct {
        return None;
    }
    for step in 0..len {
        let idx = (newest + MEMO_WAYS - step) & (MEMO_WAYS - 1);
        let (ah, ap, bh, bp, vh, vp) = entry.items[idx];
        // SAFETY: Entries in current generation belong to `'a`.
        let ka = unsafe { AVal::from_raw_parts(ah, ap) };
        let kb = unsafe { AVal::from_raw_parts(bh, bp) };
        let a_hit = a.bitwise_eq(ka) || (a_struct && a.eq_val(ka, shapes));
        if a_hit && (b.bitwise_eq(kb) || (b_struct && b.eq_val(kb, shapes))) {
            return Some(unsafe { AVal::from_raw_parts(vh, vp) });
        }
    }
    None
}

/// Callback receiving `(next_vars, changed_vars_mask, action_name, action_span)` per
/// generated transition; returns `Ok(false)` to stop generation early.
pub type FastTransitionSink<'a, 'emit> =
    dyn FnMut(&[AVal<'a>], u128, Option<&str>, Option<Span>) -> EvalResult<bool> + 'emit;

/// Fast zero-`Drop` evaluator interface implemented by generated AOT checkers alongside
/// [`eistla_ir::SpecEvaluator`].
pub trait FastSpecEvaluator: Send + Sync {
    /// Returns static sorted field-name slices for compile-time record shapes `ShapeId(0..M)`.
    fn static_shapes(&self) -> &'static [&'static [StrId]];

    /// Returns `(memo0_slots, memo1_slots, memo2_slots)` required by [`StateCacheStorage`].
    fn memo_counts(&self) -> (usize, usize, usize);

    /// Returns dependency metadata for each `memo0` slot (both zero-ary `State` operators
    /// and `param_indep_hoists`), enabling precision cross-state L2 caching by `read_vars`.
    fn memo0_slot_deps(&self) -> &'static [Memo0Dep] {
        &[]
    }

    /// Streams initial states into `emit`, stopping if `emit` returns `Ok(false)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating `init_op` fails or hits an `Assert`.
    fn generate_init_fast<'a>(
        &self,
        ctx: &'a FastEvalCtx<'_>,
        bump: &'a Bump,
        init_op: OpId,
        emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
    ) -> EvalResult<()>;

    /// Streams `(next_vars, changed_vars_mask, action_name, action_span)` transitions from `cur`,
    /// stopping early if `emit` returns `Ok(false)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating `next_op` fails or hits an `Assert`.
    fn generate_next_fast<'a>(
        &self,
        ctx: &'a FastEvalCtx<'_>,
        bump: &'a Bump,
        cache: &mut StateCache<'_, 'a>,
        next_op: OpId,
        cur: &[AVal<'a>],
        emit: &mut FastTransitionSink<'a, '_>,
    ) -> EvalResult<()>;

    /// Evaluates operator `op` in [`AVal`] form with optional per-state memo cache.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluation fails or hits an `Assert`.
    #[allow(clippy::too_many_arguments)]
    fn eval_op_fast<'a>(
        &self,
        ctx: &'a FastEvalCtx<'_>,
        bump: &'a Bump,
        cache: Option<&mut StateCache<'_, 'a>>,
        op: OpId,
        cur: &[AVal<'a>],
        next: Option<&[AVal<'a>]>,
        in_prime: bool,
        args: &[AVal<'a>],
    ) -> EvalResult<AVal<'a>>;

    /// Evaluates an arbitrary [`HirExpr`] (e.g., `.cfg` `PROPERTY` formulas) directly in [`AVal`].
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluation fails or hits an `Assert`.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn eval_expr_fast<'a>(
        &self,
        ctx: &'a FastEvalCtx<'_>,
        bump: &'a Bump,
        cache: Option<&mut StateCache<'_, 'a>>,
        expr: &HirExpr,
        cur: &[AVal<'a>],
        next: Option<&[AVal<'a>]>,
        in_prime: bool,
    ) -> EvalResult<AVal<'a>>;

    /// Evaluates a precompiled `[][A]_v` box-action property body (`A` only; caller handles
    /// `v' = v` stuttering) if compiled.
    #[allow(clippy::too_many_arguments)]
    fn eval_box_action_compiled<'a>(
        &self,
        _ctx: &'a FastEvalCtx<'_>,
        _bump: &'a Bump,
        _cache: Option<&mut StateCache<'_, 'a>>,
        _op: OpId,
        _sub_idx: u16,
        _cur: &[AVal<'a>],
        _next: &[AVal<'a>],
    ) -> Option<EvalResult<AVal<'a>>> {
        None
    }

    /// Evaluates a multi-conjunct `State`-level operator under a bitmask of dirty conjuncts.
    fn eval_inv_masked_fast<'a>(
        &self,
        _ctx: &'a FastEvalCtx<'_>,
        _bump: &'a Bump,
        _cache: Option<&mut StateCache<'_, 'a>>,
        _op: OpId,
        _cur: &[AVal<'a>],
        _conjunct_mask: u64,
    ) -> Option<EvalResult<AVal<'a>>> {
        None
    }

    /// Evaluates a precompiled `[]P` box-invariant state predicate `P` if compiled.
    fn eval_box_inv_compiled<'a>(
        &self,
        _ctx: &'a FastEvalCtx<'_>,
        _bump: &'a Bump,
        _cache: Option<&mut StateCache<'_, 'a>>,
        _op: OpId,
        _sub_idx: u16,
        _cur: &[AVal<'a>],
    ) -> Option<EvalResult<AVal<'a>>> {
        None
    }
}

/// [`SpecEvaluator`] adapter routing `eval_op`, `generate_init`, and `generate_next` through
/// an AOT [`FastSpecEvaluator`] (for simulation, cluster mode, and assumptions) while
/// delegating ad-hoc expressions, `ASSUME`, `ENABLED`, and `RandomElement` specs to [`HirEvaluator`].
pub struct FastBackedSpecEvaluator<'a> {
    spec: Arc<CompiledSpec>,
    fast: &'a dyn FastSpecEvaluator,
    fast_ctx: FastEvalCtx<'a>,
    hir: HirEvaluator,
    uses_random: bool,
    pool: Mutex<Vec<(FrozenArena, StateCacheStorage)>>,
}

impl<'a> FastBackedSpecEvaluator<'a> {
    /// Builds a [`FastBackedSpecEvaluator`] backed by `fast` and `fast_ctx`.
    #[must_use]
    pub fn new(
        spec: Arc<CompiledSpec>,
        fast: &'a dyn FastSpecEvaluator,
        fast_ctx: FastEvalCtx<'a>,
    ) -> Self {
        let uses_random = spec_uses_random_element(&spec, fast_ctx.runtime().op_overrides());
        let hir = HirEvaluator::new(Arc::clone(&spec));
        Self {
            spec,
            fast,
            fast_ctx,
            hir,
            uses_random,
            pool: Mutex::new(Vec::new()),
        }
    }

    fn with_workspace<R>(
        &self,
        f: impl FnOnce(&Bump, &mut StateCacheStorage) -> EvalResult<R>,
    ) -> EvalResult<R> {
        let (bump, mut storage) = {
            let mut guard = self
                .pool
                .lock()
                .expect("FastBackedSpecEvaluator pool poisoned");
            guard.pop().map_or_else(
                || {
                    let (c0, c1, c2) = self.fast.memo_counts();
                    (Bump::new(), StateCacheStorage::new(c0, c1, c2))
                },
                |(frozen, storage)| (Bump::from_frozen(frozen), storage),
            )
        };
        let res = f(&bump, &mut storage);
        let frozen = bump.into_frozen();
        if frozen.allocated_bytes() <= 8 * 1024 * 1024 {
            let mut guard = self
                .pool
                .lock()
                .expect("FastBackedSpecEvaluator pool poisoned");
            if guard.len() < 32 {
                guard.push((frozen, storage));
            }
        }
        res
    }

    #[cfg(test)]
    pub(crate) fn test_with_workspace<R>(
        &self,
        f: impl FnOnce(&Bump, &mut StateCacheStorage) -> EvalResult<R>,
    ) -> EvalResult<R> {
        self.with_workspace(f)
    }

    #[cfg(test)]
    pub(crate) fn pool_len_for_test(&self) -> usize {
        self.pool
            .lock()
            .expect("FastBackedSpecEvaluator pool poisoned")
            .len()
    }
}

impl SpecEvaluator for FastBackedSpecEvaluator<'_> {
    fn spec(&self) -> &CompiledSpec {
        &self.spec
    }

    fn eval_op(
        &self,
        ctx: &dyn EvalContext,
        op: OpId,
        state: &[Value],
        next_state: Option<&[Option<Value>]>,
        in_prime: bool,
        args: &[Value],
    ) -> EvalResult<Value> {
        if self.uses_random || !ctx.intern().same_backing(self.fast_ctx.runtime().intern()) {
            return self.hir.eval_op(ctx, op, state, next_state, in_prime, args);
        }
        if let Some(ns) = next_state
            && ns.iter().any(Option::is_none)
        {
            return self.hir.eval_op(ctx, op, state, next_state, in_prime, args);
        }
        let shapes = self.fast_ctx.shapes();
        self.with_workspace(|bump, storage| {
            let mut cur_av = Vec::with_capacity(state.len());
            for v in state {
                cur_av.push(AVal::from_value(v, shapes, bump)?);
            }
            let next_av = if let Some(ns) = next_state {
                let mut nv = Vec::with_capacity(ns.len());
                for opt in ns {
                    let v = opt.as_ref().expect("checked non-none above");
                    nv.push(AVal::from_value(v, shapes, bump)?);
                }
                Some(nv)
            } else {
                None
            };
            let mut arg_av = Vec::with_capacity(args.len());
            for a in args {
                arg_av.push(AVal::from_value(a, shapes, bump)?);
            }
            let mut cache = storage.session(bump);
            let out = self.fast.eval_op_fast(
                &self.fast_ctx,
                bump,
                Some(&mut cache),
                op,
                &cur_av,
                next_av.as_deref(),
                in_prime,
                &arg_av,
            )?;
            Ok(out.to_value(shapes))
        })
    }

    fn eval_hir(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &[Value],
        next_state: Option<&[Option<Value>]>,
        in_prime: bool,
    ) -> EvalResult<Value> {
        self.hir.eval_hir(ctx, expr, state, next_state, in_prime)
    }

    fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
        self.hir.eval_assume(ctx, idx)
    }

    fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
        if self.uses_random || !ctx.intern().same_backing(self.fast_ctx.runtime().intern()) {
            return self.hir.generate_init(ctx, init_op);
        }
        let shapes = self.fast_ctx.shapes();
        self.with_workspace(|bump, _storage| {
            let mut out = Vec::new();
            self.fast
                .generate_init_fast(&self.fast_ctx, bump, init_op, &mut |row| {
                    let vals: Vec<Value> = row.iter().map(|v| v.to_value(shapes)).collect();
                    out.push(State(vals.into_boxed_slice()));
                    Ok(true)
                })?;
            Ok(out)
        })
    }

    fn generate_init_expr(&self, ctx: &dyn EvalContext, expr: &HirExpr) -> EvalResult<Vec<State>> {
        if let HirExpr::OpCall { op, args, .. } = expr
            && args.is_empty()
        {
            return self.generate_init(ctx, ctx.resolve_op(*op));
        }
        self.hir.generate_init_expr(ctx, expr)
    }

    fn generate_next(
        &self,
        ctx: &dyn EvalContext,
        next_op: OpId,
        state: &State,
    ) -> EvalResult<Vec<Transition>> {
        if self.uses_random || !ctx.intern().same_backing(self.fast_ctx.runtime().intern()) {
            return self.hir.generate_next(ctx, next_op, state);
        }
        let shapes = self.fast_ctx.shapes();
        self.with_workspace(|bump, storage| {
            let mut cur_av = Vec::with_capacity(state.0.len());
            for v in &state.0 {
                cur_av.push(AVal::from_value(v, shapes, bump)?);
            }
            let mut out = Vec::new();
            let mut cache = storage.session(bump);
            self.fast.generate_next_fast(
                &self.fast_ctx,
                bump,
                &mut cache,
                next_op,
                &cur_av,
                &mut |next_vars, _chg, act_name, act_span| {
                    let vals: Vec<Value> = next_vars.iter().map(|v| v.to_value(shapes)).collect();
                    out.push(Transition {
                        action_name: act_name.map(str::to_owned),
                        span: act_span,
                        state: State(vals.into_boxed_slice()),
                    });
                    Ok(true)
                },
            )?;
            Ok(out)
        })
    }

    fn generate_next_expr(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
    ) -> EvalResult<Vec<Transition>> {
        if let HirExpr::OpCall { op, args, .. } = expr
            && args.is_empty()
        {
            return self.generate_next(ctx, ctx.resolve_op(*op), state);
        }
        self.hir.generate_next_expr(ctx, expr, state)
    }

    fn check_enabled(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
    ) -> EvalResult<bool> {
        self.hir.check_enabled(ctx, expr, state)
    }

    fn eval_action_bool(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
        next_state: &State,
    ) -> EvalResult<bool> {
        self.hir.eval_action_bool(ctx, expr, state, next_state)
    }
}
