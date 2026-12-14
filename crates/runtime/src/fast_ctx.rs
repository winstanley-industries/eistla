//! Fast arena evaluation context (`FastEvalCtx`), per-state memoization
//! (`StateCache` / `StateCacheStorage`), and the [`FastSpecEvaluator`] trait.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use eistla_ir::{
    AVal, Binder, BinderPattern, Bump, CfgFile, CompiledSpec, ConstId, EvalContext, EvalError,
    EvalErrorKind, EvalResult, ExternId, FrozenArena, HirExpr, InternTable, LocalId, OpBody, OpId,
    OpLevel, ShapeTable, Span, SpecEvaluator, State, StrId, Transition, Value,
    current_max_set_size, current_tlc_terse, expr_contains_temporal, write_tlc_user_output,
};

use crate::eval::{
    HirEvaluator, RuntimeContext, SetPredCapture, compute_side_effect_ops, spec_uses_random_element,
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

enum FastRuntimeRef<'ctx> {
    Borrowed(&'ctx RuntimeContext),
    Owned(RuntimeContext),
}

impl FastRuntimeRef<'_> {
    #[inline]
    fn get(&self) -> &RuntimeContext {
        match self {
            Self::Borrowed(r) => r,
            Self::Owned(r) => r,
        }
    }
}

impl std::ops::Deref for FastRuntimeRef<'_> {
    type Target = RuntimeContext;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.get()
    }
}

/// Evaluation context for [`FastSpecEvaluator`] and [`crate::fast_bfs::run_fast_bfs`].
///
/// Pre-converts `.cfg` constants, extern values, and zero-ary constant operators into
/// immortal [`AVal`]s backed by a single [`FrozenArena`], initializes lock-free
/// [`ShapeTable`] offsets from compiled static record shapes, and precomputes per-operator
/// memoization eligibility flags.
pub struct FastEvalCtx<'ctx> {
    runtime: FastRuntimeRef<'ctx>,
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
        Self::new_inner(FastRuntimeRef::Borrowed(runtime), static_shapes)
    }

    /// Builds an owned `'static` [`FastEvalCtx`] by cloning the [`RuntimeContext`] handle.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if converting any precomputed constant/extern value fails.
    pub fn new_owned(
        runtime: RuntimeContext,
        static_shapes: &[&[StrId]],
    ) -> EvalResult<FastEvalCtx<'static>> {
        FastEvalCtx::new_inner(FastRuntimeRef::Owned(runtime), static_shapes)
    }

    fn new_inner(
        runtime_ref: FastRuntimeRef<'ctx>,
        static_shapes: &[&[StrId]],
    ) -> EvalResult<Self> {
        let runtime = runtime_ref.get();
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
        let cached_const_ops = runtime
            .cached_const_ops_iter()
            .map(|item| match item {
                Some(v) => Ok(Some(
                    AVal::from_value(v, &shapes, &immortal_bump)?.raw_parts(),
                )),
                None => Ok(None),
            })
            .collect::<EvalResult<Vec<_>>>()?;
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
            runtime: runtime_ref,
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
    pub fn runtime(&self) -> &RuntimeContext {
        self.runtime.get()
    }

    /// Compiled specification metadata and HIR.
    #[inline]
    #[must_use]
    pub fn spec(&self) -> &CompiledSpec {
        self.runtime.get().spec()
    }

    /// Intern table shared across state strings and model atoms.
    #[inline]
    #[must_use]
    pub fn intern(&self) -> &InternTable {
        self.runtime.get().intern()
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

    /// Returns the leading implicit parameter count skipped by a `.cfg` `Op <- Wrapper` override.
    #[inline]
    #[must_use]
    pub fn op_override_skip_args(&self, op: OpId) -> usize {
        self.runtime.get().override_skip_args(op)
    }

    /// Returns `true` if `op` has a `.cfg` builtin or constant value override.
    #[inline]
    #[must_use]
    pub fn has_op_special_override(&self, op: OpId) -> bool {
        let rt = self.runtime.get();
        rt.resolve_op_builtin(op).is_some() || rt.const_op_override(op).is_some()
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

    /// Falls back to [`RuntimeContext`] for lazily cached zero-ary constant operators
    /// (such as operators wrapping `JavaTime`) not precomputed before `FastEvalCtx::new`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if converting the cached [`Value`] to [`AVal`] fails.
    #[inline]
    pub fn cached_const_op_aval_runtime<'a>(
        &self,
        op: OpId,
        bump: &'a Bump,
    ) -> EvalResult<Option<AVal<'a>>> {
        use eistla_ir::EvalContext as _;
        if let Some(val) = self.runtime.cached_const_op(op) {
            return AVal::from_value(val, &self.shapes, bump).map(Some);
        }
        Ok(None)
    }

    /// Lazily caches `val` in [`RuntimeContext`] if `op` is an eligible zero-ary constant
    /// operator, returning the canonical [`AVal`] stored in the context.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if converting the canonical cached [`Value`] to [`AVal`] fails.
    #[inline]
    pub fn cache_const_op_aval<'a>(
        &self,
        op: OpId,
        val: AVal<'a>,
        bump: &'a Bump,
    ) -> EvalResult<AVal<'a>> {
        use eistla_ir::EvalContext as _;
        let is_eff_const = self.runtime.eff_levels().get(usize::from(op.0)).copied()
            == Some(OpLevel::Constant)
            && self.spec().op(op).params.is_empty();
        if self.runtime.can_cache_const_op(op) {
            let val = val
                .canonicalize_const_op_funcs(bump, &self.shapes, Span::default())
                .unwrap_or(val);
            self.runtime.cache_const_op(op, val.to_value(&self.shapes));
            if let Some(winner) = self.runtime.cached_const_op(op) {
                return AVal::from_value(winner, &self.shapes, bump);
            }
            return Ok(val);
        } else if is_eff_const {
            return Ok(val
                .canonicalize_const_op_funcs(bump, &self.shapes, Span::default())
                .unwrap_or(val));
        }
        Ok(val)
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
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] when `!terse` requires enumerating an infinite set.
    #[inline]
    pub fn eval_print<'a>(&self, out: AVal<'_>, ret: AVal<'a>, span: Span) -> EvalResult<AVal<'a>> {
        let terse = current_tlc_terse();
        let out_s = out.try_format_tla_with_terse(self.intern(), &self.shapes, terse, span)?;
        let ret_s = ret.try_format_tla_with_terse(self.intern(), &self.shapes, terse, span)?;
        write_tlc_user_output(&format!("{out_s}  {ret_s}"));
        Ok(ret)
    }

    /// Implements `TLC!PrintT(out)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] when `!terse` requires enumerating an infinite set.
    #[inline]
    pub fn eval_print_t(&self, out: AVal<'_>, span: Span) -> EvalResult<AVal<'static>> {
        let out_s =
            out.try_format_tla_with_terse(self.intern(), &self.shapes, current_tlc_terse(), span)?;
        write_tlc_user_output(&out_s);
        Ok(AVal::bool_val(true))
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
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::InfiniteSet`] when `!terse` requires enumerating an infinite set.
    #[inline]
    pub fn eval_to_string(&self, val: AVal<'_>, span: Span) -> EvalResult<AVal<'static>> {
        let formatted =
            val.try_format_tla_with_terse(self.intern(), &self.shapes, current_tlc_terse(), span)?;
        Ok(AVal::str_id(self.intern().intern_str(&formatted)))
    }

    pub fn runtime_ctx(&self) -> &RuntimeContext {
        self.runtime.get()
    }

    /// Implements `TLC!TLCGet(reg)` for integer and string keys.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if key is invalid or uninitialized.
    #[inline]
    pub fn eval_tlc_get<'a>(
        &self,
        reg: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        self.eval_tlc_get_with_prime(reg, false, bump, span)
    }

    /// Implements `TLC!TLCGet(reg)` with prime context (`TLCGet("action")'`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if key is invalid or uninitialized.
    #[inline]
    pub fn eval_tlc_get_with_prime<'a>(
        &self,
        reg: AVal<'_>,
        in_prime: bool,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        use eistla_ir::EvalContext as _;
        let val = match reg.to_value(&self.shapes) {
            Value::Int(reg_i) => self.runtime.tlc_get(reg_i, span)?,
            Value::Str(sid) => {
                let k = self.intern().get_str(sid);
                self.runtime.tlc_get_str_with_prime(&k, in_prime, span)?
            }
            _ => {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "TLCGet argument must be an integer or string".to_owned(),
                    },
                    span,
                ));
            }
        };
        AVal::from_value(&val, &self.shapes, bump)
    }

    /// Implements `TLC!TLCSet(reg, val)` for integer and string keys.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if key is invalid.
    #[inline]
    pub fn eval_tlc_set(
        &self,
        reg: AVal<'_>,
        val: AVal<'_>,
        span: Span,
    ) -> EvalResult<AVal<'static>> {
        use eistla_ir::EvalContext as _;
        match reg.to_value(&self.shapes) {
            Value::Int(reg_i) => {
                let _ = self
                    .runtime
                    .tlc_set(reg_i, val.to_value(&self.shapes), span)?;
                Ok(AVal::bool_val(true))
            }
            Value::Str(sid) => {
                let k = self.intern().get_str(sid);
                let _ = self
                    .runtime
                    .tlc_set_str(&k, val.to_value(&self.shapes), span)?;
                Ok(AVal::bool_val(true))
            }
            _ => Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "TLCSet first argument must be an integer or string".to_owned(),
                },
                span,
            )),
        }
    }

    /// Implements `TLC!JavaTime`.
    #[inline]
    #[must_use]
    pub fn eval_java_time(&self) -> i64 {
        use eistla_ir::EvalContext as _;
        self.runtime.java_time()
    }

    /// Implements `TLCExt!TLCFP(v)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `v` contains an unenumerable infinite set.
    #[inline]
    pub fn eval_tlc_fp(&self, val: AVal<'_>, span: Span) -> EvalResult<i64> {
        use eistla_ir::EvalContext as _;
        let v = val.to_value(&self.shapes);
        self.runtime.tlc_fp(&v, span)
    }

    /// Implements `Toolbox!_TEPosition`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `_TETrace` was not overridden via `.cfg`.
    #[inline]
    pub fn eval_toolbox_te_position(&self, span: Span) -> EvalResult<i64> {
        let trace_len =
            crate::eval::eval_te_trace_len(&self.runtime.spec_arc(), self.runtime(), span)?;
        let level = crate::eval::current_tlc_level();
        Ok(if level >= trace_len {
            trace_len
        } else {
            level.saturating_add(1)
        })
    }

    /// Implements `Randomization!RandomSubset(k, S)` in O(k) without enumerating `S`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] on invalid `k`, non-set, or infinite `S`.
    pub fn eval_random_subset<'a>(
        &self,
        k_val: AVal<'_>,
        set: AVal<'a>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let k = k_val.as_int(span)?;
        if k < 0 {
            return Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "RandomSubset requires k >= 0".to_owned(),
                },
                span,
            ));
        }
        let n = set.exact_cardinality_u128(&self.shapes, bump, span)?;
        if k == 0 {
            return Ok(AVal::empty_set());
        }
        let ku = u128::from(k.cast_unsigned());
        if ku >= n {
            return Ok(set);
        }
        let k_usize = usize::try_from(k).map_err(|_| {
            EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "RandomSubset size exceeds addressable limit".to_owned(),
                },
                span,
            )
        })?;
        let max_card = current_max_set_size();
        if k_usize > max_card {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: format!("RandomSubset result exceeds maximum set size (>{max_card})"),
                },
                span,
            ));
        }
        let mut rng = || self.runtime.next_rng_u64();
        let mut chosen_indices = std::collections::HashSet::with_capacity(k_usize);
        for i in (n - ku)..n {
            let t = eistla_ir::value::rand_u128_below(&mut rng, i + 1);
            if !chosen_indices.insert(t) {
                chosen_indices.insert(i);
            }
        }
        let mut items = Vec::with_capacity(k_usize);
        for idx in chosen_indices {
            items.push(set.ith_element(idx, &self.shapes, bump, span)?);
        }
        AVal::make_set(&items, &self.shapes, bump, span)
    }

    /// Evaluates `Randomization!RandomSetOfSubsets(k, n, S)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] on type error or invalid subset parameters.
    pub fn eval_random_set_of_subsets<'a>(
        &self,
        k_val: AVal<'_>,
        n_val: AVal<'_>,
        set: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::eval::eval_random_set_of_subsets(
            self.runtime(),
            &k_val.to_value(&self.shapes),
            &n_val.to_value(&self.shapes),
            &set.to_value(&self.shapes),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Randomization!TestRandomSetOfSubsets(k, n, S)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] on type error or invalid subset parameters.
    pub fn eval_test_random_set_of_subsets<'a>(
        &self,
        k_val: AVal<'_>,
        n_val: AVal<'_>,
        set: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::eval::eval_test_random_set_of_subsets(
            self.runtime(),
            &k_val.to_value(&self.shapes),
            &n_val.to_value(&self.shapes),
            &set.to_value(&self.shapes),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `TransitiveClosure!Warshall(R)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `rel` is not a set of 2-tuples or cannot be enumerated.
    pub fn eval_warshall<'a>(
        &self,
        rel: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::eval::eval_warshall(&rel.to_value(&self.shapes), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `SequencesExt!Cons(elt, seq)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `seq` is not a sequence.
    pub fn eval_cons<'a>(
        &self,
        elt: AVal<'a>,
        seq: AVal<'a>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let items = seq.as_seq(span)?;
        let mut out = Vec::with_capacity(items.len() + 1);
        out.push(elt);
        out.extend_from_slice(items);
        Ok(AVal::make_seq(&out, bump))
    }

    /// Evaluates `SequencesExt!InsertAt(seq, idx, elt)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] on non-sequence, non-integer index, or out-of-bounds index.
    pub fn eval_insert_at<'a>(
        &self,
        seq: AVal<'a>,
        idx: AVal<'_>,
        elt: AVal<'a>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let items = seq.as_seq(span)?;
        let pos_i = idx.as_int(span)?;
        let max_idx = i64::try_from(items.len() + 1).unwrap_or(i64::MAX);
        if pos_i < 1 || pos_i > max_idx {
            return Err(EvalError::new(
                EvalErrorKind::IndexOutOfBounds {
                    index: pos_i,
                    len: items.len(),
                },
                span,
            ));
        }
        let pos = usize::try_from(pos_i - 1).unwrap_or(0);
        let mut out = Vec::with_capacity(items.len() + 1);
        out.extend_from_slice(&items[..pos]);
        out.push(elt);
        out.extend_from_slice(&items[pos..]);
        Ok(AVal::make_seq(&out, bump))
    }

    /// Evaluates `SequencesExt!SelectInSeq(seq, pred)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `seq` is not a sequence or `pred` fails.
    pub fn eval_select_in_seq<'a>(
        &self,
        seq: AVal<'a>,
        span: Span,
        mut pred: impl FnMut(AVal<'a>) -> EvalResult<bool>,
    ) -> EvalResult<i64> {
        let items = seq.as_seq(span)?;
        for (i, &item) in items.iter().enumerate() {
            if pred(item)? {
                return Ok(i64::try_from(i + 1).unwrap_or(i64::MAX));
            }
        }
        Ok(0)
    }

    /// Evaluates `Bags!IsABag(val)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if a lazy function cannot be materialized.
    pub fn eval_is_a_bag(&self, val: AVal<'_>, span: Span) -> EvalResult<bool> {
        crate::eval::value_is_a_bag(&val.to_value(&self.shapes), span)
    }

    /// Evaluates `Bags!BagToSet(bag)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `val` is not a bag.
    pub fn eval_bag_to_set<'a>(
        &self,
        val: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::eval::bag_to_set(&val.to_value(&self.shapes), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Bags!SetToBag(set)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `val` is not a finite set.
    pub fn eval_set_to_bag<'a>(
        &self,
        val: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::eval::set_to_bag(&val.to_value(&self.shapes), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Bags!BagIn(elem, bag)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `bag` is not a bag or equality fails.
    pub fn eval_bag_in(&self, elem: AVal<'_>, bag: AVal<'_>, span: Span) -> EvalResult<bool> {
        let res = crate::eval::bag_in(
            &elem.to_value(&self.shapes),
            &bag.to_value(&self.shapes),
            span,
        )?;
        Ok(matches!(res, Value::Bool(true)))
    }

    /// Evaluates `Bags!CopiesIn(elem, bag)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `bag` is not a function/bag or equality fails.
    pub fn eval_copies_in<'a>(
        &self,
        elem: AVal<'_>,
        bag: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::eval::copies_in(
            &elem.to_value(&self.shapes),
            &bag.to_value(&self.shapes),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Bags!(+)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not bags or counts overflow.
    pub fn eval_bag_add<'a>(
        &self,
        lhs: AVal<'_>,
        rhs: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::eval::bag_add(
            &lhs.to_value(&self.shapes),
            &rhs.to_value(&self.shapes),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Bags!(-)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not bags.
    pub fn eval_bag_sub<'a>(
        &self,
        lhs: AVal<'_>,
        rhs: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::eval::bag_sub(
            &lhs.to_value(&self.shapes),
            &rhs.to_value(&self.shapes),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Bags!\sqsubseteq`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands are not bags.
    pub fn eval_bag_leq(&self, lhs: AVal<'_>, rhs: AVal<'_>, span: Span) -> EvalResult<bool> {
        crate::eval::bag_leq(
            &lhs.to_value(&self.shapes),
            &rhs.to_value(&self.shapes),
            span,
        )
    }

    /// Evaluates `Bags!BagUnion(S)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `set` is not a finite set of bags.
    pub fn eval_bag_union<'a>(
        &self,
        set: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::eval::bag_union(&set.to_value(&self.shapes), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Bags!SubBag(B)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `bag` is not a bag or result exceeds enumeration limit.
    pub fn eval_sub_bag<'a>(
        &self,
        bag: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::eval::sub_bag(&bag.to_value(&self.shapes), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Bags!BagCardinality(B)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `bag` is not a bag or cardinality overflows.
    pub fn eval_bag_cardinality(&self, bag: AVal<'_>, span: Span) -> EvalResult<i64> {
        crate::eval::bag_cardinality(&bag.to_value(&self.shapes), span)
    }

    /// Evaluates `Bags!BagOfAll(F, B)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `bag` is not a bag or `f` fails.
    pub fn eval_bag_of_all<'a>(
        &self,
        bag: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        mut f: impl FnMut(AVal<'a>) -> EvalResult<AVal<'a>>,
    ) -> EvalResult<AVal<'a>> {
        let entries = crate::eval::value_to_raw_func_entries(&bag.to_value(&self.shapes), span)?;
        if entries.is_empty() {
            return Ok(AVal::empty_seq());
        }
        let mut acc: Vec<(Value, Value)> = Vec::new();
        for (k, val) in entries {
            let ka = AVal::from_value(&k, &self.shapes, bump)?;
            let mapped = f(ka)?;
            crate::eval::bag_raw_acc_insert(
                &mut acc,
                mapped.to_value(&self.shapes),
                val,
                span,
                "BagOfAll",
            )?;
        }
        let res = Value::make_func(acc, span)?;
        AVal::from_value(&res, &self.shapes, bump)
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
        set.random_element_with(
            &mut || self.runtime.next_rng_u64(),
            &self.shapes,
            bump,
            span,
        )
    }

    /// Evaluates `Folds!MapThenFoldSet`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `set` is unenumerable or any callback fails.
    pub fn eval_map_then_fold_set<'a>(
        &self,
        base: AVal<'a>,
        set: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        mut dispatch: impl FnMut(u8, AVal<'a>, Option<AVal<'a>>) -> EvalResult<AVal<'a>>,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::map_then_fold_set(
            base.to_value(&self.shapes),
            &set.to_value(&self.shapes),
            self.intern(),
            span,
            |which, a, b| {
                let aa = AVal::from_value(&a, &self.shapes, bump)?;
                let bb = match b {
                    Some(bv) => Some(AVal::from_value(&bv, &self.shapes, bump)?),
                    None => None,
                };
                Ok(dispatch(which, aa, bb)?.to_value(&self.shapes))
            },
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `FiniteSetsExt!FoldSet`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `set` is unenumerable or `op` fails.
    pub fn eval_fold_set<'a>(
        &self,
        base: AVal<'a>,
        set: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        mut op: impl FnMut(AVal<'a>, AVal<'a>) -> EvalResult<AVal<'a>>,
    ) -> EvalResult<AVal<'a>> {
        let mut acc = base;
        set.for_each_elem(&self.shapes, bump, span, |el| {
            acc = op(el, acc)?;
            Ok(true)
        })?;
        Ok(acc)
    }

    /// Evaluates `FiniteSetsExt!Quantify` in streaming fashion.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `set` is unenumerable, `pred` fails, or count overflows.
    pub fn eval_quantify<'a>(
        &self,
        set: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        mut pred: impl FnMut(AVal<'a>) -> EvalResult<bool>,
    ) -> EvalResult<i64> {
        let mut count = 0i64;
        set.for_each_elem(&self.shapes, bump, span, |el| {
            if pred(el)? {
                count = count.checked_add(1).ok_or_else(|| {
                    EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "Quantify count overflow".to_owned(),
                        },
                        span,
                    )
                })?;
            }
            Ok(true)
        })?;
        Ok(count)
    }

    /// Evaluates `FiniteSetsExt!kSubset`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `k` is not an integer or `set` is unenumerable.
    pub fn eval_k_subset<'a>(
        &self,
        k: AVal<'_>,
        set: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res =
            crate::m2_2_1::k_subset(&k.to_value(&self.shapes), &set.to_value(&self.shapes), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `FiniteSetsExt!ChooseUnique`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `set` is unenumerable or 0 or >1 elements satisfy `pred`.
    pub fn eval_choose_unique<'a>(
        &self,
        set: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        mut pred: impl FnMut(AVal<'a>) -> EvalResult<bool>,
    ) -> EvalResult<AVal<'a>> {
        let mut found: Option<AVal<'a>> = None;
        set.for_each_elem(&self.shapes, bump, span, |el| {
            if pred(el)? {
                if found.is_some() {
                    return Err(EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "ChooseUnique failed: multiple elements satisfy predicate"
                                .to_owned(),
                        },
                        span,
                    ));
                }
                found = Some(el);
            }
            Ok(true)
        })?;
        found.ok_or_else(|| {
            EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "ChooseUnique failed: no element in set satisfies predicate"
                        .to_owned(),
                },
                span,
            )
        })
    }

    /// Evaluates `BagsExt!FoldBag`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `bag` is invalid or `op` fails.
    pub fn eval_fold_bag<'a>(
        &self,
        base: AVal<'a>,
        bag: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        mut op: impl FnMut(AVal<'a>, AVal<'a>) -> EvalResult<AVal<'a>>,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::fold_bag(
            base.to_value(&self.shapes),
            &bag.to_value(&self.shapes),
            self.intern(),
            span,
            |a, b| {
                let aa = AVal::from_value(&a, &self.shapes, bump)?;
                let ba = AVal::from_value(&b, &self.shapes, bump)?;
                Ok(op(aa, ba)?.to_value(&self.shapes))
            },
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `BagsExt!MapThenFoldBag`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `bag` is invalid or any callback fails.
    pub fn eval_map_then_fold_bag<'a>(
        &self,
        base: AVal<'a>,
        bag: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        mut dispatch: impl FnMut(u8, AVal<'a>, Option<AVal<'a>>) -> EvalResult<AVal<'a>>,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::map_then_fold_bag(
            base.to_value(&self.shapes),
            &bag.to_value(&self.shapes),
            span,
            |which, a, b| {
                let aa = AVal::from_value(&a, &self.shapes, bump)?;
                let bb = match b {
                    Some(bv) => Some(AVal::from_value(&bv, &self.shapes, bump)?),
                    None => None,
                };
                Ok(dispatch(which, aa, bb)?.to_value(&self.shapes))
            },
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Functions!IsInjective`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `val` is not a function-like value.
    pub fn eval_is_injective(&self, val: AVal<'_>, span: Span) -> EvalResult<bool> {
        let res = crate::m2_2_1::is_injective(&val.to_value(&self.shapes), self.intern(), span)?;
        Ok(matches!(res, Value::Bool(true)))
    }

    /// Evaluates `Functions!AntiFunction`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `val` is not a function-like value.
    pub fn eval_anti_function<'a>(
        &self,
        val: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::anti_function(&val.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Functions!FoldFunction`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `fun` is not a function or `op` fails.
    pub fn eval_fold_function<'a>(
        &self,
        base: AVal<'a>,
        fun: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        mut op: impl FnMut(AVal<'a>, AVal<'a>) -> EvalResult<AVal<'a>>,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::fold_function(
            base.to_value(&self.shapes),
            &fun.to_value(&self.shapes),
            self.intern(),
            span,
            |a, b| {
                let aa = AVal::from_value(&a, &self.shapes, bump)?;
                let ba = AVal::from_value(&b, &self.shapes, bump)?;
                Ok(op(aa, ba)?.to_value(&self.shapes))
            },
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Functions!FoldFunctionOnSet`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `fun`/`set` is invalid or `op` fails.
    pub fn eval_fold_function_on_set<'a>(
        &self,
        base: AVal<'a>,
        fun: AVal<'a>,
        set: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        mut op: impl FnMut(AVal<'a>, AVal<'a>) -> EvalResult<AVal<'a>>,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::fold_function_on_set(
            base.to_value(&self.shapes),
            &fun.to_value(&self.shapes),
            &set.to_value(&self.shapes),
            self.intern(),
            span,
            |a, b| {
                let aa = AVal::from_value(&a, &self.shapes, bump)?;
                let ba = AVal::from_value(&b, &self.shapes, bump)?;
                Ok(op(aa, ba)?.to_value(&self.shapes))
            },
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `SequencesExt!SetToSeq`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `set` is unenumerable.
    pub fn eval_set_to_seq<'a>(
        &self,
        set: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::set_to_seq(&set.to_value(&self.shapes), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `SequencesExt!SetToSeqs`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `set` is unenumerable or exceeds permutation limits.
    pub fn eval_set_to_seqs<'a>(
        &self,
        set: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::set_to_seqs(&set.to_value(&self.shapes), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `SequencesExt!Contains`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `seq` is not a sequence or comparison fails.
    pub fn eval_contains(&self, seq: AVal<'_>, elt: AVal<'_>, span: Span) -> EvalResult<bool> {
        let items = seq.as_seq(span)?;
        for &item in items {
            if item.tla_eq(elt, &self.shapes, span)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Evaluates `SequencesExt!SelectInSubSeq`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if bounds are invalid (`from <= to`) or predicate fails.
    pub fn eval_select_in_subseq<'a>(
        &self,
        seq: AVal<'a>,
        from: AVal<'_>,
        to: AVal<'_>,
        span: Span,
        mut pred: impl FnMut(AVal<'a>) -> EvalResult<bool>,
    ) -> EvalResult<i64> {
        let items = seq.as_seq(span)?;
        let from_i = from.as_int(span)?;
        let to_i = to.as_int(span)?;
        if from_i > to_i {
            return Ok(0);
        }
        let len_i = i64::try_from(items.len()).unwrap_or(i64::MAX);
        if from_i < 1 || to_i > len_i {
            return Err(EvalError::new(
                EvalErrorKind::IndexOutOfBounds {
                    index: if from_i < 1 { from_i } else { to_i },
                    len: items.len(),
                },
                span,
            ));
        }
        let start = usize::try_from(from_i - 1).unwrap_or(0);
        let end = usize::try_from(to_i).unwrap_or(items.len());
        for (offset, &item) in items[start..end].iter().enumerate() {
            if pred(item)? {
                return Ok(i64::try_from(start + offset + 1).unwrap_or(i64::MAX));
            }
        }
        Ok(0)
    }

    /// Evaluates `SequencesExt!SelectLastInSeq`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `seq` is not a sequence or predicate fails.
    pub fn eval_select_last_in_seq<'a>(
        &self,
        seq: AVal<'a>,
        span: Span,
        mut pred: impl FnMut(AVal<'a>) -> EvalResult<bool>,
    ) -> EvalResult<i64> {
        let items = seq.as_seq(span)?;
        for (i, &item) in items.iter().enumerate().rev() {
            if pred(item)? {
                return Ok(i64::try_from(i + 1).unwrap_or(i64::MAX));
            }
        }
        Ok(0)
    }

    /// Evaluates `SequencesExt!SelectLastInSubSeq`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if bounds are invalid (`from <= to`) or predicate fails.
    pub fn eval_select_last_in_subseq<'a>(
        &self,
        seq: AVal<'a>,
        from: AVal<'_>,
        to: AVal<'_>,
        span: Span,
        mut pred: impl FnMut(AVal<'a>) -> EvalResult<bool>,
    ) -> EvalResult<i64> {
        let items = seq.as_seq(span)?;
        let from_i = from.as_int(span)?;
        let to_i = to.as_int(span)?;
        if from_i > to_i {
            return Ok(0);
        }
        let len_i = i64::try_from(items.len()).unwrap_or(i64::MAX);
        if from_i < 1 || to_i > len_i {
            return Err(EvalError::new(
                EvalErrorKind::IndexOutOfBounds {
                    index: if from_i < 1 { from_i } else { to_i },
                    len: items.len(),
                },
                span,
            ));
        }
        let start = usize::try_from(from_i - 1).unwrap_or(0);
        let end = usize::try_from(to_i).unwrap_or(items.len());
        for (offset, &item) in items[start..end].iter().enumerate().rev() {
            if pred(item)? {
                return Ok(i64::try_from(start + offset + 1).unwrap_or(i64::MAX));
            }
        }
        Ok(0)
    }

    /// Evaluates `SequencesExt!RemoveFirst`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `seq` is not a sequence or comparison fails.
    pub fn eval_remove_first<'a>(
        &self,
        seq: AVal<'a>,
        elt: AVal<'a>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let items = seq.as_seq(span)?;
        for (i, &item) in items.iter().enumerate() {
            if item.tla_eq(elt, &self.shapes, span)? {
                let mut out = Vec::with_capacity(items.len() - 1);
                out.extend_from_slice(&items[..i]);
                out.extend_from_slice(&items[i + 1..]);
                return Ok(AVal::make_seq(&out, bump));
            }
        }
        Ok(seq)
    }

    /// Evaluates `SequencesExt!RemoveFirstMatch`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `seq` is not a sequence or predicate fails.
    pub fn eval_remove_first_match<'a>(
        &self,
        seq: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        mut pred: impl FnMut(AVal<'a>) -> EvalResult<bool>,
    ) -> EvalResult<AVal<'a>> {
        let items = seq.as_seq(span)?;
        for (i, &item) in items.iter().enumerate() {
            if pred(item)? {
                let mut out = Vec::with_capacity(items.len() - 1);
                out.extend_from_slice(&items[..i]);
                out.extend_from_slice(&items[i + 1..]);
                return Ok(AVal::make_seq(&out, bump));
            }
        }
        Ok(seq)
    }

    /// Evaluates `SequencesExt!IsPrefix` / `IsStrictPrefix` / `IsSuffix` / `IsStrictSuffix`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if operands have mismatched or invalid types.
    pub fn eval_seq_affix(
        &self,
        s: AVal<'_>,
        t: AVal<'_>,
        is_suffix: bool,
        strict: bool,
        span: Span,
    ) -> EvalResult<bool> {
        let res = crate::m2_2_1::seq_or_str_affix(
            &s.to_value(&self.shapes),
            &t.to_value(&self.shapes),
            self.intern(),
            is_suffix,
            strict,
            span,
        )?;
        Ok(matches!(res, Value::Bool(true)))
    }

    /// Evaluates `SequencesExt!LongestCommonPrefix`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `set` is empty, unenumerable, or has mismatched types.
    pub fn eval_longest_common_prefix<'a>(
        &self,
        set: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res =
            crate::m2_2_1::longest_common_prefix(&set.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `SequencesExt!Suffixes`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `val` is not a sequence or string.
    pub fn eval_suffixes<'a>(
        &self,
        val: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::suffixes(&val.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `SequencesExt!AllSubSeqs`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `val` is not a sequence or string.
    pub fn eval_all_subseqs<'a>(
        &self,
        val: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::all_subseqs(&val.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `SequencesExt!FoldSeq`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `seq` is invalid or `op` fails.
    pub fn eval_fold_seq<'a>(
        &self,
        base: AVal<'a>,
        seq: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        mut op: impl FnMut(AVal<'a>, AVal<'a>) -> EvalResult<AVal<'a>>,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::fold_seq(
            base.to_value(&self.shapes),
            &seq.to_value(&self.shapes),
            self.intern(),
            span,
            |a, b| {
                let aa = AVal::from_value(&a, &self.shapes, bump)?;
                let ba = AVal::from_value(&b, &self.shapes, bump)?;
                Ok(op(aa, ba)?.to_value(&self.shapes))
            },
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `SequencesExt!FoldLeft`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `seq` is not a sequence or `op` fails.
    pub fn eval_fold_left<'a>(
        &self,
        base: AVal<'a>,
        seq: AVal<'a>,
        span: Span,
        mut op: impl FnMut(AVal<'a>, AVal<'a>) -> EvalResult<AVal<'a>>,
    ) -> EvalResult<AVal<'a>> {
        let Ok(items) = seq.as_seq(span) else {
            return Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: format!(
                        "The third argument of FoldLeft should be a sequence, but instead it is:\n{}",
                        seq.to_value(&self.shapes).format_tla(self.intern())
                    ),
                },
                span,
            ));
        };
        let mut acc = base;
        for &item in items {
            acc = op(acc, item)?;
        }
        Ok(acc)
    }

    /// Evaluates `SequencesExt!FoldRight`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `seq` is not a sequence or `op` fails.
    pub fn eval_fold_right<'a>(
        &self,
        seq: AVal<'a>,
        base: AVal<'a>,
        span: Span,
        mut op: impl FnMut(AVal<'a>, AVal<'a>) -> EvalResult<AVal<'a>>,
    ) -> EvalResult<AVal<'a>> {
        let Ok(items) = seq.as_seq(span) else {
            return Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: format!(
                        "The second argument of FoldRight should be a sequence, but instead it is:\n{}",
                        seq.to_value(&self.shapes).format_tla(self.intern())
                    ),
                },
                span,
            ));
        };
        let mut acc = base;
        for &item in items.iter().rev() {
            acc = op(item, acc)?;
        }
        Ok(acc)
    }

    /// Evaluates `SequencesExt!FoldLeftDomain`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `seq` is not a sequence or `op` fails.
    pub fn eval_fold_left_domain<'a>(
        &self,
        base: AVal<'a>,
        seq: AVal<'a>,
        span: Span,
        mut op: impl FnMut(AVal<'a>, AVal<'a>) -> EvalResult<AVal<'a>>,
    ) -> EvalResult<AVal<'a>> {
        let items = seq.as_seq(span)?;
        let mut acc = base;
        for i in 1..=items.len() {
            let idx = i64::try_from(i).unwrap_or(i64::MAX);
            acc = op(acc, AVal::int(idx))?;
        }
        Ok(acc)
    }

    /// Evaluates `SequencesExt!FoldRightDomain`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `seq` is not a sequence or `op` fails.
    pub fn eval_fold_right_domain<'a>(
        &self,
        seq: AVal<'a>,
        base: AVal<'a>,
        span: Span,
        mut op: impl FnMut(AVal<'a>, AVal<'a>) -> EvalResult<AVal<'a>>,
    ) -> EvalResult<AVal<'a>> {
        let items = seq.as_seq(span)?;
        let mut acc = base;
        for i in (1..=items.len()).rev() {
            let idx = i64::try_from(i).unwrap_or(i64::MAX);
            acc = op(AVal::int(idx), acc)?;
        }
        Ok(acc)
    }

    /// Evaluates `SequencesExt!ReplaceFirstSubSeq`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if arguments have invalid or mismatched types.
    pub fn eval_replace_first_subseq<'a>(
        &self,
        r: AVal<'_>,
        s: AVal<'_>,
        t: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::replace_first_subseq(
            &r.to_value(&self.shapes),
            &s.to_value(&self.shapes),
            &t.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `SequencesExt!ReplaceAllSubSeqs`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if arguments have invalid or mismatched types.
    pub fn eval_replace_all_subseqs<'a>(
        &self,
        r: AVal<'_>,
        s: AVal<'_>,
        t: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::replace_all_subseqs(
            &r.to_value(&self.shapes),
            &s.to_value(&self.shapes),
            &t.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Relation!TransitiveClosure`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `rel` is not a boolean relation or `set` is unenumerable.
    pub fn eval_relation_transitive_closure<'a>(
        &self,
        rel: AVal<'_>,
        set: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::relation_transitive_closure(
            &rel.to_value(&self.shapes),
            &set.to_value(&self.shapes),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Bitwise!&`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if either operand is not a non-negative integer.
    pub fn eval_bitwise_and(&self, a: AVal<'_>, b: AVal<'_>, span: Span) -> EvalResult<i64> {
        crate::m2_2_1::bitwise_and_i64(a.as_int(span)?, b.as_int(span)?, span)
    }

    /// Evaluates `Bitwise!|`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if either operand is not a non-negative integer.
    pub fn eval_bitwise_or(&self, a: AVal<'_>, b: AVal<'_>, span: Span) -> EvalResult<i64> {
        crate::m2_2_1::bitwise_or_i64(a.as_int(span)?, b.as_int(span)?, span)
    }

    /// Evaluates `Bitwise!^^`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if either operand is not a non-negative integer.
    pub fn eval_bitwise_xor(&self, a: AVal<'_>, b: AVal<'_>, span: Span) -> EvalResult<i64> {
        crate::m2_2_1::bitwise_xor_i64(a.as_int(span)?, b.as_int(span)?, span)
    }

    /// Evaluates `Bitwise!Not`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `a` is not a non-negative integer.
    pub fn eval_bitwise_not(&self, a: AVal<'_>, span: Span) -> EvalResult<i64> {
        crate::m2_2_1::bitwise_not_i64(a.as_int(span)?, span)
    }

    /// Evaluates `Bitwise!shiftR`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `n` or `pos` is not a non-negative integer.
    pub fn eval_bitwise_shiftr(&self, n: AVal<'_>, pos: AVal<'_>, span: Span) -> EvalResult<i64> {
        crate::m2_2_1::bitwise_shiftr_i64(n.as_int(span)?, pos.as_int(span)?, span)
    }

    /// Evaluates `Combinatorics!choose`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `n` or `k` is negative/non-integer or result overflows.
    pub fn eval_combinatorics_choose(
        &self,
        n: AVal<'_>,
        k: AVal<'_>,
        span: Span,
    ) -> EvalResult<i64> {
        crate::m2_2_1::combinatorics_choose_i64(n.as_int(span)?, k.as_int(span)?, span)
    }

    /// Evaluates `DyadicRationals!Reduce`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `p` is not a valid rational record.
    pub fn eval_dyadic_reduce<'a>(
        &self,
        p: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::dyadic_reduce(&p.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `VectorClocks!CausalOrder`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `log` is not a sequence or callbacks/clocks are invalid.
    pub fn eval_causal_order<'a>(
        &self,
        log: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        mut dispatch: impl FnMut(u8, AVal<'a>) -> EvalResult<AVal<'a>>,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::causal_order(&log.to_value(&self.shapes), span, |which, a| {
            let aa = AVal::from_value(&a, &self.shapes, bump)?;
            Ok(dispatch(which, aa)?.to_value(&self.shapes))
        })?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Graphs!SimplePath`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `graph` is not a valid graph record.
    pub fn eval_graphs_simple_path<'a>(
        &self,
        graph: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res =
            crate::m2_2_1::graphs_simple_path(&graph.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Graphs!AreConnectedIn`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `graph` is not a valid graph record.
    pub fn eval_graphs_are_connected_in(
        &self,
        m: AVal<'_>,
        n: AVal<'_>,
        graph: AVal<'_>,
        span: Span,
    ) -> EvalResult<bool> {
        let res = crate::m2_2_1::graphs_are_connected_in(
            &m.to_value(&self.shapes),
            &n.to_value(&self.shapes),
            &graph.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        Ok(matches!(res, Value::Bool(true)))
    }

    /// Evaluates `Graphs!IsStronglyConnected`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `graph` is not a valid graph record.
    pub fn eval_graphs_is_strongly_connected(
        &self,
        graph: AVal<'_>,
        span: Span,
    ) -> EvalResult<bool> {
        let res = crate::m2_2_1::graphs_is_strongly_connected(
            &graph.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        Ok(matches!(res, Value::Bool(true)))
    }

    /// Evaluates `UndirectedGraphs!SimplePath`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `graph` is not a valid graph record.
    pub fn eval_undirected_simple_path<'a>(
        &self,
        graph: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::undirected_simple_path(
            &graph.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `UndirectedGraphs!AreConnectedIn`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `graph` is not a valid graph record.
    pub fn eval_undirected_are_connected_in(
        &self,
        m: AVal<'_>,
        n: AVal<'_>,
        graph: AVal<'_>,
        span: Span,
    ) -> EvalResult<bool> {
        let res = crate::m2_2_1::undirected_are_connected_in(
            &m.to_value(&self.shapes),
            &n.to_value(&self.shapes),
            &graph.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        Ok(matches!(res, Value::Bool(true)))
    }

    /// Evaluates `UndirectedGraphs!ConnectedComponents`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `graph` is not a valid graph record.
    pub fn eval_undirected_connected_components<'a>(
        &self,
        graph: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_1::undirected_connected_components(
            &graph.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    // ---- M2.2.2 Built-ins (#11.14–#11.18) ----

    /// Evaluates `TLCExt!AssertEq`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if comparison fails.
    pub fn eval_assert_eq(&self, a: AVal<'_>, b: AVal<'_>, span: Span) -> EvalResult<bool> {
        let res = crate::m2_2_2::assert_eq(
            &a.to_value(&self.shapes),
            &b.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        Ok(matches!(res, Value::Bool(true)))
    }

    /// Evaluates `TLCExt!AssertError`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `expected` is not a string.
    pub fn eval_assert_error<'a>(
        &self,
        expected: AVal<'_>,
        span: Span,
        eval_expr: impl FnOnce() -> EvalResult<AVal<'a>>,
    ) -> EvalResult<bool> {
        let Value::Str(sid) = expected.to_value(&self.shapes) else {
            return Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "AssertError first argument must be a string".to_owned(),
                },
                span,
            ));
        };
        let expected_str = self.intern().get_str(sid);
        match eval_expr() {
            Ok(_) => Ok(false),
            Err(err) => Ok(err.message() == expected_str),
        }
    }

    /// Evaluates `TLCExt!TLCModelValue`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `name` is not a string.
    pub fn eval_tlc_model_value<'a>(
        &self,
        name: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res =
            crate::m2_2_2::tlc_model_value(&name.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `TLCExt!TLCGetOrDefault`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `key` is invalid.
    pub fn eval_tlc_get_or_default<'a>(
        &self,
        key: AVal<'_>,
        default_val: AVal<'_>,
        in_prime: bool,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::tlc_get_or_default(
            self.runtime(),
            &key.to_value(&self.shapes),
            default_val.to_value(&self.shapes),
            in_prime,
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `TLCExt!Trace`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if no trace provider is active or trace reconstruction fails.
    pub fn eval_trace<'a>(&self, bump: &'a Bump, span: Span) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::eval_trace(&self.runtime.spec_arc(), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `TLCExt!ToTrace`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `ce` is not a counterexample record.
    pub fn eval_to_trace<'a>(
        &self,
        ce: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::eval_to_trace(&ce.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `TLCExt!CounterExample`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if counterexample construction fails.
    pub fn eval_counter_example<'a>(&self, bump: &'a Bump, span: Span) -> EvalResult<AVal<'a>> {
        let res =
            crate::m2_2_2::eval_counter_example(&self.runtime.spec_arc(), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `TLCExt!PickSuccessor`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `val` is not a boolean.
    pub fn eval_pick_successor(&self, val: AVal<'_>, span: Span) -> EvalResult<bool> {
        let res = crate::m2_2_2::eval_pick_successor(&val.to_value(&self.shapes), span)?;
        Ok(matches!(res, Value::Bool(true)))
    }

    /// Evaluates `TLCExt!TLCCache` lazily keyed by call site and closure value.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating `eval_expr` fails.
    pub fn eval_tlc_cache<'a>(
        &self,
        closure: AVal<'_>,
        bump: &'a Bump,
        span: Span,
        eval_expr: impl FnOnce() -> EvalResult<AVal<'a>>,
    ) -> EvalResult<AVal<'a>> {
        use eistla_ir::EvalContext as _;
        let closure_val = closure.to_value(&self.shapes);
        let site = (u64::from(span.module.0) << 48)
            ^ (u64::from(span.start_line) << 24)
            ^ (u64::from(span.start_col) << 12)
            ^ u64::from(span.end_col);
        if let Some(cached) = self.runtime.tlc_cache_get(site, &closure_val) {
            return AVal::from_value(&cached, &self.shapes, bump);
        }
        let val = eval_expr()?;
        self.runtime
            .tlc_cache_insert(site, closure_val, val.to_value(&self.shapes));
        Ok(val)
    }

    /// Evaluates `Json!ToJson`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if encoding fails.
    pub fn eval_to_json<'a>(
        &self,
        val: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::to_json(&val.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Json!ToJsonArray`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if encoding fails.
    pub fn eval_to_json_array<'a>(
        &self,
        val: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::to_json_array(&val.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Json!ToJsonObject`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if encoding fails.
    pub fn eval_to_json_object<'a>(
        &self,
        val: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::to_json_object(&val.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Json!JsonSerialize`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if validation, encoding, or file write fails.
    pub fn eval_json_serialize(
        &self,
        path: AVal<'_>,
        val: AVal<'_>,
        span: Span,
    ) -> EvalResult<bool> {
        let res = crate::m2_2_2::json_serialize(
            &path.to_value(&self.shapes),
            &val.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        Ok(matches!(res, Value::Bool(true)))
    }

    /// Evaluates `Json!JsonDeserialize`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if file read or JSON parsing fails.
    pub fn eval_json_deserialize<'a>(
        &self,
        path: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res =
            crate::m2_2_2::json_deserialize(&path.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Json!ndJsonSerialize`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if validation, encoding, or file write fails.
    pub fn eval_ndjson_serialize(
        &self,
        path: AVal<'_>,
        val: AVal<'_>,
        span: Span,
    ) -> EvalResult<bool> {
        let res = crate::m2_2_2::ndjson_serialize(
            &path.to_value(&self.shapes),
            &val.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        Ok(matches!(res, Value::Bool(true)))
    }

    /// Evaluates `Json!ndJsonDeserialize`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if file read or NDJSON parsing fails.
    pub fn eval_ndjson_deserialize<'a>(
        &self,
        path: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res =
            crate::m2_2_2::ndjson_deserialize(&path.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `CBOR!ToCBOR`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if CBOR encoding fails.
    pub fn eval_to_cbor<'a>(
        &self,
        val: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::to_cbor(&val.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `CBOR!FromCBOR`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if CBOR decoding fails.
    pub fn eval_from_cbor<'a>(
        &self,
        val: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::from_cbor(self.runtime(), &val.to_value(&self.shapes), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `CBOR!CBORSerialize`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if CBOR encoding or file write fails.
    pub fn eval_cbor_serialize(
        &self,
        path: AVal<'_>,
        val: AVal<'_>,
        span: Span,
    ) -> EvalResult<bool> {
        let res = crate::m2_2_2::cbor_serialize(
            &path.to_value(&self.shapes),
            &val.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        Ok(matches!(res, Value::Bool(true)))
    }

    /// Evaluates `CBOR!CBORDeserialize`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if file read or CBOR decoding fails.
    pub fn eval_cbor_deserialize<'a>(
        &self,
        path: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res =
            crate::m2_2_2::cbor_deserialize(self.runtime(), &path.to_value(&self.shapes), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `IOUtils!IOSerialize`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if arguments are invalid or file write fails.
    pub fn eval_io_serialize(
        &self,
        val: AVal<'_>,
        path: AVal<'_>,
        compress: AVal<'_>,
        span: Span,
    ) -> EvalResult<bool> {
        let res = crate::m2_2_2::io_serialize(
            &val.to_value(&self.shapes),
            &path.to_value(&self.shapes),
            &compress.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        Ok(matches!(res, Value::Bool(true)))
    }

    /// Evaluates `IOUtils!IODeserialize`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if file read or decoding fails.
    pub fn eval_io_deserialize<'a>(
        &self,
        path: AVal<'_>,
        compress: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::io_deserialize(
            &path.to_value(&self.shapes),
            &compress.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `IOUtils!Serialize`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `dest` is not a string.
    pub fn eval_serialize<'a>(
        &self,
        val: AVal<'_>,
        dest: AVal<'_>,
        opts: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::serialize_with_opts(
            &val.to_value(&self.shapes),
            &dest.to_value(&self.shapes),
            &opts.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `IOUtils!Deserialize`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `src` is not a string.
    pub fn eval_deserialize<'a>(
        &self,
        src: AVal<'_>,
        opts: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::deserialize_with_opts(
            &src.to_value(&self.shapes),
            &opts.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `IOUtils!IOExec`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `cmd` is not a sequence of strings or process spawn fails.
    pub fn eval_io_exec<'a>(
        &self,
        cmd: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::io_exec(&cmd.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `IOUtils!IOEnvExec`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `env` or `cmd` is invalid or process spawn fails.
    pub fn eval_io_env_exec<'a>(
        &self,
        env: AVal<'_>,
        cmd: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::io_env_exec(
            &env.to_value(&self.shapes),
            &cmd.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `IOUtils!IOExecTemplate`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if template expansion or process spawn fails.
    pub fn eval_io_exec_template<'a>(
        &self,
        tmpl: AVal<'_>,
        params: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::io_exec_template(
            &tmpl.to_value(&self.shapes),
            &params.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `IOUtils!IOEnvExecTemplate`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `env`, template expansion, or process spawn fails.
    pub fn eval_io_env_exec_template<'a>(
        &self,
        env: AVal<'_>,
        tmpl: AVal<'_>,
        params: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::io_env_exec_template(
            &env.to_value(&self.shapes),
            &tmpl.to_value(&self.shapes),
            &params.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `IOUtils!IOEnv`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if constructing the environment record fails.
    pub fn eval_io_env<'a>(&self, bump: &'a Bump, span: Span) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::io_env(self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `IOUtils!atoi`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `val` is not a valid decimal integer string.
    pub fn eval_atoi(&self, val: AVal<'_>, span: Span) -> EvalResult<i64> {
        let res = crate::m2_2_2::atoi(&val.to_value(&self.shapes), self.intern(), span)?;
        let Value::Int(n) = res else {
            unreachable!("atoi returns Int");
        };
        Ok(n)
    }

    /// Evaluates `CSV!CSVWrite`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if template formatting or file write fails.
    pub fn eval_csv_write(
        &self,
        tmpl: AVal<'_>,
        val: AVal<'_>,
        file: AVal<'_>,
        span: Span,
    ) -> EvalResult<bool> {
        let res = crate::m2_2_2::csv_write(
            &tmpl.to_value(&self.shapes),
            &val.to_value(&self.shapes),
            &file.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        Ok(matches!(res, Value::Bool(true)))
    }

    /// Evaluates `CSV!CSVWriteRecord`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if arguments are invalid or file write fails.
    pub fn eval_csv_write_record(
        &self,
        rec: AVal<'_>,
        delim: AVal<'_>,
        headers: AVal<'_>,
        file: AVal<'_>,
        span: Span,
    ) -> EvalResult<bool> {
        let res = crate::m2_2_2::csv_write_record(
            &rec.to_value(&self.shapes),
            &delim.to_value(&self.shapes),
            &headers.to_value(&self.shapes),
            &file.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        Ok(matches!(res, Value::Bool(true)))
    }

    /// Evaluates `CSV!CSVRead`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if arguments are invalid or file read fails.
    pub fn eval_csv_read<'a>(
        &self,
        cols: AVal<'_>,
        delim: AVal<'_>,
        file: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::csv_read(
            &cols.to_value(&self.shapes),
            &delim.to_value(&self.shapes),
            &file.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `CSV!CSVRecords`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `file` is not a string or file read fails.
    pub fn eval_csv_records(&self, file: AVal<'_>, span: Span) -> EvalResult<i64> {
        let res = crate::m2_2_2::csv_records(&file.to_value(&self.shapes), self.intern(), span)?;
        let Value::Int(n) = res else {
            unreachable!("csv_records returns Int");
        };
        Ok(n)
    }

    /// Evaluates `SVG!SVGElemToString`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `elem` is malformed.
    pub fn eval_svg_elem_to_string<'a>(
        &self,
        elem: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res =
            crate::m2_2_2::svg_elem_to_string(&elem.to_value(&self.shapes), self.intern(), span)?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `SVG!NodeOfRingNetwork`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if arguments are not integers or `m == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_node_of_ring_network<'a>(
        &self,
        cx: AVal<'_>,
        cy: AVal<'_>,
        r: AVal<'_>,
        n: AVal<'_>,
        m: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::node_of_ring_network(
            &cx.to_value(&self.shapes),
            &cy.to_value(&self.shapes),
            &r.to_value(&self.shapes),
            &n.to_value(&self.shapes),
            &m.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `SVG!NodesOfDirectedMultiGraph`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `nodes` or `edges` are not enumerable sets.
    pub fn eval_nodes_of_directed_multi_graph<'a>(
        &self,
        nodes: AVal<'_>,
        edges: AVal<'_>,
        opts: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::nodes_of_directed_multi_graph(
            &nodes.to_value(&self.shapes),
            &edges.to_value(&self.shapes),
            &opts.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `SVG!PointOnLine`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if points are malformed or `segment == 0`.
    pub fn eval_point_on_line<'a>(
        &self,
        from: AVal<'_>,
        to: AVal<'_>,
        seg: AVal<'_>,
        bump: &'a Bump,
        span: Span,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::point_on_line(
            &from.to_value(&self.shapes),
            &to.to_value(&self.shapes),
            &seg.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `GraphViz!DotDiGraph`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `g` is malformed or label evaluation fails.
    pub fn eval_dot_di_graph<'a>(
        &self,
        g: AVal<'_>,
        bump: &'a Bump,
        span: Span,
        mut dispatch: impl FnMut(u8, AVal<'a>) -> EvalResult<AVal<'a>>,
    ) -> EvalResult<AVal<'a>> {
        let res = crate::m2_2_2::dot_di_graph(
            self.runtime(),
            &g.to_value(&self.shapes),
            span,
            |which, arg| {
                let aa = AVal::from_value(&arg, &self.shapes, bump)?;
                Ok(dispatch(which, aa)?.to_value(&self.shapes))
            },
        )?;
        AVal::from_value(&res, &self.shapes, bump)
    }

    /// Evaluates `Statistics!ChiSquare`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if distributions or significance level `alpha` are invalid.
    pub fn eval_chi_square(
        &self,
        expected: AVal<'_>,
        actual: AVal<'_>,
        alpha: AVal<'_>,
        span: Span,
    ) -> EvalResult<bool> {
        let res = crate::m2_2_2::chi_square(
            &expected.to_value(&self.shapes),
            &actual.to_value(&self.shapes),
            &alpha.to_value(&self.shapes),
            self.intern(),
            span,
        )?;
        Ok(matches!(res, Value::Bool(true)))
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

    /// Evaluates `CHOOSE x \in S : P(x)` over enumerable finite sets matching TLC domain rules.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if no element satisfies `pred` or `set` violates `CHOOSE` domain limits.
    pub fn choose<'a>(
        &self,
        set: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        mut pred: impl FnMut(AVal<'a>) -> EvalResult<bool>,
    ) -> EvalResult<AVal<'a>> {
        let mut chosen: Option<AVal<'a>> = None;
        set.for_each_choose_elem(&self.shapes, bump, span, |elem| {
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

    /// Scoped variant of [`Self::choose`] using a resettable scratch arena so rejected elements
    /// hold O(1) memory.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if no element satisfies `pred` or `set` violates `CHOOSE` domain limits.
    pub fn choose_scoped<'a>(
        &self,
        set: AVal<'a>,
        bump: &'a Bump,
        span: Span,
        mut pred: impl FnMut(&Bump, AVal<'_>) -> EvalResult<bool>,
    ) -> EvalResult<AVal<'a>> {
        let mut chosen: Option<AVal<'a>> = None;
        set.for_each_choose_elem_scoped(&self.shapes, bump, span, |iter_bump, elem| {
            if pred(iter_bump, elem)? {
                chosen = Some(elem.clone_in(bump));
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

    /// Constructs a lazy [`eistla_ir::aval::ALazySet::SetPred`] from a compiled spec's
    /// `SetFilter` index (`filter_id` from [`eistla_ir::collect_spec_set_filters`]).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn make_set_pred_by_id<'a>(
        &self,
        base: AVal<'a>,
        filter_id: usize,
        cur: Option<&[AVal<'_>]>,
        next: Option<&[Option<AVal<'_>>]>,
        partial_init: Option<&[Option<AVal<'_>>]>,
        in_prime: bool,
        captured: &[(LocalId, AVal<'_>)],
        bump: &'a Bump,
    ) -> AVal<'a> {
        let base_val = base.to_value(&self.shapes);
        let cur_vals = cur.map(|s| s.iter().map(|v| v.to_value(&self.shapes)).collect());
        let next_vals = next.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let init_vals = partial_init.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let cap_vals = captured
            .iter()
            .map(|&(id, v)| (id, v.to_value(&self.shapes)))
            .collect();
        let val = self.runtime.make_set_pred_by_id(
            base_val, filter_id, cur_vals, next_vals, init_vals, in_prime, cap_vals,
        );
        let Value::LazySet(lazy) = val else {
            unreachable!("make_set_pred_by_id always returns LazySet");
        };
        let eistla_ir::LazySet::SetPred { pred, .. } = lazy.as_ref() else {
            unreachable!("make_set_pred_by_id always returns LazySet::SetPred");
        };
        AVal::make_set_pred(base, Arc::clone(pred), bump)
    }

    /// Constructs a lazy [`eistla_ir::aval::ALazySet::SetPred`] directly from HIR parts
    /// (used by the AOT dynamic fallback evaluator).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn make_set_pred_by_hir<'a>(
        &self,
        base: AVal<'a>,
        pattern: &BinderPattern,
        pred: &HirExpr,
        cur: Option<&[AVal<'_>]>,
        next: Option<&[Option<AVal<'_>>]>,
        partial_init: Option<&[Option<AVal<'_>>]>,
        in_prime: bool,
        captured: &[(LocalId, AVal<'_>)],
        bump: &'a Bump,
    ) -> AVal<'a> {
        let base_val = base.to_value(&self.shapes);
        let cur_vals = cur.map(|s| s.iter().map(|v| v.to_value(&self.shapes)).collect());
        let next_vals = next.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let init_vals = partial_init.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let cap_vals = captured
            .iter()
            .map(|&(id, v)| (id, v.to_value(&self.shapes)))
            .collect();
        let val = self.runtime.get().make_set_pred_from_parts(
            base_val,
            pattern.clone(),
            pred.clone(),
            cur_vals,
            next_vals,
            init_vals,
            in_prime,
            cap_vals,
        );
        let Value::LazySet(lazy) = val else {
            unreachable!("make_set_pred_from_parts always returns LazySet");
        };
        let eistla_ir::LazySet::SetPred { pred, .. } = lazy.as_ref() else {
            unreachable!("make_set_pred_from_parts always returns LazySet::SetPred");
        };
        AVal::make_set_pred(base, Arc::clone(pred), bump)
    }

    /// Constructs a lazy [`eistla_ir::aval::ALazySet::SetPred`] from a compiled spec's
    /// `SetFilter` index with full [`SetPredCapture`] local bindings (values, thunks, and closures).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn make_set_pred_by_id_captures<'a>(
        &self,
        base: AVal<'a>,
        filter_id: usize,
        cur: Option<&[AVal<'_>]>,
        next: Option<&[Option<AVal<'_>>]>,
        partial_init: Option<&[Option<AVal<'_>>]>,
        in_prime: bool,
        captured: Vec<(LocalId, SetPredCapture)>,
        bump: &'a Bump,
    ) -> AVal<'a> {
        let base_val = base.to_value(&self.shapes);
        let cur_vals = cur.map(|s| s.iter().map(|v| v.to_value(&self.shapes)).collect());
        let next_vals = next.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let init_vals = partial_init.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let val = self.runtime.get().make_set_pred_by_id_captures(
            base_val, filter_id, cur_vals, next_vals, init_vals, in_prime, captured,
        );
        let Value::LazySet(lazy) = val else {
            unreachable!("make_set_pred_by_id_captures always returns LazySet");
        };
        let eistla_ir::LazySet::SetPred { pred, .. } = lazy.as_ref() else {
            unreachable!("make_set_pred_by_id_captures always returns LazySet::SetPred");
        };
        AVal::make_set_pred(base, Arc::clone(pred), bump)
    }

    /// Constructs a lazy [`eistla_ir::aval::ALazySet::SetPred`] directly from HIR parts
    /// with full [`SetPredCapture`] local bindings.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn make_set_pred_by_hir_captures<'a>(
        &self,
        base: AVal<'a>,
        pattern: &BinderPattern,
        pred: &HirExpr,
        cur: Option<&[AVal<'_>]>,
        next: Option<&[Option<AVal<'_>>]>,
        partial_init: Option<&[Option<AVal<'_>>]>,
        in_prime: bool,
        captured: Vec<(LocalId, SetPredCapture)>,
        bump: &'a Bump,
    ) -> AVal<'a> {
        let base_val = base.to_value(&self.shapes);
        let cur_vals = cur.map(|s| s.iter().map(|v| v.to_value(&self.shapes)).collect());
        let next_vals = next.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let init_vals = partial_init.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let val = self.runtime.get().make_set_pred_from_parts_captures(
            base_val,
            pattern.clone(),
            pred.clone(),
            cur_vals,
            next_vals,
            init_vals,
            in_prime,
            captured,
        );
        let Value::LazySet(lazy) = val else {
            unreachable!("make_set_pred_from_parts_captures always returns LazySet");
        };
        let eistla_ir::LazySet::SetPred { pred, .. } = lazy.as_ref() else {
            unreachable!("make_set_pred_from_parts_captures always returns LazySet::SetPred");
        };
        AVal::make_set_pred(base, Arc::clone(pred), bump)
    }

    /// Constructs a lazy [`eistla_ir::Value::LazyFunc`] wrapped in [`AVal`] (`TAG_LAZY_FUNC`)
    /// from a compiled spec's `FuncCtor` index with full [`SetPredCapture`] local bindings.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn make_lazy_func_by_id_captures<'a>(
        &self,
        domain: AVal<'a>,
        func_id: usize,
        cur: Option<&[AVal<'_>]>,
        next: Option<&[Option<AVal<'_>>]>,
        partial_init: Option<&[Option<AVal<'_>>]>,
        in_prime: bool,
        captured: Vec<(LocalId, SetPredCapture)>,
        bump: &'a Bump,
    ) -> AVal<'a> {
        let dom_val = domain.to_value(&self.shapes);
        let cur_vals = cur.map(|s| s.iter().map(|v| v.to_value(&self.shapes)).collect());
        let next_vals = next.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let init_vals = partial_init.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let val = self.runtime.get().make_lazy_func_by_id_captures(
            dom_val, func_id, cur_vals, next_vals, init_vals, in_prime, captured,
        );
        let Value::LazyFunc(lf) = val else {
            unreachable!("make_lazy_func_by_id_captures always returns Value::LazyFunc");
        };
        AVal::make_lazy_func(lf, bump)
    }

    /// Constructs a lazy [`eistla_ir::Value::LazyFunc`] wrapped in [`AVal`] (`TAG_LAZY_FUNC`)
    /// from explicit `FuncCtor` binders/body with full [`SetPredCapture`] local bindings.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn make_lazy_func_by_hir_captures<'a>(
        &self,
        domain: AVal<'a>,
        binders: &[Binder],
        body: &HirExpr,
        cur: Option<&[AVal<'_>]>,
        next: Option<&[Option<AVal<'_>>]>,
        partial_init: Option<&[Option<AVal<'_>>]>,
        in_prime: bool,
        captured: Vec<(LocalId, SetPredCapture)>,
        bump: &'a Bump,
    ) -> AVal<'a> {
        let dom_val = domain.to_value(&self.shapes);
        let cur_vals = cur.map(|s| s.iter().map(|v| v.to_value(&self.shapes)).collect());
        let next_vals = next.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let init_vals = partial_init.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let val = self.runtime.get().make_lazy_func_from_parts_captures(
            dom_val,
            None,
            binders.to_vec(),
            body.clone(),
            cur_vals,
            next_vals,
            init_vals,
            in_prime,
            captured,
        );
        let Value::LazyFunc(lf) = val else {
            unreachable!("make_lazy_func_from_parts_captures always returns Value::LazyFunc");
        };
        AVal::make_lazy_func(lf, bump)
    }

    /// Constructs a lazy [`eistla_ir::Value::LazyFunc`] wrapped in [`AVal`] (`TAG_LAZY_FUNC`)
    /// from a compiled spec's `RecFunc` index with full [`SetPredCapture`] local bindings.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn make_rec_func_by_id_captures<'a>(
        &self,
        domain: AVal<'a>,
        rec_id: usize,
        cur: Option<&[AVal<'_>]>,
        next: Option<&[Option<AVal<'_>>]>,
        partial_init: Option<&[Option<AVal<'_>>]>,
        in_prime: bool,
        captured: Vec<(LocalId, SetPredCapture)>,
        bump: &'a Bump,
    ) -> AVal<'a> {
        let dom_val = domain.to_value(&self.shapes);
        let cur_vals = cur.map(|s| s.iter().map(|v| v.to_value(&self.shapes)).collect());
        let next_vals = next.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let init_vals = partial_init.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let val = self.runtime.get().make_rec_func_by_id_captures(
            dom_val, rec_id, cur_vals, next_vals, init_vals, in_prime, captured,
        );
        let Value::LazyFunc(lf) = val else {
            unreachable!("make_rec_func_by_id_captures always returns Value::LazyFunc");
        };
        AVal::make_lazy_func(lf, bump)
    }

    /// Constructs a lazy [`eistla_ir::Value::LazyFunc`] wrapped in [`AVal`] (`TAG_LAZY_FUNC`)
    /// from explicit `RecFunc` parts with full [`SetPredCapture`] local bindings.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn make_rec_func_by_hir_captures<'a>(
        &self,
        domain: AVal<'a>,
        self_local: LocalId,
        binders: &[Binder],
        body: &HirExpr,
        cur: Option<&[AVal<'_>]>,
        next: Option<&[Option<AVal<'_>>]>,
        partial_init: Option<&[Option<AVal<'_>>]>,
        in_prime: bool,
        captured: Vec<(LocalId, SetPredCapture)>,
        bump: &'a Bump,
    ) -> AVal<'a> {
        let dom_val = domain.to_value(&self.shapes);
        let cur_vals = cur.map(|s| s.iter().map(|v| v.to_value(&self.shapes)).collect());
        let next_vals = next.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let init_vals = partial_init.map(|s| {
            s.iter()
                .map(|opt| opt.map(|v| v.to_value(&self.shapes)))
                .collect()
        });
        let val = self.runtime.get().make_lazy_func_from_parts_captures(
            dom_val,
            Some(self_local),
            binders.to_vec(),
            body.clone(),
            cur_vals,
            next_vals,
            init_vals,
            in_prime,
            captured,
        );
        let Value::LazyFunc(lf) = val else {
            unreachable!("make_lazy_func_from_parts_captures always returns Value::LazyFunc");
        };
        AVal::make_lazy_func(lf, bump)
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
            write_epoch: 0,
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
            write_epoch: 0,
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
    write_epoch: u64,
    _arena: PhantomData<&'a Bump>,
}

impl<'a> StateCache<'_, 'a> {
    /// Returns a monotonic count of writes performed into this `StateCache`.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub const fn write_epoch(&self) -> u64 {
        self.write_epoch
    }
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
        self.write_epoch = self.write_epoch.wrapping_add(1);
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
        self.write_epoch = self.write_epoch.wrapping_add(1);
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
        self.write_epoch = self.write_epoch.wrapping_add(1);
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

    /// Returns `true` if this evaluator implements native `eval_assume_fast`,
    /// `generate_init_expr_fast`, `generate_next_expr_fast`, and `check_enabled_fast`.
    fn supports_inline_expr_solvers(&self) -> bool {
        false
    }

    /// Evaluates `spec.assumes[idx]` directly in [`AVal`].
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluation fails or the result is not `BOOLEAN`.
    fn eval_assume_fast<'a>(
        &self,
        _ctx: &'a FastEvalCtx<'_>,
        _bump: &'a Bump,
        _idx: usize,
    ) -> EvalResult<bool> {
        Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "eval_assume_fast is not implemented for this FastSpecEvaluator"
                    .to_owned(),
            },
            Span::default(),
        ))
    }

    /// Streams initial states satisfying arbitrary HIR `expr` directly in [`AVal`].
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if solving fails or hits an `Assert`.
    fn generate_init_expr_fast<'a>(
        &self,
        _ctx: &'a FastEvalCtx<'_>,
        _bump: &'a Bump,
        _expr: &HirExpr,
        _emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
    ) -> EvalResult<()> {
        Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "generate_init_expr_fast is not implemented for this FastSpecEvaluator"
                    .to_owned(),
            },
            Span::default(),
        ))
    }

    /// Streams successor transitions satisfying arbitrary HIR `expr` directly in [`AVal`].
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if solving fails or hits an `Assert`.
    fn generate_next_expr_fast<'a>(
        &self,
        _ctx: &'a FastEvalCtx<'_>,
        _bump: &'a Bump,
        _cache: &mut StateCache<'_, 'a>,
        _expr: &HirExpr,
        _cur: &[AVal<'a>],
        _emit: &mut FastTransitionSink<'a, '_>,
    ) -> EvalResult<()> {
        Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "generate_next_expr_fast is not implemented for this FastSpecEvaluator"
                    .to_owned(),
            },
            Span::default(),
        ))
    }

    /// Checks `ENABLED expr` from `cur` directly in [`AVal`].
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluation fails or hits an `Assert`.
    fn check_enabled_fast<'a>(
        &self,
        _ctx: &'a FastEvalCtx<'_>,
        _bump: &'a Bump,
        _cache: Option<&mut StateCache<'_, 'a>>,
        _expr: &HirExpr,
        _cur: &[AVal<'a>],
    ) -> EvalResult<bool> {
        Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "check_enabled_fast is not implemented for this FastSpecEvaluator"
                    .to_owned(),
            },
            Span::default(),
        ))
    }
}

fn with_fast_pool<R>(
    fast: &dyn FastSpecEvaluator,
    pool: &Mutex<Vec<(FrozenArena, StateCacheStorage)>>,
    f: impl FnOnce(&Bump, &mut StateCacheStorage) -> EvalResult<R>,
) -> EvalResult<R> {
    let (bump, mut storage) = {
        let mut guard = pool.lock().expect("Fast evaluator workspace pool poisoned");
        guard.pop().map_or_else(
            || {
                let (c0, c1, c2) = fast.memo_counts();
                (Bump::new(), StateCacheStorage::new(c0, c1, c2))
            },
            |(frozen, storage)| (Bump::from_frozen(frozen), storage),
        )
    };
    let res = f(&bump, &mut storage);
    let frozen = bump.into_frozen();
    if frozen.allocated_bytes() <= 8 * 1024 * 1024 {
        let mut guard = pool.lock().expect("Fast evaluator workspace pool poisoned");
        if guard.len() < 32 {
            guard.push((frozen, storage));
        }
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn fast_bridge_eval_op(
    fast: &dyn FastSpecEvaluator,
    fast_ctx: &FastEvalCtx<'_>,
    pool: &Mutex<Vec<(FrozenArena, StateCacheStorage)>>,
    op: OpId,
    state: &[Value],
    next_state: Option<&[Option<Value>]>,
    in_prime: bool,
    args: &[Value],
) -> EvalResult<Value> {
    let shapes = fast_ctx.shapes();
    with_fast_pool(fast, pool, |bump, storage| {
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
        let out = fast.eval_op_fast(
            fast_ctx,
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

fn fast_bridge_eval_hir(
    fast: &dyn FastSpecEvaluator,
    fast_ctx: &FastEvalCtx<'_>,
    pool: &Mutex<Vec<(FrozenArena, StateCacheStorage)>>,
    expr: &HirExpr,
    state: &[Value],
    next_state: Option<&[Option<Value>]>,
    in_prime: bool,
) -> EvalResult<Value> {
    let shapes = fast_ctx.shapes();
    with_fast_pool(fast, pool, |bump, storage| {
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
        let mut cache = storage.session(bump);
        let out = fast.eval_expr_fast(
            fast_ctx,
            bump,
            Some(&mut cache),
            expr,
            &cur_av,
            next_av.as_deref(),
            in_prime,
        )?;
        Ok(out.to_value(shapes))
    })
}

fn fast_bridge_generate_init(
    fast: &dyn FastSpecEvaluator,
    fast_ctx: &FastEvalCtx<'_>,
    pool: &Mutex<Vec<(FrozenArena, StateCacheStorage)>>,
    init_op: OpId,
) -> EvalResult<Vec<State>> {
    let shapes = fast_ctx.shapes();
    with_fast_pool(fast, pool, |bump, _storage| {
        let mut out = Vec::new();
        fast.generate_init_fast(fast_ctx, bump, init_op, &mut |row| {
            let vals: Vec<Value> = row.iter().map(|v| v.to_value(shapes)).collect();
            out.push(State(vals.into_boxed_slice()));
            Ok(true)
        })?;
        Ok(out)
    })
}

fn fast_bridge_generate_init_expr(
    fast: &dyn FastSpecEvaluator,
    fast_ctx: &FastEvalCtx<'_>,
    pool: &Mutex<Vec<(FrozenArena, StateCacheStorage)>>,
    expr: &HirExpr,
) -> EvalResult<Vec<State>> {
    let shapes = fast_ctx.shapes();
    with_fast_pool(fast, pool, |bump, _storage| {
        let mut out = Vec::new();
        fast.generate_init_expr_fast(fast_ctx, bump, expr, &mut |row| {
            let vals: Vec<Value> = row.iter().map(|v| v.to_value(shapes)).collect();
            out.push(State(vals.into_boxed_slice()));
            Ok(true)
        })?;
        Ok(out)
    })
}

fn fast_bridge_generate_next_with(
    fast: &dyn FastSpecEvaluator,
    fast_ctx: &FastEvalCtx<'_>,
    pool: &Mutex<Vec<(FrozenArena, StateCacheStorage)>>,
    next_op: OpId,
    state: &State,
    sink: &mut dyn FnMut(Transition) -> EvalResult<bool>,
) -> EvalResult<()> {
    let shapes = fast_ctx.shapes();
    with_fast_pool(fast, pool, |bump, storage| {
        let mut cur_av = Vec::with_capacity(state.0.len());
        for v in &state.0 {
            cur_av.push(AVal::from_value(v, shapes, bump)?);
        }
        let mut cache = storage.session(bump);
        fast.generate_next_fast(
            fast_ctx,
            bump,
            &mut cache,
            next_op,
            &cur_av,
            &mut |next_vars, _chg, act_name, act_span| {
                let vals: Vec<Value> = next_vars.iter().map(|v| v.to_value(shapes)).collect();
                sink(Transition {
                    action_name: act_name.map(str::to_owned),
                    span: act_span,
                    state: State(vals.into_boxed_slice()),
                })
            },
        )?;
        Ok(())
    })
}

fn fast_bridge_generate_next_expr_with(
    fast: &dyn FastSpecEvaluator,
    fast_ctx: &FastEvalCtx<'_>,
    pool: &Mutex<Vec<(FrozenArena, StateCacheStorage)>>,
    expr: &HirExpr,
    state: &State,
    sink: &mut dyn FnMut(Transition) -> EvalResult<bool>,
) -> EvalResult<()> {
    let shapes = fast_ctx.shapes();
    with_fast_pool(fast, pool, |bump, storage| {
        let mut cur_av = Vec::with_capacity(state.0.len());
        for v in &state.0 {
            cur_av.push(AVal::from_value(v, shapes, bump)?);
        }
        let mut cache = storage.session(bump);
        fast.generate_next_expr_fast(
            fast_ctx,
            bump,
            &mut cache,
            expr,
            &cur_av,
            &mut |next_vars, _chg, act_name, act_span| {
                let vals: Vec<Value> = next_vars.iter().map(|v| v.to_value(shapes)).collect();
                sink(Transition {
                    action_name: act_name.map(str::to_owned),
                    span: act_span,
                    state: State(vals.into_boxed_slice()),
                })
            },
        )?;
        Ok(())
    })
}

fn fast_bridge_check_enabled(
    fast: &dyn FastSpecEvaluator,
    fast_ctx: &FastEvalCtx<'_>,
    pool: &Mutex<Vec<(FrozenArena, StateCacheStorage)>>,
    expr: &HirExpr,
    state: &State,
) -> EvalResult<bool> {
    let shapes = fast_ctx.shapes();
    with_fast_pool(fast, pool, |bump, storage| {
        let mut cur_av = Vec::with_capacity(state.0.len());
        for v in &state.0 {
            cur_av.push(AVal::from_value(v, shapes, bump)?);
        }
        let mut cache = storage.session(bump);
        fast.check_enabled_fast(fast_ctx, bump, Some(&mut cache), expr, &cur_av)
    })
}

fn fast_bridge_eval_action_bool(
    fast: &dyn FastSpecEvaluator,
    fast_ctx: &FastEvalCtx<'_>,
    pool: &Mutex<Vec<(FrozenArena, StateCacheStorage)>>,
    expr: &HirExpr,
    state: &State,
    next_state: &State,
) -> EvalResult<bool> {
    let shapes = fast_ctx.shapes();
    let span = expr.span().unwrap_or_default();
    with_fast_pool(fast, pool, |bump, storage| {
        let mut cur_av = Vec::with_capacity(state.0.len());
        for v in &state.0 {
            cur_av.push(AVal::from_value(v, shapes, bump)?);
        }
        let mut next_av = Vec::with_capacity(next_state.0.len());
        for v in &next_state.0 {
            next_av.push(AVal::from_value(v, shapes, bump)?);
        }
        let mut cache = storage.session(bump);
        let out = fast.eval_expr_fast(
            fast_ctx,
            bump,
            Some(&mut cache),
            expr,
            &cur_av,
            Some(&next_av),
            false,
        )?;
        out.as_bool(span).map_err(|err| {
            if matches!(err.kind, EvalErrorKind::TypeError { .. }) {
                EvalError::new(
                    EvalErrorKind::TypeError {
                        message: "Action predicate must evaluate to BOOLEAN".to_owned(),
                    },
                    span,
                )
            } else {
                err
            }
        })
    })
}

struct FastBridgeEntry {
    fast_ctx: FastEvalCtx<'static>,
    uses_random: bool,
    pool: Mutex<Vec<(FrozenArena, StateCacheStorage)>>,
}

/// Reusable AOT fast-path bridge embedded inside codegen's generated `SpecEvaluator`
/// so direct library callers passing a [`RuntimeContext`] (without HIR fallback) also
/// execute on [`FastSpecEvaluator`] rather than falling back to [`HirEvaluator`].
#[derive(Default)]
pub struct FastEvaluatorBridge {
    cached: Mutex<Option<(usize, Arc<FastBridgeEntry>)>>,
}

impl FastEvaluatorBridge {
    /// Creates an empty [`FastEvaluatorBridge`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn resolve_entry(
        &self,
        fast: &dyn FastSpecEvaluator,
        spec: &Arc<CompiledSpec>,
        ctx: &dyn EvalContext,
    ) -> Option<Arc<FastBridgeEntry>> {
        let rt = RuntimeContext::from_eval_context(ctx)?;
        if rt.needs_hir_fallback() {
            return None;
        }
        let key = rt.identity_ptr();
        {
            let guard = self
                .cached
                .lock()
                .expect("FastEvaluatorBridge lock poisoned");
            if let Some((cached_key, entry)) = guard.as_ref()
                && *cached_key == key
            {
                return Some(Arc::clone(entry));
            }
        }
        let uses_random = spec_uses_random_element(spec, rt.op_overrides());
        let fast_ctx = FastEvalCtx::new_owned(rt, fast.static_shapes()).ok()?;
        let entry = Arc::new(FastBridgeEntry {
            fast_ctx,
            uses_random,
            pool: Mutex::new(Vec::new()),
        });
        let mut guard = self
            .cached
            .lock()
            .expect("FastEvaluatorBridge lock poisoned");
        *guard = Some((key, Arc::clone(&entry)));
        Some(entry)
    }

    /// Attempts `eval_op` via [`FastSpecEvaluator`]; returns `None` when HIR fallback is needed.
    #[allow(clippy::too_many_arguments)]
    pub fn try_eval_op(
        &self,
        fast: &dyn FastSpecEvaluator,
        spec: &Arc<CompiledSpec>,
        ctx: &dyn EvalContext,
        op: OpId,
        state: &[Value],
        next_state: Option<&[Option<Value>]>,
        in_prime: bool,
        args: &[Value],
    ) -> Option<EvalResult<Value>> {
        let entry = self.resolve_entry(fast, spec, ctx)?;
        if entry.uses_random || next_state.is_some_and(|ns| ns.iter().any(Option::is_none)) {
            return None;
        }
        Some(fast_bridge_eval_op(
            fast,
            &entry.fast_ctx,
            &entry.pool,
            op,
            state,
            next_state,
            in_prime,
            args,
        ))
    }

    /// Attempts `eval_hir` via [`FastSpecEvaluator`]; returns `None` when HIR fallback is needed.
    #[allow(clippy::too_many_arguments)]
    pub fn try_eval_hir(
        &self,
        fast: &dyn FastSpecEvaluator,
        spec: &Arc<CompiledSpec>,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &[Value],
        next_state: Option<&[Option<Value>]>,
        in_prime: bool,
    ) -> Option<EvalResult<Value>> {
        if expr_contains_temporal(expr)
            || next_state.is_some_and(|ns| ns.iter().any(Option::is_none))
        {
            return None;
        }
        let entry = self.resolve_entry(fast, spec, ctx)?;
        if entry.uses_random {
            return None;
        }
        Some(fast_bridge_eval_hir(
            fast,
            &entry.fast_ctx,
            &entry.pool,
            expr,
            state,
            next_state,
            in_prime,
        ))
    }

    /// Attempts `eval_assume` via [`FastSpecEvaluator`]; returns `None` when HIR fallback is needed.
    pub fn try_eval_assume(
        &self,
        fast: &dyn FastSpecEvaluator,
        spec: &Arc<CompiledSpec>,
        ctx: &dyn EvalContext,
        idx: usize,
    ) -> Option<EvalResult<bool>> {
        if !fast.supports_inline_expr_solvers() {
            return None;
        }
        let entry = self.resolve_entry(fast, spec, ctx)?;
        if entry.uses_random {
            return None;
        }
        Some(with_fast_pool(fast, &entry.pool, |bump, _storage| {
            fast.eval_assume_fast(&entry.fast_ctx, bump, idx)
        }))
    }

    /// Attempts `generate_init` via [`FastSpecEvaluator`]; returns `None` when HIR fallback is needed.
    pub fn try_generate_init(
        &self,
        fast: &dyn FastSpecEvaluator,
        spec: &Arc<CompiledSpec>,
        ctx: &dyn EvalContext,
        init_op: OpId,
    ) -> Option<EvalResult<Vec<State>>> {
        let entry = self.resolve_entry(fast, spec, ctx)?;
        if entry.uses_random {
            return None;
        }
        Some(fast_bridge_generate_init(
            fast,
            &entry.fast_ctx,
            &entry.pool,
            init_op,
        ))
    }

    /// Attempts `generate_init_expr` via [`FastSpecEvaluator`]; returns `None` when HIR fallback is needed.
    pub fn try_generate_init_expr(
        &self,
        fast: &dyn FastSpecEvaluator,
        spec: &Arc<CompiledSpec>,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
    ) -> Option<EvalResult<Vec<State>>> {
        let entry = self.resolve_entry(fast, spec, ctx)?;
        if entry.uses_random {
            return None;
        }
        if let HirExpr::OpCall { op, args, .. } = expr
            && args.is_empty()
        {
            return Some(fast_bridge_generate_init(
                fast,
                &entry.fast_ctx,
                &entry.pool,
                ctx.resolve_op(*op),
            ));
        }
        if !fast.supports_inline_expr_solvers() {
            return None;
        }
        Some(fast_bridge_generate_init_expr(
            fast,
            &entry.fast_ctx,
            &entry.pool,
            expr,
        ))
    }

    /// Attempts `generate_next_with` via [`FastSpecEvaluator`]; returns `None` when HIR fallback is needed.
    pub fn try_generate_next_with(
        &self,
        fast: &dyn FastSpecEvaluator,
        spec: &Arc<CompiledSpec>,
        ctx: &dyn EvalContext,
        next_op: OpId,
        state: &State,
        sink: &mut dyn FnMut(Transition) -> EvalResult<bool>,
    ) -> Option<EvalResult<()>> {
        let entry = self.resolve_entry(fast, spec, ctx)?;
        if entry.uses_random {
            return None;
        }
        Some(fast_bridge_generate_next_with(
            fast,
            &entry.fast_ctx,
            &entry.pool,
            next_op,
            state,
            sink,
        ))
    }

    /// Attempts `generate_next_expr_with` via [`FastSpecEvaluator`]; returns `None` when HIR fallback is needed.
    pub fn try_generate_next_expr_with(
        &self,
        fast: &dyn FastSpecEvaluator,
        spec: &Arc<CompiledSpec>,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
        sink: &mut dyn FnMut(Transition) -> EvalResult<bool>,
    ) -> Option<EvalResult<()>> {
        let entry = self.resolve_entry(fast, spec, ctx)?;
        if entry.uses_random {
            return None;
        }
        if let HirExpr::OpCall { op, args, .. } = expr
            && args.is_empty()
        {
            return Some(fast_bridge_generate_next_with(
                fast,
                &entry.fast_ctx,
                &entry.pool,
                ctx.resolve_op(*op),
                state,
                sink,
            ));
        }
        if !fast.supports_inline_expr_solvers() {
            return None;
        }
        Some(fast_bridge_generate_next_expr_with(
            fast,
            &entry.fast_ctx,
            &entry.pool,
            expr,
            state,
            sink,
        ))
    }

    /// Attempts `check_enabled` via [`FastSpecEvaluator`]; returns `None` when HIR fallback is needed.
    pub fn try_check_enabled(
        &self,
        fast: &dyn FastSpecEvaluator,
        spec: &Arc<CompiledSpec>,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
    ) -> Option<EvalResult<bool>> {
        if !fast.supports_inline_expr_solvers() {
            return None;
        }
        let entry = self.resolve_entry(fast, spec, ctx)?;
        if entry.uses_random {
            return None;
        }
        Some(fast_bridge_check_enabled(
            fast,
            &entry.fast_ctx,
            &entry.pool,
            expr,
            state,
        ))
    }

    /// Attempts `eval_action_bool` via [`FastSpecEvaluator`]; returns `None` when HIR fallback is needed.
    pub fn try_eval_action_bool(
        &self,
        fast: &dyn FastSpecEvaluator,
        spec: &Arc<CompiledSpec>,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
        next_state: &State,
    ) -> Option<EvalResult<bool>> {
        if expr_contains_temporal(expr) {
            return None;
        }
        let entry = self.resolve_entry(fast, spec, ctx)?;
        if entry.uses_random {
            return None;
        }
        Some(fast_bridge_eval_action_bool(
            fast,
            &entry.fast_ctx,
            &entry.pool,
            expr,
            state,
            next_state,
        ))
    }
}

/// [`SpecEvaluator`] adapter routing `eval_op`, `eval_hir`, `eval_assume`, `generate_init*`,
/// `generate_next*`, `check_enabled`, and `eval_action_bool` through an AOT
/// [`FastSpecEvaluator`], delegating temporal expressions, partial next states, and
/// `RandomElement` / foreign contexts to [`HirEvaluator`].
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

    #[inline]
    fn can_use_fast(&self, ctx: &dyn EvalContext) -> bool {
        !self.uses_random && ctx.intern().same_backing(self.fast_ctx.runtime().intern())
    }

    fn with_workspace<R>(
        &self,
        f: impl FnOnce(&Bump, &mut StateCacheStorage) -> EvalResult<R>,
    ) -> EvalResult<R> {
        with_fast_pool(self.fast, &self.pool, f)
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
        if !self.can_use_fast(ctx) || next_state.is_some_and(|ns| ns.iter().any(Option::is_none)) {
            return self.hir.eval_op(ctx, op, state, next_state, in_prime, args);
        }
        let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
        fast_bridge_eval_op(
            self.fast,
            &self.fast_ctx,
            &self.pool,
            op,
            state,
            next_state,
            in_prime,
            args,
        )
    }

    fn eval_hir(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &[Value],
        next_state: Option<&[Option<Value>]>,
        in_prime: bool,
    ) -> EvalResult<Value> {
        if !self.can_use_fast(ctx)
            || next_state.is_some_and(|ns| ns.iter().any(Option::is_none))
            || expr_contains_temporal(expr)
        {
            return self.hir.eval_hir(ctx, expr, state, next_state, in_prime);
        }
        let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
        fast_bridge_eval_hir(
            self.fast,
            &self.fast_ctx,
            &self.pool,
            expr,
            state,
            next_state,
            in_prime,
        )
    }

    fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool> {
        if !self.can_use_fast(ctx) || !self.fast.supports_inline_expr_solvers() {
            return self.hir.eval_assume(ctx, idx);
        }
        let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
        self.with_workspace(|bump, _storage| self.fast.eval_assume_fast(&self.fast_ctx, bump, idx))
    }

    fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>> {
        if !self.can_use_fast(ctx) {
            return self.hir.generate_init(ctx, init_op);
        }
        let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
        fast_bridge_generate_init(self.fast, &self.fast_ctx, &self.pool, init_op)
    }

    fn generate_init_expr(&self, ctx: &dyn EvalContext, expr: &HirExpr) -> EvalResult<Vec<State>> {
        if let HirExpr::OpCall { op, args, .. } = expr
            && args.is_empty()
        {
            return self.generate_init(ctx, ctx.resolve_op(*op));
        }
        if !self.can_use_fast(ctx) || !self.fast.supports_inline_expr_solvers() {
            return self.hir.generate_init_expr(ctx, expr);
        }
        let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
        fast_bridge_generate_init_expr(self.fast, &self.fast_ctx, &self.pool, expr)
    }

    fn generate_next(
        &self,
        ctx: &dyn EvalContext,
        next_op: OpId,
        state: &State,
    ) -> EvalResult<Vec<Transition>> {
        let mut out = Vec::new();
        self.generate_next_with(ctx, next_op, state, &mut |tr| {
            out.push(tr);
            Ok(true)
        })?;
        Ok(out)
    }

    fn generate_next_expr(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
    ) -> EvalResult<Vec<Transition>> {
        let mut out = Vec::new();
        self.generate_next_expr_with(ctx, expr, state, &mut |tr| {
            out.push(tr);
            Ok(true)
        })?;
        Ok(out)
    }

    fn generate_next_with(
        &self,
        ctx: &dyn EvalContext,
        next_op: OpId,
        state: &State,
        sink: &mut dyn FnMut(Transition) -> EvalResult<bool>,
    ) -> EvalResult<()> {
        if !self.can_use_fast(ctx) {
            return self.hir.generate_next_with(ctx, next_op, state, sink);
        }
        let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
        fast_bridge_generate_next_with(self.fast, &self.fast_ctx, &self.pool, next_op, state, sink)
    }

    fn generate_next_expr_with(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
        sink: &mut dyn FnMut(Transition) -> EvalResult<bool>,
    ) -> EvalResult<()> {
        if let HirExpr::OpCall { op, args, .. } = expr
            && args.is_empty()
        {
            return self.generate_next_with(ctx, ctx.resolve_op(*op), state, sink);
        }
        if !self.can_use_fast(ctx) || !self.fast.supports_inline_expr_solvers() {
            return self.hir.generate_next_expr_with(ctx, expr, state, sink);
        }
        let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
        fast_bridge_generate_next_expr_with(
            self.fast,
            &self.fast_ctx,
            &self.pool,
            expr,
            state,
            sink,
        )
    }

    fn check_enabled(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
    ) -> EvalResult<bool> {
        if !self.can_use_fast(ctx) || !self.fast.supports_inline_expr_solvers() {
            return self.hir.check_enabled(ctx, expr, state);
        }
        let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
        fast_bridge_check_enabled(self.fast, &self.fast_ctx, &self.pool, expr, state)
    }

    fn eval_action_bool(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
        next_state: &State,
    ) -> EvalResult<bool> {
        if !self.can_use_fast(ctx) || expr_contains_temporal(expr) {
            return self.hir.eval_action_bool(ctx, expr, state, next_state);
        }
        let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
        fast_bridge_eval_action_bool(
            self.fast,
            &self.fast_ctx,
            &self.pool,
            expr,
            state,
            next_state,
        )
    }
}
